"""Mandi AI - synthetic seller descriptions for active listings (Step 3).

Reads   data/processed/active_listings.parquet
Caches  data/processed/descriptions.jsonl   (one JSON line per listing; re-runs skip done rows)
Writes  data/processed/active_listings.parquet, adding:
        description, description_source ("synthetic"), description_language, description_length

Usage
    python data/generate_descriptions.py --dry-run          # estimate + sample prompt, no API calls
    python data/generate_descriptions.py --limit 20         # test on 20 listings
    python data/generate_descriptions.py                    # full set (asks before starting)
    python data/generate_descriptions.py --merge-only       # re-attach cached descriptions after
                                                            # re-running preprocess.py

Config: read from the project's .env file (git-ignored), then the environment.
    MANDI_LLM_PROVIDER    gemini (default, free tier) | anthropic
    MANDI_LLM_MODEL       default gemini-3.5-flash-lite / claude-haiku-5-5
    MANDI_LLM_EFFORT      reasoning effort, default low
    MANDI_LLM_RPM         max requests per minute the script sends (0 = no limit)
    GEMINI_API_KEY        Google AI Studio key   (provider gemini)
    ANTHROPIC_API_KEY     Anthropic key          (provider anthropic)
    MANDI_LLM_PRICE_IN / MANDI_LLM_PRICE_OUT   USD per 1M tokens, to override the cost estimate

Style (language, length, seller type) and the extra seller details are chosen by code from
a seeded hash of listing_id, so they are reproducible and never contradict the row. Every
generated description is checked against its row (year, mileage, transmission, fuel, engine,
price, city, registration, contact info). Descriptions that fail are retried with the error
spelled out; ones that still fail are not cached, so the next run retries them. If the
provider's rate limit or daily quota runs out, the run stops cleanly and the next run
continues where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
ENV_PATH = PROJECT_ROOT / ".env"
PROCESSED = ROOT / "processed"
ACTIVE_PATH = PROCESSED / "active_listings.parquet"
CACHE_PATH = PROCESSED / "descriptions.jsonl"

SEED = 42
# Base year for the age used ONLY to pick plausible seller remarks ("first owner" up to 15
# years, "auction sheet" up to 6, ...). It is frozen at the year the 3,004 descriptions were
# generated with: the picked remarks are part of each row's facts hash, so moving it to
# PRICE_DATE_YEAR (2025) would invalidate 300 cached descriptions and force regeneration
# (D35). Everywhere else, age is db.config.car_age(year) = PRICE_DATE_YEAR - year.
DETAILS_AGE_BASE_YEAR = 2026
PROMPT_VERSION = "v3"   # v2: details paraphrased, no generic praise; v3: dealers aren't owners
DEFAULT_PROVIDER = "gemini"
DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "anthropic": "claude-haiku-5-5"}
DEFAULT_RPM = {"gemini": 10, "anthropic": 0}
DEFAULT_EFFORT = "low"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
KEY_ENV = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
KEY_PLACEHOLDER = "your-gemini-api-key-here"
MAX_TOKENS = 8000          # per request; thinking counts toward it
MAX_ATTEMPTS = 3           # 1 grouped attempt + up to 2 single-listing retries

# USD per 1M tokens (input, output) for paid APIs. Gemini is used on the free tier.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
FREE_PROVIDERS = {"gemini"}

LANGUAGES = [("english", 0.40), ("roman_urdu", 0.30), ("mixed", 0.30)]
LENGTHS = [("one_line", 0.30), ("short", 0.40), ("detailed", 0.30)]
SELLER_TYPES = [("private", 0.80), ("dealer", 0.20)]
DETAIL_COUNT = {"one_line": (0, 1), "short": (1, 2), "detailed": (2, 4)}

# Rough output tokens per description, used only until real usage is cached.
EST_OUTPUT_TOKENS = {"one_line": 45, "short": 110, "detailed": 260}
EST_THINKING_TOKENS_PER_REQUEST = 400

SYSTEM_PROMPT = """You write used-car classified ads the way Pakistani private sellers and small dealers post them online.

You get a list of listings, one JSON object per line. For each one, write one ad description and return it with the same listing_id.

Facts are fixed:
- Use only the facts given. Never state a different model year, mileage, transmission, fuel, engine size, assembly (local/imported), colour, city, registration or price.
- You don't have to mention every fact. One-line ads usually mention one to three.
- Mileage: if you mention it, use the given number. Natural rounding is fine ("99k km", "1 lakh km" for 101,000).
- Price: if you mention it, use the given price in lakh. Say it is negotiable or final only if that is in the details list.
- The car is for sale in the given city. "registration" says where it is registered; "unregistered" means it has no registration yet. Don't mention any other city.
- Features: you may mention a few from the features list. Never mention a feature that isn't listed.
- Details: "details" are the seller's notes, not text to copy. Include every one, but say it in your own words and in the ad's language. In Roman Urdu, for example: "first owner" -> "pehla owner hoon"; "suspension needs minor work" -> "suspension ka thora kaam hai"; "never been in an accident" -> "koi accident nahi hua".
- Make no other claims about the car's condition, history, ownership, accidents, repairs, paperwork or maintenance. That includes general praise such as "excellent condition", "mint", "like new", "10/10" or "all features working".
- You may add harmless seller chatter: urgent sale, serious buyers only, message for details, reason for selling (upgrading, moving abroad).
- Never include phone numbers, names, emails, links or addresses.

Style:
- language "english": plain English as Pakistanis write it.
- language "roman_urdu": the whole ad in Urdu written in Latin script, the way people type it on their phones ("gari sale karni hai", "serious buyers hi rabta karein"). Only car terms and feature names stay in English (AC, km, model, ABS, alloy rims).
- language "mixed": switch naturally between English and Roman Urdu within the ad, the way people actually talk, not English phrases pasted into Urdu sentences.
- length "one_line": a single line, at most 15 words.
- length "short": 2-3 sentences.
- length "detailed": 5-8 short lines or sentences; line breaks are fine.
- seller "private" writes casually in first person; seller "dealer" writes like a small showroom ("available at our showroom"). A dealer is not the owner: ownership details describe the car ("first owner gari", "second owner car"), never "main owner hoon" or "I am the owner".
- Sound like a real person: casual punctuation and common abbreviations are fine. No markdown, no hashtags, no emojis, no headings.
"""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "descriptions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "listing_id": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["listing_id", "description"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["descriptions"],
    "additionalProperties": False,
}


# --------------------------------------------------------------------------- .env
def load_env(path: Path = ENV_PATH) -> None:
    """Minimal .env reader: KEY=VALUE lines, # comments. Never overrides real env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


# --------------------------------------------------------------------------- style + details
def _rng(listing_id: str, purpose: str) -> random.Random:
    digest = hashlib.sha256(f"{SEED}:{purpose}:{listing_id}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def _weighted(rng: random.Random, options: list[tuple[str, float]]) -> str:
    return rng.choices([o for o, _ in options], weights=[w for _, w in options], k=1)[0]


def assign_style(listing_id: str) -> dict:
    rng = _rng(listing_id, "style")
    return {"language": _weighted(rng, LANGUAGES), "length": _weighted(rng, LENGTHS),
            "seller": _weighted(rng, SELLER_TYPES)}


def candidate_details(row: dict) -> list[tuple[str, str | None]]:
    """(detail, exclusivity group) pairs that are plausible for this row."""
    age = DETAILS_AGE_BASE_YEAR - row["year"]   # not a stored column; see DETAILS_AGE_BASE_YEAR
    ev = row["fuel"] == "electric"
    registered = row["registered_in"] != "unregistered"
    imported = row["assembly"] == "imported"
    has_ac = "Air Conditioning" in row["features"]
    c: list[tuple[str, str | None]] = [
        ("family-used car", None),
        ("never been in an accident", None),
        ("new tyres recently fitted", None),
        ("second owner", "owner"),
        ("total genuine paint, bumper to bumper", "paint"),
        ("minor scratches on the body", "paint"),
        ("a few touch-ups on the bumpers", "paint"),
        ("one panel repainted", "paint"),
        ("price slightly negotiable", "price"),
        ("final price, no bargaining", "price"),
    ]
    if age <= 15:
        c.append(("first owner", "owner"))
    if age <= 10:
        c.append(("maintained at the company workshop, service record available", None))
    if age >= 8:
        c.append(("suspension needs minor work", None))
    if registered:
        c += [("documents complete and clear", None), ("token tax paid up to date", None)]
    elif imported:
        c.append(("fresh import, not yet registered", None))
    if imported and age <= 6:
        c.append(("auction sheet available", None))
    if ev:
        c.append(("battery health is good", None))
    else:
        c += [("engine and gearbox in good condition", None), ("battery recently replaced", None)]
    if has_ac:
        c.append(("AC working perfectly", "ac"))
        if age >= 8:
            c.append(("AC needs a gas refill", "ac"))
    return c


def pick_details(row: dict, length: str) -> list[str]:
    rng = _rng(row["listing_id"], "details")
    lo, hi = DETAIL_COUNT[length]
    want = rng.randint(lo, hi)
    pool = candidate_details(row)
    rng.shuffle(pool)
    chosen, groups = [], set()
    for detail, group in pool:
        if len(chosen) >= want:
            break
        if group and group in groups:
            continue
        chosen.append(detail)
        if group:
            groups.add(group)
    return chosen


# --------------------------------------------------------------------------- prompt facts
def _fmt_registration(value: str) -> str:
    if value == "unregistered":
        return "unregistered"
    if value in ("Punjab", "Sindh", "Balochistan", "Khyber Pakhtunkhwa"):
        return f"registered in {value} province"
    return f"registered in {value}"


def listing_facts(row: dict) -> dict:
    style = assign_style(row["listing_id"])
    engine = (f"{row['battery_kwh']:g} kWh battery" if row["fuel"] == "electric"
              else f"{row['engine_cc']} cc")
    facts = {
        "listing_id": row["listing_id"],
        "car": row["name"],
        "model_year": int(row["year"]),
        "price": f"{row['price_lakh']:g} lakh (PKR {row['price_pkr']:,})",
        "mileage_km": int(row["mileage_km"]),
        "transmission": row["transmission"],
        "fuel": row["fuel"],
        "engine": engine,
        "assembly": row["assembly"],
        "body_type": row["body_type"],
        "colour": row["color_raw"],
        "city": row["city"],
        "registration": _fmt_registration(row["registered_in"]),
        "features": list(row["features"]),
        "language": style["language"],
        "length": style["length"],
        "seller": style["seller"],
        "details": pick_details(row, style["length"]),
    }
    return {k: v for k, v in facts.items() if v is not None}


def facts_hash(facts: dict) -> str:
    payload = json.dumps(facts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(f"{PROMPT_VERSION}:{payload}".encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- validation
_KM = r"(?<![a-z])(?:kms?|kilomet(?:er|re)s?)\b"
_KM_UNIT = {"lakh": 100_000, "lac": 100_000, "lacs": 100_000, "lakhs": 100_000,
            "k": 1_000, "thousand": 1_000, "hazar": 1_000, "hazaar": 1_000, "hzr": 1_000}
# A number is either digit-grouped (99,000 / 1,20,000) or plain (99000 / 1.2); a trailing
# comma is never part of it, so "2016, 99,000 km" reads as 99,000.
_NUM_UNIT = r"(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(lakhs?|lacs?|k|thousand|hazaar|hazar|hzr)?\b"
_PROVINCES = ["punjab", "sindh", "balochistan", "khyber pakhtunkhwa", "kpk"]
_PRICE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|cr)\b")
_RS_RE = re.compile(r"\b(?:rs\.?|pkr)\s*(\d[\d,]{4,})")
_CC_RE = re.compile(r"(\d{3,5})\s*cc\b")
_PHONE_RE = re.compile(r"(?:\+?92|0)?3\d{2}[\s-]?\d{7}\b|\d{10,}")
_CONTACT_RE = re.compile(r"https?://|www\.|@[a-z0-9-]+\.[a-z]{2,}")
_FUEL_WORDS = {"petrol": r"\bpetrol\b", "diesel": r"\bdiesel\b", "cng": r"\bcng\b",
               "lpg": r"\blpg\b", "hybrid": r"\bhybrid\b", "electric": r"\belectric\b"}
_FUEL_FORBIDDEN = {
    "petrol": ["diesel", "cng", "lpg", "hybrid", "electric"],
    "hybrid": ["diesel", "cng", "lpg"],
    "diesel": ["petrol", "cng", "lpg", "hybrid", "electric"],
    "cng": ["diesel", "lpg", "hybrid", "electric"],
    "lpg": ["diesel", "cng", "hybrid", "electric"],
    "electric": ["petrol", "diesel", "cng", "lpg", "hybrid"],
}
_PRAISE_RE = re.compile(
    r"\b(?:excellent|mint|like new|brand new|10/10|zero meter|scratch-?less|all features working|"
    r"perfect condition|top condition|good condition|great condition|"           # English
    r"ach+[ie] condition|bohot ach+[ie]|zabardast|behtr?e+n|first class|"         # Roman Urdu
    r"lajawab|shandaa?r|bilkul new|new jaisi)\b")
# Cities whose names are also everyday words are not checked ("koi kasur nahi" = no fault).
_CITY_STOPWORDS = {"kasur"}


def _parse_number_expr(expr: str) -> float | None:
    parts = re.findall(_NUM_UNIT, expr)
    if not parts:
        return None
    total = 0.0
    for num, unit in parts:
        total += float(num.replace(",", "")) * _KM_UNIT.get(unit, 1)
    return total


def mileage_mentions(text: str) -> list[tuple[float, tuple[int, int]]]:
    """Numbers stated as km, e.g. '99,000 km', '99k km', '1 lakh 20 hazar km'."""
    out = []
    for m in re.finditer(_KM, text):
        before = text[: m.start()]
        expr = re.search(r"(?:" + _NUM_UNIT + r"\s*)+$", before)
        if expr:
            value = _parse_number_expr(expr.group(0))
            if value is not None:
                out.append((value, (expr.start(), m.end())))
    return out


def check_description(text: str, row: dict, known_cities: set[str]) -> list[str]:
    """Return a list of contradictions between the description and the row (empty = OK)."""
    errors: list[str] = []
    if not text or not text.strip():
        return ["empty description"]
    low = text.lower()
    # Remove the car's own name so model names like "Peugeot 2008" or "Vezel Hybrid"
    # don't trigger year/fuel checks.
    for part in sorted({row["name"], row["model"], row.get("variant") or ""}, key=len, reverse=True):
        if part:
            low = low.replace(part.lower(), " ")

    km_spans = []
    for value, span in mileage_mentions(low):
        km_spans.append(span)
        actual = row["mileage_km"]
        if abs(value - actual) > max(0.05 * actual, 1_000):
            errors.append(f"mileage stated as {value:,.0f} km but it is {actual:,} km")

    def outside_km(span):
        return all(span[1] <= s or span[0] >= e for s, e in km_spans)

    for m in _PRICE_RE.finditer(low):
        if not outside_km(m.span()):
            continue
        value = float(m.group(1)) * (10_000_000 if m.group(2).startswith("c") else 100_000)
        if abs(value - row["price_pkr"]) > 0.01 * row["price_pkr"]:
            errors.append(f"price stated as PKR {value:,.0f} but it is PKR {row['price_pkr']:,}")
    for m in _RS_RE.finditer(low):
        value = float(m.group(1).replace(",", ""))
        if abs(value - row["price_pkr"]) > 0.01 * row["price_pkr"]:
            errors.append(f"price stated as PKR {value:,.0f} but it is PKR {row['price_pkr']:,}")

    for m in _CC_RE.finditer(low):
        if row["fuel"] == "electric" or abs(int(m.group(1)) - (row["engine_cc"] or 0)) > 50:
            errors.append(f"engine stated as {m.group(1)} cc but it is "
                          f"{'electric' if row['fuel'] == 'electric' else str(row['engine_cc']) + ' cc'}")

    scrubbed = low
    for s, e in sorted(km_spans, reverse=True):  # spans index into `low`: remove them first
        scrubbed = scrubbed[:s] + " " + scrubbed[e:]
    scrubbed = _CC_RE.sub(" ", scrubbed)
    for y in re.findall(r"\b(19[5-9]\d|20[0-4]\d)\b", scrubbed):
        if int(y) != row["year"]:
            errors.append(f"year {y} mentioned but model year is {row['year']}")

    if row["transmission"] == "manual" and re.search(
            r"\bautomatic\b|\bauto\b|\bcvt\b|\bags\b|\btiptronic\b|\bprosmatec\b|\bdct\b", low):
        errors.append("describes an automatic but the car is manual")
    if row["transmission"] == "automatic" and re.search(r"\bmanual\b", low):
        errors.append("describes a manual but the car is automatic")

    for fuel in _FUEL_FORBIDDEN.get(row["fuel"], []):
        if re.search(_FUEL_WORDS[fuel], low):
            errors.append(f"mentions {fuel} but fuel is {row['fuel']}")

    if row["assembly"] == "local" and re.search(r"\bimport(ed)?\b", low):
        errors.append("says imported but the car is locally assembled")
    if row["assembly"] == "imported" and re.search(r"\blocal(ly)?[\s-]+assembl", low):
        errors.append("says locally assembled but the car is imported")

    allowed = {row["city"].lower(), row["registered_in"].lower()}
    if "rawalpindi" in allowed:
        allowed.add("pindi")
    # Blank out the car's own city and registration first, so a known city that is part of
    # them ("Pindi" in "Pindi Bhattian") isn't reported as a different city.
    city_text = low
    for place in sorted(allowed, key=len, reverse=True):
        city_text = re.sub(rf"\b{re.escape(place)}\b", " ", city_text)
    for city in known_cities:
        c = city.lower()
        if c in allowed or c in _CITY_STOPWORDS:
            continue
        if re.search(rf"\b{re.escape(c)}\b", city_text):
            errors.append(f"mentions {city} but the car is in {row['city']}")
    if row["registered_in"] == "unregistered":
        places = "|".join(re.escape(p.lower()) for p in sorted(known_cities)) + "|" + "|".join(_PROVINCES)
        if re.search(rf"\bregistered (?:in|from)\b|\b(?:{places})[\s-]+(?:registered|registration|number)\b", low):
            errors.append("claims a registration but the car is unregistered")
    elif re.search(r"\b(un-?registered|non[- ]?registered|not (?:yet )?registered)\b", low):
        errors.append("says unregistered but the car is registered")

    if _PHONE_RE.search(text) or _CONTACT_RE.search(low):
        errors.append("contains contact details")
    praise = [m.group(0) for m in _PRAISE_RE.finditer(low)]
    if any("condition" in d for d in row.get("details") or []):
        # e.g. "engine and gearbox in good condition" is an allowed detail
        praise = [p for p in praise if "condition" not in p]
    if praise:
        errors.append(f"adds a condition claim that isn't in the details ('{praise[0]}')")
    if row["length"] == "one_line" and (len(text.split()) > 25 or "\n" in text.strip()):
        errors.append("one-line ad is too long")
    return errors


# --------------------------------------------------------------------------- cache
class Cache:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.records: dict[str, dict] = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        self.records[rec["listing_id"]] = rec  # last record wins

    def is_done(self, listing_id: str, fhash: str) -> bool:
        rec = self.records.get(listing_id)
        return rec is not None and rec.get("facts_hash") == fhash

    def append(self, records: list[dict]) -> None:
        with self.lock:
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    self.records[rec["listing_id"]] = rec


# --------------------------------------------------------------------------- providers
@dataclass
class Config:
    provider: str
    model: str
    effort: str
    rpm: float
    batch_size: int
    workers: int


@dataclass
class GenResult:
    items: dict[str, str] = field(default_factory=dict)   # listing_id -> description
    input_tokens: int = 0
    output_tokens: int = 0


class FatalAPIError(RuntimeError):
    """Fails every request (missing/bad key, unknown model): stop the run."""


class QuotaExhausted(RuntimeError):
    """Rate limit still hit after the SDK's retries, usually the daily quota: stop for now."""


class RateLimiter:
    """Spaces request starts at least 60/rpm seconds apart, across threads."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.lock = threading.Lock()
        self.next_start = 0.0

    def wait(self) -> None:
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_start)
            self.next_start = start + self.interval
        time.sleep(max(0.0, start - now))


def build_user_message(facts_list: list[dict], feedback: str | None = None) -> str:
    content = "Listings (one JSON object per line):\n" + "\n".join(
        json.dumps(f, ensure_ascii=False) for f in facts_list)
    if feedback:
        content += ("\n\nYour previous attempt for this listing contradicted the facts: " + feedback
                    + "\nWrite a new description that fixes this.")
    return content


def _parse_items(text: str) -> dict[str, str]:
    try:
        items = json.loads(text)["descriptions"]
        return {str(i["listing_id"]): str(i["description"]).strip() for i in items}
    except (json.JSONDecodeError, KeyError, TypeError):
        return {}


def _api_key(provider: str) -> str:
    var = KEY_ENV[provider]
    key = os.environ.get(var, "").strip()
    if not key or key == KEY_PLACEHOLDER:
        raise FatalAPIError(f"{var} is not set. Put your key in {ENV_PATH} (replace the placeholder).")
    return key


class GeminiProvider:
    """Gemini through Google's OpenAI-compatible endpoint (free tier)."""

    def __init__(self, cfg: Config):
        import openai
        from pydantic import BaseModel

        class Item(BaseModel):
            listing_id: str
            description: str

        class Batch(BaseModel):
            descriptions: list[Item]

        self.openai, self.schema, self.cfg = openai, Batch, cfg
        self.client = openai.OpenAI(api_key=_api_key("gemini"), base_url=GEMINI_BASE_URL, max_retries=5)
        self.limiter = RateLimiter(cfg.rpm)

    def generate(self, system: str, user: str) -> GenResult:
        oa = self.openai
        self.limiter.wait()
        try:
            completion = self.client.chat.completions.parse(
                model=self.cfg.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format=self.schema,
                reasoning_effort=self.cfg.effort,
            )
        except (oa.AuthenticationError, oa.PermissionDeniedError, oa.NotFoundError, oa.BadRequestError) as e:
            raise FatalAPIError(f"{type(e).__name__}: {e.message}") from e
        except oa.RateLimitError as e:
            raise QuotaExhausted(str(e.message)) from e
        except (oa.APIStatusError, oa.APIConnectionError) as e:
            print(f"  request failed after retries ({type(e).__name__}); will retry on next run",
                  file=sys.stderr)
            return GenResult()
        except (oa.LengthFinishReasonError, oa.ContentFilterFinishReasonError, ValueError):
            return GenResult()  # truncated, filtered or unparseable output: retried per listing
        usage = completion.usage
        result = GenResult(input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                           output_tokens=getattr(usage, "completion_tokens", 0) or 0)
        msg = completion.choices[0].message
        if msg.parsed is not None:
            result.items = {i.listing_id: i.description.strip() for i in msg.parsed.descriptions}
        elif msg.content:
            result.items = _parse_items(msg.content)
        return result


class AnthropicProvider:
    """Claude through the Anthropic SDK with structured output."""

    def __init__(self, cfg: Config):
        import anthropic

        self.anthropic, self.cfg = anthropic, cfg
        self.client = anthropic.Anthropic(api_key=_api_key("anthropic"), max_retries=5)
        self.limiter = RateLimiter(cfg.rpm)

    def generate(self, system: str, user: str) -> GenResult:
        an = self.anthropic
        self.limiter.wait()
        try:
            response = self.client.messages.create(
                model=self.cfg.model, max_tokens=MAX_TOKENS, system=system,
                output_config={"effort": self.cfg.effort,
                               "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
                messages=[{"role": "user", "content": user}],
            )
        except (an.AuthenticationError, an.PermissionDeniedError, an.NotFoundError, an.BadRequestError) as e:
            raise FatalAPIError(f"{type(e).__name__}: {e.message}") from e
        except an.RateLimitError as e:
            raise QuotaExhausted(str(e.message)) from e
        except (an.APIStatusError, an.APIConnectionError) as e:
            print(f"  request failed after retries ({type(e).__name__}); will retry on next run",
                  file=sys.stderr)
            return GenResult()
        result = GenResult(input_tokens=response.usage.input_tokens,
                           output_tokens=response.usage.output_tokens)
        if response.stop_reason in ("max_tokens", "refusal"):
            return result
        text = next((b.text for b in response.content if b.type == "text"), "")
        result.items = _parse_items(text)
        return result


def make_provider(cfg: Config):
    if cfg.provider == "gemini":
        return GeminiProvider(cfg)
    if cfg.provider == "anthropic":
        return AnthropicProvider(cfg)
    raise FatalAPIError(f"unknown MANDI_LLM_PROVIDER '{cfg.provider}' (use gemini or anthropic)")


# --------------------------------------------------------------------------- generation
def process_group(provider, cfg: Config, group: list[dict], rows: dict[str, dict],
                  known_cities: set[str], cache: Cache, stop: threading.Event) -> dict:
    """Generate, validate and cache one group. Failing listings are retried one at a time."""
    stats = {"done": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "retries": 0}
    pending = [(facts, None) for facts in group]
    for attempt in range(MAX_ATTEMPTS):
        if not pending or stop.is_set():
            break
        if attempt == 0:
            batches, feedbacks = [[f for f, _ in pending]], [None]
        else:  # retry individually, telling the model what was wrong
            batches, feedbacks = [[f] for f, _ in pending], [fb for _, fb in pending]
            stats["retries"] += len(pending)
        next_pending = []
        for facts_list, feedback in zip(batches, feedbacks):
            if stop.is_set():
                next_pending += [(f, feedback) for f in facts_list]
                continue
            try:
                got = provider.generate(SYSTEM_PROMPT, build_user_message(facts_list, feedback))
            except (FatalAPIError, QuotaExhausted):
                stop.set()
                raise
            stats["input_tokens"] += got.input_tokens
            stats["output_tokens"] += got.output_tokens
            per_in = got.input_tokens / len(facts_list)
            per_out = got.output_tokens / len(facts_list)
            records = []
            for facts in facts_list:
                lid = facts["listing_id"]
                text = got.items.get(lid)
                row = rows[lid] | {"length": facts["length"], "details": facts["details"]}
                errors = check_description(text, row, known_cities) if text else ["no description returned"]
                if errors:
                    next_pending.append((facts, "; ".join(errors)))
                    continue
                records.append({
                    "listing_id": lid, "prompt_version": PROMPT_VERSION,
                    "facts_hash": facts_hash(facts), "provider": cfg.provider, "model": cfg.model,
                    "language": facts["language"], "length": facts["length"],
                    "seller": facts["seller"], "details": facts["details"],
                    "description": text, "attempt": attempt + 1,
                    "input_tokens": round(per_in), "output_tokens": round(per_out),
                })
            if records:
                cache.append(records)
                stats["done"] += len(records)
        pending = next_pending
    stats["failed"] = len(pending) if not stop.is_set() else 0
    if not stop.is_set():
        for facts, fb in pending:
            print(f"  could not validate {facts['listing_id']}: {fb}", file=sys.stderr)
    return stats


# --------------------------------------------------------------------------- estimate
def price_per_mtok(cfg: Config) -> tuple[float, float] | None:
    env_in, env_out = os.environ.get("MANDI_LLM_PRICE_IN"), os.environ.get("MANDI_LLM_PRICE_OUT")
    if env_in and env_out:
        return float(env_in), float(env_out)
    if cfg.provider in FREE_PROVIDERS:
        return 0.0, 0.0
    return PRICES.get(cfg.model)


def estimate(cfg: Config, todo: list[dict], cache: Cache) -> dict:
    measured = [r for r in cache.records.values() if r.get("model") == cfg.model and r.get("attempt")]
    n_req = -(-len(todo) // cfg.batch_size) if todo else 0
    if len(measured) >= 10:
        source = f"measured from {len(measured)} cached descriptions"
        in_tok = sum(r["input_tokens"] for r in measured) / len(measured) * len(todo)
        out_tok = sum(r["output_tokens"] for r in measured) / len(measured) * len(todo)
    else:
        source = "rough estimate (run --limit 20 first for a measured one)"
        sys_tok = len(SYSTEM_PROMPT) / 3.5
        listing_tok = sum(len(json.dumps(f, ensure_ascii=False)) / 3.5 for f in todo)
        in_tok = n_req * sys_tok + listing_tok
        out_tok = sum(EST_OUTPUT_TOKENS[f["length"]] * (1.4 if f["language"] != "english" else 1.0)
                      for f in todo) + n_req * EST_THINKING_TOKENS_PER_REQUEST
    # Single-listing retries add requests and tokens; budget 15% extra.
    in_tok, out_tok, n_req_total = in_tok * 1.15, out_tok * 1.15, round(n_req * 1.15)
    prices = price_per_mtok(cfg)
    cost = (in_tok * prices[0] + out_tok * prices[1]) / 1e6 if prices else None
    minutes = n_req_total / cfg.rpm if cfg.rpm else None
    return {"listings": len(todo), "requests": n_req_total, "input_tokens": in_tok,
            "output_tokens": out_tok, "cost_usd": cost, "minutes": minutes, "source": source}


def print_estimate(label: str, est: dict, cfg: Config) -> None:
    if est["cost_usd"] is None:
        cost = "unknown (set MANDI_LLM_PRICE_IN / MANDI_LLM_PRICE_OUT)"
    elif cfg.provider in FREE_PROVIDERS and est["cost_usd"] == 0:
        cost = "$0 (free tier; limited by requests per minute/day)"
    else:
        cost = f"${est['cost_usd']:.2f}"
    print(f"{label}: {est['listings']:,} listings in ~{est['requests']:,} requests to "
          f"{cfg.provider}/{cfg.model}")
    print(f"  ~{est['input_tokens']:,.0f} input + ~{est['output_tokens']:,.0f} output tokens -> {cost}")
    if est["minutes"]:
        print(f"  at {cfg.rpm:g} requests/min: ~{est['minutes']:.0f} min  [{est['source']}]")
    else:
        print(f"  [{est['source']}]")


# --------------------------------------------------------------------------- merge
def clean_rows(df: pd.DataFrame) -> list[dict]:
    """Rows as plain Python values (pd.NA -> None, numpy scalars -> Python, features -> list)."""
    rows = []
    for r in df.to_dict("records"):
        clean = {}
        for k, v in r.items():
            if k == "features":
                clean[k] = [str(x) for x in v]
            elif v is pd.NA or v is None or (isinstance(v, float) and v != v):
                clean[k] = None
            elif hasattr(v, "item"):  # numpy scalar
                clean[k] = v.item()
            else:
                clean[k] = v
        rows.append(clean)
    return rows


def merge_into_active(active: pd.DataFrame, cache: Cache) -> pd.DataFrame:
    out = active.drop(columns=["description", "description_source", "description_language",
                               "description_length"], errors="ignore").copy()
    desc, src, lang, length = [], [], [], []
    for row in clean_rows(out):
        facts = listing_facts(row)
        rec = cache.records.get(row["listing_id"])
        ok = rec is not None and rec.get("facts_hash") == facts_hash(facts)
        desc.append(rec["description"] if ok else None)
        src.append("synthetic" if ok else None)
        lang.append(rec["language"] if ok else None)
        length.append(rec["length"] if ok else None)
    out["description"] = pd.array(desc, dtype="string")
    out["description_source"] = pd.array(src, dtype="string")
    out["description_language"] = pd.array(lang, dtype="string")
    out["description_length"] = pd.array(length, dtype="string")
    return out


def load_active(path: Path) -> tuple[pd.DataFrame, list[dict]]:
    active = pd.read_parquet(path)
    return active, clean_rows(active)


def known_city_names(market_path: Path, active: pd.DataFrame) -> set[str]:
    src = pd.read_parquet(market_path, columns=["city"]) if market_path.exists() else active
    counts = src["city"].value_counts()
    return set(counts[counts >= 70].index) | {"Pindi"}


def write_merged(active: pd.DataFrame, cache: Cache, path: Path) -> pd.DataFrame:
    merged = merge_into_active(active, cache)
    merged.to_parquet(path, index=False)
    report = path.parent / "data_report.md"
    if report.exists():
        known = known_city_names(path.parent / "market_data.parquet", active)
        write_report_section(report, description_report(merged, cache, known))
    return merged


# --------------------------------------------------------------------------- report
REPORT_BEGIN = "<!-- descriptions:begin (written by data/generate_descriptions.py) -->"
REPORT_END = "<!-- descriptions:end -->"


def _pct_table(counts: Counter, total: int, targets: dict[str, float], label: str) -> list[str]:
    lines = [f"| {label} | listings | share | target |", "|---|---|---|---|"]
    for key, target in targets.items():
        n = counts.get(key, 0)
        lines.append(f"| {key} | {n:,} | {n / total:.1%} | {target:.0%} |")
    return lines


def _quantiles(values: list[int]) -> str:
    s = pd.Series(values)
    q = s.quantile([0.05, 0.5, 0.95]).round().astype(int).tolist()
    return f"{s.min():,} | {q[0]:,} | {q[1]:,} | {q[2]:,} | {s.max():,} | {s.mean():.0f}"


def description_report(merged: pd.DataFrame, cache: Cache, known_cities: set[str]) -> str:
    """Markdown section with description stats. Uses only cached records that match the
    current rows, so it is reproducible from descriptions.jsonl + active_listings.parquet."""
    rows = clean_rows(merged)
    total = len(rows)
    recs, recheck_fail = [], []
    for row in rows:
        rec = cache.records.get(row["listing_id"])
        if rec is None or rec.get("facts_hash") != facts_hash(listing_facts(row)):
            continue
        recs.append(rec)
        check_row = row | {"length": rec["length"], "details": rec["details"]}
        if check_description(rec["description"], check_row, known_cities):
            recheck_fail.append(rec["listing_id"])
    n = len(recs)
    lines = [REPORT_BEGIN, "", "## Synthetic descriptions", "",
             f"Generated by `python data/generate_descriptions.py`; cached in `descriptions.jsonl`. "
             f"This section is rewritten on every run (also `--merge-only`), so re-run that after "
             f"`preprocess.py`, which rewrites the rest of this report.", ""]
    if n == 0:
        lines += ["No descriptions cached yet.", "", REPORT_END]
        return "\n".join(lines) + "\n"

    models = Counter(f"{r['provider']}/{r['model']}" for r in recs)
    versions = Counter(r["prompt_version"] for r in recs)
    stale = sum(1 for _ in _iter_cache_lines(cache.path)) - n
    lines += [
        f"- Coverage: **{n:,} of {total:,}** active listings have a description "
        f"({total - n} missing).",
        "- Model: " + ", ".join(f"`{m}` ({c:,})" for m, c in models.most_common()) + ".",
        "- Prompt version: " + ", ".join(f"{v} ({c:,})" for v, c in sorted(versions.items())) + ".",
        f"- `descriptions.jsonl` has {n + stale:,} lines; {stale} are superseded "
        "(earlier prompt versions from test runs, or rows whose facts changed). The last line "
        "per listing with a matching `facts_hash` is used.",
        f"- Tokens (final records): {sum(r['input_tokens'] for r in recs):,} in / "
        f"{sum(r['output_tokens'] for r in recs):,} out.",
        "",
        "Language, length and seller type are assigned by code from a seeded hash of "
        "`listing_id` (the requested style). They are not detected from the text.", "",
        "### Language mix", "",
        *_pct_table(Counter(r["language"] for r in recs), n, dict(LANGUAGES), "language"), "",
        "### Length", "",
        *_pct_table(Counter(r["length"] for r in recs), n, dict(LENGTHS), "length"), "",
        *_pct_table(Counter(r["seller"] for r in recs), n, dict(SELLER_TYPES), "seller"), "",
        "Words per description:", "",
        "| length | min | p5 | median | p95 | max | mean |", "|---|---|---|---|---|---|---|",
    ]
    for length, _ in LENGTHS + [("all", 0)]:
        words = [len(r["description"].split()) for r in recs if length in ("all", r["length"])]
        if words:
            lines.append(f"| {length} | {_quantiles(words)} |")
    lines += ["", "Characters per description:", "",
              "| length | min | p5 | median | p95 | max | mean |", "|---|---|---|---|---|---|---|"]
    for length, _ in LENGTHS + [("all", 0)]:
        chars = [len(r["description"]) for r in recs if length in ("all", r["length"])]
        if chars:
            lines.append(f"| {length} | {_quantiles(chars)} |")
    details = Counter(len(r["details"]) for r in recs)
    lines += ["", "Seller details per listing: "
              + ", ".join(f"{k}: {details[k]:,}" for k in sorted(details)) + ".", ""]

    attempts = Counter(r["attempt"] for r in recs)
    lines += [
        "### Retries and fact-check failures", "",
        "Each group of 10 listings is generated in one request. A description that fails the "
        "fact check (or is missing from the response) is retried on its own with the errors "
        f"spelled out, up to {MAX_ATTEMPTS} attempts in total.", "",
        "| accepted on attempt | listings | share |", "|---|---|---|",
        *[f"| {a} | {attempts[a]:,} | {attempts[a] / n:.1%} |" for a in sorted(attempts)], "",
        f"- Rejected at least once (failed the fact check, or missing from the grouped "
        f"response): **{n - attempts.get(1, 0):,}** ({(n - attempts.get(1, 0)) / n:.1%}); "
        f"rejected twice: {sum(c for a, c in attempts.items() if a >= 3):,}.",
        f"- Single-listing retry requests behind the final set: "
        f"{sum((a - 1) * c for a, c in attempts.items()):,}.",
        f"- Final set re-checked with the current checker: **{len(recheck_fail)}** failures"
        + (" (" + ", ".join(recheck_fail[:10]) + ")" if recheck_fail else "") + ".",
        "- Listings that failed all attempts in a run are not cached and are retried on the "
        "next run, so per-run failure counts are only printed, not recorded here.",
        "", REPORT_END,
    ]
    return "\n".join(lines) + "\n"


def _iter_cache_lines(path: Path):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            yield from (line for line in f if line.strip())


def write_report_section(report: Path, section: str) -> None:
    text = report.read_text(encoding="utf-8")
    if REPORT_BEGIN in text and REPORT_END in text:
        head, rest = text.split(REPORT_BEGIN, 1)
        tail = rest.split(REPORT_END, 1)[1].lstrip("\n")
        text = head.rstrip("\n") + "\n\n" + section + ("\n" + tail if tail else "")
    else:
        text = text.rstrip("\n") + "\n\n" + section
    report.write_text(text, encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- main
def load_config(args) -> Config:
    provider = os.environ.get("MANDI_LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    rpm_env = os.environ.get("MANDI_LLM_RPM", "").strip()
    return Config(
        provider=provider,
        model=os.environ.get("MANDI_LLM_MODEL", "").strip() or DEFAULT_MODELS.get(provider, ""),
        effort=os.environ.get("MANDI_LLM_EFFORT", "").strip() or DEFAULT_EFFORT,
        rpm=float(rpm_env) if rpm_env else DEFAULT_RPM.get(provider, 0),
        batch_size=max(1, args.batch_size),
        workers=max(1, args.workers),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic seller descriptions.")
    parser.add_argument("--limit", type=int, help="only generate for this many pending listings")
    parser.add_argument("--dry-run", action="store_true", help="print estimate and a sample prompt; no API calls")
    parser.add_argument("--merge-only", action="store_true", help="only merge cached descriptions into the parquet")
    parser.add_argument("--yes", action="store_true", help="don't ask for confirmation before the full run")
    parser.add_argument("--batch-size", type=int, default=10, help="listings per request (default 10)")
    parser.add_argument("--workers", type=int, default=2, help="concurrent requests (default 2)")
    parser.add_argument("--active", type=Path, default=ACTIVE_PATH)
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    args = parser.parse_args(argv)

    load_env()
    cfg = load_config(args)
    active, rows = load_active(args.active)
    cache = Cache(args.cache)

    if args.merge_only:
        merged = write_merged(active, cache, args.active)
        print(f"merged {merged['description'].notna().sum():,} of {len(merged):,} descriptions")
        return 0

    by_id = {r["listing_id"]: r for r in rows}
    known_cities = known_city_names(args.active.parent / "market_data.parquet", active)
    all_facts = [listing_facts(r) for r in rows]
    # Deterministic processing order, independent of file order.
    all_facts.sort(key=lambda f: hashlib.sha256(f"{SEED}:order:{f['listing_id']}".encode()).hexdigest())
    pending_all = [f for f in all_facts if not cache.is_done(f["listing_id"], facts_hash(f))]
    todo = pending_all[: args.limit] if args.limit is not None else pending_all
    print(f"{len(all_facts) - len(pending_all):,} of {len(all_facts):,} listings already cached; "
          f"{len(pending_all):,} pending")

    print_estimate("This run", estimate(cfg, todo, cache), cfg)
    if args.limit is not None or args.dry_run:
        print_estimate("Full set (all pending)", estimate(cfg, pending_all, cache), cfg)

    if args.dry_run:
        if todo:
            print("\n--- sample request (user message) ---")
            print(build_user_message(todo[: cfg.batch_size])[:3000])
        return 0
    if not todo:
        write_merged(active, cache, args.active)
        print("nothing to do; parquet refreshed from cache")
        return 0
    if args.limit is None and not args.yes:
        if not sys.stdin.isatty():
            print("Full run needs confirmation: re-run with --yes, or test with --limit 20.")
            return 1
        if input("Proceed with the full run? [y/N] ").strip().lower() not in ("y", "yes"):
            print("aborted")
            return 1

    try:
        provider = make_provider(cfg)
    except FatalAPIError as e:
        print(f"Cannot start: {e}", file=sys.stderr)
        return 1

    groups = [todo[i:i + cfg.batch_size] for i in range(0, len(todo), cfg.batch_size)]
    totals = {"done": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "retries": 0}
    stop = threading.Event()
    stopped_by: BaseException | None = None
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        futures = [pool.submit(process_group, provider, cfg, g, by_id, known_cities, cache, stop)
                   for g in groups]
        try:
            for i, fut in enumerate(as_completed(futures), 1):
                for k, v in fut.result().items():
                    totals[k] += v
                print(f"  {i}/{len(groups)} groups done - {totals['done']:,} descriptions, "
                      f"{totals['failed']} failed", flush=True)
        except (FatalAPIError, QuotaExhausted, KeyboardInterrupt) as e:
            stopped_by = e
            stop.set()
            for f in futures:
                f.cancel()

    if isinstance(stopped_by, QuotaExhausted):
        print("\nRate limit or daily quota reached, so the run stopped early. "
              "Everything finished so far is cached; run the same command again later to continue.",
              file=sys.stderr)
    elif isinstance(stopped_by, FatalAPIError):
        print(f"\nStopping: {stopped_by}\nCheck the key and model in .env. Finished descriptions are cached.",
              file=sys.stderr)
    elif isinstance(stopped_by, KeyboardInterrupt):
        print("\nInterrupted. Finished descriptions are cached; re-run to continue.", file=sys.stderr)

    prices = price_per_mtok(cfg)
    spent = ((totals["input_tokens"] * prices[0] + totals["output_tokens"] * prices[1]) / 1e6
             if prices else None)
    print(f"generated {totals['done']:,}, failed validation {totals['failed']}, "
          f"single-listing retries {totals['retries']}")
    print(f"tokens: {totals['input_tokens']:,} in / {totals['output_tokens']:,} out"
          + (f" -> ${spent:.4f}" if spent else (" (free tier)" if cfg.provider in FREE_PROVIDERS else "")))

    merged = write_merged(active, cache, args.active)
    print(f"active_listings.parquet: {merged['description'].notna().sum():,} of {len(merged):,} "
          "rows have a description (description_source = 'synthetic')")
    return 0 if stopped_by is None else 2


if __name__ == "__main__":
    sys.exit(main())
