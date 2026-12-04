"""Market MCP server (read-only): snapshot listings, pricing comparables and price statistics.

Run:  python mcp_servers/market/server.py      (stdio; normally started by an MCP client)

Connects as mandi_readonly (migration 008), which cannot read eval labels such as
market_comparables.is_price_outlier. Every response carries data_as_of.
"""

import sys
from pathlib import Path
from typing import Annotated, Literal

import psycopg
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from db import config  # noqa: E402
from mcp_servers.common import DATA_AS_OF, READ, lakh, tool_errors  # noqa: E402

mcp = FastMCP(
    "market",
    instructions="Read-only access to the Mandi AI 2025 PakWheels market snapshot: "
                 "listings a buyer can browse, comparables for pricing, and price statistics. "
                 "These are snapshot rows, not live ads.",
)

MIN_COMPARABLES = 5   # get_comparables widens its search until it has at least this many

Make = Annotated[str, Field(min_length=1, max_length=40, description="Car make, e.g. 'Toyota'")]
Model = Annotated[str, Field(min_length=1, max_length=40, description="Car model, e.g. 'Corolla'")]
Year = Annotated[int, Field(ge=1950, le=config.PRICE_DATE_YEAR + 1)]
City = Annotated[str, Field(min_length=1, max_length=40, description="City where the car is for sale, e.g. 'Lahore'")]
Transmission = Literal["automatic", "manual"]
Fuel = Literal["petrol", "diesel", "hybrid", "electric", "cng", "lpg"]
PricePKR = Annotated[int, Field(ge=100_000, le=500_000_000, description="Price in PKR (1 lakh = 100,000)")]
BodyType = Annotated[str, Field(min_length=2, max_length=30,
                                description="Body type as in the data, e.g. 'Sedan', 'Hatchback', "
                                            "'SUV', 'Crossover', 'Compact SUV', 'Mini Van'")]
MileageMax = Annotated[int, Field(ge=0, le=1_000_000, description="Maximum odometer reading in km")]


def connect() -> psycopg.Connection:
    """A connection as the read-only role. Tests replace this to point at a test schema."""
    return psycopg.connect(config.readonly_database_url(), connect_timeout=5)


# --------------------------------------------------------------------------- search_listings
@mcp.tool(annotations=READ)
@tool_errors
def search_listings(
    make: Make | None = None,
    model: Model | None = None,
    year_min: Year | None = None,
    year_max: Year | None = None,
    price_max: PricePKR | None = None,
    city: City | None = None,
    transmission: Transmission | None = None,
    query: Annotated[str | None, Field(min_length=2, max_length=100,
                                       description="Optional keywords, e.g. 'sunroof' or 'first owner'")] = None,
    limit: Annotated[int, Field(ge=1, le=10)] = 10,
    price_min: PricePKR | None = None,
    body_type: BodyType | None = None,
    fuel: Fuel | None = None,
    mileage_max: MileageMax | None = None,
) -> dict:
    """Find snapshot listings that match a buyer's filters.

    Use this when a buyer wants to see actual cars for sale that fit their needs (budget,
    model, years, city, gearbox, body type, fuel, mileage). All filters are optional and
    combined with AND; make, model, city and body_type ignore case. `query` adds keyword
    (full-text) matching on the title and description. Results are cheapest first, or best
    keyword match first when `query` is set.

    Returns compact rows (id, title, make, model, variant, year, mileage, city,
    transmission, fuel, body type, price in PKR and lakh) plus total_matches. No
    description: these are rows from a 2025 snapshot, not live ads, and their descriptions
    are synthetic. Never present them as currently for sale. For pricing a car, use
    get_comparables or get_price_stats instead.
    """
    if year_min and year_max and year_min > year_max:
        raise ToolError("year_min must not be greater than year_max.")
    if price_min and price_max and price_min > price_max:
        raise ToolError("price_min must not be greater than price_max.")
    where, params = [], []
    for col, val in (("make", make), ("model", model), ("city", city), ("body_type", body_type)):
        if val:
            where.append(f"lower({col}) = lower(%s)")
            params.append(val.strip())
    for clause, val in (("year >= %s", year_min), ("year <= %s", year_max),
                        ("price_pkr >= %s", price_min), ("price_pkr <= %s", price_max),
                        ("transmission = %s", transmission), ("fuel = %s", fuel),
                        ("mileage_km <= %s", mileage_max)):
        if val is not None:
            where.append(clause)
            params.append(val)
    order = "price_pkr, id"
    if query:
        where.append("search_tsv @@ plainto_tsquery('simple', %s)")
        params.append(query)
        order = "ts_rank(search_tsv, plainto_tsquery('simple', %s)) DESC, price_pkr, id"
    cols = ("id", "title", "make", "model", "variant", "year", "mileage_km", "city",
            "transmission", "fuel", "body_type", "price_pkr")
    sql = (f"SELECT {', '.join(cols)}, count(*) OVER () FROM listings"
           + (" WHERE " + " AND ".join(where) if where else "")
           + f" ORDER BY {order} LIMIT %s")
    params += ([query] if query else []) + [limit]
    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return {
        "data_as_of": DATA_AS_OF,
        "total_matches": rows[0][len(cols)] if rows else 0,
        "listings": [dict(zip(cols, r)) | {"price_lakh": lakh(r[cols.index("price_pkr")])}
                     for r in rows],
    }


# --------------------------------------------------------------------------- get_comparables
def match_model(given: str, known: list[str]) -> str | None:
    """The known model name that `given` refers to, or None.

    An exact match (any case) always wins, so "Corolla Cross" stays the Corolla Cross.
    Otherwise the longest known name that `given` starts with, as whole words:
    "Hilux Revo" -> "Hilux", "Corolla Cross HEV Z" -> "Corolla Cross HEV".
    "Corollas" matches nothing.
    """
    g = " ".join(given.lower().split())
    by_lower = {k.lower(): k for k in known}
    if g in by_lower:
        return by_lower[g]
    prefixes = [k for lk, k in by_lower.items() if g.startswith(lk + " ")]
    return max(prefixes, key=len) if prefixes else None


@mcp.tool(annotations=READ)
@tool_errors
def get_comparables(
    make: Make,
    model: Model,
    year: Year,
    variant: Annotated[str | None, Field(min_length=1, max_length=60,
                                         description="Trim/variant, e.g. 'GLi' or 'Altis Grande'")] = None,
    mileage_km: Annotated[int | None, Field(ge=0, le=1_000_000)] = None,
    city: City | None = None,
    transmission: Transmission | None = None,
    limit: Annotated[int, Field(ge=1, le=10)] = 10,
) -> dict:
    """Get comparable listed cars, with their asking prices, for pricing one specific car.

    These are PakWheels ads from the 2025 snapshot: asking prices, not sale prices, and
    nothing about condition. Use this when pricing a car (a seller's car, or checking
    whether an ad's price is fair): it returns the most similar listed cars, matching
    variant first, then closest model year, then closest mileage. A variant matches when
    every word of it appears in the listing's variant ("GLi" matches "GLi Automatic 1.3
    VVTi"). If the model name isn't in the data but starts with one that is
    ("Hilux Revo"), the known model ("Hilux") is used. If fewer than 5 cars match, the
    search widens step by step: model year ±1, then ±2, then without the city filter,
    then without the variant filter. `widening_steps` lists every step applied, model
    and variant matching included; mention them when explaining a price, because wider
    comparables mean lower confidence. For a quick price range of a whole model, use
    get_price_stats.
    """
    applied: list[str] = []
    with connect() as conn:
        known = [r[0] for r in conn.execute(
            "SELECT DISTINCT model FROM market_comparables WHERE lower(make) = lower(%s)",
            (make.strip(),))]
        matched = match_model(model, known)
        if matched and matched.lower() != " ".join(model.lower().split()):
            applied.append(f"matched model '{model.strip()}' as '{matched}'")
        model = matched or model

        # Variant: whole-word match, so spellings like "GLi 1.3 VVTi" and
        # "GLi Automatic 1.3 VVTi" both count as GLi. A variant with no listings at all
        # (any year) is skipped rather than widened through every step for nothing.
        words = variant.lower().split() if variant else []
        variant_match = "string_to_array(lower(variant), ' ') @> %s::text[]"
        if words and not conn.execute(
                "SELECT 1 FROM market_comparables WHERE lower(make) = lower(%s) "
                f"AND lower(model) = lower(%s) AND {variant_match} LIMIT 1",
                (make.strip(), model.strip(), words)).fetchone():
            applied.append(f"no listings with variant '{variant.strip()}'; compared all variants")
            words = []

        # Each step: (years either side, keep the city filter?, keep the variant filter?, label).
        # Variant goes last: it moves the price more than a model year or the city does.
        steps = [(0, True, True, None), (1, True, True, "widened model year to ±1"),
                 (2, True, True, "widened model year to ±2")]
        if city:
            steps.append((2, False, True, "dropped the city filter"))
        if words:
            steps.append((2, False, False, "dropped the variant filter"))

        for window, use_city, use_variant, label in steps:
            if label:
                applied.append(label)
            where = ["lower(make) = lower(%s)", "lower(model) = lower(%s)", "year BETWEEN %s AND %s"]
            params: list = [make.strip(), model.strip(), year - window, year + window]
            if transmission:
                where.append("transmission = %s")
                params.append(transmission)
            if city and use_city:
                where.append("lower(city) = lower(%s)")
                params.append(city.strip())
            if words and use_variant:
                where.append(variant_match)
                params.append(words)
            order_terms, order_params = [], []
            if words and not use_variant:   # filter dropped: matching variants still first
                order_terms.append(f"coalesce({variant_match}, false) DESC")
                order_params.append(words)
            order_terms.append("abs(year - %s)")
            order_params.append(year)
            if mileage_km is not None:
                order_terms.append("abs(mileage_km - %s)")
                order_params.append(mileage_km)
            order = ", ".join(order_terms)
            # Columns are named one by one: this role can't read is_price_outlier, so
            # SELECT * would fail.
            rows = conn.execute(
                "SELECT id, variant, year, mileage_km, city, registered_in, transmission, "
                "price_pkr, count(*) OVER () FROM market_comparables "
                f"WHERE {' AND '.join(where)} ORDER BY {order}, id LIMIT %s",
                params + order_params + [limit]).fetchall()
            total = rows[0][8] if rows else 0
            if total >= MIN_COMPARABLES:
                break
    result = {
        "data_as_of": DATA_AS_OF,
        "widening_steps": applied,
        "total_matches": total,
        "comparables": [{"id": r[0], "variant": r[1], "year": r[2], "mileage_km": r[3],
                         "city": r[4], "registered_in": r[5], "transmission": r[6],
                         "price_pkr": r[7], "price_lakh": lakh(r[7])} for r in rows],
    }
    if total < MIN_COMPARABLES:
        result["note"] = (f"Only {total} comparable(s) found even after widening; "
                          "any price estimate from these is low confidence.")
    return result


# --------------------------------------------------------------------------- get_price_stats
@mcp.tool(annotations=READ)
@tool_errors
def get_price_stats(
    make: Make,
    model: Model,
    year_min: Year | None = None,
    year_max: Year | None = None,
    city: City | None = None,
) -> dict:
    """Summarise asking prices for a model in the 2025 snapshot: count, median, 25th and
    75th percentile price, and typical mileage.

    Use this for a quick price range of a model ("what were 2016-2018 Civics listed at in
    Karachi?") or to compare models. The p25-p75 range is where the middle half of the
    market sits. For pricing one specific car, use get_comparables instead.
    """
    # Step 1: reject impossible input early, with a message the model can act on.
    if year_min and year_max and year_min > year_max:
        raise ToolError("year_min must not be greater than year_max.")

    # Step 2: build the WHERE clause. Make and model are required; the year range and city
    # are optional. Values go in `params` and the SQL gets %s placeholders, so psycopg sends
    # them separately from the query text. That is what prevents SQL injection: a model name
    # like "Civic'; DROP TABLE users;--" is compared as plain text, never run as SQL.
    # lower(...) = lower(...) makes the match case-insensitive ("honda" finds "Honda").
    where = ["lower(make) = lower(%s)", "lower(model) = lower(%s)"]
    params: list = [make.strip(), model.strip()]
    if year_min is not None:
        where.append("year >= %s")
        params.append(year_min)
    if year_max is not None:
        where.append("year <= %s")
        params.append(year_max)
    if city:
        where.append("lower(city) = lower(%s)")
        params.append(city.strip())

    # Step 3: one query computes every statistic inside Postgres, so only one row comes
    # back instead of thousands of prices.
    # - count(*): how many cars matched. A small count means the numbers are shaky.
    # - percentile_cont(0.5) WITHIN GROUP (ORDER BY price_pkr): sort the matching prices
    #   and take the value halfway through: the median. Unlike the average, the median
    #   isn't dragged up by a few overpriced ads.
    # - percentile_cont(0.25) / (0.75): the values a quarter and three quarters of the way
    #   through the sorted prices (p25 and p75). Half the cars are priced between them.
    #   "cont" means continuous: if the exact point falls between two cars, Postgres
    #   interpolates between their prices.
    # - The median of mileage_km gives the "typical mileage" the same way.
    sql = f"""
        SELECT count(*),
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY price_pkr),
               percentile_cont(0.25) WITHIN GROUP (ORDER BY price_pkr),
               percentile_cont(0.75) WITHIN GROUP (ORDER BY price_pkr),
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY mileage_km)
        FROM market_comparables
        WHERE {' AND '.join(where)}"""

    # Step 4: run it. `with connect()` opens a connection as the read-only role and closes
    # it when the block ends, even if the query fails.
    with connect() as conn:
        count, median, p25, p75, mileage = conn.execute(sql, params).fetchone()

    # Step 5: no rows means nothing to summarise (the percentiles would all be NULL).
    # Say so plainly instead of returning empty numbers.
    if count == 0:
        raise ToolError(f"No 2025 market data for {make} {model} with these filters. "
                        "Check the spelling, or widen the years or drop the city.")

    # Step 6: shape the answer. percentile_cont returns fractional numbers, so round to
    # whole rupees and kilometres, and give prices in lakh too, the unit Pakistani buyers
    # and sellers use (1 lakh = 100,000 PKR).
    result = {
        "data_as_of": DATA_AS_OF,
        "filters": {"make": make, "model": model, "year_min": year_min, "year_max": year_max,
                    "city": city},
        "count": count,
        "median_pkr": round(median),
        "p25_pkr": round(p25),
        "p75_pkr": round(p75),
        "median_lakh": lakh(median),
        "p25_lakh": lakh(p25),
        "p75_lakh": lakh(p75),
        "typical_mileage_km": round(mileage),
    }
    # Step 7: warn when the sample is too small to trust, so the agent can lower its
    # confidence instead of quoting a median of two cars as "the market price".
    if count < MIN_COMPARABLES:
        result["note"] = f"Only {count} car(s) matched; treat these figures as low confidence."
    return result


# --------------------------------------------------------------------------- get_affordable_models
MIN_GROUP_LISTINGS = 5   # a model year with fewer listings has no trustworthy median
MAX_AFFORDABLE_MODELS = 15


@mcp.tool(annotations=READ)
@tool_errors
def get_affordable_models(
    budget_max_pkr: PricePKR,
    budget_min_pkr: PricePKR | None = None,
    city: City | None = None,
    transmission: Transmission | None = None,
    body_type: BodyType | None = None,
    fuel: Fuel | None = None,
    mileage_max: MileageMax | None = None,
    limit: Annotated[int, Field(ge=1, le=MAX_AFFORDABLE_MODELS)] = 10,
) -> dict:
    """List the car models a buyer can afford, with the newest model year that fits the budget.

    Use this when a buyer asks what to buy for a budget ("family car under 35 lakh"),
    before looking at individual listings. For each make + model in the 2025 snapshot it
    finds the newest model year whose median asking price is within the budget. Model
    years with fewer than 5 listings are ignored (too few to trust the median). Most
    listings first, because more listings mean a more reliable median.

    Returns per model: make, model, newest_affordable_year, median_pkr and median_lakh for
    that year, listing_count for that year, and has_knowledge_note (whether the knowledge
    base has a note on it; only those models have citable pros and cons).

    ------------------------------------------------------------------ YOU WRITE THIS
    (The text above is what the LLM sees as the tool description. This part is for you.
    Move it out of the docstring, or delete it, when you're done: FastMCP sends the whole
    docstring to the client.)

    Contract (tests/test_affordable_models.py checks every point):
    - Row filters, applied BEFORE grouping: city and body_type ignore case (lower(...) =
      lower(%s)); transmission and fuel are exact; mileage_max keeps mileage_km <= it.
    - Group by make, model, year. Drop groups with fewer than MIN_GROUP_LISTINGS rows
      (HAVING count(*) >= %s).
    - A group is affordable when budget_min_pkr <= median <= budget_max_pkr (no
      budget_min: no lower bound).
    - Per make + model keep only the affordable group with the NEWEST year.
    - has_knowledge_note: true when knowledge_chunks has a row with source_type =
      'car_note' and the same make and model (ignoring case).
    - Order: listing_count descending, then make, then model (so ties are deterministic).
      Then LIMIT.
    - median_pkr rounded to whole rupees (round(...) in Python); median_lakh = lakh(median).
    - Return {"data_as_of": DATA_AS_OF, "filters": {...every argument except limit...},
      "models": [...]}. Nothing affordable is not an error: return "models": [] and a
      "note" saying nothing fits and suggesting a higher budget or fewer filters.
    - budget_min_pkr > budget_max_pkr: raise ToolError with a short message.

    Hints:
    - One query with a CTE is enough:
        WITH groups AS (SELECT make, model, year, count(*) AS n,
                               percentile_cont(0.5) WITHIN GROUP (ORDER BY price_pkr) AS median
                        FROM market_comparables WHERE ... GROUP BY make, model, year
                        HAVING count(*) >= %s)
      then keep the affordable rows and pick the newest year per model, either with
        SELECT DISTINCT ON (make, model) ... ORDER BY make, model, year DESC
      or with row_number() OVER (PARTITION BY make, model ORDER BY year DESC) = 1.
      You can't filter on `median` in the same SELECT that computes it; filter in the
      next step of the CTE (or use HAVING with the percentile expression).
    - DISTINCT ON forces its own ORDER BY, so the final "most listings first" sort goes in
      an outer SELECT.
    - has_knowledge_note: EXISTS (SELECT 1 FROM knowledge_chunks k WHERE k.source_type =
      'car_note' AND lower(k.make) = lower(g.make) AND lower(k.model) = lower(g.model)).
    - Build `where`/`params` like get_price_stats does: %s placeholders only, never
      f-string a value into the SQL. Name columns explicitly: this server's role can't
      read market_comparables.is_price_outlier, so SELECT * fails.
    - The order of %s placeholders must match the order of params. Count them twice.
    """
    raise NotImplementedError("get_affordable_models: YOU WRITE THIS (see the docstring)")


if __name__ == "__main__":
    mcp.run()   # stdio transport
