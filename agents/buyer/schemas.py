"""Typed data that flows through the buyer graph.

    BuyerRequest   what the LLM extracts from the buyer's words (parse_request)
    Evidence       everything the MCP servers returned for this request (gather_evidence):
                   model price stats, snapshot listings and knowledge-base chunks, each with
                   an evidence id the answer cites: M1.. (stats), L1.. (listings), K1.. (knowledge)
    BuyerAnswer    the LLM's draft answer, citing evidence ids (compose_answer)
    Verification   what the deterministic checker found wrong with a draft (verify_grounding)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from db.config import PRICE_DATE_YEAR

Intent = Literal["recommend", "find_listings", "compare", "question"]
Priority = Literal["fuel_economy", "resale", "safety", "space", "low_maintenance",
                   "parts_availability", "comfort", "reliability"]
PRIORITIES: tuple[str, ...] = Priority.__args__
Fuel = Literal["petrol", "diesel", "hybrid", "electric", "cng", "lpg"]


# =========================================================================== request
class MakeModel(BaseModel):
    make: str = Field(description="Manufacturer, e.g. 'Toyota'. Fill it from an unambiguous "
                                  "model (Corolla -> Toyota, Civic -> Honda, Alto -> Suzuki).")
    model: str = Field(description="Model name only, e.g. 'Corolla', 'Civic', 'Wagon R'. "
                                   "No variant or year.")

    def label(self) -> str:
        return f"{self.make} {self.model}"


class BuyerRequest(BaseModel):
    """A buyer's request, as stated (or saved). Every filter is optional: None means the
    buyer didn't say, never "the LLM guessed". The Field descriptions go to the LLM as part
    of the schema, so they act as extra instructions."""

    intent: Intent = Field(description=(
        "recommend: which models to buy for a budget/needs. "
        "find_listings: show actual cars for sale matching filters. "
        "compare: compare two or more named models. "
        "question: a question about a model or about cars in general."))
    budget_max_pkr: int | None = Field(None, ge=100_000, le=500_000_000, description=(
        "Maximum budget in PKR. 1 lakh = 100,000; 1 crore = 10,000,000; 1 million = 1,000,000. "
        "'35 lakh' = 3500000. None if not stated."))
    budget_min_pkr: int | None = Field(None, ge=100_000, le=500_000_000, description=(
        "Minimum budget in PKR, only if a range or lower bound is stated."))
    city: str | None = Field(None, description="City to buy in, usual English spelling, e.g. 'Lahore'.")
    transmission: Literal["automatic", "manual"] | None = None
    body_type: str | None = Field(None, description=(
        "Body type as the market data spells it: Hatchback, Sedan, SUV, Crossover, "
        "Compact SUV, Compact sedan, MPV, Mini Van, Van, Pick Up, Double Cabin, Station Wagon."))
    fuel: Fuel | None = None
    year_min: int | None = Field(None, ge=1950, le=PRICE_DATE_YEAR + 1,
                                 description="Oldest acceptable model year.")
    mileage_max: int | None = Field(None, ge=0, le=1_000_000, description="Maximum mileage in km.")
    makes_models: list[MakeModel] = Field(default_factory=list,
                                          description="Models the buyer named, if any.")
    priorities: list[Priority] = Field(default_factory=list,
                                       description="What the buyer said matters, most important first.")
    question_text: str | None = Field(None, description=(
        "For intent=question: the question in plain English."))
    semantic_query: str | None = Field(None, description=(
        "Free-text wishes the filters can't express, in English, e.g. 'sunroof, first owner'."))


# =========================================================================== evidence
class Source(BaseModel):
    """One source a knowledge chunk cites. date is the publication date; None if undated."""
    id: str | None = None
    title: str | None = None
    publisher: str | None = None
    date: str | None = None


class ModelStats(BaseModel):
    """Asking-price statistics for one model, from get_affordable_models or get_price_stats."""
    evidence_id: str                     # M1, M2, ...
    make: str
    model: str
    tool: Literal["get_affordable_models", "get_price_stats"]
    year: int | None = None              # newest affordable year (get_affordable_models)
    year_min: int | None = None          # the filter used (get_price_stats)
    city: str | None = None
    listing_count: int
    median_pkr: int
    median_lakh: float
    p25_pkr: int | None = None
    p75_pkr: int | None = None
    p25_lakh: float | None = None
    p75_lakh: float | None = None
    typical_mileage_km: int | None = None


class ListingEvidence(BaseModel):
    """One snapshot listing: attributes only. Descriptions are synthetic and never passed on."""
    evidence_id: str                     # L1, L2, ...
    listing_id: str
    make: str | None = None
    model: str | None = None
    title: str
    variant: str | None = None
    year: int | None = None
    mileage_km: int | None = None
    city: str | None = None
    transmission: str | None = None
    fuel: str | None = None
    body_type: str | None = None
    price_pkr: int
    price_lakh: float


class KnowledgeEvidence(BaseModel):
    """One knowledge-base chunk, with the sources it cites."""
    evidence_id: str                     # K1, K2, ...
    chunk_id: str                        # stable id in knowledge_chunks, e.g. car/honda-civic#ownership-1
    make: str | None = None
    model: str | None = None
    section: str | None = None
    topic: str | None = None             # the priority or question it was fetched for
    content: str
    sources: list[Source] = Field(default_factory=list)


class Evidence(BaseModel):
    model_stats: list[ModelStats] = Field(default_factory=list)
    listings: list[ListingEvidence] = Field(default_factory=list)
    knowledge: list[KnowledgeEvidence] = Field(default_factory=list)
    no_note_models: list[str] = Field(default_factory=list)   # "Changan Alsvin": no knowledge note
    gaps: list[str] = Field(default_factory=list)             # "no knowledge-base text on safety for ..."

    def ids(self) -> set[str]:
        return ({s.evidence_id for s in self.model_stats} | {x.evidence_id for x in self.listings}
                | {k.evidence_id for k in self.knowledge})

    def by_id(self) -> dict[str, ModelStats | ListingEvidence | KnowledgeEvidence]:
        return {e.evidence_id: e for e in [*self.model_stats, *self.listings, *self.knowledge]}


# =========================================================================== answer
class RecommendedModel(BaseModel):
    make: str
    model: str
    year: int | None = Field(None, description="The model year recommended, if the answer names one.")


class BuyerAnswer(BaseModel):
    """The answer the LLM drafts. The verifier checks it; finish renders the citations."""
    answer_markdown: str = Field(description=(
        "The answer in Markdown. Cite evidence ids in square brackets right after each claim, "
        "e.g. 'Parts are easy to find [K3].'"))
    cited_evidence_ids: list[str] = Field(default_factory=list,
                                          description="Every evidence id cited in the answer.")
    recommended_models: list[RecommendedModel] = Field(default_factory=list, description=(
        "Models the answer recommends or shortlists. Empty for a plain question."))


IssueKind = Literal["number", "citation", "budget", "uncited_claim"]


class Issue(BaseModel):
    kind: IssueKind
    detail: str                          # shown to the LLM on a retry
    sentence: str | None = None          # the offending sentence, if the issue is in one
    model: str | None = None             # "Make Model", for budget issues


class Verification(BaseModel):
    issues: list[Issue] = Field(default_factory=list)
    factual_sentences: int = 0           # sentences the heuristic treats as car claims
    cited_sentences: int = 0             # ... of which carry at least one valid citation

    @property
    def citation_coverage(self) -> float | None:
        return self.cited_sentences / self.factual_sentences if self.factual_sentences else None


STATE_TYPES = (MakeModel, BuyerRequest, Source, ModelStats, ListingEvidence, KnowledgeEvidence,
               Evidence, RecommendedModel, BuyerAnswer, Issue, Verification)
