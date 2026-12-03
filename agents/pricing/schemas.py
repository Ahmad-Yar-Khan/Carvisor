"""Typed data that flows through the pricing graph.

CarSpecs is what the LLM extracts from the user's words. PriceRange is what our own Python
code (compute_price_range) computes from comparables. No LLM ever produces a PriceRange.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from db.config import PRICE_DATE_YEAR

Confidence = Literal["low", "medium", "high"]

# The fields check_missing insists on before we can price a car.
REQUIRED_FIELDS = ("make", "model", "year", "mileage_km")


class CarSpecs(BaseModel):
    """A car to be priced, as stated by the user.

    Every field may be None, including the four "required" ones. That is deliberate: if
    the schema forced `year: int`, the LLM would have to put *some* number there and would
    invent one. Missing values are caught by the check_missing node instead, which asks
    the user. The Field descriptions are sent to the LLM as part of the schema, so they act
    as extra instructions.
    """

    make: str | None = Field(None, description="Manufacturer, e.g. 'Toyota', 'Honda', 'Suzuki'. "
                                               "None if not stated or clearly implied by the model.")
    model: str | None = Field(None, description="Model name only, e.g. 'Corolla', 'Civic', 'Alto'.")
    variant: str | None = Field(None, description="Trim/variant if stated, e.g. 'GLi', 'Altis', "
                                                  "'Oriel', 'VXL'. None if not stated.")
    year: int | None = Field(None, ge=1950, le=PRICE_DATE_YEAR + 1,
                             description="Model year, e.g. 2018. None if not stated; never guess.")
    mileage_km: int | None = Field(None, ge=0, le=1_000_000,
                                   description="Odometer reading in km. '85k' = 85000. "
                                               "None if not stated; never guess.")
    city: str | None = Field(None, description="City where the car is being sold, e.g. 'Lahore'.")
    transmission: Literal["automatic", "manual"] | None = Field(
        None, description="'automatic' or 'manual'. None if not stated.")

    def missing(self) -> list[str]:
        """Names of the required fields that are still empty."""
        return [f for f in REQUIRED_FIELDS if getattr(self, f) in (None, "")]


class PriceRange(BaseModel):
    """The numbers in a pricing report. Computed in plain Python, never by an LLM."""

    low_pkr: int = Field(ge=0)
    mid_pkr: int = Field(ge=0)
    high_pkr: int = Field(ge=0)
    confidence: Confidence
    n_comparables: int = Field(ge=0)
    relaxations: list[str] = Field(default_factory=list,
                                   description="How the comparable search was widened, if at all")
