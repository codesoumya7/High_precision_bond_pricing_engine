"""Immutable, validated domain models for fixed-income instruments.

Rates are expressed as decimals (for example, 0.05 means 5%). Monetary
amounts are represented with Decimal to avoid binary floating-point input
rounding in the reference model.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Iterable

from src.exceptions import ValidationError


class CouponFrequency(str, Enum):
    """Coupon payment frequency and its annual number of periods."""

    ANNUAL = "annual"
    SEMI_ANNUAL = "semi-annual"
    QUARTERLY = "quarterly"
    MONTHLY = "monthly"
    ZERO = "zero"

    @property
    def periods_per_year(self) -> int:
        """Return the number of coupon periods per year."""
        return {
            CouponFrequency.ANNUAL: 1,
            CouponFrequency.SEMI_ANNUAL: 2,
            CouponFrequency.QUARTERLY: 4,
            CouponFrequency.MONTHLY: 12,
            CouponFrequency.ZERO: 0,
        }[self]

    @property
    def months_per_period(self) -> int:
        """Return the calendar-month interval between coupon dates."""
        periods = self.periods_per_year
        if periods == 0:
            return 0
        return 12 // periods


class DayCountConvention(str, Enum):
    """Supported market day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365_FIXED = "ACT/365 Fixed"
    ACT_ACT_ISDA = "ACT/ACT ISDA"


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment conventions."""

    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "Modified Following"
    PRECEDING = "Preceding"
    UNADJUSTED = "Unadjusted"


class BondType(str, Enum):
    """Supported principal repayment structures."""

    FIXED_COUPON = "fixed-coupon"
    ZERO_COUPON = "zero-coupon"
    AMORTIZING = "amortizing"


def as_decimal(value: Decimal | int | float | str, field_name: str) -> Decimal:
    """Convert a numeric input to Decimal without importing float artifacts."""
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValidationError(f"{field_name} must be a valid number") from exc
    if not result.is_finite():
        raise ValidationError(f"{field_name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class AmortizationPayment:
    """A scheduled principal repayment on a specified date."""

    payment_date: date
    principal_amount: Decimal

    def __post_init__(self) -> None:
        amount = as_decimal(self.principal_amount, "principal_amount")
        if not isinstance(self.payment_date, date):
            raise ValidationError("payment_date must be a datetime.date")
        if amount <= 0:
            raise ValidationError("amortization principal_amount must be positive")
        object.__setattr__(self, "principal_amount", amount)


@dataclass(frozen=True, slots=True)
class BondTerms:
    """Validated immutable bond term sheet.

    Coupon rate is a nominal annual rate. The coupon for a regular period is
    face_value * coupon_rate / coupon_frequency.periods_per_year.
    """

    face_value: Decimal
    coupon_rate: Decimal
    coupon_frequency: CouponFrequency
    issue_date: date
    maturity_date: date
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ISDA
    business_day_convention: BusinessDayConvention = (
        BusinessDayConvention.MODIFIED_FOLLOWING
    )
    end_of_month: bool = False
    redemption_value: Decimal | None = None
    first_coupon_date: date | None = None
    amortization_schedule: tuple[AmortizationPayment, ...] = ()
    bond_type: BondType = BondType.FIXED_COUPON
    issuer: str = "Fictional Issuer"

    def __post_init__(self) -> None:
        face = as_decimal(self.face_value, "face_value")
        rate = as_decimal(self.coupon_rate, "coupon_rate")
        redemption = (
            face
            if self.redemption_value is None
            else as_decimal(self.redemption_value, "redemption_value")
        )

        if face <= 0:
            raise ValidationError("face_value must be positive")
        if rate < 0:
            raise ValidationError("coupon_rate cannot be negative")
        if redemption < 0:
            raise ValidationError("redemption_value cannot be negative")
        if not isinstance(self.issue_date, date) or not isinstance(
            self.maturity_date, date
        ):
            raise ValidationError("issue_date and maturity_date must be dates")
        if self.maturity_date <= self.issue_date:
            raise ValidationError("maturity_date must be after issue_date")
        if self.first_coupon_date is not None:
            if not self.issue_date < self.first_coupon_date <= self.maturity_date:
                raise ValidationError(
                    "first_coupon_date must be after issue and no later than maturity"
                )
        if not isinstance(self.coupon_frequency, CouponFrequency):
            raise ValidationError("coupon_frequency must be a CouponFrequency")
        if not isinstance(self.day_count, DayCountConvention):
            raise ValidationError("day_count must be a DayCountConvention")
        if not isinstance(
            self.business_day_convention, BusinessDayConvention
        ):
            raise ValidationError(
                "business_day_convention must be a BusinessDayConvention"
            )
        if not isinstance(self.bond_type, BondType):
            raise ValidationError("bond_type must be a BondType")
        if self.coupon_frequency is CouponFrequency.ZERO and rate != 0:
            raise ValidationError("zero-frequency bonds must have coupon_rate=0")
        if self.bond_type is BondType.ZERO_COUPON:
            if rate != 0 or self.coupon_frequency is not CouponFrequency.ZERO:
                raise ValidationError(
                    "zero-coupon bonds require zero coupon rate and zero frequency"
                )
        if self.bond_type is BondType.AMORTIZING and not self.amortization_schedule:
            raise ValidationError(
                "amortizing bonds require an amortization_schedule"
            )
        if self.bond_type is not BondType.AMORTIZING and self.amortization_schedule:
            raise ValidationError(
                "amortization_schedule is only valid for amortizing bonds"
            )
        if (
            self.bond_type is BondType.AMORTIZING
            and self.coupon_frequency is CouponFrequency.ZERO
        ):
            raise ValidationError(
                "amortizing bonds require a positive coupon frequency"
            )

        schedule = tuple(self.amortization_schedule)
        previous_date = self.issue_date
        total_principal = Decimal("0")
        for payment in schedule:
            if not isinstance(payment, AmortizationPayment):
                raise ValidationError(
                    "amortization_schedule entries must be AmortizationPayment"
                )
            if not previous_date < payment.payment_date <= self.maturity_date:
                raise ValidationError(
                    "amortization dates must be strictly increasing and within bond life"
                )
            previous_date = payment.payment_date
            total_principal += payment.principal_amount
        if total_principal > face:
            raise ValidationError(
                "total scheduled amortization cannot exceed face_value"
            )
        if self.bond_type is BondType.AMORTIZING and total_principal != face:
            raise ValidationError(
                "amortization schedule principal must sum exactly to face_value"
            )
        if not self.issuer.strip():
            raise ValidationError("issuer cannot be empty")

        object.__setattr__(self, "face_value", face)
        object.__setattr__(self, "coupon_rate", rate)
        object.__setattr__(self, "redemption_value", redemption)
        object.__setattr__(self, "amortization_schedule", schedule)


def validate_bond_collection(bonds: Iterable[BondTerms]) -> tuple[BondTerms, ...]:
    """Materialize and validate a collection of bond term sheets."""
    result = tuple(bonds)
    if any(not isinstance(bond, BondTerms) for bond in result):
        raise ValidationError("all entries must be BondTerms instances")
    return result
