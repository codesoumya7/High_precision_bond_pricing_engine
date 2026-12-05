"""Coupon and principal cash-flow construction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Iterable

from src.calendar import BusinessCalendar
from src.daycount import year_fraction
from src.exceptions import ValidationError
from src.models import BondTerms, BondType, CouponFrequency
from src.schedule import CouponPeriod, generate_schedule


@dataclass(frozen=True, slots=True)
class CashFlow:
    """A dated bond cash flow with its accrual fraction."""

    payment_date: date
    coupon: Decimal
    principal: Decimal
    accrual_fraction: float

    @property
    def total(self) -> Decimal:
        """Return coupon plus principal."""
        return self.coupon + self.principal


def build_cashflows(
    terms: BondTerms,
    settlement_date: date,
    business_calendar: BusinessCalendar | None = None,
    *,
    long_first_stub: bool = False,
    long_last_stub: bool = False,
) -> tuple[CashFlow, ...]:
    """Build future coupon and principal cash flows.

    Coupon interest is accrued segment-by-segment when principal amortizes
    inside a coupon period. Each scheduled principal repayment is emitted on
    its adjusted payment date. For non-amortizing coupon bonds, redemption is
    paid at maturity. Returned cash flows are strictly after settlement.
    """
    if not isinstance(settlement_date, date):
        raise ValidationError("settlement_date must be a datetime.date")
    if settlement_date < terms.issue_date:
        raise ValidationError("settlement_date cannot precede issue date")
    if settlement_date >= terms.maturity_date:
        raise ValidationError("settlement_date must be before maturity")

    cal = business_calendar or BusinessCalendar()
    if terms.coupon_frequency is CouponFrequency.ZERO:
        payment_date = cal.adjust(
            terms.maturity_date, terms.business_day_convention
        )
        if payment_date <= settlement_date:
            return ()
        return (
            CashFlow(
                payment_date=payment_date,
                coupon=Decimal("0"),
                principal=terms.redemption_value,
                accrual_fraction=0.0,
            ),
        )

    periods = generate_schedule(
        terms,
        cal,
        long_first_stub=long_first_stub,
        long_last_stub=long_last_stub,
    )
    amortization = tuple(terms.amortization_schedule)
    principal_by_payment_date: dict[date, Decimal] = {}
    for payment in amortization:
        adjusted = cal.adjust(payment.payment_date, terms.business_day_convention)
        principal_by_payment_date[adjusted] = (
            principal_by_payment_date.get(adjusted, Decimal("0"))
            + payment.principal_amount
        )

    outstanding = terms.face_value
    result: list[CashFlow] = []

    for period in periods:
        # Apply repayments on or before the start of this accrual period.
        for payment in amortization:
            if payment.payment_date == period.accrual_start:
                outstanding -= payment.principal_amount

        coupon = Decimal("0")
        cursor = period.accrual_start
        for payment in amortization:
            if period.accrual_start < payment.payment_date < period.accrual_end:
                if payment.payment_date > cursor:
                    fraction = year_fraction(cursor, payment.payment_date, terms.day_count)
                    coupon += outstanding * terms.coupon_rate * Decimal(str(fraction))
                    cursor = payment.payment_date
                outstanding -= payment.principal_amount

        if period.accrual_end > cursor:
            fraction = year_fraction(cursor, period.accrual_end, terms.day_count)
            coupon += outstanding * terms.coupon_rate * Decimal(str(fraction))

        principal = Decimal("0")
        if terms.bond_type is BondType.FIXED_COUPON and (
            period.accrual_end == terms.maturity_date
        ):
            principal = terms.redemption_value

        if period.payment_date > settlement_date and (
            coupon != 0 or principal != 0
        ):
            result.append(
                CashFlow(
                    payment_date=period.payment_date,
                    coupon=coupon,
                    principal=principal,
                    accrual_fraction=year_fraction(
                        period.accrual_start, period.accrual_end, terms.day_count
                    ),
                )
            )

    # Amortization dates need not coincide with coupon dates. Emit their
    # principal repayments separately and merge with any flow on the same date.
    for payment_date, amount in principal_by_payment_date.items():
        if payment_date <= settlement_date:
            continue
        existing_index = next(
            (i for i, flow in enumerate(result) if flow.payment_date == payment_date),
            None,
        )
        if existing_index is None:
            result.append(CashFlow(payment_date, Decimal("0"), amount, 0.0))
        else:
            existing = result[existing_index]
            result[existing_index] = CashFlow(
                existing.payment_date,
                existing.coupon,
                existing.principal + amount,
                existing.accrual_fraction,
            )

    return tuple(sorted(result, key=lambda flow: flow.payment_date))


def undiscounted_total(cashflows: Iterable[CashFlow]) -> Decimal:
    """Sum all coupon and principal cash flows without discounting."""
    return sum((flow.total for flow in cashflows), start=Decimal("0"))


def accrued_interest(
    terms: BondTerms,
    settlement_date: date,
    business_calendar: BusinessCalendar | None = None,
) -> Decimal:
    """Calculate accrued interest, splitting the period at amortization dates.

    Accrued interest is zero on an adjusted coupon payment date. For
    amortizing bonds, the outstanding principal is reduced at each
    contractual amortization date within the current accrual period.
    """
    if settlement_date < terms.issue_date or settlement_date >= terms.maturity_date:
        raise ValidationError("settlement_date must be within the bond's life")
    if terms.coupon_frequency is CouponFrequency.ZERO:
        return Decimal("0")

    periods = generate_schedule(terms, business_calendar)
    if any(period.payment_date == settlement_date for period in periods):
        return Decimal("0")

    for period in periods:
        if period.accrual_start <= settlement_date < period.accrual_end:
            if settlement_date == period.accrual_start:
                return Decimal("0")

            outstanding = terms.face_value - sum(
                (
                    payment.principal_amount
                    for payment in terms.amortization_schedule
                    if payment.payment_date <= period.accrual_start
                ),
                start=Decimal("0"),
            )
            cursor = period.accrual_start
            accrued = Decimal("0")
            for payment in terms.amortization_schedule:
                if period.accrual_start < payment.payment_date <= settlement_date:
                    fraction = year_fraction(cursor, payment.payment_date, terms.day_count)
                    accrued += outstanding * terms.coupon_rate * Decimal(str(fraction))
                    outstanding -= payment.principal_amount
                    cursor = payment.payment_date

            fraction = year_fraction(cursor, settlement_date, terms.day_count)
            accrued += outstanding * terms.coupon_rate * Decimal(str(fraction))
            return accrued
    return Decimal("0")

