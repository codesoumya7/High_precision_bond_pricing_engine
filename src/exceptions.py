"""Domain-specific exceptions for the bond pricing engine."""


class BondEngineError(Exception):
    """Base exception for all expected bond-engine failures."""


class ValidationError(BondEngineError, ValueError):
    """Raised when an input or financial instrument is invalid."""


class DateConventionError(BondEngineError, ValueError):
    """Raised when a date convention cannot be applied."""


class PricingError(BondEngineError):
    """Raised when a price or yield cannot be calculated."""


class CurveError(BondEngineError, ValueError):
    """Raised when market-curve data is invalid or unusable."""


class SolverError(PricingError):
    """Raised when a numerical solver cannot find a valid solution."""
