"""Deterministic scorers (spec section 14). See ``registry.build_default_registry``."""

from .base import ScoreOutcome, Scorer, UnsupportedTask

__all__ = ["ScoreOutcome", "Scorer", "UnsupportedTask"]
