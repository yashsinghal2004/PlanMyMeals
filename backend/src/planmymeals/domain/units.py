"""Unit conversion. Done in code so that the language model never does arithmetic on a person's measurements."""

from __future__ import annotations

KG_PER_LB = 0.45359237
CM_PER_INCH = 2.54


def lb_to_kg(pounds: float) -> float:
    return round(pounds * KG_PER_LB, 1)


def feet_inches_to_cm(feet: float = 0, inches: float = 0) -> float:
    return round((feet * 12 + inches) * CM_PER_INCH, 1)
