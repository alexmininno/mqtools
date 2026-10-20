"""Deformation logic for Quivers.

This module provides tools for manipulating quivers by identifying Dynkin
subquivers and performing subtractions or scaled deformations. These
operations are crucial for exploring the Higgs and Coulomb branches of the
moduli space and identifying nilpotent orbits.
"""

from .base import BaseDeformer, SubtractionMatch, SubtractionMatchList
from .deformer import QuiverDeformer
from .quotient import (
    BaseQuotientSubtraction,
    ClassicalQuotientSubtraction,
    OrthosymplecticQuotientSubtraction,
    UnitaryQuotientSubtraction,
)
from .subquiver import SubQuiver, SubQuiverIterator
from .subtraction import QuiverSubtraction


__all__ = [
    "BaseDeformer",
    "BaseQuotientSubtraction",
    "ClassicalQuotientSubtraction",
    "OrthosymplecticQuotientSubtraction",
    "QuiverDeformer",
    "QuiverSubtraction",
    "SubQuiver",
    "SubQuiverIterator",
    "SubtractionMatch",
    "SubtractionMatchList",
    "UnitaryQuotientSubtraction",
]
