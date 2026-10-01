"""
Deformation logic for Quivers.

This module provides tools for manipulating quivers by identifying Dynkin subquivers 
and performing subtractions or scaled deformations. These operations are crucial for 
exploring the Higgs and Coulomb branches of the moduli space and identifying nilpotent orbits.
"""

from .subquiver import SubQuiver, SubQuiverIterator
from .base import BaseDeformer
from .subtraction import QuiverSubtraction
from .deformer import QuiverDeformer
from .quotient import (
    BaseQuotientSubtraction,
    UnitaryQuotientSubtraction,
    ClassicalQuotientSubtraction,
    OrthosymplecticQuotientSubtraction,
)

__all__ = [
    "SubQuiver",
    "SubQuiverIterator",
    "BaseDeformer",
    "QuiverSubtraction",
    "QuiverDeformer",
    "BaseQuotientSubtraction",
    "UnitaryQuotientSubtraction",
    "ClassicalQuotientSubtraction",
    "OrthosymplecticQuotientSubtraction",
]
