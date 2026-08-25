"""
mqtools - Machine Learning for Quiver Gauge Theories

This package provides a comprehensive set of tools for generating, analyzing, 
and computing the properties (such as Hilbert Series, Higgs/Coulomb branch dimensions) 
of quiver gauge theories, alongside machine learning integrations.

Modules and Classes:
    - Quiver: Core structure representing a quiver graph.
    - QuiverNode: Data structure for individual gauge nodes.
    - QuiverDeformer: Engine for computing quiver subtractions and transitions.
    - TSU, TRhoSigmaMerger: Generation tools for star-shaped quivers.
    - HasseDiagram: Structure for mapping deformation transitions.
"""

from .core import QuiverNode
from .quiver import Quiver
from .deformation import QuiverDeformer, QuiverSubtraction, SubQuiver, SubQuiverIterator
from .generation import (
    TSU,
    TRhoSigmaMerger,
    StarQuiverDatabase,
    E8QuiverDatabase,
    E7QuiverDatabase,
)
from .diagrams import HasseDiagram, DeformerDiagram

__all__ = [
    "QuiverNode",
    "Quiver",
    "QuiverDeformer",
    "QuiverSubtraction",
    "SubQuiver",
    "SubQuiverIterator",
    "TSU",
    "TRhoSigmaMerger",
    "StarQuiverDatabase",
    "E8QuiverDatabase",
    "E7QuiverDatabase",
    "HasseDiagram",
    "DeformerDiagram",
]
