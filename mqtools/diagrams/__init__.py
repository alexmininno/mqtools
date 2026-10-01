"""
Diagram generation for Quiver transitions.

This module provides classes for building directed graphs of quiver transitions, 
such as Hasse diagrams (for nilpotent orbit closures via quiver subtraction) and 
Deformer diagrams (for scaled quiver deformations).
"""

from .base import BaseDiagram
from .hasse import HasseDiagram
from .deformer import DeformerDiagram
from .cli import interactive_spine_plot

__all__ = [
    "BaseDiagram",
    "HasseDiagram",
    "DeformerDiagram",
    "interactive_spine_plot",
]
