"""Diagram generation for Quiver transitions.

This module provides classes for building directed graphs of quiver transitions,
such as Hasse diagrams (for nilpotent orbit closures via quiver subtraction) and
Deformer diagrams (for scaled quiver deformations).
"""

from .base import BaseDiagram
from .cli import interactive_spine_plot
from .deformer import DeformerDiagram
from .hasse import HasseDiagram


__all__ = [
    "BaseDiagram",
    "DeformerDiagram",
    "HasseDiagram",
    "interactive_spine_plot",
]
