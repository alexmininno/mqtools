"""Diagram generation and functional constructors for quiver transitions.

Provides directed state-space diagram classes (`HasseDiagram`,
`DeformerDiagram`) together with top-level functional constructors
(`hasse_diagram`, `deformation_diagram`, `deformer_diagram`) and spine
visualization utilities (`interactive_spine_plot`).
"""

from __future__ import annotations

from typing import Any

from ..quiver import Quiver
from .base import BaseDiagram
from .cli import interactive_spine_plot
from .deformer import DeformerDiagram
from .hasse import HasseDiagram


def _coerce_diagram_quiver(quiver: Quiver | str) -> Quiver:
    """Coerce a `Quiver` instance or quiver specification string to `Quiver`.

    Args:
        quiver (Quiver | str): Input quiver instance or linear quiver string.

    Returns:
        Quiver: Resolved `Quiver` instance.

    Raises:
        TypeError: If `quiver` is neither a `Quiver` nor a `str`.
    """
    if isinstance(quiver, Quiver):
        return quiver
    if isinstance(quiver, str):
        return Quiver(quiver)
    raise TypeError(
        f"Expected Quiver or str for diagram construction, got "
        f"{type(quiver).__name__}."
    )


def hasse_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> HasseDiagram:
    """Construct (and optionally build) the Coulomb-branch Hasse diagram.

    Functional counterpart to `quiver.hasse_diagram(...)`. Accepts both
    `Quiver` instances and linear quiver specification strings.

    Args:
        quiver (Quiver | str): Root magnetic quiver or linear quiver string.
        build (bool): If `True`, immediately build the diagram via
            `HasseDiagram.build(**kwargs)`; if `False`, store `kwargs` for lazy
            construction on first query or plot. Defaults to `True`.
        **kwargs (Any): Keyword arguments forwarded to `HasseDiagram.build`
            (e.g. `rank_limit`, `algebra`, `max_depth`, `quotients`,
            `quotient_templates`, `quotient_depth_limit`,
            `max_quotient_jumps`, `allowed_transitions`, `include_kleinian`).

    Returns:
        HasseDiagram: Constructed Hasse diagram container.
    """
    q = _coerce_diagram_quiver(quiver)
    hd = HasseDiagram(q, auto_build=False, **kwargs)
    if build:
        hd.build(**kwargs)
    return hd


def deformer_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> DeformerDiagram:
    """Construct (and optionally build) the quiver deformation diagram.

    Functional counterpart to `quiver.deformer_diagram(...)`. Maps the
    directed state-space graph of connected `"Good"` daughter quivers reachable
    via scaled Dynkin and Fayet--Iliopoulos deformations.

    Args:
        quiver (Quiver | str): Root magnetic quiver or linear quiver string.
        build (bool): If `True`, immediately build the diagram via
            `DeformerDiagram.build(**kwargs)`; if `False`, store `kwargs` for
            lazy construction. Defaults to `True`.
        **kwargs (Any): Keyword arguments forwarded to `DeformerDiagram.build`
            (e.g. `rank_limit`, `algebra`, `max_depth`, `include_affine`,
            `fi_only`, `check_hb`, `unit_ranks`).

    Returns:
        DeformerDiagram: Constructed deformation diagram container.
    """
    q = _coerce_diagram_quiver(quiver)
    dd = DeformerDiagram(q, auto_build=False, **kwargs)
    if build:
        dd.build(**kwargs)
    return dd


def deformation_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> DeformerDiagram:
    """Alias for `deformer_diagram`.

    Args:
        quiver (Quiver | str): Root magnetic quiver or linear quiver string.
        build (bool): If `True`, immediately build the diagram. Defaults to
            `True`.
        **kwargs (Any): Keyword arguments forwarded to `DeformerDiagram.build`.

    Returns:
        DeformerDiagram: Constructed deformation diagram container.
    """
    return deformer_diagram(quiver, build=build, **kwargs)


__all__ = [
    "BaseDiagram",
    "DeformerDiagram",
    "HasseDiagram",
    "deformation_diagram",
    "deformer_diagram",
    "hasse_diagram",
    "interactive_spine_plot",
]
