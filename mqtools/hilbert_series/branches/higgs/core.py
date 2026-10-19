r"""Core orchestration routines for Higgs branch Hilbert series calculations.

Provides the primary interface for evaluating refined and unrefined Higgs branch
Hilbert series via plethystic exponentials and Molien--Weyl integrals.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mqtools.hilbert_series.result import SeriesResult

from .evaluation import _evaluate_hs_higgs


if TYPE_CHECKING:
    from mqtools.quiver import Quiver


def hilbert_series_higgs_branch(
    quiver: Quiver,
    order: int = 10,
    refined: bool | list[int] | set[int] | tuple[int, ...] = False,
    unrefine_nodes: list[int] | set[int] | tuple[int, ...] | None = None,
    fugacities: Any = None,
    as_list: bool = False,
    max_mem_gb: float = 0.0,
    max_terms: int = 10_000_000,
    verbose: bool = False,
    slansky: bool = False,
) -> list | SeriesResult:
    """High-performance Higgs Branch Hilbert Series computation.

    Uses Dynamic Programming (Variable Elimination). This function computes
    the Higgs Branch Hilbert series of a given quiver theory by performing
    a plethystic exponential of the hypermultiplet operators, minus the
    vector multiplet operators, and integrating out the gauge groups using
    Haar measures.

    The integration is performed sequentially node-by-node (variable
    elimination), which dramatically reduces the computational complexity
    compared to computing the full integrand first.

    Args:
        quiver (Quiver): The quiver diagram object.
        order (int): The maximum order of the t expansion. Defaults to 10.
        refined (bool | Sequence[int]): If True, retains global symmetry
            fugacities (flavor parameters). If a collection of flavor node
            indices, refines only those flavor nodes. Defaults to False.
        unrefine_nodes (Sequence[int] | None, optional): Flavor node indices to
            exclude from refinement when ``refined=True``. Defaults to None.
        fugacities (dict | Sequence | str | None, optional): Custom flavor
            fugacity mapping ``{node_idx: symbols}`` or symbol list. Defaults to
            None.
        as_list (bool): If True, returns a list of coefficients per t^n.
            Defaults to False.
        max_mem_gb (float): Minimum free memory required to continue
            computation, in GB. Defaults to 0.0.
        max_terms (int): Maximum number of terms allowed in PolySeries
            structures to prevent memory exhaustion. Defaults to 10_000_000.
        verbose (bool): If True, logs progress. Defaults to False.
        slansky (bool): If True, uses the Slansky convention for Dynkin
            labels. Defaults to False.

    Returns:
        SeriesResult or List: The Higgs Branch Hilbert series, either as a
        ``SeriesResult`` or a list of coefficients.
    """
    return _evaluate_hs_higgs(
        quiver=quiver,
        order=order,
        max_mem_gb=max_mem_gb,
        max_terms=max_terms,
        refined=refined,
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        as_list=as_list,
        verbose=verbose,
        slansky=slansky,
    )
