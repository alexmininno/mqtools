r"""Core orchestration routines for Higgs branch Hilbert series calculations.

Provides the primary interface for evaluating refined and unrefined Higgs branch
Hilbert series via plethystic exponentials and Molien--Weyl integrals.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sympy as sp

from .evaluation import _evaluate_hs_higgs


if TYPE_CHECKING:
    from mqtools.quiver import Quiver


def hilbert_series_higgs_branch(
    quiver: Quiver,
    order: int = 10,
    refined: bool = False,
    as_list: bool = False,
    max_mem_gb: float = 0.0,
    max_terms: int = 10_000_000,
    verbose: bool = False,
    slansky: bool = False,
) -> list | sp.Expr:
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
        refined (bool): If True, retains global symmetry fugacities (flavor
            parameters). If False, evaluates them to 1. Defaults to False.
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
        sympy.Expr or List: The Higgs Branch Hilbert series, either as a
            sympy expression or a list of coefficients.
    """
    return _evaluate_hs_higgs(
        quiver=quiver,
        order=order,
        max_mem_gb=max_mem_gb,
        max_terms=max_terms,
        refined=refined,
        as_list=as_list,
        verbose=verbose,
        slansky=slansky,
    )


hilbert_series_higgs = hilbert_series_higgs_branch
