r"""Unified multi-branch Hilbert series orchestration interface.

Provides the top-level ``hilbert_series`` dispatcher that evaluates either the
Coulomb branch ($\text{HS}_{\mathcal{C}}$), the Higgs branch
($\text{HS}_{\mathcal{H}}$), or both moduli space branches simultaneously for a
$3\text{d}$ $\mathcal{N}=4$ quiver gauge theory $\mathcal{Q}$. Also defines
``_CallableHilbertSeriesModule`` so that ``mqtools.hilbert_series`` remains
directly callable while preserving submodule access.
"""

from __future__ import annotations

import types
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .branches.coulomb.core import (
    hilbert_series_coulomb_branch,
    hilbert_series_coulomb_branch_wreathed,
)
from .branches.higgs.core import hilbert_series_higgs_branch
from .result import SeriesResult


if TYPE_CHECKING:
    from ...quiver import Quiver


def hilbert_series(
    quiver: Quiver,
    branch: str = "coulomb",
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] = False,
    as_list: bool = False,
    group: str | list | None = None,
    generators: list | None = None,
    max_flux: int | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    max_terms: int = 10_000_000,
    verbose: bool = False,
    slansky: bool = False,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    **kwargs,
) -> list | SeriesResult | tuple:
    r"""Evaluate the Hilbert series of the Coulomb, Higgs, or both branches.

    Dispatches the evaluation of the moduli space Hilbert series for a
    $3\text{d}$ $\mathcal{N}=4$ quiver gauge theory $\mathcal{Q}$ according to
    the ``branch`` selector:

    1. **Coulomb branch** (``branch="coulomb"``, ``"cb"``, or ``"wreathed"``):
       When ``group`` and ``generators`` are both ``None`` and
       ``branch != "wreathed"``, evaluates the standard monopole formula

       .. math::
           \text{HS}_{\mathcal{C}}(t, z) = \sum_{\vec{m}}
           t^{2\Delta(\vec{m})} z^{\vec{J}(\vec{m})}
           P_{\text{G}}(\vec{m}; t) \, ,

       via :func:`hilbert_series_coulomb_branch`. When ``group``,
       ``generators``, or ``branch="wreathed"`` is supplied, evaluates the
       discrete wreathing orbifold projection
       $\mathcal{C}(\mathcal{Q}) / \Gamma$ via
       :func:`hilbert_series_coulomb_branch_wreathed`.
    2. **Higgs branch** (``branch="higgs"`` or ``"hb"``): Evaluates the
       Molien--Weyl plethystic integral over the hypermultiplet and F-term
       representations via :func:`hilbert_series_higgs_branch`.
    3. **Both branches** (``branch="both"`` or ``"all"``): Evaluates and returns
       the ordered pair $(\text{HS}_{\mathcal{C}}, \text{HS}_{\mathcal{H}})$.

    Args:
        quiver (Quiver): The quiver graph $\mathcal{Q}$ of the gauge theory.
        branch (str, optional): Target moduli space branch selector:
            ``"coulomb"`` (or ``"cb"``), ``"wreathed"``, ``"higgs"`` (or
            ``"hb"``), or ``"both"`` (or ``"all"``). Case-insensitive. Defaults
            to ``"coulomb"``.
        order (int | float | None, optional): Maximum truncation degree in the
            grading variable $t$. Defaults to 10.
        refined (bool | Sequence[int] | set[int], optional): If True, retains
            topological fugacities $z_i$ on the Coulomb branch or flavor
            fugacities on the Higgs branch. If a sequence or set of node indices
            is passed, refines only those nodes. Defaults to False.
        as_list (bool, optional): If True, returns the expansion coefficients
            as a dense list instead of a :class:`SeriesResult`. Defaults to
            False.
        group (str | list | None, optional): Discrete wreathing group identifier
            or list of permutation generators for wreathed Coulomb branch
            evaluations. Defaults to None.
        generators (list | None, optional): Explicit permutation generators for
            the discrete wreathing group $\Gamma$. Defaults to None.
        max_flux (int | None, optional): Explicit upper bound $M$ on the
            magnetic lattice truncation $[-M, M]^{r_i}$ on the Coulomb branch.
            Defaults to None.
        decoupling_node (int | bool | None, optional): Node index (or boolean
            selector) at which the overall $\text{U}(1)$ gauge factor is
            decoupled on the Coulomb branch. Defaults to None.
        double_charge (bool, optional): If True, rescales the monopole R-charge
            grading $t \to t^2$ so half-integer conformal dimensions map to
            integer powers. Defaults to False.
        max_mem_gb (float, optional): Maximum memory allocation cap in gigabytes
            for dynamic programming states or ``PolySeries`` caches (0.0
            disables the cap). Defaults to 0.0.
        dp_width_threshold (int, optional): Maximum cutwidth threshold below
            which dynamic programming is selected over depth-first search on the
            Coulomb branch. Defaults to 5.
        dp_state_threshold (int, optional): Maximum estimated state-space
            cardinality for dynamic programming on the Coulomb branch. Defaults
            to 1000000.
        num_cpus (int, optional): Number of parallel worker threads for Numba
            DFS kernels. Defaults to 1.
        force_dfs (bool, optional): If True, bypasses dynamic programming and
            forces depth-first search on the Coulomb branch. Defaults to False.
        max_terms (int, optional): Maximum intermediate term count allowed
            during Higgs branch ``PolySeries`` expansion. Defaults to
            10_000_000.
        verbose (bool, optional): If True, prints intermediate integration
            progress on the Higgs branch. Defaults to False.
        slansky (bool, optional): If True, orders flavor Dynkin labels in the
            Slansky convention on the Higgs branch. Defaults to False.
        unrefine_nodes (Sequence[int] | int | None, optional): Node index or
            indices to exclude from refinement during evaluation. Defaults to
            None.
        fugacities (dict | Sequence | None, optional): Custom fugacity names or
            symbols for refined nodes. Defaults to None.
        **kwargs: Additional keyword arguments forwarded to the underlying
            branch evaluator.

    Returns:
        list | SeriesResult | tuple: The evaluated Hilbert series as a
        coefficient list or :class:`SeriesResult` for a single branch, or a
        2-tuple ``(hs_coulomb, hs_higgs)`` when ``branch`` is ``"both"`` or
        ``"all"``.

    Raises:
        ValueError: If ``branch`` is not one of ``"coulomb"``, ``"cb"``,
            ``"wreathed"``, ``"higgs"``, ``"hb"``, ``"both"``, or ``"all"``.
    """
    b = branch.strip().lower()
    if b not in ("coulomb", "cb", "wreathed", "higgs", "hb", "both", "all"):
        raise ValueError(
            f"Unknown branch '{branch}'. Expected 'coulomb' ('cb'), "
            f"'wreathed', 'higgs' ('hb'), or 'both' ('all')."
        )

    if group is None and ("wreathing" in kwargs or "wreath_group" in kwargs):
        group = kwargs.pop("wreathing", kwargs.pop("wreath_group", None))

    hs_cb = None
    if b in ("coulomb", "cb", "wreathed", "both", "all"):
        if b == "wreathed" or group is not None or generators is not None:
            hs_cb = hilbert_series_coulomb_branch_wreathed(
                quiver,
                order=order,
                refined=refined,
                as_list=as_list,
                group=group,
                generators=generators,
                max_flux=max_flux,
                decoupling_node=decoupling_node,
                double_charge=double_charge,
                max_mem_gb=max_mem_gb,
                dp_width_threshold=dp_width_threshold,
                dp_state_threshold=dp_state_threshold,
                num_cpus=num_cpus,
                force_dfs=force_dfs,
                unrefine_nodes=unrefine_nodes,
                fugacities=fugacities,
                **kwargs,
            )
        else:
            hs_cb = hilbert_series_coulomb_branch(
                quiver,
                order=order,
                refined=refined,
                as_list=as_list,
                max_flux=max_flux,
                decoupling_node=decoupling_node,
                double_charge=double_charge,
                max_mem_gb=max_mem_gb,
                dp_width_threshold=dp_width_threshold,
                dp_state_threshold=dp_state_threshold,
                num_cpus=num_cpus,
                force_dfs=force_dfs,
                unrefine_nodes=unrefine_nodes,
                fugacities=fugacities,
                **kwargs,
            )
        if b in ("coulomb", "cb", "wreathed"):
            return hs_cb

    higgs_order = 10 if order is None else int(order)
    hs_hb = hilbert_series_higgs_branch(
        quiver,
        order=higgs_order,
        refined=refined,
        as_list=as_list,
        max_mem_gb=max_mem_gb,
        max_terms=max_terms,
        verbose=verbose,
        slansky=slansky,
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        **kwargs,
    )
    if b in ("higgs", "hb"):
        return hs_hb

    return (hs_cb, hs_hb)


class _CallableHilbertSeriesModule(types.ModuleType):
    """Callable module wrapper for ``mqtools.hilbert_series(q, ...)``."""

    def __call__(self, *args, **kwargs):
        """Forward direct module calls to :func:`hilbert_series`.

        Args:
            *args: Positional arguments forwarded to :func:`hilbert_series`.
            **kwargs: Keyword arguments forwarded to :func:`hilbert_series`.

        Returns:
            list | sp.Expr | tuple: Output of :func:`hilbert_series`.
        """
        return hilbert_series(*args, **kwargs)


__all__ = ["_CallableHilbertSeriesModule", "hilbert_series"]
