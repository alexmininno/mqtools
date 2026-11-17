"""Core orchestration routines for Higgs branch Hilbert series calculations.

Provides the primary interface for evaluating refined and unrefined Higgs branch
Hilbert series via plethystic exponentials and Molien--Weyl integrals.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from mqtools.analysis import _resolve_wreathing_group
from mqtools.hilbert_series.branches.coulomb.evaluation import (
    _expand_z2_generators,
    _normalize_discrete_gauging,
)
from mqtools.hilbert_series.result import SeriesResult
from mqtools.physics import _diagnose_higgs_branch
from mqtools.utils import _emit_user_warning

from .evaluation import _average_twisted_hs_higgs, _evaluate_hs_higgs


if TYPE_CHECKING:
    from mqtools.quiver import Quiver


def hilbert_series_higgs_branch(
    quiver: Quiver,
    order: int = 10,
    refined: bool | list[int] | set[int] | tuple[int, ...] | None = None,
    unrefine_nodes: list[int] | set[int] | tuple[int, ...] | None = None,
    fugacities: Any = None,
    as_list: bool = False,
    group: Any = None,
    subgroup: Any = None,
    generators: list | None = None,
    wreathed: bool | Any = False,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    max_terms: int = 10_000_000,
    verbose: bool = False,
    slansky: bool = False,
    ungauge_mode: str = "standard",
    lattice_constraints: (
        list[dict[str, Any]] | tuple[dict[str, Any], ...] | None
    ) = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    *,
    warn: bool = True,
) -> list | SeriesResult | None:
    """Evaluate the Higgs branch Hilbert series via Molien--Weyl integration.

    Computes the Higgs branch Hilbert series `HS_H(t; f)` of a 3d N=4
    quiver gauge theory `Q` by evaluating the plethystic exponential of the
    hypermultiplet representation minus the N=2 adjoint chiral F-term
    constraint contribution and integrating over the maximal torus of each
    gauge group using Weyl's integration formula. Gauge variables are
    eliminated sequentially via greedy minimum-degree variable elimination.
    When `wreathed`, `group`, or `generators` is supplied, delegates to
    `hilbert_series_higgs_branch_wreathed`. If the quiver contains a
    non-Lagrangian non-simply-laced bond or is not completely Higgsed, emits a
    `UserWarning` and returns `None`.

    Args:
        quiver (Quiver): The quiver diagram `Q`.
        order (int): Maximum truncation degree in `t`. Defaults to 10.
        refined (bool | Sequence[int]): If True, retains flavor fugacities. If
            a collection of flavor node indices, refines only those nodes.
            Defaults to False.
        unrefine_nodes (Sequence[int] | None, optional): Flavor node indices to
            exclude from refinement when `refined=True`. Defaults to None.
        fugacities (dict | Sequence | str | None, optional): Custom flavor
            fugacity mapping `{node_idx: symbols}` or symbol list. Defaults
            to None.
        as_list (bool): If True, returns a dense list of coefficients per `t^n`.
            Defaults to False.
        group (str | Sequence | None, optional): Discrete wreathing subgroup
            `Gamma subset Aut(Q)` specification. If not None, evaluates the
            wreathed Higgs branch Hilbert series. Defaults to None.
        subgroup (str | Sequence | None, optional): Alias for `group`
            specifying the discrete wreathing subgroup. Defaults to None.
        generators (list | None, optional): Permutation generators for the
            discrete wreathing subgroup `Gamma`. Defaults to None.
        wreathed (bool | Any, optional): If True (or a group specification),
            evaluates the wreathed Higgs branch Hilbert series. Defaults to
            False.
        decoupling_node (int | bool | None, optional): Unitary node index (or
            boolean toggle) at which an overall U(1) factor is decoupled in
            unframed unitary quivers. Defaults to None (automatic).
        double_charge (bool, optional): If True, rescales the R-charge grading
            `t -> t^2` in the returned `SeriesResult`. Defaults to False.
        max_mem_gb (float): Minimum free memory required to continue
            computation, in GB. Defaults to 0.0.
        max_terms (int): Maximum number of terms allowed in `PolySeries`
            accumulators. Defaults to 10_000_000.
        verbose (bool): If True, prints integration progress. Defaults to False.
        slansky (bool): If True, uses the Slansky ordering convention for
            Dynkin labels. Defaults to False.
        ungauge_mode (str, optional): Overall U(1) ungauging scheme
            (`"standard"` or `"fixed-charge"`). Defaults to `"standard"`.
        lattice_constraints (Sequence[dict[str, Any]] | None, optional):
            Linear determinant constraints on `U(N)` gauge factors. Defaults
            to `None`.
        discrete_gauging (dict | Sequence[dict] | None, optional): Discrete
            outer-automorphism (`Z_2` charge conjugation or `O(1)` parity)
            gauging specification(s). Defaults to `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) explaining why the Higgs branch Hilbert series is
            undefined when returning `None`. Defaults to `True`.

    Returns:
        list | SeriesResult | None: The evaluated Higgs branch Hilbert series,
        or `None` when the quiver is non-Lagrangian or not completely Higgsed.
    """
    q_hs_kwargs = getattr(quiver, "hs_kwargs", None) or (
        quiver.graph.graph.get("hs_kwargs")
        if hasattr(quiver, "graph") and hasattr(quiver.graph, "graph")
        else None
    )
    if isinstance(q_hs_kwargs, dict) and q_hs_kwargs:
        if refined is None and q_hs_kwargs.get("refined") is not None:
            refined = q_hs_kwargs["refined"]
        if unrefine_nodes is None and "unrefine_nodes" in q_hs_kwargs:
            unrefine_nodes = q_hs_kwargs["unrefine_nodes"]
        if fugacities is None and "fugacities" in q_hs_kwargs:
            fugacities = q_hs_kwargs["fugacities"]
        if group is None and "group" in q_hs_kwargs:
            group = q_hs_kwargs["group"]
        if subgroup is None and "subgroup" in q_hs_kwargs:
            subgroup = q_hs_kwargs["subgroup"]
        if generators is None and "generators" in q_hs_kwargs:
            generators = q_hs_kwargs["generators"]
        if wreathed is False and q_hs_kwargs.get("wreathed") is not None:
            wreathed = q_hs_kwargs["wreathed"]
        if decoupling_node is None and "decoupling_node" in q_hs_kwargs:
            decoupling_node = q_hs_kwargs["decoupling_node"]
        if not double_charge and q_hs_kwargs.get("double_charge"):
            double_charge = bool(q_hs_kwargs["double_charge"])
        if not slansky and q_hs_kwargs.get("slansky"):
            slansky = bool(q_hs_kwargs["slansky"])
        if ungauge_mode == "standard" and "ungauge_mode" in q_hs_kwargs:
            ungauge_mode = str(q_hs_kwargs["ungauge_mode"])
        if lattice_constraints is None and "lattice_constraints" in q_hs_kwargs:
            lattice_constraints = q_hs_kwargs["lattice_constraints"]
        if discrete_gauging is None and "discrete_gauging" in q_hs_kwargs:
            discrete_gauging = q_hs_kwargs["discrete_gauging"]
    if refined is None:
        refined = False

    hb_val, hb_reason = _diagnose_higgs_branch(quiver)
    if hb_val is None:
        if hb_reason is not None:
            _emit_user_warning(hb_reason, warn=warn, stacklevel=2)
        return None

    if subgroup is not None and group is None:
        group = subgroup
    if wreathed not in (False, None) and group is None:
        group = None if wreathed is True else wreathed
    if (
        (wreathed not in (False, None))
        or (group not in (False, None))
        or (generators is not None)
    ):
        return hilbert_series_higgs_branch_wreathed(
            quiver=quiver,
            order=order,
            refined=refined,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            as_list=as_list,
            group=None if group is True else group,
            generators=generators,
            decoupling_node=decoupling_node,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            max_terms=max_terms,
            verbose=verbose,
            slansky=slansky,
            ungauge_mode=ungauge_mode,
            lattice_constraints=lattice_constraints,
            discrete_gauging=discrete_gauging,
            warn=warn,
        )

    work_q, cc_gens, _flavor_refs, _has_dg = _normalize_discrete_gauging(
        quiver, discrete_gauging
    )
    cc_subsets = _expand_z2_generators(cc_gens)

    return _evaluate_hs_higgs(
        quiver=work_q,
        order=order,
        max_mem_gb=max_mem_gb,
        max_terms=max_terms,
        refined=refined,
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        as_list=as_list,
        verbose=verbose,
        slansky=slansky,
        decoupling_node=decoupling_node,
        double_charge=double_charge,
        ungauge_mode=ungauge_mode,
        lattice_constraints=lattice_constraints,
        cc_subsets=cc_subsets,
        warn=warn,
    )


def hilbert_series_higgs_branch_wreathed(
    quiver: Quiver,
    order: int = 10,
    refined: bool | list[int] | set[int] | tuple[int, ...] | None = None,
    unrefine_nodes: list[int] | set[int] | tuple[int, ...] | None = None,
    fugacities: Any = None,
    as_list: bool = False,
    group: Any = None,
    subgroup: Any = None,
    generators: list | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    max_terms: int = 10_000_000,
    verbose: bool = False,
    slansky: bool = False,
    ungauge_mode: str = "standard",
    lattice_constraints: (
        list[dict[str, Any]] | tuple[dict[str, Any], ...] | None
    ) = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    *,
    warn: bool = True,
) -> list | SeriesResult | None:
    """Evaluate the wreathed Higgs branch Hilbert series over `Gamma`.

    Computes the Molien--Weyl integral over the disconnected gauge group
    `G |><| Gamma` by averaging the `gamma`-twisted characters over the
    conjugacy classes of `Gamma`:

        HS[H(Q) / Gamma](t; f) = (1 / |Gamma|) sum_{gamma in Gamma}
            int_{T_{G^gamma}} dmu_{G^gamma}(x)
            det_{g_C}(1 - t^2 P(gamma) rho_adj(x))
            / det_{R_hyper}(1 - t P(gamma) rho_hyper(x, f))

    For each permutation `gamma in Gamma`, gauge nodes in a cycle `c` of
    length `L_c = |c|` collapse to a single diagonal gauge subgroup `G_{u_0}`
    with F-term denominator graded at `t^(2 L_c)`, while each directed edge
    or hyperedge orbit `O` of length `L_O` contributes via its cycle-holonomy
    character at `t^(L_O)`. If the quiver contains a non-Lagrangian
    non-simply-laced bond or is not completely Higgsed, emits a `UserWarning`
    and returns `None`.

    Args:
        quiver (Quiver): The quiver diagram `Q`.
        order (int): Maximum truncation degree in `t`. Defaults to 10.
        refined (bool | Sequence[int]): If True, retains `Gamma`-invariant
            flavor fugacities. If a collection of flavor node indices, refines
            only their `Gamma`-orbits. Defaults to False.
        unrefine_nodes (Sequence[int] | None, optional): Flavor node indices to
            exclude from refinement. Defaults to None.
        fugacities (dict | Sequence | str | None, optional): Custom flavor
            fugacity mapping `{node_idx: symbols}` or symbol list. Defaults
            to None.
        as_list (bool): If True, returns a dense list of coefficients per `t^n`.
            Defaults to False.
        group (str | Sequence | None, optional): Discrete wreathing subgroup
            `Gamma subset Aut(Q)` (group name, `SymmetryGroup`, single cycle
            list, or list of permutation elements). If None and `generators`
            is None, uses the full automorphism group `Aut(Q)`. Defaults to
            None.
        subgroup (str | Sequence | None, optional): Alias for `group`
            specifying the discrete wreathing subgroup. Defaults to None.
        generators (list | None, optional): Permutation generators used to
            construct `Gamma` when `group` is None. Defaults to None.
        decoupling_node (int | bool | None, optional): Unitary node index (or
            boolean toggle) at which an overall U(1) factor is decoupled in
            unframed unitary quivers. Defaults to None (automatic).
        double_charge (bool, optional): If True, rescales the R-charge grading
            `t -> t^2` in the returned `SeriesResult`. Defaults to False.
        max_mem_gb (float): Minimum free memory required to continue
            computation, in GB. Defaults to 0.0.
        max_terms (int): Maximum number of terms allowed in `PolySeries`
            accumulators. Defaults to 10_000_000.
        verbose (bool): If True, prints integration progress. Defaults to False.
        slansky (bool): If True, uses the Slansky ordering convention for
            Dynkin labels. Defaults to False.
        ungauge_mode (str, optional): Overall U(1) ungauging scheme
            (`"standard"` or `"fixed-charge"`). Defaults to `"standard"`.
        lattice_constraints (Sequence[dict[str, Any]] | None, optional):
            Linear determinant constraints on `U(N)` gauge factors. Defaults
            to `None`.
        discrete_gauging (dict | Sequence[dict] | None, optional): Discrete
            outer-automorphism (`Z_2` charge conjugation or `O(1)` parity)
            gauging specification(s). Defaults to `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) explaining why the wreathed Higgs branch Hilbert
            series is undefined when returning `None`. Defaults to `True`.

    Returns:
        list | SeriesResult | None: The wreathed Higgs branch Hilbert series,
        or `None` when the quiver is non-Lagrangian or not completely Higgsed.
    """
    q_hs_kwargs = getattr(quiver, "hs_kwargs", None) or (
        quiver.graph.graph.get("hs_kwargs")
        if hasattr(quiver, "graph") and hasattr(quiver.graph, "graph")
        else None
    )
    if isinstance(q_hs_kwargs, dict) and q_hs_kwargs:
        if refined is None and q_hs_kwargs.get("refined") is not None:
            refined = q_hs_kwargs["refined"]
        if unrefine_nodes is None and "unrefine_nodes" in q_hs_kwargs:
            unrefine_nodes = q_hs_kwargs["unrefine_nodes"]
        if fugacities is None and "fugacities" in q_hs_kwargs:
            fugacities = q_hs_kwargs["fugacities"]
        if group is None and "group" in q_hs_kwargs:
            group = q_hs_kwargs["group"]
        if subgroup is None and "subgroup" in q_hs_kwargs:
            subgroup = q_hs_kwargs["subgroup"]
        if generators is None and "generators" in q_hs_kwargs:
            generators = q_hs_kwargs["generators"]
        if decoupling_node is None and "decoupling_node" in q_hs_kwargs:
            decoupling_node = q_hs_kwargs["decoupling_node"]
        if not double_charge and q_hs_kwargs.get("double_charge"):
            double_charge = bool(q_hs_kwargs["double_charge"])
        if not slansky and q_hs_kwargs.get("slansky"):
            slansky = bool(q_hs_kwargs["slansky"])
        if ungauge_mode == "standard" and "ungauge_mode" in q_hs_kwargs:
            ungauge_mode = str(q_hs_kwargs["ungauge_mode"])
        if lattice_constraints is None and "lattice_constraints" in q_hs_kwargs:
            lattice_constraints = q_hs_kwargs["lattice_constraints"]
        if discrete_gauging is None and "discrete_gauging" in q_hs_kwargs:
            discrete_gauging = q_hs_kwargs["discrete_gauging"]
    if refined is None:
        refined = False

    hb_val, hb_reason = _diagnose_higgs_branch(quiver)
    if hb_val is None:
        if hb_reason is not None:
            _emit_user_warning(hb_reason, warn=warn, stacklevel=2)
        return None

    work_q, cc_gens, _flavor_refs, _has_dg = _normalize_discrete_gauging(
        quiver, discrete_gauging
    )
    cc_subsets = _expand_z2_generators(cc_gens)

    if subgroup is not None and group is None:
        group = subgroup
    group_elements = _resolve_wreathing_group(
        work_q, group=group, generators=generators
    )
    return _average_twisted_hs_higgs(
        quiver=work_q,
        group=group_elements,
        order=order,
        max_mem_gb=max_mem_gb,
        max_terms=max_terms,
        refined=refined,
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        as_list=as_list,
        verbose=verbose,
        slansky=slansky,
        decoupling_node=decoupling_node,
        double_charge=double_charge,
        ungauge_mode=ungauge_mode,
        lattice_constraints=lattice_constraints,
        cc_subsets=cc_subsets,
        warn=warn,
    )
