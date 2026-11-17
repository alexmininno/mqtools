"""Unified multi-branch Hilbert series orchestration interface.

Provides the top-level `hilbert_series` dispatcher that evaluates either the
Coulomb branch (`HS_C`), the Higgs branch (`HS_H`), or both moduli space
branches simultaneously for a 3d N=4 quiver gauge theory `Q`. Also defines
`_CallableHilbertSeriesModule` so that `mqtools.hilbert_series` remains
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
from .branches.higgs.core import (
    hilbert_series_higgs_branch,
    hilbert_series_higgs_branch_wreathed,
)
from .result import SeriesResult


if TYPE_CHECKING:
    from ...quiver import Quiver


def hilbert_series(
    quiver: Quiver,
    branch: str = "coulomb",
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
    as_list: bool = False,
    group: str | list | bool | None = None,
    subgroup: str | list | bool | None = None,
    generators: list | None = None,
    wreathed: bool | str | list | None = False,
    max_flux: int | dict[int, int] | None = None,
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
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict] | None = None,
    discrete_gauging: dict | Sequence[dict] | None = None,
    warn: bool = True,
    **kwargs,
) -> list | SeriesResult | tuple | None:
    """Evaluate the Hilbert series of the Coulomb, Higgs, or both branches.

    Dispatches the evaluation of the moduli space Hilbert series for a
    3d N=4 quiver gauge theory `Q` according to the `branch` selector:

    1. **Coulomb branch** (`branch="coulomb"`, `"cb"`, `"wreathed_coulomb"`,
       or `"wreathed_cb"`):
       When `wreathed=False`, `group=None`, and `generators=None`, evaluates
       the standard monopole formula:

           HS_C(t, z) = sum_m t^(2 Delta(m)) z^(J(m)) P_G(m; t)

       via `hilbert_series_coulomb_branch`. When `wreathed`, `group`,
       `generators`, or `branch="wreathed_coulomb"` is supplied, evaluates
       the discrete wreathing orbifold projection `C(Q) / Gamma` via
       `hilbert_series_coulomb_branch_wreathed`.
    2. **Higgs branch** (`branch="higgs"`, `"hb"`, `"wreathed_higgs"`, or
       `"wreathed_hb"`): Evaluates the Molien--Weyl plethystic integral over
       the hypermultiplet and F-term representations via
       `hilbert_series_higgs_branch` (or
       `hilbert_series_higgs_branch_wreathed` when `wreathed`, `group`,
       `generators`, or `branch="wreathed_higgs"` is passed).
    3. **Both branches** (`branch="both"`, `"all"`, `"wreathed_both"`, or
       `"wreathed_all"`): Evaluates and returns the ordered pair
       `(HS_C, HS_H)`.

    Args:
        quiver (Quiver): The quiver graph `Q` of the gauge theory.
        branch (str, optional): Target moduli space branch selector:
            `"coulomb"` (or `"cb"`), `"wreathed_coulomb"` (or
            `"wreathed_cb"`), `"higgs"` (or `"hb"`), `"wreathed_higgs"`
            (or `"wreathed_hb"`), or `"both"` (or `"all"`,
            `"wreathed_both"`). Case-insensitive. Defaults to `"coulomb"`.
        order (int | float | None, optional): Maximum truncation degree in the
            grading variable `t`. Defaults to 10.
        refined (bool | Sequence[int] | set[int], optional): If True, retains
            topological fugacities `z_i` on the Coulomb branch or flavor
            fugacities on the Higgs branch. If a sequence or set of node
            indices is passed, refines only those nodes. Defaults to False.
        as_list (bool, optional): If True, returns the expansion coefficients
            as a dense list instead of a `SeriesResult`. Defaults to False.
        group (str | list | bool | None, optional): Discrete wreathing group
            identifier or list of permutation elements for wreathed Coulomb or
            Higgs branch evaluations. Defaults to None.
        subgroup (str | list | bool | None, optional): Alias for `group`
            specifying the discrete wreathing subgroup. Defaults to None.
        generators (list | None, optional): Explicit permutation generators for
            the discrete wreathing group `Gamma`. Defaults to None.
        wreathed (bool | str | list | None, optional): If True (or a group
            specification), evaluates the wreathed Hilbert series on the
            requested branch(es). Defaults to False.
        max_flux (int | dict[int, int] | None, optional): Uniform magnetic
            flux cutoff, per-node `{node_idx: bound}` mapping, or `None` for
            automatic lacing-scaled per-node bounds on the Coulomb branch.
            Defaults to `None`.
        decoupling_node (int | bool | None, optional): Node index (or boolean
            selector) at which an overall `U(1)` gauge factor is decoupled,
            preferring a long `U(N)` cut-vertex when auto-selected. Defaults
            to `None`.
        double_charge (bool, optional): If True, rescales the R-charge
            grading `t -> t^2` so half-integer conformal dimensions map to
            integer powers. Defaults to False.
        max_mem_gb (float, optional): Maximum memory allocation cap in
            gigabytes for dynamic programming states or `PolySeries` caches
            (0.0 disables the cap). Defaults to 0.0.
        dp_width_threshold (int, optional): Maximum cutwidth threshold below
            which dynamic programming is selected over depth-first search on
            the Coulomb branch. Defaults to 5.
        dp_state_threshold (int, optional): Maximum estimated state-space
            cardinality for dynamic programming on the Coulomb branch. Defaults
            to 1000000.
        num_cpus (int, optional): Number of parallel worker threads for Numba
            DFS kernels. Defaults to 1.
        force_dfs (bool, optional): If True, bypasses dynamic programming and
            forces depth-first search on the Coulomb branch. Defaults to False.
        max_terms (int, optional): Maximum intermediate term count allowed
            during Higgs branch `PolySeries` expansion. Defaults to
            10_000_000.
        verbose (bool, optional): If True, prints intermediate integration
            progress on the Higgs branch. Defaults to False.
        slansky (bool): If True, orders flavor Dynkin labels in the
            Slansky convention on the Higgs branch. Defaults to False.
        unrefine_nodes (Sequence[int] | int | None, optional): Node index or
            indices to exclude from refinement during evaluation. Defaults to
            None.
        fugacities (dict | Sequence | None, optional): Custom fugacity names or
            symbols for refined nodes. Defaults to None.
        ungauge_mode (str, optional): Overall `U(1)` ungauging scheme
            (`"standard"` or `"fixed-charge"`). Defaults to `"standard"`.
        lattice_constraints (Sequence[dict] | None, optional): Linear
            constraints on `U(N)` magnetic trace sums (or dual `U(1)`
            Higgs-branch central fugacities) of the form
            `[{"terms": [{"node": idx, "coeff": c}, ...]}]`. Defaults to
            `None`.
        discrete_gauging (dict | Sequence[dict] | None, optional): Discrete
            group gauging specification(s) on the Coulomb branch (cyclic
            magnetic lattice extension `Z_q` or charge conjugation `Z_2`).
            Defaults to `None`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            (`UserWarning`) notices when encountering non-Lagrangian edges,
            incomplete Higgsing, or mixed orthosymplectic-unitary refinement.
            Defaults to `True`.
        **kwargs: Additional keyword arguments forwarded to the underlying
            branch evaluator.

    Returns:
        list | SeriesResult | tuple | None: The evaluated Hilbert series as a
        coefficient list or `SeriesResult` for a single branch (or `None` with
        a `UserWarning` when the Higgs branch is undefined), or a 2-tuple
        `(hs_coulomb, hs_higgs)` when `branch` is `"both"` or `"all"`.

    Raises:
        ValueError: If `branch` is not a recognized branch selector.
    """
    q_hs_kw = getattr(quiver, "hs_kwargs", None) or (
        quiver.graph.graph.get("hs_kwargs")
        if hasattr(quiver, "graph") and hasattr(quiver.graph, "graph")
        else None
    )
    if isinstance(q_hs_kw, dict) and q_hs_kw:
        if branch == "coulomb" and "branch" in q_hs_kw:
            branch = str(q_hs_kw["branch"])
        if refined is None and q_hs_kw.get("refined") is not None:
            refined = q_hs_kw["refined"]
        if unrefine_nodes is None and "unrefine_nodes" in q_hs_kw:
            unrefine_nodes = q_hs_kw["unrefine_nodes"]
        if fugacities is None and "fugacities" in q_hs_kw:
            fugacities = q_hs_kw["fugacities"]
        if group is None and "group" in q_hs_kw:
            group = q_hs_kw["group"]
        if subgroup is None and "subgroup" in q_hs_kw:
            subgroup = q_hs_kw["subgroup"]
        if generators is None and "generators" in q_hs_kw:
            generators = q_hs_kw["generators"]
        if wreathed is False and q_hs_kw.get("wreathed") is not None:
            wreathed = q_hs_kw["wreathed"]
        if max_flux is None and "max_flux" in q_hs_kw:
            max_flux = q_hs_kw["max_flux"]
        if decoupling_node is None and "decoupling_node" in q_hs_kw:
            decoupling_node = q_hs_kw["decoupling_node"]
        if not double_charge and q_hs_kw.get("double_charge"):
            double_charge = bool(q_hs_kw["double_charge"])
        if not slansky and q_hs_kw.get("slansky"):
            slansky = bool(q_hs_kw["slansky"])
        if ungauge_mode == "standard" and "ungauge_mode" in q_hs_kw:
            ungauge_mode = str(q_hs_kw["ungauge_mode"])
        if lattice_constraints is None and "lattice_constraints" in q_hs_kw:
            lattice_constraints = q_hs_kw["lattice_constraints"]
        if discrete_gauging is None and "discrete_gauging" in q_hs_kw:
            discrete_gauging = q_hs_kw["discrete_gauging"]
        if "half_integer" in q_hs_kw and "half_integer" not in kwargs:
            kwargs = dict(kwargs)
            kwargs["half_integer"] = q_hs_kw["half_integer"]
    if refined is None:
        refined = False

    b = branch.strip().lower()
    valid_branches = (
        "coulomb",
        "cb",
        "wreathed",
        "wreathed_coulomb",
        "wreathed_cb",
        "higgs",
        "hb",
        "wreathed_higgs",
        "wreathed_hb",
        "both",
        "all",
        "wreathed_both",
        "wreathed_all",
    )
    if b not in valid_branches:
        raise ValueError(
            f"Unknown branch '{branch}'. Expected 'coulomb' ('cb'), "
            f"'wreathed_coulomb' ('wreathed_cb'), 'higgs' ('hb'), "
            f"'wreathed_higgs' ('wreathed_hb'), or 'both' ('all')."
        )

    if subgroup is not None and group is None:
        group = subgroup

    if "wreathing" in kwargs or "wreath_group" in kwargs:
        w_kw = kwargs.pop("wreathing", kwargs.pop("wreath_group", None))
        if group is None and w_kw not in (False, None):
            group = True if w_kw is True else w_kw

    if wreathed not in (False, None) and group is None:
        group = True if wreathed is True else wreathed

    is_wreathed = (
        b
        in (
            "wreathed",
            "wreathed_coulomb",
            "wreathed_cb",
            "wreathed_higgs",
            "wreathed_hb",
            "wreathed_both",
            "wreathed_all",
        )
        or (wreathed not in (False, None))
        or (group not in (False, None))
        or (generators is not None)
    )
    eff_group = None if group is True else group

    hs_cb = None
    if b in (
        "coulomb",
        "cb",
        "wreathed",
        "wreathed_coulomb",
        "wreathed_cb",
        "both",
        "all",
        "wreathed_both",
        "wreathed_all",
    ):
        if is_wreathed:
            hs_cb = hilbert_series_coulomb_branch_wreathed(
                quiver,
                order=order,
                refined=refined,
                as_list=as_list,
                group=eff_group,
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
                ungauge_mode=ungauge_mode,
                lattice_constraints=lattice_constraints,
                discrete_gauging=discrete_gauging,
                warn=warn,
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
                ungauge_mode=ungauge_mode,
                lattice_constraints=lattice_constraints,
                discrete_gauging=discrete_gauging,
                warn=warn,
                **kwargs,
            )
        if b in (
            "coulomb",
            "cb",
            "wreathed",
            "wreathed_coulomb",
            "wreathed_cb",
        ):
            return hs_cb

    higgs_order = 10 if order is None else int(order)
    hb_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in ("half_integer", "parity", "discrete_theta")
    }
    if is_wreathed:
        hs_hb = hilbert_series_higgs_branch_wreathed(
            quiver,
            order=higgs_order,
            refined=refined,
            as_list=as_list,
            group=eff_group,
            generators=generators,
            decoupling_node=decoupling_node,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            max_terms=max_terms,
            verbose=verbose,
            slansky=slansky,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            ungauge_mode=ungauge_mode,
            lattice_constraints=lattice_constraints,
            discrete_gauging=discrete_gauging,
            warn=warn,
            **hb_kwargs,
        )
    else:
        hs_hb = hilbert_series_higgs_branch(
            quiver,
            order=higgs_order,
            refined=refined,
            as_list=as_list,
            decoupling_node=decoupling_node,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            max_terms=max_terms,
            verbose=verbose,
            slansky=slansky,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            ungauge_mode=ungauge_mode,
            lattice_constraints=lattice_constraints,
            discrete_gauging=discrete_gauging,
            warn=warn,
            **hb_kwargs,
        )
    if b in ("higgs", "hb", "wreathed_higgs", "wreathed_hb"):
        return hs_hb

    return (hs_cb, hs_hb)


class _CallableHilbertSeriesModule(types.ModuleType):
    """Callable module wrapper for `mqtools.hilbert_series(q, ...)`."""

    def __call__(self, *args, **kwargs):
        """Forward direct module calls to `hilbert_series`.

        Args:
            *args: Positional arguments forwarded to `hilbert_series`.
            **kwargs: Keyword arguments forwarded to `hilbert_series`.

        Returns:
            list | sp.Expr | tuple: Output of `hilbert_series`.
        """
        return hilbert_series(*args, **kwargs)


__all__ = ["_CallableHilbertSeriesModule", "hilbert_series"]
