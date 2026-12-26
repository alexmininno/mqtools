"""Unified multi-branch Hilbert series orchestration interface.

Provides the top-level `hilbert_series` dispatcher that evaluates either the
Coulomb branch (`HS_C`), the Higgs branch (`HS_H`), or both moduli space
branches simultaneously for a 3d N=4 quiver gauge theory `Q`. Also defines
`_CallableHilbertSeriesModule` so that `mqtools.hilbert_series` remains
directly callable while preserving submodule access.
"""

from __future__ import annotations

import inspect
import types
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .branches.coulomb.core import (
    hilbert_series_coulomb_branch,
    hilbert_series_coulomb_branch_wreathed,
)
from .branches.higgs.core import (
    hilbert_series_higgs_branch,
    hilbert_series_higgs_branch_wreathed,
)
from .result import SeriesResult
from .utils.utils import _validate_hs_order, _with_quiver_hs_kwargs


if TYPE_CHECKING:
    from ..quiver import Quiver
    from ..union import QuiverUnion


@_with_quiver_hs_kwargs()
def hilbert_series(
    quiver: Quiver | QuiverUnion,
    branch: str = "coulomb",
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | str | None = None,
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
    half_integer: (
        bool
        | Sequence[int]
        | set[int]
        | frozenset[int]
        | dict[int, int | bool]
        | None
    ) = None,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
    baryonic_flux: Mapping[int, int] | Sequence[int] | bool | None = None,
    method: str = "auto",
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

           HS_C(t, z) = sum_m t^(Delta(m)) z^(J(m)) P_G(t; m)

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
        quiver (Quiver | QuiverUnion): The quiver graph `Q` or multi-cone
            `QuiverUnion` of the gauge theory.
        branch (str, optional): Target moduli space branch selector:
            `"coulomb"` (or `"cb"`), `"wreathed_coulomb"` (or
            `"wreathed_cb"`), `"higgs"` (or `"hb"`), `"wreathed_higgs"`
            (or `"wreathed_hb"`), or `"both"` (or `"all"`,
            `"wreathed_both"`). Case-insensitive. Defaults to `"coulomb"`.
        order (int | float | None, optional): Maximum truncation degree in the
            grading variable `t`. Defaults to 10.
        refined (bool | Sequence[int] | set[int] | str | None, optional): If
            True, retains topological fugacities `z_i` on the Coulomb branch or
            flavor fugacities on the Higgs branch. Pass `'w'` on the Coulomb
            branch to retain only the discrete `Z_2` parity fugacity `w`. If a
            sequence or set of node indices is passed, refines only those
            nodes. Defaults to `None` (inherits
            `quiver.hs_kwargs.get("refined", False)`).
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
        half_integer (bool | Sequence[int] | set[int] | dict | None, optional):
            Half-integer magnetic flux coset specification on the Coulomb
            branch (`True`, `False`, `None`, or a Dirac-admissible subset or
            `{node_id: phase}` mapping). Defaults to `None`.
        cyclic_quotient (int | Sequence[int] | Mapping[int, int] | None):
            Cyclic center-quotient magnetic flux coset specification on the
            Coulomb branch (`None`, integer `k >= 1`, sequence of gauge node
            indices, or `{node_id: divisor}` mapping). Defaults to `None`.
        baryonic_flux (Mapping[int, int] | Sequence[int] | bool | None):
            Baryonic `U(1)_B` background flux sector `{node_id: m_B}` or
            baryonic fugacity `b{u}` summation selector (`True` or sequence of
            `SU(N)` gauge node indices) on the Coulomb branch. Defaults to
            `None`.
        method (str, optional): Coulomb branch evaluation strategy (`"auto"`,
            `"monopole"`, or `"hall_littlewood"`). Ignored on the Higgs branch
            when `branch="both"`. Defaults to `"auto"`.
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
        TypeError: If `branch` is not a `str` or `order` is not a real number.
        ValueError: If `branch` is not a recognized branch selector or `order`
            is negative or non-finite.
    """
    order = _validate_hs_order(order)
    if refined is None:
        refined = False

    if not isinstance(branch, str):
        raise TypeError(
            f"branch must be a string selector, got {type(branch).__name__}."
        )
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
    if b in ("higgs", "hb", "wreathed_higgs", "wreathed_hb") and (
        method != "auto"
    ):
        raise ValueError(
            "method is only supported on the Coulomb branch ('coulomb'), "
            "not 'higgs'."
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

    cb_only_keys = {
        "half_integer",
        "cyclic_quotient",
        "baryonic_flux",
        "method",
        "max_flux",
        "dp_width_threshold",
        "dp_state_threshold",
        "num_cpus",
        "force_dfs",
    }
    hb_only_or_meta_keys = {
        "max_terms",
        "verbose",
        "slansky",
        "parity",
        "discrete_theta",
        "flavor_reflection",
    }
    cb_kwargs = {
        k: v for k, v in kwargs.items() if k not in hb_only_or_meta_keys
    }
    hb_excluded = cb_only_keys | {
        "parity",
        "discrete_theta",
        "flavor_reflection",
    }
    hb_kwargs = {k: v for k, v in kwargs.items() if k not in hb_excluded}

    from ..union import QuiverUnion

    if isinstance(quiver, QuiverUnion):
        union_common: dict[str, Any] = {
            "refined": refined,
            "as_list": as_list,
            "group": eff_group if is_wreathed else group,
            "subgroup": subgroup,
            "generators": generators,
            "wreathed": wreathed,
            "decoupling_node": decoupling_node,
            "double_charge": double_charge,
            "max_mem_gb": max_mem_gb,
            "unrefine_nodes": unrefine_nodes,
            "fugacities": fugacities,
            "ungauge_mode": ungauge_mode,
            "lattice_constraints": lattice_constraints,
            "discrete_gauging": discrete_gauging,
            "warn": warn,
        }
        union_cb_only: dict[str, Any] = {
            "max_flux": max_flux,
            "dp_width_threshold": dp_width_threshold,
            "dp_state_threshold": dp_state_threshold,
            "num_cpus": num_cpus,
            "force_dfs": force_dfs,
            "half_integer": half_integer,
            "cyclic_quotient": cyclic_quotient,
            "baryonic_flux": baryonic_flux,
            "method": method,
            **cb_kwargs,
        }
        union_hb_only: dict[str, Any] = {
            "max_terms": max_terms,
            "verbose": verbose,
            "slansky": slansky,
            **hb_kwargs,
        }
        if b in (
            "coulomb",
            "cb",
            "wreathed",
            "wreathed_coulomb",
            "wreathed_cb",
        ):
            return quiver.hilbert_series(
                branch="coulomb",
                order=order,
                **union_common,
                **union_cb_only,
            )
        if b in ("higgs", "hb", "wreathed_higgs", "wreathed_hb"):
            return quiver.hilbert_series(
                branch="higgs",
                order=int(order),
                **union_common,
                **union_hb_only,
            )
        return quiver.hilbert_series(
            branch="both",
            order=order,
            **union_common,
            **union_cb_only,
            **union_hb_only,
        )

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
            if baryonic_flux is not None:
                raise ValueError(
                    "baryonic_flux is not supported for wreathed Coulomb "
                    "branch evaluations."
                )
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
                half_integer=half_integer,
                cyclic_quotient=cyclic_quotient,
                ungauge_mode=ungauge_mode,
                lattice_constraints=lattice_constraints,
                discrete_gauging=discrete_gauging,
                method=method,
                warn=warn,
                **cb_kwargs,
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
                half_integer=half_integer,
                cyclic_quotient=cyclic_quotient,
                baryonic_flux=baryonic_flux,
                ungauge_mode=ungauge_mode,
                lattice_constraints=lattice_constraints,
                discrete_gauging=discrete_gauging,
                method=method,
                warn=warn,
                **cb_kwargs,
            )
        if b in (
            "coulomb",
            "cb",
            "wreathed",
            "wreathed_coulomb",
            "wreathed_cb",
        ):
            return hs_cb

    higgs_order = int(order)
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

    __signature__ = inspect.signature(hilbert_series)
    __doc__ = hilbert_series.__doc__

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Forward direct module calls to `hilbert_series`.

        Args:
            *args (Any): Positional arguments forwarded to `hilbert_series`.
            **kwargs (Any): Keyword arguments forwarded to `hilbert_series`.

        Returns:
            list | SeriesResult | tuple | None: Output of `hilbert_series`.
        """
        return hilbert_series(*args, **kwargs)


__all__ = ["_CallableHilbertSeriesModule", "hilbert_series"]
