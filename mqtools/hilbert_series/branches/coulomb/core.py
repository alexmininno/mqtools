"""Core orchestration routines for Coulomb branch Hilbert series.

Provides entry points for computing unrefined and refined Coulomb branch
Hilbert series and wreathed discrete quotient averages for 3d N=4 quivers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import sympy as sp

from ....utils import _emit_user_warning
from ...result import SeriesResult
from .evaluation import (
    _average_twisted_hs,
    _evaluate_hs_coulomb,
    _resolve_refined_set,
)
from .utils import _resolve_half_integer_coset


if TYPE_CHECKING:
    from mqtools.quiver import Quiver


def _combine_flux_series(
    hs_int: list | sp.Expr,
    hs_half: list | sp.Expr,
    as_list: bool,
    refined: bool,
) -> list | sp.Expr:
    """Combines integer and half-integer flux sector Hilbert series.

    For orthosymplectic quivers, integer and half-integer magnetic fluxes
    contribute respectively to integer and half-integer powers of t. When
    `refined=True`, the half-integer sector is weighted by the discrete
    Z2 magnetic flux parity fugacity `w`. When `refined=False`, `w = 1`.

    Args:
        hs_int (list | sp.Expr): Series from integer flux sector.
        hs_half (list | sp.Expr): Series from half-integer flux sector.
        as_list (bool): Whether the inputs/outputs are coefficient lists.
        refined (bool): Whether discrete fugacity `w` is preserved.

    Returns:
        list | sp.Expr: Unified series.
    """
    if as_list:
        max_len = max(len(hs_int), len(hs_half))
        pad_int = list(hs_int) + [0] * (max_len - len(hs_int))
        pad_half = list(hs_half) + [0] * (max_len - len(hs_half))
        if refined:
            w = sp.Symbol("w", positive=True)
            return [
                sp.expand(sp.sympify(a) + sp.sympify(b) * w)
                for a, b in zip(pad_int, pad_half, strict=False)
            ]
        else:
            return [
                int(a) + int(b)
                if (
                    isinstance(a, (int, np.integer))
                    and isinstance(b, (int, np.integer))
                )
                else sp.expand(sp.sympify(a) + sp.sympify(b))
                for a, b in zip(pad_int, pad_half, strict=False)
            ]
    else:
        if refined:
            w = sp.Symbol("w", positive=True)
            return sp.expand(hs_int + w * hs_half)
        else:
            return sp.expand(hs_int + hs_half)


def _postprocess_coulomb_result(
    quiver: Quiver,
    res: list[Any] | sp.Expr,
    order: int | float | None,
    as_list: bool,
    eff_refined: bool | Sequence[int] | set[int],
    unrefine_nodes: Sequence[int] | int | None,
    fugacities: dict[Any, Any] | Sequence[Any] | None,
    double_charge: bool,
    branch: str,
    has_ortho: bool,
) -> list[Any] | SeriesResult:
    """Wrap Coulomb branch output in SeriesResult and apply fugacities.

    Args:
        quiver (Quiver): Quiver object for which the Coulomb branch series was
            computed.
        res (list[Any] | sp.Expr): Raw coefficient list or symbolic rational
            expression returned by the Coulomb branch evaluator.
        order (int | float | None): Maximum monopole scaling dimension for
            series truncation, or `np.inf` / `None` for exact evaluation.
        as_list (bool): If `True`, returns the raw list of series
            coefficients.
        eff_refined (bool | Sequence[int] | set[int]): Effective refinement
            flag or collection of refined gauge node indices.
        unrefine_nodes (Sequence[int] | int | None): Node index or sequence of
            node indices whose topological fugacities are specialized to 1.
        fugacities (dict[Any, Any] | Sequence[Any] | None): Custom topological
            fugacity mapping or sequence.
        double_charge (bool): Whether exponents of `t` use the doubled
            U(1)_R charge convention `2*Delta`.
        branch (str): Moduli space branch identifier passed to
            `SeriesResult`.
        has_ortho (bool): Whether the quiver contains orthosymplectic gauge or
            flavor nodes.

    Returns:
        list[Any] | SeriesResult: Raw coefficient list when `as_list` is
        `True`, or a wrapped `SeriesResult` instance otherwise.
    """
    if as_list and isinstance(res, list) and fugacities is None:
        return res

    node_fugacities: dict[int, tuple[sp.Symbol, ...]] = {}
    if not has_ortho:
        refined_set = _resolve_refined_set(quiver, eff_refined, unrefine_nodes)
        free_by_name = (
            {s.name: s for s in res.free_symbols}
            if isinstance(res, sp.Basic)
            else {}
        )
        for n in sorted(refined_set):
            if f"z{n}" in free_by_name:
                node_fugacities[n] = (free_by_name[f"z{n}"],)
            elif f"z_{n}" in free_by_name:
                node_fugacities[n] = (free_by_name[f"z_{n}"],)
            elif not free_by_name:
                node_fugacities[n] = (sp.Symbol(f"z{n}", positive=True),)

    sub_dict: dict[Any, Any] = {}
    if fugacities is not None:
        if isinstance(fugacities, dict):
            for k, v in fugacities.items():
                if isinstance(v, str):
                    v_sym = sp.Symbol(v, positive=True)
                elif isinstance(v, (list, tuple)) and len(v) == 1:
                    v_sym = (
                        sp.Symbol(v[0], positive=True)
                        if isinstance(v[0], str)
                        else sp.sympify(v[0])
                    )
                else:
                    v_sym = sp.sympify(v)

                if isinstance(k, (int, np.integer)):
                    k_int = int(k)
                    for nm in (f"z{k_int}", f"z_{k_int}"):
                        sub_dict[sp.Symbol(nm, positive=True)] = v_sym
                        sub_dict[sp.Symbol(nm)] = v_sym
                    if isinstance(v_sym, sp.Symbol):
                        node_fugacities[k_int] = (v_sym,)
                elif isinstance(k, str):
                    sub_dict[sp.Symbol(k, positive=True)] = v_sym
                    sub_dict[sp.Symbol(k)] = v_sym
                    if k.startswith("z_") and k[2:].isdigit():
                        idx_k = int(k[2:])
                        sub_dict[sp.Symbol(f"z{idx_k}", positive=True)] = v_sym
                        sub_dict[sp.Symbol(f"z{idx_k}")] = v_sym
                        if isinstance(v_sym, sp.Symbol):
                            node_fugacities[idx_k] = (v_sym,)
                    elif k.startswith("z") and k[1:].isdigit():
                        idx_k = int(k[1:])
                        sub_dict[sp.Symbol(f"z_{idx_k}", positive=True)] = v_sym
                        sub_dict[sp.Symbol(f"z_{idx_k}")] = v_sym
                        if isinstance(v_sym, sp.Symbol):
                            node_fugacities[idx_k] = (v_sym,)
                elif isinstance(k, sp.Basic):
                    sub_dict[k] = v_sym
        elif isinstance(fugacities, (list, tuple, str)):
            if isinstance(fugacities, str):
                import re

                fugacities = [
                    tok.strip()
                    for tok in re.split(r"[,\s]+", fugacities.strip())
                    if tok.strip()
                ]
            if has_ortho and len(fugacities) >= 1:
                v0 = fugacities[0]
                v_sym = (
                    sp.Symbol(v0, positive=True)
                    if isinstance(v0, str)
                    else sp.sympify(v0)
                )
                sub_dict[sp.Symbol("w", positive=True)] = v_sym
                sub_dict[sp.Symbol("w")] = v_sym
            else:
                active_nodes = sorted(node_fugacities.keys())
                for n_idx, v in zip(active_nodes, fugacities, strict=False):
                    v_sym = (
                        sp.Symbol(v, positive=True)
                        if isinstance(v, str)
                        else sp.sympify(v)
                    )
                    for nm in (f"z{n_idx}", f"z_{n_idx}"):
                        sub_dict[sp.Symbol(nm, positive=True)] = v_sym
                        sub_dict[sp.Symbol(nm)] = v_sym
                    if isinstance(v_sym, sp.Symbol):
                        node_fugacities[n_idx] = (v_sym,)
        if sub_dict and isinstance(res, sp.Basic):
            res = sp.expand(res.subs(sub_dict))

    if isinstance(res, list):
        if sub_dict:
            return [
                sp.expand(sp.sympify(item).subs(sub_dict))
                if isinstance(item, sp.Basic)
                else item
                for item in res
            ]
        return res

    sr = SeriesResult(
        res,
        grading_var=sp.Symbol("t", positive=True),
        order=order,
        branch=branch,
        node_fugacities=node_fugacities,
        double_charge=double_charge,
    )
    if as_list:
        return sr.to_list(order=order)
    return sr


def hilbert_series_coulomb_branch(
    quiver: Quiver,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] = False,
    as_list: bool = False,
    max_flux: int | dict[int, int] | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    half_integer: (
        bool
        | Sequence[int]
        | set[int]
        | frozenset[int]
        | dict[int, int | bool]
        | None
    ) = None,
    group: str | list | bool | None = None,
    subgroup: str | list | bool | None = None,
    generators: list | None = None,
    wreathed: bool | str | list | None = False,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Computes the Coulomb Branch Hilbert Series of the given quiver theory.

    This function implements the monopole formula. It automatically determines
    whether to use a Dynamic Programming (DP) algorithm or Depth-First Search
    (DFS) algorithm based on the estimated computational complexity (width of
    the gauge node dependency graph). For orthosymplectic quivers, it evaluates
    both integer and half-integer flux sectors. When `wreathed`, `group`, or
    `generators` is supplied, delegates to
    `hilbert_series_coulomb_branch_wreathed`.

    Args:
        quiver (Quiver): The quiver diagram object.
        order (int | float | None): The maximum order of the t expansion.
            Defaults to 10.
        refined (bool | Sequence[int] | set[int]): If True, retains global
            symmetry fugacities (topological fugacities) for all unitary gauge
            nodes. If a sequence or set of node indices is given, refines only
            those nodes. Defaults to False.
        as_list (bool): If True, returns a list of coefficients. If False,
            returns a `SeriesResult` object. Defaults to False.
        max_flux (int | dict[int, int] | None, optional): Uniform magnetic
            flux cutoff, per-node `{node_idx: bound}` mapping, or `None` for
            automatic lacing-scaled per-node bounds. Defaults to `None`.
        decoupling_node (int | bool | None, optional): Gauge node index or
            boolean selector for decoupling an overall `U(1)` gauge factor.
            When `None` or `True`, selects a long `U(N)` node preferring the
            optimal cut-vertex. Defaults to `None`.
        double_charge (bool, optional): Whether magnetic monopole charges are
            doubled in orthosymplectic quivers. Defaults to False.
        max_mem_gb (float): Maximum memory in GB allowed for the DP state
            space (0.0 disables the cap). Defaults to 0.0.
        dp_width_threshold (int): Max dependency width before switching to DFS.
            Defaults to 5.
        dp_state_threshold (int): Max expected DP states before switching to
            DFS. Defaults to 1000000.
        num_cpus (int): Number of CPU threads to use for parallel Numba
            execution. Defaults to 1.
        force_dfs (bool): If True, forces the use of the DFS algorithm.
            Defaults to False.
        unrefine_nodes (Sequence[int] | int | None, optional): Gauge node
            index or indices whose topological fugacity is set to 1 during
            kernel evaluation. Defaults to None.
        fugacities (dict | Sequence | None, optional): Custom topological
            fugacity names or symbols, specified either as a mapping
            `{node_id: name_or_symbol}` or a sequence. Defaults to None.
        half_integer (bool | Sequence[int] | set[int] | dict | None, optional):
            Half-integer magnetic flux sector specification. If `True`, sums
            over both integer and Dirac-admissible half-integer flux sectors.
            If a sequence, set, or `{node_id: phase}` mapping is given,
            shifts only the specified Dirac-admissible subset of gauge nodes
            by `1/2` in the nontrivial coset. If `False`, sums only over the
            integer flux sector. If `None`, defaults to `True` when
            orthosymplectic gauge nodes are present without any `SO(2r+1)`
            gauge nodes, and `False` otherwise. Defaults to `None`.
        group (str | list | bool | None, optional): Discrete wreathing subgroup
            specification. Defaults to None.
        subgroup (str | list | bool | None, optional): Alias for `group`
            specifying the discrete wreathing subgroup. Defaults to None.
        generators (list | None, optional): Explicit permutation generators for
            discrete wreathing. Defaults to None.
        wreathed (bool | str | list | None, optional): If True (or a group
            specification), evaluates the wreathed Coulomb branch Hilbert
            series. Defaults to False.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`s
            (`UserWarning`) for `'Ugly'` or `'Bad'` quiver balance or mixed
            orthosymplectic-unitary refinement. Defaults to `True`.

    Returns:
        list | SeriesResult: The evaluated Coulomb branch Hilbert series.
    """
    if subgroup is not None and group is None:
        group = subgroup
    if wreathed not in (False, None) and group is None:
        group = None if wreathed is True else wreathed
    if (
        (wreathed not in (False, None))
        or (group not in (False, None))
        or (generators is not None)
    ):
        return hilbert_series_coulomb_branch_wreathed(
            quiver=quiver,
            order=order,
            refined=refined,
            as_list=as_list,
            group=None if group is True else group,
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
            warn=warn,
        )

    eff_refined: bool | Sequence[int] | set[int] = refined
    if fugacities is not None and refined is False and unrefine_nodes is None:
        if isinstance(fugacities, dict):
            int_keys = [
                int(k)
                for k in fugacities
                if isinstance(k, (int, np.integer)) and not isinstance(k, bool)
            ]
            eff_refined = int_keys if int_keys else True
        else:
            eff_refined = True

    has_ortho = False
    has_unitary = False
    for n in quiver.graph.nodes():
        node_data = quiver.graph.nodes[n]["data"]
        if not getattr(node_data, "is_flavor", False):
            alg = getattr(node_data, "algebra", "U")
            if alg in ("SO", "USp"):
                has_ortho = True
            elif alg == "U":
                has_unitary = True

    shift_mask = _resolve_half_integer_coset(quiver, half_integer)
    use_half_integer = len(shift_mask) > 0

    if has_ortho and has_unitary and bool(eff_refined):
        _emit_user_warning(
            "Continuous topological fugacities for unitary nodes are currently "
            "not implemented in mixed orthosymplectic-unitary quivers; "
            "refinement is evaluated purely via the discrete Z2 fugacity 'w'.",
            warn=warn,
            stacklevel=2,
        )

    if use_half_integer:
        if decoupling_node is None:
            decoupling_node = False
        hs_int = _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined=False,
            half_integer=False,
            double_charge=double_charge,
            warn=warn,
        )
        hs_half = _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined=False,
            half_integer=frozenset(shift_mask),
            double_charge=double_charge,
            warn=False,
        )
        res = _combine_flux_series(
            hs_int, hs_half, as_list=as_list, refined=bool(eff_refined)
        )
    else:
        res = _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            False if has_ortho else eff_refined,
            half_integer=False,
            double_charge=double_charge,
            unrefine_nodes=unrefine_nodes,
            warn=warn,
        )

    return _postprocess_coulomb_result(
        quiver=quiver,
        res=res,
        order=order,
        as_list=as_list,
        eff_refined=(
            False if (has_ortho and not use_half_integer) else eff_refined
        ),
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        double_charge=double_charge,
        branch="coulomb",
        has_ortho=has_ortho,
    )


def hilbert_series_coulomb_branch_wreathed(
    quiver: Quiver,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] = False,
    as_list: bool = False,
    group: str | list | None = None,
    subgroup: str | list | None = None,
    generators: list | None = None,
    max_flux: int | dict[int, int] | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    half_integer: (
        bool
        | Sequence[int]
        | set[int]
        | frozenset[int]
        | dict[int, int | bool]
        | None
    ) = None,
    *,
    warn: bool = True,
) -> list | SeriesResult:
    """Computes Wreathed Coulomb Branch Hilbert Series of quiver theory.

    This function computes the twisted Hilbert series by averaging over
    elements of a given symmetry group (typically a subgroup of the quiver
    automorphism group).

    Args:
        quiver (Quiver): The quiver diagram object.
        order (int | float | None): The maximum order of the t expansion.
            Defaults to 10.
        refined (bool | Sequence[int] | set[int]): If True, retains global
            symmetry fugacities. If a sequence or set of node indices is
            provided, refines only those nodes. Defaults to False.
        as_list (bool): If True, returns a list of coefficients. If False,
            returns a `SeriesResult` object. Defaults to False.
        group (str | list | None, optional): Explicit group elements
            (permutations) or subgroup name to average over.
        subgroup (str | list | None, optional): Alias for `group` specifying
            the discrete wreathing subgroup. Defaults to None.
        generators (list | None, optional): Group generators to construct the
            group if not provided.
        max_flux (int | dict[int, int] | None, optional): Uniform magnetic
            flux cutoff, per-node `{node_idx: bound}` mapping, or `None` for
            automatic lacing-scaled per-node bounds. Defaults to `None`.
        decoupling_node (int | bool | None, optional): Gauge node index or
            boolean selector for decoupling an overall `U(1)` gauge factor.
            Defaults to `None`.
        double_charge (bool, optional): Whether magnetic monopole charges are
            doubled in orthosymplectic quivers. Defaults to False.
        max_mem_gb (float): Maximum memory in GB allowed for the DP state
            space (0.0 disables the cap). Defaults to 0.0.
        dp_width_threshold (int): Max dependency width before switching to DFS.
            Defaults to 5.
        dp_state_threshold (int): Max expected DP states before switching to
            DFS. Defaults to 1000000.
        num_cpus (int): Number of CPU threads to use for parallel execution.
            Defaults to 1.
        force_dfs (bool): If True, forces the use of the DFS algorithm.
            Defaults to False.
        unrefine_nodes (Sequence[int] | int | None, optional): Gauge node
            index or indices whose topological fugacity is set to 1 during
            kernel evaluation. Defaults to None.
        fugacities (dict | Sequence | None, optional): Custom topological
            fugacity names or symbols. Defaults to None.
        half_integer (bool | Sequence[int] | set[int] | dict | None, optional):
            Half-integer magnetic flux sector specification. If `True`, sums
            over both integer and Dirac-admissible half-integer flux sectors.
            If a sequence, set, or `{node_id: phase}` mapping is given,
            shifts only the specified Dirac-admissible subset of gauge nodes
            by `1/2` in the nontrivial coset. If `False`, sums only over the
            integer flux sector. If `None`, defaults to `True` when
            orthosymplectic gauge nodes are present without any `SO(2r+1)`
            gauge nodes, and `False` otherwise. Defaults to `None`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`s
            (`UserWarning`) for `'Ugly'` or `'Bad'` quiver balance or mixed
            orthosymplectic-unitary refinement. Defaults to `True`.

    Returns:
        list | SeriesResult: Averaged twisted Coulomb branch Hilbert series.
    """
    from mqtools.analysis import _resolve_wreathing_group

    if subgroup is not None and group is None:
        group = subgroup

    group_elements = _resolve_wreathing_group(
        quiver, group=group, generators=generators
    )

    eff_refined: bool | Sequence[int] | set[int] = refined
    if fugacities is not None and refined is False and unrefine_nodes is None:
        if isinstance(fugacities, dict):
            int_keys = [
                int(k)
                for k in fugacities
                if isinstance(k, (int, np.integer)) and not isinstance(k, bool)
            ]
            eff_refined = int_keys if int_keys else True
        else:
            eff_refined = True

    has_ortho = False
    has_unitary = False
    for n in quiver.graph.nodes():
        node_data = quiver.graph.nodes[n]["data"]
        if not getattr(node_data, "is_flavor", False):
            alg = getattr(node_data, "algebra", "U")
            if alg in ("SO", "USp"):
                has_ortho = True
            elif alg == "U":
                has_unitary = True

    shift_mask = _resolve_half_integer_coset(quiver, half_integer)
    use_half_integer = len(shift_mask) > 0

    if has_ortho and has_unitary and bool(eff_refined):
        _emit_user_warning(
            "Continuous topological fugacities for unitary nodes are currently "
            "not implemented in mixed orthosymplectic-unitary quivers; "
            "refinement is evaluated purely via the discrete Z2 fugacity 'w'.",
            warn=warn,
            stacklevel=2,
        )

    if use_half_integer:
        if decoupling_node is None:
            decoupling_node = False
        hs_int = _average_twisted_hs(
            quiver,
            group_elements,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined=False,
            half_integer=False,
            double_charge=double_charge,
            warn=warn,
        )
        hs_half = _average_twisted_hs(
            quiver,
            group_elements,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined=False,
            half_integer=frozenset(shift_mask),
            double_charge=double_charge,
            warn=False,
        )
        res = _combine_flux_series(
            hs_int, hs_half, as_list=as_list, refined=bool(eff_refined)
        )
    else:
        res = _average_twisted_hs(
            quiver,
            group_elements,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            False if has_ortho else eff_refined,
            False,
            double_charge,
            unrefine_nodes=unrefine_nodes,
            warn=warn,
        )

    return _postprocess_coulomb_result(
        quiver=quiver,
        res=res,
        order=order,
        as_list=as_list,
        eff_refined=(
            False if (has_ortho and not use_half_integer) else eff_refined
        ),
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        double_charge=double_charge,
        branch="wreathed_coulomb",
        has_ortho=has_ortho,
    )
