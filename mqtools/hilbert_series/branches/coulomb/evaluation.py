"""Evaluation algorithms for the Coulomb branch monopole formula.

Computes magnetic lattice sums, Weyl group symmetry factors, topological
fugacity weightings, and cut-vertex branch recombinations.
"""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import networkx as nx

# Numba imports
import numba
import numpy as np
import sympy as sp

from mqtools.physics import (
    _has_decoupled_u1,
    _unpack_edge_channels,
)
from mqtools.utils import _emit_user_warning

from .numba_compute import (
    compute_dfs_numba,
    compute_dfs_numba_branch,
    compute_dfs_parallel_numba,
    compute_dfs_parallel_refined_numba,
    compute_dfs_parallel_refined_numba_branch,
    compute_dfs_refined_numba,
    compute_dfs_refined_numba_branch,
    compute_dp_numba,
    compute_dp_numba_branch,
)
from .utils import (
    _DISCONNECTED_ORTHO_FORMS,
    _EXCEPTIONAL_ALGEBRAS,
    _exceptional_numba_flux_row,
    _flux_int_sum,
    _generate_weyl_chamber_fluxes,
    _order_nodes_for_dp,
    _resolve_half_integer_coset,
    _resolve_per_node_max_flux,
    _select_auto_decoupling_node,
    _u1_decoupling_lacing_weights,
    estimate_hs_complexity,
    get_best_cut_vertex,
    local_monopole_dim_2x,
    prefactor_series_2x,
)


if TYPE_CHECKING:
    from mqtools.quiver import Quiver


def _compute_dp_bits_and_frontier(
    num_nodes: int,
    num_fluxes: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    keep_node_flux: int = -1,
    is_branch: bool = False,
) -> tuple[np.ndarray, int]:
    """Compute per-node bit widths and peak active-frontier bit width for DP.

    Mirrors the bottom-up degree-1 leaf-peeling and dynamic-frontier
    bit-packing stages of `_dp_core_engine_numba`.

    Args:
        num_nodes (int): Number of gauge nodes or orbit cycles.
        num_fluxes (np.ndarray): Dominant flux counts per node.
        edge_u (np.ndarray): Edge source indices.
        edge_v (np.ndarray): Edge target indices.
        keep_node_flux (int, optional): Index of retained cut-vertex node.
            Defaults to `-1`.
        is_branch (bool, optional): Whether evaluating a cut-vertex branch.
            Defaults to `False`.

    Returns:
        tuple[np.ndarray, int]: Pair `(bits_arr, max_frontier_bits)`.
    """
    bits_arr = np.zeros(num_nodes, dtype=np.int32)
    for idx in range(num_nodes):
        nf = int(num_fluxes[idx])
        bits_arr[idx] = int(np.ceil(np.log2(nf + 1)))

    if num_nodes <= 1:
        b0 = int(bits_arr[0]) if (num_nodes == 1 and is_branch) else 0
        return bits_arr, b0

    root_idx = (
        keep_node_flux
        if (is_branch and keep_node_flux != -1)
        else (num_nodes - 1)
    )
    is_peeled = [False] * num_nodes
    peel_parent = [-1] * num_nodes
    num_peeled = 0
    num_edges = len(edge_u)

    if root_idx == num_nodes - 1:
        for i in range(num_nodes - 1):
            ok_prev = True
            parent_cand = -1
            mult_parents = False
            for e_idx in range(num_edges):
                u = int(edge_u[e_idx])
                v = int(edge_v[e_idx])
                other = v if u == i else (u if v == i else -1)
                if other != -1 and other != i:
                    if other < i:
                        if not is_peeled[other] or peel_parent[other] != i:
                            ok_prev = False
                            break
                    else:
                        if parent_cand == -1:
                            parent_cand = other
                        elif parent_cand != other:
                            mult_parents = True
                            break
            if not ok_prev or mult_parents:
                break
            is_peeled[i] = True
            peel_parent[i] = parent_cand if parent_cand != -1 else root_idx
            num_peeled += 1

    if num_peeled == num_nodes - 1 and any(
        peel_parent[v] == num_nodes - 1 for v in range(num_peeled)
    ):
        return bits_arr, 0

    max_frontier_bits = 0
    for i in range(num_peeled, num_nodes):
        step_bits = 0
        for j in range(num_peeled, i + 1):
            keep_j = is_branch and j == keep_node_flux
            if not keep_j:
                for e_idx in range(num_edges):
                    u = int(edge_u[e_idx])
                    v = int(edge_v[e_idx])
                    if (u == j and v > i) or (v == j and u > i):
                        keep_j = True
                        break
            if keep_j:
                step_bits += int(bits_arr[j])
        if step_bits > max_frontier_bits:
            max_frontier_bits = step_bits

    return bits_arr, max_frontier_bits


def _resolve_refined_set(
    quiver: Quiver,
    refined: bool | Sequence[int] | set[int],
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
) -> set[int]:
    """Resolve the active set of refined gauge node indices.

    Args:
        quiver (Quiver): The quiver graph representation.
        refined (bool | Sequence[int] | set[int]): Refinement specification.
        unrefine_nodes (Sequence[int] | int | None): Node indices to exclude
            from refinement. Defaults to None.
        fugacities (dict | Sequence | None): Custom topological fugacity
            mapping. Defaults to None.

    Returns:
        set[int]: Set of gauge node indices retaining topological fugacities.
    """
    all_gauge = sorted(
        u
        for u in quiver.graph.nodes()
        if not getattr(quiver.graph.nodes[u]["data"], "is_flavor", False)
        and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
    )
    all_gauge_set = set(all_gauge)
    if isinstance(refined, (list, tuple, set)):
        ref_set = {int(u) for u in refined} & all_gauge_set
    elif refined is True or (refined is False and fugacities is not None):
        ref_set = set(all_gauge_set)
    else:
        return set()

    if unrefine_nodes is not None:
        if isinstance(unrefine_nodes, int) and not isinstance(
            unrefine_nodes, bool
        ):
            ref_set.discard(unrefine_nodes)
        else:
            ref_set -= {int(u) for u in unrefine_nodes}

    if isinstance(fugacities, dict):
        for k, v in fugacities.items():
            if isinstance(k, int) and (v == 1 or v == "1" or v is False):
                ref_set.discard(k)
    elif isinstance(fugacities, (list, tuple)) and len(fugacities) == len(
        all_gauge
    ):
        for u, v in zip(all_gauge, fugacities, strict=False):
            if v == 1 or v == "1" or v is False:
                ref_set.discard(u)

    return ref_set


def _convolve_branch_series(
    a: np.ndarray,
    b: np.ndarray,
    offset: int,
    arr_size: int,
    max_idx: int | None = None,
) -> np.ndarray:
    """Convolve two branch series coefficient arrays centered at `offset`.

    When neither array has non-zero entries below `offset`, only the slice
    `[offset:max_idx]` is convolved. Promotes to `dtype=object` when the
    convolution bound approaches the `np.int64` limit.

    Args:
        a (np.ndarray): First branch series array of length `arr_size`.
        b (np.ndarray): Second branch series array of length `arr_size`.
        offset (int): Zero-degree index offset in `a` and `b`.
        arr_size (int): Length of the returned series array.
        max_idx (int | None): Optional upper index cutoff when both series
            have no negative-degree terms. Defaults to None.

    Returns:
        np.ndarray: Convolved series array of length `arr_size` centered at
        `offset`.
    """
    arr_size_out = max(arr_size, len(a), len(b))
    if not bool(np.any(a[:offset])) and not bool(np.any(b[:offset])):
        hi = arr_size_out if max_idx is None else min(arr_size_out, max_idx)
        if hi <= offset:
            return np.zeros(arr_size_out, dtype=np.int64)
        a_pos = a[offset:hi]
        b_pos = b[offset:hi]
        if not bool(np.any(a_pos)) or not bool(np.any(b_pos)):
            return np.zeros(arr_size_out, dtype=np.int64)
        if a_pos.dtype == object or b_pos.dtype == object:
            use_obj = True
        else:
            max_a = int(np.max(np.abs(a_pos)))
            max_b = int(np.max(np.abs(b_pos)))
            use_obj = max_a * max_b * min(len(a_pos), len(b_pos)) >= (1 << 62)
        if use_obj:
            conv = np.convolve(a_pos.astype(object), b_pos.astype(object))[
                : hi - offset
            ]
            out = np.zeros(arr_size_out, dtype=object)
            out[offset : offset + len(conv)] = conv
            return out
        conv = np.convolve(a_pos, b_pos)[: hi - offset]
        out = np.zeros(arr_size_out, dtype=np.int64)
        out[offset : offset + len(conv)] = conv
        return out

    if not bool(np.any(a)) or not bool(np.any(b)):
        return np.zeros(arr_size_out, dtype=np.int64)
    if a.dtype == object or b.dtype == object:
        use_obj = True
    else:
        max_a = int(np.max(np.abs(a)))
        max_b = int(np.max(np.abs(b)))
        use_obj = max_a * max_b * min(len(a), len(b)) >= (1 << 62)
    if use_obj:
        conv_full = np.convolve(a.astype(object), b.astype(object))[
            offset : offset + arr_size_out
        ]
        if len(conv_full) < arr_size_out:
            out = np.zeros(arr_size_out, dtype=object)
            out[: len(conv_full)] = conv_full
            return out
        return conv_full
    conv_full = np.convolve(a, b)[offset : offset + arr_size_out]
    if len(conv_full) < arr_size_out:
        out = np.zeros(arr_size_out, dtype=np.int64)
        out[: len(conv_full)] = conv_full
        return out
    return conv_full


def _warn_quiver_quality(
    quiver: Quiver,
    *,
    warn: bool = True,
    stacklevel: int = 4,
) -> str:
    """Classify quiver balance and optionally warn on 'Ugly' or 'Bad' inputs.

    Args:
        quiver (Quiver): The quiver graph representation.
        warn (bool): If `True`, emit a diagnostic `MqtoolsWarning` when the
            quiver is classified as `'Ugly'` or `'Bad'`. Defaults to `True`.
        stacklevel (int): Caller stack offset passed to `_emit_user_warning`.
            Defaults to `4`.

    Returns:
        str: Balance classification (`'Good'`, `'Ugly'`, or `'Bad'`).
    """
    quality = "Good"
    try:
        quality = quiver.classify_quiver()
        if quality != "Good" and warn:
            bad_nodes = []
            ugly_nodes = []
            max_report = 10

            for i, node in quiver.graph.nodes(data=True):
                node_data = node["data"]
                exc = node_data.excess_number
                if exc is not None and not node_data.is_flavor:
                    is_ortho = node_data.algebra in ("SO", "USp")
                    if (is_ortho and exc <= -1) or (
                        not is_ortho and exc < -1
                    ):
                        if len(bad_nodes) < max_report:
                            bad_nodes.append((i, exc))
                    elif (
                        (is_ortho and -1 < exc < 0)
                        or (not is_ortho and exc == -1)
                    ) and len(ugly_nodes) < max_report:
                        ugly_nodes.append((i, exc))

            if quality == "Bad":
                node_str = ", ".join(
                    [f"#{n} (e={e})" for n, e in bad_nodes]
                )
                if len(bad_nodes) == max_report:
                    node_str += ", ..."
                msg = (
                    f"Nodes {node_str} are 'Bad'. Proceeding..."
                    if node_str
                    else "Quiver is 'Bad'. Proceeding..."
                )
                _emit_user_warning(msg, warn=warn, stacklevel=stacklevel)
            elif quality == "Ugly":
                node_str = ", ".join(
                    [f"#{n} (e={e})" for n, e in ugly_nodes]
                )
                if len(ugly_nodes) == max_report:
                    node_str += ", ..."
                msg = (
                    f"Nodes {node_str} are 'Ugly'. Proceeding..."
                    if node_str
                    else (
                        "Quiver is 'Ugly' (collective Delta=1/2 monopole). "
                        "Proceeding..."
                    )
                )
                _emit_user_warning(msg, warn=warn, stacklevel=stacklevel)
    except (AttributeError, KeyError, ValueError, TypeError):
        pass
    return quality


def _resolve_ortho_parity_coupling(
    quiver: Quiver,
    gauge_nodes: Sequence[int],
    shift_mask: set[int] | None = None,
) -> tuple[dict[int, list[int]], list[int]]:
    """Identify odd-charge gauge neighbors of `O`/`Pin` nodes.

    For each gauge node `u` with disconnected orthogonal or Pin global form
    (`"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`), collects adjacent gauge
    nodes `v` (`alg_v in ("SO", "USp", "U", "SU")` with `rank_v >= 1`)
    connected by an odd total multiplicity of odd-odd
    (`(q_u % 2, q_v % 2) == (1, 1)`) hypermultiplet channels.

    Args:
        quiver (Quiver): The quiver graph representation.
        gauge_nodes (Sequence[int]): Active gauge node indices.
        shift_mask (set[int] | None, optional): Half-integer shifted gauge
            node indices. Defaults to `None`.

    Returns:
        tuple[dict[int, list[int]], list[int]]: Pair
        `(odd_ortho_nbrs, parity_nbr_nodes)` mapping each disconnected
        orthogonal gauge node `u` to its odd-coupled gauge neighbors and
        listing all distinct neighbor nodes whose magnetic flux parity
        enters the charge-conjugation action.
    """
    gauge_set = set(gauge_nodes)
    odd_ortho_nbrs: dict[int, list[int]] = {}
    parity_nbr_set: set[int] = set()
    for u in gauge_nodes:
        node_u = quiver.graph.nodes[u]["data"]
        gf_u = getattr(node_u, "global_form", None)
        if (
            getattr(node_u, "algebra", "U") != "SO"
            or gf_u not in _DISCONNECTED_ORTHO_FORMS
        ):
            continue
        if (
            getattr(node_u, "N", 2 * node_u.rank) == 1
            and gf_u in ("O-", "Pin-")
        ) or (
            shift_mask is not None
            and u in shift_mask
            and gf_u in ("Pin+", "Pin-")
        ):
            odd_ortho_nbrs[u] = []
            continue
        nbrs_u: list[int] = []
        for v in quiver.graph.neighbors(u):
            if v == u or v not in gauge_set:
                continue
            node_v = quiver.graph.nodes[v]["data"]
            if (
                getattr(node_v, "algebra", "U")
                not in ("SO", "USp", "U", "SU")
                or getattr(node_v, "rank", 0) <= 0
            ):
                continue
            raw_w = quiver.graph.edges[u, v].get("weight", 1)
            odd_mult = 0
            for mult, q_u, q_v in _unpack_edge_channels(
                raw_w, u, v, False, False
            ):
                if mult > 0 and (abs(q_u) % 2 == 1) and (abs(q_v) % 2 == 1):
                    odd_mult += mult
            if odd_mult % 2 == 1:
                nbrs_u.append(v)
                parity_nbr_set.add(v)
        odd_ortho_nbrs[u] = sorted(nbrs_u)
    return odd_ortho_nbrs, sorted(parity_nbr_set)


def _evaluate_hs_coulomb(
    quiver: Quiver,
    max_flux: int | dict[int, int] | None = None,
    order: int | float = 10,
    decoupling_node: int | bool | None = None,
    as_list: bool = True,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    refined: bool | Sequence[int] | set[int] = False,
    half_integer: (
        bool
        | Sequence[int]
        | set[int]
        | frozenset[int]
        | dict[int, int | bool]
    ) = False,
    double_charge: bool = False,
    is_branch_eval: bool = False,
    cut_vertex: int | None = None,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    *,
    warn: bool = True,
    _nbr_parity_sector: dict[int, int] | None = None,
) -> list | sp.Expr | tuple:
    """Compute the Numba-optimized Coulomb branch Hilbert series.

    Args:
        quiver (Quiver): The quiver graph representation.
        max_flux (int | dict[int, int] | None): Uniform integer flux bound,
            per-node `{node_idx: bound}` mapping, or `None` for automatic
            lacing-scaled per-node bounds. Defaults to `None`.
        order (int | float): Truncation order of the series expansion. Defaults
            to 10.
        decoupling_node (int | bool | None): Gauge node index or flag for
            decoupling the overall U(1) factor. Defaults to None.
        as_list (bool): If True, returns unrefined series coefficients as a
            list. Defaults to True.
        max_mem_gb (float): Memory limit in gigabytes for dynamic programming
            state tables (0.0 disables the cap). Defaults to 0.0.
        dp_width_threshold (int): Maximum cutwidth before switching to DFS.
            Defaults to 5.
        dp_state_threshold (int): Maximum state count before switching to DFS.
            Defaults to 1000000.
        num_cpus (int): Number of parallel CPU threads for Numba DFS kernels.
            Defaults to 1.
        force_dfs (bool): If True, forces depth-first search summation.
            Defaults to False.
        refined (bool | Sequence[int] | set[int]): If True or a collection of
            node indices, retains topological fugacities `z_i` for those
            nodes. Defaults to False.
        half_integer (bool): If True, evaluates the half-integer magnetic flux
            sector. Defaults to False.
        double_charge (bool): If True, rescales powers of `t` by 2. Defaults
            to False.
        is_branch_eval (bool): Internal flag for cut-vertex branch evaluation.
            Defaults to False.
        cut_vertex (int | None): Cut-vertex index for branch decomposition.
            Defaults to None.
        unrefine_nodes (Sequence[int] | int | None): Node indices to exclude
            from refinement. Defaults to None.
        fugacities (dict | Sequence | None): Custom topological fugacity
            mapping. Defaults to None.
        warn (bool): If `True`, emit a diagnostic `MqtoolsWarning` when the
            quiver is `'Ugly'` or `'Bad'`. Defaults to `True`.

    Returns:
        list | sp.Expr | tuple: Evaluated Hilbert series coefficients, symbolic
        series, or branch evaluation tuple.

    Raises:
        ValueError: If `is_branch_eval` is True and `cut_vertex` is a
            flavor node.
    """
    quality = (
        _warn_quiver_quality(quiver, warn=warn, stacklevel=4)
        if not is_branch_eval
        else "Good"
    )

    max_flux_map = _resolve_per_node_max_flux(
        quiver, order, max_flux, quality
    )

    order_2x = 2 * order if isinstance(order, int) else int(round(2 * order))
    gauge_nodes = []
    flavor_map = {}

    sorted_indices = sorted(quiver.graph.nodes())
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        rank = node_data.rank
        if node_data.is_flavor:
            flavor_map[idx] = tuple([0] * rank)
        else:
            gauge_nodes.append(idx)

    if is_branch_eval and quiver.graph.nodes[cut_vertex]["data"].is_flavor:
        raise ValueError("Cut vertex cannot be a flavor node")

    if decoupling_node is None:
        decoupling_node = (
            _select_auto_decoupling_node(quiver)
            if _has_decoupled_u1(quiver)
            else False
        )
    elif decoupling_node is True:
        decoupling_node = _select_auto_decoupling_node(quiver)

    gauge_edge_pairs = [
        (u, v)
        for u, v in quiver.graph.edges()
        if u in gauge_nodes and v in gauge_nodes and u != v
    ]
    ranks_map = {
        u: quiver.graph.nodes[u]["data"].rank for u in gauge_nodes
    }
    root_target = (
        cut_vertex
        if (is_branch_eval and cut_vertex is not None)
        else (
            decoupling_node
            if (
                isinstance(decoupling_node, int)
                and not isinstance(decoupling_node, bool)
                and decoupling_node in gauge_nodes
            )
            else None
        )
    )
    gauge_nodes, _ = _order_nodes_for_dp(
        gauge_nodes,
        gauge_edge_pairs,
        ranks_map,
        root_node=root_target,
    )

    num_nodes = len(gauge_nodes)

    node_to_fix = -1
    if (
        isinstance(decoupling_node, int)
        and not isinstance(decoupling_node, bool)
        and decoupling_node in gauge_nodes
    ):
        node_to_fix = gauge_nodes.index(decoupling_node)

    if is_branch_eval and isinstance(half_integer, frozenset):
        shift_mask = set(half_integer)
        is_doubled = True
    elif half_integer is False or half_integer is None:
        shift_mask = set()
        is_doubled = False
    else:
        shift_mask = _resolve_half_integer_coset(quiver, half_integer)
        is_doubled = len(shift_mask) > 0
        if not is_branch_eval and not is_doubled:
            if isinstance(refined, set):
                is_ref_early = len(refined & set(gauge_nodes)) > 0
            else:
                is_ref_early = (
                    len(
                        _resolve_refined_set(
                            quiver, refined, unrefine_nodes, fugacities
                        )
                    )
                    > 0
                )
            if not is_ref_early and as_list:
                return [0] * (order_2x + 1)
            return sp.Integer(0)

    num_shifted_pin = (
        sum(
            1
            for u in shift_mask
            if getattr(quiver.graph.nodes[u]["data"], "global_form", None)
            in ("Pin+", "Pin-")
        )
        if (is_doubled and not is_branch_eval)
        else 0
    )
    pin_div = 1 << num_shifted_pin

    odd_ortho_nbrs, parity_nbr_nodes = _resolve_ortho_parity_coupling(
        quiver, gauge_nodes, shift_mask
    )
    if (
        not is_branch_eval
        and _nbr_parity_sector is None
        and parity_nbr_nodes
    ):
        sector_results = [
            _evaluate_hs_coulomb(
                quiver,
                max_flux=max_flux_map,
                order=order,
                decoupling_node=decoupling_node,
                as_list=as_list,
                max_mem_gb=max_mem_gb,
                dp_width_threshold=dp_width_threshold,
                dp_state_threshold=dp_state_threshold,
                num_cpus=num_cpus,
                force_dfs=force_dfs,
                refined=refined,
                half_integer=half_integer,
                double_charge=double_charge,
                is_branch_eval=False,
                cut_vertex=cut_vertex,
                unrefine_nodes=unrefine_nodes,
                fugacities=fugacities,
                warn=False,
                _nbr_parity_sector=dict(
                    zip(parity_nbr_nodes, sector_bits, strict=False)
                ),
            )
            for sector_bits in itertools.product(
                (0, 1), repeat=len(parity_nbr_nodes)
            )
        ]
        if isinstance(sector_results[0], list):
            return [
                sum(vals) for vals in zip(*sector_results, strict=False)
            ]
        return sp.expand(sp.Add(*sector_results))

    active_sector = _nbr_parity_sector or {}

    def _node_parity_eta(u_node: int, m_flux: Sequence[int]) -> int:
        """Compute effective charge-conjugation parity bit `eta` for `u_node`.

        Args:
            u_node (int): Gauge node index.
            m_flux (Sequence[int]): Monopole flux tuple on `u_node`.

        Returns:
            int: Effective parity bit `0` or `1`.
        """
        nd_u = quiver.graph.nodes[u_node]["data"]
        gf_u = getattr(nd_u, "global_form", None)
        if gf_u not in _DISCONNECTED_ORTHO_FORMS:
            return 0
        n_u_val = getattr(nd_u, "N", 2 * nd_u.rank)
        nbr_eta = (
            sum(
                active_sector.get(v_nb, 0)
                for v_nb in odd_ortho_nbrs.get(u_node, ())
            )
            % 2
        )
        if n_u_val == 1:
            return 0 if gf_u in ("O-", "Pin-") else nbr_eta
        self_eta = (
            _flux_int_sum(m_flux, is_doubled, u_node in shift_mask) % 2
            if gf_u in ("O-", "Pin-")
            else 0
        )
        return (self_eta + nbr_eta) % 2

    flux_lists = []
    for i, u in enumerate(gauge_nodes):
        node_u = quiver.graph.nodes[u]["data"]
        rank = node_u.rank
        algebra = getattr(node_u, "algebra", "U")
        flux_len = node_u.N if algebra == "SU" else rank
        mf_u = max_flux_map.get(u, 0)
        n_val = (
            getattr(node_u, "N", 2 * rank) if algebra == "SO" else None
        )
        f_list = _generate_weyl_chamber_fluxes(
            algebra,
            flux_len,
            mf_u,
            half_integer=is_doubled,
            n_val=n_val,
            fix_last_zero=(node_to_fix != -1 and i == node_to_fix),
            doubled_even=(is_doubled and u not in shift_mask),
            global_form=getattr(node_u, "global_form", None),
        )
        if u in active_sector:
            target_p = active_sector[u]
            f_list = [
                m
                for m in f_list
                if _flux_int_sum(m, is_doubled, u in shift_mask) % 2
                == target_p
            ]
        flux_lists.append(f_list)

    offset = max(400, 10 * order_2x)

    keep_node_flux = (
        gauge_nodes.index(cut_vertex)
        if (cut_vertex is not None and cut_vertex in gauge_nodes)
        else -1
    )
    cv_shifts = np.zeros(0, dtype=np.int32)
    max_cv_shift = 0
    if is_branch_eval and keep_node_flux != -1:
        cv_shifts = np.zeros(len(flux_lists[keep_node_flux]), dtype=np.int32)
        for kf_idx, m_cv in enumerate(flux_lists[keep_node_flux]):
            d2_cv = local_monopole_dim_2x(quiver, cut_vertex, m_cv, flavor_map)
            if is_doubled:
                d2_cv = d2_cv // 2
            cv_shifts[kf_idx] = max(0, -int(d2_cv))
        max_cv_shift = int(np.max(cv_shifts)) if len(cv_shifts) > 0 else 0

    eff_order_2x = order_2x + max_cv_shift

    d2_lists: list[list[int]] = []
    for i, u in enumerate(gauge_nodes):
        fl = flux_lists[i]
        if is_branch_eval and u == cut_vertex:
            d2_lists.append([0] * len(fl))
        else:
            d2_i = []
            for m in fl:
                d2_l = local_monopole_dim_2x(quiver, u, m, flavor_map)
                if is_doubled:
                    d2_l = d2_l // 2
                d2_i.append(d2_l)
            if num_nodes == 1 and not is_branch_eval:
                filtered_fl = []
                filtered_d2 = []
                for m, d2_l in zip(fl, d2_i, strict=False):
                    if d2_l <= order_2x:
                        filtered_fl.append(m)
                        filtered_d2.append(d2_l)
                flux_lists[i] = filtered_fl
                d2_i = filtered_d2
            d2_lists.append(d2_i)

    max_fluxes_per_node = (
        max(len(fl) for fl in flux_lists) if flux_lists else 0
    )
    ranks = np.zeros(num_nodes, dtype=np.int32)
    for i, u in enumerate(gauge_nodes):
        node_u = quiver.graph.nodes[u]["data"]
        alg_u = getattr(node_u, "algebra", "U")
        if alg_u in _EXCEPTIONAL_ALGEBRAS:
            ranks[i] = len(_exceptional_numba_flux_row(alg_u, ()))
        elif alg_u == "SU":
            ranks[i] = node_u.N
        else:
            ranks[i] = node_u.rank
    max_rank = int(np.max(ranks)) if num_nodes > 0 else 0

    num_fluxes = np.zeros(num_nodes, dtype=np.int32)
    flux_arr = np.zeros(
        (num_nodes, max_fluxes_per_node, max_rank), dtype=np.int32
    )
    dim2_arr = np.full((num_nodes, max_fluxes_per_node), 999999, dtype=np.int32)
    coeff_size = eff_order_2x + 1
    coeff_arr = np.zeros(
        (num_nodes, max_fluxes_per_node, coeff_size), dtype=np.int64
    )

    for i, u in enumerate(gauge_nodes):
        node_u = quiver.graph.nodes[u]["data"]
        alg_u = getattr(node_u, "algebra", "U")
        rank_u = node_u.rank
        n_u = getattr(node_u, "N", 2 * rank_u) if alg_u == "SO" else None
        gf_u = getattr(node_u, "global_form", None)
        fl = flux_lists[i]
        d2_i = d2_lists[i]
        num_fluxes[i] = len(fl)
        for f_idx, m in enumerate(fl):
            w_row = (
                _exceptional_numba_flux_row(alg_u, m)
                if alg_u in _EXCEPTIONAL_ALGEBRAS
                else m
            )
            flux_arr[i, f_idx, : len(w_row)] = w_row
            d2_l = d2_i[f_idx]
            dim2_arr[i, f_idx] = d2_l

            if d2_l <= eff_order_2x:
                if is_branch_eval and u == cut_vertex:
                    coeff_arr[i, f_idx, 0] = 1
                else:
                    p_dict = prefactor_series_2x(
                        m,
                        eff_order_2x,
                        alg_u,
                        n_u,
                        global_form=gf_u,
                        parity_eta=_node_parity_eta(u, m),
                    )
                    for e2, c in p_dict.items():
                        if e2 < coeff_size:
                            coeff_arr[i, f_idx, e2] = c

    self_dual_algs = ("SO", "USp", "G2", "F4", "E7", "E8")
    edge_u, edge_v, edge_w, edge_t = [], [], [], []
    processed = set()
    for u in gauge_nodes:
        for v in quiver.graph.neighbors(u):
            if v in gauge_nodes and v != u:
                edge = tuple(sorted((u, v)))
                if edge not in processed:
                    processed.add(edge)
                    raw_w = quiver.graph.edges[u, v].get("weight", 1)
                    node_u_d = quiver.graph.nodes[u]["data"]
                    node_v_d = quiver.graph.nodes[v]["data"]
                    idx_u = gauge_nodes.index(u)
                    idx_v = gauge_nodes.index(v)
                    hi_u, lo_v = (u, v) if idx_u > idx_v else (v, u)

                    alg_hi = getattr(
                        quiver.graph.nodes[hi_u]["data"], "algebra", "U"
                    )
                    alg_lo = getattr(
                        quiver.graph.nodes[lo_v]["data"], "algebra", "U"
                    )
                    t_mode = 0
                    if alg_hi in self_dual_algs or alg_lo in self_dual_algs:
                        eps_hi = getattr(
                            quiver.graph.nodes[hi_u]["data"], "epsilon", 0
                        )
                        eps_lo = getattr(
                            quiver.graph.nodes[lo_v]["data"], "epsilon", 0
                        )
                        if eps_hi == 1 and eps_lo == 1:
                            t_mode = 4
                        elif eps_hi == 1:
                            t_mode = 2
                        elif eps_lo == 1:
                            t_mode = 3
                        else:
                            t_mode = 1

                    for w_mult, q_u, q_v in _unpack_edge_channels(
                        raw_w, u, v, node_u_d.is_flavor, node_v_d.is_flavor
                    ):
                        if w_mult <= 0:
                            continue
                        q_hi, q_lo = (
                            (q_u, q_v) if idx_u > idx_v else (q_v, q_u)
                        )
                        q_hi_abs = abs(q_hi)
                        q_lo_abs = abs(q_lo)
                        sign_bit = (1 << 28) if (q_hi * q_lo < 0) else 0
                        if q_hi_abs != 1 or q_lo_abs != 1 or sign_bit != 0:
                            is_ortho_edge = (
                                t_mode
                                | ((q_hi_abs & 0xFFF) << 4)
                                | ((q_lo_abs & 0xFFF) << 16)
                                | sign_bit
                            )
                        else:
                            is_ortho_edge = t_mode

                        edge_u.append(idx_u)
                        edge_v.append(idx_v)
                        edge_w.append(w_mult)
                        edge_t.append(is_ortho_edge)

    edge_u = np.array(edge_u, dtype=np.int32)
    edge_v = np.array(edge_v, dtype=np.int32)
    edge_w = np.array(edge_w, dtype=np.int32)
    edge_t = np.array(edge_t, dtype=np.int32)

    max_width = 0
    for i in range(num_nodes):
        width = 0
        for j in range(i + 1):
            has_future = False
            for u_idx, v_idx, _ in zip(edge_u, edge_v, edge_w, strict=False):
                if (u_idx == j and v_idx > i) or (v_idx == j and u_idx > i):
                    has_future = True
                    break
            if has_future:
                width += 1
        max_width = max(max_width, width)

    avg_fluxes = sum(num_fluxes) / num_nodes if num_nodes > 0 else 0
    avg_fluxes**max_width

    use_dfs = estimate_hs_complexity(
        quiver,
        max_flux_map,
        force_dfs,
        decoupling_node,
        dp_width_threshold,
        dp_state_threshold,
    )

    if isinstance(refined, set) and is_branch_eval:
        refined_set = refined & set(gauge_nodes)
        is_refined = True
        pack_set = set(refined)
    else:
        refined_set = _resolve_refined_set(
            quiver, refined, unrefine_nodes, fugacities
        )
        is_refined = len(refined_set) > 0
        pack_set = set(refined_set)
        if (
            is_refined
            and isinstance(decoupling_node, int)
            and not isinstance(decoupling_node, bool)
            and decoupling_node in quiver.graph
            and getattr(
                quiver.graph.nodes[decoupling_node]["data"], "algebra", "U"
            )
            == "U"
            and quiver.graph.nodes[decoupling_node]["data"].rank > 1
        ):
            pack_set.add(decoupling_node)

    if not is_refined and is_branch_eval:
        bits_arr, max_frontier_bits = _compute_dp_bits_and_frontier(
            num_nodes,
            num_fluxes,
            edge_u,
            edge_v,
            keep_node_flux=keep_node_flux,
            is_branch=True,
        )
        if max_frontier_bits > 62 or use_dfs:
            return compute_dfs_numba_branch(
                num_nodes,
                order_2x,
                ranks,
                num_fluxes,
                flux_arr,
                dim2_arr,
                coeff_arr,
                edge_u,
                edge_v,
                edge_w,
                edge_t,
                offset,
                is_doubled,
                keep_node_flux=keep_node_flux,
                max_cv_shift=max_cv_shift,
            )
        else:
            return compute_dp_numba_branch(
                num_nodes,
                order_2x,
                ranks,
                num_fluxes,
                flux_arr,
                dim2_arr,
                coeff_arr,
                edge_u,
                edge_v,
                edge_w,
                edge_t,
                offset,
                is_doubled,
                max_mem_gb,
                bits_arr,
                keep_node_flux=keep_node_flux,
                max_cv_shift=max_cv_shift,
            )

    if len(gauge_nodes) > 1 and not is_branch_eval:
        from mqtools.hilbert_series.utils.factorization import (
            decompose_branches,
            group_isomorphic_branches,
        )
        from mqtools.quiver import Quiver

        cv = get_best_cut_vertex(quiver)
        if cv is not None:
            branches = decompose_branches(quiver, cv)

            # Temporarily mark the gauge_fixed node and refinement state so
            # isomorphic branch grouping respects selective refinement
            if (
                decoupling_node is not False
                and decoupling_node is not None
                and isinstance(decoupling_node, int)
                and decoupling_node in quiver.graph
            ):
                quiver.graph.nodes[decoupling_node]["_is_gauge_fixed"] = True

            quiver.graph.nodes[cv]["_is_cut_vertex"] = True
            for u_mark in quiver.graph.nodes():
                quiver.graph.nodes[u_mark]["_is_refined"] = (
                    u_mark in refined_set
                )
                quiver.graph.nodes[u_mark]["_is_half_shifted"] = (
                    u_mark in shift_mask
                )
                quiver.graph.nodes[u_mark]["_ortho_nbr_parity"] = (
                    active_sector.get(u_mark)
                )
                quiver.graph.nodes[u_mark]["_ortho_parity"] = (
                    sum(
                        active_sector.get(v_nb, 0)
                        for v_nb in odd_ortho_nbrs.get(u_mark, ())
                    )
                    % 2
                    if u_mark in odd_ortho_nbrs
                    else None
                )
            for i_g, u_g in enumerate(gauge_nodes):
                quiver.graph.nodes[u_g]["_num_fluxes"] = int(num_fluxes[i_g])

            # Note: group_isomorphic_branches returns a list of tuples
            # (branch_nodes, mappings)
            grouped_branches_list = group_isomorphic_branches(quiver, branches)

            if (
                decoupling_node is not False
                and decoupling_node is not None
                and isinstance(decoupling_node, int)
                and decoupling_node in quiver.graph
            ):
                del quiver.graph.nodes[decoupling_node]["_is_gauge_fixed"]
            del quiver.graph.nodes[cv]["_is_cut_vertex"]
            for u_mark in quiver.graph.nodes():
                quiver.graph.nodes[u_mark].pop("_is_refined", None)
                quiver.graph.nodes[u_mark].pop("_is_half_shifted", None)
                quiver.graph.nodes[u_mark].pop("_ortho_nbr_parity", None)
                quiver.graph.nodes[u_mark].pop("_ortho_parity", None)
                quiver.graph.nodes[u_mark].pop("_num_fluxes", None)

            cv_idx = gauge_nodes.index(cv)
            cv_alg = getattr(quiver.graph.nodes[cv]["data"], "algebra", "U")
            cv_rank = quiver.graph.nodes[cv]["data"].rank
            cv_n = (
                getattr(quiver.graph.nodes[cv]["data"], "N", 2 * cv_rank)
                if cv_alg == "SO"
                else None
            )
            cv_gf = getattr(
                quiver.graph.nodes[cv]["data"], "global_form", None
            )

            combined_table = None

            for _group_idx, (branch_nodes, mappings) in enumerate(
                grouped_branches_list
            ):
                branch_graph = quiver.graph.subgraph(branch_nodes).copy()
                branch_quiver = Quiver([], [])
                branch_quiver.graph = branch_graph

                branch_keys, branch_vals = _evaluate_hs_coulomb(
                    branch_quiver,
                    max_flux_map,
                    order,
                    decoupling_node,
                    as_list,
                    max_mem_gb,
                    dp_width_threshold,
                    dp_state_threshold,
                    num_cpus,
                    force_dfs,
                    (pack_set - {cv}) if is_refined else False,
                    frozenset(shift_mask & set(branch_nodes))
                    if is_doubled
                    else False,
                    double_charge,
                    is_branch_eval=True,
                    cut_vertex=cv,
                    _nbr_parity_sector=active_sector,
                )

                if is_refined:
                    t_sym = sp.Symbol("t", positive=True)
                    max_power_base = (
                        order_2x if double_charge else sp.Rational(order_2x, 2)
                    )

                    def _mul_trunc_dicts(
                        d1: dict[
                            sp.Expr, dict[tuple[tuple[int, int], ...], int]
                        ],
                        d2: dict[
                            sp.Expr, dict[tuple[tuple[int, int], ...], int]
                        ],
                        m_pow: sp.Expr | int,
                    ) -> dict[sp.Expr, dict[tuple[tuple[int, int], ...], int]]:
                        """Multiply two degree dicts truncated at `m_pow`.

                        Args:
                            d1 (dict): First degree-to-monomial-dict mapping.
                            d2 (dict): Second degree-to-monomial-dict mapping.
                            m_pow (sp.Expr | int): Maximum total degree cutoff.

                        Returns:
                            dict: Truncated product dictionary.
                        """
                        if not d1 or not d2:
                            return {}
                        min1 = min(d1.keys())
                        min2 = min(d2.keys())
                        if min1 + min2 > m_pow:
                            return {}
                        out_d: dict[
                            sp.Expr, dict[tuple[tuple[int, int], ...], int]
                        ] = {}
                        for k1, inner1 in d1.items():
                            if k1 + min2 > m_pow or not inner1:
                                continue
                            for k2, inner2 in d2.items():
                                if not inner2:
                                    continue
                                deg = k1 + k2
                                if deg <= m_pow:
                                    out_inner = out_d.setdefault(deg, {})
                                    for zk1, c1 in inner1.items():
                                        for zk2, c2 in inner2.items():
                                            comb_zk = (
                                                zk1
                                                if not zk2
                                                else (
                                                    zk2
                                                    if not zk1
                                                    else tuple(
                                                        sorted(zk1 + zk2)
                                                    )
                                                )
                                            )
                                            nv = (
                                                out_inner.get(comb_zk, 0)
                                                + c1 * c2
                                            )
                                            if nv != 0:
                                                out_inner[comb_zk] = nv
                                            else:
                                                out_inner.pop(comb_zk, None)
                        return {k: v for k, v in out_d.items() if v}

                    pow_vals = np.zeros_like(branch_vals)
                    n_maps = len(mappings)
                    for i in range(len(branch_keys)):
                        base_poly = branch_vals[i]
                        if not base_poly:
                            pow_vals[i] = {}
                            continue

                        k = branch_keys[i]
                        vector_dim = -int(dim2_arr[cv_idx, k])
                        shift_power = (
                            vector_dim
                            if double_charge
                            else sp.Rational(vector_dim, 2)
                        )
                        max_power = max_power_base + shift_power

                        d_base = {
                            deg: dict(inner)
                            for deg, inner in base_poly.items()
                            if deg <= max_power and inner
                        }
                        if not d_base:
                            pow_vals[i] = {}
                            continue
                        min_deg = min(d_base.keys())
                        if n_maps * min_deg > max_power:
                            pow_vals[i] = {}
                            continue

                        max_single = max_power - (n_maps - 1) * min_deg
                        d_base = {
                            deg: inner
                            for deg, inner in d_base.items()
                            if deg <= max_single
                        }
                        curr_d = dict(d_base)

                        for map_idx, mapping in enumerate(mappings[1:], 1):
                            rep_to_iso = {
                                rep_n: iso_n
                                for iso_n, rep_n in mapping.items()
                                if rep_n in branch_graph.nodes
                            }
                            d_mapped = {
                                deg: {
                                    tuple(
                                        sorted(
                                            (rep_to_iso.get(n, n), nf)
                                            for n, nf in zk
                                        )
                                    ): c_val
                                    for zk, c_val in inner.items()
                                }
                                for deg, inner in d_base.items()
                            }
                            step_max = (
                                max_power - (n_maps - 1 - map_idx) * min_deg
                            )
                            curr_d = _mul_trunc_dicts(
                                curr_d, d_mapped, step_max
                            )
                            if not curr_d:
                                break

                        pow_vals[i] = curr_d

                    if combined_table is None:
                        combined_table = {
                            k: pow_vals[i]
                            for i, k in enumerate(branch_keys)
                            if isinstance(pow_vals[i], dict) and pow_vals[i]
                        }
                    else:
                        new_table = {}
                        for i, k in enumerate(branch_keys):
                            d_pow = pow_vals[i]
                            if (
                                k in combined_table
                                and isinstance(d_pow, dict)
                                and d_pow
                            ):
                                vector_dim = -int(dim2_arr[cv_idx, k])
                                shift_power = (
                                    vector_dim
                                    if double_charge
                                    else sp.Rational(vector_dim, 2)
                                )
                                max_power = max_power_base + shift_power
                                d_prod = _mul_trunc_dicts(
                                    combined_table[k], d_pow, max_power
                                )
                                if d_prod:
                                    new_table[k] = d_prod
                        combined_table = new_table
                else:
                    arr_size = branch_vals.shape[1]
                    pow_vals: list[np.ndarray] = []
                    for i in range(len(branch_keys)):
                        k = branch_keys[i]
                        vector_dim = -int(dim2_arr[cv_idx, k])
                        max_idx = offset + order_2x + max(0, vector_dim) + 1
                        poly = branch_vals[i]
                        for _ in range(len(mappings) - 1):
                            poly = _convolve_branch_series(
                                poly,
                                branch_vals[i],
                                offset,
                                arr_size,
                                max_idx,
                            )
                        pow_vals.append(poly)

                    if combined_table is None:
                        combined_table = dict(
                            zip(branch_keys, pow_vals, strict=False)
                        )
                    else:
                        new_table = {}
                        for i, k in enumerate(branch_keys):
                            if k in combined_table:
                                vector_dim = -int(dim2_arr[cv_idx, k])
                                max_idx = (
                                    offset + order_2x + max(0, vector_dim) + 1
                                )
                                new_table[k] = _convolve_branch_series(
                                    combined_table[k],
                                    pow_vals[i],
                                    offset,
                                    arr_size,
                                    max_idx,
                                )
                        combined_table = new_table

            if is_refined:
                t_sym = sp.Symbol("t", positive=True)

                cv_rhs_exps: dict[int, sp.Rational] | None = None
                if (
                    decoupling_node is not False
                    and decoupling_node is not None
                    and not is_branch_eval
                    and isinstance(decoupling_node, int)
                    and decoupling_node == cv
                    and quiver.graph.nodes[cv]["data"].algebra == "U"
                ):
                    u1_weights = _u1_decoupling_lacing_weights(quiver, cv)
                    r0_cv = u1_weights.get(
                        cv, quiver.graph.nodes[cv]["data"].rank
                    )
                    cv_rhs_exps = {}
                    for u_idx, ri_u in u1_weights.items():
                        if u_idx == cv or u_idx not in refined_set:
                            continue
                        if r0_cv != 0:
                            cv_rhs_exps[u_idx] = sp.Rational(-ri_u, r0_cv)

                max_power = (
                    order_2x if double_charge else sp.Rational(order_2x, 2)
                )
                deg_buckets: dict[
                    sp.Expr, dict[tuple[tuple[int, int], ...], int]
                ] = {}
                for k, d_poly in (combined_table or {}).items():
                    if not d_poly:
                        continue
                    m = flux_lists[cv_idx][k]
                    if (
                        decoupling_node is not False
                        and decoupling_node is not None
                        and decoupling_node == cv
                        and m
                        and m[-1] != 0
                    ):
                        continue

                    cv_net_flux = 0
                    if is_refined and cv in pack_set and cv_alg == "U":
                        cv_net_flux = int(
                            sum(m) if isinstance(m, (list, tuple)) else m
                        )

                    vector_dim = -int(dim2_arr[cv_idx, k])
                    shift_power = (
                        vector_dim
                        if double_charge
                        else sp.Rational(vector_dim, 2)
                    )
                    p_dict = prefactor_series_2x(
                        m,
                        order_2x,
                        cv_alg,
                        cv_n,
                        global_form=cv_gf,
                        parity_eta=_node_parity_eta(cv, m),
                    )

                    for deg_p, inner_z in d_poly.items():
                        if not inner_z:
                            continue
                        for e2, c_pref in p_dict.items():
                            c_pref_int = int(c_pref)
                            if c_pref_int == 0:
                                continue
                            power = (
                                sp.Integer(e2)
                                if double_charge
                                else sp.Rational(e2, 2)
                            )
                            tot_deg = deg_p + power - shift_power
                            if tot_deg <= max_power:
                                bucket = deg_buckets.setdefault(tot_deg, {})
                                for zk, c_val in inner_z.items():
                                    full_zk = (
                                        (*zk, (cv, cv_net_flux))
                                        if cv_net_flux != 0
                                        else zk
                                    )
                                    nv = (
                                        bucket.get(full_zk, 0)
                                        + c_pref_int * c_val
                                    )
                                    if nv != 0:
                                        bucket[full_zk] = nv
                                    else:
                                        bucket.pop(full_zk, None)

                if (
                    decoupling_node is not False
                    and decoupling_node is not None
                    and not is_branch_eval
                ):
                    shift_deg = (
                        sp.Integer(2) if double_charge else sp.Integer(1)
                    )
                    fixed_buckets: dict[
                        sp.Expr, dict[tuple[tuple[int, int], ...], int]
                    ] = {d: dict(b) for d, b in deg_buckets.items() if b}
                    for d, b in deg_buckets.items():
                        if not b:
                            continue
                        d_up = d + shift_deg
                        if d_up <= max_power:
                            b_up = fixed_buckets.setdefault(d_up, {})
                            for full_zk, c_tot in b.items():
                                nv = b_up.get(full_zk, 0) - c_tot
                                if nv != 0:
                                    b_up[full_zk] = nv
                                else:
                                    b_up.pop(full_zk, None)
                    deg_buckets = fixed_buckets

                z_sym_map = {
                    u_idx: sp.Symbol(f"z{u_idx}", positive=True)
                    for u_idx in quiver.graph.nodes()
                }
                res_terms = []
                for tot_deg, bucket in deg_buckets.items():
                    if not bucket or tot_deg < 0 or tot_deg > max_power:
                        continue
                    t_factor = t_sym**tot_deg if tot_deg != 0 else sp.Integer(1)
                    for full_zk, c_tot in bucket.items():
                        if c_tot == 0:
                            continue
                        m_factors: list[sp.Expr] = [
                            sp.Integer(c_tot),
                            t_factor,
                        ]
                        if cv_rhs_exps is not None:
                            exp_map: dict[int, int | sp.Rational] = {}
                            for u_node, nf in full_zk:
                                z_exp = (
                                    sp.Rational(nf, 2)
                                    if is_doubled
                                    else int(nf)
                                )
                                if u_node == cv:
                                    for tgt_u, ratio in cv_rhs_exps.items():
                                        exp_map[tgt_u] = (
                                            exp_map.get(tgt_u, 0)
                                            + z_exp * ratio
                                        )
                                else:
                                    exp_map[u_node] = (
                                        exp_map.get(u_node, 0) + z_exp
                                    )
                            for u_node, z_exp in exp_map.items():
                                if z_exp != 0:
                                    m_factors.append(z_sym_map[u_node] ** z_exp)
                        else:
                            for u_node, nf in full_zk:
                                z_exp = (
                                    sp.Rational(nf, 2)
                                    if is_doubled
                                    else int(nf)
                                )
                                m_factors.append(z_sym_map[u_node] ** z_exp)
                        res_terms.append(sp.Mul(*m_factors))
                res_expr = sp.Add(*res_terms) if res_terms else sp.Integer(0)

                if (
                    decoupling_node is not False
                    and decoupling_node is not None
                    and not is_branch_eval
                    and isinstance(decoupling_node, int)
                    and decoupling_node in quiver.graph
                    and decoupling_node != cv
                ):
                    node_to_fix = decoupling_node
                    if quiver.graph.nodes[node_to_fix]["data"].algebra == "U":
                        u1_weights = _u1_decoupling_lacing_weights(
                            quiver, node_to_fix
                        )
                        r0 = u1_weights.get(
                            node_to_fix,
                            quiver.graph.nodes[node_to_fix]["data"].rank,
                        )
                        rhs = 1
                        if r0 != 0:
                            for u_idx, ri in u1_weights.items():
                                if (
                                    u_idx == node_to_fix
                                    or u_idx not in refined_set
                                ):
                                    continue
                                rhs *= sp.Symbol(
                                    f"z{u_idx}", positive=True
                                ) ** sp.Rational(-ri, r0)

                        z_fixed = sp.Symbol(f"z{node_to_fix}", positive=True)
                        res_expr = sp.expand(res_expr.subs({z_fixed: rhs}))

                return (
                    res_expr / sp.Integer(pin_div)
                    if pin_div > 1
                    else res_expr
                )
            else:
                final_res: list[int] = [0] * (order_2x + 1)
                for k, poly in combined_table.items():
                    m = flux_lists[cv_idx][k]

                    if (
                        decoupling_node is not False
                        and decoupling_node is not None
                        and decoupling_node == cv
                        and m
                        and m[-1] != 0
                    ):
                        continue

                    vector_dim = -int(dim2_arr[cv_idx, k])

                    p_dict = prefactor_series_2x(
                        m,
                        order_2x,
                        cv_alg,
                        cv_n,
                        global_form=cv_gf,
                        parity_eta=_node_parity_eta(cv, m),
                    )

                    poly_len = len(poly)
                    for e2, c in p_dict.items():
                        c_int = int(c)
                        if c_int == 0:
                            continue
                        for e in range(order_2x + 1):
                            j = e + offset - e2
                            idx = j + vector_dim
                            if 0 <= j < poly_len and 0 <= idx < poly_len:
                                val = int(poly[idx])
                                if val != 0:
                                    final_res[e] += c_int * val

                if (
                    decoupling_node is not False and decoupling_node is not None
                ) and not is_branch_eval:
                    final_res = [
                        final_res[e]
                        if e < 2
                        else final_res[e] - final_res[e - 2]
                        for e in range(order_2x + 1)
                    ]

                total_res = final_res

                if as_list:
                    return [
                        int(total_res[i]) // pin_div
                        for i in range(order_2x + 1)
                    ]

                t_sym = sp.Symbol("t", positive=True)
                res_expr = sp.Integer(0)
                for e in range(order_2x + 1):
                    if total_res[e] != 0:
                        power = e if double_charge else sp.Rational(e, 2)
                        res_expr += (
                            sp.Rational(int(total_res[e]), pin_div)
                            * (t_sym**power)
                        )
                return res_expr

    if not is_refined:
        if use_dfs:
            if num_cpus > 1:
                numba.set_num_threads(num_cpus)
                total_res = compute_dfs_parallel_numba(
                    num_nodes,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    is_doubled,
                )
            else:
                total_res = compute_dfs_numba(
                    num_nodes,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    is_doubled,
                )
        else:
            bits_arr, max_frontier_bits = _compute_dp_bits_and_frontier(
                num_nodes,
                num_fluxes,
                edge_u,
                edge_v,
                keep_node_flux=-1,
                is_branch=False,
            )

            if max_frontier_bits > 62:
                if num_cpus > 1:
                    numba.set_num_threads(num_cpus)
                    total_res = compute_dfs_parallel_numba(
                        num_nodes,
                        order_2x,
                        ranks,
                        num_fluxes,
                        flux_arr,
                        dim2_arr,
                        coeff_arr,
                        edge_u,
                        edge_v,
                        edge_w,
                        edge_t,
                        offset,
                        is_doubled,
                    )
                else:
                    total_res = compute_dfs_numba(
                        num_nodes,
                        order_2x,
                        ranks,
                        num_fluxes,
                        flux_arr,
                        dim2_arr,
                        coeff_arr,
                        edge_u,
                        edge_v,
                        edge_w,
                        edge_t,
                        offset,
                        is_doubled,
                    )
            else:
                total_res = compute_dp_numba(
                    num_nodes,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    is_doubled,
                    max_mem_gb,
                    bits_arr,
                )

    if is_refined:
        weight_shifts = np.zeros(num_nodes + 1, dtype=np.int64)
        weight_offsets = np.zeros(num_nodes, dtype=np.int64)
        curr_shift = 0
        for i in range(num_nodes):
            u_node = gauge_nodes[i]
            alg_i = getattr(quiver.graph.nodes[u_node]["data"], "algebra", "U")
            if u_node in pack_set and alg_i == "U":
                r = ranks[i]
                mf_i = max_flux_map.get(u_node, 0)
                bound = 2 * mf_i if is_doubled else mf_i
                bits = int(np.ceil(np.log2(2 * r * bound + 2)))
                weight_shifts[i] = curr_shift
                weight_offsets[i] = r * bound
                curr_shift += bits
            else:
                weight_shifts[i] = curr_shift
                weight_offsets[i] = -1
        weight_shifts[num_nodes] = curr_shift

        if curr_shift > 64:
            raise ValueError("Refined HS weight packing exceeds 64 bits")

        if is_branch_eval:
            if num_cpus > 1:
                numba.set_num_threads(num_cpus)
                res_dict = compute_dfs_parallel_refined_numba_branch(
                    num_nodes,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    weight_shifts[:-1],
                    weight_offsets,
                    is_doubled,
                    keep_node_flux,
                    max_cv_shift,
                )
            else:
                res_dict = compute_dfs_refined_numba_branch(
                    num_nodes,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    weight_shifts[:-1],
                    weight_offsets,
                    is_doubled,
                    keep_node_flux,
                    max_cv_shift,
                )
        else:
            if num_cpus > 1:
                numba.set_num_threads(num_cpus)
                res_dict = compute_dfs_parallel_refined_numba(
                    num_nodes,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    weight_shifts[:-1],
                    weight_offsets,
                    is_doubled,
                )
            else:
                res_dict = compute_dfs_refined_numba(
                    num_nodes,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    weight_shifts[:-1],
                    weight_offsets,
                    is_doubled,
                )

        all_nodes = sorted(quiver.graph.nodes())
        z_map = {
            node_idx: sp.Symbol(f"z{node_idx}", positive=True)
            for node_idx in all_nodes
        }
        t_sym = sp.Symbol("t", positive=True)
        if is_branch_eval:
            kf_size = num_fluxes[keep_node_flux]
            branch_dicts: list[
                dict[sp.Expr, dict[tuple[tuple[int, int], ...], int]]
            ] = [{} for _ in range(kf_size)]
            for w_key, series in res_dict.items():
                z_pairs: list[tuple[int, int]] = []
                for i in range(num_nodes):
                    if weight_offsets[i] < 0:
                        continue
                    if (
                        quiver.graph.nodes[gauge_nodes[i]]["data"].algebra
                        != "U"
                    ):
                        continue
                    net_flux = int(
                        (
                            (w_key >> weight_shifts[i])
                            & (
                                (1 << (weight_shifts[i + 1] - weight_shifts[i]))
                                - 1
                            )
                        )
                        - weight_offsets[i]
                    )
                    if net_flux != 0:
                        z_pairs.append((gauge_nodes[i], net_flux))
                z_key = tuple(sorted(z_pairs))
                for kf_idx in range(kf_size):
                    max_e_kf = min(
                        series.shape[1],
                        int(order_2x + cv_shifts[kf_idx] + 1),
                    )
                    kf_dict = branch_dicts[kf_idx]
                    for e in range(max_e_kf):
                        val_e = int(series[kf_idx, e])
                        if val_e != 0:
                            power = (
                                sp.Integer(e)
                                if double_charge
                                else sp.Rational(e, 2)
                            )
                            inner = kf_dict.setdefault(power, {})
                            nv = inner.get(z_key, 0) + val_e
                            if nv != 0:
                                inner[z_key] = nv
                            else:
                                inner.pop(z_key, None)
            final_poly = np.empty(kf_size, dtype=object)
            for i in range(kf_size):
                final_poly[i] = branch_dicts[i]
            out_keys = np.arange(kf_size, dtype=np.int64)
            return out_keys, final_poly

        terms_to_add = []
        sub_map = {}
        if decoupling_node is not False and decoupling_node is not None:
            node_to_fix = 0
            if isinstance(decoupling_node, int) and not isinstance(
                decoupling_node, bool
            ):
                if decoupling_node in gauge_nodes:
                    node_to_fix = gauge_nodes.index(decoupling_node)
            else:
                for idx, u_test in enumerate(gauge_nodes):
                    if quiver.graph.nodes[u_test]["data"].rank == 1:
                        node_to_fix = idx
                        break

            node0_idx = gauge_nodes[node_to_fix]
            if quiver.graph.nodes[node0_idx]["data"].algebra == "U":
                u1_weights = _u1_decoupling_lacing_weights(quiver, node0_idx)
                r0 = u1_weights.get(
                    node0_idx, quiver.graph.nodes[node0_idx]["data"].rank
                )
                rhs = 1
                if r0 != 0:
                    for i in range(num_nodes):
                        if i == node_to_fix:
                            continue
                        u_idx = gauge_nodes[i]
                        if u_idx not in refined_set or u_idx not in u1_weights:
                            continue
                        ri = u1_weights[u_idx]
                        rhs *= z_map[u_idx] ** sp.Rational(-ri, r0)
                sub_map[z_map[node0_idx]] = rhs

        for w_key, series in res_dict.items():
            term_weight = sp.Integer(1)
            for i in range(num_nodes):
                if weight_offsets[i] < 0:
                    continue
                if quiver.graph.nodes[gauge_nodes[i]]["data"].algebra != "U":
                    continue
                net_flux = (
                    (w_key >> weight_shifts[i])
                    & ((1 << (weight_shifts[i + 1] - weight_shifts[i])) - 1)
                ) - weight_offsets[i]
                if net_flux != 0:
                    z_exp = (
                        sp.Rational(int(net_flux), 2)
                        if is_doubled
                        else int(net_flux)
                    )
                    term_weight *= z_map[gauge_nodes[i]] ** z_exp

            if sub_map:
                term_weight = term_weight.subs(sub_map)

            if decoupling_node is not False and decoupling_node is not None:
                fix_series = np.zeros_like(series)
                for e in range(order_2x + 1):
                    if e < 2:
                        fix_series[e] = series[e]
                    else:
                        fix_series[e] = series[e] - series[e - 2]
                series = fix_series

            for e in range(order_2x + 1):
                if series[e] != 0:
                    power = e if double_charge else sp.Rational(e, 2)
                    terms_to_add.append(
                        sp.Rational(int(series[e]), pin_div)
                        * term_weight
                        * (t_sym**power)
                    )
        return sp.Add(*terms_to_add) if terms_to_add else sp.Integer(0)

    if decoupling_node is not False and decoupling_node is not None:
        fix_res = np.zeros_like(total_res)
        for e in range(order_2x + 1):
            if e < 2:
                fix_res[e] = total_res[e]
            else:
                fix_res[e] = total_res[e] - total_res[e - 2]
        total_res = fix_res

    if as_list:
        return [int(total_res[i]) // pin_div for i in range(order_2x + 1)]

    t_sym = sp.Symbol("t", positive=True)
    res_expr = sp.Integer(0)
    for e in range(order_2x + 1):
        if total_res[e] != 0:
            power = e if double_charge else sp.Rational(e, 2)
            res_expr += (
                sp.Rational(int(total_res[e]), pin_div) * (t_sym**power)
            )
    return res_expr


def _average_twisted_hs(
    quiver: Quiver,
    group: Sequence[Sequence[Sequence[int]]],
    max_flux: int | dict[int, int] | None,
    order: int | float,
    decoupling_node: int | bool | None,
    as_list: bool,
    max_mem_gb: float,
    dp_width_threshold: int,
    dp_state_threshold: int,
    num_cpus: int,
    force_dfs: bool,
    refined: bool | Sequence[int] | set[int],
    half_integer: (
        bool
        | Sequence[int]
        | set[int]
        | frozenset[int]
        | dict[int, int | bool]
    ),
    double_charge: bool,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    *,
    warn: bool = True,
) -> list[int] | sp.Expr:
    """Average the twisted Coulomb branch monopole formula over a finite group.

    Evaluates the Burnside/Molien average `(1/|Gamma|) sum_{g in Gamma}
    HS_g(t; z)` across all permutation elements `g in Gamma` and identifies
    topological fugacities along `Gamma`-orbits.

    Args:
        quiver (Quiver): The parent quiver graph.
        group (Sequence[Sequence[Sequence[int]]]): Finite permutation subgroup
            elements in disjoint cycle notation.
        max_flux (int | dict[int, int] | None): Uniform integer flux bound,
            per-node `{node_idx: bound}` mapping, or `None` for automatic
            lacing-scaled per-node bounds.
        order (int | float): Series truncation order in `t`.
        decoupling_node (int | bool | None): Cut-vertex node index or flag for
            decoupling the overall U(1) factor.
        as_list (bool): If True, returns unrefined series coefficients as a
            list.
        max_mem_gb (float): Memory cap in gigabytes for DP state tables.
        dp_width_threshold (int): Maximum cutwidth before switching to DFS.
        dp_state_threshold (int): Maximum state count before switching to DFS.
        num_cpus (int): Number of parallel CPU threads for Numba DFS kernels.
        force_dfs (bool): If True, forces depth-first search summation.
        refined (bool | Sequence[int] | set[int]): Refinement specification.
        half_integer (bool): If True, evaluates the half-integer magnetic flux
            sector.
        double_charge (bool): If True, rescales powers of `t` by 2.
        unrefine_nodes (Sequence[int] | int | None): Node indices to exclude
            from refinement. Defaults to None.
        fugacities (dict | Sequence | None): Custom topological fugacity
            mapping. Defaults to None.
        warn (bool): If `True`, emit diagnostic `MqtoolsWarning`s when the
            quiver is `'Ugly'` or `'Bad'` or when `decoupling_node` breaks
            wreathed symmetry. Defaults to `True`.

    Returns:
        list[int] | sp.Expr: Orbit-averaged wreathed Coulomb branch Hilbert
        series.
    """
    from tqdm import tqdm

    _warn_quiver_quality(quiver, warn=warn, stacklevel=4)

    refined_set = _resolve_refined_set(
        quiver, refined, unrefine_nodes, fugacities
    )
    is_refined = len(refined_set) > 0

    user_provided_node = (
        decoupling_node is not None and decoupling_node is not True
    )

    if not user_provided_node:
        if decoupling_node is True or _has_decoupled_u1(quiver):
            decoupling_node = _select_auto_decoupling_node(quiver)
        else:
            decoupling_node = False

    if (
        user_provided_node
        and isinstance(decoupling_node, int)
        and not isinstance(decoupling_node, bool)
    ):
        breaks_symmetry = False
        for g in group:
            for cycle in g:
                if decoupling_node in cycle and len(cycle) > 1:
                    breaks_symmetry = True
                    break
            if breaks_symmetry:
                break

        if breaks_symmetry:
            cv = get_best_cut_vertex(quiver)
            _emit_user_warning(
                f"Decoupling node {decoupling_node} breaks the symmetry of "
                "the wreathed group. Defaulting to decoupling at the pivotal "
                f"node {cv}.",
                warn=warn,
                stacklevel=3,
            )
            decoupling_node = cv

    import multiprocessing as mp

    disable_bar = len(group) <= 1 or mp.current_process().name != "MainProcess"
    total_series = None
    for _i_g, g in enumerate(
        tqdm(group, desc="Evaluating group elements", disable=disable_bar)
    ):
        res = _evaluate_hs_twisted_element(
            quiver,
            g,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined_set if is_refined else False,
            half_integer,
            double_charge,
        )
        if total_series is None:
            total_series = res
        else:
            if is_refined or not as_list:
                total_series += res
            else:
                if len(res) > len(total_series):
                    total_series.extend([0] * (len(res) - len(total_series)))
                for i in range(len(res)):
                    total_series[i] += res[i]

    # Compute global orbits for fugacity identification
    nodes = list(quiver.graph.nodes())
    global_orbits = []
    visited = set()
    for u in nodes:
        if u not in visited:
            orbit = {u}
            queue = [u]
            while queue:
                curr = queue.pop(0)
                for g in group:
                    for cycle in g:
                        if curr in cycle:
                            for v in cycle:
                                if v not in orbit:
                                    orbit.add(v)
                                    queue.append(v)
            global_orbits.append(sorted(orbit))
            visited.update(orbit)

    global_z_map = {}
    for orbit in global_orbits:
        rep = min(orbit)
        sym = sp.Symbol(f"z{rep}", positive=True)
        for u in orbit:
            global_z_map[sp.Symbol(f"z{u}", positive=True)] = sym

    if is_refined or not as_list:
        if is_refined:
            rep_sub_map: dict[sp.Symbol, sp.Expr] = {}
            if decoupling_node is not False:
                # Resolve the residual overall U(1) constraint of the folded
                # theory. The constraint is \prod_O z_O^{R_O} = 1 where R_O is
                # the sum of ranks in orbit O
                if decoupling_node is None or isinstance(decoupling_node, bool):
                    cv = _select_auto_decoupling_node(quiver)
                else:
                    cv = decoupling_node

                u1_weights = (
                    _u1_decoupling_lacing_weights(quiver, cv)
                    if isinstance(cv, int) and not isinstance(cv, bool)
                    else {}
                )

                orbit_ranks = {}
                orbit_refined = {}
                for orbit in global_orbits:
                    rep = min(orbit)
                    rep_sym = sp.Symbol(f"z{rep}", positive=True)
                    u_orbit = [
                        n
                        for n in orbit
                        if not quiver.graph.nodes[n]["data"].is_flavor
                        and getattr(
                            quiver.graph.nodes[n]["data"], "algebra", "U"
                        )
                        == "U"
                    ]
                    if not u_orbit:
                        continue
                    orbit_ranks[rep_sym] = sum(
                        u1_weights.get(n, quiver.graph.nodes[n]["data"].rank)
                        for n in u_orbit
                    )
                    orbit_refined[rep_sym] = bool(set(u_orbit) & refined_set)

                cv_sym = sp.Symbol(f"z{cv}", positive=True)
                cv_rep = global_z_map.get(cv_sym, cv_sym)

                if cv_rep in orbit_ranks:
                    r_cv = orbit_ranks[cv_rep]
                    # Create the substitution:
                    # z_cv_rep = \prod z_i^{-R_i / R_cv}
                    rhs = sp.Integer(1)
                    for rep_sym, r_rep in orbit_ranks.items():
                        if rep_sym != cv_rep and orbit_refined.get(
                            rep_sym, True
                        ):
                            rhs *= rep_sym ** sp.Rational(-r_rep, r_cv)
                    rep_sub_map[cv_rep] = rhs

                for rep_sym, is_ref in orbit_refined.items():
                    if not is_ref and rep_sym != cv_rep:
                        rep_sub_map[rep_sym] = sp.Integer(1)

            combined_z_sub = {
                z_u: rep_sub_map.get(rep_sym, rep_sym)
                for z_u, rep_sym in global_z_map.items()
                if z_u != rep_sub_map.get(rep_sym, rep_sym)
            }
            for rep_sym, val in rep_sub_map.items():
                combined_z_sub.setdefault(rep_sym, val)

            if combined_z_sub and hasattr(total_series, "free_symbols"):
                free_syms = total_series.free_symbols
                active_z_sub = {
                    k: v for k, v in combined_z_sub.items() if k in free_syms
                }
                if active_z_sub:
                    total_series = total_series.xreplace(active_z_sub)
            if len(group) == 1:
                return total_series
            return sp.expand(total_series / len(group))
        if len(group) == 1:
            return total_series
        return sp.expand(total_series / len(group))
    else:
        return [c // len(group) for c in total_series]


def _evaluate_hs_twisted_element(
    quiver: Quiver,
    element: Sequence[Sequence[int]],
    max_flux: int | dict[int, int] | None,
    order: int | float,
    decoupling_node: int | bool | None = None,
    as_list: bool = True,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    refined: bool | Sequence[int] | set[int] = False,
    half_integer: (
        bool
        | Sequence[int]
        | set[int]
        | frozenset[int]
        | dict[int, int | bool]
    ) = False,
    double_charge: bool = False,
    is_branch_eval: bool = False,
    cut_cycle_nodes: Sequence[int] | None = None,
    *,
    _nbr_parity_sector: dict[int, int] | None = None,
) -> list[int] | sp.Expr | tuple[Any, ...]:
    """Evaluate the Coulomb branch monopole formula twisted by an element `g`.

    Restricts magnetic fluxes `m` to the `g`-invariant sublattice where
    `m_{g(u)} = m_u` along each cycle of `g` and sums the folded conformal
    dimension and Casimir factors.

    Args:
        quiver (Quiver): The quiver graph representation.
        element (Sequence[Sequence[int]]): Permutation element in cycle
            notation.
        max_flux (int | dict[int, int] | None): Uniform integer flux bound,
            per-node `{node_idx: bound}` mapping, or `None` for automatic
            lacing-scaled per-node bounds.
        order (int | float): Series truncation order in `t`.
        decoupling_node (int | bool | None): Node index or flag for decoupling
            the overall U(1) factor. Defaults to None.
        as_list (bool): If True, returns unrefined series coefficients as a
            list. Defaults to True.
        max_mem_gb (float): Memory cap in gigabytes for DP state tables.
            Defaults to 0.0.
        dp_width_threshold (int): Maximum cutwidth before switching to DFS.
            Defaults to 5.
        dp_state_threshold (int): Maximum state count before switching to DFS.
            Defaults to 1000000.
        num_cpus (int): Number of parallel CPU threads for Numba DFS kernels.
            Defaults to 1.
        force_dfs (bool): If True, forces depth-first search summation.
            Defaults to False.
        refined (bool | Sequence[int] | set[int]): Refinement specification.
            Defaults to False.
        half_integer (bool): If True, evaluates the half-integer magnetic flux
            sector. Defaults to False.
        double_charge (bool): If True, rescales powers of `t` by 2. Defaults
            to False.
        is_branch_eval (bool): Internal flag for cut-cycle branch evaluation.
            Defaults to False.
        cut_cycle_nodes (Sequence[int] | None): Nodes belonging to the cut
            cycle during branch decomposition. Defaults to None.

    Returns:
        list[int] | sp.Expr | tuple[Any, ...]: Twisted Hilbert series
        coefficients, symbolic series, or branch evaluation tuple.

    Raises:
        ValueError: If an invalid cut-cycle configuration or unsupported node
            attribute is encountered during twisted evaluation.
    """
    quality = "Good"
    if not is_branch_eval and not isinstance(max_flux, int):
        with contextlib.suppress(
            AttributeError, KeyError, ValueError, TypeError
        ):
            quality = quiver.classify_quiver()
    max_flux_map = _resolve_per_node_max_flux(
        quiver, order, max_flux, quality
    )

    refined_set = _resolve_refined_set(quiver, refined)
    is_refined = len(refined_set) > 0

    order_2x = 2 * order if isinstance(order, int) else int(round(2 * order))
    gauge_nodes = []
    flavor_map = {}

    sorted_indices = sorted(quiver.graph.nodes())
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        rank = node_data.rank
        if node_data.is_flavor:
            flavor_map[idx] = tuple([0] * rank)
        else:
            gauge_nodes.append(idx)

    if decoupling_node is None:
        decoupling_node = (
            _select_auto_decoupling_node(quiver)
            if _has_decoupled_u1(quiver)
            else False
        )
    elif decoupling_node is True:
        decoupling_node = _select_auto_decoupling_node(quiver)

    node_to_cycle = {}
    cycles = []

    for cycle in element:
        g_cycle = [u for u in cycle if u in gauge_nodes]
        if g_cycle:
            cycles.append(g_cycle)
            for u in g_cycle:
                node_to_cycle[u] = len(cycles) - 1

    for u in gauge_nodes:
        if u not in node_to_cycle:
            cycles.append([u])
            node_to_cycle[u] = len(cycles) - 1

    if not is_branch_eval and all(len(c) == 1 for c in cycles):
        return _evaluate_hs_coulomb(
            quiver,
            max_flux=max_flux_map,
            order=order,
            decoupling_node=decoupling_node,
            as_list=as_list,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            dp_width_threshold=dp_width_threshold,
            dp_state_threshold=dp_state_threshold,
            num_cpus=num_cpus,
            force_dfs=force_dfs,
            refined=refined_set if is_refined else False,
            half_integer=half_integer,
            warn=False,
        )

    num_cycles = len(cycles)

    cycle_graph = nx.Graph()
    cycle_graph.add_nodes_from(range(num_cycles))
    for u, v in quiver.graph.edges():
        if u in gauge_nodes and v in gauge_nodes:
            cu = node_to_cycle[u]
            cv = node_to_cycle[v]
            if cu != cv:
                cycle_graph.add_edge(cu, cv)

    if num_cycles > 1:
        cut_cycle_idx = None
        if is_branch_eval and cut_cycle_nodes is not None:
            for i, cyc in enumerate(cycles):
                if any(u in cut_cycle_nodes for u in cyc):
                    cut_cycle_idx = i
                    break
        cycle_edges = list(cycle_graph.edges())
        cycle_ranks = {
            i: quiver.graph.nodes[cycles[i][0]]["data"].rank
            for i in range(num_cycles)
        }
        ordered_cycle_indices, _ = _order_nodes_for_dp(
            list(range(num_cycles)),
            cycle_edges,
            cycle_ranks,
            root_node=cut_cycle_idx,
        )
        cycles = [cycles[i] for i in ordered_cycle_indices]
        node_to_cycle = {}
        for i, cyc in enumerate(cycles):
            for u in cyc:
                node_to_cycle[u] = i

        # Rebuild cycle_graph with the new cycle indices
        new_cycle_graph = nx.Graph()
        new_cycle_graph.add_nodes_from(range(num_cycles))
        for u, v in quiver.graph.edges():
            if u in gauge_nodes and v in gauge_nodes:
                cu = node_to_cycle[u]
                cv = node_to_cycle[v]
                if cu != cv:
                    new_cycle_graph.add_edge(cu, cv)
        cycle_graph = new_cycle_graph

    cycle_to_fix = -1
    if isinstance(decoupling_node, int) and not isinstance(
        decoupling_node, bool
    ):
        for idx, cyc_test in enumerate(cycles):
            if decoupling_node in cyc_test:
                cycle_to_fix = idx
                break
    elif decoupling_node is not False:
        cut_cycles_indices = list(nx.articulation_points(cycle_graph))
        best_cv_idx = None
        best_score = (-1, -float("inf"))
        for cv_idx in cut_cycles_indices:
            cg_copy = cycle_graph.copy()
            cg_copy.remove_node(cv_idx)
            comps = list(nx.connected_components(cg_copy))
            max_comp_size = max(len(comp) for comp in comps)
            score = (len(comps), -max_comp_size)
            if score > best_score:
                best_score = score
                best_cv_idx = cv_idx

        if best_cv_idx is not None:
            cycle_to_fix = best_cv_idx
        else:
            for idx, cyc_test in enumerate(cycles):
                if len(cyc_test) == 1:
                    u_test = cyc_test[0]
                    if quiver.graph.nodes[u_test]["data"].rank == 1:
                        cycle_to_fix = idx
                        break
            if cycle_to_fix == -1 and len(cycles) > 0:
                cycle_to_fix = 0

    if is_branch_eval and isinstance(half_integer, frozenset):
        shift_mask = set(half_integer)
        is_doubled = True
    elif half_integer is False or half_integer is None:
        shift_mask = set()
        is_doubled = False
    else:
        shift_mask = _resolve_half_integer_coset(quiver, half_integer)
        is_doubled = len(shift_mask) > 0
        if not is_branch_eval and not is_doubled:
            if not is_refined and as_list:
                return [0] * (order_2x + 1)
            return sp.Integer(0)

    num_shifted_pin = (
        sum(
            1
            for u in shift_mask
            if getattr(quiver.graph.nodes[u]["data"], "global_form", None)
            in ("Pin+", "Pin-")
        )
        if (is_doubled and not is_branch_eval)
        else 0
    )
    pin_div = 1 << num_shifted_pin

    odd_ortho_nbrs, parity_nbr_nodes = _resolve_ortho_parity_coupling(
        quiver, gauge_nodes, shift_mask
    )
    if (
        not is_branch_eval
        and _nbr_parity_sector is None
        and parity_nbr_nodes
    ):
        parity_cycles = sorted({node_to_cycle[v] for v in parity_nbr_nodes})
        sector_results = [
            _evaluate_hs_twisted_element(
                quiver,
                element,
                max_flux_map,
                order,
                decoupling_node=decoupling_node,
                as_list=as_list,
                max_mem_gb=max_mem_gb,
                dp_width_threshold=dp_width_threshold,
                dp_state_threshold=dp_state_threshold,
                num_cpus=num_cpus,
                force_dfs=force_dfs,
                refined=refined,
                half_integer=half_integer,
                double_charge=double_charge,
                is_branch_eval=False,
                cut_cycle_nodes=cut_cycle_nodes,
                _nbr_parity_sector={
                    u_c: bit
                    for cyc_idx, bit in zip(
                        parity_cycles, sector_bits, strict=False
                    )
                    for u_c in cycles[cyc_idx]
                },
            )
            for sector_bits in itertools.product(
                (0, 1), repeat=len(parity_cycles)
            )
        ]
        if isinstance(sector_results[0], list):
            return [
                sum(vals) for vals in zip(*sector_results, strict=False)
            ]
        return sp.expand(sp.Add(*sector_results))

    active_sector = _nbr_parity_sector or {}

    def _node_parity_eta(u_node: int, m_flux: Sequence[int]) -> int:
        """Compute effective charge-conjugation parity bit `eta` for `u_node`.

        Args:
            u_node (int): Gauge node index.
            m_flux (Sequence[int]): Monopole flux tuple on `u_node`.

        Returns:
            int: Effective parity bit `0` or `1`.
        """
        nd_u = quiver.graph.nodes[u_node]["data"]
        gf_u = getattr(nd_u, "global_form", None)
        if gf_u not in _DISCONNECTED_ORTHO_FORMS:
            return 0
        n_u_val = getattr(nd_u, "N", 2 * nd_u.rank)
        nbr_eta = (
            sum(
                active_sector.get(v_nb, 0)
                for v_nb in odd_ortho_nbrs.get(u_node, ())
            )
            % 2
        )
        if n_u_val == 1:
            return 0 if gf_u in ("O-", "Pin-") else nbr_eta
        self_eta = (
            _flux_int_sum(m_flux, is_doubled, u_node in shift_mask) % 2
            if gf_u in ("O-", "Pin-")
            else 0
        )
        return (self_eta + nbr_eta) % 2

    flux_lists = []
    for i, cyc in enumerate(cycles):
        u = cyc[0]
        node_u = quiver.graph.nodes[u]["data"]
        rank = node_u.rank
        algebra = getattr(node_u, "algebra", "U")
        flux_len = node_u.N if algebra == "SU" else rank
        mf_cyc = max(max_flux_map.get(u_c, 0) for u_c in cyc)
        n_val = (
            getattr(node_u, "N", 2 * rank) if algebra == "SO" else None
        )
        if is_doubled:
            in_shift = [u_c in shift_mask for u_c in cyc]
            if any(in_shift) and not all(in_shift):
                flux_lists.append([])
                continue
            cyc_doubled_even = not all(in_shift)
        else:
            cyc_doubled_even = False
        f_list = _generate_weyl_chamber_fluxes(
            algebra,
            flux_len,
            mf_cyc,
            half_integer=is_doubled,
            n_val=n_val,
            fix_last_zero=(
                cycle_to_fix != -1 and i == cycle_to_fix and not is_branch_eval
            ),
            doubled_even=cyc_doubled_even,
            global_form=getattr(node_u, "global_form", None),
        )
        if u in active_sector:
            target_p = active_sector[u]
            f_list = [
                m
                for m in f_list
                if _flux_int_sum(m, is_doubled, u in shift_mask) % 2
                == target_p
            ]
        flux_lists.append(f_list)

    self_dual_algs = ("SO", "USp", "G2", "F4", "E7", "E8")

    if num_cycles > 1 and not is_branch_eval and not is_refined:
        cut_cycles_indices = list(nx.articulation_points(cycle_graph))
        if cut_cycles_indices:
            from mqtools.quiver import Quiver

            best_cv_idx = None
            best_score = (-1, -float("inf"))
            best_branches = []

            for cv_idx in cut_cycles_indices:
                cg_copy = cycle_graph.copy()
                cg_copy.remove_node(cv_idx)
                comps = list(nx.connected_components(cg_copy))

                max_comp_size = max(len(comp) for comp in comps)
                score = (len(comps), -max_comp_size)

                if score > best_score:
                    best_score = score
                    best_cv_idx = cv_idx
                    best_branches = [comp | {cv_idx} for comp in comps]

            if best_cv_idx is not None:
                cut_nodes = tuple(cycles[best_cv_idx])
                combined_table = None

                offset = max(200, 10 * order)

                # Group branches into orbits under element
                def apply_g(
                    node_idx: int, element: Sequence[Sequence[int]]
                ) -> int:
                    """Return the image of `node_idx` under `element`.

                    Args:
                        node_idx (int): Quiver node index.
                        element (Sequence[Sequence[int]]): Disjoint cycle list.

                    Returns:
                        int: Mapped node index `g(node_idx)`.
                    """
                    for c in element:
                        if node_idx in c:
                            idx = c.index(node_idx)
                            return c[(idx + 1) % len(c)]
                    return node_idx

                orbits = []
                processed_branches = set()

                # We need to apply element to cycle indices in the branch
                # (which are sets of c_idx)
                # First, find which nodes are in which cycle
                cycle_to_nodes = {
                    c_idx: cycles[c_idx] for c_idx in range(len(cycles))
                }
                node_to_cycle = {}
                for c_idx, c_nodes in cycle_to_nodes.items():
                    for u in c_nodes:
                        node_to_cycle[u] = c_idx

                for i, branch in enumerate(best_branches):
                    if i in processed_branches:
                        continue

                    current_orbit = [branch]
                    processed_branches.add(i)

                    current_branch = set(branch)
                    while True:
                        next_branch = set()
                        for c_idx in current_branch:
                            # Map the first node of the cycle to see where the
                            # cycle goes
                            mapped_u = apply_g(
                                cycle_to_nodes[c_idx][0], element
                            )
                            mapped_c_idx = node_to_cycle.get(mapped_u, c_idx)
                            next_branch.add(mapped_c_idx)

                        matched_idx = -1
                        for j, other_branch in enumerate(best_branches):
                            if set(other_branch) == next_branch:
                                matched_idx = j
                                break

                        if matched_idx == -1 or matched_idx == i:
                            break

                        if matched_idx not in processed_branches:
                            processed_branches.add(matched_idx)
                            current_orbit.append(best_branches[matched_idx])

                        current_branch = next_branch

                    orbits.append(current_orbit)

                for orbit in orbits:
                    # branch_nodes is the union of all nodes in all branches
                    # in the orbit (plus any adjacent flavor nodes)
                    branch_nodes = set()
                    for branch in orbit:
                        for c_idx in branch:
                            if c_idx != best_cv_idx:
                                for u_g in cycles[c_idx]:
                                    branch_nodes.add(u_g)
                                    for nb in quiver.graph.neighbors(u_g):
                                        if quiver.graph.nodes[nb][
                                            "data"
                                        ].is_flavor:
                                            branch_nodes.add(nb)

                    if len(branch_nodes) == 0:
                        continue

                    # Generate branch quiver
                    branch_quiver = Quiver([], [])
                    branch_quiver.graph = quiver.graph.subgraph(
                        list(branch_nodes) + list(cut_nodes)
                    ).copy()

                    # Get sub-group acting on branch
                    b_nodes = list(branch_quiver.graph.nodes())
                    sub_g = []
                    for c in element:
                        sub_c = [u for u in c if u in b_nodes]
                        if len(sub_c) > 0:
                            sub_g.append(tuple(sub_c))
                    sub_g = tuple(sub_g)

                    branch_keys, branch_vals = _evaluate_hs_twisted_element(
                        branch_quiver,
                        sub_g,
                        max_flux_map,
                        order,
                        decoupling_node,
                        as_list=False,
                        max_mem_gb=max_mem_gb,
                        dp_width_threshold=dp_width_threshold,
                        dp_state_threshold=dp_state_threshold,
                        num_cpus=num_cpus,
                        force_dfs=force_dfs,
                        refined=refined,
                        half_integer=(
                            frozenset(shift_mask & set(b_nodes))
                            if is_doubled
                            else False
                        ),
                        double_charge=double_charge,
                        is_branch_eval=True,
                        cut_cycle_nodes=cut_nodes,
                        _nbr_parity_sector=active_sector,
                    )

                    if combined_table is None:
                        combined_table = dict(
                            zip(branch_keys, branch_vals, strict=False)
                        )
                    else:
                        new_table = {}
                        arr_size = branch_vals.shape[1]
                        for i_k, k in enumerate(branch_keys):
                            if k in combined_table:
                                new_table[k] = _convolve_branch_series(
                                    combined_table[k],
                                    branch_vals[i_k],
                                    offset,
                                    arr_size,
                                )
                        combined_table = new_table

                final_res: list[int] = [0] * (order_2x + 1)
                cv_rep_node = cycles[best_cv_idx][0]
                cv_alg = getattr(
                    quiver.graph.nodes[cv_rep_node]["data"],
                    "algebra",
                    "U",
                )
                cv_rank = quiver.graph.nodes[cv_rep_node][
                    "data"
                ].rank
                cv_n = (
                    getattr(
                        quiver.graph.nodes[cv_rep_node]["data"],
                        "N",
                        2 * cv_rank,
                    )
                    if cv_alg == "SO"
                    else None
                )
                cv_gf = getattr(
                    quiver.graph.nodes[cv_rep_node]["data"],
                    "global_form",
                    None,
                )
                cv_eps = getattr(
                    quiver.graph.nodes[cv_rep_node]["data"],
                    "epsilon",
                    0,
                )
                cyc_len = len(cycles[best_cv_idx])

                # We also need the cut cycle's internal edges to adjust the
                # dimension
                internal_edges = []
                for u in cycles[best_cv_idx]:
                    for v in quiver.graph.neighbors(u):
                        if v in cycles[best_cv_idx] and u < v:
                            raw_w = quiver.graph.edges[u, v].get("weight", 1)
                            for m_w, q_u, q_v in _unpack_edge_channels(
                                raw_w, u, v, False, False
                            ):
                                internal_edges.append((m_w, q_u, q_v))

                edge_t_val = 1 if cv_alg in self_dual_algs else 0

                fl = flux_lists[best_cv_idx]
                fl_tuples = [tuple(m) for m in fl]

                for k_tuple, poly in combined_table.items():
                    if k_tuple not in fl_tuples:
                        continue
                    k = fl_tuples.index(k_tuple)
                    m = fl[k]

                    if (
                        decoupling_node is not False
                        and decoupling_node is not None
                        and m
                        and m[-1] != 0
                    ):
                        continue

                    w_cv = (
                        _exceptional_numba_flux_row(cv_alg, m)
                        if cv_alg in _EXCEPTIONAL_ALGEBRAS
                        else m
                    )
                    w_cv_len = len(w_cv)
                    int_edge_dim = 0
                    for m_w, q_u, q_v in internal_edges:
                        edge_dim = 0
                        for a in range(w_cv_len):
                            for b in range(w_cv_len):
                                v1 = q_u * w_cv[a] - q_v * w_cv[b]
                                edge_dim += abs(v1)
                                if edge_t_val == 1:
                                    v2 = q_u * w_cv[a] + q_v * w_cv[b]
                                    edge_dim += abs(v2)
                        if edge_t_val == 1 and cv_eps == 1:
                            for a in range(w_cv_len):
                                edge_dim += abs(q_u * w_cv[a]) + abs(
                                    q_v * w_cv[a]
                                )
                        int_edge_dim += m_w * edge_dim

                    d2_base = sum(
                        local_monopole_dim_2x(quiver, u, m, flavor_map)
                        for u in cycles[best_cv_idx]
                    )

                    delta_2x = d2_base + int_edge_dim
                    delta = delta_2x // 2 if is_doubled else delta_2x

                    shifted_poly = np.zeros_like(poly)
                    if delta < 0:
                        shift_amt = -delta
                        if shift_amt < len(poly):
                            shifted_poly[:-shift_amt] = poly[shift_amt:]
                    elif delta > 0:
                        shift_amt = delta
                        if shift_amt < len(poly):
                            shifted_poly[shift_amt:] = poly[:-shift_amt]
                    else:
                        shifted_poly = poly

                    p_dict = prefactor_series_2x(
                        m,
                        order_2x,
                        cv_alg,
                        cv_n,
                        global_form=cv_gf,
                        parity_eta=_node_parity_eta(cv_rep_node, m),
                    )
                    p_scaled = {}
                    for e_pow, c_coeff in p_dict.items():
                        if e_pow * cyc_len <= order_2x:
                            p_scaled[e_pow * cyc_len] = c_coeff

                    cut_w = 0
                    g_map = {}
                    for cycle in element:
                        for idx_g in range(len(cycle)):
                            g_map[cycle[idx_g]] = cycle[
                                (idx_g + 1) % len(cycle)
                            ]
                    for u in cycles[best_cv_idx]:
                        for v in quiver.graph.neighbors(u):
                            if v in gauge_nodes and u < v:
                                raw_w = quiver.graph.edges[u, v].get(
                                    "weight", 1
                                )
                                if (
                                    g_map.get(u, u) == v
                                    and g_map.get(v, v) == u
                                ):
                                    for w, q_u, _ in _unpack_edge_channels(
                                        raw_w, u, v, False, False
                                    ):
                                        cut_w += w * abs(q_u)

                    parity_exp = (
                        (cut_w * sum(m)) // 2
                        if (is_doubled and cut_w % 2 == 0)
                        else cut_w * sum(m)
                    )
                    if cut_w > 0 and parity_exp % 2 != 0:
                        for e_pow in p_scaled:
                            p_scaled[e_pow] = -p_scaled[e_pow]

                    for e_pow, c_coeff in p_scaled.items():
                        c_int = int(c_coeff)
                        if c_int == 0:
                            continue
                        for i_term in range(order_2x + 1):
                            idx = i_term + offset - e_pow
                            if 0 <= idx < len(shifted_poly):
                                val = int(shifted_poly[idx])
                                if val != 0:
                                    final_res[i_term] += c_int * val

                if decoupling_node is not False and decoupling_node is not None:
                    final_res = [
                        final_res[e]
                        if e < 2
                        else final_res[e] - final_res[e - 2]
                        for e in range(order_2x + 1)
                    ]

                if as_list:
                    res_final = []
                    for e in range(0, order_2x + 1, 2):
                        res_final.append(int(final_res[e]) // pin_div)
                    return res_final
                else:
                    t = sp.Symbol("t", positive=True)
                    ans = 0
                    for e in range(order_2x + 1):
                        if final_res[e] != 0:
                            power = e if double_charge else sp.Rational(e, 2)
                            ans += (
                                sp.Rational(int(final_res[e]), pin_div)
                                * (t**power)
                            )
                    return ans

    max_fluxes_per_node = max(len(fl) for fl in flux_lists) if flux_lists else 0
    ranks = np.zeros(num_cycles, dtype=np.int32)
    for i, cyc in enumerate(cycles):
        node_rep = quiver.graph.nodes[cyc[0]]["data"]
        alg_rep = getattr(node_rep, "algebra", "U")
        if alg_rep in _EXCEPTIONAL_ALGEBRAS:
            ranks[i] = len(_exceptional_numba_flux_row(alg_rep, ()))
        elif alg_rep == "SU":
            ranks[i] = node_rep.N
        else:
            ranks[i] = node_rep.rank
    max_rank = int(np.max(ranks)) if num_cycles > 0 else 0

    keep_idx = -1
    if is_branch_eval:
        for idx_c, cyc in enumerate(cycles):
            if set(cyc) == set(cut_cycle_nodes):
                keep_idx = idx_c
                break
    keep_node_flux = keep_idx

    max_cv_shift = 0
    if is_branch_eval and keep_idx != -1:
        for m_cv in flux_lists[keep_idx]:
            d2_cv = sum(
                local_monopole_dim_2x(quiver, u_cv, m_cv, flavor_map)
                for u_cv in cycles[keep_idx]
            )
            if is_doubled:
                d2_cv = d2_cv // 2
            if -d2_cv > max_cv_shift:
                max_cv_shift = int(-d2_cv)

    eff_order_2x = order_2x + max_cv_shift

    offset = max(200, 10 * order)
    num_fluxes = np.zeros(num_cycles, dtype=np.int32)
    flux_arr = np.zeros(
        (num_cycles, max_fluxes_per_node, max_rank), dtype=np.int32
    )
    dim2_arr = np.full(
        (num_cycles, max_fluxes_per_node), 999999, dtype=np.int32
    )
    coeff_size = eff_order_2x + 1
    coeff_arr = np.zeros(
        (num_cycles, max_fluxes_per_node, coeff_size), dtype=np.int64
    )
    cycle_lengths = np.zeros(num_cycles, dtype=np.int64)

    cut_weights = np.zeros(num_cycles, dtype=np.int32)

    g_map = {}
    for cycle in element:
        for idx in range(len(cycle)):
            g_map[cycle[idx]] = cycle[(idx + 1) % len(cycle)]

    for u in gauge_nodes:
        if u not in g_map:
            g_map[u] = u

    for u in gauge_nodes:
        for v in quiver.graph.neighbors(u):
            if v in gauge_nodes and u < v:
                raw_w = quiver.graph.edges[u, v].get("weight", 1)
                c_u = node_to_cycle[u]
                if g_map[u] == v and g_map[v] == u:
                    for w, q_u, _ in _unpack_edge_channels(
                        raw_w, u, v, False, False
                    ):
                        cut_weights[c_u] += w * abs(q_u)

    for i, cyc in enumerate(cycles):
        u_rep = cyc[0]
        cyc_len = len(cyc)
        cycle_lengths[i] = cyc_len
        node_rep = quiver.graph.nodes[u_rep]["data"]
        alg_rep = getattr(node_rep, "algebra", "U")
        gf_rep = getattr(node_rep, "global_form", None)
        eps_rep = getattr(node_rep, "epsilon", 0)
        fl = flux_lists[i]
        num_fluxes[i] = len(fl)

        internal_edges = []
        for u in cyc:
            for v in quiver.graph.neighbors(u):
                if v in cyc and u < v:
                    raw_w = quiver.graph.edges[u, v].get("weight", 1)
                    for m_w, q_u, q_v in _unpack_edge_channels(
                        raw_w, u, v, False, False
                    ):
                        internal_edges.append((m_w, q_u, q_v))

        for f_idx, m in enumerate(fl):
            alg = alg_rep
            w_row = (
                _exceptional_numba_flux_row(alg, m)
                if alg in _EXCEPTIONAL_ALGEBRAS
                else m
            )
            flux_arr[i, f_idx, : len(w_row)] = w_row

            if is_branch_eval and set(cyc) == set(cut_cycle_nodes):
                d2_l = 0
            else:
                d2_base = sum(
                    local_monopole_dim_2x(quiver, u, m, flavor_map) for u in cyc
                )
                edge_t_val = 1 if alg in self_dual_algs else 0
                int_edge_dim = 0
                if internal_edges:
                    rank_rep = len(w_row)
                    for m_w, q_u, q_v in internal_edges:
                        edge_dim = 0
                        for a in range(rank_rep):
                            for b in range(rank_rep):
                                v1 = q_u * w_row[a] - q_v * w_row[b]
                                edge_dim += abs(v1)
                                if edge_t_val == 1:
                                    v2 = q_u * w_row[a] + q_v * w_row[b]
                                    edge_dim += abs(v2)
                        if edge_t_val == 1 and eps_rep == 1:
                            for a in range(rank_rep):
                                edge_dim += abs(q_u * w_row[a]) + abs(
                                    q_v * w_row[a]
                                )
                        int_edge_dim += m_w * edge_dim

                d2_l = d2_base + int_edge_dim
                if is_doubled:
                    d2_l = d2_l // 2
            dim2_arr[i, f_idx] = d2_l

            if d2_l <= eff_order_2x:
                if is_branch_eval and set(cyc) == set(cut_cycle_nodes):
                    p_scaled = {0: 1}
                else:
                    n_u = (
                        getattr(
                            node_rep, "N", 2 * node_rep.rank
                        )
                        if alg == "SO"
                        else None
                    )
                    p_dict = prefactor_series_2x(
                        m,
                        eff_order_2x // cyc_len,
                        alg,
                        n_u,
                        global_form=gf_rep,
                        parity_eta=_node_parity_eta(u_rep, m),
                    )

                    p_scaled = {}
                    for e, c in p_dict.items():
                        if e * cyc_len <= eff_order_2x:
                            p_scaled[e * cyc_len] = c

                cw = cut_weights[i]
                parity_exp = (
                    (cw * sum(m)) // 2
                    if (is_doubled and cw % 2 == 0)
                    else cw * sum(m)
                )
                if cw > 0 and parity_exp % 2 != 0:
                    for e in p_scaled:
                        p_scaled[e] = -p_scaled[e]

                for e2, c in p_scaled.items():
                    if e2 < coeff_size:
                        coeff_arr[i, f_idx, e2] = c

    edge_u, edge_v, edge_w, edge_t = [], [], [], []
    for i, cyc_i in enumerate(cycles):
        for j, cyc_j in enumerate(cycles):
            if i < j:
                ch_weights: dict[tuple[int, int, int], int] = {}
                for u in cyc_i:
                    for v in cyc_j:
                        if quiver.graph.has_edge(u, v):
                            raw_w = quiver.graph.edges[u, v].get("weight", 1)
                            for m_w, q_u, q_v in _unpack_edge_channels(
                                raw_w, u, v, False, False
                            ):
                                if m_w <= 0:
                                    continue
                                # Higher cycle index j is the outer node (u)
                                # and i is the inner node (v).
                                q_hi_abs = abs(q_v)
                                q_lo_abs = abs(q_u)
                                s_flag = 1 if (q_u * q_v < 0) else 0
                                ch_key = (q_hi_abs, q_lo_abs, s_flag)
                                ch_weights[ch_key] = (
                                    ch_weights.get(ch_key, 0) + m_w
                                )
                if ch_weights:
                    u_rep = cyc_i[0]
                    v_rep = cyc_j[0]
                    alg_u = getattr(
                        quiver.graph.nodes[u_rep]["data"], "algebra", "U"
                    )
                    alg_v = getattr(
                        quiver.graph.nodes[v_rep]["data"], "algebra", "U"
                    )
                    t_mode = 0
                    if alg_u in self_dual_algs or alg_v in self_dual_algs:
                        eps_u = getattr(
                            quiver.graph.nodes[u_rep]["data"], "epsilon", 0
                        )
                        eps_v = getattr(
                            quiver.graph.nodes[v_rep]["data"], "epsilon", 0
                        )
                        if eps_u == 1 and eps_v == 1:
                            t_mode = 4
                        elif eps_v == 1:
                            t_mode = 2
                        elif eps_u == 1:
                            t_mode = 3
                        else:
                            t_mode = 1
                    for (
                        q_hi_abs,
                        q_lo_abs,
                        s_flag,
                    ), weight in ch_weights.items():
                        sign_bit = (1 << 28) if s_flag == 1 else 0
                        packed_t = (
                            int(t_mode)
                            | (int(q_hi_abs & 0xFFF) << 4)
                            | (int(q_lo_abs & 0xFFF) << 16)
                            | sign_bit
                        )
                        edge_u.append(i)
                        edge_v.append(j)
                        edge_w.append(weight)
                        edge_t.append(packed_t)

    edge_u = np.array(edge_u, dtype=np.int32)
    edge_v = np.array(edge_v, dtype=np.int32)
    edge_w = np.array(edge_w, dtype=np.int32)
    edge_t = np.array(edge_t, dtype=np.int32)

    if num_cycles == 0:
        if is_refined:
            return sp.Integer(1)
        else:
            res = [0] * (order + 1)
            res[0] = 1
            return res

    bits_arr, max_frontier_bits = _compute_dp_bits_and_frontier(
        num_cycles,
        num_fluxes,
        edge_u,
        edge_v,
        keep_node_flux=keep_idx,
        is_branch=is_branch_eval,
    )

    if not is_refined:
        if is_branch_eval:
            if max_frontier_bits > 62 or force_dfs:
                valid_keys, valid_arrays = compute_dfs_numba_branch(
                    num_cycles,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    is_doubled,
                    keep_node_flux=keep_idx,
                    max_cv_shift=max_cv_shift,
                )
            else:
                valid_keys, valid_arrays = compute_dp_numba_branch(
                    num_cycles,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    is_doubled,
                    max_mem_gb,
                    bits_arr,
                    keep_node_flux=keep_idx,
                    max_cv_shift=max_cv_shift,
                )
            fl_keep = flux_lists[keep_idx]
            valid_keys_tuples = [tuple(fl_keep[k]) for k in valid_keys]
            return valid_keys_tuples, valid_arrays
        elif max_frontier_bits > 62 or force_dfs:
            if num_cpus > 1:
                import numba

                numba.set_num_threads(num_cpus)
                total_res = compute_dfs_parallel_numba(
                    num_cycles,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    is_doubled,
                )
            else:
                total_res = compute_dfs_numba(
                    num_cycles,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    is_doubled,
                )
        else:
            total_res = compute_dp_numba(
                num_cycles,
                order_2x,
                ranks,
                num_fluxes,
                flux_arr,
                dim2_arr,
                coeff_arr,
                edge_u,
                edge_v,
                edge_w,
                edge_t,
                offset,
                is_doubled,
                max_mem_gb,
                bits_arr,
            )

    if is_refined:
        cycle_to_fix = 0
        if decoupling_node is not False and decoupling_node is not None:
            if isinstance(decoupling_node, int) and not isinstance(
                decoupling_node, bool
            ):
                for idx, cyc_test in enumerate(cycles):
                    if decoupling_node in cyc_test:
                        cycle_to_fix = idx
                        break
            else:
                for idx, cyc_test in enumerate(cycles):
                    if len(cyc_test) == 1:
                        u_test = cyc_test[0]
                        if quiver.graph.nodes[u_test]["data"].rank == 1:
                            cycle_to_fix = idx
                            break

        weight_shifts = np.zeros(num_cycles + 1, dtype=np.int64)
        weight_offsets = np.zeros(num_cycles, dtype=np.int64)
        curr_shift = 0
        flux_scale = 2 if is_doubled else 1
        for i in range(num_cycles):
            has_u_i = any(
                quiver.graph.nodes[u]["data"].algebra == "U" for u in cycles[i]
            )
            cyc_refined = any(u in refined_set for u in cycles[i]) or (
                decoupling_node is not False
                and decoupling_node is not None
                and i == cycle_to_fix
            )
            if has_u_i and cyc_refined:
                r = ranks[i]
                mf_cyc = max(max_flux_map.get(u_c, 0) for u_c in cycles[i])
                bits = int(
                    np.ceil(
                        np.log2(
                            2 * r * mf_cyc * flux_scale * cycle_lengths[i] + 2
                        )
                    )
                )
                weight_shifts[i] = curr_shift
                weight_offsets[i] = r * mf_cyc * flux_scale * cycle_lengths[i]
                curr_shift += bits
            else:
                weight_shifts[i] = curr_shift
                weight_offsets[i] = -1
        weight_shifts[num_cycles] = curr_shift

        if curr_shift > 64:
            raise ValueError("Refined HS weight packing exceeds 64 bits")

        if num_cpus > 1:
            import numba

            numba.set_num_threads(num_cpus)
            if is_branch_eval:
                res_dict = compute_dfs_parallel_refined_numba_branch(
                    num_cycles,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    weight_shifts[:-1],
                    weight_offsets,
                    is_doubled,
                    keep_node_flux,
                )
            else:
                res_dict = compute_dfs_parallel_refined_numba(
                    num_cycles,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    weight_shifts[:-1],
                    weight_offsets,
                    is_doubled,
                )
        else:
            if is_branch_eval:
                res_dict = compute_dfs_refined_numba_branch(
                    num_cycles,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    weight_shifts[:-1],
                    weight_offsets,
                    is_doubled,
                    keep_node_flux,
                )
            else:
                res_dict = compute_dfs_refined_numba(
                    num_cycles,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    offset,
                    weight_shifts[:-1],
                    weight_offsets,
                    is_doubled,
                )

        sorted(quiver.graph.nodes())
        z_map = {}
        for cyc in cycles:
            rep_node = min(cyc)
            sym = sp.Symbol(f"z{rep_node}", positive=True)
            for u in cyc:
                z_map[u] = sym
        t_sym = sp.Symbol("t", positive=True)
        if is_branch_eval:
            kf_size = num_fluxes[keep_node_flux]
            terms_to_add = [[] for _ in range(kf_size)]
        else:
            terms_to_add = []

        sub_map = {}
        if decoupling_node is not False and decoupling_node is not None:
            node0_idx = cycles[cycle_to_fix][0]
            # Ensure the decoupled cycle has a U node
            has_u = any(
                quiver.graph.nodes[u]["data"].algebra == "U"
                for u in cycles[cycle_to_fix]
            )
            if has_u:
                u1_weights = _u1_decoupling_lacing_weights(quiver, node0_idx)
                r0_total = sum(
                    u1_weights.get(u, quiver.graph.nodes[u]["data"].rank)
                    for u in cycles[cycle_to_fix]
                )
                rhs = 1
                if r0_total != 0:
                    for i in range(num_cycles):
                        if i == cycle_to_fix:
                            continue
                        if not any(u in refined_set for u in cycles[i]):
                            continue
                        # Only U nodes contribute to topological fugacity
                        ri_total = sum(
                            u1_weights.get(
                                u, quiver.graph.nodes[u]["data"].rank
                            )
                            for u in cycles[i]
                            if quiver.graph.nodes[u]["data"].algebra == "U"
                            and u in refined_set
                            and (not u1_weights or u in u1_weights)
                        )
                        if ri_total != 0:
                            rhs *= z_map[cycles[i][0]] ** sp.Rational(
                                -ri_total, r0_total
                            )
                sub_map[z_map[node0_idx]] = rhs

        for packed_w, series in res_dict.items():
            term_z = sp.Integer(1)
            for i in range(num_cycles):
                if weight_offsets[i] < 0:
                    continue
                net_flux = (packed_w >> weight_shifts[i]) & (
                    (1 << (weight_shifts[i + 1] - weight_shifts[i])) - 1
                )
                net_flux -= weight_offsets[i]
                if net_flux != 0:
                    z_exp = (
                        sp.Rational(int(net_flux), 2)
                        if is_doubled
                        else int(net_flux)
                    )
                    for u in cycles[i]:
                        if (
                            quiver.graph.nodes[u]["data"].algebra == "U"
                            and u in refined_set
                        ):
                            term_z *= z_map[u] ** z_exp

            if sub_map:
                term_z = term_z.subs(sub_map)

            if decoupling_node is not False and decoupling_node is not None:
                fix_series = np.zeros(order_2x + 1, dtype=np.int64)
                for e in range(order_2x + 1):
                    if e < 2:
                        fix_series[e] = series[e]
                    else:
                        fix_series[e] = series[e] - series[e - 2]
                series = fix_series

            if is_branch_eval:
                for kf_idx in range(num_fluxes[keep_node_flux]):
                    for e in range(min(series.shape[1], order_2x + 201)):
                        if series[kf_idx, e] != 0:
                            power = e if double_charge else sp.Rational(e, 2)
                            terms_to_add[kf_idx].append(
                                series[kf_idx, e] * term_z * (t_sym**power)
                            )
            else:
                for e in range(order_2x + 1):
                    c = series[e]
                    if c != 0:
                        power = e if double_charge else sp.Rational(e, 2)
                        terms_to_add.append(
                            sp.Rational(int(c), pin_div)
                            * term_z
                            * (t_sym**power)
                        )

        if is_branch_eval:
            kf_size = num_fluxes[keep_node_flux]
            final_poly = np.zeros(kf_size, dtype=object)
            for i in range(kf_size):
                final_poly[i] = (
                    sp.Add(*terms_to_add[i])
                    if terms_to_add[i]
                    else sp.Integer(0)
                )
            out_keys = np.arange(kf_size, dtype=np.int64)
            return out_keys, final_poly
        return sp.Add(*terms_to_add) if terms_to_add else sp.Integer(0)
    else:
        if decoupling_node is not False and decoupling_node is not None:
            fix_res = np.zeros(order_2x + 1, dtype=np.int64)
            for e in range(order_2x + 1):
                if e < 2:
                    fix_res[e] = total_res[e]
                else:
                    fix_res[e] = total_res[e] - total_res[e - 2]
            total_res = fix_res

        if as_list:
            return [int(total_res[e]) // pin_div for e in range(order_2x + 1)]
        else:
            t_sym = sp.Symbol("t", positive=True)
            poly = sp.Integer(0)
            for e in range(order_2x + 1):
                c = total_res[e]
                if c != 0:
                    power = e if double_charge else sp.Rational(e, 2)
                    poly += sp.Rational(int(c), pin_div) * (t_sym**power)
            return poly
