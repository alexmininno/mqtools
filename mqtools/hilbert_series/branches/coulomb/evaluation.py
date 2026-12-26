"""Evaluation algorithms for the Coulomb branch monopole formula.

Computes magnetic lattice sums, Weyl group symmetry factors, topological
fugacity weightings, and cut-vertex branch recombinations.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import networkx as nx
import numpy as np
import sympy as sp
from numba import njit, types
from numba.typed import Dict

from mqtools.physics import (
    _compute_gauge_lacing_ratios,
    _get_quiver_hyperedges,
    _has_decoupled_u1,
    _node_rep_dim_and_index,
    _unpack_edge_channels,
)
from mqtools.utils import _emit_user_warning

from ...utils.factorization import _get_best_cut_vertex_graph
from .hall_littlewood import (
    _coerce_weight_to_bourbaki_dynkin,
    _decode_hl_synthetic_fugacity_key,
    _evaluate_hl_branch_table,
    _hl_fugacity_symbol_name,
    _hl_synthetic_fugacity_key,
    _HLTailSpec,
    _parse_exact_half_int,
    _recognize_hl_tail,
    _resolve_algebra_spec,
    _resolve_slodowy_orbit,
    _should_collapse_hl_tail,
)
from .numba_compute import (
    _compute_edge_potentials_numba,
    _compute_peeled_bounds_numba,
    _DPSoftMemoryLimitError,
    _mixing_dim_2x_py,
    _normalize_flux_scale,
    compute_conditioned_dp_numba,
    compute_conditioned_dp_numba_branch,
    compute_dfs_numba,
    compute_dfs_numba_branch,
    compute_dfs_parallel_numba,
    compute_dfs_parallel_numba_branch,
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
    _compute_twisted_abelian_kernel_action,
    _exceptional_numba_flux_row,
    _flux_int_sum,
    _generate_weyl_chamber_fluxes,
    _get_abelian_matter_kernel,
    _get_node_rep_weights_2x,
    _hyperedge_d2_contribution_2x,
    _order_nodes_for_dp,
    _resolve_half_integer_coset,
    _resolve_per_node_max_flux,
    _select_auto_decoupling_node,
    _select_decoupling_nodes_per_component,
    _solve_u1_fugacity_elimination,
    _u1_decoupling_lacing_weights,
    get_best_cut_vertex,
    local_monopole_dim_2x,
    prefactor_series_2x,
)


if TYPE_CHECKING:
    from mqtools.quiver import Quiver


# Out-of-band int64 sentinel (> 2^50 threshold in Numba edge-potential kernels,
# leaving 5 bits of signed int64 headroom) marking pruned or unreachable fluxes.
_PRUNED_DIM2_SENTINEL: int = 1 << 58
_INF_DIM2: int = _PRUNED_DIM2_SENTINEL

# Default soft per-worker DP state-table memory ceiling (in GB) used when
# max_mem_gb <= 0.0 so oversized unconstrained DP frontiers fall back cleanly
# to bounded-memory DFS before exhausting host RAM.
_DEFAULT_SOFT_DP_MEM_GB: float = 3.5

# Minimum active flux-product state count (or single-node active flux count)
# required before enabling multi-core Numba dispatch in _select_effective_cpus.
_MIN_PARALLEL_FRONTIER_STATES: int = 512
_MIN_PARALLEL_NODE_FLUXES: int = 32


def _compute_flavor_ref_parities(
    quiver: Quiver,
    flavor_refs: dict[int, int] | None,
) -> tuple[dict[int, int], dict[int, int]]:
    """Precompute `Z_2` flavor-reflection parity bits per gauge node.

    Args:
        quiver (Quiver): The quiver graph representation.
        flavor_refs (dict[int, int] | None): Mapping `{flavor_node: hh_code}`
            encoding `(hh_count % 2) | (((hh_count // 2) % 2) << 1)`.

    Returns:
        tuple[dict[int, int], dict[int, int]]: `(int_parity, shift_parity)`
        dicts mapping each affected gauge node `u` to its modulo-2 parity bit
        on integer fluxes and half-integer shifted cosets.
    """
    if not flavor_refs:
        return {}, {}
    int_par: dict[int, int] = {}
    shift_par: dict[int, int] = {}
    for f_n, hh_code in flavor_refs.items():
        if f_n not in quiver.graph or hh_code == 0:
            continue
        int_b = int(hh_code) & 1
        shift_b = (int(hh_code) >> 1) & 1
        for u_nb in quiver.graph.neighbors(f_n):
            if u_nb == f_n:
                continue
            nd_u = quiver.graph.nodes[u_nb]["data"]
            if getattr(nd_u, "is_flavor", False):
                continue
            raw_w = quiver.graph.edges[u_nb, f_n].get("weight", 1)
            for mult, q_u, _ in _unpack_edge_channels(
                raw_w, u_nb, f_n, False, True
            ):
                if mult <= 0:
                    continue
                q_abs = abs(int(q_u))
                if int_b:
                    int_par[u_nb] = (int_par.get(u_nb, 0) + mult * q_abs) % 2
                if shift_b:
                    shift_par[u_nb] = (
                        shift_par.get(u_nb, 0) + mult * q_abs
                    ) % 2

    for he in _get_quiver_hyperedges(quiver):
        mult_he = int(he.get("multiplicity", 1))
        if mult_he <= 0:
            continue
        nodes_he = list(he.get("nodes", ()))
        charges_he = list(he.get("charges", (1,) * len(nodes_he)))
        reps_he = list(he.get("reps", ("fundamental",) * len(nodes_he)))
        for idx_f, f_n in enumerate(nodes_he):
            hh_code = flavor_refs.get(f_n, 0)
            if hh_code == 0 or f_n not in quiver.graph:
                continue
            int_b = int(hh_code) & 1
            shift_b = (int(hh_code) >> 1) & 1
            other_f_dim = 1
            for idx_o, u_o in enumerate(nodes_he):
                if idx_o == idx_f or u_o not in quiver.graph:
                    continue
                nd_o = quiver.graph.nodes[u_o]["data"]
                if getattr(nd_o, "is_flavor", False):
                    d_o, _, _ = _node_rep_dim_and_index(nd_o, reps_he[idx_o])
                    other_f_dim *= max(1, int(d_o))
            eff_mult = mult_he * other_f_dim
            for idx_g, u_g in enumerate(nodes_he):
                if idx_g == idx_f or u_g not in quiver.graph:
                    continue
                nd_g = quiver.graph.nodes[u_g]["data"]
                if getattr(nd_g, "is_flavor", False):
                    continue
                if reps_he[idx_g] not in ("fundamental", "antifundamental"):
                    continue
                q_abs = abs(int(charges_he[idx_g]))
                if int_b:
                    int_par[u_g] = (int_par.get(u_g, 0) + eff_mult * q_abs) % 2
                if shift_b:
                    shift_par[u_g] = (
                        shift_par.get(u_g, 0) + eff_mult * q_abs
                    ) % 2

    return int_par, shift_par


def _normalize_baryonic_flux(
    quiver: Quiver,
    baryonic_flux: Any,
) -> tuple[dict[int, int], set[int]]:
    """Validate and normalize `baryonic_flux` on `"SU"` gauge nodes.

    Args:
        quiver (Quiver): The quiver graph representation.
        baryonic_flux (Any): Fixed background baryonic flux mapping
            `{u: m_B}`, sequence/set of `"SU"` gauge node IDs, `True` (all
            `"SU"` gauge nodes), `False`, or `None`.

    Returns:
        tuple[dict[int, int], set[int]]: Pair `(fixed_map, sum_nodes)` where
        `fixed_map` maps `"SU"` gauge node IDs to fixed integer background
        baryonic fluxes `m_B` and `sum_nodes` lists `"SU"` gauge node IDs
        summed over all integer `m_B` sectors weighted by `b{u} ** m_B`.

    Raises:
        TypeError: If `baryonic_flux`, a node ID, or an `m_B` value has an
            invalid type (such as `bool` for node IDs or `m_B`).
        ValueError: If any referenced node is missing from `quiver`, is a
            flavor node, or does not have Lie algebra `"SU"`.
    """
    if baryonic_flux is None or baryonic_flux is False:
        return {}, set()
    if baryonic_flux is True:
        su_nodes = {
            int(u)
            for u in quiver.graph.nodes()
            if not getattr(quiver.graph.nodes[u]["data"], "is_flavor", False)
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "SU"
        }
        return {}, su_nodes
    if isinstance(baryonic_flux, Mapping):
        fixed_map: dict[int, int] = {}
        for u_raw, mb_raw in baryonic_flux.items():
            if isinstance(u_raw, bool) or not isinstance(
                u_raw, (int, np.integer)
            ):
                raise TypeError(
                    "baryonic_flux node key must be an int, "
                    f"got {type(u_raw).__name__}."
                )
            if isinstance(mb_raw, bool) or not isinstance(
                mb_raw, (int, np.integer)
            ):
                raise TypeError(
                    "baryonic_flux sector value must be an int, "
                    f"got {type(mb_raw).__name__}."
                )
            u_id = int(u_raw)
            if u_id not in quiver.graph:
                raise ValueError(
                    f"baryonic_flux references unknown node {u_id}."
                )
            nd_u = quiver.graph.nodes[u_id]["data"]
            if getattr(nd_u, "is_flavor", False) or (
                getattr(nd_u, "algebra", "U") != "SU"
            ):
                raise ValueError(
                    f"baryonic_flux node {u_id} must be an 'SU' gauge node."
                )
            fixed_map[u_id] = int(mb_raw)
        return fixed_map, set()
    if isinstance(
        baryonic_flux, (Sequence, set, frozenset)
    ) and not isinstance(baryonic_flux, (str, bytes)):
        sum_nodes: set[int] = set()
        for u_raw in baryonic_flux:
            if isinstance(u_raw, bool) or not isinstance(
                u_raw, (int, np.integer)
            ):
                raise TypeError(
                    "baryonic_flux sequence entries must be int node IDs, "
                    f"got {type(u_raw).__name__}."
                )
            u_id = int(u_raw)
            if u_id not in quiver.graph:
                raise ValueError(
                    f"baryonic_flux references unknown node {u_id}."
                )
            nd_u = quiver.graph.nodes[u_id]["data"]
            if getattr(nd_u, "is_flavor", False) or (
                getattr(nd_u, "algebra", "U") != "SU"
            ):
                raise ValueError(
                    f"baryonic_flux node {u_id} must be an 'SU' gauge node."
                )
            sum_nodes.add(u_id)
        return {}, sum_nodes
    raise TypeError(
        "baryonic_flux must be a mapping, sequence of int, bool, or None, "
        f"got {type(baryonic_flux).__name__}."
    )


def _resolve_active_baryonic_pack_set(
    baryonic_sum_nodes: set[int],
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
) -> set[int]:
    """Resolve `"SU"` baryonic-sum nodes retaining symbolic `b{u}` fugacities.

    Args:
        baryonic_sum_nodes (set[int]): Active `"SU"` baryonic-sum node IDs.
        unrefine_nodes (Sequence[int] | int | None, optional): Node indices
            whose fugacities are specialized to `1`. Defaults to `None`.
        fugacities (dict | Sequence | None, optional): Custom fugacity mapping
            or sequence. Defaults to `None`.

    Returns:
        set[int]: Subset of `baryonic_sum_nodes` retaining `b{u}` symbols.
    """
    if not baryonic_sum_nodes:
        return set()
    b_pack = set(baryonic_sum_nodes)
    if unrefine_nodes is not None:
        if isinstance(unrefine_nodes, (int, np.integer)) and not isinstance(
            unrefine_nodes, bool
        ):
            b_pack.discard(int(unrefine_nodes))
        else:
            b_pack -= {int(u) for u in unrefine_nodes}
    if isinstance(fugacities, dict):
        for k, v in fugacities.items():
            if v == 1 or v == "1" or v is False:
                if isinstance(k, (int, np.integer)) and not isinstance(
                    k, bool
                ):
                    b_pack.discard(int(k))
                elif isinstance(k, str):
                    if k.startswith("b_") and k[2:].isdigit():
                        b_pack.discard(int(k[2:]))
                    elif k.startswith("b") and k[1:].isdigit():
                        b_pack.discard(int(k[1:]))
    return b_pack


def _flavor_ref_sign(
    u_node: int,
    m_flux: Sequence[int],
    is_doubled: bool,
    shift_mask: set[int],
    int_par: dict[int, int],
    shift_par: dict[int, int],
    *,
    flux_scale: int | None = None,
    flux_residue: int = 0,
) -> int:
    """Evaluate the `Z_2` flavor-reflection sign `+-1` on `(u_node, m_flux)`.

    Args:
        u_node (int): Gauge node index.
        m_flux (Sequence[int]): Monopole flux tuple on `u_node`.
        is_doubled (bool): Whether flux coordinates are doubled (`2 * m`).
        shift_mask (set[int]): Set of half-integer shifted gauge nodes.
        int_par (dict[int, int]): Integer-flux parity map from
            `_compute_flavor_ref_parities`.
        shift_par (dict[int, int]): Shifted-coset parity map from
            `_compute_flavor_ref_parities`.
        flux_scale (int | None, optional): Positive integer magnetic flux
            scale `k >= 1` overriding `is_doubled`. Defaults to `None`.
        flux_residue (int, optional): Coset residue `0 <= r_u < flux_scale`
            when `flux_scale` is supplied. Defaults to `0`.

    Returns:
        int: `+1` or `-1` phase factor.
    """
    if not int_par and not shift_par:
        return 1
    if flux_scale is not None:
        eff_scale = _normalize_flux_scale(flux_scale)
        eff_res = int(flux_residue) % eff_scale
    else:
        eff_scale = 2 if is_doubled else 1
        eff_res = (
            1
            if (
                is_doubled
                and (u_node in shift_mask)
                and len(m_flux) > 0
                and (int(m_flux[0]) % 2 != 0)
            )
            else 0
        )
    is_half_shifted = (
        eff_res != 0 and (2 * eff_res == eff_scale) and len(m_flux) > 0
    )
    bit = 0
    if is_half_shifted and shift_par.get(u_node, 0) % 2 == 1:
        bit ^= 1
    if not is_half_shifted and int_par.get(u_node, 0) % 2 == 1:
        m_sum = _flux_int_sum(
            m_flux, flux_scale=eff_scale, flux_residue=eff_res
        )
        if m_sum % 2 != 0:
            bit ^= 1
    return -1 if bit else 1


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


def _compute_optimal_core_order(
    num_nodes: int,
    num_peeled: int,
    active_nf: np.ndarray,
    bits_arr: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    keep_node_flux: int = -1,
    is_branch: bool = False,
) -> tuple[np.ndarray, int, int, int]:
    """Find a Phase-2 core elimination order minimizing active frontier states.

    Uses exact Held--Karp subset dynamic programming when the unpeeled core has
    `n_core <= 12` vertices (and a greedy minimum-frontier heuristic for larger
    cores) so anchored `decoupling_node` or low-cardinality vertices are
    processed early rather than last.

    Args:
        num_nodes (int): Total number of gauge nodes or orbit cycles.
        num_peeled (int): Number of degree-1 peeled prefix nodes.
        active_nf (np.ndarray): Conformal-dimension-pruned flux counts per
            node.
        bits_arr (np.ndarray): Bit widths per node for packed frontier keys.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        keep_node_flux (int, optional): Retained cut-vertex index in branch
            mode. Defaults to `-1`.
        is_branch (bool, optional): Whether evaluating a cut-vertex branch.
            Defaults to `False`.

    Returns:
        tuple[np.ndarray, int, int, int]: 4-tuple `(core_order, max_width,
        max_frontier_bits, max_active_states)`.
    """
    n_core = num_nodes - num_peeled
    if n_core <= 0:
        return np.empty(0, dtype=np.int32), 0, 0, 0

    if n_core == 1:
        u0 = num_peeled
        keep0 = is_branch and u0 == keep_node_flux
        w0 = 1 if keep0 else (1 if num_peeled > 0 else 0)
        b0 = int(bits_arr[u0]) if keep0 else 0
        s0 = max(1, int(active_nf[u0])) if keep0 else 0
        return np.array([u0], dtype=np.int32), w0, b0, s0

    core_nodes = [num_peeled + c for c in range(n_core)]
    w_arr = [max(1, int(active_nf[u])) for u in core_nodes]
    b_arr = [int(bits_arr[u]) for u in core_nodes]
    keep_c = (
        (keep_node_flux - num_peeled)
        if (is_branch and num_peeled <= keep_node_flux < num_nodes)
        else -1
    )

    adj_mask = [0] * n_core
    for e_idx in range(len(edge_u)):
        u_e = int(edge_u[e_idx])
        v_e = int(edge_v[e_idx])
        if u_e >= num_peeled and v_e >= num_peeled and u_e != v_e:
            cu = u_e - num_peeled
            cv = v_e - num_peeled
            adj_mask[cu] |= 1 << cv
            adj_mask[cv] |= 1 << cu

    if n_core <= 12:
        n_masks = 1 << n_core
        full_mask = n_masks - 1
        f_states = [1] * n_masks
        f_bits = [0] * n_masks
        f_width = [0] * n_masks

        for mask in range(1, n_masks):
            rem = full_mask ^ mask
            st = 1
            bt = 0
            wd = 0
            for c in range(n_core):
                if ((mask >> c) & 1) and (
                    (adj_mask[c] & rem) != 0 or c == keep_c
                ):
                    st *= w_arr[c]
                    bt += b_arr[c]
                    wd += 1
            f_states[mask] = st if wd > 0 else 0
            f_bits[mask] = bt
            f_width[mask] = wd

        dp_cost: list[tuple[int, int, int, int, int] | None] = [None] * n_masks
        dp_last = [-1] * n_masks
        dp_cost[0] = (0, 0, 0, 0, 1 if num_peeled > 0 else 0)

        for mask in range(1, n_masks):
            best_c_cost: tuple[int, int, int, int, int] | None = None
            best_last = -1
            st_m = f_states[mask]
            bt_m = f_bits[mask]
            wd_m = f_width[mask]
            ov_m = 1 if bt_m > 62 else 0
            m_iter = mask
            while m_iter:
                lsb = m_iter & -m_iter
                c = lsb.bit_length() - 1
                m_iter ^= lsb
                prev = mask ^ lsb
                p_cost = dp_cost[prev]
                if p_cost is None:
                    continue
                prev_st = max(1, f_states[prev]) if prev != 0 else 1
                cand = (
                    p_cost[0] | ov_m,
                    max(p_cost[1], st_m),
                    p_cost[2] + prev_st * w_arr[c],
                    max(p_cost[3], bt_m),
                    max(p_cost[4], wd_m),
                )
                if best_c_cost is None or cand < best_c_cost:
                    best_c_cost = cand
                    best_last = c
            dp_cost[mask] = best_c_cost
            dp_last[mask] = best_last

        order_rev: list[int] = []
        cur = full_mask
        while cur > 0:
            c = dp_last[cur]
            order_rev.append(core_nodes[c])
            cur ^= 1 << c
        order_rev.reverse()
        fin_cost = dp_cost[full_mask]
        assert fin_cost is not None
        return (
            np.array(order_rev, dtype=np.int32),
            fin_cost[4],
            fin_cost[3],
            fin_cost[1],
        )

    # Greedy fallback for cores with > 12 vertices
    visited_mask = 0
    full_mask = (1 << n_core) - 1
    order_list: list[int] = []
    max_w = 1 if num_peeled > 0 else 0
    max_b = 0
    max_s = 0
    cur_f_states = 1
    for _ in range(n_core):
        best_choice = -1
        best_key: tuple[int, int, int, int] | None = None
        best_tuple = (0, 0, 0)
        for c in range(n_core):
            if (visited_mask >> c) & 1:
                continue
            cand_mask = visited_mask | (1 << c)
            rem = full_mask ^ cand_mask
            st = 1
            bt = 0
            wd = 0
            for d in range(n_core):
                if ((cand_mask >> d) & 1) and (
                    (adj_mask[d] & rem) != 0 or d == keep_c
                ):
                    st *= w_arr[d]
                    bt += b_arr[d]
                    wd += 1
            eff_st = st if wd > 0 else 0
            cand_key = (
                1 if bt > 62 else 0,
                eff_st,
                cur_f_states * w_arr[c],
                bt,
            )
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_choice = c
                best_tuple = (wd, bt, eff_st)
        visited_mask |= 1 << best_choice
        order_list.append(core_nodes[best_choice])
        wd_c, bt_c, st_c = best_tuple
        if wd_c > max_w:
            max_w = wd_c
        if bt_c > max_b:
            max_b = bt_c
        if st_c > max_s:
            max_s = st_c
        cur_f_states = max(1, st_c)

    return np.array(order_list, dtype=np.int32), max_w, max_b, max_s


def _should_use_dfs_from_active(
    num_nodes: int,
    num_peeled: int,
    peel_parent: np.ndarray,
    num_fluxes: np.ndarray,
    active_nf: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    max_frontier_bits: int,
    force_dfs: bool,
    dp_width_threshold: int,
    dp_state_threshold: int,
    keep_node_flux: int = -1,
    is_branch: bool = False,
    max_width: int | None = None,
    max_active_states: int | None = None,
) -> bool:
    """Decide whether to bypass flat-slab DP in favor of conditioned DP or DFS.

    Returns `True` whenever `force_dfs` is True, packed frontier keys exceed
    62 bits, any peeled parent's dense transfer table exceeds
    `dp_state_threshold`, active core cutwidth exceeds `dp_width_threshold`,
    or worst-case active frontier states exceed `dp_state_threshold`. When
    `force_dfs` is False, callers route `True` cases first to cycle-cutset
    conditioned forest DP (`compute_conditioned_dp_numba` /
    `compute_conditioned_dp_numba_branch`) and fall back to pruned DFS only if
    conditioned DP exceeds its soft memory ceiling.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver or branch.
        num_peeled (int): Number of degree-1 peeled prefix nodes.
        peel_parent (np.ndarray): Parent indices of peeled nodes.
        num_fluxes (np.ndarray): Raw Weyl-chamber flux counts per node.
        active_nf (np.ndarray): Pruned flux counts (`min_tot <= order_2x`).
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        max_frontier_bits (int): Peak bit width of packed DP frontier keys.
        force_dfs (bool): Whether DFS is explicitly forced.
        dp_width_threshold (int): Maximum frontier cutwidth before bypassing
            flat-slab DP.
        dp_state_threshold (int): Maximum flat-slab DP state count before
            dispatching to conditioned DP / DFS.
        keep_node_flux (int, optional): Retained cut-vertex index in branch
            mode. Defaults to `-1`.
        is_branch (bool, optional): Whether evaluating a cut-vertex branch.
            Defaults to `False`.
        max_width (int | None, optional): Precomputed peak frontier cutwidth
            under optimal `core_order`. Defaults to `None`.
        max_active_states (int | None, optional): Precomputed worst-case
            active frontier product under optimal `core_order`. Defaults to
            `None`.

    Returns:
        bool: `True` to bypass flat-slab DP (into conditioned DP or DFS),
        `False` to dispatch to flat-slab DP.
    """
    if force_dfs or max_frontier_bits > 62:
        return True
    if num_nodes <= 1:
        return False

    for v in range(num_peeled):
        p = int(peel_parent[v])
        if p >= 0 and int(num_fluxes[p]) > dp_state_threshold:
            return True
    if (
        is_branch
        and keep_node_flux >= 0
        and int(num_fluxes[keep_node_flux]) > dp_state_threshold
    ):
        return True

    if max_width is None or max_active_states is None:
        bits_tmp = np.array(
            [int(np.ceil(np.log2(int(nf) + 1))) for nf in num_fluxes],
            dtype=np.int32,
        )
        _, max_width, opt_bits, max_active_states = _compute_optimal_core_order(
            num_nodes=num_nodes,
            num_peeled=num_peeled,
            active_nf=active_nf,
            bits_arr=bits_tmp,
            edge_u=edge_u,
            edge_v=edge_v,
            keep_node_flux=keep_node_flux,
            is_branch=is_branch,
        )
        if opt_bits > 62:
            return True

    if max_width > dp_width_threshold:
        return True

    return max_active_states > dp_state_threshold


def _select_effective_cpus(num_cpus: int, active_nf: np.ndarray) -> int:
    """Select thread count avoiding multi-thread buffer overhead on tiny sums.

    Falls back to single-threaded execution (`1`) when the total active
    monopole product across all nodes is `< 512` and every node has `< 32`
    active fluxes, avoiding OpenMP barrier and thread-local buffer overhead.

    Args:
        num_cpus (int): Requested parallel CPU thread count.
        active_nf (np.ndarray): Pruned active flux counts per node.

    Returns:
        int: Effective `num_cpus` (`1` or `num_cpus`).
    """
    if num_cpus <= 1:
        return 1
    prod_active = 1
    max_a = 0
    for c in active_nf:
        ci = int(c)
        if ci > max_a:
            max_a = ci
        prod_active *= max(1, ci)
        if (
            prod_active >= _MIN_PARALLEL_FRONTIER_STATES
            or max_a >= _MIN_PARALLEL_NODE_FLUXES
        ):
            return int(num_cpus)
    return 1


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


def _validate_coulomb_method(method: str) -> str:
    """Validate the Coulomb branch evaluation `method` selector.

    Args:
        method (str): Evaluation strategy (`"auto"`, `"monopole"`, or
            `"hall_littlewood"`).

    Returns:
        str: Validated canonical `method` selector.

    Raises:
        ValueError: If `method` is not `"auto"`, `"monopole"`, or
            `"hall_littlewood"`.
    """
    if not isinstance(method, str) or method not in (
        "auto",
        "monopole",
        "hall_littlewood",
    ):
        raise ValueError(
            "method must be 'auto', 'monopole', or 'hall_littlewood', "
            f"got {method!r}."
        )
    return method


def _is_unit_fugacity_spec(val: Any) -> bool:
    """Return `True` if a custom fugacity value specializes a symbol to `1`.

    Args:
        val (Any): Entry from a `fugacities` mapping or sequence.

    Returns:
        bool: `True` when `val` disables refinement (`1`, `"1"`, or `False`).
    """
    if val is False or val == "1":
        return True
    if isinstance(val, bool):
        return False
    return bool(val == 1)


def _resolve_requested_refined_nodes(
    quiver: Any,
    refined: Any,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
) -> tuple[set[int], set[int], bool]:
    """Resolve user-requested refined gauge nodes across all gauge algebras.

    Args:
        quiver (Any): Quiver or subgraph namespace with `.graph`.
        refined (Any): Refinement selector (`bool`, `"w"`, or node collection).
        unrefine_nodes (Sequence[int] | int | None, optional): Nodes explicitly
            excluded from refinement. Defaults to `None`.
        fugacities (dict | Sequence | None, optional): Custom fugacity mapping
            or sequence. Defaults to `None`.

    Returns:
        tuple[set[int], set[int], bool]: Triple `(req_nodes, excluded_nodes,
        is_explicit_subset)` of active non-flavor gauge node indices,
        explicitly unrefined node indices, and whether `refined` was an
        explicit node collection.
    """
    all_non_flavor = sorted(
        u
        for u in quiver.graph.nodes()
        if not getattr(quiver.graph.nodes[u]["data"], "is_flavor", False)
    )
    all_nf_set = set(all_non_flavor)
    all_u_gauge = [
        u
        for u in all_non_flavor
        if getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
    ]
    is_explicit_subset = isinstance(refined, (list, tuple, set, frozenset))
    if refined == "w" or (refined is False and fugacities is None):
        return set(), set(), False
    if is_explicit_subset:
        req = {
            int(u)
            for u in refined
            if isinstance(u, (int, np.integer)) and not isinstance(u, bool)
        } & all_nf_set
    elif refined is True or (refined is False and fugacities is not None):
        req = set(all_nf_set)
    else:
        return set(), set(), False

    excluded: set[int] = set()
    if unrefine_nodes is not None:
        if isinstance(unrefine_nodes, (int, np.integer)) and not isinstance(
            unrefine_nodes, bool
        ):
            excluded.add(int(unrefine_nodes))
        else:
            excluded.update(int(u) for u in unrefine_nodes)

    if isinstance(fugacities, dict):
        str_unit_keys: set[str] = set()
        for k, v in fugacities.items():
            if not _is_unit_fugacity_spec(v):
                continue
            if isinstance(k, (int, np.integer)) and not isinstance(k, bool):
                excluded.add(int(k))
            else:
                str_unit_keys.add(str(k).strip())
        for u in all_non_flavor:
            if (
                f"z{u}" in str_unit_keys
                or f"x{u}" in str_unit_keys
                or (
                    f"x{u}_1" in str_unit_keys
                    and not any(
                        str(k).strip().startswith(f"x{u}_")
                        and not _is_unit_fugacity_spec(v)
                        for k, v in fugacities.items()
                    )
                )
            ):
                excluded.add(u)
    elif isinstance(fugacities, (list, tuple)):
        if len(fugacities) == len(all_u_gauge):
            for u, v in zip(all_u_gauge, fugacities, strict=False):
                if _is_unit_fugacity_spec(v):
                    excluded.add(u)
        elif len(fugacities) == len(all_non_flavor):
            for u, v in zip(all_non_flavor, fugacities, strict=False):
                if _is_unit_fugacity_spec(v):
                    excluded.add(u)

    req -= excluded
    return req, excluded, is_explicit_subset


def _compute_hl_branch_min_2x(
    spec: _HLTailSpec,
    cv_fluxes: Sequence[Sequence[int]],
    *,
    flux_scale: int = 1,
    cycle_len: int = 1,
) -> np.ndarray:
    """Compute exact minimum `2 * Delta` degree per pivot flux on an HL tail.

    Args:
        spec (_HLTailSpec): Recognized `T_rho[G]` tail specification.
        cv_fluxes (Sequence[Sequence[int]]): Weyl-chamber fluxes on the pivot.
        flux_scale (int, optional): Scaled integer flux denominator `>= 1`.
            Defaults to `1`.
        cycle_len (int, optional): Wreathing orbit length `>= 1`. Defaults to
            `1`.

    Returns:
        np.ndarray: Non-negative `int64` array of length `len(cv_fluxes)`.
    """
    n_cv = len(cv_fluxes)
    out = np.zeros(n_cv, dtype=np.int64)
    if n_cv == 0:
        return out
    f_scale = int(flux_scale)
    c_len = int(cycle_len)
    if spec.family == "SU":
        n_h = spec.head_dim
        r_a = n_h - 1
        spec_g = _resolve_algebra_spec(f"A{r_a}", False)
        orb, _, _ = _resolve_slodowy_orbit(spec_g, list(spec.rho), None)
        assert orb is not None
        w_rho = np.round(
            np.linalg.solve(
                spec_g.rs_bourbaki.cartan_matrix,
                np.array(orb.weighted_dynkin, dtype=float),
            )
        ).astype(int)
        for idx_f, m_cv in enumerate(cv_fluxes):
            m_ints = [
                int((_parse_exact_half_int(v, "cv_flux") / f_scale).numerator)
                for v in m_cv
            ]
            m_n = m_ints[-1]
            lam = tuple(x - m_n for x in m_ints)
            if all(x == 0 for x in lam):
                continue
            dyn_a = tuple(lam[j] - lam[j + 1] for j in range(r_a))
            delta_m = sum(
                (n_h + 1 - 2 * (j + 1)) * lam[j] for j in range(n_h)
            )
            min_tau = delta_m - sum(
                dyn_a[r_a - 1 - j] * int(w_rho[j]) for j in range(r_a)
            )
            out[idx_f] = np.int64(c_len * max(0, min_tau))
        return out

    spec_g = _resolve_algebra_spec(spec.hl_algebra, False)
    orb, _, _ = _resolve_slodowy_orbit(spec_g, list(spec.rho), None)
    assert orb is not None
    cartan = spec_g.rs_bourbaki.cartan_matrix
    r_rk = spec_g.rs_bourbaki.rank
    w_rho = np.round(
        np.linalg.solve(cartan, np.array(orb.weighted_dynkin, dtype=float))
    ).astype(int)
    w_reg = np.round(np.linalg.solve(cartan, np.full(r_rk, 2.0))).astype(int)
    w_diff = w_reg - w_rho
    for idx_f, m_cv in enumerate(cv_fluxes):
        m_real = [_parse_exact_half_int(v, "cv_flux") / f_scale for v in m_cv]
        dyn_b, _, _, _ = _coerce_weight_to_bourbaki_dynkin(
            spec_g, m_real, "orthogonal", context="cv_flux"
        )
        if all(x == 0 for x in dyn_b):
            continue
        out[idx_f] = np.int64(c_len * max(0, int(np.dot(dyn_b, w_diff))))
    return out


def _remap_zkey_node_id(node_id: int, rep_to_iso: Mapping[int, int]) -> int:
    """Remap a positive gauge node ID or negative synthetic HL key across legs.

    Args:
        node_id (int): Gauge node ID (`>= 0`) or synthetic HL key (`< 0`).
        rep_to_iso (Mapping[int, int]): Representative-to-copy node mapping.

    Returns:
        int: Remapped gauge node ID or synthetic HL key.
    """
    if node_id >= 0:
        return int(rep_to_iso.get(node_id, node_id))
    head_n, c_idx = _decode_hl_synthetic_fugacity_key(node_id)
    return _hl_synthetic_fugacity_key(
        int(rep_to_iso.get(head_n, head_n)), c_idx
    )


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
    arr_size_out = max(
        arr_size, len(a), len(b), max_idx if max_idx is not None else 0
    )
    if not bool(np.any(a[:offset])) and not bool(np.any(b[:offset])):
        hi_a = len(a) if max_idx is None else min(len(a), max_idx)
        hi_b = len(b) if max_idx is None else min(len(b), max_idx)
        hi_out = arr_size_out if max_idx is None else min(arr_size_out, max_idx)
        if hi_a <= offset or hi_b <= offset or hi_out <= offset:
            return np.zeros(arr_size_out, dtype=np.int64)
        a_pos = a[offset:hi_a]
        b_pos = b[offset:hi_b]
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
                : hi_out - offset
            ]
            out = np.zeros(arr_size_out, dtype=object)
            out[offset : offset + len(conv)] = conv
            return out
        conv = np.convolve(a_pos, b_pos)[: hi_out - offset]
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


class _HLModeAPlan(NamedTuple):
    """Precomputed Mode A Hall--Littlewood tail collapse plan at a pivot `cv`.

    Attributes:
        cv (int | None): Selected cut-vertex pivot node ID, or `None`.
        specs_by_branch (dict[frozenset[int], _HLTailSpec]): Mapping from
            `frozenset(branch_nodes)` to its collapsible `_HLTailSpec`.
        collapsed_interior_nodes (set[int]): Union of interior gauge nodes
            across all collapsible `T_rho[G]` tails at `cv`.
        unitary_tail_nodes (set[int]): Active refined `"U"` gauge node IDs
            inside collapsible `"SU"` tails.
        ortho_heads (set[int]): Active refined head node IDs `u_1` of
            collapsible orthosymplectic tails with `centralizer_rank > 0`.
        head_ranks (dict[int, int]): Mapping `head_node -> centralizer_rank`
            for all collapsible orthosymplectic tails with
            `centralizer_rank > 0`.
        req_nodes (set[int]): User-requested refined non-flavor gauge nodes.
    """

    cv: int | None
    specs_by_branch: dict[frozenset[int], _HLTailSpec]
    collapsed_interior_nodes: set[int]
    unitary_tail_nodes: set[int]
    ortho_heads: set[int]
    head_ranks: dict[int, int]
    req_nodes: set[int]


def _resolve_hl_mode_a_plan(
    quiver: Any,
    method: str,
    refined: Any,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    *,
    cv: int | None = None,
    auto_find_cv: bool = True,
    max_flux: Any = None,
    shift_mask: Any = None,
    coset_map: Mapping[int, int] | None = None,
    cc_nodes: set[int] | None = None,
    constrained_nodes: set[int] | None = None,
    dec_nodes_list: Sequence[int] | None = None,
    baryonic_nodes: set[int] | None = None,
    force_disabled: bool = False,
) -> _HLModeAPlan:
    """Build the Mode A Hall--Littlewood tail collapse and refinement plan.

    Args:
        quiver (Any): Quiver or graph wrapper with `.graph`.
        method (str): Validated Coulomb evaluation method selector.
        refined (Any): Refinement selector (`bool`, `"w"`, or node collection).
        unrefine_nodes (Sequence[int] | int | None, optional): Nodes excluded
            from refinement. Defaults to `None`.
        fugacities (dict | Sequence | None, optional): Custom fugacity mapping.
            Defaults to `None`.
        cv (int | None, optional): Preselected cut-vertex pivot. Defaults to
            `None`.
        auto_find_cv (bool, optional): Whether to locate `cv` automatically
            when `cv` is `None`. Defaults to `True`.
        max_flux (Any, optional): Explicit caller `max_flux` override.
            Defaults to `None`.
        shift_mask (Any, optional): Half-integer shift node set. Defaults to
            `None`.
        coset_map (Mapping[int, int] | None, optional): Fractional coset map.
            Defaults to `None`.
        cc_nodes (set[int] | None, optional): Charge-conjugated node set.
            Defaults to `None`.
        constrained_nodes (set[int] | None, optional): Lattice-constrained
            node set. Defaults to `None`.
        dec_nodes_list (Sequence[int] | None, optional): Active `U(1)`
            decoupling gauge node IDs. Defaults to `None`.
        baryonic_nodes (set[int] | None, optional): Nodes carrying baryonic
            flux constraints or fugacities. Defaults to `None`.
        force_disabled (bool, optional): Disable collapse unconditionally.
            Defaults to `False`.

    Returns:
        _HLModeAPlan: Resolved tail collapse and refinement plan at `cv`.
    """
    from mqtools.hilbert_series.utils.factorization import (
        _decompose_branches_graph,
    )

    req_nodes, excl_nodes, is_exp_sub = _resolve_requested_refined_nodes(
        quiver, refined, unrefine_nodes, fugacities
    )
    if force_disabled or method == "monopole":
        return _HLModeAPlan(None, {}, set(), set(), set(), {}, req_nodes)

    piv = cv
    if piv is None and auto_find_cv:
        g_nodes = [
            u
            for u in quiver.graph.nodes()
            if not getattr(quiver.graph.nodes[u]["data"], "is_flavor", False)
        ]
        if len(g_nodes) <= 1:
            return _HLModeAPlan(None, {}, set(), set(), set(), {}, req_nodes)
        g_set = set(g_nodes)
        g_chk = nx.Graph()
        g_chk.add_nodes_from(g_nodes)
        g_chk.add_edges_from(
            (u, v)
            for u, v in quiver.graph.edges()
            if u in g_set and v in g_set and u != v
        )
        for he in _get_quiver_hyperedges(quiver):
            he_g = [u_a for u_a in he.get("nodes", ()) if u_a in g_set]
            for i_a in range(len(he_g)):
                for i_b in range(i_a + 1, len(he_g)):
                    if he_g[i_a] != he_g[i_b]:
                        g_chk.add_edge(he_g[i_a], he_g[i_b])
        if not nx.is_connected(g_chk):
            return _HLModeAPlan(None, {}, set(), set(), set(), {}, req_nodes)
        piv = _get_best_cut_vertex_graph(quiver)

    if piv is None or piv not in quiver.graph:
        return _HLModeAPlan(None, {}, set(), set(), set(), {}, req_nodes)

    cv_nd = quiver.graph.nodes[piv]["data"]
    cv_alg = getattr(cv_nd, "algebra", "U")
    if getattr(cv_nd, "global_form", None) in _DISCONNECTED_ORTHO_FORMS or (
        cc_nodes and piv in cc_nodes and cv_alg in ("SO", "O")
    ):
        return _HLModeAPlan(piv, {}, set(), set(), set(), {}, req_nodes)

    specs_by_branch: dict[frozenset[int], _HLTailSpec] = {}
    collapsed_interior: set[int] = set()
    unitary_tail_nodes: set[int] = set()
    ortho_heads: set[int] = set()
    head_ranks: dict[int, int] = {}
    omega_only = refined == "w"

    for b in _decompose_branches_graph(quiver, piv):
        b_set = set(b)
        b_dec = [
            dn for dn in (dec_nodes_list or ()) if dn in b_set and dn != piv
        ]
        spec = _recognize_hl_tail(
            quiver,
            b_set,
            piv,
            shift_mask=shift_mask,
            coset_map=coset_map,
            cc_nodes=cc_nodes,
            constrained_nodes=constrained_nodes,
            decoupling_nodes=(b_dec or None),
            baryonic_nodes=baryonic_nodes,
        )
        if spec is None:
            continue
        if max_flux is not None and method == "auto" and not spec.is_bad:
            continue
        if not _should_collapse_hl_tail(
            spec, method, is_refined=bool(req_nodes), omega_only=omega_only
        ):
            continue
        specs_by_branch[frozenset(b_set)] = spec
        collapsed_interior.update(spec.path_head_to_leaf)
        if spec.family == "SU":
            unitary_tail_nodes.update(set(spec.path_head_to_leaf) & req_nodes)
        elif spec.centralizer_rank > 0:
            head_u = int(spec.path_head_to_leaf[0])
            r_c = int(spec.centralizer_rank)
            head_ranks[head_u] = r_c
            all_x_one = False
            if r_c > 1 and isinstance(fugacities, dict):
                str_f = {str(k).strip(): v for k, v in fugacities.items()}
                if all(
                    f"x{head_u}_{a}" in str_f
                    and _is_unit_fugacity_spec(str_f[f"x{head_u}_{a}"])
                    for a in range(1, r_c + 1)
                ):
                    all_x_one = True
            if head_u not in excl_nodes and not all_x_one:
                if is_exp_sub:
                    if any(u in req_nodes for u in spec.path_head_to_leaf):
                        ortho_heads.add(head_u)
                elif head_u in req_nodes:
                    ortho_heads.add(head_u)

    return _HLModeAPlan(
        piv,
        specs_by_branch,
        collapsed_interior,
        unitary_tail_nodes,
        ortho_heads,
        head_ranks,
        req_nodes,
    )


def _warn_quiver_quality(
    quiver: Quiver,
    *,
    warn: bool = True,
    stacklevel: int = 7,
    ignore_nodes: set[int] | frozenset[int] | None = None,
) -> str:
    """Classify quiver balance and optionally warn on 'Ugly' or 'Bad' inputs.

    Args:
        quiver (Quiver): The quiver graph representation.
        warn (bool): If `True`, emit a diagnostic `MqtoolsWarning` when the
            quiver is classified as `'Ugly'` or `'Bad'`. Defaults to `True`.
        stacklevel (int): Caller stack offset passed to `_emit_user_warning`.
            Defaults to `7`.
        ignore_nodes (set[int] | frozenset[int] | None, optional): Interior
            gauge node IDs of analytically collapsed Hall--Littlewood tails
            excluded from balance warnings. Defaults to `None`.

    Returns:
        str: Balance classification (`'Good'`, `'Ugly'`, or `'Bad'`).
    """
    quality = "Good"
    ig_set = set(ignore_nodes) if ignore_nodes else set()
    try:
        quality = quiver.classify_quiver()
        if quality != "Good" and ig_set:
            qc = copy.deepcopy(quiver)
            keep = set(qc.graph.nodes()) - ig_set
            for u_ig in list(ig_set):
                if u_ig not in qc.graph:
                    continue
                if any(nb in keep for nb in qc.graph.neighbors(u_ig)):
                    qc.graph.nodes[u_ig]["data"].is_flavor = True
                    for nb in list(qc.graph.neighbors(u_ig)):
                        if nb in ig_set and qc.graph.has_edge(u_ig, nb):
                            qc.graph.remove_edge(u_ig, nb)
                else:
                    qc.graph.remove_node(u_ig)
            if "hyperedges" in qc.graph.graph:
                qc.graph.graph["hyperedges"] = [
                    he
                    for he in qc.graph.graph["hyperedges"]
                    if all(u_h in qc.graph for u_h in he.get("nodes", ()))
                ]
            quality = qc.classify_quiver()
        if quality != "Good" and warn:
            bad_nodes = []
            ugly_nodes = []
            max_report = 10

            for i, node in quiver.graph.nodes(data=True):
                if i in ig_set:
                    continue
                node_data = node["data"]
                exc = node_data.excess_number
                if exc is not None and not node_data.is_flavor:
                    alg = node_data.algebra
                    if alg in ("G2", "F4", "E6", "E7", "E8"):
                        if exc < 0 and len(bad_nodes) < max_report:
                            bad_nodes.append((i, exc))
                    elif (
                        alg == "SO"
                        and node_data.N == 2
                        and getattr(node_data, "global_form", None)
                        in ("Spin", "Pin+", "Pin-")
                    ):
                        if exc <= -1 and len(bad_nodes) < max_report:
                            bad_nodes.append((i, exc))
                        elif -1 < exc < -0.5 and len(ugly_nodes) < max_report:
                            ugly_nodes.append((i, exc))
                    elif alg in ("SU", "SO", "USp"):
                        if exc <= -1 and len(bad_nodes) < max_report:
                            bad_nodes.append((i, exc))
                        elif -1 < exc < 0 and len(ugly_nodes) < max_report:
                            ugly_nodes.append((i, exc))
                    elif exc < -1 and len(bad_nodes) < max_report:
                        bad_nodes.append((i, exc))
                    elif exc == -1 and len(ugly_nodes) < max_report:
                        ugly_nodes.append((i, exc))

            if quality == "Bad":
                node_str = ", ".join([f"#{n} (e={e})" for n, e in bad_nodes])
                if len(bad_nodes) == max_report:
                    node_str += ", ..."
                msg = (
                    f"Nodes {node_str} are 'Bad'. Proceeding..."
                    if node_str
                    else "Quiver is 'Bad'. Proceeding..."
                )
                _emit_user_warning(msg, warn=warn, stacklevel=stacklevel)
            elif quality == "Ugly":
                node_str = ", ".join([f"#{n} (e={e})" for n, e in ugly_nodes])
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
        elif quality == "Good" and warn:
            from mqtools.physics import _has_collective_zero_monopole

            if _has_collective_zero_monopole(quiver):
                _emit_user_warning(
                    "Quiver contains gauge-nontrivial Delta=0 block monopoles "
                    "(e.g. scaled affine k >= 2 or unframed U(N>=2)@); "
                    "monopole sum has c_0 > 1. Proceeding...",
                    warn=warn,
                    stacklevel=stacklevel,
                )
        if warn:
            from mqtools.physics import _warn_parity_anomaly

            _warn_parity_anomaly(quiver, warn=warn, stacklevel=stacklevel + 1)
    except AttributeError:
        # Lightweight mock/partial graph objects without classify_quiver()
        return quality
    return quality


def _cc_prefactor_series_2x(
    m_vec: Sequence[int] | int,
    order_2x: int,
    algebra: str = "SO",
    N: int | None = None,
    parity_eta: int = 0,
) -> dict[int, int]:
    """Compute the charge-conjugation twisted (`chi = -1`) Casimir series.

    For `SO(2r)` nodes, evaluates `P_{O+(2r)}(t, m; eta) - P_{O+(2r)}(t, m;
    1 - eta)`. For `U(N)` / `SU(N)` nodes on self-conjugate fluxes (`m = -m`),
    evaluates the outer-automorphism folded Casimir factor weighted by
    `(-1)^parity_eta`.

    Args:
        m_vec (Sequence[int] | int): Dominant magnetic flux vector `m`.
        order_2x (int): Maximum exponent in the `t^2` series expansion.
        algebra (str, optional): Gauge algebra (`"SO"`, `"O"`, `"U"`, or
            `"SU"`). Defaults to `"SO"`.
        N (int | None, optional): Fundamental dimension `N`. Defaults to
            `None`.
        parity_eta (int, optional): Bare monopole charge-conjugation parity
            `eta in {0, 1}`. Defaults to `0`.

    Returns:
        dict[int, int]: Mapping from `2*Delta` exponents to signed integer
        coefficients.
    """
    if isinstance(m_vec, (int, np.integer)):
        m_vec = (int(m_vec),)
    eff_alg = "SO" if algebra in _DISCONNECTED_ORTHO_FORMS else algebra
    eta_bit = int(parity_eta) % 2
    if eff_alg == "SO":
        p0 = prefactor_series_2x(
            m_vec, order_2x, "SO", N, global_form="O+", parity_eta=eta_bit
        )
        p1 = prefactor_series_2x(
            m_vec, order_2x, "SO", N, global_form="O+", parity_eta=1 - eta_bit
        )
        out: dict[int, int] = {}
        for e2 in sorted(set(p0) | set(p1)):
            diff = int(p0.get(e2, 0)) - int(p1.get(e2, 0))
            if diff != 0:
                out[e2] = diff
        return out

    if eff_alg in ("U", "SU"):
        if any(
            m_vec[a] != -m_vec[len(m_vec) - 1 - a] for a in range(len(m_vec))
        ):
            return {}
        from collections import Counter

        fzeros = sum(1 for x in m_vec if x == 0)
        pos_counts = Counter(x for x in m_vec if x > 0).values()
        # Start with (-1)^eta_bit at degree 0
        res: dict[int, int] = {0: -1 if eta_bit == 1 else 1}
        # Zero-flux block: prod_{j=1..fzeros} 1 / (1 - (-1)^j t^(2j))
        start_j = 2 if (eff_alg == "SU" and fzeros > 0) else 1
        for j in range(start_j, fzeros + 1):
            d = 2 * j
            sign_j = -1 if (j % 2 == 1) else 1
            if d > order_2x:
                continue
            new_res: dict[int, int] = {}
            for e0, c0 in res.items():
                sk = 1
                for k in range((order_2x - e0) // d + 1):
                    e_new = e0 + k * d
                    new_res[e_new] = new_res.get(e_new, 0) + c0 * sk
                    sk *= sign_j
            res = {k: v for k, v in new_res.items() if v != 0}
        # Positive-negative paired blocks: prod_{j=1..c} 1 / (1 - t^(4j))
        for c in pos_counts:
            for j in range(1, c + 1):
                d = 4 * j
                if d > order_2x:
                    continue
                new_res = {}
                for e0, c0 in res.items():
                    for k in range((order_2x - e0) // d + 1):
                        e_new = e0 + k * d
                        new_res[e_new] = new_res.get(e_new, 0) + c0
                res = {k: v for k, v in new_res.items() if v != 0}
        return res

    return prefactor_series_2x(m_vec, order_2x, algebra, N)


@njit(cache=True)
def _eval_2edge_packed_numba(
    m_hi: np.ndarray,
    m_lo: np.ndarray,
    r_hi: int,
    r_lo: int,
    w_e: int,
    t_e: int,
) -> int:
    """Compute `2 * Delta` for a packed 2-node edge inside Numba kernels.

    Args:
        m_hi (np.ndarray): Flux row of higher-indexed endpoint.
        m_lo (np.ndarray): Flux row of lower-indexed endpoint.
        r_hi (int): Flux length of higher-indexed endpoint.
        r_lo (int): Flux length of lower-indexed endpoint.
        w_e (int): Edge multiplicity.
        t_e (int): 64-bit packed mode and charge word.

    Returns:
        int: Twice the hypermultiplet mixing dimension.
    """
    t_mode = t_e & 0xF
    q_hi = (t_e >> 4) & 0xFFFFFFF
    q_lo = (t_e >> 32) & 0xFFFFFFF
    sign_flip = (t_e >> 60) & 1
    if q_hi == 0:
        q_hi = 1
    if q_lo == 0:
        q_lo = 1
    if sign_flip == 1:
        q_lo = -q_lo
    pair_sum = 0
    for i in range(r_hi):
        mu_i = q_hi * int(m_hi[i])
        for j in range(r_lo):
            mv_j = q_lo * int(m_lo[j])
            v1 = mu_i - mv_j
            a1 = v1 if v1 >= 0 else -v1
            if t_mode == 0:
                pair_sum += a1
            else:
                v2 = mu_i + mv_j
                a2 = v2 if v2 >= 0 else -v2
                pair_sum += a1 + a2
    if t_mode == 2 or t_mode == 4:
        for j in range(r_lo):
            mv_j = q_lo * int(m_lo[j])
            pair_sum += mv_j if mv_j >= 0 else -mv_j
    if t_mode == 3 or t_mode == 4:
        for i in range(r_hi):
            mu_i = q_hi * int(m_hi[i])
            pair_sum += mu_i if mu_i >= 0 else -mu_i
    return w_e * pair_sum


@njit(cache=True)
def _eval_hyperedge_s_abs_numba(
    h_idx: int,
    chosen_f: np.ndarray,
    he_leg_start: np.ndarray,
    leg_pos: np.ndarray,
    leg_w_len: np.ndarray,
    leg_table_offset: np.ndarray,
    he_weights_flat: np.ndarray,
) -> int:
    """Evaluate `sum |w_0 + ... + w_{k-1}|` for hyperedge `h_idx` in Numba.

    Args:
        h_idx (int): Hyperedge index.
        chosen_f (np.ndarray): Active chosen flux index per position.
        he_leg_start (np.ndarray): CSR start offsets into leg arrays.
        leg_pos (np.ndarray): Active DFS position of each hyperedge leg.
        leg_w_len (np.ndarray): Representation dimension of each leg.
        leg_table_offset (np.ndarray): Start offset in `he_weights_flat`.
        he_weights_flat (np.ndarray): Flattened `int64` leg weight tables.

    Returns:
        int: Sum of absolute values of all tensor-product weights.
    """
    l_beg = he_leg_start[h_idx]
    l_end = he_leg_start[h_idx + 1]
    k_legs = l_end - l_beg
    if k_legs == 2:
        l0 = l_beg
        l1 = l_beg + 1
        n0 = leg_w_len[l0]
        n1 = leg_w_len[l1]
        off0 = leg_table_offset[l0] + chosen_f[leg_pos[l0]] * n0
        off1 = leg_table_offset[l1] + chosen_f[leg_pos[l1]] * n1
        s_abs = 0
        for i0 in range(n0):
            x0 = he_weights_flat[off0 + i0]
            for i1 in range(n1):
                v = x0 + he_weights_flat[off1 + i1]
                s_abs += v if v >= 0 else -v
        return s_abs
    if k_legs == 3:
        l0 = l_beg
        l1 = l_beg + 1
        l2 = l_beg + 2
        n0 = leg_w_len[l0]
        n1 = leg_w_len[l1]
        n2 = leg_w_len[l2]
        off0 = leg_table_offset[l0] + chosen_f[leg_pos[l0]] * n0
        off1 = leg_table_offset[l1] + chosen_f[leg_pos[l1]] * n1
        off2 = leg_table_offset[l2] + chosen_f[leg_pos[l2]] * n2
        s_abs = 0
        for i0 in range(n0):
            x0 = he_weights_flat[off0 + i0]
            for i1 in range(n1):
                x01 = x0 + he_weights_flat[off1 + i1]
                for i2 in range(n2):
                    v = x01 + he_weights_flat[off2 + i2]
                    s_abs += v if v >= 0 else -v
        return s_abs
    if k_legs == 4:
        l0 = l_beg
        l1 = l_beg + 1
        l2 = l_beg + 2
        l3 = l_beg + 3
        n0 = leg_w_len[l0]
        n1 = leg_w_len[l1]
        n2 = leg_w_len[l2]
        n3 = leg_w_len[l3]
        off0 = leg_table_offset[l0] + chosen_f[leg_pos[l0]] * n0
        off1 = leg_table_offset[l1] + chosen_f[leg_pos[l1]] * n1
        off2 = leg_table_offset[l2] + chosen_f[leg_pos[l2]] * n2
        off3 = leg_table_offset[l3] + chosen_f[leg_pos[l3]] * n3
        s_abs = 0
        for i0 in range(n0):
            x0 = he_weights_flat[off0 + i0]
            for i1 in range(n1):
                x01 = x0 + he_weights_flat[off1 + i1]
                for i2 in range(n2):
                    x012 = x01 + he_weights_flat[off2 + i2]
                    for i3 in range(n3):
                        v = x012 + he_weights_flat[off3 + i3]
                        s_abs += v if v >= 0 else -v
        return s_abs
    if k_legs == 1:
        l0 = l_beg
        n0 = leg_w_len[l0]
        off0 = leg_table_offset[l0] + chosen_f[leg_pos[l0]] * n0
        s_abs = 0
        for i0 in range(n0):
            v = he_weights_flat[off0 + i0]
            s_abs += v if v >= 0 else -v
        return s_abs

    odo = np.zeros(k_legs, dtype=np.int64)
    offs = np.empty(k_legs, dtype=np.int64)
    lens = np.empty(k_legs, dtype=np.int64)
    for k in range(k_legs):
        lk = l_beg + k
        nk = leg_w_len[lk]
        lens[k] = nk
        offs[k] = leg_table_offset[lk] + chosen_f[leg_pos[lk]] * nk
    s_abs = 0
    while True:
        v = 0
        for k in range(k_legs):
            v += he_weights_flat[offs[k] + odo[k]]
        s_abs += v if v >= 0 else -v
        carry = k_legs - 1
        while carry >= 0:
            odo[carry] += 1
            if odo[carry] < lens[carry]:
                break
            odo[carry] = 0
            carry -= 1
        if carry < 0:
            break
    return s_abs


@njit(cache=True)
def _dfs_multi_hyperedge_unrefined_numba(
    n_active: int,
    order_2x: int,
    eff_order_2x: int,
    coeff_size: int,
    offset: int,
    div_e: int,
    is_branch_eval: bool,
    keep_pos: int,
    kf_size: int,
    arr_size: int,
    use_cv_shifts: bool,
    cv_shifts_arr: np.ndarray,
    active_nf: np.ndarray,
    active_ranks: np.ndarray,
    flux_act: np.ndarray,
    dim2_act: np.ndarray,
    coeff_act: np.ndarray,
    coeff_len_act: np.ndarray,
    suffix_min: np.ndarray,
    e_pos_start: np.ndarray,
    e_other_pos: np.ndarray,
    e_w_arr: np.ndarray,
    e_t_arr: np.ndarray,
    e_cur_is_hi: np.ndarray,
    he_pos_start: np.ndarray,
    he_pos_ids: np.ndarray,
    he_scale_num: np.ndarray,
    he_denom: np.ndarray,
    he_leg_start: np.ndarray,
    leg_pos: np.ndarray,
    leg_w_len: np.ndarray,
    leg_table_offset: np.ndarray,
    leg_pot_offset: np.ndarray,
    he_weights_flat: np.ndarray,
    he_pots_flat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Iterative Numba DFS kernel for unrefined multi-hyperedge evaluation.

    Args:
        n_active (int): Number of active DFS positions after leaf peeling.
        order_2x (int): Target series truncation order in `2 * Delta` units.
        eff_order_2x (int): Shifted effective cutoff `order_2x + max_cv_shift`.
        coeff_size (int): Polynomial buffer length `eff_order_2x + 1`.
        offset (int): Zero-degree index offset for cut-vertex branch arrays.
        div_e (int): Flux doubling divisor (`2` when doubled, `1` otherwise).
        is_branch_eval (bool): Whether evaluating a cut-vertex branch table.
        keep_pos (int): Retained cut-vertex position in active DFS order.
        kf_size (int): Number of flux states on `keep_pos`.
        arr_size (int): Output branch polynomial width.
        use_cv_shifts (bool): Whether per-flux cut-vertex bounds are active.
        cv_shifts_arr (np.ndarray): Cut-vertex dimension shift bounds.
        active_nf (np.ndarray): Flux count per active DFS position.
        active_ranks (np.ndarray): Flux tuple length per active DFS position.
        flux_act (np.ndarray): Active flux row array `(n_active, max_nf, r)`.
        dim2_act (np.ndarray): Shifted local `2 * Delta` array.
        coeff_act (np.ndarray): Local Casimir polynomial coefficients.
        coeff_len_act (np.ndarray): Non-zero Casimir length per `(pos, f)`.
        suffix_min (np.ndarray): Suffix lower bounds on remaining `dim2`.
        e_pos_start (np.ndarray): CSR row offsets for backward 2-node edges.
        e_other_pos (np.ndarray): Earlier endpoint positions for 2-node edges.
        e_w_arr (np.ndarray): Multiplicity array for backward 2-node edges.
        e_t_arr (np.ndarray): Packed type/charge words for 2-node edges.
        e_cur_is_hi (np.ndarray): Endpoint ordering flags for 2-node edges.
        he_pos_start (np.ndarray): CSR row offsets for completing hyperedges.
        he_pos_ids (np.ndarray): Hyperedge indices completing at each `pos`.
        he_scale_num (np.ndarray): Numerator multipliers per hyperedge.
        he_denom (np.ndarray): Denominator divisors per hyperedge.
        he_leg_start (np.ndarray): CSR leg offsets per hyperedge.
        leg_pos (np.ndarray): Active DFS position of each hyperedge leg.
        leg_w_len (np.ndarray): Representation weight count per leg.
        leg_table_offset (np.ndarray): Flat weight-table offset per leg.
        leg_pot_offset (np.ndarray): Flat potential-table offset per leg.
        he_weights_flat (np.ndarray): Flattened per-flux leg weight tables.
        he_pots_flat (np.ndarray): Flattened per-flux median potentials.

    Returns:
        tuple[np.ndarray, np.ndarray, int]: `(total_out, branch_out, err_code)`
        where `err_code` is `0` on success, `1` on 2-edge quarter-integer
        dimension, `2` on hyperedge quarter-integer dimension, and `3` on
        `int64` overflow saturation requiring Python big-int fallback.
    """
    overflow_lim = np.int64(1) << 61
    sentinel = np.int64(1) << 58

    total_out = np.zeros(
        order_2x + 1 if not is_branch_eval else 1, dtype=np.int64
    )
    branch_out = np.zeros(
        (kf_size, arr_size) if is_branch_eval else (1, 1), dtype=np.int64
    )
    if n_active == 0:
        if not is_branch_eval:
            total_out[0] = 1
        return total_out, branch_out, 0

    next_f = np.zeros(n_active, dtype=np.int64)
    chosen_f = np.zeros(n_active, dtype=np.int64)
    stack_d2 = np.zeros(n_active + 1, dtype=np.int64)
    stack_coeff = np.zeros((n_active + 1, coeff_size), dtype=np.int64)
    stack_coeff[0, 0] = 1
    stack_clen = np.zeros(n_active + 1, dtype=np.int64)
    stack_clen[0] = 1

    pos = 0
    while pos >= 0:
        if pos == n_active:
            curr_d2 = stack_d2[pos]
            c_len = stack_clen[pos]
            if is_branch_eval:
                kf_f = chosen_f[keep_pos]
                base_idx = curr_d2 + offset
                if base_idx < arr_size:
                    lo_c = 0 if base_idx >= 0 else -base_idx
                    hi_c = arr_size - base_idx
                    if c_len < hi_c:
                        hi_c = c_len
                    for c_i in range(lo_c, hi_c):
                        nv = (
                            branch_out[kf_f, base_idx + c_i]
                            + stack_coeff[pos, c_i]
                        )
                        if nv > overflow_lim or nv < -overflow_lim:
                            return total_out, branch_out, 3
                        branch_out[kf_f, base_idx + c_i] = nv
            else:
                if curr_d2 <= order_2x:
                    if curr_d2 >= 0:
                        rem = order_2x + 1 - curr_d2
                        if c_len < rem:
                            rem = c_len
                        for c_i in range(rem):
                            nv = (
                                total_out[curr_d2 + c_i]
                                + stack_coeff[pos, c_i]
                            )
                            if nv > overflow_lim or nv < -overflow_lim:
                                return total_out, branch_out, 3
                            total_out[curr_d2 + c_i] = nv
                    else:
                        sh = -curr_d2
                        if sh < c_len:
                            rem = c_len - sh
                            if order_2x + 1 < rem:
                                rem = order_2x + 1
                            for c_i in range(rem):
                                nv = total_out[c_i] + stack_coeff[pos, sh + c_i]
                                if nv > overflow_lim or nv < -overflow_lim:
                                    return total_out, branch_out, 3
                                total_out[c_i] = nv
            pos -= 1
            continue

        nf = active_nf[pos]
        f_idx = next_f[pos]
        if f_idx >= nf:
            next_f[pos] = 0
            pos -= 1
            continue
        next_f[pos] = f_idx + 1

        d2_loc = dim2_act[pos, f_idx]
        if d2_loc >= sentinel:
            continue
        c_rlen = coeff_len_act[pos, f_idx]
        if c_rlen <= 0:
            continue

        chosen_f[pos] = f_idx
        if (
            use_cv_shifts
            and pos == keep_pos
            and order_2x + cv_shifts_arr[f_idx] < 0
        ):
            continue
        new_d2 = stack_d2[pos] + d2_loc

        r_cur = active_ranks[pos]
        row_cur = flux_act[pos, f_idx]
        for e_k in range(e_pos_start[pos], e_pos_start[pos + 1]):
            o_pos = e_other_pos[e_k]
            f_o = chosen_f[o_pos]
            r_o = active_ranks[o_pos]
            row_o = flux_act[o_pos, f_o]
            if e_cur_is_hi[e_k] == 1:
                d2_mix = _eval_2edge_packed_numba(
                    row_cur, row_o, r_cur, r_o, e_w_arr[e_k], e_t_arr[e_k]
                )
            else:
                d2_mix = _eval_2edge_packed_numba(
                    row_o, row_cur, r_o, r_cur, e_w_arr[e_k], e_t_arr[e_k]
                )
            if div_e > 1 and (d2_mix % div_e) != 0:
                return total_out, branch_out, 1
            new_d2 += d2_mix // div_e

        for h_ptr in range(he_pos_start[pos], he_pos_start[pos + 1]):
            h_id = he_pos_ids[h_ptr]
            s_abs = _eval_hyperedge_s_abs_numba(
                h_id,
                chosen_f,
                he_leg_start,
                leg_pos,
                leg_w_len,
                leg_table_offset,
                he_weights_flat,
            )
            num_val = he_scale_num[h_id] * s_abs
            den_val = he_denom[h_id]
            if num_val % den_val != 0:
                return total_out, branch_out, 2
            d2_he = num_val // den_val
            for lk in range(he_leg_start[h_id], he_leg_start[h_id + 1]):
                p_idx = leg_pot_offset[lk] + chosen_f[leg_pos[lk]]
                d2_he -= he_pots_flat[p_idx]
            new_d2 += d2_he

        dyn_bound = (
            order_2x + cv_shifts_arr[chosen_f[keep_pos]]
            if (use_cv_shifts and pos >= keep_pos)
            else eff_order_2x
        )
        if new_d2 + suffix_min[pos + 1] > dyn_bound:
            continue

        prev_len = stack_clen[pos]
        nxt = pos + 1
        if c_rlen == 1 and coeff_act[pos, f_idx, 0] == 1:
            for c_i in range(prev_len):
                stack_coeff[nxt, c_i] = stack_coeff[pos, c_i]
            stack_clen[nxt] = prev_len
        elif prev_len == 1 and stack_coeff[pos, 0] == 1:
            for c_i in range(c_rlen):
                stack_coeff[nxt, c_i] = coeff_act[pos, f_idx, c_i]
            stack_clen[nxt] = c_rlen
        else:
            out_len = prev_len + c_rlen - 1
            if out_len > coeff_size:
                out_len = coeff_size
            for c_i in range(out_len):
                stack_coeff[nxt, c_i] = 0
            for i_a in range(prev_len):
                va = stack_coeff[pos, i_a]
                if va == 0:
                    continue
                lim_b = out_len - i_a
                if c_rlen < lim_b:
                    lim_b = c_rlen
                for i_b in range(lim_b):
                    vb = coeff_act[pos, f_idx, i_b]
                    if vb != 0:
                        prod_v = stack_coeff[nxt, i_a + i_b] + va * vb
                        if prod_v > overflow_lim or prod_v < -overflow_lim:
                            return total_out, branch_out, 3
                        stack_coeff[nxt, i_a + i_b] = prod_v
            stack_clen[nxt] = out_len

        stack_d2[nxt] = new_d2
        if nxt < n_active:
            next_f[nxt] = 0
        pos = nxt

    return total_out, branch_out, 0


@njit(cache=True)
def _dfs_multi_hyperedge_refined_numba(
    n_active: int,
    order_2x: int,
    eff_order_2x: int,
    coeff_size: int,
    div_e: int,
    is_branch_eval: bool,
    keep_pos: int,
    kf_size: int,
    use_cv_shifts: bool,
    cv_shifts_arr: np.ndarray,
    active_nf: np.ndarray,
    active_ranks: np.ndarray,
    flux_act: np.ndarray,
    dim2_act: np.ndarray,
    coeff_act: np.ndarray,
    coeff_len_act: np.ndarray,
    suffix_min: np.ndarray,
    has_w_act: np.ndarray,
    w_shift_act: np.ndarray,
    w_off_act: np.ndarray,
    net_flux_act: np.ndarray,
    e_pos_start: np.ndarray,
    e_other_pos: np.ndarray,
    e_w_arr: np.ndarray,
    e_t_arr: np.ndarray,
    e_cur_is_hi: np.ndarray,
    he_pos_start: np.ndarray,
    he_pos_ids: np.ndarray,
    he_scale_num: np.ndarray,
    he_denom: np.ndarray,
    he_leg_start: np.ndarray,
    leg_pos: np.ndarray,
    leg_w_len: np.ndarray,
    leg_table_offset: np.ndarray,
    leg_pot_offset: np.ndarray,
    he_weights_flat: np.ndarray,
    he_pots_flat: np.ndarray,
) -> tuple[Any, int]:
    """Iterative Numba DFS kernel for refined multi-hyperedge evaluation.

    Args:
        n_active (int): Number of active DFS positions after leaf peeling.
        order_2x (int): Target series truncation order in `2 * Delta` units.
        eff_order_2x (int): Shifted effective cutoff `order_2x + max_cv_shift`.
        coeff_size (int): Polynomial buffer length `eff_order_2x + 1`.
        div_e (int): Flux doubling divisor (`2` when doubled, `1` otherwise).
        is_branch_eval (bool): Whether evaluating a cut-vertex branch table.
        keep_pos (int): Retained cut-vertex position in active DFS order.
        kf_size (int): Number of flux states on `keep_pos`.
        use_cv_shifts (bool): Whether per-flux cut-vertex bounds are active.
        cv_shifts_arr (np.ndarray): Cut-vertex dimension shift bounds.
        active_nf (np.ndarray): Flux count per active DFS position.
        active_ranks (np.ndarray): Flux tuple length per active DFS position.
        flux_act (np.ndarray): Active flux row array `(n_active, max_nf, r)`.
        dim2_act (np.ndarray): Shifted local `2 * Delta` array.
        coeff_act (np.ndarray): Local Casimir polynomial coefficients.
        coeff_len_act (np.ndarray): Non-zero Casimir length per `(pos, f)`.
        suffix_min (np.ndarray): Suffix lower bounds on remaining `dim2`.
        has_w_act (np.ndarray): Flags marking refined topological positions.
        w_shift_act (np.ndarray): Bit shifts for packed topological weights.
        w_off_act (np.ndarray): Non-negative offsets for packed net fluxes.
        net_flux_act (np.ndarray): Summed flux traces per `(pos, f)`.
        e_pos_start (np.ndarray): CSR row offsets for backward 2-node edges.
        e_other_pos (np.ndarray): Earlier endpoint positions for 2-node edges.
        e_w_arr (np.ndarray): Multiplicity array for backward 2-node edges.
        e_t_arr (np.ndarray): Packed type/charge words for 2-node edges.
        e_cur_is_hi (np.ndarray): Endpoint ordering flags for 2-node edges.
        he_pos_start (np.ndarray): CSR row offsets for completing hyperedges.
        he_pos_ids (np.ndarray): Hyperedge indices completing at each `pos`.
        he_scale_num (np.ndarray): Numerator multipliers per hyperedge.
        he_denom (np.ndarray): Denominator divisors per hyperedge.
        he_leg_start (np.ndarray): CSR leg offsets per hyperedge.
        leg_pos (np.ndarray): Active DFS position of each hyperedge leg.
        leg_w_len (np.ndarray): Representation weight count per leg.
        leg_table_offset (np.ndarray): Flat weight-table offset per leg.
        leg_pot_offset (np.ndarray): Flat potential-table offset per leg.
        he_weights_flat (np.ndarray): Flattened per-flux leg weight tables.
        he_pots_flat (np.ndarray): Flattened per-flux median potentials.

    Returns:
        tuple[Dict, int]: `(res_dict_flat, err_code)` where `res_dict_flat`
        maps packed topological weight `int64` keys to flattened `int64[:]`
        arrays (shape `(order_2x + 1,)` or `(kf_size * coeff_size,)`).
    """
    overflow_lim = np.int64(1) << 61
    sentinel = np.int64(1) << 58
    res_map = Dict.empty(
        key_type=types.int64,
        value_type=types.int64[:],
    )
    val_len = kf_size * coeff_size if is_branch_eval else (order_2x + 1)

    if n_active == 0:
        if not is_branch_eval:
            arr0 = np.zeros(val_len, dtype=np.int64)
            arr0[0] = 1
            res_map[np.int64(0)] = arr0
        return res_map, 0

    next_f = np.zeros(n_active, dtype=np.int64)
    chosen_f = np.zeros(n_active, dtype=np.int64)
    stack_d2 = np.zeros(n_active + 1, dtype=np.int64)
    stack_w = np.zeros(n_active + 1, dtype=np.int64)
    stack_coeff = np.zeros((n_active + 1, coeff_size), dtype=np.int64)
    stack_coeff[0, 0] = 1
    stack_clen = np.zeros(n_active + 1, dtype=np.int64)
    stack_clen[0] = 1

    pos = 0
    while pos >= 0:
        if pos == n_active:
            curr_d2 = stack_d2[pos]
            curr_w = stack_w[pos]
            c_len = stack_clen[pos]
            if is_branch_eval:
                if curr_d2 <= eff_order_2x and curr_d2 >= 0:
                    kf_f = chosen_f[keep_pos]
                    if curr_w in res_map:
                        arr = res_map[curr_w]
                    else:
                        arr = np.zeros(val_len, dtype=np.int64)
                        res_map[curr_w] = arr
                    rem = coeff_size - curr_d2
                    if c_len < rem:
                        rem = c_len
                    row_off = kf_f * coeff_size + curr_d2
                    for c_i in range(rem):
                        nv = arr[row_off + c_i] + stack_coeff[pos, c_i]
                        if nv > overflow_lim or nv < -overflow_lim:
                            return res_map, 3
                        arr[row_off + c_i] = nv
            else:
                if curr_d2 <= order_2x:
                    if curr_w in res_map:
                        arr = res_map[curr_w]
                    else:
                        arr = np.zeros(val_len, dtype=np.int64)
                        res_map[curr_w] = arr
                    if curr_d2 >= 0:
                        rem = order_2x + 1 - curr_d2
                        if c_len < rem:
                            rem = c_len
                        for c_i in range(rem):
                            nv = arr[curr_d2 + c_i] + stack_coeff[pos, c_i]
                            if nv > overflow_lim or nv < -overflow_lim:
                                return res_map, 3
                            arr[curr_d2 + c_i] = nv
                    else:
                        sh = -curr_d2
                        if sh < c_len:
                            rem = c_len - sh
                            if order_2x + 1 < rem:
                                rem = order_2x + 1
                            for c_i in range(rem):
                                nv = arr[c_i] + stack_coeff[pos, sh + c_i]
                                if nv > overflow_lim or nv < -overflow_lim:
                                    return res_map, 3
                                arr[c_i] = nv
            pos -= 1
            continue

        nf = active_nf[pos]
        f_idx = next_f[pos]
        if f_idx >= nf:
            next_f[pos] = 0
            pos -= 1
            continue
        next_f[pos] = f_idx + 1

        d2_loc = dim2_act[pos, f_idx]
        if d2_loc >= sentinel:
            continue
        c_rlen = coeff_len_act[pos, f_idx]
        if c_rlen <= 0:
            continue

        chosen_f[pos] = f_idx
        if (
            use_cv_shifts
            and pos == keep_pos
            and order_2x + cv_shifts_arr[f_idx] < 0
        ):
            continue
        new_d2 = stack_d2[pos] + d2_loc

        r_cur = active_ranks[pos]
        row_cur = flux_act[pos, f_idx]
        for e_k in range(e_pos_start[pos], e_pos_start[pos + 1]):
            o_pos = e_other_pos[e_k]
            f_o = chosen_f[o_pos]
            r_o = active_ranks[o_pos]
            row_o = flux_act[o_pos, f_o]
            if e_cur_is_hi[e_k] == 1:
                d2_mix = _eval_2edge_packed_numba(
                    row_cur, row_o, r_cur, r_o, e_w_arr[e_k], e_t_arr[e_k]
                )
            else:
                d2_mix = _eval_2edge_packed_numba(
                    row_o, row_cur, r_o, r_cur, e_w_arr[e_k], e_t_arr[e_k]
                )
            if div_e > 1 and (d2_mix % div_e) != 0:
                return res_map, 1
            new_d2 += d2_mix // div_e

        for h_ptr in range(he_pos_start[pos], he_pos_start[pos + 1]):
            h_id = he_pos_ids[h_ptr]
            s_abs = _eval_hyperedge_s_abs_numba(
                h_id,
                chosen_f,
                he_leg_start,
                leg_pos,
                leg_w_len,
                leg_table_offset,
                he_weights_flat,
            )
            num_val = he_scale_num[h_id] * s_abs
            den_val = he_denom[h_id]
            if num_val % den_val != 0:
                return res_map, 2
            d2_he = num_val // den_val
            for lk in range(he_leg_start[h_id], he_leg_start[h_id + 1]):
                p_idx = leg_pot_offset[lk] + chosen_f[leg_pos[lk]]
                d2_he -= he_pots_flat[p_idx]
            new_d2 += d2_he

        dyn_bound = (
            order_2x + cv_shifts_arr[chosen_f[keep_pos]]
            if (use_cv_shifts and pos >= keep_pos)
            else eff_order_2x
        )
        if new_d2 + suffix_min[pos + 1] > dyn_bound:
            continue

        prev_len = stack_clen[pos]
        nxt = pos + 1
        if c_rlen == 1 and coeff_act[pos, f_idx, 0] == 1:
            for c_i in range(prev_len):
                stack_coeff[nxt, c_i] = stack_coeff[pos, c_i]
            stack_clen[nxt] = prev_len
        elif prev_len == 1 and stack_coeff[pos, 0] == 1:
            for c_i in range(c_rlen):
                stack_coeff[nxt, c_i] = coeff_act[pos, f_idx, c_i]
            stack_clen[nxt] = c_rlen
        else:
            out_len = prev_len + c_rlen - 1
            if out_len > coeff_size:
                out_len = coeff_size
            for c_i in range(out_len):
                stack_coeff[nxt, c_i] = 0
            for i_a in range(prev_len):
                va = stack_coeff[pos, i_a]
                if va == 0:
                    continue
                lim_b = out_len - i_a
                if c_rlen < lim_b:
                    lim_b = c_rlen
                for i_b in range(lim_b):
                    vb = coeff_act[pos, f_idx, i_b]
                    if vb != 0:
                        prod_v = stack_coeff[nxt, i_a + i_b] + va * vb
                        if prod_v > overflow_lim or prod_v < -overflow_lim:
                            return res_map, 3
                        stack_coeff[nxt, i_a + i_b] = prod_v
            stack_clen[nxt] = out_len

        next_w = stack_w[pos]
        if has_w_act[pos] == 1:
            nf_val = net_flux_act[pos, f_idx] + w_off_act[pos]
            next_w = next_w | (np.int64(nf_val) << w_shift_act[pos])

        stack_d2[nxt] = new_d2
        stack_w[nxt] = next_w
        if nxt < n_active:
            next_f[nxt] = 0
        pos = nxt

    return res_map, 0


def _evaluate_multi_hyperedge_core(
    quiver: Quiver,
    cycles: list[list[int]],
    flux_lists: list[list[tuple[int, ...]]],
    order_2x: int,
    ranks: np.ndarray,
    num_fluxes: np.ndarray,
    flux_arr: np.ndarray,
    dim2_arr: np.ndarray,
    coeff_arr: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_w: np.ndarray,
    edge_t: np.ndarray,
    multi_hyperedges: list[dict[str, Any]],
    flavor_map: dict[int, Any],
    offset: int,
    is_doubled: int | bool,
    is_branch_eval: bool = False,
    keep_node_flux: int = -1,
    max_cv_shift: int = 0,
    is_refined: bool = False,
    weight_shifts: np.ndarray | None = None,
    weight_offsets: np.ndarray | None = None,
    edge_q_hi: Sequence[int] | None = None,
    edge_q_lo: Sequence[int] | None = None,
    cv_shifts: np.ndarray | None = None,
) -> Any:
    """Evaluate the monopole sum when multi-node hyperedges are present.

    Peels degree-1 two-edge gauge leaves not participating in any multi-node
    hyperedge and evaluates the remaining core via depth-first search with
    precomputed representation weight tables.

    Args:
        quiver (Quiver): The quiver graph representation.
        cycles (list[list[int]]): List of gauge node cycles (singleton lists
            in the untwisted case).
        flux_lists (list[list[tuple[int, ...]]]): Dominant Weyl-chamber flux
            tuples per item.
        order_2x (int): Maximum exponent in `2*Delta` units.
        ranks (np.ndarray): Flux row lengths per item.
        num_fluxes (np.ndarray): Flux counts per item.
        flux_arr (np.ndarray): 3D array of flux rows.
        dim2_arr (np.ndarray): 2D array of local `2*Delta` dimensions.
        coeff_arr (np.ndarray): 3D array of Casimir series coefficients.
        edge_u (np.ndarray): 2-edge source item indices.
        edge_v (np.ndarray): 2-edge target item indices.
        edge_w (np.ndarray): 2-edge multiplicities.
        edge_t (np.ndarray): 2-edge packed type/charge flags.
        multi_hyperedges (list[dict[str, Any]]): Hyperedges spanning at least
            two items in `cycles`.
        flavor_map (dict[int, Any]): Flavor node index map.
        offset (int): Branch series array zero-degree offset.
        is_doubled (bool): Whether flux coordinates in `flux_lists` are
            doubled (`2 * m`).
        is_branch_eval (bool, optional): Whether evaluating a cut-vertex
            branch. Defaults to `False`.
        keep_node_flux (int, optional): Retained cut-vertex item index.
            Defaults to `-1`.
        max_cv_shift (int, optional): Maximum negative local dimension shift on
            the cut-vertex. Defaults to `0`.
        is_refined (bool, optional): Whether topological fugacity bit-packing
            is active. Defaults to `False`.
        weight_shifts (np.ndarray | None, optional): Bit shifts per item for
            packed net fluxes. Defaults to `None`.
        weight_offsets (np.ndarray | None, optional): Non-negative offsets per
            item for packed net fluxes. Defaults to `None`.
        edge_q_hi (Sequence[int] | None, optional): Exact higher-endpoint
            edge charges for arbitrary-charge fallback. Defaults to `None`.
        edge_q_lo (Sequence[int] | None, optional): Exact lower-endpoint
            edge charges for arbitrary-charge fallback. Defaults to `None`.
        cv_shifts (np.ndarray | None, optional): Per-cut-vertex-flux negative
            local dimension shifts for dynamic branch pruning. Defaults to
            `None`.

    Returns:
        Any: Series array, `(valid_keys, valid_arrays)` branch tuple, or
        `res_dict` mapping packed weights to series arrays.

    Raises:
        ValueError: If an odd doubled conformal dimension (`quarter-integer
            Delta`) is encountered when `is_doubled` is `True`.
    """
    num_items = len(cycles)
    eff_order_2x = order_2x + max_cv_shift
    coeff_size = eff_order_2x + 1
    node_to_item = {u: i for i, cyc in enumerate(cycles) for u in cyc}

    dim2_work = np.asarray(dim2_arr, dtype=np.int64).copy()
    coeff_work = coeff_arr.astype(object, copy=True)

    def _eval_2edge_py(
        row_a: np.ndarray,
        row_b: np.ndarray,
        r_a: int,
        r_b: int,
        w_e: int,
        t_e: int,
        e_idx: int,
    ) -> int:
        """Compute exact `2*Delta` for a 2-edge with optional big-int charges.

        Args:
            row_a (np.ndarray): Higher-index flux vector.
            row_b (np.ndarray): Lower-index flux vector.
            r_a (int): Rank of higher-index item.
            r_b (int): Rank of lower-index item.
            w_e (int): Edge multiplicity.
            t_e (int): Packed edge type/charge word.
            e_idx (int): Edge index into `edge_q_hi`/`edge_q_lo`.

        Returns:
            int: Twice the hypermultiplet mixing dimension.
        """
        if edge_q_hi is None or edge_q_lo is None:
            return _mixing_dim_2x_py(row_a, row_b, w_e, r_a, r_b, t_e)
        t_mode = int(t_e) & 0xF
        qa = int(edge_q_hi[e_idx])
        qb = int(edge_q_lo[e_idx])
        pair_sum = 0
        for ia in range(r_a):
            mu_i = qa * int(row_a[ia])
            for jb in range(r_b):
                mv_j = qb * int(row_b[jb])
                v1 = mu_i - mv_j
                if t_mode == 0:
                    pair_sum += abs(v1)
                else:
                    pair_sum += abs(v1) + abs(mu_i + mv_j)
        if t_mode in (2, 4):
            for jb in range(r_b):
                pair_sum += abs(qb * int(row_b[jb]))
        if t_mode in (3, 4):
            for ia in range(r_a):
                pair_sum += abs(qa * int(row_a[ia]))
        return int(w_e) * pair_sum

    he_items_set = {
        node_to_item[u_a]
        for he in multi_hyperedges
        for u_a in he.get("nodes", ())
        if u_a in node_to_item
    }

    active_mask = [True] * num_items
    num_edges = len(edge_u)
    f_scale = _normalize_flux_scale(is_doubled)
    div_e = f_scale

    # Peel degree-1 2-edge leaves that are not in any multi-item hyperedge
    peeled_progress = True
    while peeled_progress:
        peeled_progress = False
        for i in range(num_items):
            if (
                not active_mask[i]
                or sum(1 for m_a in active_mask if m_a) <= 1
                or i in he_items_set
                or (is_branch_eval and i == keep_node_flux)
                or (
                    is_refined
                    and weight_offsets is not None
                    and int(weight_offsets[i]) >= 0
                )
            ):
                continue
            incident_edges: list[int] = []
            parent_cand = -1
            can_peel = True
            for e_idx in range(num_edges):
                u_e = int(edge_u[e_idx])
                v_e = int(edge_v[e_idx])
                if not (active_mask[u_e] and active_mask[v_e]):
                    continue
                other = v_e if u_e == i else (u_e if v_e == i else -1)
                if other != -1 and other != i:
                    if parent_cand == -1:
                        parent_cand = other
                    elif parent_cand != other:
                        can_peel = False
                        break
                    incident_edges.append(e_idx)
            if not can_peel or parent_cand == -1:
                continue

            p = parent_cand
            nf_p = int(num_fluxes[p])
            nf_i = int(num_fluxes[i])
            r_p = int(ranks[p])
            r_i = int(ranks[i])
            p_is_hi = p > i
            for f_p in range(nf_p):
                d2_p = int(dim2_work[p, f_p])
                if d2_p >= _PRUNED_DIM2_SENTINEL:
                    continue
                row_p = flux_arr[p, f_p]
                child_d2s: list[tuple[int, int]] = []
                for f_i in range(nf_i):
                    d2_i = int(dim2_work[i, f_i])
                    if d2_i >= _PRUNED_DIM2_SENTINEL:
                        continue
                    row_i = flux_arr[i, f_i]
                    mix_e = 0
                    for e_idx in incident_edges:
                        w_e = int(edge_w[e_idx])
                        t_e = int(edge_t[e_idx])
                        if p_is_hi:
                            raw_m = _eval_2edge_py(
                                row_p, row_i, r_p, r_i, w_e, t_e, e_idx
                            )
                        else:
                            raw_m = _eval_2edge_py(
                                row_i, row_p, r_i, r_p, w_e, t_e, e_idx
                            )
                        if div_e > 1 and raw_m % div_e != 0:
                            raise ValueError(
                                "Half-integer magnetic flux produces "
                                "quarter-integer conformal dimension."
                                if div_e == 2
                                else "Fractional magnetic flux produces "
                                "non-half-integer conformal dimension."
                            )
                        mix_e += raw_m // div_e
                    child_d2s.append((f_i, d2_i + mix_e))
                if not child_d2s:
                    dim2_work[p, f_p] = _PRUNED_DIM2_SENTINEL
                    coeff_work[p, f_p, :] = 0
                    continue
                min_child_d2 = min(d_val for _, d_val in child_d2s)
                leaf_poly = np.empty(coeff_size, dtype=object)
                leaf_poly.fill(0)
                for f_i, d_val in child_d2s:
                    sh = d_val - min_child_d2
                    if sh < coeff_size:
                        rem_len = coeff_size - sh
                        leaf_poly[sh:] += coeff_work[i, f_i, :rem_len]
                p_poly = coeff_work[p, f_p]
                conv = np.convolve(p_poly, leaf_poly)[:coeff_size]
                coeff_work[p, f_p, :] = conv
                dim2_work[p, f_p] = d2_p + min_child_d2
            active_mask[i] = False
            peeled_progress = True

    active_items = [i for i in range(num_items) if active_mask[i]]
    pos_of = {item: pos for pos, item in enumerate(active_items)}
    n_active = len(active_items)

    edges_by_pos: list[list[tuple[int, int, int, int, bool, int]]] = [
        [] for _ in range(n_active)
    ]
    for e_idx in range(num_edges):
        u_e = int(edge_u[e_idx])
        v_e = int(edge_v[e_idx])
        if u_e in pos_of and v_e in pos_of and u_e != v_e:
            pu = pos_of[u_e]
            pv = pos_of[v_e]
            w_e = int(edge_w[e_idx])
            t_e = int(edge_t[e_idx])
            if pu > pv:
                edges_by_pos[pu].append(
                    (u_e, v_e, w_e, t_e, u_e > v_e, e_idx)
                )
            else:
                edges_by_pos[pv].append(
                    (v_e, u_e, w_e, t_e, v_e > u_e, e_idx)
                )

    # Precompute weight tables and exact convex potential shifts per hyperedge
    he_raw_list: list[
        tuple[
            int,
            int,
            int,
            list[tuple[int, list[tuple[int, ...]]]],
            list[list[int]],
        ]
    ] = []
    dim2_shifted = dim2_work.copy()

    for he in multi_hyperedges:
        mult = int(he.get("multiplicity", 1))
        if mult <= 0:
            continue
        nodes_he = he.get("nodes", ())
        charges_he = he.get("charges", (1,) * len(nodes_he))
        reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
        matter_he = he.get("matter", "full")
        denom = (4 if matter_he == "half" else 2) * f_scale
        d_flav = 1
        leg_tables: list[tuple[int, list[tuple[int, ...]]]] = []
        max_pos = -1
        for u_a, q_a, rep_a in zip(nodes_he, charges_he, reps_he, strict=False):
            nd_a = quiver.graph.nodes[u_a]["data"]
            if u_a in flavor_map or getattr(nd_a, "is_flavor", False):
                dim_a, _, _ = _node_rep_dim_and_index(nd_a, rep_a)
                d_flav *= max(1, int(dim_a))
            elif u_a in node_to_item:
                item_a = node_to_item[u_a]
                pos_a = pos_of[item_a]
                if pos_a > max_pos:
                    max_pos = pos_a
                w_tab: list[tuple[int, ...]] = []
                for m in flux_lists[item_a]:
                    m_2k = tuple(2 * int(x) for x in m)
                    w_a = _get_node_rep_weights_2x(m_2k, nd_a, rep_a, int(q_a))
                    w_tab.append(tuple(int(x) for x in w_a))
                leg_tables.append((pos_a, w_tab))
        if max_pos >= 0 and leg_tables:
            scale_num = mult * d_flav
            leg_dims = [len(wt[0]) if wt else 1 for _, wt in leg_tables]
            total_dim_prod = 1
            for d_l in leg_dims:
                total_dim_prod *= max(1, d_l)
            deficits: list[int] = []
            for pos_a, _ in leg_tables:
                item_a = active_items[pos_a]
                nf_a = int(num_fluxes[item_a])
                valid_d2 = [
                    int(dim2_shifted[item_a, f_a])
                    for f_a in range(nf_a)
                    if int(dim2_shifted[item_a, f_a]) < _PRUNED_DIM2_SENTINEL
                ]
                min_a = min(valid_d2) if valid_d2 else 0
                deficits.append(max(1, -min_a))
            w_tot = sum(deficits)
            leg_pots: list[list[int]] = []
            for idx_l, (pos_a, w_tab) in enumerate(leg_tables):
                item_a = active_items[pos_a]
                d_l = max(1, leg_dims[idx_l])
                other_prod = total_dim_prod // d_l
                half_d = d_l // 2
                num_w = deficits[idx_l]
                pots_l: list[int] = []
                for f_a, w_tup in enumerate(w_tab):
                    if (
                        half_d > 0
                        and int(dim2_shifted[item_a, f_a])
                        < _PRUNED_DIM2_SENTINEL
                    ):
                        w_sorted = sorted(w_tup)
                        med_dev = sum(
                            w_sorted[d_l - 1 - k_m] - w_sorted[k_m]
                            for k_m in range(half_d)
                        )
                        lb_f = (scale_num * other_prod * med_dev) // denom
                        pot_f = (num_w * lb_f) // w_tot
                    else:
                        pot_f = 0
                    pots_l.append(int(pot_f))
                    if (
                        pot_f != 0
                        and int(dim2_shifted[item_a, f_a])
                        < _PRUNED_DIM2_SENTINEL
                    ):
                        dim2_shifted[item_a, f_a] += int(pot_f)
                leg_pots.append(pots_l)
            he_raw_list.append(
                (max_pos, scale_num, denom, leg_tables, leg_pots)
            )

    suffix_min_shifted = np.zeros(n_active + 1, dtype=np.int64)
    for pos in range(n_active - 1, -1, -1):
        item = active_items[pos]
        nf = int(num_fluxes[item])
        min_d = int(np.min(dim2_shifted[item, :nf])) if nf > 0 else 0
        suffix_min_shifted[pos] = suffix_min_shifted[pos + 1] + min(0, min_d)

    keep_pos = (
        pos_of.get(keep_node_flux, -1)
        if (is_branch_eval and keep_node_flux != -1)
        else -1
    )

    # Attempt fast Numba iterative DFS path when coefficients fit in int64
    max_w_bit = 0
    if is_refined and weight_shifts is not None and weight_offsets is not None:
        for item in active_items:
            off_it = int(weight_offsets[item])
            if off_it >= 0:
                sh_it = int(weight_shifts[item])
                max_w_bit = max(
                    max_w_bit, sh_it + (2 * off_it + 1).bit_length()
                )
    can_use_numba = (
        edge_q_hi is None
        and edge_q_lo is None
        and order_2x <= 120
        and max_w_bit <= 62
    )
    max_nf_act = (
        max((int(num_fluxes[item]) for item in active_items), default=1)
        if n_active > 0
        else 1
    )
    max_r_act = (
        max((int(ranks[item]) for item in active_items), default=1)
        if n_active > 0
        else 1
    )
    coeff_act_i64 = np.zeros(
        (max(1, n_active), max(1, max_nf_act), coeff_size), dtype=np.int64
    )
    coeff_len_i64 = np.zeros(
        (max(1, n_active), max(1, max_nf_act)), dtype=np.int64
    )
    if can_use_numba:
        coeff_cap = 1 << 30
        for pos in range(n_active):
            item = active_items[pos]
            nf = int(num_fluxes[item])
            for f_i in range(nf):
                if int(dim2_shifted[item, f_i]) >= _PRUNED_DIM2_SENTINEL:
                    continue
                last_nz = -1
                for c_k in range(coeff_size):
                    v_obj = coeff_work[item, f_i, c_k]
                    if not isinstance(v_obj, (int, np.integer)):
                        can_use_numba = False
                        break
                    v_int = int(v_obj)
                    if v_int > coeff_cap or v_int < -coeff_cap:
                        can_use_numba = False
                        break
                    if v_int != 0:
                        coeff_act_i64[pos, f_i, c_k] = v_int
                        last_nz = c_k
                if not can_use_numba:
                    break
                coeff_len_i64[pos, f_i] = last_nz + 1
            if not can_use_numba:
                break

    if can_use_numba:
        active_nf_arr = np.array(
            [int(num_fluxes[item]) for item in active_items], dtype=np.int64
        )
        active_ranks_arr = np.array(
            [int(ranks[item]) for item in active_items], dtype=np.int64
        )
        flux_act_arr = np.zeros(
            (max(1, n_active), max(1, max_nf_act), max(1, max_r_act)),
            dtype=np.int64,
        )
        dim2_act_arr = np.full(
            (max(1, n_active), max(1, max_nf_act)),
            _PRUNED_DIM2_SENTINEL,
            dtype=np.int64,
        )
        for pos in range(n_active):
            item = active_items[pos]
            nf = int(num_fluxes[item])
            r_it = int(ranks[item])
            dim2_act_arr[pos, :nf] = dim2_shifted[item, :nf]
            if nf > 0 and r_it > 0:
                flux_act_arr[pos, :nf, :r_it] = flux_arr[item, :nf, :r_it]

        e_pos_start = np.zeros(n_active + 1, dtype=np.int64)
        e_other_list: list[int] = []
        e_w_list_n: list[int] = []
        e_t_list_n: list[int] = []
        e_is_hi_list: list[int] = []
        for pos in range(n_active):
            e_pos_start[pos] = len(e_other_list)
            for _u_cur, v_o, w_e, t_e, cur_is_hi, _e_idx in edges_by_pos[pos]:
                e_other_list.append(pos_of[v_o])
                e_w_list_n.append(int(w_e))
                e_t_list_n.append(int(t_e))
                e_is_hi_list.append(1 if cur_is_hi else 0)
        e_pos_start[n_active] = len(e_other_list)
        e_other_arr = np.array(e_other_list, dtype=np.int64)
        e_w_arr = np.array(e_w_list_n, dtype=np.int64)
        e_t_arr = np.array(e_t_list_n, dtype=np.int64)
        e_cur_is_hi_arr = np.array(e_is_hi_list, dtype=np.int64)

        n_he = len(he_raw_list)
        he_by_p: list[list[int]] = [[] for _ in range(n_active)]
        he_scale_arr = np.zeros(max(1, n_he), dtype=np.int64)
        he_denom_arr = np.ones(max(1, n_he), dtype=np.int64)
        he_leg_start = np.zeros(n_he + 1, dtype=np.int64)
        leg_pos_list: list[int] = []
        leg_w_len_list: list[int] = []
        leg_tab_off_list: list[int] = []
        leg_pot_off_list: list[int] = []
        weights_flat_list: list[int] = []
        pots_flat_list: list[int] = []

        for h_idx, (m_pos, sc_num, den_v, l_tabs, l_pots) in enumerate(
            he_raw_list
        ):
            he_by_p[m_pos].append(h_idx)
            he_scale_arr[h_idx] = int(sc_num)
            he_denom_arr[h_idx] = int(den_v)
            he_leg_start[h_idx] = len(leg_pos_list)
            for (p_leg, w_tab), p_tab in zip(l_tabs, l_pots, strict=False):
                w_len = len(w_tab[0]) if w_tab else 0
                leg_pos_list.append(int(p_leg))
                leg_w_len_list.append(int(w_len))
                leg_tab_off_list.append(len(weights_flat_list))
                for w_tup in w_tab:
                    weights_flat_list.extend(w_tup)
                leg_pot_off_list.append(len(pots_flat_list))
                pots_flat_list.extend(p_tab)
        he_leg_start[n_he] = len(leg_pos_list)

        he_pos_start = np.zeros(n_active + 1, dtype=np.int64)
        he_pos_ids_list: list[int] = []
        for pos in range(n_active):
            he_pos_start[pos] = len(he_pos_ids_list)
            he_pos_ids_list.extend(he_by_p[pos])
        he_pos_start[n_active] = len(he_pos_ids_list)

        he_pos_ids_arr = np.array(he_pos_ids_list, dtype=np.int64)
        leg_pos_arr = np.array(leg_pos_list, dtype=np.int64)
        leg_w_len_arr = np.array(leg_w_len_list, dtype=np.int64)
        leg_tab_off_arr = np.array(leg_tab_off_list, dtype=np.int64)
        leg_pot_off_arr = np.array(leg_pot_off_list, dtype=np.int64)
        he_weights_flat = np.array(weights_flat_list, dtype=np.int64)
        he_pots_flat = np.array(pots_flat_list, dtype=np.int64)

        kf_sz = (
            int(num_fluxes[keep_node_flux])
            if (is_branch_eval and keep_node_flux != -1)
            else 0
        )
        arr_sz = eff_order_2x + offset + 1 if is_branch_eval else 1

        use_cvs = bool(
            is_branch_eval
            and keep_pos >= 0
            and cv_shifts is not None
            and len(cv_shifts) == kf_sz
            and kf_sz > 0
        )
        cvs_i64 = (
            np.asarray(cv_shifts, dtype=np.int64)
            if use_cvs
            else np.zeros(1, dtype=np.int64)
        )
        if not is_refined:
            tot_i64, br_i64, err_code = _dfs_multi_hyperedge_unrefined_numba(
                n_active,
                order_2x,
                eff_order_2x,
                coeff_size,
                offset,
                div_e,
                is_branch_eval,
                keep_pos,
                kf_sz,
                arr_sz,
                use_cvs,
                cvs_i64,
                active_nf_arr,
                active_ranks_arr,
                flux_act_arr,
                dim2_act_arr,
                coeff_act_i64,
                coeff_len_i64,
                suffix_min_shifted,
                e_pos_start,
                e_other_arr,
                e_w_arr,
                e_t_arr,
                e_cur_is_hi_arr,
                he_pos_start,
                he_pos_ids_arr,
                he_scale_arr,
                he_denom_arr,
                he_leg_start,
                leg_pos_arr,
                leg_w_len_arr,
                leg_tab_off_arr,
                leg_pot_off_arr,
                he_weights_flat,
                he_pots_flat,
            )
            if err_code == 1:
                raise ValueError(
                    "Half-integer magnetic flux produces "
                    "quarter-integer conformal dimension."
                )
            if err_code == 2:
                raise ValueError(
                    "Half-integer magnetic flux produces "
                    "quarter-integer hyperedge conformal dimension."
                )
            if err_code == 0:
                if is_branch_eval:
                    valid_keys = [
                        k for k in range(kf_sz) if np.any(br_i64[k])
                    ]
                    if not valid_keys:
                        return (
                            np.zeros(0, dtype=np.int64),
                            np.zeros((0, arr_sz), dtype=np.int64),
                        )
                    vk_arr = np.array(valid_keys, dtype=np.int64)
                    return vk_arr, br_i64[vk_arr]
                return tot_i64
        else:
            has_w_arr = np.zeros(max(1, n_active), dtype=np.int64)
            w_sh_arr = np.zeros(max(1, n_active), dtype=np.int64)
            w_off_arr = np.zeros(max(1, n_active), dtype=np.int64)
            net_flux_arr = np.zeros(
                (max(1, n_active), max(1, max_nf_act)), dtype=np.int64
            )
            for pos in range(n_active):
                item = active_items[pos]
                if (
                    weight_offsets is not None
                    and weight_shifts is not None
                    and int(weight_offsets[item]) >= 0
                ):
                    has_w_arr[pos] = 1
                    w_sh_arr[pos] = int(weight_shifts[item])
                    w_off_arr[pos] = int(weight_offsets[item])
                    for f_i, m_t in enumerate(flux_lists[item]):
                        net_flux_arr[pos, f_i] = int(sum(m_t))

            res_nb_map, err_code = _dfs_multi_hyperedge_refined_numba(
                n_active,
                order_2x,
                eff_order_2x,
                coeff_size,
                div_e,
                is_branch_eval,
                keep_pos,
                kf_sz,
                use_cvs,
                cvs_i64,
                active_nf_arr,
                active_ranks_arr,
                flux_act_arr,
                dim2_act_arr,
                coeff_act_i64,
                coeff_len_i64,
                suffix_min_shifted,
                has_w_arr,
                w_sh_arr,
                w_off_arr,
                net_flux_arr,
                e_pos_start,
                e_other_arr,
                e_w_arr,
                e_t_arr,
                e_cur_is_hi_arr,
                he_pos_start,
                he_pos_ids_arr,
                he_scale_arr,
                he_denom_arr,
                he_leg_start,
                leg_pos_arr,
                leg_w_len_arr,
                leg_tab_off_arr,
                leg_pot_off_arr,
                he_weights_flat,
                he_pots_flat,
            )
            if err_code == 1:
                raise ValueError(
                    "Half-integer magnetic flux produces "
                    "quarter-integer conformal dimension."
                )
            if err_code == 2:
                raise ValueError(
                    "Half-integer magnetic flux produces "
                    "quarter-integer hyperedge conformal dimension."
                )
            if err_code == 0:
                out_py_dict: dict[int, np.ndarray] = {}
                for w_k, flat_arr in res_nb_map.items():
                    arr_cp = np.asarray(flat_arr, dtype=np.int64).copy()
                    if is_branch_eval:
                        out_py_dict[int(w_k)] = arr_cp.reshape(
                            (kf_sz, coeff_size)
                        )
                    else:
                        out_py_dict[int(w_k)] = arr_cp
                return out_py_dict

    # Pure-Python big-integer fallback (with exact potential-shifted pruning)
    he_specs_by_pos: list[
        list[
            tuple[
                int,
                int,
                list[tuple[int, list[tuple[int, ...]]]],
                list[list[int]],
                dict[tuple[tuple[int, ...], ...], int],
            ]
        ]
    ] = [[] for _ in range(n_active)]
    for m_pos, sc_num, den_v, l_tabs, l_pots in he_raw_list:
        he_specs_by_pos[m_pos].append((sc_num, den_v, l_tabs, l_pots, {}))

    dim2_work = dim2_shifted
    suffix_min = [int(x) for x in suffix_min_shifted]
    chosen_f = [0] * n_active

    if is_refined:
        res_dict: dict[int, np.ndarray] = {}
        kf_size = (
            int(num_fluxes[keep_node_flux])
            if (is_branch_eval and keep_node_flux != -1)
            else 0
        )
        item_net_flux: list[list[int]] = []
        for pos in range(n_active):
            item = active_items[pos]
            item_net_flux.append([int(sum(m)) for m in flux_lists[item]])
    else:
        if is_branch_eval:
            kf_size = int(num_fluxes[keep_node_flux])
            arr_size = eff_order_2x + offset + 1
            branch_out = np.empty((kf_size, arr_size), dtype=object)
            branch_out.fill(0)
        else:
            total_out = np.empty(order_2x + 1, dtype=object)
            total_out.fill(0)

    def _dfs_step(
        pos: int,
        curr_d2: int,
        curr_coeff: np.ndarray,
        curr_w_key: int,
    ) -> None:
        """Recursively assign fluxes to `active_items[pos]` and accumulate.

        Args:
            pos (int): Current position in `active_items`.
            curr_d2 (int): Accumulated `2*Delta` conformal dimension.
            curr_coeff (np.ndarray): Accumulated Casimir polynomial array.
            curr_w_key (int): Packed topological fugacity bitmask.

        Raises:
            ValueError: If an odd doubled conformal dimension (`quarter-integer
                Delta`) is encountered when `is_doubled` is `True`.
        """
        if pos == n_active:
            if is_refined:
                if is_branch_eval:
                    kf_f = chosen_f[keep_pos]
                    if curr_d2 <= eff_order_2x:
                        arr = res_dict.get(curr_w_key)
                        if arr is None:
                            arr = np.empty((kf_size, coeff_size), dtype=object)
                            arr.fill(0)
                            res_dict[curr_w_key] = arr
                        if curr_d2 >= 0:
                            rem = coeff_size - curr_d2
                            arr[kf_f, curr_d2:] += curr_coeff[:rem]
                else:
                    if curr_d2 <= order_2x:
                        arr = res_dict.get(curr_w_key)
                        if arr is None:
                            arr = np.empty(order_2x + 1, dtype=object)
                            arr.fill(0)
                            res_dict[curr_w_key] = arr
                        if curr_d2 >= 0:
                            rem = order_2x + 1 - curr_d2
                            arr[curr_d2:] += curr_coeff[:rem]
                        else:
                            sh = -curr_d2
                            if sh < len(curr_coeff):
                                rem = min(order_2x + 1, len(curr_coeff) - sh)
                                arr[:rem] += curr_coeff[sh : sh + rem]
            else:
                if is_branch_eval:
                    kf_f = chosen_f[keep_pos]
                    base_idx = curr_d2 + offset
                    if base_idx < arr_size:
                        lo_c = max(0, -base_idx)
                        hi_c = min(coeff_size, arr_size - base_idx)
                        if hi_c > lo_c:
                            branch_out[
                                kf_f, base_idx + lo_c : base_idx + hi_c
                            ] += curr_coeff[lo_c:hi_c]
                else:
                    if curr_d2 <= order_2x:
                        if curr_d2 >= 0:
                            rem = order_2x + 1 - curr_d2
                            total_out[curr_d2:] += curr_coeff[:rem]
                        else:
                            sh = -curr_d2
                            if sh < len(curr_coeff):
                                rem = min(order_2x + 1, len(curr_coeff) - sh)
                                total_out[:rem] += curr_coeff[sh : sh + rem]
            return

        item = active_items[pos]
        nf = int(num_fluxes[item])
        r_item = int(ranks[item])
        e_list = edges_by_pos[pos]
        he_list = he_specs_by_pos[pos]
        has_w = (
            is_refined
            and weight_offsets is not None
            and int(weight_offsets[item]) >= 0
        )
        if has_w and weight_shifts is not None and weight_offsets is not None:
            w_sh = int(weight_shifts[item])
            w_off = int(weight_offsets[item])

        for f_idx in range(nf):
            d2_loc = int(dim2_work[item, f_idx])
            if d2_loc >= _PRUNED_DIM2_SENTINEL:
                continue
            chosen_f[pos] = f_idx
            new_d2 = curr_d2 + d2_loc
            row_hi = flux_arr[item, f_idx]
            for _u_hi, v_lo, w_e, t_e, is_u_hi, e_idx in e_list:
                f_lo = chosen_f[pos_of[v_lo]]
                row_lo = flux_arr[v_lo, f_lo]
                r_lo = int(ranks[v_lo])
                if is_u_hi:
                    d2_mix = _eval_2edge_py(
                        row_hi, row_lo, r_item, r_lo, w_e, t_e, e_idx
                    )
                else:
                    d2_mix = _eval_2edge_py(
                        row_lo, row_hi, r_lo, r_item, w_e, t_e, e_idx
                    )
                if div_e > 1 and d2_mix % div_e != 0:
                    raise ValueError(
                        "Half-integer magnetic flux produces "
                        "quarter-integer conformal dimension."
                        if div_e == 2
                        else "Fractional magnetic flux produces "
                        "non-half-integer conformal dimension."
                    )
                new_d2 += d2_mix // div_e

            for scale_num, denom, leg_tables, leg_pots, cache_dict in he_list:
                w_key_he = tuple(
                    w_tab[chosen_f[p_leg]] for p_leg, w_tab in leg_tables
                )
                d2_he = cache_dict.get(w_key_he)
                if d2_he is None:
                    if len(w_key_he) == 2:
                        w0, w1 = w_key_he
                        s_abs = sum(abs(x + y) for x in w0 for y in w1)
                    elif len(w_key_he) == 3:
                        w0, w1, w2 = w_key_he
                        s_abs = sum(
                            abs(x + y + z) for x in w0 for y in w1 for z in w2
                        )
                    else:
                        s_abs = sum(
                            abs(sum(comb))
                            for comb in itertools.product(*w_key_he)
                        )
                    if (scale_num * s_abs) % denom != 0:
                        raise ValueError(
                            "Half-integer magnetic flux produces "
                            "quarter-integer hyperedge conformal dimension."
                        )
                    d2_he = (scale_num * s_abs) // denom
                    cache_dict[w_key_he] = d2_he
                pot_sub = sum(
                    p_tab[chosen_f[p_leg]]
                    for (p_leg, _), p_tab in zip(
                        leg_tables, leg_pots, strict=False
                    )
                )
                new_d2 += d2_he - pot_sub

            if new_d2 + suffix_min[pos + 1] > eff_order_2x:
                continue

            c_row = coeff_work[item, f_idx]
            if not np.any(c_row):
                continue
            if c_row[0] == 1 and not np.any(c_row[1:]):
                next_coeff = curr_coeff
            elif curr_coeff[0] == 1 and not np.any(curr_coeff[1:]):
                next_coeff = c_row
            else:
                next_coeff = np.convolve(curr_coeff, c_row)[:coeff_size]

            next_w_key = curr_w_key
            if has_w:
                nf_val = item_net_flux[pos][f_idx] + w_off
                next_w_key = curr_w_key | (int(nf_val) << w_sh)

            _dfs_step(pos + 1, new_d2, next_coeff, next_w_key)

    init_coeff = np.empty(coeff_size, dtype=object)
    init_coeff.fill(0)
    init_coeff[0] = 1
    _dfs_step(0, 0, init_coeff, 0)

    if is_refined:
        return res_dict
    if is_branch_eval:
        valid_keys = [k for k in range(kf_size) if np.any(branch_out[k])]
        if not valid_keys:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros((0, arr_size), dtype=object),
            )
        vk_arr = np.array(valid_keys, dtype=np.int64)
        return vk_arr, branch_out[vk_arr]
    return total_out


def _resolve_ortho_parity_coupling_full(
    quiver: Quiver,
    gauge_nodes: Sequence[int],
    shift_mask: set[int] | None = None,
    cc_nodes: set[int] | None = None,
) -> tuple[dict[int, list[int]], list[int], dict[int, int]]:
    r"""Compute odd-coupled parity neighbors and constant coset parity offsets.

    Evaluates exact zero-mode parities of the improper reflection
    `r_u = diag(-1, +1, ..., +1) in O(N_u) \\ SO(N_u)` across both 2-node edges
    and multi-leg full/half hyperedges, accounting for shifted half-integer
    cosets `m_v in (Z + 1/2)^{r_v}`.

    Args:
        quiver (Quiver): The quiver graph representation.
        gauge_nodes (Sequence[int]): Active gauge node indices.
        shift_mask (set[int] | None, optional): Half-integer shifted gauge
            node indices. Defaults to `None`.
        cc_nodes (set[int] | None, optional): Gauge node indices twisted by
            discrete charge conjugation (`chi = -1`). Defaults to `None`.

    Returns:
        tuple[dict[int, list[int]], list[int], dict[int, int]]: Triple
        `(odd_ortho_nbrs, parity_nbr_nodes, const_ortho_eta)`.
    """
    gauge_set = set(gauge_nodes)
    cc_set = cc_nodes or set()
    sh_set = shift_mask or set()
    odd_ortho_nbrs: dict[int, list[int]] = {}
    const_ortho_eta: dict[int, int] = {}
    parity_nbr_set: set[int] = set()

    active_hes = [
        he
        for he in _get_quiver_hyperedges(quiver)
        if int(he.get("multiplicity", 1)) > 0
        and all(
            u_b in quiver.graph
            and getattr(quiver.graph.nodes[u_b]["data"], "N", 0) > 0
            for u_b in he.get("nodes", ())
        )
    ]

    flux_len_by_v: dict[int, int] = {}
    for v_g in gauge_nodes:
        nd_vg = quiver.graph.nodes[v_g]["data"]
        alg_vg = getattr(nd_vg, "algebra", "U")
        flux_len_by_v[v_g] = (
            getattr(nd_vg, "N", nd_vg.rank + 1)
            if alg_vg == "SU"
            else nd_vg.rank
        )

    def _eval_he_neg_eig_zero_modes(
        he: dict[str, Any],
        idx_u: int,
        k_neg_0: int,
        probe_v: int | None,
    ) -> int:
        """Evaluate zero-mode count on the `(-1)`-eigenspace of `r_u`.

        Args:
            he (dict[str, Any]): Active normalized hyperedge dictionary.
            idx_u (int): Position of orthogonal node `u` inside `he["nodes"]`.
            k_neg_0 (int): Zero-weight `(-1)`-eigenspace multiplicity on `u`.
            probe_v (int | None): Optional neighbor gauge node index probed
                at unit flux increment, or `None` for the base flux point.

        Returns:
            int: Non-negative integer zero-mode count on `he`.
        """
        mult_he = int(he.get("multiplicity", 1))
        nodes_he = he.get("nodes", ())
        charges_he = he.get("charges", (1,) * len(nodes_he))
        reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
        denom = (
            4
            if str(he.get("matter", "full")).strip().lower() == "half"
            else 2
        )
        d_flav = 1
        w_lists: list[tuple[int, ...]] = []
        for idx_b, (u_b, q_b, rep_b) in enumerate(
            zip(nodes_he, charges_he, reps_he, strict=False)
        ):
            if idx_b == idx_u:
                continue
            nd_b = quiver.graph.nodes[u_b]["data"]
            if getattr(nd_b, "is_flavor", False) or u_b not in gauge_set:
                dim_b, _, _ = _node_rep_dim_and_index(nd_b, rep_b, int(q_b))
                d_flav *= max(1, int(dim_b))
                continue
            flen = flux_len_by_v.get(u_b, nd_b.rank)
            base_val = 1 if u_b in sh_set else 0
            if probe_v is not None and u_b == probe_v and flen >= 1:
                alg_b = getattr(nd_b, "algebra", "U")
                if alg_b == "SU" and flen >= 2:
                    m_2x = (base_val,) * flen
                else:
                    m_2x = (base_val + 2,) + (base_val,) * (flen - 1)
            else:
                m_2x = (base_val,) * flen
            w_b = _get_node_rep_weights_2x(m_2x, nd_b, rep_b, int(q_b))
            w_lists.append(tuple(int(x) for x in w_b))

        if not w_lists:
            return 0
        if len(w_lists) == 1:
            s_abs = sum(abs(x) for x in w_lists[0])
        elif len(w_lists) == 2:
            w0, w1 = w_lists
            s_abs = sum(abs(x + y) for x in w0 for y in w1)
        elif len(w_lists) == 3:
            w0, w1, w2 = w_lists
            s_abs = sum(abs(x + y + z) for x in w0 for y in w1 for z in w2)
        else:
            s_abs = sum(abs(sum(comb)) for comb in itertools.product(*w_lists))
        return (mult_he * d_flav * k_neg_0 * s_abs) // denom

    for u in gauge_nodes:
        node_u = quiver.graph.nodes[u]["data"]
        gf_u = getattr(node_u, "global_form", None)
        alg_u = getattr(node_u, "algebra", "U")
        is_cc_so = u in cc_set and alg_u in ("SO", "O")
        if not is_cc_so and (
            alg_u != "SO" or gf_u not in _DISCONNECTED_ORTHO_FORMS
        ):
            continue
        n_u_val = getattr(node_u, "N", 2 * node_u.rank)
        if (n_u_val == 1 and gf_u in ("O-", "Pin-")) or (
            u in sh_set and gf_u in ("Pin+", "Pin-")
        ):
            odd_ortho_nbrs[u] = []
            const_ortho_eta[u] = 0
            continue

        odd_mult_by_v: dict[int, int] = {}
        for v in quiver.graph.neighbors(u):
            if v == u or v not in gauge_set:
                continue
            node_v = quiver.graph.nodes[v]["data"]
            if (
                getattr(node_v, "algebra", "U") not in ("SO", "USp", "U", "SU")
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
                odd_mult_by_v[v] = odd_mult_by_v.get(v, 0) + 1

        eta_0_u = 0
        for he in active_hes:
            nodes_he = he.get("nodes", ())
            if u not in nodes_he:
                continue
            charges_he = he.get("charges", (1,) * len(nodes_he))
            reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
            cand_vs = {
                u_b
                for u_b in nodes_he
                if u_b != u
                and u_b in gauge_set
                and getattr(quiver.graph.nodes[u_b]["data"], "algebra", "U")
                in ("SO", "USp", "U", "SU")
                and getattr(quiver.graph.nodes[u_b]["data"], "rank", 0) > 0
            }
            for idx_u, u_leg in enumerate(nodes_he):
                if u_leg != u:
                    continue
                rep_u = reps_he[idx_u]
                r_u_clean = (
                    "fundamental"
                    if rep_u is None
                    else str(rep_u).strip().lower().replace("-", "_")
                )
                q_u_abs = abs(int(charges_he[idx_u]))
                if r_u_clean in (
                    "fundamental",
                    "fund",
                    "f",
                    "vector",
                    "antifundamental",
                    "antifund",
                    "af",
                    "determinant",
                    "det",
                ):
                    k_neg_0 = 1 if (q_u_abs % 2 == 1) else 0
                elif r_u_clean in ("adjoint", "adj", "antisymmetric", "asym"):
                    k_neg_0 = 1 if (n_u_val % 2 == 0) else 0
                else:
                    k_neg_0 = 0
                if k_neg_0 == 0:
                    continue
                base_n = _eval_he_neg_eig_zero_modes(he, idx_u, k_neg_0, None)
                eta_0_u = (eta_0_u + base_n) % 2
                for v_c in cand_vs:
                    probe_n = _eval_he_neg_eig_zero_modes(
                        he, idx_u, k_neg_0, v_c
                    )
                    if (probe_n - base_n) % 2 != 0:
                        odd_mult_by_v[v_c] = odd_mult_by_v.get(v_c, 0) + 1

        nbrs_u = sorted(
            v_c for v_c, m_cnt in odd_mult_by_v.items() if m_cnt % 2 == 1
        )
        for v_c in nbrs_u:
            parity_nbr_set.add(v_c)
        odd_ortho_nbrs[u] = nbrs_u
        const_ortho_eta[u] = eta_0_u

    return odd_ortho_nbrs, sorted(parity_nbr_set), const_ortho_eta


def _resolve_ortho_parity_coupling(
    quiver: Quiver,
    gauge_nodes: Sequence[int],
    shift_mask: set[int] | None = None,
    cc_nodes: set[int] | None = None,
) -> tuple[dict[int, list[int]], list[int]]:
    """Identify odd-charge gauge neighbors of `O`/`Pin` and CC-gauged nodes.

    Scans both pairwise 2-node edges and multi-leg hyperedges for odd magnetic
    flux parity couplings to disconnected orthogonal or CC-twisted orthogonal
    gauge nodes.

    Args:
        quiver (Quiver): The quiver graph representation.
        gauge_nodes (Sequence[int]): Active gauge node indices.
        shift_mask (set[int] | None, optional): Half-integer shifted gauge
            node indices. Defaults to `None`.
        cc_nodes (set[int] | None, optional): Gauge node indices twisted by
            discrete charge conjugation (`chi = -1`). Defaults to `None`.

    Returns:
        tuple[dict[int, list[int]], list[int]]: Pair
        `(odd_ortho_nbrs, parity_nbr_nodes)` mapping each disconnected
        orthogonal gauge node `u` to its odd-coupled gauge neighbors and
        listing all distinct neighbor nodes whose magnetic flux parity
        enters the charge-conjugation action.
    """
    odd_ortho_nbrs, parity_nbrs, _ = _resolve_ortho_parity_coupling_full(
        quiver, gauge_nodes, shift_mask=shift_mask, cc_nodes=cc_nodes
    )
    return odd_ortho_nbrs, parity_nbrs


def _evaluate_hs_coulomb(
    quiver: Quiver,
    max_flux: int | dict[int, int] | None = None,
    order: int | float = 10,
    decoupling_node: int | bool | Sequence[int] | set[int] | None = None,
    as_list: bool = True,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    refined: bool | Sequence[int] | set[int] = False,
    half_integer: (
        bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool]
    ) = False,
    double_charge: bool = False,
    is_branch_eval: bool = False,
    cut_vertex: int | None = None,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    *,
    flux_scale: int = 1,
    coset_map: Mapping[int, int] | None = None,
    baryonic_flux: Any = None,
    warn: bool = True,
    ungauge_mode: str = "standard",
    method: str = "auto",
    _nbr_parity_sector: dict[int, int] | None = None,
    _charge_conj_nodes: set[int] | None = None,
    _flavor_refs: dict[int, int] | None = None,
    _cv_shifts: np.ndarray | None = None,
    _branch_offset: int | None = None,
    _skip_z_decoupling: bool = False,
    _baryonic_pack_set: set[int] | None = None,
) -> list | sp.Expr | tuple:
    """Compute the Numba-optimized Coulomb branch Hilbert series.

    Args:
        quiver (Quiver): The quiver graph representation.
        max_flux (int | dict[int, int] | None): Uniform integer flux bound,
            per-node `{node_idx: bound}` mapping, or `None` for automatic
            lacing-scaled per-node bounds. Defaults to `None`.
        order (int | float): Truncation order of the series expansion. Defaults
            to 10.
        decoupling_node (int | bool | Sequence[int] | set[int] | None): Gauge
            node index, collection of node indices, or flag for decoupling
            overall `U(1)` factors. Defaults to `None`.
        as_list (bool): If True, returns unrefined series coefficients as a
            list. Defaults to True.
        max_mem_gb (float): Memory limit in gigabytes for dynamic programming
            state tables and DFS workspaces (`0.0` disables the hard cap while
            retaining a `3.5 GB` soft DP-to-DFS fallback ceiling). Defaults to
            `0.0`.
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
        flux_scale (int): Positive integer magnetic flux denominator `k >= 1`
            for fractional `Z_k` cosets (`M_a = k * m_a + r_u`). Defaults to
            `1`.
        coset_map (Mapping[int, int] | None): Per-node `Z_k` coset residue map
            `{u: r_u}` (`0 <= r_u < flux_scale`). Defaults to `None`.
        baryonic_flux (Any): Fixed background baryonic flux mapping `{u: m_B}`
            or `"SU"` baryonic-sum node selector (`True` or sequence of `"SU"`
            node IDs). Defaults to `None`.
        warn (bool): If `True`, emit a diagnostic `MqtoolsWarning` when the
            quiver is `'Ugly'` or `'Bad'`. Defaults to `True`.
        ungauge_mode (str): Overall `U(1)` gauge-fixing convention, either
            `'standard'` (`m_{u, N_u-1} = 0`) or `'fixed-charge'` (`0 in m_u`).
            Defaults to `'standard'`.
        method (str): Evaluation strategy (`'auto'`, `'monopole'`, or
            `'hall_littlewood'`). Defaults to `'auto'`.
        _nbr_parity_sector (dict[int, int] | None, optional): Internal parity
            sector assignment for neighbors of disconnected orthogonal nodes.
            Defaults to `None`.
        _charge_conj_nodes (set[int] | None, optional): Internal active
            charge-conjugation node set. Defaults to `None`.
        _flavor_refs (dict[int, int] | None, optional): Internal `Z_2`
            flavor-reflection parity code map. Defaults to `None`.
        _cv_shifts (np.ndarray | None, optional): Precomputed cut-vertex local
            dimension shifts. Defaults to `None`.
        _branch_offset (int | None, optional): Shared zero-degree index offset
            for cut-vertex branch arrays. Defaults to `None`.
        _skip_z_decoupling (bool, optional): Internal flag to emit raw `z_u`
            monomials without eliminating `z_{dec}` inside this call so caller
            orbit averaging can apply a single global fugacity substitution.
            Defaults to `False`.
        _baryonic_pack_set (set[int] | None, optional): Internal pre-resolved
            active `"SU"` baryonic fugacity node set. Defaults to `None`.

    Returns:
        list | sp.Expr | tuple: Evaluated Hilbert series coefficients, symbolic
        series, or branch evaluation tuple.

    Raises:
        ValueError: If `is_branch_eval` is True and `cut_vertex` is a
            flavor node, if `ungauge_mode`, `method`, or `flux_scale` is
            invalid, or if scaled magnetic fluxes exceed `int32` bounds.
    """
    method = _validate_coulomb_method(method)
    if isinstance(flux_scale, bool) or not isinstance(
        flux_scale, (int, np.integer)
    ):
        raise TypeError(
            "flux_scale must be an integer >= 1, "
            f"got {type(flux_scale).__name__}."
        )
    if int(flux_scale) < 1:
        raise ValueError(f"flux_scale must be >= 1, got {flux_scale}.")
    baryonic_fixed, baryonic_sum_nodes = _normalize_baryonic_flux(
        quiver, baryonic_flux
    )
    if _baryonic_pack_set is not None:
        b_pack = set(_baryonic_pack_set)
    else:
        b_pack = _resolve_active_baryonic_pack_set(
            baryonic_sum_nodes, unrefine_nodes, fugacities
        )
    if is_branch_eval and cut_vertex is not None:
        b_pack.discard(cut_vertex)

    ungauge_mode = (
        str(ungauge_mode or "standard").strip().lower().replace("_", "-")
    )
    if ungauge_mode not in ("standard", "fixed-charge"):
        raise ValueError(
            f"Unsupported ungauge_mode={ungauge_mode!r}. "
            "Expected 'standard' or 'fixed-charge'."
        )
    is_fixed_charge = ungauge_mode == "fixed-charge"
    cc_set = set(_charge_conj_nodes) if _charge_conj_nodes else set()
    fref_int_par, fref_shift_par = _compute_flavor_ref_parities(
        quiver, _flavor_refs
    )

    hl_plan_early = _HLModeAPlan(None, {}, set(), set(), set(), {}, set())
    if not is_branch_eval and method != "monopole":
        e_shift: set[int] | None = None
        e_coset: dict[int, int] | None = None
        e_disabled = False
        if coset_map is not None or int(flux_scale) > 1:
            e_sc = int(flux_scale)
            e_coset = {
                int(u_c): int(r_c) % e_sc
                for u_c, r_c in (coset_map or {}).items()
            }
            e_shift = {
                u_g
                for u_g in quiver.graph.nodes()
                if not quiver.graph.nodes[u_g]["data"].is_flavor
                and e_sc % 2 == 0
                and e_coset.get(u_g, 0) == e_sc // 2
            }
        elif half_integer not in (False, None):
            try:
                e_shift = _resolve_half_integer_coset(
                    quiver, half_integer, cc_nodes=cc_set
                )
            except ValueError:
                e_disabled = True
        e_constr = {
            u_f
            for u_f in quiver.graph.nodes()
            if fref_int_par.get(u_f, 0) or fref_shift_par.get(u_f, 0)
        } | set(_nbr_parity_sector or {})
        e_dec: list[int] | None = None
        if isinstance(decoupling_node, (list, tuple, set, frozenset)):
            e_dec = [int(u_d) for u_d in decoupling_node]
        elif isinstance(decoupling_node, (int, np.integer)) and not isinstance(
            decoupling_node, bool
        ):
            e_dec = [int(decoupling_node)]
        hl_plan_early = _resolve_hl_mode_a_plan(
            quiver,
            method,
            refined,
            unrefine_nodes,
            fugacities,
            max_flux=max_flux,
            shift_mask=e_shift,
            coset_map=e_coset,
            cc_nodes=cc_set,
            constrained_nodes=e_constr,
            dec_nodes_list=e_dec,
            baryonic_nodes=(set(baryonic_fixed) | set(baryonic_sum_nodes)),
            force_disabled=e_disabled,
        )

    quality = (
        _warn_quiver_quality(
            quiver,
            warn=warn,
            stacklevel=7,
            ignore_nodes=hl_plan_early.collapsed_interior_nodes,
        )
        if not is_branch_eval
        else "Good"
    )
    eff_quality = quality
    if (
        eff_quality == "Good"
        and max_flux is None
        and (baryonic_fixed or baryonic_sum_nodes)
    ):
        for u_b in sorted(baryonic_sum_nodes | set(baryonic_fixed)):
            nd_b = quiver.graph.nodes[u_b]["data"]
            n_b = int(getattr(nd_b, "N", nd_b.rank + 1))
            if n_b >= 1:
                probe_m = (1,) + (0,) * (n_b - 1)
                if local_monopole_dim_2x(quiver, u_b, probe_m) <= 1:
                    eff_quality = "Ugly"
                    break

    max_flux_map = _resolve_per_node_max_flux(
        quiver, order, max_flux, eff_quality, ungauge_mode=ungauge_mode
    )
    if (
        hl_plan_early.cv is not None
        and any(
            sp_b.is_bad or sp_b.family != "SU"
            for sp_b in hl_plan_early.specs_by_branch.values()
        )
        and (
            max_flux is None
            or (
                isinstance(max_flux, dict)
                and hl_plan_early.cv not in max_flux
            )
        )
    ):
        ugly_cv_mf = _resolve_per_node_max_flux(
            quiver, order, None, "Ugly", ungauge_mode=ungauge_mode
        ).get(hl_plan_early.cv, 0)
        max_flux_map[hl_plan_early.cv] = max(
            max_flux_map.get(hl_plan_early.cv, 0), ugly_cv_mf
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

    dec_nodes_list: list[int] = []
    if decoupling_node is False:
        dec_nodes_list = []
    elif isinstance(decoupling_node, (list, tuple, set, frozenset)):
        dec_nodes_list = [
            int(u) for u in decoupling_node if int(u) in gauge_nodes
        ]
    elif isinstance(decoupling_node, (int, np.integer)) and not isinstance(
        decoupling_node, bool
    ):
        dn_int = int(decoupling_node)
        if (
            not is_branch_eval
            and not is_fixed_charge
            and not cc_set
            and refined is False
            and not flavor_map
            and not _get_quiver_hyperedges(quiver)
            and dn_int in gauge_nodes
            and _has_decoupled_u1(quiver)
        ):
            _, _s_lac, _comps = _compute_gauge_lacing_ratios(quiver)
            if len(_comps) == 1:
                for _comp, _cons in _comps:
                    if (
                        dn_int in _comp
                        and _cons
                        and all(
                            getattr(
                                quiver.graph.nodes[v]["data"], "algebra", "U"
                            )
                            == "U"
                            and _s_lac.get(v, 0) == 1
                            for v in _comp
                        )
                    ):
                        _auto_dn = _select_auto_decoupling_node(quiver)
                        if (
                            isinstance(_auto_dn, int)
                            and not isinstance(_auto_dn, bool)
                            and _auto_dn in _comp
                        ):
                            dn_int = _auto_dn
                        break
        dec_nodes_list = [dn_int] if dn_int in gauge_nodes else []
    elif decoupling_node is None:
        dec_nodes_list = [
            u
            for u in _select_decoupling_nodes_per_component(quiver)
            if u in gauge_nodes
        ]
    elif decoupling_node is True:
        auto_dn_list = [
            u
            for u in _select_decoupling_nodes_per_component(quiver)
            if u in gauge_nodes
        ]
        if auto_dn_list:
            dec_nodes_list = auto_dn_list
        else:
            _fb_dn = _select_auto_decoupling_node(quiver)
            if (
                isinstance(_fb_dn, int)
                and not isinstance(_fb_dn, bool)
                and _fb_dn in gauge_nodes
            ):
                dec_nodes_list = [_fb_dn]

    dec_nodes_set = set(dec_nodes_list)
    has_dec_u1 = len(dec_nodes_list) > 0

    gauge_edge_pairs = [
        (u, v)
        for u, v in quiver.graph.edges()
        if u in gauge_nodes and v in gauge_nodes and u != v
    ]
    for he in _get_quiver_hyperedges(quiver):
        he_g = [u_a for u_a in he.get("nodes", ()) if u_a in gauge_nodes]
        for idx_a in range(len(he_g)):
            for idx_b in range(idx_a + 1, len(he_g)):
                if he_g[idx_a] != he_g[idx_b]:
                    gauge_edge_pairs.append((he_g[idx_a], he_g[idx_b]))
    ranks_map = {u: quiver.graph.nodes[u]["data"].rank for u in gauge_nodes}

    gauge_conn_check = nx.Graph()
    gauge_conn_check.add_nodes_from(gauge_nodes)
    gauge_conn_check.add_edges_from(gauge_edge_pairs)
    is_gauge_connected = (
        nx.is_connected(gauge_conn_check) if len(gauge_nodes) > 1 else True
    )
    best_cv_early = (
        _get_best_cut_vertex_graph(quiver)
        if (len(gauge_nodes) > 1 and not is_branch_eval and is_gauge_connected)
        else None
    )
    root_target = (
        cut_vertex
        if (is_branch_eval and cut_vertex is not None)
        else (
            best_cv_early
            if best_cv_early is not None
            else (dec_nodes_list[0] if len(dec_nodes_list) == 1 else None)
        )
    )
    gauge_nodes, _ = _order_nodes_for_dp(
        gauge_nodes,
        gauge_edge_pairs,
        ranks_map,
        root_node=root_target,
    )

    num_nodes = len(gauge_nodes)

    fix_node_indices: set[int] = {
        gauge_nodes.index(dn) for dn in dec_nodes_list if dn in gauge_nodes
    }

    if coset_map is not None or int(flux_scale) > 1:
        eff_scale = int(flux_scale)
        eff_coset = {
            int(u_c): int(r_c) % eff_scale
            for u_c, r_c in (coset_map or {}).items()
        }
        shift_mask = {
            u_g
            for u_g in gauge_nodes
            if eff_scale % 2 == 0 and eff_coset.get(u_g, 0) == eff_scale // 2
        }
        is_doubled = eff_scale > 1
    else:
        if is_branch_eval and isinstance(half_integer, frozenset):
            shift_mask = set(half_integer)
            is_doubled = True
        elif half_integer is False or half_integer is None:
            shift_mask = set()
            is_doubled = False
        else:
            shift_mask = _resolve_half_integer_coset(
                quiver, half_integer, cc_nodes=cc_set
            )
            is_doubled = len(shift_mask) > 0
            if not is_branch_eval and not is_doubled:
                if isinstance(refined, set):
                    is_ref_early = len(refined & set(gauge_nodes)) > 0
                elif method != "monopole" and (
                    hl_plan_early.unitary_tail_nodes
                    or hl_plan_early.ortho_heads
                ):
                    is_ref_early = True
                else:
                    is_ref_early = (
                        len(
                            _resolve_refined_set(
                                quiver, refined, unrefine_nodes, fugacities
                            )
                        )
                        > 0
                    )
                if not is_ref_early and not b_pack and as_list:
                    return [0] * (order_2x + 1)
                return sp.Integer(0)
        eff_scale = 2 if is_doubled else 1
        eff_coset = dict.fromkeys(shift_mask, 1) if is_doubled else {}

    num_shifted_pin = (
        sum(
            1
            for u in shift_mask
            if getattr(quiver.graph.nodes[u]["data"], "global_form", None)
            in ("Pin+", "Pin-")
        )
        if (eff_scale > 1 and not is_branch_eval)
        else 0
    )
    pin_div = 1 << num_shifted_pin

    parity_gauge_nodes = (
        [
            u_g
            for u_g in gauge_nodes
            if u_g not in hl_plan_early.collapsed_interior_nodes
        ]
        if (not is_branch_eval and hl_plan_early.collapsed_interior_nodes)
        else gauge_nodes
    )
    (
        odd_ortho_nbrs,
        parity_nbr_nodes,
        const_ortho_eta,
    ) = _resolve_ortho_parity_coupling_full(
        quiver, parity_gauge_nodes, shift_mask, cc_nodes=cc_set
    )
    if not is_branch_eval and _nbr_parity_sector is None and parity_nbr_nodes:
        sector_results = [
            _evaluate_hs_coulomb(
                quiver,
                max_flux=max_flux,
                order=order,
                decoupling_node=dec_nodes_list if has_dec_u1 else False,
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
                flux_scale=eff_scale,
                coset_map=eff_coset if eff_scale > 1 else coset_map,
                baryonic_flux=baryonic_flux,
                warn=False,
                ungauge_mode=ungauge_mode,
                method=method,
                _nbr_parity_sector=dict(
                    zip(parity_nbr_nodes, sector_bits, strict=False)
                ),
                _charge_conj_nodes=cc_set,
                _flavor_refs=_flavor_refs,
                _skip_z_decoupling=_skip_z_decoupling,
                _baryonic_pack_set=b_pack,
            )
            for sector_bits in itertools.product(
                (0, 1), repeat=len(parity_nbr_nodes)
            )
        ]
        if isinstance(sector_results[0], list):
            return [sum(vals) for vals in zip(*sector_results, strict=False)]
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
        gf_u = (
            "O+"
            if (
                u_node in cc_set
                and getattr(nd_u, "algebra", "U") in ("SO", "O")
            )
            else getattr(nd_u, "global_form", None)
        )
        if gf_u not in _DISCONNECTED_ORTHO_FORMS:
            return 0
        n_u_val = getattr(nd_u, "N", 2 * nd_u.rank)
        nbr_eta = (
            const_ortho_eta.get(u_node, 0)
            + sum(
                active_sector.get(v_nb, 0)
                for v_nb in odd_ortho_nbrs.get(u_node, ())
            )
        ) % 2
        if n_u_val == 1:
            return 0 if gf_u in ("O-", "Pin-") else nbr_eta
        self_eta = (
            _flux_int_sum(
                m_flux,
                flux_scale=eff_scale,
                flux_residue=eff_coset.get(u_node, 0),
            )
            % 2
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
        eff_mf_u = mf_u + abs(baryonic_fixed.get(u, 0))
        if eff_scale * eff_mf_u >= (1 << 30):
            raise ValueError(
                f"Scaled magnetic flux bound {eff_scale * eff_mf_u} "
                "exceeds int32 limit (2**30)."
            )
        n_val = getattr(node_u, "N", 2 * rank) if algebra == "SO" else None
        u_in_cc = u in cc_set
        is_fix_node = i in fix_node_indices
        r_u = eff_coset.get(u, 0)
        eff_gf = (
            "O+"
            if (u_in_cc and algebra in ("SO", "O"))
            else getattr(node_u, "global_form", None)
        )
        if algebra == "SU" and u in baryonic_sum_nodes:
            f_list = _generate_weyl_chamber_fluxes(
                "U",
                flux_len,
                eff_mf_u,
                flux_scale=eff_scale,
                flux_residue=r_u,
            )
            denom_b = flux_len * eff_scale
            f_list = [m for m in f_list if sum(m) % denom_b == 0]
        elif algebra == "SU" and u in baryonic_fixed:
            t_bary = flux_len * baryonic_fixed[u] * eff_scale
            f_list = _generate_weyl_chamber_fluxes(
                "SU",
                flux_len,
                eff_mf_u,
                global_form=eff_gf,
                flux_scale=eff_scale,
                flux_residue=r_u,
                trace_target=t_bary,
            )
        else:
            f_list = _generate_weyl_chamber_fluxes(
                algebra,
                flux_len,
                eff_mf_u,
                n_val=n_val,
                fix_last_zero=(
                    (
                        is_fix_node
                        and not is_fixed_charge
                        and not (u_in_cc and algebra == "U")
                    )
                    or (
                        u_in_cc
                        and algebra in ("SO", "O")
                        and (n_val or 0) % 2 == 0
                    )
                ),
                fix_any_zero=(
                    is_fix_node
                    and is_fixed_charge
                    and not (u_in_cc and algebra == "U")
                ),
                global_form=eff_gf,
                flux_scale=eff_scale,
                flux_residue=r_u,
            )
        if u_in_cc and algebra in ("U", "SU"):
            f_list = [
                m
                for m in f_list
                if all(m[a] == -m[flux_len - 1 - a] for a in range(flux_len))
            ]
        if u in active_sector:
            target_p = active_sector[u]
            f_list = [
                m
                for m in f_list
                if _flux_int_sum(m, flux_scale=eff_scale, flux_residue=r_u) % 2
                == target_p
            ]
        flux_lists.append(f_list)

    keep_node_flux = (
        gauge_nodes.index(cut_vertex)
        if (cut_vertex is not None and cut_vertex in gauge_nodes)
        else -1
    )
    cv_shifts = np.zeros(0, dtype=np.int64)
    max_cv_shift = 0
    if is_branch_eval and keep_node_flux != -1:
        if _cv_shifts is not None and len(_cv_shifts) == len(
            flux_lists[keep_node_flux]
        ):
            cv_shifts = np.asarray(_cv_shifts, dtype=np.int64)
        else:
            cv_shifts = np.zeros(
                len(flux_lists[keep_node_flux]), dtype=np.int64
            )
            for kf_idx, m_cv in enumerate(flux_lists[keep_node_flux]):
                d2_cv = local_monopole_dim_2x(
                    quiver, cut_vertex, m_cv, flavor_map
                )
                if eff_scale > 1:
                    if d2_cv % eff_scale != 0:
                        raise ValueError(
                            f"Half-integer magnetic flux on gauge node "
                            f"{cut_vertex} produces quarter-integer local "
                            "conformal dimension."
                            if eff_scale == 2
                            else f"Fractional magnetic flux on gauge node "
                            f"{cut_vertex} produces non-half-integer local "
                            "conformal dimension."
                        )
                    d2_cv //= eff_scale
                cv_shifts[kf_idx] = max(0, -int(d2_cv))
        max_cv_shift = (
            max(0, int(np.max(cv_shifts))) if len(cv_shifts) > 0 else 0
        )

    offset = (
        int(_branch_offset)
        if _branch_offset is not None
        else int(max(400, 10 * order_2x, max_cv_shift + 4))
    )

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
                if eff_scale > 1:
                    if d2_l % eff_scale != 0:
                        raise ValueError(
                            f"Half-integer magnetic flux on gauge node {u} "
                            "produces quarter-integer local conformal "
                            "dimension."
                            if eff_scale == 2
                            else f"Fractional magnetic flux on gauge node {u} "
                            "produces non-half-integer local conformal "
                            "dimension."
                        )
                    d2_l //= eff_scale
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

    max_fluxes_per_node = max(len(fl) for fl in flux_lists) if flux_lists else 0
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
    dim2_arr = np.full(
        (num_nodes, max_fluxes_per_node), _PRUNED_DIM2_SENTINEL, dtype=np.int64
    )

    node_ad_scale: dict[int, int] = {}
    for i, u in enumerate(gauge_nodes):
        node_u = quiver.graph.nodes[u]["data"]
        alg_u = getattr(node_u, "algebra", "U")
        gf_u_row = getattr(node_u, "global_form", None)
        use_scaled_row = gf_u_row == "Ad" and alg_u in ("E6", "E7")
        node_ad_scale[u] = (
            3
            if (use_scaled_row and alg_u == "E6")
            else (2 if use_scaled_row else 1)
        )
        fl = flux_lists[i]
        d2_i = d2_lists[i]
        num_fluxes[i] = len(fl)
        for f_idx, m in enumerate(fl):
            w_row = (
                _exceptional_numba_flux_row(alg_u, m, scaled=use_scaled_row)
                if alg_u in _EXCEPTIONAL_ALGEBRAS
                else m
            )
            flux_arr[i, f_idx, : len(w_row)] = w_row
            dim2_arr[i, f_idx] = d2_i[f_idx]

    self_dual_algs = ("SO", "USp", "G2", "F4", "E7", "E8")
    edge_u, edge_v, edge_w, edge_t = [], [], [], []
    edge_q_hi_list: list[int] = []
    edge_q_lo_list: list[int] = []
    force_py_edges = False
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
                        q_hi, q_lo = (q_u, q_v) if idx_u > idx_v else (q_v, q_u)
                        q_hi_abs = abs(q_hi) // node_ad_scale.get(hi_u, 1)
                        q_lo_abs = abs(q_lo) // node_ad_scale.get(lo_v, 1)
                        neg_rel = q_hi * q_lo < 0
                        sign_bit = (1 << 60) if neg_rel else 0
                        max_mf_e = max(
                            1,
                            max_flux_map.get(hi_u, 0)
                            + abs(baryonic_fixed.get(hi_u, 0)),
                            max_flux_map.get(lo_v, 0)
                            + abs(baryonic_fixed.get(lo_v, 0)),
                        ) * eff_scale
                        if (
                            q_hi_abs >= (1 << 28)
                            or q_lo_abs >= (1 << 28)
                            or (
                                int(w_mult)
                                * max(q_hi_abs, q_lo_abs)
                                * max(1, max_rank)
                                * max_mf_e
                                >= (1 << 60)
                            )
                        ):
                            force_py_edges = True
                            is_ortho_edge = int(t_mode)
                        elif q_hi_abs != 1 or q_lo_abs != 1 or sign_bit != 0:
                            is_ortho_edge = (
                                int(t_mode)
                                | ((int(q_hi_abs) & 0xFFFFFFF) << 4)
                                | ((int(q_lo_abs) & 0xFFFFFFF) << 32)
                                | sign_bit
                            )
                        else:
                            is_ortho_edge = int(t_mode)

                        edge_u.append(idx_u)
                        edge_v.append(idx_v)
                        edge_w.append(w_mult)
                        edge_t.append(is_ortho_edge)
                        edge_q_hi_list.append(int(q_hi_abs))
                        edge_q_lo_list.append(
                            -int(q_lo_abs) if neg_rel else int(q_lo_abs)
                        )

    edge_u = np.array(edge_u, dtype=np.int32)
    edge_v = np.array(edge_v, dtype=np.int32)
    edge_w = np.array(edge_w, dtype=np.int32)
    edge_t = np.array(edge_t, dtype=np.int64)

    has_ortho_q = any(
        getattr(quiver.graph.nodes[u_g]["data"], "algebra", "U")
        in ("SO", "USp")
        for u_g in gauge_nodes
    )
    hl_plan = _HLModeAPlan(None, {}, set(), set(), set(), {}, set())
    if (
        not is_branch_eval
        and method != "monopole"
        and not force_py_edges
        and best_cv_early is not None
    ):
        hl_plan = _resolve_hl_mode_a_plan(
            quiver,
            method,
            refined,
            unrefine_nodes,
            fugacities,
            cv=best_cv_early,
            auto_find_cv=False,
            max_flux=max_flux,
            shift_mask=(shift_mask if is_doubled else None),
            coset_map=(
                eff_coset
                if (eff_scale > 1 or coset_map is not None)
                else None
            ),
            cc_nodes=cc_set,
            constrained_nodes=(
                {
                    u_g
                    for u_g in gauge_nodes
                    if fref_int_par.get(u_g, 0) or fref_shift_par.get(u_g, 0)
                }
                | set(active_sector)
            ),
            dec_nodes_list=dec_nodes_list,
            baryonic_nodes=(set(baryonic_fixed) | set(baryonic_sum_nodes)),
        )
    hl_head_ranks: dict[int, int] = dict(hl_plan.head_ranks)

    if isinstance(refined, set) and is_branch_eval:
        u_gauge_set = {
            u_g
            for u_g in gauge_nodes
            if getattr(quiver.graph.nodes[u_g]["data"], "algebra", "U") == "U"
        }
        refined_set = refined & u_gauge_set
        is_refined = True
        pack_set = set(refined_set)
    elif has_ortho_q:
        refined_set = set(hl_plan.unitary_tail_nodes)
        pack_set = set(hl_plan.unitary_tail_nodes) | set(hl_plan.ortho_heads)
        is_refined = len(pack_set) > 0 or len(b_pack) > 0
        if (
            not is_branch_eval
            and bool(hl_plan.req_nodes)
            and method != "monopole"
        ):
            as_list = False
    else:
        refined_set = _resolve_refined_set(
            quiver, refined, unrefine_nodes, fugacities
        )
        is_refined = len(refined_set) > 0 or len(b_pack) > 0
        pack_set = set(refined_set)
        if len(refined_set) > 0:
            for dn in dec_nodes_list:
                if (
                    dn in quiver.graph
                    and getattr(quiver.graph.nodes[dn]["data"], "algebra", "U")
                    == "U"
                    and (
                        _skip_z_decoupling
                        or quiver.graph.nodes[dn]["data"].rank > 1
                    )
                ):
                    pack_set.add(dn)

    multi_hyperedges = [
        he
        for he in _get_quiver_hyperedges(quiver)
        if len([u_a for u_a in he.get("nodes", ()) if u_a in gauge_nodes]) >= 2
    ]
    cycles_single = [[u] for u in gauge_nodes]

    if len(gauge_nodes) > 1 and not is_branch_eval and not force_py_edges:
        from mqtools.hilbert_series.utils.factorization import (
            _decompose_branches_graph,
            _group_isomorphic_branches_graph,
            _make_branch_subgraph,
        )

        cv = best_cv_early
        if cv is not None:
            branches = _decompose_branches_graph(quiver, cv)

            # Temporarily mark the gauge_fixed nodes and refinement state so
            # isomorphic branch grouping respects selective refinement
            for dn in dec_nodes_list:
                if dn in quiver.graph:
                    quiver.graph.nodes[dn]["_is_gauge_fixed"] = True

            quiver.graph.nodes[cv]["_is_cut_vertex"] = True
            ref_tag_set = pack_set if has_ortho_q else refined_set
            for u_mark in quiver.graph.nodes():
                if u_mark in baryonic_fixed:
                    b_tag: Any = ("fixed", baryonic_fixed[u_mark])
                elif u_mark in b_pack:
                    b_tag = ("sum_refined", True)
                elif u_mark in baryonic_sum_nodes:
                    b_tag = ("sum_unrefined", True)
                else:
                    b_tag = None
                quiver.graph.nodes[u_mark]["_is_refined"] = (
                    u_mark in ref_tag_set
                )
                quiver.graph.nodes[u_mark]["_is_half_shifted"] = (
                    u_mark in shift_mask
                )
                quiver.graph.nodes[u_mark]["_flux_coset_residue"] = (
                    eff_coset.get(u_mark, 0)
                )
                quiver.graph.nodes[u_mark]["_flux_scale"] = eff_scale
                quiver.graph.nodes[u_mark]["_baryonic_tag"] = b_tag
                quiver.graph.nodes[u_mark]["_is_cc_twisted"] = u_mark in cc_set
                quiver.graph.nodes[u_mark]["_flavor_ref_parity"] = (
                    fref_int_par.get(u_mark, 0)
                    | (fref_shift_par.get(u_mark, 0) << 1)
                )
                quiver.graph.nodes[u_mark]["_ortho_nbr_parity"] = (
                    active_sector.get(u_mark)
                )
                quiver.graph.nodes[u_mark]["_ortho_parity"] = (
                    (
                        const_ortho_eta.get(u_mark, 0)
                        + sum(
                            active_sector.get(v_nb, 0)
                            for v_nb in odd_ortho_nbrs.get(u_mark, ())
                        )
                    )
                    % 2
                    if u_mark in odd_ortho_nbrs
                    else None
                )
            for i_g, u_g in enumerate(gauge_nodes):
                quiver.graph.nodes[u_g]["_num_fluxes"] = int(num_fluxes[i_g])

            grouped_branches_list = _group_isomorphic_branches_graph(
                quiver, branches, cut_vertex=cv
            )

            for dn in dec_nodes_list:
                if dn in quiver.graph:
                    quiver.graph.nodes[dn].pop("_is_gauge_fixed", None)
            del quiver.graph.nodes[cv]["_is_cut_vertex"]
            for u_mark in quiver.graph.nodes():
                quiver.graph.nodes[u_mark].pop("_is_refined", None)
                quiver.graph.nodes[u_mark].pop("_is_half_shifted", None)
                quiver.graph.nodes[u_mark].pop("_flux_coset_residue", None)
                quiver.graph.nodes[u_mark].pop("_flux_scale", None)
                quiver.graph.nodes[u_mark].pop("_baryonic_tag", None)
                quiver.graph.nodes[u_mark].pop("_is_cc_twisted", None)
                quiver.graph.nodes[u_mark].pop("_flavor_ref_parity", None)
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
            cv_gf = getattr(quiver.graph.nodes[cv]["data"], "global_form", None)

            nf_cv = int(num_fluxes[cv_idx])
            n_groups = len(grouped_branches_list)
            branch_group_min = np.zeros((n_groups, nf_cv), dtype=np.int64)
            tot_b_min = np.zeros(nf_cv, dtype=np.int64)
            has_parent_bounds = False
            if not multi_hyperedges and cv_idx == num_nodes - 1 and nf_cv > 0:
                dim2_p, pot_hi_p, pot_lo_p = _compute_edge_potentials_numba(
                    num_nodes,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    eff_scale,
                    -1,
                )
                (
                    is_peeled_p,
                    peel_parent_p,
                    _num_peeled_p,
                    _sub_min_p,
                    edge_sub_min_p,
                    _out_min_p,
                    _min_tot_p,
                    core_node_min_p,
                ) = _compute_peeled_bounds_numba(
                    num_nodes,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_p,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t,
                    eff_scale,
                    cv_idx,
                    False,
                    0,
                    np.empty(0, dtype=np.int64),
                    pot_hi_p,
                    pot_lo_p,
                )
                gauge_idx_map = {
                    u_g: idx_g for idx_g, u_g in enumerate(gauge_nodes)
                }
                for g_i, (b_nodes_g, maps_g) in enumerate(
                    grouped_branches_list
                ):
                    spec_g = hl_plan.specs_by_branch.get(frozenset(b_nodes_g))
                    if spec_g is not None:
                        branch_group_min[g_i, :] = _compute_hl_branch_min_2x(
                            spec_g,
                            flux_lists[cv_idx],
                            flux_scale=eff_scale,
                            cycle_len=1,
                        )
                    else:
                        b_idx_set = {
                            gauge_idx_map[u_b]
                            for u_b in b_nodes_g
                            if u_b != cv and u_b in gauge_idx_map
                        }
                        for u_i in b_idx_set:
                            if (
                                is_peeled_p[u_i] == 1
                                and peel_parent_p[u_i] == cv_idx
                            ):
                                branch_group_min[g_i, :] += edge_sub_min_p[
                                    u_i, :nf_cv
                                ]
                            elif is_peeled_p[u_i] == 0:
                                branch_group_min[g_i, :] += core_node_min_p[
                                    u_i
                                ]
                        for e_idx_p in range(len(edge_u)):
                            eu_p = int(edge_u[e_idx_p])
                            ev_p = int(edge_v[e_idx_p])
                            if (eu_p == cv_idx and ev_p in b_idx_set) or (
                                ev_p == cv_idx and eu_p in b_idx_set
                            ):
                                branch_group_min[g_i, :] += pot_hi_p[
                                    e_idx_p, :nf_cv
                                ]
                    tot_b_min += np.int64(len(maps_g)) * branch_group_min[g_i]
                has_parent_bounds = True

            parent_max_cv_shift = (
                max(0, int(np.max(-dim2_arr[cv_idx, :nf_cv])))
                if nf_cv > 0
                else 0
            )
            if has_parent_bounds and nf_cv > 0:
                dead_cv_all = (dim2_arr[cv_idx, :nf_cv] + tot_b_min) > order_2x
                for g_i in range(len(grouped_branches_list)):
                    sh_g = (
                        -dim2_arr[cv_idx, :nf_cv]
                        - (tot_b_min - branch_group_min[g_i])
                    ).astype(np.int64)
                    sh_g[dead_cv_all] = np.int64(-order_2x - 1)
                    parent_max_cv_shift = max(
                        parent_max_cv_shift,
                        int(np.max(sh_g)),
                        int(np.max(-branch_group_min[g_i])),
                    )
            shared_branch_offset = int(max(offset, parent_max_cv_shift + 4))

            combined_table = None

            for _group_idx, (branch_nodes, mappings) in enumerate(
                grouped_branches_list
            ):
                import types

                branch_graph = _make_branch_subgraph(
                    quiver, branch_nodes, cut_nodes={cv}
                )
                branch_quiver: Any = types.SimpleNamespace(
                    graph=branch_graph,
                    hyperedges=list(branch_graph.graph.get("hyperedges", ())),
                )
                b_dec_list = [dn for dn in dec_nodes_list if dn in branch_nodes]

                branch_cv_shifts: np.ndarray | None = None
                if has_parent_bounds:
                    other_b_min = tot_b_min - branch_group_min[_group_idx]
                    branch_cv_shifts = (
                        -dim2_arr[cv_idx, :nf_cv] - other_b_min
                    ).astype(np.int64)
                    dead_cv = (dim2_arr[cv_idx, :nf_cv] + tot_b_min) > order_2x
                    branch_cv_shifts[dead_cv] = np.int64(-order_2x - 1)

                b_set = set(branch_nodes)
                branch_coset_map = (
                    {u_b: eff_coset.get(u_b, 0) for u_b in b_set}
                    if (eff_scale > 1 or coset_map is not None)
                    else None
                )
                if baryonic_fixed:
                    branch_baryonic_flux: Any = {
                        u_b: m_b
                        for u_b, m_b in baryonic_fixed.items()
                        if u_b in b_set
                    }
                elif baryonic_sum_nodes:
                    branch_baryonic_flux = sorted(baryonic_sum_nodes & b_set)
                else:
                    branch_baryonic_flux = None

                spec_rep = hl_plan.specs_by_branch.get(frozenset(b_set))
                if spec_rep is not None:
                    if (
                        spec_rep.family != "SU"
                        and spec_rep.centralizer_rank > 0
                    ):
                        rep_head = int(spec_rep.path_head_to_leaf[0])
                        hl_head_ranks[rep_head] = int(
                            spec_rep.centralizer_rank
                        )
                        for map_iso in mappings[1:]:
                            for iso_n, rep_n in map_iso.items():
                                if rep_n == rep_head:
                                    hl_head_ranks[int(iso_n)] = int(
                                        spec_rep.centralizer_rank
                                    )
                                    break
                    branch_keys, branch_vals = _evaluate_hl_branch_table(
                        spec_rep,
                        quiver.graph.nodes[cv]["data"],
                        flux_lists[cv_idx],
                        order,
                        is_refined=is_refined,
                        pack_set=(pack_set - {cv}) if is_refined else None,
                        flux_scale=eff_scale,
                        cycle_len=1,
                        cv_shifts=branch_cv_shifts,
                        branch_offset=shared_branch_offset,
                        key_mode="index",
                    )
                else:
                    branch_keys, branch_vals = _evaluate_hs_coulomb(
                        branch_quiver,
                        max_flux_map,
                        order,
                        b_dec_list if b_dec_list else False,
                        as_list,
                        max_mem_gb,
                        dp_width_threshold,
                        dp_state_threshold,
                        num_cpus,
                        force_dfs,
                        (pack_set - {cv}) if is_refined else False,
                        frozenset(shift_mask & b_set) if is_doubled else False,
                        double_charge,
                        is_branch_eval=True,
                        cut_vertex=cv,
                        flux_scale=eff_scale,
                        coset_map=branch_coset_map,
                        baryonic_flux=branch_baryonic_flux,
                        ungauge_mode=ungauge_mode,
                        method=method,
                        _nbr_parity_sector=active_sector,
                        _charge_conj_nodes=cc_set,
                        _flavor_refs=_flavor_refs,
                        _cv_shifts=branch_cv_shifts,
                        _branch_offset=shared_branch_offset,
                        _baryonic_pack_set=(b_pack - {cv}) & b_set,
                    )

                if is_refined:
                    max_power_base_2x = int(order_2x)

                    def _mul_trunc_dicts(
                        d1: dict[int, dict[tuple[tuple[int, int], ...], int]],
                        d2: dict[int, dict[tuple[tuple[int, int], ...], int]],
                        m_pow_2x: int,
                    ) -> dict[int, dict[tuple[tuple[int, int], ...], int]]:
                        """Multiply two degree dicts truncated at `m_pow_2x`.

                        Args:
                            d1 (dict): First 2x-degree-to-monomial mapping.
                            d2 (dict): Second 2x-degree-to-monomial mapping.
                            m_pow_2x (int): Maximum total 2x degree cutoff.

                        Returns:
                            dict: Truncated product dictionary.
                        """
                        if not d1 or not d2:
                            return {}
                        min1 = min(d1.keys())
                        min2 = min(d2.keys())
                        if min1 + min2 > m_pow_2x:
                            return {}
                        out_d: dict[
                            int, dict[tuple[tuple[int, int], ...], int]
                        ] = {}
                        for k1, inner1 in d1.items():
                            if k1 + min2 > m_pow_2x or not inner1:
                                continue
                            for k2, inner2 in d2.items():
                                if not inner2:
                                    continue
                                deg = k1 + k2
                                if deg <= m_pow_2x:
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
                        max_power_2x = max_power_base_2x + vector_dim

                        d_base = {
                            deg: dict(inner)
                            for deg, inner in base_poly.items()
                            if deg <= max_power_2x and inner
                        }
                        if not d_base:
                            pow_vals[i] = {}
                            continue
                        min_deg = min(d_base.keys())
                        if n_maps * min_deg > max_power_2x:
                            pow_vals[i] = {}
                            continue

                        max_single = max_power_2x - (n_maps - 1) * min_deg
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
                                            (
                                                _remap_zkey_node_id(
                                                    n, rep_to_iso
                                                ),
                                                nf,
                                            )
                                            for n, nf in zk
                                        )
                                    ): c_val
                                    for zk, c_val in inner.items()
                                }
                                for deg, inner in d_base.items()
                            }
                            step_max = (
                                max_power_2x - (n_maps - 1 - map_idx) * min_deg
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
                                max_power_2x = max_power_base_2x + vector_dim
                                d_prod = _mul_trunc_dicts(
                                    combined_table[k], d_pow, max_power_2x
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
                        max_idx = (
                            shared_branch_offset
                            + order_2x
                            + max(0, vector_dim)
                            + 1
                        )
                        poly = branch_vals[i]
                        for _ in range(len(mappings) - 1):
                            poly = _convolve_branch_series(
                                poly,
                                branch_vals[i],
                                shared_branch_offset,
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
                                    shared_branch_offset
                                    + order_2x
                                    + max(0, vector_dim)
                                    + 1
                                )
                                new_table[k] = _convolve_branch_series(
                                    combined_table[k],
                                    pow_vals[i],
                                    shared_branch_offset,
                                    arr_size,
                                    max_idx,
                                )
                        combined_table = new_table

            if is_refined:
                t_sym = sp.Symbol("t", positive=True)

                dec_rhs_map: dict[int, dict[int, sp.Rational]] = {}
                if has_dec_u1 and not is_branch_eval and not _skip_z_decoupling:
                    elim_frac = _solve_u1_fugacity_elimination(
                        quiver,
                        [
                            [dn]
                            for dn in dec_nodes_list
                            if dn in quiver.graph
                            and quiver.graph.nodes[dn]["data"].algebra == "U"
                        ],
                        [[u_g] for u_g in gauge_nodes],
                        refined_set=refined_set,
                    )
                    dec_rhs_map = {
                        dn_k: {
                            tgt_u: sp.Rational(f_v.numerator, f_v.denominator)
                            for tgt_u, f_v in rhs_d.items()
                        }
                        for dn_k, rhs_d in elim_frac.items()
                    }

                r_cv = eff_coset.get(cv, 0)
                max_power_2x = int(order_2x)
                deg_buckets: dict[
                    int, dict[tuple[tuple[int, int], ...], int]
                ] = {}
                for k, d_poly in (combined_table or {}).items():
                    if not d_poly:
                        continue
                    m = flux_lists[cv_idx][k]
                    if (
                        not is_branch_eval
                        and cv in dec_nodes_set
                        and not (cv in cc_set and cv_alg == "U")
                        and m
                        and (0 not in m if is_fixed_charge else m[-1] != r_cv)
                    ):
                        continue

                    cv_net_flux = 0
                    if is_refined and (
                        (cv in pack_set and cv_alg == "U")
                        or (cv in b_pack and cv_alg == "SU")
                    ):
                        cv_net_flux = int(
                            sum(m) if isinstance(m, (list, tuple)) else m
                        )

                    vector_dim = -int(dim2_arr[cv_idx, k])
                    min_deg_p = min(d_poly.keys())
                    max_e2_cv = max_power_2x - min_deg_p + vector_dim
                    if max_e2_cv < 0:
                        continue
                    req_cv_ord = min(order_2x, max_e2_cv)
                    if cv in cc_set:
                        p_dict = _cc_prefactor_series_2x(
                            m,
                            req_cv_ord,
                            cv_alg,
                            cv_n,
                            parity_eta=_node_parity_eta(cv, m),
                        )
                    else:
                        p_dict = prefactor_series_2x(
                            m,
                            req_cv_ord,
                            cv_alg,
                            cv_n,
                            global_form=cv_gf,
                            parity_eta=_node_parity_eta(cv, m),
                        )
                    cv_fref_sgn = _flavor_ref_sign(
                        cv,
                        m,
                        is_doubled,
                        shift_mask,
                        fref_int_par,
                        fref_shift_par,
                        flux_scale=eff_scale,
                        flux_residue=r_cv,
                    )

                    for deg_p_2x, inner_z in d_poly.items():
                        if not inner_z:
                            continue
                        for e2, c_pref in p_dict.items():
                            c_pref_int = cv_fref_sgn * int(c_pref)
                            if c_pref_int == 0:
                                continue
                            tot_deg_2x = int(deg_p_2x) + int(e2) - vector_dim
                            if tot_deg_2x <= max_power_2x:
                                bucket = deg_buckets.setdefault(tot_deg_2x, {})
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

                if has_dec_u1 and not is_branch_eval:
                    for dn in dec_nodes_list:
                        sgn_dn = (
                            1
                            if (
                                dn in cc_set
                                and getattr(
                                    quiver.graph.nodes[dn]["data"],
                                    "algebra",
                                    "U",
                                )
                                == "U"
                            )
                            else -1
                        )
                        fixed_buckets: dict[
                            int, dict[tuple[tuple[int, int], ...], int]
                        ] = {d: dict(b) for d, b in deg_buckets.items() if b}
                        for d, b in deg_buckets.items():
                            if not b:
                                continue
                            d_up = d + 2
                            if d_up <= max_power_2x:
                                b_up = fixed_buckets.setdefault(d_up, {})
                                for full_zk, c_tot in b.items():
                                    nv = b_up.get(full_zk, 0) + sgn_dn * c_tot
                                    if nv != 0:
                                        b_up[full_zk] = nv
                                    else:
                                        b_up.pop(full_zk, None)
                        deg_buckets = fixed_buckets

                z_sym_map = {
                    u_idx: sp.Symbol(f"z{u_idx}", positive=True)
                    for u_idx in quiver.graph.nodes()
                }
                b_sym_map = {
                    u_idx: sp.Symbol(f"b{u_idx}", positive=True)
                    for u_idx in b_pack
                }
                res_terms = []
                for tot_deg_2x, bucket in deg_buckets.items():
                    if (
                        not bucket
                        or tot_deg_2x < 0
                        or tot_deg_2x > max_power_2x
                    ):
                        continue
                    tot_deg = (
                        sp.Integer(tot_deg_2x)
                        if double_charge
                        else sp.Rational(tot_deg_2x, 2)
                    )
                    t_factor = (
                        t_sym**tot_deg if tot_deg_2x != 0 else sp.Integer(1)
                    )
                    synth_sym_cache: dict[int, sp.Symbol] = {}
                    for full_zk, c_tot in bucket.items():
                        if c_tot == 0:
                            continue
                        m_factors: list[sp.Expr] = [
                            sp.Integer(c_tot),
                            t_factor,
                        ]
                        b_exp_cv: dict[int, int] = {}
                        synth_exp_cv: dict[int, int] = {}
                        if dec_rhs_map:
                            exp_map: dict[int, int | sp.Rational] = {}
                            for u_node, nf in full_zk:
                                if u_node < 0:
                                    synth_exp_cv[u_node] = (
                                        synth_exp_cv.get(u_node, 0) + int(nf)
                                    )
                                    continue
                                if u_node in b_pack:
                                    n_su = int(
                                        quiver.graph.nodes[u_node]["data"].N
                                    )
                                    b_e = int(nf) // (n_su * eff_scale)
                                    if b_e != 0:
                                        b_exp_cv[u_node] = (
                                            b_exp_cv.get(u_node, 0) + b_e
                                        )
                                    continue
                                z_exp = (
                                    sp.Rational(nf, eff_scale)
                                    if eff_scale > 1
                                    else int(nf)
                                )
                                if u_node in dec_rhs_map:
                                    for tgt_u, ratio in dec_rhs_map[
                                        u_node
                                    ].items():
                                        exp_map[tgt_u] = (
                                            exp_map.get(tgt_u, 0)
                                            + z_exp * ratio
                                        )
                                else:
                                    exp_map[u_node] = (
                                        exp_map.get(u_node, 0) + z_exp
                                    )
                            for u_node in sorted(exp_map):
                                z_exp = exp_map[u_node]
                                if z_exp != 0:
                                    m_factors.append(z_sym_map[u_node] ** z_exp)
                        else:
                            for u_node, nf in full_zk:
                                if u_node < 0:
                                    synth_exp_cv[u_node] = (
                                        synth_exp_cv.get(u_node, 0) + int(nf)
                                    )
                                    continue
                                if u_node in b_pack:
                                    n_su = int(
                                        quiver.graph.nodes[u_node]["data"].N
                                    )
                                    b_e = int(nf) // (n_su * eff_scale)
                                    if b_e != 0:
                                        b_exp_cv[u_node] = (
                                            b_exp_cv.get(u_node, 0) + b_e
                                        )
                                    continue
                                z_exp = (
                                    sp.Rational(nf, eff_scale)
                                    if eff_scale > 1
                                    else int(nf)
                                )
                                m_factors.append(z_sym_map[u_node] ** z_exp)
                        for u_node in sorted(b_exp_cv):
                            b_e = b_exp_cv[u_node]
                            if b_e != 0:
                                m_factors.append(b_sym_map[u_node] ** b_e)
                        for s_key in sorted(synth_exp_cv):
                            s_e = synth_exp_cv[s_key]
                            if s_e != 0:
                                sym_x = synth_sym_cache.get(s_key)
                                if sym_x is None:
                                    head_u, c_idx = (
                                        _decode_hl_synthetic_fugacity_key(
                                            s_key
                                        )
                                    )
                                    sym_x = sp.Symbol(
                                        _hl_fugacity_symbol_name(
                                            head_u,
                                            c_idx,
                                            hl_head_ranks[head_u],
                                        ),
                                        positive=True,
                                    )
                                    synth_sym_cache[s_key] = sym_x
                                m_factors.append(sym_x ** int(s_e))
                        res_terms.append(sp.Mul(*m_factors))
                res_expr = sp.Add(*res_terms) if res_terms else sp.Integer(0)

                return (
                    res_expr / sp.Integer(pin_div) if pin_div > 1 else res_expr
                )
            else:
                r_cv = eff_coset.get(cv, 0)
                final_res: list[int] = [0] * (order_2x + 1)
                for k, poly in combined_table.items():
                    if not bool(np.any(poly)):
                        continue
                    m = flux_lists[cv_idx][k]

                    if (
                        not is_branch_eval
                        and cv in dec_nodes_set
                        and not (cv in cc_set and cv_alg == "U")
                        and m
                        and (0 not in m if is_fixed_charge else m[-1] != r_cv)
                    ):
                        continue

                    vector_dim = -int(dim2_arr[cv_idx, k])

                    if cv in cc_set:
                        p_dict = _cc_prefactor_series_2x(
                            m,
                            order_2x,
                            cv_alg,
                            cv_n,
                            parity_eta=_node_parity_eta(cv, m),
                        )
                    else:
                        p_dict = prefactor_series_2x(
                            m,
                            order_2x,
                            cv_alg,
                            cv_n,
                            global_form=cv_gf,
                            parity_eta=_node_parity_eta(cv, m),
                        )
                    cv_fref_sgn = _flavor_ref_sign(
                        cv,
                        m,
                        is_doubled,
                        shift_mask,
                        fref_int_par,
                        fref_shift_par,
                        flux_scale=eff_scale,
                        flux_residue=r_cv,
                    )

                    poly_len = len(poly)
                    for e2, c in p_dict.items():
                        c_int = cv_fref_sgn * int(c)
                        if c_int == 0:
                            continue
                        for e in range(order_2x + 1):
                            j = e + shared_branch_offset - e2
                            idx = j + vector_dim
                            if 0 <= j < poly_len and 0 <= idx < poly_len:
                                val = int(poly[idx])
                                if val != 0:
                                    final_res[e] += c_int * val

                if has_dec_u1 and not is_branch_eval:
                    for dn in dec_nodes_list:
                        sgn_dn = (
                            1
                            if (
                                dn in cc_set
                                and getattr(
                                    quiver.graph.nodes[dn]["data"],
                                    "algebra",
                                    "U",
                                )
                                == "U"
                            )
                            else -1
                        )
                        final_res = [
                            final_res[e]
                            if e < 2
                            else final_res[e] + sgn_dn * final_res[e - 2]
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
                        res_expr += sp.Rational(int(total_res[e]), pin_div) * (
                            t_sym**power
                        )
                return res_expr

    use_py_core = bool(multi_hyperedges or force_py_edges)
    if not use_py_core and num_nodes > 0:
        dim2_arr, pot_hi, pot_lo = _compute_edge_potentials_numba(
            num_nodes,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t,
            eff_scale,
            -1,
        )
    else:
        max_nf_pot = max(1, dim2_arr.shape[1]) if dim2_arr.ndim == 2 else 1
        pot_hi = np.zeros((len(edge_u), max_nf_pot), dtype=np.int64)
        pot_lo = np.zeros((len(edge_u), max_nf_pot), dtype=np.int64)

    if not use_py_core:
        (
            _is_peeled,
            _peel_parent,
            _num_peeled,
            _sub_min,
            _edge_sub_min,
            _out_min,
            min_tot,
            _core_node_min,
        ) = _compute_peeled_bounds_numba(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t,
            eff_scale,
            keep_node_flux,
            is_branch_eval,
            max_cv_shift,
            cv_shifts,
            pot_hi,
            pot_lo,
        )
    else:
        _peel_parent = np.full(num_nodes, -1, dtype=np.int32)
        _num_peeled = 0
        min_tot = dim2_arr

    max_req_e2 = 0
    active_nf = np.zeros(num_nodes, dtype=np.int32)
    for i, u in enumerate(gauge_nodes):
        if is_branch_eval and u == cut_vertex:
            cnt_cv = 0
            for f_idx in range(num_fluxes[i]):
                if int(min_tot[i, f_idx]) <= order_2x:
                    cnt_cv += 1
            active_nf[i] = cnt_cv
            continue
        cnt_i = 0
        for f_idx in range(num_fluxes[i]):
            mt = int(min_tot[i, f_idx])
            if mt <= order_2x:
                cnt_i += 1
                req_e2 = min(eff_order_2x, order_2x - mt)
                if req_e2 > max_req_e2:
                    max_req_e2 = req_e2
        active_nf[i] = cnt_i
    eff_cpus = _select_effective_cpus(num_cpus, active_nf)
    coeff_size = (eff_order_2x + 1) if use_py_core else (max_req_e2 + 1)
    coeff_arr = np.zeros(
        (num_nodes, max_fluxes_per_node, coeff_size), dtype=np.int64
    )

    for i, u in enumerate(gauge_nodes):
        node_u = quiver.graph.nodes[u]["data"]
        alg_u = getattr(node_u, "algebra", "U")
        rank_u = node_u.rank
        n_u = getattr(node_u, "N", 2 * rank_u) if alg_u == "SO" else None
        gf_u = getattr(node_u, "global_form", None)
        r_u = eff_coset.get(u, 0)
        fl = flux_lists[i]
        d2_i = d2_lists[i]
        for f_idx, m in enumerate(fl):
            d2_l = d2_i[f_idx]
            mt = d2_l if use_py_core else int(min_tot[i, f_idx])
            lim_ord = eff_order_2x if use_py_core else order_2x
            if mt <= lim_ord and (not use_py_core or d2_l <= eff_order_2x):
                if is_branch_eval and u == cut_vertex:
                    coeff_arr[i, f_idx, 0] = 1
                else:
                    req_ord = (
                        eff_order_2x
                        if use_py_core
                        else min(eff_order_2x, order_2x - mt)
                    )
                    if u in cc_set:
                        p_dict = _cc_prefactor_series_2x(
                            m,
                            req_ord,
                            alg_u,
                            n_u,
                            parity_eta=_node_parity_eta(u, m),
                        )
                    else:
                        p_dict = prefactor_series_2x(
                            m,
                            req_ord,
                            alg_u,
                            n_u,
                            global_form=gf_u,
                            parity_eta=_node_parity_eta(u, m),
                        )
                    fref_sgn = _flavor_ref_sign(
                        u,
                        m,
                        is_doubled,
                        shift_mask,
                        fref_int_par,
                        fref_shift_par,
                        flux_scale=eff_scale,
                        flux_residue=r_u,
                    )
                    for e2, c in p_dict.items():
                        if e2 < coeff_size:
                            coeff_arr[i, f_idx, e2] = fref_sgn * c

    soft_mem_gb = _DEFAULT_SOFT_DP_MEM_GB if max_mem_gb <= 0.0 else 0.0

    if not is_refined and is_branch_eval:
        if use_py_core:
            return _evaluate_multi_hyperedge_core(
                quiver,
                cycles_single,
                flux_lists,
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
                multi_hyperedges,
                flavor_map,
                offset,
                eff_scale,
                is_branch_eval=True,
                keep_node_flux=keep_node_flux,
                max_cv_shift=max_cv_shift,
                is_refined=False,
                edge_q_hi=edge_q_hi_list if force_py_edges else None,
                edge_q_lo=edge_q_lo_list if force_py_edges else None,
                cv_shifts=cv_shifts,
            )
        bits_arr, _ = _compute_dp_bits_and_frontier(
            num_nodes,
            num_fluxes,
            edge_u,
            edge_v,
            keep_node_flux=keep_node_flux,
            is_branch=True,
        )
        (
            core_order,
            opt_width,
            max_frontier_bits,
            opt_active_states,
        ) = _compute_optimal_core_order(
            num_nodes=num_nodes,
            num_peeled=int(_num_peeled),
            active_nf=active_nf,
            bits_arr=bits_arr,
            edge_u=edge_u,
            edge_v=edge_v,
            keep_node_flux=keep_node_flux,
            is_branch=True,
        )
        use_dfs = _should_use_dfs_from_active(
            num_nodes=num_nodes,
            num_peeled=int(_num_peeled),
            peel_parent=_peel_parent,
            num_fluxes=num_fluxes,
            active_nf=active_nf,
            edge_u=edge_u,
            edge_v=edge_v,
            max_frontier_bits=max_frontier_bits,
            force_dfs=force_dfs,
            dp_width_threshold=dp_width_threshold,
            dp_state_threshold=dp_state_threshold,
            keep_node_flux=keep_node_flux,
            is_branch=True,
            max_width=opt_width,
            max_active_states=opt_active_states,
        )
        if not use_dfs:
            try:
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
                    eff_scale,
                    max_mem_gb,
                    bits_arr,
                    keep_node_flux=keep_node_flux,
                    max_cv_shift=max_cv_shift,
                    num_cpus=eff_cpus,
                    cv_shifts=cv_shifts,
                    pot_hi=pot_hi,
                    pot_lo=pot_lo,
                    core_order=core_order,
                    soft_mem_gb=soft_mem_gb,
                )
            except _DPSoftMemoryLimitError:
                use_dfs = True
        if use_dfs and not force_dfs:
            with contextlib.suppress(_DPSoftMemoryLimitError):
                return compute_conditioned_dp_numba_branch(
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
                    eff_scale,
                    max_mem_gb,
                    keep_node_flux=keep_node_flux,
                    max_cv_shift=max_cv_shift,
                    num_cpus=eff_cpus,
                    cv_shifts=cv_shifts,
                    pot_hi=pot_hi,
                    pot_lo=pot_lo,
                    soft_mem_gb=soft_mem_gb,
                )
        if eff_cpus > 1:
            return compute_dfs_parallel_numba_branch(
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
                eff_scale,
                keep_node_flux=keep_node_flux,
                max_cv_shift=max_cv_shift,
                num_cpus=eff_cpus,
                cv_shifts=cv_shifts,
                pot_hi=pot_hi,
                pot_lo=pot_lo,
                max_mem_gb=max_mem_gb,
            )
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
            eff_scale,
            keep_node_flux=keep_node_flux,
            max_cv_shift=max_cv_shift,
            cv_shifts=cv_shifts,
            pot_hi=pot_hi,
            pot_lo=pot_lo,
            max_mem_gb=max_mem_gb,
        )

    if not is_refined:
        if use_py_core:
            total_res = _evaluate_multi_hyperedge_core(
                quiver,
                cycles_single,
                flux_lists,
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
                multi_hyperedges,
                flavor_map,
                offset,
                eff_scale,
                is_branch_eval=False,
                is_refined=False,
                edge_q_hi=edge_q_hi_list if force_py_edges else None,
                edge_q_lo=edge_q_lo_list if force_py_edges else None,
            )
        else:
            bits_arr, _ = _compute_dp_bits_and_frontier(
                num_nodes,
                num_fluxes,
                edge_u,
                edge_v,
                keep_node_flux=-1,
                is_branch=False,
            )
            (
                core_order,
                opt_width,
                max_frontier_bits,
                opt_active_states,
            ) = _compute_optimal_core_order(
                num_nodes=num_nodes,
                num_peeled=int(_num_peeled),
                active_nf=active_nf,
                bits_arr=bits_arr,
                edge_u=edge_u,
                edge_v=edge_v,
                keep_node_flux=-1,
                is_branch=False,
            )
            use_dfs = _should_use_dfs_from_active(
                num_nodes=num_nodes,
                num_peeled=int(_num_peeled),
                peel_parent=_peel_parent,
                num_fluxes=num_fluxes,
                active_nf=active_nf,
                edge_u=edge_u,
                edge_v=edge_v,
                max_frontier_bits=max_frontier_bits,
                force_dfs=force_dfs,
                dp_width_threshold=dp_width_threshold,
                dp_state_threshold=dp_state_threshold,
                keep_node_flux=-1,
                is_branch=False,
                max_width=opt_width,
                max_active_states=opt_active_states,
            )
            if not use_dfs:
                try:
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
                        eff_scale,
                        max_mem_gb,
                        bits_arr,
                        num_cpus=eff_cpus,
                        pot_hi=pot_hi,
                        pot_lo=pot_lo,
                        core_order=core_order,
                        soft_mem_gb=soft_mem_gb,
                    )
                except _DPSoftMemoryLimitError:
                    use_dfs = True
            if use_dfs and not force_dfs:
                try:
                    total_res = compute_conditioned_dp_numba(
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
                        eff_scale,
                        max_mem_gb,
                        num_cpus=eff_cpus,
                        pot_hi=pot_hi,
                        pot_lo=pot_lo,
                        soft_mem_gb=soft_mem_gb,
                    )
                    use_dfs = False
                except _DPSoftMemoryLimitError:
                    use_dfs = True
            if use_dfs:
                if eff_cpus > 1:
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
                        eff_scale,
                        num_cpus=eff_cpus,
                        pot_hi=pot_hi,
                        pot_lo=pot_lo,
                        max_mem_gb=max_mem_gb,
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
                        eff_scale,
                        pot_hi=pot_hi,
                        pot_lo=pot_lo,
                        max_mem_gb=max_mem_gb,
                    )

    if is_refined:
        weight_shifts = np.zeros(num_nodes + 1, dtype=np.int64)
        weight_offsets = np.zeros(num_nodes, dtype=np.int64)
        curr_shift = 0
        for i in range(num_nodes):
            u_node = gauge_nodes[i]
            alg_i = getattr(quiver.graph.nodes[u_node]["data"], "algebra", "U")
            if not (is_branch_eval and i == keep_node_flux) and (
                (u_node in pack_set and alg_i == "U")
                or (u_node in b_pack and alg_i == "SU")
            ):
                r = int(ranks[i])
                mf_i = max_flux_map.get(u_node, 0) + abs(
                    baryonic_fixed.get(u_node, 0)
                )
                bound = eff_scale * mf_i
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

        if use_py_core:
            res_dict = _evaluate_multi_hyperedge_core(
                quiver,
                cycles_single,
                flux_lists,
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
                multi_hyperedges,
                flavor_map,
                offset,
                eff_scale,
                is_branch_eval=is_branch_eval,
                keep_node_flux=keep_node_flux,
                max_cv_shift=max_cv_shift,
                is_refined=True,
                weight_shifts=weight_shifts[:-1],
                weight_offsets=weight_offsets,
                edge_q_hi=edge_q_hi_list if force_py_edges else None,
                edge_q_lo=edge_q_lo_list if force_py_edges else None,
                cv_shifts=cv_shifts,
            )
        elif is_branch_eval:
            if eff_cpus > 1:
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
                    eff_scale,
                    keep_node_flux,
                    max_cv_shift,
                    num_cpus=eff_cpus,
                    cv_shifts=cv_shifts,
                    pot_hi=pot_hi,
                    pot_lo=pot_lo,
                    max_mem_gb=max_mem_gb,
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
                    eff_scale,
                    keep_node_flux,
                    max_cv_shift,
                    cv_shifts=cv_shifts,
                    pot_hi=pot_hi,
                    pot_lo=pot_lo,
                    max_mem_gb=max_mem_gb,
                )
        else:
            if eff_cpus > 1:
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
                    eff_scale,
                    num_cpus=eff_cpus,
                    pot_hi=pot_hi,
                    pot_lo=pot_lo,
                    max_mem_gb=max_mem_gb,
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
                    eff_scale,
                    pot_hi=pot_hi,
                    pot_lo=pot_lo,
                    max_mem_gb=max_mem_gb,
                )

        all_nodes = sorted(quiver.graph.nodes())
        z_map = {
            node_idx: sp.Symbol(f"z{node_idx}", positive=True)
            for node_idx in all_nodes
        }
        b_map = {
            node_idx: sp.Symbol(f"b{node_idx}", positive=True)
            for node_idx in b_pack
        }
        t_sym = sp.Symbol("t", positive=True)
        if is_branch_eval:
            kf_size = num_fluxes[keep_node_flux]
            branch_dicts: list[
                dict[int, dict[tuple[tuple[int, int], ...], int]]
            ] = [{} for _ in range(kf_size)]
            for w_key, series in res_dict.items():
                z_pairs: list[tuple[int, int]] = []
                for i in range(num_nodes):
                    if weight_offsets[i] < 0:
                        continue
                    alg_bi = getattr(
                        quiver.graph.nodes[gauge_nodes[i]]["data"],
                        "algebra",
                        "U",
                    )
                    if alg_bi not in ("U", "SU"):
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
                    if int(min_tot[keep_node_flux, kf_idx]) > order_2x:
                        continue
                    max_e_kf = min(
                        series.shape[1],
                        int(order_2x + cv_shifts[kf_idx] + 1),
                    )
                    if max_e_kf <= 0:
                        continue
                    kf_dict = branch_dicts[kf_idx]
                    for e in range(max_e_kf):
                        val_e = int(series[kf_idx, e])
                        if val_e != 0:
                            inner = kf_dict.setdefault(e, {})
                            nv = inner.get(z_key, 0) + val_e
                            if nv != 0:
                                inner[z_key] = nv
                            else:
                                inner.pop(z_key, None)
            res_dict.clear()
            del res_dict
            final_poly = np.empty(kf_size, dtype=object)
            for i in range(kf_size):
                final_poly[i] = branch_dicts[i]
            out_keys = np.arange(kf_size, dtype=np.int64)
            return out_keys, final_poly

        terms_to_add = []
        dec_rhs_map_main: dict[int, dict[int, sp.Rational]] = {}
        if has_dec_u1 and not _skip_z_decoupling and len(refined_set) > 0:
            elim_frac = _solve_u1_fugacity_elimination(
                quiver,
                [
                    [dn]
                    for dn in dec_nodes_list
                    if dn in quiver.graph
                    and quiver.graph.nodes[dn]["data"].algebra == "U"
                ],
                [[u_g] for u_g in gauge_nodes],
                refined_set=refined_set,
            )
            dec_rhs_map_main = {
                dn_k: {
                    tgt_u: sp.Rational(f_v.numerator, f_v.denominator)
                    for tgt_u, f_v in rhs_d.items()
                }
                for dn_k, rhs_d in elim_frac.items()
            }

        for w_key, series in res_dict.items():
            exp_map: dict[int, int | sp.Rational] = {}
            b_exp_map: dict[int, int] = {}
            for i in range(num_nodes):
                if weight_offsets[i] < 0:
                    continue
                u_node = gauge_nodes[i]
                nd_un = quiver.graph.nodes[u_node]["data"]
                alg_un = getattr(nd_un, "algebra", "U")
                net_flux = (
                    (w_key >> weight_shifts[i])
                    & ((1 << (weight_shifts[i + 1] - weight_shifts[i])) - 1)
                ) - weight_offsets[i]
                if net_flux != 0:
                    if alg_un == "SU" and u_node in b_pack:
                        b_exp = int(net_flux) // (int(nd_un.N) * eff_scale)
                        if b_exp != 0:
                            b_exp_map[u_node] = b_exp_map.get(u_node, 0) + b_exp
                    elif alg_un == "U":
                        z_exp = (
                            sp.Rational(int(net_flux), eff_scale)
                            if eff_scale > 1
                            else int(net_flux)
                        )
                        if u_node in dec_rhs_map_main:
                            for tgt_u, ratio in dec_rhs_map_main[
                                u_node
                            ].items():
                                exp_map[tgt_u] = (
                                    exp_map.get(tgt_u, 0) + z_exp * ratio
                                )
                        else:
                            exp_map[u_node] = exp_map.get(u_node, 0) + z_exp

            w_factors = [
                z_map[u_node] ** z_exp
                for u_node in sorted(exp_map)
                if (z_exp := exp_map[u_node]) != 0
            ]
            w_factors.extend(
                b_map[u_node] ** b_exp
                for u_node in sorted(b_exp_map)
                if (b_exp := b_exp_map[u_node]) != 0
            )
            term_weight = sp.Mul(*w_factors) if w_factors else sp.Integer(1)

            cur_s = [int(series[e]) for e in range(order_2x + 1)]
            if has_dec_u1:
                for dn in dec_nodes_list:
                    sgn_dn = (
                        1
                        if (
                            dn in cc_set
                            and getattr(
                                quiver.graph.nodes[dn]["data"], "algebra", "U"
                            )
                            == "U"
                        )
                        else -1
                    )
                    cur_s = [
                        cur_s[e] if e < 2 else cur_s[e] + sgn_dn * cur_s[e - 2]
                        for e in range(order_2x + 1)
                    ]

            for e in range(order_2x + 1):
                if cur_s[e] != 0:
                    power = e if double_charge else sp.Rational(e, 2)
                    terms_to_add.append(
                        sp.Rational(int(cur_s[e]), pin_div)
                        * term_weight
                        * (t_sym**power)
                    )
        res_dict.clear()
        del res_dict
        return sp.Add(*terms_to_add) if terms_to_add else sp.Integer(0)

    out_ints = [int(total_res[e]) for e in range(order_2x + 1)]
    if has_dec_u1:
        for dn in dec_nodes_list:
            sgn_dn = (
                1
                if (
                    dn in cc_set
                    and getattr(quiver.graph.nodes[dn]["data"], "algebra", "U")
                    == "U"
                )
                else -1
            )
            out_ints = [
                out_ints[e] if e < 2 else out_ints[e] + sgn_dn * out_ints[e - 2]
                for e in range(order_2x + 1)
            ]

    if as_list:
        return [out_ints[i] // pin_div for i in range(order_2x + 1)]

    t_sym = sp.Symbol("t", positive=True)
    res_expr = sp.Integer(0)
    for e in range(order_2x + 1):
        if out_ints[e] != 0:
            power = e if double_charge else sp.Rational(e, 2)
            res_expr += sp.Rational(int(out_ints[e]), pin_div) * (t_sym**power)
    return res_expr


def _solve_bdg_wreathing_parities(
    quiver: Quiver,
    group: Sequence[Sequence[Sequence[int]]],
    all_nodes: Sequence[int],
) -> dict[tuple[int, ...], dict[frozenset[int], int]]:
    """Solve BDG chiral-ring automorphism cycle parities for a wreathing group.

    Constructs the exact Bullimore--Dimofte--Gaiotto abelianized monopole
    multiplication 2-cocycle induced by edge-orientation inversions under
    `Gamma`, orients non-self-reversing `Gamma`-orbits equivariantly, and
    solves `d(chi) = delta(s_0)` in `H^2(Gamma, Hom(Lambda_top, Z_2))` using
    bitmask Gaussian elimination over `GF(2)`. On `g`-invariant magnetic
    fluxes `m in Lambda^g`, telescoping across `g`-orbits reduces the twist
    phase to per-cycle trace parities `(-1)^{sum_c w_eff(g, c) sum(m_c)}`.

    Args:
        quiver (Quiver): The parent quiver graph.
        group (Sequence[Sequence[Sequence[int]]]): Finite permutation subgroup
            elements in disjoint cycle notation.
        all_nodes (Sequence[int]): Sorted node indices of `quiver.graph`.

    Returns:
        dict[tuple[int, ...], dict[frozenset[int], int]]: Mapping from each
        permutation tuple `(g(u) for u in all_nodes)` in the group closure to
        its unitary cycle-parity dictionary `{frozenset(cycle): 0 | 1}`.

    Raises:
        ValueError: If the cohomology class `[delta(s_0)]` is nontrivial in
            `H^2(Gamma, Hom(Lambda_top, Z_2))`, obstructing a non-projective
            lift of `Gamma` to the Coulomb branch chiral ring.
    """
    gauge_nodes = [
        int(u) for u in all_nodes if not quiver.graph.nodes[u]["data"].is_flavor
    ]
    u_nodes = [
        u
        for u in gauge_nodes
        if getattr(quiver.graph.nodes[u]["data"], "algebra", "U") in ("U", "SU")
    ]
    if not u_nodes or len(group) <= 1:
        return {}
    u_set = set(u_nodes)

    perms: list[dict[int, int]] = []
    perm_keys: list[tuple[int, ...]] = []
    key_to_g: dict[tuple[int, ...], int] = {}
    for g_cycs in group:
        pm = {int(u): int(u) for u in all_nodes}
        for cyc in g_cycs:
            clen = len(cyc)
            if clen > 1:
                for k_c in range(clen):
                    pm[int(cyc[k_c])] = int(cyc[(k_c + 1) % clen])
        pk = tuple(pm[u] for u in all_nodes)
        if pk not in key_to_g:
            key_to_g[pk] = len(perms)
            perms.append(pm)
            perm_keys.append(pk)

    id_key = tuple(int(u) for u in all_nodes)
    if id_key not in key_to_g:
        key_to_g[id_key] = len(perms)
        perms.append({int(u): int(u) for u in all_nodes})
        perm_keys.append(id_key)
    id_g = key_to_g[id_key]

    # Ensure group closure and extract a compact generating set
    gen_indices: list[int] = []
    closed: set[int] = {id_g}
    idx_scan = 0
    while idx_scan < len(perms):
        if idx_scan not in closed:
            gen_indices.append(idx_scan)
            bfs_q = list(closed)
            while bfs_q:
                cur_i = bfs_q.pop()
                for s_i in gen_indices:
                    for left_i, right_i in ((s_i, cur_i), (cur_i, s_i)):
                        pm_comp = {
                            u: perms[left_i][perms[right_i][u]]
                            for u in all_nodes
                        }
                        pk_comp = tuple(pm_comp[u] for u in all_nodes)
                        g_comp = key_to_g.get(pk_comp)
                        if g_comp is None:
                            g_comp = len(perms)
                            key_to_g[pk_comp] = g_comp
                            perms.append(pm_comp)
                            perm_keys.append(pk_comp)
                        if g_comp not in closed:
                            closed.add(g_comp)
                            bfs_q.append(g_comp)
        idx_scan += 1

    g_len = len(perms)
    if g_len <= 1:
        return {}

    edge_par_map: dict[tuple[int, int], int] = {}
    for u_e, v_e in quiver.graph.edges():
        if u_e in u_set and v_e in u_set and u_e != v_e:
            a_e, b_e = (
                (int(u_e), int(v_e)) if u_e < v_e else (int(v_e), int(u_e))
            )
            raw_w = quiver.graph.edges[u_e, v_e].get("weight", 1)
            w_tot = 0
            for w_c, q_a, q_b in _unpack_edge_channels(
                raw_w, a_e, b_e, False, False
            ):
                if abs(q_a) == abs(q_b):
                    w_tot += int(w_c) * abs(int(q_a))
            if w_tot & 1:
                edge_par_map[(a_e, b_e)] = edge_par_map.get((a_e, b_e), 0) ^ 1

    for he_cw in _get_quiver_hyperedges(quiver):
        mult_he = int(he_cw.get("multiplicity", 1))
        if mult_he <= 0:
            continue
        ns_he = [int(x) for x in he_cw.get("nodes", ())]
        qs_he = [int(q_x) for q_x in he_cw.get("charges", (1,) * len(ns_he))]
        rs_he = [
            str(r_x) for r_x in he_cw.get("reps", ("fundamental",) * len(ns_he))
        ]
        spec_f_par = 1
        for k_f, u_f in enumerate(ns_he):
            if u_f in quiver.graph:
                nd_f = quiver.graph.nodes[u_f]["data"]
                if getattr(nd_f, "is_flavor", False):
                    d_f, _, _ = _node_rep_dim_and_index(nd_f, rs_he[k_f])
                    spec_f_par = (spec_f_par * max(1, int(d_f))) & 1
        if (mult_he * spec_f_par) % 2 == 0:
            continue
        for i_a in range(len(ns_he)):
            u_a = ns_he[i_a]
            if u_a not in u_set or rs_he[i_a] not in (
                "fundamental",
                "antifundamental",
            ):
                continue
            for i_b in range(i_a + 1, len(ns_he)):
                u_b = ns_he[i_b]
                if (
                    u_b in u_set
                    and u_a != u_b
                    and abs(qs_he[i_a]) == abs(qs_he[i_b])
                    and (abs(qs_he[i_a]) & 1)
                    and rs_he[i_b] in ("fundamental", "antifundamental")
                ):
                    pair = (u_a, u_b) if u_a < u_b else (u_b, u_a)
                    edge_par_map[pair] = edge_par_map.get(pair, 0) ^ 1

    odd_edges = sorted(e for e, p in edge_par_map.items() if p & 1)
    if not odd_edges:
        return {pk: {} for pk in perm_keys}

    edge_set = set(odd_edges)
    visited_e: set[tuple[int, int]] = set()
    directed_self_rev_edges: list[tuple[int, int]] = []
    for e0 in odd_edges:
        if e0 in visited_e:
            continue
        orient: dict[tuple[int, int], tuple[int, int]] = {e0: e0}
        e_queue = [e0]
        visited_e.add(e0)
        self_reversing = False
        while e_queue:
            cur_e = e_queue.pop()
            tail, head = orient[cur_e]
            for s_i in gen_indices:
                pm_s = perms[s_i]
                nt, nh = pm_s[tail], pm_s[head]
                undir = (nt, nh) if nt < nh else (nh, nt)
                if undir not in edge_set:
                    continue
                if undir not in orient:
                    orient[undir] = (nt, nh)
                    visited_e.add(undir)
                    e_queue.append(undir)
                elif orient[undir] != (nt, nh):
                    self_reversing = True
        if self_reversing:
            directed_self_rev_edges.extend(sorted(orient.keys()))

    if not directed_self_rev_edges:
        return {pk: {} for pk in perm_keys}

    basis_bdg, _ = _get_abelian_matter_kernel(quiver)
    free_u_nodes = [
        u
        for u in u_nodes
        if getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
    ]
    n_fu = len(free_u_nodes)
    fu_pos = {u: i for i, u in enumerate(free_u_nodes)}
    n_vars = g_len * n_fu
    lhs_mask = (1 << n_vars) - 1
    basis: dict[int, int] = {}

    def _insert_eq(mask: int) -> bool:
        """Insert a bitmask GF(2) equation into the row-echelon basis.

        Args:
            mask (int): Augmented GF(2) row bitmask (`[rhs | lhs]`).

        Returns:
            bool: `True` if consistent with `basis`, `False` if inconsistent.
        """
        cur = mask
        while cur:
            lhs = cur & lhs_mask
            if lhs == 0:
                return False
            piv = lhs.bit_length() - 1
            if piv in basis:
                cur ^= basis[piv]
            else:
                basis[piv] = cur
                return True
        return True

    for i_f in range(n_fu):
        _insert_eq(1 << (id_g * n_fu + i_f))

    # Gauge-shift invariance under each independent vector in abelian kernel
    for vec_b in basis_bdg:
        c_odd = [
            u
            for u in free_u_nodes
            if (
                (
                    quiver.graph.nodes[u]["data"].N
                    * abs(int(vec_b.get(u, 0)))
                )
                & 1
            )
        ]
        if c_odd:
            for g_i in range(g_len):
                if g_i == id_g:
                    continue
                m_row = 0
                for u_c in c_odd:
                    m_row ^= 1 << (g_i * n_fu + fu_pos[u_c])
                if not _insert_eq(m_row):
                    raise ValueError(
                        "Discrete wreathing anomaly: subgroup Gamma violates "
                        "overall U(1) topological shift invariance."
                    )

    # Cocycle equations d(chi)(s, g2) = delta(s_0)(s, g2) on generators s
    for s_i in gen_indices:
        pm1 = perms[s_i]
        for g2 in range(g_len):
            if g2 == id_g:
                continue
            pm2 = perms[g2]
            pk12 = tuple(pm1[pm2[u]] for u in all_nodes)
            g12 = key_to_g[pk12]
            ds0_u = dict.fromkeys(u_nodes, 0)
            for a_e, b_e in directed_self_rev_edges:
                if pm2[a_e] > pm2[b_e] and pm1[pm2[a_e]] < pm1[pm2[b_e]]:
                    ra = quiver.graph.nodes[a_e]["data"].N
                    rb = quiver.graph.nodes[b_e]["data"].N
                    if rb & 1:
                        ds0_u[a_e] ^= 1
                    if ra & 1:
                        ds0_u[b_e] ^= 1
            for u0 in u_nodes:
                if u0 not in fu_pos:
                    # SU(N) trace is identically 0, so ds0_u[u0] has no effect
                    continue
                i0 = fu_pos[u0]
                i_g2 = fu_pos[pm2[u0]]
                m_row = (
                    (1 << (g12 * n_fu + i0))
                    ^ (1 << (s_i * n_fu + i_g2))
                    ^ (1 << (g2 * n_fu + i0))
                )
                if ds0_u[u0]:
                    m_row |= 1 << n_vars
                if not _insert_eq(m_row):
                    raise ValueError(
                        "Discrete wreathing anomaly: subgroup Gamma does not "
                        "admit a non-projective chiral-ring automorphism lift "
                        "on this quiver (nontrivial cohomology class in "
                        "H^2(Gamma, Hom(Lambda_top, Z_2)))."
                    )

    # Canonical functorial gauge-fixing of Z^1(Gamma, Hom(Lambda_top, Z_2)):
    # iterate over 2-primary elements (gauge order = 2^k) in increasing order
    # of cycle length, setting 2^m-cycle parities from antipodal odd chords and
    # equalizing Weisfeiler--Lehman-isomorphic fixed 1-cycles of (Q, g).
    from mqtools.analysis import (
        _canonical_quiver_node_key,
        _canonicalize_self_loop_channels,
        _canonicalize_two_node_channels,
    )

    self_rev_set = set(directed_self_rev_edges)

    def _cycles_of(pm_g: dict[int, int]) -> list[list[int]]:
        """Decompose `pm_g` on `free_u_nodes` into ordered vertex cycles.

        Args:
            pm_g (dict[int, int]): Vertex permutation map for a group element.

        Returns:
            list[list[int]]: Ordered disjoint cycles on `free_u_nodes`.
        """
        vis: set[int] = set()
        cycs: list[list[int]] = []
        for u0 in free_u_nodes:
            if u0 not in vis:
                c_list: list[int] = []
                cur = u0
                while cur not in vis:
                    vis.add(cur)
                    c_list.append(cur)
                    cur = pm_g[cur]
                cycs.append(c_list)
        return cycs

    def _s0_cycle(pm_g: dict[int, int], c_cur: list[int]) -> int:
        """Evaluate the `s_0(g, m)` cycle parity coefficient on `c_cur`.

        Args:
            pm_g (dict[int, int]): Vertex permutation map for a group element.
            c_cur (list[int]): Ordered vertex cycle on `free_u_nodes`.

        Returns:
            int: Inherent `GF(2)` cycle parity (`0` or `1`).
        """
        s0_c = 0
        c_set_cur = set(c_cur)
        for a_e, b_e in directed_self_rev_edges:
            if pm_g[a_e] > pm_g[b_e]:
                ra = quiver.graph.nodes[a_e]["data"].N
                if a_e in c_set_cur and b_e in c_set_cur:
                    s0_c ^= (ra - 1) & 1
                elif b_e in c_set_cur and a_e not in c_set_cur:
                    s0_c ^= ra & 1
        return s0_c

    two_prim: list[tuple[int, int]] = []
    for g_i in range(g_len):
        if g_i == id_g:
            continue
        pm_g = perms[g_i]
        vis_2p: set[int] = set()
        max_len = 1
        is_2p = True
        for u0 in gauge_nodes:
            if u0 not in vis_2p:
                ln = 0
                cu = u0
                while cu not in vis_2p:
                    vis_2p.add(cu)
                    ln += 1
                    cu = pm_g[cu]
                if ln & (ln - 1):
                    is_2p = False
                    break
                if ln > max_len:
                    max_len = ln
        if is_2p:
            two_prim.append((max_len, g_i))
    two_prim.sort()

    he_inc: dict[int, tuple[Any, ...]] = {}
    for he in _get_quiver_hyperedges(quiver):
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        spec_he = (
            int(he.get("multiplicity", 1)),
            str(he.get("matter", "full")),
        )
        for idx_leg, u_leg in enumerate(he.get("nodes", ())):
            leg_sig = (
                spec_he,
                int(he["charges"][idx_leg]),
                str(he["reps"][idx_leg]),
            )
            he_inc[u_leg] = (*he_inc.get(u_leg, ()), leg_sig)
    for u_leg in list(he_inc):
        he_inc[u_leg] = tuple(sorted(he_inc[u_leg]))

    q_nodes_sorted = sorted(quiver.graph.nodes())
    for _, g_i in two_prim:
        pm_g = perms[g_i]
        cycs_g = _cycles_of(pm_g)
        for c_cur in cycs_g:
            c_len = len(c_cur)
            if c_len < 2:
                continue
            u_a, u_b = c_cur[0], c_cur[c_len // 2]
            pair_ab = (u_a, u_b) if u_a < u_b else (u_b, u_a)
            cw_target = 1 if pair_ab in self_rev_set else 0
            s0_c = _s0_cycle(pm_g, c_cur)
            m_row = 0
            for u_c in c_cur:
                m_row ^= 1 << (g_i * n_fu + fu_pos[u_c])
            if (s0_c ^ cw_target) & 1:
                m_row |= 1 << n_vars
            _insert_eq(m_row)

        fixed_1 = [c_cur[0] for c_cur in cycs_g if len(c_cur) == 1]
        if len(fixed_1) > 1:
            palette: dict[Any, int] = {}
            colors: dict[int, int] = {}
            for u_w in q_nodes_sorted:
                nd_w = quiver.graph.nodes[u_w]["data"]
                clen = 1
                cu = pm_g.get(u_w, u_w)
                while cu != u_w:
                    clen += 1
                    cu = pm_g.get(cu, cu)
                self_loop = (
                    _canonicalize_self_loop_channels(
                        quiver.graph.edges[u_w, u_w].get("weight", 1),
                        getattr(nd_w, "algebra", None),
                    )
                    if quiver.graph.has_edge(u_w, u_w)
                    else ()
                )
                init_sig = (
                    _canonical_quiver_node_key(nd_w, include_rebalancing=False),
                    clen,
                    self_loop,
                    he_inc.get(u_w, ()),
                )
                colors[u_w] = palette.setdefault(init_sig, len(palette))
            for _ in range(len(q_nodes_sorted)):
                step_pal: dict[Any, int] = {}
                nxt_col: dict[int, int] = {}
                for u_w in q_nodes_sorted:
                    nd_u = quiver.graph.nodes[u_w]["data"]
                    nbr_sigs = []
                    for v_w in quiver.graph.neighbors(u_w):
                        if v_w == u_w:
                            continue
                        nd_v = quiver.graph.nodes[v_w]["data"]
                        ch_uv = _canonicalize_two_node_channels(
                            quiver.graph.edges[u_w, v_w].get("weight", 1),
                            u_w,
                            v_w,
                            nd_u.is_flavor,
                            nd_v.is_flavor,
                        )
                        nbr_sigs.append((colors[v_w], ch_uv))
                    nbr_sigs.sort()
                    step_sig = (
                        colors[u_w],
                        colors[pm_g.get(u_w, u_w)],
                        tuple(nbr_sigs),
                    )
                    nxt_col[u_w] = step_pal.setdefault(step_sig, len(step_pal))
                same_cnt = len(set(nxt_col.values())) == len(
                    set(colors.values())
                )
                if same_cnt and all(
                    (nxt_col[a] == nxt_col[b]) == (colors[a] == colors[b])
                    for idx_a, a in enumerate(fixed_1)
                    for b in fixed_1[idx_a + 1 :]
                ):
                    colors = nxt_col
                    break
                colors = nxt_col
            by_col: dict[int, list[int]] = {}
            for u_f in fixed_1:
                by_col.setdefault(colors[u_f], []).append(u_f)
            for grp_u in by_col.values():
                if len(grp_u) > 1:
                    u_ref = grp_u[0]
                    s0_ref = _s0_cycle(pm_g, [u_ref])
                    for u_oth in grp_u[1:]:
                        s0_oth = _s0_cycle(pm_g, [u_oth])
                        m_row = (1 << (g_i * n_fu + fu_pos[u_ref])) ^ (
                            1 << (g_i * n_fu + fu_pos[u_oth])
                        )
                        if (s0_ref ^ s0_oth) & 1:
                            m_row |= 1 << n_vars
                        _insert_eq(m_row)

    for _, g_i in two_prim:
        pm_g = perms[g_i]
        for c_cur in _cycles_of(pm_g):
            if len(c_cur) == 1:
                s0_c = _s0_cycle(pm_g, c_cur)
                m_row = 1 << (g_i * n_fu + fu_pos[c_cur[0]])
                if s0_c & 1:
                    m_row |= 1 << n_vars
                _insert_eq(m_row)

    sol_x = [0] * n_vars
    if n_vars > 0:
        for piv in sorted(basis.keys()):
            row = basis[piv]
            val = (row >> n_vars) & 1
            rest = (row & lhs_mask) ^ (1 << piv)
            while rest:
                lsb = rest & -rest
                val ^= sol_x[lsb.bit_length() - 1]
                rest ^= lsb
            sol_x[piv] = val

    cycle_par_by_key: dict[tuple[int, ...], dict[frozenset[int], int]] = {}
    for g_i in range(g_len):
        pk = perm_keys[g_i]
        if g_i == id_g:
            cycle_par_by_key[pk] = {}
            continue
        pm_g = perms[g_i]
        vis_c: set[int] = set()
        cycs_u: list[list[int]] = []
        node_to_c: dict[int, int] = {}
        for u0 in u_nodes:
            if u0 not in vis_c:
                c_list: list[int] = []
                cur_u = u0
                while cur_u not in vis_c:
                    vis_c.add(cur_u)
                    c_list.append(cur_u)
                    node_to_c[cur_u] = len(cycs_u)
                    cur_u = pm_g[cur_u]
                cycs_u.append(c_list)
        cw_c = [0] * len(cycs_u)
        for a_e, b_e in directed_self_rev_edges:
            if pm_g[a_e] > pm_g[b_e]:
                ca = node_to_c[a_e]
                cb = node_to_c[b_e]
                ra = quiver.graph.nodes[a_e]["data"].N
                if ca == cb:
                    cw_c[ca] ^= (ra + 1) & 1
                else:
                    cw_c[cb] ^= ra & 1
        for i_fu, u_fu in enumerate(free_u_nodes):
            if sol_x[g_i * n_fu + i_fu]:
                cw_c[node_to_c[u_fu]] ^= 1
        c_map: dict[frozenset[int], int] = {}
        for idx_c, c_list in enumerate(cycs_u):
            if cw_c[idx_c] & 1:
                c_map[frozenset(c_list)] = 1
        cycle_par_by_key[pk] = c_map

    return cycle_par_by_key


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
        bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool]
    ),
    double_charge: bool,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    *,
    flux_scale: int = 1,
    coset_map: Mapping[int, int] | None = None,
    warn: bool = True,
    ungauge_mode: str = "standard",
    method: str = "auto",
    _charge_conj_nodes: set[int] | None = None,
    _flavor_refs: dict[int, int] | None = None,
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
        max_mem_gb (float): Memory cap in gigabytes for DP state tables and DFS
            workspaces (`0.0` disables the hard cap while retaining a `3.5 GB`
            soft DP-to-DFS fallback ceiling).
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
        flux_scale (int): Positive integer magnetic flux denominator `k >= 1`
            for fractional `Z_k` cosets. Defaults to `1`.
        coset_map (Mapping[int, int] | None): Per-node `Z_k` coset residue map
            `{u: r_u}` (`0 <= r_u < flux_scale`). Defaults to `None`.
        warn (bool): If `True`, emit diagnostic `MqtoolsWarning`s when the
            quiver is `'Ugly'` or `'Bad'` or when `decoupling_node` breaks
            wreathed symmetry. Defaults to `True`.
        ungauge_mode (str): Overall `U(1)` gauge-fixing convention, either
            `'standard'` or `'fixed-charge'`. Defaults to `'standard'`.
        method (str): Evaluation strategy (`'auto'`, `'monopole'`, or
            `'hall_littlewood'`). Defaults to `'auto'`.
        _charge_conj_nodes (set[int] | None, optional): Internal active
            charge-conjugation node set. Defaults to `None`.
        _flavor_refs (dict[int, int] | None, optional): Internal `Z_2`
            flavor-reflection parity code map. Defaults to `None`.

    Returns:
        list[int] | sp.Expr: Orbit-averaged wreathed Coulomb branch Hilbert
        series.

    Raises:
        ValueError: If `method` is not `'auto'`, `'monopole'`, or
            `'hall_littlewood'`.
    """
    from tqdm import tqdm

    method = _validate_coulomb_method(method)
    moved_nodes_grp = {
        int(u)
        for g_el in group
        for cyc_el in g_el
        if len(cyc_el) > 1
        for u in cyc_el
    }
    has_ortho_q = any(
        not getattr(quiver.graph.nodes[u]["data"], "is_flavor", False)
        and getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
        in ("SO", "USp")
        for u in quiver.graph.nodes()
    )
    cc_avg = set(_charge_conj_nodes) if _charge_conj_nodes else set()
    fref_i_avg, fref_s_avg = _compute_flavor_ref_parities(quiver, _flavor_refs)
    hl_plan_avg = _HLModeAPlan(None, {}, set(), set(), set(), {}, set())
    if method != "monopole":
        avg_shift: set[int] | None = None
        avg_coset: dict[int, int] | None = None
        avg_disabled = False
        if coset_map is not None or int(flux_scale) > 1:
            a_sc = int(flux_scale)
            avg_coset = {
                int(u_c): int(r_c) % a_sc
                for u_c, r_c in (coset_map or {}).items()
            }
            avg_shift = {
                u_g
                for u_g in quiver.graph.nodes()
                if not quiver.graph.nodes[u_g]["data"].is_flavor
                and a_sc % 2 == 0
                and avg_coset.get(u_g, 0) == a_sc // 2
            }
        elif half_integer not in (False, None):
            try:
                avg_shift = _resolve_half_integer_coset(
                    quiver, half_integer, cc_nodes=cc_avg
                )
            except ValueError:
                avg_disabled = True
        avg_constr = {
            u_f
            for u_f in quiver.graph.nodes()
            if fref_i_avg.get(u_f, 0) or fref_s_avg.get(u_f, 0)
        }
        avg_dec = (
            [int(decoupling_node)]
            if (
                isinstance(decoupling_node, (int, np.integer))
                and not isinstance(decoupling_node, bool)
            )
            else None
        )
        hl_plan_avg = _resolve_hl_mode_a_plan(
            quiver,
            method,
            refined,
            unrefine_nodes,
            fugacities,
            max_flux=max_flux,
            shift_mask=avg_shift,
            coset_map=avg_coset,
            cc_nodes=cc_avg,
            constrained_nodes=avg_constr,
            dec_nodes_list=avg_dec,
            force_disabled=avg_disabled,
        )

    avg_ignore_nodes = (
        hl_plan_avg.collapsed_interior_nodes
        if (
            hl_plan_avg.cv is not None
            and hl_plan_avg.cv not in moved_nodes_grp
        )
        else None
    )
    _warn_quiver_quality(
        quiver, warn=warn, stacklevel=7, ignore_nodes=avg_ignore_nodes
    )

    if has_ortho_q:
        refined_set = set(hl_plan_avg.unitary_tail_nodes)
        hl_ortho_heads_avg = set(hl_plan_avg.ortho_heads)
        hl_head_ranks_avg = dict(hl_plan_avg.head_ranks)
        is_refined = len(refined_set) > 0 or len(hl_ortho_heads_avg) > 0
        if bool(hl_plan_avg.req_nodes) and method != "monopole":
            as_list = False
    else:
        refined_set = _resolve_refined_set(
            quiver, refined, unrefine_nodes, fugacities
        )
        hl_ortho_heads_avg = set()
        hl_head_ranks_avg = {}
        is_refined = len(refined_set) > 0

    basis_avg, _ = _get_abelian_matter_kernel(quiver)
    dec_comps_avg = [
        sorted(u for u, v in b.items() if v != 0) for b in basis_avg
    ]

    user_provided_node = (
        decoupling_node is not None and decoupling_node is not True
    )

    def _find_fixed_long_u_node() -> int | None:
        """Select a `Gamma`-fixed primitive long `U(N)` node if one exists.

        Returns:
            int | None: Optimal fixed long `U(N)` vertex ID, or `None` if every
            primitive long `U(N)` vertex is moved by `Gamma`.
        """
        comp_pool = (
            [int(u) for comp in dec_comps_avg for u in sorted(comp)]
            if dec_comps_avg
            else [
                int(u)
                for u in sorted(quiver.graph.nodes())
                if not quiver.graph.nodes[u]["data"].is_flavor
            ]
        )
        _, signed_int_lacing_w, _ = _compute_gauge_lacing_ratios(quiver)
        prim_long_fixed = [
            u
            for u in comp_pool
            if u not in moved_nodes_grp
            and not quiver.graph.nodes[u]["data"].is_flavor
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
            and abs(signed_int_lacing_w.get(u, 1)) == 1
        ]
        if not prim_long_fixed:
            return None
        cv_opt = get_best_cut_vertex(quiver)
        if cv_opt is not None and int(cv_opt) in prim_long_fixed:
            return int(cv_opt)
        return int(
            max(
                prim_long_fixed,
                key=lambda u: quiver.graph.nodes[u]["data"].rank,
            )
        )

    if not user_provided_node:
        if len(dec_comps_avg) > 1:
            decoupling_node = True
        elif decoupling_node is True or len(dec_comps_avg) == 1:
            fb_fixed = _find_fixed_long_u_node()
            if fb_fixed is not None:
                decoupling_node = fb_fixed
            else:
                has_any_u = any(
                    not quiver.graph.nodes[u]["data"].is_flavor
                    and getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
                    == "U"
                    for u in quiver.graph.nodes()
                )
                decoupling_node = bool(has_any_u)
        else:
            decoupling_node = False

    if (
        user_provided_node
        and isinstance(decoupling_node, int)
        and not isinstance(decoupling_node, bool)
    ):
        breaks_symmetry = decoupling_node in moved_nodes_grp
        if breaks_symmetry:
            fb_node = _find_fixed_long_u_node()
            if fb_node is not None:
                _emit_user_warning(
                    f"Decoupling node {decoupling_node} breaks the symmetry of "
                    "the wreathed group. Defaulting to decoupling at "
                    f"symmetry-invariant node {fb_node}.",
                    warn=warn,
                    stacklevel=6,
                )
                decoupling_node = fb_node
            elif len(dec_comps_avg) > 1:
                _emit_user_warning(
                    f"Decoupling node {decoupling_node} breaks the symmetry of "
                    "the wreathed group and no symmetry-invariant long U(N) "
                    "node exists. Defaulting to automatic per-component U(1) "
                    "decoupling.",
                    warn=warn,
                    stacklevel=6,
                )
                decoupling_node = True
            else:
                fb_auto = _select_auto_decoupling_node(quiver)
                if isinstance(fb_auto, int) and not isinstance(fb_auto, bool):
                    _emit_user_warning(
                        f"Decoupling node {decoupling_node} breaks the "
                        "symmetry of the wreathed group and no "
                        "symmetry-invariant long U(N) node exists. Defaulting "
                        "to automatic cycle-level U(1) decoupling.",
                        warn=warn,
                        stacklevel=6,
                    )
                    decoupling_node = True
                else:
                    _emit_user_warning(
                        f"Decoupling node {decoupling_node} breaks the "
                        "symmetry of the wreathed group. Disabling U(1) "
                        "decoupling because no eligible U(N) gauge node is "
                        "available.",
                        warn=warn,
                        stacklevel=6,
                    )
                    decoupling_node = False

    # Compute global orbits and fugacity substitution up front
    nodes = sorted(quiver.graph.nodes())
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
        if is_refined and any(u in refined_set for u in orbit):
            for u in orbit:
                if (
                    not quiver.graph.nodes[u]["data"].is_flavor
                    and getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
                    == "U"
                ):
                    refined_set.add(u)
        r_c_orb = next(
            (hl_head_ranks_avg[u] for u in orbit if u in hl_head_ranks_avg),
            0,
        )
        if r_c_orb > 0:
            for u in orbit:
                if (
                    u in hl_head_ranks_avg
                    and is_refined
                    and any(v in hl_ortho_heads_avg for v in orbit)
                ):
                    hl_ortho_heads_avg.add(u)

    combined_z_sub: dict[sp.Symbol, sp.Expr] = {}
    eval_refined_set: set[int] = set(refined_set) | set(hl_ortho_heads_avg)
    if is_refined:
        rep_sub_map: dict[sp.Symbol, sp.Expr] = {}
        elim_rep_syms: set[sp.Symbol] = set()
        if decoupling_node is not False:
            if len(dec_comps_avg) > 1 and (
                decoupling_node is None or isinstance(decoupling_node, bool)
            ):
                comp_list_avg = [set(c) for c in dec_comps_avg]
                has_comp_overlap_avg = any(
                    bool(comp_list_avg[i_a] & comp_list_avg[i_b])
                    for i_a in range(len(comp_list_avg))
                    for i_b in range(i_a + 1, len(comp_list_avg))
                )
                if has_comp_overlap_avg:
                    u_orbs_avg = [
                        sorted(orbit)
                        for orbit in global_orbits
                        if any(
                            not quiver.graph.nodes[n]["data"].is_flavor
                            and getattr(
                                quiver.graph.nodes[n]["data"], "algebra", "U"
                            )
                            == "U"
                            for n in orbit
                        )
                    ]
                    u_supp_avg = sorted(
                        {
                            u
                            for vec in basis_avg
                            for u, val in vec.items()
                            if val != 0
                        }
                    )
                    u_pos_avg = {u: idx for idx, u in enumerate(u_supp_avg)}
                    b_avg_m = sp.Matrix(
                        [
                            [int(vec.get(u, 0)) for u in u_supp_avg]
                            for vec in basis_avg
                        ]
                    )
                    orb_proj_rows = [
                        [
                            sum(
                                quiver.graph.nodes[u]["data"].rank
                                * int(b_avg_m[r_i, u_pos_avg[u]])
                                for u in orb
                                if u in u_pos_avg
                            )
                            for orb in u_orbs_avg
                        ]
                        for r_i in range(len(basis_avg))
                    ]
                    _, piv_orbs_avg = (
                        sp.Matrix(orb_proj_rows).rref()
                        if orb_proj_rows and u_orbs_avg
                        else (sp.Matrix(), ())
                    )
                    fixed_orbs_avg = [u_orbs_avg[int(c)] for c in piv_orbs_avg]
                    elim_avg = _solve_u1_fugacity_elimination(
                        quiver,
                        fixed_orbs_avg,
                        u_orbs_avg,
                        refined_set=refined_set,
                    )
                    for rep_f, rhs_d in elim_avg.items():
                        rep_sym_f = sp.Symbol(f"z{rep_f}", positive=True)
                        elim_rep_syms.add(rep_sym_f)
                        rhs_e = sp.Integer(1)
                        for tgt_rep, f_v in rhs_d.items():
                            rhs_e *= sp.Symbol(
                                f"z{tgt_rep}", positive=True
                            ) ** sp.Rational(f_v.numerator, f_v.denominator)
                        rep_sub_map[rep_sym_f] = rhs_e
                    for orb in u_orbs_avg:
                        rep_s = sp.Symbol(f"z{min(orb)}", positive=True)
                        if rep_s not in elim_rep_syms and not (
                            set(orb) & refined_set
                        ):
                            rep_sub_map[rep_s] = sp.Integer(1)
                else:
                    visited_comp: set[int] = set()
                    per_comp_decs = set(
                        _select_decoupling_nodes_per_component(quiver)
                    )
                    for c_idx in range(len(comp_list_avg)):
                        if c_idx in visited_comp:
                            continue
                        c_orb_idxs = {c_idx}
                        c_queue = [c_idx]
                        while c_queue:
                            cur_c = c_queue.pop()
                            rep_u = min(comp_list_avg[cur_c])
                            for g in group:
                                img_u = rep_u
                                for cyc in g:
                                    if rep_u in cyc:
                                        img_u = cyc[
                                            (cyc.index(rep_u) + 1) % len(cyc)
                                        ]
                                        break
                                for o_idx, o_set in enumerate(comp_list_avg):
                                    if (
                                        img_u in o_set
                                        and o_idx not in c_orb_idxs
                                    ):
                                        c_orb_idxs.add(o_idx)
                                        c_queue.append(o_idx)
                        visited_comp.update(c_orb_idxs)
                        orb_nodes_u: set[int] = set().union(
                            *(comp_list_avg[i_o] for i_o in c_orb_idxs)
                        )
                        u1_w_orb: dict[int, int] = {}
                        for i_o in c_orb_idxs:
                            c_set_o = comp_list_avg[i_o]
                            c_dn = next(
                                (
                                    u_d
                                    for u_d in sorted(c_set_o)
                                    if u_d in per_comp_decs
                                ),
                                min(c_set_o),
                            )
                            u1_w_orb.update(
                                _u1_decoupling_lacing_weights(quiver, c_dn)
                            )
                        cv_cand = next(
                            (
                                u_d
                                for u_d in sorted(orb_nodes_u)
                                if u_d in per_comp_decs
                            ),
                            min(orb_nodes_u),
                        )
                        orb_ranks_c: dict[sp.Symbol, int] = {}
                        orb_ref_c: dict[sp.Symbol, bool] = {}
                        for orbit in global_orbits:
                            u_orb_c = [
                                n
                                for n in orbit
                                if n in orb_nodes_u
                                and not quiver.graph.nodes[n]["data"].is_flavor
                                and getattr(
                                    quiver.graph.nodes[n]["data"],
                                    "algebra",
                                    "U",
                                )
                                == "U"
                            ]
                            if not u_orb_c:
                                continue
                            rep_s = sp.Symbol(f"z{min(orbit)}", positive=True)
                            orb_ranks_c[rep_s] = sum(
                                u1_w_orb.get(
                                    n, quiver.graph.nodes[n]["data"].rank
                                )
                                for n in u_orb_c
                            )
                            orb_ref_c[rep_s] = bool(set(u_orb_c) & refined_set)
                        cv_sym_c = sp.Symbol(f"z{cv_cand}", positive=True)
                        cv_rep_c = global_z_map.get(cv_sym_c, cv_sym_c)
                        if cv_rep_c in orb_ranks_c:
                            elim_rep_syms.add(cv_rep_c)
                            r_cv_c = orb_ranks_c[cv_rep_c]
                            rhs_c = sp.Integer(1)
                            for rep_s, r_rep_s in orb_ranks_c.items():
                                if rep_s != cv_rep_c and orb_ref_c.get(
                                    rep_s, True
                                ):
                                    rhs_c *= rep_s ** sp.Rational(
                                        -r_rep_s, r_cv_c
                                    )
                            rep_sub_map[cv_rep_c] = rhs_c
                        for rep_s, is_ref_s in orb_ref_c.items():
                            if not is_ref_s and rep_s != cv_rep_c:
                                rep_sub_map[rep_s] = sp.Integer(1)
            else:
                if decoupling_node is None or isinstance(decoupling_node, bool):
                    cv = _select_auto_decoupling_node(quiver)
                elif isinstance(decoupling_node, (list, tuple, set, frozenset)):
                    _dl = [int(x) for x in decoupling_node]
                    cv = _dl[0] if _dl else _select_auto_decoupling_node(quiver)
                else:
                    cv = decoupling_node

                cv_orbit = next(
                    (
                        orbit
                        for orbit in global_orbits
                        if isinstance(cv, int)
                        and not isinstance(cv, bool)
                        and cv in orbit
                    ),
                    None,
                )
                orbit_refined: dict[sp.Symbol, bool] = {}
                for orbit in global_orbits:
                    u_orbit = [
                        n
                        for n in orbit
                        if not quiver.graph.nodes[n]["data"].is_flavor
                        and getattr(
                            quiver.graph.nodes[n]["data"], "algebra", "U"
                        )
                        == "U"
                    ]
                    if u_orbit:
                        rep_sym = sp.Symbol(f"z{min(orbit)}", positive=True)
                        orbit_refined[rep_sym] = bool(
                            set(u_orbit) & refined_set
                        )

                cv_rep: sp.Symbol | None = None
                if cv_orbit is not None:
                    cv_rep = sp.Symbol(f"z{min(cv_orbit)}", positive=True)
                    elim_orb = _solve_u1_fugacity_elimination(
                        quiver,
                        [cv_orbit],
                        global_orbits,
                        refined_set=refined_set,
                    )
                    if min(cv_orbit) in elim_orb:
                        elim_rep_syms.add(cv_rep)
                        rhs = sp.Integer(1)
                        for tgt_rep, f_v in elim_orb[min(cv_orbit)].items():
                            rhs *= sp.Symbol(
                                f"z{tgt_rep}", positive=True
                            ) ** sp.Rational(f_v.numerator, f_v.denominator)
                        rep_sub_map[cv_rep] = rhs

                for rep_sym, is_ref in orbit_refined.items():
                    if not is_ref and rep_sym != cv_rep:
                        rep_sub_map[rep_sym] = sp.Integer(1)

        if elim_rep_syms:
            for orbit in global_orbits:
                rep_sym = sp.Symbol(f"z{min(orbit)}", positive=True)
                if rep_sym in elim_rep_syms:
                    for n in orbit:
                        if (
                            not quiver.graph.nodes[n]["data"].is_flavor
                            and getattr(
                                quiver.graph.nodes[n]["data"], "algebra", "U"
                            )
                            == "U"
                        ):
                            eval_refined_set.add(n)

        combined_z_sub = {
            z_u: rep_sub_map.get(rep_sym, rep_sym)
            for z_u, rep_sym in global_z_map.items()
            if z_u != rep_sub_map.get(rep_sym, rep_sym)
        }
        for rep_sym, val in rep_sub_map.items():
            combined_z_sub.setdefault(rep_sym, val)
        for orbit in global_orbits:
            orb_heads = [u for u in orbit if u in hl_head_ranks_avg]
            if not orb_heads:
                continue
            r_c_orb = hl_head_ranks_avg[orb_heads[0]]
            if r_c_orb <= 0:
                continue
            rep_u = min(orbit)
            orb_is_ref = any(u in hl_ortho_heads_avg for u in orb_heads)
            for u in orbit:
                for c_idx in range(r_c_orb):
                    sym_u = sp.Symbol(
                        _hl_fugacity_symbol_name(u, c_idx, r_c_orb),
                        positive=True,
                    )
                    if not orb_is_ref:
                        combined_z_sub[sym_u] = sp.Integer(1)
                    else:
                        sym_rep = sp.Symbol(
                            _hl_fugacity_symbol_name(rep_u, c_idx, r_c_orb),
                            positive=True,
                        )
                        if sym_u != sym_rep:
                            combined_z_sub[sym_u] = sym_rep

    cycle_par_by_key = _solve_bdg_wreathing_parities(quiver, group, nodes)

    # Partition Gamma into stabilizer-verified Gamma-conjugacy classes
    cc_check = set(_charge_conj_nodes) if _charge_conj_nodes else set()
    shift_check: set[int] | None = None
    if half_integer is not False and half_integer is not None:
        shift_check = _resolve_half_integer_coset(
            quiver, half_integer, cc_nodes=cc_check
        )

    perm_dicts: list[dict[int, int]] = []
    perm_keys: list[tuple[int, ...]] = []
    for g in group:
        pm = {u: u for u in nodes}
        for cyc in g:
            clen = len(cyc)
            if clen > 1:
                for k_c in range(clen):
                    pm[cyc[k_c]] = cyc[(k_c + 1) % clen]
        perm_dicts.append(pm)
        perm_keys.append(tuple(pm[u] for u in nodes))

    valid_conj_maps: list[dict[int, int]] = []
    has_int_dec = isinstance(decoupling_node, int) and not isinstance(
        decoupling_node, bool
    )
    active_ref_avg = refined_set | hl_ortho_heads_avg
    for pm in perm_dicts:
        if (
            has_int_dec
            and pm.get(decoupling_node, decoupling_node) != decoupling_node
        ):
            continue
        if isinstance(max_flux, dict) and any(
            max_flux.get(pm[u]) != max_flux.get(u) for u in nodes
        ):
            continue
        if cc_check and any(
            (pm[u] in cc_check) != (u in cc_check) for u in nodes
        ):
            continue
        if _flavor_refs and any(
            _flavor_refs.get(pm[u], 0) != _flavor_refs.get(u, 0) for u in nodes
        ):
            continue
        if shift_check is not None and any(
            (pm[u] in shift_check) != (u in shift_check) for u in nodes
        ):
            continue
        if coset_map is not None and any(
            coset_map.get(pm[u], 0) != coset_map.get(u, 0) for u in nodes
        ):
            continue
        if is_refined and any(
            (pm[u] in active_ref_avg) != (u in active_ref_avg) for u in nodes
        ):
            continue
        valid_conj_maps.append(pm)

    key_to_indices: dict[tuple[int, ...], list[int]] = {}
    for idx_g, pk in enumerate(perm_keys):
        key_to_indices.setdefault(pk, []).append(idx_g)

    assigned = [False] * len(group)
    conj_classes: list[tuple[Sequence[Sequence[int]], int]] = []
    for idx_g in range(len(group)):
        if assigned[idx_g]:
            continue
        cls_indices: list[int] = []
        bfs_q = [idx_g]
        seen_keys = {perm_keys[idx_g]}
        for dup_idx in key_to_indices[perm_keys[idx_g]]:
            assigned[dup_idx] = True
            cls_indices.append(dup_idx)
        while bfs_q:
            cur_i = bfs_q.pop()
            p_cur = perm_dicts[cur_i]
            for p_h in valid_conj_maps:
                conj_pm = {p_h[u]: p_h[p_cur[u]] for u in nodes}
                ckey = tuple(conj_pm[u] for u in nodes)
                if ckey not in seen_keys and ckey in key_to_indices:
                    seen_keys.add(ckey)
                    nbr_indices = key_to_indices[ckey]
                    for n_i in nbr_indices:
                        if not assigned[n_i]:
                            assigned[n_i] = True
                            cls_indices.append(n_i)
                    bfs_q.append(nbr_indices[0])
        conj_classes.append((group[idx_g], len(cls_indices)))

    import multiprocessing as mp

    def _eval_weighted_terms(
        weighted_elems: Sequence[tuple[Sequence[Sequence[int]], int]],
    ) -> list[int] | sp.Expr:
        """Evaluate and sum multiplicity-weighted twisted group terms.

        Args:
            weighted_elems: Sequence of `(element, multiplicity)` pairs.

        Returns:
            list[int] | sp.Expr: Weighted sum of twisted Hilbert series.
        """
        disable_bar = (
            len(weighted_elems) <= 1
            or mp.current_process().name != "MainProcess"
        )
        acc_series: Any = None
        for g_elem, mult in tqdm(
            weighted_elems,
            desc="Evaluating group elements",
            disable=disable_bar,
        ):
            pm_g = {u: u for u in nodes}
            for cyc in g_elem:
                clen = len(cyc)
                if clen > 1:
                    for k_c in range(clen):
                        pm_g[cyc[k_c]] = cyc[(k_c + 1) % clen]
            g_key = tuple(pm_g[u] for u in nodes)
            res = _evaluate_hs_twisted_element(
                quiver,
                g_elem,
                max_flux,
                order,
                decoupling_node,
                False if is_refined else as_list,
                max_mem_gb,
                dp_width_threshold,
                dp_state_threshold,
                num_cpus,
                force_dfs,
                eval_refined_set if is_refined else False,
                half_integer,
                double_charge,
                flux_scale=flux_scale,
                coset_map=coset_map,
                ungauge_mode=ungauge_mode,
                method=method,
                _charge_conj_nodes=_charge_conj_nodes,
                _flavor_refs=_flavor_refs,
                _cycle_parity_override=cycle_par_by_key.get(g_key),
                _skip_z_decoupling=is_refined,
            )
            if is_refined and combined_z_sub and hasattr(res, "free_symbols"):
                free_s = res.free_symbols
                act_sub = {
                    k: v for k, v in combined_z_sub.items() if k in free_s
                }
                if act_sub:
                    res = res.xreplace(act_sub)
            if acc_series is None:
                if is_refined or not as_list:
                    acc_series = res if mult == 1 else sp.Integer(mult) * res
                else:
                    acc_series = [mult * c for c in res]
            else:
                if is_refined or not as_list:
                    acc_series += res if mult == 1 else sp.Integer(mult) * res
                else:
                    if len(res) > len(acc_series):
                        acc_series.extend([0] * (len(res) - len(acc_series)))
                    for i in range(len(res)):
                        acc_series[i] += mult * res[i]
        return acc_series

    total_series = _eval_weighted_terms(conj_classes)
    used_grouping = len(conj_classes) < len(group)

    if is_refined or not as_list:
        if len(group) == 1:
            return total_series
        avg_expr = sp.expand(total_series / len(group))
        if (
            is_refined
            and used_grouping
            and not cc_check
            and not _flavor_refs
            and any(
                not term.as_coeff_Mul()[0].is_integer
                for term in sp.Add.make_args(avg_expr)
            )
        ):
            # Fallback guaranteeing zero fractional character coefficients
            full_total = _eval_weighted_terms([(g_el, 1) for g_el in group])
            return sp.expand(full_total / len(group))
        return avg_expr
    else:
        if (
            used_grouping
            and not cc_check
            and not _flavor_refs
            and any(c % len(group) != 0 for c in total_series)
        ):
            full_total = _eval_weighted_terms([(g_el, 1) for g_el in group])
            return [c // len(group) for c in full_total]
        return [c // len(group) for c in total_series]


def _evaluate_hs_twisted_element(
    quiver: Quiver,
    element: Sequence[Sequence[int]],
    max_flux: int | dict[int, int] | None,
    order: int | float,
    decoupling_node: int | bool | Sequence[int] | set[int] | None = None,
    as_list: bool = True,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    refined: bool | Sequence[int] | set[int] = False,
    half_integer: (
        bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool]
    ) = False,
    double_charge: bool = False,
    is_branch_eval: bool = False,
    cut_cycle_nodes: Sequence[int] | None = None,
    *,
    flux_scale: int = 1,
    coset_map: Mapping[int, int] | None = None,
    ungauge_mode: str = "standard",
    method: str = "auto",
    _nbr_parity_sector: dict[int, int] | None = None,
    _charge_conj_nodes: set[int] | None = None,
    _flavor_refs: dict[int, int] | None = None,
    _cv_shifts: np.ndarray | None = None,
    _branch_offset: int | None = None,
    _cycle_parity_override: dict[frozenset[int], int] | None = None,
    _skip_z_decoupling: bool = False,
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
        decoupling_node (int | bool | Sequence[int] | set[int] | None): Node
            index, collection of node indices, or flag for decoupling overall
            `U(1)` factors. Defaults to `None`.
        as_list (bool): If True, returns unrefined series coefficients as a
            list. Defaults to True.
        max_mem_gb (float): Memory cap in gigabytes for DP state tables and DFS
            workspaces (`0.0` disables the hard cap while retaining a `3.5 GB`
            soft DP-to-DFS fallback ceiling). Defaults to `0.0`.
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
        flux_scale (int): Positive integer magnetic flux denominator `k >= 1`
            for fractional `Z_k` cosets. Defaults to `1`.
        coset_map (Mapping[int, int] | None): Per-node `Z_k` coset residue map
            `{u: r_u}` (`0 <= r_u < flux_scale`). Defaults to `None`.
        ungauge_mode (str): Overall `U(1)` gauge-fixing convention, either
            `'standard'` or `'fixed-charge'`. Defaults to `'standard'`.
        method (str): Evaluation strategy (`'auto'`, `'monopole'`, or
            `'hall_littlewood'`). Defaults to `'auto'`.
        _nbr_parity_sector (dict[int, int] | None, optional): Internal parity
            sector assignment for neighbors of disconnected orthogonal nodes.
            Defaults to `None`.
        _charge_conj_nodes (set[int] | None, optional): Internal active
            charge-conjugation node set. Defaults to `None`.
        _flavor_refs (dict[int, int] | None, optional): Internal `Z_2`
            flavor-reflection parity code map. Defaults to `None`.
        _cv_shifts (np.ndarray | None, optional): Precomputed cut-cycle local
            dimension shifts. Defaults to `None`.
        _branch_offset (int | None, optional): Shared zero-degree index offset
            for cut-cycle branch arrays. Defaults to `None`.
        _cycle_parity_override (dict[frozenset[int], int] | None, optional):
            Precomputed BDG chiral-ring parity bit (`0` or `1`) per unitary
            `g`-cycle `frozenset(cyc)`. Defaults to `None`.
        _skip_z_decoupling (bool, optional): Internal flag to emit raw `z_u`
            monomials without eliminating `z_{dec}` inside this call so caller
            orbit averaging can apply a single global fugacity substitution.
            Defaults to `False`.

    Returns:
        list[int] | sp.Expr | tuple[Any, ...]: Twisted Hilbert series
        coefficients, symbolic series, or branch evaluation tuple.

    Raises:
        ValueError: If an invalid cut-cycle configuration, invalid `method`,
            invalid `flux_scale`, or unsupported node attribute is encountered
            during twisted evaluation.
    """
    method = _validate_coulomb_method(method)
    if isinstance(flux_scale, bool) or not isinstance(
        flux_scale, (int, np.integer)
    ):
        raise TypeError(
            "flux_scale must be an integer >= 1, "
            f"got {type(flux_scale).__name__}."
        )
    if int(flux_scale) < 1:
        raise ValueError(f"flux_scale must be >= 1, got {flux_scale}.")
    ungauge_mode = (
        str(ungauge_mode or "standard").strip().lower().replace("_", "-")
    )
    if ungauge_mode not in ("standard", "fixed-charge"):
        raise ValueError(
            f"Unsupported ungauge_mode={ungauge_mode!r}. "
            "Expected 'standard' or 'fixed-charge'."
        )
    is_fixed_charge = ungauge_mode == "fixed-charge"
    cc_set = set(_charge_conj_nodes) if _charge_conj_nodes else set()
    fref_int_par, fref_shift_par = _compute_flavor_ref_parities(
        quiver, _flavor_refs
    )

    has_ortho_q = any(
        not getattr(quiver.graph.nodes[u]["data"], "is_flavor", False)
        and getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
        in ("SO", "USp")
        for u in quiver.graph.nodes()
    )
    req_tw, excl_tw, is_exp_tw = _resolve_requested_refined_nodes(
        quiver, refined
    )
    hl_plan_tw_early = _HLModeAPlan(None, {}, set(), set(), set(), {}, set())
    if not is_branch_eval and method != "monopole":
        tw_e_sh: set[int] | None = None
        tw_e_co: dict[int, int] | None = None
        tw_e_dis = False
        if coset_map is not None or int(flux_scale) > 1:
            t_sc = int(flux_scale)
            tw_e_co = {
                int(u_c): int(r_c) % t_sc
                for u_c, r_c in (coset_map or {}).items()
            }
            tw_e_sh = {
                u_g
                for u_g in quiver.graph.nodes()
                if not quiver.graph.nodes[u_g]["data"].is_flavor
                and t_sc % 2 == 0
                and tw_e_co.get(u_g, 0) == t_sc // 2
            }
        elif half_integer not in (False, None):
            try:
                tw_e_sh = _resolve_half_integer_coset(
                    quiver, half_integer, cc_nodes=cc_set
                )
            except ValueError:
                tw_e_dis = True
        tw_e_constr = {
            u_f
            for u_f in quiver.graph.nodes()
            if fref_int_par.get(u_f, 0) or fref_shift_par.get(u_f, 0)
        } | set(_nbr_parity_sector or {})
        cand_plan = _resolve_hl_mode_a_plan(
            quiver,
            method,
            refined,
            max_flux=max_flux,
            shift_mask=tw_e_sh,
            coset_map=tw_e_co,
            cc_nodes=cc_set,
            constrained_nodes=tw_e_constr,
            force_disabled=tw_e_dis,
        )
        if cand_plan.cv is not None and not any(
            cand_plan.cv in cyc and len(cyc) > 1 for cyc in element
        ):
            hl_plan_tw_early = cand_plan

    quality = "Good"
    if not is_branch_eval and not isinstance(max_flux, int):
        try:
            quality = quiver.classify_quiver()
        except AttributeError:
            # Lightweight mock/partial graph objects without classify_quiver()
            quality = "Good"
    max_flux_map = _resolve_per_node_max_flux(
        quiver, order, max_flux, quality, ungauge_mode=ungauge_mode
    )
    if (
        hl_plan_tw_early.cv is not None
        and any(
            sp_b.is_bad or sp_b.family != "SU"
            for sp_b in hl_plan_tw_early.specs_by_branch.values()
        )
        and (
            max_flux is None
            or (
                isinstance(max_flux, dict)
                and hl_plan_tw_early.cv not in max_flux
            )
        )
    ):
        ugly_tw_mf = _resolve_per_node_max_flux(
            quiver, order, None, "Ugly", ungauge_mode=ungauge_mode
        ).get(hl_plan_tw_early.cv, 0)
        max_flux_map[hl_plan_tw_early.cv] = max(
            max_flux_map.get(hl_plan_tw_early.cv, 0), ugly_tw_mf
        )

    if isinstance(refined, set) and is_branch_eval:
        refined_set = _resolve_refined_set(quiver, refined)
        is_refined = True
        pack_set = set(refined_set)
    elif has_ortho_q:
        refined_set = set()
        is_refined = False
        pack_set = set()
        if not is_branch_eval and bool(req_tw) and method != "monopole":
            as_list = False
    else:
        refined_set = _resolve_refined_set(quiver, refined)
        is_refined = len(refined_set) > 0
        pack_set = set(refined_set)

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

    basis_tw, _ = (
        _get_abelian_matter_kernel(quiver) if not is_branch_eval else ([], [])
    )
    dec_comps_tw = [
        sorted(u for u, v in b.items() if v != 0) for b in basis_tw
    ]
    if decoupling_node is None:
        decoupling_node = bool(dec_comps_tw)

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
        deleg_refined: Any = (
            (req_tw if len(req_tw) > 0 else False)
            if has_ortho_q
            else (refined_set if is_refined else False)
        )
        return _evaluate_hs_coulomb(
            quiver,
            max_flux=max_flux,
            order=order,
            decoupling_node=decoupling_node,
            as_list=as_list,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            dp_width_threshold=dp_width_threshold,
            dp_state_threshold=dp_state_threshold,
            num_cpus=num_cpus,
            force_dfs=force_dfs,
            refined=deleg_refined,
            half_integer=half_integer,
            flux_scale=flux_scale,
            coset_map=coset_map,
            warn=False,
            ungauge_mode=ungauge_mode,
            method=method,
            _charge_conj_nodes=cc_set,
            _flavor_refs=_flavor_refs,
            _skip_z_decoupling=_skip_z_decoupling,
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
    for he in _get_quiver_hyperedges(quiver):
        he_g = [u_a for u_a in he.get("nodes", ()) if u_a in node_to_cycle]
        for idx_a in range(len(he_g)):
            for idx_b in range(idx_a + 1, len(he_g)):
                cu = node_to_cycle[he_g[idx_a]]
                cv = node_to_cycle[he_g[idx_b]]
                if cu != cv:
                    cycle_graph.add_edge(cu, cv)

    if num_cycles > 1:
        cut_cycle_idx = None
        if is_branch_eval and cut_cycle_nodes is not None:
            for i, cyc in enumerate(cycles):
                if any(u in cut_cycle_nodes for u in cyc):
                    cut_cycle_idx = i
                    break
        elif not is_branch_eval:
            early_cvs = list(nx.articulation_points(cycle_graph))
            if (
                hl_plan_tw_early.cv is not None
                and bool(hl_plan_tw_early.specs_by_branch)
                and hl_plan_tw_early.cv in node_to_cycle
                and node_to_cycle[hl_plan_tw_early.cv] not in early_cvs
            ):
                early_cvs.append(node_to_cycle[hl_plan_tw_early.cv])
            best_score_early = (-1, -1, -float("inf"))
            for cv_c in early_cvs:
                cg_c = cycle_graph.copy()
                cg_c.remove_node(cv_c)
                comps_c = list(nx.connected_components(cg_c))
                is_hl_piv_c = int(
                    hl_plan_tw_early.cv is not None
                    and bool(hl_plan_tw_early.specs_by_branch)
                    and len(cycles[cv_c]) == 1
                    and cycles[cv_c][0] == hl_plan_tw_early.cv
                )
                score_c = (
                    is_hl_piv_c,
                    len(comps_c),
                    -max(len(c) for c in comps_c),
                )
                if score_c > best_score_early:
                    best_score_early = score_c
                    cut_cycle_idx = cv_c
            if (
                cut_cycle_idx is None
                and isinstance(decoupling_node, int)
                and not isinstance(decoupling_node, bool)
            ):
                for i, cyc in enumerate(cycles):
                    if decoupling_node in cyc:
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
        for he in _get_quiver_hyperedges(quiver):
            he_g = [u_a for u_a in he.get("nodes", ()) if u_a in node_to_cycle]
            for idx_a in range(len(he_g)):
                for idx_b in range(idx_a + 1, len(he_g)):
                    cu = node_to_cycle[he_g[idx_a]]
                    cv = node_to_cycle[he_g[idx_b]]
                    if cu != cv:
                        new_cycle_graph.add_edge(cu, cv)
        cycle_graph = new_cycle_graph

    g_map_all: dict[int, int] = {u_all: u_all for u_all in quiver.graph.nodes()}
    for cycle in element:
        for idx_c in range(len(cycle)):
            g_map_all[cycle[idx_c]] = cycle[(idx_c + 1) % len(cycle)]

    fix_cycles: list[tuple[int, int]] = []
    twisted_det_coeffs: list[int] | None = None
    if isinstance(decoupling_node, (int, np.integer)) and not isinstance(
        decoupling_node, bool
    ):
        dn_i = int(decoupling_node)
        for idx, cyc_test in enumerate(cycles):
            if dn_i in cyc_test:
                fix_cycles = [(idx, 1)]
                break
    elif isinstance(decoupling_node, (list, tuple, set, frozenset)):
        dn_set_tw = {int(x) for x in decoupling_node}
        comp_sets_tw = [set(c) for c in dec_comps_tw]
        has_overlap_tw = any(
            bool(comp_sets_tw[i_a] & comp_sets_tw[i_b])
            for i_a in range(len(comp_sets_tw))
            for i_b in range(i_a + 1, len(comp_sets_tw))
        )
        if has_overlap_tw and basis_tw:
            inv_pivs, det_q = _compute_twisted_abelian_kernel_action(
                quiver,
                basis_tw,
                g_map_all,
                cc_set,
                cycles,
                forbid_cc_cycles=True,
            )
            fix_cycles = [(c_p, 0) for c_p in inv_pivs]
            twisted_det_coeffs = det_q
        else:
            used_comp_orbs: set[frozenset[int]] = set()
            for idx, cyc_test in enumerate(cycles):
                if any(u_c in dn_set_tw for u_c in cyc_test):
                    hit_comps = [
                        i_c
                        for i_c, c_s in enumerate(comp_sets_tw)
                        if any(u_c in c_s for u_c in cyc_test)
                    ]
                    if hit_comps:
                        orb_key = frozenset(hit_comps)
                        if orb_key in used_comp_orbs:
                            continue
                        used_comp_orbs.add(orb_key)
                        fix_cycles.append((idx, len(hit_comps)))
                    else:
                        fix_cycles.append((idx, 1))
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

        if len(dec_comps_tw) <= 1:
            target_pool = (
                set(dec_comps_tw[0])
                if len(dec_comps_tw) == 1
                else set(gauge_nodes)
            )
            _, signed_lac_tw, _ = _compute_gauge_lacing_ratios(quiver)
            prim_u_pool = {
                u
                for u in target_pool
                if getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
                and abs(signed_lac_tw.get(u, 1)) == 1
            }
            if not prim_u_pool:
                prim_u_pool = {
                    u
                    for u in target_pool
                    if getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
                    == "U"
                }
            eligible_cyc_idxs = [
                idx
                for idx, cyc_test in enumerate(cycles)
                if set(cyc_test).issubset(prim_u_pool)
            ]
            c_fix_1 = -1
            if best_cv_idx is not None and best_cv_idx in eligible_cyc_idxs:
                c_fix_1 = best_cv_idx
            else:
                one_cycs = [
                    idx for idx in eligible_cyc_idxs if len(cycles[idx]) == 1
                ]
                if one_cycs:
                    rank1_cycs = [
                        idx
                        for idx in one_cycs
                        if quiver.graph.nodes[cycles[idx][0]]["data"].rank == 1
                    ]
                    c_fix_1 = rank1_cycs[0] if rank1_cycs else one_cycs[0]
                elif eligible_cyc_idxs:
                    c_fix_1 = min(
                        eligible_cyc_idxs, key=lambda idx: len(cycles[idx])
                    )
            if c_fix_1 != -1:
                fix_cycles = [(c_fix_1, 1)]
        else:
            comp_sets_tw = [set(c) for c in dec_comps_tw]
            has_overlap_tw = any(
                bool(comp_sets_tw[i_a] & comp_sets_tw[i_b])
                for i_a in range(len(comp_sets_tw))
                for i_b in range(i_a + 1, len(comp_sets_tw))
            )
            if has_overlap_tw and basis_tw:
                inv_pivs, det_q = _compute_twisted_abelian_kernel_action(
                    quiver,
                    basis_tw,
                    g_map_all,
                    cc_set,
                    cycles,
                    prefer_cycle_idx=(
                        best_cv_idx if best_cv_idx is not None else -1
                    ),
                    forbid_cc_cycles=True,
                )
                fix_cycles = [(c_p, 0) for c_p in inv_pivs]
                twisted_det_coeffs = det_q
            else:
                per_comp_cands = set(
                    _select_decoupling_nodes_per_component(quiver)
                )
                visited_tw: set[int] = set()
                for c_i in range(len(comp_sets_tw)):
                    if c_idx_skip := (c_i in visited_tw):
                        _ = c_idx_skip
                        continue
                    orb_c = [c_i]
                    visited_tw.add(c_i)
                    cur_ci = c_i
                    while True:
                        img_u = g_map_all[min(comp_sets_tw[cur_ci])]
                        nxt_ci = -1
                        for o_i, o_s in enumerate(comp_sets_tw):
                            if img_u in o_s:
                                nxt_ci = o_i
                                break
                        if nxt_ci == -1 or nxt_ci in visited_tw:
                            break
                        visited_tw.add(nxt_ci)
                        orb_c.append(nxt_ci)
                        cur_ci = nxt_ci
                    l_comp = len(orb_c)
                    orb_u_set: set[int] = set().union(
                        *(comp_sets_tw[k_i] for k_i in orb_c)
                    )
                    chosen_cyc = -1
                    if (
                        best_cv_idx is not None
                        and set(cycles[best_cv_idx]).issubset(orb_u_set)
                        and any(
                            u_x in per_comp_cands
                            for u_x in cycles[best_cv_idx]
                        )
                    ):
                        chosen_cyc = best_cv_idx
                    if chosen_cyc == -1:
                        for idx, cyc_test in enumerate(cycles):
                            if (
                                set(cyc_test).issubset(orb_u_set)
                                and len(cyc_test) == l_comp
                                and quiver.graph.nodes[cyc_test[0]][
                                    "data"
                                ].rank
                                == 1
                                and getattr(
                                    quiver.graph.nodes[cyc_test[0]]["data"],
                                    "algebra",
                                    "U",
                                )
                                == "U"
                            ):
                                chosen_cyc = idx
                                break
                    if chosen_cyc == -1:
                        for idx, cyc_test in enumerate(cycles):
                            if set(cyc_test).issubset(orb_u_set) and any(
                                u_x in per_comp_cands for u_x in cyc_test
                            ):
                                chosen_cyc = idx
                                break
                    if chosen_cyc == -1:
                        for idx, cyc_test in enumerate(cycles):
                            if set(cyc_test).issubset(orb_u_set):
                                chosen_cyc = idx
                                break
                    if chosen_cyc != -1:
                        fix_cycles.append((chosen_cyc, l_comp))

    fix_cycle_set = {c_i for c_i, _ in fix_cycles}
    cycle_to_fix = fix_cycles[0][0] if len(fix_cycles) == 1 else -1

    if is_refined and not is_branch_eval and fix_cycles:
        for c_fix_i, _ in fix_cycles:
            if 0 <= c_fix_i < num_cycles:
                for u_dec in cycles[c_fix_i]:
                    if (
                        not quiver.graph.nodes[u_dec]["data"].is_flavor
                        and getattr(
                            quiver.graph.nodes[u_dec]["data"], "algebra", "U"
                        )
                        == "U"
                    ):
                        pack_set.add(u_dec)

    if coset_map is not None or int(flux_scale) > 1:
        eff_scale = int(flux_scale)
        eff_coset = {
            int(u_c): int(r_c) % eff_scale
            for u_c, r_c in (coset_map or {}).items()
        }
        shift_mask = {
            u_g
            for u_g in gauge_nodes
            if eff_scale % 2 == 0 and eff_coset.get(u_g, 0) == eff_scale // 2
        }
        is_doubled = eff_scale > 1
    else:
        if is_branch_eval and isinstance(half_integer, frozenset):
            shift_mask = set(half_integer)
            is_doubled = True
        elif half_integer is False or half_integer is None:
            shift_mask = set()
            is_doubled = False
        else:
            shift_mask = _resolve_half_integer_coset(
                quiver, half_integer, cc_nodes=cc_set
            )
            is_doubled = len(shift_mask) > 0
            if not is_branch_eval and not is_doubled:
                if not is_refined and as_list:
                    return [0] * (order_2x + 1)
                return sp.Integer(0)
        eff_scale = 2 if is_doubled else 1
        eff_coset = dict.fromkeys(shift_mask, 1) if is_doubled else {}

    if any(len({eff_coset.get(u_c, 0) for u_c in cyc}) > 1 for cyc in cycles):
        if is_branch_eval:
            return [], np.empty(0, dtype=object)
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
        if (eff_scale > 1 and not is_branch_eval)
        else 0
    )
    pin_div = 1 << num_shifted_pin

    tw_parity_gauge_nodes = (
        [
            u_g
            for u_g in gauge_nodes
            if u_g not in hl_plan_tw_early.collapsed_interior_nodes
        ]
        if (not is_branch_eval and hl_plan_tw_early.collapsed_interior_nodes)
        else gauge_nodes
    )
    (
        odd_ortho_nbrs,
        parity_nbr_nodes,
        const_ortho_eta,
    ) = _resolve_ortho_parity_coupling_full(
        quiver, tw_parity_gauge_nodes, shift_mask, cc_nodes=cc_set
    )
    if not is_branch_eval and _nbr_parity_sector is None and parity_nbr_nodes:
        parity_cycles = sorted({node_to_cycle[v] for v in parity_nbr_nodes})
        sector_results = [
            _evaluate_hs_twisted_element(
                quiver,
                element,
                max_flux,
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
                flux_scale=eff_scale,
                coset_map=eff_coset if eff_scale > 1 else coset_map,
                ungauge_mode=ungauge_mode,
                method=method,
                _nbr_parity_sector={
                    u_c: bit
                    for cyc_idx, bit in zip(
                        parity_cycles, sector_bits, strict=False
                    )
                    for u_c in cycles[cyc_idx]
                },
                _charge_conj_nodes=cc_set,
                _flavor_refs=_flavor_refs,
                _cycle_parity_override=_cycle_parity_override,
                _skip_z_decoupling=_skip_z_decoupling,
            )
            for sector_bits in itertools.product(
                (0, 1), repeat=len(parity_cycles)
            )
        ]
        if isinstance(sector_results[0], list):
            return [sum(vals) for vals in zip(*sector_results, strict=False)]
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
        gf_u = (
            "O+"
            if (
                u_node in cc_set
                and getattr(nd_u, "algebra", "U") in ("SO", "O")
            )
            else getattr(nd_u, "global_form", None)
        )
        if gf_u not in _DISCONNECTED_ORTHO_FORMS:
            return 0
        n_u_val = getattr(nd_u, "N", 2 * nd_u.rank)
        nbr_eta = (
            const_ortho_eta.get(u_node, 0)
            + sum(
                active_sector.get(v_nb, 0)
                for v_nb in odd_ortho_nbrs.get(u_node, ())
            )
        ) % 2
        if n_u_val == 1:
            return 0 if gf_u in ("O-", "Pin-") else nbr_eta
        self_eta = (
            _flux_int_sum(
                m_flux,
                flux_scale=eff_scale,
                flux_residue=eff_coset.get(u_node, 0),
            )
            % 2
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
        if eff_scale * mf_cyc >= (1 << 30):
            raise ValueError(
                f"Scaled magnetic flux bound {eff_scale * mf_cyc} "
                "exceeds int32 limit (2**30)."
            )
        n_val = getattr(node_u, "N", 2 * rank) if algebra == "SO" else None
        r_cyc = eff_coset.get(u, 0)
        u_in_cc = any(u_c in cc_set for u_c in cyc)
        is_fix_cyc = i in fix_cycle_set and (
            not is_branch_eval
            or (
                cut_cycle_nodes is not None and set(cyc) == set(cut_cycle_nodes)
            )
        )
        eff_gf = (
            "O+"
            if (u_in_cc and algebra in ("SO", "O"))
            else getattr(node_u, "global_form", None)
        )
        f_list = _generate_weyl_chamber_fluxes(
            algebra,
            flux_len,
            mf_cyc,
            n_val=n_val,
            fix_last_zero=(
                (
                    is_fix_cyc
                    and not is_fixed_charge
                    and not (u_in_cc and algebra == "U")
                )
                or (
                    u_in_cc and algebra in ("SO", "O") and (n_val or 0) % 2 == 0
                )
            ),
            fix_any_zero=(
                is_fix_cyc
                and is_fixed_charge
                and not (u_in_cc and algebra == "U")
            ),
            global_form=eff_gf,
            flux_scale=eff_scale,
            flux_residue=r_cyc,
        )
        if u_in_cc and algebra in ("U", "SU"):
            f_list = [
                m
                for m in f_list
                if all(m[a] == -m[flux_len - 1 - a] for a in range(flux_len))
            ]
        if u in active_sector:
            target_p = active_sector[u]
            f_list = [
                m
                for m in f_list
                if _flux_int_sum(m, flux_scale=eff_scale, flux_residue=r_cyc)
                % 2
                == target_p
            ]
        flux_lists.append(f_list)

    self_dual_algs = ("SO", "USp", "G2", "F4", "E7", "E8")
    multi_hyperedges = [
        he
        for he in _get_quiver_hyperedges(quiver)
        if len([u_a for u_a in he.get("nodes", ()) if u_a in node_to_cycle])
        >= 2
    ]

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
    if is_branch_eval and cut_cycle_nodes is not None:
        for idx_c, cyc in enumerate(cycles):
            if set(cyc) == set(cut_cycle_nodes):
                keep_idx = idx_c
                break
    keep_node_flux = keep_idx

    max_cv_shift = 0
    cv_shifts: np.ndarray | None = None
    if is_branch_eval and keep_idx != -1:
        if _cv_shifts is not None and len(_cv_shifts) == len(
            flux_lists[keep_idx]
        ):
            cv_shifts = np.asarray(_cv_shifts, dtype=np.int64)
            if len(cv_shifts) > 0:
                max_cv_shift = max(0, int(np.max(cv_shifts)))
        else:
            nf_keep = len(flux_lists[keep_idx])
            cv_shifts = np.zeros(nf_keep, dtype=np.int64)
            for f_k, m_cv in enumerate(flux_lists[keep_idx]):
                d2_cv = sum(
                    local_monopole_dim_2x(quiver, u_cv, m_cv, flavor_map)
                    for u_cv in cycles[keep_idx]
                )
                if eff_scale > 1:
                    if d2_cv % eff_scale != 0:
                        raise ValueError(
                            f"Half-integer magnetic flux on cut cycle "
                            f"{cycles[keep_idx]} produces quarter-integer "
                            "local conformal dimension."
                            if eff_scale == 2
                            else f"Fractional magnetic flux on cut cycle "
                            f"{cycles[keep_idx]} produces non-half-integer "
                            "local conformal dimension."
                        )
                    d2_cv //= eff_scale
                cv_shifts[f_k] = max(0, int(-d2_cv))
                if -d2_cv > max_cv_shift:
                    max_cv_shift = int(-d2_cv)

    offset = (
        int(_branch_offset)
        if _branch_offset is not None
        else int(max(400, 10 * order_2x, max_cv_shift + 4))
    )
    eff_order_2x = order_2x + max_cv_shift

    num_fluxes = np.zeros(num_cycles, dtype=np.int32)
    flux_arr = np.zeros(
        (num_cycles, max_fluxes_per_node, max_rank), dtype=np.int32
    )
    dim2_arr = np.full(
        (num_cycles, max_fluxes_per_node), _PRUNED_DIM2_SENTINEL, dtype=np.int64
    )
    cycle_lengths = np.zeros(num_cycles, dtype=np.int64)
    cut_weights = np.zeros(num_cycles, dtype=np.int64)

    g_map = dict(g_map_all)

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

    for he_cw in _get_quiver_hyperedges(quiver):
        mult_he = int(he_cw.get("multiplicity", 1))
        if mult_he <= 0:
            continue
        ns_he = list(he_cw.get("nodes", ()))
        qs_he = [int(q_x) for q_x in he_cw.get("charges", (1,) * len(ns_he))]
        rs_he = list(he_cw.get("reps", ("fundamental",) * len(ns_he)))
        orig_legs = sorted(
            (u_l, abs(q_l), str(r_l))
            for u_l, q_l, r_l in zip(ns_he, qs_he, rs_he, strict=False)
        )
        mapped_legs = sorted(
            (g_map.get(u_l, u_l), abs(q_l), str(r_l))
            for u_l, q_l, r_l in zip(ns_he, qs_he, rs_he, strict=False)
        )
        if orig_legs != mapped_legs:
            continue
        spec_f_dim = 1
        seen_f_orbs: set[int] = set()
        for k_f, u_f in enumerate(ns_he):
            if u_f in seen_f_orbs or u_f not in quiver.graph:
                continue
            nd_f = quiver.graph.nodes[u_f]["data"]
            if getattr(nd_f, "is_flavor", False):
                cur_f = u_f
                while cur_f not in seen_f_orbs:
                    seen_f_orbs.add(cur_f)
                    cur_f = g_map.get(cur_f, cur_f)
                d_f, _, _ = _node_rep_dim_and_index(nd_f, rs_he[k_f])
                spec_f_dim *= max(1, int(d_f))
        for idx_a in range(len(ns_he)):
            u_a = ns_he[idx_a]
            if u_a not in node_to_cycle:
                continue
            for idx_b in range(idx_a + 1, len(ns_he)):
                u_b = ns_he[idx_b]
                if (
                    u_b in node_to_cycle
                    and g_map[u_a] == u_b
                    and g_map[u_b] == u_a
                    and abs(qs_he[idx_a]) == abs(qs_he[idx_b])
                    and rs_he[idx_a] in ("fundamental", "antifundamental")
                ):
                    cut_weights[node_to_cycle[u_a]] += (
                        mult_he * spec_f_dim * abs(qs_he[idx_a])
                    )

    if _cycle_parity_override is not None:
        for i_cyc, cyc_nodes in enumerate(cycles):
            alg_cyc = getattr(
                quiver.graph.nodes[cyc_nodes[0]]["data"], "algebra", "U"
            )
            if alg_cyc in ("U", "SU"):
                cut_weights[i_cyc] = int(
                    _cycle_parity_override.get(frozenset(cyc_nodes), 0)
                )

    inter_cycle_hyperedges = [
        he
        for he in multi_hyperedges
        if len(
            {
                node_to_cycle[u_a]
                for u_a in he.get("nodes", ())
                if u_a in node_to_cycle
            }
        )
        >= 2
    ]

    for i, cyc in enumerate(cycles):
        u_rep = cyc[0]
        cyc_len = len(cyc)
        cycle_lengths[i] = cyc_len
        node_rep = quiver.graph.nodes[u_rep]["data"]
        alg_rep = getattr(node_rep, "algebra", "U")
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
        internal_hyperedges = [
            he
            for he in multi_hyperedges
            if {
                u_a for u_a in he.get("nodes", ()) if u_a in node_to_cycle
            }.issubset(set(cyc))
        ]

        gf_rep_row = getattr(node_rep, "global_form", None)
        use_scaled_rep = gf_rep_row == "Ad" and alg_rep in ("E6", "E7")
        det_rep = (
            3
            if (use_scaled_rep and alg_rep == "E6")
            else (2 if use_scaled_rep else 1)
        )
        for f_idx, m in enumerate(fl):
            w_row = (
                _exceptional_numba_flux_row(alg_rep, m, scaled=use_scaled_rep)
                if alg_rep in _EXCEPTIONAL_ALGEBRAS
                else m
            )
            flux_arr[i, f_idx, : len(w_row)] = w_row

            if (
                is_branch_eval
                and cut_cycle_nodes is not None
                and set(cyc) == set(cut_cycle_nodes)
            ):
                d2_l = 0
            else:
                d2_base = sum(
                    local_monopole_dim_2x(quiver, u, m, flavor_map) for u in cyc
                )
                edge_t_val = 1 if alg_rep in self_dual_algs else 0
                int_edge_dim = 0
                if internal_edges:
                    rank_rep = len(w_row)
                    for m_w, q_u, q_v in internal_edges:
                        q_u_eff = q_u // det_rep
                        q_v_eff = q_v // det_rep
                        edge_dim = 0
                        for a in range(rank_rep):
                            for b in range(rank_rep):
                                v1 = q_u_eff * w_row[a] - q_v_eff * w_row[b]
                                edge_dim += abs(v1)
                                if edge_t_val == 1:
                                    v2 = q_u_eff * w_row[a] + q_v_eff * w_row[b]
                                    edge_dim += abs(v2)
                        if edge_t_val == 1 and eps_rep == 1:
                            for a in range(rank_rep):
                                edge_dim += abs(q_u_eff * w_row[a]) + abs(
                                    q_v_eff * w_row[a]
                                )
                        int_edge_dim += m_w * edge_dim
                for he_int in internal_hyperedges:
                    he_m_2x = {
                        u_c: tuple(2 * int(x) for x in m) for u_c in cyc
                    }
                    int_edge_dim += _hyperedge_d2_contribution_2x(
                        he_int, he_m_2x, quiver, flavor_map
                    )

                d2_l = d2_base + int_edge_dim
                if eff_scale > 1:
                    if d2_l % eff_scale != 0:
                        raise ValueError(
                            f"Half-integer magnetic flux on cycle {cyc} "
                            "produces quarter-integer conformal dimension."
                            if eff_scale == 2
                            else f"Fractional magnetic flux on cycle {cyc} "
                            "produces non-half-integer conformal dimension."
                        )
                    d2_l //= eff_scale
            dim2_arr[i, f_idx] = d2_l

    edge_u_list: list[int] = []
    edge_v_list: list[int] = []
    edge_w_list: list[int] = []
    edge_t_list: list[int] = []
    edge_q_hi_tw: list[int] = []
    edge_q_lo_tw: list[int] = []
    force_py_tw = False
    for i, cyc_i in enumerate(cycles):
        for j, cyc_j in enumerate(cycles):
            if i < j:
                ch_weights: dict[tuple[int, int, int], int] = {}
                for u in cyc_i:
                    nd_u_c = quiver.graph.nodes[u]["data"]
                    alg_u_c = getattr(nd_u_c, "algebra", "U")
                    gf_u_c = getattr(nd_u_c, "global_form", None)
                    det_u_c = (
                        3
                        if (gf_u_c == "Ad" and alg_u_c == "E6")
                        else (2 if (gf_u_c == "Ad" and alg_u_c == "E7") else 1)
                    )
                    for v in cyc_j:
                        nd_v_c = quiver.graph.nodes[v]["data"]
                        alg_v_c = getattr(nd_v_c, "algebra", "U")
                        gf_v_c = getattr(nd_v_c, "global_form", None)
                        det_v_c = (
                            3
                            if (gf_v_c == "Ad" and alg_v_c == "E6")
                            else (
                                2 if (gf_v_c == "Ad" and alg_v_c == "E7") else 1
                            )
                        )
                        if quiver.graph.has_edge(u, v):
                            raw_w = quiver.graph.edges[u, v].get("weight", 1)
                            for m_w, q_u, q_v in _unpack_edge_channels(
                                raw_w, u, v, False, False
                            ):
                                if m_w <= 0:
                                    continue
                                q_hi_abs = abs(q_v) // det_v_c
                                q_lo_abs = abs(q_u) // det_u_c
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
                    mf_ij = max(
                        1,
                        max(max_flux_map.get(u_x, 0) for u_x in cyc_i),
                        max(max_flux_map.get(v_x, 0) for v_x in cyc_j),
                    ) * eff_scale
                    for (
                        q_hi_abs,
                        q_lo_abs,
                        s_flag,
                    ), weight in ch_weights.items():
                        sign_bit = (1 << 60) if s_flag == 1 else 0
                        if (
                            q_hi_abs >= (1 << 28)
                            or q_lo_abs >= (1 << 28)
                            or (
                                int(weight)
                                * max(q_hi_abs, q_lo_abs)
                                * max(1, max_rank)
                                * mf_ij
                                >= (1 << 60)
                            )
                        ):
                            force_py_tw = True
                            packed_t = int(t_mode)
                        else:
                            packed_t = (
                                int(t_mode)
                                | ((int(q_hi_abs) & 0xFFFFFFF) << 4)
                                | ((int(q_lo_abs) & 0xFFFFFFF) << 32)
                                | sign_bit
                            )
                        edge_u_list.append(i)
                        edge_v_list.append(j)
                        edge_w_list.append(weight)
                        edge_t_list.append(packed_t)
                        edge_q_hi_tw.append(int(q_hi_abs))
                        edge_q_lo_tw.append(
                            -int(q_lo_abs) if s_flag == 1 else int(q_lo_abs)
                        )

    edge_u = np.array(edge_u_list, dtype=np.int32)
    edge_v = np.array(edge_v_list, dtype=np.int32)
    edge_w = np.array(edge_w_list, dtype=np.int32)
    edge_t = np.array(edge_t_list, dtype=np.int64)

    if (
        num_cycles > 1
        and not is_branch_eval
        and not multi_hyperedges
        and not force_py_tw
        and len(fix_cycles) <= 1
        and twisted_det_coeffs is None
        and nx.is_connected(cycle_graph)
    ):
        cut_cycles_indices = list(nx.articulation_points(cycle_graph))
        if hl_plan_tw_early.cv is not None and bool(
            hl_plan_tw_early.specs_by_branch
        ):
            hl_piv_idx = next(
                (
                    i_c
                    for i_c, cyc in enumerate(cycles)
                    if len(cyc) == 1 and cyc[0] == hl_plan_tw_early.cv
                ),
                None,
            )
            if hl_piv_idx is not None and hl_piv_idx not in cut_cycles_indices:
                cut_cycles_indices.append(hl_piv_idx)
        if cut_cycles_indices:
            from mqtools.hilbert_series.utils.factorization import (
                _make_branch_subgraph,
            )

            best_cv_idx = None
            best_score = (-1, -1, -float("inf"))
            best_branches = []

            for cv_idx in cut_cycles_indices:
                cg_copy = cycle_graph.copy()
                cg_copy.remove_node(cv_idx)
                comps = list(nx.connected_components(cg_copy))

                max_comp_size = max(len(comp) for comp in comps)
                is_hl_piv = int(
                    hl_plan_tw_early.cv is not None
                    and bool(hl_plan_tw_early.specs_by_branch)
                    and len(cycles[cv_idx]) == 1
                    and cycles[cv_idx][0] == hl_plan_tw_early.cv
                )
                score = (is_hl_piv, len(comps), -max_comp_size)

                if score > best_score:
                    best_score = score
                    best_cv_idx = cv_idx
                    best_branches = [comp | {cv_idx} for comp in comps]

            if best_cv_idx is not None and cycle_to_fix in (-1, best_cv_idx):
                cut_nodes = tuple(cycles[best_cv_idx])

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

                active_orbits: list[tuple[list[set[int]], set[int]]] = []
                for orbit in orbits:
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
                    if len(branch_nodes) > 0:
                        active_orbits.append((orbit, branch_nodes))

                branch_dec_node = (
                    cycles[best_cv_idx][0]
                    if (
                        decoupling_node is not False
                        and decoupling_node is not None
                        and cycle_to_fix == best_cv_idx
                    )
                    else False
                )
                node_cycle_min = {
                    u_c: min(cyc) for cyc in cycles for u_c in cyc
                }
                hl_orbit_specs: dict[int, tuple[_HLTailSpec, int]] = {}
                hl_unitary_tail_nodes_tw: set[int] = set()
                hl_ortho_heads_tw: set[int] = set()
                hl_head_ranks_tw: dict[int, int] = {}
                if len(cut_nodes) == 1 and method != "monopole":
                    cv_tw = cut_nodes[0]
                    cv_nd_tw = quiver.graph.nodes[cv_tw]["data"]
                    cv_alg_tw = getattr(cv_nd_tw, "algebra", "U")
                    cv_ok_tw = getattr(
                        cv_nd_tw, "global_form", None
                    ) not in _DISCONNECTED_ORTHO_FORMS and not (
                        cv_tw in cc_set and cv_alg_tw in ("SO", "O")
                    )
                    if cv_ok_tw:
                        tw_constr = {
                            u_g
                            for u_g in gauge_nodes
                            if fref_int_par.get(u_g, 0)
                            or fref_shift_par.get(u_g, 0)
                        } | set(active_sector)
                        tw_coset_arg = (
                            eff_coset
                            if (eff_scale > 1 or coset_map is not None)
                            else None
                        )
                        b_dec_tw = (
                            [int(branch_dec_node)]
                            if (
                                isinstance(branch_dec_node, (int, np.integer))
                                and not isinstance(branch_dec_node, bool)
                                and int(branch_dec_node) != cv_tw
                            )
                            else None
                        )
                        for o_i, (orb_o, b_nodes_o) in enumerate(
                            active_orbits
                        ):
                            orig_comps = list(
                                nx.connected_components(
                                    quiver.graph.subgraph(b_nodes_o)
                                )
                            )
                            ell_o = len(orig_comps)
                            if ell_o < 1:
                                continue
                            orb_cycs = {
                                c_i
                                for br_o in orb_o
                                for c_i in br_o
                                if c_i != best_cv_idx
                            }
                            if any(
                                len(cycles[c_i]) != ell_o
                                or int(cut_weights[c_i]) != 0
                                or bool(
                                    _cycle_parity_override
                                    and _cycle_parity_override.get(
                                        frozenset(cycles[c_i]), 0
                                    )
                                    != 0
                                )
                                for c_i in orb_cycs
                            ):
                                continue
                            non_fl_b = [
                                u_b
                                for u_b in b_nodes_o
                                if not quiver.graph.nodes[u_b][
                                    "data"
                                ].is_flavor
                            ]
                            if not non_fl_b:
                                continue
                            min_u_b = min(non_fl_b)
                            comp_rep = next(
                                c_j for c_j in orig_comps if min_u_b in c_j
                            )
                            spec_rep = _recognize_hl_tail(
                                quiver,
                                set(comp_rep) | {cv_tw},
                                cv_tw,
                                shift_mask=(
                                    shift_mask if is_doubled else None
                                ),
                                coset_map=tw_coset_arg,
                                cc_nodes=cc_set,
                                constrained_nodes=tw_constr,
                                decoupling_nodes=b_dec_tw,
                            )
                            if spec_rep is None:
                                continue
                            if (
                                max_flux is not None
                                and method == "auto"
                                and not spec_rep.is_bad
                            ):
                                continue
                            if not _should_collapse_hl_tail(
                                spec_rep,
                                method,
                                is_refined=bool(req_tw),
                                omega_only=(refined == "w"),
                            ):
                                continue
                            all_specs_o: list[_HLTailSpec] = []
                            same_tail = True
                            sig_rep = (
                                spec_rep.family,
                                spec_rep.hl_algebra,
                                spec_rep.head_dim,
                                spec_rep.rho,
                            )
                            for c_j in orig_comps:
                                sp_j = (
                                    spec_rep
                                    if c_j is comp_rep
                                    else _recognize_hl_tail(
                                        quiver,
                                        set(c_j) | {cv_tw},
                                        cv_tw,
                                        shift_mask=(
                                            shift_mask if is_doubled else None
                                        ),
                                        coset_map=tw_coset_arg,
                                        cc_nodes=cc_set,
                                        constrained_nodes=tw_constr,
                                        decoupling_nodes=b_dec_tw,
                                    )
                                )
                                if (
                                    sp_j is None
                                    or (
                                        sp_j.family,
                                        sp_j.hl_algebra,
                                        sp_j.head_dim,
                                        sp_j.rho,
                                    )
                                    != sig_rep
                                ):
                                    same_tail = False
                                    break
                                all_specs_o.append(sp_j)
                            if not same_tail:
                                continue
                            hl_orbit_specs[o_i] = (spec_rep, ell_o)
                            all_tail_o = {
                                u_t for c_j in orig_comps for u_t in c_j
                            }
                            if spec_rep.family == "SU":
                                hl_unitary_tail_nodes_tw.update(
                                    all_tail_o & req_tw
                                )
                            elif spec_rep.centralizer_rank > 0:
                                rep_h = node_cycle_min[
                                    spec_rep.path_head_to_leaf[0]
                                ]
                                hl_head_ranks_tw[rep_h] = int(
                                    spec_rep.centralizer_rank
                                )
                                orb_heads_o = [
                                    int(sp_j.path_head_to_leaf[0])
                                    for sp_j in all_specs_o
                                ]
                                if not any(
                                    h_o in excl_tw for h_o in orb_heads_o
                                ):
                                    if is_exp_tw:
                                        if bool(all_tail_o & req_tw):
                                            hl_ortho_heads_tw.add(rep_h)
                                    elif any(
                                        h_o in req_tw for h_o in orb_heads_o
                                    ):
                                        hl_ortho_heads_tw.add(rep_h)

                nf_cv = int(num_fluxes[best_cv_idx])
                n_orbits = len(active_orbits)
                orbit_min = np.zeros((n_orbits, nf_cv), dtype=np.int64)
                tot_b_min = np.zeros(nf_cv, dtype=np.int64)
                has_parent_bounds = False
                if best_cv_idx == num_cycles - 1 and nf_cv > 0:
                    dim2_p, pot_hi_p, pot_lo_p = _compute_edge_potentials_numba(
                        num_cycles,
                        ranks,
                        num_fluxes,
                        flux_arr,
                        dim2_arr,
                        edge_u,
                        edge_v,
                        edge_w,
                        edge_t,
                        eff_scale,
                        -1,
                    )
                    (
                        is_peeled_p,
                        peel_parent_p,
                        _num_peeled_p,
                        _sub_min_p,
                        edge_sub_min_p,
                        _out_min_p,
                        _min_tot_p,
                        core_node_min_p,
                    ) = _compute_peeled_bounds_numba(
                        num_cycles,
                        order_2x,
                        ranks,
                        num_fluxes,
                        flux_arr,
                        dim2_p,
                        edge_u,
                        edge_v,
                        edge_w,
                        edge_t,
                        eff_scale,
                        best_cv_idx,
                        False,
                        0,
                        np.empty(0, dtype=np.int64),
                        pot_hi_p,
                        pot_lo_p,
                    )
                    for o_i, (orbit_o, _b_nodes_o) in enumerate(active_orbits):
                        if o_i in hl_orbit_specs:
                            sp_o, ell_o = hl_orbit_specs[o_i]
                            orbit_min[o_i, :] = _compute_hl_branch_min_2x(
                                sp_o,
                                flux_lists[best_cv_idx],
                                flux_scale=eff_scale,
                                cycle_len=ell_o,
                            )
                        else:
                            orbit_c_set = {
                                c_idx
                                for branch in orbit_o
                                for c_idx in branch
                                if c_idx != best_cv_idx
                            }
                            for c_idx in orbit_c_set:
                                if (
                                    is_peeled_p[c_idx] == 1
                                    and peel_parent_p[c_idx] == best_cv_idx
                                ):
                                    orbit_min[o_i, :] += edge_sub_min_p[
                                        c_idx, :nf_cv
                                    ]
                                elif is_peeled_p[c_idx] == 0:
                                    orbit_min[o_i, :] += core_node_min_p[c_idx]
                            for e_idx_p in range(len(edge_u)):
                                eu_p = int(edge_u[e_idx_p])
                                ev_p = int(edge_v[e_idx_p])
                                if (
                                    eu_p == best_cv_idx and ev_p in orbit_c_set
                                ) or (
                                    ev_p == best_cv_idx and eu_p in orbit_c_set
                                ):
                                    orbit_min[o_i, :] += pot_hi_p[
                                        e_idx_p, :nf_cv
                                    ]
                        tot_b_min += orbit_min[o_i]
                    has_parent_bounds = True

                pack_set_tw_br = (
                    (hl_unitary_tail_nodes_tw | hl_ortho_heads_tw)
                    if has_ortho_q
                    else pack_set
                )
                is_ref_tw_br = (
                    len(pack_set_tw_br) > 0 if has_ortho_q else is_refined
                )
                can_branch = n_orbits > 0 and (
                    not is_ref_tw_br
                    or (has_parent_bounds and bool(np.all(orbit_min >= 0)))
                )
                if can_branch:
                    is_refined = is_ref_tw_br
                    pack_set = pack_set_tw_br
                    combined_table: dict[Any, Any] | None = None
                    fl = flux_lists[best_cv_idx]
                    fl_tuple_to_idx = {
                        tuple(m): idx_k for idx_k, m in enumerate(fl)
                    }

                    def _mul_trunc_dicts_twisted(
                        d1: dict[int, dict[tuple[tuple[int, int], ...], int]],
                        d2: dict[int, dict[tuple[tuple[int, int], ...], int]],
                        m_pow_2x: int,
                    ) -> dict[int, dict[tuple[tuple[int, int], ...], int]]:
                        """Multiply two degree dicts truncated at `m_pow_2x`.

                        Args:
                            d1 (dict): First 2x-degree-to-monomial mapping.
                            d2 (dict): Second 2x-degree-to-monomial mapping.
                            m_pow_2x (int): Maximum total 2x degree cutoff.

                        Returns:
                            dict: Truncated product dictionary.
                        """
                        if not d1 or not d2:
                            return {}
                        min1 = min(d1.keys())
                        min2 = min(d2.keys())
                        if min1 + min2 > m_pow_2x:
                            return {}
                        out_d: dict[
                            int, dict[tuple[tuple[int, int], ...], int]
                        ] = {}
                        for k1, inner1 in d1.items():
                            if k1 + min2 > m_pow_2x or not inner1:
                                continue
                            for k2, inner2 in d2.items():
                                if not inner2:
                                    continue
                                deg = k1 + k2
                                if deg <= m_pow_2x:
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

                    tw_max_cv_shift = (
                        max(0, int(np.max(-dim2_arr[best_cv_idx, :nf_cv])))
                        if nf_cv > 0
                        else 0
                    )
                    if has_parent_bounds and nf_cv > 0:
                        dead_cv_tw = (
                            dim2_arr[best_cv_idx, :nf_cv] + tot_b_min
                        ) > order_2x
                        for o_j in range(len(active_orbits)):
                            sh_j = (
                                -dim2_arr[best_cv_idx, :nf_cv]
                                - (tot_b_min - orbit_min[o_j])
                            ).astype(np.int64)
                            sh_j[dead_cv_tw] = np.int64(-order_2x - 1)
                            tw_max_cv_shift = max(
                                tw_max_cv_shift,
                                int(np.max(sh_j)),
                                int(np.max(-orbit_min[o_j])),
                            )
                    shared_tw_offset = int(max(offset, tw_max_cv_shift + 4))

                    for o_i, (_orbit, branch_nodes) in enumerate(active_orbits):
                        branch_cv_shifts: np.ndarray | None = None
                        if has_parent_bounds:
                            other_b_min = tot_b_min - orbit_min[o_i]
                            branch_cv_shifts = (
                                -dim2_arr[best_cv_idx, :nf_cv] - other_b_min
                            ).astype(np.int64)
                            dead_cv = (
                                dim2_arr[best_cv_idx, :nf_cv] + tot_b_min
                            ) > order_2x
                            branch_cv_shifts[dead_cv] = np.int64(-order_2x - 1)

                        if o_i in hl_orbit_specs:
                            spec_rep, ell_o = hl_orbit_specs[o_i]
                            rep_head_u = node_cycle_min[
                                spec_rep.path_head_to_leaf[0]
                            ]
                            if (
                                spec_rep.family != "SU"
                                and spec_rep.centralizer_rank > 0
                            ):
                                hl_head_ranks_tw[rep_head_u] = int(
                                    spec_rep.centralizer_rank
                                )
                            branch_keys, branch_vals = (
                                _evaluate_hl_branch_table(
                                    spec_rep,
                                    quiver.graph.nodes[cut_nodes[0]]["data"],
                                    fl,
                                    order,
                                    is_refined=is_refined,
                                    pack_set=(
                                        pack_set if is_refined else None
                                    ),
                                    flux_scale=eff_scale,
                                    cycle_len=ell_o,
                                    rep_head_node=rep_head_u,
                                    node_rep_map=node_cycle_min,
                                    cv_shifts=branch_cv_shifts,
                                    branch_offset=shared_tw_offset,
                                    key_mode="flux",
                                )
                            )
                        else:
                            import types

                            branch_graph = _make_branch_subgraph(
                                quiver,
                                list(branch_nodes) + list(cut_nodes),
                                cut_nodes=set(cut_nodes),
                            )
                            branch_quiver: Any = types.SimpleNamespace(
                                graph=branch_graph,
                                hyperedges=list(
                                    branch_graph.graph.get("hyperedges", ())
                                ),
                            )

                            b_nodes = list(branch_quiver.graph.nodes())
                            sub_g = []
                            for c in element:
                                sub_c = [u for u in c if u in b_nodes]
                                if len(sub_c) > 0:
                                    sub_g.append(tuple(sub_c))
                            sub_g = tuple(sub_g)

                            b_coset = (
                                {u_b: eff_coset.get(u_b, 0) for u_b in b_nodes}
                                if (eff_scale > 1 or coset_map is not None)
                                else None
                            )
                            branch_keys, branch_vals = (
                                _evaluate_hs_twisted_element(
                                    branch_quiver,
                                    sub_g,
                                    max_flux_map,
                                    order,
                                    branch_dec_node,
                                    as_list=False,
                                    max_mem_gb=max_mem_gb,
                                    dp_width_threshold=dp_width_threshold,
                                    dp_state_threshold=dp_state_threshold,
                                    num_cpus=num_cpus,
                                    force_dfs=force_dfs,
                                    refined=pack_set if is_refined else False,
                                    half_integer=(
                                        frozenset(shift_mask & set(b_nodes))
                                        if is_doubled
                                        else False
                                    ),
                                    double_charge=double_charge,
                                    is_branch_eval=True,
                                    cut_cycle_nodes=cut_nodes,
                                    flux_scale=eff_scale,
                                    coset_map=b_coset,
                                    ungauge_mode=ungauge_mode,
                                    method=method,
                                    _nbr_parity_sector=active_sector,
                                    _charge_conj_nodes=cc_set,
                                    _flavor_refs=_flavor_refs,
                                    _cv_shifts=branch_cv_shifts,
                                    _branch_offset=shared_tw_offset,
                                    _cycle_parity_override=(
                                        _cycle_parity_override
                                    ),
                                )
                            )

                        if is_refined:
                            if combined_table is None:
                                combined_table = {
                                    k: branch_vals[i_k]
                                    for i_k, k in enumerate(branch_keys)
                                    if k in fl_tuple_to_idx
                                    and isinstance(branch_vals[i_k], dict)
                                    and branch_vals[i_k]
                                }
                            else:
                                new_table = {}
                                for i_k, k in enumerate(branch_keys):
                                    d_orb = branch_vals[i_k]
                                    if (
                                        k in combined_table
                                        and isinstance(d_orb, dict)
                                        and d_orb
                                    ):
                                        k_idx = fl_tuple_to_idx[k]
                                        delta_k = int(
                                            dim2_arr[best_cv_idx, k_idx]
                                        )
                                        max_pow_k = int(order_2x - delta_k)
                                        d_prod = _mul_trunc_dicts_twisted(
                                            combined_table[k], d_orb, max_pow_k
                                        )
                                        if d_prod:
                                            new_table[k] = d_prod
                                combined_table = new_table
                        else:
                            if combined_table is None:
                                combined_table = dict(
                                    zip(branch_keys, branch_vals, strict=False)
                                )
                            else:
                                new_table = {}
                                arr_size = branch_vals.shape[1]
                                for i_k, k in enumerate(branch_keys):
                                    if (
                                        k in combined_table
                                        and k in fl_tuple_to_idx
                                    ):
                                        k_idx = fl_tuple_to_idx[k]
                                        vector_dim = -int(
                                            dim2_arr[best_cv_idx, k_idx]
                                        )
                                        max_idx = (
                                            shared_tw_offset
                                            + order_2x
                                            + max(0, vector_dim)
                                            + 1
                                        )
                                        new_table[k] = _convolve_branch_series(
                                            combined_table[k],
                                            branch_vals[i_k],
                                            shared_tw_offset,
                                            arr_size,
                                            max_idx,
                                        )
                                combined_table = new_table

                    cv_rep_node = cycles[best_cv_idx][0]
                    cv_alg = getattr(
                        quiver.graph.nodes[cv_rep_node]["data"],
                        "algebra",
                        "U",
                    )
                    cv_rank = quiver.graph.nodes[cv_rep_node]["data"].rank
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
                    cyc_len = int(cycle_lengths[best_cv_idx])
                    cw_cv = int(cut_weights[best_cv_idx])

                    if is_refined:
                        t_sym = sp.Symbol("t", positive=True)
                        dec_rep_node: int | None = None
                        dec_rhs_exps: dict[int, sp.Rational] | None = None
                        if (
                            not _skip_z_decoupling
                            and decoupling_node is not False
                            and decoupling_node is not None
                            and cycle_to_fix != -1
                        ):
                            has_u = any(
                                quiver.graph.nodes[u]["data"].algebra == "U"
                                for u in cycles[cycle_to_fix]
                            )
                            if has_u:
                                dec_rep_node = min(cycles[cycle_to_fix])
                                elim_cv = _solve_u1_fugacity_elimination(
                                    quiver,
                                    [cycles[cycle_to_fix]],
                                    cycles,
                                    refined_set=refined_set,
                                )
                                dec_rhs_exps = {
                                    tgt_r: sp.Rational(
                                        f_v.numerator, f_v.denominator
                                    )
                                    for tgt_r, f_v in elim_cv.get(
                                        dec_rep_node, {}
                                    ).items()
                                }

                        cv_rep_min = min(cycles[best_cv_idx])
                        n_ref_cv = sum(
                            1
                            for u in cycles[best_cv_idx]
                            if quiver.graph.nodes[u]["data"].algebra == "U"
                            and u in pack_set
                        )
                        max_power_2x = int(order_2x)
                        deg_buckets: dict[
                            int, dict[tuple[tuple[int, int], ...], int]
                        ] = {}

                        r_cv_rep = eff_coset.get(cv_rep_node, 0)
                        for k_tuple, d_poly in (combined_table or {}).items():
                            if not d_poly:
                                continue
                            k = fl_tuple_to_idx.get(k_tuple)
                            if k is None:
                                continue
                            m = fl[k]
                            if (
                                best_cv_idx in fix_cycle_set
                                and not (
                                    cv_rep_node in cc_set and cv_alg == "U"
                                )
                                and m
                                and (
                                    0 not in m
                                    if is_fixed_charge
                                    else m[-1] != r_cv_rep
                                )
                            ):
                                continue

                            delta = int(dim2_arr[best_cv_idx, k])
                            min_deg_p = min(d_poly.keys())
                            max_e2_cv = max_power_2x - min_deg_p - delta
                            if max_e2_cv < 0:
                                continue
                            req_cv_ord = min(order_2x, max_e2_cv)
                            if cv_rep_node in cc_set:
                                p_dict = _cc_prefactor_series_2x(
                                    m,
                                    req_cv_ord // cyc_len,
                                    cv_alg,
                                    cv_n,
                                    parity_eta=_node_parity_eta(cv_rep_node, m),
                                )
                            else:
                                p_dict = prefactor_series_2x(
                                    m,
                                    req_cv_ord // cyc_len,
                                    cv_alg,
                                    cv_n,
                                    global_form=cv_gf,
                                    parity_eta=_node_parity_eta(cv_rep_node, m),
                                )
                            p_scaled = {
                                e_pow * cyc_len: c_coeff
                                for e_pow, c_coeff in p_dict.items()
                                if e_pow * cyc_len <= req_cv_ord
                            }
                            if eff_scale > 1:
                                if (cw_cv * sum(m)) % eff_scale != 0:
                                    raise ValueError(
                                        "Half-integer magnetic flux violates "
                                        "Z_2 wreathing transposition parity."
                                        if eff_scale == 2
                                        else "Fractional magnetic flux "
                                        "violates wreathing transposition "
                                        "parity."
                                    )
                                parity_exp = (cw_cv * sum(m)) // eff_scale
                            else:
                                parity_exp = cw_cv * sum(m)
                            cyc_fref = 1
                            for u_cv_f in cycles[best_cv_idx]:
                                cyc_fref *= _flavor_ref_sign(
                                    u_cv_f,
                                    m,
                                    is_doubled,
                                    shift_mask,
                                    fref_int_par,
                                    fref_shift_par,
                                    flux_scale=eff_scale,
                                    flux_residue=eff_coset.get(u_cv_f, 0),
                                )
                            tot_sgn_cv = (
                                -cyc_fref
                                if (cw_cv > 0 and parity_exp % 2 != 0)
                                else cyc_fref
                            )
                            if tot_sgn_cv < 0:
                                for e_pow in p_scaled:
                                    p_scaled[e_pow] = -p_scaled[e_pow]

                            cv_eff_nf = (
                                int(n_ref_cv * sum(m)) if n_ref_cv > 0 else 0
                            )
                            for deg_p_2x, inner_z in d_poly.items():
                                if not inner_z:
                                    continue
                                for e2, c_pref in p_scaled.items():
                                    c_pref_int = int(c_pref)
                                    if c_pref_int == 0:
                                        continue
                                    tot_deg_2x = int(deg_p_2x) + int(e2) + delta
                                    if 0 <= tot_deg_2x <= max_power_2x:
                                        bucket = deg_buckets.setdefault(
                                            tot_deg_2x, {}
                                        )
                                        for zk, c_val in inner_z.items():
                                            full_zk = (
                                                tuple(
                                                    sorted(
                                                        (
                                                            *zk,
                                                            (
                                                                cv_rep_min,
                                                                cv_eff_nf,
                                                            ),
                                                        )
                                                    )
                                                )
                                                if cv_eff_nf != 0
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

                        if twisted_det_coeffs is not None:
                            fixed_buckets_det: dict[
                                int, dict[tuple[tuple[int, int], ...], int]
                            ] = {}
                            for d_pow, q_c in enumerate(twisted_det_coeffs):
                                if q_c == 0:
                                    continue
                                step_2x = 2 * d_pow
                                for d, b in deg_buckets.items():
                                    if not b:
                                        continue
                                    d_up = d + step_2x
                                    if d_up <= max_power_2x:
                                        b_up = fixed_buckets_det.setdefault(
                                            d_up, {}
                                        )
                                        for full_zk, c_tot in b.items():
                                            nv = (
                                                b_up.get(full_zk, 0)
                                                + q_c * c_tot
                                            )
                                            if nv != 0:
                                                b_up[full_zk] = nv
                                            else:
                                                b_up.pop(full_zk, None)
                            deg_buckets = fixed_buckets_det
                        else:
                            for c_fix_i, l_comp_i in fix_cycles:
                                u_f0 = cycles[c_fix_i][0]
                                sgn_cf = (
                                    1
                                    if (
                                        u_f0 in cc_set
                                        and getattr(
                                            quiver.graph.nodes[u_f0]["data"],
                                            "algebra",
                                            "U",
                                        )
                                        == "U"
                                    )
                                    else -1
                                )
                                step_2x = 2 * l_comp_i
                                fixed_buckets: dict[
                                    int, dict[tuple[tuple[int, int], ...], int]
                                ] = {
                                    d: dict(b)
                                    for d, b in deg_buckets.items()
                                    if b
                                }
                                for d, b in deg_buckets.items():
                                    if not b:
                                        continue
                                    d_up = d + step_2x
                                    if d_up <= max_power_2x:
                                        b_up = fixed_buckets.setdefault(
                                            d_up, {}
                                        )
                                        for full_zk, c_tot in b.items():
                                            nv = (
                                                b_up.get(full_zk, 0)
                                                + sgn_cf * c_tot
                                            )
                                            if nv != 0:
                                                b_up[full_zk] = nv
                                            else:
                                                b_up.pop(full_zk, None)
                                deg_buckets = fixed_buckets

                        z_sym_map = {
                            min(cyc): sp.Symbol(f"z{min(cyc)}", positive=True)
                            for cyc in cycles
                        }
                        res_terms: list[sp.Expr] = []
                        for tot_deg_2x, bucket in deg_buckets.items():
                            if (
                                not bucket
                                or tot_deg_2x < 0
                                or tot_deg_2x > max_power_2x
                            ):
                                continue
                            tot_deg = (
                                sp.Integer(tot_deg_2x)
                                if double_charge
                                else sp.Rational(tot_deg_2x, 2)
                            )
                            t_factor = (
                                t_sym**tot_deg
                                if tot_deg_2x != 0
                                else sp.Integer(1)
                            )
                            synth_sym_cache_tw: dict[int, sp.Symbol] = {}
                            for full_zk, c_tot in bucket.items():
                                if c_tot == 0:
                                    continue
                                exp_map: dict[int, int | sp.Rational] = {}
                                synth_exp_tw: dict[int, int] = {}
                                for rep_u, eff_nf in full_zk:
                                    if rep_u < 0:
                                        synth_exp_tw[rep_u] = (
                                            synth_exp_tw.get(rep_u, 0)
                                            + int(eff_nf)
                                        )
                                        continue
                                    z_exp = (
                                        sp.Rational(eff_nf, eff_scale)
                                        if eff_scale > 1
                                        else int(eff_nf)
                                    )
                                    if (
                                        dec_rhs_exps is not None
                                        and rep_u == dec_rep_node
                                    ):
                                        for (
                                            tgt_rep,
                                            ratio,
                                        ) in dec_rhs_exps.items():
                                            exp_map[tgt_rep] = (
                                                exp_map.get(tgt_rep, 0)
                                                + z_exp * ratio
                                            )
                                    else:
                                        exp_map[rep_u] = (
                                            exp_map.get(rep_u, 0) + z_exp
                                        )
                                m_factors: list[sp.Expr] = [
                                    sp.Rational(int(c_tot), pin_div),
                                    t_factor,
                                ]
                                for rep_u in sorted(exp_map):
                                    z_e = exp_map[rep_u]
                                    if z_e != 0:
                                        m_factors.append(
                                            z_sym_map[rep_u] ** z_e
                                        )
                                for s_key in sorted(synth_exp_tw):
                                    s_e = synth_exp_tw[s_key]
                                    if s_e == 0:
                                        continue
                                    sym_x = synth_sym_cache_tw.get(s_key)
                                    if sym_x is None:
                                        dec_fn = (
                                            _decode_hl_synthetic_fugacity_key
                                        )
                                        head_rep, c_idx = dec_fn(s_key)
                                        sym_x = sp.Symbol(
                                            _hl_fugacity_symbol_name(
                                                head_rep,
                                                c_idx,
                                                hl_head_ranks_tw[head_rep],
                                            ),
                                            positive=True,
                                        )
                                        synth_sym_cache_tw[s_key] = sym_x
                                    m_factors.append(sym_x ** int(s_e))
                                res_terms.append(sp.Mul(*m_factors))
                        return (
                            sp.Add(*res_terms) if res_terms else sp.Integer(0)
                        )

                    r_cv_rep = eff_coset.get(cv_rep_node, 0)
                    final_res: list[int] = [0] * (order_2x + 1)
                    for k_tuple, poly in (combined_table or {}).items():
                        k = fl_tuple_to_idx.get(k_tuple)
                        if k is None:
                            continue
                        m = fl[k]

                        if (
                            best_cv_idx in fix_cycle_set
                            and not (cv_rep_node in cc_set and cv_alg == "U")
                            and m
                            and (
                                0 not in m
                                if is_fixed_charge
                                else m[-1] != r_cv_rep
                            )
                        ):
                            continue

                        nz_indices = np.flatnonzero(poly)
                        if len(nz_indices) == 0:
                            continue

                        delta = int(dim2_arr[best_cv_idx, k])
                        min_deg_p = int(nz_indices[0]) - shared_tw_offset
                        if min_deg_p + delta > order_2x:
                            continue

                        req_cv_ord = min(
                            order_2x, order_2x - (min_deg_p + delta)
                        )
                        if cv_rep_node in cc_set:
                            p_dict = _cc_prefactor_series_2x(
                                m,
                                req_cv_ord // cyc_len,
                                cv_alg,
                                cv_n,
                                parity_eta=_node_parity_eta(cv_rep_node, m),
                            )
                        else:
                            p_dict = prefactor_series_2x(
                                m,
                                req_cv_ord // cyc_len,
                                cv_alg,
                                cv_n,
                                global_form=cv_gf,
                                parity_eta=_node_parity_eta(cv_rep_node, m),
                            )
                        p_scaled = {
                            e_pow * cyc_len: c_coeff
                            for e_pow, c_coeff in p_dict.items()
                            if e_pow * cyc_len <= req_cv_ord
                        }

                        if eff_scale > 1:
                            if (cw_cv * sum(m)) % eff_scale != 0:
                                raise ValueError(
                                    "Half-integer magnetic flux violates "
                                    "Z_2 wreathing transposition parity."
                                    if eff_scale == 2
                                    else "Fractional magnetic flux violates "
                                    "wreathing transposition parity."
                                )
                            parity_exp = (cw_cv * sum(m)) // eff_scale
                        else:
                            parity_exp = cw_cv * sum(m)
                        cyc_fref = 1
                        for u_cv_f in cycles[best_cv_idx]:
                            cyc_fref *= _flavor_ref_sign(
                                u_cv_f,
                                m,
                                is_doubled,
                                shift_mask,
                                fref_int_par,
                                fref_shift_par,
                                flux_scale=eff_scale,
                                flux_residue=eff_coset.get(u_cv_f, 0),
                            )
                        tot_sgn_cv = (
                            -cyc_fref
                            if (cw_cv > 0 and parity_exp % 2 != 0)
                            else cyc_fref
                        )
                        if tot_sgn_cv < 0:
                            for e_pow in p_scaled:
                                p_scaled[e_pow] = -p_scaled[e_pow]

                        for e_pow, c_coeff in p_scaled.items():
                            c_int = int(c_coeff)
                            if c_int == 0:
                                continue
                            for i_term in range(order_2x + 1):
                                idx = i_term + shared_tw_offset - delta - e_pow
                                if 0 <= idx < len(poly):
                                    val = int(poly[idx])
                                    if val != 0:
                                        final_res[i_term] += c_int * val

                    if twisted_det_coeffs is not None:
                        final_res = [
                            sum(
                                q_c * final_res[e - 2 * d_pow]
                                for d_pow, q_c in enumerate(twisted_det_coeffs)
                                if q_c != 0 and e >= 2 * d_pow
                            )
                            for e in range(order_2x + 1)
                        ]
                    else:
                        for c_fix_i, l_comp_i in fix_cycles:
                            u_f0 = cycles[c_fix_i][0]
                            sgn_cf = (
                                1
                                if (
                                    u_f0 in cc_set
                                    and getattr(
                                        quiver.graph.nodes[u_f0]["data"],
                                        "algebra",
                                        "U",
                                    )
                                    == "U"
                                )
                                else -1
                            )
                            step_2x = 2 * l_comp_i
                            final_res = [
                                final_res[e]
                                if e < step_2x
                                else final_res[e]
                                + sgn_cf * final_res[e - step_2x]
                                for e in range(order_2x + 1)
                            ]

                    if as_list:
                        return [
                            int(final_res[e]) // pin_div
                            for e in range(order_2x + 1)
                        ]
                    else:
                        t = sp.Symbol("t", positive=True)
                        ans = 0
                        for e in range(order_2x + 1):
                            if final_res[e] != 0:
                                power = (
                                    e if double_charge else sp.Rational(e, 2)
                                )
                                ans += sp.Rational(
                                    int(final_res[e]), pin_div
                                ) * (t**power)
                        return ans

    use_py_tw = bool(inter_cycle_hyperedges or force_py_tw)
    min_tot: np.ndarray | None = None
    _peel_parent_b = np.full(num_cycles, -1, dtype=np.int32)
    _num_peeled_b = 0
    if not use_py_tw and num_cycles > 0:
        dim2_arr, pot_hi, pot_lo = _compute_edge_potentials_numba(
            num_cycles,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t,
            eff_scale,
            -1,
        )
        (
            _is_peeled_b,
            _peel_parent_b,
            _num_peeled_b,
            _sub_min_b,
            _edge_sub_min_b,
            _out_min_b,
            min_tot,
            _core_node_min_b,
        ) = _compute_peeled_bounds_numba(
            num_cycles,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t,
            eff_scale,
            keep_idx,
            is_branch_eval,
            max_cv_shift,
            cv_shifts if cv_shifts is not None else np.empty(0, dtype=np.int64),
            pot_hi,
            pot_lo,
        )
    else:
        max_nf_pot = max(1, dim2_arr.shape[1]) if dim2_arr.ndim == 2 else 1
        pot_hi = np.zeros((len(edge_u), max_nf_pot), dtype=np.int64)
        pot_lo = np.zeros((len(edge_u), max_nf_pot), dtype=np.int64)

    active_nf = np.zeros(num_cycles, dtype=np.int32)
    if min_tot is not None:
        max_req_c = 0
        for i_c in range(num_cycles):
            if is_branch_eval and i_c == keep_idx:
                cnt_cv = 0
                for f_c in range(int(num_fluxes[i_c])):
                    if int(min_tot[i_c, f_c]) <= order_2x:
                        cnt_cv += 1
                active_nf[i_c] = cnt_cv
                continue
            cnt_c = 0
            for f_c in range(int(num_fluxes[i_c])):
                mt_c = int(min_tot[i_c, f_c])
                if mt_c <= order_2x:
                    cnt_c += 1
                    req_c = min(eff_order_2x, order_2x - mt_c)
                    if req_c > max_req_c:
                        max_req_c = req_c
            active_nf[i_c] = cnt_c
        coeff_size = max_req_c + 1
    else:
        active_nf[:] = num_fluxes
        coeff_size = eff_order_2x + 1
    eff_cpus = _select_effective_cpus(num_cpus, active_nf)
    coeff_arr = np.zeros(
        (num_cycles, max_fluxes_per_node, coeff_size), dtype=np.int64
    )

    for i, cyc in enumerate(cycles):
        u_rep = cyc[0]
        cyc_len = int(cycle_lengths[i])
        node_rep = quiver.graph.nodes[u_rep]["data"]
        alg_rep = getattr(node_rep, "algebra", "U")
        gf_rep = getattr(node_rep, "global_form", None)
        fl = flux_lists[i]

        for f_idx, m in enumerate(fl):
            d2_l = int(dim2_arr[i, f_idx])
            if min_tot is not None:
                mt = int(min_tot[i, f_idx])
                if mt > order_2x:
                    continue
                req_ord = min(eff_order_2x, order_2x - mt)
            else:
                if d2_l > eff_order_2x:
                    continue
                req_ord = eff_order_2x

            if (
                is_branch_eval
                and cut_cycle_nodes is not None
                and set(cyc) == set(cut_cycle_nodes)
            ):
                p_scaled = {0: 1}
            else:
                n_u = (
                    getattr(node_rep, "N", 2 * node_rep.rank)
                    if alg_rep == "SO"
                    else None
                )
                if u_rep in cc_set:
                    p_dict = _cc_prefactor_series_2x(
                        m,
                        req_ord // cyc_len,
                        alg_rep,
                        n_u,
                        parity_eta=_node_parity_eta(u_rep, m),
                    )
                else:
                    p_dict = prefactor_series_2x(
                        m,
                        req_ord // cyc_len,
                        alg_rep,
                        n_u,
                        global_form=gf_rep,
                        parity_eta=_node_parity_eta(u_rep, m),
                    )

                p_scaled = {}
                for e, c in p_dict.items():
                    if e * cyc_len <= req_ord:
                        p_scaled[e * cyc_len] = c

            is_cut_cyc_child = (
                is_branch_eval
                and cut_cycle_nodes is not None
                and set(cyc) == set(cut_cycle_nodes)
            )
            cw = 0 if is_cut_cyc_child else int(cut_weights[i])
            if eff_scale > 1:
                if (cw * sum(m)) % eff_scale != 0:
                    raise ValueError(
                        "Half-integer magnetic flux violates "
                        "Z_2 wreathing transposition parity."
                        if eff_scale == 2
                        else "Fractional magnetic flux violates "
                        "wreathing transposition parity."
                    )
                parity_exp = (cw * sum(m)) // eff_scale
            else:
                parity_exp = cw * sum(m)
            cyc_fref = 1
            if not is_cut_cyc_child:
                for u_cf in cyc:
                    cyc_fref *= _flavor_ref_sign(
                        u_cf,
                        m,
                        is_doubled,
                        shift_mask,
                        fref_int_par,
                        fref_shift_par,
                        flux_scale=eff_scale,
                        flux_residue=eff_coset.get(u_cf, 0),
                    )
            tot_sgn_i = (
                -cyc_fref if (cw > 0 and parity_exp % 2 != 0) else cyc_fref
            )
            if tot_sgn_i < 0:
                for e in p_scaled:
                    p_scaled[e] = -p_scaled[e]

            for e2, c in p_scaled.items():
                if e2 < coeff_size:
                    coeff_arr[i, f_idx, e2] = c

    if num_cycles == 0:
        if not is_refined and as_list:
            return [1] + [0] * order_2x
        return sp.Integer(1)

    bits_arr, _ = _compute_dp_bits_and_frontier(
        num_cycles,
        num_fluxes,
        edge_u,
        edge_v,
        keep_node_flux=keep_idx,
        is_branch=is_branch_eval,
    )
    soft_mem_gb = _DEFAULT_SOFT_DP_MEM_GB if max_mem_gb <= 0.0 else 0.0

    if not is_refined:
        if is_branch_eval:
            if use_py_tw:
                valid_keys, valid_arrays = _evaluate_multi_hyperedge_core(
                    quiver,
                    cycles,
                    flux_lists,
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
                    inter_cycle_hyperedges,
                    flavor_map,
                    offset,
                    eff_scale,
                    is_branch_eval=True,
                    keep_node_flux=keep_idx,
                    max_cv_shift=max_cv_shift,
                    is_refined=False,
                    edge_q_hi=edge_q_hi_tw if force_py_tw else None,
                    edge_q_lo=edge_q_lo_tw if force_py_tw else None,
                )
            else:
                (
                    core_order,
                    opt_width,
                    max_frontier_bits,
                    opt_active_states,
                ) = _compute_optimal_core_order(
                    num_nodes=num_cycles,
                    num_peeled=int(_num_peeled_b),
                    active_nf=active_nf,
                    bits_arr=bits_arr,
                    edge_u=edge_u,
                    edge_v=edge_v,
                    keep_node_flux=keep_idx,
                    is_branch=True,
                )
                use_dfs = _should_use_dfs_from_active(
                    num_nodes=num_cycles,
                    num_peeled=int(_num_peeled_b),
                    peel_parent=_peel_parent_b,
                    num_fluxes=num_fluxes,
                    active_nf=active_nf,
                    edge_u=edge_u,
                    edge_v=edge_v,
                    max_frontier_bits=max_frontier_bits,
                    force_dfs=force_dfs,
                    dp_width_threshold=dp_width_threshold,
                    dp_state_threshold=dp_state_threshold,
                    keep_node_flux=keep_idx,
                    is_branch=True,
                    max_width=opt_width,
                    max_active_states=opt_active_states,
                )
                if not use_dfs:
                    try:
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
                            eff_scale,
                            max_mem_gb,
                            bits_arr,
                            keep_node_flux=keep_idx,
                            max_cv_shift=max_cv_shift,
                            num_cpus=eff_cpus,
                            cv_shifts=cv_shifts,
                            pot_hi=pot_hi,
                            pot_lo=pot_lo,
                            core_order=core_order,
                            soft_mem_gb=soft_mem_gb,
                        )
                    except _DPSoftMemoryLimitError:
                        use_dfs = True
                if use_dfs and not force_dfs:
                    try:
                        valid_keys, valid_arrays = (
                            compute_conditioned_dp_numba_branch(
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
                                eff_scale,
                                max_mem_gb,
                                keep_node_flux=keep_idx,
                                max_cv_shift=max_cv_shift,
                                num_cpus=eff_cpus,
                                cv_shifts=cv_shifts,
                                pot_hi=pot_hi,
                                pot_lo=pot_lo,
                                soft_mem_gb=soft_mem_gb,
                            )
                        )
                        use_dfs = False
                    except _DPSoftMemoryLimitError:
                        use_dfs = True
                if use_dfs:
                    if eff_cpus > 1:
                        valid_keys, valid_arrays = (
                            compute_dfs_parallel_numba_branch(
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
                                eff_scale,
                                keep_node_flux=keep_idx,
                                max_cv_shift=max_cv_shift,
                                num_cpus=eff_cpus,
                                cv_shifts=cv_shifts,
                                pot_hi=pot_hi,
                                pot_lo=pot_lo,
                                max_mem_gb=max_mem_gb,
                            )
                        )
                    else:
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
                            eff_scale,
                            keep_node_flux=keep_idx,
                            max_cv_shift=max_cv_shift,
                            cv_shifts=cv_shifts,
                            pot_hi=pot_hi,
                            pot_lo=pot_lo,
                            max_mem_gb=max_mem_gb,
                        )
            fl_keep = flux_lists[keep_idx]
            valid_keys_tuples = [tuple(fl_keep[k]) for k in valid_keys]
            return valid_keys_tuples, valid_arrays
        elif use_py_tw:
            total_res = _evaluate_multi_hyperedge_core(
                quiver,
                cycles,
                flux_lists,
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
                inter_cycle_hyperedges,
                flavor_map,
                offset,
                eff_scale,
                is_branch_eval=False,
                is_refined=False,
                edge_q_hi=edge_q_hi_tw if force_py_tw else None,
                edge_q_lo=edge_q_lo_tw if force_py_tw else None,
            )
        else:
            (
                core_order,
                opt_width,
                max_frontier_bits,
                opt_active_states,
            ) = _compute_optimal_core_order(
                num_nodes=num_cycles,
                num_peeled=int(_num_peeled_b),
                active_nf=active_nf,
                bits_arr=bits_arr,
                edge_u=edge_u,
                edge_v=edge_v,
                keep_node_flux=-1,
                is_branch=False,
            )
            use_dfs = _should_use_dfs_from_active(
                num_nodes=num_cycles,
                num_peeled=int(_num_peeled_b),
                peel_parent=_peel_parent_b,
                num_fluxes=num_fluxes,
                active_nf=active_nf,
                edge_u=edge_u,
                edge_v=edge_v,
                max_frontier_bits=max_frontier_bits,
                force_dfs=force_dfs,
                dp_width_threshold=dp_width_threshold,
                dp_state_threshold=dp_state_threshold,
                keep_node_flux=-1,
                is_branch=False,
                max_width=opt_width,
                max_active_states=opt_active_states,
            )
            if not use_dfs:
                try:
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
                        eff_scale,
                        max_mem_gb,
                        bits_arr,
                        num_cpus=eff_cpus,
                        pot_hi=pot_hi,
                        pot_lo=pot_lo,
                        core_order=core_order,
                        soft_mem_gb=soft_mem_gb,
                    )
                except _DPSoftMemoryLimitError:
                    use_dfs = True
            if use_dfs and not force_dfs:
                try:
                    total_res = compute_conditioned_dp_numba(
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
                        eff_scale,
                        max_mem_gb,
                        num_cpus=eff_cpus,
                        pot_hi=pot_hi,
                        pot_lo=pot_lo,
                        soft_mem_gb=soft_mem_gb,
                    )
                    use_dfs = False
                except _DPSoftMemoryLimitError:
                    use_dfs = True
            if use_dfs:
                if eff_cpus > 1:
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
                        eff_scale,
                        num_cpus=eff_cpus,
                        pot_hi=pot_hi,
                        pot_lo=pot_lo,
                        max_mem_gb=max_mem_gb,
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
                        eff_scale,
                        pot_hi=pot_hi,
                        pot_lo=pot_lo,
                        max_mem_gb=max_mem_gb,
                    )

    if is_refined:
        weight_shifts = np.zeros(num_cycles + 1, dtype=np.int64)
        weight_offsets = np.zeros(num_cycles, dtype=np.int64)
        curr_shift = 0
        for i in range(num_cycles):
            if is_branch_eval and i == keep_node_flux:
                weight_shifts[i] = curr_shift
                weight_offsets[i] = -1
                continue
            has_u_i = any(
                quiver.graph.nodes[u]["data"].algebra == "U" for u in cycles[i]
            )
            cyc_refined = any(u in pack_set for u in cycles[i])
            if has_u_i and cyc_refined:
                r = int(ranks[i])
                mf_cyc = max(max_flux_map.get(u_c, 0) for u_c in cycles[i])
                bound_cyc = r * mf_cyc * eff_scale * int(cycle_lengths[i])
                bits = int(np.ceil(np.log2(2 * bound_cyc + 2)))
                weight_shifts[i] = curr_shift
                weight_offsets[i] = bound_cyc
                curr_shift += bits
            else:
                weight_shifts[i] = curr_shift
                weight_offsets[i] = -1
        weight_shifts[num_cycles] = curr_shift

        if curr_shift > 64:
            raise ValueError("Refined HS weight packing exceeds 64 bits")

        if use_py_tw:
            res_dict = _evaluate_multi_hyperedge_core(
                quiver,
                cycles,
                flux_lists,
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
                inter_cycle_hyperedges,
                flavor_map,
                offset,
                eff_scale,
                is_branch_eval=is_branch_eval,
                keep_node_flux=keep_node_flux,
                max_cv_shift=max_cv_shift,
                is_refined=True,
                weight_shifts=weight_shifts[:-1],
                weight_offsets=weight_offsets,
                edge_q_hi=edge_q_hi_tw if force_py_tw else None,
                edge_q_lo=edge_q_lo_tw if force_py_tw else None,
            )
        elif eff_cpus > 1:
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
                    eff_scale,
                    keep_node_flux,
                    max_cv_shift=max_cv_shift,
                    num_cpus=eff_cpus,
                    cv_shifts=cv_shifts,
                    pot_hi=pot_hi,
                    pot_lo=pot_lo,
                    max_mem_gb=max_mem_gb,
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
                    eff_scale,
                    num_cpus=eff_cpus,
                    pot_hi=pot_hi,
                    pot_lo=pot_lo,
                    max_mem_gb=max_mem_gb,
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
                    eff_scale,
                    keep_node_flux,
                    max_cv_shift=max_cv_shift,
                    cv_shifts=cv_shifts,
                    pot_hi=pot_hi,
                    pot_lo=pot_lo,
                    max_mem_gb=max_mem_gb,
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
                    eff_scale,
                    pot_hi=pot_hi,
                    pot_lo=pot_lo,
                    max_mem_gb=max_mem_gb,
                )

        if is_branch_eval:
            kf_size = int(num_fluxes[keep_node_flux])
            branch_dicts: list[
                dict[int, dict[tuple[tuple[int, int], ...], int]]
            ] = [{} for _ in range(kf_size)]
            cyc_rep_min = [min(cyc) for cyc in cycles]
            cyc_n_ref = [
                sum(
                    1
                    for u in cyc
                    if quiver.graph.nodes[u]["data"].algebra == "U"
                    and u in refined_set
                )
                for cyc in cycles
            ]
            for packed_w, series in res_dict.items():
                z_pairs: list[tuple[int, int]] = []
                for i in range(num_cycles):
                    if weight_offsets[i] < 0 or cyc_n_ref[i] == 0:
                        continue
                    net_flux = int(
                        (
                            (packed_w >> weight_shifts[i])
                            & (
                                (1 << (weight_shifts[i + 1] - weight_shifts[i]))
                                - 1
                            )
                        )
                        - weight_offsets[i]
                    )
                    if net_flux != 0:
                        z_pairs.append(
                            (cyc_rep_min[i], int(cyc_n_ref[i] * net_flux))
                        )
                z_key = tuple(sorted(z_pairs))
                for kf_idx in range(kf_size):
                    if (
                        min_tot is not None
                        and int(min_tot[keep_node_flux, kf_idx]) > order_2x
                    ):
                        continue
                    sh_kf = (
                        int(cv_shifts[kf_idx])
                        if cv_shifts is not None
                        else max_cv_shift
                    )
                    max_e_kf = min(series.shape[1], int(order_2x + sh_kf + 1))
                    if max_e_kf <= 0:
                        continue
                    kf_dict = branch_dicts[kf_idx]
                    for e in range(max_e_kf):
                        val_e = int(series[kf_idx, e])
                        if val_e != 0:
                            inner = kf_dict.setdefault(e, {})
                            nv = inner.get(z_key, 0) + val_e
                            if nv != 0:
                                inner[z_key] = nv
                            else:
                                inner.pop(z_key, None)
            res_dict.clear()
            del res_dict
            final_poly = np.empty(kf_size, dtype=object)
            for i in range(kf_size):
                final_poly[i] = branch_dicts[i]
            fl_keep = flux_lists[keep_node_flux]
            out_keys_tuples = [tuple(fl_keep[k]) for k in range(kf_size)]
            return out_keys_tuples, final_poly

        z_map = {}
        for cyc in cycles:
            rep_node = min(cyc)
            sym = sp.Symbol(f"z{rep_node}", positive=True)
            for u in cyc:
                z_map[u] = sym
        t_sym = sp.Symbol("t", positive=True)
        terms_to_add = []

        sub_map = {}
        if not _skip_z_decoupling and fix_cycles:
            fixed_cyc_groups = [
                cycles[c_fix_i]
                for c_fix_i, _ in fix_cycles
                if any(
                    quiver.graph.nodes[u]["data"].algebra == "U"
                    for u in cycles[c_fix_i]
                )
            ]
            if fixed_cyc_groups:
                elim_tw = _solve_u1_fugacity_elimination(
                    quiver,
                    fixed_cyc_groups,
                    cycles,
                    refined_set=refined_set,
                )
                for rep_f, rhs_d in elim_tw.items():
                    rhs = sp.Integer(1)
                    for tgt_rep, f_v in rhs_d.items():
                        rhs *= z_map[tgt_rep] ** sp.Rational(
                            f_v.numerator, f_v.denominator
                        )
                    sub_map[z_map[rep_f]] = rhs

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
                        sp.Rational(int(net_flux), eff_scale)
                        if eff_scale > 1
                        else int(net_flux)
                    )
                    for u in cycles[i]:
                        if (
                            quiver.graph.nodes[u]["data"].algebra == "U"
                            and u in pack_set
                        ):
                            term_z *= z_map[u] ** z_exp

            if sub_map:
                term_z = term_z.subs(sub_map)

            cur_s_tw = [int(series[e]) for e in range(order_2x + 1)]
            if twisted_det_coeffs is not None:
                cur_s_tw = [
                    sum(
                        q_c * cur_s_tw[e - 2 * d_pow]
                        for d_pow, q_c in enumerate(twisted_det_coeffs)
                        if q_c != 0 and e >= 2 * d_pow
                    )
                    for e in range(order_2x + 1)
                ]
            else:
                for c_fix_i, l_comp_i in fix_cycles:
                    u_f0 = cycles[c_fix_i][0]
                    sgn_cf = (
                        1
                        if (
                            u_f0 in cc_set
                            and getattr(
                                quiver.graph.nodes[u_f0]["data"],
                                "algebra",
                                "U",
                            )
                            == "U"
                        )
                        else -1
                    )
                    step_2x = 2 * l_comp_i
                    cur_s_tw = [
                        cur_s_tw[e]
                        if e < step_2x
                        else cur_s_tw[e] + sgn_cf * cur_s_tw[e - step_2x]
                        for e in range(order_2x + 1)
                    ]

            for e in range(order_2x + 1):
                c = cur_s_tw[e]
                if c != 0:
                    power = e if double_charge else sp.Rational(e, 2)
                    terms_to_add.append(
                        sp.Rational(int(c), pin_div) * term_z * (t_sym**power)
                    )

        res_dict.clear()
        del res_dict
        return sp.Add(*terms_to_add) if terms_to_add else sp.Integer(0)
    else:
        tot_ints_tw = [int(total_res[e]) for e in range(order_2x + 1)]
        if twisted_det_coeffs is not None:
            tot_ints_tw = [
                sum(
                    q_c * tot_ints_tw[e - 2 * d_pow]
                    for d_pow, q_c in enumerate(twisted_det_coeffs)
                    if q_c != 0 and e >= 2 * d_pow
                )
                for e in range(order_2x + 1)
            ]
        else:
            for c_fix_i, l_comp_i in fix_cycles:
                u_f0 = cycles[c_fix_i][0]
                sgn_cf = (
                    1
                    if (
                        u_f0 in cc_set
                        and getattr(
                            quiver.graph.nodes[u_f0]["data"], "algebra", "U"
                        )
                        == "U"
                    )
                    else -1
                )
                step_2x = 2 * l_comp_i
                tot_ints_tw = [
                    tot_ints_tw[e]
                    if e < step_2x
                    else tot_ints_tw[e] + sgn_cf * tot_ints_tw[e - step_2x]
                    for e in range(order_2x + 1)
                ]

        if as_list:
            return [int(tot_ints_tw[e]) // pin_div for e in range(order_2x + 1)]
        else:
            t_sym = sp.Symbol("t", positive=True)
            poly = sp.Integer(0)
            for e in range(order_2x + 1):
                c = tot_ints_tw[e]
                if c != 0:
                    power = e if double_charge else sp.Rational(e, 2)
                    poly += sp.Rational(int(c), pin_div) * (t_sym**power)
            return poly


def _normalize_lattice_constraints(
    quiver: Quiver,
    lattice_constraints: Sequence[dict[str, Any]] | None,
) -> list[dict[int, int]]:
    """Validate and normalize linear determinant/trace constraints.

    Args:
        quiver (Quiver): The quiver graph representation.
        lattice_constraints (Sequence[dict[str, Any]] | None): Sequence of
            constraint specifications `{"type": "determinant" | "trace",
            "nodes": [u_1, ...], "coefficients": [c_1, ...]}` or
            `{"terms": [{"node": u_1, "coeff": c_1}, ...]}`.

    Returns:
        list[dict[int, int]]: Linearly independent constraint weight maps
        `{node_idx: coeff}`.

    Raises:
        ValueError: If a constraint type is unknown, a referenced node is not
            a `U(N)` gauge node, or `coefficients` has mismatched length.
    """
    if not lattice_constraints:
        return []
    raw_weights: list[dict[int, int]] = []
    for item in lattice_constraints:
        if not isinstance(item, dict):
            raise ValueError(
                "Each lattice constraint must be a dict with "
                "'nodes' or 'terms'."
            )
        ctype = str(item.get("type", "determinant")).strip().lower()
        if ctype not in ("determinant", "trace"):
            raise ValueError(
                f"Unsupported lattice constraint type {ctype!r}. "
                "Expected 'determinant' or 'trace'."
            )
        if "terms" in item and item["terms"] is not None:
            terms_raw = list(item["terms"])
            nodes = []
            coeffs_list: list[Any] = []
            for t in terms_raw:
                if (
                    not isinstance(t, dict)
                    or "node" not in t
                    or t["node"] is None
                ):
                    raise ValueError(
                        "Each entry in lattice constraint 'terms' must be a "
                        "dict containing 'node'."
                    )
                nodes.append(t["node"])
                coeffs_list.append(t.get("coeff", 1))
            coeffs: list[Any] | None = coeffs_list
        else:
            nodes = list(item.get("nodes", ()))
            coeffs = item.get("coefficients")
        if not nodes:
            raise ValueError(
                "Lattice constraint must specify at least one gauge node."
            )
        if coeffs is None:
            coeffs = [1] * len(nodes)
        else:
            coeffs = list(coeffs)
            if len(coeffs) != len(nodes):
                raise ValueError(
                    "Lattice constraint 'coefficients' length must match "
                    "'nodes' length."
                )
        w_map: dict[int, int] = {}
        for u_raw, c_raw in zip(nodes, coeffs, strict=False):
            u = int(u_raw)
            c = int(c_raw)
            if u not in quiver.graph:
                raise ValueError(
                    f"Lattice constraint references unknown node {u}."
                )
            nd = quiver.graph.nodes[u]["data"]
            if nd.is_flavor or getattr(nd, "algebra", "U") != "U":
                raise ValueError(
                    f"Lattice constraint node {u} must be a U(N) gauge node."
                )
            if c != 0:
                w_map[u] = w_map.get(u, 0) + c
        w_map = {u: c for u, c in w_map.items() if c != 0}
        if w_map:
            raw_weights.append(w_map)

    if not raw_weights:
        return []

    all_u = sorted({u for w in raw_weights for u in w})
    mat = sp.Matrix([[w.get(u, 0) for u in all_u] for w in raw_weights])
    _, pivots = mat.T.rref()
    return [raw_weights[i] for i in pivots]


def _normalize_discrete_gauging(
    quiver: Quiver,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None,
) -> tuple[Quiver, list[frozenset[int]], list[tuple[int, int]], bool]:
    """Validate and normalize discrete outer-automorphism gauging specs.

    Args:
        quiver (Quiver): Input quiver instance.
        discrete_gauging (dict[str, Any] | Sequence[dict[str, Any]] | None):
            Discrete gauging specification or sequence of specifications.

    Returns:
        tuple[Quiver, list[frozenset[int]], list[tuple[int, int]], bool]:
        `(working_quiver, cc_generators, flavor_reflections, is_active)` where
        `cc_generators` are gauge-node charge-conjugation `Z_2` generators and
        `flavor_reflections` are `(flavor_node, half_hyper_count)` pairs.

    Raises:
        ValueError: If an invalid node or discrete gauging action is provided.
    """
    if not discrete_gauging:
        return quiver, [], [], False

    if isinstance(discrete_gauging, dict):
        specs: list[Any] = [discrete_gauging]
    elif all(
        isinstance(x, (int, np.integer)) and not isinstance(x, bool)
        for x in discrete_gauging
    ):
        specs = [{"nodes": [int(x) for x in discrete_gauging]}]
    else:
        specs = list(discrete_gauging)
    if not specs:
        return quiver, [], [], False

    import copy

    work_q = quiver
    copied = False
    cc_gens: list[frozenset[int]] = []
    flavor_refs: list[tuple[int, int]] = []
    is_active = False

    for spec in specs:
        if not isinstance(spec, dict):
            raise ValueError("discrete_gauging entry must be a dict.")
        dtype = str(spec.get("type", "")).strip()
        action = str(spec.get("action", "")).strip()
        act_low = (dtype or action).lower()

        if (
            dtype == "O1-charge-conjugation"
            or "o1-charge-conjugation" in act_low
        ):
            if "node" not in spec or spec["node"] is None:
                raise ValueError(
                    "O1-charge-conjugation discrete_gauging spec must "
                    "include 'node'."
                )
            u_node = int(spec["node"])
            if u_node not in work_q.graph:
                raise ValueError(
                    f"discrete_gauging references unknown node {u_node}."
                )
            delta = int(spec.get("delta", 0))
            if not copied:
                work_q = copy.deepcopy(quiver)
                copied = True
            nd = work_q.graph.nodes[u_node]["data"]
            nd.global_form = "O-" if delta % 2 == 1 else "O+"
            is_active = True
            continue

        f_key = (
            spec.get("flavor_node")
            if "flavor_node" in spec
            else spec.get("flavour_node")
        )
        if (
            f_key is not None
            or "mirror" in act_low
            or "flavour" in act_low
            or "flavor" in act_low
        ):
            if f_key is not None:
                f_node = int(f_key)
                if (
                    f_node not in work_q.graph
                    or not work_q.graph.nodes[f_node]["data"].is_flavor
                ):
                    raise ValueError(
                        "discrete_gauging references invalid flavor "
                        f"node {f_node}."
                    )
            else:
                f_all = [
                    u_f
                    for u_f in sorted(work_q.graph.nodes())
                    if work_q.graph.nodes[u_f]["data"].is_flavor
                ]
                if len(f_all) != 1:
                    raise ValueError(
                        "discrete_gauging flavor reflection requires an "
                        "explicit 'flavor_node' when the quiver does not "
                        "have a unique flavor node."
                    )
                f_node = f_all[0]
            hh_count = int(spec.get("half_hyper_count", 2))
            flavor_refs.append((f_node, hh_count))
            is_active = True
            continue

        raw_nodes = spec.get("nodes")
        if raw_nodes is None and "node" in spec:
            raw_nodes = [spec["node"]]
        if raw_nodes is not None and (
            not act_low
            or "charge" in act_low
            or "conjugat" in act_low
            or "outer" in act_low
            or "diagc" in act_low
        ):
            g_set = set()
            for u_raw in raw_nodes:
                u = int(u_raw)
                if (
                    u not in work_q.graph
                    or work_q.graph.nodes[u]["data"].is_flavor
                ):
                    raise ValueError(
                        f"discrete_gauging charge conjugation node {u} "
                        "must be a gauge node."
                    )
                g_set.add(u)
            if g_set:
                cc_gens.append(frozenset(g_set))
                is_active = True
            continue

        raise ValueError(
            f"Unsupported discrete_gauging specification: {spec!r}."
        )

    return work_q, cc_gens, flavor_refs, is_active


def _expand_z2_generators(
    generators: Sequence[frozenset[int]],
) -> list[set[int]]:
    """Expand `Z_2` generators into all subgroup elements via symmetric diff.

    Args:
        generators (Sequence[frozenset[int]]): Generating node subsets.

    Returns:
        list[set[int]]: Distinct `Z_2` subgroup elements as sets of active
        nodes.
    """
    elements: list[frozenset[int]] = [frozenset()]
    seen: set[frozenset[int]] = {frozenset()}
    for gen in generators:
        for curr in list(elements):
            comb = curr ^ gen
            if comb not in seen:
                seen.add(comb)
                elements.append(comb)
    return [set(el) for el in elements]


def _expand_dg_generators(
    cc_generators: Sequence[frozenset[int]],
    flavor_reflections: Sequence[tuple[int, int]],
) -> list[tuple[set[int], dict[int, int]]]:
    """Expand `Z_2` charge-conjugation and flavor-reflection generators.

    Args:
        cc_generators (Sequence[frozenset[int]]): Generating sets of
            charge-conjugated gauge nodes.
        flavor_reflections (Sequence[tuple[int, int]]): Generating
            `(flavor_node, half_hyper_count)` flavor reflection pairs.

    Returns:
        list[tuple[set[int], dict[int, int]]]: Distinct `Z_2^k` subgroup
        elements `(cc_set, flavor_ref_code_map)`.
    """
    id_state: tuple[frozenset[int], tuple[tuple[int, int], ...]] = (
        frozenset(),
        (),
    )
    elements: list[tuple[frozenset[int], tuple[tuple[int, int], ...]]] = [
        id_state
    ]
    seen: set[tuple[frozenset[int], tuple[tuple[int, int], ...]]] = {id_state}

    gen_states: list[tuple[frozenset[int], tuple[tuple[int, int], ...]]] = []
    for cc_g in cc_generators:
        if cc_g:
            gen_states.append((frozenset(cc_g), ()))
    for f_n, hh_cnt in flavor_reflections:
        hh_code = (int(hh_cnt) % 2) | (((int(hh_cnt) // 2) % 2) << 1)
        if hh_code != 0:
            gen_states.append((frozenset(), ((int(f_n), hh_code),)))

    for g_cc, g_f in gen_states:
        for c_cc, c_f in list(elements):
            n_cc = c_cc ^ g_cc
            f_dict = dict(c_f)
            for fn_k, code_k in g_f:
                nv = f_dict.get(fn_k, 0) ^ code_k
                if nv != 0:
                    f_dict[fn_k] = nv
                else:
                    f_dict.pop(fn_k, None)
            n_state = (n_cc, tuple(sorted(f_dict.items())))
            if n_state not in seen:
                seen.add(n_state)
                elements.append(n_state)

    return [(set(el_cc), dict(el_f)) for el_cc, el_f in elements]


def _extract_refined_deg_buckets(
    expr: sp.Expr,
    t_sym: sp.Symbol,
    z_sym_to_node: dict[sp.Symbol, int],
) -> dict[sp.Expr, dict[tuple[tuple[int, sp.Expr], ...], sp.Rational]]:
    """Convert a refined SymPy series into degree-bucketed `z` exponent dicts.

    Args:
        expr (sp.Expr): Expanded refined Hilbert series expression.
        t_sym (sp.Symbol): Grading symbol `t`.
        z_sym_to_node (dict[sp.Symbol, int]): Mapping from `z_u` symbol to node
            index `u`.

    Returns:
        dict[sp.Expr, dict[tuple[tuple[int, sp.Expr], ...], sp.Rational]]:
        Mapping `{t_deg: {((u, exp_u), ...): coeff}}`.
    """
    buckets: dict[
        sp.Expr, dict[tuple[tuple[int, sp.Expr], ...], sp.Rational]
    ] = {}
    if expr == 0:
        return buckets
    terms = expr.as_ordered_terms() if isinstance(expr, sp.Add) else [expr]
    for term in terms:
        coeff, rest = term.as_coeff_Mul()
        if coeff == 0:
            continue
        p_dict = rest.as_powers_dict()
        t_deg = p_dict.get(t_sym, sp.Integer(0))
        z_pairs: list[tuple[int, sp.Expr]] = []
        for sym, exp_val in p_dict.items():
            if sym == t_sym or exp_val == 0:
                continue
            u_idx = z_sym_to_node.get(sym)
            if u_idx is not None:
                z_pairs.append((u_idx, exp_val))
        z_key = tuple(sorted(z_pairs))
        b_deg = buckets.setdefault(t_deg, {})
        nv = b_deg.get(z_key, sp.Integer(0)) + sp.Rational(coeff)
        if nv != 0:
            b_deg[z_key] = nv
        else:
            b_deg.pop(z_key, None)
    return {d: b for d, b in buckets.items() if b}


def _project_and_dress_lattice_constraints(
    deg_buckets: dict[
        sp.Expr, dict[tuple[tuple[int, sp.Expr], ...], sp.Rational]
    ],
    constraints: Sequence[dict[int, int]],
    user_refined_set: set[int],
    order: int | float,
    double_charge: bool,
    as_list: bool,
    is_user_refined: bool,
    z_sym_map: dict[int, sp.Symbol],
) -> list[int] | sp.Expr:
    """Project degree buckets onto linear constraints and dress by `(1-t^d)^C`.

    Args:
        deg_buckets (dict): Degree-bucketed `z` exponent dictionary.
        constraints (Sequence[dict[int, int]]): Independent linear constraint
            weight maps `{u: c_u}`.
        user_refined_set (set[int]): User-requested refined node indices.
        order (int | float): Truncation order.
        double_charge (bool): Whether `t` exponents are doubled.
        as_list (bool): Whether to return an unrefined coefficient list.
        is_user_refined (bool): Whether user requested refined output.
        z_sym_map (dict[int, sp.Symbol]): Mapping `{u: z_u}`.

    Returns:
        list[int] | sp.Expr: Projected and dressed Hilbert series.
    """
    order_2x = 2 * order if isinstance(order, int) else int(round(2 * order))
    max_power = order_2x if double_charge else sp.Rational(order_2x, 2)
    shift_deg = sp.Integer(2) if double_charge else sp.Integer(1)

    proj_buckets: dict[
        sp.Expr, dict[tuple[tuple[int, sp.Expr], ...], sp.Rational]
    ] = {}
    for d, inner in deg_buckets.items():
        if d > max_power or not inner:
            continue
        for zk, c_val in inner.items():
            if c_val == 0:
                continue
            exp_dict = dict(zk)
            ok = True
            for w_map in constraints:
                tot_w = sum(
                    c_u * exp_dict.get(u, sp.Integer(0))
                    for u, c_u in w_map.items()
                )
                if tot_w != 0:
                    ok = False
                    break
            if not ok:
                continue
            kept_zk = (
                tuple((u, e_u) for u, e_u in zk if u in user_refined_set)
                if is_user_refined
                else ()
            )
            b_d = proj_buckets.setdefault(d, {})
            nv = b_d.get(kept_zk, sp.Integer(0)) + c_val
            if nv != 0:
                b_d[kept_zk] = nv
            else:
                b_d.pop(kept_zk, None)

    for _ in range(len(constraints)):
        next_buckets: dict[
            sp.Expr, dict[tuple[tuple[int, sp.Expr], ...], sp.Rational]
        ] = {d: dict(b) for d, b in proj_buckets.items() if b}
        for d, b in proj_buckets.items():
            if not b:
                continue
            d_up = d + shift_deg
            if d_up <= max_power:
                b_up = next_buckets.setdefault(d_up, {})
                for zk, c_val in b.items():
                    nv = b_up.get(zk, sp.Integer(0)) - c_val
                    if nv != 0:
                        b_up[zk] = nv
                    else:
                        b_up.pop(zk, None)
        proj_buckets = {d: b for d, b in next_buckets.items() if b}

    if not is_user_refined and as_list:
        out_list = [0] * (order_2x + 1)
        for d, b in proj_buckets.items():
            c_tot = b.get((), sp.Integer(0))
            if c_tot != 0:
                idx_2x = int(d) if double_charge else int(2 * d)
                if 0 <= idx_2x <= order_2x:
                    out_list[idx_2x] = int(c_tot)
        return out_list

    t_sym = sp.Symbol("t", positive=True)
    terms: list[sp.Expr] = []
    for d, b in sorted(proj_buckets.items(), key=lambda x: float(x[0])):
        if d < 0 or d > max_power or not b:
            continue
        t_fac = t_sym**d if d != 0 else sp.Integer(1)
        for zk, c_val in b.items():
            if c_val == 0:
                continue
            facs: list[sp.Expr] = [c_val, t_fac]
            for u, e_u in zk:
                facs.append(z_sym_map[u] ** e_u)
            terms.append(sp.Mul(*facs))
    return sp.Add(*terms) if terms else sp.Integer(0)
