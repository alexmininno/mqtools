"""Numba-accelerated kernels for Coulomb branch magnetic lattice evaluations.

Accelerates conformal dimension calculations and multi-variable polynomial
convolutions over G-monopole flux configurations.
"""

from __future__ import annotations

import numpy as np

# Numba imports
from numba import njit, prange, types
from numba.typed import Dict, List


@njit(cache=True)
def mixing_dim_2x_numba(
    m_u: np.ndarray,
    m_v: np.ndarray,
    edge_weight: int,
    rank_u: int,
    rank_v: int,
    edge_t: int,
) -> int:
    """Evaluates twice the mixing dimension `2*Delta(m_u, m_v)`.

    Calculates the mixing dimension between magnetic charges m_u and m_v
    localized at connected gauge nodes u,v, supporting packed charge pairs
    (q_u, q_v) and SO(2r+1) zero-weight terms encoded in edge_t.

    Args:
        m_u (np.ndarray): Magnetic flux vector at gauge node `u`.
        m_v (np.ndarray): Magnetic flux vector at gauge node `v`.
        edge_weight (int): Edge multiplicity connecting nodes `u` and `v`.
        rank_u (int): Cartan rank of gauge node `u`.
        rank_v (int): Cartan rank of gauge node `v`.
        edge_t (int): Bit-packed edge mode and `(q_u, q_v)` charge pair.

    Returns:
        int: Twice the hypermultiplet mixing dimension `2*Delta(m_u, m_v)`.
    """
    t_mode = edge_t & 0xF
    q_u = (edge_t >> 4) & 0xFFF
    q_v = (edge_t >> 16) & 0xFFF
    sign_flip = (edge_t >> 28) & 1
    if q_u == 0:
        q_u = 1
    if q_v == 0:
        q_v = 1
    if sign_flip == 1:
        q_v = -q_v
    pair_sum = 0
    for i in range(rank_u):
        mu_i = q_u * m_u[i]
        for j in range(rank_v):
            mv_j = q_v * m_v[j]
            val1 = mu_i - mv_j
            if t_mode == 0:
                pair_sum += val1 if val1 > 0 else -val1
            else:
                val2 = mu_i + mv_j
                pair_sum += (val1 if val1 > 0 else -val1) + (
                    val2 if val2 > 0 else -val2
                )
    if t_mode == 2 or t_mode == 4:
        for j in range(rank_v):
            mv_j = q_v * m_v[j]
            pair_sum += mv_j if mv_j > 0 else -mv_j
    if t_mode == 3 or t_mode == 4:
        for i in range(rank_u):
            mu_i = q_u * m_u[i]
            pair_sum += mu_i if mu_i > 0 else -mu_i
    return edge_weight * pair_sum


@njit(cache=True)
def _compute_peeled_bounds_numba(
    num_nodes: int,
    order_2x: int,
    ranks: np.ndarray,
    num_fluxes: np.ndarray,
    flux_arr: np.ndarray,
    dim2_arr: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_w: np.ndarray,
    edge_t: np.ndarray,
    half_integer: int,
    keep_node_flux: int,
    is_branch: bool,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute exact bottom-up and top-down conformal dimension bounds.

    Identifies the degree-1 peelable prefix `0 .. num_peeled - 1` and computes:
    - `sub_min[u, f_u]`: minimum total dimension contributed by all peeled
      children subtrees of node `u` when `u` carries flux `f_u`.
    - `edge_sub_min[v, f_u]`: minimum total dimension contributed by peeled
      child `v` (and its subtree plus edge `(v, u)`) when parent `u` has `f_u`.
    - `out_min[u, f_u]`: minimum dimension contributed by all nodes outside the
      peeled subtree of `u` (including `-cv_shift` in branch mode).
    - `min_tot[u, f_u]`: minimum total dimension across the entire quiver/branch
      for any configuration with flux `f_u` at node `u`.
    - `core_node_min[i]`: minimum of `dim2_arr[i, f_i] + sub_min[i, f_i]` for
      each unpeeled core node `i >= num_peeled`.

    Args:
        num_nodes (int): Number of gauge nodes.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant fluxes per node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        half_integer (int): Bit-shift flag (`1` for half-integer, `0` for
            integer).
        keep_node_flux (int): Retained cut-vertex node index in branch mode.
        is_branch (bool): Whether evaluating a cut-vertex branch.
        max_cv_shift (int): Maximum negative conformal dimension shift at the
            cut vertex.
        cv_shifts (np.ndarray): Per-flux conformal dimension shifts at the cut
            vertex.

    Returns:
        tuple: 8-tuple `(is_peeled, peel_parent, num_peeled, sub_min,
        edge_sub_min, out_min, min_tot, core_node_min)`.
    """
    max_nf = dim2_arr.shape[1] if num_nodes > 0 else 1
    num_edges = len(edge_u)
    inf_val = np.int32(100000000)

    is_peeled = np.zeros(num_nodes, dtype=np.int8)
    peel_parent = np.full(num_nodes, -1, dtype=np.int32)
    num_peeled = 0
    sub_min = np.zeros((num_nodes, max_nf), dtype=np.int32)
    edge_sub_min = np.zeros((num_nodes, max_nf), dtype=np.int32)
    out_min = np.zeros((num_nodes, max_nf), dtype=np.int32)
    min_tot = np.zeros((num_nodes, max_nf), dtype=np.int32)
    core_node_min = np.zeros(num_nodes, dtype=np.int32)

    if num_nodes == 0:
        return (
            is_peeled,
            peel_parent,
            num_peeled,
            sub_min,
            edge_sub_min,
            out_min,
            min_tot,
            core_node_min,
        )

    root_idx = (
        keep_node_flux
        if (is_branch and keep_node_flux != -1)
        else (num_nodes - 1)
    )

    if root_idx == num_nodes - 1 and num_nodes > 1:
        for i in range(num_nodes - 1):
            ok_prev = True
            parent_cand = np.int32(-1)
            mult_parents = False
            for e_idx in range(num_edges):
                u = edge_u[e_idx]
                v = edge_v[e_idx]
                other = np.int32(-1)
                if u == i:
                    other = v
                elif v == i:
                    other = u
                if other != -1 and other != i:
                    if other < i:
                        if is_peeled[other] == 0 or peel_parent[other] != i:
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
            is_peeled[i] = 1
            peel_parent[i] = (
                parent_cand if parent_cand != -1 else np.int32(root_idx)
            )
            num_peeled += 1

    vu_edge_w = np.empty(max(1, num_edges), dtype=np.int32)
    vu_edge_t = np.empty(max(1, num_edges), dtype=np.int32)

    # Bottom-up pass over peeled nodes
    for v in range(num_peeled):
        u = peel_parent[v]
        nf_v = num_fluxes[v]
        nf_u = num_fluxes[u]
        rank_v = np.int32(ranks[v])
        rank_u = np.int32(ranks[u])
        n_vu_edges = 0
        for e_idx in range(num_edges):
            eu = edge_u[e_idx]
            ev = edge_v[e_idx]
            if (eu == v and ev == u) or (eu == u and ev == v):
                vu_edge_w[n_vu_edges] = edge_w[e_idx]
                vu_edge_t[n_vu_edges] = edge_t[e_idx]
                n_vu_edges += 1

        for f_u in range(nf_u):
            best = inf_val
            for f_v in range(nf_v):
                base_v = dim2_arr[v, f_v] + sub_min[v, f_v]
                if base_v >= best:
                    continue
                mix_dim = np.int32(0)
                for k_e in range(n_vu_edges):
                    mix_dim += (
                        mixing_dim_2x_numba(
                            flux_arr[u, f_u],
                            flux_arr[v, f_v],
                            vu_edge_w[k_e],
                            rank_u,
                            rank_v,
                            vu_edge_t[k_e],
                        )
                        >> half_integer
                    )
                val = base_v + mix_dim
                if val < best:
                    best = val
            if best == inf_val:
                best = np.int32(0)
            edge_sub_min[v, f_u] = best
            sub_min[u, f_u] += best

    # Core nodes (num_peeled .. num_nodes - 1)
    sum_core_min = np.int32(0)
    for i in range(num_peeled, num_nodes):
        nf_i = num_fluxes[i]
        c_min = np.int32(0)
        for f_i in range(nf_i):
            val = dim2_arr[i, f_i] + sub_min[i, f_i]
            if f_i == 0 or val < c_min:
                c_min = val
        core_node_min[i] = c_min
        sum_core_min += c_min

    n_cv_shifts = len(cv_shifts)
    for i in range(num_peeled, num_nodes):
        nf_i = num_fluxes[i]
        other_core = sum_core_min - core_node_min[i]
        for f_i in range(nf_i):
            if is_branch:
                if i == root_idx:
                    sh_i = (
                        np.int32(cv_shifts[f_i])
                        if f_i < n_cv_shifts
                        else np.int32(max_cv_shift)
                    )
                else:
                    sh_i = np.int32(max_cv_shift)
            else:
                sh_i = np.int32(0)
            om = other_core - sh_i
            out_min[i, f_i] = om
            min_tot[i, f_i] = om + dim2_arr[i, f_i] + sub_min[i, f_i]

    # Top-down pass over peeled nodes
    for v in range(num_peeled - 1, -1, -1):
        u = peel_parent[v]
        nf_v = num_fluxes[v]
        nf_u = num_fluxes[u]
        rank_v = np.int32(ranks[v])
        rank_u = np.int32(ranks[u])
        n_vu_edges = 0
        for e_idx in range(num_edges):
            eu = edge_u[e_idx]
            ev = edge_v[e_idx]
            if (eu == v and ev == u) or (eu == u and ev == v):
                vu_edge_w[n_vu_edges] = edge_w[e_idx]
                vu_edge_t[n_vu_edges] = edge_t[e_idx]
                n_vu_edges += 1

        for f_v in range(nf_v):
            best_out = inf_val
            sub_v = dim2_arr[v, f_v] + sub_min[v, f_v]
            for f_u in range(nf_u):
                mt_u = min_tot[u, f_u]
                if mt_u > order_2x:
                    continue
                base_u = mt_u - edge_sub_min[v, f_u]
                if base_u + sub_v > order_2x or base_u >= best_out:
                    continue
                mix_dim = np.int32(0)
                for k_e in range(n_vu_edges):
                    mix_dim += (
                        mixing_dim_2x_numba(
                            flux_arr[u, f_u],
                            flux_arr[v, f_v],
                            vu_edge_w[k_e],
                            rank_u,
                            rank_v,
                            vu_edge_t[k_e],
                        )
                        >> half_integer
                    )
                cand = base_u + mix_dim
                if cand < best_out:
                    best_out = cand
            out_min[v, f_v] = best_out
            min_tot[v, f_v] = (
                best_out + sub_v if best_out < inf_val else inf_val
            )

    return (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        out_min,
        min_tot,
        core_node_min,
    )


@njit(cache=True)
def _dp_core_engine_numba(
    num_nodes: int,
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
    offset: int,
    half_integer: int,
    max_mem_gb: float,
    bits_arr: np.ndarray,
    keep_node_flux: int,
    is_branch: bool,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Unified bottom-up leaf-peeling and dynamic-frontier DP engine.

    Peels degree-1 gauge leaves bottom-up via 1D shift-and-add transfer
    matrices before running dynamic-frontier bit-packed DP on any remaining
    cyclic core. Uses 4-limb base-`2^26` arithmetic whenever intermediate or
    final series coefficients exceed `2^26`, preventing `int64` overflow.

    Args:
        num_nodes (int): Number of gauge nodes.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant fluxes per node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer, `0` for
            integer).
        max_mem_gb (float): Memory limit in gigabytes for DP state tables.
        bits_arr (np.ndarray): Bit widths per node.
        keep_node_flux (int): Retained cut-vertex node index in branch mode.
        is_branch (bool): Whether evaluating a cut-vertex branch.
        max_cv_shift (int): Maximum negative conformal dimension shift at the
            cut vertex.
        cv_shifts (np.ndarray): Per-flux conformal dimension shifts at the cut
            vertex.

    Returns:
        tuple[np.ndarray, np.ndarray, bool]: Triple `(out_keys, out_vals,
        is_multilimb)` where `is_multilimb` indicates 4-limb base-`2^26`
        encoding in `out_vals`.

    Raises:
        MemoryError: If the active DP state dictionary exceeds `max_mem_gb`.
    """
    limb_shift = np.int64(26)
    limb_base = np.int64(1) << limb_shift

    if is_branch and keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    eff_order_2x = order_2x + max_cv_shift if is_branch else order_2x
    coeff_width = coeff_arr.shape[2]
    num_edges = len(edge_u)

    if num_nodes == 0:
        arr_size_0 = max(eff_order_2x + offset + 201, coeff_width)
        if is_branch:
            out_k = np.zeros(1, dtype=np.int64)
            out_v = np.zeros((1, arr_size_0), dtype=np.int64)
            out_v[0, offset] = 1
            return out_k, out_v, False
        out_k = np.zeros(1, dtype=np.int64)
        out_v = np.zeros((1, order_2x + 1), dtype=np.int64)
        out_v[0, 0] = 1
        return out_k, out_v, False

    (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        out_min,
        min_tot,
        core_node_min,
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
        half_integer,
        keep_node_flux,
        is_branch,
        max_cv_shift,
        cv_shifts,
    )

    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int32)

    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int32(0)
        for f_idx in range(nf_i):
            d2 = dim2_arr[i, f_idx]
            if d2 < min_d:
                min_d = d2
            mt = min_tot[i, f_idx]
            if mt > order_2x:
                coeff_last_nz[i, f_idx] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                if coeff_arr[i, f_idx, e2] != 0:
                    last_c = np.int32(e2)
                    break
            coeff_last_nz[i, f_idx] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    arr_size = max(
        eff_order_2x + offset - int(min_rem_d2[0]) + 201, coeff_width
    )
    arr_size2 = 2 * arr_size
    arr_size3 = 3 * arr_size
    arr_size4 = 4 * arr_size

    needs_s = np.zeros(num_nodes, dtype=np.int8)
    for v in range(num_peeled):
        p_v = peel_parent[v]
        if p_v >= 0:
            needs_s[p_v] = 1

    s_list = List()
    s_first_list = List()
    s_last_list = List()
    s_has_hi_list = List()
    for i in range(num_nodes):
        if needs_s[i] == 1:
            nf_i = num_fluxes[i]
            s_mat = np.zeros((nf_i, arr_size4), dtype=np.int64)
            sf_arr = np.full(nf_i, arr_size, dtype=np.int32)
            sl_arr = np.full(nf_i, -1, dtype=np.int32)
            sh_arr = np.zeros(nf_i, dtype=np.int8)
            for f_idx in range(nf_i):
                d2 = dim2_arr[i, f_idx]
                last_c = coeff_last_nz[i, f_idx]
                if min_tot[i, f_idx] <= order_2x and last_c >= 0:
                    for e2 in range(last_c + 1):
                        c = coeff_arr[i, f_idx, e2]
                        if c != 0:
                            idx = offset + d2 + e2
                            if 0 <= idx < arr_size:
                                if c >= limb_base or c <= -limb_base:
                                    q0 = (
                                        -((-c) >> limb_shift)
                                        if c < 0
                                        else (c >> limb_shift)
                                    )
                                    r0 = c - (q0 << limb_shift)
                                    q1 = (
                                        -((-q0) >> limb_shift)
                                        if q0 < 0
                                        else (q0 >> limb_shift)
                                    )
                                    r1 = q0 - (q1 << limb_shift)
                                    s_mat[f_idx, idx] = r0
                                    s_mat[f_idx, arr_size + idx] = r1
                                    s_mat[f_idx, arr_size2 + idx] = q1
                                    sh_arr[f_idx] = 1
                                else:
                                    s_mat[f_idx, idx] = c
                                if idx < sf_arr[f_idx]:
                                    sf_arr[f_idx] = idx
                                if idx > sl_arr[f_idx]:
                                    sl_arr[f_idx] = idx
            s_list.append(s_mat)
            s_first_list.append(sf_arr)
            s_last_list.append(sl_arr)
            s_has_hi_list.append(sh_arr)
        else:
            s_list.append(np.zeros((1, 1), dtype=np.int64))
            s_first_list.append(np.zeros(1, dtype=np.int32))
            s_last_list.append(np.full(1, -1, dtype=np.int32))
            s_has_hi_list.append(np.zeros(1, dtype=np.int8))

    if num_peeled > 0:
        rem_sub = sub_min.copy()
        m_buf_size = arr_size + offset
        m_buf_size2 = 2 * m_buf_size
        m_buf_size3 = 3 * m_buf_size
        m_buf = np.zeros(4 * m_buf_size, dtype=np.int64)
        new_su_row = np.zeros(arr_size4, dtype=np.int64)

        for v in range(num_peeled):
            u = peel_parent[v]
            nf_v = num_fluxes[v]
            nf_u = num_fluxes[u]
            rank_v = np.int32(ranks[v])
            rank_u = np.int32(ranks[u])

            # Collect edges connecting v and u
            vu_edge_w = np.empty(num_edges, dtype=np.int32)
            vu_edge_t = np.empty(num_edges, dtype=np.int32)
            n_vu_edges = 0
            for e_idx in range(num_edges):
                eu = edge_u[e_idx]
                ev = edge_v[e_idx]
                if (eu == v and ev == u) or (eu == u and ev == v):
                    vu_edge_w[n_vu_edges] = edge_w[e_idx]
                    vu_edge_t[n_vu_edges] = edge_t[e_idx]
                    n_vu_edges += 1

            s_u = s_list[u]
            sf_u = s_first_list[u]
            sl_u = s_last_list[u]
            sh_u = s_has_hi_list[u]

            valid_fv = np.empty(nf_v, dtype=np.int32)
            n_valid_fv = 0
            if needs_s[v] == 1:
                s_v = s_list[v]
                sf_v = s_first_list[v]
                sl_v = s_last_list[v]
                sh_v = s_has_hi_list[v]
                for f_v in range(nf_v):
                    if sf_v[f_v] <= sl_v[f_v]:
                        valid_fv[n_valid_fv] = f_v
                        n_valid_fv += 1
            else:
                for f_v in range(nf_v):
                    if (
                        min_tot[v, f_v] <= order_2x
                        and coeff_last_nz[v, f_v] >= 0
                    ):
                        valid_fv[n_valid_fv] = f_v
                        n_valid_fv += 1

            for f_u in range(nf_u):
                rem_sub[u, f_u] -= edge_sub_min[v, f_u]
                u_first = sf_u[f_u]
                u_last = sl_u[f_u]
                if u_first > u_last or min_tot[u, f_u] > order_2x:
                    continue

                max_u_idx = min(
                    arr_size - 1,
                    offset + order_2x - out_min[u, f_u] - rem_sub[u, f_u],
                )
                max_m_shift = max_u_idx - u_first
                m_first = m_buf_size
                m_last = -1
                any_v_hi = np.int8(0)

                if needs_s[v] == 0:
                    for idx_fv in range(n_valid_fv):
                        f_v = valid_fv[idx_fv]
                        mix_dim = np.int32(0)
                        for k_e in range(n_vu_edges):
                            mix_dim += (
                                mixing_dim_2x_numba(
                                    flux_arr[u, f_u],
                                    flux_arr[v, f_v],
                                    vu_edge_w[k_e],
                                    rank_u,
                                    rank_v,
                                    vu_edge_t[k_e],
                                )
                                >> half_integer
                            )
                        tot_shift = dim2_arr[v, f_v] + mix_dim
                        if tot_shift > max_m_shift:
                            continue
                        last_c = coeff_last_nz[v, f_v]
                        lim_e2 = min(last_c, max_m_shift - tot_shift)
                        base_m = offset + tot_shift
                        for e2 in range(lim_e2 + 1):
                            c2 = coeff_arr[v, f_v, e2]
                            if c2 != 0:
                                m_idx = base_m + e2
                                if 0 <= m_idx < m_buf_size:
                                    m_buf[m_idx] += c2
                                    if m_idx < m_first:
                                        m_first = m_idx
                                    if m_idx > m_last:
                                        m_last = m_idx
                else:
                    s_v = s_list[v]
                    sf_v = s_first_list[v]
                    sl_v = s_last_list[v]
                    sh_v = s_has_hi_list[v]
                    for idx_fv in range(n_valid_fv):
                        f_v = valid_fv[idx_fv]
                        vf = sf_v[f_v]
                        vl = sl_v[f_v]
                        mix_dim = np.int32(0)
                        for k_e in range(n_vu_edges):
                            mix_dim += (
                                mixing_dim_2x_numba(
                                    flux_arr[u, f_u],
                                    flux_arr[v, f_v],
                                    vu_edge_w[k_e],
                                    rank_u,
                                    rank_v,
                                    vu_edge_t[k_e],
                                )
                                >> half_integer
                            )
                        if (vf - offset) + mix_dim > max_m_shift:
                            continue
                        lim_e1 = min(vl, offset + max_m_shift - mix_dim)
                        if sh_v[f_v] == 0:
                            for e1 in range(vf, lim_e1 + 1):
                                c1 = s_v[f_v, e1]
                                if c1 != 0:
                                    m_idx = e1 + mix_dim
                                    if 0 <= m_idx < m_buf_size:
                                        m_buf[m_idx] += c1
                                        if m_idx < m_first:
                                            m_first = m_idx
                                        if m_idx > m_last:
                                            m_last = m_idx
                        else:
                            any_v_hi = np.int8(1)
                            for e1 in range(vf, lim_e1 + 1):
                                c0 = s_v[f_v, e1]
                                c1 = s_v[f_v, arr_size + e1]
                                c2 = s_v[f_v, arr_size2 + e1]
                                c3 = s_v[f_v, arr_size3 + e1]
                                if c0 != 0 or c1 != 0 or c2 != 0 or c3 != 0:
                                    m_idx = e1 + mix_dim
                                    if 0 <= m_idx < m_buf_size:
                                        m_buf[m_idx] += c0
                                        m_buf[m_buf_size + m_idx] += c1
                                        m_buf[m_buf_size2 + m_idx] += c2
                                        m_buf[m_buf_size3 + m_idx] += c3
                                        if m_idx < m_first:
                                            m_first = m_idx
                                        if m_idx > m_last:
                                            m_last = m_idx

                if m_first > m_last:
                    for e_u in range(u_first, u_last + 1):
                        s_u[f_u, e_u] = 0
                        if sh_u[f_u] != 0:
                            s_u[f_u, arr_size + e_u] = 0
                            s_u[f_u, arr_size2 + e_u] = 0
                            s_u[f_u, arr_size3 + e_u] = 0
                    sf_u[f_u] = arr_size
                    sl_u[f_u] = -1
                    sh_u[f_u] = 0
                    continue

                # Normalize m_buf on [m_first, m_last]
                m_has_hi = np.int8(0)
                for m_idx in range(m_first, m_last + 1):
                    v0 = m_buf[m_idx]
                    v1 = (
                        m_buf[m_buf_size + m_idx]
                        if any_v_hi != 0
                        else np.int64(0)
                    )
                    v2 = (
                        m_buf[m_buf_size2 + m_idx]
                        if any_v_hi != 0
                        else np.int64(0)
                    )
                    v3 = (
                        m_buf[m_buf_size3 + m_idx]
                        if any_v_hi != 0
                        else np.int64(0)
                    )
                    if (
                        v0 >= limb_base
                        or v0 <= -limb_base
                        or v1 != 0
                        or v2 != 0
                        or v3 != 0
                    ):
                        q0 = (
                            -((-v0) >> limb_shift)
                            if v0 < 0
                            else (v0 >> limb_shift)
                        )
                        r0 = v0 - (q0 << limb_shift)
                        v1 += q0
                        q1 = (
                            -((-v1) >> limb_shift)
                            if v1 < 0
                            else (v1 >> limb_shift)
                        )
                        r1 = v1 - (q1 << limb_shift)
                        v2 += q1
                        q2 = (
                            -((-v2) >> limb_shift)
                            if v2 < 0
                            else (v2 >> limb_shift)
                        )
                        r2 = v2 - (q2 << limb_shift)
                        r3 = v3 + q2
                        m_buf[m_idx] = r0
                        m_buf[m_buf_size + m_idx] = r1
                        m_buf[m_buf_size2 + m_idx] = r2
                        m_buf[m_buf_size3 + m_idx] = r3
                        if r1 != 0 or r2 != 0 or r3 != 0:
                            m_has_hi = np.int8(1)

                new_first = arr_size
                new_last = -1
                if sh_u[f_u] == 0 and m_has_hi == 0:
                    for e_u in range(u_first, u_last + 1):
                        cu = s_u[f_u, e_u]
                        if cu == 0:
                            continue
                        lim_m = min(m_last, offset + max_u_idx - e_u)
                        for m_idx in range(m_first, lim_m + 1):
                            cm = m_buf[m_idx]
                            if cm != 0:
                                dst = e_u + m_idx - offset
                                if 0 <= dst <= max_u_idx:
                                    new_su_row[dst] += cu * cm
                                    if dst < new_first:
                                        new_first = dst
                                    if dst > new_last:
                                        new_last = dst
                else:
                    for e_u in range(u_first, u_last + 1):
                        u0 = s_u[f_u, e_u]
                        u1 = s_u[f_u, arr_size + e_u]
                        u2 = s_u[f_u, arr_size2 + e_u]
                        u3 = s_u[f_u, arr_size3 + e_u]
                        if u0 == 0 and u1 == 0 and u2 == 0 and u3 == 0:
                            continue
                        lim_m = min(m_last, offset + max_u_idx - e_u)
                        for m_idx in range(m_first, lim_m + 1):
                            m0 = m_buf[m_idx]
                            m1 = m_buf[m_buf_size + m_idx]
                            m2 = m_buf[m_buf_size2 + m_idx]
                            m3 = m_buf[m_buf_size3 + m_idx]
                            if m0 == 0 and m1 == 0 and m2 == 0 and m3 == 0:
                                continue
                            dst = e_u + m_idx - offset
                            if 0 <= dst <= max_u_idx:
                                new_su_row[dst] += u0 * m0
                                new_su_row[arr_size + dst] += u0 * m1 + u1 * m0
                                new_su_row[arr_size2 + dst] += (
                                    u0 * m2 + u1 * m1 + u2 * m0
                                )
                                new_su_row[arr_size3 + dst] += (
                                    u0 * m3 + u1 * m2 + u2 * m1 + u3 * m0
                                )
                                if dst < new_first:
                                    new_first = dst
                                if dst > new_last:
                                    new_last = dst

                for m_idx in range(m_first, m_last + 1):
                    m_buf[m_idx] = 0
                    if m_has_hi != 0 or any_v_hi != 0:
                        m_buf[m_buf_size + m_idx] = 0
                        m_buf[m_buf_size2 + m_idx] = 0
                        m_buf[m_buf_size3 + m_idx] = 0
                for e_u in range(u_first, u_last + 1):
                    s_u[f_u, e_u] = 0
                    if sh_u[f_u] != 0:
                        s_u[f_u, arr_size + e_u] = 0
                        s_u[f_u, arr_size2 + e_u] = 0
                        s_u[f_u, arr_size3 + e_u] = 0

                conv_had_hi = sh_u[f_u] != 0 or m_has_hi != 0
                new_u_hi = np.int8(0)
                act_first = arr_size
                act_last = -1
                if new_first <= new_last:
                    for dst in range(new_first, new_last + 1):
                        w0 = new_su_row[dst]
                        w1 = (
                            new_su_row[arr_size + dst]
                            if conv_had_hi
                            else np.int64(0)
                        )
                        w2 = (
                            new_su_row[arr_size2 + dst]
                            if conv_had_hi
                            else np.int64(0)
                        )
                        w3 = (
                            new_su_row[arr_size3 + dst]
                            if conv_had_hi
                            else np.int64(0)
                        )
                        new_su_row[dst] = 0
                        if conv_had_hi:
                            new_su_row[arr_size + dst] = 0
                            new_su_row[arr_size2 + dst] = 0
                            new_su_row[arr_size3 + dst] = 0
                        if (
                            w0 >= limb_base
                            or w0 <= -limb_base
                            or w1 != 0
                            or w2 != 0
                            or w3 != 0
                        ):
                            q0 = (
                                -((-w0) >> limb_shift)
                                if w0 < 0
                                else (w0 >> limb_shift)
                            )
                            r0 = w0 - (q0 << limb_shift)
                            w1 += q0
                            q1 = (
                                -((-w1) >> limb_shift)
                                if w1 < 0
                                else (w1 >> limb_shift)
                            )
                            r1 = w1 - (q1 << limb_shift)
                            w2 += q1
                            q2 = (
                                -((-w2) >> limb_shift)
                                if w2 < 0
                                else (w2 >> limb_shift)
                            )
                            r2 = w2 - (q2 << limb_shift)
                            r3 = w3 + q2
                            s_u[f_u, dst] = r0
                            s_u[f_u, arr_size + dst] = r1
                            s_u[f_u, arr_size2 + dst] = r2
                            s_u[f_u, arr_size3 + dst] = r3
                            if r1 != 0 or r2 != 0 or r3 != 0:
                                new_u_hi = np.int8(1)
                            if r0 != 0 or r1 != 0 or r2 != 0 or r3 != 0:
                                if dst < act_first:
                                    act_first = dst
                                if dst > act_last:
                                    act_last = dst
                        else:
                            s_u[f_u, dst] = w0
                            if w0 != 0:
                                if dst < act_first:
                                    act_first = dst
                                if dst > act_last:
                                    act_last = dst
                sf_u[f_u] = act_first
                sl_u[f_u] = act_last
                sh_u[f_u] = new_u_hi

            if needs_s[v] == 1:
                s_list[v] = np.zeros((1, 1), dtype=np.int64)
                s_first_list[v] = np.zeros(1, dtype=np.int32)
                s_last_list[v] = np.full(1, -1, dtype=np.int32)
                s_has_hi_list[v] = np.zeros(1, dtype=np.int8)

    # Fast return when the entire quiver/branch peeled down to a single root!
    if num_peeled == num_nodes - 1 and needs_s[num_nodes - 1] == 1:
        root = num_nodes - 1
        s_root = s_list[root]
        sh_root = s_has_hi_list[root]
        nf_root = num_fluxes[root]
        if is_branch:
            out_keys = np.arange(nf_root, dtype=np.int64)
            needs_multi = False
            for f_r in range(nf_root):
                if sh_root[f_r] != 0:
                    for idx_c in range(arr_size):
                        r2 = s_root[f_r, arr_size2 + idx_c]
                        r3 = s_root[f_r, arr_size3 + idx_c]
                        if r3 != 0 or r2 >= 1024 or r2 <= -1024:
                            needs_multi = True
                            break
                if needs_multi:
                    break
            if needs_multi:
                return out_keys, s_root, True
            out_1limb = np.zeros((nf_root, arr_size), dtype=np.int64)
            for f_r in range(nf_root):
                if sh_root[f_r] == 0:
                    for idx_c in range(arr_size):
                        out_1limb[f_r, idx_c] = s_root[f_r, idx_c]
                else:
                    for idx_c in range(arr_size):
                        r0 = s_root[f_r, idx_c]
                        r1 = s_root[f_r, arr_size + idx_c]
                        r2 = s_root[f_r, arr_size2 + idx_c]
                        out_1limb[f_r, idx_c] = (
                            r0 + (r1 << limb_shift) + (r2 << np.int64(52))
                        )
            return out_keys, out_1limb, False

        out_len = order_2x + 1
        tot_4 = np.zeros((1, 4 * out_len), dtype=np.int64)
        for f_r in range(nf_root):
            if sh_root[f_r] == 0:
                for e in range(out_len):
                    if e + offset < arr_size:
                        tot_4[0, e] += s_root[f_r, e + offset]
            else:
                for e in range(out_len):
                    if e + offset < arr_size:
                        tot_4[0, e] += s_root[f_r, e + offset]
                        tot_4[0, out_len + e] += s_root[
                            f_r, arr_size + e + offset
                        ]
                        tot_4[0, 2 * out_len + e] += s_root[
                            f_r, arr_size2 + e + offset
                        ]
                        tot_4[0, 3 * out_len + e] += s_root[
                            f_r, arr_size3 + e + offset
                        ]
        needs_multi_tot = False
        for e in range(out_len):
            v0 = tot_4[0, e]
            v1 = tot_4[0, out_len + e]
            v2 = tot_4[0, 2 * out_len + e]
            v3 = tot_4[0, 3 * out_len + e]
            q0 = -((-v0) >> limb_shift) if v0 < 0 else (v0 >> limb_shift)
            r0 = v0 - (q0 << limb_shift)
            v1 += q0
            q1 = -((-v1) >> limb_shift) if v1 < 0 else (v1 >> limb_shift)
            r1 = v1 - (q1 << limb_shift)
            v2 += q1
            q2 = -((-v2) >> limb_shift) if v2 < 0 else (v2 >> limb_shift)
            r2 = v2 - (q2 << limb_shift)
            r3 = v3 + q2
            tot_4[0, e] = r0
            tot_4[0, out_len + e] = r1
            tot_4[0, 2 * out_len + e] = r2
            tot_4[0, 3 * out_len + e] = r3
            if r3 != 0 or r2 >= 1024 or r2 <= -1024:
                needs_multi_tot = True
        if needs_multi_tot:
            return np.zeros(1, dtype=np.int64), tot_4, True
        total_res = np.zeros((1, out_len), dtype=np.int64)
        for e in range(out_len):
            r0 = tot_4[0, e]
            r1 = tot_4[0, out_len + e]
            r2 = tot_4[0, 2 * out_len + e]
            total_res[0, e] = r0 + (r1 << limb_shift) + (r2 << np.int64(52))
        return np.zeros(1, dtype=np.int64), total_res, False

    # Phase 2: Dynamic-frontier bit-packed DP on remaining core nodes
    # (num_peeled .. num_nodes - 1)
    frontier_nodes = np.full((num_nodes, num_nodes), -1, dtype=np.int32)
    frontier_len = np.zeros(num_nodes, dtype=np.int32)
    step_shifts = np.zeros((num_nodes, num_nodes), dtype=np.int64)
    step_masks = np.zeros((num_nodes, num_nodes), dtype=np.int64)
    node_pos_in_step = np.full((num_nodes, num_nodes), -1, dtype=np.int32)

    for i in range(num_peeled, num_nodes):
        cnt = np.int32(0)
        curr_shift = np.int64(0)
        for j in range(num_peeled, i + 1):
            keep_j = False
            if is_branch and j == keep_node_flux:
                keep_j = True
            else:
                for e_idx in range(num_edges):
                    u = edge_u[e_idx]
                    v = edge_v[e_idx]
                    if (u == j and v > i) or (v == j and u > i):
                        keep_j = True
                        break
            if keep_j:
                frontier_nodes[i, cnt] = j
                step_shifts[i, cnt] = curr_shift
                b_j = np.int64(bits_arr[j])
                step_masks[i, cnt] = (np.int64(1) << b_j) - 1
                node_pos_in_step[i, j] = cnt
                curr_shift += b_j
                cnt += 1
        frontier_len[i] = cnt

    states = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    state_bounds = Dict.empty(key_type=types.int64, value_type=types.int64)
    init_series = np.zeros(arr_size4, dtype=np.int64)
    init_series[offset] = 1
    states[np.int64(0)] = init_series
    state_bounds[np.int64(0)] = (np.int64(offset) << np.int64(32)) | np.int64(
        offset
    )

    bytes_per_state = arr_size4 * 8 + 128
    max_bytes = max_mem_gb * 1024 * 1024 * 1024
    active_f = np.zeros(num_nodes, dtype=np.int32)

    inc_other = np.empty(num_edges, dtype=np.int32)
    inc_w = np.empty(num_edges, dtype=np.int32)
    inc_t = np.empty(num_edges, dtype=np.int32)

    for i in range(num_peeled, num_nodes):
        new_states = Dict.empty(key_type=types.int64, value_type=types.int64[:])
        new_bounds = Dict.empty(key_type=types.int64, value_type=types.int64)
        flux_count = num_fluxes[i]
        rank_i = np.int32(ranks[i])

        n_inc = 0
        for e_idx in range(num_edges):
            u = edge_u[e_idx]
            v = edge_v[e_idx]
            prev_node = -1
            if v == i and num_peeled <= u < i:
                prev_node = u
            elif u == i and num_peeled <= v < i:
                prev_node = v
            if prev_node != -1:
                inc_other[n_inc] = prev_node
                inc_w[n_inc] = edge_w[e_idx]
                inc_t[n_inc] = edge_t[e_idx]
                n_inc += 1

        max_step_idx = min(
            arr_size - 1, offset + eff_order_2x - min_rem_d2[i + 1]
        )
        i_pos = node_pos_in_step[i, i]
        i_shift = step_shifts[i, i_pos] if i_pos != -1 else np.int64(0)
        has_peeled_i = needs_s[i] == 1

        for prev_key, prev_series in states.items():
            b_packed = state_bounds[prev_key]
            p_has_hi = (b_packed >> np.int64(60)) & np.int64(1)
            p_first = np.int32((b_packed >> np.int64(32)) & np.int64(0xFFFFFFF))
            p_last = np.int32(b_packed & np.int64(0xFFFFFFFF))
            if p_first > p_last:
                continue

            base_new_key = np.int64(0)
            if i > num_peeled:
                prev_flen = frontier_len[i - 1]
                for k_f in range(prev_flen):
                    u_node = frontier_nodes[i - 1, k_f]
                    f_val = np.int32(
                        (prev_key >> step_shifts[i - 1, k_f])
                        & step_masks[i - 1, k_f]
                    )
                    active_f[u_node] = f_val
                    pos_cur = node_pos_in_step[i, u_node]
                    if pos_cur != -1:
                        base_new_key |= (
                            np.int64(f_val) << step_shifts[i, pos_cur]
                        )

            for f_idx in range(flux_count):
                mix_dim = np.int32(0)
                for k_e in range(n_inc):
                    other = inc_other[k_e]
                    mix_dim += (
                        mixing_dim_2x_numba(
                            flux_arr[i, f_idx],
                            flux_arr[other, active_f[other]],
                            inc_w[k_e],
                            rank_i,
                            ranks[other],
                            inc_t[k_e],
                        )
                        >> half_integer
                    )

                if not has_peeled_i:
                    d2 = dim2_arr[i, f_idx]
                    last_c = coeff_last_nz[i, f_idx]
                    if d2 > eff_order_2x or last_c < 0:
                        continue
                    extra_dim = d2 + mix_dim
                    if p_first + extra_dim > max_step_idx:
                        continue

                    new_key = (
                        base_new_key | (np.int64(f_idx) << i_shift)
                        if i_pos != -1
                        else base_new_key
                    )

                    if new_key not in new_states:
                        target = np.zeros(arr_size4, dtype=np.int64)
                        new_states[new_key] = target
                        t_first = np.int32(arr_size)
                        t_last = np.int32(-1)
                        t_hi = np.int64(0)
                    else:
                        target = new_states[new_key]
                        tb = new_bounds[new_key]
                        t_hi = (tb >> np.int64(60)) & np.int64(1)
                        t_first = np.int32(
                            (tb >> np.int64(32)) & np.int64(0xFFFFFFF)
                        )
                        t_last = np.int32(tb & np.int64(0xFFFFFFFF))

                    p_coeffs = coeff_arr[i, f_idx]
                    lim_e1 = min(p_last, max_step_idx - extra_dim)
                    if p_has_hi == 0:
                        for e1 in range(p_first, lim_e1 + 1):
                            c1 = prev_series[e1]
                            if c1 == 0:
                                continue
                            lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                            for e2 in range(lim_e2 + 1):
                                c2 = p_coeffs[e2]
                                if c2 != 0:
                                    e_final = e1 + e2 + extra_dim
                                    if 0 <= e_final < arr_size:
                                        target[e_final] += c1 * c2
                                        if e_final < t_first:
                                            t_first = np.int32(e_final)
                                        if e_final > t_last:
                                            t_last = np.int32(e_final)
                    else:
                        t_hi = np.int64(1)
                        for e1 in range(p_first, lim_e1 + 1):
                            u0 = prev_series[e1]
                            u1 = prev_series[arr_size + e1]
                            u2 = prev_series[arr_size2 + e1]
                            u3 = prev_series[arr_size3 + e1]
                            if u0 == 0 and u1 == 0 and u2 == 0 and u3 == 0:
                                continue
                            lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                            for e2 in range(lim_e2 + 1):
                                c2 = p_coeffs[e2]
                                if c2 != 0:
                                    e_final = e1 + e2 + extra_dim
                                    if 0 <= e_final < arr_size:
                                        target[e_final] += u0 * c2
                                        target[arr_size + e_final] += u1 * c2
                                        target[arr_size2 + e_final] += u2 * c2
                                        target[arr_size3 + e_final] += u3 * c2
                                        if e_final < t_first:
                                            t_first = np.int32(e_final)
                                        if e_final > t_last:
                                            t_last = np.int32(e_final)

                    new_bounds[new_key] = (
                        (t_hi << np.int64(60))
                        | (np.int64(t_first) << np.int64(32))
                        | np.int64(t_last & 0xFFFFFFFF)
                    )
                else:
                    s_i = s_list[i]
                    sf = s_first_list[i][f_idx]
                    sl = s_last_list[i][f_idx]
                    sh = s_has_hi_list[i][f_idx]
                    if sf > sl:
                        continue
                    shift_i = mix_dim - offset
                    if p_first + sf + shift_i > max_step_idx:
                        continue

                    new_key = (
                        base_new_key | (np.int64(f_idx) << i_shift)
                        if i_pos != -1
                        else base_new_key
                    )

                    if new_key not in new_states:
                        target = np.zeros(arr_size4, dtype=np.int64)
                        new_states[new_key] = target
                        t_first = np.int32(arr_size)
                        t_last = np.int32(-1)
                        t_hi = np.int64(0)
                    else:
                        target = new_states[new_key]
                        tb = new_bounds[new_key]
                        t_hi = (tb >> np.int64(60)) & np.int64(1)
                        t_first = np.int32(
                            (tb >> np.int64(32)) & np.int64(0xFFFFFFF)
                        )
                        t_last = np.int32(tb & np.int64(0xFFFFFFFF))

                    lim_e1 = min(p_last, max_step_idx - sf - shift_i)
                    if p_has_hi == 0 and sh == 0:
                        for e1 in range(p_first, lim_e1 + 1):
                            c1 = prev_series[e1]
                            if c1 == 0:
                                continue
                            lim_e2 = min(sl, max_step_idx - shift_i - e1)
                            for e2 in range(sf, lim_e2 + 1):
                                c2 = s_i[f_idx, e2]
                                if c2 != 0:
                                    e_final = e1 + e2 + shift_i
                                    if 0 <= e_final < arr_size:
                                        target[e_final] += c1 * c2
                                        if e_final < t_first:
                                            t_first = np.int32(e_final)
                                        if e_final > t_last:
                                            t_last = np.int32(e_final)
                    else:
                        t_hi = np.int64(1)
                        for e1 in range(p_first, lim_e1 + 1):
                            u0 = prev_series[e1]
                            u1 = prev_series[arr_size + e1]
                            u2 = prev_series[arr_size2 + e1]
                            u3 = prev_series[arr_size3 + e1]
                            if u0 == 0 and u1 == 0 and u2 == 0 and u3 == 0:
                                continue
                            lim_e2 = min(sl, max_step_idx - shift_i - e1)
                            for e2 in range(sf, lim_e2 + 1):
                                m0 = s_i[f_idx, e2]
                                m1 = s_i[f_idx, arr_size + e2]
                                m2 = s_i[f_idx, arr_size2 + e2]
                                m3 = s_i[f_idx, arr_size3 + e2]
                                if m0 == 0 and m1 == 0 and m2 == 0 and m3 == 0:
                                    continue
                                e_final = e1 + e2 + shift_i
                                if 0 <= e_final < arr_size:
                                    target[e_final] += u0 * m0
                                    target[arr_size + e_final] += (
                                        u0 * m1 + u1 * m0
                                    )
                                    target[arr_size2 + e_final] += (
                                        u0 * m2 + u1 * m1 + u2 * m0
                                    )
                                    target[arr_size3 + e_final] += (
                                        u0 * m3 + u1 * m2 + u2 * m1 + u3 * m0
                                    )
                                    if e_final < t_first:
                                        t_first = np.int32(e_final)
                                    if e_final > t_last:
                                        t_last = np.int32(e_final)

                    new_bounds[new_key] = (
                        (t_hi << np.int64(60))
                        | (np.int64(t_first) << np.int64(32))
                        | np.int64(t_last & 0xFFFFFFFF)
                    )

        # Normalize all states in new_states at end of step i
        for nk, nser in new_states.items():
            tb = new_bounds[nk]
            t_hi_in = (tb >> np.int64(60)) & np.int64(1)
            tf = np.int32((tb >> np.int64(32)) & np.int64(0xFFFFFFF))
            tl = np.int32(tb & np.int64(0xFFFFFFFF))
            if tf > tl:
                continue
            has_hi_out = np.int64(0)
            for idx_e in range(tf, tl + 1):
                w0 = nser[idx_e]
                w1 = nser[arr_size + idx_e] if t_hi_in != 0 else np.int64(0)
                w2 = nser[arr_size2 + idx_e] if t_hi_in != 0 else np.int64(0)
                w3 = nser[arr_size3 + idx_e] if t_hi_in != 0 else np.int64(0)
                if (
                    w0 >= limb_base
                    or w0 <= -limb_base
                    or w1 != 0
                    or w2 != 0
                    or w3 != 0
                ):
                    q0 = (
                        -((-w0) >> limb_shift) if w0 < 0 else (w0 >> limb_shift)
                    )
                    r0 = w0 - (q0 << limb_shift)
                    w1 += q0
                    q1 = (
                        -((-w1) >> limb_shift) if w1 < 0 else (w1 >> limb_shift)
                    )
                    r1 = w1 - (q1 << limb_shift)
                    w2 += q1
                    q2 = (
                        -((-w2) >> limb_shift) if w2 < 0 else (w2 >> limb_shift)
                    )
                    r2 = w2 - (q2 << limb_shift)
                    r3 = w3 + q2
                    nser[idx_e] = r0
                    nser[arr_size + idx_e] = r1
                    nser[arr_size2 + idx_e] = r2
                    nser[arr_size3 + idx_e] = r3
                    if r1 != 0 or r2 != 0 or r3 != 0:
                        has_hi_out = np.int64(1)
            new_bounds[nk] = (
                (has_hi_out << np.int64(60))
                | (np.int64(tf) << np.int64(32))
                | np.int64(tl & 0xFFFFFFFF)
            )

        states = new_states
        state_bounds = new_bounds
        if max_mem_gb > 0 and len(states) * bytes_per_state > max_bytes:
            raise MemoryError("DP states exceeded memory limit")

    if is_branch:
        num_states = len(states)
        out_keys = np.zeros(num_states, dtype=np.int64)
        last_step = num_nodes - 1
        k_pos = node_pos_in_step[last_step, keep_node_flux]
        shift_val = (
            step_shifts[last_step, k_pos] if k_pos != -1 else np.int64(0)
        )
        mask_val = (
            step_masks[last_step, k_pos]
            if k_pos != -1
            else (np.int64(1) << np.int64(bits_arr[keep_node_flux])) - 1
        )
        needs_multi_br = False
        for k, v in states.items():
            tb = state_bounds[k]
            if ((tb >> np.int64(60)) & np.int64(1)) != 0:
                for idx_c in range(arr_size):
                    r2 = v[arr_size2 + idx_c]
                    r3 = v[arr_size3 + idx_c]
                    if r3 != 0 or r2 >= 1024 or r2 <= -1024:
                        needs_multi_br = True
                        break
            if needs_multi_br:
                break
        if needs_multi_br:
            out_vals_4 = np.zeros((num_states, arr_size4), dtype=np.int64)
            for idx, (k, v) in enumerate(states.items()):
                out_keys[idx] = (k >> shift_val) & mask_val
                out_vals_4[idx] = v
            return out_keys, out_vals_4, True
        out_vals = np.zeros((num_states, arr_size), dtype=np.int64)
        for idx, (k, v) in enumerate(states.items()):
            out_keys[idx] = (k >> shift_val) & mask_val
            tb = state_bounds[k]
            if ((tb >> np.int64(60)) & np.int64(1)) == 0:
                for idx_c in range(arr_size):
                    out_vals[idx, idx_c] = v[idx_c]
            else:
                for idx_c in range(arr_size):
                    r0 = v[idx_c]
                    r1 = v[arr_size + idx_c]
                    r2 = v[arr_size2 + idx_c]
                    out_vals[idx, idx_c] = (
                        r0 + (r1 << limb_shift) + (r2 << np.int64(52))
                    )
        return out_keys, out_vals, False

    out_len = order_2x + 1
    tot_4 = np.zeros((1, 4 * out_len), dtype=np.int64)
    for k, series in states.items():
        tb = state_bounds[k]
        if ((tb >> np.int64(60)) & np.int64(1)) == 0:
            for e in range(out_len):
                if e + offset < arr_size:
                    tot_4[0, e] += series[e + offset]
        else:
            for e in range(out_len):
                if e + offset < arr_size:
                    tot_4[0, e] += series[e + offset]
                    tot_4[0, out_len + e] += series[arr_size + e + offset]
                    tot_4[0, 2 * out_len + e] += series[arr_size2 + e + offset]
                    tot_4[0, 3 * out_len + e] += series[arr_size3 + e + offset]

    needs_multi_tot = False
    for e in range(out_len):
        v0 = tot_4[0, e]
        v1 = tot_4[0, out_len + e]
        v2 = tot_4[0, 2 * out_len + e]
        v3 = tot_4[0, 3 * out_len + e]
        q0 = -((-v0) >> limb_shift) if v0 < 0 else (v0 >> limb_shift)
        r0 = v0 - (q0 << limb_shift)
        v1 += q0
        q1 = -((-v1) >> limb_shift) if v1 < 0 else (v1 >> limb_shift)
        r1 = v1 - (q1 << limb_shift)
        v2 += q1
        q2 = -((-v2) >> limb_shift) if v2 < 0 else (v2 >> limb_shift)
        r2 = v2 - (q2 << limb_shift)
        r3 = v3 + q2
        tot_4[0, e] = r0
        tot_4[0, out_len + e] = r1
        tot_4[0, 2 * out_len + e] = r2
        tot_4[0, 3 * out_len + e] = r3
        if r3 != 0 or r2 >= 1024 or r2 <= -1024:
            needs_multi_tot = True
    if needs_multi_tot:
        return np.zeros(1, dtype=np.int64), tot_4, True

    total_res = np.zeros((1, out_len), dtype=np.int64)
    for e in range(out_len):
        r0 = tot_4[0, e]
        r1 = tot_4[0, out_len + e]
        r2 = tot_4[0, 2 * out_len + e]
        total_res[0, e] = r0 + (r1 << limb_shift) + (r2 << np.int64(52))
    return np.zeros(1, dtype=np.int64), total_res, False


@njit(parallel=True, cache=True)
def _dp_core_engine_parallel_numba(
    num_nodes: int,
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
    offset: int,
    half_integer: int,
    max_mem_gb: float,
    bits_arr: np.ndarray,
    keep_node_flux: int,
    is_branch: bool,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
    num_cpus: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Parallel bottom-up leaf-peeling and dynamic-frontier DP engine.

    Parallelizes leaf-peeling transfer-matrix rows and dynamic-frontier state
    transitions across `num_cpus` worker threads using cyclic strided chunks
    and 4-limb base-`2^26` exact integer arithmetic.

    Args:
        num_nodes (int): Number of gauge nodes.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant fluxes per node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer, `0` for
            integer).
        max_mem_gb (float): Memory limit in gigabytes for DP state tables.
        bits_arr (np.ndarray): Bit widths per node.
        keep_node_flux (int): Retained cut-vertex node index in branch mode.
        is_branch (bool): Whether evaluating a cut-vertex branch.
        max_cv_shift (int): Maximum negative conformal dimension shift at the
            cut vertex.
        cv_shifts (np.ndarray): Per-flux conformal dimension shifts at the cut
            vertex.
        num_cpus (int): Number of parallel worker threads.

    Returns:
        tuple[np.ndarray, np.ndarray, bool]: Triple `(out_keys, out_vals,
        is_multilimb)` where `is_multilimb` indicates 4-limb base-`2^26`
        encoding in `out_vals`.

    Raises:
        MemoryError: If the active DP state dictionary exceeds `max_mem_gb`.
    """
    limb_shift = np.int64(26)
    limb_base = np.int64(1) << limb_shift
    max_workers = max(1, 4 * int(num_cpus))

    if is_branch and keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    eff_order_2x = order_2x + max_cv_shift if is_branch else order_2x
    coeff_width = coeff_arr.shape[2]
    num_edges = len(edge_u)

    if num_nodes == 0:
        arr_size_0 = max(eff_order_2x + offset + 201, coeff_width)
        if is_branch:
            out_k = np.zeros(1, dtype=np.int64)
            out_v = np.zeros((1, arr_size_0), dtype=np.int64)
            out_v[0, offset] = 1
            return out_k, out_v, False
        out_k = np.zeros(1, dtype=np.int64)
        out_v = np.zeros((1, order_2x + 1), dtype=np.int64)
        out_v[0, 0] = 1
        return out_k, out_v, False

    (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        out_min,
        min_tot,
        core_node_min,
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
        half_integer,
        keep_node_flux,
        is_branch,
        max_cv_shift,
        cv_shifts,
    )

    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int32)

    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int32(0)
        for f_idx in range(nf_i):
            d2 = dim2_arr[i, f_idx]
            if d2 < min_d:
                min_d = d2
            mt = min_tot[i, f_idx]
            if mt > order_2x:
                coeff_last_nz[i, f_idx] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                if coeff_arr[i, f_idx, e2] != 0:
                    last_c = np.int32(e2)
                    break
            coeff_last_nz[i, f_idx] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    arr_size = max(
        eff_order_2x + offset - int(min_rem_d2[0]) + 201, coeff_width
    )
    arr_size2 = 2 * arr_size
    arr_size3 = 3 * arr_size
    arr_size4 = 4 * arr_size

    needs_s = np.zeros(num_nodes, dtype=np.int8)
    for v in range(num_peeled):
        p_v = peel_parent[v]
        if p_v >= 0:
            needs_s[p_v] = 1

    s_list = List()
    s_first_list = List()
    s_last_list = List()
    s_has_hi_list = List()
    for i in range(num_nodes):
        if needs_s[i] == 1:
            nf_i = num_fluxes[i]
            s_mat = np.zeros((nf_i, arr_size4), dtype=np.int64)
            sf_arr = np.full(nf_i, arr_size, dtype=np.int32)
            sl_arr = np.full(nf_i, -1, dtype=np.int32)
            sh_arr = np.zeros(nf_i, dtype=np.int8)
            for f_idx in range(nf_i):
                d2 = dim2_arr[i, f_idx]
                last_c = coeff_last_nz[i, f_idx]
                if min_tot[i, f_idx] <= order_2x and last_c >= 0:
                    for e2 in range(last_c + 1):
                        c = coeff_arr[i, f_idx, e2]
                        if c != 0:
                            idx = offset + d2 + e2
                            if 0 <= idx < arr_size:
                                if c >= limb_base or c <= -limb_base:
                                    q0 = (
                                        -((-c) >> limb_shift)
                                        if c < 0
                                        else (c >> limb_shift)
                                    )
                                    r0 = c - (q0 << limb_shift)
                                    q1 = (
                                        -((-q0) >> limb_shift)
                                        if q0 < 0
                                        else (q0 >> limb_shift)
                                    )
                                    r1 = q0 - (q1 << limb_shift)
                                    s_mat[f_idx, idx] = r0
                                    s_mat[f_idx, arr_size + idx] = r1
                                    s_mat[f_idx, arr_size2 + idx] = q1
                                    sh_arr[f_idx] = 1
                                else:
                                    s_mat[f_idx, idx] = c
                                if idx < sf_arr[f_idx]:
                                    sf_arr[f_idx] = idx
                                if idx > sl_arr[f_idx]:
                                    sl_arr[f_idx] = idx
            s_list.append(s_mat)
            s_first_list.append(sf_arr)
            s_last_list.append(sl_arr)
            s_has_hi_list.append(sh_arr)
        else:
            s_list.append(np.zeros((1, 1), dtype=np.int64))
            s_first_list.append(np.zeros(1, dtype=np.int32))
            s_last_list.append(np.full(1, -1, dtype=np.int32))
            s_has_hi_list.append(np.zeros(1, dtype=np.int8))

    if num_peeled > 0:
        rem_sub = sub_min.copy()
        m_buf_size = arr_size + offset
        m_buf_size2 = 2 * m_buf_size
        m_buf_size3 = 3 * m_buf_size
        m_buf_2d = np.zeros((max_workers, 4 * m_buf_size), dtype=np.int64)
        new_su_2d = np.zeros((max_workers, arr_size4), dtype=np.int64)

        for v in range(num_peeled):
            u = peel_parent[v]
            nf_v = num_fluxes[v]
            nf_u = num_fluxes[u]
            rank_v = np.int32(ranks[v])
            rank_u = np.int32(ranks[u])

            vu_edge_w = np.empty(num_edges, dtype=np.int32)
            vu_edge_t = np.empty(num_edges, dtype=np.int32)
            n_vu_edges = 0
            for e_idx in range(num_edges):
                eu = edge_u[e_idx]
                ev = edge_v[e_idx]
                if (eu == v and ev == u) or (eu == u and ev == v):
                    vu_edge_w[n_vu_edges] = edge_w[e_idx]
                    vu_edge_t[n_vu_edges] = edge_t[e_idx]
                    n_vu_edges += 1

            s_u = s_list[u]
            sf_u = s_first_list[u]
            sl_u = s_last_list[u]
            sh_u = s_has_hi_list[u]

            s_v_mat = s_list[v]
            sf_v_arr = s_first_list[v]
            sl_v_arr = s_last_list[v]
            sh_v_arr = s_has_hi_list[v]
            v_needs_s = needs_s[v] == 1

            valid_fv = np.empty(nf_v, dtype=np.int32)
            n_valid_fv = 0
            if v_needs_s:
                for f_v in range(nf_v):
                    if sf_v_arr[f_v] <= sl_v_arr[f_v]:
                        valid_fv[n_valid_fv] = f_v
                        n_valid_fv += 1
            else:
                for f_v in range(nf_v):
                    if (
                        min_tot[v, f_v] <= order_2x
                        and coeff_last_nz[v, f_v] >= 0
                    ):
                        valid_fv[n_valid_fv] = f_v
                        n_valid_fv += 1

            n_u_workers = min(int(nf_u), max_workers)
            if n_u_workers < 1:
                n_u_workers = 1

            for w_id in prange(n_u_workers):
                m_buf = m_buf_2d[w_id]
                new_su_row = new_su_2d[w_id]
                for f_u in range(w_id, nf_u, n_u_workers):
                    rem_sub[u, f_u] -= edge_sub_min[v, f_u]
                    u_first = sf_u[f_u]
                    u_last = sl_u[f_u]
                    if u_first > u_last or min_tot[u, f_u] > order_2x:
                        continue

                    max_u_idx = min(
                        arr_size - 1,
                        offset + order_2x - out_min[u, f_u] - rem_sub[u, f_u],
                    )
                    max_m_shift = max_u_idx - u_first
                    m_first = m_buf_size
                    m_last = -1
                    any_v_hi = np.int8(0)

                    if not v_needs_s:
                        for idx_fv in range(n_valid_fv):
                            f_v = valid_fv[idx_fv]
                            mix_dim = np.int32(0)
                            for k_e in range(n_vu_edges):
                                mix_dim += (
                                    mixing_dim_2x_numba(
                                        flux_arr[u, f_u],
                                        flux_arr[v, f_v],
                                        vu_edge_w[k_e],
                                        rank_u,
                                        rank_v,
                                        vu_edge_t[k_e],
                                    )
                                    >> half_integer
                                )
                            tot_shift = dim2_arr[v, f_v] + mix_dim
                            if tot_shift > max_m_shift:
                                continue
                            last_c = coeff_last_nz[v, f_v]
                            lim_e2 = min(last_c, max_m_shift - tot_shift)
                            base_m = offset + tot_shift
                            for e2 in range(lim_e2 + 1):
                                c2 = coeff_arr[v, f_v, e2]
                                if c2 != 0:
                                    m_idx = base_m + e2
                                    if 0 <= m_idx < m_buf_size:
                                        m_buf[m_idx] += c2
                                        if m_idx < m_first:
                                            m_first = m_idx
                                        if m_idx > m_last:
                                            m_last = m_idx
                    else:
                        for idx_fv in range(n_valid_fv):
                            f_v = valid_fv[idx_fv]
                            vf = sf_v_arr[f_v]
                            vl = sl_v_arr[f_v]
                            mix_dim = np.int32(0)
                            for k_e in range(n_vu_edges):
                                mix_dim += (
                                    mixing_dim_2x_numba(
                                        flux_arr[u, f_u],
                                        flux_arr[v, f_v],
                                        vu_edge_w[k_e],
                                        rank_u,
                                        rank_v,
                                        vu_edge_t[k_e],
                                    )
                                    >> half_integer
                                )
                            if (vf - offset) + mix_dim > max_m_shift:
                                continue
                            lim_e1 = min(vl, offset + max_m_shift - mix_dim)
                            if sh_v_arr[f_v] == 0:
                                for e1 in range(vf, lim_e1 + 1):
                                    c1 = s_v_mat[f_v, e1]
                                    if c1 != 0:
                                        m_idx = e1 + mix_dim
                                        if 0 <= m_idx < m_buf_size:
                                            m_buf[m_idx] += c1
                                            if m_idx < m_first:
                                                m_first = m_idx
                                            if m_idx > m_last:
                                                m_last = m_idx
                            else:
                                any_v_hi = np.int8(1)
                                for e1 in range(vf, lim_e1 + 1):
                                    c0 = s_v_mat[f_v, e1]
                                    c1 = s_v_mat[f_v, arr_size + e1]
                                    c2 = s_v_mat[f_v, arr_size2 + e1]
                                    c3 = s_v_mat[f_v, arr_size3 + e1]
                                    if c0 != 0 or c1 != 0 or c2 != 0 or c3 != 0:
                                        m_idx = e1 + mix_dim
                                        if 0 <= m_idx < m_buf_size:
                                            m_buf[m_idx] += c0
                                            m_buf[m_buf_size + m_idx] += c1
                                            m_buf[m_buf_size2 + m_idx] += c2
                                            m_buf[m_buf_size3 + m_idx] += c3
                                            if m_idx < m_first:
                                                m_first = m_idx
                                            if m_idx > m_last:
                                                m_last = m_idx

                    if m_first > m_last:
                        for e_u in range(u_first, u_last + 1):
                            s_u[f_u, e_u] = 0
                            if sh_u[f_u] != 0:
                                s_u[f_u, arr_size + e_u] = 0
                                s_u[f_u, arr_size2 + e_u] = 0
                                s_u[f_u, arr_size3 + e_u] = 0
                        sf_u[f_u] = arr_size
                        sl_u[f_u] = -1
                        sh_u[f_u] = 0
                        continue

                    m_has_hi = np.int8(0)
                    for m_idx in range(m_first, m_last + 1):
                        v0 = m_buf[m_idx]
                        v1 = (
                            m_buf[m_buf_size + m_idx]
                            if any_v_hi != 0
                            else np.int64(0)
                        )
                        v2 = (
                            m_buf[m_buf_size2 + m_idx]
                            if any_v_hi != 0
                            else np.int64(0)
                        )
                        v3 = (
                            m_buf[m_buf_size3 + m_idx]
                            if any_v_hi != 0
                            else np.int64(0)
                        )
                        if (
                            v0 >= limb_base
                            or v0 <= -limb_base
                            or v1 != 0
                            or v2 != 0
                            or v3 != 0
                        ):
                            q0 = (
                                -((-v0) >> limb_shift)
                                if v0 < 0
                                else (v0 >> limb_shift)
                            )
                            r0 = v0 - (q0 << limb_shift)
                            v1 += q0
                            q1 = (
                                -((-v1) >> limb_shift)
                                if v1 < 0
                                else (v1 >> limb_shift)
                            )
                            r1 = v1 - (q1 << limb_shift)
                            v2 += q1
                            q2 = (
                                -((-v2) >> limb_shift)
                                if v2 < 0
                                else (v2 >> limb_shift)
                            )
                            r2 = v2 - (q2 << limb_shift)
                            r3 = v3 + q2
                            m_buf[m_idx] = r0
                            m_buf[m_buf_size + m_idx] = r1
                            m_buf[m_buf_size2 + m_idx] = r2
                            m_buf[m_buf_size3 + m_idx] = r3
                            if r1 != 0 or r2 != 0 or r3 != 0:
                                m_has_hi = np.int8(1)

                    new_first = arr_size
                    new_last = -1
                    if sh_u[f_u] == 0 and m_has_hi == 0:
                        for e_u in range(u_first, u_last + 1):
                            cu = s_u[f_u, e_u]
                            if cu == 0:
                                continue
                            lim_m = min(m_last, offset + max_u_idx - e_u)
                            for m_idx in range(m_first, lim_m + 1):
                                cm = m_buf[m_idx]
                                if cm != 0:
                                    dst = e_u + m_idx - offset
                                    if 0 <= dst <= max_u_idx:
                                        new_su_row[dst] += cu * cm
                                        if dst < new_first:
                                            new_first = dst
                                        if dst > new_last:
                                            new_last = dst
                    else:
                        for e_u in range(u_first, u_last + 1):
                            u0 = s_u[f_u, e_u]
                            u1 = s_u[f_u, arr_size + e_u]
                            u2 = s_u[f_u, arr_size2 + e_u]
                            u3 = s_u[f_u, arr_size3 + e_u]
                            if u0 == 0 and u1 == 0 and u2 == 0 and u3 == 0:
                                continue
                            lim_m = min(m_last, offset + max_u_idx - e_u)
                            for m_idx in range(m_first, lim_m + 1):
                                m0 = m_buf[m_idx]
                                m1 = m_buf[m_buf_size + m_idx]
                                m2 = m_buf[m_buf_size2 + m_idx]
                                m3 = m_buf[m_buf_size3 + m_idx]
                                if m0 == 0 and m1 == 0 and m2 == 0 and m3 == 0:
                                    continue
                                dst = e_u + m_idx - offset
                                if 0 <= dst <= max_u_idx:
                                    new_su_row[dst] += u0 * m0
                                    new_su_row[arr_size + dst] += (
                                        u0 * m1 + u1 * m0
                                    )
                                    new_su_row[arr_size2 + dst] += (
                                        u0 * m2 + u1 * m1 + u2 * m0
                                    )
                                    new_su_row[arr_size3 + dst] += (
                                        u0 * m3 + u1 * m2 + u2 * m1 + u3 * m0
                                    )
                                    if dst < new_first:
                                        new_first = dst
                                    if dst > new_last:
                                        new_last = dst

                    for m_idx in range(m_first, m_last + 1):
                        m_buf[m_idx] = 0
                        if m_has_hi != 0 or any_v_hi != 0:
                            m_buf[m_buf_size + m_idx] = 0
                            m_buf[m_buf_size2 + m_idx] = 0
                            m_buf[m_buf_size3 + m_idx] = 0
                    for e_u in range(u_first, u_last + 1):
                        s_u[f_u, e_u] = 0
                        if sh_u[f_u] != 0:
                            s_u[f_u, arr_size + e_u] = 0
                            s_u[f_u, arr_size2 + e_u] = 0
                            s_u[f_u, arr_size3 + e_u] = 0

                    conv_had_hi = sh_u[f_u] != 0 or m_has_hi != 0
                    new_u_hi = np.int8(0)
                    act_first = arr_size
                    act_last = -1
                    if new_first <= new_last:
                        for dst in range(new_first, new_last + 1):
                            w0 = new_su_row[dst]
                            w1 = (
                                new_su_row[arr_size + dst]
                                if conv_had_hi
                                else np.int64(0)
                            )
                            w2 = (
                                new_su_row[arr_size2 + dst]
                                if conv_had_hi
                                else np.int64(0)
                            )
                            w3 = (
                                new_su_row[arr_size3 + dst]
                                if conv_had_hi
                                else np.int64(0)
                            )
                            new_su_row[dst] = 0
                            if conv_had_hi:
                                new_su_row[arr_size + dst] = 0
                                new_su_row[arr_size2 + dst] = 0
                                new_su_row[arr_size3 + dst] = 0
                            if (
                                w0 >= limb_base
                                or w0 <= -limb_base
                                or w1 != 0
                                or w2 != 0
                                or w3 != 0
                            ):
                                q0 = (
                                    -((-w0) >> limb_shift)
                                    if w0 < 0
                                    else (w0 >> limb_shift)
                                )
                                r0 = w0 - (q0 << limb_shift)
                                w1 += q0
                                q1 = (
                                    -((-w1) >> limb_shift)
                                    if w1 < 0
                                    else (w1 >> limb_shift)
                                )
                                r1 = w1 - (q1 << limb_shift)
                                w2 += q1
                                q2 = (
                                    -((-w2) >> limb_shift)
                                    if w2 < 0
                                    else (w2 >> limb_shift)
                                )
                                r2 = w2 - (q2 << limb_shift)
                                r3 = w3 + q2
                                s_u[f_u, dst] = r0
                                s_u[f_u, arr_size + dst] = r1
                                s_u[f_u, arr_size2 + dst] = r2
                                s_u[f_u, arr_size3 + dst] = r3
                                if r1 != 0 or r2 != 0 or r3 != 0:
                                    new_u_hi = np.int8(1)
                                if r0 != 0 or r1 != 0 or r2 != 0 or r3 != 0:
                                    if dst < act_first:
                                        act_first = dst
                                    if dst > act_last:
                                        act_last = dst
                            else:
                                s_u[f_u, dst] = w0
                                if w0 != 0:
                                    if dst < act_first:
                                        act_first = dst
                                    if dst > act_last:
                                        act_last = dst
                    sf_u[f_u] = act_first
                    sl_u[f_u] = act_last
                    sh_u[f_u] = new_u_hi

            if v_needs_s:
                s_list[v] = np.zeros((1, 1), dtype=np.int64)
                s_first_list[v] = np.zeros(1, dtype=np.int32)
                s_last_list[v] = np.full(1, -1, dtype=np.int32)
                s_has_hi_list[v] = np.zeros(1, dtype=np.int8)

    if num_peeled == num_nodes - 1 and needs_s[num_nodes - 1] == 1:
        root = num_nodes - 1
        s_root = s_list[root]
        sh_root = s_has_hi_list[root]
        nf_root = num_fluxes[root]
        if is_branch:
            out_keys = np.arange(nf_root, dtype=np.int64)
            needs_multi = False
            for f_r in range(nf_root):
                if sh_root[f_r] != 0:
                    for idx_c in range(arr_size):
                        r2 = s_root[f_r, arr_size2 + idx_c]
                        r3 = s_root[f_r, arr_size3 + idx_c]
                        if r3 != 0 or r2 >= 1024 or r2 <= -1024:
                            needs_multi = True
                            break
                if needs_multi:
                    break
            if needs_multi:
                return out_keys, s_root, True
            out_1limb = np.zeros((nf_root, arr_size), dtype=np.int64)
            for f_r in prange(nf_root):
                if sh_root[f_r] == 0:
                    for idx_c in range(arr_size):
                        out_1limb[f_r, idx_c] = s_root[f_r, idx_c]
                else:
                    for idx_c in range(arr_size):
                        r0 = s_root[f_r, idx_c]
                        r1 = s_root[f_r, arr_size + idx_c]
                        r2 = s_root[f_r, arr_size2 + idx_c]
                        out_1limb[f_r, idx_c] = (
                            r0 + (r1 << limb_shift) + (r2 << np.int64(52))
                        )
            return out_keys, out_1limb, False

        out_len = order_2x + 1
        tot_4 = np.zeros((1, 4 * out_len), dtype=np.int64)
        for f_r in range(nf_root):
            if sh_root[f_r] == 0:
                for e in range(out_len):
                    if e + offset < arr_size:
                        tot_4[0, e] += s_root[f_r, e + offset]
            else:
                for e in range(out_len):
                    if e + offset < arr_size:
                        tot_4[0, e] += s_root[f_r, e + offset]
                        tot_4[0, out_len + e] += s_root[
                            f_r, arr_size + e + offset
                        ]
                        tot_4[0, 2 * out_len + e] += s_root[
                            f_r, arr_size2 + e + offset
                        ]
                        tot_4[0, 3 * out_len + e] += s_root[
                            f_r, arr_size3 + e + offset
                        ]
        needs_multi_tot = False
        for e in range(out_len):
            v0 = tot_4[0, e]
            v1 = tot_4[0, out_len + e]
            v2 = tot_4[0, 2 * out_len + e]
            v3 = tot_4[0, 3 * out_len + e]
            q0 = -((-v0) >> limb_shift) if v0 < 0 else (v0 >> limb_shift)
            r0 = v0 - (q0 << limb_shift)
            v1 += q0
            q1 = -((-v1) >> limb_shift) if v1 < 0 else (v1 >> limb_shift)
            r1 = v1 - (q1 << limb_shift)
            v2 += q1
            q2 = -((-v2) >> limb_shift) if v2 < 0 else (v2 >> limb_shift)
            r2 = v2 - (q2 << limb_shift)
            r3 = v3 + q2
            tot_4[0, e] = r0
            tot_4[0, out_len + e] = r1
            tot_4[0, 2 * out_len + e] = r2
            tot_4[0, 3 * out_len + e] = r3
            if r3 != 0 or r2 >= 1024 or r2 <= -1024:
                needs_multi_tot = True
        if needs_multi_tot:
            return np.zeros(1, dtype=np.int64), tot_4, True
        total_res = np.zeros((1, out_len), dtype=np.int64)
        for e in range(out_len):
            r0 = tot_4[0, e]
            r1 = tot_4[0, out_len + e]
            r2 = tot_4[0, 2 * out_len + e]
            total_res[0, e] = r0 + (r1 << limb_shift) + (r2 << np.int64(52))
        return np.zeros(1, dtype=np.int64), total_res, False

    # Phase 2: Dynamic-frontier bit-packed DP on remaining core nodes
    frontier_nodes = np.full((num_nodes, num_nodes), -1, dtype=np.int32)
    frontier_len = np.zeros(num_nodes, dtype=np.int32)
    step_shifts = np.zeros((num_nodes, num_nodes), dtype=np.int64)
    step_masks = np.zeros((num_nodes, num_nodes), dtype=np.int64)
    node_pos_in_step = np.full((num_nodes, num_nodes), -1, dtype=np.int32)

    for i in range(num_peeled, num_nodes):
        cnt = np.int32(0)
        curr_shift = np.int64(0)
        for j in range(num_peeled, i + 1):
            keep_j = False
            if is_branch and j == keep_node_flux:
                keep_j = True
            else:
                for e_idx in range(num_edges):
                    u = edge_u[e_idx]
                    v = edge_v[e_idx]
                    if (u == j and v > i) or (v == j and u > i):
                        keep_j = True
                        break
            if keep_j:
                frontier_nodes[i, cnt] = j
                step_shifts[i, cnt] = curr_shift
                b_j = np.int64(bits_arr[j])
                step_masks[i, cnt] = (np.int64(1) << b_j) - 1
                node_pos_in_step[i, j] = cnt
                curr_shift += b_j
                cnt += 1
        frontier_len[i] = cnt

    states = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    state_bounds = Dict.empty(key_type=types.int64, value_type=types.int64)
    init_series = np.zeros(arr_size4, dtype=np.int64)
    init_series[offset] = 1
    states[np.int64(0)] = init_series
    state_bounds[np.int64(0)] = (np.int64(offset) << np.int64(32)) | np.int64(
        offset
    )

    bytes_per_state = arr_size4 * 8 + 128
    max_bytes = max_mem_gb * 1024 * 1024 * 1024

    inc_other = np.empty(num_edges, dtype=np.int32)
    inc_w = np.empty(num_edges, dtype=np.int32)
    inc_t = np.empty(num_edges, dtype=np.int32)

    for i in range(num_peeled, num_nodes):
        flux_count = num_fluxes[i]
        rank_i = np.int32(ranks[i])

        n_inc = 0
        for e_idx in range(num_edges):
            u = edge_u[e_idx]
            v = edge_v[e_idx]
            prev_node = -1
            if v == i and num_peeled <= u < i:
                prev_node = u
            elif u == i and num_peeled <= v < i:
                prev_node = v
            if prev_node != -1:
                inc_other[n_inc] = prev_node
                inc_w[n_inc] = edge_w[e_idx]
                inc_t[n_inc] = edge_t[e_idx]
                n_inc += 1

        max_step_idx = min(
            arr_size - 1, offset + eff_order_2x - min_rem_d2[i + 1]
        )
        i_pos = node_pos_in_step[i, i]
        i_shift = step_shifts[i, i_pos] if i_pos != -1 else np.int64(0)
        has_peeled_i = needs_s[i] == 1

        n_prev = len(states)
        prev_keys_arr = np.empty(n_prev, dtype=np.int64)
        prev_bounds_arr = np.empty(n_prev, dtype=np.int64)
        prev_series_list = List()
        for idx_p, (pk, pser) in enumerate(states.items()):
            prev_keys_arr[idx_p] = pk
            prev_bounds_arr[idx_p] = state_bounds[pk]
            prev_series_list.append(pser)

        total_trans = np.int64(n_prev) * np.int64(flux_count)
        n_step_workers = min(int(total_trans), max_workers)
        if n_step_workers < 1:
            n_step_workers = 1

        worker_states = List()
        worker_bounds = List()
        for _ in range(n_step_workers):
            worker_states.append(
                Dict.empty(key_type=types.int64, value_type=types.int64[:])
            )
            worker_bounds.append(
                Dict.empty(key_type=types.int64, value_type=types.int64)
            )

        s_i_mat = s_list[i]
        sf_i_arr = s_first_list[i]
        sl_i_arr = s_last_list[i]
        sh_i_arr = s_has_hi_list[i]

        for w_id in prange(n_step_workers):
            loc_states = worker_states[np.int64(w_id)]
            loc_bounds = worker_bounds[np.int64(w_id)]
            active_f = np.zeros(num_nodes, dtype=np.int32)
            last_p_idx = np.int64(-1)
            base_new_key = np.int64(0)
            p_has_hi = np.int64(0)
            p_first = np.int32(arr_size)
            p_last = np.int32(-1)

            for trans_idx in range(w_id, total_trans, n_step_workers):
                p_idx = trans_idx // flux_count
                f_idx = np.int32(trans_idx % flux_count)

                if p_idx != last_p_idx:
                    last_p_idx = p_idx
                    prev_key = prev_keys_arr[p_idx]
                    b_packed = prev_bounds_arr[p_idx]
                    p_has_hi = (b_packed >> np.int64(60)) & np.int64(1)
                    p_first = np.int32(
                        (b_packed >> np.int64(32)) & np.int64(0xFFFFFFF)
                    )
                    p_last = np.int32(b_packed & np.int64(0xFFFFFFFF))
                    base_new_key = np.int64(0)
                    if p_first <= p_last and i > num_peeled:
                        prev_flen = frontier_len[i - 1]
                        for k_f in range(prev_flen):
                            u_node = frontier_nodes[i - 1, k_f]
                            f_val = np.int32(
                                (prev_key >> step_shifts[i - 1, k_f])
                                & step_masks[i - 1, k_f]
                            )
                            active_f[u_node] = f_val
                            pos_cur = node_pos_in_step[i, u_node]
                            if pos_cur != -1:
                                base_new_key |= (
                                    np.int64(f_val) << step_shifts[i, pos_cur]
                                )

                if p_first > p_last:
                    continue

                prev_series = prev_series_list[p_idx]
                mix_dim = np.int32(0)
                for k_e in range(n_inc):
                    other = inc_other[k_e]
                    mix_dim += (
                        mixing_dim_2x_numba(
                            flux_arr[i, f_idx],
                            flux_arr[other, active_f[other]],
                            inc_w[k_e],
                            rank_i,
                            ranks[other],
                            inc_t[k_e],
                        )
                        >> half_integer
                    )

                if not has_peeled_i:
                    d2 = dim2_arr[i, f_idx]
                    last_c = coeff_last_nz[i, f_idx]
                    if d2 > eff_order_2x or last_c < 0:
                        continue
                    extra_dim = d2 + mix_dim
                    if p_first + extra_dim > max_step_idx:
                        continue

                    new_key = (
                        base_new_key | (np.int64(f_idx) << i_shift)
                        if i_pos != -1
                        else base_new_key
                    )

                    if new_key not in loc_states:
                        target = np.zeros(arr_size4, dtype=np.int64)
                        loc_states[new_key] = target
                        t_first = np.int32(arr_size)
                        t_last = np.int32(-1)
                        t_hi = np.int64(0)
                    else:
                        target = loc_states[new_key]
                        tb = loc_bounds[new_key]
                        t_hi = (tb >> np.int64(60)) & np.int64(1)
                        t_first = np.int32(
                            (tb >> np.int64(32)) & np.int64(0xFFFFFFF)
                        )
                        t_last = np.int32(tb & np.int64(0xFFFFFFFF))

                    p_coeffs = coeff_arr[i, f_idx]
                    lim_e1 = min(p_last, max_step_idx - extra_dim)
                    if p_has_hi == 0:
                        for e1 in range(p_first, lim_e1 + 1):
                            c1 = prev_series[e1]
                            if c1 == 0:
                                continue
                            lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                            for e2 in range(lim_e2 + 1):
                                c2 = p_coeffs[e2]
                                if c2 != 0:
                                    e_final = e1 + e2 + extra_dim
                                    if 0 <= e_final < arr_size:
                                        target[e_final] += c1 * c2
                                        if e_final < t_first:
                                            t_first = np.int32(e_final)
                                        if e_final > t_last:
                                            t_last = np.int32(e_final)
                    else:
                        t_hi = np.int64(1)
                        for e1 in range(p_first, lim_e1 + 1):
                            u0 = prev_series[e1]
                            u1 = prev_series[arr_size + e1]
                            u2 = prev_series[arr_size2 + e1]
                            u3 = prev_series[arr_size3 + e1]
                            if u0 == 0 and u1 == 0 and u2 == 0 and u3 == 0:
                                continue
                            lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                            for e2 in range(lim_e2 + 1):
                                c2 = p_coeffs[e2]
                                if c2 != 0:
                                    e_final = e1 + e2 + extra_dim
                                    if 0 <= e_final < arr_size:
                                        target[e_final] += u0 * c2
                                        target[arr_size + e_final] += u1 * c2
                                        target[arr_size2 + e_final] += u2 * c2
                                        target[arr_size3 + e_final] += u3 * c2
                                        if e_final < t_first:
                                            t_first = np.int32(e_final)
                                        if e_final > t_last:
                                            t_last = np.int32(e_final)

                    loc_bounds[new_key] = (
                        (t_hi << np.int64(60))
                        | (np.int64(t_first) << np.int64(32))
                        | np.int64(t_last & 0xFFFFFFFF)
                    )
                else:
                    sf = sf_i_arr[f_idx]
                    sl = sl_i_arr[f_idx]
                    sh = sh_i_arr[f_idx]
                    if sf > sl:
                        continue
                    shift_i = mix_dim - offset
                    if p_first + sf + shift_i > max_step_idx:
                        continue

                    new_key = (
                        base_new_key | (np.int64(f_idx) << i_shift)
                        if i_pos != -1
                        else base_new_key
                    )

                    if new_key not in loc_states:
                        target = np.zeros(arr_size4, dtype=np.int64)
                        loc_states[new_key] = target
                        t_first = np.int32(arr_size)
                        t_last = np.int32(-1)
                        t_hi = np.int64(0)
                    else:
                        target = loc_states[new_key]
                        tb = loc_bounds[new_key]
                        t_hi = (tb >> np.int64(60)) & np.int64(1)
                        t_first = np.int32(
                            (tb >> np.int64(32)) & np.int64(0xFFFFFFF)
                        )
                        t_last = np.int32(tb & np.int64(0xFFFFFFFF))

                    lim_e1 = min(p_last, max_step_idx - sf - shift_i)
                    if p_has_hi == 0 and sh == 0:
                        for e1 in range(p_first, lim_e1 + 1):
                            c1 = prev_series[e1]
                            if c1 == 0:
                                continue
                            lim_e2 = min(sl, max_step_idx - shift_i - e1)
                            for e2 in range(sf, lim_e2 + 1):
                                c2 = s_i_mat[f_idx, e2]
                                if c2 != 0:
                                    e_final = e1 + e2 + shift_i
                                    if 0 <= e_final < arr_size:
                                        target[e_final] += c1 * c2
                                        if e_final < t_first:
                                            t_first = np.int32(e_final)
                                        if e_final > t_last:
                                            t_last = np.int32(e_final)
                    else:
                        t_hi = np.int64(1)
                        for e1 in range(p_first, lim_e1 + 1):
                            u0 = prev_series[e1]
                            u1 = prev_series[arr_size + e1]
                            u2 = prev_series[arr_size2 + e1]
                            u3 = prev_series[arr_size3 + e1]
                            if u0 == 0 and u1 == 0 and u2 == 0 and u3 == 0:
                                continue
                            lim_e2 = min(sl, max_step_idx - shift_i - e1)
                            for e2 in range(sf, lim_e2 + 1):
                                m0 = s_i_mat[f_idx, e2]
                                m1 = s_i_mat[f_idx, arr_size + e2]
                                m2 = s_i_mat[f_idx, arr_size2 + e2]
                                m3 = s_i_mat[f_idx, arr_size3 + e2]
                                if m0 == 0 and m1 == 0 and m2 == 0 and m3 == 0:
                                    continue
                                e_final = e1 + e2 + shift_i
                                if 0 <= e_final < arr_size:
                                    target[e_final] += u0 * m0
                                    target[arr_size + e_final] += (
                                        u0 * m1 + u1 * m0
                                    )
                                    target[arr_size2 + e_final] += (
                                        u0 * m2 + u1 * m1 + u2 * m0
                                    )
                                    target[arr_size3 + e_final] += (
                                        u0 * m3 + u1 * m2 + u2 * m1 + u3 * m0
                                    )
                                    if e_final < t_first:
                                        t_first = np.int32(e_final)
                                    if e_final > t_last:
                                        t_last = np.int32(e_final)

                    loc_bounds[new_key] = (
                        (t_hi << np.int64(60))
                        | (np.int64(t_first) << np.int64(32))
                        | np.int64(t_last & 0xFFFFFFFF)
                    )

            for nk, nser in loc_states.items():
                tb = loc_bounds[nk]
                t_hi_in = (tb >> np.int64(60)) & np.int64(1)
                tf = np.int32((tb >> np.int64(32)) & np.int64(0xFFFFFFF))
                tl = np.int32(tb & np.int64(0xFFFFFFFF))
                if tf > tl:
                    continue
                has_hi_out = np.int64(0)
                for idx_e in range(tf, tl + 1):
                    w0 = nser[idx_e]
                    w1 = nser[arr_size + idx_e] if t_hi_in != 0 else np.int64(0)
                    w2 = (
                        nser[arr_size2 + idx_e] if t_hi_in != 0 else np.int64(0)
                    )
                    w3 = (
                        nser[arr_size3 + idx_e] if t_hi_in != 0 else np.int64(0)
                    )
                    if (
                        w0 >= limb_base
                        or w0 <= -limb_base
                        or w1 != 0
                        or w2 != 0
                        or w3 != 0
                    ):
                        q0 = (
                            -((-w0) >> limb_shift)
                            if w0 < 0
                            else (w0 >> limb_shift)
                        )
                        r0 = w0 - (q0 << limb_shift)
                        w1 += q0
                        q1 = (
                            -((-w1) >> limb_shift)
                            if w1 < 0
                            else (w1 >> limb_shift)
                        )
                        r1 = w1 - (q1 << limb_shift)
                        w2 += q1
                        q2 = (
                            -((-w2) >> limb_shift)
                            if w2 < 0
                            else (w2 >> limb_shift)
                        )
                        r2 = w2 - (q2 << limb_shift)
                        r3 = w3 + q2
                        nser[idx_e] = r0
                        nser[arr_size + idx_e] = r1
                        nser[arr_size2 + idx_e] = r2
                        nser[arr_size3 + idx_e] = r3
                        if r1 != 0 or r2 != 0 or r3 != 0:
                            has_hi_out = np.int64(1)
                loc_bounds[nk] = (
                    (has_hi_out << np.int64(60))
                    | (np.int64(tf) << np.int64(32))
                    | np.int64(tl & 0xFFFFFFFF)
                )

        new_states = worker_states[0]
        new_bounds = worker_bounds[0]
        for w_id in range(1, n_step_workers):
            loc_s = worker_states[w_id]
            loc_b = worker_bounds[w_id]
            for nk, nser in loc_s.items():
                tb_loc = loc_b[nk]
                loc_hi = (tb_loc >> np.int64(60)) & np.int64(1)
                loc_f = np.int32((tb_loc >> np.int64(32)) & np.int64(0xFFFFFFF))
                loc_l = np.int32(tb_loc & np.int64(0xFFFFFFFF))
                if loc_f > loc_l:
                    continue
                if nk not in new_states:
                    new_states[nk] = nser
                    new_bounds[nk] = tb_loc
                else:
                    dst_ser = new_states[nk]
                    tb_dst = new_bounds[nk]
                    dst_hi = (tb_dst >> np.int64(60)) & np.int64(1)
                    dst_f = np.int32(
                        (tb_dst >> np.int64(32)) & np.int64(0xFFFFFFF)
                    )
                    dst_l = np.int32(tb_dst & np.int64(0xFFFFFFFF))
                    comb_f = min(dst_f, loc_f)
                    comb_l = max(dst_l, loc_l)
                    comb_hi = dst_hi | loc_hi
                    for idx_e in range(loc_f, loc_l + 1):
                        dst_ser[idx_e] += nser[idx_e]
                        if loc_hi != 0:
                            dst_ser[arr_size + idx_e] += nser[arr_size + idx_e]
                            dst_ser[arr_size2 + idx_e] += nser[
                                arr_size2 + idx_e
                            ]
                            dst_ser[arr_size3 + idx_e] += nser[
                                arr_size3 + idx_e
                            ]
                    has_hi_out = np.int64(0)
                    for idx_e in range(comb_f, comb_l + 1):
                        w0 = dst_ser[idx_e]
                        w1 = (
                            dst_ser[arr_size + idx_e]
                            if comb_hi != 0
                            else np.int64(0)
                        )
                        w2 = (
                            dst_ser[arr_size2 + idx_e]
                            if comb_hi != 0
                            else np.int64(0)
                        )
                        w3 = (
                            dst_ser[arr_size3 + idx_e]
                            if comb_hi != 0
                            else np.int64(0)
                        )
                        if (
                            w0 >= limb_base
                            or w0 <= -limb_base
                            or w1 != 0
                            or w2 != 0
                            or w3 != 0
                        ):
                            q0 = (
                                -((-w0) >> limb_shift)
                                if w0 < 0
                                else (w0 >> limb_shift)
                            )
                            r0 = w0 - (q0 << limb_shift)
                            w1 += q0
                            q1 = (
                                -((-w1) >> limb_shift)
                                if w1 < 0
                                else (w1 >> limb_shift)
                            )
                            r1 = w1 - (q1 << limb_shift)
                            w2 += q1
                            q2 = (
                                -((-w2) >> limb_shift)
                                if w2 < 0
                                else (w2 >> limb_shift)
                            )
                            r2 = w2 - (q2 << limb_shift)
                            r3 = w3 + q2
                            dst_ser[idx_e] = r0
                            dst_ser[arr_size + idx_e] = r1
                            dst_ser[arr_size2 + idx_e] = r2
                            dst_ser[arr_size3 + idx_e] = r3
                            if r1 != 0 or r2 != 0 or r3 != 0:
                                has_hi_out = np.int64(1)
                    new_bounds[nk] = (
                        (has_hi_out << np.int64(60))
                        | (np.int64(comb_f) << np.int64(32))
                        | np.int64(comb_l & 0xFFFFFFFF)
                    )

        states = new_states
        state_bounds = new_bounds
        if max_mem_gb > 0 and len(states) * bytes_per_state > max_bytes:
            raise MemoryError("DP states exceeded memory limit")

    if is_branch:
        num_states = len(states)
        out_keys = np.zeros(num_states, dtype=np.int64)
        last_step = num_nodes - 1
        k_pos = node_pos_in_step[last_step, keep_node_flux]
        shift_val = (
            step_shifts[last_step, k_pos] if k_pos != -1 else np.int64(0)
        )
        mask_val = (
            step_masks[last_step, k_pos]
            if k_pos != -1
            else (np.int64(1) << np.int64(bits_arr[keep_node_flux])) - 1
        )
        needs_multi_br = False
        for k, v in states.items():
            tb = state_bounds[k]
            if ((tb >> np.int64(60)) & np.int64(1)) != 0:
                for idx_c in range(arr_size):
                    r2 = v[arr_size2 + idx_c]
                    r3 = v[arr_size3 + idx_c]
                    if r3 != 0 or r2 >= 1024 or r2 <= -1024:
                        needs_multi_br = True
                        break
            if needs_multi_br:
                break
        if needs_multi_br:
            out_vals_4 = np.zeros((num_states, arr_size4), dtype=np.int64)
            for idx, (k, v) in enumerate(states.items()):
                out_keys[idx] = (k >> shift_val) & mask_val
                out_vals_4[idx] = v
            return out_keys, out_vals_4, True
        out_vals = np.zeros((num_states, arr_size), dtype=np.int64)
        for idx, (k, v) in enumerate(states.items()):
            out_keys[idx] = (k >> shift_val) & mask_val
            tb = state_bounds[k]
            if ((tb >> np.int64(60)) & np.int64(1)) == 0:
                for idx_c in range(arr_size):
                    out_vals[idx, idx_c] = v[idx_c]
            else:
                for idx_c in range(arr_size):
                    r0 = v[idx_c]
                    r1 = v[arr_size + idx_c]
                    r2 = v[arr_size2 + idx_c]
                    out_vals[idx, idx_c] = (
                        r0 + (r1 << limb_shift) + (r2 << np.int64(52))
                    )
        return out_keys, out_vals, False

    out_len = order_2x + 1
    tot_4 = np.zeros((1, 4 * out_len), dtype=np.int64)
    for k, series in states.items():
        tb = state_bounds[k]
        if ((tb >> np.int64(60)) & np.int64(1)) == 0:
            for e in range(out_len):
                if e + offset < arr_size:
                    tot_4[0, e] += series[e + offset]
        else:
            for e in range(out_len):
                if e + offset < arr_size:
                    tot_4[0, e] += series[e + offset]
                    tot_4[0, out_len + e] += series[arr_size + e + offset]
                    tot_4[0, 2 * out_len + e] += series[arr_size2 + e + offset]
                    tot_4[0, 3 * out_len + e] += series[arr_size3 + e + offset]

    needs_multi_tot = False
    for e in range(out_len):
        v0 = tot_4[0, e]
        v1 = tot_4[0, out_len + e]
        v2 = tot_4[0, 2 * out_len + e]
        v3 = tot_4[0, 3 * out_len + e]
        q0 = -((-v0) >> limb_shift) if v0 < 0 else (v0 >> limb_shift)
        r0 = v0 - (q0 << limb_shift)
        v1 += q0
        q1 = -((-v1) >> limb_shift) if v1 < 0 else (v1 >> limb_shift)
        r1 = v1 - (q1 << limb_shift)
        v2 += q1
        q2 = -((-v2) >> limb_shift) if v2 < 0 else (v2 >> limb_shift)
        r2 = v2 - (q2 << limb_shift)
        r3 = v3 + q2
        tot_4[0, e] = r0
        tot_4[0, out_len + e] = r1
        tot_4[0, 2 * out_len + e] = r2
        tot_4[0, 3 * out_len + e] = r3
        if r3 != 0 or r2 >= 1024 or r2 <= -1024:
            needs_multi_tot = True
    if needs_multi_tot:
        return np.zeros(1, dtype=np.int64), tot_4, True

    total_res = np.zeros((1, out_len), dtype=np.int64)
    for e in range(out_len):
        r0 = tot_4[0, e]
        r1 = tot_4[0, out_len + e]
        r2 = tot_4[0, 2 * out_len + e]
        total_res[0, e] = r0 + (r1 << limb_shift) + (r2 << np.int64(52))
    return np.zeros(1, dtype=np.int64), total_res, False


def compute_dp_numba_branch(
    num_nodes: int,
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
    offset: int,
    half_integer: int,
    max_mem_gb: float,
    bits_arr: np.ndarray,
    keep_node_flux: int = -1,
    max_cv_shift: int = 0,
    num_cpus: int = 1,
    cv_shifts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates the unrefined Coulomb branch Hilbert series via DP.

    Uses Dynamic Programming (DP) state-compression over the quiver nodes,
    retaining the series factorized along a fixed topological branch partitioned
    by the magnetic fluxes of the branch node. Automatically promotes to a
    `dtype=object` array when coefficients exceed `2^62`.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        max_mem_gb (float): Memory limit in gigabytes for DP state tables.
        bits_arr (np.ndarray): Bit widths allocated per node in packed DP keys.
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum negative conformal dimension
            shift at the cut vertex. Defaults to `0`.
        num_cpus (int, optional): Number of parallel CPU threads. Defaults to
            `1`.
        cv_shifts (np.ndarray | None, optional): Per-flux conformal dimension
            shifts at the cut vertex. Defaults to `None`.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(out_keys, out_vals)` mapping
            retained flux indices to their series coefficient arrays.

    Raises:
        MemoryError: If the active DP state dictionary exceeds `max_mem_gb`.
    """
    cv_shifts_arr = (
        np.empty(0, dtype=np.int32)
        if cv_shifts is None
        else np.asarray(cv_shifts, dtype=np.int32)
    )
    if num_cpus > 1:
        import numba

        if numba.get_num_threads() != num_cpus:
            numba.set_num_threads(num_cpus)
        out_keys, out_vals, is_multi = _dp_core_engine_parallel_numba(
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
            half_integer,
            max_mem_gb,
            bits_arr,
            keep_node_flux,
            True,
            max_cv_shift,
            cv_shifts_arr,
            num_cpus,
        )
    else:
        out_keys, out_vals, is_multi = _dp_core_engine_numba(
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
            half_integer,
            max_mem_gb,
            bits_arr,
            keep_node_flux,
            True,
            max_cv_shift,
            cv_shifts_arr,
        )
    if not is_multi:
        return out_keys, out_vals
    arr_size = out_vals.shape[1] // 4
    out_vals_obj = (
        out_vals[:, :arr_size].astype(object)
        + (out_vals[:, arr_size : 2 * arr_size].astype(object) << 26)
        + (out_vals[:, 2 * arr_size : 3 * arr_size].astype(object) << 52)
        + (out_vals[:, 3 * arr_size : 4 * arr_size].astype(object) << 78)
    )
    return out_keys, out_vals_obj


def compute_dp_numba(
    num_nodes: int,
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
    offset: int,
    half_integer: int,
    max_mem_gb: float,
    bits_arr: np.ndarray,
    num_cpus: int = 1,
) -> np.ndarray:
    """Evaluates the unrefined Coulomb branch Hilbert series via DP.

    Uses Dynamic Programming (DP) state-compression over the quiver nodes.
    Automatically promotes to a `dtype=object` array when coefficients exceed
    `2^62`.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        max_mem_gb (float): Memory limit in gigabytes for DP state tables.
        bits_arr (np.ndarray): Bit widths allocated per node in packed DP keys.
        num_cpus (int, optional): Number of parallel CPU threads. Defaults to
            `1`.

    Returns:
        np.ndarray: Unrefined series coefficients up to `order_2x`.

    Raises:
        MemoryError: If the active DP state dictionary exceeds `max_mem_gb`.
    """
    empty_shifts = np.empty(0, dtype=np.int32)
    if num_cpus > 1:
        import numba

        if numba.get_num_threads() != num_cpus:
            numba.set_num_threads(num_cpus)
        _, res_2d, is_multi = _dp_core_engine_parallel_numba(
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
            half_integer,
            max_mem_gb,
            bits_arr,
            -1,
            False,
            0,
            empty_shifts,
            num_cpus,
        )
    else:
        _, res_2d, is_multi = _dp_core_engine_numba(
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
            half_integer,
            max_mem_gb,
            bits_arr,
            -1,
            False,
            0,
            empty_shifts,
        )
    if not is_multi:
        return res_2d[0]
    n_cols = res_2d.shape[1] // 4
    res_obj = (
        res_2d[0, :n_cols].astype(object)
        + (res_2d[0, n_cols : 2 * n_cols].astype(object) << 26)
        + (res_2d[0, 2 * n_cols : 3 * n_cols].astype(object) << 52)
        + (res_2d[0, 3 * n_cols : 4 * n_cols].astype(object) << 78)
    )
    return res_obj


@njit(cache=True)
def _dfs_numba_branch_core(
    num_nodes: int,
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
    offset: int,
    half_integer: int,
    keep_node_flux: int,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Core JIT engine for single-threaded unrefined DFS branch evaluation.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        keep_node_flux (int): Index of the cut-vertex node whose flux index is
            retained.
        max_cv_shift (int): Maximum negative conformal dimension shift at the
            cut vertex.
        cv_shifts (np.ndarray): Per-flux negative conformal dimension shifts at
            the cut vertex.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(valid_keys, valid_arrays)` of
        retained cut-vertex flux indices and their series coefficient rows.
    """
    if keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    eff_order_2x = order_2x + max_cv_shift
    coeff_width = coeff_arr.shape[2]
    if num_nodes == 0:
        s0 = max(eff_order_2x + offset + 201, coeff_width)
        ok = np.zeros(1, dtype=np.int64)
        ov = np.zeros((1, s0), dtype=np.int64)
        ov[0, offset] = 1
        return ok, ov

    (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        _out_min,
        min_tot,
        core_node_min,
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
        half_integer,
        keep_node_flux,
        True,
        max_cv_shift,
        cv_shifts,
    )

    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int32)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int32(0)
        for f_i in range(nf_i):
            d2_i = dim2_arr[i, f_i]
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                if coeff_arr[i, f_i, e2] != 0:
                    last_c = np.int32(e2)
                    break
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(
        max(
            eff_order_2x + offset - int(min_rem_d2[0]) + 201,
            coeff_width,
        )
    )
    kf_size = num_fluxes[keep_node_flux]
    out_keys = np.arange(kf_size, dtype=np.int64)
    out_vals = np.zeros((kf_size, series_size), dtype=np.int64)

    init_rem = np.int32(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1
    depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
    depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
    depth_first[0] = offset
    depth_last[0] = offset

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    rem_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    lim_stack = np.full(num_nodes + 1, eff_order_2x, dtype=np.int32)
    rem_stack[0] = init_rem
    n_cv_shifts = len(cv_shifts)

    step = 0
    f_idx = 0

    while True:
        if step == num_nodes:
            key_idx = flux_indices[keep_node_flux]
            df = depth_first[num_nodes]
            dl = depth_last[num_nodes]
            for i in range(df, dl + 1):
                out_vals[key_idx, i] += depth_series[num_nodes, i]
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[num_nodes - 1 - step] + 1
            continue

        node_idx = num_nodes - 1 - step
        if f_idx >= num_fluxes[node_idx]:
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[num_nodes - 1 - step] + 1
            continue

        last_c = coeff_last_nz[node_idx, f_idx]
        if last_c < 0:
            f_idx += 1
            continue

        if node_idx == keep_node_flux:
            sh_k = (
                np.int32(cv_shifts[f_idx])
                if f_idx < n_cv_shifts
                else np.int32(max_cv_shift)
            )
            lim_2x = np.int32(order_2x + sh_k)
        else:
            lim_2x = lim_stack[step]

        if is_peeled[node_idx] == 1:
            p_u = peel_parent[node_idx]
            rem_next = (
                rem_stack[step]
                - edge_sub_min[node_idx, flux_indices[p_u]]
                + sub_min[node_idx, f_idx]
            )
        else:
            rem_next = (
                rem_stack[step]
                - core_node_min[node_idx]
                + sub_min[node_idx, f_idx]
            )

        d2 = dim2_arr[node_idx, f_idx]
        extra_dim = d2
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
            other = -1
            if v == node_idx and u > node_idx:
                other = u
            elif u == node_idx and v > node_idx:
                other = v
            if other != -1:
                extra_dim += (
                    mixing_dim_2x_numba(
                        flux_arr[other, flux_indices[other]],
                        flux_arr[node_idx, f_idx],
                        w,
                        ranks[other],
                        ri,
                        edge_t[e_idx],
                    )
                    >> half_integer
                )

        acc_dim = dim_stack[step] + extra_dim
        if acc_dim + rem_next > lim_2x:
            f_idx += 1
            continue

        dim_stack[step + 1] = acc_dim
        rem_stack[step + 1] = rem_next
        lim_stack[step + 1] = lim_2x
        flux_indices[node_idx] = f_idx

        prev_s = depth_series[step]
        curr_s = depth_series[step + 1]
        old_cf = depth_first[step + 1]
        old_cl = depth_last[step + 1]
        if old_cf <= old_cl:
            curr_s[old_cf : old_cl + 1] = 0

        p_coeffs = coeff_arr[node_idx, f_idx]
        p_first = depth_first[step]
        p_last = depth_last[step]
        max_step_idx = min(series_size - 1, offset + lim_2x - rem_next)
        lim_e1 = min(p_last, max_step_idx - extra_dim)
        c_first = np.int32(series_size)
        c_last = np.int32(-1)

        for e1 in range(p_first, lim_e1 + 1):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
            for e2 in range(lim_e2 + 1):
                c2 = p_coeffs[e2]
                if c2 != 0:
                    e_final = e1 + e2 + extra_dim
                    if 0 <= e_final < series_size:
                        curr_s[e_final] += c1 * c2
                        if e_final < c_first:
                            c_first = np.int32(e_final)
                        if e_final > c_last:
                            c_last = np.int32(e_final)

        depth_first[step + 1] = c_first
        depth_last[step + 1] = c_last
        if c_first > c_last:
            f_idx += 1
            continue

        step += 1
        f_idx = 0

    return out_keys, out_vals


def compute_dfs_numba_branch(
    num_nodes: int,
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
    offset: int,
    half_integer: int,
    keep_node_flux: int = -1,
    max_cv_shift: int = 0,
    cv_shifts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates unrefined Coulomb branch Hilbert series via partitioned DFS.

    Uses root-first Depth First Search (DFS) partitioned by the magnetic fluxes
    of a designated branch node.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum negative conformal dimension
            shift at the cut vertex. Defaults to `0`.
        cv_shifts (np.ndarray | None, optional): Per-flux conformal dimension
            shifts at the cut vertex. Defaults to `None`.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(out_keys, out_vals)` mapping
            retained flux indices to their series coefficient arrays.
    """
    cv_shifts_arr = (
        np.empty(0, dtype=np.int32)
        if cv_shifts is None
        else np.asarray(cv_shifts, dtype=np.int32)
    )
    return _dfs_numba_branch_core(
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
        half_integer,
        keep_node_flux,
        max_cv_shift,
        cv_shifts_arr,
    )


@njit(parallel=True, cache=True)
def _dfs_parallel_numba_branch_core(
    num_nodes: int,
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
    offset: int,
    half_integer: int,
    keep_node_flux: int,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
    num_cpus: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Core JIT engine for parallel unrefined DFS branch evaluation.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        keep_node_flux (int): Index of the cut-vertex node whose flux index is
            retained.
        max_cv_shift (int): Maximum negative conformal dimension shift at the
            cut vertex.
        cv_shifts (np.ndarray): Per-flux negative conformal dimension shifts at
            the cut vertex.
        num_cpus (int): Number of CPU worker threads.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(valid_keys, valid_arrays)` of
        retained cut-vertex flux indices and their series coefficient rows.
    """
    if keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    eff_order_2x = order_2x + max_cv_shift
    coeff_width = coeff_arr.shape[2]
    if num_nodes == 0:
        s0 = max(eff_order_2x + offset + 201, coeff_width)
        ok = np.zeros(1, dtype=np.int64)
        ov = np.zeros((1, s0), dtype=np.int64)
        ov[0, offset] = 1
        return ok, ov

    (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        _out_min,
        min_tot,
        core_node_min,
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
        half_integer,
        keep_node_flux,
        True,
        max_cv_shift,
        cv_shifts,
    )

    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int32)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int32(0)
        for f_i in range(nf_i):
            d2_i = dim2_arr[i, f_i]
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                if coeff_arr[i, f_i, e2] != 0:
                    last_c = np.int32(e2)
                    break
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(
        max(
            eff_order_2x + offset - int(min_rem_d2[0]) + 201,
            coeff_width,
        )
    )
    kf_size = num_fluxes[keep_node_flux]
    out_keys = np.arange(kf_size, dtype=np.int64)

    node0 = num_nodes - 1
    valid_f0 = np.empty(num_fluxes[node0], dtype=np.int32)
    n0_fluxes = np.int64(0)
    for f0_cand in range(num_fluxes[node0]):
        if coeff_last_nz[node0, f0_cand] >= 0:
            valid_f0[n0_fluxes] = f0_cand
            n0_fluxes += 1

    if n0_fluxes == 0:
        return out_keys, np.zeros((kf_size, series_size), dtype=np.int64)

    n1_fluxes = (
        np.int64(num_fluxes[num_nodes - 2]) if num_nodes > 1 else np.int64(1)
    )
    use_3_levels = num_nodes > 2 and (
        n0_fluxes * n1_fluxes < max(16, 8 * int(num_cpus))
    )
    n2_fluxes = (
        np.int64(num_fluxes[num_nodes - 3]) if use_3_levels else np.int64(1)
    )
    top_levels = 3 if use_3_levels else (2 if num_nodes > 1 else 1)
    n12_fluxes = n1_fluxes * n2_fluxes
    total_tasks = n0_fluxes * n12_fluxes
    num_workers = min(int(total_tasks), max(1, 4 * int(num_cpus)))
    if num_workers < 1:
        num_workers = 1

    init_rem = np.int32(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]
    n_cv_shifts = len(cv_shifts)

    worker_vals = np.zeros((num_workers, kf_size, series_size), dtype=np.int64)

    for w_id in prange(num_workers):
        loc_vals = worker_vals[w_id]
        depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
        depth_series[0, offset] = 1
        depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
        depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
        depth_first[0] = offset
        depth_last[0] = offset
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        rem_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        lim_stack = np.full(num_nodes + 1, eff_order_2x, dtype=np.int32)
        rem_stack[0] = init_rem
        top_f = np.zeros(3, dtype=np.int32)

        for task_idx in range(w_id, total_tasks, num_workers):
            idx0 = np.int32(task_idx // n12_fluxes)
            rem_12 = task_idx % n12_fluxes
            top_f[0] = valid_f0[idx0]
            top_f[1] = np.int32(rem_12 // n2_fluxes)
            top_f[2] = np.int32(rem_12 % n2_fluxes)

            ok_top = True
            for s_top in range(top_levels):
                node_idx = num_nodes - 1 - s_top
                f_idx = top_f[s_top]
                last_c = coeff_last_nz[node_idx, f_idx]
                if last_c < 0:
                    ok_top = False
                    break

                if node_idx == keep_node_flux:
                    sh_k = (
                        np.int32(cv_shifts[f_idx])
                        if f_idx < n_cv_shifts
                        else np.int32(max_cv_shift)
                    )
                    lim_2x = np.int32(order_2x + sh_k)
                else:
                    lim_2x = lim_stack[s_top]

                if is_peeled[node_idx] == 1:
                    p_u = peel_parent[node_idx]
                    rem_next = (
                        rem_stack[s_top]
                        - edge_sub_min[node_idx, flux_indices[p_u]]
                        + sub_min[node_idx, f_idx]
                    )
                else:
                    rem_next = (
                        rem_stack[s_top]
                        - core_node_min[node_idx]
                        + sub_min[node_idx, f_idx]
                    )

                d2 = dim2_arr[node_idx, f_idx]
                extra_dim = d2
                ri = ranks[node_idx]
                for e_idx in range(len(edge_u)):
                    u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                    other = -1
                    if v == node_idx and u > node_idx:
                        other = u
                    elif u == node_idx and v > node_idx:
                        other = v
                    if other != -1:
                        extra_dim += (
                            mixing_dim_2x_numba(
                                flux_arr[other, flux_indices[other]],
                                flux_arr[node_idx, f_idx],
                                w,
                                ranks[other],
                                ri,
                                edge_t[e_idx],
                            )
                            >> half_integer
                        )

                acc_dim = dim_stack[s_top] + extra_dim
                if acc_dim + rem_next > lim_2x:
                    ok_top = False
                    break

                dim_stack[s_top + 1] = acc_dim
                rem_stack[s_top + 1] = rem_next
                lim_stack[s_top + 1] = lim_2x
                flux_indices[node_idx] = f_idx

                prev_s = depth_series[s_top]
                curr_s = depth_series[s_top + 1]
                old_cf = depth_first[s_top + 1]
                old_cl = depth_last[s_top + 1]
                if old_cf <= old_cl:
                    curr_s[old_cf : old_cl + 1] = 0

                p_coeffs = coeff_arr[node_idx, f_idx]
                p_first = depth_first[s_top]
                p_last = depth_last[s_top]
                max_step_idx = min(series_size - 1, offset + lim_2x - rem_next)
                lim_e1 = min(p_last, max_step_idx - extra_dim)
                c_first = np.int32(series_size)
                c_last = np.int32(-1)
                for e1 in range(p_first, lim_e1 + 1):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                    for e2 in range(lim_e2 + 1):
                        c2 = p_coeffs[e2]
                        if c2 != 0:
                            e_final = e1 + e2 + extra_dim
                            if 0 <= e_final < series_size:
                                curr_s[e_final] += c1 * c2
                                if e_final < c_first:
                                    c_first = np.int32(e_final)
                                if e_final > c_last:
                                    c_last = np.int32(e_final)
                depth_first[s_top + 1] = c_first
                depth_last[s_top + 1] = c_last
                if c_first > c_last:
                    ok_top = False
                    break

            if not ok_top:
                continue

            if top_levels < num_nodes:
                step = top_levels
                f_idx = np.int32(0)
                while True:
                    if step == num_nodes:
                        key_idx = flux_indices[keep_node_flux]
                        df = depth_first[num_nodes]
                        dl = depth_last[num_nodes]
                        for i in range(df, dl + 1):
                            loc_vals[key_idx, i] += depth_series[num_nodes, i]
                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[num_nodes - 1 - step] + 1
                        continue
                    node_idx = num_nodes - 1 - step
                    if f_idx >= num_fluxes[node_idx]:
                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[num_nodes - 1 - step] + 1
                        continue
                    last_c = coeff_last_nz[node_idx, f_idx]
                    if last_c < 0:
                        f_idx += 1
                        continue
                    if node_idx == keep_node_flux:
                        sh_k = (
                            np.int32(cv_shifts[f_idx])
                            if f_idx < n_cv_shifts
                            else np.int32(max_cv_shift)
                        )
                        lim_2x = np.int32(order_2x + sh_k)
                    else:
                        lim_2x = lim_stack[step]
                    if is_peeled[node_idx] == 1:
                        p_u = peel_parent[node_idx]
                        rem_next = (
                            rem_stack[step]
                            - edge_sub_min[node_idx, flux_indices[p_u]]
                            + sub_min[node_idx, f_idx]
                        )
                    else:
                        rem_next = (
                            rem_stack[step]
                            - core_node_min[node_idx]
                            + sub_min[node_idx, f_idx]
                        )
                    d2 = dim2_arr[node_idx, f_idx]
                    extra_dim = d2
                    ri = ranks[node_idx]
                    for e_idx in range(len(edge_u)):
                        u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                        other = -1
                        if v == node_idx and u > node_idx:
                            other = u
                        elif u == node_idx and v > node_idx:
                            other = v
                        if other != -1:
                            extra_dim += (
                                mixing_dim_2x_numba(
                                    flux_arr[other, flux_indices[other]],
                                    flux_arr[node_idx, f_idx],
                                    w,
                                    ranks[other],
                                    ri,
                                    edge_t[e_idx],
                                )
                                >> half_integer
                            )
                    acc_dim = dim_stack[step] + extra_dim
                    if acc_dim + rem_next > lim_2x:
                        f_idx += 1
                        continue
                    dim_stack[step + 1] = acc_dim
                    rem_stack[step + 1] = rem_next
                    lim_stack[step + 1] = lim_2x
                    flux_indices[node_idx] = f_idx
                    prev_s = depth_series[step]
                    curr_s = depth_series[step + 1]
                    old_cf = depth_first[step + 1]
                    old_cl = depth_last[step + 1]
                    if old_cf <= old_cl:
                        curr_s[old_cf : old_cl + 1] = 0
                    p_coeffs = coeff_arr[node_idx, f_idx]
                    p_first = depth_first[step]
                    p_last = depth_last[step]
                    max_step_idx = min(
                        series_size - 1, offset + lim_2x - rem_next
                    )
                    lim_e1 = min(p_last, max_step_idx - extra_dim)
                    c_first = np.int32(series_size)
                    c_last = np.int32(-1)
                    for e1 in range(p_first, lim_e1 + 1):
                        c1 = prev_s[e1]
                        if c1 == 0:
                            continue
                        lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                        for e2 in range(lim_e2 + 1):
                            c2 = p_coeffs[e2]
                            if c2 != 0:
                                e_final = e1 + e2 + extra_dim
                                if 0 <= e_final < series_size:
                                    curr_s[e_final] += c1 * c2
                                    if e_final < c_first:
                                        c_first = np.int32(e_final)
                                    if e_final > c_last:
                                        c_last = np.int32(e_final)
                    depth_first[step + 1] = c_first
                    depth_last[step + 1] = c_last
                    if c_first > c_last:
                        f_idx += 1
                        continue
                    step += 1
                    f_idx = 0
            else:
                key_idx = flux_indices[keep_node_flux]
                df = depth_first[num_nodes]
                dl = depth_last[num_nodes]
                for i in range(df, dl + 1):
                    loc_vals[key_idx, i] += depth_series[num_nodes, i]

    out_vals = np.zeros((kf_size, series_size), dtype=np.int64)
    for k in prange(kf_size):
        for w_id in range(num_workers):
            for i in range(series_size):
                out_vals[k, i] += worker_vals[w_id, k, i]
    return out_keys, out_vals


def compute_dfs_parallel_numba_branch(
    num_nodes: int,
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
    offset: int,
    half_integer: int,
    keep_node_flux: int = -1,
    max_cv_shift: int = 0,
    num_cpus: int = 4,
    cv_shifts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates unrefined Coulomb branch Hilbert series via parallel DFS.

    Partitions by the magnetic fluxes of a designated cut-vertex branch node
    across parallel worker chunks in root-first order.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum negative conformal dimension
            shift at the cut vertex. Defaults to `0`.
        num_cpus (int, optional): Number of parallel CPU threads. Defaults to
            `4`.
        cv_shifts (np.ndarray | None, optional): Per-flux conformal dimension
            shifts at the cut vertex. Defaults to `None`.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(out_keys, out_vals)` mapping
            retained flux indices to their series coefficient arrays.
    """
    cv_shifts_arr = (
        np.empty(0, dtype=np.int32)
        if cv_shifts is None
        else np.asarray(cv_shifts, dtype=np.int32)
    )
    return _dfs_parallel_numba_branch_core(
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
        half_integer,
        keep_node_flux,
        max_cv_shift,
        cv_shifts_arr,
        num_cpus,
    )


@njit(cache=True)
def compute_dfs_numba(
    num_nodes: int,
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
    offset: int,
    half_integer: int,
) -> np.ndarray:
    """Evaluates unrefined Coulomb branch Hilbert series via DFS.

    Uses root-first Depth First Search (DFS) over the quiver nodes.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).

    Returns:
        np.ndarray: Unrefined series coefficients up to `order_2x`.
    """
    total_res = np.zeros(order_2x + 1, dtype=np.int64)
    if num_nodes == 0:
        total_res[0] = 1
        return total_res

    empty_shifts = np.empty(0, dtype=np.int32)
    (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        _out_min,
        min_tot,
        core_node_min,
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
        half_integer,
        -1,
        False,
        0,
        empty_shifts,
    )

    coeff_width = coeff_arr.shape[2]
    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int32)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int32(0)
        for f_i in range(nf_i):
            d2_i = dim2_arr[i, f_i]
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                if coeff_arr[i, f_i, e2] != 0:
                    last_c = np.int32(e2)
                    break
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(order_2x + offset - int(min_rem_d2[0]) + 1)

    init_rem = np.int32(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1
    depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
    depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
    depth_first[0] = offset
    depth_last[0] = offset

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    rem_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    rem_stack[0] = init_rem
    step = 0
    f_idx = 0

    while True:
        if step == num_nodes:
            for i in range(order_2x + 1):
                total_res[i] += depth_series[num_nodes, i + offset]
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[num_nodes - 1 - step] + 1
            continue

        node_idx = num_nodes - 1 - step
        if f_idx >= num_fluxes[node_idx]:
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[num_nodes - 1 - step] + 1
            continue

        last_c = coeff_last_nz[node_idx, f_idx]
        if last_c < 0:
            f_idx += 1
            continue

        if is_peeled[node_idx] == 1:
            p_u = peel_parent[node_idx]
            rem_next = (
                rem_stack[step]
                - edge_sub_min[node_idx, flux_indices[p_u]]
                + sub_min[node_idx, f_idx]
            )
        else:
            rem_next = (
                rem_stack[step]
                - core_node_min[node_idx]
                + sub_min[node_idx, f_idx]
            )

        d2 = dim2_arr[node_idx, f_idx]
        extra_dim = d2
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
            other = -1
            if v == node_idx and u > node_idx:
                other = u
            elif u == node_idx and v > node_idx:
                other = v
            if other != -1:
                extra_dim += (
                    mixing_dim_2x_numba(
                        flux_arr[other, flux_indices[other]],
                        flux_arr[node_idx, f_idx],
                        w,
                        ranks[other],
                        ri,
                        edge_t[e_idx],
                    )
                    >> half_integer
                )

        acc_dim = dim_stack[step] + extra_dim
        if acc_dim + rem_next > order_2x:
            f_idx += 1
            continue

        dim_stack[step + 1] = acc_dim
        rem_stack[step + 1] = rem_next
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[step]
        curr_s = depth_series[step + 1]
        old_cf = depth_first[step + 1]
        old_cl = depth_last[step + 1]
        if old_cf <= old_cl:
            curr_s[old_cf : old_cl + 1] = 0

        p_coeffs = coeff_arr[node_idx, f_idx]
        p_first = depth_first[step]
        p_last = depth_last[step]
        max_step_idx = min(series_size - 1, offset + order_2x - rem_next)
        lim_e1 = min(p_last, max_step_idx - extra_dim)
        c_first = np.int32(series_size)
        c_last = np.int32(-1)

        for e1 in range(p_first, lim_e1 + 1):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
            for e2 in range(lim_e2 + 1):
                c2 = p_coeffs[e2]
                if c2 != 0:
                    e_final = e1 + e2 + extra_dim
                    if 0 <= e_final < series_size:
                        curr_s[e_final] += c1 * c2
                        if e_final < c_first:
                            c_first = np.int32(e_final)
                        if e_final > c_last:
                            c_last = np.int32(e_final)

        depth_first[step + 1] = c_first
        depth_last[step + 1] = c_last
        if c_first > c_last:
            f_idx += 1
            continue

        step += 1
        f_idx = 0
    return total_res


@njit(parallel=True, cache=True)
def compute_dfs_parallel_numba(
    num_nodes: int,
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
    offset: int,
    half_integer: int,
    num_cpus: int = 4,
) -> np.ndarray:
    """Evaluates unrefined Coulomb branch Hilbert series via parallel DFS.

    Uses parallelized root-first Depth First Search (DFS) across independent
    flux tasks.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        num_cpus (int, optional): Number of parallel CPU threads. Defaults to
            `4`.

    Returns:
        np.ndarray: Unrefined series coefficients up to `order_2x`.
    """
    if num_nodes == 0:
        res0 = np.zeros(order_2x + 1, dtype=np.int64)
        res0[0] = 1
        return res0

    empty_shifts = np.empty(0, dtype=np.int32)
    (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        _out_min,
        min_tot,
        core_node_min,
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
        half_integer,
        -1,
        False,
        0,
        empty_shifts,
    )

    coeff_width = coeff_arr.shape[2]
    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int32)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int32(0)
        for f_i in range(nf_i):
            d2_i = dim2_arr[i, f_i]
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                if coeff_arr[i, f_i, e2] != 0:
                    last_c = np.int32(e2)
                    break
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(order_2x + offset - int(min_rem_d2[0]) + 1)

    node0 = num_nodes - 1
    valid_f0 = np.empty(num_fluxes[node0], dtype=np.int32)
    n0_fluxes = np.int64(0)
    for f0_cand in range(num_fluxes[node0]):
        if coeff_last_nz[node0, f0_cand] >= 0:
            valid_f0[n0_fluxes] = f0_cand
            n0_fluxes += 1

    if n0_fluxes == 0:
        return np.zeros(order_2x + 1, dtype=np.int64)

    n1_fluxes = (
        np.int64(num_fluxes[num_nodes - 2]) if num_nodes > 1 else np.int64(1)
    )
    use_3_levels = num_nodes > 2 and (
        n0_fluxes * n1_fluxes < max(16, 8 * int(num_cpus))
    )
    n2_fluxes = (
        np.int64(num_fluxes[num_nodes - 3]) if use_3_levels else np.int64(1)
    )
    top_levels = 3 if use_3_levels else (2 if num_nodes > 1 else 1)
    n12_fluxes = n1_fluxes * n2_fluxes
    total_tasks = n0_fluxes * n12_fluxes
    num_workers = min(int(total_tasks), max(1, 4 * int(num_cpus)))
    if num_workers < 1:
        num_workers = 1

    init_rem = np.int32(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]

    worker_res = np.zeros((num_workers, order_2x + 1), dtype=np.int64)

    for w_id in prange(num_workers):
        branch_res_buffer = worker_res[w_id]
        depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
        depth_series[0, offset] = 1
        depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
        depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
        depth_first[0] = offset
        depth_last[0] = offset

        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        rem_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        rem_stack[0] = init_rem
        top_f = np.zeros(3, dtype=np.int32)

        for task_idx in range(w_id, total_tasks, num_workers):
            idx0 = np.int32(task_idx // n12_fluxes)
            rem_12 = task_idx % n12_fluxes
            top_f[0] = valid_f0[idx0]
            top_f[1] = np.int32(rem_12 // n2_fluxes)
            top_f[2] = np.int32(rem_12 % n2_fluxes)

            ok_top = True
            for s_top in range(top_levels):
                node_idx = num_nodes - 1 - s_top
                f_idx = top_f[s_top]
                last_c = coeff_last_nz[node_idx, f_idx]
                if last_c < 0:
                    ok_top = False
                    break

                if is_peeled[node_idx] == 1:
                    p_u = peel_parent[node_idx]
                    rem_next = (
                        rem_stack[s_top]
                        - edge_sub_min[node_idx, flux_indices[p_u]]
                        + sub_min[node_idx, f_idx]
                    )
                else:
                    rem_next = (
                        rem_stack[s_top]
                        - core_node_min[node_idx]
                        + sub_min[node_idx, f_idx]
                    )

                d2 = dim2_arr[node_idx, f_idx]
                extra_dim = d2
                ri = ranks[node_idx]
                for e_idx in range(len(edge_u)):
                    u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                    other = -1
                    if v == node_idx and u > node_idx:
                        other = u
                    elif u == node_idx and v > node_idx:
                        other = v
                    if other != -1:
                        extra_dim += (
                            mixing_dim_2x_numba(
                                flux_arr[other, flux_indices[other]],
                                flux_arr[node_idx, f_idx],
                                w,
                                ranks[other],
                                ri,
                                edge_t[e_idx],
                            )
                            >> half_integer
                        )

                acc_dim = dim_stack[s_top] + extra_dim
                if acc_dim + rem_next > order_2x:
                    ok_top = False
                    break

                dim_stack[s_top + 1] = acc_dim
                rem_stack[s_top + 1] = rem_next
                flux_indices[node_idx] = f_idx

                prev_s = depth_series[s_top]
                curr_s = depth_series[s_top + 1]
                old_cf = depth_first[s_top + 1]
                old_cl = depth_last[s_top + 1]
                if old_cf <= old_cl:
                    curr_s[old_cf : old_cl + 1] = 0

                p_coeffs = coeff_arr[node_idx, f_idx]
                p_first = depth_first[s_top]
                p_last = depth_last[s_top]
                max_step_idx = min(
                    series_size - 1, offset + order_2x - rem_next
                )
                lim_e1 = min(p_last, max_step_idx - extra_dim)
                c_first = np.int32(series_size)
                c_last = np.int32(-1)
                for e1 in range(p_first, lim_e1 + 1):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                    for e2 in range(lim_e2 + 1):
                        c2 = p_coeffs[e2]
                        if c2 != 0:
                            e_final = e1 + e2 + extra_dim
                            if 0 <= e_final < series_size:
                                curr_s[e_final] += c1 * c2
                                if e_final < c_first:
                                    c_first = np.int32(e_final)
                                if e_final > c_last:
                                    c_last = np.int32(e_final)
                depth_first[s_top + 1] = c_first
                depth_last[s_top + 1] = c_last
                if c_first > c_last:
                    ok_top = False
                    break

            if not ok_top:
                continue

            if top_levels < num_nodes:
                step = top_levels
                f_idx = np.int32(0)
                while True:
                    if step == num_nodes:
                        for i in range(order_2x + 1):
                            branch_res_buffer[i] += depth_series[
                                num_nodes, i + offset
                            ]
                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[num_nodes - 1 - step] + 1
                        continue
                    node_idx = num_nodes - 1 - step
                    if f_idx >= num_fluxes[node_idx]:
                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[num_nodes - 1 - step] + 1
                        continue
                    last_c = coeff_last_nz[node_idx, f_idx]
                    if last_c < 0:
                        f_idx += 1
                        continue
                    if is_peeled[node_idx] == 1:
                        p_u = peel_parent[node_idx]
                        rem_next = (
                            rem_stack[step]
                            - edge_sub_min[node_idx, flux_indices[p_u]]
                            + sub_min[node_idx, f_idx]
                        )
                    else:
                        rem_next = (
                            rem_stack[step]
                            - core_node_min[node_idx]
                            + sub_min[node_idx, f_idx]
                        )
                    d2 = dim2_arr[node_idx, f_idx]
                    extra_dim = d2
                    ri = ranks[node_idx]
                    for e_idx in range(len(edge_u)):
                        u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                        other = -1
                        if v == node_idx and u > node_idx:
                            other = u
                        elif u == node_idx and v > node_idx:
                            other = v
                        if other != -1:
                            extra_dim += (
                                mixing_dim_2x_numba(
                                    flux_arr[other, flux_indices[other]],
                                    flux_arr[node_idx, f_idx],
                                    w,
                                    ranks[other],
                                    ri,
                                    edge_t[e_idx],
                                )
                                >> half_integer
                            )

                    acc_dim = dim_stack[step] + extra_dim
                    if acc_dim + rem_next > order_2x:
                        f_idx += 1
                        continue
                    dim_stack[step + 1] = acc_dim
                    rem_stack[step + 1] = rem_next

                    flux_indices[node_idx] = f_idx
                    prev_s = depth_series[step]
                    curr_s = depth_series[step + 1]
                    old_cf = depth_first[step + 1]
                    old_cl = depth_last[step + 1]
                    if old_cf <= old_cl:
                        curr_s[old_cf : old_cl + 1] = 0
                    p_coeffs = coeff_arr[node_idx, f_idx]
                    p_first = depth_first[step]
                    p_last = depth_last[step]
                    max_step_idx = min(
                        series_size - 1,
                        offset + order_2x - rem_next,
                    )
                    lim_e1 = min(p_last, max_step_idx - extra_dim)
                    c_first = np.int32(series_size)
                    c_last = np.int32(-1)
                    for e1 in range(p_first, lim_e1 + 1):
                        c1 = prev_s[e1]
                        if c1 == 0:
                            continue
                        lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                        for e2 in range(lim_e2 + 1):
                            c2 = p_coeffs[e2]
                            if c2 != 0:
                                e_final = e1 + e2 + extra_dim
                                if 0 <= e_final < series_size:
                                    curr_s[e_final] += c1 * c2
                                    if e_final < c_first:
                                        c_first = np.int32(e_final)
                                    if e_final > c_last:
                                        c_last = np.int32(e_final)
                    depth_first[step + 1] = c_first
                    depth_last[step + 1] = c_last
                    if c_first > c_last:
                        f_idx += 1
                        continue
                    step += 1
                    f_idx = 0
            else:
                for i in range(order_2x + 1):
                    branch_res_buffer[i] += depth_series[num_nodes, i + offset]

    total_res_all = np.zeros(order_2x + 1, dtype=np.int64)
    for w_id in range(num_workers):
        total_res_all += worker_res[w_id]
    return total_res_all


@njit(cache=True)
def compute_dfs_refined_numba(
    num_nodes: int,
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
    offset: int,
    weight_shifts: np.ndarray,
    weight_offsets: np.ndarray,
    half_integer: int,
) -> Dict:
    """Evaluates refined Coulomb branch Hilbert series via Depth First Search.

    Returns a dictionary mapping packed topological fugacity weights to
    their series expansions.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        weight_shifts (np.ndarray): Bit shifts for packing topological fugacity
            exponents.
        weight_offsets (np.ndarray): Non-negative offsets added to net magnetic
            fluxes before bit packing.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).

    Returns:
        Dict: Numba typed dictionary mapping packed topological weight keys to
            series coefficient arrays.
    """
    total_res = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    if num_nodes == 0:
        res0 = np.zeros(order_2x + 1, dtype=np.int64)
        res0[0] = 1
        total_res[np.int64(0)] = res0
        return total_res

    empty_shifts = np.empty(0, dtype=np.int32)
    (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        _out_min,
        min_tot,
        core_node_min,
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
        half_integer,
        -1,
        False,
        0,
        empty_shifts,
    )

    coeff_width = coeff_arr.shape[2]
    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int32)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int32(0)
        for f_i in range(nf_i):
            d2_i = dim2_arr[i, f_i]
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                if coeff_arr[i, f_i, e2] != 0:
                    last_c = np.int32(e2)
                    break
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(order_2x + offset - int(min_rem_d2[0]) + 1)

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1
    depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
    depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
    depth_first[0] = offset
    depth_last[0] = offset

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    rem_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    init_rem = np.int32(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]
    rem_stack[0] = init_rem
    step = 0
    f_idx = 0

    while True:
        if step == num_nodes:
            has_val = False
            for i in range(order_2x + 1):
                if depth_series[num_nodes, i + offset] != 0:
                    has_val = True
                    break
            if has_val:
                packed_w = np.int64(0)
                for i in range(num_nodes):
                    if weight_offsets[i] < 0:
                        continue
                    m_vec = flux_arr[i, flux_indices[i]]
                    net_flux = 0
                    for r_idx in range(ranks[i]):
                        net_flux += m_vec[r_idx]
                    packed_w |= (
                        np.int64(net_flux + weight_offsets[i])
                        << weight_shifts[i]
                    )

                if packed_w not in total_res:
                    total_res[packed_w] = np.zeros(order_2x + 1, dtype=np.int64)

                target = total_res[packed_w]
                for i in range(order_2x + 1):
                    target[i] += depth_series[num_nodes, i + offset]

            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[num_nodes - 1 - step] + 1
            continue

        node_idx = num_nodes - 1 - step
        if f_idx >= num_fluxes[node_idx]:
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[num_nodes - 1 - step] + 1
            continue

        last_c = coeff_last_nz[node_idx, f_idx]
        if last_c < 0:
            f_idx += 1
            continue

        if is_peeled[node_idx] == 1:
            p_u = peel_parent[node_idx]
            rem_next = (
                rem_stack[step]
                - edge_sub_min[node_idx, flux_indices[p_u]]
                + sub_min[node_idx, f_idx]
            )
        else:
            rem_next = (
                rem_stack[step]
                - core_node_min[node_idx]
                + sub_min[node_idx, f_idx]
            )

        d2 = dim2_arr[node_idx, f_idx]
        extra_dim = d2
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
            other = -1
            if v == node_idx and u > node_idx:
                other = u
            elif u == node_idx and v > node_idx:
                other = v
            if other != -1:
                extra_dim += (
                    mixing_dim_2x_numba(
                        flux_arr[other, flux_indices[other]],
                        flux_arr[node_idx, f_idx],
                        w,
                        ranks[other],
                        ri,
                        edge_t[e_idx],
                    )
                    >> half_integer
                )

        acc_dim = dim_stack[step] + extra_dim
        if acc_dim + rem_next > order_2x:
            f_idx += 1
            continue

        dim_stack[step + 1] = acc_dim
        rem_stack[step + 1] = rem_next
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[step]
        curr_s = depth_series[step + 1]
        old_cf = depth_first[step + 1]
        old_cl = depth_last[step + 1]
        if old_cf <= old_cl:
            curr_s[old_cf : old_cl + 1] = 0

        p_coeffs = coeff_arr[node_idx, f_idx]
        p_first = depth_first[step]
        p_last = depth_last[step]
        max_step_idx = min(
            series_size - 1,
            offset + order_2x - rem_next,
        )
        lim_e1 = min(p_last, max_step_idx - extra_dim)
        c_first = np.int32(series_size)
        c_last = np.int32(-1)

        for e1 in range(p_first, lim_e1 + 1):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
            for e2 in range(lim_e2 + 1):
                c2 = p_coeffs[e2]
                if c2 != 0:
                    e_final = e1 + e2 + extra_dim
                    if 0 <= e_final < series_size:
                        curr_s[e_final] += c1 * c2
                        if e_final < c_first:
                            c_first = np.int32(e_final)
                        if e_final > c_last:
                            c_last = np.int32(e_final)

        depth_first[step + 1] = c_first
        depth_last[step + 1] = c_last
        if c_first > c_last:
            f_idx += 1
            continue
        step += 1
        f_idx = 0
    return total_res


@njit(parallel=True, cache=True)
def compute_dfs_parallel_refined_numba(
    num_nodes: int,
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
    offset: int,
    weight_shifts: np.ndarray,
    weight_offsets: np.ndarray,
    half_integer: int,
    num_cpus: int = 4,
) -> Dict:
    """Evaluates refined Coulomb branch Hilbert series via parallelized DFS.

    Returns a dictionary mapping packed topological fugacity weights to
    their series expansions.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        weight_shifts (np.ndarray): Bit shifts for packing topological fugacity
            exponents.
        weight_offsets (np.ndarray): Non-negative offsets added to net magnetic
            fluxes before bit packing.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        num_cpus (int, optional): Number of CPU worker threads. Defaults to `4`.

    Returns:
        Dict: Numba typed dictionary mapping packed topological weight keys to
            series coefficient arrays.
    """
    final_res = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    if num_nodes == 0:
        res0 = np.zeros(order_2x + 1, dtype=np.int64)
        res0[0] = 1
        final_res[np.int64(0)] = res0
        return final_res

    empty_shifts = np.empty(0, dtype=np.int32)
    (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        _out_min,
        min_tot,
        core_node_min,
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
        half_integer,
        -1,
        False,
        0,
        empty_shifts,
    )

    coeff_width = coeff_arr.shape[2]
    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int32)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int32(0)
        for f_i in range(nf_i):
            d2_i = dim2_arr[i, f_i]
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                if coeff_arr[i, f_i, e2] != 0:
                    last_c = np.int32(e2)
                    break
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(order_2x + offset - int(min_rem_d2[0]) + 1)

    node0 = num_nodes - 1
    valid_f0 = np.empty(num_fluxes[node0], dtype=np.int32)
    n0_fluxes = np.int64(0)
    for f0_cand in range(num_fluxes[node0]):
        if coeff_last_nz[node0, f0_cand] >= 0:
            valid_f0[n0_fluxes] = f0_cand
            n0_fluxes += 1

    if n0_fluxes == 0:
        return final_res

    n1_fluxes = (
        np.int64(num_fluxes[num_nodes - 2]) if num_nodes > 1 else np.int64(1)
    )
    use_3_levels = num_nodes > 2 and (
        n0_fluxes * n1_fluxes < max(16, 8 * int(num_cpus))
    )
    n2_fluxes = (
        np.int64(num_fluxes[num_nodes - 3]) if use_3_levels else np.int64(1)
    )
    top_levels = 3 if use_3_levels else (2 if num_nodes > 1 else 1)
    n12_fluxes = n1_fluxes * n2_fluxes
    total_tasks = n0_fluxes * n12_fluxes
    num_workers = min(int(total_tasks), max(1, 4 * int(num_cpus)))
    if num_workers < 1:
        num_workers = 1

    init_rem = np.int32(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]

    per_worker_results = List()
    for _ in range(num_workers):
        per_worker_results.append(
            Dict.empty(key_type=types.int64, value_type=types.int64[:])
        )

    for w_id in prange(num_workers):
        local_total_res = per_worker_results[np.int64(w_id)]
        depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
        depth_series[0, offset] = 1
        depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
        depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
        depth_first[0] = offset
        depth_last[0] = offset

        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        rem_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        rem_stack[0] = init_rem
        top_f = np.zeros(3, dtype=np.int32)

        for task_idx in range(w_id, total_tasks, num_workers):
            idx0 = np.int32(task_idx // n12_fluxes)
            rem_12 = task_idx % n12_fluxes
            top_f[0] = valid_f0[idx0]
            top_f[1] = np.int32(rem_12 // n2_fluxes)
            top_f[2] = np.int32(rem_12 % n2_fluxes)

            ok_top = True
            for s_top in range(top_levels):
                node_idx = num_nodes - 1 - s_top
                f_idx = top_f[s_top]
                last_c = coeff_last_nz[node_idx, f_idx]
                if last_c < 0:
                    ok_top = False
                    break

                if is_peeled[node_idx] == 1:
                    p_u = peel_parent[node_idx]
                    rem_next = (
                        rem_stack[s_top]
                        - edge_sub_min[node_idx, flux_indices[p_u]]
                        + sub_min[node_idx, f_idx]
                    )
                else:
                    rem_next = (
                        rem_stack[s_top]
                        - core_node_min[node_idx]
                        + sub_min[node_idx, f_idx]
                    )

                d2 = dim2_arr[node_idx, f_idx]
                extra_dim = d2
                ri = ranks[node_idx]
                for e_idx in range(len(edge_u)):
                    u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                    other = -1
                    if v == node_idx and u > node_idx:
                        other = u
                    elif u == node_idx and v > node_idx:
                        other = v
                    if other != -1:
                        extra_dim += (
                            mixing_dim_2x_numba(
                                flux_arr[other, flux_indices[other]],
                                flux_arr[node_idx, f_idx],
                                w,
                                ranks[other],
                                ri,
                                edge_t[e_idx],
                            )
                            >> half_integer
                        )

                acc_dim = dim_stack[s_top] + extra_dim
                if acc_dim + rem_next > order_2x:
                    ok_top = False
                    break

                dim_stack[s_top + 1] = acc_dim
                rem_stack[s_top + 1] = rem_next
                flux_indices[node_idx] = f_idx

                prev_s = depth_series[s_top]
                curr_s = depth_series[s_top + 1]
                old_cf = depth_first[s_top + 1]
                old_cl = depth_last[s_top + 1]
                if old_cf <= old_cl:
                    curr_s[old_cf : old_cl + 1] = 0

                p_coeffs = coeff_arr[node_idx, f_idx]
                p_first = depth_first[s_top]
                p_last = depth_last[s_top]
                max_step_idx = min(
                    series_size - 1, offset + order_2x - rem_next
                )
                lim_e1 = min(p_last, max_step_idx - extra_dim)
                c_first = np.int32(series_size)
                c_last = np.int32(-1)
                for e1 in range(p_first, lim_e1 + 1):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                    for e2 in range(lim_e2 + 1):
                        c2 = p_coeffs[e2]
                        if c2 != 0:
                            e_final = e1 + e2 + extra_dim
                            if 0 <= e_final < series_size:
                                curr_s[e_final] += c1 * c2
                                if e_final < c_first:
                                    c_first = np.int32(e_final)
                                if e_final > c_last:
                                    c_last = np.int32(e_final)
                depth_first[s_top + 1] = c_first
                depth_last[s_top + 1] = c_last
                if c_first > c_last:
                    ok_top = False
                    break

            if not ok_top:
                continue

            if top_levels < num_nodes:
                step = top_levels
                f_idx = np.int32(0)
                while True:
                    if step == num_nodes:
                        has_val = False
                        for i in range(order_2x + 1):
                            if depth_series[num_nodes, i + offset] != 0:
                                has_val = True
                                break
                        if has_val:
                            packed_w = np.int64(0)
                            for i in range(num_nodes):
                                if weight_offsets[i] < 0:
                                    continue
                                m_vec = flux_arr[i, flux_indices[i]]
                                net_flux = 0
                                for r_idx in range(ranks[i]):
                                    net_flux += m_vec[r_idx]
                                packed_w |= (
                                    np.int64(net_flux + weight_offsets[i])
                                    << weight_shifts[i]
                                )

                            if packed_w not in local_total_res:
                                local_total_res[packed_w] = np.zeros(
                                    order_2x + 1, dtype=np.int64
                                )
                            target = local_total_res[packed_w]
                            for i in range(order_2x + 1):
                                target[i] += depth_series[num_nodes, i + offset]

                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[num_nodes - 1 - step] + 1
                        continue

                    node_idx = num_nodes - 1 - step
                    if f_idx >= num_fluxes[node_idx]:
                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[num_nodes - 1 - step] + 1
                        continue

                    last_c = coeff_last_nz[node_idx, f_idx]
                    if last_c < 0:
                        f_idx += 1
                        continue

                    if is_peeled[node_idx] == 1:
                        p_u = peel_parent[node_idx]
                        rem_next = (
                            rem_stack[step]
                            - edge_sub_min[node_idx, flux_indices[p_u]]
                            + sub_min[node_idx, f_idx]
                        )
                    else:
                        rem_next = (
                            rem_stack[step]
                            - core_node_min[node_idx]
                            + sub_min[node_idx, f_idx]
                        )

                    d2 = dim2_arr[node_idx, f_idx]
                    extra_dim = d2
                    ri = ranks[node_idx]
                    for e_idx in range(len(edge_u)):
                        u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                        other = -1
                        if v == node_idx and u > node_idx:
                            other = u
                        elif u == node_idx and v > node_idx:
                            other = v
                        if other != -1:
                            extra_dim += (
                                mixing_dim_2x_numba(
                                    flux_arr[other, flux_indices[other]],
                                    flux_arr[node_idx, f_idx],
                                    w,
                                    ranks[other],
                                    ri,
                                    edge_t[e_idx],
                                )
                                >> half_integer
                            )

                    acc_dim = dim_stack[step] + extra_dim
                    if acc_dim + rem_next > order_2x:
                        f_idx += 1
                        continue
                    dim_stack[step + 1] = acc_dim
                    rem_stack[step + 1] = rem_next
                    flux_indices[node_idx] = f_idx

                    prev_s = depth_series[step]
                    curr_s = depth_series[step + 1]
                    old_cf = depth_first[step + 1]
                    old_cl = depth_last[step + 1]
                    if old_cf <= old_cl:
                        curr_s[old_cf : old_cl + 1] = 0
                    p_coeffs = coeff_arr[node_idx, f_idx]
                    p_first = depth_first[step]
                    p_last = depth_last[step]
                    max_step_idx = min(
                        series_size - 1,
                        offset + order_2x - rem_next,
                    )
                    lim_e1 = min(p_last, max_step_idx - extra_dim)
                    c_first = np.int32(series_size)
                    c_last = np.int32(-1)
                    for e1 in range(p_first, lim_e1 + 1):
                        c1 = prev_s[e1]
                        if c1 == 0:
                            continue
                        lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                        for e2 in range(lim_e2 + 1):
                            c2 = p_coeffs[e2]
                            if c2 != 0:
                                e_final = e1 + e2 + extra_dim
                                if 0 <= e_final < series_size:
                                    curr_s[e_final] += c1 * c2
                                    if e_final < c_first:
                                        c_first = np.int32(e_final)
                                    if e_final > c_last:
                                        c_last = np.int32(e_final)
                    depth_first[step + 1] = c_first
                    depth_last[step + 1] = c_last
                    if c_first > c_last:
                        f_idx += 1
                        continue
                    step += 1
                    f_idx = 0
            else:
                has_val = False
                for i in range(order_2x + 1):
                    if depth_series[num_nodes, i + offset] != 0:
                        has_val = True
                        break
                if has_val:
                    packed_w = np.int64(0)
                    for i in range(num_nodes):
                        if weight_offsets[i] < 0:
                            continue
                        m_vec = flux_arr[i, flux_indices[i]]
                        net_flux = 0
                        for r_idx in range(ranks[i]):
                            net_flux += m_vec[r_idx]
                        packed_w |= (
                            np.int64(net_flux + weight_offsets[i])
                            << weight_shifts[i]
                        )
                    if packed_w not in local_total_res:
                        local_total_res[packed_w] = np.zeros(
                            order_2x + 1, dtype=np.int64
                        )
                    target = local_total_res[packed_w]
                    for i in range(order_2x + 1):
                        target[i] += depth_series[num_nodes, i + offset]

    for w_id in range(num_workers):
        local_res = per_worker_results[np.int64(w_id)]
        for w_key, series in local_res.items():
            if w_key not in final_res:
                final_res[w_key] = np.zeros(order_2x + 1, dtype=np.int64)
            final_res[w_key] += series
        local_res.clear()
    return final_res


@njit(cache=True)
def _dfs_refined_numba_branch_core(
    num_nodes: int,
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
    offset: int,
    weight_shifts: np.ndarray,
    weight_offsets: np.ndarray,
    half_integer: int,
    keep_node_flux: int,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
) -> Dict:
    """Core JIT engine for single-threaded refined DFS branch evaluation.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        weight_shifts (np.ndarray): Bit shifts for packing topological fugacity
            exponents.
        weight_offsets (np.ndarray): Non-negative offsets added to net magnetic
            fluxes before bit packing.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        keep_node_flux (int): Index of the cut-vertex node whose flux index is
            retained.
        max_cv_shift (int): Maximum negative conformal dimension shift at the
            cut vertex.
        cv_shifts (np.ndarray): Per-flux negative conformal dimension shifts at
            the cut vertex.

    Returns:
        Dict: Numba typed dictionary mapping packed topological weight keys to
        2D arrays indexed by `(cut_flux_idx, t_power)`.
    """
    if keep_node_flux == -1:
        keep_node_flux = num_nodes - 1
    kf_size = num_fluxes[keep_node_flux]
    use_cv_shifts = len(cv_shifts) >= kf_size

    (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        _out_min,
        min_tot,
        core_node_min,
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
        half_integer,
        keep_node_flux,
        True,
        max_cv_shift,
        cv_shifts,
    )

    eff_order_2x = order_2x + max_cv_shift
    active_out_size = np.int64(order_2x + 1)
    for kf_i in range(kf_size):
        if min_tot[keep_node_flux, kf_i] <= order_2x:
            ord_kf = order_2x + (
                int(cv_shifts[kf_i]) if use_cv_shifts else max_cv_shift
            )
            if ord_kf + 1 > active_out_size:
                active_out_size = np.int64(ord_kf + 1)
    out_size = active_out_size

    coeff_width = coeff_arr.shape[2]
    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int32)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int32(0)
        for f_i in range(nf_i):
            d2_i = dim2_arr[i, f_i]
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                if coeff_arr[i, f_i, e2] != 0:
                    last_c = np.int32(e2)
                    break
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(eff_order_2x + offset - int(min_rem_d2[0]) + 1)

    total_res = Dict.empty(key_type=types.int64, value_type=types.int64[:, :])

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1
    depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
    depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
    depth_first[0] = offset
    depth_last[0] = offset

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    rem_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    init_rem = np.int32(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]
    rem_stack[0] = init_rem
    cur_eff_order = eff_order_2x
    step = 0
    f_idx = 0

    while True:
        if step == num_nodes:
            key_idx = flux_indices[keep_node_flux]
            lim_out = min(int(out_size), int(cur_eff_order + 1))
            has_val = False
            for i in range(lim_out):
                if depth_series[num_nodes, i + offset] != 0:
                    has_val = True
                    break
            if has_val:
                packed_w = np.int64(0)
                for i in range(num_nodes):
                    if weight_offsets[i] < 0:
                        continue
                    m_vec = flux_arr[i, flux_indices[i]]
                    net_flux = 0
                    for r_idx in range(ranks[i]):
                        net_flux += m_vec[r_idx]
                    packed_w |= (
                        np.int64(net_flux + weight_offsets[i])
                        << weight_shifts[i]
                    )

                if packed_w not in total_res:
                    total_res[packed_w] = np.zeros(
                        (kf_size, out_size), dtype=np.int64
                    )

                target = total_res[packed_w]
                for i in range(lim_out):
                    target[key_idx, i] += depth_series[num_nodes, i + offset]

            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[num_nodes - 1 - step] + 1
            continue

        node_idx = num_nodes - 1 - step
        if f_idx >= num_fluxes[node_idx]:
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[num_nodes - 1 - step] + 1
            continue

        last_c = coeff_last_nz[node_idx, f_idx]
        if last_c < 0:
            f_idx += 1
            continue

        if node_idx == keep_node_flux:
            if use_cv_shifts:
                cur_eff_order = order_2x + int(cv_shifts[f_idx])
            else:
                cur_eff_order = eff_order_2x

        if is_peeled[node_idx] == 1:
            p_u = peel_parent[node_idx]
            rem_next = (
                rem_stack[step]
                - edge_sub_min[node_idx, flux_indices[p_u]]
                + sub_min[node_idx, f_idx]
            )
        else:
            rem_next = (
                rem_stack[step]
                - core_node_min[node_idx]
                + sub_min[node_idx, f_idx]
            )

        d2 = dim2_arr[node_idx, f_idx]
        extra_dim = 0 if node_idx == keep_node_flux else d2
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w, e_tt = (
                edge_u[e_idx],
                edge_v[e_idx],
                edge_w[e_idx],
                edge_t[e_idx],
            )
            other = -1
            if v == node_idx and u > node_idx:
                other = u
            elif u == node_idx and v > node_idx:
                other = v
            if other != -1:
                extra_dim += (
                    mixing_dim_2x_numba(
                        flux_arr[other, flux_indices[other]],
                        flux_arr[node_idx, f_idx],
                        w,
                        ranks[other],
                        ri,
                        e_tt,
                    )
                    >> half_integer
                )

        acc_dim = dim_stack[step] + extra_dim
        if acc_dim + rem_next > cur_eff_order:
            f_idx += 1
            continue

        dim_stack[step + 1] = acc_dim
        rem_stack[step + 1] = rem_next
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[step]
        curr_s = depth_series[step + 1]
        old_cf = depth_first[step + 1]
        old_cl = depth_last[step + 1]
        if old_cf <= old_cl:
            curr_s[old_cf : old_cl + 1] = 0

        p_coeffs = coeff_arr[node_idx, f_idx]
        p_first = depth_first[step]
        p_last = depth_last[step]
        max_step_idx = min(
            series_size - 1,
            offset + cur_eff_order - rem_next,
        )
        lim_e1 = min(p_last, max_step_idx - extra_dim)
        c_first = np.int32(series_size)
        c_last = np.int32(-1)

        for e1 in range(p_first, lim_e1 + 1):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
            for e2 in range(lim_e2 + 1):
                c2 = p_coeffs[e2]
                if c2 != 0:
                    e_final = e1 + e2 + extra_dim
                    if 0 <= e_final < series_size:
                        curr_s[e_final] += c1 * c2
                        if e_final < c_first:
                            c_first = np.int32(e_final)
                        if e_final > c_last:
                            c_last = np.int32(e_final)

        depth_first[step + 1] = c_first
        depth_last[step + 1] = c_last
        if c_first > c_last:
            f_idx += 1
            continue
        step += 1
        f_idx = 0
    return total_res


def compute_dfs_refined_numba_branch(
    num_nodes: int,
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
    offset: int,
    weight_shifts: np.ndarray,
    weight_offsets: np.ndarray,
    half_integer: int,
    keep_node_flux: int = -1,
    max_cv_shift: int = 0,
    cv_shifts: np.ndarray | None = None,
) -> Dict:
    """Evaluates refined Coulomb branch Hilbert series via partitioned DFS.

    Partitions by a target branch node via Depth First Search (DFS),
    retaining topological fugacities.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        weight_shifts (np.ndarray): Bit shifts for packing topological fugacity
            exponents.
        weight_offsets (np.ndarray): Non-negative offsets added to net magnetic
            fluxes before bit packing.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum negative conformal dimension
            shift at the cut vertex. Defaults to `0`.
        cv_shifts (np.ndarray | None, optional): Per-flux negative conformal
            dimension shifts at the cut vertex. Defaults to `None`.

    Returns:
        Dict: Numba typed dictionary mapping packed topological weight keys to
            2D arrays indexed by `(cut_flux_idx, t_power)`.
    """
    cv_shifts_arr = (
        np.empty(0, dtype=np.int32)
        if cv_shifts is None
        else np.asarray(cv_shifts, dtype=np.int32)
    )
    return _dfs_refined_numba_branch_core(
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
        weight_shifts,
        weight_offsets,
        half_integer,
        keep_node_flux,
        max_cv_shift,
        cv_shifts_arr,
    )


@njit(parallel=True, cache=True)
def _dfs_parallel_refined_numba_branch_core(
    num_nodes: int,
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
    offset: int,
    weight_shifts: np.ndarray,
    weight_offsets: np.ndarray,
    half_integer: int,
    keep_node_flux: int,
    max_cv_shift: int,
    num_cpus: int,
    cv_shifts: np.ndarray,
) -> Dict:
    """Core JIT engine for parallel refined DFS branch evaluation.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        weight_shifts (np.ndarray): Bit shifts for packing topological fugacity
            exponents.
        weight_offsets (np.ndarray): Non-negative offsets added to net magnetic
            fluxes before bit packing.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        keep_node_flux (int): Index of the cut-vertex node whose flux index is
            retained.
        max_cv_shift (int): Maximum negative conformal dimension shift at the
            cut vertex.
        num_cpus (int): Number of CPU worker threads.
        cv_shifts (np.ndarray): Per-flux negative conformal dimension shifts at
            the cut vertex.

    Returns:
        Dict: Numba typed dictionary mapping packed topological weight keys to
        2D arrays indexed by `(cut_flux_idx, t_power)`.
    """
    if keep_node_flux == -1:
        keep_node_flux = num_nodes - 1
    kf_size = num_fluxes[keep_node_flux]
    use_cv_shifts = len(cv_shifts) >= kf_size

    (
        is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        _out_min,
        min_tot,
        core_node_min,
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
        half_integer,
        keep_node_flux,
        True,
        max_cv_shift,
        cv_shifts,
    )

    eff_order_2x = order_2x + max_cv_shift
    active_out_size = np.int64(order_2x + 1)
    for kf_i in range(kf_size):
        if min_tot[keep_node_flux, kf_i] <= order_2x:
            ord_kf = order_2x + (
                int(cv_shifts[kf_i]) if use_cv_shifts else max_cv_shift
            )
            if ord_kf + 1 > active_out_size:
                active_out_size = np.int64(ord_kf + 1)
    out_size = active_out_size

    coeff_width = coeff_arr.shape[2]
    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int32)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int32(0)
        for f_i in range(nf_i):
            d2_i = dim2_arr[i, f_i]
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                if coeff_arr[i, f_i, e2] != 0:
                    last_c = np.int32(e2)
                    break
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int32)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(eff_order_2x + offset - int(min_rem_d2[0]) + 1)

    merged_res = Dict.empty(key_type=types.int64, value_type=types.int64[:, :])
    node0 = num_nodes - 1
    valid_f0 = np.empty(num_fluxes[node0], dtype=np.int32)
    n0_fluxes = np.int64(0)
    for f0_cand in range(num_fluxes[node0]):
        if coeff_last_nz[node0, f0_cand] >= 0:
            valid_f0[n0_fluxes] = f0_cand
            n0_fluxes += 1

    if n0_fluxes == 0:
        return merged_res

    n1_fluxes = (
        np.int64(num_fluxes[num_nodes - 2]) if num_nodes > 1 else np.int64(1)
    )
    use_3_levels = num_nodes > 2 and (
        n0_fluxes * n1_fluxes < max(16, 8 * int(num_cpus))
    )
    n2_fluxes = (
        np.int64(num_fluxes[num_nodes - 3]) if use_3_levels else np.int64(1)
    )
    top_levels = 3 if use_3_levels else (2 if num_nodes > 1 else 1)
    n12_fluxes = n1_fluxes * n2_fluxes
    total_tasks = n0_fluxes * n12_fluxes
    num_workers = min(int(total_tasks), max(1, 4 * int(num_cpus)))
    if num_workers < 1:
        num_workers = 1

    init_rem = np.int32(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]

    per_worker_results = List()
    for _ in range(num_workers):
        per_worker_results.append(
            Dict.empty(key_type=types.int64, value_type=types.int64[:, :])
        )

    for w_id in prange(num_workers):
        local_total_res = per_worker_results[np.int64(w_id)]
        depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
        depth_series[0, offset] = 1
        depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
        depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
        depth_first[0] = offset
        depth_last[0] = offset

        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        rem_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        rem_stack[0] = init_rem
        top_f = np.zeros(3, dtype=np.int32)
        cur_eff_order = eff_order_2x

        for task_idx in range(w_id, total_tasks, num_workers):
            idx0 = np.int32(task_idx // n12_fluxes)
            rem_12 = task_idx % n12_fluxes
            top_f[0] = valid_f0[idx0]
            top_f[1] = np.int32(rem_12 // n2_fluxes)
            top_f[2] = np.int32(rem_12 % n2_fluxes)
            cur_eff_order = eff_order_2x

            ok_top = True
            for s_top in range(top_levels):
                node_idx = num_nodes - 1 - s_top
                f_idx = top_f[s_top]
                last_c = coeff_last_nz[node_idx, f_idx]
                if last_c < 0:
                    ok_top = False
                    break

                if node_idx == keep_node_flux:
                    if use_cv_shifts:
                        cur_eff_order = order_2x + int(cv_shifts[f_idx])
                    else:
                        cur_eff_order = eff_order_2x

                if is_peeled[node_idx] == 1:
                    p_u = peel_parent[node_idx]
                    rem_next = (
                        rem_stack[s_top]
                        - edge_sub_min[node_idx, flux_indices[p_u]]
                        + sub_min[node_idx, f_idx]
                    )
                else:
                    rem_next = (
                        rem_stack[s_top]
                        - core_node_min[node_idx]
                        + sub_min[node_idx, f_idx]
                    )

                d2 = dim2_arr[node_idx, f_idx]
                extra_dim = 0 if node_idx == keep_node_flux else d2
                ri = ranks[node_idx]
                for e_idx in range(len(edge_u)):
                    u, v, w, e_tt = (
                        edge_u[e_idx],
                        edge_v[e_idx],
                        edge_w[e_idx],
                        edge_t[e_idx],
                    )
                    other = -1
                    if v == node_idx and u > node_idx:
                        other = u
                    elif u == node_idx and v > node_idx:
                        other = v
                    if other != -1:
                        extra_dim += (
                            mixing_dim_2x_numba(
                                flux_arr[other, flux_indices[other]],
                                flux_arr[node_idx, f_idx],
                                w,
                                ranks[other],
                                ri,
                                e_tt,
                            )
                            >> half_integer
                        )

                acc_dim = dim_stack[s_top] + extra_dim
                if acc_dim + rem_next > cur_eff_order:
                    ok_top = False
                    break

                dim_stack[s_top + 1] = acc_dim
                rem_stack[s_top + 1] = rem_next
                flux_indices[node_idx] = f_idx

                prev_s = depth_series[s_top]
                curr_s = depth_series[s_top + 1]
                old_cf = depth_first[s_top + 1]
                old_cl = depth_last[s_top + 1]
                if old_cf <= old_cl:
                    curr_s[old_cf : old_cl + 1] = 0

                p_coeffs = coeff_arr[node_idx, f_idx]
                p_first = depth_first[s_top]
                p_last = depth_last[s_top]
                max_step_idx = min(
                    series_size - 1, offset + cur_eff_order - rem_next
                )
                lim_e1 = min(p_last, max_step_idx - extra_dim)
                c_first = np.int32(series_size)
                c_last = np.int32(-1)
                for e1 in range(p_first, lim_e1 + 1):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                    for e2 in range(lim_e2 + 1):
                        c2 = p_coeffs[e2]
                        if c2 != 0:
                            e_final = e1 + e2 + extra_dim
                            if 0 <= e_final < series_size:
                                curr_s[e_final] += c1 * c2
                                if e_final < c_first:
                                    c_first = np.int32(e_final)
                                if e_final > c_last:
                                    c_last = np.int32(e_final)
                depth_first[s_top + 1] = c_first
                depth_last[s_top + 1] = c_last
                if c_first > c_last:
                    ok_top = False
                    break

            if not ok_top:
                continue

            if top_levels < num_nodes:
                step = top_levels
                f_idx = np.int32(0)
                while True:
                    if step == num_nodes:
                        key_idx = flux_indices[keep_node_flux]
                        lim_out = min(int(out_size), int(cur_eff_order + 1))
                        has_val = False
                        for i in range(lim_out):
                            if depth_series[num_nodes, i + offset] != 0:
                                has_val = True
                                break
                        if has_val:
                            packed_w = np.int64(0)
                            for i in range(num_nodes):
                                if weight_offsets[i] < 0:
                                    continue
                                m_vec = flux_arr[i, flux_indices[i]]
                                net_flux = 0
                                for r_idx in range(ranks[i]):
                                    net_flux += m_vec[r_idx]
                                packed_w |= (
                                    np.int64(net_flux + weight_offsets[i])
                                    << weight_shifts[i]
                                )

                            if packed_w not in local_total_res:
                                local_total_res[packed_w] = np.zeros(
                                    (kf_size, out_size), dtype=np.int64
                                )
                            target = local_total_res[packed_w]
                            for i in range(lim_out):
                                target[key_idx, i] += depth_series[
                                    num_nodes, i + offset
                                ]

                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[num_nodes - 1 - step] + 1
                        continue

                    node_idx = num_nodes - 1 - step
                    if f_idx >= num_fluxes[node_idx]:
                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[num_nodes - 1 - step] + 1
                        continue

                    last_c = coeff_last_nz[node_idx, f_idx]
                    if last_c < 0:
                        f_idx += 1
                        continue

                    if node_idx == keep_node_flux:
                        if use_cv_shifts:
                            cur_eff_order = order_2x + int(cv_shifts[f_idx])
                        else:
                            cur_eff_order = eff_order_2x

                    if is_peeled[node_idx] == 1:
                        p_u = peel_parent[node_idx]
                        rem_next = (
                            rem_stack[step]
                            - edge_sub_min[node_idx, flux_indices[p_u]]
                            + sub_min[node_idx, f_idx]
                        )
                    else:
                        rem_next = (
                            rem_stack[step]
                            - core_node_min[node_idx]
                            + sub_min[node_idx, f_idx]
                        )

                    d2 = dim2_arr[node_idx, f_idx]
                    extra_dim = 0 if node_idx == keep_node_flux else d2
                    ri = ranks[node_idx]
                    for e_idx in range(len(edge_u)):
                        u, v, w, e_tt = (
                            edge_u[e_idx],
                            edge_v[e_idx],
                            edge_w[e_idx],
                            edge_t[e_idx],
                        )
                        other = -1
                        if v == node_idx and u > node_idx:
                            other = u
                        elif u == node_idx and v > node_idx:
                            other = v
                        if other != -1:
                            extra_dim += (
                                mixing_dim_2x_numba(
                                    flux_arr[other, flux_indices[other]],
                                    flux_arr[node_idx, f_idx],
                                    w,
                                    ranks[other],
                                    ri,
                                    e_tt,
                                )
                                >> half_integer
                            )

                    acc_dim = dim_stack[step] + extra_dim
                    if acc_dim + rem_next > cur_eff_order:
                        f_idx += 1
                        continue
                    dim_stack[step + 1] = acc_dim
                    rem_stack[step + 1] = rem_next
                    flux_indices[node_idx] = f_idx

                    prev_s = depth_series[step]
                    curr_s = depth_series[step + 1]
                    old_cf = depth_first[step + 1]
                    old_cl = depth_last[step + 1]
                    if old_cf <= old_cl:
                        curr_s[old_cf : old_cl + 1] = 0
                    p_coeffs = coeff_arr[node_idx, f_idx]
                    p_first = depth_first[step]
                    p_last = depth_last[step]
                    max_step_idx = min(
                        series_size - 1,
                        offset + cur_eff_order - rem_next,
                    )
                    lim_e1 = min(p_last, max_step_idx - extra_dim)
                    c_first = np.int32(series_size)
                    c_last = np.int32(-1)

                    for e1 in range(p_first, lim_e1 + 1):
                        c1 = prev_s[e1]
                        if c1 == 0:
                            continue
                        lim_e2 = min(last_c, max_step_idx - extra_dim - e1)
                        for e2 in range(lim_e2 + 1):
                            c2 = p_coeffs[e2]
                            if c2 != 0:
                                e_final = e1 + e2 + extra_dim
                                if 0 <= e_final < series_size:
                                    curr_s[e_final] += c1 * c2
                                    if e_final < c_first:
                                        c_first = np.int32(e_final)
                                    if e_final > c_last:
                                        c_last = np.int32(e_final)
                    depth_first[step + 1] = c_first
                    depth_last[step + 1] = c_last
                    if c_first > c_last:
                        f_idx += 1
                        continue
                    step += 1
                    f_idx = 0
            else:
                key_idx = flux_indices[keep_node_flux]
                lim_out = min(int(out_size), int(cur_eff_order + 1))
                has_val = False
                for i in range(lim_out):
                    if depth_series[num_nodes, i + offset] != 0:
                        has_val = True
                        break
                if has_val:
                    packed_w = np.int64(0)
                    for i in range(num_nodes):
                        if weight_offsets[i] < 0:
                            continue
                        m_vec = flux_arr[i, flux_indices[i]]
                        net_flux = 0
                        for r_idx in range(ranks[i]):
                            net_flux += m_vec[r_idx]
                        packed_w |= (
                            np.int64(net_flux + weight_offsets[i])
                            << weight_shifts[i]
                        )
                    if packed_w not in local_total_res:
                        local_total_res[packed_w] = np.zeros(
                            (kf_size, out_size), dtype=np.int64
                        )
                    target = local_total_res[packed_w]
                    for i in range(lim_out):
                        target[key_idx, i] += depth_series[
                            num_nodes, i + offset
                        ]

    for w_id in range(num_workers):
        task_res = per_worker_results[np.int64(w_id)]
        for k, v in task_res.items():
            if k not in merged_res:
                merged_res[k] = np.copy(v)
            else:
                target = merged_res[k]
                for i in range(kf_size):
                    for j in range(out_size):
                        target[i, j] += v[i, j]
        task_res.clear()
    return merged_res


def compute_dfs_parallel_refined_numba_branch(
    num_nodes: int,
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
    offset: int,
    weight_shifts: np.ndarray,
    weight_offsets: np.ndarray,
    half_integer: int,
    keep_node_flux: int = -1,
    max_cv_shift: int = 0,
    num_cpus: int = 4,
    cv_shifts: np.ndarray | None = None,
) -> Dict:
    """Evaluates refined Coulomb branch Hilbert series via parallel DFS.

    Partitions by a target branch node via parallelized Depth First Search
    (DFS), retaining topological fugacities.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant flux configurations per
            node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor Taylor
            coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Bit-packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        weight_shifts (np.ndarray): Bit shifts for packing topological fugacity
            exponents.
        weight_offsets (np.ndarray): Non-negative offsets added to net magnetic
            fluxes before bit packing.
        half_integer (int): Bit-shift flag (`1` for half-integer coset, `0` for
            integer).
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum negative conformal dimension
            shift at the cut vertex. Defaults to `0`.
        num_cpus (int, optional): Number of CPU worker threads. Defaults to `4`.
        cv_shifts (np.ndarray | None, optional): Per-flux negative conformal
            dimension shifts at the cut vertex. Defaults to `None`.

    Returns:
        Dict: Numba typed dictionary mapping packed topological weight keys to
            2D arrays indexed by `(cut_flux_idx, t_power)`.
    """
    cv_shifts_arr = (
        np.empty(0, dtype=np.int32)
        if cv_shifts is None
        else np.asarray(cv_shifts, dtype=np.int32)
    )
    return _dfs_parallel_refined_numba_branch_core(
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
        weight_shifts,
        weight_offsets,
        half_integer,
        keep_node_flux,
        max_cv_shift,
        num_cpus,
        cv_shifts_arr,
    )
