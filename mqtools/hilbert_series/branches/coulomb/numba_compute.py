"""Numba-accelerated kernels for Coulomb branch magnetic lattice evaluations.

Accelerates conformal dimension calculations and multi-variable polynomial
convolutions over G-monopole flux configurations.
"""

from __future__ import annotations

import numpy as np

# Numba imports
from numba import njit, prange, types
from numba.typed import Dict, List


@njit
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
    if q_u == 0:
        q_u = 1
    if q_v == 0:
        q_v = 1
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


@njit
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
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates the unrefined Coulomb branch Hilbert series via DP.

    Uses Dynamic Programming (DP) state-compression over the quiver nodes,
    retaining the series factorized along a fixed topological branch partitioned
    by the magnetic fluxes of the branch node.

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

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(out_keys, out_vals)` mapping
            retained flux indices to their series coefficient arrays.

    Raises:
        MemoryError: If the active DP state dictionary exceeds `max_mem_gb`.
    """
    # Calculate shifts and masks for variable bit-packing
    shifts = np.zeros(num_nodes, dtype=np.int64)
    masks = np.zeros(num_nodes, dtype=np.int64)
    curr_shift = np.int64(0)
    for i in range(num_nodes):
        shifts[i] = curr_shift
        masks[i] = (np.int64(1) << np.int64(bits_arr[i])) - 1
        curr_shift += np.int64(bits_arr[i])

    # Determine the required active front per step
    active_masks_bits = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        mask = np.int64(0)
        for j in range(i + 1):
            has_future = False
            for e_idx in range(len(edge_u)):
                u = edge_u[e_idx]
                v = edge_v[e_idx]
                if (u == j and v > i) or (v == j and u > i):
                    has_future = True
                    break
            if has_future:
                mask |= masks[j] << shifts[j]
        active_masks_bits[i] = mask

    if keep_node_flux != -1 and num_nodes > 0:
        for i in range(keep_node_flux, num_nodes):
            active_masks_bits[i] |= (
                masks[keep_node_flux] << shifts[keep_node_flux]
            )

    # initialize DP states
    states = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    arr_size = order_2x + offset + 201
    init_series = np.zeros(arr_size, dtype=np.int64)
    init_series[offset] = 1
    states[0] = init_series

    bytes_per_state = arr_size * 8 + 128
    max_bytes = max_mem_gb * 1024 * 1024 * 1024

    for i in range(num_nodes):
        new_states = Dict.empty(key_type=types.int64, value_type=types.int64[:])
        flux_count = num_fluxes[i]
        rank_i = np.int32(ranks[i])

        # Pre-extract mask information for this step
        mask_ff = active_masks_bits[i]

        for prev_key, prev_series in states.items():
            for f_idx in range(flux_count):
                d2 = dim2_arr[i, f_idx]

                extra_dim = d2
                for e_idx in range(len(edge_u)):
                    u = edge_u[e_idx]
                    v = edge_v[e_idx]
                    w = edge_w[e_idx]
                    prev_node = -1
                    if v == i and u < i:
                        prev_node = u
                    elif u == i and v < i:
                        prev_node = v
                    if prev_node != -1:
                        prev_f_idx = np.int32(
                            (prev_key >> shifts[prev_node]) & masks[prev_node]
                        )
                        extra_dim += (
                            mixing_dim_2x_numba(
                                flux_arr[i, f_idx],
                                flux_arr[prev_node, prev_f_idx],
                                w,
                                rank_i,
                                ranks[prev_node],
                                edge_t[e_idx],
                            )
                            >> half_integer
                        )

                current_full_key = prev_key | (np.int64(f_idx) << shifts[i])
                new_key = current_full_key & mask_ff

                # Convolution
                if new_key not in new_states:
                    new_states[new_key] = np.zeros(arr_size, dtype=np.int64)

                target = new_states[new_key]
                p_coeffs = coeff_arr[i, f_idx]

                for e1 in range(arr_size):
                    c1 = prev_series[e1]
                    if c1 == 0:
                        continue
                    for e2 in range(order_2x + offset + 201):
                        c2 = p_coeffs[e2]
                        if c2 == 0:
                            continue
                        e_final = e1 + e2 + extra_dim
                        if 0 <= e_final < arr_size:
                            target[e_final] += c1 * c2
        states = new_states
        if max_mem_gb > 0 and len(states) * bytes_per_state > max_bytes:
            raise MemoryError("DP states exceeded memory limit")

    num_states = len(states)
    out_keys = np.zeros(num_states, dtype=np.int64)
    out_vals = np.zeros((num_states, arr_size), dtype=np.int64)

    if keep_node_flux != -1:
        shift_val = shifts[keep_node_flux]
        mask_val = masks[keep_node_flux]
    else:
        shift_val = shifts[num_nodes - 1]
        mask_val = masks[num_nodes - 1]

    for idx, (k, v) in enumerate(states.items()):
        out_keys[idx] = (k >> shift_val) & mask_val
        out_vals[idx] = v

    return out_keys, out_vals


@njit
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
) -> np.ndarray:
    """Evaluates the unrefined Coulomb branch Hilbert series via DP.

    Uses Dynamic Programming (DP) state-compression over the quiver nodes.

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

    Returns:
        np.ndarray: Unrefined series coefficients up to `order_2x`.

    Raises:
        MemoryError: If the active DP state dictionary exceeds `max_mem_gb`.
    """
    # Calculate shifts and masks for variable bit-packing
    shifts = np.zeros(num_nodes, dtype=np.int64)
    masks = np.zeros(num_nodes, dtype=np.int64)
    curr_shift = np.int64(0)
    for i in range(num_nodes):
        shifts[i] = curr_shift
        masks[i] = (np.int64(1) << np.int64(bits_arr[i])) - 1
        curr_shift += np.int64(bits_arr[i])

    # Determine the required active front per step
    active_masks_bits = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        mask = np.int64(0)
        for j in range(i + 1):
            has_future = False
            for e_idx in range(len(edge_u)):
                u = edge_u[e_idx]
                v = edge_v[e_idx]
                if (u == j and v > i) or (v == j and u > i):
                    has_future = True
                    break
            if has_future:
                mask |= masks[j] << shifts[j]
        active_masks_bits[i] = mask

    # initialize DP states
    states = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    arr_size = order_2x + offset + 201
    init_series = np.zeros(arr_size, dtype=np.int64)
    init_series[offset] = 1
    states[0] = init_series

    bytes_per_state = arr_size * 8 + 128
    max_bytes = max_mem_gb * 1024 * 1024 * 1024

    for i in range(num_nodes):
        new_states = Dict.empty(key_type=types.int64, value_type=types.int64[:])
        flux_count = num_fluxes[i]
        rank_i = np.int32(ranks[i])

        # Pre-extract mask information for this step
        mask_ff = active_masks_bits[i]

        for prev_key, prev_series in states.items():
            for f_idx in range(flux_count):
                d2 = dim2_arr[i, f_idx]

                extra_dim = d2
                for e_idx in range(len(edge_u)):
                    u = edge_u[e_idx]
                    v = edge_v[e_idx]
                    w = edge_w[e_idx]
                    prev_node = -1
                    if v == i and u < i:
                        prev_node = u
                    elif u == i and v < i:
                        prev_node = v
                    if prev_node != -1:
                        prev_f_idx = np.int32(
                            (prev_key >> shifts[prev_node]) & masks[prev_node]
                        )
                        extra_dim += (
                            mixing_dim_2x_numba(
                                flux_arr[i, f_idx],
                                flux_arr[prev_node, prev_f_idx],
                                w,
                                rank_i,
                                ranks[prev_node],
                                edge_t[e_idx],
                            )
                            >> half_integer
                        )

                current_full_key = prev_key | (np.int64(f_idx) << shifts[i])
                new_key = current_full_key & mask_ff

                # Convolution
                if new_key not in new_states:
                    new_states[new_key] = np.zeros(arr_size, dtype=np.int64)

                target = new_states[new_key]
                p_coeffs = coeff_arr[i, f_idx]

                for e1 in range(arr_size):
                    c1 = prev_series[e1]
                    if c1 == 0:
                        continue
                    for e2 in range(order_2x + offset + 201):
                        c2 = p_coeffs[e2]
                        if c2 == 0:
                            continue
                        e_final = e1 + e2 + extra_dim
                        if 0 <= e_final < arr_size:
                            target[e_final] += c1 * c2
        states = new_states
        if max_mem_gb > 0 and len(states) * bytes_per_state > max_bytes:
            raise MemoryError("DP states exceeded memory limit")

    total_res = np.zeros(order_2x + 1, dtype=np.int64)
    for series in states.values():
        for e in range(order_2x + 1):
            if e + offset < arr_size:
                total_res[e] += series[e + offset]
    return total_res


@njit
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
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates unrefined Coulomb branch Hilbert series via partitioned DFS.

    Uses Depth First Search (DFS) partitioned by the magnetic fluxes of a
    designated branch node.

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

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(out_keys, out_vals)` mapping
            retained flux indices to their series coefficient arrays.
    """
    series_size = np.int64(order_2x + offset + 201)
    if keep_node_flux == -1:
        keep_node_flux = num_nodes - 1

    kf_size = num_fluxes[keep_node_flux]
    out_keys = np.zeros(kf_size, dtype=np.int64)
    for i in range(kf_size):
        out_keys[i] = i

    out_vals = np.zeros((kf_size, series_size), dtype=np.int64)

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    dim_stack[0] = 0
    node_idx = 0
    f_idx = 0

    while True:
        if node_idx == num_nodes:
            key_idx = flux_indices[keep_node_flux]
            for i in range(series_size):
                out_vals[key_idx, i] += depth_series[num_nodes, i]
            node_idx -= 1
            if node_idx < 0:
                break
            f_idx = flux_indices[node_idx] + 1
            continue

        if f_idx >= num_fluxes[node_idx]:
            node_idx -= 1
            if node_idx < 0:
                break
            f_idx = flux_indices[node_idx] + 1
            continue

        d2 = dim2_arr[node_idx, f_idx]
        if d2 > order_2x:
            f_idx += 1
            continue

        extra_dim = d2
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
            other = -1
            if v == node_idx and u < node_idx:
                other = u
            elif u == node_idx and v < node_idx:
                other = v
            if other != -1:
                extra_dim += (
                    mixing_dim_2x_numba(
                        flux_arr[node_idx, f_idx],
                        flux_arr[other, flux_indices[other]],
                        w,
                        ri,
                        ranks[other],
                        edge_t[e_idx],
                    )
                    >> half_integer
                )

        acc_dim = dim_stack[node_idx] + extra_dim

        dim_stack[node_idx + 1] = acc_dim
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[node_idx]
        curr_s = depth_series[node_idx + 1]
        curr_s[:] = 0
        p_coeffs = coeff_arr[node_idx, f_idx]
        max_e2 = min(order_2x - d2 + 1, p_coeffs.shape[0])
        has_nz = False

        for e1 in range(series_size):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            for e2 in range(max_e2):
                c2 = p_coeffs[e2]
                if c2 == 0:
                    continue
                e_final = e1 + e2 + extra_dim
                if 0 <= e_final < series_size:
                    curr_s[e_final] += c1 * c2
                    has_nz = True

        if not has_nz:
            f_idx += 1
            continue

        node_idx += 1
        f_idx = 0

    return out_keys, out_vals


@njit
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

    Uses Depth First Search (DFS) over the quiver nodes.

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
    series_size = np.int64(order_2x + offset + 1)
    total_res = np.zeros(order_2x + 1, dtype=np.int64)

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    dim_stack[0] = 0
    node_idx = 0
    f_idx = 0

    while True:
        if node_idx == num_nodes:
            for i in range(order_2x + 1):
                total_res[i] += depth_series[num_nodes, i + offset]
            node_idx -= 1
            if node_idx < 0:
                break
            f_idx = flux_indices[node_idx] + 1
            continue

        if f_idx >= num_fluxes[node_idx]:
            node_idx -= 1
            if node_idx < 0:
                break
            f_idx = flux_indices[node_idx] + 1
            continue

        d2 = dim2_arr[node_idx, f_idx]
        if d2 > order_2x:
            f_idx += 1
            continue

        extra_dim = d2
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
            other = -1
            if v == node_idx and u < node_idx:
                other = u
            elif u == node_idx and v < node_idx:
                other = v
            if other != -1:
                extra_dim += (
                    mixing_dim_2x_numba(
                        flux_arr[node_idx, f_idx],
                        flux_arr[other, flux_indices[other]],
                        w,
                        ri,
                        ranks[other],
                        edge_t[e_idx],
                    )
                    >> half_integer
                )

        acc_dim = dim_stack[node_idx] + extra_dim

        dim_stack[node_idx + 1] = acc_dim
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[node_idx]
        curr_s = depth_series[node_idx + 1]
        curr_s[:] = 0
        p_coeffs = coeff_arr[node_idx, f_idx]
        max_e2 = min(order_2x - d2 + 1, p_coeffs.shape[0])
        has_nz = False

        for e1 in range(series_size):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            for e2 in range(max_e2):
                c2 = p_coeffs[e2]
                if c2 == 0:
                    continue
                e_final = e1 + e2 + extra_dim
                if 0 <= e_final < series_size:
                    curr_s[e_final] += c1 * c2
                    has_nz = True

        if not has_nz:
            f_idx += 1
            continue

        node_idx += 1
        f_idx = 0
    return total_res


@njit(parallel=True)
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
) -> np.ndarray:
    """Evaluates unrefined Coulomb branch Hilbert series via parallel DFS.

    Uses parallelized Depth First Search (DFS) across independent flux tasks.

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
    series_size = np.int64(order_2x + offset + 1)

    n0_fluxes = np.int64(num_fluxes[0])
    n1_fluxes = np.int64(num_fluxes[1]) if num_nodes > 1 else np.int64(1)
    total_tasks = n0_fluxes * n1_fluxes

    per_task_res = np.zeros((total_tasks, order_2x + 1), dtype=np.int64)

    for task_idx in prange(total_tasks):
        f0_idx = np.int32(task_idx // n1_fluxes)
        f1_idx = np.int32(task_idx % n1_fluxes)

        branch_res_buffer = np.zeros(order_2x + 1, dtype=np.int64)
        depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
        depth_series[0, offset] = 1
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)

        flux_indices[0] = f0_idx
        d2_0 = dim2_arr[0, f0_idx]
        if d2_0 > order_2x:
            continue

        curr_s0 = depth_series[1]
        p0_coeffs = coeff_arr[0, f0_idx]
        max_e0 = min(order_2x - d2_0 + 1, p0_coeffs.shape[0])
        has_nz0 = False
        for e in range(max_e0):
            c = p0_coeffs[e]
            if c != 0:
                e_final = offset + e + d2_0
                if e_final >= 0 and e_final < series_size:
                    curr_s0[e_final] = c
                    has_nz0 = True
        if not has_nz0:
            continue
        dim_stack[1] = d2_0

        if num_nodes > 1:
            flux_indices[1] = f1_idx
            d2_1 = dim2_arr[1, f1_idx]
            if d2_1 > order_2x:
                continue

            extra_dim_1 = d2_1
            r1 = ranks[1]
            for e_idx in range(len(edge_u)):
                u_idx, v_idx, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                if (u_idx == 1 and v_idx == 0) or (v_idx == 1 and u_idx == 0):
                    extra_dim_1 += (
                        mixing_dim_2x_numba(
                            flux_arr[1, f1_idx],
                            flux_arr[0, f0_idx],
                            w,
                            r1,
                            ranks[0],
                            edge_t[e_idx],
                        )
                        >> half_integer
                    )

            if d2_0 + extra_dim_1 > order_2x:
                continue

            curr_s1 = depth_series[2]
            p1_coeffs = coeff_arr[1, f1_idx]
            max_e1 = min(order_2x - d2_1 + 1, p1_coeffs.shape[0])
            has_nz1 = False
            for e1 in range(series_size):
                c1 = curr_s0[e1]
                if c1 == 0:
                    continue

                for e2 in range(max_e1):
                    c2 = p1_coeffs[e2]
                    if c2 == 0:
                        continue
                    e_final = e1 + e2 + extra_dim_1
                    if e_final >= 0 and e_final < series_size:
                        curr_s1[e_final] += c1 * c2
                        has_nz1 = True
            if not has_nz1:
                continue
            dim_stack[2] = d2_0 + extra_dim_1
            start_node = 2
        else:
            start_node = 1

        if start_node < num_nodes:
            node_idx = start_node
            f_idx = 0
            while True:
                if node_idx == num_nodes:
                    for i in range(order_2x + 1):
                        branch_res_buffer[i] += depth_series[
                            num_nodes, i + offset
                        ]
                    node_idx -= 1
                    if node_idx < start_node:
                        break
                    f_idx = flux_indices[node_idx] + 1
                    continue
                if f_idx >= num_fluxes[node_idx]:
                    node_idx -= 1
                    if node_idx < start_node:
                        break
                    f_idx = flux_indices[node_idx] + 1
                    continue
                d2 = dim2_arr[node_idx, f_idx]
                if d2 > order_2x:
                    f_idx += 1
                    continue
                extra_dim = d2
                ri = ranks[node_idx]
                for e_idx in range(len(edge_u)):
                    u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                    other = -1
                    if v == node_idx and u < node_idx:
                        other = u
                    elif u == node_idx and v < node_idx:
                        other = v
                    if other != -1:
                        extra_dim += (
                            mixing_dim_2x_numba(
                                flux_arr[node_idx, f_idx],
                                flux_arr[other, flux_indices[other]],
                                w,
                                ri,
                                ranks[other],
                                edge_t[e_idx],
                            )
                            >> half_integer
                        )

                acc_dim = dim_stack[node_idx] + extra_dim
                dim_stack[node_idx + 1] = acc_dim

                flux_indices[node_idx] = f_idx
                prev_s = depth_series[node_idx]
                curr_s = depth_series[node_idx + 1]
                curr_s[:] = 0
                p_coeffs = coeff_arr[node_idx, f_idx]
                max_e2 = min(order_2x - d2 + 1, p_coeffs.shape[0])
                has_nz = False
                for e1 in range(series_size):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    for e2 in range(max_e2):
                        c2 = p_coeffs[e2]
                        if c2 == 0:
                            continue
                        e_final = e1 + e2 + extra_dim
                        if e_final >= 0 and e_final < series_size:
                            curr_s[e_final] += c1 * c2
                            has_nz = True
                if not has_nz:
                    f_idx += 1
                    continue
                node_idx += 1
                f_idx = 0
        else:
            for i in range(order_2x + 1):
                branch_res_buffer[i] += depth_series[num_nodes, i + offset]

        per_task_res[np.int64(task_idx)] = branch_res_buffer

    total_res_all = np.zeros(order_2x + 1, dtype=np.int64)
    for t in range(total_tasks):
        total_res_all += per_task_res[np.int64(t)]
    return total_res_all


@njit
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
    series_size = np.int64(order_2x + offset + 1)
    total_res = Dict.empty(key_type=types.int64, value_type=types.int64[:])

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    dim_stack[0] = 0
    node_idx = 0
    f_idx = 0

    while True:
        if node_idx == num_nodes:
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

            node_idx -= 1
            if node_idx < 0:
                break
            f_idx = flux_indices[node_idx] + 1
            continue

        if f_idx >= num_fluxes[node_idx]:
            node_idx -= 1
            if node_idx < 0:
                break
            f_idx = flux_indices[node_idx] + 1
            continue

        d2 = dim2_arr[node_idx, f_idx]
        if d2 > order_2x:
            f_idx += 1
            continue

        extra_dim = d2
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
            other = -1
            if v == node_idx and u < node_idx:
                other = u
            elif u == node_idx and v < node_idx:
                other = v
            if other != -1:
                extra_dim += (
                    mixing_dim_2x_numba(
                        flux_arr[node_idx, f_idx],
                        flux_arr[other, flux_indices[other]],
                        w,
                        ri,
                        ranks[other],
                        edge_t[e_idx],
                    )
                    >> half_integer
                )

        acc_dim = dim_stack[node_idx] + extra_dim

        dim_stack[node_idx + 1] = acc_dim
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[node_idx]
        curr_s = depth_series[node_idx + 1]
        curr_s[:] = 0
        p_coeffs = coeff_arr[node_idx, f_idx]
        max_e2 = min(order_2x - d2 + 1, p_coeffs.shape[0])
        has_nz = False

        for e1 in range(series_size):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            for e2 in range(max_e2):
                c2 = p_coeffs[e2]
                if c2 == 0:
                    continue
                e_final = e1 + e2 + extra_dim
                if 0 <= e_final < series_size:
                    curr_s[e_final] += c1 * c2
                    has_nz = True
        if not has_nz:
            f_idx += 1
            continue
        node_idx += 1
        f_idx = 0
    return total_res


@njit(parallel=True)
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

    Returns:
        Dict: Numba typed dictionary mapping packed topological weight keys to
            series coefficient arrays.
    """
    series_size = np.int64(order_2x + offset + 1)

    n0_fluxes = np.int64(num_fluxes[0])
    n1_fluxes = np.int64(num_fluxes[1]) if num_nodes > 1 else np.int64(1)
    total_tasks = n0_fluxes * n1_fluxes

    per_task_results = List()
    for _ in range(total_tasks):
        per_task_results.append(
            Dict.empty(key_type=types.int64, value_type=types.int64[:])
        )

    for task_idx in prange(total_tasks):
        f0_idx = np.int32(task_idx // n1_fluxes)
        f1_idx = np.int32(task_idx % n1_fluxes)

        local_total_res = per_task_results[np.int64(task_idx)]
        depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
        depth_series[0, offset] = 1
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)

        flux_indices[0] = f0_idx
        d2_0 = dim2_arr[0, f0_idx]
        if d2_0 > order_2x:
            continue

        curr_s0 = depth_series[1]
        p0_coeffs = coeff_arr[0, f0_idx]
        max_e0 = min(order_2x - d2_0 + 1, p0_coeffs.shape[0])
        has_nz0 = False
        for e in range(max_e0):
            c = p0_coeffs[e]
            if c != 0:
                e_final = offset + e + d2_0
                if e_final >= 0 and e_final < series_size:
                    curr_s0[e_final] = c
                    has_nz0 = True
        if not has_nz0:
            continue
        dim_stack[1] = d2_0

        if num_nodes > 1:
            flux_indices[1] = f1_idx
            d2_1 = dim2_arr[1, f1_idx]
            if d2_1 > order_2x:
                continue

            extra_dim_1 = d2_1
            r1 = ranks[1]
            for e_idx in range(len(edge_u)):
                u_idx, v_idx, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                if (u_idx == 1 and v_idx == 0) or (v_idx == 1 and u_idx == 0):
                    extra_dim_1 += (
                        mixing_dim_2x_numba(
                            flux_arr[1, f1_idx],
                            flux_arr[0, f0_idx],
                            w,
                            r1,
                            ranks[0],
                            edge_t[e_idx],
                        )
                        >> half_integer
                    )

            if d2_0 + extra_dim_1 > order_2x:
                continue

            curr_s1 = depth_series[2]
            p1_coeffs = coeff_arr[1, f1_idx]
            max_e1 = min(order_2x - d2_1 + 1, p1_coeffs.shape[0])
            has_nz1 = False
            for e1 in range(series_size):
                c1 = curr_s0[e1]
                if c1 == 0:
                    continue
                for e2 in range(max_e1):
                    c2 = p1_coeffs[e2]
                    if c2 == 0:
                        continue
                    e_final = e1 + e2 + extra_dim_1
                    if e_final >= 0 and e_final < series_size:
                        curr_s1[e_final] += c1 * c2
                        has_nz1 = True
            if not has_nz1:
                continue
            dim_stack[2] = d2_0 + extra_dim_1
            start_node = 2
        else:
            start_node = 1

        if start_node < num_nodes:
            node_idx = start_node
            f_idx = 0
            while True:
                if node_idx == num_nodes:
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

                    node_idx -= 1
                    if node_idx < start_node:
                        break
                    f_idx = flux_indices[node_idx] + 1
                    continue
                if f_idx >= num_fluxes[node_idx]:
                    node_idx -= 1
                    if node_idx < start_node:
                        break
                    f_idx = flux_indices[node_idx] + 1
                    continue
                d2 = dim2_arr[node_idx, f_idx]
                if d2 > order_2x:
                    f_idx += 1
                    continue
                extra_dim = d2
                ri = ranks[node_idx]
                for e_idx in range(len(edge_u)):
                    u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                    other = -1
                    if v == node_idx and u < node_idx:
                        other = u
                    elif u == node_idx and v < node_idx:
                        other = v
                    if other != -1:
                        extra_dim += (
                            mixing_dim_2x_numba(
                                flux_arr[node_idx, f_idx],
                                flux_arr[other, flux_indices[other]],
                                w,
                                ri,
                                ranks[other],
                                edge_t[e_idx],
                            )
                            >> half_integer
                        )

                acc_dim = dim_stack[node_idx] + extra_dim
                dim_stack[node_idx + 1] = acc_dim
                flux_indices[node_idx] = f_idx
                prev_s = depth_series[node_idx]
                curr_s = depth_series[node_idx + 1]
                curr_s[:] = 0
                p_coeffs = coeff_arr[node_idx, f_idx]
                max_e2 = min(order_2x - d2 + 1, p_coeffs.shape[0])
                has_nz = False
                for e1 in range(series_size):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    for e2 in range(max_e2):
                        c2 = p_coeffs[e2]
                        if c2 == 0:
                            continue
                        e_final = e1 + e2 + extra_dim
                        if e_final >= 0 and e_final < series_size:
                            curr_s[e_final] += c1 * c2
                            has_nz = True
                if not has_nz:
                    f_idx += 1
                    continue
                node_idx += 1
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

    final_res = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    for task_idx in range(total_tasks):
        local_res = per_task_results[np.int64(task_idx)]
        for w_key, series in local_res.items():
            if w_key not in final_res:
                final_res[w_key] = np.zeros(order_2x + 1, dtype=np.int64)
            final_res[w_key] += series
    return final_res


@njit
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

    Returns:
        Dict: Numba typed dictionary mapping packed topological weight keys to
            2D arrays indexed by `(cut_flux_idx, t_power)`.
    """
    eff_order_2x = order_2x + max_cv_shift
    out_size = np.int64(eff_order_2x + 1)
    series_size = np.int64(eff_order_2x + offset + 1)
    if keep_node_flux == -1:
        keep_node_flux = num_nodes - 1

    kf_size = num_fluxes[keep_node_flux]

    total_res = Dict.empty(key_type=types.int64, value_type=types.int64[:, :])

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    dim_stack[0] = 0
    node_idx = 0
    f_idx = 0

    while True:
        if node_idx == num_nodes:
            has_val = False
            for i in range(out_size):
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
                key_idx = flux_indices[keep_node_flux]
                for i in range(out_size):
                    target[key_idx, i] += depth_series[num_nodes, i + offset]

            node_idx -= 1
            if node_idx < 0:
                break
            f_idx = flux_indices[node_idx] + 1
            continue

        if f_idx >= num_fluxes[node_idx]:
            node_idx -= 1
            if node_idx < 0:
                break
            f_idx = flux_indices[node_idx] + 1
            continue

        d2 = dim2_arr[node_idx, f_idx]
        if d2 > eff_order_2x:
            f_idx += 1
            continue

        extra_dim = d2
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w, e_tt = (
                edge_u[e_idx],
                edge_v[e_idx],
                edge_w[e_idx],
                edge_t[e_idx],
            )
            other = -1
            if v == node_idx and u < node_idx:
                other = u
            elif u == node_idx and v < node_idx:
                other = v
            if other != -1:
                extra_dim += (
                    mixing_dim_2x_numba(
                        flux_arr[node_idx, f_idx],
                        flux_arr[other, flux_indices[other]],
                        w,
                        ri,
                        ranks[other],
                        e_tt,
                    )
                    >> half_integer
                )

        acc_dim = dim_stack[node_idx] + extra_dim

        dim_stack[node_idx + 1] = acc_dim
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[node_idx]
        curr_s = depth_series[node_idx + 1]
        curr_s[:] = 0
        p_coeffs = coeff_arr[node_idx, f_idx]
        max_e2 = min(eff_order_2x - d2 + 1, p_coeffs.shape[0])
        has_nz = False

        for e1 in range(series_size):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            for e2 in range(max_e2):
                c2 = p_coeffs[e2]
                if c2 == 0:
                    continue
                e_final = e1 + e2 + extra_dim
                if 0 <= e_final < series_size:
                    curr_s[e_final] += c1 * c2
                    has_nz = True
        if not has_nz:
            f_idx += 1
            continue
        node_idx += 1
        f_idx = 0
    return total_res


@njit(parallel=True)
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

    Returns:
        Dict: Numba typed dictionary mapping packed topological weight keys to
            2D arrays indexed by `(cut_flux_idx, t_power)`.
    """
    eff_order_2x = order_2x + max_cv_shift
    out_size = np.int64(eff_order_2x + 1)
    series_size = np.int64(eff_order_2x + offset + 1)
    if keep_node_flux == -1:
        keep_node_flux = num_nodes - 1
    kf_size = num_fluxes[keep_node_flux]

    n0_fluxes = np.int64(num_fluxes[0])
    n1_fluxes = np.int64(num_fluxes[1]) if num_nodes > 1 else np.int64(1)
    total_tasks = n0_fluxes * n1_fluxes

    per_task_results = List()
    for _ in range(total_tasks):
        per_task_results.append(
            Dict.empty(key_type=types.int64, value_type=types.int64[:, :])
        )

    for task_idx in prange(total_tasks):
        f0_idx = np.int32(task_idx // n1_fluxes)
        f1_idx = np.int32(task_idx % n1_fluxes)

        local_total_res = per_task_results[np.int64(task_idx)]
        depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
        depth_series[0, offset] = 1
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)

        flux_indices[0] = f0_idx
        d2_0 = dim2_arr[0, f0_idx]
        if d2_0 > eff_order_2x:
            continue

        curr_s0 = depth_series[1]
        p0_coeffs = coeff_arr[0, f0_idx]
        max_e0 = min(eff_order_2x - d2_0 + 1, p0_coeffs.shape[0])
        has_nz0 = False
        for e in range(max_e0):
            c = p0_coeffs[e]
            if c != 0:
                e_final = offset + e + d2_0
                if e_final >= 0 and e_final < series_size:
                    curr_s0[e_final] = c
                    has_nz0 = True
        if not has_nz0:
            continue
        dim_stack[1] = d2_0

        if num_nodes > 1:
            flux_indices[1] = f1_idx
            d2_1 = dim2_arr[1, f1_idx]
            if d2_1 > eff_order_2x:
                continue

            extra_dim_1 = d2_1
            r1 = ranks[1]
            for e_idx in range(len(edge_u)):
                u_idx, v_idx, w, e_tt = (
                    edge_u[e_idx],
                    edge_v[e_idx],
                    edge_w[e_idx],
                    edge_t[e_idx],
                )
                if (u_idx == 1 and v_idx == 0) or (v_idx == 1 and u_idx == 0):
                    extra_dim_1 += (
                        mixing_dim_2x_numba(
                            flux_arr[1, f1_idx],
                            flux_arr[0, f0_idx],
                            w,
                            r1,
                            ranks[0],
                            e_tt,
                        )
                        >> half_integer
                    )

            if d2_0 + extra_dim_1 > eff_order_2x:
                continue

            curr_s1 = depth_series[2]
            p1_coeffs = coeff_arr[1, f1_idx]
            max_e1 = min(eff_order_2x - d2_1 + 1, p1_coeffs.shape[0])
            has_nz1 = False
            for e1 in range(series_size):
                c1 = curr_s0[e1]
                if c1 == 0:
                    continue
                for e2 in range(max_e1):
                    c2 = p1_coeffs[e2]
                    if c2 == 0:
                        continue
                    e_final = e1 + e2 + extra_dim_1
                    if e_final >= 0 and e_final < series_size:
                        curr_s1[e_final] += c1 * c2
                        has_nz1 = True
            if not has_nz1:
                continue
            dim_stack[2] = d2_0 + extra_dim_1
            start_node = 2
        else:
            start_node = 1

        if start_node < num_nodes:
            node_idx = start_node
            f_idx = 0
            while True:
                if node_idx == num_nodes:
                    has_val = False
                    for i in range(out_size):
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
                        key_idx = flux_indices[keep_node_flux]
                        for i in range(out_size):
                            target[key_idx, i] += depth_series[
                                num_nodes, i + offset
                            ]

                    node_idx -= 1
                    if node_idx < start_node:
                        break
                    f_idx = flux_indices[node_idx] + 1
                    continue

                if f_idx >= num_fluxes[node_idx]:
                    node_idx -= 1
                    if node_idx < start_node:
                        break
                    f_idx = flux_indices[node_idx] + 1
                    continue

                d2 = dim2_arr[node_idx, f_idx]
                if d2 > eff_order_2x:
                    f_idx += 1
                    continue
                extra_dim = d2
                ri = ranks[node_idx]
                for e_idx in range(len(edge_u)):
                    u, v, w, e_tt = (
                        edge_u[e_idx],
                        edge_v[e_idx],
                        edge_w[e_idx],
                        edge_t[e_idx],
                    )
                    other = -1
                    if v == node_idx and u < node_idx:
                        other = u
                    elif u == node_idx and v < node_idx:
                        other = v
                    if other != -1:
                        extra_dim += (
                            mixing_dim_2x_numba(
                                flux_arr[node_idx, f_idx],
                                flux_arr[other, flux_indices[other]],
                                w,
                                ri,
                                ranks[other],
                                e_tt,
                            )
                            >> half_integer
                        )

                acc_dim = dim_stack[node_idx] + extra_dim
                dim_stack[node_idx + 1] = acc_dim
                flux_indices[node_idx] = f_idx

                prev_s = depth_series[node_idx]
                curr_s = depth_series[node_idx + 1]
                curr_s[:] = 0
                p_coeffs = coeff_arr[node_idx, f_idx]
                max_e2 = min(eff_order_2x - d2 + 1, p_coeffs.shape[0])
                has_nz = False

                for e1 in range(series_size):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    for e2 in range(max_e2):
                        c2 = p_coeffs[e2]
                        if c2 == 0:
                            continue
                        e_final = e1 + e2 + extra_dim
                        if e_final >= 0 and e_final < series_size:
                            curr_s[e_final] += c1 * c2
                            has_nz = True
                if not has_nz:
                    f_idx += 1
                    continue
                node_idx += 1
                f_idx = 0
        else:
            has_val = False
            for i in range(out_size):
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
                key_idx = flux_indices[keep_node_flux]
                for i in range(out_size):
                    target[key_idx, i] += depth_series[num_nodes, i + offset]

    merged_res = Dict.empty(key_type=types.int64, value_type=types.int64[:, :])
    for task_res in per_task_results:
        for k, v in task_res.items():
            if k not in merged_res:
                merged_res[k] = np.copy(v)
            else:
                target = merged_res[k]
                for i in range(kf_size):
                    for j in range(out_size):
                        target[i, j] += v[i, j]
    return merged_res
