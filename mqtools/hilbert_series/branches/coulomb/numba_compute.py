import numpy as np

# Numba imports
from numba import njit, prange, types
from numba.typed import Dict, List

# We keep the imports for Quiver if needed for type checking or internal logic
try:
    from mqtools.core import QuiverNode
    from mqtools.quiver import Quiver
except ImportError:
    pass


from .utils import *


@njit
def mixing_dim_2x_numba(m_u, m_v, weight, rank_u, rank_v, edge_t):
    pair_sum = 0
    for i in range(rank_u):
        for j in range(rank_v):
            val1 = m_u[i] - m_v[j]
            if edge_t == 0:
                pair_sum += val1 if val1 > 0 else -val1
            else:
                val2 = m_u[i] + m_v[j]
                pair_sum += (val1 if val1 > 0 else -val1) + (
                    val2 if val2 > 0 else -val2
                )
    
    if edge_t == 2:
        for j in range(rank_v):
            val = m_v[j]
            pair_sum += val if val > 0 else -val
    elif edge_t == 3:
        for i in range(rank_u):
            val = m_u[i]
            pair_sum += val if val > 0 else -val
            
    return weight * pair_sum

@njit
def compute_dp_numba_branch(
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
    half_int_flag,
    max_mem_gb,
    bits_arr,
    keep_node_flux=-1,
):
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
            active_masks_bits[i] |= masks[keep_node_flux] << shifts[keep_node_flux]

    # initialize DP states
    states = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    ARR_SIZE = order_2x + offset + 201
    init_series = np.zeros(ARR_SIZE, dtype=np.int64)
    init_series[offset] = 1
    states[0] = init_series

    BYTES_PER_STATE = ARR_SIZE * 8 + 128
    MAX_BYTES = max_mem_gb * 1024 * 1024 * 1024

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
                            >> half_int_flag
                        )

                current_full_key = prev_key | (np.int64(f_idx) << shifts[i])
                new_key = current_full_key & mask_ff

                # Convolution
                if new_key not in new_states:
                    new_states[new_key] = np.zeros(ARR_SIZE, dtype=np.int64)

                target = new_states[new_key]
                p_coeffs = coeff_arr[i, f_idx]

                max_p = p_coeffs.shape[0] - 1


                while max_p >= 0 and p_coeffs[max_p] == 0:


                    max_p -= 1


                


                for e1 in range(ARR_SIZE):


                    c1 = prev_series[e1]


                    if c1 == 0:


                        continue


                


                    e2_min = -e1 - extra_dim


                    if e2_min < 0:


                        e2_min = 0


                


                    e2_max = ARR_SIZE - e1 - extra_dim


                    if e2_max > max_p + 1:


                        e2_max = max_p + 1


                


                    for e2 in range(e2_min, e2_max):


                        c2 = p_coeffs[e2]


                        if c2 == 0:


                            continue


                        e_final = e1 + e2 + extra_dim


                        target[e_final] += c1 * c2
        states = new_states
        if len(states) * BYTES_PER_STATE > MAX_BYTES:
            raise MemoryError("DP states exceeded memory limit")

    num_states = len(states)
    out_keys = np.zeros(num_states, dtype=np.int64)
    out_vals = np.zeros((num_states, ARR_SIZE), dtype=np.int64)

    idx = 0
    if keep_node_flux != -1:
        shift_val = shifts[keep_node_flux]
        mask_val = masks[keep_node_flux]
    else:
        shift_val = shifts[num_nodes - 1]
        mask_val = masks[num_nodes - 1]

    for k, v in states.items():
        out_keys[idx] = (k >> shift_val) & mask_val
        out_vals[idx] = v
        idx += 1

    return out_keys, out_vals

@njit
def compute_dp_numba(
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
    half_int_flag,
    max_mem_gb,
    bits_arr,
):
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
    ARR_SIZE = order_2x + offset + 201
    init_series = np.zeros(ARR_SIZE, dtype=np.int64)
    init_series[offset] = 1
    states[0] = init_series

    BYTES_PER_STATE = ARR_SIZE * 8 + 128
    MAX_BYTES = max_mem_gb * 1024 * 1024 * 1024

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
                            >> half_int_flag
                        )

                current_full_key = prev_key | (np.int64(f_idx) << shifts[i])
                new_key = current_full_key & mask_ff

                # Convolution
                if new_key not in new_states:
                    new_states[new_key] = np.zeros(ARR_SIZE, dtype=np.int64)

                target = new_states[new_key]
                p_coeffs = coeff_arr[i, f_idx]

                max_p = p_coeffs.shape[0] - 1


                while max_p >= 0 and p_coeffs[max_p] == 0:


                    max_p -= 1


                


                for e1 in range(ARR_SIZE):


                    c1 = prev_series[e1]


                    if c1 == 0:


                        continue


                


                    e2_min = -e1 - extra_dim


                    if e2_min < 0:


                        e2_min = 0


                


                    e2_max = ARR_SIZE - e1 - extra_dim


                    if e2_max > max_p + 1:


                        e2_max = max_p + 1


                


                    for e2 in range(e2_min, e2_max):


                        c2 = p_coeffs[e2]


                        if c2 == 0:


                            continue


                        e_final = e1 + e2 + extra_dim


                        target[e_final] += c1 * c2
        states = new_states
        if len(states) * BYTES_PER_STATE > MAX_BYTES:
            raise MemoryError("DP states exceeded memory limit")

    total_res = np.zeros(order_2x + 1, dtype=np.int64)
    for series in states.values():
        for e in range(order_2x + 1):
            if e + offset < ARR_SIZE:
                total_res[e] += series[e + offset]
    return total_res

@njit
def compute_dfs_numba_branch(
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
    half_int_flag,
    keep_node_flux=-1,
):
    SERIES_SIZE = np.int64(order_2x + offset + 1)
    if keep_node_flux == -1:
        keep_node_flux = num_nodes - 1

    kf_size = num_fluxes[keep_node_flux]
    out_keys = np.zeros(kf_size, dtype=np.int64)
    for i in range(kf_size):
        out_keys[i] = i

    out_vals = np.zeros((kf_size, SERIES_SIZE), dtype=np.int64)

    depth_series = np.zeros((num_nodes + 1, SERIES_SIZE), dtype=np.int64)
    depth_series[0, offset] = 1

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    dim_stack[0] = 0
    node_idx = 0
    f_idx = 0

    while True:
        if node_idx == num_nodes:
            key_idx = flux_indices[keep_node_flux]
            for i in range(order_2x + 1):
                out_vals[key_idx, i + offset] += depth_series[num_nodes, i + offset]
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
                    >> half_int_flag
                )

        acc_dim = dim_stack[node_idx] + extra_dim

        dim_stack[node_idx + 1] = acc_dim
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[node_idx]
        curr_s = depth_series[node_idx + 1]
        curr_s[:] = 0
        p_coeffs = coeff_arr[node_idx, f_idx]

        max_p = p_coeffs.shape[0] - 1


        while max_p >= 0 and p_coeffs[max_p] == 0:


            max_p -= 1


        


        for e1 in range(SERIES_SIZE):


            c1 = prev_s[e1]


            if c1 == 0:


                continue


        


            e2_min = -e1 - extra_dim


            if e2_min < 0:


                e2_min = 0


        


            e2_max = SERIES_SIZE - e1 - extra_dim


            if e2_max > max_p + 1:


                e2_max = max_p + 1


        


            for e2 in range(e2_min, e2_max):


                c2 = p_coeffs[e2]


                if c2 == 0:


                    continue


                e_final = e1 + e2 + extra_dim


                curr_s[e_final] += c1 * c2

        node_idx += 1
        f_idx = 0

    return out_keys, out_vals

@njit
def compute_dfs_numba(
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
    half_int_flag,
):
    """Sequential DFS HS."""
    SERIES_SIZE = np.int64(order_2x + offset + 1)
    total_res = np.zeros(order_2x + 1, dtype=np.int64)

    depth_series = np.zeros((num_nodes + 1, SERIES_SIZE), dtype=np.int64)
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
                    >> half_int_flag
                )

        acc_dim = dim_stack[node_idx] + extra_dim

        dim_stack[node_idx + 1] = acc_dim
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[node_idx]
        curr_s = depth_series[node_idx + 1]
        curr_s[:] = 0
        p_coeffs = coeff_arr[node_idx, f_idx]

        max_p = p_coeffs.shape[0] - 1


        while max_p >= 0 and p_coeffs[max_p] == 0:


            max_p -= 1


        


        for e1 in range(SERIES_SIZE):


            c1 = prev_s[e1]


            if c1 == 0:


                continue


        


            e2_min = -e1 - extra_dim


            if e2_min < 0:


                e2_min = 0


        


            e2_max = SERIES_SIZE - e1 - extra_dim


            if e2_max > max_p + 1:


                e2_max = max_p + 1


        


            for e2 in range(e2_min, e2_max):


                c2 = p_coeffs[e2]


                if c2 == 0:


                    continue


                e_final = e1 + e2 + extra_dim


                curr_s[e_final] += c1 * c2

        node_idx += 1
        f_idx = 0
    return total_res

@njit(parallel=True)
def compute_dfs_parallel_numba(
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
    half_int_flag,
):
    """Parallel version of DFS HS."""
    SERIES_SIZE = np.int64(order_2x + offset + 1)

    n0_fluxes = np.int64(num_fluxes[0])
    n1_fluxes = np.int64(num_fluxes[1]) if num_nodes > 1 else np.int64(1)
    total_tasks = n0_fluxes * n1_fluxes

    per_task_res = np.zeros((total_tasks, order_2x + 1), dtype=np.int64)

    for task_idx in prange(total_tasks):
        f0_idx = np.int32(task_idx // n1_fluxes)
        f1_idx = np.int32(task_idx % n1_fluxes)

        branch_res_buffer = np.zeros(order_2x + 1, dtype=np.int64)
        depth_series = np.zeros((num_nodes + 1, SERIES_SIZE), dtype=np.int64)
        depth_series[0, offset] = 1
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)

        flux_indices[0] = f0_idx
        d2_0 = dim2_arr[0, f0_idx]
        if d2_0 > order_2x:
            continue

        curr_s0 = depth_series[1]
        p0_coeffs = coeff_arr[0, f0_idx]
        max_p = p0_coeffs.shape[0] - 1

        while max_p >= 0 and p0_coeffs[max_p] == 0:

            max_p -= 1

        for e in range(max_p + 1):

            c = p0_coeffs[e]

            if c != 0:

                e_final = offset + e + d2_0

                if e_final >= 0 and e_final < SERIES_SIZE:

                    curr_s0[e_final] = c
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
                        >> half_int_flag
                    )

            if d2_0 + extra_dim_1 > order_2x:
                continue

            curr_s1 = depth_series[2]
            p1_coeffs = coeff_arr[1, f1_idx]
            max_p = p1_coeffs.shape[0] - 1

            while max_p >= 0 and p1_coeffs[max_p] == 0:

                max_p -= 1

            

            for e1 in range(SERIES_SIZE):

                c1 = curr_s0[e1]

                if c1 == 0:

                    continue

            

                e2_min = -e1 - extra_dim_1

                if e2_min < 0:

                    e2_min = 0

            

                e2_max = SERIES_SIZE - e1 - extra_dim_1

                if e2_max > max_p + 1:

                    e2_max = max_p + 1

            

                for e2 in range(e2_min, e2_max):

                    c2 = p1_coeffs[e2]

                    if c2 == 0:

                        continue

                    e_final = e1 + e2 + extra_dim_1

                    curr_s1[e_final] += c1 * c2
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
                        branch_res_buffer[i] += depth_series[num_nodes, i + offset]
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
                            >> half_int_flag
                        )

                acc_dim = dim_stack[node_idx] + extra_dim
                dim_stack[node_idx + 1] = acc_dim

                flux_indices[node_idx] = f_idx
                prev_s = depth_series[node_idx]
                curr_s = depth_series[node_idx + 1]
                curr_s[:] = 0
                p_coeffs = coeff_arr[node_idx, f_idx]
                max_p = p_coeffs.shape[0] - 1

                while max_p >= 0 and p_coeffs[max_p] == 0:

                    max_p -= 1

                

                for e1 in range(SERIES_SIZE):

                    c1 = prev_s[e1]

                    if c1 == 0:

                        continue

                

                    e2_min = -e1 - extra_dim

                    if e2_min < 0:

                        e2_min = 0

                

                    e2_max = SERIES_SIZE - e1 - extra_dim

                    if e2_max > max_p + 1:

                        e2_max = max_p + 1

                

                    for e2 in range(e2_min, e2_max):

                        c2 = p_coeffs[e2]

                        if c2 == 0:

                            continue

                        e_final = e1 + e2 + extra_dim

                        curr_s[e_final] += c1 * c2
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
    half_int_flag,
):
    """Refined DFS HS returning a dict of packed_weight -> series."""
    SERIES_SIZE = np.int64(order_2x + offset + 1)
    total_res = Dict.empty(key_type=types.int64, value_type=types.int64[:])

    depth_series = np.zeros((num_nodes + 1, SERIES_SIZE), dtype=np.int64)
    depth_series[0, offset] = 1

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    dim_stack[0] = 0
    node_idx = 0
    f_idx = 0

    while True:
        if node_idx == num_nodes:
            packed_w = np.int64(0)
            for i in range(num_nodes):
                m_vec = flux_arr[i, flux_indices[i]]
                net_flux = 0
                for r_idx in range(ranks[i]):
                    net_flux += m_vec[r_idx]
                packed_w |= np.int64(net_flux + weight_offsets[i]) << weight_shifts[i]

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
                    >> half_int_flag
                )

        acc_dim = dim_stack[node_idx] + extra_dim

        dim_stack[node_idx + 1] = acc_dim
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[node_idx]
        curr_s = depth_series[node_idx + 1]
        curr_s[:] = 0
        p_coeffs = coeff_arr[node_idx, f_idx]

        max_p = p_coeffs.shape[0] - 1


        while max_p >= 0 and p_coeffs[max_p] == 0:


            max_p -= 1


        


        for e1 in range(SERIES_SIZE):


            c1 = prev_s[e1]


            if c1 == 0:


                continue


        


            e2_min = -e1 - extra_dim


            if e2_min < 0:


                e2_min = 0


        


            e2_max = SERIES_SIZE - e1 - extra_dim


            if e2_max > max_p + 1:


                e2_max = max_p + 1


        


            for e2 in range(e2_min, e2_max):


                c2 = p_coeffs[e2]


                if c2 == 0:


                    continue


                e_final = e1 + e2 + extra_dim


                curr_s[e_final] += c1 * c2
        node_idx += 1
        f_idx = 0
    return total_res

@njit(parallel=True)
def compute_dfs_parallel_refined_numba(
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
    half_int_flag,
):
    """Parallel refined DFS HS."""
    SERIES_SIZE = np.int64(order_2x + offset + 1)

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
        depth_series = np.zeros((num_nodes + 1, SERIES_SIZE), dtype=np.int64)
        depth_series[0, offset] = 1
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)

        flux_indices[0] = f0_idx
        d2_0 = dim2_arr[0, f0_idx]
        if d2_0 > order_2x:
            continue

        curr_s0 = depth_series[1]
        p0_coeffs = coeff_arr[0, f0_idx]
        max_p = p0_coeffs.shape[0] - 1

        while max_p >= 0 and p0_coeffs[max_p] == 0:

            max_p -= 1

        for e in range(max_p + 1):

            c = p0_coeffs[e]

            if c != 0:

                e_final = offset + e + d2_0

                if e_final >= 0 and e_final < SERIES_SIZE:

                    curr_s0[e_final] = c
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
                        >> half_int_flag
                    )

            if d2_0 + extra_dim_1 > order_2x:
                continue

            curr_s1 = depth_series[2]
            p1_coeffs = coeff_arr[1, f1_idx]
            max_p = p1_coeffs.shape[0] - 1

            while max_p >= 0 and p1_coeffs[max_p] == 0:

                max_p -= 1

            

            for e1 in range(SERIES_SIZE):

                c1 = curr_s0[e1]

                if c1 == 0:

                    continue

            

                e2_min = -e1 - extra_dim_1

                if e2_min < 0:

                    e2_min = 0

            

                e2_max = SERIES_SIZE - e1 - extra_dim_1

                if e2_max > max_p + 1:

                    e2_max = max_p + 1

            

                for e2 in range(e2_min, e2_max):

                    c2 = p1_coeffs[e2]

                    if c2 == 0:

                        continue

                    e_final = e1 + e2 + extra_dim_1

                    curr_s1[e_final] += c1 * c2
            dim_stack[2] = d2_0 + extra_dim_1
            start_node = 2
        else:
            start_node = 1

        if start_node < num_nodes:
            node_idx = start_node
            f_idx = 0
            while True:
                if node_idx == num_nodes:
                    packed_w = np.int64(0)
                    for i in range(num_nodes):
                        m_vec = flux_arr[i, flux_indices[i]]
                        net_flux = 0
                        for r_idx in range(ranks[i]):
                            net_flux += m_vec[r_idx]
                        packed_w |= (
                            np.int64(net_flux + weight_offsets[i]) << weight_shifts[i]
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
                            >> half_int_flag
                        )

                acc_dim = dim_stack[node_idx] + extra_dim
                dim_stack[node_idx + 1] = acc_dim
                flux_indices[node_idx] = f_idx
                prev_s = depth_series[node_idx]
                curr_s = depth_series[node_idx + 1]
                curr_s[:] = 0
                p_coeffs = coeff_arr[node_idx, f_idx]
                max_p = p_coeffs.shape[0] - 1

                while max_p >= 0 and p_coeffs[max_p] == 0:

                    max_p -= 1

                

                for e1 in range(SERIES_SIZE):

                    c1 = prev_s[e1]

                    if c1 == 0:

                        continue

                

                    e2_min = -e1 - extra_dim

                    if e2_min < 0:

                        e2_min = 0

                

                    e2_max = SERIES_SIZE - e1 - extra_dim

                    if e2_max > max_p + 1:

                        e2_max = max_p + 1

                

                    for e2 in range(e2_min, e2_max):

                        c2 = p_coeffs[e2]

                        if c2 == 0:

                            continue

                        e_final = e1 + e2 + extra_dim

                        curr_s[e_final] += c1 * c2
                node_idx += 1
                f_idx = 0
        else:
            packed_w = np.int64(0)
            for i in range(num_nodes):
                m_vec = flux_arr[i, flux_indices[i]]
                net_flux = 0
                for r_idx in range(ranks[i]):
                    net_flux += m_vec[r_idx]
                packed_w |= np.int64(net_flux + weight_offsets[i]) << weight_shifts[i]
            if packed_w not in local_total_res:
                local_total_res[packed_w] = np.zeros(order_2x + 1, dtype=np.int64)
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
    half_int_flag,
    keep_node_flux=-1,
):
    SERIES_SIZE = np.int64(order_2x + offset + 1)
    if keep_node_flux == -1:
        keep_node_flux = num_nodes - 1

    kf_size = num_fluxes[keep_node_flux]

    total_res = Dict.empty(key_type=types.int64, value_type=types.int64[:, :])

    depth_series = np.zeros((num_nodes + 1, SERIES_SIZE), dtype=np.int64)
    depth_series[0, offset] = 1

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
    dim_stack[0] = 0
    node_idx = 0
    f_idx = 0

    while True:
        if node_idx == num_nodes:
            packed_w = np.int64(0)
            for i in range(num_nodes):
                m_vec = flux_arr[i, flux_indices[i]]
                net_flux = 0
                for r_idx in range(ranks[i]):
                    net_flux += m_vec[r_idx]
                packed_w |= np.int64(net_flux + weight_offsets[i]) << weight_shifts[i]

            if packed_w not in total_res:
                total_res[packed_w] = np.zeros((kf_size, order_2x + 1), dtype=np.int64)

            target = total_res[packed_w]
            key_idx = flux_indices[keep_node_flux]
            for i in range(order_2x + 1):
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

        extra_dim = d2
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w, e_tt = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx], edge_t[e_idx]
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
                    >> half_int_flag
                )

        acc_dim = dim_stack[node_idx] + extra_dim

        dim_stack[node_idx + 1] = acc_dim
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[node_idx]
        curr_s = depth_series[node_idx + 1]
        curr_s[:] = 0
        p_coeffs = coeff_arr[node_idx, f_idx]

        max_p = p_coeffs.shape[0] - 1


        while max_p >= 0 and p_coeffs[max_p] == 0:


            max_p -= 1


        


        for e1 in range(SERIES_SIZE):


            c1 = prev_s[e1]


            if c1 == 0:


                continue


        


            e2_min = -e1 - extra_dim


            if e2_min < 0:


                e2_min = 0


        


            e2_max = SERIES_SIZE - e1 - extra_dim


            if e2_max > max_p + 1:


                e2_max = max_p + 1


        


            for e2 in range(e2_min, e2_max):


                c2 = p_coeffs[e2]


                if c2 == 0:


                    continue


                e_final = e1 + e2 + extra_dim


                curr_s[e_final] += c1 * c2
        node_idx += 1
        f_idx = 0
    return total_res

@njit(parallel=True)
def compute_dfs_parallel_refined_numba_branch(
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
    half_int_flag,
    keep_node_flux=-1,
):
    SERIES_SIZE = np.int64(order_2x + offset + 1)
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
        depth_series = np.zeros((num_nodes + 1, SERIES_SIZE), dtype=np.int64)
        depth_series[0, offset] = 1
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)

        flux_indices[0] = f0_idx
        d2_0 = dim2_arr[0, f0_idx]
        if d2_0 > order_2x:
            continue

        curr_s0 = depth_series[1]
        p0_coeffs = coeff_arr[0, f0_idx]
        max_p = p0_coeffs.shape[0] - 1

        while max_p >= 0 and p0_coeffs[max_p] == 0:

            max_p -= 1

        for e in range(max_p + 1):

            c = p0_coeffs[e]

            if c != 0:

                e_final = offset + e + d2_0

                if e_final >= 0 and e_final < SERIES_SIZE:

                    curr_s0[e_final] = c
        dim_stack[1] = d2_0

        if num_nodes > 1:
            flux_indices[1] = f1_idx
            d2_1 = dim2_arr[1, f1_idx]
            if d2_1 > order_2x:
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
                        >> half_int_flag
                    )

            if d2_0 + extra_dim_1 > order_2x:
                continue

            curr_s1 = depth_series[2]
            p1_coeffs = coeff_arr[1, f1_idx]
            max_p = p1_coeffs.shape[0] - 1

            while max_p >= 0 and p1_coeffs[max_p] == 0:

                max_p -= 1

            

            for e1 in range(SERIES_SIZE):

                c1 = curr_s0[e1]

                if c1 == 0:

                    continue

            

                e2_min = -e1 - extra_dim_1

                if e2_min < 0:

                    e2_min = 0

            

                e2_max = SERIES_SIZE - e1 - extra_dim_1

                if e2_max > max_p + 1:

                    e2_max = max_p + 1

            

                for e2 in range(e2_min, e2_max):

                    c2 = p1_coeffs[e2]

                    if c2 == 0:

                        continue

                    e_final = e1 + e2 + extra_dim_1

                    curr_s1[e_final] += c1 * c2
            dim_stack[2] = d2_0 + extra_dim_1
            start_node = 2
        else:
            start_node = 1

        if start_node < num_nodes:
            node_idx = start_node
            f_idx = 0
            while True:
                if node_idx == num_nodes:
                    packed_w = np.int64(0)
                    for i in range(num_nodes):
                        m_vec = flux_arr[i, flux_indices[i]]
                        net_flux = 0
                        for r_idx in range(ranks[i]):
                            net_flux += m_vec[r_idx]
                        packed_w |= (
                            np.int64(net_flux + weight_offsets[i]) << weight_shifts[i]
                        )

                    if packed_w not in local_total_res:
                        local_total_res[packed_w] = np.zeros(
                            (kf_size, order_2x + 1), dtype=np.int64
                        )
                    target = local_total_res[packed_w]
                    key_idx = flux_indices[keep_node_flux]
                    for i in range(order_2x + 1):
                        target[key_idx, i] += depth_series[num_nodes, i + offset]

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
                            >> half_int_flag
                        )

                acc_dim = dim_stack[node_idx] + extra_dim
                dim_stack[node_idx + 1] = acc_dim
                flux_indices[node_idx] = f_idx

                prev_s = depth_series[node_idx]
                curr_s = depth_series[node_idx + 1]
                curr_s[:] = 0
                p_coeffs = coeff_arr[node_idx, f_idx]

                max_p = p_coeffs.shape[0] - 1


                while max_p >= 0 and p_coeffs[max_p] == 0:


                    max_p -= 1


                


                for e1 in range(SERIES_SIZE):


                    c1 = prev_s[e1]


                    if c1 == 0:


                        continue


                


                    e2_min = -e1 - extra_dim


                    if e2_min < 0:


                        e2_min = 0


                


                    e2_max = SERIES_SIZE - e1 - extra_dim


                    if e2_max > max_p + 1:


                        e2_max = max_p + 1


                


                    for e2 in range(e2_min, e2_max):


                        c2 = p_coeffs[e2]


                        if c2 == 0:


                            continue


                        e_final = e1 + e2 + extra_dim


                        curr_s[e_final] += c1 * c2
                node_idx += 1
                f_idx = 0

    merged_res = Dict.empty(key_type=types.int64, value_type=types.int64[:, :])
    for task_res in per_task_results:
        for k, v in task_res.items():
            if k not in merged_res:
                merged_res[k] = np.copy(v)
            else:
                target = merged_res[k]
                for i in range(kf_size):
                    for j in range(order_2x + 1):
                        target[i, j] += v[i, j]
    return merged_res

