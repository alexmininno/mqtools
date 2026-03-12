import sys, os, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from collections import defaultdict
import itertools
import numpy as np

# Numba imports
import numba
from numba import njit, types, prange
from numba.typed import Dict, List
import networkx as nx

from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb import (
    local_monopole_dim_2x, prefactor_series_2x
)

@njit
def mixing_dim_2x_numba(m_u, m_v, weight, rank_u, rank_v):
    pair_sum = 0
    for i in range(rank_u):
        for j in range(rank_v):
            val = m_u[i] - m_v[j]
            pair_sum += val if val > 0 else -val
    return weight * pair_sum

@njit
def compute_dp_numba(num_nodes, order_2x, ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr, edge_u, edge_v, edge_w, offset, max_mem_gb, bits_arr):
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
                mask |= (masks[j] << shifts[j])
        active_masks_bits[i] = mask

    # initialize DP states
    states = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    ARR_SIZE = order_2x + offset + 1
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
                if d2 > order_2x: continue
                
                extra_dim = d2
                for e_idx in range(len(edge_u)):
                    u = edge_u[e_idx]
                    v = edge_v[e_idx]
                    w = edge_w[e_idx]
                    prev_node = -1
                    if v == i and u < i: prev_node = u
                    elif u == i and v < i: prev_node = v
                    if prev_node != -1:
                        prev_f_idx = np.int32((prev_key >> shifts[prev_node]) & masks[prev_node])
                        extra_dim += mixing_dim_2x_numba(flux_arr[i, f_idx], flux_arr[prev_node, prev_f_idx], w, rank_i, ranks[prev_node])
                
                current_full_key = prev_key | (np.int64(f_idx) << shifts[i])
                new_key = current_full_key & mask_ff
                
                # Convolution
                if new_key not in new_states:
                    new_states[new_key] = np.zeros(ARR_SIZE, dtype=np.int64)
                
                target = new_states[new_key]
                p_coeffs = coeff_arr[i, f_idx]
                
                for e1 in range(ARR_SIZE):
                    c1 = prev_series[e1]
                    if c1 == 0: continue
                    for e2 in range(order_2x + 1):
                        c2 = p_coeffs[e2]
                        if c2 == 0: continue
                        e_final = e1 + e2 + extra_dim
                        if 0 <= e_final < ARR_SIZE:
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
def compute_dfs_numba(num_nodes, order_2x, ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr, edge_u, edge_v, edge_w, offset):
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
            if node_idx < 0: break
            f_idx = flux_indices[node_idx] + 1
            continue
            
        if f_idx >= num_fluxes[node_idx]:
            node_idx -= 1
            if node_idx < 0: break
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
            if v == node_idx and u < node_idx: other = u
            elif u == node_idx and v < node_idx: other = v
            if other != -1:
                extra_dim += mixing_dim_2x_numba(flux_arr[node_idx, f_idx], flux_arr[other, flux_indices[other]], w, ri, ranks[other])
        
        acc_dim = dim_stack[node_idx] + extra_dim
        if acc_dim > order_2x:
            f_idx += 1
            continue
        
        dim_stack[node_idx + 1] = acc_dim
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[node_idx]
        curr_s = depth_series[node_idx + 1]
        curr_s[:] = 0 
        p_coeffs = coeff_arr[node_idx, f_idx]
        
        for e1 in range(SERIES_SIZE):
            c1 = prev_s[e1]
            if c1 == 0: continue
            for e2 in range(order_2x + 1):
                c2 = p_coeffs[e2]
                if c2 == 0: continue
                e_final = e1 + e2 + extra_dim
                if 0 <= e_final < SERIES_SIZE:
                    curr_s[e_final] += c1 * c2
        
        node_idx += 1
        f_idx = 0
    return total_res

@njit(parallel=True)
def compute_dfs_parallel_numba(num_nodes, order_2x, ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr, edge_u, edge_v, edge_w, offset):
    """
    Parallel version of DFS HS using a race-free per-task result buffer.
    Ensures mathematical correctness and high core utilization on Mac.
    """
    SERIES_SIZE = np.int64(order_2x + offset + 1)
    
    n0_fluxes = np.int64(num_fluxes[0])
    n1_fluxes = np.int64(num_fluxes[1]) if num_nodes > 1 else np.int64(1)
    total_tasks = n0_fluxes * n1_fluxes
    
    # Pre-allocate buffer for per-task results to avoid race conditions
    per_task_res = np.zeros((total_tasks, order_2x + 1), dtype=np.int64)
    
    for task_idx in prange(total_tasks):
        f0_idx = np.int32(task_idx // n1_fluxes)
        f1_idx = np.int32(task_idx % n1_fluxes)
        
        # Local state for this thread branch
        branch_res_buffer = np.zeros(order_2x + 1, dtype=np.int64)
        depth_series = np.zeros((num_nodes + 1, SERIES_SIZE), dtype=np.int64)
        depth_series[0, offset] = 1 # Root Identity
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        
        # --- Node 0 ---
        flux_indices[0] = f0_idx
        d2_0 = dim2_arr[0, f0_idx]
        if d2_0 > order_2x: continue
        
        curr_s0 = depth_series[1]
        p0_coeffs = coeff_arr[0, f0_idx]
        for e in range(SERIES_SIZE):
            c = p0_coeffs[e]
            if c != 0:
                e_final = offset + e + d2_0
                if e_final >= 0 and e_final < SERIES_SIZE:
                    curr_s0[e_final] = c
        dim_stack[1] = d2_0
                
        # --- Node 1 ---
        if num_nodes > 1:
            flux_indices[1] = f1_idx
            d2_1 = dim2_arr[1, f1_idx]
            if d2_1 > order_2x: continue
            
            extra_dim_1 = d2_1
            r1 = ranks[1]
            for e_idx in range(len(edge_u)):
                u_idx, v_idx, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                if (u_idx == 1 and v_idx == 0) or (v_idx == 1 and u_idx == 0):
                    extra_dim_1 += mixing_dim_2x_numba(flux_arr[1, f1_idx], flux_arr[0, f0_idx], w, r1, ranks[0])
            
            if d2_0 + extra_dim_1 > order_2x: continue
            
            curr_s1 = depth_series[2]
            p1_coeffs = coeff_arr[1, f1_idx]
            for e1 in range(SERIES_SIZE):
                c1 = curr_s0[e1]
                if c1 == 0: continue
                
                for e2 in range(order_2x + 1):
                    c2 = p1_coeffs[e2]
                    if c2 == 0: continue
                    e_final = e1 + e2 + extra_dim_1
                    if e_final >= 0 and e_final < SERIES_SIZE:
                        curr_s1[e_final] += c1 * c2
            dim_stack[2] = d2_0 + extra_dim_1
                        
            start_node = 2
        else:
            start_node = 1
            
        # --- DFS for remaining nodes ---
        if start_node < num_nodes:
            node_idx = start_node
            f_idx = 0
            while True:
                if node_idx == num_nodes:
                    for i in range(order_2x + 1):
                        branch_res_buffer[i] += depth_series[num_nodes, i + offset]
                    node_idx -= 1
                    if node_idx < start_node: break
                    f_idx = flux_indices[node_idx] + 1
                    continue
                if f_idx >= num_fluxes[node_idx]:
                    node_idx -= 1
                    if node_idx < start_node: break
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
                    if v == node_idx and u < node_idx: other = u
                    elif u == node_idx and v < node_idx: other = v
                    if other != -1:
                        extra_dim += mixing_dim_2x_numba(flux_arr[node_idx, f_idx], flux_arr[other, flux_indices[other]], w, ri, ranks[other])
                
                acc_dim = dim_stack[node_idx] + extra_dim
                if acc_dim > order_2x:
                    f_idx += 1
                    continue
                dim_stack[node_idx + 1] = acc_dim
                
                flux_indices[node_idx] = f_idx
                prev_s = depth_series[node_idx]
                curr_s = depth_series[node_idx + 1]
                curr_s[:] = 0
                p_coeffs = coeff_arr[node_idx, f_idx]
                for e1 in range(SERIES_SIZE):
                    c1 = prev_s[e1]
                    if c1 == 0: continue
                    for e2 in range(order_2x + 1):
                        c2 = p_coeffs[e2]
                        if c2 == 0: continue
                        e_final = e1 + e2 + extra_dim
                        if e_final >= 0 and e_final < SERIES_SIZE:
                            curr_s[e_final] += c1 * c2
                node_idx += 1
                f_idx = 0
        else:
            for i in range(order_2x + 1):
                branch_res_buffer[i] += depth_series[num_nodes, i + offset]
                
        # Write local result to task buffer
        per_task_res[task_idx] = branch_res_buffer
        
    # Sum all tasks (serial reduction, very fast)
    total_res_all = np.zeros(order_2x + 1, dtype=np.int64)
    for t in range(total_tasks):
        total_res_all += per_task_res[t]
        
    return total_res_all

@njit
def compute_dfs_refined_numba(num_nodes, order_2x, ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr, edge_u, edge_v, edge_w, offset, weight_shifts, weight_offsets):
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
            # Calculate packed weight
            packed_w = np.int64(0)
            for i in range(num_nodes):
                m_vec = flux_arr[i, flux_indices[i]]
                net_flux = 0
                for r_idx in range(ranks[i]):
                    net_flux += m_vec[r_idx]
                packed_w |= (np.int64(net_flux + weight_offsets[i]) << weight_shifts[i])
            
            if packed_w not in total_res:
                total_res[packed_w] = np.zeros(order_2x + 1, dtype=np.int64)
            
            target = total_res[packed_w]
            for i in range(order_2x + 1):
                target[i] += depth_series[num_nodes, i + offset]
            
            node_idx -= 1
            if node_idx < 0: break
            f_idx = flux_indices[node_idx] + 1
            continue
            
        if f_idx >= num_fluxes[node_idx]:
            node_idx -= 1
            if node_idx < 0: break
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
            if v == node_idx and u < node_idx: other = u
            elif u == node_idx and v < node_idx: other = v
            if other != -1:
                extra_dim += mixing_dim_2x_numba(flux_arr[node_idx, f_idx], flux_arr[other, flux_indices[other]], w, ri, ranks[other])
        
        acc_dim = dim_stack[node_idx] + extra_dim
        if acc_dim > order_2x:
            f_idx += 1
            continue
        
        dim_stack[node_idx + 1] = acc_dim
        flux_indices[node_idx] = f_idx
        prev_s = depth_series[node_idx]
        curr_s = depth_series[node_idx + 1]
        curr_s[:] = 0 
        p_coeffs = coeff_arr[node_idx, f_idx]
        
        for e1 in range(SERIES_SIZE):
            c1 = prev_s[e1]
            if c1 == 0: continue
            for e2 in range(order_2x + 1):
                c2 = p_coeffs[e2]
                if c2 == 0: continue
                e_final = e1 + e2 + extra_dim
                if 0 <= e_final < SERIES_SIZE:
                    curr_s[e_final] += c1 * c2
        
        node_idx += 1
        f_idx = 0
    return total_res

@njit(parallel=True)
def compute_dfs_parallel_refined_numba(num_nodes, order_2x, ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr, edge_u, edge_v, edge_w, offset, weight_shifts, weight_offsets):
    """Parallel refined DFS HS."""
    SERIES_SIZE = np.int64(order_2x + offset + 1)
    
    n0_fluxes = np.int64(num_fluxes[0])
    n1_fluxes = np.int64(num_fluxes[1]) if num_nodes > 1 else np.int64(1)
    total_tasks = n0_fluxes * n1_fluxes
    
    # We use a list of dicts for parallel accumulation
    per_task_results = List()
    for _ in range(total_tasks):
        per_task_results.append(Dict.empty(key_type=types.int64, value_type=types.int64[:]))
    
    for task_idx in prange(total_tasks):
        f0_idx = np.int32(task_idx // n1_fluxes)
        f1_idx = np.int32(task_idx % n1_fluxes)
        
        local_total_res = per_task_results[task_idx]
        depth_series = np.zeros((num_nodes + 1, SERIES_SIZE), dtype=np.int64)
        depth_series[0, offset] = 1
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        
        # --- Node 0 ---
        flux_indices[0] = f0_idx
        d2_0 = dim2_arr[0, f0_idx]
        if d2_0 > order_2x: continue
        
        curr_s0 = depth_series[1]
        p0_coeffs = coeff_arr[0, f0_idx]
        for e in range(SERIES_SIZE):
            c = p0_coeffs[e]
            if c != 0:
                e_final = offset + e + d2_0
                if e_final >= 0 and e_final < SERIES_SIZE:
                    curr_s0[e_final] = c
        dim_stack[1] = d2_0
                
        # --- Node 1 ---
        if num_nodes > 1:
            flux_indices[1] = f1_idx
            d2_1 = dim2_arr[1, f1_idx]
            if d2_1 > order_2x: continue
            
            extra_dim_1 = d2_1
            r1 = ranks[1]
            for e_idx in range(len(edge_u)):
                u_idx, v_idx, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                if (u_idx == 1 and v_idx == 0) or (v_idx == 1 and u_idx == 0):
                    extra_dim_1 += mixing_dim_2x_numba(flux_arr[1, f1_idx], flux_arr[0, f0_idx], w, r1, ranks[0])
            
            if d2_0 + extra_dim_1 > order_2x: continue
            
            curr_s1 = depth_series[2]
            p1_coeffs = coeff_arr[1, f1_idx]
            for e1 in range(SERIES_SIZE):
                c1 = curr_s0[e1]
                if c1 == 0: continue
                for e2 in range(order_2x + 1):
                    c2 = p1_coeffs[e2]
                    if c2 == 0: continue
                    e_final = e1 + e2 + extra_dim_1
                    if e_final >= 0 and e_final < SERIES_SIZE:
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
                        for r_idx in range(ranks[i]): net_flux += m_vec[r_idx]
                        packed_w |= (np.int64(net_flux + weight_offsets[i]) << weight_shifts[i])
                    
                    if packed_w not in local_total_res:
                        local_total_res[packed_w] = np.zeros(order_2x + 1, dtype=np.int64)
                    target = local_total_res[packed_w]
                    for i in range(order_2x + 1):
                        target[i] += depth_series[num_nodes, i + offset]
                    
                    node_idx -= 1
                    if node_idx < start_node: break
                    f_idx = flux_indices[node_idx] + 1
                    continue
                if f_idx >= num_fluxes[node_idx]:
                    node_idx -= 1
                    if node_idx < start_node: break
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
                    if v == node_idx and u < node_idx: other = u
                    elif u == node_idx and v < node_idx: other = v
                    if other != -1:
                        extra_dim += mixing_dim_2x_numba(flux_arr[node_idx, f_idx], flux_arr[other, flux_indices[other]], w, ri, ranks[other])
                
                acc_dim = dim_stack[node_idx] + extra_dim
                if acc_dim > order_2x:
                    f_idx += 1
                    continue
                dim_stack[node_idx + 1] = acc_dim
                flux_indices[node_idx] = f_idx
                prev_s = depth_series[node_idx]
                curr_s = depth_series[node_idx + 1]
                curr_s[:] = 0
                p_coeffs = coeff_arr[node_idx, f_idx]
                for e1 in range(SERIES_SIZE):
                    c1 = prev_s[e1]
                    if c1 == 0: continue
                    for e2 in range(order_2x + 1):
                        c2 = p_coeffs[e2]
                        if c2 == 0: continue
                        e_final = e1 + e2 + extra_dim
                        if e_final >= 0 and e_final < SERIES_SIZE:
                            curr_s[e_final] += c1 * c2
                node_idx += 1
                f_idx = 0
        else:
            packed_w = np.int64(0)
            for i in range(num_nodes):
                m_vec = flux_arr[i, flux_indices[i]]
                net_flux = 0
                for r_idx in range(ranks[i]): net_flux += m_vec[r_idx]
                packed_w |= (np.int64(net_flux + weight_offsets[i]) << weight_shifts[i])
            if packed_w not in local_total_res:
                local_total_res[packed_w] = np.zeros(order_2x + 1, dtype=np.int64)
            target = local_total_res[packed_w]
            for i in range(order_2x + 1):
                target[i] += depth_series[num_nodes, i + offset]
                
    # Merge results
    final_res = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    for task_idx in range(total_tasks):
        local_res = per_task_results[task_idx]
        for w_key, series in local_res.items():
            if w_key not in final_res:
                final_res[w_key] = np.zeros(order_2x + 1, dtype=np.int64)
            final_res[w_key] += series
            
    return final_res

@njit(parallel=True)
def compute_dfs_parallel_numba(num_nodes, order_2x, ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr, edge_u, edge_v, edge_w, offset):
    """
    Parallel version of DFS HS using a race-free per-task result buffer.
    Ensures mathematical correctness and high core utilization on Mac.
    """
    SERIES_SIZE = np.int64(order_2x + offset + 1)
    
    n0_fluxes = np.int64(num_fluxes[0])
    n1_fluxes = np.int64(num_fluxes[1]) if num_nodes > 1 else np.int64(1)
    total_tasks = n0_fluxes * n1_fluxes
    
    # Pre-allocate buffer for per-task results to avoid race conditions
    per_task_res = np.zeros((total_tasks, order_2x + 1), dtype=np.int64)
    
    for task_idx in prange(total_tasks):
        f0_idx = np.int32(task_idx // n1_fluxes)
        f1_idx = np.int32(task_idx % n1_fluxes)
        
        # Local state for this thread branch
        branch_res_buffer = np.zeros(order_2x + 1, dtype=np.int64)
        depth_series = np.zeros((num_nodes + 1, SERIES_SIZE), dtype=np.int64)
        depth_series[0, offset] = 1 # Root Identity
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int32)
        
        # --- Node 0 ---
        flux_indices[0] = f0_idx
        d2_0 = dim2_arr[0, f0_idx]
        if d2_0 > order_2x: continue
        
        curr_s0 = depth_series[1]
        p0_coeffs = coeff_arr[0, f0_idx]
        for e in range(SERIES_SIZE):
            c = p0_coeffs[e]
            if c != 0:
                e_final = offset + e + d2_0
                if e_final >= 0 and e_final < SERIES_SIZE:
                    curr_s0[e_final] = c
        dim_stack[1] = d2_0
                
        # --- Node 1 ---
        if num_nodes > 1:
            flux_indices[1] = f1_idx
            d2_1 = dim2_arr[1, f1_idx]
            if d2_1 > order_2x: continue
            
            extra_dim_1 = d2_1
            r1 = ranks[1]
            for e_idx in range(len(edge_u)):
                u_idx, v_idx, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                if (u_idx == 1 and v_idx == 0) or (v_idx == 1 and u_idx == 0):
                    extra_dim_1 += mixing_dim_2x_numba(flux_arr[1, f1_idx], flux_arr[0, f0_idx], w, r1, ranks[0])
            
            if d2_0 + extra_dim_1 > order_2x: continue
            
            curr_s1 = depth_series[2]
            p1_coeffs = coeff_arr[1, f1_idx]
            for e1 in range(SERIES_SIZE):
                c1 = curr_s0[e1]
                if c1 == 0: continue
                
                for e2 in range(order_2x + 1):
                    c2 = p1_coeffs[e2]
                    if c2 == 0: continue
                    e_final = e1 + e2 + extra_dim_1
                    if e_final >= 0 and e_final < SERIES_SIZE:
                        curr_s1[e_final] += c1 * c2
            dim_stack[2] = d2_0 + extra_dim_1
                        
            start_node = 2
        else:
            start_node = 1
            
        # --- DFS for remaining nodes ---
        if start_node < num_nodes:
            node_idx = start_node
            f_idx = 0
            while True:
                if node_idx == num_nodes:
                    for i in range(order_2x + 1):
                        branch_res_buffer[i] += depth_series[num_nodes, i + offset]
                    node_idx -= 1
                    if node_idx < start_node: break
                    f_idx = flux_indices[node_idx] + 1
                    continue
                if f_idx >= num_fluxes[node_idx]:
                    node_idx -= 1
                    if node_idx < start_node: break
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
                    if v == node_idx and u < node_idx: other = u
                    elif u == node_idx and v < node_idx: other = v
                    if other != -1:
                        extra_dim += mixing_dim_2x_numba(flux_arr[node_idx, f_idx], flux_arr[other, flux_indices[other]], w, ri, ranks[other])
                
                acc_dim = dim_stack[node_idx] + extra_dim
                if acc_dim > order_2x:
                    f_idx += 1
                    continue
                dim_stack[node_idx + 1] = acc_dim
                
                flux_indices[node_idx] = f_idx
                prev_s = depth_series[node_idx]
                curr_s = depth_series[node_idx + 1]
                curr_s[:] = 0
                p_coeffs = coeff_arr[node_idx, f_idx]
                for e1 in range(SERIES_SIZE):
                    c1 = prev_s[e1]
                    if c1 == 0: continue
                    for e2 in range(order_2x + 1):
                        c2 = p_coeffs[e2]
                        if c2 == 0: continue
                        e_final = e1 + e2 + extra_dim
                        if e_final >= 0 and e_final < SERIES_SIZE:
                            curr_s[e_final] += c1 * c2
                node_idx += 1
                f_idx = 0
        else:
            for i in range(order_2x + 1):
                branch_res_buffer[i] += depth_series[num_nodes, i + offset]
                
        # Write local result to task buffer
        per_task_res[task_idx] = branch_res_buffer
        
    # Sum all tasks (serial reduction, very fast)
    total_res_all = np.zeros(order_2x + 1, dtype=np.int64)
    for t in range(total_tasks):
        total_res_all += per_task_res[t]
        
    return total_res_all

def hs_numba(quiver, max_flux=10, order=10, gauge_fix=None, as_list=True, max_mem_gb=40, dp_width_threshold=5, dp_state_threshold=1000000, num_cpus=1, force_dfs=False, refined=False):
    # Pre-parse graph into arrays for Python
    order_2x = 2 * order
    gauge_nodes = []
    flavor_map = {}
    has_flavor = False
    
    sorted_indices = sorted(quiver.graph.nodes())
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        rank = node_data.rank
        if node_data.is_flavor:
            flavor_map[idx] = tuple([0] * rank)
            has_flavor = True
        else:
            gauge_nodes.append(idx)
            
    # Automate gauge_fix if None
    if gauge_fix is None:
        gauge_fix = not has_flavor
            
    # Node ordering for front-minimization (RCM heuristic)
    # For stars/trees, natural order starting from leaf is often best.
    # We only use RCM if the graph is complex.
    gauge_subgraph = quiver.graph.subgraph(gauge_nodes)
    if len(gauge_nodes) > 1 and not nx.is_tree(gauge_subgraph):
        rcm_order = list(nx.utils.reverse_cuthill_mckee_ordering(gauge_subgraph))
        gauge_nodes = rcm_order
    else:
        gauge_nodes = list(gauge_nodes)
        # Ensure we start from a low rank node if possible
        gauge_nodes.sort(key=lambda u: quiver.graph.nodes[u]["data"].rank)
            
    num_nodes = len(gauge_nodes)
    
    # generate caches in Python
    flux_lists = []
    for i, u in enumerate(gauge_nodes):
        rank = quiver.graph.nodes[u]["data"].rank
        f_list = list(itertools.combinations_with_replacement(range(max_flux, -max_flux - 1, -1), rank))
        if gauge_fix and i == 0:
            f_list = [m for m in f_list if m[-1] == 0]
        flux_lists.append(f_list)
        
    max_fluxes_per_node = max(len(fl) for fl in flux_lists)
    max_rank = max(len(fl[0]) for fl in flux_lists)
    
    # Dynamic OFFSET calculation
    # For small order, we don't need a huge offset.
    offset = max(200, 10 * order)
    
    # 3D array mapping 
    ranks = np.zeros(num_nodes, dtype=np.int32)
    num_fluxes = np.zeros(num_nodes, dtype=np.int32)
    flux_arr = np.zeros((num_nodes, max_fluxes_per_node, max_rank), dtype=np.int32)
    dim2_arr = np.full((num_nodes, max_fluxes_per_node), 999999, dtype=np.int32)
    COEFF_SIZE = order_2x + offset + 1
    coeff_arr = np.zeros((num_nodes, max_fluxes_per_node, COEFF_SIZE), dtype=np.int64)
    
    for i, u in enumerate(gauge_nodes):
        ranks[i] = quiver.graph.nodes[u]["data"].rank
        fl = flux_lists[i]
        num_fluxes[i] = len(fl)
        for f_idx, m in enumerate(fl):
            flux_arr[i, f_idx, :len(m)] = m
            d2_l = local_monopole_dim_2x(quiver, u, m, flavor_map)
            dim2_arr[i, f_idx] = d2_l
            if d2_l <= order_2x:
                p_dict = prefactor_series_2x(m, order_2x - d2_l)
                for e2, c in p_dict.items():
                    if e2 < COEFF_SIZE:
                        coeff_arr[i, f_idx, e2] = c
                        
    # edges arrays
    edge_u, edge_v, edge_w = [], [], []
    processed = set()
    for u in gauge_nodes:
        for v in quiver.graph.neighbors(u):
            if v in gauge_nodes and v != u:
                edge = tuple(sorted((u, v)))
                if edge not in processed:
                    processed.add(edge)
                    w = quiver.graph.edges[u, v].get("weight", 1)
                    edge_u.append(gauge_nodes.index(u))
                    edge_v.append(gauge_nodes.index(v))
                    edge_w.append(w)
                    
    edge_u = np.array(edge_u, dtype=np.int32)
    edge_v = np.array(edge_v, dtype=np.int32)
    edge_w = np.array(edge_w, dtype=np.int32)
    
    # --- Dual-Mode Switcher ---
    # Calculate max front width to decide between DP and DFS
    max_width = 0
    for i in range(num_nodes):
        width = 0
        for j in range(i + 1):
            has_future = False
            for u_idx, v_idx, _ in zip(edge_u, edge_v, edge_w):
                if (u_idx == j and v_idx > i) or (v_idx == j and u_idx > i):
                    has_future = True
                    break
            if has_future:
                width += 1
        max_width = max(max_width, width)
        
    avg_fluxes = sum(num_fluxes) / num_nodes
    expected_states = avg_fluxes ** max_width
    
    # DFS is preferred for dense graphs where DP memory would explode.
    use_dfs = force_dfs or (expected_states > dp_state_threshold) or (max_width > dp_width_threshold)
    
    if use_dfs:
        if num_cpus > 1:
            numba.set_num_threads(num_cpus)
            total_res = compute_dfs_parallel_numba(
                num_nodes, order_2x,
                ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr,
                edge_u, edge_v, edge_w, offset
            )
        else:
            total_res = compute_dfs_numba(
                num_nodes, order_2x,
                ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr,
                edge_u, edge_v, edge_w, offset
            )
    else:
        # Calculate bits per node array
        bits_arr = np.zeros(num_nodes, dtype=np.int32)
        total_bits = 0
        for idx in range(num_nodes):
            nf = num_fluxes[idx]
            b = int(np.ceil(np.log2(nf + 1)))
            bits_arr[idx] = b
            total_bits += b
        
        # If total_bits > 64, we MUST use DFS
        if total_bits > 64:
            if num_cpus > 1:
                numba.set_num_threads(num_cpus)
                total_res = compute_dfs_parallel_numba(
                    num_nodes, order_2x,
                    ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr,
                    edge_u, edge_v, edge_w, offset
                )
            else:
                total_res = compute_dfs_numba(
                    num_nodes, order_2x,
                    ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr,
                    edge_u, edge_v, edge_w, offset
                )
        else:
            total_res = compute_dp_numba(
                num_nodes, order_2x,
                ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr,
                edge_u, edge_v, edge_w, offset, max_mem_gb, bits_arr
            )
            
    if refined:
        # Refined path (currently only via DFS)
        weight_shifts = np.zeros(num_nodes, dtype=np.int64)
        weight_offsets = np.zeros(num_nodes, dtype=np.int64)
        curr_shift = 0
        for i in range(num_nodes):
            r = ranks[i]
            # Max abs net flux is r * order. 
            # Range size 2 * r * order + 1
            bits = int(np.ceil(np.log2(2 * r * order + 2)))
            weight_shifts[i] = curr_shift
            weight_offsets[i] = r * order
            curr_shift += bits
            
        if curr_shift > 64:
            raise ValueError("Refined HS weight packing exceeds 64 bits")
            
        if num_cpus > 1:
            numba.set_num_threads(num_cpus)
            res_dict = compute_dfs_parallel_refined_numba(
                num_nodes, order_2x, ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr,
                edge_u, edge_v, edge_w, offset, weight_shifts, weight_offsets
            )
        else:
            res_dict = compute_dfs_refined_numba(
                num_nodes, order_2x, ranks, num_fluxes, flux_arr, dim2_arr, coeff_arr,
                edge_u, edge_v, edge_w, offset, weight_shifts, weight_offsets
            )
            
        # Convert back to character format
        import sympy as sp
        # Generate symbols for ALL nodes in the original graph
        all_nodes = sorted(quiver.graph.nodes())
        z_map = {node_idx: sp.Symbol(f"z{node_idx}") for node_idx in all_nodes}
        t_sym = sp.Symbol("t")
        final_poly = sp.Integer(0)
        
        # Prepare U(1) decoupling substitution if gauge_fix is True and no flavor
        sub_map = {}
        if gauge_fix:
            # Solve \prod z_i^{r_i} = 1 for the FIRST gauge node
            # node0 = gauge_nodes[0], z0 = (\prod_{i>0} z_i^{r_i})^{-1/r0}
            node0_idx = gauge_nodes[0]
            r0 = quiver.graph.nodes[node0_idx]["data"].rank
            rhs = 1
            for i in range(1, num_nodes):
                u_idx = gauge_nodes[i]
                ri = quiver.graph.nodes[u_idx]["data"].rank
                rhs *= z_map[u_idx]**(ri)
            
            # z0 = rhs**(-1/r0)
            # To avoid fractional powers in Sympy if possible, we assume ri is multiple of r0 or result is integer
            # For most affine quivers r_i are multiples of r_min.
            sub_map[z_map[node0_idx]] = rhs**sp.Rational(-1, r0)

        for w_key, series in res_dict.items():
            # Unpack weights
            term_weight = sp.Integer(1)
            for i in range(num_nodes):
                net_flux = ((w_key >> weight_shifts[i]) & ((1 << (weight_shifts[i+1] - weight_shifts[i] if i < num_nodes-1 else curr_shift - weight_shifts[i])) - 1)) - weight_offsets[i]
                term_weight *= z_map[gauge_nodes[i]]**int(net_flux)
            
            # Apply fugacity decoupling
            if sub_map:
                term_weight = sp.simplify(term_weight.subs(sub_map))
            
            # Apply gauge fixing series correction ((1-t^2) factor logic)
            if gauge_fix:
                fix_series = np.zeros(order_2x + 1, dtype=np.int64)
                for e in range(order_2x + 1):
                    if e == 0: fix_series[e] = series[e]
                    elif e >= 2: fix_series[e] = series[e] - series[e-2]
                series = fix_series
                
            for e in range(0, order_2x + 1, 2):
                if series[e] != 0:
                    final_poly += series[e] * term_weight * t_sym**int(e//2)
                    
        return final_poly
    
    if gauge_fix:
        # For U(N) to SU(N) - 1 node decoupling, we often divide by P(t) = 1/(1-t^2)
        # In terms of coefficients, this is (1 - t^2) * HS
        # fix_res[2*k] = total_res[2*k] - total_res[2*k - 2]
        fix_res = np.zeros(order_2x + 1, dtype=np.int64)
        for e in range(order_2x + 1):
            if e == 0:
                fix_res[e] = total_res[e]
            elif e >= 2:
                fix_res[e] = total_res[e] - total_res[e - 2]
            else:
                fix_res[e] = 0 # should be 0 for odd terms if any
        total_res = fix_res
        
    if as_list:
        return [int(total_res[i]) for i in range(0, order_2x + 1, 2)]
    
    return total_res

# Quick benchmarking locally if executed as script
if __name__ == "__main__":
    # 1. DENSE CASE: K6
    print("\n--- TEST 1: DENSE QUIVER (K6) ---")
    ranks_list = [1, 1, 1, 1, 1, 2]
    num_nodes = len(ranks_list)
    nodes_dense = [QuiverNode(rank=r, is_flavor=False) for r in ranks_list]
    matrix_dense = np.ones((num_nodes, num_nodes), dtype=np.int32)
    np.fill_diagonal(matrix_dense, 0)
    edges_dense = []
    for i in range(num_nodes):
        for j in range(i+1, num_nodes):
            edges_dense.append((i, j, 1))
    q_dense = Quiver(nodes_dense, edges_dense)

    print("Running initial compilation (K6 warmup)...")
    hs_numba(q_dense, max_flux=2, order=2) 
    
    print("Running K6 Order 15...")
    start = time.time()
    hs_dense = hs_numba(q_dense, max_flux=15, order=15)
    print(f"K6 Time: {time.time() - start:.4f}s")
    print(f"K6 Result (truncated): {hs_dense[:5]}...{hs_dense[-1]}")

    # 2. SPARSE CASE: Chain graph
    print("\n--- TEST 2: SPARSE QUIVER (Chain) ---")
    ranks_chain = [1, 1, 1, 1, 1, 1]
    nodes_chain = [QuiverNode(rank=r, is_flavor=False) for r in ranks_chain]
    edges_chain = []
    for i in range(len(ranks_chain) - 1):
        edges_chain.append((i, i+1, 1))
    q_chain = Quiver(nodes_chain, edges_chain)

    print("Running Chain Order 10...")
    start = time.time()
    hs_chain = hs_numba(q_chain, max_flux=10, order=10)
    print(f"Chain Time: {time.time() - start:.4f}s")
    print(f"Chain Result (truncated): {hs_chain[:5]}...{hs_chain[-1]}")

    # 3. PARALLEL CASE: K6
    print("\n--- TEST 3: PARALLEL DFS (K6) ---")
    print("Running initial compilation (K6 Parallel warmup)...")
    hs_numba(q_dense, max_flux=2, order=2, force_dfs=True, num_cpus=4)
    
    print("Running K6 Order 15 Parallel (4 CPUs)...")
    start = time.time()
    hs_parallel = hs_numba(q_dense, max_flux=15, order=15, force_dfs=True, num_cpus=4)
    print(f"K6 Parallel Time: {time.time() - start:.4f}s")
    print(f"K6 Parallel Result matches: {hs_parallel == hs_dense}")
