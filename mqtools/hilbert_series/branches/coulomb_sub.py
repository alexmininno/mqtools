import sympy as sp
import itertools
import functools
from collections import Counter, defaultdict
import numpy as np

# Numba imports
import numba
from numba import njit, types, prange
from numba.typed import Dict, List
import networkx as nx

from ..utils.factorization import (
    find_cut_vertices,
    decompose_branches,
    group_isomorphic_branches,
)

# We keep the imports for Quiver if needed for type checking or internal logic
try:
    from mqtools.quiver import Quiver
    from mqtools.core import QuiverNode
except ImportError:
    pass


@functools.lru_cache(maxsize=None)
def prefactor(m_vec, t):
    """
    Computes the Casimir prefactor P(t, m) for a single U(N) node.

    If m_vec breaks U(N) -> prod U(n_k),
    P(t, m) = prod_{k} P_{U(n_k)}(0) = prod_{k} prod_{j=1}^{n_k} 1/(1-t^j)

    Args:
        m_vec: tuple of integers (fluxes), assumed sorted or not (Counter handles it).
        t: sympy symbol.

    Returns:
        Sympy expression.
    """
    # Count multiplicities of each flux value
    counts = Counter(m_vec).values()

    res = 1
    for count in counts:
        # For each block of size 'count', we have a U(count) factor
        # Contribution is 1 / prod_{j=1}^{count} (1 - t^j)
        term = 1
        for j in range(1, count + 1):
            term *= 1 - t**j
        res *= 1 / term

    return res


def delta_contribution(quiver, m_map):
    """
    Computes the monopole dimension Delta(m).

    Supports Unitary (U) and Orthosymplectic (SO/USp) gauge nodes,
    including epsilon parity indicators for SO(odd).

    Args:
        quiver: Quiver object.
        m_map: Dictionary mapping node_index (int) -> tuple of fluxes.
               Flavor nodes should map to tuple of 0s.

    Returns:
        Integer or Float (dimension).
    """
    total = 0

    # Iterate over all edges (including self-loops)
    for u, v, data in quiver.graph.edges(data=True):
        w = data.get("weight", 1)
        m_u = m_map[u]
        m_v = m_map[v]

        node_u = quiver.graph.nodes[u]["data"]
        node_v = quiver.graph.nodes[v]["data"]
        alg_u = node_u.algebra
        alg_v = node_v.algebra
        eps_u = getattr(node_u, "epsilon", 0)
        eps_v = getattr(node_v, "epsilon", 0)

        if u != v:
            if alg_u == "U" and alg_v == "U":
                pair_sum = sum(abs(x - y) for x in m_u for y in m_v)
                total += sp.Rational(1, 2) * w * pair_sum
            else:
                pair_sum = sum(abs(x - y) + abs(x + y) for x in m_u for y in m_v)
                term = sp.Rational(1, 2) * w * pair_sum
                if eps_u == 1:
                    term += sp.Rational(1, 2) * w * sum(abs(y) for y in m_v)
                if eps_v == 1:
                    term += sp.Rational(1, 2) * w * sum(abs(x) for x in m_u)
                total += term
        else:
            # Self-loop
            if alg_u == "U":
                self_sum = sum(
                    abs(m_u[a] - m_u[b])
                    for a in range(len(m_u))
                    for b in range(a + 1, len(m_u))
                )
                total += w * self_sum
            else:
                self_sum = sum(
                    abs(m_u[a] - m_u[b]) + abs(m_u[a] + m_u[b])
                    for a in range(len(m_u))
                    for b in range(a + 1, len(m_u))
                )
                term = w * self_sum
                if eps_u == 1:
                    term += w * sum(abs(x) for x in m_u)
                total += term

    # Vector multiplets
    for i in quiver.graph.nodes():
        node = quiver.graph.nodes[i]["data"]
        if node.is_flavor:
            continue

        m = m_map[i]
        alg = node.algebra
        eps = getattr(node, "epsilon", 0)

        if alg == "U":
            vec_sum = sum(
                abs(m[a] - m[b]) for a in range(len(m)) for b in range(a + 1, len(m))
            )
            total -= vec_sum
        else:
            vec_sum = sum(
                abs(m[a] - m[b]) + abs(m[a] + m[b])
                for a in range(len(m))
                for b in range(a + 1, len(m))
            )
            term = -vec_sum
            if alg == "USp":
                term -= 2 * sum(abs(x) for x in m)
            elif alg == "SO" and eps == 1:
                term -= sum(abs(x) for x in m)
            total += term

    return total


def generate_fluxes(rank, limit):
    """
    Generates Weyl-ordered flux vectors (m1 >= m2 >= ... >= mN)
    with |mi| <= limit.
    """
    rev_range = range(limit, -limit - 1, -1)
    return itertools.combinations_with_replacement(rev_range, rank)


def mixing_dim_2x(m_u, m_v, weight):
    pair_sum = sum(abs(val_u - val_v) for val_u in m_u for val_v in m_v)
    return weight * pair_sum


def prefactor_series_2x(m_vec, order_2x, algebra="U", N=None):
    from collections import Counter, defaultdict

    res = {0: 1}

    if algebra == "U":
        counts = Counter(m_vec).values()
        degrees = []
        for count in counts:
            degrees.extend([2 * j for j in range(1, count + 1)])
    elif algebra in ("USp", "SO"):
        fzeros = sum(1 for x in m_vec if x == 0)
        fnonzeros = [abs(x) for x in m_vec if x != 0]
        counts = Counter(fnonzeros).values()
        degrees = []

        if algebra == "SO" and N == 2:
            # SO(2) is abelian, Weyl group is trivial, gauge group is always unbroken U(1)
            degrees.append(2)
        else:
            # Non-zero fluxes contribute U(count) factors
            for count in counts:
                degrees.extend([2 * j for j in range(1, count + 1)])

            # Zero fluxes contribute the unbroken group Z
            if algebra == "USp":
                if fzeros > 0:
                    degrees.extend([4 * j for j in range(1, fzeros + 1)])
            elif algebra == "SO":
                if fzeros > 0:
                    if N is not None and N % 2 == 1:
                        # SO(2r+1) PB = PC
                        degrees.extend([4 * j for j in range(1, fzeros + 1)])
                    else:
                        # SO(2r) PD
                        if fzeros == 1:
                            degrees.append(2)
                        else:
                            degrees.append(2 * fzeros)
                            degrees.extend([4 * j for j in range(1, fzeros)])

    for d in degrees:
        new_res = defaultdict(int)
        for t2_exp, c in res.items():
            for k in range((order_2x - t2_exp) // d + 1):
                new_res[t2_exp + k * d] += c
        res = new_res
    return res


def local_monopole_dim_2x(quiver, u, m_vec, flavor_map):
    """Legacy local monopole dimension computation."""
    alg = getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
    rank = quiver.graph.nodes[u]["data"].rank
    N = (
        quiver.graph.nodes[u]["data"].N
        if hasattr(quiver.graph.nodes[u]["data"], "N")
        else 2 * rank
    )
    if alg == "SO" and hasattr(quiver.graph.nodes[u]["data"], "N"):
        N = quiver.graph.nodes[u]["data"].N
    elif alg == "SO":
        # we can guess N from rank, but SO(2r) vs SO(2r+1) is tricky.
        # mqtools QuiverNode sets N.
        N = getattr(quiver.graph.nodes[u]["data"], "N", 2 * rank)

    term2_2x = 0
    for a in range(len(m_vec)):
        for b in range(a + 1, len(m_vec)):
            if alg in ("SO", "USp"):
                term2_2x += 2 * (abs(m_vec[a] - m_vec[b]) + abs(m_vec[a] + m_vec[b]))
            else:
                term2_2x += 2 * abs(m_vec[a] - m_vec[b])

    if alg == "USp":
        term2_2x += 2 * sum(abs(2 * x) for x in m_vec)
    elif alg == "SO" and (N % 2 == 1):
        term2_2x += 2 * sum(abs(x) for x in m_vec)

    term1_l_2x = 0
    for n1, n2, data in quiver.graph.edges(u, data=True):
        w = data.get("weight", 1)
        if n1 == u and n2 == u:
            term1_l_2x += w * 2 * term2_2x
        else:
            flavor_n = n2 if n2 in flavor_map else (n1 if n1 in flavor_map else None)
            if flavor_n is not None:
                f_alg = getattr(quiver.graph.nodes[flavor_n]["data"], "algebra", "U")
                f_rank = quiver.graph.nodes[flavor_n]["data"].rank
                f_N = getattr(quiver.graph.nodes[flavor_n]["data"], "N", 2 * f_rank)

                if alg in ("SO", "USp") or f_alg in ("SO", "USp"):
                    # Flavor contribution for orthosymplectic:
                    # (1/2) * 2 * floor(N_f / 2) * sum|m| + (1/2) * (N_f mod 2) * sum|m| = (N_f / 2) sum|m|
                    # So in 2x: N_f * sum|m| -> Wait, N_f * sum|m| in 2x units requires adding 2 * f_N * sum|m| here.
                    term1_l_2x += 2 * w * f_N * sum(abs(x) for x in m_vec)
                else:
                    # U(N) flavor: N_f * sum|m| in 2x units requires adding 2 * f_N * sum|m| here.
                    term1_l_2x += 2 * w * f_N * sum(abs(x) for x in m_vec)

    return term1_l_2x // 2 - term2_2x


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

                for e1 in range(ARR_SIZE):
                    c1 = prev_series[e1]
                    if c1 == 0:
                        continue
                    for e2 in range(order_2x + offset + 201):
                        c2 = p_coeffs[e2]
                        if c2 == 0:
                            continue
                        e_final = e1 + e2 + extra_dim
                        if 0 <= e_final < ARR_SIZE:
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

                for e1 in range(ARR_SIZE):
                    c1 = prev_series[e1]
                    if c1 == 0:
                        continue
                    for e2 in range(order_2x + offset + 201):
                        c2 = p_coeffs[e2]
                        if c2 == 0:
                            continue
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

        for e1 in range(SERIES_SIZE):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            for e2 in range(order_2x + offset + 201):
                c2 = p_coeffs[e2]
                if c2 == 0:
                    continue
                e_final = e1 + e2 + extra_dim
                if 0 <= e_final < SERIES_SIZE:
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

        for e1 in range(SERIES_SIZE):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            for e2 in range(order_2x + offset + 201):
                c2 = p_coeffs[e2]
                if c2 == 0:
                    continue
                e_final = e1 + e2 + extra_dim
                if 0 <= e_final < SERIES_SIZE:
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
        for e in range(SERIES_SIZE):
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
            for e1 in range(SERIES_SIZE):
                c1 = curr_s0[e1]
                if c1 == 0:
                    continue

                for e2 in range(order_2x + offset + 201):
                    c2 = p1_coeffs[e2]
                    if c2 == 0:
                        continue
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
                for e1 in range(SERIES_SIZE):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    for e2 in range(order_2x + offset + 201):
                        c2 = p_coeffs[e2]
                        if c2 == 0:
                            continue
                        e_final = e1 + e2 + extra_dim
                        if e_final >= 0 and e_final < SERIES_SIZE:
                            curr_s[e_final] += c1 * c2
                node_idx += 1
                f_idx = 0
        else:
            for i in range(order_2x + 1):
                branch_res_buffer[i] += depth_series[num_nodes, i + offset]

        per_task_res[task_idx] = branch_res_buffer

    total_res_all = np.zeros(order_2x + 1, dtype=np.int64)
    for t in range(total_tasks):
        total_res_all += per_task_res[t]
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

        for e1 in range(SERIES_SIZE):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            for e2 in range(order_2x + offset + 201):
                c2 = p_coeffs[e2]
                if c2 == 0:
                    continue
                e_final = e1 + e2 + extra_dim
                if 0 <= e_final < SERIES_SIZE:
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

        local_total_res = per_task_results[task_idx]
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
        for e in range(SERIES_SIZE):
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
            for e1 in range(SERIES_SIZE):
                c1 = curr_s0[e1]
                if c1 == 0:
                    continue
                for e2 in range(order_2x + offset + 201):
                    c2 = p1_coeffs[e2]
                    if c2 == 0:
                        continue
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
                for e1 in range(SERIES_SIZE):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    for e2 in range(order_2x + offset + 201):
                        c2 = p_coeffs[e2]
                        if c2 == 0:
                            continue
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
        local_res = per_task_results[task_idx]
        for w_key, series in local_res.items():
            if w_key not in final_res:
                final_res[w_key] = np.zeros(order_2x + 1, dtype=np.int64)
            final_res[w_key] += series
    return final_res


def estimate_hs_complexity(
    quiver,
    max_flux=10,
    force_dfs=False,
    gauge_fix=None,
    dp_width_threshold=5,
    dp_state_threshold=1000000,
):
    """
    Estimates if the Coulomb Branch HS computation for the given quiver will use the DFS (parallelizable) method
    or the DP (non-parallelizable) method.

    Returns:
        bool: True if it will use DFS, False if it will use DP.
    """
    if force_dfs:
        return True

    gauge_nodes = []
    has_flavor = False

    sorted_indices = sorted(quiver.graph.nodes())
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        if node_data.is_flavor:
            has_flavor = True
        else:
            gauge_nodes.append(idx)

    if gauge_fix is None:
        gauge_fix = not has_flavor

    gauge_subgraph = quiver.graph.subgraph(gauge_nodes)
    if len(gauge_nodes) > 1 and not nx.is_tree(gauge_subgraph):
        rcm_order = list(nx.utils.reverse_cuthill_mckee_ordering(gauge_subgraph))
        gauge_nodes = rcm_order
    else:
        gauge_nodes = list(gauge_nodes)
        gauge_nodes.sort(key=lambda u: quiver.graph.nodes[u]["data"].rank)

    num_nodes = len(gauge_nodes)
    if num_nodes == 0:
        return False

    num_fluxes = []
    for i, u in enumerate(gauge_nodes):
        rank = quiver.graph.nodes[u]["data"].rank
        algebra = getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
        f_list_raw = list(
            itertools.combinations_with_replacement(
                range(max_flux, -max_flux - 1, -1), rank
            )
        )

        f_list = []
        for m in f_list_raw:
            if algebra == "U":
                f_list.append(m)
            elif algebra == "USp":
                if m[-1] >= 0:
                    f_list.append(m)
            elif algebra == "SO":
                N = (
                    quiver.graph.nodes[u]["data"].N
                    if hasattr(quiver.graph.nodes[u]["data"], "N")
                    else 2 * rank
                )
                if N % 2 == 1:
                    if m[-1] >= 0:
                        f_list.append(m)
                else:
                    if rank == 1:
                        f_list.append(m)
                    else:
                        if m[-2] >= abs(m[-1]):
                            f_list.append(m)

        # Find the node to gauge fix: preferably a node of rank 1
        node_to_fix = 0
        if isinstance(gauge_fix, int) and not isinstance(gauge_fix, bool):
            if gauge_fix in gauge_nodes:
                node_to_fix = gauge_nodes.index(gauge_fix)
        else:
            for idx, u_test in enumerate(gauge_nodes):
                if quiver.graph.nodes[u_test]["data"].rank == 1:
                    node_to_fix = idx
                    break

        if gauge_fix is not False and gauge_fix is not None and i == node_to_fix:
            f_list = [m for m in f_list if m[-1] == 0]
        num_fluxes.append(len(f_list))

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

    avg_fluxes = sum(num_fluxes) / num_nodes if num_nodes > 0 else 0
    expected_states = avg_fluxes**max_width

    use_dfs = (expected_states > dp_state_threshold) or (max_width > dp_width_threshold)

    if use_dfs:
        return True

    total_bits = 0
    for nf in num_fluxes:
        b = int(np.ceil(np.log2(nf + 1)))
        total_bits += b

    if total_bits > 64:
        return True

    return False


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

        for e1 in range(SERIES_SIZE):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            for e2 in range(order_2x + offset + 201):
                c2 = p_coeffs[e2]
                if c2 == 0:
                    continue
                e_final = e1 + e2 + extra_dim
                if 0 <= e_final < SERIES_SIZE:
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

        local_total_res = per_task_results[task_idx]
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
        for e in range(SERIES_SIZE):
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
            for e1 in range(SERIES_SIZE):
                c1 = curr_s0[e1]
                if c1 == 0:
                    continue
                for e2 in range(order_2x + offset + 201):
                    c2 = p1_coeffs[e2]
                    if c2 == 0:
                        continue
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

                for e1 in range(SERIES_SIZE):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    for e2 in range(order_2x + offset + 201):
                        c2 = p_coeffs[e2]
                        if c2 == 0:
                            continue
                        e_final = e1 + e2 + extra_dim
                        if e_final >= 0 and e_final < SERIES_SIZE:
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


def hilbert_series_coulomb(
    quiver,
    max_flux=None,
    order=10,
    decoupling_node=None,
    as_list=True,
    double_charge=False,
    max_mem_gb=40,
    dp_width_threshold=5,
    dp_state_threshold=1000000,
    num_cpus=1,
    force_dfs=False,
    refined=False,
):
    """
    Computes the Coulomb Branch Hilbert Series of the given quiver theory.

    This function implements the monopole formula. It automatically determines whether
    to use a Dynamic Programming (DP) algorithm or a Depth-First Search (DFS) algorithm
    based on the estimated computational complexity (width of the gauge node dependency graph).
    For orthosymplectic quivers, it evaluates both integer and half-integer flux sectors
    and returns them as a tuple.

    Args:
        quiver (Quiver): The quiver diagram object.
        max_flux (int, optional): The maximum flux value to truncate the infinite sum. Defaults to `order`.
        order (int): The maximum order of the t expansion. Defaults to 10.
        gauge_fix (bool, optional): Whether to apply U(1) gauge fixing. Automatically determined if None.
        as_list (bool): If True, returns a list of coefficients. If False, returns a sympy expression. Defaults to True.
        max_mem_gb (int): Maximum memory in GB allowed for the DP state space. Defaults to 40.
        dp_width_threshold (int): Max dependency width before switching to DFS. Defaults to 5.
        dp_state_threshold (int): Max expected DP states before switching to DFS. Defaults to 1000000.
        num_cpus (int): Number of CPU threads to use for parallel Numba execution. Defaults to 1.
        force_dfs (bool): If True, forces the use of the DFS algorithm. Defaults to False.
        refined (bool): If True, retains global symmetry fugacities (topological fugacities). Defaults to False.

    Returns:
        If the quiver is purely unitary:
            List or sympy.Expr: The evaluated Coulomb branch Hilbert series.
        If the quiver contains orthosymplectic nodes:
            Tuple: (HS_integer, HS_half_integer), where each element is a List or sympy.Expr.
    """
    if max_flux is None:
        max_flux = order
    order_2x = 2 * order
    gauge_fix = decoupling_node

    has_ortho = False
    for n in quiver.graph.nodes():
        node_data = quiver.graph.nodes[n]["data"]
        if not getattr(node_data, "is_flavor", False):
            alg = getattr(node_data, "algebra", "U")
            if alg in ("SO", "USp"):
                has_ortho = True
                break

    if has_ortho:
        if gauge_fix is None:
            gauge_fix = False
        hs_int = _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            gauge_fix,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined,
            half_integer=False,
            double_charge=double_charge,
        )
        hs_half = _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            gauge_fix,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined,
            half_integer=True,
            double_charge=double_charge,
        )
        return (hs_int, hs_half)
    else:
        return _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            gauge_fix,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined,
            half_integer=False,
            double_charge=double_charge,
        )


def _get_vector_dim_2x(m_vec, alg, N):
    term2_2x = 0
    for a in range(len(m_vec)):
        for b in range(a + 1, len(m_vec)):
            if alg in ("SO", "USp"):
                term2_2x += 2 * (abs(m_vec[a] - m_vec[b]) + abs(m_vec[a] + m_vec[b]))
            else:
                term2_2x += 2 * abs(m_vec[a] - m_vec[b])
    if alg == "USp":
        term2_2x += 2 * sum(abs(2 * x) for x in m_vec)
    elif alg == "SO" and (N % 2 == 1):
        term2_2x += 2 * sum(abs(x) for x in m_vec)
    return term2_2x


def get_best_cut_vertex(quiver):
    from mqtools.hilbert_series.utils.factorization import decompose_branches

    gauge_nodes = [
        n
        for n, d in quiver.graph.nodes(data=True)
        if not getattr(d.get("data"), "is_flavor", False)
    ]
    best_cv = None
    max_components = 0
    for u in gauge_nodes:
        branches = decompose_branches(quiver, u)
        if len(branches) > max_components:
            max_components = len(branches)
            best_cv = u
    return best_cv if max_components > 1 else None


def _truncate_poly(expr, t_sym, max_power):
    import sympy as sp

    expr = sp.expand(expr)
    if expr == 0:
        return sp.Integer(0)

    collected = sp.collect(expr, t_sym, evaluate=False)
    res = sp.Integer(0)
    for term, coeff in collected.items():
        if term == 1:
            power = 0
        elif term == t_sym:
            power = 1
        elif isinstance(term, sp.Pow) and term.base == t_sym:
            power = term.exp
        else:
            if not term.has(t_sym):
                power = 0
            else:
                continue

        if power >= 0 and power <= max_power:
            res += coeff * term

    return res


def _evaluate_hs_coulomb(
    quiver,
    max_flux=None,
    order=10,
    gauge_fix=None,
    as_list=True,
    max_mem_gb=40,
    dp_width_threshold=5,
    dp_state_threshold=1000000,
    num_cpus=1,
    force_dfs=False,
    refined=False,
    half_integer=False,
    double_charge=False,
    is_branch_eval=False,
    cut_vertex=None,
):
    """
    Numba-optimized Coulomb Branch Hilbert Series computation.
    """
    if max_flux is None:
        max_flux = order
    # Quality check: Good, Bad, or Ugly
    # We use an optimized check first to avoid overhead on huge quivers
    try:
        quality = quiver.classify_quiver()
        if quality != "Good":
            # Only do the detailed scan if the quiver is Bad or Ugly
            bad_nodes = []
            ugly_nodes = []
            max_report = 10  # Cap the number of nodes reported

            for i, node in quiver.graph.nodes(data=True):
                exc = node["data"].excess_number
                if exc is not None and not node["data"].is_flavor:
                    if exc < -1:
                        if len(bad_nodes) < max_report:
                            bad_nodes.append((i, exc))
                    elif exc == -1:
                        if len(ugly_nodes) < max_report:
                            ugly_nodes.append((i, exc))

            if quality == "Bad":
                node_str = ", ".join([f"#{n} (e={e})" for n, e in bad_nodes])
                if len(bad_nodes) == max_report:
                    node_str += ", ..."
                print(f"WARNING: Nodes {node_str} are 'Bad'. Proceeding...")
            elif quality == "Ugly":
                node_str = ", ".join([f"#{n} (e={e})" for n, e in ugly_nodes])
                if len(ugly_nodes) == max_report:
                    node_str += ", ..."
                print(f"WARNING: Nodes {node_str} are 'Ugly'. Proceeding...")
    except Exception:
        pass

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

    if is_branch_eval:
        if quiver.graph.nodes[cut_vertex]["data"].is_flavor:
            raise ValueError("Cut vertex cannot be a flavor node")

    if gauge_fix is None:
        if not has_flavor:
            # We must fix a node. Let's pick the pivotal node first!
            cv_test = get_best_cut_vertex(quiver)
            if cv_test is not None:
                gauge_fix = cv_test
            else:
                for u_test in gauge_nodes:
                    if quiver.graph.nodes[u_test]["data"].rank == 1:
                        gauge_fix = u_test
                        break
                if gauge_fix is None:
                    if len(gauge_nodes) > 0:
                        gauge_fix = gauge_nodes[0]
                    else:
                        gauge_fix = False
        else:
            gauge_fix = False

    if gauge_fix is True:
        gauge_fix = gauge_nodes[0] if len(gauge_nodes) > 0 else False

    gauge_subgraph = quiver.graph.subgraph(gauge_nodes)
    if len(gauge_nodes) > 1 and not nx.is_tree(gauge_subgraph):
        rcm_order = list(nx.utils.reverse_cuthill_mckee_ordering(gauge_subgraph))
        if is_branch_eval and cut_vertex is not None:
            if cut_vertex in rcm_order:
                rcm_order.remove(cut_vertex)
                rcm_order.append(cut_vertex)
        gauge_nodes = rcm_order
    else:
        gauge_nodes = list(gauge_nodes)
        gauge_nodes.sort(key=lambda u: quiver.graph.nodes[u]["data"].rank)

    num_nodes = len(gauge_nodes)

    flux_lists = []
    for i, u in enumerate(gauge_nodes):
        rank = quiver.graph.nodes[u]["data"].rank
        algebra = getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
        if half_integer:
            f_list_raw = list(
                itertools.combinations_with_replacement(
                    range(2 * max_flux - 1, -2 * max_flux - 1, -2), rank
                )
            )
        else:
            f_list_raw = list(
                itertools.combinations_with_replacement(
                    range(max_flux, -max_flux - 1, -1), rank
                )
            )

        f_list = []
        for m in f_list_raw:
            if algebra == "U":
                f_list.append(m)
            elif algebra == "USp":
                if m[-1] >= 0:
                    f_list.append(m)
            elif algebra == "SO":
                N = (
                    quiver.graph.nodes[u]["data"].N
                    if hasattr(quiver.graph.nodes[u]["data"], "N")
                    else 2 * rank
                )
                if N % 2 == 1:
                    if m[-1] >= 0:
                        f_list.append(m)
                else:
                    if rank == 1:
                        f_list.append(m)
                    else:
                        if m[-2] >= abs(m[-1]):
                            f_list.append(m)

        # Find the node to gauge fix
        node_to_fix = -1
        if isinstance(gauge_fix, int) and not isinstance(gauge_fix, bool):
            if gauge_fix in gauge_nodes:
                node_to_fix = gauge_nodes.index(gauge_fix)

        if node_to_fix != -1:
            if i == node_to_fix:
                f_list = [m for m in f_list if m[-1] == 0]
        flux_lists.append(f_list)

    max_fluxes_per_node = max(len(fl) for fl in flux_lists)
    max_rank = 0
    for fl in flux_lists:
        if fl:
            max_rank = max(max_rank, len(fl[0]))

    offset = max(200, 10 * order)

    ranks = np.zeros(num_nodes, dtype=np.int32)
    num_fluxes = np.zeros(num_nodes, dtype=np.int32)
    flux_arr = np.zeros((num_nodes, max_fluxes_per_node, max_rank), dtype=np.int32)
    dim2_arr = np.full((num_nodes, max_fluxes_per_node), 999999, dtype=np.int32)
    COEFF_SIZE = order_2x + offset + 201
    coeff_arr = np.zeros((num_nodes, max_fluxes_per_node, COEFF_SIZE), dtype=np.int64)

    for i, u in enumerate(gauge_nodes):
        ranks[i] = quiver.graph.nodes[u]["data"].rank
        fl = flux_lists[i]
        num_fluxes[i] = len(fl)
        for f_idx, m in enumerate(fl):
            flux_arr[i, f_idx, : len(m)] = m
            d2_l = local_monopole_dim_2x(quiver, u, m, flavor_map)

            alg_u = getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
            rank_u = quiver.graph.nodes[u]["data"].rank
            N_u = (
                getattr(quiver.graph.nodes[u]["data"], "N", 2 * rank_u)
                if alg_u == "SO"
                else None
            )

            if is_branch_eval and u == cut_vertex:
                vector_dim_2x = _get_vector_dim_2x(m, alg_u, N_u)
                d2_l += vector_dim_2x  # undo the subtraction of term2_2x

            if half_integer:
                d2_l = d2_l // 2
            dim2_arr[i, f_idx] = d2_l

            if d2_l <= order_2x:
                if is_branch_eval and u == cut_vertex:
                    p_dict = {0: 1}
                else:
                    p_dict = prefactor_series_2x(m, order_2x - d2_l, alg_u, N_u)
                for e2, c in p_dict.items():
                    if e2 < COEFF_SIZE:
                        coeff_arr[i, f_idx, e2] = c

    edge_u, edge_v, edge_w, edge_t = [], [], [], []
    processed = set()
    for u in gauge_nodes:
        for v in quiver.graph.neighbors(u):
            if v in gauge_nodes and v != u:
                edge = tuple(sorted((u, v)))
                if edge not in processed:
                    processed.add(edge)
                    w = quiver.graph.edges[u, v].get("weight", 1)
                    alg_u = getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
                    alg_v = getattr(quiver.graph.nodes[v]["data"], "algebra", "U")
                    is_ortho_edge = (
                        1 if (alg_u in ("SO", "USp") or alg_v in ("SO", "USp")) else 0
                    )

                    edge_u.append(gauge_nodes.index(u))
                    edge_v.append(gauge_nodes.index(v))
                    edge_w.append(w)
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
            for u_idx, v_idx, _ in zip(edge_u, edge_v, edge_w):
                if (u_idx == j and v_idx > i) or (v_idx == j and u_idx > i):
                    has_future = True
                    break
            if has_future:
                width += 1
        max_width = max(max_width, width)

    avg_fluxes = sum(num_fluxes) / num_nodes if num_nodes > 0 else 0
    expected_states = avg_fluxes**max_width

    use_dfs = estimate_hs_complexity(
        quiver, max_flux, force_dfs, gauge_fix, dp_width_threshold, dp_state_threshold
    )

    if not refined:
        if is_branch_eval:
            bits_arr = np.zeros(num_nodes, dtype=np.int32)
            total_bits = 0
            for idx in range(num_nodes):
                nf = num_fluxes[idx]
                b = int(np.ceil(np.log2(nf + 1)))
                bits_arr[idx] = b
                total_bits += b
            if total_bits > 64 or use_dfs:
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
                    half_integer,
                    keep_node_flux=(
                        gauge_nodes.index(cut_vertex) if cut_vertex is not None else -1
                    ),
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
                    half_integer,
                    max_mem_gb,
                    bits_arr,
                    keep_node_flux=(
                        gauge_nodes.index(cut_vertex) if cut_vertex is not None else -1
                    ),
                )

    if len(gauge_nodes) > 1 and not is_branch_eval:
        from mqtools.quiver import Quiver
        from mqtools.hilbert_series.utils.factorization import (
            find_cut_vertices,
            decompose_branches,
            group_isomorphic_branches,
        )

        cv = get_best_cut_vertex(quiver)
        if cv is not None:
            branches = decompose_branches(quiver, cv)

            # If gauge_fix is a specific node, it breaks symmetry for isomorphic branches!
            # Temporarily mark the gauge_fixed node so it doesn't match other nodes
            if gauge_fix is not False and gauge_fix is not None:
                if isinstance(gauge_fix, int) and gauge_fix in quiver.graph:
                    quiver.graph.nodes[gauge_fix]["_is_gauge_fixed"] = True

            # Note: group_isomorphic_branches returns a list of tuples (branch_nodes, multiplicity)
            grouped_branches_list = group_isomorphic_branches(quiver, branches)

            if gauge_fix is not False and gauge_fix is not None:
                if isinstance(gauge_fix, int) and gauge_fix in quiver.graph:
                    del quiver.graph.nodes[gauge_fix]["_is_gauge_fixed"]

            cv_idx = gauge_nodes.index(cv)
            cv_alg = getattr(quiver.graph.nodes[cv]["data"], "algebra", "U")
            cv_rank = quiver.graph.nodes[cv]["data"].rank
            cv_N = (
                getattr(quiver.graph.nodes[cv]["data"], "N", 2 * cv_rank)
                if cv_alg == "SO"
                else None
            )

            combined_table = None

            for group_idx, (branch_nodes, mappings) in enumerate(grouped_branches_list):
                branch_graph = quiver.graph.subgraph(branch_nodes).copy()
                branch_quiver = Quiver([], [])
                branch_quiver.graph = branch_graph

                branch_keys, branch_vals = _evaluate_hs_coulomb(
                    branch_quiver,
                    max_flux,
                    order,
                    gauge_fix,
                    as_list,
                    max_mem_gb,
                    dp_width_threshold,
                    dp_state_threshold,
                    num_cpus,
                    force_dfs,
                    refined,
                    half_integer,
                    double_charge,
                    is_branch_eval=True,
                    cut_vertex=cv,
                )

                if refined:
                    import sympy as sp

                    pow_vals = np.zeros_like(branch_vals)
                    for i in range(len(branch_keys)):
                        poly = branch_vals[i]
                        for mapping in mappings[1:]:
                            inv_map = {}
                            for iso_n, rep_n in mapping.items():
                                if rep_n in branch_graph.nodes:
                                    inv_map[sp.Symbol(f"z{rep_n}")] = sp.Symbol(
                                        f"z{iso_n}"
                                    )
                            poly = sp.expand(poly * branch_vals[i].subs(inv_map))
                        pow_vals[i] = poly

                    if combined_table is None:
                        combined_table = {k: v for k, v in zip(branch_keys, pow_vals)}
                    else:
                        new_table = {}
                        for i, k in enumerate(branch_keys):
                            if k in combined_table:
                                new_table[k] = sp.expand(
                                    combined_table[k] * pow_vals[i]
                                )
                        combined_table = new_table
                else:
                    arr_size = branch_vals.shape[1]
                    pow_vals = np.zeros_like(branch_vals)
                    for i in range(len(branch_keys)):
                        poly = branch_vals[i]
                        for _ in range(len(mappings) - 1):
                            poly = np.convolve(poly, branch_vals[i])[
                                offset : offset + arr_size
                            ]
                        pow_vals[i] = poly

                    if combined_table is None:
                        combined_table = {k: v for k, v in zip(branch_keys, pow_vals)}
                    else:
                        new_table = {}
                        for i, k in enumerate(branch_keys):
                            if k in combined_table:
                                new_table[k] = np.convolve(
                                    combined_table[k], pow_vals[i]
                                )[offset : offset + arr_size]
                        combined_table = new_table

            if refined:
                import sympy as sp

                t_sym = sp.Symbol("t")

                # Debug Refined combined_table sum at z=1
                refined_sum = sp.Integer(0)
                for k, poly in combined_table.items():
                    m = flux_lists[cv_idx][k]
                    if gauge_fix is not False and gauge_fix is not None:
                        if gauge_fix == cv and m[-1] != 0:
                            continue
                    poly_at_1 = poly.subs(
                        {s: 1 for s in poly.free_symbols if str(s).startswith("z")}
                    )
                    refined_sum += poly_at_1

                res_expr = sp.Integer(0)
                for k, poly in combined_table.items():
                    m = flux_lists[cv_idx][k]
                    if gauge_fix is not False and gauge_fix is not None:
                        if gauge_fix == cv and m[-1] != 0:
                            continue

                    vector_dim_2x = _get_vector_dim_2x(m, cv_alg, cv_N)
                    vector_dim = vector_dim_2x // 2 if half_integer else vector_dim_2x

                    p_dict = prefactor_series_2x(m, order_2x, cv_alg, cv_N)
                    p_expr = sp.Integer(0)
                    for e2, c in p_dict.items():
                        power = e2 if double_charge else sp.Rational(e2, 2)
                        p_expr += c * (t_sym**power)

                    shift_power = (
                        vector_dim if double_charge else sp.Rational(vector_dim, 2)
                    )
                    term = sp.expand(poly * p_expr * (t_sym ** (-shift_power)))

                    # Truncate term using _truncate_poly
                    max_power = order_2x if double_charge else sp.Rational(order_2x, 2)
                    term = _truncate_poly(term, t_sym, max_power)
                    res_expr += term

                if (
                    gauge_fix is not False
                    and gauge_fix is not None
                    and not is_branch_eval
                ):
                    fix_multiplier = (1 - t_sym**2) if double_charge else (1 - t_sym)
                    res_expr = sp.expand(res_expr * fix_multiplier)

                # Truncate final result
                max_power = order_2x if double_charge else sp.Rational(order_2x, 2)
                res_expr = _truncate_poly(res_expr, t_sym, max_power)

                return res_expr
            else:
                final_res = np.zeros(order_2x + 1, dtype=object)
                for k, poly in combined_table.items():
                    m = flux_lists[cv_idx][k]

                    if gauge_fix is not False and gauge_fix is not None:
                        if gauge_fix == cv and m[-1] != 0:
                            continue

                    vector_dim_2x = _get_vector_dim_2x(m, cv_alg, cv_N)
                    vector_dim = vector_dim_2x // 2 if half_integer else vector_dim_2x

                    p_dict = prefactor_series_2x(m, order_2x, cv_alg, cv_N)

                    shifted_poly = np.zeros_like(poly)
                    if vector_dim < len(poly):
                        if vector_dim > 0:
                            shifted_poly[:-vector_dim] = poly[vector_dim:]
                        elif vector_dim < 0:
                            shifted_poly[-vector_dim:] = poly[:vector_dim]
                        else:
                            shifted_poly = poly

                    p_arr = np.zeros(order_2x + offset + 201, dtype=np.int64)
                    for e2, c in p_dict.items():
                        if e2 < len(p_arr):
                            p_arr[e2] = c

                    final_poly = np.convolve(shifted_poly, p_arr)[: len(poly)]
                    for e in range(order_2x + 1):
                        if e + offset < len(final_poly):
                            final_res[e] += final_poly[e + offset]

                if (
                    gauge_fix is not False and gauge_fix is not None
                ) and not is_branch_eval:
                    fix_res = np.zeros(order_2x + 1, dtype=np.int64)
                    for e in range(order_2x + 1):
                        if e < 2:
                            fix_res[e] = final_res[e]
                        else:
                            fix_res[e] = final_res[e] - final_res[e - 2]
                    final_res = fix_res

                total_res = final_res

                if as_list:
                    return [int(total_res[i]) for i in range(0, order_2x + 1)]
                import sympy as sp

                t_sym = sp.Symbol("t")
                res_expr = sp.Integer(0)
                for e in range(0, order_2x + 1):
                    if total_res[e] != 0:
                        power = e if double_charge else sp.Rational(e, 2)
                        res_expr += int(total_res[e]) * (t_sym**power)
                return res_expr

    if not refined:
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
                    half_integer,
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
                    half_integer,
                )
        else:
            bits_arr = np.zeros(num_nodes, dtype=np.int32)
            total_bits = 0
            for idx in range(num_nodes):
                nf = num_fluxes[idx]
                b = int(np.ceil(np.log2(nf + 1)))
                bits_arr[idx] = b
                total_bits += b

            if total_bits > 64:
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
                        half_integer,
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
                        half_integer,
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
                    half_integer,
                    max_mem_gb,
                    bits_arr,
                )

    if refined:
        keep_node_flux = gauge_nodes.index(cut_vertex) if cut_vertex is not None else -1
        weight_shifts = np.zeros(num_nodes + 1, dtype=np.int64)
        weight_offsets = np.zeros(num_nodes, dtype=np.int64)
        curr_shift = 0
        for i in range(num_nodes):
            r = ranks[i]
            bits = int(np.ceil(np.log2(2 * r * order + 2)))
            weight_shifts[i] = curr_shift
            weight_offsets[i] = r * order
            curr_shift += bits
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
                    half_integer,
                    keep_node_flux,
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
                    half_integer,
                    keep_node_flux,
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
                    half_integer,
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
                    half_integer,
                )

        import sympy as sp

        all_nodes = sorted(quiver.graph.nodes())
        z_map = {node_idx: sp.Symbol(f"z{node_idx}") for node_idx in all_nodes}
        t_sym = sp.Symbol("t")
        if is_branch_eval:
            kf_size = num_fluxes[keep_node_flux]
            final_poly = np.zeros(kf_size, dtype=object)
            for i in range(kf_size):
                final_poly[i] = sp.Integer(0)
        else:
            final_poly = sp.Integer(0)

        sub_map = {}
        if gauge_fix is not False and gauge_fix is not None:
            node_to_fix = 0
            if isinstance(gauge_fix, int) and not isinstance(gauge_fix, bool):
                if gauge_fix in gauge_nodes:
                    node_to_fix = gauge_nodes.index(gauge_fix)
            else:
                for idx, u_test in enumerate(gauge_nodes):
                    if quiver.graph.nodes[u_test]["data"].rank == 1:
                        node_to_fix = idx
                        break

            node0_idx = gauge_nodes[node_to_fix]
            if quiver.graph.nodes[node0_idx]["data"].algebra == "U":
                r0 = quiver.graph.nodes[node0_idx]["data"].rank
                rhs = 1
                for i in range(num_nodes):
                    if i == node_to_fix:
                        continue
                    u_idx = gauge_nodes[i]
                    if quiver.graph.nodes[u_idx]["data"].algebra != "U":
                        continue
                    ri = quiver.graph.nodes[u_idx]["data"].rank
                    rhs *= z_map[u_idx] ** (ri)
                sub_map[z_map[node0_idx]] = rhs ** sp.Rational(-1, r0)

        for w_key, series in res_dict.items():
            term_weight = sp.Integer(1)
            for i in range(num_nodes):
                if quiver.graph.nodes[gauge_nodes[i]]["data"].algebra != "U":
                    continue
                net_flux = (
                    (w_key >> weight_shifts[i])
                    & ((1 << (weight_shifts[i + 1] - weight_shifts[i])) - 1)
                ) - weight_offsets[i]
                term_weight *= z_map[gauge_nodes[i]] ** int(net_flux)

            if sub_map:
                term_weight = sp.simplify(term_weight.subs(sub_map))

            if (
                gauge_fix is not False and gauge_fix is not None
            ) and not is_branch_eval:
                fix_series = np.zeros_like(series)
                for e in range(order_2x + 1):
                    if e < 2:
                        fix_series[e] = series[e]
                    else:
                        fix_series[e] = series[e] - series[e - 2]
                series = fix_series

            if is_branch_eval:
                for kf_idx in range(num_fluxes[keep_node_flux]):
                    for e in range(0, order_2x + 1):
                        if series[kf_idx, e] != 0:
                            power = e if double_charge else sp.Rational(e, 2)
                            final_poly[kf_idx] += (
                                series[kf_idx, e] * term_weight * (t_sym**power)
                            )
            else:
                for e in range(0, order_2x + 1):
                    if series[e] != 0:
                        power = e if double_charge else sp.Rational(e, 2)
                        final_poly += series[e] * term_weight * (t_sym**power)
        if is_branch_eval:
            kf_size = num_fluxes[keep_node_flux]
            out_keys = np.arange(kf_size, dtype=np.int64)
            return out_keys, final_poly
        return final_poly

    if gauge_fix is not False and gauge_fix is not None:
        fix_res = np.zeros(order_2x + 1, dtype=np.int64)
        for e in range(order_2x + 1):
            if e < 2:
                fix_res[e] = total_res[e]
            else:
                fix_res[e] = total_res[e] - total_res[e - 2]
        total_res = fix_res
        total_res = fix_res

    if as_list:
        return [int(total_res[i]) for i in range(0, order_2x + 1)]

    import sympy as sp

    t_sym = sp.Symbol("t")
    res_expr = sp.Integer(0)
    for e in range(0, order_2x + 1):
        if total_res[e] != 0:
            power = e if double_charge else sp.Rational(e, 2)
            res_expr += int(total_res[e]) * (t_sym**power)
    return res_expr


def hilbert_series_wreathed_coulomb(
    quiver,
    group=None,
    generators=None,
    max_flux=None,
    order=10,
    decoupling_node=None,
    as_list=True,
    max_mem_gb=40,
    dp_width_threshold=5,
    dp_state_threshold=1000000,
    num_cpus=1,
    force_dfs=False,
    refined=False,
    double_charge=False,
):
    """
    Computes the Wreathed Coulomb Branch Hilbert Series of the given quiver theory.

    This function computes the twisted Hilbert series by averaging over the elements of a given
    symmetry group (usually a subgroup of the quiver automorphism group).

    Args:
        quiver (Quiver): The quiver diagram object.
        group (list, optional): The explicit group elements (permutations) to average over.
        generators (list, optional): Group generators to construct the group if not provided.
        max_flux (int, optional): The maximum flux value. Defaults to `order`.
        order (int): The maximum order of the t expansion. Defaults to 10.
        decoupling_node (bool, optional): Whether to apply U(1) gauge fixing. Automatically determined if None.
        as_list (bool): If True, returns a list of coefficients. If False, returns a sympy expression. Defaults to True.
        max_mem_gb (int): Maximum memory in GB allowed for the DP state space. Defaults to 40.
        dp_width_threshold (int): Max dependency width before switching to DFS. Defaults to 5.
        dp_state_threshold (int): Max expected DP states before switching to DFS. Defaults to 1000000.
        num_cpus (int): Number of CPU threads to use for parallel execution. Defaults to 1.
        force_dfs (bool): If True, forces the use of the DFS algorithm. Defaults to False.
        refined (bool): If True, retains global symmetry fugacities. Defaults to False.

    Returns:
        If the quiver is purely unitary:
            List or sympy.Expr: The averaged twisted Coulomb branch Hilbert series.
        If the quiver contains orthosymplectic nodes:
            Tuple: (HS_integer, HS_half_integer).
    """
    import sympy as sp
    from collections import defaultdict
    from mqtools.analysis import get_symmetries, generate_subgroup

    if group is None:
        if generators is None:
            generators = get_symmetries(quiver)
        nodes = list(quiver.graph.nodes())
        group = generate_subgroup(generators, nodes)

    group_elements = group

    if max_flux is None:
        max_flux = order

    has_ortho = False
    for n in quiver.graph.nodes():
        node_data = quiver.graph.nodes[n]["data"]
        if not getattr(node_data, "is_flavor", False):
            alg = getattr(node_data, "algebra", "U")
            if alg in ("SO", "USp"):
                has_ortho = True
                break

    if has_ortho:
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
            refined,
            False,
            double_charge,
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
            refined,
            True,
            double_charge,
        )
        return (hs_int, hs_half)
    else:
        return _average_twisted_hs(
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
            refined,
            False,
            double_charge,
        )


def _average_twisted_hs(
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
    refined,
    half_integer,
    double_charge,
):
    import sympy as sp
    from tqdm import tqdm
    import logging

    user_provided_node = decoupling_node is not None and decoupling_node is not True

    if not user_provided_node:
        from mqtools.hilbert_series.branches.coulomb_sub import get_best_cut_vertex
        decoupling_node = get_best_cut_vertex(quiver)

    if user_provided_node and isinstance(decoupling_node, int) and not isinstance(decoupling_node, bool):
        breaks_symmetry = False
        for g in group_elements:
            for cycle in g:
                if decoupling_node in cycle and len(cycle) > 1:
                    breaks_symmetry = True
                    break
            if breaks_symmetry:
                break

        if breaks_symmetry:
            from mqtools.hilbert_series.branches.coulomb_sub import get_best_cut_vertex
            cv = get_best_cut_vertex(quiver)
            logging.warning(
                f"Decoupling node {decoupling_node} breaks the symmetry of the wreathed group. "
                f"Defaulting to decoupling at the pivotal node {cv}."
            )
            decoupling_node = cv

    total_series = None
    for i_g, g in enumerate(tqdm(group_elements, desc="Evaluating group elements")):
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
            refined,
            half_integer,
            double_charge,
        )
        if total_series is None:
            total_series = res
        else:
            if refined or not as_list:
                total_series += res
            else:
                total_series = [total_series[i] + res[i] for i in range(len(res))]

    # Compute global orbits for fugacity identification
    nodes = list(quiver.graph.nodes())
    global_orbits = []
    visited = set()
    for u in nodes:
        if u not in visited:
            orbit = set([u])
            queue = [u]
            while queue:
                curr = queue.pop(0)
                for g in group_elements:
                    for cycle in g:
                        if curr in cycle:
                            for v in cycle:
                                if v not in orbit:
                                    orbit.add(v)
                                    queue.append(v)
            global_orbits.append(sorted(list(orbit)))
            visited.update(orbit)

    global_z_map = {}
    for orbit in global_orbits:
        rep = min(orbit)
        sym = sp.Symbol(f"z{rep}")
        for u in orbit:
            global_z_map[sp.Symbol(f"z{u}")] = sym

    if refined or not as_list:
        total_series = sp.expand(total_series / len(group_elements))
        if refined:
            total_series = sp.simplify(total_series.subs(global_z_map))
            if decoupling_node is not False:
                # Resolve the residual overall U(1) constraint of the folded theory
                # The constraint is \prod_O z_O^{R_O} = 1 where R_O is the sum of ranks in orbit O
                orbit_ranks = {}
                for orbit in global_orbits:
                    rep = min(orbit)
                    orbit_ranks[sp.Symbol(f"z{rep}")] = sum(
                        quiver.nodes[n].rank for n in orbit
                    )

                if decoupling_node is None or isinstance(decoupling_node, bool):
                    from mqtools.hilbert_series.branches.coulomb_sub import (
                        get_best_cut_vertex,
                    )

                    cv = get_best_cut_vertex(quiver)
                else:
                    cv = decoupling_node

                cv_sym = sp.Symbol(f"z{cv}")
                cv_rep = cv_sym if cv_sym not in global_z_map else global_z_map[cv_sym]

                if cv_rep in orbit_ranks:
                    R_cv = orbit_ranks[cv_rep]
                    # Create the substitution: z_cv_rep = \prod z_i^{-R_i / R_cv}
                    rhs = 1
                    for rep_sym, R_rep in orbit_ranks.items():
                        if rep_sym != cv_rep:
                            rhs *= rep_sym ** sp.Rational(-R_rep, R_cv)


                    total_series = sp.simplify(total_series.subs({cv_rep: rhs}))

        return total_series
    else:
        return [c // len(group_elements) for c in total_series]


def _evaluate_hs_twisted_element(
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
    refined,
    half_integer,
    double_charge,
    is_branch_eval=False,
    cut_cycle_nodes=None,
):
    import sympy as sp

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

    if decoupling_node is None:
        decoupling_node = not has_flavor

    node_to_cycle = {}
    cycles = []

    for cycle in g:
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
            max_flux=max_flux,
            order=order,
            gauge_fix=decoupling_node,
            as_list=as_list,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            dp_width_threshold=dp_width_threshold,
            dp_state_threshold=dp_state_threshold,
            num_cpus=num_cpus,
            force_dfs=force_dfs,
            refined=refined,
            half_integer=half_integer,
        )

    num_cycles = len(cycles)

    import networkx as nx

    cycle_graph = nx.Graph()
    cycle_graph.add_nodes_from(range(num_cycles))
    for u, v in quiver.graph.edges():
        if u in gauge_nodes and v in gauge_nodes:
            cu = node_to_cycle[u]
            cv = node_to_cycle[v]
            if cu != cv:
                cycle_graph.add_edge(cu, cv)

    if num_cycles > 1:
        if is_branch_eval and cut_cycle_nodes is not None:
            source = 0
            for i, C in enumerate(cycles):
                if any(u in cut_cycle_nodes for u in C):
                    source = i
                    break
            dfs_cycles = list(nx.dfs_postorder_nodes(cycle_graph, source=source))
            rcm_order = []
            for c in dfs_cycles:
                rcm_order.append(c)
            for c in range(num_cycles):
                if c not in rcm_order:
                    rcm_order.append(c)
        else:
            rcm_order = list(nx.utils.reverse_cuthill_mckee_ordering(cycle_graph))
        cycles = [cycles[i] for i in rcm_order]
        node_to_cycle = {}
        for i, C in enumerate(cycles):
            for u in C:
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

    flux_lists = []
    for i, C in enumerate(cycles):
        u = C[0]
        rank = quiver.graph.nodes[u]["data"].rank
        algebra = getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
        if half_integer:
            f_list_raw = list(
                itertools.combinations_with_replacement(
                    range(2 * max_flux - 1, -2 * max_flux - 1, -2), rank
                )
            )
        else:
            f_list_raw = list(
                itertools.combinations_with_replacement(
                    range(max_flux, -max_flux - 1, -1), rank
                )
            )

        f_list = []
        for m in f_list_raw:
            if algebra == "U":
                f_list.append(m)
            elif algebra == "USp":
                if m[-1] >= 0:
                    f_list.append(m)
            elif algebra == "SO":
                N = (
                    quiver.graph.nodes[u]["data"].N
                    if hasattr(quiver.graph.nodes[u]["data"], "N")
                    else 2 * rank
                )
                if N % 2 == 1:
                    if m[-1] >= 0:
                        f_list.append(m)
                else:
                    if rank == 1:
                        f_list.append(m)
                    else:
                        if m[-2] >= abs(m[-1]):
                            f_list.append(m)

        cycle_to_fix = -1
        if isinstance(decoupling_node, int) and not isinstance(decoupling_node, bool):
            for idx, C_test in enumerate(cycles):
                if decoupling_node in C_test:
                    cycle_to_fix = idx
                    break
        elif decoupling_node is not False:
            # Pick the pivotal cycle if possible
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
                for idx, C_test in enumerate(cycles):
                    if len(C_test) == 1:
                        u_test = C_test[0]
                        if quiver.graph.nodes[u_test]["data"].rank == 1:
                            cycle_to_fix = idx
                            break
                if cycle_to_fix == -1 and len(cycles) > 0:
                    cycle_to_fix = 0

        if cycle_to_fix != -1 and i == cycle_to_fix and not is_branch_eval:
            f_list = [m for m in f_list if m[-1] == 0]
        flux_lists.append(f_list)

    if num_cycles > 1 and not is_branch_eval and not refined:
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

                # Group branches into orbits under g
                def apply_g(node, sym_g):
                    for c in sym_g:
                        if node in c:
                            idx = c.index(node)
                            return c[(idx + 1) % len(c)]
                    return node

                orbits = []
                processed_branches = set()

                # We need to apply g to cycle indices in the branch (which are sets of c_idx)
                # First, find which nodes are in which cycle
                cycle_to_nodes = {c_idx: cycles[c_idx] for c_idx in range(len(cycles))}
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
                            # Map the first node of the cycle to see where the cycle goes
                            mapped_u = apply_g(cycle_to_nodes[c_idx][0], g)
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
                    # branch_nodes is the union of all nodes in all branches in the orbit
                    branch_nodes = set()
                    for branch in orbit:
                        for c_idx in branch:
                            if c_idx != best_cv_idx:
                                branch_nodes.update(cycles[c_idx])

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
                    for c in g:
                        sub_c = [u for u in c if u in b_nodes]
                        if len(sub_c) > 0:
                            sub_g.append(tuple(sub_c))
                    sub_g = tuple(sub_g)

                    branch_keys, branch_vals = _evaluate_hs_twisted_element(
                        branch_quiver,
                        sub_g,
                        max_flux,
                        order,
                        decoupling_node,
                        as_list=False,
                        max_mem_gb=max_mem_gb,
                        dp_width_threshold=dp_width_threshold,
                        dp_state_threshold=dp_state_threshold,
                        num_cpus=num_cpus,
                        force_dfs=force_dfs,
                        refined=refined,
                        half_integer=half_integer,
                        double_charge=double_charge,
                        is_branch_eval=True,
                        cut_cycle_nodes=cut_nodes,
                    )
                    try:
                        idx_0 = 0
                    except StopIteration:
                        idx_0 = 0

                    if combined_table is None:
                        combined_table = {
                            k: v for k, v in zip(branch_keys, branch_vals)
                        }
                    else:
                        new_table = {}
                        arr_size = branch_vals.shape[1]
                        for i_k, k in enumerate(branch_keys):
                            if k in combined_table:
                                new_table[k] = np.convolve(
                                    combined_table[k], branch_vals[i_k]
                                )[offset : offset + arr_size]
                        combined_table = new_table

                B = len(orbits)
                final_res = np.zeros(order_2x + 1, dtype=object)
                cv_alg = getattr(
                    quiver.graph.nodes[cycles[best_cv_idx][0]]["data"], "algebra", "U"
                )
                cv_rank = quiver.graph.nodes[cycles[best_cv_idx][0]]["data"].rank
                cv_N = (
                    getattr(
                        quiver.graph.nodes[cycles[best_cv_idx][0]]["data"],
                        "N",
                        2 * cv_rank,
                    )
                    if cv_alg == "SO"
                    else None
                )
                L = len(cycles[best_cv_idx])

                # We also need the cut cycle's internal weight to adjust the dimension
                internal_w = 0
                for u in cycles[best_cv_idx]:
                    for v in quiver.graph.neighbors(u):
                        if v in cycles[best_cv_idx] and u < v:
                            internal_w += quiver.graph.edges[u, v].get("weight", 1)

                edge_t_val = 1 if cv_alg in ("SO", "USp") else 0

                fl = flux_lists[best_cv_idx]
                fl_tuples = [tuple(m) for m in fl]

                for k_tuple, poly in combined_table.items():
                    if k_tuple not in fl_tuples:
                        continue
                    k = fl_tuples.index(k_tuple)
                    m = fl[k]

                    if decoupling_node is not False and decoupling_node is not None:
                        if m[-1] != 0:
                            continue

                    int_edge_dim = 0
                    if internal_w > 0:
                        for a in range(cv_rank):
                            for b in range(cv_rank):
                                v1 = m[a] - m[b]
                                int_edge_dim += abs(v1)
                                if edge_t_val == 1:
                                    v2 = m[a] + m[b]
                                    int_edge_dim += abs(v2)
                        int_edge_dim *= internal_w

                    from mqtools.hilbert_series.branches.coulomb_sub import (
                        _get_vector_dim_2x,
                    )

                    vector_dim_2x = _get_vector_dim_2x(m, cv_alg, cv_N)

                    delta_2x = -(B - 1) * int_edge_dim - L * vector_dim_2x
                    delta = delta_2x // 2 if half_integer else delta_2x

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

                    p_dict = prefactor_series_2x(m, order_2x, cv_alg, cv_N)
                    p_scaled = {}
                    for e_pow, c_coeff in p_dict.items():
                        if e_pow * L <= order_2x:
                            p_scaled[e_pow * L] = c_coeff

                    cut_w = 0
                    g_map = {}
                    for cycle in g:
                        for idx_g in range(len(cycle)):
                            g_map[cycle[idx_g]] = cycle[(idx_g + 1) % len(cycle)]
                    for u in cycles[best_cv_idx]:
                        for v in quiver.graph.neighbors(u):
                            if v in gauge_nodes and u < v:
                                w = quiver.graph.edges[u, v].get("weight", 1)
                                if g_map.get(u, u) == v and g_map.get(v, v) == u:
                                    cut_w += w

                    if cut_w > 0 and (cut_w * sum(m)) % 2 != 0:
                        for e_pow in p_scaled:
                            p_scaled[e_pow] = -p_scaled[e_pow]

                    for e_pow, c_coeff in p_scaled.items():
                        for i_term in range(order_2x + 1):
                            idx = i_term + offset - e_pow
                            if 0 <= idx < len(shifted_poly):
                                final_res[i_term] += c_coeff * shifted_poly[idx]

                if decoupling_node is not False and decoupling_node is not None:
                    fix_res = np.zeros(order_2x + 1, dtype=np.int64)
                    for e in range(order_2x + 1):
                        if e < 2:
                            fix_res[e] = final_res[e]
                        else:
                            fix_res[e] = final_res[e] - final_res[e - 2]
                    final_res = fix_res

                if as_list:
                    res_final = []
                    for e in range(0, order_2x + 1, 2):
                        res_final.append(final_res[e])
                    return res_final
                else:
                    t = sp.Symbol("t")
                    ans = 0
                    for e in range(order_2x + 1):
                        if final_res[e] != 0:
                            power = e if double_charge else sp.Rational(e, 2)
                            ans += final_res[e] * (t**power)
                    return ans

    max_fluxes_per_node = max(len(fl) for fl in flux_lists) if flux_lists else 0
    max_rank = max(len(fl[0]) for fl in flux_lists) if flux_lists else 0

    offset = max(200, 10 * order)
    ranks = np.zeros(num_cycles, dtype=np.int32)
    num_fluxes = np.zeros(num_cycles, dtype=np.int32)
    flux_arr = np.zeros((num_cycles, max_fluxes_per_node, max_rank), dtype=np.int32)
    dim2_arr = np.full((num_cycles, max_fluxes_per_node), 999999, dtype=np.int32)
    COEFF_SIZE = order_2x + offset + 201
    coeff_arr = np.zeros((num_cycles, max_fluxes_per_node, COEFF_SIZE), dtype=np.int64)
    cycle_lengths = np.zeros(num_cycles, dtype=np.int64)

    cut_weights = np.zeros(num_cycles, dtype=np.int32)

    g_map = {}
    for cycle in g:
        for idx in range(len(cycle)):
            g_map[cycle[idx]] = cycle[(idx + 1) % len(cycle)]

    for u in gauge_nodes:
        if u not in g_map:
            g_map[u] = u

    for u in gauge_nodes:
        for v in quiver.graph.neighbors(u):
            if v in gauge_nodes and u < v:
                w = quiver.graph.edges[u, v].get("weight", 1)
                c_u = node_to_cycle[u]
                if g_map[u] == v and g_map[v] == u:
                    cut_weights[c_u] += w

    for i, C in enumerate(cycles):
        u_rep = C[0]
        L = len(C)
        cycle_lengths[i] = L
        ranks[i] = quiver.graph.nodes[u_rep]["data"].rank
        fl = flux_lists[i]
        num_fluxes[i] = len(fl)

        internal_w = 0
        for u in C:
            for v in quiver.graph.neighbors(u):
                if v in C and u < v:
                    internal_w += quiver.graph.edges[u, v].get("weight", 1)

        for f_idx, m in enumerate(fl):
            flux_arr[i, f_idx, : len(m)] = m

            d2_base = sum(local_monopole_dim_2x(quiver, u, m, flavor_map) for u in C)

            alg = getattr(quiver.graph.nodes[u_rep]["data"], "algebra", "U")
            edge_t_val = 1 if alg in ("SO", "USp") else 0
            int_edge_dim = 0
            if internal_w > 0:
                rank_rep = ranks[i]
                for a in range(rank_rep):
                    for b in range(rank_rep):
                        v1 = m[a] - m[b]
                        int_edge_dim += abs(v1)
                        if edge_t_val == 1:
                            v2 = m[a] + m[b]
                            int_edge_dim += abs(v2)
                int_edge_dim *= internal_w

            d2_l = d2_base + int_edge_dim

            if is_branch_eval and set(C) == set(cut_cycle_nodes):
                from mqtools.hilbert_series.branches.coulomb_sub import (
                    _get_vector_dim_2x,
                )

                N_u = (
                    getattr(quiver.graph.nodes[u_rep]["data"], "N", 2 * ranks[i])
                    if alg == "SO"
                    else None
                )
                vector_dim_2x = _get_vector_dim_2x(m, alg, N_u)
                d2_l += L * vector_dim_2x

            if half_integer:
                d2_l = d2_l // 2
            dim2_arr[i, f_idx] = d2_l

            if d2_l <= order_2x:
                if is_branch_eval and set(C) == set(cut_cycle_nodes):
                    p_scaled = {0: 1}
                else:
                    N_u = (
                        getattr(quiver.graph.nodes[u_rep]["data"], "N", 2 * ranks[i])
                        if alg == "SO"
                        else None
                    )
                    p_dict = prefactor_series_2x(m, order_2x - d2_l, alg, N_u)

                    p_scaled = {}
                    for e, c in p_dict.items():
                        if e * L <= order_2x - d2_l:
                            p_scaled[e * L] = c

                if cut_weights[i] > 0:
                    if (cut_weights[i] * sum(m)) % 2 != 0:
                        for e in p_scaled:
                            p_scaled[e] = -p_scaled[e]

                for e2, c in p_scaled.items():
                    if e2 < COEFF_SIZE:
                        coeff_arr[i, f_idx, e2] = c

    edge_u, edge_v, edge_w, edge_t = [], [], [], []
    for i, C_i in enumerate(cycles):
        for j, C_j in enumerate(cycles):
            if i < j:
                weight = 0
                for u in C_i:
                    for v in C_j:
                        if quiver.graph.has_edge(u, v):
                            weight += quiver.graph.edges[u, v].get("weight", 1)
                if weight > 0:
                    edge_u.append(i)
                    edge_v.append(j)
                    edge_w.append(weight)
                    u_rep = C_i[0]
                    v_rep = C_j[0]
                    alg_u = getattr(quiver.graph.nodes[u_rep]["data"], "algebra", "U")
                    alg_v = getattr(quiver.graph.nodes[v_rep]["data"], "algebra", "U")
                    is_ortho_edge = (
                        1 if (alg_u in ("SO", "USp") or alg_v in ("SO", "USp")) else 0
                    )
                    edge_t.append(is_ortho_edge)

    edge_u = np.array(edge_u, dtype=np.int32)
    edge_v = np.array(edge_v, dtype=np.int32)
    edge_w = np.array(edge_w, dtype=np.int32)
    edge_t = np.array(edge_t, dtype=np.int32)

    if num_cycles == 0:
        if refined:
            return sp.Integer(1)
        else:
            res = [0] * (order + 1)
            res[0] = 1
            return res

    bits_arr = np.zeros(num_cycles, dtype=np.int32)
    total_bits = 0
    for idx in range(num_cycles):
        nf = num_fluxes[idx]
        b = int(np.ceil(np.log2(nf + 1)))
        bits_arr[idx] = b
        total_bits += b

    if total_bits > 64:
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
                half_integer,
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
                half_integer,
            )
    else:
        if is_branch_eval:
            keep_idx = -1
            for idx_c, C in enumerate(cycles):
                if set(C) == set(cut_cycle_nodes):
                    keep_idx = idx_c
                    break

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
                half_integer,
                max_mem_gb,
                bits_arr,
                keep_node_flux=keep_idx,
            )
            fl_keep = flux_lists[keep_idx]
            valid_keys_tuples = [tuple(fl_keep[k]) for k in valid_keys]
            return valid_keys_tuples, valid_arrays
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
                half_integer,
                max_mem_gb,
                bits_arr,
            )

    if refined:
        weight_shifts = np.zeros(num_cycles + 1, dtype=np.int64)
        weight_offsets = np.zeros(num_cycles, dtype=np.int64)
        curr_shift = 0
        for i in range(num_cycles):
            r = ranks[i]
            bits = int(np.ceil(np.log2(2 * r * max_flux * cycle_lengths[i] + 2)))
            weight_shifts[i] = curr_shift
            weight_offsets[i] = r * max_flux * cycle_lengths[i]
            curr_shift += bits
        weight_shifts[num_cycles] = curr_shift

        if curr_shift > 64:
            raise ValueError("Refined HS weight packing exceeds 64 bits")

        if num_cpus > 1:
            import numba

            numba.set_num_threads(num_cpus)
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
                half_integer,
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
                half_integer,
            )

        all_nodes = sorted(quiver.graph.nodes())
        z_map = {}
        for C in cycles:
            rep_node = min(C)
            sym = sp.Symbol(f"z{rep_node}")
            for u in C:
                z_map[u] = sym
        t_sym = sp.Symbol("t")
        if is_branch_eval:
            kf_size = num_fluxes[keep_node_flux]
            final_poly = np.zeros(kf_size, dtype=object)
            for i in range(kf_size):
                final_poly[i] = sp.Integer(0)
        else:
            final_poly = sp.Integer(0)

        sub_map = {}
        if decoupling_node is not False and decoupling_node is not None:
            cycle_to_fix = 0
            if isinstance(decoupling_node, int) and not isinstance(
                decoupling_node, bool
            ):
                for idx, C_test in enumerate(cycles):
                    if decoupling_node in C_test:
                        cycle_to_fix = idx
                        break
            else:
                for idx, C_test in enumerate(cycles):
                    if len(C_test) == 1:
                        u_test = C_test[0]
                        if quiver.graph.nodes[u_test]["data"].rank == 1:
                            cycle_to_fix = idx
                            break

            node0_idx = cycles[cycle_to_fix][0]
            # Ensure the decoupled cycle has a U node
            has_u = any(
                quiver.graph.nodes[u]["data"].algebra == "U"
                for u in cycles[cycle_to_fix]
            )
            if has_u:
                r0_total = sum(
                    quiver.graph.nodes[u]["data"].rank for u in cycles[cycle_to_fix]
                )
                rhs = 1
                for i in range(num_cycles):
                    if i == cycle_to_fix:
                        continue
                    # Only U nodes contribute to topological fugacity
                    ri_total = sum(
                        quiver.graph.nodes[u]["data"].rank
                        for u in cycles[i]
                        if quiver.graph.nodes[u]["data"].algebra == "U"
                    )
                    if ri_total > 0:
                        rhs *= z_map[cycles[i][0]] ** (ri_total)
                sub_map[z_map[node0_idx]] = rhs ** sp.Rational(-1, r0_total)

        for packed_w, series in res_dict.items():
            term_z = sp.Integer(1)
            for i in range(num_cycles):
                net_flux = (packed_w >> weight_shifts[i]) & (
                    (1 << (weight_shifts[i + 1] - weight_shifts[i])) - 1
                )
                net_flux -= weight_offsets[i]
                if net_flux != 0:
                    for u in cycles[i]:
                        if quiver.graph.nodes[u]["data"].algebra == "U":
                            term_z *= z_map[u] ** int(net_flux)

            if decoupling_node is not False and decoupling_node is not None:
                term_z = sp.simplify(term_z.subs(sub_map))
                fix_series = np.zeros(order_2x + 1, dtype=np.int64)
                for e in range(order_2x + 1):
                    if e < 2:
                        fix_series[e] = series[e]
                    else:
                        fix_series[e] = series[e] - series[e - 2]
                series = fix_series

            if is_branch_eval:
                for kf_idx in range(num_fluxes[keep_node_flux]):
                    for e in range(0, order_2x + 1):
                        if series[kf_idx, e] != 0:
                            power = e if double_charge else sp.Rational(e, 2)
                            final_poly[kf_idx] += (
                                series[kf_idx, e] * term_z * (t_sym**power)
                            )
            else:
                for e in range(0, order_2x + 1):
                    c = series[e]
                    if c != 0:
                        power = e if double_charge else sp.Rational(e, 2)
                        final_poly += c * term_z * (t_sym**power)

        if is_branch_eval:
            kf_size = num_fluxes[keep_node_flux]
            out_keys = np.arange(kf_size, dtype=np.int64)
            return out_keys, final_poly
        return final_poly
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
            return [int(total_res[e]) for e in range(0, order_2x + 1)]
        else:
            t_sym = sp.Symbol("t")
            poly = sp.Integer(0)
            for e in range(0, order_2x + 1):
                c = total_res[e]
                if c != 0:
                    power = e if double_charge else sp.Rational(e, 2)
                    poly += c * (t_sym**power)
            return poly
