"""Isomorph-free enumeration of connected multigraphs and unitary quivers.

Implements McKay canonical vertex augmentation with 1-WL partition refinement
and automorphism-pruned backtracking to enumerate non-isomorphic connected
edge-weighted multigraphs and 3d N=4 unitary quivers for arbitrary vertex
counts `n_nodes` without relying on static graph atlases or external C
binaries.
"""

from __future__ import annotations

import html
from collections.abc import Generator
from pathlib import Path
from typing import Any

import networkx as nx
import numba
import numpy as np

from ..core import QuiverNode
from ..quiver import Quiver


# Materialize exact automorphism groups up to order 4096 for fast orbit
# pruning; above order 4096 (e.g., large stars or complete multigraphs), fall
# back to canonical 1-WL / individualization-refinement certificates so memory
# stays bounded rather than enumerating all |Aut(G)| permutations.
_MAX_EXACT_GROUP_ORDER = 4096


@numba.njit(cache=True)
def _find_non_cut_mask_nb(adj: np.ndarray, k: int) -> np.ndarray:
    """Identify non-articulation vertices of a connected graph on `k` nodes.

    Args:
        adj (np.ndarray): Symmetric `(k, k)` `int32` edge-weight matrix.
        k (int): Number of vertices (`k >= 1`).

    Returns:
        np.ndarray: Boolean mask of length `k` where `True` marks vertices
        whose removal leaves the remaining `k - 1` vertices connected.
    """
    non_cut = np.ones(k, dtype=np.bool_)
    if k <= 2:
        return non_cut

    disc = np.full(k, -1, dtype=np.int32)
    low = np.full(k, -1, dtype=np.int32)
    parent = np.full(k, -1, dtype=np.int32)
    next_nb = np.zeros(k, dtype=np.int32)
    stack = np.empty(k, dtype=np.int32)

    timer = 0
    disc[0] = 0
    low[0] = 0
    timer = 1
    stack[0] = 0
    sp_top = 1
    root_children = 0

    while sp_top > 0:
        u = stack[sp_top - 1]
        advanced = False
        for v in range(next_nb[u], k):
            if adj[u, v] == 0:
                continue
            if disc[v] == -1:
                next_nb[u] = v + 1
                parent[v] = u
                if u == 0:
                    root_children += 1
                disc[v] = timer
                low[v] = timer
                timer += 1
                stack[sp_top] = v
                sp_top += 1
                advanced = True
                break
            if v != parent[u] and disc[v] < low[u]:
                low[u] = disc[v]
        if not advanced:
            next_nb[u] = k
            sp_top -= 1
            p = parent[u]
            if p != -1:
                if low[u] < low[p]:
                    low[p] = low[u]
                if p != 0 and low[u] >= disc[p]:
                    non_cut[p] = False

    if root_children >= 2:
        non_cut[0] = False
    return non_cut


@numba.njit(cache=True)
def _refine_colors_nb(
    adj: np.ndarray, colors_in: np.ndarray, k: int
) -> tuple[np.ndarray, int]:
    """Run deterministic lexicographic 1-WL color refinement on `(adj, colors)`.

    Args:
        adj (np.ndarray): Symmetric `(k, k)` `int32` edge-weight matrix.
        colors_in (np.ndarray): Initial integer vertex colors of length `k`.
        k (int): Number of vertices.

    Returns:
        tuple[np.ndarray, int]: Canonical refined `int32` color array in
        `0 .. num_colors - 1` and the total number of distinct colors.
    """
    colors_init = np.empty(k, dtype=np.int64)
    for i in range(k):
        colors_init[i] = colors_in[i]

    # Compress initial colors into contiguous 0 .. c - 1 deterministically
    order = np.arange(k, dtype=np.int32)
    for i in range(1, k):
        v = order[i]
        cv = colors_init[v]
        j = i - 1
        while j >= 0 and colors_init[order[j]] > cv:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = v

    new_c = np.empty(k, dtype=np.int32)
    num_colors = 0
    for idx in range(k):
        u = order[idx]
        if idx > 0 and colors_init[u] != colors_init[order[idx - 1]]:
            num_colors += 1
        new_c[u] = num_colors
    num_colors += 1
    colors = new_c

    if num_colors == k:
        return colors, num_colors

    # Signature row per vertex: [cur_color, deg, sorted (weight << 32 | nb_col)]
    # where high 32 bits store positive `int32` edge multiplicity `w` and low
    # 32 bits store refined vertex color `colors[v]` in `0 .. k - 1`.
    sig = np.zeros((k, k + 2), dtype=np.int64)
    row_buf = np.empty(k, dtype=np.int64)

    while True:
        for u in range(k):
            sig[u, 0] = colors[u]
            cnt = 0
            for v in range(k):
                w = int(adj[u, v])
                if w > 0:
                    val = (np.int64(w) << 32) | np.int64(colors[v])
                    pos = cnt - 1
                    while pos >= 0 and row_buf[pos] > val:
                        row_buf[pos + 1] = row_buf[pos]
                        pos -= 1
                    row_buf[pos + 1] = val
                    cnt += 1
            sig[u, 1] = cnt
            for idx in range(cnt):
                sig[u, 2 + idx] = row_buf[idx]
            for idx in range(cnt, k):
                sig[u, 2 + idx] = -1

        for i in range(1, k):
            v = order[i]
            j = i - 1
            while j >= 0:
                u_prev = order[j]
                gt = False
                for col in range(k + 2):
                    if sig[u_prev, col] != sig[v, col]:
                        gt = sig[u_prev, col] > sig[v, col]
                        break
                if gt:
                    order[j + 1] = u_prev
                    j -= 1
                else:
                    break
            order[j + 1] = v

        next_colors = np.empty(k, dtype=np.int32)
        next_num = 0
        for idx in range(k):
            u = order[idx]
            if idx > 0:
                u_prev = order[idx - 1]
                diff = False
                for col in range(k + 2):
                    if sig[u, col] != sig[u_prev, col]:
                        diff = True
                        break
                if diff:
                    next_num += 1
            next_colors[u] = next_num
        next_num += 1
        colors = next_colors
        if next_num in (num_colors, k):
            num_colors = next_num
            break
        num_colors = next_num

    return colors, num_colors


@numba.njit(cache=True)
def _wl1_uncolored_nb(adj: np.ndarray, k: int) -> tuple[np.ndarray, int]:
    """Compute canonical 1-WL colors starting from degree/weight invariants.

    Args:
        adj (np.ndarray): Symmetric `(k, k)` `int32` edge-weight matrix.
        k (int): Number of vertices.

    Returns:
        tuple[np.ndarray, int]: Canonical 1-WL color array and distinct count.
    """
    init = np.empty(k, dtype=np.int64)
    for u in range(k):
        deg = 0
        wdeg = 0
        for v in range(k):
            w = int(adj[u, v])
            if w > 0:
                deg += 1
                wdeg += w
        # Pack simple degree `deg` in high 32 bits and weighted degree `wdeg`
        # in low 32 bits (`int64`) before `_refine_colors_nb` compresses them
        # into `0 .. num_colors - 1`, avoiding collisions when `wdeg >= 4096`.
        init[u] = (np.int64(deg) << 32) | np.int64(wdeg)
    return _refine_colors_nb(adj, init, k)


@numba.njit(cache=True)
def _compare_canon_perm_nb(
    adj: np.ndarray,
    perm_a: np.ndarray,
    col_a: np.ndarray,
    perm_b: np.ndarray,
    col_b: np.ndarray,
    k: int,
) -> int:
    """Compare two discrete leaf orderings lexicographically on `(col, adj)`.

    Args:
        adj (np.ndarray): Symmetric `(k, k)` `int32` edge-weight matrix.
        perm_a (np.ndarray): First canonical-to-original vertex map.
        col_a (np.ndarray): Vertex base colors ordered by `perm_a`.
        perm_b (np.ndarray): Second canonical-to-original vertex map.
        col_b (np.ndarray): Vertex base colors ordered by `perm_b`.
        k (int): Number of vertices.

    Returns:
        int: `-1` if `a < b`, `1` if `a > b`, `0` if identical.
    """
    for i in range(k):
        if col_a[i] != col_b[i]:
            return -1 if col_a[i] < col_b[i] else 1
    for i in range(k):
        ui = perm_a[i]
        vi = perm_b[i]
        for j in range(i + 1, k):
            wa = adj[ui, perm_a[j]]
            wb = adj[vi, perm_b[j]]
            if wa != wb:
                return -1 if wa < wb else 1
    return 0


@numba.njit(cache=True)
def _canonicalize_and_aut_colored_nb(
    adj: np.ndarray, base_colors: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute canonical ordering and automorphisms of `(adj, colors)`.

    Uses iterative individualization-refinement with McKay automorphism orbit
    pruning so even complete or star graphs visit `O(k)` leaves rather than
    `k!`.

    Args:
        adj (np.ndarray): Symmetric `(k, k)` `int32` edge-weight matrix.
        base_colors (np.ndarray): Initial integer vertex colors of length `k`.
        k (int): Number of vertices.

    Returns:
        tuple[np.ndarray, np.ndarray, int]: Tuple `(best_order, gens, n_gens)`
        where `best_order` has length `k` (`canon_pos -> orig_vertex`) and
        `gens[:n_gens]` holds automorphism permutations `pi` (`orig -> orig`).
    """
    colors0, num_c0 = _refine_colors_nb(adj, base_colors, k)
    # Schreier--Sims coset bound: along a stabilizer chain of depth `d` in
    # `0 .. k - 1`, a target cell of size `<= k - d` yields at most `k - 1 - d`
    # non-identity coset generators, summing to `k * (k - 1) // 2` (+4 headroom,
    # minimum 16 slots for small `k`).
    max_gens = max(16, k * (k - 1) // 2 + 4)
    gens = np.empty((max_gens, k), dtype=np.int32)
    n_gens = 0

    if num_c0 == k:
        best_order = np.empty(k, dtype=np.int32)
        for u in range(k):
            best_order[colors0[u]] = u
        return best_order, gens, 0

    # Iterative DFS stack over depth 0 .. k - 1
    stack_colors = np.empty((k + 1, k), dtype=np.int32)
    stack_cells = np.empty((k + 1, k), dtype=np.int32)
    stack_cell_len = np.zeros(k + 1, dtype=np.int32)
    stack_idx = np.zeros(k + 1, dtype=np.int32)
    cur_prefix = np.full(k + 1, -1, dtype=np.int32)
    best_prefix = np.full(k + 1, -1, dtype=np.int32)
    best_prefix_len = 0

    for u in range(k):
        stack_colors[0, u] = colors0[u]

    # Select smallest non-singleton color cell at depth 0
    counts = np.zeros(k, dtype=np.int32)
    for u in range(k):
        counts[colors0[u]] += 1
    best_cell_c = -1
    best_cell_sz = k + 1
    for c_val in range(num_c0):
        sz = counts[c_val]
        if 2 <= sz < best_cell_sz:
            best_cell_sz = sz
            best_cell_c = c_val
    pos0 = 0
    for u in range(k):
        if colors0[u] == best_cell_c:
            stack_cells[0, pos0] = u
            pos0 += 1
    stack_cell_len[0] = pos0
    stack_idx[0] = 0

    best_order = np.empty(k, dtype=np.int32)
    best_col = np.empty(k, dtype=np.int32)
    leaf_order = np.empty(k, dtype=np.int32)
    leaf_col = np.empty(k, dtype=np.int32)
    has_best = False

    orbit_vis = np.zeros(k, dtype=np.bool_)
    orbit_q = np.empty(k, dtype=np.int32)
    indiv_in = np.empty(k, dtype=np.int32)

    depth = 0
    while depth >= 0:
        idx_d = stack_idx[depth]
        clen_d = stack_cell_len[depth]
        if idx_d >= clen_d:
            depth -= 1
            continue

        v_choice = stack_cells[depth, idx_d]
        stack_idx[depth] = idx_d + 1

        # Orbit pruning: check if v_choice lies in the orbit of an earlier
        # explored sibling at `depth` under discovered prefix-fixing gens
        if idx_d > 0 and n_gens > 0:
            for u in range(k):
                orbit_vis[u] = False
            orbit_vis[v_choice] = True
            orbit_q[0] = v_choice
            q_head = 0
            q_tail = 1
            pruned = False
            while q_head < q_tail and not pruned:
                curr_v = orbit_q[q_head]
                q_head += 1
                for g_i in range(n_gens):
                    fixes_prefix = True
                    for p_i in range(depth):
                        pv = cur_prefix[p_i]
                        if gens[g_i, pv] != pv:
                            fixes_prefix = False
                            break
                    if not fixes_prefix:
                        continue
                    # Apply both g and g^{-1} by scanning forward/backward
                    img = gens[g_i, curr_v]
                    if not orbit_vis[img]:
                        orbit_vis[img] = True
                        orbit_q[q_tail] = img
                        q_tail += 1
                    for pre_u in range(k):
                        if gens[g_i, pre_u] == curr_v and not orbit_vis[pre_u]:
                            orbit_vis[pre_u] = True
                            orbit_q[q_tail] = pre_u
                            q_tail += 1
                for prev_idx in range(idx_d):
                    if orbit_vis[stack_cells[depth, prev_idx]]:
                        pruned = True
                        break
            if pruned:
                continue

        cur_prefix[depth] = v_choice
        c_split = stack_colors[depth, v_choice]
        for u in range(k):
            cu = stack_colors[depth, u]
            if u == v_choice or cu < c_split:
                indiv_in[u] = cu * 2
            else:
                indiv_in[u] = cu * 2 + 1

        ref_c, ref_num = _refine_colors_nb(adj, indiv_in, k)
        if ref_num == k:
            for u in range(k):
                p_u = ref_c[u]
                leaf_order[p_u] = u
                leaf_col[p_u] = base_colors[u]

            if not has_best:
                has_best = True
                for i in range(k):
                    best_order[i] = leaf_order[i]
                    best_col[i] = leaf_col[i]
                best_prefix_len = depth + 1
                for p_i in range(depth + 1):
                    best_prefix[p_i] = cur_prefix[p_i]
            else:
                cmp = _compare_canon_perm_nb(
                    adj, leaf_order, leaf_col, best_order, best_col, k
                )
                if cmp < 0:
                    for i in range(k):
                        best_order[i] = leaf_order[i]
                        best_col[i] = leaf_col[i]
                    best_prefix_len = depth + 1
                    for p_i in range(depth + 1):
                        best_prefix[p_i] = cur_prefix[p_i]
                elif cmp == 0:
                    if n_gens < max_gens:
                        is_id = True
                        for a in range(k):
                            u_src = best_order[a]
                            u_dst = leaf_order[a]
                            gens[n_gens, u_src] = u_dst
                            if u_src != u_dst:
                                is_id = False
                        if not is_id:
                            n_gens += 1
                    # Jump back to shallowest divergence from best_prefix
                    lim_p = (
                        depth + 1
                        if (depth + 1) < best_prefix_len
                        else best_prefix_len
                    )
                    jump_d = -1
                    for p_i in range(lim_p):
                        if cur_prefix[p_i] != best_prefix[p_i]:
                            jump_d = p_i
                            break
                    if jump_d != -1 and jump_d <= depth:
                        depth = jump_d
        else:
            next_d = depth + 1
            for u in range(k):
                stack_colors[next_d, u] = ref_c[u]
            for c_val in range(k):
                counts[c_val] = 0
            for u in range(k):
                counts[ref_c[u]] += 1
            best_cell_c = -1
            best_cell_sz = k + 1
            for c_val in range(ref_num):
                sz = counts[c_val]
                if 2 <= sz < best_cell_sz:
                    best_cell_sz = sz
                    best_cell_c = c_val
            pos_n = 0
            for u in range(k):
                if ref_c[u] == best_cell_c:
                    stack_cells[next_d, pos_n] = u
                    pos_n += 1
            stack_cell_len[next_d] = pos_n
            stack_idx[next_d] = 0
            depth = next_d

    return best_order, gens, n_gens


@numba.njit(cache=True)
def _compute_twin_prev_nb(adj: np.ndarray, k: int) -> np.ndarray:
    """For each vertex `u`, find its immediate predecessor twin `p < u` or `-1`.

    Two vertices `p < u` are structural twins in `adj` if for every
    `x not in {p, u}`, `adj[p, x] == adj[u, x]`. Swapping `(p, u)` is then an
    automorphism of `adj` regardless of `adj[p, u]`.

    Args:
        adj (np.ndarray): Symmetric `(k, k)` `int32` edge-weight matrix.
        k (int): Number of vertices.

    Returns:
        np.ndarray: `int32` array `twin_prev` of length `k` (`-1` if none).
    """
    twin_prev = np.full(k, -1, dtype=np.int32)
    for u in range(1, k):
        for p in range(u - 1, -1, -1):
            is_twin = True
            for x in range(k):
                if x != u and x != p and adj[u, x] != adj[p, x]:
                    is_twin = False
                    break
            if is_twin:
                twin_prev[u] = p
                break
    return twin_prev


@numba.njit(cache=True)
def _close_group_bounded_nb(
    gens: np.ndarray, n_gens: int, k: int, max_order: int
) -> tuple[np.ndarray, int, bool]:
    """Close a permutation group generated by `gens[:n_gens]` up to `max_order`.

    Args:
        gens (np.ndarray): Generator array of shape `(max_gens, k)`.
        n_gens (int): Number of active generators.
        k (int): Degree of permutations.
        max_order (int): Maximum group elements before aborting closure.

    Returns:
        tuple[np.ndarray, int, bool]: `(elements, count, exact)` where `exact`
        is `True` if closure finished within `max_order`.
    """
    elems = np.empty((max_order, k), dtype=np.int32)
    for i in range(k):
        elems[0, i] = i
    if n_gens == 0:
        return elems, 1, True

    count = 1
    head = 0
    cand = np.empty(k, dtype=np.int32)

    while head < count:
        for g_i in range(n_gens):
            for i in range(k):
                cand[i] = gens[g_i, elems[head, i]]
            exists = False
            for e_i in range(count):
                same = True
                for i in range(k):
                    if elems[e_i, i] != cand[i]:
                        same = False
                        break
                if same:
                    exists = True
                    break
            if not exists:
                if count >= max_order:
                    return elems, count, False
                for i in range(k):
                    elems[count, i] = cand[i]
                count += 1
        head += 1

    return elems, count, True


@numba.njit(cache=True)
def _is_orbit_minimal_vec_nb(
    vec: np.ndarray,
    elems: np.ndarray,
    n_elems: int,
    k: int,
) -> bool:
    """Check `vec <= vec[g]` lexicographically for all `g in elems[1:n_elems]`.

    Args:
        vec (np.ndarray): Integer code vector of length `k`.
        elems (np.ndarray): Closed permutation group array `(n_elems, k)`.
        n_elems (int): Group order.
        k (int): Vector length.

    Returns:
        bool: `True` if `vec` is lexicographically minimal across its orbit.
    """
    for e_i in range(1, n_elems):
        for idx in range(k):
            v_orig = vec[idx]
            v_perm = vec[elems[e_i, idx]]
            if v_orig != v_perm:
                if v_perm < v_orig:
                    return False
                break
    return True


@numba.njit(cache=True)
def _is_in_canonical_orbit_nb(
    adj: np.ndarray, k: int
) -> tuple[bool, np.ndarray, int]:
    """Test whether vertex `k - 1` belongs to the canonical removable orbit.

    Args:
        adj (np.ndarray): Symmetric `(k, k)` `int32` edge-weight matrix of a
            connected multigraph whose first `k - 1` vertices also induce a
            connected subgraph.
        k (int): Number of vertices (`k >= 2`).

    Returns:
        tuple[bool, np.ndarray, int]: `(accepted, gens, n_gens)` where `gens`
        holds generators of `Aut(adj)` when `accepted` is `True`.
    """
    non_cut = _find_non_cut_mask_nb(adj, k)
    colors, num_c = _wl1_uncolored_nb(adj, k)

    min_nc_color = k + 1
    for u in range(k):
        if non_cut[u] and colors[u] < min_nc_color:
            min_nc_color = colors[u]

    empty_gens = np.empty((1, k), dtype=np.int32)
    if colors[k - 1] != min_nc_color:
        return False, empty_gens, 0

    if num_c == k:
        return True, empty_gens, 0

    zero_base = np.zeros(k, dtype=np.int32)
    best_order, gens, n_gens = _canonicalize_and_aut_colored_nb(
        adj, zero_base, k
    )

    u_star = -1
    for a in range(k):
        u_cand = best_order[a]
        if non_cut[u_cand] and colors[u_cand] == min_nc_color:
            u_star = u_cand
            break

    if u_star == k - 1:
        return True, gens, n_gens
    if n_gens == 0:
        return False, empty_gens, 0

    # Compute orbit of u_star under <gens> via O(k * n_gens) BFS
    vis = np.zeros(k, dtype=np.bool_)
    q = np.empty(k, dtype=np.int32)
    vis[u_star] = True
    q[0] = u_star
    head = 0
    tail = 1
    while head < tail:
        curr = q[head]
        head += 1
        for g_i in range(n_gens):
            img = gens[g_i, curr]
            if not vis[img]:
                if img == k - 1:
                    return True, gens, n_gens
                vis[img] = True
                q[tail] = img
                tail += 1
            for pre_u in range(k):
                if gens[g_i, pre_u] == curr and not vis[pre_u]:
                    if pre_u == k - 1:
                        return True, gens, n_gens
                    vis[pre_u] = True
                    q[tail] = pre_u
                    tail += 1

    return False, empty_gens, 0


@numba.njit(cache=True)
def _expand_single_parent_nb(
    parent_adj: np.ndarray,
    parent_gens: np.ndarray,
    parent_n_gens: int,
    k_prev: int,
    max_edges: int,
    cur_loops: int,
    cur_weight_sum: int,
    max_loops: int,
    max_total_edges: int,
) -> list[tuple[np.ndarray, np.ndarray, int, int, int]]:
    """Expand one `(k_prev)`-vertex connected multigraph to `k_prev + 1` nodes.

    Args:
        parent_adj (np.ndarray): Parent `(k_prev, k_prev)` `int32` matrix.
        parent_gens (np.ndarray): Automorphism generators of `parent_adj`.
        parent_n_gens (int): Generator count for `parent_adj`.
        k_prev (int): Number of vertices in `parent_adj`.
        max_edges (int): Maximum multiplicity `w_max` per edge.
        cur_loops (int): Cycle rank `|E_simple| - k_prev + 1` of `parent_adj`.
        cur_weight_sum (int): Sum of edge weights in `parent_adj`.
        max_loops (int): Maximum allowed cycle rank (`-1` if unbounded).
        max_total_edges (int): Maximum allowed sum of edge weights (`-1` if
            unbounded).

    Returns:
        list[tuple[np.ndarray, np.ndarray, int, int, int]]: Accepted children
        `(child_adj, child_gens, child_n_gens, child_loops, child_wsum)`.
    """
    k_new = k_prev + 1
    twin_prev = _compute_twin_prev_nb(parent_adj, k_prev)
    elems, n_elems, exact_grp = _close_group_bounded_nb(
        parent_gens, parent_n_gens, k_prev, _MAX_EXACT_GROUP_ORDER
    )

    out: list[tuple[np.ndarray, np.ndarray, int, int, int]] = []
    seen_certs: list[np.ndarray] = []

    w_vec = np.zeros(k_prev, dtype=np.int32)
    idx_stack = np.zeros(k_prev + 1, dtype=np.int32)
    deg_stack = np.zeros(k_prev + 1, dtype=np.int32)
    wsum_stack = np.zeros(k_prev + 1, dtype=np.int32)

    # Maximum new incident simple edges allowed by max_loops:
    # child_loops = cur_loops + deg_new - 1 <= max_loops
    max_new_deg = (max_loops - cur_loops + 1) if max_loops >= 0 else k_prev
    if max_new_deg <= 0:
        return out

    d = 0
    idx_stack[0] = 0
    while d >= 0:
        if d == k_prev:
            deg_new = deg_stack[d]
            wsum_new = wsum_stack[d]
            if deg_new >= 1:
                is_canon_w = True
                if exact_grp:
                    if n_elems > 1:
                        is_canon_w = _is_orbit_minimal_vec_nb(
                            w_vec, elems, n_elems, k_prev
                        )
                else:
                    # Fallback canonical certificate of (parent_adj, w_vec)
                    ord_w, _, _ = _canonicalize_and_aut_colored_nb(
                        parent_adj, w_vec, k_prev
                    )
                    cert_len = k_prev + k_prev * (k_prev - 1) // 2
                    cert = np.empty(cert_len, dtype=np.int32)
                    for i_c in range(k_prev):
                        cert[i_c] = w_vec[ord_w[i_c]]
                    p_c = k_prev
                    for i_c in range(k_prev):
                        ui = ord_w[i_c]
                        for j_c in range(i_c + 1, k_prev):
                            cert[p_c] = parent_adj[ui, ord_w[j_c]]
                            p_c += 1
                    for prev_cert in seen_certs:
                        same_c = True
                        for idx_c in range(cert_len):
                            if prev_cert[idx_c] != cert[idx_c]:
                                same_c = False
                                break
                        if same_c:
                            is_canon_w = False
                            break
                    if is_canon_w:
                        seen_certs.append(cert)

                if is_canon_w:
                    child_adj = np.zeros((k_new, k_new), dtype=np.int32)
                    for i_a in range(k_prev):
                        for j_a in range(k_prev):
                            child_adj[i_a, j_a] = parent_adj[i_a, j_a]
                    for i_a in range(k_prev):
                        wv = np.int32(w_vec[i_a])
                        child_adj[i_a, k_prev] = wv
                        child_adj[k_prev, i_a] = wv

                    ok, c_gens, c_ngens = _is_in_canonical_orbit_nb(
                        child_adj, k_new
                    )
                    if ok:
                        out.append(
                            (
                                child_adj,
                                c_gens,
                                c_ngens,
                                cur_loops + deg_new - 1,
                                cur_weight_sum + wsum_new,
                            )
                        )
            d -= 1
            continue

        val = idx_stack[d]
        if val > max_edges:
            d -= 1
            continue
        idx_stack[d] = val + 1

        # Twin-sorting: if twin_prev[d] == p, enforce w_vec[p] <= val
        tp = twin_prev[d]
        if tp >= 0 and val < w_vec[tp]:
            continue

        new_deg = deg_stack[d] + (1 if val > 0 else 0)
        if new_deg > max_new_deg:
            continue

        new_wsum = wsum_stack[d] + val
        if (
            max_total_edges >= 0
            and (cur_weight_sum + new_wsum) > max_total_edges
        ):
            continue

        # Must connect to at least one vertex before reaching k_prev
        if d == k_prev - 1 and new_deg == 0:
            continue

        w_vec[d] = val
        deg_stack[d + 1] = new_deg
        wsum_stack[d + 1] = new_wsum
        idx_stack[d + 1] = 0
        d += 1

    return out


@numba.njit(cache=True)
def _check_collective_ugly_unitary_nb(
    adj: np.ndarray,
    ranks: np.ndarray,
    flavors: np.ndarray,
    n: int,
) -> bool:
    """Test `_has_collective_ugly_monopole` on a loop-free unitary multigraph.

    Mirrors Probes 2 and 3 of `mqtools.physics._has_collective_ugly_monopole`
    for symmetric integer-weighted `U(N)` quivers without self-loops.

    Args:
        adj (np.ndarray): Symmetric `(n, n)` `int32` edge-weight matrix.
        ranks (np.ndarray): Positive integer ranks `r_i` of length `n`.
        flavors (np.ndarray): `uint8` flavor flags (`0` gauge, `1` flavor).
        n (int): Number of vertices.

    Returns:
        bool: `True` if a collective block monopole has `2 * Delta == 1`.
    """
    vis = np.zeros(n, dtype=np.bool_)
    comp = np.empty(n, dtype=np.int32)
    q = np.empty(n, dtype=np.int32)
    in_comp = np.zeros(n, dtype=np.bool_)
    nt = np.zeros(n, dtype=np.int32)

    for start in range(n):
        if flavors[start] != 0 or vis[start]:
            continue
        vis[start] = True
        q[0] = start
        head = 0
        tail = 1
        comp_len = 0
        while head < tail:
            u = q[head]
            head += 1
            comp[comp_len] = u
            in_comp[u] = True
            comp_len += 1
            for v in range(n):
                if adj[u, v] > 0 and flavors[v] == 0 and not vis[v]:
                    vis[v] = True
                    q[tail] = v
                    tail += 1

        comp_has_flavor = False
        for i_c in range(comp_len):
            u = comp[i_c]
            for nb in range(n):
                if adj[u, nb] > 0 and flavors[nb] != 0 and ranks[nb] > 0:
                    comp_has_flavor = True
                    break
            if comp_has_flavor:
                break

        # Helper inline: 2 * Delta(comp, nt)
        if comp_has_flavor:
            g_all = ranks[comp[0]]
            max_r = ranks[comp[0]]
            for i_c in range(1, comp_len):
                ru = ranks[comp[i_c]]
                if ru > max_r:
                    max_r = ru
                # Euclidean GCD
                a_g = g_all
                b_g = ru
                while b_g != 0:
                    a_g, b_g = b_g, a_g % b_g
                g_all = a_g

            for i_c in range(comp_len):
                u = comp[i_c]
                nt[u] = ranks[u] // g_all

            tot_2x = 0
            for i_c in range(comp_len):
                u = comp[i_c]
                nu_v = nt[u]
                if nu_v > 0:
                    tot_2x -= 2 * nu_v * (ranks[u] - nu_v)
                for nb in range(n):
                    w_e = int(adj[u, nb])
                    if w_e == 0:
                        continue
                    if flavors[nb] != 0:
                        if nu_v > 0:
                            tot_2x += w_e * ranks[nb] * nu_v
                    elif in_comp[nb] and u < nb:
                        nv_v = nt[nb]
                        if nu_v > 0 or nv_v > 0:
                            tot_2x += w_e * (
                                nu_v * (ranks[nb] - nv_v)
                                + (ranks[u] - nu_v) * nv_v
                            )
            if tot_2x == 1:
                return True

            if g_all != max_r:
                tot_one = 0
                for i_c in range(comp_len):
                    u = comp[i_c]
                    tot_one -= 2 * (ranks[u] - 1)
                    for nb in range(n):
                        w_e = int(adj[u, nb])
                        if w_e == 0:
                            continue
                        if flavors[nb] != 0:
                            tot_one += w_e * ranks[nb]
                        elif in_comp[nb] and u < nb:
                            tot_one += w_e * ((ranks[nb] - 1) + (ranks[u] - 1))
                if tot_one == 1:
                    return True

        # Probe 3: Unframed/general U(1)-leaf subquiver GCD-comark probe
        if comp_len >= 2:
            for idx_leaf in range(comp_len):
                u_leaf = comp[idx_leaf]
                if ranks[u_leaf] != 1:
                    continue
                g_deg = 0
                for nb in range(n):
                    if adj[u_leaf, nb] > 0 and in_comp[nb]:
                        g_deg += 1
                if g_deg != 1:
                    continue

                g_sub = 0
                for i_c in range(comp_len):
                    u = comp[i_c]
                    if u == u_leaf:
                        continue
                    if g_sub == 0:
                        g_sub = ranks[u]
                    else:
                        a_g = g_sub
                        b_g = ranks[u]
                        while b_g != 0:
                            a_g, b_g = b_g, a_g % b_g
                        g_sub = a_g

                for i_c in range(comp_len):
                    u = comp[i_c]
                    nt[u] = 0 if u == u_leaf else (ranks[u] // g_sub)

                tot_sub = 0
                for i_c in range(comp_len):
                    u = comp[i_c]
                    nu_v = nt[u]
                    if nu_v > 0:
                        tot_sub -= 2 * nu_v * (ranks[u] - nu_v)
                    for nb in range(n):
                        w_e = int(adj[u, nb])
                        if w_e == 0:
                            continue
                        if flavors[nb] != 0:
                            if nu_v > 0:
                                tot_sub += w_e * ranks[nb] * nu_v
                        elif in_comp[nb] and u < nb:
                            nv_v = nt[nb]
                            if nu_v > 0 or nv_v > 0:
                                tot_sub += w_e * (
                                    nu_v * (ranks[nb] - nv_v)
                                    + (ranks[u] - nu_v) * nv_v
                                )
                if tot_sub == 1:
                    return True

        for i_c in range(comp_len):
            in_comp[comp[i_c]] = False

    return False


@numba.njit(cache=True)
def _enumerate_configs_for_topology_nb(
    adj: np.ndarray,
    gens: np.ndarray,
    n_gens: int,
    n: int,
    max_rank: int,
    with_flavors: bool,
    canonical_flavors: bool,
    include_ugly: bool,
    exclude_scaled_affine: bool,
    min_cb: int,
    max_cb: int,
    min_hb: int,
    max_hb: int,
) -> list[tuple[np.ndarray, np.ndarray, int, int, int]]:
    """Enumerate all canonical `(ranks, flavors, dim_cb, dim_hb_code, is_ugly)`.

    `dim_hb_code` encodes `None` (incomplete Higgsing `n_H - n_V < 0`) as `-1`.

    Args:
        adj (np.ndarray): Symmetric `(n, n)` `int32` edge-weight matrix.
        gens (np.ndarray): Automorphism generators of `adj`.
        n_gens (int): Generator count for `adj`.
        n (int): Number of vertices.
        max_rank (int): Maximum node rank `r_max`.
        with_flavors (bool): Whether flavor assignments are allowed.
        canonical_flavors (bool): If `True` (with `with_flavors`), restricts
            flavor vertices to degree-1, weight-1 leaves with at most one
            flavor vertex per gauge node. If `False`, also admits bridging
            flavor vertices of degree `>= 2` on connected gauge subgraphs while
            still unifying degree-1 flavor leaves and twin flavor vertices.
        include_ugly (bool): Whether to retain `'Ugly'` quivers alongside
            `'Good'` quivers.
        exclude_scaled_affine (bool): Whether to exclude scaled affine Dynkin
            diagrams (`gcd(ranks) > 1` with `all(e_i == 0)` and no flavors).
        min_cb (int): Minimum `dim_cb` (`-1` if unbounded).
        max_cb (int): Maximum `dim_cb` (`-1` if unbounded).
        min_hb (int): Minimum `dim_hb` (`-1` if unbounded).
        max_hb (int): Maximum `dim_hb` (`-1` if unbounded).

    Returns:
        list[tuple[np.ndarray, np.ndarray, int, int, int]]: Canonical tuples
        `(ranks_copy, flavors_copy, dim_cb, dim_hb_or_neg1, status_code)` where
        `status_code` is `0` for `'Good'` and `1` for `'Ugly'`.
    """
    results: list[tuple[np.ndarray, np.ndarray, int, int, int]] = []
    if n <= 1:
        return results

    e_min = -1 if include_ugly else 0

    # Precompute simple degree, weighted degree, and flavor leaf eligibility
    simple_deg = np.zeros(n, dtype=np.int32)
    w_deg = np.zeros(n, dtype=np.int32)
    only_nb = np.full(n, -1, dtype=np.int32)
    can_be_flavor = np.zeros(n, dtype=np.bool_)

    for u in range(n):
        d_s = 0
        d_w = 0
        last_v = -1
        for v in range(n):
            w = int(adj[u, v])
            if w > 0:
                d_s += 1
                d_w += w
                last_v = v
        simple_deg[u] = d_s
        w_deg[u] = d_w
        if d_s == 1:
            only_nb[u] = last_v
        if with_flavors:
            if canonical_flavors:
                can_be_flavor[u] = d_s == 1 and d_w == 1
            else:
                can_be_flavor[u] = (d_s == 1 and d_w == 1) or (d_s >= 2)

    # AC-3 fixed-point rank upper-bound tightening:
    # Vertices that cannot be flavors MUST satisfy 2*r_u + e_min <= sum A_uv U_v
    ub = np.full(n, max_rank, dtype=np.int32)
    changed = True
    while changed:
        changed = False
        for u in range(n):
            if can_be_flavor[u]:
                continue
            max_nf = 0
            for v in range(n):
                w = int(adj[u, v])
                if w > 0:
                    max_nf += w * ub[v]
            new_u = (max_nf - e_min) // 2
            if new_u < 1:
                return results
            if new_u < ub[u]:
                ub[u] = new_u
                changed = True

    twin_prev = _compute_twin_prev_nb(adj, n)
    elems, n_elems, exact_grp = _close_group_bounded_nb(
        gens, n_gens, n, _MAX_EXACT_GROUP_ORDER
    )
    seen_certs: list[np.ndarray] = []

    # Candidate code list per vertex u: code = 2 * r + f
    # Matches legacy ordering: (1, False), (1, True), (2, False), (2, True), ...
    max_cands = 2 * max_rank
    cands = np.zeros((n, max_cands), dtype=np.int32)
    cand_lens = np.zeros(n, dtype=np.int32)
    for u in range(n):
        pos = 0
        for r in range(1, max_rank + 1):
            if r <= ub[u]:
                cands[u, pos] = 2 * r
                pos += 1
            if can_be_flavor[u]:
                cands[u, pos] = 2 * r + 1
                pos += 1
        if pos == 0:
            return results
        cand_lens[u] = pos

    ranks = np.zeros(n, dtype=np.int32)
    flavors = np.zeros(n, dtype=np.uint8)
    codes = np.zeros(n, dtype=np.int32)

    # Incremental state across depth 0 .. n
    idx_stack = np.zeros(n + 1, dtype=np.int32)
    gauge_cnt_stack = np.zeros(n + 1, dtype=np.int32)
    gauge_rsum_stack = np.zeros(n + 1, dtype=np.int32)
    has_flavor_stack = np.zeros(n + 1, dtype=np.bool_)

    # Track assigned neighbor rank sum and remaining max neighbor capacity
    assigned_nf = np.zeros(n, dtype=np.int32)
    rem_max_nf = np.zeros(n, dtype=np.int32)
    for u in range(n):
        s_rem = 0
        for v in range(n):
            if adj[u, v] > 0:
                s_rem += int(adj[u, v]) * ub[v]
        rem_max_nf[u] = s_rem

    # Count how many degree-1 flavor leaves attach to each gauge node g
    attached_flavors = np.zeros(n, dtype=np.int32)
    placed = np.zeros(n, dtype=np.bool_)
    g_vis = np.zeros(n, dtype=np.bool_)
    g_q = np.empty(n, dtype=np.int32)

    d = 0
    idx_stack[0] = 0
    while d >= 0:
        if d == n:
            if gauge_cnt_stack[n] == 0:
                d -= 1
                continue

            has_fl = has_flavor_stack[n]
            cb_val = gauge_rsum_stack[n] - (0 if has_fl else 1)
            if (min_cb >= 0 and cb_val < min_cb) or (
                max_cb >= 0 and cb_val > max_cb
            ):
                d -= 1
                continue

            # Check node-wise excess and Kac scaled-affine condition
            all_zero_exc = True
            has_local_ugly = False
            bad = False
            for u in range(n):
                if flavors[u] == 0:
                    exc = assigned_nf[u] - 2 * ranks[u]
                    if exc < e_min:
                        bad = True
                        break
                    if exc != 0:
                        all_zero_exc = False
                    if exc == -1:
                        has_local_ugly = True
            if bad:
                d -= 1
                continue

            if exclude_scaled_affine and (not has_fl) and all_zero_exc:
                g_r = ranks[0]
                for u in range(1, n):
                    a_g = g_r
                    b_g = ranks[u]
                    while b_g != 0:
                        a_g, b_g = b_g, a_g % b_g
                    g_r = a_g
                if g_r > 1:
                    d -= 1
                    continue

            if (not canonical_flavors) and has_fl and gauge_cnt_stack[n] >= 2:
                start_g = -1
                for u in range(n):
                    if flavors[u] == 0:
                        start_g = u
                        break
                for u in range(n):
                    g_vis[u] = False
                g_vis[start_g] = True
                g_q[0] = start_g
                gh = 0
                gt = 1
                while gh < gt:
                    ug = g_q[gh]
                    gh += 1
                    for vg in range(n):
                        if (
                            adj[ug, vg] > 0
                            and flavors[vg] == 0
                            and not g_vis[vg]
                        ):
                            g_vis[vg] = True
                            g_q[gt] = vg
                            gt += 1
                if gt != gauge_cnt_stack[n]:
                    d -= 1
                    continue

            # Check collective ugly block monopoles
            is_ugly = has_local_ugly
            if not is_ugly and _check_collective_ugly_unitary_nb(
                adj, ranks, flavors, n
            ):
                if not include_ugly:
                    d -= 1
                    continue
                is_ugly = True

            # Compute exact Higgs branch dimension under complete Higgsing
            raw_hb = 0 if has_fl else 1
            for u in range(n):
                ru = ranks[u]
                if flavors[u] == 0:
                    raw_hb -= ru * ru
                for v in range(u + 1, n):
                    w_uv = int(adj[u, v])
                    if w_uv > 0:
                        raw_hb += w_uv * ru * ranks[v]
            hb_code = raw_hb if raw_hb >= 0 else -1

            if min_hb >= 0 and (hb_code < 0 or hb_code < min_hb):
                d -= 1
                continue
            if max_hb >= 0 and (hb_code < 0 or hb_code > max_hb):
                d -= 1
                continue

            # Automorphism orbit canonical check
            is_canon = True
            if exact_grp:
                if n_elems > 1:
                    is_canon = _is_orbit_minimal_vec_nb(
                        codes, elems, n_elems, n
                    )
            else:
                ord_c, _, _ = _canonicalize_and_aut_colored_nb(adj, codes, n)
                cert_len = n + n * (n - 1) // 2
                cert = np.empty(cert_len, dtype=np.int32)
                for i_c in range(n):
                    cert[i_c] = codes[ord_c[i_c]]
                p_c = n
                for i_c in range(n):
                    ui = ord_c[i_c]
                    for j_c in range(i_c + 1, n):
                        cert[p_c] = adj[ui, ord_c[j_c]]
                        p_c += 1
                for prev_cert in seen_certs:
                    same_c = True
                    for idx_c in range(cert_len):
                        if prev_cert[idx_c] != cert[idx_c]:
                            same_c = False
                            break
                    if same_c:
                        is_canon = False
                        break
                if is_canon:
                    seen_certs.append(cert)

            if is_canon:
                r_out = np.empty(n, dtype=np.int32)
                f_out = np.empty(n, dtype=np.uint8)
                for i_o in range(n):
                    r_out[i_o] = ranks[i_o]
                    f_out[i_o] = flavors[i_o]
                results.append(
                    (r_out, f_out, cb_val, hb_code, 1 if is_ugly else 0)
                )

            d -= 1
            continue

        if placed[d]:
            r_prev = ranks[d]
            ub_d_prev = ub[d]
            for nb in range(n):
                w = int(adj[d, nb])
                if w > 0:
                    assigned_nf[nb] -= w * r_prev
                    rem_max_nf[nb] += w * ub_d_prev
            if flavors[d] != 0:
                nb_g = only_nb[d]
                if nb_g >= 0:
                    attached_flavors[nb_g] -= 1
            placed[d] = False

        c_idx = idx_stack[d]
        if c_idx >= cand_lens[d]:
            d -= 1
            continue

        code = cands[d, c_idx]
        idx_stack[d] = c_idx + 1

        # Twin-sorting check
        tp = twin_prev[d]
        if tp >= 0 and code < codes[tp]:
            continue

        r_val = code >> 1
        f_val = code & 1

        # Flavor independent-set, leaf-unification, & twin-flavor checks
        if f_val != 0:
            adj_fl = False
            for nb in range(d):
                if adj[d, nb] > 0 and flavors[nb] != 0:
                    adj_fl = True
                    break
            if adj_fl:
                continue
            nb_g = only_nb[d]
            if nb_g >= 0:
                if attached_flavors[nb_g] >= 1:
                    continue
                if nb_g < d and flavors[nb_g] != 0:
                    continue
            elif not canonical_flavors:
                dup_fl = False
                for u_fl in range(d):
                    if flavors[u_fl] != 0:
                        same_nb = True
                        for x in range(n):
                            if adj[d, x] != adj[u_fl, x]:
                                same_nb = False
                                break
                        if same_nb:
                            dup_fl = True
                            break
                if dup_fl:
                    continue

        # If d is gauge, check its own upper bound using assigned + remaining
        if f_val == 0:
            max_nf_d = assigned_nf[d] + rem_max_nf[d]
            if max_nf_d < 2 * r_val + e_min:
                continue

        new_g_cnt = gauge_cnt_stack[d] + (0 if f_val != 0 else 1)
        new_g_rsum = gauge_rsum_stack[d] + (0 if f_val != 0 else r_val)
        new_has_fl = has_flavor_stack[d] or (f_val != 0)

        # Prune against max_cb: even if all remaining nodes are flavors (or if
        # not with_flavors, each remaining node contributes >= 1), check bound
        if max_cb >= 0:
            min_future_gauge = 0 if with_flavors else (n - 1 - d)
            dec_ub = 0 if new_has_fl else 1
            if (new_g_rsum + min_future_gauge - dec_ub) > max_cb:
                continue

        # Forward check already-assigned gauge neighbors nb < d
        ub_d = ub[d]
        fc_ok = True
        for nb in range(d):
            w = int(adj[d, nb])
            if w > 0 and flavors[nb] == 0:
                new_max_nb = (
                    assigned_nf[nb] + w * r_val + (rem_max_nf[nb] - w * ub_d)
                )
                if new_max_nb < 2 * ranks[nb] + e_min:
                    fc_ok = False
                    break
        if not fc_ok:
            continue

        # Commit placement at vertex d and descend to d + 1
        ranks[d] = r_val
        flavors[d] = np.uint8(f_val)
        codes[d] = code
        for nb in range(n):
            w = int(adj[d, nb])
            if w > 0:
                assigned_nf[nb] += w * r_val
                rem_max_nf[nb] -= w * ub_d
        if f_val != 0:
            nb_g = only_nb[d]
            if nb_g >= 0:
                attached_flavors[nb_g] += 1
        placed[d] = True

        gauge_cnt_stack[d + 1] = new_g_cnt
        gauge_rsum_stack[d + 1] = new_g_rsum
        has_flavor_stack[d + 1] = new_has_fl
        idx_stack[d + 1] = 0
        d += 1

    return results


def _generate_multigraph_states(
    n_nodes: int,
    max_edges: int = 1,
    *,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Generate `(adj, gens, n_gens)` for connected multigraphs on `n_nodes`.

    Args:
        n_nodes (int): Number of vertices (`n_nodes >= 1`).
        max_edges (int, optional): Maximum edge multiplicity per pair of
            vertices. Defaults to `1`.
        max_loops (int | None, optional): Optional upper bound on the cycle
            rank `b_1 = |E_simple| - n_nodes + 1` (`0` restricts to trees).
            Defaults to `None`.
        max_total_edges (int | None, optional): Optional upper bound on the sum
            of all edge multiplicities `sum_{i < j} A_ij`. Defaults to `None`.

    Returns:
        list[tuple[np.ndarray, np.ndarray, int]]: List of `(adj, gens, n_gens)`
        tuples representing all pairwise non-isomorphic connected multigraphs.

    Raises:
        ValueError: If `n_nodes < 1`, `max_edges < 1`, `max_loops < 0`, or
            `max_total_edges < 0`.
    """
    if isinstance(n_nodes, bool) or not isinstance(n_nodes, int) or n_nodes < 1:
        raise ValueError(
            f"Vertex count n_nodes must be an integer >= 1, got {n_nodes!r}."
        )
    if (
        isinstance(max_edges, bool)
        or not isinstance(max_edges, int)
        or max_edges < 1
    ):
        raise ValueError(
            f"max_edges must be an integer >= 1, got {max_edges!r}."
        )
    if max_loops is not None and (
        isinstance(max_loops, bool)
        or not isinstance(max_loops, int)
        or max_loops < 0
    ):
        raise ValueError(
            f"max_loops must be a non-negative integer or None, got "
            f"{max_loops!r}."
        )
    if max_total_edges is not None and (
        isinstance(max_total_edges, bool)
        or not isinstance(max_total_edges, int)
        or max_total_edges < 0
    ):
        raise ValueError(
            f"max_total_edges must be a non-negative integer or None, got "
            f"{max_total_edges!r}."
        )

    if max_total_edges is not None and max_total_edges < n_nodes - 1:
        return []

    adj1 = np.zeros((1, 1), dtype=np.int32)
    gens1 = np.empty((1, 1), dtype=np.int32)
    if n_nodes == 1:
        return [(adj1, gens1, 0)]

    eff_max_loops = -1 if max_loops is None else int(max_loops)
    eff_max_tot = -1 if max_total_edges is None else int(max_total_edges)

    layer: list[tuple[np.ndarray, np.ndarray, int, int, int]] = [
        (adj1, gens1, 0, 0, 0)
    ]
    for k_prev in range(1, n_nodes):
        next_layer: list[tuple[np.ndarray, np.ndarray, int, int, int]] = []
        rem_steps = n_nodes - 1 - k_prev
        for p_adj, p_gens, p_ngens, p_loops, p_wsum in layer:
            # Remaining `rem_steps` vertices require at least `rem_steps` weight
            step_tot_cap = (eff_max_tot - rem_steps) if eff_max_tot >= 0 else -1
            if eff_max_tot >= 0 and p_wsum > step_tot_cap:
                continue
            children = _expand_single_parent_nb(
                p_adj,
                p_gens,
                p_ngens,
                k_prev,
                max_edges,
                p_loops,
                p_wsum,
                eff_max_loops,
                step_tot_cap,
            )
            next_layer.extend(children)
        layer = next_layer
        if not layer:
            break

    return [(adj, gens, n_gens) for adj, gens, n_gens, _, _ in layer]


def generate_connected_multigraphs(
    n_nodes: int,
    max_edges: int = 1,
    *,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
    as_networkx: bool = False,
) -> list[np.ndarray] | list[nx.Graph]:
    """Enumerate all non-isomorphic connected multigraphs on `n_nodes` vertices.

    Constructs pairwise non-isomorphic undirected loop-free connected graphs on
    `{0, ..., n_nodes - 1}` with integer edge weights in `{1, ..., max_edges}`
    via stateless McKay canonical vertex augmentation and 1-WL partition
    refinement. Supports arbitrary `n_nodes >= 1` without relying on static
    graph atlases.

    Args:
        n_nodes (int): Number of vertices (`n_nodes >= 1`).
        max_edges (int, optional): Maximum integer edge multiplicity `w_max`
            between any pair of adjacent vertices. Defaults to `1`.
        max_loops (int | None, optional): Maximum cycle rank (first Betti
            number) `b_1 = |E_simple| - n_nodes + 1`. Setting `max_loops=0`
            enumerates non-isomorphic weighted trees; `max_loops=1` enumerates
            trees and unicyclic multigraphs. Defaults to `None` (unbounded).
        max_total_edges (int | None, optional): Maximum total edge weight sum
            `sum_{i < j} A_ij`. Defaults to `None` (unbounded).
        as_networkx (bool, optional): If `True`, returns `networkx.Graph`
            instances with `weight` edge attributes; if `False`, returns
            symmetric `(n_nodes, n_nodes)` `int32` NumPy adjacency matrices.
            Defaults to `False`.

    Returns:
        list[np.ndarray] | list[nx.Graph]: Pairwise non-isomorphic connected
        edge-weighted multigraphs.
    """
    states = _generate_multigraph_states(
        n_nodes,
        max_edges=max_edges,
        max_loops=max_loops,
        max_total_edges=max_total_edges,
    )
    if not as_networkx:
        return [adj for adj, _, _ in states]

    graphs: list[nx.Graph] = []
    for adj, _, _ in states:
        g = nx.Graph()
        g.add_nodes_from(range(n_nodes))
        for u in range(n_nodes):
            for v in range(u + 1, n_nodes):
                w = int(adj[u, v])
                if w > 0:
                    g.add_edge(u, v, weight=w)
        graphs.append(g)
    return graphs


class ConnectedQuiverDatabase:
    """Generator for databases of connected 3d N=4 unitary magnetic quivers.

    Enumerates pairwise non-isomorphic connected loop-free unitary quivers on
    `n_nodes` vertices with node ranks in `{1, ..., max_rank}` and edge
    multiplicities in `{1, ..., max_edges}` subject to Gaiotto--Witten balance
    and moduli-space dimension bounds. Combines McKay canonical vertex
    augmentation, AC-3 fixed-point rank-bound propagation, and `Aut(G)`-orbit
    backtracking without instantiating rejected `Quiver` objects.
    """

    def __init__(
        self,
        n_nodes: int,
        max_rank: int,
        max_edges: int = 1,
        *,
        with_flavors: bool = False,
        canonical_flavors: bool = True,
        include_ugly: bool = False,
        exclude_scaled_affine: bool = True,
        max_loops: int | None = None,
        max_total_edges: int | None = None,
        min_hb: int | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        as_quivers: bool = True,
    ) -> None:
        """Initialize the connected unitary quiver search database.

        Args:
            n_nodes (int): Number of vertices in each connected quiver
                (`n_nodes >= 1`).
            max_rank (int): Maximum gauge or flavor rank `r_max >= 1` per node.
            max_edges (int, optional): Maximum integer edge multiplicity
                `w_max >= 1` per edge. Defaults to `1`.
            with_flavors (bool, optional): If `True`, enumerates mixed gauge
                and flavor node assignments with no adjacent flavor nodes,
                connected gauge subgraphs, and unified degree-1 flavor leaves.
                Defaults to `False`.
            canonical_flavors (bool, optional): If `True` (default when
                `with_flavors=True`), restricts every flavor node to a
                degree-1, unit-weight leaf with at most one flavor node
                attached to any gauge node. If `False`, also admits bridging
                flavor vertices of degree `>= 2` while still forbidding
                multi-edge or multi-leaf flavors on a single gauge node, twin
                flavor vertices, and disconnected gauge subgraphs. Defaults to
                `True`.
            include_ugly (bool, optional): If `True`, retains both `'Good'` and
                `'Ugly'` quivers; if `False`, retains only `'Good'` quivers.
                Defaults to `False`.
            exclude_scaled_affine (bool, optional): If `True`, excludes scaled
                affine Dynkin quivers (`gcd(ranks) > 1` with `all(e_i == 0)` on
                unframed quivers). Defaults to `True`.
            max_loops (int | None, optional): Maximum cycle rank
                `b_1 = |E_simple| - n_nodes + 1` (`0` for trees). Defaults to
                `None`.
            max_total_edges (int | None, optional): Maximum sum of edge
                multiplicities `sum_{i < j} A_ij`. Defaults to `None`.
            min_hb (int | None, optional): Minimum quaternionic Higgs branch
                dimension (inclusive). Defaults to `None`.
            max_hb (int | None, optional): Maximum quaternionic Higgs branch
                dimension (inclusive). Defaults to `None`.
            min_cb (int | None, optional): Minimum quaternionic Coulomb branch
                dimension (inclusive). Defaults to `None`.
            max_cb (int | None, optional): Maximum quaternionic Coulomb branch
                dimension (inclusive). Defaults to `None`.
            as_quivers (bool, optional): If `True`, iterating yields `Quiver`
                instances; if `False`, yields lightweight specification
                dictionaries. Defaults to `True`.

        Raises:
            ValueError: If `n_nodes < 1`, `max_rank < 1`, `max_edges < 1`, or
                `max_loops` / `max_total_edges` is negative.
        """
        if (
            isinstance(n_nodes, bool)
            or not isinstance(n_nodes, int)
            or n_nodes < 1
        ):
            raise ValueError(
                f"n_nodes must be an integer >= 1, got {n_nodes!r}."
            )
        if (
            isinstance(max_rank, bool)
            or not isinstance(max_rank, int)
            or max_rank < 1
        ):
            raise ValueError(
                f"max_rank must be an integer >= 1, got {max_rank!r}."
            )
        if (
            isinstance(max_edges, bool)
            or not isinstance(max_edges, int)
            or max_edges < 1
        ):
            raise ValueError(
                f"max_edges must be an integer >= 1, got {max_edges!r}."
            )

        self.n_nodes = n_nodes
        self.max_rank = max_rank
        self.max_edges = max_edges
        self.with_flavors = bool(with_flavors)
        self.canonical_flavors = bool(canonical_flavors)
        self.include_ugly = bool(include_ugly)
        self.exclude_scaled_affine = bool(exclude_scaled_affine)
        self.max_loops = max_loops
        self.max_total_edges = max_total_edges
        self.min_hb = min_hb
        self.max_hb = max_hb
        self.min_cb = min_cb
        self.max_cb = max_cb
        self.as_quivers = bool(as_quivers)
        self._specs_cache: list[dict[str, Any]] | None = None

    def _compute_sorted_specs(self) -> list[dict[str, Any]]:
        """Materialize and canonically sort all valid quiver specifications.

        Returns:
            list[dict[str, Any]]: Sorted list of quiver specification dicts.
        """
        if self._specs_cache is not None:
            return self._specs_cache

        if self.n_nodes == 1:
            self._specs_cache = []
            return self._specs_cache

        # Pure-gauge quivers have sum(r_i) >= n_nodes => dim_cb >= n_nodes - 1
        if (
            not self.with_flavors
            and self.max_cb is not None
            and self.max_cb < self.n_nodes - 1
        ):
            self._specs_cache = []
            return self._specs_cache

        topo_states = _generate_multigraph_states(
            self.n_nodes,
            max_edges=self.max_edges,
            max_loops=self.max_loops,
            max_total_edges=self.max_total_edges,
        )

        eff_min_cb = -1 if self.min_cb is None else max(0, int(self.min_cb))
        eff_max_cb = -1 if self.max_cb is None else int(self.max_cb)
        eff_min_hb = -1 if self.min_hb is None else max(0, int(self.min_hb))
        eff_max_hb = -1 if self.max_hb is None else int(self.max_hb)

        if (
            (self.max_cb is not None and self.max_cb < 0)
            or (self.max_hb is not None and self.max_hb < 0)
            or (
                self.min_cb is not None
                and self.max_cb is not None
                and self.min_cb > self.max_cb
            )
            or (
                self.min_hb is not None
                and self.max_hb is not None
                and self.min_hb > self.max_hb
            )
        ):
            self._specs_cache = []
            return self._specs_cache

        specs: list[dict[str, Any]] = []
        n = self.n_nodes
        for adj, gens, n_gens in topo_states:
            raw_matches = _enumerate_configs_for_topology_nb(
                adj,
                gens,
                n_gens,
                n,
                self.max_rank,
                self.with_flavors,
                self.canonical_flavors,
                self.include_ugly,
                self.exclude_scaled_affine,
                eff_min_cb,
                eff_max_cb,
                eff_min_hb,
                eff_max_hb,
            )
            if not raw_matches:
                continue

            edges: list[tuple[int, int, int]] = []
            adj_list = [[0] * n for _ in range(n)]
            for u in range(n):
                for v in range(u + 1, n):
                    w = int(adj[u, v])
                    if w > 0:
                        edges.append((u, v, w))
                        adj_list[u][v] = w
                        adj_list[v][u] = w

            for r_arr, f_arr, cb_val, hb_code, status_code in raw_matches:
                configs = tuple(
                    (int(r_arr[i]), bool(f_arr[i])) for i in range(n)
                )
                specs.append(
                    {
                        "configs": configs,
                        "edges": edges,
                        "adjacency_matrix": adj_list,
                        "dim_cb": int(cb_val),
                        "dim_hb": None if hb_code < 0 else int(hb_code),
                        "classification": (
                            "Ugly" if status_code == 1 else "Good"
                        ),
                    }
                )

        specs.sort(
            key=lambda s: (
                s["dim_cb"],
                -1 if s["dim_hb"] is None else s["dim_hb"],
                tuple(sorted(s["configs"])),
                s["edges"],
                s["configs"],
            )
        )
        self._specs_cache = specs
        return specs

    @staticmethod
    def _spec_to_quiver(spec: dict[str, Any]) -> Quiver:
        """Instantiate a `Quiver` object from a specification dictionary.

        Args:
            spec (dict[str, Any]): Specification dictionary containing
                `"configs"` and `"edges"`.

        Returns:
            Quiver: Hydrated `Quiver` instance.
        """
        nodes = [
            QuiverNode(rank=r, is_flavor=is_fl) for r, is_fl in spec["configs"]
        ]
        return Quiver(nodes, list(spec["edges"]))

    def iter_specs(self) -> Generator[dict[str, Any]]:
        """Yield lightweight specification dictionaries for valid quivers.

        Yields:
            dict[str, Any]: Dictionary with keys `"configs"`, `"edges"`,
            `"adjacency_matrix"`, `"dim_cb"`, `"dim_hb"`, and
            `"classification"`.
        """
        yield from self._compute_sorted_specs()

    def to_specs(self) -> list[dict[str, Any]]:
        """Materialize all admissible quiver specification dictionaries.

        Returns:
            list[dict[str, Any]]: Sorted list of specification dictionaries.
        """
        return list(self._compute_sorted_specs())

    def iter_quivers(self) -> Generator[Quiver]:
        """Yield `Quiver` instances for all admissible connected quivers.

        Yields:
            Quiver: Connected unitary `Quiver` instance.
        """
        for spec in self._compute_sorted_specs():
            yield self._spec_to_quiver(spec)

    def to_quivers(self) -> list[Quiver]:
        """Materialize all admissible `Quiver` instances into a list.

        Returns:
            list[Quiver]: Sorted list of connected unitary `Quiver` objects.
        """
        return list(self.iter_quivers())

    def generate(
        self, as_quivers: bool | None = None
    ) -> list[Quiver] | list[dict[str, Any]]:
        """Materialize the database as `Quiver` objects or specification dicts.

        Args:
            as_quivers (bool | None, optional): Overrides `self.as_quivers`
                when provided. Defaults to `None`.

        Returns:
            list[Quiver] | list[dict[str, Any]]: Materialized database items.
        """
        use_q = self.as_quivers if as_quivers is None else bool(as_quivers)
        return self.to_quivers() if use_q else self.to_specs()

    def to_list(self) -> list[Quiver | dict[str, Any]]:
        """Materialize the database according to `self.as_quivers`.

        Returns:
            list[Quiver | dict[str, Any]]: Materialized database entries.
        """
        return list(self)

    def count(self) -> int:
        """Return the total number of admissible quivers in the database.

        Returns:
            int: Total count of admissible connected quivers.
        """
        return len(self._compute_sorted_specs())

    def __iter__(self) -> Generator[Quiver | dict[str, Any]]:
        """Iterate over `Quiver` objects or specification dictionaries.

        Yields:
            Quiver | dict[str, Any]: Database entries controlled by
            `self.as_quivers`.
        """
        if self.as_quivers:
            yield from self.iter_quivers()
        else:
            yield from self.iter_specs()

    def __len__(self) -> int:
        """Return the total number of entries in the database.

        Returns:
            int: Total count of admissible entries.
        """
        return self.count()

    def __getitem__(
        self, index: int | slice
    ) -> Quiver | dict[str, Any] | list[Quiver | dict[str, Any]]:
        """Index or slice into the sorted database without building all quivers.

        Args:
            index (int | slice): Integer index or slice object.

        Returns:
            Quiver | dict[str, Any] | list[Quiver | dict[str, Any]]: Selected
            entry or list of entries.
        """
        specs = self._compute_sorted_specs()
        selected = specs[index]
        if isinstance(index, slice):
            if self.as_quivers:
                return [self._spec_to_quiver(s) for s in selected]
            return list(selected)
        if self.as_quivers:
            return self._spec_to_quiver(selected)
        return selected

    def summary(self, max_rows: int = 25) -> str:
        """Return a tabular plain-text summary of matching connected quivers.

        Args:
            max_rows (int, optional): Maximum rows displayed before truncation.
                Defaults to `25`.

        Returns:
            str: Formatted ASCII table of generated connected quivers.
        """
        specs = self._compute_sorted_specs()
        lines = [
            f"{self!r} ({len(specs)} quivers)",
            f"{'#':>4}  {'Nodes':>5} {'dim_CB':>6} {'dim_HB':>6}  "
            f"{'Status':<6} {'Quiver'}",
            "-" * 74,
        ]
        for idx, spec in enumerate(specs[:max_rows]):
            q = self._spec_to_quiver(spec)
            hb_s = "N/A" if spec["dim_hb"] is None else str(spec["dim_hb"])
            q_str = str(q).splitlines()[0]
            lines.append(
                f"{idx:>4}  {self.n_nodes:>5} {spec['dim_cb']:>6} "
                f"{hb_s:>6}  {spec['classification']:<6} {q_str}"
            )
        if len(specs) > max_rows:
            lines.append(f"... ({len(specs) - max_rows} more quivers omitted)")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Return an HTML table summary for Jupyter notebook display.

        Returns:
            str: HTML table representation of the database.
        """
        specs = self._compute_sorted_specs()
        esc_title = html.escape(repr(self))
        max_rows = 25
        rows = [
            "<div style='margin:4px 0'>",
            f"<strong>{esc_title}</strong> ({len(specs)} quivers)",
            "<table style='border-collapse:collapse;margin-top:4px'>",
            "<thead><tr>"
            "<th style='padding:3px 8px;text-align:right'>#</th>"
            "<th style='padding:3px 8px;text-align:right'>Nodes</th>"
            "<th style='padding:3px 8px;text-align:right'>dim_H(C)</th>"
            "<th style='padding:3px 8px;text-align:right'>dim_H(H)</th>"
            "<th style='padding:3px 8px;text-align:left'>Status</th>"
            "<th style='padding:3px 8px;text-align:left'>Quiver</th>"
            "</tr></thead><tbody>",
        ]
        for idx, spec in enumerate(specs[:max_rows]):
            q = self._spec_to_quiver(spec)
            hb_s = "N/A" if spec["dim_hb"] is None else str(spec["dim_hb"])
            esc_q = html.escape(str(q).splitlines()[0])
            esc_st = html.escape(spec["classification"])
            rows.append(
                "<tr>"
                f"<td style='padding:2px 8px;text-align:right'>{idx}</td>"
                f"<td style='padding:2px 8px;text-align:right'>"
                f"{self.n_nodes}</td>"
                f"<td style='padding:2px 8px;text-align:right'>"
                f"{spec['dim_cb']}</td>"
                f"<td style='padding:2px 8px;text-align:right'>{hb_s}</td>"
                f"<td style='padding:2px 8px'>{esc_st}</td>"
                f"<td style='padding:2px 8px'><code>{esc_q}</code></td>"
                "</tr>"
            )
        if len(specs) > max_rows:
            rem = len(specs) - max_rows
            rows.append(
                "<tr><td colspan='6' style='padding:3px 8px;font-style:italic'>"
                f"... {rem} more entries omitted ...</td></tr>"
            )
        rows.append("</tbody></table></div>")
        return "".join(rows)

    def save(
        self, path: str | Path, format: str | None = None, **kwargs: Any
    ) -> Path:
        """Save this `ConnectedQuiverDatabase` descriptor to disk.

        Args:
            path (str | Path): Destination filesystem path (`.mqdb`, `.json`,
                or `.pkl`).
            format (str | None, optional): Explicit serialization format
                override. Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from ..io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)

    def __repr__(self) -> str:
        """Return a concise summary string of the database configuration.

        Returns:
            str: String representation of the generator parameters.
        """
        extras = []
        if self.with_flavors:
            extras.append("with_flavors=True")
            if not self.canonical_flavors:
                extras.append("canonical_flavors=False")
        elif not self.canonical_flavors:
            extras.append("canonical_flavors=False")
        if self.include_ugly:
            extras.append("include_ugly=True")
        if self.max_loops is not None:
            extras.append(f"max_loops={self.max_loops}")
        extra_str = (", " + ", ".join(extras)) if extras else ""
        return (
            f"ConnectedQuiverDatabase(n_nodes={self.n_nodes}, "
            f"max_rank={self.max_rank}, max_edges={self.max_edges}"
            f"{extra_str}, as_quivers={self.as_quivers})"
        )


def connected_quiver_database(
    n_nodes: int,
    max_rank: int,
    max_edges: int = 1,
    *,
    with_flavors: bool = False,
    canonical_flavors: bool = True,
    include_ugly: bool = False,
    exclude_scaled_affine: bool = True,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    as_quivers: bool = True,
) -> ConnectedQuiverDatabase:
    """Create a filterable search database of connected 3d N=4 unitary quivers.

    Args:
        n_nodes (int): Number of vertices in each connected quiver
            (`n_nodes >= 1`).
        max_rank (int): Maximum gauge or flavor rank `r_max >= 1` per node.
        max_edges (int, optional): Maximum integer edge multiplicity
            `w_max >= 1` per edge. Defaults to `1`.
        with_flavors (bool, optional): If `True`, enumerates mixed gauge and
            flavor node assignments with no adjacent flavor nodes, connected
            gauge subgraphs, and unified degree-1 flavor leaves. Defaults to
            `False`.
        canonical_flavors (bool, optional): If `True` (default when
            `with_flavors=True`), restricts every flavor node to a degree-1,
            unit-weight leaf with at most one flavor node per gauge node. If
            `False`, also admits bridging flavor vertices of degree `>= 2`
            while still forbidding multi-edge or multi-leaf flavors on a single
            gauge node, twin flavor vertices, and disconnected gauge subgraphs.
            Defaults to `True`.
        include_ugly (bool, optional): If `True`, retains both `'Good'` and
            `'Ugly'` quivers. Defaults to `False`.
        exclude_scaled_affine (bool, optional): If `True`, excludes scaled
            affine Dynkin quivers (`gcd(ranks) > 1` with `all(e_i == 0)` on
            unframed quivers). Defaults to `True`.
        max_loops (int | None, optional): Maximum cycle rank
            `b_1 = |E_simple| - n_nodes + 1` (`0` for trees). Defaults to
            `None`.
        max_total_edges (int | None, optional): Maximum sum of edge
            multiplicities `sum_{i < j} A_ij`. Defaults to `None`.
        min_hb (int | None, optional): Minimum quaternionic Higgs branch
            dimension (inclusive). Defaults to `None`.
        max_hb (int | None, optional): Maximum quaternionic Higgs branch
            dimension (inclusive). Defaults to `None`.
        min_cb (int | None, optional): Minimum quaternionic Coulomb branch
            dimension (inclusive). Defaults to `None`.
        max_cb (int | None, optional): Maximum quaternionic Coulomb branch
            dimension (inclusive). Defaults to `None`.
        as_quivers (bool, optional): If `True`, iterating yields `Quiver`
            instances; if `False`, yields specification dictionaries. Defaults
            to `True`.

    Returns:
        ConnectedQuiverDatabase: Iterable and sliceable connected-quiver search
        database.
    """
    return ConnectedQuiverDatabase(
        n_nodes=n_nodes,
        max_rank=max_rank,
        max_edges=max_edges,
        with_flavors=with_flavors,
        canonical_flavors=canonical_flavors,
        include_ugly=include_ugly,
        exclude_scaled_affine=exclude_scaled_affine,
        max_loops=max_loops,
        max_total_edges=max_total_edges,
        min_hb=min_hb,
        max_hb=max_hb,
        min_cb=min_cb,
        max_cb=max_cb,
        as_quivers=as_quivers,
    )
