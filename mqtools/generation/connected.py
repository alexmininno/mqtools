"""Isomorph-free enumeration of connected multigraphs and unitary quivers.

Implements McKay canonical vertex augmentation with 1-WL partition refinement
and automorphism-pruned backtracking to enumerate non-isomorphic connected
edge-weighted multigraphs and 3d N=4 unitary quivers for arbitrary vertex
counts `n_nodes` without relying on static graph atlases or external C
binaries.
"""

from __future__ import annotations

import html
import itertools
import zlib
from collections.abc import Generator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numba
import numpy as np

from ..core import QuiverNode
from ..quiver import Quiver


# Materialize exact twin-quotient automorphism groups up to order 4096 for fast
# prefix-orbit pruning; above order 4096, fall back to canonical 1-WL /
# individualization-refinement certificates so memory stays bounded.
_MAX_EXACT_GROUP_ORDER = 4096
_CONFIG_CHUNK_SIZE = 4096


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
def _project_gens_twin_quotient_nb(
    adj: np.ndarray,
    gens: np.ndarray,
    n_gens: int,
    k: int,
) -> tuple[np.ndarray, int]:
    """Project `Aut(adj)` generators onto order-preserving twin-class maps.

    Because within-class twin permutations form a normal subgroup `N` of
    `Aut(adj)` and `twin_prev` enforces non-decreasing vertex assignments inside
    every twin class, mapping each generator `g` to the unique representative in
    `N * g` that preserves ascending vertex order on every twin class defines a
    group endomorphism onto a canonical complement `Q ~= Aut(adj) / N`.

    Args:
        adj (np.ndarray): Symmetric `(k, k)` `int32` edge-weight matrix.
        gens (np.ndarray): Generator array of shape `(max_gens, k)`.
        n_gens (int): Number of active generators.
        k (int): Number of vertices.

    Returns:
        tuple[np.ndarray, int]: Deduplicated non-identity projected generators
        `(proj_gens, proj_n_gens)`.
    """
    if n_gens <= 0:
        return np.empty((0, k), dtype=np.int32), 0

    class_id = np.full(k, -1, dtype=np.int32)
    class_members = np.empty(k, dtype=np.int32)
    class_start = np.empty(k + 1, dtype=np.int32)
    n_classes = 0
    pos = 0
    for u in range(k):
        if class_id[u] >= 0:
            continue
        class_start[n_classes] = pos
        class_id[u] = n_classes
        class_members[pos] = u
        pos += 1
        for v in range(u + 1, k):
            if class_id[v] >= 0:
                continue
            is_twin = True
            for x in range(k):
                if x != u and x != v and adj[u, x] != adj[v, x]:
                    is_twin = False
                    break
            if is_twin:
                class_id[v] = n_classes
                class_members[pos] = v
                pos += 1
        n_classes += 1
    class_start[n_classes] = pos

    out_gens = np.empty((n_gens, k), dtype=np.int32)
    out_cnt = 0
    cand = np.empty(k, dtype=np.int32)
    img_buf = np.empty(k, dtype=np.int32)

    for g_i in range(n_gens):
        if n_classes == k:
            for u in range(k):
                cand[u] = gens[g_i, u]
        else:
            for c_idx in range(n_classes):
                st = class_start[c_idx]
                en = class_start[c_idx + 1]
                sz = en - st
                if sz == 1:
                    u0 = class_members[st]
                    cand[u0] = gens[g_i, u0]
                else:
                    for p_i in range(sz):
                        val = gens[g_i, class_members[st + p_i]]
                        ins = p_i - 1
                        while ins >= 0 and img_buf[ins] > val:
                            img_buf[ins + 1] = img_buf[ins]
                            ins -= 1
                        img_buf[ins + 1] = val
                    for p_i in range(sz):
                        cand[class_members[st + p_i]] = img_buf[p_i]

        is_id = True
        for u in range(k):
            if cand[u] != u:
                is_id = False
                break
        if is_id:
            continue

        dup = False
        for prev_i in range(out_cnt):
            same = True
            for u in range(k):
                if out_gens[prev_i, u] != cand[u]:
                    same = False
                    break
            if same:
                dup = True
                break
        if not dup:
            for u in range(k):
                out_gens[out_cnt, u] = cand[u]
            out_cnt += 1

    return out_gens[:out_cnt].copy(), out_cnt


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
    if n_gens == 0:
        elems0 = np.empty((1, k), dtype=np.int32)
        for i in range(k):
            elems0[0, i] = i
        return elems0, 1, True

    elems = np.empty((max_order, k), dtype=np.int32)
    for i in range(k):
        elems[0, i] = i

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

    return elems[:count].copy(), count, True


@numba.njit(cache=True)
def _is_prefix_orbit_minimal_nb(
    vec: np.ndarray,
    d: int,
    elems: np.ndarray,
    n_elems: int,
) -> bool:
    """Check whether assigned prefix `vec[:d+1]` can extend to an orbit minimum.

    Args:
        vec (np.ndarray): Partially assigned integer code vector.
        d (int): Highest assigned vertex index (`0 <= d < k`).
        elems (np.ndarray): Closed permutation group array `(n_elems, k)`.
        n_elems (int): Group order.

    Returns:
        bool: `False` if some `g` already forces `vec[g] < vec` on `0 .. d`.
    """
    for e_i in range(1, n_elems):
        for idx in range(d + 1):
            img = elems[e_i, idx]
            if img > d:
                break
            v_orig = vec[idx]
            v_perm = vec[img]
            if v_orig != v_perm:
                if v_perm < v_orig:
                    return False
                break
    return True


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

    empty_gens = np.empty((0, k), dtype=np.int32)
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
        trimmed = gens[:n_gens].copy() if n_gens > 0 else empty_gens
        return True, trimmed, n_gens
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
                    return True, gens[:n_gens].copy(), n_gens
                vis[img] = True
                q[tail] = img
                tail += 1
            for pre_u in range(k):
                if gens[g_i, pre_u] == curr and not vis[pre_u]:
                    if pre_u == k - 1:
                        return True, gens[:n_gens].copy(), n_gens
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
    q_gens, q_ngens = _project_gens_twin_quotient_nb(
        parent_adj, parent_gens, parent_n_gens, k_prev
    )
    elems, n_elems, exact_grp = _close_group_bounded_nb(
        q_gens, q_ngens, k_prev, _MAX_EXACT_GROUP_ORDER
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
        if (
            exact_grp
            and n_elems > 1
            and not _is_prefix_orbit_minimal_nb(w_vec, d, elems, n_elems)
        ):
            continue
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
def _init_topology_config_search_nb(
    adj: np.ndarray,
    gens: np.ndarray,
    n_gens: int,
    n: int,
    max_rank: int,
    with_flavors: bool,
    canonical_flavors: bool,
    include_ugly: bool,
):
    """Initialize arrays for chunked canonical configuration backtracking.

    Args:
        adj (np.ndarray): Symmetric `(n, n)` `int32` edge-weight matrix.
        gens (np.ndarray): Automorphism generators of `adj`.
        n_gens (int): Generator count for `adj`.
        n (int): Number of vertices.
        max_rank (int): Maximum node rank `r_max`.
        with_flavors (bool): Whether flavor assignments are allowed.
        canonical_flavors (bool): Whether flavors are restricted to degree-1,
            unit-weight leaves (at most one per gauge node).
        include_ugly (bool): Whether `'Ugly'` quivers are retained.

    Returns:
        tuple: Initialization flag `is_valid` together with precomputed static
        and mutable backtracking buffers.
    """
    e_min = -1 if include_ugly else 0
    only_nb = np.full(n, -1, dtype=np.int32)
    can_be_flavor = np.zeros(n, dtype=np.bool_)
    ub = np.full(n, max_rank, dtype=np.int32)
    twin_prev = np.full(n, -1, dtype=np.int32)
    empty_elems = np.empty((1, max(1, n)), dtype=np.int32)
    max_cands = max(1, 2 * max_rank)
    cands = np.zeros((n, max_cands), dtype=np.int32)
    cand_lens = np.zeros(n, dtype=np.int32)
    rem_max_nf = np.zeros(n, dtype=np.int32)

    if n <= 1:
        return (
            False,
            e_min,
            only_nb,
            ub,
            twin_prev,
            empty_elems,
            1,
            True,
            cands,
            cand_lens,
            rem_max_nf,
        )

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
        if d_s == 1:
            only_nb[u] = last_v
        if with_flavors:
            if canonical_flavors:
                can_be_flavor[u] = d_s == 1 and d_w == 1
            else:
                can_be_flavor[u] = (d_s == 1 and d_w == 1) or (d_s >= 2)

    # AC-3 fixed-point rank upper-bound tightening:
    # Vertices that cannot be flavors must satisfy 2*r_u + e_min <= sum A_uv U_v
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
                return (
                    False,
                    e_min,
                    only_nb,
                    ub,
                    twin_prev,
                    empty_elems,
                    1,
                    True,
                    cands,
                    cand_lens,
                    rem_max_nf,
                )
            if new_u < ub[u]:
                ub[u] = new_u
                changed = True

    twin_prev = _compute_twin_prev_nb(adj, n)
    q_gens, q_ngens = _project_gens_twin_quotient_nb(adj, gens, n_gens, n)
    elems, n_elems, exact_grp = _close_group_bounded_nb(
        q_gens, q_ngens, n, _MAX_EXACT_GROUP_ORDER
    )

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
            return (
                False,
                e_min,
                only_nb,
                ub,
                twin_prev,
                elems,
                n_elems,
                exact_grp,
                cands,
                cand_lens,
                rem_max_nf,
            )
        cand_lens[u] = pos

    for u in range(n):
        s_rem = 0
        for v in range(n):
            if adj[u, v] > 0:
                s_rem += int(adj[u, v]) * ub[v]
        rem_max_nf[u] = s_rem

    return (
        True,
        e_min,
        only_nb,
        ub,
        twin_prev,
        elems,
        n_elems,
        exact_grp,
        cands,
        cand_lens,
        rem_max_nf,
    )


@numba.njit(cache=True)
def _next_config_chunk_nb(
    adj: np.ndarray,
    n: int,
    e_min: int,
    with_flavors: bool,
    canonical_flavors: bool,
    include_ugly: bool,
    exclude_scaled_affine: bool,
    min_cb: int,
    max_cb: int,
    min_hb: int,
    max_hb: int,
    only_nb: np.ndarray,
    ub: np.ndarray,
    twin_prev: np.ndarray,
    elems: np.ndarray,
    n_elems: int,
    exact_grp: bool,
    cands: np.ndarray,
    cand_lens: np.ndarray,
    d_arr: np.ndarray,
    ranks: np.ndarray,
    flavors: np.ndarray,
    codes: np.ndarray,
    idx_stack: np.ndarray,
    gauge_cnt_stack: np.ndarray,
    gauge_rsum_stack: np.ndarray,
    has_flavor_stack: np.ndarray,
    assigned_nf: np.ndarray,
    rem_max_nf: np.ndarray,
    attached_flavors: np.ndarray,
    placed: np.ndarray,
    seen_certs: np.ndarray,
    seen_cnt_arr: np.ndarray,
    out_ranks: np.ndarray,
    out_flavors: np.ndarray,
    out_fmask: np.ndarray,
    out_meta: np.ndarray,
    chunk_limit: int,
) -> tuple[int, np.ndarray]:
    """Advance the configuration backtracker until `chunk_limit` matches or end.

    Args:
        adj (np.ndarray): Symmetric `(n, n)` `int32` edge-weight matrix.
        n (int): Number of vertices.
        e_min (int): Minimum local node excess (`0` or `-1`).
        with_flavors (bool): Whether flavor assignments are allowed.
        canonical_flavors (bool): Whether flavors are canonical degree-1 leaves.
        include_ugly (bool): Whether `'Ugly'` quivers are retained.
        exclude_scaled_affine (bool): Whether scaled affine diagrams are
            excluded.
        min_cb (int): Minimum `dim_cb` (`-1` if unbounded).
        max_cb (int): Maximum `dim_cb` (`-1` if unbounded).
        min_hb (int): Minimum `dim_hb` (`-1` if unbounded).
        max_hb (int): Maximum `dim_hb` (`-1` if unbounded).
        only_nb (np.ndarray): Unique neighbor index for degree-1 vertices.
        ub (np.ndarray): Per-vertex AC-3 gauge rank upper bounds.
        twin_prev (np.ndarray): Predecessor twin vertex indices.
        elems (np.ndarray): Closed twin-quotient permutation group.
        n_elems (int): Number of elements in `elems`.
        exact_grp (bool): Whether `elems` closed within
            `_MAX_EXACT_GROUP_ORDER`.
        cands (np.ndarray): Candidate `(2 * r + f)` codes per vertex.
        cand_lens (np.ndarray): Active candidate count per vertex.
        d_arr (np.ndarray): 1-element `int32` array storing current depth `d`.
        ranks (np.ndarray): Active vertex rank buffer.
        flavors (np.ndarray): Active vertex flavor flag buffer.
        codes (np.ndarray): Active vertex code buffer.
        idx_stack (np.ndarray): Per-depth candidate cursor stack.
        gauge_cnt_stack (np.ndarray): Cumulative gauge node count stack.
        gauge_rsum_stack (np.ndarray): Cumulative gauge rank sum stack.
        has_flavor_stack (np.ndarray): Cumulative flavor presence stack.
        assigned_nf (np.ndarray): Assigned neighbor rank sum per vertex.
        rem_max_nf (np.ndarray): Remaining maximum neighbor capacity per vertex.
        attached_flavors (np.ndarray): Attached degree-1 flavor count per node.
        placed (np.ndarray): Active placement flag per depth.
        seen_certs (np.ndarray): Fallback canonical certificate table when
            `not exact_grp`.
        seen_cnt_arr (np.ndarray): 1-element `int32` counter for `seen_certs`.
        out_ranks (np.ndarray): Output page `(chunk_limit, n)` for node ranks.
        out_flavors (np.ndarray): Output page `(chunk_limit, n)` for flavors.
        out_fmask (np.ndarray): Output page `(chunk_limit,)` `int64` bitmasks
            when `n <= 62`.
        out_meta (np.ndarray): Output page `(chunk_limit, 3)` for
            `(dim_cb, dim_hb_code, status_code)`.
        chunk_limit (int): Maximum rows to fill (`0` counts without writing).

    Returns:
        tuple[int, np.ndarray]: Number of matched configurations in this call
        and the (possibly grown) `seen_certs` buffer.
    """
    g_vis = np.zeros(n, dtype=np.bool_)
    g_q = np.empty(n, dtype=np.int32)
    emitted = 0
    d = int(d_arr[0])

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

            is_ugly = has_local_ugly
            if not is_ugly and _check_collective_ugly_unitary_nb(
                adj, ranks, flavors, n
            ):
                if not include_ugly:
                    d -= 1
                    continue
                is_ugly = True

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

            is_canon = True
            if not exact_grp:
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
                n_seen = int(seen_cnt_arr[0])
                for s_i in range(n_seen):
                    same_c = True
                    for idx_c in range(cert_len):
                        if seen_certs[s_i, idx_c] != cert[idx_c]:
                            same_c = False
                            break
                    if same_c:
                        is_canon = False
                        break
                if is_canon:
                    if n_seen >= seen_certs.shape[0]:
                        new_cap = max(16, seen_certs.shape[0] * 2)
                        grown = np.empty((new_cap, cert_len), dtype=np.int32)
                        for r_i in range(n_seen):
                            for idx_c in range(cert_len):
                                grown[r_i, idx_c] = seen_certs[r_i, idx_c]
                        seen_certs = grown
                    for idx_c in range(cert_len):
                        seen_certs[n_seen, idx_c] = cert[idx_c]
                    seen_cnt_arr[0] = n_seen + 1

            if is_canon:
                if chunk_limit > 0:
                    fm = np.int64(0)
                    for i_o in range(n):
                        out_ranks[emitted, i_o] = ranks[i_o]
                        fv = flavors[i_o]
                        out_flavors[emitted, i_o] = fv
                        if n <= 62 and fv != 0:
                            fm |= np.int64(1) << np.int64(i_o)
                    out_fmask[emitted] = fm
                    out_meta[emitted, 0] = cb_val
                    out_meta[emitted, 1] = hb_code
                    out_meta[emitted, 2] = 1 if is_ugly else 0
                emitted += 1
                d -= 1
                if chunk_limit > 0 and emitted >= chunk_limit:
                    d_arr[0] = d
                    return emitted, seen_certs
                continue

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

        tp = twin_prev[d]
        if tp >= 0 and code < codes[tp]:
            continue

        codes[d] = code
        if (
            exact_grp
            and n_elems > 1
            and not _is_prefix_orbit_minimal_nb(codes, d, elems, n_elems)
        ):
            continue

        r_val = code >> 1
        f_val = code & 1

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

        if f_val == 0:
            max_nf_d = assigned_nf[d] + rem_max_nf[d]
            if max_nf_d < 2 * r_val + e_min:
                continue

        new_g_cnt = gauge_cnt_stack[d] + (0 if f_val != 0 else 1)
        new_g_rsum = gauge_rsum_stack[d] + (0 if f_val != 0 else r_val)
        new_has_fl = has_flavor_stack[d] or (f_val != 0)

        if max_cb >= 0:
            min_future_gauge = 0 if with_flavors else (n - 1 - d)
            dec_ub = 0 if new_has_fl else 1
            if (new_g_rsum + min_future_gauge - dec_ub) > max_cb:
                continue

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

        ranks[d] = r_val
        flavors[d] = np.uint8(f_val)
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

    d_arr[0] = -1
    return emitted, seen_certs


@numba.njit(cache=True)
def _count_configs_for_topology_nb(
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
) -> int:
    """Count admissible canonical configurations on `adj` without allocations.

    Args:
        adj (np.ndarray): Symmetric `(n, n)` `int32` edge-weight matrix.
        gens (np.ndarray): Automorphism generators of `adj`.
        n_gens (int): Generator count for `adj`.
        n (int): Number of vertices.
        max_rank (int): Maximum node rank `r_max`.
        with_flavors (bool): Whether flavor assignments are allowed.
        canonical_flavors (bool): Whether flavors are canonical degree-1 leaves.
        include_ugly (bool): Whether `'Ugly'` quivers are retained.
        exclude_scaled_affine (bool): Whether scaled affine diagrams are
            excluded.
        min_cb (int): Minimum `dim_cb` (`-1` if unbounded).
        max_cb (int): Maximum `dim_cb` (`-1` if unbounded).
        min_hb (int): Minimum `dim_hb` (`-1` if unbounded).
        max_hb (int): Maximum `dim_hb` (`-1` if unbounded).

    Returns:
        int: Total number of admissible canonical configurations on `adj`.
    """
    (
        is_valid,
        e_min,
        only_nb,
        ub,
        twin_prev,
        elems,
        n_elems,
        exact_grp,
        cands,
        cand_lens,
        rem_max_nf,
    ) = _init_topology_config_search_nb(
        adj,
        gens,
        n_gens,
        n,
        max_rank,
        with_flavors,
        canonical_flavors,
        include_ugly,
    )
    if not is_valid:
        return 0

    d_arr = np.zeros(1, dtype=np.int32)
    ranks = np.zeros(n, dtype=np.int32)
    flavors = np.zeros(n, dtype=np.uint8)
    codes = np.zeros(n, dtype=np.int32)
    idx_stack = np.zeros(n + 1, dtype=np.int32)
    gauge_cnt_stack = np.zeros(n + 1, dtype=np.int32)
    gauge_rsum_stack = np.zeros(n + 1, dtype=np.int32)
    has_flavor_stack = np.zeros(n + 1, dtype=np.bool_)
    assigned_nf = np.zeros(n, dtype=np.int32)
    attached_flavors = np.zeros(n, dtype=np.int32)
    placed = np.zeros(n, dtype=np.bool_)
    cert_len = max(1, n + n * (n - 1) // 2)
    seen_certs = np.empty((1, cert_len), dtype=np.int32)
    seen_cnt_arr = np.zeros(1, dtype=np.int32)
    dummy_r = np.empty((1, n), dtype=np.int32)
    dummy_f = np.empty((1, n), dtype=np.uint8)
    dummy_fm = np.empty(1, dtype=np.int64)
    dummy_m = np.empty((1, 3), dtype=np.int32)

    total, _ = _next_config_chunk_nb(
        adj,
        n,
        e_min,
        with_flavors,
        canonical_flavors,
        include_ugly,
        exclude_scaled_affine,
        min_cb,
        max_cb,
        min_hb,
        max_hb,
        only_nb,
        ub,
        twin_prev,
        elems,
        n_elems,
        exact_grp,
        cands,
        cand_lens,
        d_arr,
        ranks,
        flavors,
        codes,
        idx_stack,
        gauge_cnt_stack,
        gauge_rsum_stack,
        has_flavor_stack,
        assigned_nf,
        rem_max_nf,
        attached_flavors,
        placed,
        seen_certs,
        seen_cnt_arr,
        dummy_r,
        dummy_f,
        dummy_fm,
        dummy_m,
        0,
    )
    return int(total)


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
    (
        is_valid,
        e_min,
        only_nb,
        ub,
        twin_prev,
        elems,
        n_elems,
        exact_grp,
        cands,
        cand_lens,
        rem_max_nf,
    ) = _init_topology_config_search_nb(
        adj,
        gens,
        n_gens,
        n,
        max_rank,
        with_flavors,
        canonical_flavors,
        include_ugly,
    )
    if not is_valid:
        return results

    d_arr = np.zeros(1, dtype=np.int32)
    ranks = np.zeros(n, dtype=np.int32)
    flavors = np.zeros(n, dtype=np.uint8)
    codes = np.zeros(n, dtype=np.int32)
    idx_stack = np.zeros(n + 1, dtype=np.int32)
    gauge_cnt_stack = np.zeros(n + 1, dtype=np.int32)
    gauge_rsum_stack = np.zeros(n + 1, dtype=np.int32)
    has_flavor_stack = np.zeros(n + 1, dtype=np.bool_)
    assigned_nf = np.zeros(n, dtype=np.int32)
    attached_flavors = np.zeros(n, dtype=np.int32)
    placed = np.zeros(n, dtype=np.bool_)
    cert_len = max(1, n + n * (n - 1) // 2)
    seen_certs = np.empty((1, cert_len), dtype=np.int32)
    seen_cnt_arr = np.zeros(1, dtype=np.int32)
    out_r = np.empty((_CONFIG_CHUNK_SIZE, n), dtype=np.int32)
    out_f = np.empty((_CONFIG_CHUNK_SIZE, n), dtype=np.uint8)
    out_fm = np.empty(_CONFIG_CHUNK_SIZE, dtype=np.int64)
    out_m = np.empty((_CONFIG_CHUNK_SIZE, 3), dtype=np.int32)

    while d_arr[0] >= 0:
        cnt, seen_certs = _next_config_chunk_nb(
            adj,
            n,
            e_min,
            with_flavors,
            canonical_flavors,
            include_ugly,
            exclude_scaled_affine,
            min_cb,
            max_cb,
            min_hb,
            max_hb,
            only_nb,
            ub,
            twin_prev,
            elems,
            n_elems,
            exact_grp,
            cands,
            cand_lens,
            d_arr,
            ranks,
            flavors,
            codes,
            idx_stack,
            gauge_cnt_stack,
            gauge_rsum_stack,
            has_flavor_stack,
            assigned_nf,
            rem_max_nf,
            attached_flavors,
            placed,
            seen_certs,
            seen_cnt_arr,
            out_r,
            out_f,
            out_fm,
            out_m,
            _CONFIG_CHUNK_SIZE,
        )
        for i in range(cnt):
            results.append(
                (
                    out_r[i].copy(),
                    out_f[i].copy(),
                    int(out_m[i, 0]),
                    int(out_m[i, 1]),
                    int(out_m[i, 2]),
                )
            )
    return results


def _validate_multigraph_args(
    n_nodes: int,
    max_edges: int,
    max_loops: int | None,
    max_total_edges: int | None,
) -> None:
    """Validate arguments for connected multigraph generation.

    Args:
        n_nodes (int): Number of vertices (`n_nodes >= 1`).
        max_edges (int): Maximum edge multiplicity (`max_edges >= 1`).
        max_loops (int | None): Optional non-negative cycle-rank bound.
        max_total_edges (int | None): Optional non-negative total weight bound.

    Raises:
        ValueError: If any parameter violates integer type or sign bounds.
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


def _iter_multigraph_states_dfs(
    n_nodes: int,
    max_edges: int = 1,
    *,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
) -> Generator[tuple[np.ndarray, np.ndarray, int]]:
    """Stream `(adj, gens, n_gens)` via `O(n_nodes)`-memory McKay DFS traversal.

    Because McKay canonical vertex deletion defines a unique parent on `k - 1`
    vertices for every connected `k`-vertex multigraph, traversing the
    augmentation tree depth-first retains at most one sibling list per depth
    `1 <= k < n_nodes` instead of materializing full breadth-first frontiers.

    Args:
        n_nodes (int): Number of vertices (`n_nodes >= 1`).
        max_edges (int, optional): Maximum edge multiplicity per pair of
            vertices. Defaults to `1`.
        max_loops (int | None, optional): Optional upper bound on the cycle
            rank `b_1 = |E_simple| - n_nodes + 1` (`0` restricts to trees).
            Defaults to `None`.
        max_total_edges (int | None, optional): Optional upper bound on the sum
            of all edge multiplicities `sum_{i < j} A_ij`. Defaults to `None`.

    Yields:
        tuple[np.ndarray, np.ndarray, int]: Canonical `(adj, gens, n_gens)`
        tuples for pairwise non-isomorphic connected multigraphs on `n_nodes`.
    """
    _validate_multigraph_args(n_nodes, max_edges, max_loops, max_total_edges)

    if max_total_edges is not None and max_total_edges < n_nodes - 1:
        return

    adj1 = np.zeros((1, 1), dtype=np.int32)
    gens1 = np.empty((0, 1), dtype=np.int32)
    if n_nodes == 1:
        yield (adj1, gens1, 0)
        return

    eff_max_loops = -1 if max_loops is None else int(max_loops)
    eff_max_tot = -1 if max_total_edges is None else int(max_total_edges)

    # Stack entries: (k_curr, children_list, next_child_idx)
    root_cap = (eff_max_tot - (n_nodes - 2)) if eff_max_tot >= 0 else -1
    if eff_max_tot >= 0 and root_cap < 0:
        return
    lvl2 = _expand_single_parent_nb(
        adj1, gens1, 0, 1, max_edges, 0, 0, eff_max_loops, root_cap
    )
    if not lvl2:
        return
    if n_nodes == 2:
        for c_adj, c_gens, c_ngens, _, _ in lvl2:
            yield (c_adj, c_gens, c_ngens)
        return

    stack: list[
        tuple[int, list[tuple[np.ndarray, np.ndarray, int, int, int]], int]
    ] = [(2, list(lvl2), 0)]

    while stack:
        k_curr, nodes_k, idx_k = stack[-1]
        if idx_k >= len(nodes_k):
            stack.pop()
            continue

        p_adj, p_gens, p_ngens, p_loops, p_wsum = nodes_k[idx_k]
        stack[-1] = (k_curr, nodes_k, idx_k + 1)

        rem_steps = n_nodes - 1 - k_curr
        step_tot_cap = (eff_max_tot - rem_steps) if eff_max_tot >= 0 else -1
        if eff_max_tot >= 0 and p_wsum > step_tot_cap:
            continue

        children = _expand_single_parent_nb(
            p_adj,
            p_gens,
            p_ngens,
            k_curr,
            max_edges,
            p_loops,
            p_wsum,
            eff_max_loops,
            step_tot_cap,
        )
        if not children:
            continue

        if k_curr + 1 == n_nodes:
            for c_adj, c_gens, c_ngens, _, _ in children:
                yield (c_adj, c_gens, c_ngens)
        else:
            stack.append((k_curr + 1, list(children), 0))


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
    _validate_multigraph_args(n_nodes, max_edges, max_loops, max_total_edges)
    return list(
        _iter_multigraph_states_dfs(
            n_nodes,
            max_edges=max_edges,
            max_loops=max_loops,
            max_total_edges=max_total_edges,
        )
    )


def _adj_to_nx_graph(adj: np.ndarray, n_nodes: int) -> nx.Graph:
    """Build an undirected weighted `networkx.Graph` from an adjacency matrix.

    Args:
        adj (np.ndarray): Symmetric `(n_nodes, n_nodes)` `int32` matrix.
        n_nodes (int): Number of vertices.

    Returns:
        nx.Graph: Undirected weighted graph on `0 .. n_nodes - 1`.
    """
    g = nx.Graph()
    g.add_nodes_from(range(n_nodes))
    for u in range(n_nodes):
        for v in range(u + 1, n_nodes):
            w = int(adj[u, v])
            if w > 0:
                g.add_edge(u, v, weight=w)
    return g


def generate_connected_multigraphs(
    n_nodes: int,
    max_edges: int = 1,
    *,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
    as_networkx: bool = False,
    as_iterator: bool = False,
) -> list[np.ndarray] | list[nx.Graph] | Iterator[np.ndarray | nx.Graph]:
    """Enumerate all non-isomorphic connected multigraphs on `n_nodes` vertices.

    Constructs pairwise non-isomorphic undirected loop-free connected graphs on
    `{0, ..., n_nodes - 1}` with integer edge weights in `{1, ..., max_edges}`
    by stateless McKay canonical vertex augmentation and 1-WL partition
    refinement. Supports arbitrary `n_nodes >= 1` without relying on static
    graph atlases, and streams in `O(n_nodes)` memory when `as_iterator=True`.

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
        as_networkx (bool, optional): If `True`, produces `networkx.Graph`
            instances with `weight` edge attributes; if `False`, produces
            symmetric `(n_nodes, n_nodes)` `int32` NumPy adjacency matrices.
            Defaults to `False`.
        as_iterator (bool, optional): If `True`, returns a lazy depth-first
            iterator using `O(n_nodes)` memory; if `False`, materializes and
            returns a list. Defaults to `False`.

    Returns:
        list[np.ndarray] | list[nx.Graph] | Iterator[np.ndarray | nx.Graph]:
        Pairwise non-isomorphic connected edge-weighted multigraphs.

    Raises:
        ValueError: If `n_nodes < 1`, `max_edges < 1`, `max_loops < 0`,
            `max_total_edges < 0`, or boolean flags are not `bool`.
    """
    _validate_multigraph_args(n_nodes, max_edges, max_loops, max_total_edges)
    if not isinstance(as_networkx, bool):
        raise ValueError(
            f"as_networkx must be a bool, got {as_networkx!r}."
        )
    if not isinstance(as_iterator, bool):
        raise ValueError(
            f"as_iterator must be a bool, got {as_iterator!r}."
        )

    def _stream() -> Generator[np.ndarray | nx.Graph]:
        """Yield connected multigraphs depth-first as matrices or graphs.

        Yields:
            np.ndarray | nx.Graph: Connected multigraph adjacency matrix or
            weighted `networkx.Graph`.
        """
        for adj, _, _ in _iter_multigraph_states_dfs(
            n_nodes,
            max_edges=max_edges,
            max_loops=max_loops,
            max_total_edges=max_total_edges,
        ):
            if as_networkx:
                yield _adj_to_nx_graph(adj, n_nodes)
            else:
                yield adj

    if as_iterator:
        return _stream()
    return list(_stream())


def make_compact_quiver_key(
    configs: Sequence[Sequence[Any]],
    adj: Sequence[Sequence[int]],
) -> bytes:
    """Encode `(configs, adjacency_matrix)` into a compact lossless `bytes` key.

    Args:
        configs (Sequence[Sequence[Any]]): Sequence of `(rank, is_flavor)`
            node pairs.
        adj (Sequence[Sequence[int]]): Symmetric integer adjacency matrix.

    Returns:
        bytes: Deterministic collision-free binary key (`~46 B` at `n = 8`).
    """
    n = len(configs)
    ranks = [int(c[0]) for c in configs]
    fmask = 0
    for idx, c in enumerate(configs):
        if bool(c[1]):
            fmask |= 1 << idx

    max_r = max(ranks, default=0)
    upper: list[int] = []
    max_w = 0
    for u in range(n):
        row_u = adj[u]
        for v in range(u + 1, n):
            w = int(row_u[v])
            upper.append(w)
            if w > max_w:
                max_w = w

    if n <= 64 and max_r <= 255 and max_w <= 255:
        return (
            b"\x01"
            + bytes((n,))
            + fmask.to_bytes(8, "little")
            + bytes(ranks)
            + bytes(upper)
        )

    edges_tok = ",".join(
        f"{u}-{v}-{int(adj[u][v])}"
        for u in range(n)
        for v in range(u + 1, n)
        if int(adj[u][v]) > 0
    )
    ranks_tok = ",".join(str(r) for r in ranks)
    raw = f"{n}:{fmask}:{ranks_tok}:{edges_tok}".encode("ascii")
    return b"\x02" + zlib.compress(raw, level=6)


class _TopologyShared:
    """Shared multigraph topology representation reused across rank assignments.

    Attributes:
        n (int): Number of vertices.
        edges (tuple[tuple[int, int, int], ...]): Sorted undirected weighted
            edge tuples `(u, v, w)` with `u < v`.
        upper_tri_bytes (bytes | None): Upper-triangle byte slice when all
            weights satisfy `w <= 255` and `n <= 64`, else `None`.
    """

    __slots__ = ("_adj_list", "edges", "n", "upper_tri_bytes")

    def __init__(self, adj: np.ndarray, n: int) -> None:
        """Build shared topology data from a symmetric adjacency matrix.

        Args:
            adj (np.ndarray): Symmetric `(n, n)` `int32` adjacency matrix.
            n (int): Number of vertices.
        """
        self.n: int = n
        edges_buf: list[tuple[int, int, int]] = []
        upper_buf: list[int] = []
        max_w = 0
        for u in range(n):
            for v in range(u + 1, n):
                w = int(adj[u, v])
                upper_buf.append(w)
                if w > 0:
                    edges_buf.append((u, v, w))
                    if w > max_w:
                        max_w = w
        self.edges: tuple[tuple[int, int, int], ...] = tuple(edges_buf)
        self.upper_tri_bytes: bytes | None = (
            bytes(upper_buf) if (n <= 64 and max_w <= 255) else None
        )
        self._adj_list: list[list[int]] | None = None

    @property
    def adjacency_matrix(self) -> list[list[int]]:
        """Materialize the symmetric `n x n` Python adjacency matrix on demand.

        Returns:
            list[list[int]]: Symmetric integer adjacency matrix.
        """
        if self._adj_list is None:
            mat = [[0] * self.n for _ in range(self.n)]
            for u, v, w in self.edges:
                mat[u][v] = w
                mat[v][u] = w
            self._adj_list = mat
        return self._adj_list


class QuiverSpec(Mapping[str, Any]):
    """Lightweight slotted flyweight specification of a connected quiver.

    Packs per-quiver vertex ranks and flavor bitmasks in `~144` bytes while
    sharing a single `_TopologyShared` descriptor across all configurations on
    the same multigraph. Implements `Mapping[str, Any]` for key-compatible
    access (`"configs"`, `"edges"`, `"adjacency_matrix"`, `"dim_cb"`,
    `"dim_hb"`, `"classification"`) and hydrates `Quiver` objects on demand.
    """

    __slots__ = (
        "_ranks",
        "_topo",
        "dim_cb",
        "dim_hb",
        "flavor_mask",
        "is_ugly",
    )

    _KEYS: tuple[str, ...] = (
        "configs",
        "edges",
        "adjacency_matrix",
        "dim_cb",
        "dim_hb",
        "classification",
    )

    def __init__(
        self,
        topo: _TopologyShared,
        ranks: bytes | tuple[int, ...],
        flavor_mask: int,
        dim_cb: int,
        dim_hb: int | None,
        is_ugly: bool,
    ) -> None:
        """Initialize a slotted `QuiverSpec`.

        Args:
            topo (_TopologyShared): Shared multigraph topology descriptor.
            ranks (bytes | tuple[int, ...]): Positive node ranks (`bytes` when
                `max_rank <= 255`, otherwise `tuple[int, ...]`).
            flavor_mask (int): Bitmask whose `i`-th bit is `1` when vertex `i`
                is a flavor node.
            dim_cb (int): Quaternionic Coulomb branch dimension.
            dim_hb (int | None): Quaternionic Higgs branch dimension, or `None`
                under incomplete Higgsing.
            is_ugly (bool): `True` if classified `'Ugly'`, `False` if `'Good'`.
        """
        self._topo = topo
        self._ranks = ranks
        self.flavor_mask = int(flavor_mask)
        self.dim_cb = int(dim_cb)
        self.dim_hb = None if dim_hb is None else int(dim_hb)
        self.is_ugly = bool(is_ugly)

    @property
    def n_nodes(self) -> int:
        """Return the total number of vertices in this quiver specification.

        Returns:
            int: Vertex count `n`.
        """
        return self._topo.n

    @property
    def configs(self) -> tuple[tuple[int, bool], ...]:
        """Return `(rank, is_flavor)` pairs for all vertices `0 .. n - 1`.

        Returns:
            tuple[tuple[int, bool], ...]: Node configuration tuple.
        """
        fmask = self.flavor_mask
        return tuple(
            (int(r), bool((fmask >> i) & 1))
            for i, r in enumerate(self._ranks)
        )

    @property
    def edges(self) -> list[tuple[int, int, int]]:
        """Return weighted undirected edge tuples `(u, v, weight)`.

        Returns:
            list[tuple[int, int, int]]: Weighted edge list.
        """
        return list(self._topo.edges)

    @property
    def adjacency_matrix(self) -> list[list[int]]:
        """Return the symmetric `n x n` integer adjacency matrix.

        Returns:
            list[list[int]]: Symmetric adjacency matrix.
        """
        return self._topo.adjacency_matrix

    @property
    def classification(self) -> str:
        """Return the Gaiotto--Witten balance status (`'Good'` or `'Ugly'`).

        Returns:
            str: Balance status label.
        """
        return "Ugly" if self.is_ugly else "Good"

    def to_quiver(self) -> Quiver:
        """Hydrate a live `mqtools.Quiver` object from this specification.

        Returns:
            Quiver: Connected unitary `Quiver` instance.
        """
        fmask = self.flavor_mask
        nodes = [
            QuiverNode(rank=int(r), is_flavor=bool((fmask >> i) & 1))
            for i, r in enumerate(self._ranks)
        ]
        return Quiver(nodes, list(self._topo.edges))

    def to_dict(self) -> dict[str, Any]:
        """Materialize a standard 6-key specification dictionary.

        Returns:
            dict[str, Any]: Specification dictionary with keys `"configs"`,
            `"edges"`, `"adjacency_matrix"`, `"dim_cb"`, `"dim_hb"`, and
            `"classification"`.
        """
        return {
            "configs": self.configs,
            "edges": self.edges,
            "adjacency_matrix": self.adjacency_matrix,
            "dim_cb": self.dim_cb,
            "dim_hb": self.dim_hb,
            "classification": self.classification,
        }

    def compact_key(self) -> bytes:
        """Return the deterministic compact `bytes` key for deduplication.

        Returns:
            bytes: Collision-free binary key matching `make_compact_quiver_key`.
        """
        n = self._topo.n
        ut = self._topo.upper_tri_bytes
        if ut is not None and isinstance(self._ranks, bytes) and n <= 64:
            return (
                b"\x01"
                + bytes((n,))
                + self.flavor_mask.to_bytes(8, "little")
                + self._ranks
                + ut
            )
        edges_tok = ",".join(f"{u}-{v}-{w}" for u, v, w in self._topo.edges)
        ranks_tok = ",".join(str(int(r)) for r in self._ranks)
        raw = f"{n}:{self.flavor_mask}:{ranks_tok}:{edges_tok}".encode("ascii")
        return b"\x02" + zlib.compress(raw, level=6)

    def _sort_key(
        self,
    ) -> tuple[
        int,
        int,
        tuple[tuple[int, bool], ...],
        tuple[tuple[int, int, int], ...],
        tuple[tuple[int, bool], ...],
    ]:
        """Build the canonical global ordering key used when `sort=True`.

        Returns:
            tuple: Canonical sort key tuple.
        """
        cfgs = self.configs
        return (
            self.dim_cb,
            -1 if self.dim_hb is None else self.dim_hb,
            tuple(sorted(cfgs)),
            self._topo.edges,
            cfgs,
        )

    def __getitem__(self, key: str) -> Any:
        """Look up a specification field by dictionary key.

        Args:
            key (str): Field name (`"configs"`, `"edges"`,
                `"adjacency_matrix"`, `"dim_cb"`, `"dim_hb"`, or
                `"classification"`).

        Returns:
            Any: Requested field value.

        Raises:
            KeyError: If `key` is not a recognized specification field.
        """
        if key == "configs":
            return self.configs
        if key == "edges":
            return self.edges
        if key == "adjacency_matrix":
            return self.adjacency_matrix
        if key == "dim_cb":
            return self.dim_cb
        if key == "dim_hb":
            return self.dim_hb
        if key == "classification":
            return self.classification
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        """Iterate over the 6 standard specification dictionary keys.

        Returns:
            Iterator[str]: Key iterator.
        """
        return iter(self._KEYS)

    def __len__(self) -> int:
        """Return the number of specification mapping keys (`6`).

        Returns:
            int: Mapping key count (`6`).
        """
        return 6

    def __getstate__(
        self,
    ) -> tuple[
        int,
        tuple[tuple[int, int, int], ...],
        bytes | tuple[int, ...],
        int,
        int,
        int | None,
        bool,
    ]:
        """Serialize compact state for low-overhead multiprocessing IPC.

        Returns:
            tuple: Compact picklable state tuple.
        """
        return (
            self._topo.n,
            self._topo.edges,
            self._ranks,
            self.flavor_mask,
            self.dim_cb,
            self.dim_hb,
            self.is_ugly,
        )

    def __setstate__(
        self,
        state: tuple[
            int,
            tuple[tuple[int, int, int], ...],
            bytes | tuple[int, ...],
            int,
            int,
            int | None,
            bool,
        ],
    ) -> None:
        """Restore `QuiverSpec` from a compact pickled state tuple.

        Args:
            state (tuple): Pickled state produced by `__getstate__`.
        """
        n, edges, ranks, fmask, cb_val, hb_val, ugly = state
        topo = _TopologyShared.__new__(_TopologyShared)
        topo.n = n
        topo.edges = edges
        topo._adj_list = None
        topo.upper_tri_bytes = None
        self._topo = topo
        self._ranks = ranks
        self.flavor_mask = fmask
        self.dim_cb = cb_val
        self.dim_hb = hb_val
        self.is_ugly = ugly

    def __repr__(self) -> str:
        """Return a concise summary string for this quiver specification.

        Returns:
            str: String representation of `QuiverSpec`.
        """
        return (
            f"QuiverSpec(n_nodes={self.n_nodes}, dim_cb={self.dim_cb}, "
            f"dim_hb={self.dim_hb}, status={self.classification!r})"
        )


class ConnectedQuiverDatabase:
    """Generator for databases of connected 3d N=4 unitary magnetic quivers.

    Enumerates pairwise non-isomorphic connected loop-free unitary quivers on
    `n_nodes` vertices with node ranks in `{1, ..., max_rank}` and edge
    multiplicities in `{1, ..., max_edges}` subject to Gaiotto--Witten balance
    and moduli-space dimension bounds. Combines McKay canonical vertex
    augmentation, AC-3 fixed-point rank-bound propagation, and `Aut(G)`-orbit
    backtracking without instantiating rejected `Quiver` objects. Setting
    `sort=False` (or using `.stream_quivers()` / `.stream_specs()`) streams
    entries in `O(n_nodes)` memory without caching the full catalog in RAM.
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
        sort: bool = True,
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
            sort (bool, optional): If `True`, sorts and caches the catalog by
                `(dim_cb, dim_hb, ...)`; if `False`, streams on demand in
                `O(n_nodes)` memory without caching. Defaults to `True`.

        Raises:
            ValueError: If `n_nodes < 1`, `max_rank < 1`, `max_edges < 1`,
                `max_loops` / `max_total_edges` is negative, or `sort` is not
                a `bool`.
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
        _validate_multigraph_args(
            n_nodes, max_edges, max_loops, max_total_edges
        )
        if not isinstance(sort, bool):
            raise ValueError(f"sort must be a bool, got {sort!r}.")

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
        self.sort = bool(sort)
        self._specs_cache: list[QuiverSpec] | None = None

    def _effective_dim_bounds(self) -> tuple[bool, int, int, int, int]:
        """Validate dimension bounds and resolve integer sentinel values.

        Returns:
            tuple[bool, int, int, int, int]: `(can_have_matches, eff_min_cb,
            eff_max_cb, eff_min_hb, eff_max_hb)`.
        """
        if self.n_nodes == 1:
            return False, -1, -1, -1, -1
        if (
            not self.with_flavors
            and self.max_cb is not None
            and self.max_cb < self.n_nodes - 1
        ):
            return False, -1, -1, -1, -1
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
            return False, -1, -1, -1, -1

        eff_min_cb = -1 if self.min_cb is None else max(0, int(self.min_cb))
        eff_max_cb = -1 if self.max_cb is None else int(self.max_cb)
        eff_min_hb = -1 if self.min_hb is None else max(0, int(self.min_hb))
        eff_max_hb = -1 if self.max_hb is None else int(self.max_hb)
        return True, eff_min_cb, eff_max_cb, eff_min_hb, eff_max_hb

    def stream_specs(self) -> Generator[QuiverSpec]:
        """Stream slotted `QuiverSpec` objects on demand in `O(n_nodes)` memory.

        Traverses multigraph topologies depth-first and resumes Numba rank
        backtracking in fixed-size `4096`-row pages without populating
        `self._specs_cache`.

        Yields:
            QuiverSpec: Lightweight flyweight quiver specification object.
        """
        ok, eff_min_cb, eff_max_cb, eff_min_hb, eff_max_hb = (
            self._effective_dim_bounds()
        )
        if not ok:
            return

        n = self.n_nodes
        use_bytes_ranks = self.max_rank <= 255
        use_fast_fmask = n <= 62
        out_r = np.empty((_CONFIG_CHUNK_SIZE, n), dtype=np.int32)
        out_f = np.empty((_CONFIG_CHUNK_SIZE, n), dtype=np.uint8)
        out_fm = np.empty(_CONFIG_CHUNK_SIZE, dtype=np.int64)
        out_m = np.empty((_CONFIG_CHUNK_SIZE, 3), dtype=np.int32)
        cert_len = max(1, n + n * (n - 1) // 2)

        for adj, gens, n_gens in _iter_multigraph_states_dfs(
            n,
            max_edges=self.max_edges,
            max_loops=self.max_loops,
            max_total_edges=self.max_total_edges,
        ):
            (
                is_valid,
                e_min,
                only_nb,
                ub,
                twin_prev,
                elems,
                n_elems,
                exact_grp,
                cands,
                cand_lens,
                rem_max_nf,
            ) = _init_topology_config_search_nb(
                adj,
                gens,
                n_gens,
                n,
                self.max_rank,
                self.with_flavors,
                self.canonical_flavors,
                self.include_ugly,
            )
            if not is_valid:
                continue

            d_arr = np.zeros(1, dtype=np.int32)
            ranks = np.zeros(n, dtype=np.int32)
            flavors = np.zeros(n, dtype=np.uint8)
            codes = np.zeros(n, dtype=np.int32)
            idx_stack = np.zeros(n + 1, dtype=np.int32)
            gauge_cnt_stack = np.zeros(n + 1, dtype=np.int32)
            gauge_rsum_stack = np.zeros(n + 1, dtype=np.int32)
            has_flavor_stack = np.zeros(n + 1, dtype=np.bool_)
            assigned_nf = np.zeros(n, dtype=np.int32)
            attached_flavors = np.zeros(n, dtype=np.int32)
            placed = np.zeros(n, dtype=np.bool_)
            seen_certs = np.empty((1, cert_len), dtype=np.int32)
            seen_cnt_arr = np.zeros(1, dtype=np.int32)
            topo_shared: _TopologyShared | None = None

            while d_arr[0] >= 0:
                cnt, seen_certs = _next_config_chunk_nb(
                    adj,
                    n,
                    e_min,
                    self.with_flavors,
                    self.canonical_flavors,
                    self.include_ugly,
                    self.exclude_scaled_affine,
                    eff_min_cb,
                    eff_max_cb,
                    eff_min_hb,
                    eff_max_hb,
                    only_nb,
                    ub,
                    twin_prev,
                    elems,
                    n_elems,
                    exact_grp,
                    cands,
                    cand_lens,
                    d_arr,
                    ranks,
                    flavors,
                    codes,
                    idx_stack,
                    gauge_cnt_stack,
                    gauge_rsum_stack,
                    has_flavor_stack,
                    assigned_nf,
                    rem_max_nf,
                    attached_flavors,
                    placed,
                    seen_certs,
                    seen_cnt_arr,
                    out_r,
                    out_f,
                    out_fm,
                    out_m,
                    _CONFIG_CHUNK_SIZE,
                )
                if cnt <= 0:
                    continue
                if topo_shared is None:
                    topo_shared = _TopologyShared(adj, n)
                metas_py = out_m[:cnt].tolist()
                if use_bytes_ranks:
                    raw_r_bytes = np.ascontiguousarray(
                        out_r[:cnt], dtype=np.uint8
                    ).tobytes()
                else:
                    ranks_rows_py = out_r[:cnt].tolist()
                if use_fast_fmask:
                    fmasks_py = out_fm[:cnt].tolist()
                else:
                    fl_rows_py = out_f[:cnt].tolist()

                for i in range(cnt):
                    if use_bytes_ranks:
                        st_b = i * n
                        r_packed: bytes | tuple[int, ...] = raw_r_bytes[
                            st_b : st_b + n
                        ]
                    else:
                        r_packed = tuple(ranks_rows_py[i])
                    if use_fast_fmask:
                        fmask = fmasks_py[i]
                    else:
                        fmask = 0
                        for j, fv in enumerate(fl_rows_py[i]):
                            if fv:
                                fmask |= 1 << j
                    cb_c, hb_c, ug_c = metas_py[i]
                    yield QuiverSpec(
                        topo=topo_shared,
                        ranks=r_packed,
                        flavor_mask=fmask,
                        dim_cb=cb_c,
                        dim_hb=None if hb_c < 0 else hb_c,
                        is_ugly=bool(ug_c),
                    )

    def stream_quivers(self) -> Generator[Quiver]:
        """Stream `Quiver` instances on demand in `O(n_nodes)` memory.

        Yields:
            Quiver: Connected unitary `Quiver` instance.
        """
        for spec in self.stream_specs():
            yield spec.to_quiver()

    def _compute_sorted_specs(self) -> list[QuiverSpec]:
        """Materialize and sort all valid `QuiverSpec` objects.

        Returns:
            list[QuiverSpec]: Sorted list of compact `QuiverSpec` objects.
        """
        if self._specs_cache is not None:
            return self._specs_cache

        specs = list(self.stream_specs())
        specs.sort(key=QuiverSpec._sort_key)
        self._specs_cache = specs
        return specs

    @staticmethod
    def _spec_to_quiver(spec: Mapping[str, Any]) -> Quiver:
        """Instantiate a `Quiver` object from a specification mapping.

        Args:
            spec (Mapping[str, Any]): `QuiverSpec` or dictionary containing
                `"configs"` and `"edges"`.

        Returns:
            Quiver: Hydrated `Quiver` instance.
        """
        if isinstance(spec, QuiverSpec):
            return spec.to_quiver()
        nodes = [
            QuiverNode(rank=r, is_flavor=is_fl) for r, is_fl in spec["configs"]
        ]
        return Quiver(nodes, list(spec["edges"]))

    def iter_specs(self) -> Generator[dict[str, Any]]:
        """Generate specification dictionaries for admissible quivers.

        Streams without caching when `self.sort` is `False`.

        Yields:
            dict[str, Any]: Dictionary with keys `"configs"`, `"edges"`,
            `"adjacency_matrix"`, `"dim_cb"`, `"dim_hb"`, and
            `"classification"`.
        """
        if not self.sort and self._specs_cache is None:
            for spec in self.stream_specs():
                yield spec.to_dict()
            return
        for spec in self._compute_sorted_specs():
            yield spec.to_dict()

    def to_specs(self) -> list[dict[str, Any]]:
        """Materialize all admissible quiver specification dictionaries.

        Returns:
            list[dict[str, Any]]: List of specification dictionaries.
        """
        return list(self.iter_specs())

    def iter_quivers(self) -> Generator[Quiver]:
        """Generate `Quiver` instances for all admissible connected quivers.

        Streams without caching when `self.sort` is `False`.

        Yields:
            Quiver: Connected unitary `Quiver` instance.
        """
        if not self.sort and self._specs_cache is None:
            yield from self.stream_quivers()
            return
        for spec in self._compute_sorted_specs():
            yield spec.to_quiver()

    def to_quivers(self) -> list[Quiver]:
        """Materialize all admissible `Quiver` instances into a list.

        Returns:
            list[Quiver]: List of connected unitary `Quiver` objects.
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

        Counts in `O(n_nodes)` memory without populating `self._specs_cache`
        when `self.sort` is `False`.

        Returns:
            int: Total count of admissible connected quivers.
        """
        if self._specs_cache is not None:
            return len(self._specs_cache)
        if self.sort:
            return len(self._compute_sorted_specs())

        ok, eff_min_cb, eff_max_cb, eff_min_hb, eff_max_hb = (
            self._effective_dim_bounds()
        )
        if not ok:
            return 0
        total = 0
        for adj, gens, n_gens in _iter_multigraph_states_dfs(
            self.n_nodes,
            max_edges=self.max_edges,
            max_loops=self.max_loops,
            max_total_edges=self.max_total_edges,
        ):
            total += _count_configs_for_topology_nb(
                adj,
                gens,
                n_gens,
                self.n_nodes,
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
        return total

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
        """Index or slice into the database without building all `Quiver`s.

        Args:
            index (int | slice): Integer index or slice object.

        Returns:
            Quiver | dict[str, Any] | list[Quiver | dict[str, Any]]: Selected
            entry or list of entries.

        Raises:
            IndexError: If an integer `index` is out of range.
        """
        if not self.sort and self._specs_cache is None:
            if isinstance(index, int) and index >= 0:
                chosen = next(
                    itertools.islice(self.stream_specs(), index, index + 1),
                    None,
                )
                if chosen is None:
                    raise IndexError(
                        "ConnectedQuiverDatabase index out of range"
                    )
                return (
                    chosen.to_quiver() if self.as_quivers else chosen.to_dict()
                )
            if (
                isinstance(index, slice)
                and (index.start is None or index.start >= 0)
                and (index.stop is not None and index.stop >= 0)
                and (index.step is None or index.step > 0)
            ):
                sliced = list(
                    itertools.islice(
                        self.stream_specs(),
                        index.start,
                        index.stop,
                        index.step,
                    )
                )
                if self.as_quivers:
                    return [s.to_quiver() for s in sliced]
                return [s.to_dict() for s in sliced]

        specs = self._compute_sorted_specs()
        selected = specs[index]
        if isinstance(index, slice):
            if self.as_quivers:
                return [s.to_quiver() for s in selected]
            return [s.to_dict() for s in selected]
        if self.as_quivers:
            return selected.to_quiver()
        return selected.to_dict()

    def _preview_specs_and_count(
        self, max_rows: int
    ) -> tuple[list[QuiverSpec], int]:
        """Collect up to `max_rows` preview specifications and total count.

        Args:
            max_rows (int): Maximum number of preview entries.

        Returns:
            tuple[list[QuiverSpec], int]: `(preview_specs, total_count)`.
        """
        if self._specs_cache is not None or self.sort:
            specs = self._compute_sorted_specs()
            return specs[:max_rows], len(specs)
        preview = list(itertools.islice(self.stream_specs(), max_rows))
        return preview, self.count()

    def summary(self, max_rows: int = 25) -> str:
        """Return a tabular plain-text summary of matching connected quivers.

        Args:
            max_rows (int, optional): Maximum rows displayed before truncation.
                Defaults to `25`.

        Returns:
            str: Formatted ASCII table of generated connected quivers.
        """
        shown, total_len = self._preview_specs_and_count(max_rows)
        lines = [
            f"{self!r} ({total_len} quivers)",
            f"{'#':>4}  {'Nodes':>5} {'dim_CB':>6} {'dim_HB':>6}  "
            f"{'Status':<6} {'Quiver'}",
            "-" * 74,
        ]
        for idx, spec in enumerate(shown):
            q = spec.to_quiver()
            hb_s = "N/A" if spec.dim_hb is None else str(spec.dim_hb)
            q_str = str(q).splitlines()[0]
            lines.append(
                f"{idx:>4}  {self.n_nodes:>5} {spec.dim_cb:>6} "
                f"{hb_s:>6}  {spec.classification:<6} {q_str}"
            )
        if total_len > max_rows:
            lines.append(f"... ({total_len - max_rows} more quivers omitted)")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Return an HTML table summary for Jupyter notebook display.

        Returns:
            str: HTML table representation of the database.
        """
        max_rows = 25
        shown, total_len = self._preview_specs_and_count(max_rows)
        esc_title = html.escape(repr(self))
        rows = [
            "<div style='margin:4px 0'>",
            f"<strong>{esc_title}</strong> ({total_len} quivers)",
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
        for idx, spec in enumerate(shown):
            q = spec.to_quiver()
            hb_s = "N/A" if spec.dim_hb is None else str(spec.dim_hb)
            esc_q = html.escape(str(q).splitlines()[0])
            esc_st = html.escape(spec.classification)
            rows.append(
                "<tr>"
                f"<td style='padding:2px 8px;text-align:right'>{idx}</td>"
                f"<td style='padding:2px 8px;text-align:right'>"
                f"{self.n_nodes}</td>"
                f"<td style='padding:2px 8px;text-align:right'>"
                f"{spec.dim_cb}</td>"
                f"<td style='padding:2px 8px;text-align:right'>{hb_s}</td>"
                f"<td style='padding:2px 8px'>{esc_st}</td>"
                f"<td style='padding:2px 8px'><code>{esc_q}</code></td>"
                "</tr>"
            )
        if total_len > max_rows:
            rem = total_len - max_rows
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
        if not self.sort:
            extras.append("sort=False")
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
    sort: bool = True,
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
        sort (bool, optional): If `True`, sorts and caches the catalog; if
            `False`, streams on demand in `O(n_nodes)` memory without caching.
            Defaults to `True`.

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
        sort=sort,
    )
