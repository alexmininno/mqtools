"""Numba-accelerated kernels for Coulomb branch magnetic lattice evaluations.

Accelerates conformal dimension calculations and multi-variable polynomial
convolutions over G-monopole flux configurations.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator

import numba
import numpy as np

# Numba imports
from numba import njit, prange, types
from numba.typed import Dict, List

from ....utils import _emit_user_warning


class _DPSoftMemoryLimitError(RuntimeError):
    """Raised when Phase-2 DP exceeds the soft per-worker memory ceiling."""


def _validate_max_mem_gb(max_mem_gb: float) -> float:
    """Validate and normalize `max_mem_gb` as a finite non-negative float.

    Args:
        max_mem_gb (float): Maximum allowed memory cap in gigabytes (`0.0`
            disables the cap).

    Returns:
        float: Validated non-negative float memory limit.

    Raises:
        TypeError: If `max_mem_gb` is a `bool` or non-real type.
        ValueError: If `max_mem_gb` is `NaN`, infinite, or negative.
    """
    if isinstance(max_mem_gb, bool) or not isinstance(
        max_mem_gb, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            "max_mem_gb must be a non-negative real number, "
            f"got {type(max_mem_gb).__name__}."
        )
    val = float(max_mem_gb)
    if math.isnan(val) or math.isinf(val) or val < 0.0:
        raise ValueError(
            "max_mem_gb must be a finite non-negative number, "
            f"got {max_mem_gb!r}."
        )
    return val


@contextlib.contextmanager
def _configure_numba_threads(
    num_cpus: int, *, warn: bool = True
) -> Iterator[int]:
    """Validate, clamp, and restore Numba's thread count around a kernel call.

    Args:
        num_cpus (int): Requested positive integer worker thread count.
        warn (bool, optional): Whether to emit an `MqtoolsWarning` when
            `num_cpus` exceeds `numba.config.NUMBA_NUM_THREADS`. Defaults to
            `True`.

    Yields:
        int: Effective clamped thread count in `[1, NUMBA_NUM_THREADS]`.

    Raises:
        TypeError: If `num_cpus` is a `bool` or non-integer.
        ValueError: If `num_cpus < 1`.
    """
    if isinstance(num_cpus, bool) or not isinstance(
        num_cpus, (int, np.integer)
    ):
        raise TypeError(
            "num_cpus must be a positive integer, "
            f"got {type(num_cpus).__name__}."
        )
    req = int(num_cpus)
    if req < 1:
        raise ValueError(f"num_cpus must be >= 1, got {req}.")
    max_threads = int(numba.config.NUMBA_NUM_THREADS)
    if req > max_threads:
        _emit_user_warning(
            f"Requested num_cpus={req} exceeds Numba thread pool size "
            f"({max_threads}); clamping to {max_threads}.",
            warn=warn,
            stacklevel=3,
        )
        eff = max_threads
    else:
        eff = req
    prev = int(numba.get_num_threads())
    changed = False
    if prev != eff:
        numba.set_num_threads(eff)
        changed = True
    try:
        yield eff
    finally:
        if changed and numba.get_num_threads() != prev:
            numba.set_num_threads(prev)


@njit(inline="always")
def _hash_key_int64(k: np.int64, mask: np.int64) -> np.int64:
    """Hash a non-negative 64-bit integer key into `[0, mask]`.

    Args:
        k: Non-negative 64-bit integer key.
        mask: Bitmask `(ht_cap - 1)` for power-of-two table size.

    Returns:
        np.int64: Open-addressing slot index in `[0, mask]`.
    """
    h = np.uint64(k)
    h ^= h >> np.uint64(33)
    h *= np.uint64(0xFF51AFD7ED558CCD)
    h ^= h >> np.uint64(33)
    return np.int64(h) & mask


@njit(inline="always")
def _next_pow2_int(n: int) -> int:
    """Return the smallest power of two `>= max(16, n)`.

    Args:
        n: Minimum requested capacity.

    Returns:
        int: Smallest power-of-two integer `>= max(16, n)`.
    """
    p = 16
    while p < n:
        p <<= 1
    return p


@njit(inline="always")
def _mul_add_int64_checked(
    acc: np.int64, c1: np.int64, c2: np.int64
) -> tuple[np.int64, bool]:
    """Return `(acc + c1 * c2, overflow)` guarded at `2^61`.

    Args:
        acc (np.int64): Current signed 64-bit accumulator value.
        c1 (np.int64): First signed 64-bit factor.
        c2 (np.int64): Second signed 64-bit factor.

    Returns:
        tuple[np.int64, bool]: Updated accumulator and overflow flag.
    """
    lim = np.int64(1) << np.int64(61)
    ac1 = -c1 if c1 < 0 else c1
    ac2 = -c2 if c2 < 0 else c2
    if (
        (
            ac1 >= (np.int64(1) << np.int64(30))
            or ac2 >= (np.int64(1) << np.int64(30))
        )
        and ac2 != 0
        and ac1 > lim // ac2
    ):
        return np.int64(0), True
    prod = c1 * c2
    ap = -prod if prod < 0 else prod
    aa = -acc if acc < 0 else acc
    if aa > lim - ap:
        return np.int64(0), True
    return acc + prod, False


@njit(inline="always")
def _add_int64_checked(acc: np.int64, val: np.int64) -> tuple[np.int64, bool]:
    """Return `(acc + val, overflow)` guarded at `2^61`.

    Args:
        acc (np.int64): Current signed 64-bit accumulator value.
        val (np.int64): Signed 64-bit summand.

    Returns:
        tuple[np.int64, bool]: Updated accumulator and overflow flag.
    """
    lim = np.int64(1) << np.int64(61)
    aa = -acc if acc < 0 else acc
    av = -val if val < 0 else val
    if aa > lim - av:
        return np.int64(0), True
    return acc + val, False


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
    localized at connected gauge nodes u,v, supporting 64-bit packed charge
    pairs `(q_u, q_v)` (28 bits each) and SO(2r+1) zero-weight terms encoded
    in `edge_t`.

    Args:
        m_u (np.ndarray): Magnetic flux vector at gauge node `u`.
        m_v (np.ndarray): Magnetic flux vector at gauge node `v`.
        edge_weight (int): Edge multiplicity connecting nodes `u` and `v`.
        rank_u (int): Cartan rank of gauge node `u`.
        rank_v (int): Cartan rank of gauge node `v`.
        edge_t (int): 64-bit packed edge mode and `(q_u, q_v)` charge pair.

    Returns:
        int: Twice the hypermultiplet mixing dimension `2*Delta(m_u, m_v)`.
    """
    et = np.int64(edge_t)
    t_mode = et & np.int64(0xF)
    q_u = (et >> np.int64(4)) & np.int64(0xFFFFFFF)
    q_v = (et >> np.int64(32)) & np.int64(0xFFFFFFF)
    sign_flip = (et >> np.int64(60)) & np.int64(1)
    if q_u == 0:
        q_u = np.int64(1)
    if q_v == 0:
        q_v = np.int64(1)
    if sign_flip == 1:
        q_v = -q_v
    pair_sum = np.int64(0)
    for i in range(rank_u):
        mu_i = q_u * np.int64(m_u[i])
        for j in range(rank_v):
            mv_j = q_v * np.int64(m_v[j])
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
            mv_j = q_v * np.int64(m_v[j])
            pair_sum += mv_j if mv_j > 0 else -mv_j
    if t_mode == 3 or t_mode == 4:
        for i in range(rank_u):
            mu_i = q_u * np.int64(m_u[i])
            pair_sum += mu_i if mu_i > 0 else -mu_i
    return np.int64(edge_weight) * pair_sum


@njit(cache=True)
def _compute_edge_potentials_numba(
    num_nodes: int,
    ranks: np.ndarray,
    num_fluxes: np.ndarray,
    flux_arr: np.ndarray,
    dim2_arr: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_w: np.ndarray,
    edge_t: np.ndarray,
    half_integer: int,
    skip_node: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact layer-cake lower-bound potentials on hypermultiplet edges.

    Decomposes each hypermultiplet edge contribution `(2*Delta_e >>
    half_integer)` into non-negative node potentials `pot_hi[e, f_hi] +
    pot_lo[e, f_lo] <= (2*Delta_e >> half_integer)` that cancel negative
    non-abelian vector-root terms in `dim2_arr` while keeping every residual
    edge weight non-negative and conserving total conformal dimension.

    Args:
        num_nodes (int): Number of gauge nodes or orbit cycles.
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
        skip_node (int): Node index whose potential is pinned to `0` (`-1` if
            none, or cut-vertex index in branch mode).

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Triple `(shifted_dim2,
        pot_hi, pot_lo)`.
    """
    max_nf = (
        dim2_arr.shape[1]
        if (num_nodes > 0 and dim2_arr.ndim == 2 and dim2_arr.shape[1] > 0)
        else 1
    )
    num_edges = len(edge_u)
    inf_thr = np.int64(1) << np.int64(50)
    shifted_dim2 = dim2_arr.astype(np.int64)
    pot_hi = np.zeros((num_edges, max_nf), dtype=np.int64)
    pot_lo = np.zeros((num_edges, max_nf), dtype=np.int64)

    if num_nodes == 0 or num_edges == 0:
        return shifted_dim2, pot_hi, pot_lo

    h_shift = np.int64(half_integer)
    for e_idx in range(num_edges):
        u = int(edge_u[e_idx])
        v = int(edge_v[e_idx])
        w = np.int64(edge_w[e_idx])
        if u == v or w <= 0:
            continue
        hi = u if u > v else v
        lo = v if u > v else u
        r_hi = int(ranks[hi])
        r_lo = int(ranks[lo])
        if r_hi <= 0 or r_lo <= 0:
            continue

        et = np.int64(edge_t[e_idx])
        t_mode = et & np.int64(0xF)
        q_hi = np.int64((et >> np.int64(4)) & np.int64(0xFFFFFFF))
        q_lo = np.int64((et >> np.int64(32)) & np.int64(0xFFFFFFF))
        if q_hi == 0:
            q_hi = np.int64(1)
        if q_lo == 0:
            q_lo = np.int64(1)

        if t_mode == 0:
            if hi != skip_node:
                denom_hi = np.int64(r_hi) << h_shift
                scale_hi = w * np.int64(r_lo) * q_hi
                nf_hi = int(num_fluxes[hi])
                for f_h in range(nf_hi):
                    if shifted_dim2[hi, f_h] >= inf_thr:
                        continue
                    r_sum = np.int64(0)
                    m_h = flux_arr[hi, f_h]
                    for a in range(r_hi):
                        ma = np.int64(m_h[a])
                        for b in range(a + 1, r_hi):
                            diff = ma - np.int64(m_h[b])
                            r_sum += diff if diff >= 0 else -diff
                    p_val = np.int64((scale_hi * r_sum) // denom_hi)
                    pot_hi[e_idx, f_h] = p_val
                    shifted_dim2[hi, f_h] += p_val
            if lo != skip_node:
                denom_lo = np.int64(r_lo) << h_shift
                scale_lo = w * np.int64(r_hi) * q_lo
                nf_lo = int(num_fluxes[lo])
                for f_l in range(nf_lo):
                    if shifted_dim2[lo, f_l] >= inf_thr:
                        continue
                    r_sum = np.int64(0)
                    m_l = flux_arr[lo, f_l]
                    for a in range(r_lo):
                        ma = np.int64(m_l[a])
                        for b in range(a + 1, r_lo):
                            diff = ma - np.int64(m_l[b])
                            r_sum += diff if diff >= 0 else -diff
                    p_val = np.int64((scale_lo * r_sum) // denom_lo)
                    pot_lo[e_idx, f_l] = p_val
                    shifted_dim2[lo, f_l] += p_val
        else:
            eps_hi = (
                np.int64(1) if (t_mode == 2 or t_mode == 4) else np.int64(0)
            )
            eps_lo = (
                np.int64(1) if (t_mode == 3 or t_mode == 4) else np.int64(0)
            )
            n_hi = np.int64(2 * r_hi) + eps_hi
            n_lo = np.int64(2 * r_lo) + eps_lo
            if hi != skip_node:
                denom_hi = n_hi << h_shift
                scale_hi = w * n_lo * q_hi
                c1_hi = np.int64(1) + eps_hi
                nf_hi = int(num_fluxes[hi])
                for f_h in range(nf_hi):
                    if shifted_dim2[hi, f_h] >= inf_thr:
                        continue
                    h_sum = np.int64(0)
                    m_h = flux_arr[hi, f_h]
                    for a in range(r_hi):
                        ma = np.int64(m_h[a])
                        h_sum += c1_hi * (ma if ma >= 0 else -ma)
                        for b in range(a + 1, r_hi):
                            mb = np.int64(m_h[b])
                            d1 = ma - mb
                            d2 = ma + mb
                            h_sum += (d1 if d1 >= 0 else -d1) + (
                                d2 if d2 >= 0 else -d2
                            )
                    p_val = np.int64((scale_hi * h_sum) // denom_hi)
                    pot_hi[e_idx, f_h] = p_val
                    shifted_dim2[hi, f_h] += p_val
            if lo != skip_node:
                denom_lo = n_lo << h_shift
                scale_lo = w * n_hi * q_lo
                c1_lo = np.int64(1) + eps_lo
                nf_lo = int(num_fluxes[lo])
                for f_l in range(nf_lo):
                    if shifted_dim2[lo, f_l] >= inf_thr:
                        continue
                    h_sum = np.int64(0)
                    m_l = flux_arr[lo, f_l]
                    for a in range(r_lo):
                        ma = np.int64(m_l[a])
                        h_sum += c1_lo * (ma if ma >= 0 else -ma)
                        for b in range(a + 1, r_lo):
                            mb = np.int64(m_l[b])
                            d1 = ma - mb
                            d2 = ma + mb
                            h_sum += (d1 if d1 >= 0 else -d1) + (
                                d2 if d2 >= 0 else -d2
                            )
                    p_val = np.int64((scale_lo * h_sum) // denom_lo)
                    pot_lo[e_idx, f_l] = p_val
                    shifted_dim2[lo, f_l] += p_val

    return shifted_dim2, pot_hi, pot_lo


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
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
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
        dim2_arr (np.ndarray): Precomputed (potential-shifted) local monopole
            dimensions.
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
        pot_hi (np.ndarray): Edge potentials for higher-index endpoints.
        pot_lo (np.ndarray): Edge potentials for lower-index endpoints.

    Returns:
        tuple: 8-tuple `(is_peeled, peel_parent, num_peeled, sub_min,
        edge_sub_min, out_min, min_tot, core_node_min)`.
    """
    max_nf = dim2_arr.shape[1] if num_nodes > 0 else 1
    num_edges = len(edge_u)
    inf_val = np.int64(1) << np.int64(58)

    is_peeled = np.zeros(num_nodes, dtype=np.int8)
    peel_parent = np.full(num_nodes, -1, dtype=np.int32)
    num_peeled = 0
    sub_min = np.zeros((num_nodes, max_nf), dtype=np.int64)
    edge_sub_min = np.zeros((num_nodes, max_nf), dtype=np.int64)
    out_min = np.zeros((num_nodes, max_nf), dtype=np.int64)
    min_tot = np.zeros((num_nodes, max_nf), dtype=np.int64)
    core_node_min = np.zeros(num_nodes, dtype=np.int64)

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

    vu_edge_idx = np.empty(max(1, num_edges), dtype=np.int32)
    vu_edge_w = np.empty(max(1, num_edges), dtype=np.int32)
    vu_edge_t = np.empty(max(1, num_edges), dtype=np.int64)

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
                vu_edge_idx[n_vu_edges] = e_idx
                vu_edge_w[n_vu_edges] = edge_w[e_idx]
                vu_edge_t[n_vu_edges] = np.int64(edge_t[e_idx])
                n_vu_edges += 1

        for f_u in range(nf_u):
            best = inf_val
            for f_v in range(nf_v):
                base_v = np.int64(dim2_arr[v, f_v]) + sub_min[v, f_v]
                if base_v >= best:
                    continue
                mix_dim = np.int64(0)
                for k_e in range(n_vu_edges):
                    e_id = vu_edge_idx[k_e]
                    mix_dim += (
                        (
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
                        - pot_hi[e_id, f_u]
                        - pot_lo[e_id, f_v]
                    )
                val = base_v + mix_dim
                if val < best:
                    best = val
            if best == inf_val:
                best = np.int64(0)
            edge_sub_min[v, f_u] = best
            sub_min[u, f_u] += best

    # Core nodes (num_peeled .. num_nodes - 1)
    sum_core_min = np.int64(0)
    for i in range(num_peeled, num_nodes):
        nf_i = num_fluxes[i]
        c_min = np.int64(0)
        for f_i in range(nf_i):
            val = np.int64(dim2_arr[i, f_i]) + sub_min[i, f_i]
            if f_i == 0 or val < c_min:
                c_min = val
        core_node_min[i] = c_min
        sum_core_min += c_min

    n_cv_shifts = len(cv_shifts)
    net_root_min = np.int64(0)
    if is_branch:
        nf_r = num_fluxes[root_idx]
        found_r = False
        for f_r in range(nf_r):
            sh_r = (
                np.int64(cv_shifts[f_r])
                if f_r < n_cv_shifts
                else np.int64(max_cv_shift)
            )
            if order_2x + sh_r < 0:
                continue
            cand_r = (
                np.int64(dim2_arr[root_idx, f_r])
                + sub_min[root_idx, f_r]
                - sh_r
            )
            if not found_r or cand_r < net_root_min:
                net_root_min = cand_r
                found_r = True
        if not found_r:
            net_root_min = np.int64(order_2x + 1)

    for i in range(num_peeled, num_nodes):
        nf_i = num_fluxes[i]
        other_core = sum_core_min - core_node_min[i]
        for f_i in range(nf_i):
            if is_branch:
                if i == root_idx:
                    sh_i = (
                        np.int64(cv_shifts[f_i])
                        if f_i < n_cv_shifts
                        else np.int64(max_cv_shift)
                    )
                    om = other_core - sh_i
                else:
                    om = (other_core - core_node_min[root_idx]) + net_root_min
            else:
                om = other_core
            out_min[i, f_i] = om
            min_tot[i, f_i] = om + np.int64(dim2_arr[i, f_i]) + sub_min[i, f_i]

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
                vu_edge_idx[n_vu_edges] = e_idx
                vu_edge_w[n_vu_edges] = edge_w[e_idx]
                vu_edge_t[n_vu_edges] = np.int64(edge_t[e_idx])
                n_vu_edges += 1

        for f_v in range(nf_v):
            best_out = inf_val
            sub_v = np.int64(dim2_arr[v, f_v]) + sub_min[v, f_v]
            for f_u in range(nf_u):
                mt_u = min_tot[u, f_u]
                if mt_u > order_2x:
                    continue
                base_u = mt_u - edge_sub_min[v, f_u]
                if base_u + sub_v > order_2x or base_u >= best_out:
                    continue
                mix_dim = np.int64(0)
                for k_e in range(n_vu_edges):
                    e_id = vu_edge_idx[k_e]
                    mix_dim += (
                        (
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
                        - pot_hi[e_id, f_u]
                        - pot_lo[e_id, f_v]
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


@njit(inline="always")
def _pack_slab_bound(has_hi: int, tf: int, tl: int) -> np.int64:
    """Pack `(has_hi, tf, tl)` into a single 64-bit integer.

    Args:
        has_hi: Flag (`0` or `1`) indicating upper-limb activity.
        tf: First non-zero column index in the slab row.
        tl: Last non-zero column index in the slab row.

    Returns:
        np.int64: Bit-packed active row span metadata.
    """
    return (
        (np.int64(has_hi) << np.int64(61))
        | (np.int64(tf) << np.int64(30))
        | np.int64(tl + 1)
    )


@njit(inline="always")
def _carry_4limb_slot_numba(
    row: np.ndarray,
    idx_e: int,
    stride: int,
) -> int:
    """Carry-normalize a single 4-limb slot; return `-1` if `>= 2^104`.

    Args:
        row (np.ndarray): Contiguous 4-limb row buffer of length `4 * stride`.
        idx_e (int): Degree index within `[0, stride)`.
        stride (int): Per-limb slot stride.

    Returns:
        int: `-1` on 4-limb overflow (`>= 2^104`), `1` if upper limbs are
        nonzero, or `0` if value fits in limb `0`.
    """
    limb_shift = np.int64(26)
    limb_base = np.int64(1) << limb_shift
    s2 = 2 * stride
    s3 = 3 * stride
    w0 = row[idx_e]
    w1 = row[stride + idx_e]
    w2 = row[s2 + idx_e]
    w3 = row[s3 + idx_e]
    q0 = -((-w0) >> limb_shift) if w0 < 0 else (w0 >> limb_shift)
    r0 = w0 - (q0 << limb_shift)
    w1 += q0
    q1 = -((-w1) >> limb_shift) if w1 < 0 else (w1 >> limb_shift)
    r1 = w1 - (q1 << limb_shift)
    w2 += q1
    q2 = -((-w2) >> limb_shift) if w2 < 0 else (w2 >> limb_shift)
    r2 = w2 - (q2 << limb_shift)
    r3 = w3 + q2
    row[idx_e] = r0
    row[stride + idx_e] = r1
    row[s2 + idx_e] = r2
    row[s3 + idx_e] = r3
    if r3 >= limb_base or r3 <= -limb_base:
        return -1
    return 1 if (r1 != 0 or r2 != 0 or r3 != 0) else 0


@njit(inline="always")
def _normalize_4limb_row_numba(
    row: np.ndarray,
    tf: int,
    tl: int,
    wlen: int,
) -> int:
    """Carry-normalize a 4-limb base-`2^26` row on `[tf, tl]`.

    Args:
        row: 1D `int64` row slice of length `4 * wlen`.
        tf: First active column index.
        tl: Last active column index.
        wlen: Column width per limb.

    Returns:
        int: `-1` if carry exceeds 4 limbs (`>= 2^104`), `1` if any limb
        above limb 0 is non-zero after carry propagation, else `0`.
    """
    limb_shift = np.int64(26)
    limb_base = np.int64(1) << limb_shift
    wlen2 = 2 * wlen
    wlen3 = 3 * wlen
    has_hi = 0
    for idx_e in range(tf, tl + 1):
        w0 = row[idx_e]
        w1 = row[wlen + idx_e]
        w2 = row[wlen2 + idx_e]
        w3 = row[wlen3 + idx_e]
        if w0 >= limb_base or w0 <= -limb_base or w1 != 0 or w2 != 0 or w3 != 0:
            q0 = -((-w0) >> limb_shift) if w0 < 0 else (w0 >> limb_shift)
            r0 = w0 - (q0 << limb_shift)
            w1 += q0
            q1 = -((-w1) >> limb_shift) if w1 < 0 else (w1 >> limb_shift)
            r1 = w1 - (q1 << limb_shift)
            w2 += q1
            q2 = -((-w2) >> limb_shift) if w2 < 0 else (w2 >> limb_shift)
            r2 = w2 - (q2 << limb_shift)
            r3 = w3 + q2
            if r3 >= limb_base or r3 <= -limb_base:
                return -1
            row[idx_e] = r0
            row[wlen + idx_e] = r1
            row[wlen2 + idx_e] = r2
            row[wlen3 + idx_e] = r3
            if r1 != 0 or r2 != 0 or r3 != 0:
                has_hi = 1
    return has_hi


@njit(cache=True)
def _promote_1limb_slab_numba(
    vals_1: np.ndarray,
    bounds_arr: np.ndarray,
    n_rows: int,
    wlen: int,
) -> np.ndarray:
    """Promote a 1-limb `(n_rows, wlen)` slab to 4-limb base-`2^26`.

    Args:
        vals_1: Source 1-limb slab array of shape `(>= n_rows, wlen)`.
        bounds_arr: Packed `(has_hi, tf, tl)` metadata per row, updated in
            place.
        n_rows: Number of live rows in `vals_1`.
        wlen: Column width per limb.

    Returns:
        np.ndarray: Promoted 4-limb slab of shape `(max(1, n_rows), 4 * wlen)`.
    """
    limb_shift = np.int64(26)
    limb_base = np.int64(1) << limb_shift
    vals_4 = np.zeros((max(1, n_rows), 4 * wlen), dtype=np.int64)
    wlen2 = 2 * wlen
    for r in range(n_rows):
        tb = bounds_arr[r]
        tf = int((tb >> np.int64(30)) & np.int64(0x3FFFFFFF))
        tl = int(tb & np.int64(0x3FFFFFFF)) - 1
        if tf > tl:
            continue
        has_hi = 0
        for c in range(tf, tl + 1):
            v0 = vals_1[r, c]
            if v0 == 0:
                continue
            if v0 >= limb_base or v0 <= -limb_base:
                q0 = -((-v0) >> limb_shift) if v0 < 0 else (v0 >> limb_shift)
                r0 = v0 - (q0 << limb_shift)
                q1 = -((-q0) >> limb_shift) if q0 < 0 else (q0 >> limb_shift)
                r1 = q0 - (q1 << limb_shift)
                vals_4[r, c] = r0
                vals_4[r, wlen + c] = r1
                vals_4[r, wlen2 + c] = q1
                has_hi = 1
            else:
                vals_4[r, c] = v0
        bounds_arr[r] = _pack_slab_bound(has_hi, tf, tl)
    return vals_4


@njit(cache=True)
def _extract_step_fi_table_numba(
    node_i: int,
    nf_i: int,
    has_peeled_i: bool,
    dim2_arr: np.ndarray,
    coeff_arr: np.ndarray,
    coeff_last_nz: np.ndarray,
    s_i: np.ndarray,
    sf_i: np.ndarray,
    sl_i: np.ndarray,
    sh_i: np.ndarray,
    arr_size: int,
    offset: int,
    wlen: int,
    force_4limb: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.int64,
    bool,
]:
    """Extract and degree-sort active fluxes of core node `node_i`.

    Args:
        node_i: Core gauge node index.
        nf_i: Number of Weyl-chamber fluxes on `node_i`.
        has_peeled_i: Whether `node_i` carries a Phase-1 peeled transfer row.
        dim2_arr: Shifted local monopole dimensions.
        coeff_arr: Precomputed Casimir prefactor Taylor coefficients.
        coeff_last_nz: Last non-zero Casimir prefactor degree per flux.
        s_i: Phase-1 peeled transfer matrix for `node_i`.
        sf_i: First non-zero column per flux in `s_i`.
        sl_i: Last non-zero column per flux in `s_i`.
        sh_i: Upper-limb activity flags per flux in `s_i`.
        arr_size: Column stride per limb in `s_i`.
        offset: Degree offset in `s_i`.
        wlen: Phase-2 slab column width per limb.
        force_4limb: If `True`, emit 4-limb coefficients unconditionally.

    Returns:
        tuple: `(valid_fi, fi_bdeg, fi_span, fi_1limb, fi_4limb, max_abs,
        any_hi)`.
    """
    limb_shift = np.int64(26)
    limb_base = np.int64(1) << limb_shift
    raw_fi = np.empty(max(1, nf_i), dtype=np.int32)
    raw_bdeg = np.empty(max(1, nf_i), dtype=np.int64)
    raw_span = np.empty(max(1, nf_i), dtype=np.int32)
    raw_fc = np.empty(max(1, nf_i), dtype=np.int32)
    n_valid = 0
    max_span = 1
    any_hi = force_4limb

    if not has_peeled_i:
        for f_idx in range(nf_i):
            last_c = int(coeff_last_nz[node_i, f_idx])
            if last_c < 0:
                continue
            first_c = -1
            for e2 in range(last_c + 1):
                if coeff_arr[node_i, f_idx, e2] != 0:
                    first_c = e2
                    break
            if first_c < 0:
                continue
            sp_len = min(last_c - first_c + 1, wlen)
            if sp_len <= 0:
                continue
            raw_fi[n_valid] = f_idx
            raw_bdeg[n_valid] = np.int64(dim2_arr[node_i, f_idx]) + np.int64(
                first_c
            )
            raw_span[n_valid] = sp_len
            raw_fc[n_valid] = first_c
            if sp_len > max_span:
                max_span = sp_len
            n_valid += 1
    else:
        for f_idx in range(nf_i):
            sf = int(sf_i[f_idx])
            sl = int(sl_i[f_idx])
            if sf > sl:
                continue
            sp_len = min(sl - sf + 1, wlen)
            if sp_len <= 0:
                continue
            if sh_i[f_idx] != 0:
                any_hi = True
            raw_fi[n_valid] = f_idx
            raw_bdeg[n_valid] = np.int64(sf - offset)
            raw_span[n_valid] = sp_len
            raw_fc[n_valid] = sf
            if sp_len > max_span:
                max_span = sp_len
            n_valid += 1

    if n_valid == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.zeros((1, 1), dtype=np.int64),
            np.zeros((1, 4), dtype=np.int64),
            np.int64(0),
            any_hi,
        )

    order_idx = np.argsort(raw_bdeg[:n_valid])
    valid_fi = np.empty(n_valid, dtype=np.int32)
    fi_bdeg = np.empty(n_valid, dtype=np.int64)
    fi_span = np.empty(n_valid, dtype=np.int32)
    max_abs = np.int64(0)

    if any_hi:
        fi_1limb = np.zeros((1, 1), dtype=np.int64)
        fi_4limb = np.zeros((n_valid, 4 * max_span), dtype=np.int64)
        ms2 = 2 * max_span
        ms3 = 3 * max_span
        arr_size2 = 2 * arr_size
        arr_size3 = 3 * arr_size
        for r_out in range(n_valid):
            src_k = int(order_idx[r_out])
            f_idx = int(raw_fi[src_k])
            sp_len = int(raw_span[src_k])
            fc = int(raw_fc[src_k])
            valid_fi[r_out] = f_idx
            fi_bdeg[r_out] = raw_bdeg[src_k]
            fi_span[r_out] = sp_len
            if not has_peeled_i:
                for e2 in range(sp_len):
                    c = coeff_arr[node_i, f_idx, fc + e2]
                    if c == 0:
                        continue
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
                        fi_4limb[r_out, e2] = r0
                        fi_4limb[r_out, max_span + e2] = r1
                        fi_4limb[r_out, ms2 + e2] = q1
                    else:
                        fi_4limb[r_out, e2] = c
            else:
                sh = sh_i[f_idx]
                for e2 in range(sp_len):
                    col = fc + e2
                    if sh == 0:
                        c = s_i[f_idx, col]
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
                            fi_4limb[r_out, e2] = r0
                            fi_4limb[r_out, max_span + e2] = r1
                            fi_4limb[r_out, ms2 + e2] = q1
                        else:
                            fi_4limb[r_out, e2] = c
                    else:
                        fi_4limb[r_out, e2] = s_i[f_idx, col]
                        fi_4limb[r_out, max_span + e2] = s_i[
                            f_idx, arr_size + col
                        ]
                        fi_4limb[r_out, ms2 + e2] = s_i[f_idx, arr_size2 + col]
                        fi_4limb[r_out, ms3 + e2] = s_i[f_idx, arr_size3 + col]
        return valid_fi, fi_bdeg, fi_span, fi_1limb, fi_4limb, max_abs, True

    fi_1limb = np.zeros((n_valid, max_span), dtype=np.int64)
    fi_4limb = np.zeros((1, 4), dtype=np.int64)
    for r_out in range(n_valid):
        src_k = int(order_idx[r_out])
        f_idx = int(raw_fi[src_k])
        sp_len = int(raw_span[src_k])
        fc = int(raw_fc[src_k])
        valid_fi[r_out] = f_idx
        fi_bdeg[r_out] = raw_bdeg[src_k]
        fi_span[r_out] = sp_len
        if not has_peeled_i:
            for e2 in range(sp_len):
                c = coeff_arr[node_i, f_idx, fc + e2]
                fi_1limb[r_out, e2] = c
                ac = -c if c < 0 else c
                if ac > max_abs:
                    max_abs = ac
        else:
            for e2 in range(sp_len):
                c = s_i[f_idx, fc + e2]
                fi_1limb[r_out, e2] = c
                ac = -c if c < 0 else c
                if ac > max_abs:
                    max_abs = ac
    return valid_fi, fi_bdeg, fi_span, fi_1limb, fi_4limb, max_abs, False


@njit(cache=True)
def _convert_fi_1limb_to_4limb_numba(
    fi_1limb: np.ndarray,
    fi_span: np.ndarray,
) -> np.ndarray:
    """Convert a 1-limb `(n_valid, max_span)` node table into 4-limb format.

    Args:
        fi_1limb: 1-limb per-flux polynomial table of shape `(n_valid,
            max_span)`.
        fi_span: Active polynomial length per sorted flux entry.

    Returns:
        np.ndarray: 4-limb base-`2^26` table of shape `(n_valid, 4 * max_span)`.
    """
    limb_shift = np.int64(26)
    limb_base = np.int64(1) << limb_shift
    n_valid = fi_1limb.shape[0]
    max_span = fi_1limb.shape[1]
    ms2 = 2 * max_span
    fi_4 = np.zeros((n_valid, 4 * max_span), dtype=np.int64)
    for r in range(n_valid):
        sp_len = int(fi_span[r])
        for e2 in range(sp_len):
            c = fi_1limb[r, e2]
            if c == 0:
                continue
            if c >= limb_base or c <= -limb_base:
                q0 = -((-c) >> limb_shift) if c < 0 else (c >> limb_shift)
                r0 = c - (q0 << limb_shift)
                q1 = -((-q0) >> limb_shift) if q0 < 0 else (q0 >> limb_shift)
                r1 = q0 - (q1 << limb_shift)
                fi_4[r, e2] = r0
                fi_4[r, max_span + e2] = r1
                fi_4[r, ms2 + e2] = q1
            else:
                fi_4[r, e2] = c
    return fi_4


@njit(inline="always")
def _eval_inc_edge_shifted_numba(
    node_i: int,
    f_idx: int,
    other: int,
    f_other: int,
    e_id: int,
    w_e: int,
    t_e: np.int64,
    i_is_hi: int,
    rank_i: int,
    rank_other: int,
    flux_arr: np.ndarray,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    half_integer: int,
) -> np.int64:
    """Evaluate shifted edge mixing dimension on `(node_i, other)`.

    Args:
        node_i: Current core gauge node index.
        f_idx: Flux index on `node_i`.
        other: Neighboring frontier gauge node index.
        f_other: Flux index on `other`.
        e_id: Edge index in `edge_u`/`edge_v`.
        w_e: Edge multiplicity.
        t_e: 64-bit packed edge mode and charge pair.
        i_is_hi: `1` if `node_i > other`, else `0`.
        rank_i: Cartan rank of `node_i`.
        rank_other: Cartan rank of `other`.
        flux_arr: Precomputed Weyl-ordered magnetic flux vectors.
        pot_hi: Edge potentials for higher-index endpoints.
        pot_lo: Edge potentials for lower-index endpoints.
        half_integer: Bit-shift flag (`1` for half-integer, `0` for integer).

    Returns:
        np.int64: Non-negative potential-shifted hypermultiplet dimension.
    """
    if i_is_hi == 1:
        return np.int64(
            (
                mixing_dim_2x_numba(
                    flux_arr[node_i, f_idx],
                    flux_arr[other, f_other],
                    w_e,
                    rank_i,
                    rank_other,
                    t_e,
                )
                >> half_integer
            )
            - pot_hi[e_id, f_idx]
            - pot_lo[e_id, f_other]
        )
    return np.int64(
        (
            mixing_dim_2x_numba(
                flux_arr[other, f_other],
                flux_arr[node_i, f_idx],
                w_e,
                rank_other,
                rank_i,
                t_e,
            )
            >> half_integer
        )
        - pot_hi[e_id, f_other]
        - pot_lo[e_id, f_idx]
    )


@njit(inline="always")
def _trace_lb_edge_numba(
    node_i: int,
    f_idx: int,
    other: int,
    f_other: int,
    e_id: int,
    w_e: int,
    t_e: np.int64,
    i_is_hi: int,
    rank_i: int,
    rank_other: int,
    flux_sum: np.ndarray,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    half_integer: int,
) -> np.int64:
    """Compute O(1) U(1)-trace lower bound on unitary shifted edge dimension.

    Args:
        node_i: Current core gauge node index.
        f_idx: Flux index on `node_i`.
        other: Neighboring frontier gauge node index.
        f_other: Flux index on `other`.
        e_id: Edge index in `edge_u`/`edge_v`.
        w_e: Edge multiplicity.
        t_e: 64-bit packed edge mode and charge pair.
        i_is_hi: `1` if `node_i > other`, else `0`.
        rank_i: Cartan rank of `node_i`.
        rank_other: Cartan rank of `other`.
        flux_sum: Sum of flux entries `sum_a m_a` per `(node, flux_idx)`.
        pot_hi: Edge potentials for higher-index endpoints.
        pot_lo: Edge potentials for lower-index endpoints.
        half_integer: Bit-shift flag (`1` for half-integer, `0` for integer).

    Returns:
        np.int64: Non-negative lower bound on `_eval_inc_edge_shifted_numba`.
    """
    et = np.int64(t_e)
    if (et & np.int64(0xF)) != 0:
        return np.int64(0)
    q_hi = (et >> np.int64(4)) & np.int64(0xFFFFFFF)
    q_lo = (et >> np.int64(32)) & np.int64(0xFFFFFFF)
    if q_hi == 0:
        q_hi = np.int64(1)
    if q_lo == 0:
        q_lo = np.int64(1)
    if ((et >> np.int64(60)) & np.int64(1)) == 1:
        q_lo = -q_lo
    if i_is_hi == 1:
        tr_diff = np.int64(rank_other) * q_hi * np.int64(
            flux_sum[node_i, f_idx]
        ) - np.int64(rank_i) * q_lo * np.int64(flux_sum[other, f_other])
        p_sub = pot_hi[e_id, f_idx] + pot_lo[e_id, f_other]
    else:
        tr_diff = np.int64(rank_i) * q_hi * np.int64(
            flux_sum[other, f_other]
        ) - np.int64(rank_other) * q_lo * np.int64(flux_sum[node_i, f_idx])
        p_sub = pot_hi[e_id, f_other] + pot_lo[e_id, f_idx]
    abs_tr = -tr_diff if tr_diff < 0 else tr_diff
    lb = ((np.int64(w_e) * abs_tr) >> half_integer) - np.int64(p_sub)
    return lb if lb > 0 else np.int64(0)


@njit(cache=True)
def _build_step_csr_numba(
    node_i: int,
    rank_i: int,
    n_inc: int,
    inc_e_idx: np.ndarray,
    inc_other: np.ndarray,
    inc_w: np.ndarray,
    inc_t: np.ndarray,
    inc_i_is_hi: np.ndarray,
    inc_fpos: np.ndarray,
    prev_keys: np.ndarray,
    prev_bounds: np.ndarray,
    n_prev: int,
    prev_shifts: np.ndarray,
    prev_masks: np.ndarray,
    valid_fi: np.ndarray,
    fi_bdeg: np.ndarray,
    ranks: np.ndarray,
    num_fluxes: np.ndarray,
    flux_arr: np.ndarray,
    flux_sum: np.ndarray,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    half_integer: int,
    wlen: int,
    max_step_idx_global: int,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 1-edge CSR compatible-flux table when `n_prev > 2 * n_present`.

    Args:
        node_i: Current core gauge node index.
        rank_i: Cartan rank of `node_i`.
        n_inc: Number of incident edges to previously visited frontier nodes.
        inc_e_idx: Incident edge indices (reordered in place so best is at `0`).
        inc_other: Neighboring frontier node indices per incident edge.
        inc_w: Incident edge multiplicities.
        inc_t: Bit-packed incident edge types and charges.
        inc_i_is_hi: Endpoint orientation flags (`1` if `node_i > other`).
        inc_fpos: Frontier slot index of each `inc_other` in `prev_keys`.
        prev_keys: Packed frontier state keys of previous step.
        prev_bounds: Packed `(has_hi, tf, tl)` bounds of previous step.
        n_prev: Number of live rows in `prev_keys`.
        prev_shifts: Bit shifts of previous-step frontier nodes.
        prev_masks: Bit masks of previous-step frontier nodes.
        valid_fi: Sorted active flux indices on `node_i`.
        fi_bdeg: Base shifted degrees of `valid_fi`.
        ranks: Array of gauge node ranks.
        num_fluxes: Number of Weyl-chamber fluxes per node.
        flux_arr: Precomputed Weyl-ordered magnetic flux vectors.
        flux_sum: Precomputed flux trace sums `sum_a m_a`.
        pot_hi: Edge potentials for higher-index endpoints.
        pot_lo: Edge potentials for lower-index endpoints.
        half_integer: Bit-shift flag (`1` for half-integer, `0` for integer).
        wlen: Slab column width per limb.
        max_step_idx_global: Global maximum valid column index after this step.

    Returns:
        tuple: `(use_csr, csr_start, csr_end, csr_iv, csr_de)`.
    """
    n_valid = len(valid_fi)
    if n_inc < 1 or n_prev < 64 or n_valid < 8:
        return (
            False,
            np.empty(1, dtype=np.int32),
            np.empty(1, dtype=np.int32),
            np.empty(1, dtype=np.int32),
            np.empty(1, dtype=np.int64),
        )

    max_nf = flux_arr.shape[1]
    min_pf = np.full((n_inc, max_nf), wlen + 1, dtype=np.int32)
    for p_idx in range(n_prev):
        tb = prev_bounds[p_idx]
        pf = np.int32((tb >> np.int64(30)) & np.int64(0x3FFFFFFF))
        pl = np.int32(tb & np.int64(0x3FFFFFFF)) - np.int32(1)
        if pf > pl:
            continue
        pk = prev_keys[p_idx]
        for k_e in range(n_inc):
            fp = inc_fpos[k_e]
            if fp < 0:
                continue
            fv = np.int32((pk >> prev_shifts[fp]) & prev_masks[fp])
            if pf < min_pf[k_e, fv]:
                min_pf[k_e, fv] = pf

    best_k = -1
    best_present = n_prev + 1
    for k_e in range(n_inc):
        if inc_fpos[k_e] < 0:
            continue
        u_o = inc_other[k_e]
        nf_o = int(num_fluxes[u_o])
        cnt_p = 0
        for fv in range(nf_o):
            if min_pf[k_e, fv] <= wlen:
                cnt_p += 1
        if cnt_p < best_present:
            best_present = cnt_p
            best_k = k_e

    if (
        best_k < 0
        or n_prev <= 2 * max(1, best_present)
        or np.int64(best_present) * np.int64(n_valid) > np.int64(20000000)
    ):
        return (
            False,
            np.empty(1, dtype=np.int32),
            np.empty(1, dtype=np.int32),
            np.empty(1, dtype=np.int32),
            np.empty(1, dtype=np.int64),
        )

    if best_k != 0:
        tmp_e = inc_e_idx[0]
        inc_e_idx[0] = inc_e_idx[best_k]
        inc_e_idx[best_k] = tmp_e
        tmp_o = inc_other[0]
        inc_other[0] = inc_other[best_k]
        inc_other[best_k] = tmp_o
        tmp_w = inc_w[0]
        inc_w[0] = inc_w[best_k]
        inc_w[best_k] = tmp_w
        tmp_t = inc_t[0]
        inc_t[0] = inc_t[best_k]
        inc_t[best_k] = tmp_t
        tmp_h = inc_i_is_hi[0]
        inc_i_is_hi[0] = inc_i_is_hi[best_k]
        inc_i_is_hi[best_k] = tmp_h
        tmp_fp = inc_fpos[0]
        inc_fpos[0] = inc_fpos[best_k]
        inc_fpos[best_k] = tmp_fp
        for fv_s in range(max_nf):
            tmp_m = min_pf[0, fv_s]
            min_pf[0, fv_s] = min_pf[best_k, fv_s]
            min_pf[best_k, fv_s] = tmp_m

    u0 = int(inc_other[0])
    nf0 = int(num_fluxes[u0])
    r0 = int(ranks[u0])
    e0_id = int(inc_e_idx[0])
    w0 = int(inc_w[0])
    t0 = np.int64(inc_t[0])
    hi0 = int(inc_i_is_hi[0])
    use_tr_lb = (t0 & np.int64(0xF)) == 0 and rank_i * r0 >= 4

    csr_start = np.zeros(max(1, nf0), dtype=np.int32)
    csr_end = np.zeros(max(1, nf0), dtype=np.int32)
    cap_c = max(256, min(best_present * min(n_valid, 32), 65536))
    csr_iv = np.empty(cap_c, dtype=np.int32)
    csr_de = np.empty(cap_c, dtype=np.int64)
    c_len = 0

    for fv in range(nf0):
        mpf = np.int64(min_pf[0, fv])
        if mpf > wlen:
            continue
        s_pos = c_len
        for idx_v in range(n_valid):
            bdeg = np.int64(fi_bdeg[idx_v])
            if mpf + bdeg > max_step_idx_global:
                break
            f_idx = int(valid_fi[idx_v])
            if use_tr_lb:
                lb0 = _trace_lb_edge_numba(
                    node_i,
                    f_idx,
                    u0,
                    fv,
                    e0_id,
                    w0,
                    t0,
                    hi0,
                    rank_i,
                    r0,
                    flux_sum,
                    pot_hi,
                    pot_lo,
                    half_integer,
                )
                if mpf + bdeg + lb0 > max_step_idx_global:
                    continue
            edim0 = _eval_inc_edge_shifted_numba(
                node_i,
                f_idx,
                u0,
                fv,
                e0_id,
                w0,
                t0,
                hi0,
                rank_i,
                r0,
                flux_arr,
                pot_hi,
                pot_lo,
                half_integer,
            )
            de = bdeg + edim0
            if mpf + de <= max_step_idx_global:
                if c_len == cap_c:
                    new_cap_c = cap_c * 2
                    niv = np.empty(new_cap_c, dtype=np.int32)
                    nde = np.empty(new_cap_c, dtype=np.int64)
                    niv[:c_len] = csr_iv[:c_len]
                    nde[:c_len] = csr_de[:c_len]
                    csr_iv = niv
                    csr_de = nde
                    cap_c = new_cap_c
                csr_iv[c_len] = idx_v
                csr_de[c_len] = de
                c_len += 1
        e_pos = c_len
        seg_n = e_pos - s_pos
        if seg_n > 1:
            if seg_n <= 32:
                for a in range(s_pos + 1, e_pos):
                    key_de = csr_de[a]
                    key_iv = csr_iv[a]
                    b = a - 1
                    while b >= s_pos and csr_de[b] > key_de:
                        csr_de[b + 1] = csr_de[b]
                        csr_iv[b + 1] = csr_iv[b]
                        b -= 1
                    csr_de[b + 1] = key_de
                    csr_iv[b + 1] = key_iv
            else:
                ord_s = np.argsort(csr_de[s_pos:e_pos])
                tmp_iv = csr_iv[s_pos:e_pos].copy()
                tmp_de = csr_de[s_pos:e_pos].copy()
                for k_s in range(seg_n):
                    oi = int(ord_s[k_s])
                    csr_iv[s_pos + k_s] = tmp_iv[oi]
                    csr_de[s_pos + k_s] = tmp_de[oi]
        csr_start[fv] = s_pos
        csr_end[fv] = e_pos

    return True, csr_start, csr_end, csr_iv[:c_len], csr_de[:c_len]


@njit(cache=True)
def _dp_phase2_chunk_1limb_numba(
    p_start: int,
    p_end: int,
    node_i: int,
    rank_i: int,
    step_idx: int,
    num_nodes: int,
    order_2x: int,
    eff_order_2x: int,
    dp_offset: int,
    wlen: int,
    rem_after_step: int,
    is_branch: bool,
    keep_node_flux: int,
    cv_in_prev: bool,
    cv_is_cur: bool,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
    prev_flen: int,
    prev_fnodes: np.ndarray,
    prev_shifts: np.ndarray,
    prev_masks: np.ndarray,
    pos_in_cur: np.ndarray,
    cur_shifts: np.ndarray,
    i_pos: int,
    i_shift: np.int64,
    prev_keys: np.ndarray,
    prev_bounds: np.ndarray,
    prev_vals: np.ndarray,
    valid_fi: np.ndarray,
    fi_bdeg: np.ndarray,
    fi_span: np.ndarray,
    fi_1limb: np.ndarray,
    n_inc: int,
    inc_e_idx: np.ndarray,
    inc_other: np.ndarray,
    inc_w: np.ndarray,
    inc_t: np.ndarray,
    inc_i_is_hi: np.ndarray,
    use_csr: bool,
    csr_start: np.ndarray,
    csr_end: np.ndarray,
    csr_iv: np.ndarray,
    csr_de: np.ndarray,
    ranks: np.ndarray,
    flux_arr: np.ndarray,
    flux_sum: np.ndarray,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    half_integer: int,
    hard_bytes: np.int64,
    soft_bytes: np.int64,
    base_prev_bytes: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.int64, int]:
    """Execute 1-limb Phase-2 DP transitions for `p_idx in [p_start, p_end)`.

    Args:
        p_start: Inclusive start row index in `prev_keys`.
        p_end: Exclusive end row index in `prev_keys`.
        node_i: Current core gauge node index.
        rank_i: Cartan rank of `node_i`.
        step_idx: Current Phase-2 step index in `0 .. n_core - 1`.
        num_nodes: Total number of gauge nodes.
        order_2x: Twice the maximum truncation order in `t`.
        eff_order_2x: Effective shifted truncation order in branch mode.
        dp_offset: Column offset accommodating negative intermediate degrees.
        wlen: Column width per limb.
        rem_after_step: Lower bound on remaining core degrees after `step_idx`.
        is_branch: Whether evaluating a cut-vertex branch.
        keep_node_flux: Retained cut-vertex node index in branch mode.
        cv_in_prev: Whether `keep_node_flux` was placed before `step_idx`.
        cv_is_cur: Whether `node_i == keep_node_flux`.
        max_cv_shift: Maximum cut-vertex conformal dimension shift.
        cv_shifts: Per-flux cut-vertex conformal dimension shifts.
        prev_flen: Number of frontier nodes in `prev_keys`.
        prev_fnodes: Node indices packed in `prev_keys`.
        prev_shifts: Bit shifts of `prev_fnodes` in `prev_keys`.
        prev_masks: Bit masks of `prev_fnodes` in `prev_keys`.
        pos_in_cur: Slot index of each node in the outgoing frontier (`-1` if
            eliminated).
        cur_shifts: Bit shifts of outgoing frontier slots.
        i_pos: Outgoing frontier slot of `node_i` (`-1` if eliminated).
        i_shift: Bit shift of `node_i` in outgoing keys.
        prev_keys: Incoming packed frontier keys.
        prev_bounds: Incoming packed row span bounds.
        prev_vals: Incoming 1-limb coefficient slab.
        valid_fi: Degree-sorted active flux indices on `node_i`.
        fi_bdeg: Base shifted degrees of `valid_fi`.
        fi_span: Active polynomial spans of `valid_fi`.
        fi_1limb: 1-limb polynomial rows for `valid_fi`.
        n_inc: Number of incident edges to previously placed frontier nodes.
        inc_e_idx: Incident edge indices.
        inc_other: Neighboring frontier node indices per incident edge.
        inc_w: Incident edge multiplicities.
        inc_t: Bit-packed incident edge types and charges.
        inc_i_is_hi: Orientation flags (`1` if `node_i > other`).
        use_csr: Whether `csr_*` compatible-flux tables are active on edge `0`.
        csr_start: CSR row start offsets indexed by `active_f[inc_other[0]]`.
        csr_end: CSR row end offsets indexed by `active_f[inc_other[0]]`.
        csr_iv: CSR indices into `valid_fi`.
        csr_de: CSR pre-summed `fi_bdeg + edge_0` shifts.
        ranks: Array of gauge node ranks.
        flux_arr: Precomputed Weyl-ordered magnetic flux vectors.
        flux_sum: Precomputed flux trace sums.
        pot_hi: Edge potentials for higher-index endpoints.
        pot_lo: Edge potentials for lower-index endpoints.
        half_integer: Bit-shift flag (`1` for half-integer, `0` for integer).
        hard_bytes: Hard memory limit in bytes (`-1` if disabled).
        soft_bytes: Soft memory ceiling in bytes (`-1` if disabled).
        base_prev_bytes: Bytes occupied by `prev_vals` during this step.

    Returns:
        tuple: `(out_keys, out_bounds, out_vals, n_out, max_abs_out, status)`.
    """
    row_bytes = np.int64(wlen * 8 + 24)
    cap = 256
    ht_cap = 512
    ht_mask = np.int64(ht_cap - 1)
    out_keys = np.empty(cap, dtype=np.int64)
    out_bounds = np.empty(cap, dtype=np.int64)
    out_vals = np.zeros((cap, wlen), dtype=np.int64)
    ht_idx = np.full(ht_cap, -1, dtype=np.int32)
    n_out = 0

    active_f = np.zeros(num_nodes, dtype=np.int32)
    n_valid = len(valid_fi)
    n_cv_shifts = len(cv_shifts)
    max_step_idx_global = min(
        wlen - 1, dp_offset + eff_order_2x - rem_after_step
    )
    u0_csr = int(inc_other[0]) if (use_csr and n_inc > 0) else -1
    start_ke = 1 if use_csr else 0

    for p_idx in range(p_start, p_end):
        tb_p = prev_bounds[p_idx]
        p_first = int((tb_p >> np.int64(30)) & np.int64(0x3FFFFFFF))
        p_last = int(tb_p & np.int64(0x3FFFFFFF)) - 1
        if p_first > p_last:
            continue

        prev_key = prev_keys[p_idx]
        base_new_key = np.int64(0)
        if step_idx > 0:
            for k_f in range(prev_flen):
                u_node = int(prev_fnodes[k_f])
                f_val = np.int32(
                    (prev_key >> prev_shifts[k_f]) & prev_masks[k_f]
                )
                active_f[u_node] = f_val
                p_cur = int(pos_in_cur[u_node])
                if p_cur != -1:
                    base_new_key |= np.int64(f_val) << cur_shifts[p_cur]

        if is_branch and cv_in_prev:
            f_cv = int(active_f[keep_node_flux])
            sh_cv = int(cv_shifts[f_cv]) if f_cv < n_cv_shifts else max_cv_shift
            max_step_idx_p = min(
                wlen - 1, dp_offset + order_2x + sh_cv - rem_after_step
            )
        else:
            max_step_idx_p = max_step_idx_global

        prev_row = prev_vals[p_idx]
        iter_len = (
            int(csr_end[active_f[u0_csr]] - csr_start[active_f[u0_csr]])
            if use_csr
            else n_valid
        )
        csr_base = int(csr_start[active_f[u0_csr]]) if use_csr else 0

        for it_k in range(iter_len):
            if use_csr:
                c_pos = csr_base + it_k
                idx_v = int(csr_iv[c_pos])
                d_init = int(csr_de[c_pos])
                if not cv_is_cur:
                    if p_first + d_init > max_step_idx_p:
                        break
                elif p_first + d_init > max_step_idx_global:
                    break
            else:
                idx_v = it_k
                d_init = int(fi_bdeg[idx_v])
                if not cv_is_cur:
                    if p_first + d_init > max_step_idx_p:
                        break
                elif p_first + d_init > max_step_idx_global:
                    break

            f_idx = int(valid_fi[idx_v])
            if cv_is_cur:
                sh_fi = (
                    int(cv_shifts[f_idx])
                    if f_idx < n_cv_shifts
                    else max_cv_shift
                )
                max_step_idx = min(
                    wlen - 1, dp_offset + order_2x + sh_fi - rem_after_step
                )
                if p_first + d_init > max_step_idx:
                    continue
            else:
                max_step_idx = max_step_idx_p

            shift_tot = np.int64(d_init)
            pruned_edge = False
            for k_e in range(start_ke, n_inc):
                other = int(inc_other[k_e])
                f_other = int(active_f[other])
                r_o = int(ranks[other])
                e_id = int(inc_e_idx[k_e])
                w_e = int(inc_w[k_e])
                t_e = np.int64(inc_t[k_e])
                hi_e = int(inc_i_is_hi[k_e])
                if (t_e & np.int64(0xF)) == 0 and rank_i * r_o >= 4:
                    lb_e = _trace_lb_edge_numba(
                        node_i,
                        f_idx,
                        other,
                        f_other,
                        e_id,
                        w_e,
                        t_e,
                        hi_e,
                        rank_i,
                        r_o,
                        flux_sum,
                        pot_hi,
                        pot_lo,
                        half_integer,
                    )
                    if p_first + shift_tot + lb_e > max_step_idx:
                        pruned_edge = True
                        break
                shift_tot += _eval_inc_edge_shifted_numba(
                    node_i,
                    f_idx,
                    other,
                    f_other,
                    e_id,
                    w_e,
                    t_e,
                    hi_e,
                    rank_i,
                    r_o,
                    flux_arr,
                    pot_hi,
                    pot_lo,
                    half_integer,
                )
                if p_first + shift_tot > max_step_idx:
                    pruned_edge = True
                    break

            if pruned_edge or p_first + shift_tot > max_step_idx:
                continue

            new_key = (
                base_new_key | (np.int64(f_idx) << i_shift)
                if i_pos != -1
                else base_new_key
            )

            slot = _hash_key_int64(new_key, ht_mask)
            row_idx = -1
            while True:
                cand_r = int(ht_idx[slot])
                if cand_r == -1:
                    break
                if out_keys[cand_r] == new_key:
                    row_idx = cand_r
                    break
                slot = (slot + np.int64(1)) & ht_mask

            if row_idx == -1:
                if n_out == cap:
                    new_cap = cap * 2
                    need_b = base_prev_bytes + np.int64(new_cap) * row_bytes
                    if hard_bytes > 0 and need_b > hard_bytes:
                        return (
                            out_keys[:1],
                            out_bounds[:1],
                            out_vals[:1],
                            0,
                            np.int64(0),
                            2,
                        )
                    if soft_bytes > 0 and need_b > soft_bytes:
                        return (
                            out_keys[:1],
                            out_bounds[:1],
                            out_vals[:1],
                            0,
                            np.int64(0),
                            1,
                        )
                    nk = np.empty(new_cap, dtype=np.int64)
                    nb = np.empty(new_cap, dtype=np.int64)
                    nv = np.zeros((new_cap, wlen), dtype=np.int64)
                    nk[:n_out] = out_keys[:n_out]
                    nb[:n_out] = out_bounds[:n_out]
                    nv[:n_out] = out_vals[:n_out]
                    out_keys = nk
                    out_bounds = nb
                    out_vals = nv
                    cap = new_cap
                    ht_cap = _next_pow2_int(2 * cap)
                    ht_mask = np.int64(ht_cap - 1)
                    ht_idx = np.full(ht_cap, -1, dtype=np.int32)
                    for r_re in range(n_out):
                        s_re = _hash_key_int64(out_keys[r_re], ht_mask)
                        while ht_idx[s_re] != -1:
                            s_re = (s_re + np.int64(1)) & ht_mask
                        ht_idx[s_re] = r_re
                    slot = _hash_key_int64(new_key, ht_mask)
                    while ht_idx[slot] != -1:
                        slot = (slot + np.int64(1)) & ht_mask

                row_idx = n_out
                n_out += 1
                used_b = base_prev_bytes + np.int64(n_out) * row_bytes
                if hard_bytes > 0 and used_b > hard_bytes:
                    return (
                        out_keys[:1],
                        out_bounds[:1],
                        out_vals[:1],
                        0,
                        np.int64(0),
                        2,
                    )
                if soft_bytes > 0 and used_b > soft_bytes:
                    return (
                        out_keys[:1],
                        out_bounds[:1],
                        out_vals[:1],
                        0,
                        np.int64(0),
                        1,
                    )
                ht_idx[slot] = row_idx
                out_keys[row_idx] = new_key
                t_first = wlen
                t_last = -1
            else:
                tb_t = out_bounds[row_idx]
                t_first = int((tb_t >> np.int64(30)) & np.int64(0x3FFFFFFF))
                t_last = int(tb_t & np.int64(0x3FFFFFFF)) - 1

            target = out_vals[row_idx]
            sp_len = int(fi_span[idx_v])
            fi_row = fi_1limb[idx_v]
            lim_e1 = min(p_last, int(max_step_idx - shift_tot))
            for e1 in range(p_first, lim_e1 + 1):
                c1 = prev_row[e1]
                if c1 == 0:
                    continue
                base_dst = int(e1 + shift_tot)
                lim_e2 = min(sp_len - 1, max_step_idx - base_dst)
                for e2 in range(lim_e2 + 1):
                    c2 = fi_row[e2]
                    if c2 != 0:
                        dst = base_dst + e2
                        if 0 <= dst < wlen:
                            nv_d, ov_d = _mul_add_int64_checked(
                                target[dst], c1, c2
                            )
                            if ov_d:
                                return (
                                    out_keys[:1],
                                    out_bounds[:1],
                                    out_vals[:1],
                                    0,
                                    np.int64(0),
                                    3,
                                )
                            target[dst] = nv_d
                            if dst < t_first:
                                t_first = dst
                            if dst > t_last:
                                t_last = dst
            out_bounds[row_idx] = _pack_slab_bound(0, t_first, t_last)

    max_abs_out = np.int64(0)
    for r in range(n_out):
        tb_r = out_bounds[r]
        tf = int((tb_r >> np.int64(30)) & np.int64(0x3FFFFFFF))
        tl = int(tb_r & np.int64(0x3FFFFFFF)) - 1
        for c in range(tf, tl + 1):
            v = out_vals[r, c]
            av = -v if v < 0 else v
            if av > max_abs_out:
                max_abs_out = av

    if n_out == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.zeros((1, wlen), dtype=np.int64),
            0,
            np.int64(0),
            0,
        )
    return (
        out_keys[:n_out],
        out_bounds[:n_out],
        out_vals[:n_out],
        n_out,
        max_abs_out,
        0,
    )


@njit(cache=True)
def _dp_phase2_chunk_4limb_numba(
    p_start: int,
    p_end: int,
    node_i: int,
    rank_i: int,
    step_idx: int,
    num_nodes: int,
    order_2x: int,
    eff_order_2x: int,
    dp_offset: int,
    wlen: int,
    rem_after_step: int,
    is_branch: bool,
    keep_node_flux: int,
    cv_in_prev: bool,
    cv_is_cur: bool,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
    prev_flen: int,
    prev_fnodes: np.ndarray,
    prev_shifts: np.ndarray,
    prev_masks: np.ndarray,
    pos_in_cur: np.ndarray,
    cur_shifts: np.ndarray,
    i_pos: int,
    i_shift: np.int64,
    prev_keys: np.ndarray,
    prev_bounds: np.ndarray,
    prev_vals: np.ndarray,
    valid_fi: np.ndarray,
    fi_bdeg: np.ndarray,
    fi_span: np.ndarray,
    fi_4limb: np.ndarray,
    n_inc: int,
    inc_e_idx: np.ndarray,
    inc_other: np.ndarray,
    inc_w: np.ndarray,
    inc_t: np.ndarray,
    inc_i_is_hi: np.ndarray,
    use_csr: bool,
    csr_start: np.ndarray,
    csr_end: np.ndarray,
    csr_iv: np.ndarray,
    csr_de: np.ndarray,
    ranks: np.ndarray,
    flux_arr: np.ndarray,
    flux_sum: np.ndarray,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    half_integer: int,
    hard_bytes: np.int64,
    soft_bytes: np.int64,
    base_prev_bytes: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Execute 4-limb Phase-2 DP transitions for `p_idx in [p_start, p_end)`.

    Args:
        p_start: Inclusive start row index in `prev_keys`.
        p_end: Exclusive end row index in `prev_keys`.
        node_i: Current core gauge node index.
        rank_i: Cartan rank of `node_i`.
        step_idx: Current Phase-2 step index in `0 .. n_core - 1`.
        num_nodes: Total number of gauge nodes.
        order_2x: Twice the maximum truncation order in `t`.
        eff_order_2x: Effective shifted truncation order in branch mode.
        dp_offset: Column offset accommodating negative intermediate degrees.
        wlen: Column width per limb.
        rem_after_step: Lower bound on remaining core degrees after `step_idx`.
        is_branch: Whether evaluating a cut-vertex branch.
        keep_node_flux: Retained cut-vertex node index in branch mode.
        cv_in_prev: Whether `keep_node_flux` was placed before `step_idx`.
        cv_is_cur: Whether `node_i == keep_node_flux`.
        max_cv_shift: Maximum cut-vertex conformal dimension shift.
        cv_shifts: Per-flux cut-vertex conformal dimension shifts.
        prev_flen: Number of frontier nodes in `prev_keys`.
        prev_fnodes: Node indices packed in `prev_keys`.
        prev_shifts: Bit shifts of `prev_fnodes` in `prev_keys`.
        prev_masks: Bit masks of `prev_fnodes` in `prev_keys`.
        pos_in_cur: Slot index of each node in the outgoing frontier (`-1` if
            eliminated).
        cur_shifts: Bit shifts of outgoing frontier slots.
        i_pos: Outgoing frontier slot of `node_i` (`-1` if eliminated).
        i_shift: Bit shift of `node_i` in outgoing keys.
        prev_keys: Incoming packed frontier keys.
        prev_bounds: Incoming packed row span bounds.
        prev_vals: Incoming 4-limb coefficient slab.
        valid_fi: Degree-sorted active flux indices on `node_i`.
        fi_bdeg: Base shifted degrees of `valid_fi`.
        fi_span: Active polynomial spans of `valid_fi`.
        fi_4limb: 4-limb base-`2^26` polynomial rows for `valid_fi`.
        n_inc: Number of incident edges to previously placed frontier nodes.
        inc_e_idx: Incident edge indices.
        inc_other: Neighboring frontier node indices per incident edge.
        inc_w: Incident edge multiplicities.
        inc_t: Bit-packed incident edge types and charges.
        inc_i_is_hi: Orientation flags (`1` if `node_i > other`).
        use_csr: Whether `csr_*` compatible-flux tables are active on edge `0`.
        csr_start: CSR row start offsets indexed by `active_f[inc_other[0]]`.
        csr_end: CSR row end offsets indexed by `active_f[inc_other[0]]`.
        csr_iv: CSR indices into `valid_fi`.
        csr_de: CSR pre-summed `fi_bdeg + edge_0` shifts.
        ranks: Array of gauge node ranks.
        flux_arr: Precomputed Weyl-ordered magnetic flux vectors.
        flux_sum: Precomputed flux trace sums.
        pot_hi: Edge potentials for higher-index endpoints.
        pot_lo: Edge potentials for lower-index endpoints.
        half_integer: Bit-shift flag (`1` for half-integer, `0` for integer).
        hard_bytes: Hard memory limit in bytes (`-1` if disabled).
        soft_bytes: Soft memory ceiling in bytes (`-1` if disabled).
        base_prev_bytes: Bytes occupied by `prev_vals` during this step.

    Returns:
        tuple: `(out_keys, out_bounds, out_vals, n_out, status)`.
    """
    wlen2 = 2 * wlen
    wlen3 = 3 * wlen
    wlen4 = 4 * wlen
    max_span = fi_4limb.shape[1] // 4
    ms2 = 2 * max_span
    ms3 = 3 * max_span
    row_bytes = np.int64(wlen4 * 8 + 28)

    cap = 256
    ht_cap = 512
    ht_mask = np.int64(ht_cap - 1)
    out_keys = np.empty(cap, dtype=np.int64)
    out_bounds = np.empty(cap, dtype=np.int64)
    out_vals = np.zeros((cap, wlen4), dtype=np.int64)
    row_hits = np.zeros(cap, dtype=np.int32)
    ht_idx = np.full(ht_cap, -1, dtype=np.int32)
    n_out = 0

    active_f = np.zeros(num_nodes, dtype=np.int32)
    n_valid = len(valid_fi)
    n_cv_shifts = len(cv_shifts)
    max_step_idx_global = min(
        wlen - 1, dp_offset + eff_order_2x - rem_after_step
    )
    u0_csr = int(inc_other[0]) if (use_csr and n_inc > 0) else -1
    start_ke = 1 if use_csr else 0

    for p_idx in range(p_start, p_end):
        tb_p = prev_bounds[p_idx]
        p_first = int((tb_p >> np.int64(30)) & np.int64(0x3FFFFFFF))
        p_last = int(tb_p & np.int64(0x3FFFFFFF)) - 1
        if p_first > p_last:
            continue

        prev_key = prev_keys[p_idx]
        base_new_key = np.int64(0)
        if step_idx > 0:
            for k_f in range(prev_flen):
                u_node = int(prev_fnodes[k_f])
                f_val = np.int32(
                    (prev_key >> prev_shifts[k_f]) & prev_masks[k_f]
                )
                active_f[u_node] = f_val
                p_cur = int(pos_in_cur[u_node])
                if p_cur != -1:
                    base_new_key |= np.int64(f_val) << cur_shifts[p_cur]

        if is_branch and cv_in_prev:
            f_cv = int(active_f[keep_node_flux])
            sh_cv = int(cv_shifts[f_cv]) if f_cv < n_cv_shifts else max_cv_shift
            max_step_idx_p = min(
                wlen - 1, dp_offset + order_2x + sh_cv - rem_after_step
            )
        else:
            max_step_idx_p = max_step_idx_global

        prev_row = prev_vals[p_idx]
        iter_len = (
            int(csr_end[active_f[u0_csr]] - csr_start[active_f[u0_csr]])
            if use_csr
            else n_valid
        )
        csr_base = int(csr_start[active_f[u0_csr]]) if use_csr else 0

        for it_k in range(iter_len):
            if use_csr:
                c_pos = csr_base + it_k
                idx_v = int(csr_iv[c_pos])
                d_init = int(csr_de[c_pos])
                if not cv_is_cur:
                    if p_first + d_init > max_step_idx_p:
                        break
                elif p_first + d_init > max_step_idx_global:
                    break
            else:
                idx_v = it_k
                d_init = int(fi_bdeg[idx_v])
                if not cv_is_cur:
                    if p_first + d_init > max_step_idx_p:
                        break
                elif p_first + d_init > max_step_idx_global:
                    break

            f_idx = int(valid_fi[idx_v])
            if cv_is_cur:
                sh_fi = (
                    int(cv_shifts[f_idx])
                    if f_idx < n_cv_shifts
                    else max_cv_shift
                )
                max_step_idx = min(
                    wlen - 1, dp_offset + order_2x + sh_fi - rem_after_step
                )
                if p_first + d_init > max_step_idx:
                    continue
            else:
                max_step_idx = max_step_idx_p

            shift_tot = np.int64(d_init)
            pruned_edge = False
            for k_e in range(start_ke, n_inc):
                other = int(inc_other[k_e])
                f_other = int(active_f[other])
                r_o = int(ranks[other])
                e_id = int(inc_e_idx[k_e])
                w_e = int(inc_w[k_e])
                t_e = np.int64(inc_t[k_e])
                hi_e = int(inc_i_is_hi[k_e])
                if (t_e & np.int64(0xF)) == 0 and rank_i * r_o >= 4:
                    lb_e = _trace_lb_edge_numba(
                        node_i,
                        f_idx,
                        other,
                        f_other,
                        e_id,
                        w_e,
                        t_e,
                        hi_e,
                        rank_i,
                        r_o,
                        flux_sum,
                        pot_hi,
                        pot_lo,
                        half_integer,
                    )
                    if p_first + shift_tot + lb_e > max_step_idx:
                        pruned_edge = True
                        break
                shift_tot += _eval_inc_edge_shifted_numba(
                    node_i,
                    f_idx,
                    other,
                    f_other,
                    e_id,
                    w_e,
                    t_e,
                    hi_e,
                    rank_i,
                    r_o,
                    flux_arr,
                    pot_hi,
                    pot_lo,
                    half_integer,
                )
                if p_first + shift_tot > max_step_idx:
                    pruned_edge = True
                    break

            if pruned_edge or p_first + shift_tot > max_step_idx:
                continue

            new_key = (
                base_new_key | (np.int64(f_idx) << i_shift)
                if i_pos != -1
                else base_new_key
            )

            slot = _hash_key_int64(new_key, ht_mask)
            row_idx = -1
            while True:
                cand_r = int(ht_idx[slot])
                if cand_r == -1:
                    break
                if out_keys[cand_r] == new_key:
                    row_idx = cand_r
                    break
                slot = (slot + np.int64(1)) & ht_mask

            if row_idx == -1:
                if n_out == cap:
                    new_cap = cap * 2
                    need_b = base_prev_bytes + np.int64(new_cap) * row_bytes
                    if hard_bytes > 0 and need_b > hard_bytes:
                        return out_keys[:1], out_bounds[:1], out_vals[:1], 0, 2
                    if soft_bytes > 0 and need_b > soft_bytes:
                        return out_keys[:1], out_bounds[:1], out_vals[:1], 0, 1
                    nk = np.empty(new_cap, dtype=np.int64)
                    nb = np.empty(new_cap, dtype=np.int64)
                    nv = np.zeros((new_cap, wlen4), dtype=np.int64)
                    nh = np.zeros(new_cap, dtype=np.int32)
                    nk[:n_out] = out_keys[:n_out]
                    nb[:n_out] = out_bounds[:n_out]
                    nv[:n_out] = out_vals[:n_out]
                    nh[:n_out] = row_hits[:n_out]
                    out_keys = nk
                    out_bounds = nb
                    out_vals = nv
                    row_hits = nh
                    cap = new_cap
                    ht_cap = _next_pow2_int(2 * cap)
                    ht_mask = np.int64(ht_cap - 1)
                    ht_idx = np.full(ht_cap, -1, dtype=np.int32)
                    for r_re in range(n_out):
                        s_re = _hash_key_int64(out_keys[r_re], ht_mask)
                        while ht_idx[s_re] != -1:
                            s_re = (s_re + np.int64(1)) & ht_mask
                        ht_idx[s_re] = r_re
                    slot = _hash_key_int64(new_key, ht_mask)
                    while ht_idx[slot] != -1:
                        slot = (slot + np.int64(1)) & ht_mask

                row_idx = n_out
                n_out += 1
                used_b = base_prev_bytes + np.int64(n_out) * row_bytes
                if hard_bytes > 0 and used_b > hard_bytes:
                    return out_keys[:1], out_bounds[:1], out_vals[:1], 0, 2
                if soft_bytes > 0 and used_b > soft_bytes:
                    return out_keys[:1], out_bounds[:1], out_vals[:1], 0, 1
                ht_idx[slot] = row_idx
                out_keys[row_idx] = new_key
                t_first = wlen
                t_last = -1
            else:
                tb_t = out_bounds[row_idx]
                t_first = int((tb_t >> np.int64(30)) & np.int64(0x3FFFFFFF))
                t_last = int(tb_t & np.int64(0x3FFFFFFF)) - 1

            target = out_vals[row_idx]
            sp_len = int(fi_span[idx_v])
            fi_row = fi_4limb[idx_v]
            lim60 = np.int64(1) << np.int64(60)
            lim_e1 = min(p_last, int(max_step_idx - shift_tot))
            for e1 in range(p_first, lim_e1 + 1):
                u0 = prev_row[e1]
                u1 = prev_row[wlen + e1]
                u2 = prev_row[wlen2 + e1]
                u3 = prev_row[wlen3 + e1]
                if u0 == 0 and u1 == 0 and u2 == 0 and u3 == 0:
                    continue
                base_dst = int(e1 + shift_tot)
                lim_e2 = min(sp_len - 1, max_step_idx - base_dst)
                for e2 in range(lim_e2 + 1):
                    m0 = fi_row[e2]
                    m1 = fi_row[max_span + e2]
                    m2 = fi_row[ms2 + e2]
                    m3 = fi_row[ms3 + e2]
                    if m0 == 0 and m1 == 0 and m2 == 0 and m3 == 0:
                        continue
                    dst = base_dst + e2
                    if 0 <= dst < wlen:
                        if (
                            (u1 != 0 and m3 != 0)
                            or (u2 != 0 and (m2 != 0 or m3 != 0))
                            or (u3 != 0 and (m1 != 0 or m2 != 0 or m3 != 0))
                        ):
                            return (
                                out_keys[:1],
                                out_bounds[:1],
                                out_vals[:1],
                                0,
                                3,
                            )
                        d0 = target[dst] + u0 * m0
                        d1 = target[wlen + dst] + u0 * m1 + u1 * m0
                        d2 = target[wlen2 + dst] + u0 * m2 + u1 * m1 + u2 * m0
                        d3 = (
                            target[wlen3 + dst]
                            + u0 * m3
                            + u1 * m2
                            + u2 * m1
                            + u3 * m0
                        )
                        target[dst] = d0
                        target[wlen + dst] = d1
                        target[wlen2 + dst] = d2
                        target[wlen3 + dst] = d3
                        if (
                            d0 >= lim60
                            or d0 <= -lim60
                            or d1 >= lim60
                            or d1 <= -lim60
                            or d2 >= lim60
                            or d2 <= -lim60
                            or d3 >= lim60
                            or d3 <= -lim60
                        ) and _carry_4limb_slot_numba(target, dst, wlen) < 0:
                            return (
                                out_keys[:1],
                                out_bounds[:1],
                                out_vals[:1],
                                0,
                                3,
                            )
                        if dst < t_first:
                            t_first = dst
                        if dst > t_last:
                            t_last = dst
            hits_now = row_hits[row_idx] + 1
            row_hits[row_idx] = hits_now
            if (hits_now & 15) == 0 and t_first <= t_last:
                h_flag = _normalize_4limb_row_numba(
                    target, t_first, t_last, wlen
                )
                if h_flag < 0:
                    return out_keys[:1], out_bounds[:1], out_vals[:1], 0, 3
                out_bounds[row_idx] = _pack_slab_bound(h_flag, t_first, t_last)
            else:
                out_bounds[row_idx] = _pack_slab_bound(1, t_first, t_last)

    for r in range(n_out):
        tb_r = out_bounds[r]
        tf = int((tb_r >> np.int64(30)) & np.int64(0x3FFFFFFF))
        tl = int(tb_r & np.int64(0x3FFFFFFF)) - 1
        if tf <= tl:
            h_flag = _normalize_4limb_row_numba(out_vals[r], tf, tl, wlen)
            if h_flag < 0:
                return out_keys[:1], out_bounds[:1], out_vals[:1], 0, 3
            out_bounds[r] = _pack_slab_bound(h_flag, tf, tl)

    if n_out == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.zeros((1, wlen4), dtype=np.int64),
            0,
            0,
        )
    return out_keys[:n_out], out_bounds[:n_out], out_vals[:n_out], n_out, 0


@njit(cache=True)
def _merge_1limb_slabs_numba(
    dst_keys: np.ndarray,
    dst_bounds: np.ndarray,
    dst_vals: np.ndarray,
    n_dst: int,
    src_keys: np.ndarray,
    src_bounds: np.ndarray,
    src_vals: np.ndarray,
    n_src: int,
    wlen: int,
    hard_bytes: np.int64,
    soft_bytes: np.int64,
    base_prev_bytes: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.int64, int]:
    """Merge a worker 1-limb slab into `(dst_keys, dst_bounds, dst_vals)`.

    Args:
        dst_keys: Destination packed frontier keys.
        dst_bounds: Destination packed row span bounds.
        dst_vals: Destination 1-limb coefficient slab.
        n_dst: Number of live rows in `dst_keys`.
        src_keys: Source worker packed frontier keys.
        src_bounds: Source worker packed row span bounds.
        src_vals: Source worker 1-limb coefficient slab.
        n_src: Number of live rows in `src_keys`.
        wlen: Column width per limb.
        hard_bytes: Hard memory limit in bytes (`-1` if disabled).
        soft_bytes: Soft memory ceiling in bytes (`-1` if disabled).
        base_prev_bytes: Bytes occupied by `prev_vals` during this step.

    Returns:
        tuple: `(dst_keys, dst_bounds, dst_vals, n_dst, max_abs, status)`.
    """
    row_bytes = np.int64(wlen * 8 + 24)
    cap = max(256, _next_pow2_int(max(1, n_dst + n_src // 2)))
    if dst_vals.shape[0] < cap or n_dst == 0:
        need_b0 = base_prev_bytes + np.int64(cap) * row_bytes
        if hard_bytes > 0 and need_b0 > hard_bytes:
            return (
                dst_keys[:1],
                dst_bounds[:1],
                dst_vals[:1],
                0,
                np.int64(0),
                2,
            )
        if soft_bytes > 0 and need_b0 > soft_bytes:
            return (
                dst_keys[:1],
                dst_bounds[:1],
                dst_vals[:1],
                0,
                np.int64(0),
                1,
            )
        nk0 = np.empty(cap, dtype=np.int64)
        nb0 = np.empty(cap, dtype=np.int64)
        nv0 = np.zeros((cap, wlen), dtype=np.int64)
        if n_dst > 0:
            nk0[:n_dst] = dst_keys[:n_dst]
            nb0[:n_dst] = dst_bounds[:n_dst]
            nv0[:n_dst] = dst_vals[:n_dst]
        dst_keys = nk0
        dst_bounds = nb0
        dst_vals = nv0
    else:
        cap = dst_vals.shape[0]

    ht_cap = _next_pow2_int(2 * cap)
    ht_mask = np.int64(ht_cap - 1)
    ht_idx = np.full(ht_cap, -1, dtype=np.int32)
    for r_d in range(n_dst):
        s_d = _hash_key_int64(dst_keys[r_d], ht_mask)
        while ht_idx[s_d] != -1:
            s_d = (s_d + np.int64(1)) & ht_mask
        ht_idx[s_d] = r_d

    for r_s in range(n_src):
        tb_s = src_bounds[r_s]
        sf = int((tb_s >> np.int64(30)) & np.int64(0x3FFFFFFF))
        sl = int(tb_s & np.int64(0x3FFFFFFF)) - 1
        if sf > sl:
            continue
        sk = src_keys[r_s]
        slot = _hash_key_int64(sk, ht_mask)
        row_idx = -1
        while True:
            cand_r = int(ht_idx[slot])
            if cand_r == -1:
                break
            if dst_keys[cand_r] == sk:
                row_idx = cand_r
                break
            slot = (slot + np.int64(1)) & ht_mask

        if row_idx == -1:
            if n_dst == cap:
                new_cap = cap * 2
                need_b = base_prev_bytes + np.int64(new_cap) * row_bytes
                if hard_bytes > 0 and need_b > hard_bytes:
                    return (
                        dst_keys[:1],
                        dst_bounds[:1],
                        dst_vals[:1],
                        0,
                        np.int64(0),
                        2,
                    )
                if soft_bytes > 0 and need_b > soft_bytes:
                    return (
                        dst_keys[:1],
                        dst_bounds[:1],
                        dst_vals[:1],
                        0,
                        np.int64(0),
                        1,
                    )
                nk = np.empty(new_cap, dtype=np.int64)
                nb = np.empty(new_cap, dtype=np.int64)
                nv = np.zeros((new_cap, wlen), dtype=np.int64)
                nk[:n_dst] = dst_keys[:n_dst]
                nb[:n_dst] = dst_bounds[:n_dst]
                nv[:n_dst] = dst_vals[:n_dst]
                dst_keys = nk
                dst_bounds = nb
                dst_vals = nv
                cap = new_cap
                ht_cap = _next_pow2_int(2 * cap)
                ht_mask = np.int64(ht_cap - 1)
                ht_idx = np.full(ht_cap, -1, dtype=np.int32)
                for r_re in range(n_dst):
                    s_re = _hash_key_int64(dst_keys[r_re], ht_mask)
                    while ht_idx[s_re] != -1:
                        s_re = (s_re + np.int64(1)) & ht_mask
                    ht_idx[s_re] = r_re
                slot = _hash_key_int64(sk, ht_mask)
                while ht_idx[slot] != -1:
                    slot = (slot + np.int64(1)) & ht_mask
            row_idx = n_dst
            n_dst += 1
            used_b = base_prev_bytes + np.int64(n_dst) * row_bytes
            if hard_bytes > 0 and used_b > hard_bytes:
                return (
                    dst_keys[:1],
                    dst_bounds[:1],
                    dst_vals[:1],
                    0,
                    np.int64(0),
                    2,
                )
            if soft_bytes > 0 and used_b > soft_bytes:
                return (
                    dst_keys[:1],
                    dst_bounds[:1],
                    dst_vals[:1],
                    0,
                    np.int64(0),
                    1,
                )
            ht_idx[slot] = row_idx
            dst_keys[row_idx] = sk
            dst_bounds[row_idx] = tb_s
            for c in range(sf, sl + 1):
                dst_vals[row_idx, c] = src_vals[r_s, c]
        else:
            tb_d = dst_bounds[row_idx]
            df = int((tb_d >> np.int64(30)) & np.int64(0x3FFFFFFF))
            dl = int(tb_d & np.int64(0x3FFFFFFF)) - 1
            cf = sf if sf < df else df
            cl = sl if sl > dl else dl
            for c in range(sf, sl + 1):
                nv_m, ov_m = _add_int64_checked(
                    dst_vals[row_idx, c], src_vals[r_s, c]
                )
                if ov_m:
                    return (
                        dst_keys[:1],
                        dst_bounds[:1],
                        dst_vals[:1],
                        0,
                        np.int64(0),
                        3,
                    )
                dst_vals[row_idx, c] = nv_m
            dst_bounds[row_idx] = _pack_slab_bound(0, cf, cl)

    max_abs = np.int64(0)
    for r in range(n_dst):
        tb_r = dst_bounds[r]
        tf = int((tb_r >> np.int64(30)) & np.int64(0x3FFFFFFF))
        tl = int(tb_r & np.int64(0x3FFFFFFF)) - 1
        for c in range(tf, tl + 1):
            v = dst_vals[r, c]
            av = -v if v < 0 else v
            if av > max_abs:
                max_abs = av
    return dst_keys, dst_bounds, dst_vals, n_dst, max_abs, 0


@njit(cache=True)
def _merge_4limb_slabs_numba(
    dst_keys: np.ndarray,
    dst_bounds: np.ndarray,
    dst_vals: np.ndarray,
    n_dst: int,
    src_keys: np.ndarray,
    src_bounds: np.ndarray,
    src_vals: np.ndarray,
    n_src: int,
    wlen: int,
    hard_bytes: np.int64,
    soft_bytes: np.int64,
    base_prev_bytes: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Merge a worker 4-limb slab into `(dst_keys, dst_bounds, dst_vals)`.

    Args:
        dst_keys: Destination packed frontier keys.
        dst_bounds: Destination packed row span bounds.
        dst_vals: Destination 4-limb coefficient slab.
        n_dst: Number of live rows in `dst_keys`.
        src_keys: Source worker packed frontier keys.
        src_bounds: Source worker packed row span bounds.
        src_vals: Source worker 4-limb coefficient slab.
        n_src: Number of live rows in `src_keys`.
        wlen: Column width per limb.
        hard_bytes: Hard memory limit in bytes (`-1` if disabled).
        soft_bytes: Soft memory ceiling in bytes (`-1` if disabled).
        base_prev_bytes: Bytes occupied by `prev_vals` during this step.

    Returns:
        tuple: `(dst_keys, dst_bounds, dst_vals, n_dst, status)`.
    """
    wlen2 = 2 * wlen
    wlen3 = 3 * wlen
    wlen4 = 4 * wlen
    row_bytes = np.int64(wlen4 * 8 + 28)
    cap = max(256, _next_pow2_int(max(1, n_dst + n_src // 2)))
    if dst_vals.shape[0] < cap or n_dst == 0:
        need_b0 = base_prev_bytes + np.int64(cap) * row_bytes
        if hard_bytes > 0 and need_b0 > hard_bytes:
            return dst_keys[:1], dst_bounds[:1], dst_vals[:1], 0, 2
        if soft_bytes > 0 and need_b0 > soft_bytes:
            return dst_keys[:1], dst_bounds[:1], dst_vals[:1], 0, 1
        nk0 = np.empty(cap, dtype=np.int64)
        nb0 = np.empty(cap, dtype=np.int64)
        nv0 = np.zeros((cap, wlen4), dtype=np.int64)
        if n_dst > 0:
            nk0[:n_dst] = dst_keys[:n_dst]
            nb0[:n_dst] = dst_bounds[:n_dst]
            nv0[:n_dst] = dst_vals[:n_dst]
        dst_keys = nk0
        dst_bounds = nb0
        dst_vals = nv0
    else:
        cap = dst_vals.shape[0]

    ht_cap = _next_pow2_int(2 * cap)
    ht_mask = np.int64(ht_cap - 1)
    ht_idx = np.full(ht_cap, -1, dtype=np.int32)
    for r_d in range(n_dst):
        s_d = _hash_key_int64(dst_keys[r_d], ht_mask)
        while ht_idx[s_d] != -1:
            s_d = (s_d + np.int64(1)) & ht_mask
        ht_idx[s_d] = r_d

    for r_s in range(n_src):
        tb_s = src_bounds[r_s]
        sf = int((tb_s >> np.int64(30)) & np.int64(0x3FFFFFFF))
        sl = int(tb_s & np.int64(0x3FFFFFFF)) - 1
        if sf > sl:
            continue
        sk = src_keys[r_s]
        slot = _hash_key_int64(sk, ht_mask)
        row_idx = -1
        while True:
            cand_r = int(ht_idx[slot])
            if cand_r == -1:
                break
            if dst_keys[cand_r] == sk:
                row_idx = cand_r
                break
            slot = (slot + np.int64(1)) & ht_mask

        if row_idx == -1:
            if n_dst == cap:
                new_cap = cap * 2
                need_b = base_prev_bytes + np.int64(new_cap) * row_bytes
                if hard_bytes > 0 and need_b > hard_bytes:
                    return dst_keys[:1], dst_bounds[:1], dst_vals[:1], 0, 2
                if soft_bytes > 0 and need_b > soft_bytes:
                    return dst_keys[:1], dst_bounds[:1], dst_vals[:1], 0, 1
                nk = np.empty(new_cap, dtype=np.int64)
                nb = np.empty(new_cap, dtype=np.int64)
                nv = np.zeros((new_cap, wlen4), dtype=np.int64)
                nk[:n_dst] = dst_keys[:n_dst]
                nb[:n_dst] = dst_bounds[:n_dst]
                nv[:n_dst] = dst_vals[:n_dst]
                dst_keys = nk
                dst_bounds = nb
                dst_vals = nv
                cap = new_cap
                ht_cap = _next_pow2_int(2 * cap)
                ht_mask = np.int64(ht_cap - 1)
                ht_idx = np.full(ht_cap, -1, dtype=np.int32)
                for r_re in range(n_dst):
                    s_re = _hash_key_int64(dst_keys[r_re], ht_mask)
                    while ht_idx[s_re] != -1:
                        s_re = (s_re + np.int64(1)) & ht_mask
                    ht_idx[s_re] = r_re
                slot = _hash_key_int64(sk, ht_mask)
                while ht_idx[slot] != -1:
                    slot = (slot + np.int64(1)) & ht_mask
            row_idx = n_dst
            n_dst += 1
            used_b = base_prev_bytes + np.int64(n_dst) * row_bytes
            if hard_bytes > 0 and used_b > hard_bytes:
                return dst_keys[:1], dst_bounds[:1], dst_vals[:1], 0, 2
            if soft_bytes > 0 and used_b > soft_bytes:
                return dst_keys[:1], dst_bounds[:1], dst_vals[:1], 0, 1
            ht_idx[slot] = row_idx
            dst_keys[row_idx] = sk
            dst_bounds[row_idx] = tb_s
            for c in range(sf, sl + 1):
                dst_vals[row_idx, c] = src_vals[r_s, c]
                dst_vals[row_idx, wlen + c] = src_vals[r_s, wlen + c]
                dst_vals[row_idx, wlen2 + c] = src_vals[r_s, wlen2 + c]
                dst_vals[row_idx, wlen3 + c] = src_vals[r_s, wlen3 + c]
        else:
            tb_d = dst_bounds[row_idx]
            df = int((tb_d >> np.int64(30)) & np.int64(0x3FFFFFFF))
            dl = int(tb_d & np.int64(0x3FFFFFFF)) - 1
            cf = sf if sf < df else df
            cl = sl if sl > dl else dl
            for c in range(sf, sl + 1):
                dst_vals[row_idx, c] += src_vals[r_s, c]
                dst_vals[row_idx, wlen + c] += src_vals[r_s, wlen + c]
                dst_vals[row_idx, wlen2 + c] += src_vals[r_s, wlen2 + c]
                dst_vals[row_idx, wlen3 + c] += src_vals[r_s, wlen3 + c]
            h_f = _normalize_4limb_row_numba(dst_vals[row_idx], cf, cl, wlen)
            if h_f < 0:
                return dst_keys[:1], dst_bounds[:1], dst_vals[:1], 0, 3
            dst_bounds[row_idx] = _pack_slab_bound(h_f, cf, cl)

    return dst_keys, dst_bounds, dst_vals, n_dst, 0


@njit(cache=True)
def _unpack_final_slab_numba(
    prev_keys: np.ndarray,
    prev_bounds: np.ndarray,
    prev_vals: np.ndarray,
    n_prev: int,
    slab_4limb: bool,
    is_branch: bool,
    shift_val: np.int64,
    mask_val: np.int64,
    order_2x: int,
    offset: int,
    dp_offset: int,
    wlen: int,
    arr_size: int,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Convert the final Phase-2 DP slab into caller output format.

    Args:
        prev_keys: Final packed frontier keys.
        prev_bounds: Final packed row span bounds.
        prev_vals: Final 1-limb or 4-limb coefficient slab.
        n_prev: Number of live rows in `prev_keys`.
        slab_4limb: Whether `prev_vals` is stored in 4-limb format.
        is_branch: Whether unpacking a cut-vertex branch table.
        shift_val: Bit shift of `keep_node_flux` in `prev_keys`.
        mask_val: Bit mask of `keep_node_flux` in `prev_keys`.
        order_2x: Twice the maximum truncation order in `t`.
        offset: Caller index offset for negative conformal dimensions.
        dp_offset: Internal Phase-2 column offset.
        wlen: Column width per limb in `prev_vals`.
        arr_size: Caller branch column width per limb.

    Returns:
        tuple: `(out_keys, out_vals, is_multi, status)`.
    """
    limb_shift = np.int64(26)
    wlen2 = 2 * wlen
    wlen3 = 3 * wlen

    if is_branch:
        if n_prev == 0:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros((0, arr_size), dtype=np.int64),
                False,
                0,
            )
        out_keys = np.empty(n_prev, dtype=np.int64)
        for r in range(n_prev):
            out_keys[r] = (prev_keys[r] >> shift_val) & mask_val

        if not slab_4limb:
            out_vals = np.zeros((n_prev, arr_size), dtype=np.int64)
            for r in range(n_prev):
                tb = prev_bounds[r]
                tf = int((tb >> np.int64(30)) & np.int64(0x3FFFFFFF))
                tl = int(tb & np.int64(0x3FFFFFFF)) - 1
                for c in range(tf, tl + 1):
                    dst_c = c - dp_offset + offset
                    if 0 <= dst_c < arr_size:
                        out_vals[r, dst_c] = prev_vals[r, c]
            return out_keys, out_vals, False, 0

        needs_multi_br = False
        for r in range(n_prev):
            tb = prev_bounds[r]
            if ((tb >> np.int64(61)) & np.int64(1)) != 0:
                tf = int((tb >> np.int64(30)) & np.int64(0x3FFFFFFF))
                tl = int(tb & np.int64(0x3FFFFFFF)) - 1
                for c in range(tf, tl + 1):
                    r2 = prev_vals[r, wlen2 + c]
                    r3 = prev_vals[r, wlen3 + c]
                    if r3 != 0 or r2 >= 1024 or r2 <= -1024:
                        needs_multi_br = True
                        break
            if needs_multi_br:
                break

        if needs_multi_br:
            arr_size2 = 2 * arr_size
            arr_size3 = 3 * arr_size
            out_vals_4 = np.zeros((n_prev, 4 * arr_size), dtype=np.int64)
            for r in range(n_prev):
                tb = prev_bounds[r]
                tf = int((tb >> np.int64(30)) & np.int64(0x3FFFFFFF))
                tl = int(tb & np.int64(0x3FFFFFFF)) - 1
                for c in range(tf, tl + 1):
                    dst_c = c - dp_offset + offset
                    if 0 <= dst_c < arr_size:
                        out_vals_4[r, dst_c] = prev_vals[r, c]
                        out_vals_4[r, arr_size + dst_c] = prev_vals[r, wlen + c]
                        out_vals_4[r, arr_size2 + dst_c] = prev_vals[
                            r, wlen2 + c
                        ]
                        out_vals_4[r, arr_size3 + dst_c] = prev_vals[
                            r, wlen3 + c
                        ]
            return out_keys, out_vals_4, True, 0

        out_vals = np.zeros((n_prev, arr_size), dtype=np.int64)
        for r in range(n_prev):
            tb = prev_bounds[r]
            tf = int((tb >> np.int64(30)) & np.int64(0x3FFFFFFF))
            tl = int(tb & np.int64(0x3FFFFFFF)) - 1
            has_h = ((tb >> np.int64(61)) & np.int64(1)) != 0
            for c in range(tf, tl + 1):
                dst_c = c - dp_offset + offset
                if 0 <= dst_c < arr_size:
                    if not has_h:
                        out_vals[r, dst_c] = prev_vals[r, c]
                    else:
                        r0 = prev_vals[r, c]
                        r1 = prev_vals[r, wlen + c]
                        r2 = prev_vals[r, wlen2 + c]
                        out_vals[r, dst_c] = (
                            r0 + (r1 << limb_shift) + (r2 << np.int64(52))
                        )
        return out_keys, out_vals, False, 0

    out_len = order_2x + 1
    tot_4 = np.zeros((1, 4 * out_len), dtype=np.int64)
    limb_base = np.int64(1) << limb_shift
    lim60 = np.int64(1) << np.int64(60)
    for r in range(n_prev):
        if not slab_4limb:
            for e in range(out_len):
                c = e + dp_offset
                if 0 <= c < wlen:
                    v = prev_vals[r, c]
                    if v >= limb_base or v <= -limb_base:
                        q0 = (
                            -((-v) >> limb_shift)
                            if v < 0
                            else (v >> limb_shift)
                        )
                        r0 = v - (q0 << limb_shift)
                        q1 = (
                            -((-q0) >> limb_shift)
                            if q0 < 0
                            else (q0 >> limb_shift)
                        )
                        r1 = q0 - (q1 << limb_shift)
                        tot_4[0, e] += r0
                        tot_4[0, out_len + e] += r1
                        tot_4[0, 2 * out_len + e] += q1
                    else:
                        tot_4[0, e] += v
                    if (
                        tot_4[0, e] >= lim60
                        or tot_4[0, e] <= -lim60
                        or tot_4[0, out_len + e] >= lim60
                        or tot_4[0, out_len + e] <= -lim60
                        or tot_4[0, 2 * out_len + e] >= lim60
                        or tot_4[0, 2 * out_len + e] <= -lim60
                    ) and _carry_4limb_slot_numba(tot_4[0], e, out_len) < 0:
                        return (
                            np.zeros(1, dtype=np.int64),
                            np.zeros((1, 1), dtype=np.int64),
                            False,
                            3,
                        )
        else:
            for e in range(out_len):
                c = e + dp_offset
                if 0 <= c < wlen:
                    tot_4[0, e] += prev_vals[r, c]
                    tot_4[0, out_len + e] += prev_vals[r, wlen + c]
                    tot_4[0, 2 * out_len + e] += prev_vals[r, wlen2 + c]
                    tot_4[0, 3 * out_len + e] += prev_vals[r, wlen3 + c]
                    if (
                        tot_4[0, e] >= lim60
                        or tot_4[0, e] <= -lim60
                        or tot_4[0, out_len + e] >= lim60
                        or tot_4[0, out_len + e] <= -lim60
                        or tot_4[0, 2 * out_len + e] >= lim60
                        or tot_4[0, 2 * out_len + e] <= -lim60
                        or tot_4[0, 3 * out_len + e] >= lim60
                        or tot_4[0, 3 * out_len + e] <= -lim60
                    ) and _carry_4limb_slot_numba(tot_4[0], e, out_len) < 0:
                        return (
                            np.zeros(1, dtype=np.int64),
                            np.zeros((1, 1), dtype=np.int64),
                            False,
                            3,
                        )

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
        if r3 >= limb_base or r3 <= -limb_base:
            return (
                np.zeros(1, dtype=np.int64),
                np.zeros((1, 1), dtype=np.int64),
                False,
                3,
            )
        tot_4[0, e] = r0
        tot_4[0, out_len + e] = r1
        tot_4[0, 2 * out_len + e] = r2
        tot_4[0, 3 * out_len + e] = r3
        if r3 != 0 or r2 >= 1024 or r2 <= -1024:
            needs_multi_tot = True

    if needs_multi_tot:
        return np.zeros(1, dtype=np.int64), tot_4, True, 0

    total_res = np.zeros((1, out_len), dtype=np.int64)
    for e in range(out_len):
        r0 = tot_4[0, e]
        r1 = tot_4[0, out_len + e]
        r2 = tot_4[0, 2 * out_len + e]
        total_res[0, e] = r0 + (r1 << limb_shift) + (r2 << np.int64(52))
    return np.zeros(1, dtype=np.int64), total_res, False, 0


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
    soft_mem_gb: float,
    bits_arr: np.ndarray,
    keep_node_flux: int,
    is_branch: bool,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    core_order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Single-threaded leaf-peeling and flat-slab dynamic-frontier DP engine.

    Args:
        num_nodes: Number of gauge nodes in the quiver or branch.
        order_2x: Twice the maximum truncation order in `t`.
        ranks: Array of gauge node ranks.
        num_fluxes: Number of dominant Weyl-chamber fluxes per node.
        flux_arr: Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr: Precomputed potential-shifted local monopole dimensions.
        coeff_arr: Precomputed Casimir prefactor Taylor coefficients.
        edge_u: Source gauge node indices for each edge.
        edge_v: Target gauge node indices for each edge.
        edge_w: Edge multiplicities.
        edge_t: Bit-packed edge type and charge flags.
        offset: Index offset accommodating negative conformal dimensions.
        half_integer: Bit-shift flag (`1` for half-integer, `0` for integer).
        max_mem_gb: Hard memory limit in gigabytes (`<= 0` if disabled).
        soft_mem_gb: Soft per-worker memory ceiling in gigabytes.
        bits_arr: Bit widths allocated per node in packed DP keys.
        keep_node_flux: Retained cut-vertex node index in branch mode.
        is_branch: Whether evaluating a cut-vertex branch.
        max_cv_shift: Maximum cut-vertex conformal dimension shift.
        cv_shifts: Per-flux cut-vertex conformal dimension shifts.
        pot_hi: Edge potentials for higher-index endpoints.
        pot_lo: Edge potentials for lower-index endpoints.
        core_order: Optimal Phase-2 core node permutation.

    Returns:
        tuple: `(out_keys, out_vals, is_multi, status)`.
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
            return out_k, out_v, False, 0
        out_k = np.zeros(1, dtype=np.int64)
        out_v = np.zeros((1, order_2x + 1), dtype=np.int64)
        out_v[0, 0] = 1
        return out_k, out_v, False, 0

    (
        _is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        out_min,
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
        half_integer,
        keep_node_flux,
        is_branch,
        max_cv_shift,
        cv_shifts,
        pot_hi,
        pot_lo,
    )

    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int64)
    active_nf_loc = np.zeros(num_nodes, dtype=np.int32)

    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
        act_cnt = np.int32(0)
        for f_idx in range(nf_i):
            d2 = np.int64(dim2_arr[i, f_idx])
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
            if last_c >= 0:
                act_cnt += 1
        node_min_d2[i] = min_d
        active_nf_loc[i] = act_cnt

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int64)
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

    hard_bytes = (
        np.int64(max_mem_gb * 1073741824.0)
        if max_mem_gb > 0.0
        else np.int64(-1)
    )
    soft_bytes = (
        np.int64(soft_mem_gb * 1073741824.0)
        if (max_mem_gb <= 0.0 and soft_mem_gb > 0.0)
        else np.int64(-1)
    )
    p1_bytes = (
        np.int64(flux_arr.size) * np.int64(4)
        + np.int64(dim2_arr.size) * np.int64(8)
        + np.int64(coeff_arr.size) * np.int64(8)
    )
    for i in range(num_nodes):
        if needs_s[i] == 1:
            p1_bytes += np.int64(num_fluxes[i]) * np.int64(arr_size4 * 8 + 9)
    if num_peeled > 0:
        p1_bytes += np.int64(4 * (arr_size + offset) + arr_size4) * np.int64(8)
    if hard_bytes > 0 and p1_bytes > hard_bytes:
        return (
            np.zeros(1, dtype=np.int64),
            np.zeros((1, 1), dtype=np.int64),
            False,
            2,
        )
    if soft_bytes > 0 and p1_bytes > soft_bytes:
        return (
            np.zeros(1, dtype=np.int64),
            np.zeros((1, 1), dtype=np.int64),
            False,
            1,
        )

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
        lim60 = np.int64(1) << np.int64(60)
        rem_sub = sub_min.copy()
        m_buf_size = arr_size + offset
        m_buf_size2 = 2 * m_buf_size
        m_buf_size3 = 3 * m_buf_size
        m_buf = np.zeros(4 * m_buf_size, dtype=np.int64)
        new_su_row = np.zeros(arr_size4, dtype=np.int64)
        vu_edge_idx = np.empty(max(1, num_edges), dtype=np.int32)
        vu_edge_w = np.empty(max(1, num_edges), dtype=np.int32)
        vu_edge_t = np.empty(max(1, num_edges), dtype=np.int64)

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
                    vu_edge_idx[n_vu_edges] = e_idx
                    vu_edge_w[n_vu_edges] = edge_w[e_idx]
                    vu_edge_t[n_vu_edges] = np.int64(edge_t[e_idx])
                    n_vu_edges += 1

            s_u = s_list[u]
            sf_u = s_first_list[u]
            sl_u = s_last_list[u]
            sh_u = s_has_hi_list[u]

            valid_fv = np.empty(max(1, nf_v), dtype=np.int32)
            n_valid_fv = 0
            if needs_s[v] == 1:
                sf_v = s_first_list[v]
                sl_v = s_last_list[v]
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
                    int(offset + order_2x - out_min[u, f_u] - rem_sub[u, f_u]),
                )
                max_m_shift = max_u_idx - u_first
                m_first = m_buf_size
                m_last = -1
                any_v_hi = np.int8(0)

                if needs_s[v] == 0:
                    for idx_fv in range(n_valid_fv):
                        f_v = valid_fv[idx_fv]
                        mix_dim = np.int64(0)
                        for k_e in range(n_vu_edges):
                            e_id = vu_edge_idx[k_e]
                            mix_dim += (
                                (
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
                                - pot_hi[e_id, f_u]
                                - pot_lo[e_id, f_v]
                            )
                        tot_shift = np.int64(dim2_arr[v, f_v]) + mix_dim
                        if tot_shift > max_m_shift:
                            continue
                        last_c = coeff_last_nz[v, f_v]
                        lim_e2 = min(last_c, int(max_m_shift - tot_shift))
                        base_m = int(offset + tot_shift)
                        for e2 in range(lim_e2 + 1):
                            c2 = coeff_arr[v, f_v, e2]
                            if c2 != 0:
                                m_idx = base_m + e2
                                if 0 <= m_idx < m_buf_size:
                                    if (
                                        c2 >= lim60
                                        or c2 <= -lim60
                                        or m_buf[m_idx]
                                        >= lim60 - (-c2 if c2 < 0 else c2)
                                        or m_buf[m_idx]
                                        <= -lim60 + (-c2 if c2 < 0 else c2)
                                    ):
                                        any_v_hi = np.int8(1)
                                        if (
                                            _carry_4limb_slot_numba(
                                                m_buf, m_idx, m_buf_size
                                            )
                                            < 0
                                        ):
                                            return (
                                                np.zeros(1, dtype=np.int64),
                                                np.zeros(
                                                    (1, 1), dtype=np.int64
                                                ),
                                                False,
                                                3,
                                            )
                                        q_c = (
                                            -((-c2) >> limb_shift)
                                            if c2 < 0
                                            else (c2 >> limb_shift)
                                        )
                                        r_c0 = c2 - (q_c << limb_shift)
                                        q_c1 = (
                                            -((-q_c) >> limb_shift)
                                            if q_c < 0
                                            else (q_c >> limb_shift)
                                        )
                                        r_c1 = q_c - (q_c1 << limb_shift)
                                        m_buf[m_idx] += r_c0
                                        m_buf[m_buf_size + m_idx] += r_c1
                                        m_buf[m_buf_size2 + m_idx] += q_c1
                                        if (
                                            _carry_4limb_slot_numba(
                                                m_buf, m_idx, m_buf_size
                                            )
                                            < 0
                                        ):
                                            return (
                                                np.zeros(1, dtype=np.int64),
                                                np.zeros(
                                                    (1, 1), dtype=np.int64
                                                ),
                                                False,
                                                3,
                                            )
                                    else:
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
                        mix_dim = np.int64(0)
                        for k_e in range(n_vu_edges):
                            e_id = vu_edge_idx[k_e]
                            mix_dim += (
                                (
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
                                - pot_hi[e_id, f_u]
                                - pot_lo[e_id, f_v]
                            )
                        if (vf - offset) + mix_dim > max_m_shift:
                            continue
                        lim_e1 = min(vl, int(offset + max_m_shift - mix_dim))
                        if sh_v[f_v] == 0:
                            for e1 in range(vf, lim_e1 + 1):
                                c1 = s_v[f_v, e1]
                                if c1 != 0:
                                    m_idx = int(e1 + mix_dim)
                                    if 0 <= m_idx < m_buf_size:
                                        m_buf[m_idx] += c1
                                        if (
                                            m_buf[m_idx] >= lim60
                                            or m_buf[m_idx] <= -lim60
                                        ):
                                            any_v_hi = np.int8(1)
                                            if (
                                                _carry_4limb_slot_numba(
                                                    m_buf, m_idx, m_buf_size
                                                )
                                                < 0
                                            ):
                                                return (
                                                    np.zeros(1, dtype=np.int64),
                                                    np.zeros(
                                                        (1, 1), dtype=np.int64
                                                    ),
                                                    False,
                                                    3,
                                                )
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
                                    m_idx = int(e1 + mix_dim)
                                    if 0 <= m_idx < m_buf_size:
                                        m_buf[m_idx] += c0
                                        m_buf[m_buf_size + m_idx] += c1
                                        m_buf[m_buf_size2 + m_idx] += c2
                                        m_buf[m_buf_size3 + m_idx] += c3
                                        if (
                                            m_buf[m_idx] >= lim60
                                            or m_buf[m_idx] <= -lim60
                                            or m_buf[m_buf_size + m_idx]
                                            >= lim60
                                            or m_buf[m_buf_size + m_idx]
                                            <= -lim60
                                            or m_buf[m_buf_size2 + m_idx]
                                            >= lim60
                                            or m_buf[m_buf_size2 + m_idx]
                                            <= -lim60
                                            or m_buf[m_buf_size3 + m_idx]
                                            >= lim60
                                            or m_buf[m_buf_size3 + m_idx]
                                            <= -lim60
                                        ) and _carry_4limb_slot_numba(
                                            m_buf, m_idx, m_buf_size
                                        ) < 0:
                                            return (
                                                np.zeros(1, dtype=np.int64),
                                                np.zeros(
                                                    (1, 1), dtype=np.int64
                                                ),
                                                False,
                                                3,
                                            )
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
                        if r3 >= limb_base or r3 <= -limb_base:
                            return (
                                np.zeros(1, dtype=np.int64),
                                np.zeros((1, 1), dtype=np.int64),
                                False,
                                3,
                            )
                        m_buf[m_idx] = r0
                        m_buf[m_buf_size + m_idx] = r1
                        m_buf[m_buf_size2 + m_idx] = r2
                        m_buf[m_buf_size3 + m_idx] = r3
                        if r1 != 0 or r2 != 0 or r3 != 0:
                            m_has_hi = np.int8(1)

                new_first = arr_size
                new_last = -1
                conv_extra_hi = False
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
                                    if (
                                        new_su_row[dst] >= lim60
                                        or new_su_row[dst] <= -lim60
                                    ):
                                        conv_extra_hi = True
                                        if (
                                            _carry_4limb_slot_numba(
                                                new_su_row, dst, arr_size
                                            )
                                            < 0
                                        ):
                                            return (
                                                np.zeros(1, dtype=np.int64),
                                                np.zeros(
                                                    (1, 1), dtype=np.int64
                                                ),
                                                False,
                                                3,
                                            )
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
                                if (
                                    (u1 != 0 and m3 != 0)
                                    or (u2 != 0 and (m2 != 0 or m3 != 0))
                                    or (
                                        u3 != 0
                                        and (m1 != 0 or m2 != 0 or m3 != 0)
                                    )
                                ):
                                    return (
                                        np.zeros(1, dtype=np.int64),
                                        np.zeros((1, 1), dtype=np.int64),
                                        False,
                                        3,
                                    )
                                new_su_row[dst] += u0 * m0
                                new_su_row[arr_size + dst] += u0 * m1 + u1 * m0
                                new_su_row[arr_size2 + dst] += (
                                    u0 * m2 + u1 * m1 + u2 * m0
                                )
                                new_su_row[arr_size3 + dst] += (
                                    u0 * m3 + u1 * m2 + u2 * m1 + u3 * m0
                                )
                                if (
                                    new_su_row[dst] >= lim60
                                    or new_su_row[dst] <= -lim60
                                    or new_su_row[arr_size + dst] >= lim60
                                    or new_su_row[arr_size + dst] <= -lim60
                                    or new_su_row[arr_size2 + dst] >= lim60
                                    or new_su_row[arr_size2 + dst] <= -lim60
                                    or new_su_row[arr_size3 + dst] >= lim60
                                    or new_su_row[arr_size3 + dst] <= -lim60
                                ) and (
                                    _carry_4limb_slot_numba(
                                        new_su_row, dst, arr_size
                                    )
                                    < 0
                                ):
                                    return (
                                        np.zeros(1, dtype=np.int64),
                                        np.zeros((1, 1), dtype=np.int64),
                                        False,
                                        3,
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

                conv_had_hi = sh_u[f_u] != 0 or m_has_hi != 0 or conv_extra_hi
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
                            if r3 >= limb_base or r3 <= -limb_base:
                                return (
                                    np.zeros(1, dtype=np.int64),
                                    np.zeros((1, 1), dtype=np.int64),
                                    False,
                                    3,
                                )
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
                return out_keys, s_root, True, 0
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
            return out_keys, out_1limb, False, 0

        out_len = order_2x + 1
        lim60_r = np.int64(1) << np.int64(60)
        tot_4 = np.zeros((1, 4 * out_len), dtype=np.int64)
        for f_r in range(nf_root):
            if sh_root[f_r] == 0:
                for e in range(out_len):
                    if e + offset < arr_size:
                        tot_4[0, e] += s_root[f_r, e + offset]
                        if (
                            tot_4[0, e] >= lim60_r or tot_4[0, e] <= -lim60_r
                        ) and (
                            _carry_4limb_slot_numba(tot_4[0], e, out_len) < 0
                        ):
                            return (
                                np.zeros(1, dtype=np.int64),
                                np.zeros((1, 1), dtype=np.int64),
                                False,
                                3,
                            )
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
                        if (
                            tot_4[0, e] >= lim60_r
                            or tot_4[0, e] <= -lim60_r
                            or tot_4[0, out_len + e] >= lim60_r
                            or tot_4[0, out_len + e] <= -lim60_r
                            or tot_4[0, 2 * out_len + e] >= lim60_r
                            or tot_4[0, 2 * out_len + e] <= -lim60_r
                            or tot_4[0, 3 * out_len + e] >= lim60_r
                            or tot_4[0, 3 * out_len + e] <= -lim60_r
                        ) and (
                            _carry_4limb_slot_numba(tot_4[0], e, out_len) < 0
                        ):
                            return (
                                np.zeros(1, dtype=np.int64),
                                np.zeros((1, 1), dtype=np.int64),
                                False,
                                3,
                            )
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
            if r3 >= limb_base or r3 <= -limb_base:
                return (
                    np.zeros(1, dtype=np.int64),
                    np.zeros((1, 1), dtype=np.int64),
                    False,
                    3,
                )
            tot_4[0, e] = r0
            tot_4[0, out_len + e] = r1
            tot_4[0, 2 * out_len + e] = r2
            tot_4[0, 3 * out_len + e] = r3
            if r3 != 0 or r2 >= 1024 or r2 <= -1024:
                needs_multi_tot = True
        if needs_multi_tot:
            return np.zeros(1, dtype=np.int64), tot_4, True, 0
        total_res = np.zeros((1, out_len), dtype=np.int64)
        for e in range(out_len):
            r0 = tot_4[0, e]
            r1 = tot_4[0, out_len + e]
            r2 = tot_4[0, 2 * out_len + e]
            total_res[0, e] = r0 + (r1 << limb_shift) + (r2 << np.int64(52))
        return np.zeros(1, dtype=np.int64), total_res, False, 0

    # Phase 2: Flat-slab dynamic-frontier DP over eff_core_order
    n_core = num_nodes - num_peeled
    if len(core_order) == n_core:
        eff_core_order = core_order
    else:
        eff_core_order = np.arange(num_peeled, num_nodes, dtype=np.int32)

    step_of_node = np.full(num_nodes, -1, dtype=np.int32)
    for s_idx in range(n_core):
        step_of_node[eff_core_order[s_idx]] = s_idx

    core_step_min = np.zeros(n_core, dtype=np.int64)
    neg_sum = np.int64(0)
    for s_idx in range(n_core):
        nd_i = int(eff_core_order[s_idx])
        nf_i = int(num_fluxes[nd_i])
        found_act = False
        min_si = np.int64(0)
        if needs_s[nd_i] == 1:
            sf_arr = s_first_list[nd_i]
            sl_arr = s_last_list[nd_i]
            for f_i in range(nf_i):
                if sf_arr[f_i] <= sl_arr[f_i]:
                    deg_i = np.int64(sf_arr[f_i] - offset)
                    if not found_act or deg_i < min_si:
                        min_si = deg_i
                        found_act = True
        else:
            for f_i in range(nf_i):
                if coeff_last_nz[nd_i, f_i] >= 0:
                    deg_i = np.int64(dim2_arr[nd_i, f_i])
                    if not found_act or deg_i < min_si:
                        min_si = deg_i
                        found_act = True
        if not found_act:
            if is_branch:
                return (
                    np.zeros(0, dtype=np.int64),
                    np.zeros((0, arr_size), dtype=np.int64),
                    False,
                    0,
                )
            return (
                np.zeros(1, dtype=np.int64),
                np.zeros((1, order_2x + 1), dtype=np.int64),
                False,
                0,
            )
        core_step_min[s_idx] = min_si
        if min_si < 0:
            neg_sum += min_si

    core_rem_min = np.zeros(n_core + 1, dtype=np.int64)
    for s_idx in range(n_core - 1, -1, -1):
        core_rem_min[s_idx] = core_rem_min[s_idx + 1] + core_step_min[s_idx]

    dp_offset = max(8, -int(neg_sum) + 4)
    wlen = int(eff_order_2x) + dp_offset - int(neg_sum) + 2

    flux_sum = np.zeros((num_nodes, max_nf), dtype=np.int64)
    for s_idx in range(n_core):
        nd_i = int(eff_core_order[s_idx])
        r_nd = int(ranks[nd_i])
        nf_nd = int(num_fluxes[nd_i])
        for f_i in range(nf_nd):
            acc_s = np.int64(0)
            for a_i in range(r_nd):
                acc_s += np.int64(flux_arr[nd_i, f_i, a_i])
            flux_sum[nd_i, f_i] = acc_s

    frontier_nodes = np.full((n_core, n_core), -1, dtype=np.int32)
    frontier_len = np.zeros(n_core, dtype=np.int32)
    step_shifts = np.zeros((n_core, n_core), dtype=np.int64)
    step_masks = np.zeros((n_core, n_core), dtype=np.int64)
    node_pos_in_step = np.full((n_core, num_nodes), -1, dtype=np.int32)

    for s_idx in range(n_core):
        cnt = np.int32(0)
        curr_shift = np.int64(0)
        for prev_s in range(s_idx + 1):
            j = int(eff_core_order[prev_s])
            keep_j = False
            if is_branch and j == keep_node_flux:
                keep_j = True
            else:
                for e_idx in range(num_edges):
                    u_e = int(edge_u[e_idx])
                    v_e = int(edge_v[e_idx])
                    if u_e == j and step_of_node[v_e] > s_idx:
                        keep_j = True
                        break
                    if v_e == j and step_of_node[u_e] > s_idx:
                        keep_j = True
                        break
            if keep_j:
                frontier_nodes[s_idx, cnt] = j
                step_shifts[s_idx, cnt] = curr_shift
                b_j = np.int64(bits_arr[j])
                step_masks[s_idx, cnt] = (np.int64(1) << b_j) - 1
                node_pos_in_step[s_idx, j] = cnt
                curr_shift += b_j
                cnt += 1
        frontier_len[s_idx] = cnt

    prev_keys = np.zeros(1, dtype=np.int64)
    prev_bounds = np.empty(1, dtype=np.int64)
    prev_bounds[0] = _pack_slab_bound(0, dp_offset, dp_offset)
    prev_vals = np.zeros((1, wlen), dtype=np.int64)
    prev_vals[0, dp_offset] = 1
    n_prev = 1
    slab_4limb = False
    max_prev_abs = np.int64(1)

    inc_e_idx = np.empty(max(1, num_edges), dtype=np.int32)
    inc_other = np.empty(max(1, num_edges), dtype=np.int32)
    inc_w = np.empty(max(1, num_edges), dtype=np.int32)
    inc_t = np.empty(max(1, num_edges), dtype=np.int64)
    inc_i_is_hi = np.empty(max(1, num_edges), dtype=np.int32)
    inc_fpos = np.empty(max(1, num_edges), dtype=np.int32)

    dummy_fn = np.empty(1, dtype=np.int32)
    dummy_sh = np.zeros(1, dtype=np.int64)
    dummy_mk = np.zeros(1, dtype=np.int64)

    for s_idx in range(n_core):
        if n_prev == 0:
            break
        node_i = int(eff_core_order[s_idx])
        nf_i = int(num_fluxes[node_i])
        rank_i = int(ranks[node_i])
        has_peeled_i = needs_s[node_i] == 1

        (
            valid_fi,
            fi_bdeg,
            fi_span,
            fi_1limb,
            fi_4limb,
            max_c2_abs,
            fi_has_hi,
        ) = _extract_step_fi_table_numba(
            node_i,
            nf_i,
            has_peeled_i,
            dim2_arr,
            coeff_arr,
            coeff_last_nz,
            s_list[node_i],
            s_first_list[node_i],
            s_last_list[node_i],
            s_has_hi_list[node_i],
            arr_size,
            offset,
            wlen,
            slab_4limb,
        )
        n_valid = len(valid_fi)
        if n_valid == 0:
            n_prev = 0
            break

        prev_flen = int(frontier_len[s_idx - 1]) if s_idx > 0 else 0
        prev_fnodes = frontier_nodes[s_idx - 1] if s_idx > 0 else dummy_fn
        prev_sh = step_shifts[s_idx - 1] if s_idx > 0 else dummy_sh
        prev_mk = step_masks[s_idx - 1] if s_idx > 0 else dummy_mk
        pos_in_cur = node_pos_in_step[s_idx]
        cur_sh = step_shifts[s_idx]
        i_pos = int(pos_in_cur[node_i])
        i_shift = cur_sh[i_pos] if i_pos != -1 else np.int64(0)

        n_inc = 0
        for e_idx in range(num_edges):
            u_e = int(edge_u[e_idx])
            v_e = int(edge_v[e_idx])
            other = -1
            if v_e == node_i and 0 <= step_of_node[u_e] < s_idx:
                other = u_e
            elif u_e == node_i and 0 <= step_of_node[v_e] < s_idx:
                other = v_e
            if other != -1:
                inc_e_idx[n_inc] = e_idx
                inc_other[n_inc] = other
                inc_w[n_inc] = edge_w[e_idx]
                inc_t[n_inc] = np.int64(edge_t[e_idx])
                inc_i_is_hi[n_inc] = 1 if node_i > other else 0
                inc_fpos[n_inc] = (
                    node_pos_in_step[s_idx - 1, other] if s_idx > 0 else -1
                )
                n_inc += 1

        rem_after = int(core_rem_min[s_idx + 1])
        max_step_idx_glob = min(wlen - 1, dp_offset + eff_order_2x - rem_after)
        cv_in_prev = (
            is_branch
            and keep_node_flux >= 0
            and 0 <= step_of_node[keep_node_flux] < s_idx
        )
        cv_is_cur = is_branch and node_i == keep_node_flux

        if not slab_4limb:
            elim_prod = 1.0
            for k_f in range(prev_flen):
                u_f = int(prev_fnodes[k_f])
                if pos_in_cur[u_f] == -1:
                    elim_prod *= float(max(1, int(active_nf_loc[u_f])))
            max_merges = elim_prod * (
                1.0 if i_pos != -1 else float(max(1, n_valid))
            )
            bound_f = (
                max_merges
                * float(wlen)
                * float(max_prev_abs)
                * float(max_c2_abs)
            )
            if fi_has_hi or bound_f >= 2.0e18:
                prev_vals = _promote_1limb_slab_numba(
                    prev_vals, prev_bounds, n_prev, wlen
                )
                if not fi_has_hi:
                    fi_4limb = _convert_fi_1limb_to_4limb_numba(
                        fi_1limb, fi_span
                    )
                slab_4limb = True

        use_csr, csr_start, csr_end, csr_iv, csr_de = _build_step_csr_numba(
            node_i,
            rank_i,
            n_inc,
            inc_e_idx,
            inc_other,
            inc_w,
            inc_t,
            inc_i_is_hi,
            inc_fpos,
            prev_keys,
            prev_bounds,
            n_prev,
            prev_sh,
            prev_mk,
            valid_fi,
            fi_bdeg,
            ranks,
            num_fluxes,
            flux_arr,
            flux_sum,
            pot_hi,
            pot_lo,
            half_integer,
            wlen,
            max_step_idx_glob,
        )

        prev_bytes = np.int64(prev_vals.shape[0] * prev_vals.shape[1] * 8)
        if not slab_4limb:
            (
                prev_keys,
                prev_bounds,
                prev_vals,
                n_prev,
                max_prev_abs,
                status,
            ) = _dp_phase2_chunk_1limb_numba(
                0,
                n_prev,
                node_i,
                rank_i,
                s_idx,
                num_nodes,
                order_2x,
                eff_order_2x,
                dp_offset,
                wlen,
                rem_after,
                is_branch,
                keep_node_flux,
                cv_in_prev,
                cv_is_cur,
                max_cv_shift,
                cv_shifts,
                prev_flen,
                prev_fnodes,
                prev_sh,
                prev_mk,
                pos_in_cur,
                cur_sh,
                i_pos,
                i_shift,
                prev_keys,
                prev_bounds,
                prev_vals,
                valid_fi,
                fi_bdeg,
                fi_span,
                fi_1limb,
                n_inc,
                inc_e_idx,
                inc_other,
                inc_w,
                inc_t,
                inc_i_is_hi,
                use_csr,
                csr_start,
                csr_end,
                csr_iv,
                csr_de,
                ranks,
                flux_arr,
                flux_sum,
                pot_hi,
                pot_lo,
                half_integer,
                hard_bytes,
                soft_bytes,
                prev_bytes,
            )
        else:
            prev_keys, prev_bounds, prev_vals, n_prev, status = (
                _dp_phase2_chunk_4limb_numba(
                    0,
                    n_prev,
                    node_i,
                    rank_i,
                    s_idx,
                    num_nodes,
                    order_2x,
                    eff_order_2x,
                    dp_offset,
                    wlen,
                    rem_after,
                    is_branch,
                    keep_node_flux,
                    cv_in_prev,
                    cv_is_cur,
                    max_cv_shift,
                    cv_shifts,
                    prev_flen,
                    prev_fnodes,
                    prev_sh,
                    prev_mk,
                    pos_in_cur,
                    cur_sh,
                    i_pos,
                    i_shift,
                    prev_keys,
                    prev_bounds,
                    prev_vals,
                    valid_fi,
                    fi_bdeg,
                    fi_span,
                    fi_4limb,
                    n_inc,
                    inc_e_idx,
                    inc_other,
                    inc_w,
                    inc_t,
                    inc_i_is_hi,
                    use_csr,
                    csr_start,
                    csr_end,
                    csr_iv,
                    csr_de,
                    ranks,
                    flux_arr,
                    flux_sum,
                    pot_hi,
                    pot_lo,
                    half_integer,
                    hard_bytes,
                    soft_bytes,
                    prev_bytes,
                )
            )
        if status != 0:
            return (
                np.zeros(1, dtype=np.int64),
                np.zeros((1, 1), dtype=np.int64),
                False,
                status,
            )
        if has_peeled_i:
            s_list[node_i] = np.zeros((1, 1), dtype=np.int64)

    last_s = n_core - 1
    k_pos = node_pos_in_step[last_s, keep_node_flux] if is_branch else -1
    shift_val = step_shifts[last_s, k_pos] if k_pos != -1 else np.int64(0)
    mask_val = (
        step_masks[last_s, k_pos]
        if k_pos != -1
        else (
            (np.int64(1) << np.int64(bits_arr[keep_node_flux])) - 1
            if (is_branch and keep_node_flux >= 0)
            else np.int64(0)
        )
    )
    return _unpack_final_slab_numba(
        prev_keys,
        prev_bounds,
        prev_vals,
        n_prev,
        slab_4limb,
        is_branch,
        shift_val,
        mask_val,
        order_2x,
        offset,
        dp_offset,
        wlen,
        arr_size,
    )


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
    soft_mem_gb: float,
    bits_arr: np.ndarray,
    keep_node_flux: int,
    is_branch: bool,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
    num_cpus: int,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    core_order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Parallel leaf-peeling and flat-slab dynamic-frontier DP engine.

    Args:
        num_nodes: Number of gauge nodes in the quiver or branch.
        order_2x: Twice the maximum truncation order in `t`.
        ranks: Array of gauge node ranks.
        num_fluxes: Number of dominant Weyl-chamber fluxes per node.
        flux_arr: Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr: Precomputed potential-shifted local monopole dimensions.
        coeff_arr: Precomputed Casimir prefactor Taylor coefficients.
        edge_u: Source gauge node indices for each edge.
        edge_v: Target gauge node indices for each edge.
        edge_w: Edge multiplicities.
        edge_t: Bit-packed edge type and charge flags.
        offset: Index offset accommodating negative conformal dimensions.
        half_integer: Bit-shift flag (`1` for half-integer, `0` for integer).
        max_mem_gb: Hard memory limit in gigabytes (`<= 0` if disabled).
        soft_mem_gb: Soft per-worker memory ceiling in gigabytes.
        bits_arr: Bit widths allocated per node in packed DP keys.
        keep_node_flux: Retained cut-vertex node index in branch mode.
        is_branch: Whether evaluating a cut-vertex branch.
        max_cv_shift: Maximum cut-vertex conformal dimension shift.
        cv_shifts: Per-flux cut-vertex conformal dimension shifts.
        num_cpus: Number of parallel CPU worker threads.
        pot_hi: Edge potentials for higher-index endpoints.
        pot_lo: Edge potentials for lower-index endpoints.
        core_order: Optimal Phase-2 core node permutation.

    Returns:
        tuple: `(out_keys, out_vals, is_multi, status)`.
    """
    limb_shift = np.int64(26)
    limb_base = np.int64(1) << limb_shift
    max_workers_p1 = max(1, min(int(num_cpus), 16))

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
            return out_k, out_v, False, 0
        out_k = np.zeros(1, dtype=np.int64)
        out_v = np.zeros((1, order_2x + 1), dtype=np.int64)
        out_v[0, 0] = 1
        return out_k, out_v, False, 0

    (
        _is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        out_min,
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
        half_integer,
        keep_node_flux,
        is_branch,
        max_cv_shift,
        cv_shifts,
        pot_hi,
        pot_lo,
    )

    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int64)
    active_nf_loc = np.zeros(num_nodes, dtype=np.int32)

    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
        act_cnt = np.int32(0)
        for f_idx in range(nf_i):
            d2 = np.int64(dim2_arr[i, f_idx])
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
            if last_c >= 0:
                act_cnt += 1
        node_min_d2[i] = min_d
        active_nf_loc[i] = act_cnt

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int64)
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

    hard_bytes = (
        np.int64(max_mem_gb * 1073741824.0)
        if max_mem_gb > 0.0
        else np.int64(-1)
    )
    soft_bytes = (
        np.int64(soft_mem_gb * 1073741824.0)
        if (max_mem_gb <= 0.0 and soft_mem_gb > 0.0)
        else np.int64(-1)
    )
    p1_bytes = (
        np.int64(flux_arr.size) * np.int64(4)
        + np.int64(dim2_arr.size) * np.int64(8)
        + np.int64(coeff_arr.size) * np.int64(8)
    )
    for i in range(num_nodes):
        if needs_s[i] == 1:
            p1_bytes += np.int64(num_fluxes[i]) * np.int64(arr_size4 * 8 + 9)
    if num_peeled > 0:
        p1_bytes += (
            np.int64(max_workers_p1)
            * np.int64(4 * (arr_size + offset) + arr_size4)
            * np.int64(8)
        )
    if hard_bytes > 0 and p1_bytes > hard_bytes:
        return (
            np.zeros(1, dtype=np.int64),
            np.zeros((1, 1), dtype=np.int64),
            False,
            2,
        )
    if soft_bytes > 0 and p1_bytes > soft_bytes * np.int64(max_workers_p1):
        return (
            np.zeros(1, dtype=np.int64),
            np.zeros((1, 1), dtype=np.int64),
            False,
            1,
        )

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
        lim60 = np.int64(1) << np.int64(60)
        rem_sub = sub_min.copy()
        m_buf_size = arr_size + offset
        m_buf_size2 = 2 * m_buf_size
        m_buf_size3 = 3 * m_buf_size
        m_buf_2d = np.zeros((max_workers_p1, 4 * m_buf_size), dtype=np.int64)
        new_su_2d = np.zeros((max_workers_p1, arr_size4), dtype=np.int64)
        p1_ov = np.zeros(max_workers_p1, dtype=np.int8)
        vu_edge_idx = np.empty(max(1, num_edges), dtype=np.int32)
        vu_edge_w = np.empty(max(1, num_edges), dtype=np.int32)
        vu_edge_t = np.empty(max(1, num_edges), dtype=np.int64)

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
                    vu_edge_idx[n_vu_edges] = e_idx
                    vu_edge_w[n_vu_edges] = edge_w[e_idx]
                    vu_edge_t[n_vu_edges] = np.int64(edge_t[e_idx])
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

            valid_fv = np.empty(max(1, nf_v), dtype=np.int32)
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

            n_u_workers = (
                min(int(nf_u), max_workers_p1)
                if np.int64(active_nf_loc[u]) * np.int64(n_valid_fv) >= 1024
                else 1
            )
            if n_u_workers < 1:
                n_u_workers = 1

            for w_id in prange(n_u_workers):
                m_buf = m_buf_2d[w_id]
                new_su_row = new_su_2d[w_id]
                for f_u in range(w_id, nf_u, n_u_workers):
                    if p1_ov[w_id] != 0:
                        break
                    rem_sub[u, f_u] -= edge_sub_min[v, f_u]
                    u_first = sf_u[f_u]
                    u_last = sl_u[f_u]
                    if u_first > u_last or min_tot[u, f_u] > order_2x:
                        continue

                    max_u_idx = min(
                        arr_size - 1,
                        int(
                            offset
                            + order_2x
                            - out_min[u, f_u]
                            - rem_sub[u, f_u]
                        ),
                    )
                    max_m_shift = max_u_idx - u_first
                    m_first = m_buf_size
                    m_last = -1
                    any_v_hi = np.int8(0)

                    if not v_needs_s:
                        for idx_fv in range(n_valid_fv):
                            f_v = valid_fv[idx_fv]
                            mix_dim = np.int64(0)
                            for k_e in range(n_vu_edges):
                                e_id = vu_edge_idx[k_e]
                                mix_dim += (
                                    (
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
                                    - pot_hi[e_id, f_u]
                                    - pot_lo[e_id, f_v]
                                )
                            tot_shift = np.int64(dim2_arr[v, f_v]) + mix_dim
                            if tot_shift > max_m_shift:
                                continue
                            last_c = coeff_last_nz[v, f_v]
                            lim_e2 = min(last_c, int(max_m_shift - tot_shift))
                            base_m = int(offset + tot_shift)
                            for e2 in range(lim_e2 + 1):
                                c2 = coeff_arr[v, f_v, e2]
                                if c2 != 0:
                                    m_idx = base_m + e2
                                    if 0 <= m_idx < m_buf_size:
                                        if (
                                            c2 >= lim60
                                            or c2 <= -lim60
                                            or m_buf[m_idx]
                                            >= lim60 - (-c2 if c2 < 0 else c2)
                                            or m_buf[m_idx]
                                            <= -lim60 + (-c2 if c2 < 0 else c2)
                                        ):
                                            any_v_hi = np.int8(1)
                                            if (
                                                _carry_4limb_slot_numba(
                                                    m_buf, m_idx, m_buf_size
                                                )
                                                < 0
                                            ):
                                                p1_ov[w_id] = 1
                                                break
                                            q_c = (
                                                -((-c2) >> limb_shift)
                                                if c2 < 0
                                                else (c2 >> limb_shift)
                                            )
                                            r_c0 = c2 - (q_c << limb_shift)
                                            q_c1 = (
                                                -((-q_c) >> limb_shift)
                                                if q_c < 0
                                                else (q_c >> limb_shift)
                                            )
                                            r_c1 = q_c - (q_c1 << limb_shift)
                                            m_buf[m_idx] += r_c0
                                            m_buf[m_buf_size + m_idx] += r_c1
                                            m_buf[m_buf_size2 + m_idx] += q_c1
                                            if (
                                                _carry_4limb_slot_numba(
                                                    m_buf, m_idx, m_buf_size
                                                )
                                                < 0
                                            ):
                                                p1_ov[w_id] = 1
                                                break
                                        else:
                                            m_buf[m_idx] += c2
                                        if m_idx < m_first:
                                            m_first = m_idx
                                        if m_idx > m_last:
                                            m_last = m_idx
                            if p1_ov[w_id] != 0:
                                break
                    else:
                        for idx_fv in range(n_valid_fv):
                            f_v = valid_fv[idx_fv]
                            vf = sf_v_arr[f_v]
                            vl = sl_v_arr[f_v]
                            mix_dim = np.int64(0)
                            for k_e in range(n_vu_edges):
                                e_id = vu_edge_idx[k_e]
                                mix_dim += (
                                    (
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
                                    - pot_hi[e_id, f_u]
                                    - pot_lo[e_id, f_v]
                                )
                            if (vf - offset) + mix_dim > max_m_shift:
                                continue
                            lim_e1 = min(
                                vl, int(offset + max_m_shift - mix_dim)
                            )
                            if sh_v_arr[f_v] == 0:
                                for e1 in range(vf, lim_e1 + 1):
                                    c1 = s_v_mat[f_v, e1]
                                    if c1 != 0:
                                        m_idx = int(e1 + mix_dim)
                                        if 0 <= m_idx < m_buf_size:
                                            m_buf[m_idx] += c1
                                            if (
                                                m_buf[m_idx] >= lim60
                                                or m_buf[m_idx] <= -lim60
                                            ):
                                                any_v_hi = np.int8(1)
                                                if (
                                                    _carry_4limb_slot_numba(
                                                        m_buf,
                                                        m_idx,
                                                        m_buf_size,
                                                    )
                                                    < 0
                                                ):
                                                    p1_ov[w_id] = 1
                                                    break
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
                                        m_idx = int(e1 + mix_dim)
                                        if 0 <= m_idx < m_buf_size:
                                            m_buf[m_idx] += c0
                                            m_buf[m_buf_size + m_idx] += c1
                                            m_buf[m_buf_size2 + m_idx] += c2
                                            m_buf[m_buf_size3 + m_idx] += c3
                                            if (
                                                m_buf[m_idx] >= lim60
                                                or m_buf[m_idx] <= -lim60
                                                or m_buf[m_buf_size + m_idx]
                                                >= lim60
                                                or m_buf[m_buf_size + m_idx]
                                                <= -lim60
                                                or m_buf[m_buf_size2 + m_idx]
                                                >= lim60
                                                or m_buf[m_buf_size2 + m_idx]
                                                <= -lim60
                                                or m_buf[m_buf_size3 + m_idx]
                                                >= lim60
                                                or m_buf[m_buf_size3 + m_idx]
                                                <= -lim60
                                            ) and _carry_4limb_slot_numba(
                                                m_buf, m_idx, m_buf_size
                                            ) < 0:
                                                p1_ov[w_id] = 1
                                                break
                                            if m_idx < m_first:
                                                m_first = m_idx
                                            if m_idx > m_last:
                                                m_last = m_idx
                            if p1_ov[w_id] != 0:
                                break

                    if p1_ov[w_id] != 0:
                        break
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
                            if r3 >= limb_base or r3 <= -limb_base:
                                p1_ov[w_id] = 1
                                break
                            m_buf[m_idx] = r0
                            m_buf[m_buf_size + m_idx] = r1
                            m_buf[m_buf_size2 + m_idx] = r2
                            m_buf[m_buf_size3 + m_idx] = r3
                            if r1 != 0 or r2 != 0 or r3 != 0:
                                m_has_hi = np.int8(1)
                    if p1_ov[w_id] != 0:
                        break

                    new_first = arr_size
                    new_last = -1
                    conv_extra_hi = False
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
                                        if (
                                            new_su_row[dst] >= lim60
                                            or new_su_row[dst] <= -lim60
                                        ):
                                            conv_extra_hi = True
                                            if (
                                                _carry_4limb_slot_numba(
                                                    new_su_row, dst, arr_size
                                                )
                                                < 0
                                            ):
                                                p1_ov[w_id] = 1
                                                break
                                        if dst < new_first:
                                            new_first = dst
                                        if dst > new_last:
                                            new_last = dst
                            if p1_ov[w_id] != 0:
                                break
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
                                    if (
                                        (u1 != 0 and m3 != 0)
                                        or (u2 != 0 and (m2 != 0 or m3 != 0))
                                        or (
                                            u3 != 0
                                            and (m1 != 0 or m2 != 0 or m3 != 0)
                                        )
                                    ):
                                        p1_ov[w_id] = 1
                                        break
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
                                    if (
                                        new_su_row[dst] >= lim60
                                        or new_su_row[dst] <= -lim60
                                        or new_su_row[arr_size + dst] >= lim60
                                        or new_su_row[arr_size + dst] <= -lim60
                                        or new_su_row[arr_size2 + dst] >= lim60
                                        or new_su_row[arr_size2 + dst] <= -lim60
                                        or new_su_row[arr_size3 + dst] >= lim60
                                        or new_su_row[arr_size3 + dst] <= -lim60
                                    ) and (
                                        _carry_4limb_slot_numba(
                                            new_su_row, dst, arr_size
                                        )
                                        < 0
                                    ):
                                        p1_ov[w_id] = 1
                                        break
                                    if dst < new_first:
                                        new_first = dst
                                    if dst > new_last:
                                        new_last = dst
                            if p1_ov[w_id] != 0:
                                break
                    if p1_ov[w_id] != 0:
                        break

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

                    conv_had_hi = (
                        sh_u[f_u] != 0 or m_has_hi != 0 or conv_extra_hi
                    )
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
                                if r3 >= limb_base or r3 <= -limb_base:
                                    p1_ov[w_id] = 1
                                    break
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

            for w_chk in range(n_u_workers):
                if p1_ov[w_chk] != 0:
                    return (
                        np.zeros(1, dtype=np.int64),
                        np.zeros((1, 1), dtype=np.int64),
                        False,
                        3,
                    )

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
                return out_keys, s_root, True, 0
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
            return out_keys, out_1limb, False, 0

        out_len = order_2x + 1
        lim60_r = np.int64(1) << np.int64(60)
        tot_4 = np.zeros((1, 4 * out_len), dtype=np.int64)
        for f_r in range(nf_root):
            if sh_root[f_r] == 0:
                for e in range(out_len):
                    if e + offset < arr_size:
                        tot_4[0, e] += s_root[f_r, e + offset]
                        if (
                            tot_4[0, e] >= lim60_r or tot_4[0, e] <= -lim60_r
                        ) and (
                            _carry_4limb_slot_numba(tot_4[0], e, out_len) < 0
                        ):
                            return (
                                np.zeros(1, dtype=np.int64),
                                np.zeros((1, 1), dtype=np.int64),
                                False,
                                3,
                            )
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
                        if (
                            tot_4[0, e] >= lim60_r
                            or tot_4[0, e] <= -lim60_r
                            or tot_4[0, out_len + e] >= lim60_r
                            or tot_4[0, out_len + e] <= -lim60_r
                            or tot_4[0, 2 * out_len + e] >= lim60_r
                            or tot_4[0, 2 * out_len + e] <= -lim60_r
                            or tot_4[0, 3 * out_len + e] >= lim60_r
                            or tot_4[0, 3 * out_len + e] <= -lim60_r
                        ) and (
                            _carry_4limb_slot_numba(tot_4[0], e, out_len) < 0
                        ):
                            return (
                                np.zeros(1, dtype=np.int64),
                                np.zeros((1, 1), dtype=np.int64),
                                False,
                                3,
                            )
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
            if r3 >= limb_base or r3 <= -limb_base:
                return (
                    np.zeros(1, dtype=np.int64),
                    np.zeros((1, 1), dtype=np.int64),
                    False,
                    3,
                )
            tot_4[0, e] = r0
            tot_4[0, out_len + e] = r1
            tot_4[0, 2 * out_len + e] = r2
            tot_4[0, 3 * out_len + e] = r3
            if r3 != 0 or r2 >= 1024 or r2 <= -1024:
                needs_multi_tot = True
        if needs_multi_tot:
            return np.zeros(1, dtype=np.int64), tot_4, True, 0
        total_res = np.zeros((1, out_len), dtype=np.int64)
        for e in range(out_len):
            r0 = tot_4[0, e]
            r1 = tot_4[0, out_len + e]
            r2 = tot_4[0, 2 * out_len + e]
            total_res[0, e] = r0 + (r1 << limb_shift) + (r2 << np.int64(52))
        return np.zeros(1, dtype=np.int64), total_res, False, 0

    # Phase 2: Parallel flat-slab dynamic-frontier DP over eff_core_order
    n_core = num_nodes - num_peeled
    if len(core_order) == n_core:
        eff_core_order = core_order
    else:
        eff_core_order = np.arange(num_peeled, num_nodes, dtype=np.int32)

    step_of_node = np.full(num_nodes, -1, dtype=np.int32)
    for s_idx in range(n_core):
        step_of_node[eff_core_order[s_idx]] = s_idx

    core_step_min = np.zeros(n_core, dtype=np.int64)
    neg_sum = np.int64(0)
    for s_idx in range(n_core):
        nd_i = int(eff_core_order[s_idx])
        nf_i = int(num_fluxes[nd_i])
        found_act = False
        min_si = np.int64(0)
        if needs_s[nd_i] == 1:
            sf_arr = s_first_list[nd_i]
            sl_arr = s_last_list[nd_i]
            for f_i in range(nf_i):
                if sf_arr[f_i] <= sl_arr[f_i]:
                    deg_i = np.int64(sf_arr[f_i] - offset)
                    if not found_act or deg_i < min_si:
                        min_si = deg_i
                        found_act = True
        else:
            for f_i in range(nf_i):
                if coeff_last_nz[nd_i, f_i] >= 0:
                    deg_i = np.int64(dim2_arr[nd_i, f_i])
                    if not found_act or deg_i < min_si:
                        min_si = deg_i
                        found_act = True
        if not found_act:
            if is_branch:
                return (
                    np.zeros(0, dtype=np.int64),
                    np.zeros((0, arr_size), dtype=np.int64),
                    False,
                    0,
                )
            return (
                np.zeros(1, dtype=np.int64),
                np.zeros((1, order_2x + 1), dtype=np.int64),
                False,
                0,
            )
        core_step_min[s_idx] = min_si
        if min_si < 0:
            neg_sum += min_si

    core_rem_min = np.zeros(n_core + 1, dtype=np.int64)
    for s_idx in range(n_core - 1, -1, -1):
        core_rem_min[s_idx] = core_rem_min[s_idx + 1] + core_step_min[s_idx]

    dp_offset = max(8, -int(neg_sum) + 4)
    wlen = int(eff_order_2x) + dp_offset - int(neg_sum) + 2

    flux_sum = np.zeros((num_nodes, max_nf), dtype=np.int64)
    for s_idx in range(n_core):
        nd_i = int(eff_core_order[s_idx])
        r_nd = int(ranks[nd_i])
        nf_nd = int(num_fluxes[nd_i])
        for f_i in range(nf_nd):
            acc_s = np.int64(0)
            for a_i in range(r_nd):
                acc_s += np.int64(flux_arr[nd_i, f_i, a_i])
            flux_sum[nd_i, f_i] = acc_s

    frontier_nodes = np.full((n_core, n_core), -1, dtype=np.int32)
    frontier_len = np.zeros(n_core, dtype=np.int32)
    step_shifts = np.zeros((n_core, n_core), dtype=np.int64)
    step_masks = np.zeros((n_core, n_core), dtype=np.int64)
    node_pos_in_step = np.full((n_core, num_nodes), -1, dtype=np.int32)

    for s_idx in range(n_core):
        cnt = np.int32(0)
        curr_shift = np.int64(0)
        for prev_s in range(s_idx + 1):
            j = int(eff_core_order[prev_s])
            keep_j = False
            if is_branch and j == keep_node_flux:
                keep_j = True
            else:
                for e_idx in range(num_edges):
                    u_e = int(edge_u[e_idx])
                    v_e = int(edge_v[e_idx])
                    if u_e == j and step_of_node[v_e] > s_idx:
                        keep_j = True
                        break
                    if v_e == j and step_of_node[u_e] > s_idx:
                        keep_j = True
                        break
            if keep_j:
                frontier_nodes[s_idx, cnt] = j
                step_shifts[s_idx, cnt] = curr_shift
                b_j = np.int64(bits_arr[j])
                step_masks[s_idx, cnt] = (np.int64(1) << b_j) - 1
                node_pos_in_step[s_idx, j] = cnt
                curr_shift += b_j
                cnt += 1
        frontier_len[s_idx] = cnt

    prev_keys = np.zeros(1, dtype=np.int64)
    prev_bounds = np.empty(1, dtype=np.int64)
    prev_bounds[0] = _pack_slab_bound(0, dp_offset, dp_offset)
    prev_vals = np.zeros((1, wlen), dtype=np.int64)
    prev_vals[0, dp_offset] = 1
    n_prev = 1
    slab_4limb = False
    max_prev_abs = np.int64(1)

    inc_e_idx = np.empty(max(1, num_edges), dtype=np.int32)
    inc_other = np.empty(max(1, num_edges), dtype=np.int32)
    inc_w = np.empty(max(1, num_edges), dtype=np.int32)
    inc_t = np.empty(max(1, num_edges), dtype=np.int64)
    inc_i_is_hi = np.empty(max(1, num_edges), dtype=np.int32)
    inc_fpos = np.empty(max(1, num_edges), dtype=np.int32)

    dummy_fn = np.empty(1, dtype=np.int32)
    dummy_sh = np.zeros(1, dtype=np.int64)
    dummy_mk = np.zeros(1, dtype=np.int64)

    for s_idx in range(n_core):
        if n_prev == 0:
            break
        node_i = int(eff_core_order[s_idx])
        nf_i = int(num_fluxes[node_i])
        rank_i = int(ranks[node_i])
        has_peeled_i = needs_s[node_i] == 1

        (
            valid_fi,
            fi_bdeg,
            fi_span,
            fi_1limb,
            fi_4limb,
            max_c2_abs,
            fi_has_hi,
        ) = _extract_step_fi_table_numba(
            node_i,
            nf_i,
            has_peeled_i,
            dim2_arr,
            coeff_arr,
            coeff_last_nz,
            s_list[node_i],
            s_first_list[node_i],
            s_last_list[node_i],
            s_has_hi_list[node_i],
            arr_size,
            offset,
            wlen,
            slab_4limb,
        )
        n_valid = len(valid_fi)
        if n_valid == 0:
            n_prev = 0
            break

        prev_flen = int(frontier_len[s_idx - 1]) if s_idx > 0 else 0
        prev_fnodes = frontier_nodes[s_idx - 1] if s_idx > 0 else dummy_fn
        prev_sh = step_shifts[s_idx - 1] if s_idx > 0 else dummy_sh
        prev_mk = step_masks[s_idx - 1] if s_idx > 0 else dummy_mk
        pos_in_cur = node_pos_in_step[s_idx]
        cur_sh = step_shifts[s_idx]
        i_pos = int(pos_in_cur[node_i])
        i_shift = cur_sh[i_pos] if i_pos != -1 else np.int64(0)

        n_inc = 0
        for e_idx in range(num_edges):
            u_e = int(edge_u[e_idx])
            v_e = int(edge_v[e_idx])
            other = -1
            if v_e == node_i and 0 <= step_of_node[u_e] < s_idx:
                other = u_e
            elif u_e == node_i and 0 <= step_of_node[v_e] < s_idx:
                other = v_e
            if other != -1:
                inc_e_idx[n_inc] = e_idx
                inc_other[n_inc] = other
                inc_w[n_inc] = edge_w[e_idx]
                inc_t[n_inc] = np.int64(edge_t[e_idx])
                inc_i_is_hi[n_inc] = 1 if node_i > other else 0
                inc_fpos[n_inc] = (
                    node_pos_in_step[s_idx - 1, other] if s_idx > 0 else -1
                )
                n_inc += 1

        rem_after = int(core_rem_min[s_idx + 1])
        max_step_idx_glob = min(wlen - 1, dp_offset + eff_order_2x - rem_after)
        cv_in_prev = (
            is_branch
            and keep_node_flux >= 0
            and 0 <= step_of_node[keep_node_flux] < s_idx
        )
        cv_is_cur = is_branch and node_i == keep_node_flux

        if not slab_4limb:
            elim_prod = 1.0
            for k_f in range(prev_flen):
                u_f = int(prev_fnodes[k_f])
                if pos_in_cur[u_f] == -1:
                    elim_prod *= float(max(1, int(active_nf_loc[u_f])))
            max_merges = elim_prod * (
                1.0 if i_pos != -1 else float(max(1, n_valid))
            )
            bound_f = (
                max_merges
                * float(wlen)
                * float(max_prev_abs)
                * float(max_c2_abs)
            )
            if fi_has_hi or bound_f >= 2.0e18:
                prev_vals = _promote_1limb_slab_numba(
                    prev_vals, prev_bounds, n_prev, wlen
                )
                if not fi_has_hi:
                    fi_4limb = _convert_fi_1limb_to_4limb_numba(
                        fi_1limb, fi_span
                    )
                slab_4limb = True

        use_csr, csr_start, csr_end, csr_iv, csr_de = _build_step_csr_numba(
            node_i,
            rank_i,
            n_inc,
            inc_e_idx,
            inc_other,
            inc_w,
            inc_t,
            inc_i_is_hi,
            inc_fpos,
            prev_keys,
            prev_bounds,
            n_prev,
            prev_sh,
            prev_mk,
            valid_fi,
            fi_bdeg,
            ranks,
            num_fluxes,
            flux_arr,
            flux_sum,
            pot_hi,
            pot_lo,
            half_integer,
            wlen,
            max_step_idx_glob,
        )

        prev_bytes = np.int64(prev_vals.shape[0] * prev_vals.shape[1] * 8)
        est_work = (
            np.int64(n_prev)
            * np.int64(max(1, len(csr_iv) // max(1, len(csr_start))))
            if use_csr
            else np.int64(n_prev) * np.int64(n_valid)
        )
        n_step_workers = (
            min(int(num_cpus), n_prev // 32)
            if (num_cpus > 1 and n_prev >= 64 and est_work >= 16384)
            else 1
        )

        if n_step_workers <= 1:
            if not slab_4limb:
                (
                    prev_keys,
                    prev_bounds,
                    prev_vals,
                    n_prev,
                    max_prev_abs,
                    status,
                ) = _dp_phase2_chunk_1limb_numba(
                    0,
                    n_prev,
                    node_i,
                    rank_i,
                    s_idx,
                    num_nodes,
                    order_2x,
                    eff_order_2x,
                    dp_offset,
                    wlen,
                    rem_after,
                    is_branch,
                    keep_node_flux,
                    cv_in_prev,
                    cv_is_cur,
                    max_cv_shift,
                    cv_shifts,
                    prev_flen,
                    prev_fnodes,
                    prev_sh,
                    prev_mk,
                    pos_in_cur,
                    cur_sh,
                    i_pos,
                    i_shift,
                    prev_keys,
                    prev_bounds,
                    prev_vals,
                    valid_fi,
                    fi_bdeg,
                    fi_span,
                    fi_1limb,
                    n_inc,
                    inc_e_idx,
                    inc_other,
                    inc_w,
                    inc_t,
                    inc_i_is_hi,
                    use_csr,
                    csr_start,
                    csr_end,
                    csr_iv,
                    csr_de,
                    ranks,
                    flux_arr,
                    flux_sum,
                    pot_hi,
                    pot_lo,
                    half_integer,
                    hard_bytes,
                    soft_bytes,
                    prev_bytes,
                )
            else:
                prev_keys, prev_bounds, prev_vals, n_prev, status = (
                    _dp_phase2_chunk_4limb_numba(
                        0,
                        n_prev,
                        node_i,
                        rank_i,
                        s_idx,
                        num_nodes,
                        order_2x,
                        eff_order_2x,
                        dp_offset,
                        wlen,
                        rem_after,
                        is_branch,
                        keep_node_flux,
                        cv_in_prev,
                        cv_is_cur,
                        max_cv_shift,
                        cv_shifts,
                        prev_flen,
                        prev_fnodes,
                        prev_sh,
                        prev_mk,
                        pos_in_cur,
                        cur_sh,
                        i_pos,
                        i_shift,
                        prev_keys,
                        prev_bounds,
                        prev_vals,
                        valid_fi,
                        fi_bdeg,
                        fi_span,
                        fi_4limb,
                        n_inc,
                        inc_e_idx,
                        inc_other,
                        inc_w,
                        inc_t,
                        inc_i_is_hi,
                        use_csr,
                        csr_start,
                        csr_end,
                        csr_iv,
                        csr_de,
                        ranks,
                        flux_arr,
                        flux_sum,
                        pot_hi,
                        pot_lo,
                        half_integer,
                        hard_bytes,
                        soft_bytes,
                        prev_bytes,
                    )
                )
            if status != 0:
                return (
                    np.zeros(1, dtype=np.int64),
                    np.zeros((1, 1), dtype=np.int64),
                    False,
                    status,
                )
        else:
            w_keys_d = List()
            w_bounds_d = List()
            w_vals_d = List()
            for _ in range(n_step_workers):
                w_keys_d.append(
                    Dict.empty(key_type=types.int64, value_type=types.int64[:])
                )
                w_bounds_d.append(
                    Dict.empty(key_type=types.int64, value_type=types.int64[:])
                )
                w_vals_d.append(
                    Dict.empty(
                        key_type=types.int64, value_type=types.int64[:, :]
                    )
                )
            w_n_arr = np.zeros(n_step_workers, dtype=np.int32)
            w_mabs_arr = np.zeros(n_step_workers, dtype=np.int64)
            w_status_arr = np.zeros(n_step_workers, dtype=np.int32)
            hard_b_w = (
                (hard_bytes // np.int64(n_step_workers))
                if hard_bytes > 0
                else np.int64(-1)
            )
            prev_b_w = prev_bytes // np.int64(n_step_workers)

            if not slab_4limb:
                for w_id in prange(n_step_workers):
                    w_start = (n_prev * w_id) // n_step_workers
                    w_end = (n_prev * (w_id + 1)) // n_step_workers
                    wk, wb, wv, wn, wm, wst = _dp_phase2_chunk_1limb_numba(
                        w_start,
                        w_end,
                        node_i,
                        rank_i,
                        s_idx,
                        num_nodes,
                        order_2x,
                        eff_order_2x,
                        dp_offset,
                        wlen,
                        rem_after,
                        is_branch,
                        keep_node_flux,
                        cv_in_prev,
                        cv_is_cur,
                        max_cv_shift,
                        cv_shifts,
                        prev_flen,
                        prev_fnodes,
                        prev_sh,
                        prev_mk,
                        pos_in_cur,
                        cur_sh,
                        i_pos,
                        i_shift,
                        prev_keys,
                        prev_bounds,
                        prev_vals,
                        valid_fi,
                        fi_bdeg,
                        fi_span,
                        fi_1limb,
                        n_inc,
                        inc_e_idx,
                        inc_other,
                        inc_w,
                        inc_t,
                        inc_i_is_hi,
                        use_csr,
                        csr_start,
                        csr_end,
                        csr_iv,
                        csr_de,
                        ranks,
                        flux_arr,
                        flux_sum,
                        pot_hi,
                        pot_lo,
                        half_integer,
                        hard_b_w,
                        soft_bytes,
                        prev_b_w,
                    )
                    wid64 = np.int64(w_id)
                    w_keys_d[wid64][np.int64(0)] = wk
                    w_bounds_d[wid64][np.int64(0)] = wb
                    w_vals_d[wid64][np.int64(0)] = wv
                    w_n_arr[w_id] = wn
                    w_mabs_arr[w_id] = wm
                    w_status_arr[w_id] = wst
            else:
                for w_id in prange(n_step_workers):
                    w_start = (n_prev * w_id) // n_step_workers
                    w_end = (n_prev * (w_id + 1)) // n_step_workers
                    wk, wb, wv, wn, wst = _dp_phase2_chunk_4limb_numba(
                        w_start,
                        w_end,
                        node_i,
                        rank_i,
                        s_idx,
                        num_nodes,
                        order_2x,
                        eff_order_2x,
                        dp_offset,
                        wlen,
                        rem_after,
                        is_branch,
                        keep_node_flux,
                        cv_in_prev,
                        cv_is_cur,
                        max_cv_shift,
                        cv_shifts,
                        prev_flen,
                        prev_fnodes,
                        prev_sh,
                        prev_mk,
                        pos_in_cur,
                        cur_sh,
                        i_pos,
                        i_shift,
                        prev_keys,
                        prev_bounds,
                        prev_vals,
                        valid_fi,
                        fi_bdeg,
                        fi_span,
                        fi_4limb,
                        n_inc,
                        inc_e_idx,
                        inc_other,
                        inc_w,
                        inc_t,
                        inc_i_is_hi,
                        use_csr,
                        csr_start,
                        csr_end,
                        csr_iv,
                        csr_de,
                        ranks,
                        flux_arr,
                        flux_sum,
                        pot_hi,
                        pot_lo,
                        half_integer,
                        hard_b_w,
                        soft_bytes,
                        prev_b_w,
                    )
                    wid64 = np.int64(w_id)
                    w_keys_d[wid64][np.int64(0)] = wk
                    w_bounds_d[wid64][np.int64(0)] = wb
                    w_vals_d[wid64][np.int64(0)] = wv
                    w_n_arr[w_id] = wn
                    w_status_arr[w_id] = wst

            for w_id in range(n_step_workers):
                if w_status_arr[w_id] == 2:
                    return (
                        np.zeros(1, dtype=np.int64),
                        np.zeros((1, 1), dtype=np.int64),
                        False,
                        2,
                    )
            for w_id in range(n_step_workers):
                if w_status_arr[w_id] == 1:
                    return (
                        np.zeros(1, dtype=np.int64),
                        np.zeros((1, 1), dtype=np.int64),
                        False,
                        1,
                    )
            for w_id in range(n_step_workers):
                if w_status_arr[w_id] != 0:
                    return (
                        np.zeros(1, dtype=np.int64),
                        np.zeros((1, 1), dtype=np.int64),
                        False,
                        int(w_status_arr[w_id]),
                    )

            m_keys = w_keys_d[np.int64(0)][np.int64(0)]
            m_bounds = w_bounds_d[np.int64(0)][np.int64(0)]
            m_vals = w_vals_d[np.int64(0)][np.int64(0)]
            m_n = int(w_n_arr[0])
            m_abs = w_mabs_arr[0]
            w_keys_d[np.int64(0)].clear()
            w_bounds_d[np.int64(0)].clear()
            w_vals_d[np.int64(0)].clear()

            row_b_merge = np.int64(
                (4 * wlen if slab_4limb else wlen) * 8 + 16
            )
            rem_unmerged_rows = np.int64(0)
            for w_rem in range(1, n_step_workers):
                rem_unmerged_rows += np.int64(
                    w_vals_d[np.int64(w_rem)][np.int64(0)].shape[0]
                )
            init_live_b = (
                prev_bytes
                + (np.int64(m_vals.shape[0]) + rem_unmerged_rows)
                * row_b_merge
            )
            if hard_bytes > 0 and init_live_b > hard_bytes:
                return (
                    np.zeros(1, dtype=np.int64),
                    np.zeros((1, 1), dtype=np.int64),
                    False,
                    2,
                )

            soft_tot = (
                soft_bytes * np.int64(n_step_workers)
                if soft_bytes > 0
                else np.int64(-1)
            )
            if soft_tot > 0 and init_live_b > soft_tot:
                return (
                    np.zeros(1, dtype=np.int64),
                    np.zeros((1, 1), dtype=np.int64),
                    False,
                    1,
                )

            for w_id in range(1, n_step_workers):
                wid64 = np.int64(w_id)
                sk = w_keys_d[wid64][np.int64(0)]
                sb = w_bounds_d[wid64][np.int64(0)]
                sv = w_vals_d[wid64][np.int64(0)]
                sv_rows = np.int64(sv.shape[0])
                sn = int(w_n_arr[w_id])
                merge_base_bytes = prev_bytes + rem_unmerged_rows * row_b_merge
                if sn > 0:
                    if not slab_4limb:
                        m_keys, m_bounds, m_vals, m_n, m_abs, st_m = (
                            _merge_1limb_slabs_numba(
                                m_keys,
                                m_bounds,
                                m_vals,
                                m_n,
                                sk,
                                sb,
                                sv,
                                sn,
                                wlen,
                                hard_bytes,
                                soft_tot,
                                merge_base_bytes,
                            )
                        )
                    else:
                        m_keys, m_bounds, m_vals, m_n, st_m = (
                            _merge_4limb_slabs_numba(
                                m_keys,
                                m_bounds,
                                m_vals,
                                m_n,
                                sk,
                                sb,
                                sv,
                                sn,
                                wlen,
                                hard_bytes,
                                soft_tot,
                                merge_base_bytes,
                            )
                        )
                    if st_m != 0:
                        return (
                            np.zeros(1, dtype=np.int64),
                            np.zeros((1, 1), dtype=np.int64),
                            False,
                            st_m,
                        )
                w_keys_d[wid64].clear()
                w_bounds_d[wid64].clear()
                w_vals_d[wid64].clear()
                rem_unmerged_rows -= sv_rows

            prev_keys = m_keys[: max(1, m_n)]
            prev_bounds = m_bounds[: max(1, m_n)]
            prev_vals = m_vals[: max(1, m_n)]
            n_prev = m_n
            max_prev_abs = m_abs

        if has_peeled_i:
            s_list[node_i] = np.zeros((1, 1), dtype=np.int64)

    last_s = n_core - 1
    k_pos = node_pos_in_step[last_s, keep_node_flux] if is_branch else -1
    shift_val = step_shifts[last_s, k_pos] if k_pos != -1 else np.int64(0)
    mask_val = (
        step_masks[last_s, k_pos]
        if k_pos != -1
        else (
            (np.int64(1) << np.int64(bits_arr[keep_node_flux])) - 1
            if (is_branch and keep_node_flux >= 0)
            else np.int64(0)
        )
    )
    return _unpack_final_slab_numba(
        prev_keys,
        prev_bounds,
        prev_vals,
        n_prev,
        slab_4limb,
        is_branch,
        shift_val,
        mask_val,
        order_2x,
        offset,
        dp_offset,
        wlen,
        arr_size,
    )


def _mixing_dim_2x_py(
    m_u: np.ndarray,
    m_v: np.ndarray,
    edge_weight: int,
    rank_u: int,
    rank_v: int,
    edge_t: int,
) -> int:
    """Evaluate twice the mixing dimension in exact Python integer arithmetic.

    Args:
        m_u (np.ndarray): Magnetic flux vector at gauge node `u`.
        m_v (np.ndarray): Magnetic flux vector at gauge node `v`.
        edge_weight (int): Edge multiplicity connecting nodes `u` and `v`.
        rank_u (int): Cartan rank of gauge node `u`.
        rank_v (int): Cartan rank of gauge node `v`.
        edge_t (int): 64-bit packed edge mode and `(q_u, q_v)` charge pair.

    Returns:
        int: Twice the hypermultiplet mixing dimension `2*Delta(m_u, m_v)`.
    """
    et = int(edge_t)
    t_mode = et & 0xF
    q_u = (et >> 4) & 0xFFFFFFF
    q_v = (et >> 32) & 0xFFFFFFF
    sign_flip = (et >> 60) & 1
    if q_u == 0:
        q_u = 1
    if q_v == 0:
        q_v = 1
    if sign_flip == 1:
        q_v = -q_v
    pair_sum = 0
    for i in range(rank_u):
        mu_i = q_u * int(m_u[i])
        for j in range(rank_v):
            mv_j = q_v * int(m_v[j])
            val1 = mu_i - mv_j
            if t_mode == 0:
                pair_sum += val1 if val1 >= 0 else -val1
            else:
                val2 = mu_i + mv_j
                pair_sum += (val1 if val1 >= 0 else -val1) + (
                    val2 if val2 >= 0 else -val2
                )
    if t_mode in (2, 4):
        for j in range(rank_v):
            mv_j = q_v * int(m_v[j])
            pair_sum += mv_j if mv_j >= 0 else -mv_j
    if t_mode in (3, 4):
        for i in range(rank_u):
            mu_i = q_u * int(m_u[i])
            pair_sum += mu_i if mu_i >= 0 else -mu_i
    return int(edge_weight) * pair_sum


def _dp_bigint_fallback(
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
    soft_mem_gb: float,
    bits_arr: np.ndarray,
    keep_node_flux: int,
    is_branch: bool,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    core_order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Evaluate leaf-peeling and Held-Karp DP in exact Python `int` arithmetic.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver or branch.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant fluxes per node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): 64-bit packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer, `0` integer).
        max_mem_gb (float): Hard memory limit in gigabytes (`<= 0` disabled).
        soft_mem_gb (float): Soft memory ceiling in gigabytes.
        bits_arr (np.ndarray): Bit widths allocated per node in packed DP keys.
        keep_node_flux (int): Retained cut-vertex node index in branch mode.
        is_branch (bool): Whether evaluating a cut-vertex branch.
        max_cv_shift (int): Maximum cut-vertex conformal dimension shift.
        cv_shifts (np.ndarray): Per-flux cut-vertex conformal dimension shifts.
        pot_hi (np.ndarray): Edge potentials for higher-index endpoints.
        pot_lo (np.ndarray): Edge potentials for lower-index endpoints.
        core_order (np.ndarray): Optimal Phase-2 core node permutation.

    Returns:
        tuple[np.ndarray, np.ndarray] | np.ndarray: `(out_keys, out_vals_obj)`
        in branch mode or 1D `dtype=object` coefficient array otherwise.

    Raises:
        MemoryError: If DP state storage exceeds `max_mem_gb`.
        _DPSoftMemoryLimitError: If DP state storage exceeds `soft_mem_gb`.
    """
    if is_branch and keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    eff_order_2x = int(order_2x + max_cv_shift if is_branch else order_2x)
    coeff_width = int(coeff_arr.shape[2])
    num_edges = len(edge_u)

    if num_nodes == 0:
        if is_branch:
            s0 = max(eff_order_2x + offset + 201, coeff_width)
            ok = np.zeros(1, dtype=np.int64)
            ov = np.zeros((1, s0), dtype=object)
            ov.fill(0)
            ov[0, offset] = 1
            return ok, ov
        res0 = np.zeros(order_2x + 1, dtype=object)
        res0.fill(0)
        res0[0] = 1
        return res0

    (
        _is_peeled,
        peel_parent,
        num_peeled,
        sub_min,
        edge_sub_min,
        out_min,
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
        half_integer,
        keep_node_flux,
        is_branch,
        max_cv_shift,
        cv_shifts,
        pot_hi,
        pot_lo,
    )

    coeff_nz: list[list[list[tuple[int, int]]]] = []
    coeff_last_nz: list[list[int]] = []
    node_min_d2 = [0] * num_nodes
    for i in range(num_nodes):
        nf_i = int(num_fluxes[i])
        min_d = 0
        nz_i: list[list[tuple[int, int]]] = []
        last_i: list[int] = []
        for f_idx in range(nf_i):
            d2 = int(dim2_arr[i, f_idx])
            if d2 < min_d:
                min_d = d2
            mt = int(min_tot[i, f_idx])
            if mt > order_2x:
                nz_i.append([])
                last_i.append(-1)
                continue
            max_c = min(int(order_2x - mt), coeff_width - 1)
            pairs = [
                (e2, int(coeff_arr[i, f_idx, e2]))
                for e2 in range(max_c + 1)
                if coeff_arr[i, f_idx, e2] != 0
            ]
            nz_i.append(pairs)
            last_i.append(pairs[-1][0] if pairs else -1)
        coeff_nz.append(nz_i)
        coeff_last_nz.append(last_i)
        node_min_d2[i] = min_d

    min_rem0 = sum(d for d in node_min_d2 if d < 0)
    arr_size = max(eff_order_2x + offset - min_rem0 + 201, coeff_width)

    needs_s = [False] * num_nodes
    for v in range(int(num_peeled)):
        pv = int(peel_parent[v])
        if pv >= 0:
            needs_s[pv] = True

    hard_bytes_p1 = int(max_mem_gb * 1073741824.0) if max_mem_gb > 0.0 else -1
    if hard_bytes_p1 > 0:
        est_p1 = (
            flux_arr.nbytes
            + dim2_arr.nbytes
            + coeff_arr.nbytes
            + sum(
                int(num_fluxes[i]) * arr_size * 28
                for i in range(num_nodes)
                if needs_s[i]
            )
        )
        if est_p1 > hard_bytes_p1:
            raise MemoryError("DP states exceeded memory limit")

    s_rows: list[list[list[int]]] = [[] for _ in range(num_nodes)]
    s_bounds: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]
    for i in range(num_nodes):
        if needs_s[i]:
            nf_i = int(num_fluxes[i])
            rows_i: list[list[int]] = []
            bnds_i: list[tuple[int, int]] = []
            for f_idx in range(nf_i):
                pairs = coeff_nz[i][f_idx]
                if int(min_tot[i, f_idx]) <= order_2x and pairs:
                    d2 = int(dim2_arr[i, f_idx])
                    row = [0] * arr_size
                    sf = arr_size
                    sl = -1
                    for e2, c_val in pairs:
                        idx_c = offset + d2 + e2
                        if 0 <= idx_c < arr_size:
                            row[idx_c] = c_val
                            if idx_c < sf:
                                sf = idx_c
                            if idx_c > sl:
                                sl = idx_c
                    rows_i.append(row if sf <= sl else [])
                    bnds_i.append((sf, sl))
                else:
                    rows_i.append([])
                    bnds_i.append((arr_size, -1))
            s_rows[i] = rows_i
            s_bounds[i] = bnds_i

    if num_peeled > 0:
        rem_sub = sub_min.copy()
        m_buf_size = arr_size + offset
        for v in range(int(num_peeled)):
            u = int(peel_parent[v])
            nf_v = int(num_fluxes[v])
            nf_u = int(num_fluxes[u])
            rank_v = int(ranks[v])
            rank_u = int(ranks[u])
            vu_edges = [
                (e_idx, int(edge_w[e_idx]), int(edge_t[e_idx]))
                for e_idx in range(num_edges)
                if (int(edge_u[e_idx]) == v and int(edge_v[e_idx]) == u)
                or (int(edge_u[e_idx]) == u and int(edge_v[e_idx]) == v)
            ]
            v_has_s = needs_s[v]
            if v_has_s:
                valid_fv = [
                    fv
                    for fv in range(nf_v)
                    if s_bounds[v][fv][0] <= s_bounds[v][fv][1]
                ]
            else:
                valid_fv = [
                    fv
                    for fv in range(nf_v)
                    if int(min_tot[v, fv]) <= order_2x
                    and coeff_last_nz[v][fv] >= 0
                ]

            for f_u in range(nf_u):
                rem_sub[u, f_u] -= edge_sub_min[v, f_u]
                u_first, u_last = s_bounds[u][f_u]
                if u_first > u_last or int(min_tot[u, f_u]) > order_2x:
                    continue
                max_u_idx = min(
                    arr_size - 1,
                    int(
                        offset
                        + order_2x
                        - int(out_min[u, f_u])
                        - int(rem_sub[u, f_u])
                    ),
                )
                max_m_shift = max_u_idx - u_first
                m_dict: dict[int, int] = {}
                for f_v in valid_fv:
                    mix_dim = 0
                    for e_id, w_e, t_e in vu_edges:
                        mix_dim += (
                            (
                                _mixing_dim_2x_py(
                                    flux_arr[u, f_u],
                                    flux_arr[v, f_v],
                                    w_e,
                                    rank_u,
                                    rank_v,
                                    t_e,
                                )
                                >> half_integer
                            )
                            - int(pot_hi[e_id, f_u])
                            - int(pot_lo[e_id, f_v])
                        )
                    if not v_has_s:
                        tot_shift = int(dim2_arr[v, f_v]) + mix_dim
                        if tot_shift > max_m_shift:
                            continue
                        base_m = offset + tot_shift
                        lim_e2 = max_m_shift - tot_shift
                        for e2, c2 in coeff_nz[v][f_v]:
                            if e2 > lim_e2:
                                break
                            m_idx = base_m + e2
                            if 0 <= m_idx < m_buf_size:
                                m_dict[m_idx] = m_dict.get(m_idx, 0) + c2
                    else:
                        vf, vl = s_bounds[v][f_v]
                        if (vf - offset) + mix_dim > max_m_shift:
                            continue
                        lim_e1 = min(vl, offset + max_m_shift - mix_dim)
                        sv_row = s_rows[v][f_v]
                        for e1 in range(vf, lim_e1 + 1):
                            c1 = sv_row[e1]
                            if c1:
                                m_idx = e1 + mix_dim
                                if 0 <= m_idx < m_buf_size:
                                    m_dict[m_idx] = m_dict.get(m_idx, 0) + c1

                if not m_dict:
                    s_rows[u][f_u] = []
                    s_bounds[u][f_u] = (arr_size, -1)
                    continue

                m_items = sorted(
                    (idx_m, val_m)
                    for idx_m, val_m in m_dict.items()
                    if val_m != 0
                )
                if not m_items:
                    s_rows[u][f_u] = []
                    s_bounds[u][f_u] = (arr_size, -1)
                    continue

                su_row = s_rows[u][f_u]
                new_row = [0] * arr_size
                nf_new = arr_size
                nl_new = -1
                for e_u in range(u_first, u_last + 1):
                    cu = su_row[e_u]
                    if not cu:
                        continue
                    lim_m = offset + max_u_idx - e_u
                    for m_idx, cm in m_items:
                        if m_idx > lim_m:
                            break
                        dst = e_u + m_idx - offset
                        if 0 <= dst <= max_u_idx:
                            new_row[dst] += cu * cm
                            if dst < nf_new:
                                nf_new = dst
                            if dst > nl_new:
                                nl_new = dst
                while nf_new <= nl_new and new_row[nf_new] == 0:
                    nf_new += 1
                while nl_new >= nf_new and new_row[nl_new] == 0:
                    nl_new -= 1
                if nf_new <= nl_new:
                    s_rows[u][f_u] = new_row
                    s_bounds[u][f_u] = (nf_new, nl_new)
                else:
                    s_rows[u][f_u] = []
                    s_bounds[u][f_u] = (arr_size, -1)

            if v_has_s:
                s_rows[v] = []
                s_bounds[v] = []

    if num_peeled == num_nodes - 1 and needs_s[num_nodes - 1]:
        root = num_nodes - 1
        nf_root = int(num_fluxes[root])
        if is_branch:
            out_keys = np.arange(nf_root, dtype=np.int64)
            out_obj = np.empty((nf_root, arr_size), dtype=object)
            out_obj.fill(0)
            for f_r in range(nf_root):
                rf, rl = s_bounds[root][f_r]
                r_row = s_rows[root][f_r]
                for c_idx in range(rf, rl + 1):
                    out_obj[f_r, c_idx] = r_row[c_idx]
            return out_keys, out_obj
        out_len = order_2x + 1
        tot_obj = np.empty(out_len, dtype=object)
        tot_obj.fill(0)
        for f_r in range(nf_root):
            rf, rl = s_bounds[root][f_r]
            r_row = s_rows[root][f_r]
            if not r_row:
                continue
            for e in range(out_len):
                col = e + offset
                if rf <= col <= rl:
                    tot_obj[e] += r_row[col]
        return tot_obj

    n_core = num_nodes - int(num_peeled)
    eff_core = (
        [int(x) for x in core_order]
        if len(core_order) == n_core
        else list(range(int(num_peeled), num_nodes))
    )
    step_of_node = [-1] * num_nodes
    for s_idx, nd_i in enumerate(eff_core):
        step_of_node[nd_i] = s_idx

    core_step_min = [0] * n_core
    neg_sum = 0
    for s_idx, nd_i in enumerate(eff_core):
        nf_i = int(num_fluxes[nd_i])
        found_act = False
        min_si = 0
        if needs_s[nd_i]:
            for f_i in range(nf_i):
                sf_i, sl_i = s_bounds[nd_i][f_i]
                if sf_i <= sl_i:
                    deg_i = sf_i - offset
                    if not found_act or deg_i < min_si:
                        min_si = deg_i
                        found_act = True
        else:
            for f_i in range(nf_i):
                if coeff_last_nz[nd_i][f_i] >= 0:
                    deg_i = int(dim2_arr[nd_i, f_i])
                    if not found_act or deg_i < min_si:
                        min_si = deg_i
                        found_act = True
        if not found_act:
            if is_branch:
                return (
                    np.zeros(0, dtype=np.int64),
                    np.zeros((0, arr_size), dtype=object),
                )
            res_empty = np.zeros(order_2x + 1, dtype=object)
            res_empty.fill(0)
            return res_empty
        core_step_min[s_idx] = min_si
        if min_si < 0:
            neg_sum += min_si

    core_rem_min = [0] * (n_core + 1)
    for s_idx in range(n_core - 1, -1, -1):
        core_rem_min[s_idx] = core_rem_min[s_idx + 1] + core_step_min[s_idx]

    dp_offset = max(8, -neg_sum + 4)
    wlen = eff_order_2x + dp_offset - neg_sum + 2

    frontier_nodes: list[list[int]] = []
    step_shifts: list[list[int]] = []
    step_masks: list[list[int]] = []
    node_pos_in_step: list[dict[int, int]] = []
    for s_idx in range(n_core):
        fn_s: list[int] = []
        sh_s: list[int] = []
        mk_s: list[int] = []
        pos_s: dict[int, int] = {}
        curr_shift = 0
        for prev_s in range(s_idx + 1):
            j = eff_core[prev_s]
            keep_j = is_branch and j == keep_node_flux
            if not keep_j:
                for e_idx in range(num_edges):
                    ue = int(edge_u[e_idx])
                    ve = int(edge_v[e_idx])
                    if (ue == j and step_of_node[ve] > s_idx) or (
                        ve == j and step_of_node[ue] > s_idx
                    ):
                        keep_j = True
                        break
            if keep_j:
                pos_s[j] = len(fn_s)
                fn_s.append(j)
                sh_s.append(curr_shift)
                bj = int(bits_arr[j])
                mk_s.append((1 << bj) - 1)
                curr_shift += bj
        frontier_nodes.append(fn_s)
        step_shifts.append(sh_s)
        step_masks.append(mk_s)
        node_pos_in_step.append(pos_s)

    hard_bytes = int(max_mem_gb * 1073741824.0) if max_mem_gb > 0.0 else -1
    soft_bytes = (
        int(soft_mem_gb * 1073741824.0)
        if (max_mem_gb <= 0.0 and soft_mem_gb > 0.0)
        else -1
    )
    row_est_bytes = wlen * 32 + 64

    init_row = [0] * wlen
    init_row[dp_offset] = 1
    prev_states: dict[int, list[object]] = {0: [dp_offset, dp_offset, init_row]}
    n_cv_shifts = len(cv_shifts)

    for s_idx, node_i in enumerate(eff_core):
        if not prev_states:
            break
        nf_i = int(num_fluxes[node_i])
        rank_i = int(ranks[node_i])
        fi_entries: list[tuple[int, int, list[tuple[int, int]]]] = []
        if needs_s[node_i]:
            for f_i in range(nf_i):
                sf_i, sl_i = s_bounds[node_i][f_i]
                if sf_i <= sl_i:
                    sr_i = s_rows[node_i][f_i]
                    pairs_i = [
                        (c_i - sf_i, sr_i[c_i])
                        for c_i in range(sf_i, min(sl_i + 1, sf_i + wlen))
                        if sr_i[c_i] != 0
                    ]
                    if pairs_i:
                        fi_entries.append((sf_i - offset, f_i, pairs_i))
        else:
            for f_i in range(nf_i):
                pairs_raw = coeff_nz[node_i][f_i]
                if pairs_raw:
                    fc = pairs_raw[0][0]
                    pairs_i = [
                        (e2 - fc, cv) for e2, cv in pairs_raw if e2 - fc < wlen
                    ]
                    fi_entries.append(
                        (int(dim2_arr[node_i, f_i]) + fc, f_i, pairs_i)
                    )
        if not fi_entries:
            prev_states = {}
            break
        fi_entries.sort(key=lambda x: x[0])

        prev_fn = frontier_nodes[s_idx - 1] if s_idx > 0 else []
        prev_sh = step_shifts[s_idx - 1] if s_idx > 0 else []
        prev_mk = step_masks[s_idx - 1] if s_idx > 0 else []
        pos_cur = node_pos_in_step[s_idx]
        cur_sh = step_shifts[s_idx]
        i_pos = pos_cur.get(node_i, -1)
        i_shift = cur_sh[i_pos] if i_pos != -1 else 0

        inc_edges: list[tuple[int, int, int, int, int, int]] = []
        for e_idx in range(num_edges):
            ue = int(edge_u[e_idx])
            ve = int(edge_v[e_idx])
            other = -1
            if ve == node_i and 0 <= step_of_node[ue] < s_idx:
                other = ue
            elif ue == node_i and 0 <= step_of_node[ve] < s_idx:
                other = ve
            if other != -1:
                inc_edges.append(
                    (
                        e_idx,
                        other,
                        int(ranks[other]),
                        int(edge_w[e_idx]),
                        int(edge_t[e_idx]),
                        1 if node_i > other else 0,
                    )
                )

        rem_after = core_rem_min[s_idx + 1]
        max_step_glob = min(wlen - 1, dp_offset + eff_order_2x - rem_after)
        cv_in_prev = (
            is_branch
            and keep_node_flux >= 0
            and 0 <= step_of_node[keep_node_flux] < s_idx
        )
        cv_is_cur = is_branch and node_i == keep_node_flux

        next_states: dict[int, list[object]] = {}
        active_f = [0] * num_nodes
        prev_mem = len(prev_states) * row_est_bytes

        for prev_key, st_entry in prev_states.items():
            p_first = int(st_entry[0])
            p_last = int(st_entry[1])
            prev_row = st_entry[2]
            if p_first > p_last:
                continue

            base_new_key = 0
            for kf_idx, u_node in enumerate(prev_fn):
                f_val = (prev_key >> prev_sh[kf_idx]) & prev_mk[kf_idx]
                active_f[u_node] = f_val
                p_c = pos_cur.get(u_node, -1)
                if p_c != -1:
                    base_new_key |= f_val << cur_sh[p_c]

            if cv_in_prev:
                f_cv = active_f[keep_node_flux]
                sh_cv = (
                    int(cv_shifts[f_cv]) if f_cv < n_cv_shifts else max_cv_shift
                )
                max_step_p = min(
                    wlen - 1, dp_offset + order_2x + sh_cv - rem_after
                )
            else:
                max_step_p = max_step_glob

            for bdeg, f_idx, fi_pairs in fi_entries:
                if not cv_is_cur:
                    if p_first + bdeg > max_step_p:
                        break
                    max_step_idx = max_step_p
                else:
                    if p_first + bdeg > max_step_glob:
                        break
                    sh_fi = (
                        int(cv_shifts[f_idx])
                        if f_idx < n_cv_shifts
                        else max_cv_shift
                    )
                    max_step_idx = min(
                        wlen - 1, dp_offset + order_2x + sh_fi - rem_after
                    )
                    if p_first + bdeg > max_step_idx:
                        continue

                shift_tot = bdeg
                pruned = False
                for e_id, other, r_o, w_e, t_e, i_hi in inc_edges:
                    f_other = active_f[other]
                    if i_hi == 1:
                        edim = (
                            (
                                _mixing_dim_2x_py(
                                    flux_arr[node_i, f_idx],
                                    flux_arr[other, f_other],
                                    w_e,
                                    rank_i,
                                    r_o,
                                    t_e,
                                )
                                >> half_integer
                            )
                            - int(pot_hi[e_id, f_idx])
                            - int(pot_lo[e_id, f_other])
                        )
                    else:
                        edim = (
                            (
                                _mixing_dim_2x_py(
                                    flux_arr[other, f_other],
                                    flux_arr[node_i, f_idx],
                                    w_e,
                                    r_o,
                                    rank_i,
                                    t_e,
                                )
                                >> half_integer
                            )
                            - int(pot_hi[e_id, f_other])
                            - int(pot_lo[e_id, f_idx])
                        )
                    shift_tot += edim
                    if p_first + shift_tot > max_step_idx:
                        pruned = True
                        break
                if pruned or p_first + shift_tot > max_step_idx:
                    continue

                new_key = (
                    base_new_key | (f_idx << i_shift)
                    if i_pos != -1
                    else base_new_key
                )
                dst_entry = next_states.get(new_key)
                if dst_entry is None:
                    used_b = prev_mem + (len(next_states) + 1) * row_est_bytes
                    if hard_bytes > 0 and used_b > hard_bytes:
                        raise MemoryError("DP states exceeded memory limit")
                    if soft_bytes > 0 and used_b > soft_bytes:
                        raise _DPSoftMemoryLimitError(
                            "DP soft memory ceiling exceeded"
                        )
                    dst_entry = [wlen, -1, [0] * wlen]
                    next_states[new_key] = dst_entry

                t_first = int(dst_entry[0])
                t_last = int(dst_entry[1])
                target = dst_entry[2]
                lim_e1 = min(p_last, max_step_idx - shift_tot)
                for e1 in range(p_first, lim_e1 + 1):
                    c1 = prev_row[e1]
                    if not c1:
                        continue
                    base_dst = e1 + shift_tot
                    lim_e2 = max_step_idx - base_dst
                    for e2, c2 in fi_pairs:
                        if e2 > lim_e2:
                            break
                        dst = base_dst + e2
                        if 0 <= dst < wlen:
                            target[dst] += c1 * c2
                            if dst < t_first:
                                t_first = dst
                            if dst > t_last:
                                t_last = dst
                dst_entry[0] = t_first
                dst_entry[1] = t_last

        prev_states = next_states
        if needs_s[node_i]:
            s_rows[node_i] = []
            s_bounds[node_i] = []

    if is_branch:
        if not prev_states:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros((0, arr_size), dtype=object),
            )
        last_s = n_core - 1
        k_pos = node_pos_in_step[last_s].get(keep_node_flux, -1)
        sh_val = step_shifts[last_s][k_pos] if k_pos != -1 else 0
        mk_val = (
            step_masks[last_s][k_pos]
            if k_pos != -1
            else (
                (1 << int(bits_arr[keep_node_flux])) - 1
                if keep_node_flux >= 0
                else 0
            )
        )
        n_rows = len(prev_states)
        out_keys = np.empty(n_rows, dtype=np.int64)
        out_vals = np.empty((n_rows, arr_size), dtype=object)
        out_vals.fill(0)
        for r_idx, (pk, st_entry) in enumerate(prev_states.items()):
            out_keys[r_idx] = (pk >> sh_val) & mk_val
            tf = int(st_entry[0])
            tl = int(st_entry[1])
            p_row = st_entry[2]
            for c_i in range(tf, tl + 1):
                dst_c = c_i - dp_offset + offset
                if 0 <= dst_c < arr_size:
                    out_vals[r_idx, dst_c] = p_row[c_i]
        return out_keys, out_vals

    out_len = order_2x + 1
    tot_res = np.empty(out_len, dtype=object)
    tot_res.fill(0)
    for st_entry in prev_states.values():
        tf = int(st_entry[0])
        tl = int(st_entry[1])
        p_row = st_entry[2]
        for e in range(out_len):
            col = e + dp_offset
            if tf <= col <= tl:
                tot_res[e] += p_row[col]
    return tot_res


def _dfs_bigint_fallback(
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
    *,
    is_branch: bool = False,
    is_refined: bool = False,
    keep_node_flux: int = -1,
    max_cv_shift: int = 0,
    cv_shifts: np.ndarray | None = None,
    weight_shifts: np.ndarray | None = None,
    weight_offsets: np.ndarray | None = None,
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    max_mem_gb: float = 0.0,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray | dict[int, np.ndarray]:
    """Evaluate DFS monopole series in exact Python arbitrary-precision `int`.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Twice the maximum truncation order in `t`.
        ranks (np.ndarray): Array of gauge node ranks.
        num_fluxes (np.ndarray): Number of dominant fluxes per node.
        flux_arr (np.ndarray): Precomputed Weyl-ordered magnetic flux vectors.
        dim2_arr (np.ndarray): Precomputed local monopole dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir prefactor coefficients.
        edge_u (np.ndarray): Source gauge node indices for each edge.
        edge_v (np.ndarray): Target gauge node indices for each edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): 64-bit packed edge type and charge flags.
        offset (int): Index offset accommodating negative conformal dimensions.
        half_integer (int): Bit-shift flag (`1` for half-integer, `0` integer).
        is_branch (bool, optional): Cut-vertex branch mode. Defaults to `False`.
        is_refined (bool, optional): Topological refinement mode. Defaults to
            `False`.
        keep_node_flux (int, optional): Cut-vertex node index. Defaults to `-1`.
        max_cv_shift (int, optional): Max cut-vertex shift. Defaults to `0`.
        cv_shifts (np.ndarray | None, optional): Per-flux cut-vertex shifts.
            Defaults to `None`.
        weight_shifts (np.ndarray | None, optional): Topological bit shifts.
            Defaults to `None`.
        weight_offsets (np.ndarray | None, optional): Topological offsets.
            Defaults to `None`.
        pot_hi (np.ndarray | None, optional): Higher-endpoint edge potentials.
            Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Lower-endpoint edge potentials.
            Defaults to `None`.
        max_mem_gb (float, optional): Hard memory cap in gigabytes (`0.0`
            disables the cap). Defaults to `0.0`.

    Returns:
        tuple[np.ndarray, np.ndarray] | np.ndarray | dict[int, np.ndarray]:
        Exact `dtype=object` series result matching the caller DFS signature.

    Raises:
        MemoryError: If `max_mem_gb > 0` and refined dictionary entries exceed
            the configured memory budget.
    """
    if is_branch and keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    eff_order_2x = int(order_2x + max_cv_shift if is_branch else order_2x)
    coeff_width = int(coeff_arr.shape[2])

    if num_nodes == 0:
        if is_refined:
            if is_branch:
                return {}
            r0 = np.empty(order_2x + 1, dtype=object)
            r0.fill(0)
            r0[0] = 1
            return {0: r0}
        if is_branch:
            s0 = max(eff_order_2x + offset + 201, coeff_width)
            ok = np.zeros(1, dtype=np.int64)
            ov = np.empty((1, s0), dtype=object)
            ov.fill(0)
            ov[0, offset] = 1
            return ok, ov
        r0 = np.empty(order_2x + 1, dtype=object)
        r0.fill(0)
        r0[0] = 1
        return r0

    cv_shifts_arr = (
        np.empty(0, dtype=np.int64)
        if cv_shifts is None
        else np.asarray(cv_shifts, dtype=np.int64)
    )
    max_nf_p = max(1, dim2_arr.shape[1]) if dim2_arr.ndim == 2 else 1
    pot_hi_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_hi is None
        else np.asarray(pot_hi, dtype=np.int64)
    )
    pot_lo_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_lo is None
        else np.asarray(pot_lo, dtype=np.int64)
    )
    dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
    edge_t_64 = np.asarray(edge_t, dtype=np.int64)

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
        dim2_64,
        edge_u,
        edge_v,
        edge_w,
        edge_t_64,
        half_integer,
        keep_node_flux if is_branch else -1,
        is_branch,
        max_cv_shift if is_branch else 0,
        cv_shifts_arr,
        pot_hi_arr,
        pot_lo_arr,
    )

    coeff_nz: list[list[list[tuple[int, int]]]] = []
    coeff_last_nz: list[list[int]] = []
    node_min_d2 = [0] * num_nodes
    for i in range(num_nodes):
        nf_i = int(num_fluxes[i])
        min_d = 0
        nz_i: list[list[tuple[int, int]]] = []
        last_i: list[int] = []
        for f_i in range(nf_i):
            d2_i = int(dim2_64[i, f_i])
            if d2_i < min_d:
                min_d = d2_i
            mt = int(min_tot[i, f_i])
            if mt > order_2x:
                nz_i.append([])
                last_i.append(-1)
                continue
            max_c = min(int(order_2x - mt), coeff_width - 1)
            pairs = [
                (e2, int(coeff_arr[i, f_i, e2]))
                for e2 in range(max_c + 1)
                if coeff_arr[i, f_i, e2] != 0
            ]
            nz_i.append(pairs)
            last_i.append(pairs[-1][0] if pairs else -1)
        coeff_nz.append(nz_i)
        coeff_last_nz.append(last_i)
        node_min_d2[i] = min_d

    min_rem0 = sum(node_min_d2)
    if is_branch and not is_refined:
        series_size = max(eff_order_2x + offset - min_rem0 + 201, coeff_width)
    else:
        series_size = eff_order_2x + offset - min_rem0 + 1

    kf_size = int(num_fluxes[keep_node_flux]) if is_branch else 1
    n_cv_shifts = len(cv_shifts_arr)
    use_cv_shifts = is_branch and n_cv_shifts >= kf_size
    out_size = order_2x + 1
    if is_branch and is_refined:
        for kf_i in range(kf_size):
            if int(min_tot[keep_node_flux, kf_i]) <= order_2x:
                ord_kf = order_2x + (
                    int(cv_shifts_arr[kf_i]) if use_cv_shifts else max_cv_shift
                )
                if ord_kf + 1 > out_size:
                    out_size = ord_kf + 1

    hard_bytes_dfs = int(max_mem_gb * 1073741824.0) if max_mem_gb > 0.0 else -1
    base_dfs_bytes = (
        flux_arr.nbytes
        + dim2_64.nbytes
        + coeff_arr.nbytes
        + pot_hi_arr.nbytes
        + pot_lo_arr.nbytes
        + (num_nodes + 1) * series_size * 28
    )
    if not is_refined:
        base_dfs_bytes += (
            kf_size * series_size * 28 if is_branch else (order_2x + 1) * 28
        )
    if hard_bytes_dfs > 0 and base_dfs_bytes > hard_bytes_dfs:
        raise MemoryError("DFS buffers exceeded memory limit")

    hi_neighbors: list[list[tuple[int, int, int, int, int]]] = [
        [] for _ in range(num_nodes)
    ]
    for e_idx in range(len(edge_u)):
        u = int(edge_u[e_idx])
        v = int(edge_v[e_idx])
        w = int(edge_w[e_idx])
        et = int(edge_t_64[e_idx])
        if u > v:
            hi_neighbors[v].append((e_idx, u, int(ranks[u]), w, et))
        elif v > u:
            hi_neighbors[u].append((e_idx, v, int(ranks[v]), w, et))

    net_flux_tbl: list[list[int]] = []
    w_sh_list: list[int] = []
    w_off_list: list[int] = []
    if is_refined and weight_shifts is not None and weight_offsets is not None:
        w_sh_list = [int(x) for x in weight_shifts]
        w_off_list = [int(x) for x in weight_offsets]
        for i in range(num_nodes):
            nf_i = int(num_fluxes[i])
            r_i = int(ranks[i])
            net_flux_tbl.append(
                [
                    sum(int(flux_arr[i, f_i, r_a]) for r_a in range(r_i))
                    for f_i in range(nf_i)
                ]
            )

    init_rem = sum(
        int(core_node_min[i]) for i in range(int(num_peeled), num_nodes)
    )
    depth_series = [[0] * series_size for _ in range(num_nodes + 1)]
    depth_series[0][offset] = 1
    depth_first = [series_size] * (num_nodes + 1)
    depth_last = [-1] * (num_nodes + 1)
    depth_first[0] = offset
    depth_last[0] = offset

    flux_indices = [0] * num_nodes
    dim_stack = [0] * (num_nodes + 1)
    rem_stack = [0] * (num_nodes + 1)
    rem_stack[0] = init_rem
    lim_stack = [eff_order_2x] * (num_nodes + 1)

    total_unref = [0] * (order_2x + 1)
    branch_unref = (
        [[0] * series_size for _ in range(kf_size)]
        if (is_branch and not is_refined)
        else []
    )
    ref_dict: dict[int, np.ndarray] = {}

    step = 0
    f_idx = 0
    while True:
        if step == num_nodes:
            leaf_s = depth_series[num_nodes]
            df = depth_first[num_nodes]
            dl = depth_last[num_nodes]
            if not is_refined:
                if is_branch:
                    k_idx = flux_indices[keep_node_flux]
                    b_row = branch_unref[k_idx]
                    for idx_c in range(df, dl + 1):
                        b_row[idx_c] += leaf_s[idx_c]
                else:
                    for e in range(order_2x + 1):
                        col = e + offset
                        if df <= col <= dl:
                            total_unref[e] += leaf_s[col]
            else:
                if is_branch:
                    k_idx = flux_indices[keep_node_flux]
                    lim_out = min(out_size, lim_stack[num_nodes] + 1)
                    has_v = any(
                        df <= (e + offset) <= dl and leaf_s[e + offset] != 0
                        for e in range(lim_out)
                    )
                    if has_v:
                        pw = 0
                        for i in range(num_nodes):
                            if w_off_list[i] < 0:
                                continue
                            pw |= (
                                net_flux_tbl[i][flux_indices[i]] + w_off_list[i]
                            ) << w_sh_list[i]
                        arr_w = ref_dict.get(pw)
                        if arr_w is None:
                            if hard_bytes_dfs > 0 and (
                                base_dfs_bytes
                                + (len(ref_dict) + 1)
                                * (kf_size * out_size * 28 + 64)
                                > hard_bytes_dfs
                            ):
                                raise MemoryError(
                                    "DFS buffers exceeded memory limit"
                                )
                            arr_w = np.empty((kf_size, out_size), dtype=object)
                            arr_w.fill(0)
                            ref_dict[pw] = arr_w
                        for e in range(lim_out):
                            col = e + offset
                            if df <= col <= dl:
                                arr_w[k_idx, e] += leaf_s[col]
                else:
                    has_v = any(
                        df <= (e + offset) <= dl and leaf_s[e + offset] != 0
                        for e in range(order_2x + 1)
                    )
                    if has_v:
                        pw = 0
                        for i in range(num_nodes):
                            if w_off_list[i] < 0:
                                continue
                            pw |= (
                                net_flux_tbl[i][flux_indices[i]] + w_off_list[i]
                            ) << w_sh_list[i]
                        arr_w = ref_dict.get(pw)
                        if arr_w is None:
                            if hard_bytes_dfs > 0 and (
                                base_dfs_bytes
                                + (len(ref_dict) + 1)
                                * ((order_2x + 1) * 28 + 64)
                                > hard_bytes_dfs
                            ):
                                raise MemoryError(
                                    "DFS buffers exceeded memory limit"
                                )
                            arr_w = np.empty(order_2x + 1, dtype=object)
                            arr_w.fill(0)
                            ref_dict[pw] = arr_w
                        for e in range(order_2x + 1):
                            col = e + offset
                            if df <= col <= dl:
                                arr_w[e] += leaf_s[col]

            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[num_nodes - 1 - step] + 1
            continue

        node_idx = num_nodes - 1 - step
        if f_idx >= int(num_fluxes[node_idx]):
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[num_nodes - 1 - step] + 1
            continue

        last_c = coeff_last_nz[node_idx][f_idx]
        if last_c < 0:
            f_idx += 1
            continue

        if is_branch and node_idx == keep_node_flux:
            sh_k = (
                int(cv_shifts_arr[f_idx])
                if f_idx < n_cv_shifts
                else max_cv_shift
            )
            lim_2x = order_2x + sh_k
        else:
            lim_2x = lim_stack[step] if is_branch else order_2x

        if int(is_peeled[node_idx]) == 1:
            p_u = int(peel_parent[node_idx])
            rem_next = (
                rem_stack[step]
                - int(edge_sub_min[node_idx, flux_indices[p_u]])
                + int(sub_min[node_idx, f_idx])
            )
        else:
            rem_next = (
                rem_stack[step]
                - int(core_node_min[node_idx])
                + int(sub_min[node_idx, f_idx])
            )

        extra_dim = int(dim2_64[node_idx, f_idx])
        ri = int(ranks[node_idx])
        for e_id, other, r_o, w_e, et in hi_neighbors[node_idx]:
            f_other = flux_indices[other]
            extra_dim += (
                (
                    _mixing_dim_2x_py(
                        flux_arr[other, f_other],
                        flux_arr[node_idx, f_idx],
                        w_e,
                        r_o,
                        ri,
                        et,
                    )
                    >> half_integer
                )
                - int(pot_hi_arr[e_id, f_other])
                - int(pot_lo_arr[e_id, f_idx])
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
        for z_i in range(old_cf, old_cl + 1):
            curr_s[z_i] = 0

        p_pairs = coeff_nz[node_idx][f_idx]
        p_first = depth_first[step]
        p_last = depth_last[step]
        max_step_idx = min(series_size - 1, offset + lim_2x - rem_next)
        lim_e1 = min(p_last, max_step_idx - extra_dim)
        c_first = series_size
        c_last = -1

        for e1 in range(p_first, lim_e1 + 1):
            c1 = prev_s[e1]
            if not c1:
                continue
            lim_e2 = max_step_idx - extra_dim - e1
            base_ef = e1 + extra_dim
            for e2, c2 in p_pairs:
                if e2 > lim_e2:
                    break
                e_final = base_ef + e2
                if 0 <= e_final < series_size:
                    curr_s[e_final] += c1 * c2
                    if e_final < c_first:
                        c_first = e_final
                    if e_final > c_last:
                        c_last = e_final

        depth_first[step + 1] = c_first
        depth_last[step + 1] = c_last
        if c_first > c_last:
            f_idx += 1
            continue

        step += 1
        f_idx = 0

    if is_refined:
        return ref_dict
    if is_branch:
        out_keys = np.arange(kf_size, dtype=np.int64)
        out_vals = np.empty((kf_size, series_size), dtype=object)
        for k_i in range(kf_size):
            out_vals[k_i, :] = branch_unref[k_i]
        return out_keys, out_vals
    out_arr = np.empty(order_2x + 1, dtype=object)
    out_arr[:] = total_unref
    return out_arr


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
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    core_order: np.ndarray | None = None,
    soft_mem_gb: float = 0.0,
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
        max_mem_gb (float): Hard memory limit in gigabytes for DP state tables.
        bits_arr (np.ndarray): Bit widths allocated per node in packed DP keys.
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum negative conformal dimension
            shift at the cut vertex. Defaults to `0`.
        num_cpus (int, optional): Number of parallel CPU threads. Defaults to
            `1`.
        cv_shifts (np.ndarray | None, optional): Per-flux conformal dimension
            shifts at the cut vertex. Defaults to `None`.
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        core_order (np.ndarray | None, optional): Optimal Phase-2 core node
            permutation. Defaults to `None`.
        soft_mem_gb (float, optional): Soft per-worker memory ceiling in GB
            triggering `_DPSoftMemoryLimitError`. Defaults to `0.0`.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(out_keys, out_vals)` mapping
            retained flux indices to their series coefficient arrays.

    Raises:
        MemoryError: If the active DP state slab exceeds `max_mem_gb`.
        _DPSoftMemoryLimitError: If the active DP state slab exceeds
            `soft_mem_gb`.
    """
    cv_shifts_arr = (
        np.empty(0, dtype=np.int64)
        if cv_shifts is None
        else np.asarray(cv_shifts, dtype=np.int64)
    )
    max_nf_p = (
        max(1, dim2_arr.shape[1])
        if (dim2_arr.ndim == 2 and num_nodes > 0)
        else 1
    )
    pot_hi_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_hi is None
        else np.asarray(pot_hi, dtype=np.int64)
    )
    pot_lo_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_lo is None
        else np.asarray(pot_lo, dtype=np.int64)
    )
    core_ord_arr = (
        np.empty(0, dtype=np.int32)
        if core_order is None
        else np.asarray(core_order, dtype=np.int32)
    )
    dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
    edge_t_64 = np.asarray(edge_t, dtype=np.int64)
    max_mem_gb = _validate_max_mem_gb(max_mem_gb)
    with _configure_numba_threads(num_cpus) as eff_cpus:
        if eff_cpus > 1:
            out_keys, out_vals, is_multi, status = (
                _dp_core_engine_parallel_numba(
                    num_nodes,
                    order_2x,
                    ranks,
                    num_fluxes,
                    flux_arr,
                    dim2_64,
                    coeff_arr,
                    edge_u,
                    edge_v,
                    edge_w,
                    edge_t_64,
                    offset,
                    half_integer,
                    max_mem_gb,
                    soft_mem_gb,
                    bits_arr,
                    keep_node_flux,
                    True,
                    max_cv_shift,
                    cv_shifts_arr,
                    eff_cpus,
                    pot_hi_arr,
                    pot_lo_arr,
                    core_ord_arr,
                )
            )
        else:
            out_keys, out_vals, is_multi, status = _dp_core_engine_numba(
                num_nodes,
                order_2x,
                ranks,
                num_fluxes,
                flux_arr,
                dim2_64,
                coeff_arr,
                edge_u,
                edge_v,
                edge_w,
                edge_t_64,
                offset,
                half_integer,
                max_mem_gb,
                soft_mem_gb,
                bits_arr,
                keep_node_flux,
                True,
                max_cv_shift,
                cv_shifts_arr,
                pot_hi_arr,
                pot_lo_arr,
                core_ord_arr,
            )
    if status == 2:
        raise MemoryError("DP states exceeded memory limit")
    if status == 1:
        raise _DPSoftMemoryLimitError("DP soft memory ceiling exceeded")
    if status == 3:
        res_fb = _dp_bigint_fallback(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t_64,
            offset,
            half_integer,
            max_mem_gb,
            soft_mem_gb,
            bits_arr,
            keep_node_flux,
            True,
            max_cv_shift,
            cv_shifts_arr,
            pot_hi_arr,
            pot_lo_arr,
            core_ord_arr,
        )
        assert isinstance(res_fb, tuple)
        return res_fb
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
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    core_order: np.ndarray | None = None,
    soft_mem_gb: float = 0.0,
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
        max_mem_gb (float): Hard memory limit in gigabytes for DP state tables.
        bits_arr (np.ndarray): Bit widths allocated per node in packed DP keys.
        num_cpus (int, optional): Number of parallel CPU threads. Defaults to
            `1`.
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        core_order (np.ndarray | None, optional): Optimal Phase-2 core node
            permutation. Defaults to `None`.
        soft_mem_gb (float, optional): Soft per-worker memory ceiling in GB
            triggering `_DPSoftMemoryLimitError`. Defaults to `0.0`.

    Returns:
        np.ndarray: Unrefined series coefficients up to `order_2x`.

    Raises:
        MemoryError: If the active DP state slab exceeds `max_mem_gb`.
        _DPSoftMemoryLimitError: If the active DP state slab exceeds
            `soft_mem_gb`.
    """
    empty_shifts = np.empty(0, dtype=np.int64)
    max_nf_p = (
        max(1, dim2_arr.shape[1])
        if (dim2_arr.ndim == 2 and num_nodes > 0)
        else 1
    )
    pot_hi_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_hi is None
        else np.asarray(pot_hi, dtype=np.int64)
    )
    pot_lo_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_lo is None
        else np.asarray(pot_lo, dtype=np.int64)
    )
    core_ord_arr = (
        np.empty(0, dtype=np.int32)
        if core_order is None
        else np.asarray(core_order, dtype=np.int32)
    )
    dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
    edge_t_64 = np.asarray(edge_t, dtype=np.int64)
    max_mem_gb = _validate_max_mem_gb(max_mem_gb)
    with _configure_numba_threads(num_cpus) as eff_cpus:
        if eff_cpus > 1:
            _, res_2d, is_multi, status = _dp_core_engine_parallel_numba(
                num_nodes,
                order_2x,
                ranks,
                num_fluxes,
                flux_arr,
                dim2_64,
                coeff_arr,
                edge_u,
                edge_v,
                edge_w,
                edge_t_64,
                offset,
                half_integer,
                max_mem_gb,
                soft_mem_gb,
                bits_arr,
                -1,
                False,
                0,
                empty_shifts,
                eff_cpus,
                pot_hi_arr,
                pot_lo_arr,
                core_ord_arr,
            )
        else:
            _, res_2d, is_multi, status = _dp_core_engine_numba(
                num_nodes,
                order_2x,
                ranks,
                num_fluxes,
                flux_arr,
                dim2_64,
                coeff_arr,
                edge_u,
                edge_v,
                edge_w,
                edge_t_64,
                offset,
                half_integer,
                max_mem_gb,
                soft_mem_gb,
                bits_arr,
                -1,
                False,
                0,
                empty_shifts,
                pot_hi_arr,
                pot_lo_arr,
                core_ord_arr,
            )
    if status == 2:
        raise MemoryError("DP states exceeded memory limit")
    if status == 1:
        raise _DPSoftMemoryLimitError("DP soft memory ceiling exceeded")
    if status == 3:
        res_fb = _dp_bigint_fallback(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t_64,
            offset,
            half_integer,
            max_mem_gb,
            soft_mem_gb,
            bits_arr,
            -1,
            False,
            0,
            empty_shifts,
            pot_hi_arr,
            pot_lo_arr,
            core_ord_arr,
        )
        assert isinstance(res_fb, np.ndarray)
        return res_fb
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


def _check_dfs_memory_budget(
    max_mem_gb: float,
    num_nodes: int,
    order_2x: int,
    offset: int,
    num_fluxes: np.ndarray,
    flux_arr: np.ndarray,
    dim2_64: np.ndarray,
    coeff_arr: np.ndarray,
    pot_hi_arr: np.ndarray,
    pot_lo_arr: np.ndarray,
    *,
    is_branch: bool = False,
    is_refined: bool = False,
    keep_node_flux: int = -1,
    max_cv_shift: int = 0,
    num_cpus: int = 1,
) -> int:
    """Validate `max_mem_gb` and pre-check DFS input/stack/output buffers.

    Args:
        max_mem_gb (float): Maximum allowed memory cap in gigabytes.
        num_nodes (int): Number of gauge nodes or orbit cycles.
        order_2x (int): Twice the maximum truncation order in `t`.
        offset (int): Negative conformal dimension offset.
        num_fluxes (np.ndarray): Dominant flux counts per node.
        flux_arr (np.ndarray): Precomputed Weyl flux vectors.
        dim2_64 (np.ndarray): Precomputed local `2*Delta` dimensions.
        coeff_arr (np.ndarray): Precomputed Casimir series coefficients.
        pot_hi_arr (np.ndarray): Higher-endpoint edge potentials.
        pot_lo_arr (np.ndarray): Lower-endpoint edge potentials.
        is_branch (bool, optional): Whether evaluating a cut-vertex branch.
            Defaults to `False`.
        is_refined (bool, optional): Whether evaluating refined series.
            Defaults to `False`.
        keep_node_flux (int, optional): Retained cut-vertex index. Defaults to
            `-1`.
        max_cv_shift (int, optional): Maximum cut-vertex shift. Defaults to
            `0`.
        num_cpus (int, optional): Effective worker thread count. Defaults to
            `1`.

    Returns:
        int: Remaining `hard_bytes` budget after input/stack buffers, or `-1`
        when `max_mem_gb == 0.0`.

    Raises:
        TypeError: If `max_mem_gb` has an invalid type.
        ValueError: If `max_mem_gb` is negative or non-finite.
        MemoryError: If DFS input/stack/output buffers exceed `max_mem_gb`.
    """
    val_gb = _validate_max_mem_gb(max_mem_gb)
    if val_gb <= 0.0:
        return -1
    hard_bytes = max(1, int(val_gb * 1073741824.0))
    eff_order_2x = order_2x + max_cv_shift if is_branch else order_2x
    coeff_width = int(coeff_arr.shape[2]) if coeff_arr.ndim == 3 else 1
    min_rem = 0
    for i in range(num_nodes):
        nf_i = int(num_fluxes[i])
        if nf_i > 0:
            m_i = int(np.min(dim2_64[i, :nf_i]))
            if m_i < 0:
                min_rem += m_i
    if is_branch and not is_refined:
        series_size = max(eff_order_2x + offset - min_rem + 201, coeff_width)
    else:
        series_size = eff_order_2x + offset - min_rem + 1
    kf_idx = (
        (num_nodes - 1 if keep_node_flux == -1 else keep_node_flux)
        if (is_branch and num_nodes > 0)
        else 0
    )
    kf_size = int(num_fluxes[kf_idx]) if (is_branch and num_nodes > 0) else 1
    n_workers = max(1, min(4 * int(num_cpus), 64)) if num_cpus > 1 else 1
    input_b = (
        flux_arr.nbytes
        + dim2_64.nbytes
        + coeff_arr.nbytes
        + pot_hi_arr.nbytes
        + pot_lo_arr.nbytes
    )
    stack_b = n_workers * (num_nodes + 1) * series_size * 8
    if is_refined:
        out_b = (
            (kf_size * (eff_order_2x + 1) if is_branch else (order_2x + 1)) * 8
        )
    elif is_branch:
        out_b = (
            ((n_workers + 1) if num_cpus > 1 else 1) * kf_size * series_size * 8
        )
    else:
        out_b = ((n_workers + 1) if num_cpus > 1 else 1) * (order_2x + 1) * 8
    used_b = input_b + stack_b + out_b
    if used_b > hard_bytes:
        raise MemoryError("DFS buffers exceeded memory limit")
    return max(1, hard_bytes - (input_b + stack_b))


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
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Core JIT engine for single-threaded unrefined DFS branch evaluation.

    Args:
        num_nodes (int): Number of gauge nodes in the branch.
        order_2x (int): Maximum expansion degree in `2*Delta` units.
        ranks (np.ndarray): Flux tuple lengths per node.
        num_fluxes (np.ndarray): Dominant Weyl-chamber flux counts per node.
        flux_arr (np.ndarray): 3D array of flux rows.
        dim2_arr (np.ndarray): 2D array of local `2*Delta` dimensions.
        coeff_arr (np.ndarray): 3D array of Casimir series coefficients.
        edge_u (np.ndarray): Edge source node indices.
        edge_v (np.ndarray): Edge target node indices.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed 64-bit edge charge/type descriptors.
        offset (int): Negative-dimension series array offset.
        half_integer (int): Nonzero when fluxes are stored doubled (`2*m`).
        keep_node_flux (int): Index of the retained cut-vertex node.
        max_cv_shift (int): Maximum cut-vertex negative local dimension shift.
        cv_shifts (np.ndarray): Per-flux cut-vertex local dimension shifts.
        pot_hi (np.ndarray): Precomputed higher-endpoint root potentials.
        pot_lo (np.ndarray): Precomputed lower-endpoint root potentials.

    Returns:
        tuple[np.ndarray, np.ndarray, bool]: Active cut-vertex flux indices,
        series matrix, and `int64` overflow flag.
    """
    lim61 = np.int64(1) << np.int64(61)
    if keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    eff_order_2x = order_2x + max_cv_shift
    coeff_width = coeff_arr.shape[2]
    if num_nodes == 0:
        s0 = max(eff_order_2x + offset + 201, coeff_width)
        ok = np.zeros(1, dtype=np.int64)
        ov = np.zeros((1, s0), dtype=np.int64)
        ov[0, offset] = 1
        return ok, ov, False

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
        pot_hi,
        pot_lo,
    )

    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
        for f_i in range(nf_i):
            d2_i = np.int64(dim2_arr[i, f_i])
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                c_v = coeff_arr[i, f_i, e2]
                if c_v != 0:
                    if c_v >= lim61 or c_v <= -lim61:
                        return (
                            np.zeros(1, dtype=np.int64),
                            np.zeros((1, 1), dtype=np.int64),
                            True,
                        )
                    if last_c < 0:
                        last_c = np.int32(e2)
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int64)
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

    init_rem = np.int64(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1
    depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
    depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
    depth_first[0] = offset
    depth_last[0] = offset

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int64)
    rem_stack = np.zeros(num_nodes + 1, dtype=np.int64)
    lim_stack = np.full(num_nodes + 1, eff_order_2x, dtype=np.int64)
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
                nv_a, ov_a = _add_int64_checked(
                    out_vals[key_idx, i], depth_series[num_nodes, i]
                )
                if ov_a:
                    return out_keys, out_vals, True
                out_vals[key_idx, i] = nv_a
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
                np.int64(cv_shifts[f_idx])
                if f_idx < n_cv_shifts
                else np.int64(max_cv_shift)
            )
            lim_2x = np.int64(order_2x) + sh_k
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

        extra_dim = np.int64(dim2_arr[node_idx, f_idx])
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
            other = -1
            if v == node_idx and u > node_idx:
                other = u
            elif u == node_idx and v > node_idx:
                other = v
            if other != -1:
                f_other = flux_indices[other]
                extra_dim += (
                    (
                        mixing_dim_2x_numba(
                            flux_arr[other, f_other],
                            flux_arr[node_idx, f_idx],
                            w,
                            ranks[other],
                            ri,
                            edge_t[e_idx],
                        )
                        >> half_integer
                    )
                    - pot_hi[e_idx, f_other]
                    - pot_lo[e_idx, f_idx]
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
        max_step_idx = min(series_size - 1, int(offset + lim_2x - rem_next))
        lim_e1 = min(p_last, int(max_step_idx - extra_dim))
        c_first = np.int32(series_size)
        c_last = np.int32(-1)

        for e1 in range(p_first, lim_e1 + 1):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
            for e2 in range(lim_e2 + 1):
                c2 = p_coeffs[e2]
                if c2 != 0:
                    e_final = int(e1 + e2 + extra_dim)
                    if 0 <= e_final < series_size:
                        nv_c, ov_c = _mul_add_int64_checked(
                            curr_s[e_final], c1, c2
                        )
                        if ov_c:
                            return out_keys, out_vals, True
                        curr_s[e_final] = nv_c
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

    return out_keys, out_vals, False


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
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    max_mem_gb: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates unrefined Coulomb branch Hilbert series via partitioned DFS.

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
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        max_mem_gb (float, optional): Maximum memory limit in gigabytes (`0.0`
            disables the cap). Defaults to `0.0`.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(out_keys, out_vals)` mapping
            retained flux indices to their series coefficient arrays.
    """
    cv_shifts_arr = (
        np.empty(0, dtype=np.int64)
        if cv_shifts is None
        else np.asarray(cv_shifts, dtype=np.int64)
    )
    max_nf_p = (
        max(1, dim2_arr.shape[1])
        if (dim2_arr.ndim == 2 and num_nodes > 0)
        else 1
    )
    pot_hi_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_hi is None
        else np.asarray(pot_hi, dtype=np.int64)
    )
    pot_lo_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_lo is None
        else np.asarray(pot_lo, dtype=np.int64)
    )
    dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
    edge_t_64 = np.asarray(edge_t, dtype=np.int64)
    _check_dfs_memory_budget(
        max_mem_gb,
        num_nodes,
        order_2x,
        offset,
        num_fluxes,
        flux_arr,
        dim2_64,
        coeff_arr,
        pot_hi_arr,
        pot_lo_arr,
        is_branch=True,
        is_refined=False,
        keep_node_flux=keep_node_flux,
        max_cv_shift=max_cv_shift,
        num_cpus=1,
    )
    ok, ov, overflow = _dfs_numba_branch_core(
        num_nodes,
        order_2x,
        ranks,
        num_fluxes,
        flux_arr,
        dim2_64,
        coeff_arr,
        edge_u,
        edge_v,
        edge_w,
        edge_t_64,
        offset,
        half_integer,
        keep_node_flux,
        max_cv_shift,
        cv_shifts_arr,
        pot_hi_arr,
        pot_lo_arr,
    )
    if overflow:
        res_fb = _dfs_bigint_fallback(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t_64,
            offset,
            half_integer,
            is_branch=True,
            is_refined=False,
            keep_node_flux=keep_node_flux,
            max_cv_shift=max_cv_shift,
            cv_shifts=cv_shifts_arr,
            pot_hi=pot_hi_arr,
            pot_lo=pot_lo_arr,
            max_mem_gb=max_mem_gb,
        )
        assert isinstance(res_fb, tuple)
        return res_fb
    return ok, ov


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
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Core JIT engine for parallel unrefined DFS branch evaluation.

    Args:
        num_nodes (int): Number of gauge nodes in the branch.
        order_2x (int): Maximum expansion degree in `2*Delta` units.
        ranks (np.ndarray): Flux tuple lengths per node.
        num_fluxes (np.ndarray): Dominant Weyl-chamber flux counts per node.
        flux_arr (np.ndarray): 3D array of flux rows.
        dim2_arr (np.ndarray): 2D array of local `2*Delta` dimensions.
        coeff_arr (np.ndarray): 3D array of Casimir series coefficients.
        edge_u (np.ndarray): Edge source node indices.
        edge_v (np.ndarray): Edge target node indices.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed 64-bit edge charge/type descriptors.
        offset (int): Negative-dimension series array offset.
        half_integer (int): Nonzero when fluxes are stored doubled (`2*m`).
        keep_node_flux (int): Index of the retained cut-vertex node.
        max_cv_shift (int): Maximum cut-vertex negative local dimension shift.
        cv_shifts (np.ndarray): Per-flux cut-vertex local dimension shifts.
        num_cpus (int): Number of worker threads.
        pot_hi (np.ndarray): Precomputed higher-endpoint root potentials.
        pot_lo (np.ndarray): Precomputed lower-endpoint root potentials.

    Returns:
        tuple[np.ndarray, np.ndarray, bool]: Active cut-vertex flux indices,
        series matrix, and `int64` overflow flag.
    """
    lim61 = np.int64(1) << np.int64(61)
    if keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    eff_order_2x = order_2x + max_cv_shift
    coeff_width = coeff_arr.shape[2]
    if num_nodes == 0:
        s0 = max(eff_order_2x + offset + 201, coeff_width)
        ok = np.zeros(1, dtype=np.int64)
        ov = np.zeros((1, s0), dtype=np.int64)
        ov[0, offset] = 1
        return ok, ov, False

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
        pot_hi,
        pot_lo,
    )

    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
        for f_i in range(nf_i):
            d2_i = np.int64(dim2_arr[i, f_i])
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                c_v = coeff_arr[i, f_i, e2]
                if c_v != 0:
                    if c_v >= lim61 or c_v <= -lim61:
                        return (
                            np.zeros(1, dtype=np.int64),
                            np.zeros((1, 1), dtype=np.int64),
                            True,
                        )
                    if last_c < 0:
                        last_c = np.int32(e2)
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int64)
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
        return out_keys, np.zeros((kf_size, series_size), dtype=np.int64), False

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

    init_rem = np.int64(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]
    n_cv_shifts = len(cv_shifts)

    worker_vals = np.zeros((num_workers, kf_size, series_size), dtype=np.int64)
    worker_ov = np.zeros(num_workers, dtype=np.int8)

    for w_id in prange(num_workers):
        loc_vals = worker_vals[w_id]
        depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
        depth_series[0, offset] = 1
        depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
        depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
        depth_first[0] = offset
        depth_last[0] = offset
        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int64)
        rem_stack = np.zeros(num_nodes + 1, dtype=np.int64)
        lim_stack = np.full(num_nodes + 1, eff_order_2x, dtype=np.int64)
        rem_stack[0] = init_rem
        top_f = np.zeros(3, dtype=np.int32)

        for task_idx in range(w_id, total_tasks, num_workers):
            if worker_ov[w_id] != 0:
                break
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
                        np.int64(cv_shifts[f_idx])
                        if f_idx < n_cv_shifts
                        else np.int64(max_cv_shift)
                    )
                    lim_2x = np.int64(order_2x) + sh_k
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

                extra_dim = np.int64(dim2_arr[node_idx, f_idx])
                ri = ranks[node_idx]
                for e_idx in range(len(edge_u)):
                    u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                    other = -1
                    if v == node_idx and u > node_idx:
                        other = u
                    elif u == node_idx and v > node_idx:
                        other = v
                    if other != -1:
                        f_other = flux_indices[other]
                        extra_dim += (
                            (
                                mixing_dim_2x_numba(
                                    flux_arr[other, f_other],
                                    flux_arr[node_idx, f_idx],
                                    w,
                                    ranks[other],
                                    ri,
                                    edge_t[e_idx],
                                )
                                >> half_integer
                            )
                            - pot_hi[e_idx, f_other]
                            - pot_lo[e_idx, f_idx]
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
                max_step_idx = min(
                    series_size - 1, int(offset + lim_2x - rem_next)
                )
                lim_e1 = min(p_last, int(max_step_idx - extra_dim))
                c_first = np.int32(series_size)
                c_last = np.int32(-1)
                for e1 in range(p_first, lim_e1 + 1):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
                    for e2 in range(lim_e2 + 1):
                        c2 = p_coeffs[e2]
                        if c2 != 0:
                            e_final = int(e1 + e2 + extra_dim)
                            if 0 <= e_final < series_size:
                                nv_t, ov_t = _mul_add_int64_checked(
                                    curr_s[e_final], c1, c2
                                )
                                if ov_t:
                                    worker_ov[w_id] = 1
                                    ok_top = False
                                    break
                                curr_s[e_final] = nv_t
                                if e_final < c_first:
                                    c_first = np.int32(e_final)
                                if e_final > c_last:
                                    c_last = np.int32(e_final)
                    if worker_ov[w_id] != 0:
                        break
                if worker_ov[w_id] != 0:
                    break
                depth_first[s_top + 1] = c_first
                depth_last[s_top + 1] = c_last
                if c_first > c_last:
                    ok_top = False
                    break

            if not ok_top or worker_ov[w_id] != 0:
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
                            nv_l, ov_l = _add_int64_checked(
                                loc_vals[key_idx, i],
                                depth_series[num_nodes, i],
                            )
                            if ov_l:
                                worker_ov[w_id] = 1
                                break
                            loc_vals[key_idx, i] = nv_l
                        if worker_ov[w_id] != 0:
                            break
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
                            np.int64(cv_shifts[f_idx])
                            if f_idx < n_cv_shifts
                            else np.int64(max_cv_shift)
                        )
                        lim_2x = np.int64(order_2x) + sh_k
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
                    extra_dim = np.int64(dim2_arr[node_idx, f_idx])
                    ri = ranks[node_idx]
                    for e_idx in range(len(edge_u)):
                        u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                        other = -1
                        if v == node_idx and u > node_idx:
                            other = u
                        elif u == node_idx and v > node_idx:
                            other = v
                        if other != -1:
                            f_other = flux_indices[other]
                            extra_dim += (
                                (
                                    mixing_dim_2x_numba(
                                        flux_arr[other, f_other],
                                        flux_arr[node_idx, f_idx],
                                        w,
                                        ranks[other],
                                        ri,
                                        edge_t[e_idx],
                                    )
                                    >> half_integer
                                )
                                - pot_hi[e_idx, f_other]
                                - pot_lo[e_idx, f_idx]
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
                        series_size - 1, int(offset + lim_2x - rem_next)
                    )
                    lim_e1 = min(p_last, int(max_step_idx - extra_dim))
                    c_first = np.int32(series_size)
                    c_last = np.int32(-1)
                    for e1 in range(p_first, lim_e1 + 1):
                        c1 = prev_s[e1]
                        if c1 == 0:
                            continue
                        lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
                        for e2 in range(lim_e2 + 1):
                            c2 = p_coeffs[e2]
                            if c2 != 0:
                                e_final = int(e1 + e2 + extra_dim)
                                if 0 <= e_final < series_size:
                                    nv_s, ov_s = _mul_add_int64_checked(
                                        curr_s[e_final], c1, c2
                                    )
                                    if ov_s:
                                        worker_ov[w_id] = 1
                                        break
                                    curr_s[e_final] = nv_s
                                    if e_final < c_first:
                                        c_first = np.int32(e_final)
                                    if e_final > c_last:
                                        c_last = np.int32(e_final)
                        if worker_ov[w_id] != 0:
                            break
                    if worker_ov[w_id] != 0:
                        break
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
                    nv_l, ov_l = _add_int64_checked(
                        loc_vals[key_idx, i], depth_series[num_nodes, i]
                    )
                    if ov_l:
                        worker_ov[w_id] = 1
                        break
                    loc_vals[key_idx, i] = nv_l

    for w_id in range(num_workers):
        if worker_ov[w_id] != 0:
            return out_keys, np.zeros((1, 1), dtype=np.int64), True

    out_vals = np.zeros((kf_size, series_size), dtype=np.int64)
    for k in range(kf_size):
        for w_id in range(num_workers):
            for i in range(series_size):
                nv_r, ov_r = _add_int64_checked(
                    out_vals[k, i], worker_vals[w_id, k, i]
                )
                if ov_r:
                    return out_keys, out_vals, True
                out_vals[k, i] = nv_r
    return out_keys, out_vals, False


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
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    max_mem_gb: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates unrefined Coulomb branch Hilbert series via parallel DFS.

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
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        max_mem_gb (float, optional): Maximum memory limit in gigabytes (`0.0`
            disables the cap). Defaults to `0.0`.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(out_keys, out_vals)` mapping
            retained flux indices to their series coefficient arrays.
    """
    with _configure_numba_threads(num_cpus) as eff_cpus:
        cv_shifts_arr = (
            np.empty(0, dtype=np.int64)
            if cv_shifts is None
            else np.asarray(cv_shifts, dtype=np.int64)
        )
        max_nf_p = (
            max(1, dim2_arr.shape[1])
            if (dim2_arr.ndim == 2 and num_nodes > 0)
            else 1
        )
        pot_hi_arr = (
            np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
            if pot_hi is None
            else np.asarray(pot_hi, dtype=np.int64)
        )
        pot_lo_arr = (
            np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
            if pot_lo is None
            else np.asarray(pot_lo, dtype=np.int64)
        )
        dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
        edge_t_64 = np.asarray(edge_t, dtype=np.int64)
        _check_dfs_memory_budget(
            max_mem_gb,
            num_nodes,
            order_2x,
            offset,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            pot_hi_arr,
            pot_lo_arr,
            is_branch=True,
            is_refined=False,
            keep_node_flux=keep_node_flux,
            max_cv_shift=max_cv_shift,
            num_cpus=eff_cpus,
        )
        ok, ov, overflow = _dfs_parallel_numba_branch_core(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t_64,
            offset,
            half_integer,
            keep_node_flux,
            max_cv_shift,
            cv_shifts_arr,
            eff_cpus,
            pot_hi_arr,
            pot_lo_arr,
        )
        if overflow:
            res_fb = _dfs_bigint_fallback(
                num_nodes,
                order_2x,
                ranks,
                num_fluxes,
                flux_arr,
                dim2_64,
                coeff_arr,
                edge_u,
                edge_v,
                edge_w,
                edge_t_64,
                offset,
                half_integer,
                is_branch=True,
                is_refined=False,
                keep_node_flux=keep_node_flux,
                max_cv_shift=max_cv_shift,
                cv_shifts=cv_shifts_arr,
                pot_hi=pot_hi_arr,
                pot_lo=pot_lo_arr,
                max_mem_gb=max_mem_gb,
            )
            assert isinstance(res_fb, tuple)
            return res_fb
        return ok, ov


@njit(cache=True)
def _dfs_numba_core(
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
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Core JIT engine for single-threaded unrefined DFS evaluation.

    Args:
        num_nodes (int): Number of gauge nodes.
        order_2x (int): Maximum expansion degree in `2*Delta` units.
        ranks (np.ndarray): Flux tuple lengths per node.
        num_fluxes (np.ndarray): Dominant Weyl-chamber flux counts per node.
        flux_arr (np.ndarray): 3D array of flux rows.
        dim2_arr (np.ndarray): 2D array of local `2*Delta` dimensions.
        coeff_arr (np.ndarray): 3D array of Casimir series coefficients.
        edge_u (np.ndarray): Edge source node indices.
        edge_v (np.ndarray): Edge target node indices.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed 64-bit edge charge/type descriptors.
        offset (int): Unused series offset parameter.
        half_integer (int): Nonzero when fluxes are stored doubled (`2*m`).
        pot_hi (np.ndarray): Precomputed higher-endpoint root potentials.
        pot_lo (np.ndarray): Precomputed lower-endpoint root potentials.

    Returns:
        tuple[np.ndarray, bool]: Series array and `int64` overflow flag.
    """
    lim61 = np.int64(1) << np.int64(61)
    total_res = np.zeros(order_2x + 1, dtype=np.int64)
    if num_nodes == 0:
        total_res[0] = 1
        return total_res, False

    empty_shifts = np.empty(0, dtype=np.int64)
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
        pot_hi,
        pot_lo,
    )

    coeff_width = coeff_arr.shape[2]
    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
        for f_i in range(nf_i):
            d2_i = np.int64(dim2_arr[i, f_i])
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                c_v = coeff_arr[i, f_i, e2]
                if c_v != 0:
                    if c_v >= lim61 or c_v <= -lim61:
                        return total_res, True
                    if last_c < 0:
                        last_c = np.int32(e2)
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int64)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(order_2x + offset - int(min_rem_d2[0]) + 1)

    init_rem = np.int64(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1
    depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
    depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
    depth_first[0] = offset
    depth_last[0] = offset

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int64)
    rem_stack = np.zeros(num_nodes + 1, dtype=np.int64)
    rem_stack[0] = init_rem
    step = 0
    f_idx = 0

    while True:
        if step == num_nodes:
            for i in range(order_2x + 1):
                nv_a, ov_a = _add_int64_checked(
                    total_res[i], depth_series[num_nodes, i + offset]
                )
                if ov_a:
                    return total_res, True
                total_res[i] = nv_a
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

        extra_dim = np.int64(dim2_arr[node_idx, f_idx])
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
            other = -1
            if v == node_idx and u > node_idx:
                other = u
            elif u == node_idx and v > node_idx:
                other = v
            if other != -1:
                f_other = flux_indices[other]
                extra_dim += (
                    (
                        mixing_dim_2x_numba(
                            flux_arr[other, f_other],
                            flux_arr[node_idx, f_idx],
                            w,
                            ranks[other],
                            ri,
                            edge_t[e_idx],
                        )
                        >> half_integer
                    )
                    - pot_hi[e_idx, f_other]
                    - pot_lo[e_idx, f_idx]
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
        max_step_idx = min(series_size - 1, int(offset + order_2x - rem_next))
        lim_e1 = min(p_last, int(max_step_idx - extra_dim))
        c_first = np.int32(series_size)
        c_last = np.int32(-1)

        for e1 in range(p_first, lim_e1 + 1):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
            for e2 in range(lim_e2 + 1):
                c2 = p_coeffs[e2]
                if c2 != 0:
                    e_final = int(e1 + e2 + extra_dim)
                    if 0 <= e_final < series_size:
                        nv_c, ov_c = _mul_add_int64_checked(
                            curr_s[e_final], c1, c2
                        )
                        if ov_c:
                            return total_res, True
                        curr_s[e_final] = nv_c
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
    return total_res, False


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
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    max_mem_gb: float = 0.0,
) -> np.ndarray:
    """Evaluates unrefined Coulomb branch Hilbert series via DFS.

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
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        max_mem_gb (float, optional): Maximum memory limit in gigabytes (`0.0`
            disables the cap). Defaults to `0.0`.

    Returns:
        np.ndarray: Unrefined series coefficients up to `order_2x`.
    """
    max_nf_p = (
        max(1, dim2_arr.shape[1])
        if (dim2_arr.ndim == 2 and num_nodes > 0)
        else 1
    )
    pot_hi_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_hi is None
        else np.asarray(pot_hi, dtype=np.int64)
    )
    pot_lo_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_lo is None
        else np.asarray(pot_lo, dtype=np.int64)
    )
    dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
    edge_t_64 = np.asarray(edge_t, dtype=np.int64)
    _check_dfs_memory_budget(
        max_mem_gb,
        num_nodes,
        order_2x,
        offset,
        num_fluxes,
        flux_arr,
        dim2_64,
        coeff_arr,
        pot_hi_arr,
        pot_lo_arr,
        is_branch=False,
        is_refined=False,
        num_cpus=1,
    )
    res, overflow = _dfs_numba_core(
        num_nodes,
        order_2x,
        ranks,
        num_fluxes,
        flux_arr,
        dim2_64,
        coeff_arr,
        edge_u,
        edge_v,
        edge_w,
        edge_t_64,
        offset,
        half_integer,
        pot_hi_arr,
        pot_lo_arr,
    )
    if overflow:
        res_fb = _dfs_bigint_fallback(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t_64,
            offset,
            half_integer,
            is_branch=False,
            is_refined=False,
            pot_hi=pot_hi_arr,
            pot_lo=pot_lo_arr,
            max_mem_gb=max_mem_gb,
        )
        assert isinstance(res_fb, np.ndarray)
        return res_fb
    return res


@njit(parallel=True, cache=True)
def _dfs_parallel_numba_core(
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
    num_cpus: int,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Core JIT engine for parallel unrefined DFS evaluation.

    Args:
        num_nodes (int): Number of gauge nodes.
        order_2x (int): Maximum expansion degree in `2*Delta` units.
        ranks (np.ndarray): Flux tuple lengths per node.
        num_fluxes (np.ndarray): Dominant Weyl-chamber flux counts per node.
        flux_arr (np.ndarray): 3D array of flux rows.
        dim2_arr (np.ndarray): 2D array of local `2*Delta` dimensions.
        coeff_arr (np.ndarray): 3D array of Casimir series coefficients.
        edge_u (np.ndarray): Edge source node indices.
        edge_v (np.ndarray): Edge target node indices.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed 64-bit edge charge/type descriptors.
        offset (int): Unused series offset parameter.
        half_integer (int): Nonzero when fluxes are stored doubled (`2*m`).
        num_cpus (int): Number of worker threads.
        pot_hi (np.ndarray): Precomputed higher-endpoint root potentials.
        pot_lo (np.ndarray): Precomputed lower-endpoint root potentials.

    Returns:
        tuple[np.ndarray, bool]: Series array and `int64` overflow flag.
    """
    lim61 = np.int64(1) << np.int64(61)
    if num_nodes == 0:
        res0 = np.zeros(order_2x + 1, dtype=np.int64)
        res0[0] = 1
        return res0, False

    empty_shifts = np.empty(0, dtype=np.int64)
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
        pot_hi,
        pot_lo,
    )

    coeff_width = coeff_arr.shape[2]
    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
        for f_i in range(nf_i):
            d2_i = np.int64(dim2_arr[i, f_i])
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                c_v = coeff_arr[i, f_i, e2]
                if c_v != 0:
                    if c_v >= lim61 or c_v <= -lim61:
                        return np.zeros(order_2x + 1, dtype=np.int64), True
                    if last_c < 0:
                        last_c = np.int32(e2)
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int64)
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
        return np.zeros(order_2x + 1, dtype=np.int64), False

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

    init_rem = np.int64(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]

    worker_res = np.zeros((num_workers, order_2x + 1), dtype=np.int64)
    worker_ov = np.zeros(num_workers, dtype=np.int8)

    for w_id in prange(num_workers):
        branch_res_buffer = worker_res[w_id]
        depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
        depth_series[0, offset] = 1
        depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
        depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
        depth_first[0] = offset
        depth_last[0] = offset

        flux_indices = np.zeros(num_nodes, dtype=np.int32)
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int64)
        rem_stack = np.zeros(num_nodes + 1, dtype=np.int64)
        rem_stack[0] = init_rem
        top_f = np.zeros(3, dtype=np.int32)

        for task_idx in range(w_id, total_tasks, num_workers):
            if worker_ov[w_id] != 0:
                break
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

                extra_dim = np.int64(dim2_arr[node_idx, f_idx])
                ri = ranks[node_idx]
                for e_idx in range(len(edge_u)):
                    u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                    other = -1
                    if v == node_idx and u > node_idx:
                        other = u
                    elif u == node_idx and v > node_idx:
                        other = v
                    if other != -1:
                        f_other = flux_indices[other]
                        extra_dim += (
                            (
                                mixing_dim_2x_numba(
                                    flux_arr[other, f_other],
                                    flux_arr[node_idx, f_idx],
                                    w,
                                    ranks[other],
                                    ri,
                                    edge_t[e_idx],
                                )
                                >> half_integer
                            )
                            - pot_hi[e_idx, f_other]
                            - pot_lo[e_idx, f_idx]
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
                    series_size - 1, int(offset + order_2x - rem_next)
                )
                lim_e1 = min(p_last, int(max_step_idx - extra_dim))
                c_first = np.int32(series_size)
                c_last = np.int32(-1)
                for e1 in range(p_first, lim_e1 + 1):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
                    for e2 in range(lim_e2 + 1):
                        c2 = p_coeffs[e2]
                        if c2 != 0:
                            e_final = int(e1 + e2 + extra_dim)
                            if 0 <= e_final < series_size:
                                nv_t, ov_t = _mul_add_int64_checked(
                                    curr_s[e_final], c1, c2
                                )
                                if ov_t:
                                    worker_ov[w_id] = 1
                                    ok_top = False
                                    break
                                curr_s[e_final] = nv_t
                                if e_final < c_first:
                                    c_first = np.int32(e_final)
                                if e_final > c_last:
                                    c_last = np.int32(e_final)
                    if worker_ov[w_id] != 0:
                        break
                if worker_ov[w_id] != 0:
                    break
                depth_first[s_top + 1] = c_first
                depth_last[s_top + 1] = c_last
                if c_first > c_last:
                    ok_top = False
                    break

            if not ok_top or worker_ov[w_id] != 0:
                continue

            if top_levels < num_nodes:
                step = top_levels
                f_idx = np.int32(0)
                while True:
                    if step == num_nodes:
                        for i in range(order_2x + 1):
                            nv_b, ov_b = _add_int64_checked(
                                branch_res_buffer[i],
                                depth_series[num_nodes, i + offset],
                            )
                            if ov_b:
                                worker_ov[w_id] = 1
                                break
                            branch_res_buffer[i] = nv_b
                        if worker_ov[w_id] != 0:
                            break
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
                    extra_dim = np.int64(dim2_arr[node_idx, f_idx])
                    ri = ranks[node_idx]
                    for e_idx in range(len(edge_u)):
                        u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                        other = -1
                        if v == node_idx and u > node_idx:
                            other = u
                        elif u == node_idx and v > node_idx:
                            other = v
                        if other != -1:
                            f_other = flux_indices[other]
                            extra_dim += (
                                (
                                    mixing_dim_2x_numba(
                                        flux_arr[other, f_other],
                                        flux_arr[node_idx, f_idx],
                                        w,
                                        ranks[other],
                                        ri,
                                        edge_t[e_idx],
                                    )
                                    >> half_integer
                                )
                                - pot_hi[e_idx, f_other]
                                - pot_lo[e_idx, f_idx]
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
                        int(offset + order_2x - rem_next),
                    )
                    lim_e1 = min(p_last, int(max_step_idx - extra_dim))
                    c_first = np.int32(series_size)
                    c_last = np.int32(-1)
                    for e1 in range(p_first, lim_e1 + 1):
                        c1 = prev_s[e1]
                        if c1 == 0:
                            continue
                        lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
                        for e2 in range(lim_e2 + 1):
                            c2 = p_coeffs[e2]
                            if c2 != 0:
                                e_final = int(e1 + e2 + extra_dim)
                                if 0 <= e_final < series_size:
                                    nv_s, ov_s = _mul_add_int64_checked(
                                        curr_s[e_final], c1, c2
                                    )
                                    if ov_s:
                                        worker_ov[w_id] = 1
                                        break
                                    curr_s[e_final] = nv_s
                                    if e_final < c_first:
                                        c_first = np.int32(e_final)
                                    if e_final > c_last:
                                        c_last = np.int32(e_final)
                        if worker_ov[w_id] != 0:
                            break
                    if worker_ov[w_id] != 0:
                        break
                    depth_first[step + 1] = c_first
                    depth_last[step + 1] = c_last
                    if c_first > c_last:
                        f_idx += 1
                        continue
                    step += 1
                    f_idx = 0
            else:
                for i in range(order_2x + 1):
                    nv_b, ov_b = _add_int64_checked(
                        branch_res_buffer[i],
                        depth_series[num_nodes, i + offset],
                    )
                    if ov_b:
                        worker_ov[w_id] = 1
                        break
                    branch_res_buffer[i] = nv_b

    for w_id in range(num_workers):
        if worker_ov[w_id] != 0:
            return np.zeros(order_2x + 1, dtype=np.int64), True

    total_res_all = np.zeros(order_2x + 1, dtype=np.int64)
    for w_id in range(num_workers):
        for i in range(order_2x + 1):
            nv_r, ov_r = _add_int64_checked(
                total_res_all[i], worker_res[w_id, i]
            )
            if ov_r:
                return total_res_all, True
            total_res_all[i] = nv_r
    return total_res_all, False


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
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    max_mem_gb: float = 0.0,
) -> np.ndarray:
    """Evaluates unrefined Coulomb branch Hilbert series via parallel DFS.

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
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        max_mem_gb (float, optional): Maximum memory limit in gigabytes (`0.0`
            disables the cap). Defaults to `0.0`.

    Returns:
        np.ndarray: Unrefined series coefficients up to `order_2x`.
    """
    with _configure_numba_threads(num_cpus) as eff_cpus:
        max_nf_p = (
            max(1, dim2_arr.shape[1])
            if (dim2_arr.ndim == 2 and num_nodes > 0)
            else 1
        )
        pot_hi_arr = (
            np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
            if pot_hi is None
            else np.asarray(pot_hi, dtype=np.int64)
        )
        pot_lo_arr = (
            np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
            if pot_lo is None
            else np.asarray(pot_lo, dtype=np.int64)
        )
        dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
        edge_t_64 = np.asarray(edge_t, dtype=np.int64)
        _check_dfs_memory_budget(
            max_mem_gb,
            num_nodes,
            order_2x,
            offset,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            pot_hi_arr,
            pot_lo_arr,
            is_branch=False,
            is_refined=False,
            num_cpus=eff_cpus,
        )
        res, overflow = _dfs_parallel_numba_core(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t_64,
            offset,
            half_integer,
            eff_cpus,
            pot_hi_arr,
            pot_lo_arr,
        )
        if overflow:
            res_fb = _dfs_bigint_fallback(
                num_nodes,
                order_2x,
                ranks,
                num_fluxes,
                flux_arr,
                dim2_64,
                coeff_arr,
                edge_u,
                edge_v,
                edge_w,
                edge_t_64,
                offset,
                half_integer,
                is_branch=False,
                is_refined=False,
                pot_hi=pot_hi_arr,
                pot_lo=pot_lo_arr,
                max_mem_gb=max_mem_gb,
            )
            assert isinstance(res_fb, np.ndarray)
            return res_fb
        return res


@njit(cache=True)
def _dfs_refined_numba_core(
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
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    rem_hard_bytes: np.int64,
) -> tuple[Dict, int]:
    """Core JIT engine for single-threaded refined DFS evaluation.

    Args:
        num_nodes (int): Number of gauge nodes.
        order_2x (int): Maximum expansion degree in `2*Delta` units.
        ranks (np.ndarray): Flux tuple lengths per node.
        num_fluxes (np.ndarray): Dominant Weyl-chamber flux counts per node.
        flux_arr (np.ndarray): 3D array of flux rows.
        dim2_arr (np.ndarray): 2D array of local `2*Delta` dimensions.
        coeff_arr (np.ndarray): 3D array of Casimir series coefficients.
        edge_u (np.ndarray): Edge source node indices.
        edge_v (np.ndarray): Edge target node indices.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed 64-bit edge charge/type descriptors.
        offset (int): Unused series offset parameter.
        weight_shifts (np.ndarray): Bit shifts per node for packed fugacities.
        weight_offsets (np.ndarray): Non-negative net-flux offsets per node.
        half_integer (int): Nonzero when fluxes are stored doubled (`2*m`).
        pot_hi (np.ndarray): Precomputed higher-endpoint root potentials.
        pot_lo (np.ndarray): Precomputed lower-endpoint root potentials.
        rem_hard_bytes (np.int64): Remaining byte budget for dictionary entries
            (`-1` disables the cap).

    Returns:
        tuple[Dict, int]: Numba typed dictionary of series arrays and status
        flag (`0` ok, `1` `int64` overflow, `2` memory cap exceeded).
    """
    lim61 = np.int64(1) << np.int64(61)
    total_res = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    if num_nodes == 0:
        res0 = np.zeros(order_2x + 1, dtype=np.int64)
        res0[0] = 1
        total_res[np.int64(0)] = res0
        return total_res, 0

    empty_shifts = np.empty(0, dtype=np.int64)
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
        pot_hi,
        pot_lo,
    )

    coeff_width = coeff_arr.shape[2]
    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
        for f_i in range(nf_i):
            d2_i = np.int64(dim2_arr[i, f_i])
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                c_v = coeff_arr[i, f_i, e2]
                if c_v != 0:
                    if c_v >= lim61 or c_v <= -lim61:
                        return total_res, 1
                    if last_c < 0:
                        last_c = np.int32(e2)
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int64)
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
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int64)
    rem_stack = np.zeros(num_nodes + 1, dtype=np.int64)
    init_rem = np.int64(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]
    rem_stack[0] = init_rem
    step = 0
    f_idx = 0
    entry_bytes = np.int64((order_2x + 1) * 8 + 48)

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
                    if (
                        rem_hard_bytes > 0
                        and np.int64(len(total_res) + 1) * entry_bytes
                        > rem_hard_bytes
                    ):
                        return total_res, 2
                    total_res[packed_w] = np.zeros(order_2x + 1, dtype=np.int64)

                target = total_res[packed_w]
                for i in range(order_2x + 1):
                    nv_a, ov_a = _add_int64_checked(
                        target[i], depth_series[num_nodes, i + offset]
                    )
                    if ov_a:
                        return total_res, 1
                    target[i] = nv_a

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

        extra_dim = np.int64(dim2_arr[node_idx, f_idx])
        ri = ranks[node_idx]
        for e_idx in range(len(edge_u)):
            u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
            other = -1
            if v == node_idx and u > node_idx:
                other = u
            elif u == node_idx and v > node_idx:
                other = v
            if other != -1:
                f_other = flux_indices[other]
                extra_dim += (
                    (
                        mixing_dim_2x_numba(
                            flux_arr[other, f_other],
                            flux_arr[node_idx, f_idx],
                            w,
                            ranks[other],
                            ri,
                            edge_t[e_idx],
                        )
                        >> half_integer
                    )
                    - pot_hi[e_idx, f_other]
                    - pot_lo[e_idx, f_idx]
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
            int(offset + order_2x - rem_next),
        )
        lim_e1 = min(p_last, int(max_step_idx - extra_dim))
        c_first = np.int32(series_size)
        c_last = np.int32(-1)

        for e1 in range(p_first, lim_e1 + 1):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
            for e2 in range(lim_e2 + 1):
                c2 = p_coeffs[e2]
                if c2 != 0:
                    e_final = int(e1 + e2 + extra_dim)
                    if 0 <= e_final < series_size:
                        nv_c, ov_c = _mul_add_int64_checked(
                            curr_s[e_final], c1, c2
                        )
                        if ov_c:
                            return total_res, 1
                        curr_s[e_final] = nv_c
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
    return total_res, 0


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
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    max_mem_gb: float = 0.0,
) -> Dict | dict[int, np.ndarray]:
    """Evaluates refined Coulomb branch Hilbert series via Depth First Search.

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
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        max_mem_gb (float, optional): Maximum memory limit in gigabytes (`0.0`
            disables the cap). Defaults to `0.0`.

    Returns:
        Dict | dict[int, np.ndarray]: Mapping from packed topological weight
            keys to series coefficient arrays.

    Raises:
        MemoryError: If `max_mem_gb > 0` and DFS buffers or refined dictionary
            entries exceed the configured memory limit.
    """
    max_nf_p = (
        max(1, dim2_arr.shape[1])
        if (dim2_arr.ndim == 2 and num_nodes > 0)
        else 1
    )
    pot_hi_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_hi is None
        else np.asarray(pot_hi, dtype=np.int64)
    )
    pot_lo_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_lo is None
        else np.asarray(pot_lo, dtype=np.int64)
    )
    dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
    edge_t_64 = np.asarray(edge_t, dtype=np.int64)
    rem_b = _check_dfs_memory_budget(
        max_mem_gb,
        num_nodes,
        order_2x,
        offset,
        num_fluxes,
        flux_arr,
        dim2_64,
        coeff_arr,
        pot_hi_arr,
        pot_lo_arr,
        is_branch=False,
        is_refined=True,
        num_cpus=1,
    )
    res, status = _dfs_refined_numba_core(
        num_nodes,
        order_2x,
        ranks,
        num_fluxes,
        flux_arr,
        dim2_64,
        coeff_arr,
        edge_u,
        edge_v,
        edge_w,
        edge_t_64,
        offset,
        weight_shifts,
        weight_offsets,
        half_integer,
        pot_hi_arr,
        pot_lo_arr,
        np.int64(rem_b),
    )
    if status == 2:
        raise MemoryError("DFS buffers exceeded memory limit")
    if status == 1:
        res_fb = _dfs_bigint_fallback(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t_64,
            offset,
            half_integer,
            is_branch=False,
            is_refined=True,
            weight_shifts=weight_shifts,
            weight_offsets=weight_offsets,
            pot_hi=pot_hi_arr,
            pot_lo=pot_lo_arr,
            max_mem_gb=max_mem_gb,
        )
        assert isinstance(res_fb, dict)
        return res_fb
    return res


@njit(parallel=True, cache=True)
def _dfs_parallel_refined_numba_core(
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
    num_cpus: int,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    rem_hard_bytes: np.int64,
) -> tuple[Dict, int]:
    """Core JIT engine for parallel refined DFS evaluation.

    Args:
        num_nodes (int): Number of gauge nodes.
        order_2x (int): Maximum expansion degree in `2*Delta` units.
        ranks (np.ndarray): Flux tuple lengths per node.
        num_fluxes (np.ndarray): Dominant Weyl-chamber flux counts per node.
        flux_arr (np.ndarray): 3D array of flux rows.
        dim2_arr (np.ndarray): 2D array of local `2*Delta` dimensions.
        coeff_arr (np.ndarray): 3D array of Casimir series coefficients.
        edge_u (np.ndarray): Edge source node indices.
        edge_v (np.ndarray): Edge target node indices.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed 64-bit edge charge/type descriptors.
        offset (int): Unused series offset parameter.
        weight_shifts (np.ndarray): Bit shifts per node for packed fugacities.
        weight_offsets (np.ndarray): Non-negative net-flux offsets per node.
        half_integer (int): Nonzero when fluxes are stored doubled (`2*m`).
        num_cpus (int): Number of worker threads.
        pot_hi (np.ndarray): Precomputed higher-endpoint root potentials.
        pot_lo (np.ndarray): Precomputed lower-endpoint root potentials.
        rem_hard_bytes (np.int64): Remaining byte budget for dictionary entries
            (`-1` disables the cap).

    Returns:
        tuple[Dict, int]: Numba typed dictionary of series arrays and status
        flag (`0` ok, `1` `int64` overflow, `2` memory cap exceeded).
    """
    lim61 = np.int64(1) << np.int64(61)
    final_res = Dict.empty(key_type=types.int64, value_type=types.int64[:])
    if num_nodes == 0:
        res0 = np.zeros(order_2x + 1, dtype=np.int64)
        res0[0] = 1
        final_res[np.int64(0)] = res0
        return final_res, 0

    empty_shifts = np.empty(0, dtype=np.int64)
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
        pot_hi,
        pot_lo,
    )

    coeff_width = coeff_arr.shape[2]
    max_nf = dim2_arr.shape[1]
    coeff_last_nz = np.full((num_nodes, max_nf), -1, dtype=np.int32)
    node_min_d2 = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
        for f_i in range(nf_i):
            d2_i = np.int64(dim2_arr[i, f_i])
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                c_v = coeff_arr[i, f_i, e2]
                if c_v != 0:
                    if c_v >= lim61 or c_v <= -lim61:
                        return final_res, 1
                    if last_c < 0:
                        last_c = np.int32(e2)
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int64)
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
        return final_res, 0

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

    init_rem = np.int64(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]

    per_worker_results = List()
    for _ in range(num_workers):
        per_worker_results.append(
            Dict.empty(key_type=types.int64, value_type=types.int64[:])
        )
    worker_ov = np.zeros(num_workers, dtype=np.int8)

    entry_bytes_p = np.int64((order_2x + 1) * 8 + 48)
    worker_lim = (
        max(np.int64(1), rem_hard_bytes // np.int64(num_workers))
        if rem_hard_bytes > 0
        else np.int64(-1)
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
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int64)
        rem_stack = np.zeros(num_nodes + 1, dtype=np.int64)
        rem_stack[0] = init_rem
        top_f = np.zeros(3, dtype=np.int32)

        for task_idx in range(w_id, total_tasks, num_workers):
            if worker_ov[w_id] != 0:
                break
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

                extra_dim = np.int64(dim2_arr[node_idx, f_idx])
                ri = ranks[node_idx]
                for e_idx in range(len(edge_u)):
                    u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                    other = -1
                    if v == node_idx and u > node_idx:
                        other = u
                    elif u == node_idx and v > node_idx:
                        other = v
                    if other != -1:
                        f_other = flux_indices[other]
                        extra_dim += (
                            (
                                mixing_dim_2x_numba(
                                    flux_arr[other, f_other],
                                    flux_arr[node_idx, f_idx],
                                    w,
                                    ranks[other],
                                    ri,
                                    edge_t[e_idx],
                                )
                                >> half_integer
                            )
                            - pot_hi[e_idx, f_other]
                            - pot_lo[e_idx, f_idx]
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
                    series_size - 1, int(offset + order_2x - rem_next)
                )
                lim_e1 = min(p_last, int(max_step_idx - extra_dim))
                c_first = np.int32(series_size)
                c_last = np.int32(-1)
                for e1 in range(p_first, lim_e1 + 1):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
                    for e2 in range(lim_e2 + 1):
                        c2 = p_coeffs[e2]
                        if c2 != 0:
                            e_final = int(e1 + e2 + extra_dim)
                            if 0 <= e_final < series_size:
                                nv_t, ov_t = _mul_add_int64_checked(
                                    curr_s[e_final], c1, c2
                                )
                                if ov_t:
                                    worker_ov[w_id] = 1
                                    ok_top = False
                                    break
                                curr_s[e_final] = nv_t
                                if e_final < c_first:
                                    c_first = np.int32(e_final)
                                if e_final > c_last:
                                    c_last = np.int32(e_final)
                    if worker_ov[w_id] != 0:
                        break
                if worker_ov[w_id] != 0:
                    break
                depth_first[s_top + 1] = c_first
                depth_last[s_top + 1] = c_last
                if c_first > c_last:
                    ok_top = False
                    break

            if not ok_top or worker_ov[w_id] != 0:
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
                                if (
                                    worker_lim > 0
                                    and np.int64(len(local_total_res) + 1)
                                    * entry_bytes_p
                                    > worker_lim
                                ):
                                    worker_ov[w_id] = 2
                                    break
                                local_total_res[packed_w] = np.zeros(
                                    order_2x + 1, dtype=np.int64
                                )
                            target = local_total_res[packed_w]
                            for i in range(order_2x + 1):
                                nv_l, ov_l = _add_int64_checked(
                                    target[i],
                                    depth_series[num_nodes, i + offset],
                                )
                                if ov_l:
                                    worker_ov[w_id] = 1
                                    break
                                target[i] = nv_l
                        if worker_ov[w_id] != 0:
                            break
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

                    extra_dim = np.int64(dim2_arr[node_idx, f_idx])
                    ri = ranks[node_idx]
                    for e_idx in range(len(edge_u)):
                        u, v, w = edge_u[e_idx], edge_v[e_idx], edge_w[e_idx]
                        other = -1
                        if v == node_idx and u > node_idx:
                            other = u
                        elif u == node_idx and v > node_idx:
                            other = v
                        if other != -1:
                            f_other = flux_indices[other]
                            extra_dim += (
                                (
                                    mixing_dim_2x_numba(
                                        flux_arr[other, f_other],
                                        flux_arr[node_idx, f_idx],
                                        w,
                                        ranks[other],
                                        ri,
                                        edge_t[e_idx],
                                    )
                                    >> half_integer
                                )
                                - pot_hi[e_idx, f_other]
                                - pot_lo[e_idx, f_idx]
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
                        int(offset + order_2x - rem_next),
                    )
                    lim_e1 = min(p_last, int(max_step_idx - extra_dim))
                    c_first = np.int32(series_size)
                    c_last = np.int32(-1)
                    for e1 in range(p_first, lim_e1 + 1):
                        c1 = prev_s[e1]
                        if c1 == 0:
                            continue
                        lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
                        for e2 in range(lim_e2 + 1):
                            c2 = p_coeffs[e2]
                            if c2 != 0:
                                e_final = int(e1 + e2 + extra_dim)
                                if 0 <= e_final < series_size:
                                    nv_s, ov_s = _mul_add_int64_checked(
                                        curr_s[e_final], c1, c2
                                    )
                                    if ov_s:
                                        worker_ov[w_id] = 1
                                        break
                                    curr_s[e_final] = nv_s
                                    if e_final < c_first:
                                        c_first = np.int32(e_final)
                                    if e_final > c_last:
                                        c_last = np.int32(e_final)
                        if worker_ov[w_id] != 0:
                            break
                    if worker_ov[w_id] != 0:
                        break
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
                        if (
                            worker_lim > 0
                            and np.int64(len(local_total_res) + 1)
                            * entry_bytes_p
                            > worker_lim
                        ):
                            worker_ov[w_id] = 2
                            continue
                        local_total_res[packed_w] = np.zeros(
                            order_2x + 1, dtype=np.int64
                        )
                    target = local_total_res[packed_w]
                    for i in range(order_2x + 1):
                        nv_l, ov_l = _add_int64_checked(
                            target[i], depth_series[num_nodes, i + offset]
                        )
                        if ov_l:
                            worker_ov[w_id] = 1
                            break
                        target[i] = nv_l

    for w_id in range(num_workers):
        if worker_ov[w_id] == 2:
            return final_res, 2
    for w_id in range(num_workers):
        if worker_ov[w_id] != 0:
            return final_res, 1

    for w_id in range(num_workers):
        local_res = per_worker_results[np.int64(w_id)]
        for w_key, series in local_res.items():
            if w_key not in final_res:
                if (
                    rem_hard_bytes > 0
                    and np.int64(len(final_res) + 1) * entry_bytes_p
                    > rem_hard_bytes
                ):
                    return final_res, 2
                final_res[w_key] = np.copy(series)
            else:
                dst_s = final_res[w_key]
                for i in range(order_2x + 1):
                    nv_m, ov_m = _add_int64_checked(dst_s[i], series[i])
                    if ov_m:
                        return final_res, 1
                    dst_s[i] = nv_m
        local_res.clear()
    return final_res, 0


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
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    max_mem_gb: float = 0.0,
) -> Dict | dict[int, np.ndarray]:
    """Evaluates refined Coulomb branch Hilbert series via parallelized DFS.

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
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        max_mem_gb (float, optional): Maximum memory limit in gigabytes (`0.0`
            disables the cap). Defaults to `0.0`.

    Returns:
        Dict | dict[int, np.ndarray]: Mapping from packed topological weight
            keys to series coefficient arrays.

    Raises:
        MemoryError: If `max_mem_gb > 0` and DFS buffers or refined dictionary
            entries exceed the configured memory limit.
    """
    with _configure_numba_threads(num_cpus) as eff_cpus:
        max_nf_p = (
            max(1, dim2_arr.shape[1])
            if (dim2_arr.ndim == 2 and num_nodes > 0)
            else 1
        )
        pot_hi_arr = (
            np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
            if pot_hi is None
            else np.asarray(pot_hi, dtype=np.int64)
        )
        pot_lo_arr = (
            np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
            if pot_lo is None
            else np.asarray(pot_lo, dtype=np.int64)
        )
        dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
        edge_t_64 = np.asarray(edge_t, dtype=np.int64)
        rem_b = _check_dfs_memory_budget(
            max_mem_gb,
            num_nodes,
            order_2x,
            offset,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            pot_hi_arr,
            pot_lo_arr,
            is_branch=False,
            is_refined=True,
            num_cpus=eff_cpus,
        )
        res, status = _dfs_parallel_refined_numba_core(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t_64,
            offset,
            weight_shifts,
            weight_offsets,
            half_integer,
            eff_cpus,
            pot_hi_arr,
            pot_lo_arr,
            np.int64(rem_b),
        )
        if status == 2:
            raise MemoryError("DFS buffers exceeded memory limit")
        if status == 1:
            res_fb = _dfs_bigint_fallback(
                num_nodes,
                order_2x,
                ranks,
                num_fluxes,
                flux_arr,
                dim2_64,
                coeff_arr,
                edge_u,
                edge_v,
                edge_w,
                edge_t_64,
                offset,
                half_integer,
                is_branch=False,
                is_refined=True,
                weight_shifts=weight_shifts,
                weight_offsets=weight_offsets,
                pot_hi=pot_hi_arr,
                pot_lo=pot_lo_arr,
                max_mem_gb=max_mem_gb,
            )
            assert isinstance(res_fb, dict)
            return res_fb
        return res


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
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    rem_hard_bytes: np.int64,
) -> tuple[Dict, int]:
    """Core JIT engine for single-threaded refined DFS branch evaluation.

    Args:
        num_nodes (int): Number of gauge nodes in the branch.
        order_2x (int): Maximum expansion degree in `2*Delta` units.
        ranks (np.ndarray): Flux tuple lengths per node.
        num_fluxes (np.ndarray): Dominant Weyl-chamber flux counts per node.
        flux_arr (np.ndarray): 3D array of flux rows.
        dim2_arr (np.ndarray): 2D array of local `2*Delta` dimensions.
        coeff_arr (np.ndarray): 3D array of Casimir series coefficients.
        edge_u (np.ndarray): Edge source node indices.
        edge_v (np.ndarray): Edge target node indices.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed 64-bit edge charge/type descriptors.
        offset (int): Negative-dimension series array offset.
        weight_shifts (np.ndarray): Bit shifts per node for packed fugacities.
        weight_offsets (np.ndarray): Non-negative net-flux offsets per node.
        half_integer (int): Nonzero when fluxes are stored doubled (`2*m`).
        keep_node_flux (int): Index of the retained cut-vertex node.
        max_cv_shift (int): Maximum cut-vertex negative local dimension shift.
        cv_shifts (np.ndarray): Per-flux cut-vertex local dimension shifts.
        pot_hi (np.ndarray): Precomputed higher-endpoint root potentials.
        pot_lo (np.ndarray): Precomputed lower-endpoint root potentials.
        rem_hard_bytes (np.int64): Remaining byte cap for `total_res`, or `-1`.

    Returns:
        tuple[Dict, int]: Numba typed dictionary of 2D branch series arrays
        and status (`0` ok, `1` overflow, `2` memory limit).
    """
    lim61 = np.int64(1) << np.int64(61)
    total_res = Dict.empty(key_type=types.int64, value_type=types.int64[:, :])
    if num_nodes == 0:
        return total_res, 0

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
        pot_hi,
        pot_lo,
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
    node_min_d2 = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
        for f_i in range(nf_i):
            d2_i = np.int64(dim2_arr[i, f_i])
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                c_v = coeff_arr[i, f_i, e2]
                if c_v != 0:
                    if c_v >= lim61 or c_v <= -lim61:
                        return total_res, 1
                    if last_c < 0:
                        last_c = np.int32(e2)
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int64)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(eff_order_2x + offset - int(min_rem_d2[0]) + 1)

    depth_series = np.zeros((num_nodes + 1, series_size), dtype=np.int64)
    depth_series[0, offset] = 1
    depth_first = np.full(num_nodes + 1, series_size, dtype=np.int32)
    depth_last = np.full(num_nodes + 1, -1, dtype=np.int32)
    depth_first[0] = offset
    depth_last[0] = offset

    flux_indices = np.zeros(num_nodes, dtype=np.int32)
    dim_stack = np.zeros(num_nodes + 1, dtype=np.int64)
    rem_stack = np.zeros(num_nodes + 1, dtype=np.int64)
    init_rem = np.int64(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]
    rem_stack[0] = init_rem
    cur_eff_order = np.int64(eff_order_2x)
    step = 0
    f_idx = 0
    entry_bytes_b = np.int64(kf_size * out_size * 8 + 48)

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
                    if (
                        rem_hard_bytes > 0
                        and np.int64(len(total_res) + 1) * entry_bytes_b
                        > rem_hard_bytes
                    ):
                        return total_res, 2
                    total_res[packed_w] = np.zeros(
                        (kf_size, out_size), dtype=np.int64
                    )

                target = total_res[packed_w]
                for i in range(lim_out):
                    nv_a, ov_a = _add_int64_checked(
                        target[key_idx, i],
                        depth_series[num_nodes, i + offset],
                    )
                    if ov_a:
                        return total_res, 1
                    target[key_idx, i] = nv_a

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
                cur_eff_order = np.int64(order_2x) + np.int64(cv_shifts[f_idx])
            else:
                cur_eff_order = np.int64(eff_order_2x)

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

        extra_dim = np.int64(dim2_arr[node_idx, f_idx])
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
                f_other = flux_indices[other]
                extra_dim += (
                    (
                        mixing_dim_2x_numba(
                            flux_arr[other, f_other],
                            flux_arr[node_idx, f_idx],
                            w,
                            ranks[other],
                            ri,
                            e_tt,
                        )
                        >> half_integer
                    )
                    - pot_hi[e_idx, f_other]
                    - pot_lo[e_idx, f_idx]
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
            int(offset + cur_eff_order - rem_next),
        )
        lim_e1 = min(p_last, int(max_step_idx - extra_dim))
        c_first = np.int32(series_size)
        c_last = np.int32(-1)

        for e1 in range(p_first, lim_e1 + 1):
            c1 = prev_s[e1]
            if c1 == 0:
                continue
            lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
            for e2 in range(lim_e2 + 1):
                c2 = p_coeffs[e2]
                if c2 != 0:
                    e_final = int(e1 + e2 + extra_dim)
                    if 0 <= e_final < series_size:
                        nv_c, ov_c = _mul_add_int64_checked(
                            curr_s[e_final], c1, c2
                        )
                        if ov_c:
                            return total_res, 1
                        curr_s[e_final] = nv_c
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
    return total_res, 0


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
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    max_mem_gb: float = 0.0,
) -> Dict | dict[int, np.ndarray]:
    """Evaluates refined Coulomb branch Hilbert series via partitioned DFS.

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
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        max_mem_gb (float, optional): Maximum memory limit in gigabytes (`0.0`
            disables the cap). Defaults to `0.0`.

    Returns:
        Dict | dict[int, np.ndarray]: Mapping from packed topological weight
            keys to 2D arrays indexed by `(cut_flux_idx, t_power)`.

    Raises:
        MemoryError: If `max_mem_gb > 0` and DFS buffers or refined dictionary
            entries exceed the configured memory limit.
    """
    cv_shifts_arr = (
        np.empty(0, dtype=np.int64)
        if cv_shifts is None
        else np.asarray(cv_shifts, dtype=np.int64)
    )
    max_nf_p = (
        max(1, dim2_arr.shape[1])
        if (dim2_arr.ndim == 2 and num_nodes > 0)
        else 1
    )
    pot_hi_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_hi is None
        else np.asarray(pot_hi, dtype=np.int64)
    )
    pot_lo_arr = (
        np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
        if pot_lo is None
        else np.asarray(pot_lo, dtype=np.int64)
    )
    dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
    edge_t_64 = np.asarray(edge_t, dtype=np.int64)
    rem_b = _check_dfs_memory_budget(
        max_mem_gb,
        num_nodes,
        order_2x,
        offset,
        num_fluxes,
        flux_arr,
        dim2_64,
        coeff_arr,
        pot_hi_arr,
        pot_lo_arr,
        is_branch=True,
        is_refined=True,
        keep_node_flux=keep_node_flux,
        max_cv_shift=max_cv_shift,
        num_cpus=1,
    )
    res, status = _dfs_refined_numba_branch_core(
        num_nodes,
        order_2x,
        ranks,
        num_fluxes,
        flux_arr,
        dim2_64,
        coeff_arr,
        edge_u,
        edge_v,
        edge_w,
        edge_t_64,
        offset,
        weight_shifts,
        weight_offsets,
        half_integer,
        keep_node_flux,
        max_cv_shift,
        cv_shifts_arr,
        pot_hi_arr,
        pot_lo_arr,
        np.int64(rem_b),
    )
    if status == 2:
        raise MemoryError("DFS buffers exceeded memory limit")
    if status == 1:
        res_fb = _dfs_bigint_fallback(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t_64,
            offset,
            half_integer,
            is_branch=True,
            is_refined=True,
            keep_node_flux=keep_node_flux,
            max_cv_shift=max_cv_shift,
            cv_shifts=cv_shifts_arr,
            weight_shifts=weight_shifts,
            weight_offsets=weight_offsets,
            pot_hi=pot_hi_arr,
            pot_lo=pot_lo_arr,
            max_mem_gb=max_mem_gb,
        )
        assert isinstance(res_fb, dict)
        return res_fb
    return res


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
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    rem_hard_bytes: np.int64,
) -> tuple[Dict, int]:
    """Core JIT engine for parallel refined DFS branch evaluation.

    Args:
        num_nodes (int): Number of gauge nodes in the branch.
        order_2x (int): Maximum expansion degree in `2*Delta` units.
        ranks (np.ndarray): Flux tuple lengths per node.
        num_fluxes (np.ndarray): Dominant Weyl-chamber flux counts per node.
        flux_arr (np.ndarray): 3D array of flux rows.
        dim2_arr (np.ndarray): 2D array of local `2*Delta` dimensions.
        coeff_arr (np.ndarray): 3D array of Casimir series coefficients.
        edge_u (np.ndarray): Edge source node indices.
        edge_v (np.ndarray): Edge target node indices.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed 64-bit edge charge/type descriptors.
        offset (int): Negative-dimension series array offset.
        weight_shifts (np.ndarray): Bit shifts per node for packed fugacities.
        weight_offsets (np.ndarray): Non-negative net-flux offsets per node.
        half_integer (int): Nonzero when fluxes are stored doubled (`2*m`).
        keep_node_flux (int): Index of the retained cut-vertex node.
        max_cv_shift (int): Maximum cut-vertex negative local dimension shift.
        num_cpus (int): Number of worker threads.
        cv_shifts (np.ndarray): Per-flux cut-vertex local dimension shifts.
        pot_hi (np.ndarray): Precomputed higher-endpoint root potentials.
        pot_lo (np.ndarray): Precomputed lower-endpoint root potentials.
        rem_hard_bytes (np.int64): Remaining byte cap for `merged_res`, or
            `-1`.

    Returns:
        tuple[Dict, int]: Numba typed dictionary of 2D branch series arrays
        and status (`0` ok, `1` overflow, `2` memory limit).
    """
    lim61 = np.int64(1) << np.int64(61)
    merged_res = Dict.empty(key_type=types.int64, value_type=types.int64[:, :])
    if num_nodes == 0:
        return merged_res, 0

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
        pot_hi,
        pot_lo,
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
    node_min_d2 = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
        for f_i in range(nf_i):
            d2_i = np.int64(dim2_arr[i, f_i])
            if d2_i < min_d:
                min_d = d2_i
            mt = min_tot[i, f_i]
            if mt > order_2x:
                coeff_last_nz[i, f_i] = -1
                continue
            max_c_idx = min(int(order_2x - mt), coeff_width - 1)
            last_c = np.int32(-1)
            for e2 in range(max_c_idx, -1, -1):
                c_v = coeff_arr[i, f_i, e2]
                if c_v != 0:
                    if c_v >= lim61 or c_v <= -lim61:
                        return merged_res, 1
                    if last_c < 0:
                        last_c = np.int32(e2)
            coeff_last_nz[i, f_i] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.zeros(num_nodes + 1, dtype=np.int64)
    for i in range(num_nodes - 1, -1, -1):
        min_rem_d2[i] = min_rem_d2[i + 1] + node_min_d2[i]

    series_size = np.int64(eff_order_2x + offset - int(min_rem_d2[0]) + 1)

    node0 = num_nodes - 1
    valid_f0 = np.empty(num_fluxes[node0], dtype=np.int32)
    n0_fluxes = np.int64(0)
    for f0_cand in range(num_fluxes[node0]):
        if coeff_last_nz[node0, f0_cand] >= 0:
            valid_f0[n0_fluxes] = f0_cand
            n0_fluxes += 1

    if n0_fluxes == 0:
        return merged_res, 0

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

    init_rem = np.int64(0)
    for i in range(num_peeled, num_nodes):
        init_rem += core_node_min[i]

    per_worker_results = List()
    for _ in range(num_workers):
        per_worker_results.append(
            Dict.empty(key_type=types.int64, value_type=types.int64[:, :])
        )
    worker_ov = np.zeros(num_workers, dtype=np.int8)

    entry_bytes_pb = np.int64(kf_size * out_size * 8 + 48)
    worker_lim_b = (
        max(np.int64(1), rem_hard_bytes // np.int64(num_workers))
        if rem_hard_bytes > 0
        else np.int64(-1)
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
        dim_stack = np.zeros(num_nodes + 1, dtype=np.int64)
        rem_stack = np.zeros(num_nodes + 1, dtype=np.int64)
        rem_stack[0] = init_rem
        top_f = np.zeros(3, dtype=np.int32)
        cur_eff_order = np.int64(eff_order_2x)

        for task_idx in range(w_id, total_tasks, num_workers):
            if worker_ov[w_id] != 0:
                break
            idx0 = np.int32(task_idx // n12_fluxes)
            rem_12 = task_idx % n12_fluxes
            top_f[0] = valid_f0[idx0]
            top_f[1] = np.int32(rem_12 // n2_fluxes)
            top_f[2] = np.int32(rem_12 % n2_fluxes)
            cur_eff_order = np.int64(eff_order_2x)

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
                        cur_eff_order = np.int64(order_2x) + np.int64(
                            cv_shifts[f_idx]
                        )
                    else:
                        cur_eff_order = np.int64(eff_order_2x)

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

                extra_dim = np.int64(dim2_arr[node_idx, f_idx])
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
                        f_other = flux_indices[other]
                        extra_dim += (
                            (
                                mixing_dim_2x_numba(
                                    flux_arr[other, f_other],
                                    flux_arr[node_idx, f_idx],
                                    w,
                                    ranks[other],
                                    ri,
                                    e_tt,
                                )
                                >> half_integer
                            )
                            - pot_hi[e_idx, f_other]
                            - pot_lo[e_idx, f_idx]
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
                    series_size - 1, int(offset + cur_eff_order - rem_next)
                )
                lim_e1 = min(p_last, int(max_step_idx - extra_dim))
                c_first = np.int32(series_size)
                c_last = np.int32(-1)
                for e1 in range(p_first, lim_e1 + 1):
                    c1 = prev_s[e1]
                    if c1 == 0:
                        continue
                    lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
                    for e2 in range(lim_e2 + 1):
                        c2 = p_coeffs[e2]
                        if c2 != 0:
                            e_final = int(e1 + e2 + extra_dim)
                            if 0 <= e_final < series_size:
                                nv_t, ov_t = _mul_add_int64_checked(
                                    curr_s[e_final], c1, c2
                                )
                                if ov_t:
                                    worker_ov[w_id] = 1
                                    ok_top = False
                                    break
                                curr_s[e_final] = nv_t
                                if e_final < c_first:
                                    c_first = np.int32(e_final)
                                if e_final > c_last:
                                    c_last = np.int32(e_final)
                    if worker_ov[w_id] != 0:
                        break
                if worker_ov[w_id] != 0:
                    break
                depth_first[s_top + 1] = c_first
                depth_last[s_top + 1] = c_last
                if c_first > c_last:
                    ok_top = False
                    break

            if not ok_top or worker_ov[w_id] != 0:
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
                                if (
                                    worker_lim_b > 0
                                    and np.int64(len(local_total_res) + 1)
                                    * entry_bytes_pb
                                    > worker_lim_b
                                ):
                                    worker_ov[w_id] = 2
                                    break
                                local_total_res[packed_w] = np.zeros(
                                    (kf_size, out_size), dtype=np.int64
                                )
                            target = local_total_res[packed_w]
                            for i in range(lim_out):
                                nv_l, ov_l = _add_int64_checked(
                                    target[key_idx, i],
                                    depth_series[num_nodes, i + offset],
                                )
                                if ov_l:
                                    worker_ov[w_id] = 1
                                    break
                                target[key_idx, i] = nv_l
                        if worker_ov[w_id] != 0:
                            break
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
                            cur_eff_order = np.int64(order_2x) + np.int64(
                                cv_shifts[f_idx]
                            )
                        else:
                            cur_eff_order = np.int64(eff_order_2x)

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

                    extra_dim = np.int64(dim2_arr[node_idx, f_idx])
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
                            f_other = flux_indices[other]
                            extra_dim += (
                                (
                                    mixing_dim_2x_numba(
                                        flux_arr[other, f_other],
                                        flux_arr[node_idx, f_idx],
                                        w,
                                        ranks[other],
                                        ri,
                                        e_tt,
                                    )
                                    >> half_integer
                                )
                                - pot_hi[e_idx, f_other]
                                - pot_lo[e_idx, f_idx]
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
                        int(offset + cur_eff_order - rem_next),
                    )
                    lim_e1 = min(p_last, int(max_step_idx - extra_dim))
                    c_first = np.int32(series_size)
                    c_last = np.int32(-1)
                    for e1 in range(p_first, lim_e1 + 1):
                        c1 = prev_s[e1]
                        if c1 == 0:
                            continue
                        lim_e2 = min(last_c, int(max_step_idx - extra_dim - e1))
                        for e2 in range(lim_e2 + 1):
                            c2 = p_coeffs[e2]
                            if c2 != 0:
                                e_final = int(e1 + e2 + extra_dim)
                                if 0 <= e_final < series_size:
                                    nv_s, ov_s = _mul_add_int64_checked(
                                        curr_s[e_final], c1, c2
                                    )
                                    if ov_s:
                                        worker_ov[w_id] = 1
                                        break
                                    curr_s[e_final] = nv_s
                                    if e_final < c_first:
                                        c_first = np.int32(e_final)
                                    if e_final > c_last:
                                        c_last = np.int32(e_final)
                        if worker_ov[w_id] != 0:
                            break
                    if worker_ov[w_id] != 0:
                        break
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
                        if (
                            worker_lim_b > 0
                            and np.int64(len(local_total_res) + 1)
                            * entry_bytes_pb
                            > worker_lim_b
                        ):
                            worker_ov[w_id] = 2
                            continue
                        local_total_res[packed_w] = np.zeros(
                            (kf_size, out_size), dtype=np.int64
                        )
                    target = local_total_res[packed_w]
                    for i in range(lim_out):
                        nv_l, ov_l = _add_int64_checked(
                            target[key_idx, i],
                            depth_series[num_nodes, i + offset],
                        )
                        if ov_l:
                            worker_ov[w_id] = 1
                            break
                        target[key_idx, i] = nv_l

    for w_id in range(num_workers):
        if worker_ov[w_id] == 2:
            return merged_res, 2
    for w_id in range(num_workers):
        if worker_ov[w_id] != 0:
            return merged_res, 1

    for w_id in range(num_workers):
        task_res = per_worker_results[np.int64(w_id)]
        for k, v in task_res.items():
            if k not in merged_res:
                if (
                    rem_hard_bytes > 0
                    and np.int64(len(merged_res) + 1) * entry_bytes_pb
                    > rem_hard_bytes
                ):
                    return merged_res, 2
                merged_res[k] = np.copy(v)
            else:
                target = merged_res[k]
                for i in range(kf_size):
                    for j in range(out_size):
                        nv_m, ov_m = _add_int64_checked(target[i, j], v[i, j])
                        if ov_m:
                            return merged_res, 1
                        target[i, j] = nv_m
        task_res.clear()
    return merged_res, 0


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
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    max_mem_gb: float = 0.0,
) -> Dict | dict[int, np.ndarray]:
    """Evaluates refined Coulomb branch Hilbert series via parallel DFS.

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
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        max_mem_gb (float, optional): Maximum memory limit in gigabytes (`0.0`
            disables the cap). Defaults to `0.0`.

    Returns:
        Dict | dict[int, np.ndarray]: Mapping from packed topological weight
            keys to 2D arrays indexed by `(cut_flux_idx, t_power)`.

    Raises:
        MemoryError: If `max_mem_gb > 0` and DFS buffers or refined dictionary
            entries exceed the configured memory limit.
    """
    with _configure_numba_threads(num_cpus) as eff_cpus:
        cv_shifts_arr = (
            np.empty(0, dtype=np.int64)
            if cv_shifts is None
            else np.asarray(cv_shifts, dtype=np.int64)
        )
        max_nf_p = (
            max(1, dim2_arr.shape[1])
            if (dim2_arr.ndim == 2 and num_nodes > 0)
            else 1
        )
        pot_hi_arr = (
            np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
            if pot_hi is None
            else np.asarray(pot_hi, dtype=np.int64)
        )
        pot_lo_arr = (
            np.zeros((len(edge_u), max_nf_p), dtype=np.int64)
            if pot_lo is None
            else np.asarray(pot_lo, dtype=np.int64)
        )
        dim2_64 = np.asarray(dim2_arr, dtype=np.int64)
        edge_t_64 = np.asarray(edge_t, dtype=np.int64)
        rem_b = _check_dfs_memory_budget(
            max_mem_gb,
            num_nodes,
            order_2x,
            offset,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            pot_hi_arr,
            pot_lo_arr,
            is_branch=True,
            is_refined=True,
            keep_node_flux=keep_node_flux,
            max_cv_shift=max_cv_shift,
            num_cpus=eff_cpus,
        )
        res, status = _dfs_parallel_refined_numba_branch_core(
            num_nodes,
            order_2x,
            ranks,
            num_fluxes,
            flux_arr,
            dim2_64,
            coeff_arr,
            edge_u,
            edge_v,
            edge_w,
            edge_t_64,
            offset,
            weight_shifts,
            weight_offsets,
            half_integer,
            keep_node_flux,
            max_cv_shift,
            eff_cpus,
            cv_shifts_arr,
            pot_hi_arr,
            pot_lo_arr,
            np.int64(rem_b),
        )
        if status == 2:
            raise MemoryError("DFS buffers exceeded memory limit")
        if status == 1:
            res_fb = _dfs_bigint_fallback(
                num_nodes,
                order_2x,
                ranks,
                num_fluxes,
                flux_arr,
                dim2_64,
                coeff_arr,
                edge_u,
                edge_v,
                edge_w,
                edge_t_64,
                offset,
                half_integer,
                is_branch=True,
                is_refined=True,
                keep_node_flux=keep_node_flux,
                max_cv_shift=max_cv_shift,
                cv_shifts=cv_shifts_arr,
                weight_shifts=weight_shifts,
                weight_offsets=weight_offsets,
                pot_hi=pot_hi_arr,
                pot_lo=pot_lo_arr,
                max_mem_gb=max_mem_gb,
            )
            assert isinstance(res_fb, dict)
            return res_fb
        return res
