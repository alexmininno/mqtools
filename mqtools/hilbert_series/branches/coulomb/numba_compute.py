"""Numba-accelerated kernels for Coulomb branch magnetic lattice evaluations.

Accelerates conformal dimension calculations and multi-variable polynomial
convolutions over G-monopole flux configurations.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from typing import Any

import numba
import numpy as np

# Numba imports
from numba import njit, prange, types
from numba.typed import Dict, List

from ....utils import _emit_user_warning


# MurmurHash3 64-bit fmix64 mixing constant for open-addressing DP hash tables.
_MURMUR3_C1: int = 0xFF51AFD7ED558CCD

# Out-of-band int64 infinity sentinels: _PEEL_INF_D2 (2^58) marks unreachable or
# pruned 2*Delta states; _EDGE_POT_INF_THR (2^50) detects those sentinels before
# potential shifts; _HELD_KARP_INF_COST (2^60) bounds subset/DFS sentinel costs.
_PEEL_INF_D2: int = 1 << 58
_EDGE_POT_INF_THR: int = 1 << 50
_HELD_KARP_INF_COST: int = 1 << 60

# Extra tail slots appended to branch series buffers beyond eff_order_2x +
# offset so intermediate shifted convolutions never clip before truncation.
_SERIES_TAIL_PAD: int = 201

# Upper cap on (best_present * n_valid) candidate pairs in 1-edge CSR prefilter
# construction before falling back to direct pairwise edge evaluation.
_CSR_MAX_PAIRS: int = 20_000_000

# Minimum work/frontier thresholds amortizing Numba prange launch and merge cost
# in Phase-1 leaf peeling and Phase-2 flat-slab DP steps.
_PEEL_MIN_PARALLEL_WORK: int = 1024
_DP_MIN_PARALLEL_STATES: int = 64
_DP_MIN_PARALLEL_WORK: int = 16_384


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


def _normalize_flux_scale(flux_scale: int | bool) -> int:
    """Normalize `flux_scale` (`bool` `False -> 1, True -> 2`, or `int >= 1`).

    Args:
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            or legacy boolean `is_doubled` flag (`False -> 1`, `True -> 2`).

    Returns:
        int: Validated positive integer flux scale `>= 1`.

    Raises:
        TypeError: If `flux_scale` is neither a `bool` nor an integer.
        ValueError: If `flux_scale` is a non-`bool` integer `< 1`.
    """
    if isinstance(flux_scale, bool):
        return 2 if flux_scale else 1
    if not isinstance(flux_scale, (int, np.integer)):
        raise TypeError(
            "flux_scale must be an int >= 1 or bool, "
            f"got {type(flux_scale).__name__}."
        )
    val = int(flux_scale)
    if val < 1:
        raise ValueError(f"flux_scale must be >= 1, got {val}.")
    return val


def _div_flux_scale_py(val: int, flux_scale: int) -> int:
    """Divide integer `val` by `flux_scale >= 1` using fast shift paths.

    Args:
        val (int): Scaled `2 * flux_scale * Delta` integer value.
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.

    Returns:
        int: Floor quotient `val // flux_scale`.
    """
    if flux_scale <= 1:
        return val
    if flux_scale == 2:
        return val >> 1
    return val // flux_scale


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
    # MurmurHash3 fmix64 avalanche stage dispersing clustered packed flux keys.
    h = np.uint64(k)
    h ^= h >> np.uint64(33)
    h *= np.uint64(_MURMUR3_C1)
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


@njit(inline="always")
def _div_flux_scale_int64(val: np.int64, flux_scale: int) -> np.int64:
    """Divide `val` by `flux_scale >= 1` using fast shift/identity paths.

    Args:
        val (np.int64): Scaled `2 * flux_scale * Delta` integer value.
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.

    Returns:
        np.int64: Floor quotient `val // flux_scale`.
    """
    if flux_scale <= 1:
        return val
    if flux_scale == 2:
        return val >> np.int64(1)
    return val // np.int64(flux_scale)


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
    # 64-bit edge_t bitfield layout:
    #   bits  0..3  : t_mode (0: unitary/NSL, 1: OS, 2: OS+SO(2r+1) hi zero-wt,
    #                 3: OS+SO(2r+1) lo zero-wt, 4: OS+SO(2r+1) both zero-wts)
    #   bits  4..31 : 28-bit unsigned |q_hi| (0 defaults to unit charge 1)
    #   bits 32..59 : 28-bit unsigned |q_lo| (0 defaults to unit charge 1)
    #   bit  60     : sign_flip (1 when q_hi * q_lo < 0, negating q_v)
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


@njit(inline="always")
def _unitary_median_sum_numba(m_row: np.ndarray, r: int) -> np.int64:
    """Compute `sum_{a=0..floor(r/2)-1} (m_sorted[r-1-a] - m_sorted[a])`.

    Provides the exact `min_{y in R} sum_{i=0..r-1} |m_row[i] - y|` lower
    bound for arbitrary (possibly unsorted) integer flux vectors `m_row`.

    Args:
        m_row (np.ndarray): Flux vector slice of length `>= r`.
        r (int): Number of active Cartan components.

    Returns:
        np.int64: Non-negative paired extremal difference sum.
    """
    if r <= 1:
        return np.int64(0)
    buf = np.empty(r, dtype=np.int64)
    for i in range(r):
        v = np.int64(m_row[i])
        j = i - 1
        while j >= 0 and buf[j] > v:
            buf[j + 1] = buf[j]
            j -= 1
        buf[j + 1] = v
    acc = np.int64(0)
    half_r = r >> 1
    for a in range(half_r):
        acc += buf[r - 1 - a] - buf[a]
    return acc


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
    flux_scale: int,
    skip_node: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact layer-cake lower-bound potentials on hypermultiplet edges.

    Decomposes each hypermultiplet edge contribution `(2*Delta_e //
    flux_scale)` into non-negative node potentials `pot_hi[e, f_hi] +
    pot_lo[e, f_lo] <= (2*Delta_e // flux_scale)` that cancel negative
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
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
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
    inf_thr = np.int64(_EDGE_POT_INF_THR)
    shifted_dim2 = dim2_arr.astype(np.int64)
    pot_hi = np.zeros((num_edges, max_nf), dtype=np.int64)
    pot_lo = np.zeros((num_edges, max_nf), dtype=np.int64)

    if num_nodes == 0 or num_edges == 0:
        return shifted_dim2, pot_hi, pot_lo

    f_scale = np.int64(flux_scale)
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
            # Pairwise triangle bound: |q_hi m_a - q_lo m_b| +
            # |q_hi m_a' - q_lo m_b| >= q_hi |m_a - m_a'| (and |a - b| >=
            # ||a| - |b||), splitting 2*Delta_e into pot_hi + pot_lo <=
            # 2*Delta_e to cancel negative vector roots.
            if hi != skip_node:
                denom_hi = np.int64(r_hi) * f_scale
                scale_hi = w * np.int64(r_lo) * q_hi
                use_med_hi = r_hi >= 2 and (r_lo == 1 or lo == skip_node)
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
                    if use_med_hi:
                        p_med = _div_flux_scale_int64(
                            scale_hi * _unitary_median_sum_numba(m_h, r_hi),
                            flux_scale,
                        )
                        if p_med > p_val:
                            p_val = p_med
                    pot_hi[e_idx, f_h] = p_val
                    shifted_dim2[hi, f_h] += p_val
            if lo != skip_node:
                denom_lo = np.int64(r_lo) * f_scale
                scale_lo = w * np.int64(r_hi) * q_lo
                use_med_lo = r_lo >= 2 and (r_hi == 1 or hi == skip_node)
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
                    if use_med_lo:
                        p_med = _div_flux_scale_int64(
                            scale_lo * _unitary_median_sum_numba(m_l, r_lo),
                            flux_scale,
                        )
                        if p_med > p_val:
                            p_val = p_med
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
                denom_hi = n_hi * f_scale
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
                denom_lo = n_lo * f_scale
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
    flux_scale: int,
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
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
        keep_node_flux (int): Retained cut-vertex node index in branch mode.
        is_branch (bool): Whether evaluating a cut-vertex branch.
        max_cv_shift (int): Maximum non-negative `2*Delta` truncation-order
            allowance (`-min_ext_2x >= 0`) compensating for negative conformal
            dimension contributions from complementary branches at the cut
            vertex.
        cv_shifts (np.ndarray): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex.
        pot_hi (np.ndarray): Edge potentials for higher-index endpoints.
        pot_lo (np.ndarray): Edge potentials for lower-index endpoints.

    Returns:
        tuple: 8-tuple `(is_peeled, peel_parent, num_peeled, sub_min,
        edge_sub_min, out_min, min_tot, core_node_min)`.
    """
    max_nf = dim2_arr.shape[1] if num_nodes > 0 else 1
    num_edges = len(edge_u)
    inf_val = np.int64(_PEEL_INF_D2)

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
                        _div_flux_scale_int64(
                            mixing_dim_2x_numba(
                                flux_arr[u, f_u],
                                flux_arr[v, f_v],
                                vu_edge_w[k_e],
                                rank_u,
                                rank_v,
                                vu_edge_t[k_e],
                            ),
                            flux_scale,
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
                        _div_flux_scale_int64(
                            mixing_dim_2x_numba(
                                flux_arr[u, f_u],
                                flux_arr[v, f_v],
                                vu_edge_w[k_e],
                                rank_u,
                                rank_v,
                                vu_edge_t[k_e],
                            ),
                            flux_scale,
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
    # 64-bit slab-bound layout: bit 61 = has_hi (limbs 1..3 active),
    # bits 30..59 = 30-bit first active column tf, bits 0..29 = 30-bit (tl + 1).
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
        return (
            valid_fi,
            fi_bdeg,
            fi_span,
            fi_1limb,
            fi_4limb,
            max_abs,
            True,
        )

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
    return (
        valid_fi,
        fi_bdeg,
        fi_span,
        fi_1limb,
        fi_4limb,
        max_abs,
        False,
    )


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
    flux_scale: int,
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
        flux_scale: Positive integer magnetic flux scale `k >= 1`.

    Returns:
        np.int64: Non-negative potential-shifted hypermultiplet dimension.
    """
    if i_is_hi == 1:
        return np.int64(
            _div_flux_scale_int64(
                mixing_dim_2x_numba(
                    flux_arr[node_i, f_idx],
                    flux_arr[other, f_other],
                    w_e,
                    rank_i,
                    rank_other,
                    t_e,
                ),
                flux_scale,
            )
            - pot_hi[e_id, f_idx]
            - pot_lo[e_id, f_other]
        )
    return np.int64(
        _div_flux_scale_int64(
            mixing_dim_2x_numba(
                flux_arr[other, f_other],
                flux_arr[node_i, f_idx],
                w_e,
                rank_other,
                rank_i,
                t_e,
            ),
            flux_scale,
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
    flux_scale: int,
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
        flux_scale: Positive integer magnetic flux scale `k >= 1`.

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
    # Trace triangle inequality: sum_{a,b} |q_hi m_hi[a] - q_lo m_lo[b]|
    # >= |r_lo * q_hi * sum_a m_hi[a] - r_hi * q_lo * sum_b m_lo[b]|.
    abs_tr = -tr_diff if tr_diff < 0 else tr_diff
    lb = _div_flux_scale_int64(
        np.int64(w_e) * abs_tr, flux_scale
    ) - np.int64(p_sub)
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
    flux_scale: int,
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
        flux_scale: Positive integer magnetic flux scale `k >= 1`.
        wlen: Slab column width per limb.
        max_step_idx_global: Global maximum valid column index after this step.

    Returns:
        tuple: `(use_csr, csr_start, csr_end, csr_iv, csr_de)`.
    """
    n_valid = len(valid_fi)
    # Skip CSR setup on tiny frontiers (< 64 rows) or tiny flux lists (< 8).
    if n_inc < 1 or n_prev < _DP_MIN_PARALLEL_STATES or n_valid < 8:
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

    # Require > 2x frontier row reuse per distinct neighbor flux and cap
    # prefilter candidate work at _CSR_MAX_PAIRS (2e7 pairs).
    if (
        best_k < 0
        or n_prev <= 2 * max(1, best_present)
        or np.int64(best_present) * np.int64(n_valid)
        > np.int64(_CSR_MAX_PAIRS)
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
    # Only run O(1) trace-LB precheck when rank_i * r0 >= 4 (at least U(2)-U(2)
    # or U(1)-U(4)); on smaller ranks direct mixing evaluation is <= 3 terms.
    use_tr_lb = (t0 & np.int64(0xF)) == 0 and rank_i * r0 >= 4

    csr_start = np.zeros(max(1, nf0), dtype=np.int32)
    csr_end = np.zeros(max(1, nf0), dtype=np.int32)
    # Seed dynamic CSR buffer in [256, 65536] entries; doubles on demand below.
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
                    flux_scale,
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
                flux_scale,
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
    flux_scale: int,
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
        max_cv_shift: Maximum non-negative `2*Delta` truncation-order allowance
            (`-min_ext_2x >= 0`) compensating for negative conformal dimension
            contributions from complementary branches at the cut vertex.
        cv_shifts: Per-flux non-negative `2*Delta` truncation-order allowances
            (`-min_ext_2x >= 0`) compensating for negative conformal dimension
            contributions from complementary branches at the cut vertex.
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
        flux_scale: Positive integer magnetic flux scale `k >= 1`.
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
                        flux_scale,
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
                    flux_scale,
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
    flux_scale: int,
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
        max_cv_shift: Maximum non-negative `2*Delta` truncation-order allowance
            (`-min_ext_2x >= 0`) compensating for negative conformal dimension
            contributions from complementary branches at the cut vertex.
        cv_shifts: Per-flux non-negative `2*Delta` truncation-order allowances
            (`-min_ext_2x >= 0`) compensating for negative conformal dimension
            contributions from complementary branches at the cut vertex.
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
        flux_scale: Positive integer magnetic flux scale `k >= 1`.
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
                        flux_scale,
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
                    flux_scale,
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
    flux_scale: int,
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
        flux_scale: Positive integer magnetic flux scale `k >= 1`.
        max_mem_gb: Hard memory limit in gigabytes (`<= 0` if disabled).
        soft_mem_gb: Soft per-worker memory ceiling in gigabytes.
        bits_arr: Bit widths allocated per node in packed DP keys.
        keep_node_flux: Retained cut-vertex node index in branch mode.
        is_branch: Whether evaluating a cut-vertex branch.
        max_cv_shift: Maximum non-negative `2*Delta` truncation-order allowance
            (`-min_ext_2x >= 0`) compensating for negative conformal dimension
            contributions from complementary branches at the cut vertex.
        cv_shifts: Per-flux non-negative `2*Delta` truncation-order allowances
            (`-min_ext_2x >= 0`) compensating for negative conformal dimension
            contributions from complementary branches at the cut vertex.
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
        arr_size_0 = max(eff_order_2x + offset + _SERIES_TAIL_PAD, coeff_width)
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
        flux_scale,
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
        eff_order_2x + offset - int(min_rem_d2[0]) + _SERIES_TAIL_PAD,
        coeff_width,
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
                                _div_flux_scale_int64(
                                    mixing_dim_2x_numba(
                                        flux_arr[u, f_u],
                                        flux_arr[v, f_v],
                                        vu_edge_w[k_e],
                                        rank_u,
                                        rank_v,
                                        vu_edge_t[k_e],
                                    ),
                                    flux_scale,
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
                                _div_flux_scale_int64(
                                    mixing_dim_2x_numba(
                                        flux_arr[u, f_u],
                                        flux_arr[v, f_v],
                                        vu_edge_w[k_e],
                                        rank_u,
                                        rank_v,
                                        vu_edge_t[k_e],
                                    ),
                                    flux_scale,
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
            flux_scale,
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
                flux_scale,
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
                    flux_scale,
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
    flux_scale: int,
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
        flux_scale: Positive integer magnetic flux scale `k >= 1`.
        max_mem_gb: Hard memory limit in gigabytes (`<= 0` if disabled).
        soft_mem_gb: Soft per-worker memory ceiling in gigabytes.
        bits_arr: Bit widths allocated per node in packed DP keys.
        keep_node_flux: Retained cut-vertex node index in branch mode.
        is_branch: Whether evaluating a cut-vertex branch.
        max_cv_shift: Maximum non-negative `2*Delta` truncation-order allowance
            (`-min_ext_2x >= 0`) compensating for negative conformal dimension
            contributions from complementary branches at the cut vertex.
        cv_shifts: Per-flux non-negative `2*Delta` truncation-order allowances
            (`-min_ext_2x >= 0`) compensating for negative conformal dimension
            contributions from complementary branches at the cut vertex.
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
        arr_size_0 = max(eff_order_2x + offset + _SERIES_TAIL_PAD, coeff_width)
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
        flux_scale,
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
        eff_order_2x + offset - int(min_rem_d2[0]) + _SERIES_TAIL_PAD,
        coeff_width,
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

            # Parallelize degree-1 leaf convolution only once active parent *
            # child flux pairs reach _PEEL_MIN_PARALLEL_WORK (1024).
            n_u_workers = (
                min(int(nf_u), max_workers_p1)
                if np.int64(active_nf_loc[u]) * np.int64(n_valid_fv)
                >= _PEEL_MIN_PARALLEL_WORK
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
                                    _div_flux_scale_int64(
                                        mixing_dim_2x_numba(
                                            flux_arr[u, f_u],
                                            flux_arr[v, f_v],
                                            vu_edge_w[k_e],
                                            rank_u,
                                            rank_v,
                                            vu_edge_t[k_e],
                                        ),
                                        flux_scale,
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
                                    _div_flux_scale_int64(
                                        mixing_dim_2x_numba(
                                            flux_arr[u, f_u],
                                            flux_arr[v, f_v],
                                            vu_edge_w[k_e],
                                            rank_u,
                                            rank_v,
                                            vu_edge_t[k_e],
                                        ),
                                        flux_scale,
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
            flux_scale,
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
        # Give each worker >= 32 frontier rows and require >= 16,384 candidate
        # transitions so parallel slab merging outweighs thread-barrier cost.
        n_step_workers = (
            min(int(num_cpus), n_prev // 32)
            if (
                num_cpus > 1
                and n_prev >= _DP_MIN_PARALLEL_STATES
                and est_work >= _DP_MIN_PARALLEL_WORK
            )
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
                    flux_scale,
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
                        flux_scale,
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
                        flux_scale,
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
                        flux_scale,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        max_mem_gb (float): Hard memory limit in gigabytes (`<= 0` disabled).
        soft_mem_gb (float): Soft memory ceiling in gigabytes.
        bits_arr (np.ndarray): Bit widths allocated per node in packed DP keys.
        keep_node_flux (int): Retained cut-vertex node index in branch mode.
        is_branch (bool): Whether evaluating a cut-vertex branch.
        max_cv_shift (int): Maximum non-negative `2*Delta` truncation-order
            allowance (`-min_ext_2x >= 0`) compensating for negative conformal
            dimension contributions from complementary branches at the cut
            vertex.
        cv_shifts (np.ndarray): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex.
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
    f_scale = _normalize_flux_scale(flux_scale)
    if is_branch and keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    eff_order_2x = int(order_2x + max_cv_shift if is_branch else order_2x)
    coeff_width = int(coeff_arr.shape[2])
    num_edges = len(edge_u)

    if num_nodes == 0:
        if is_branch:
            s0 = max(eff_order_2x + offset + _SERIES_TAIL_PAD, coeff_width)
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
        f_scale,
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
    arr_size = max(
        eff_order_2x + offset - min_rem0 + _SERIES_TAIL_PAD, coeff_width
    )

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
                            _div_flux_scale_py(
                                _mixing_dim_2x_py(
                                    flux_arr[u, f_u],
                                    flux_arr[v, f_v],
                                    w_e,
                                    rank_u,
                                    rank_v,
                                    t_e,
                                ),
                                f_scale,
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
                            _div_flux_scale_py(
                                _mixing_dim_2x_py(
                                    flux_arr[node_i, f_idx],
                                    flux_arr[other, f_other],
                                    w_e,
                                    rank_i,
                                    r_o,
                                    t_e,
                                ),
                                f_scale,
                            )
                            - int(pot_hi[e_id, f_idx])
                            - int(pot_lo[e_id, f_other])
                        )
                    else:
                        edim = (
                            _div_flux_scale_py(
                                _mixing_dim_2x_py(
                                    flux_arr[other, f_other],
                                    flux_arr[node_i, f_idx],
                                    w_e,
                                    r_o,
                                    rank_i,
                                    t_e,
                                ),
                                f_scale,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        is_branch (bool, optional): Cut-vertex branch mode. Defaults to `False`.
        is_refined (bool, optional): Topological refinement mode. Defaults to
            `False`.
        keep_node_flux (int, optional): Cut-vertex node index. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum non-negative `2*Delta`
            truncation-order allowance (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `0`.
        cv_shifts (np.ndarray | None, optional): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `None`.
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
    f_scale = _normalize_flux_scale(flux_scale)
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
            s0 = max(eff_order_2x + offset + _SERIES_TAIL_PAD, coeff_width)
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
        f_scale,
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
        series_size = max(
            eff_order_2x + offset - min_rem0 + _SERIES_TAIL_PAD, coeff_width
        )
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

    dfs_order_py: list[int] = []
    n_core_py = num_nodes - int(num_peeled)
    if n_core_py > 0:
        act_cnt_py = [
            sum(1 for x in coeff_last_nz[i] if x >= 0) for i in range(num_nodes)
        ]
        deg_core_py = [0] * num_nodes
        for e_idx in range(len(edge_u)):
            ue = int(edge_u[e_idx])
            ve = int(edge_v[e_idx])
            if (
                ue != ve
                and int(edge_w[e_idx]) > 0
                and ue >= int(num_peeled)
                and ve >= int(num_peeled)
            ):
                deg_core_py[ue] += 1
                deg_core_py[ve] += 1
        placed_py = [False] * num_nodes
        for s_py in range(n_core_py):
            if (
                s_py == 0
                and is_branch
                and int(num_peeled) <= keep_node_flux < num_nodes
            ):
                best_u = keep_node_flux
            elif s_py == 0:
                best_u = min(
                    range(int(num_peeled), num_nodes),
                    key=lambda u: (
                        act_cnt_py[u],
                        -int(core_node_min[u]),
                        -deg_core_py[u],
                        -u,
                    ),
                )
            else:
                best_u = -1
                best_key: tuple[int, int, int, int, int] | None = None
                for u in range(int(num_peeled), num_nodes):
                    if placed_py[u]:
                        continue
                    b_deg = 0
                    for e_idx in range(len(edge_u)):
                        ue = int(edge_u[e_idx])
                        ve = int(edge_v[e_idx])
                        if int(edge_w[e_idx]) <= 0 or ue == ve:
                            continue
                        if (ue == u and placed_py[ve]) or (
                            ve == u and placed_py[ue]
                        ):
                            b_deg += 1
                    cand_k = (
                        1 if b_deg > 0 else 0,
                        b_deg,
                        -act_cnt_py[u],
                        int(core_node_min[u]),
                        u,
                    )
                    if best_key is None or cand_k > best_key:
                        best_key = cand_k
                        best_u = u
            placed_py[best_u] = True
            dfs_order_py.append(best_u)
    for v_p in range(int(num_peeled) - 1, -1, -1):
        dfs_order_py.append(v_p)

    step_of_py = [0] * num_nodes
    for s_py, u_py in enumerate(dfs_order_py):
        step_of_py[u_py] = s_py

    prev_neighbors: list[list[tuple[int, int, int, int, int, int]]] = [
        [] for _ in range(num_nodes)
    ]
    for e_idx in range(len(edge_u)):
        u = int(edge_u[e_idx])
        v = int(edge_v[e_idx])
        w = int(edge_w[e_idx])
        et = int(edge_t_64[e_idx])
        if u == v or w <= 0:
            continue
        if step_of_py[u] < step_of_py[v]:
            prev_neighbors[v].append(
                (e_idx, u, int(ranks[u]), w, et, 1 if v > u else 0)
            )
        else:
            prev_neighbors[u].append(
                (e_idx, v, int(ranks[v]), w, et, 1 if u > v else 0)
            )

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
            f_idx = flux_indices[dfs_order_py[step]] + 1
            continue

        node_idx = dfs_order_py[step]
        if f_idx >= int(num_fluxes[node_idx]):
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[dfs_order_py[step]] + 1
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
        for e_id, other, r_o, w_e, et, self_hi in prev_neighbors[node_idx]:
            f_other = flux_indices[other]
            if self_hi == 1:
                extra_dim += (
                    _div_flux_scale_py(
                        _mixing_dim_2x_py(
                            flux_arr[node_idx, f_idx],
                            flux_arr[other, f_other],
                            w_e,
                            ri,
                            r_o,
                            et,
                        ),
                        f_scale,
                    )
                    - int(pot_hi_arr[e_id, f_idx])
                    - int(pot_lo_arr[e_id, f_other])
                )
            else:
                extra_dim += (
                    _div_flux_scale_py(
                        _mixing_dim_2x_py(
                            flux_arr[other, f_other],
                            flux_arr[node_idx, f_idx],
                            w_e,
                            r_o,
                            ri,
                            et,
                        ),
                        f_scale,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        max_mem_gb (float): Hard memory limit in gigabytes for DP state tables.
        bits_arr (np.ndarray): Bit widths allocated per node in packed DP keys.
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum non-negative `2*Delta`
            truncation-order allowance (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `0`.
        num_cpus (int, optional): Number of parallel CPU threads. Defaults to
            `1`.
        cv_shifts (np.ndarray | None, optional): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `None`.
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
        TypeError: If `flux_scale` is neither an integer nor a `bool`.
        ValueError: If `flux_scale` is a non-`bool` integer `< 1`.
        MemoryError: If the active DP state slab exceeds `max_mem_gb`.
        _DPSoftMemoryLimitError: If the active DP state slab exceeds
            `soft_mem_gb`.
    """
    f_scale = _normalize_flux_scale(flux_scale)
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
                    f_scale,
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
                f_scale,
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
            f_scale,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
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
        TypeError: If `flux_scale` is neither an integer nor a `bool`.
        ValueError: If `flux_scale` is a non-`bool` integer `< 1`.
        MemoryError: If the active DP state slab exceeds `max_mem_gb`.
        _DPSoftMemoryLimitError: If the active DP state slab exceeds
            `soft_mem_gb`.
    """
    f_scale = _normalize_flux_scale(flux_scale)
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
                f_scale,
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
                f_scale,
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
            f_scale,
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


@njit(cache=True)
def _build_dfs_step_plan_numba(
    num_nodes: int,
    num_peeled: int,
    coeff_last_nz: np.ndarray,
    core_node_min: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_w: np.ndarray,
    edge_t: np.ndarray,
    keep_node_flux: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build a connected anchor-first DFS node order and CSR backward edges.

    Orders unpeeled core nodes starting from `keep_node_flux` (in branch mode)
    or the core node with minimum active flux count (e.g. flavor-anchored or
    gauge-fixed nodes), then greedily selects connected core neighbors
    maximizing edges into already-placed nodes so hypermultiplet pruning
    activates at shallow depth. Appends degree-1 peeled nodes `num_peeled - 1
    .. 0` afterward so `peel_parent[v]` is always assigned before `v`.

    Args:
        num_nodes (int): Total number of gauge nodes.
        num_peeled (int): Number of degree-1 peeled prefix nodes.
        coeff_last_nz (np.ndarray): Last active Casimir degree per `(node, f)`.
        core_node_min (np.ndarray): Minimum subtree-shifted core dimensions.
        edge_u (np.ndarray): Edge source node indices.
        edge_v (np.ndarray): Edge target node indices.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed 64-bit edge descriptors.
        keep_node_flux (int): Retained cut-vertex index, or `-1`.

    Returns:
        tuple: `(dfs_order, step_e_start, step_e_end, step_e_id, step_e_other,
        step_e_w, step_e_t, step_e_self_hi)`.
    """
    dfs_order = np.empty(max(1, num_nodes), dtype=np.int32)
    num_edges = len(edge_u)
    n_core = num_nodes - num_peeled
    max_nf = coeff_last_nz.shape[1] if num_nodes > 0 else 0

    if n_core > 0:
        act_cnt = np.zeros(num_nodes, dtype=np.int32)
        deg_core = np.zeros(num_nodes, dtype=np.int32)
        for i in range(num_peeled, num_nodes):
            c = np.int32(0)
            for f_i in range(max_nf):
                if coeff_last_nz[i, f_i] >= 0:
                    c += 1
            act_cnt[i] = c
        for e_idx in range(num_edges):
            ue = int(edge_u[e_idx])
            ve = int(edge_v[e_idx])
            if (
                ue != ve
                and edge_w[e_idx] > 0
                and ue >= num_peeled
                and ve >= num_peeled
            ):
                deg_core[ue] += 1
                deg_core[ve] += 1

        placed = np.zeros(num_nodes, dtype=np.int8)
        for s in range(n_core):
            best_u = -1
            if s == 0 and num_peeled <= keep_node_flux < num_nodes:
                best_u = keep_node_flux
            elif s == 0:
                best_act = np.int32(0x7FFFFFFF)
                best_cmin = -np.int64(_HELD_KARP_INF_COST)
                best_deg = np.int32(-1)
                for u in range(num_peeled, num_nodes):
                    au = act_cnt[u]
                    cm = core_node_min[u]
                    dg = deg_core[u]
                    if (
                        best_u == -1
                        or au < best_act
                        or (au == best_act and cm > best_cmin)
                        or (
                            au == best_act
                            and cm == best_cmin
                            and dg > best_deg
                        )
                        or (
                            au == best_act
                            and cm == best_cmin
                            and dg == best_deg
                            and u > best_u
                        )
                    ):
                        best_u = u
                        best_act = au
                        best_cmin = cm
                        best_deg = dg
            else:
                best_conn = np.int32(-1)
                best_bdeg = np.int32(-1)
                best_act = np.int32(0x7FFFFFFF)
                best_cmin = np.int64(-1) << np.int64(60)
                for u in range(num_peeled, num_nodes):
                    if placed[u] != 0:
                        continue
                    bdeg = np.int32(0)
                    for e_idx in range(num_edges):
                        if edge_w[e_idx] <= 0:
                            continue
                        ue = int(edge_u[e_idx])
                        ve = int(edge_v[e_idx])
                        if ue == ve:
                            continue
                        if (ue == u and placed[ve] != 0) or (
                            ve == u and placed[ue] != 0
                        ):
                            bdeg += 1
                    conn = np.int32(1 if bdeg > 0 else 0)
                    au = act_cnt[u]
                    cm = core_node_min[u]
                    if (
                        best_u == -1
                        or conn > best_conn
                        or (conn == best_conn and bdeg > best_bdeg)
                        or (
                            conn == best_conn
                            and bdeg == best_bdeg
                            and au < best_act
                        )
                        or (
                            conn == best_conn
                            and bdeg == best_bdeg
                            and au == best_act
                            and cm > best_cmin
                        )
                        or (
                            conn == best_conn
                            and bdeg == best_bdeg
                            and au == best_act
                            and cm == best_cmin
                            and u > best_u
                        )
                    ):
                        best_u = u
                        best_conn = conn
                        best_bdeg = bdeg
                        best_act = au
                        best_cmin = cm
            placed[best_u] = 1
            dfs_order[s] = best_u

    for k in range(num_peeled):
        dfs_order[n_core + k] = num_peeled - 1 - k

    step_of = np.zeros(max(1, num_nodes), dtype=np.int32)
    for s in range(num_nodes):
        step_of[dfs_order[s]] = s

    counts = np.zeros(max(1, num_nodes), dtype=np.int32)
    total_valid_e = 0
    for e_idx in range(num_edges):
        u = int(edge_u[e_idx])
        v = int(edge_v[e_idx])
        if u == v or edge_w[e_idx] <= 0:
            continue
        su = step_of[u]
        sv = step_of[v]
        s_hi = sv if su < sv else su
        counts[s_hi] += 1
        total_valid_e += 1

    step_e_start = np.zeros(max(1, num_nodes), dtype=np.int32)
    step_e_end = np.zeros(max(1, num_nodes), dtype=np.int32)
    cur = np.int32(0)
    for s in range(num_nodes):
        step_e_start[s] = cur
        cur += counts[s]
        step_e_end[s] = cur

    alloc_e = max(1, total_valid_e)
    step_e_id = np.empty(alloc_e, dtype=np.int32)
    step_e_other = np.empty(alloc_e, dtype=np.int32)
    step_e_w = np.empty(alloc_e, dtype=np.int32)
    step_e_t = np.empty(alloc_e, dtype=np.int64)
    step_e_self_hi = np.empty(alloc_e, dtype=np.int8)
    write_ptr = step_e_start.copy()

    for e_idx in range(num_edges):
        u = int(edge_u[e_idx])
        v = int(edge_v[e_idx])
        w = np.int32(edge_w[e_idx])
        if u == v or w <= 0:
            continue
        su = step_of[u]
        sv = step_of[v]
        if su < sv:
            s_hi = sv
            node_s = v
            other = u
        else:
            s_hi = su
            node_s = u
            other = v
        pos = write_ptr[s_hi]
        write_ptr[s_hi] = pos + 1
        step_e_id[pos] = e_idx
        step_e_other[pos] = other
        step_e_w[pos] = w
        step_e_t[pos] = np.int64(edge_t[e_idx])
        step_e_self_hi[pos] = np.int8(1 if node_s > other else 0)

    return (
        dfs_order,
        step_e_start,
        step_e_end,
        step_e_id,
        step_e_other,
        step_e_w,
        step_e_t,
        step_e_self_hi,
    )


@njit(inline="always")
def _eval_dfs_step_edges_numba(
    step: int,
    node_idx: int,
    f_idx: int,
    ri: int,
    flux_indices: np.ndarray,
    ranks: np.ndarray,
    flux_arr: np.ndarray,
    flux_scale: int,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    step_e_start: np.ndarray,
    step_e_end: np.ndarray,
    step_e_id: np.ndarray,
    step_e_other: np.ndarray,
    step_e_w: np.ndarray,
    step_e_t: np.ndarray,
    step_e_self_hi: np.ndarray,
) -> np.int64:
    """Accumulate potential-shifted hypermultiplet dimensions at DFS `step`.

    Args:
        step (int): Current DFS recursion depth (`0 .. num_nodes - 1`).
        node_idx (int): Global gauge node index placed at `step`.
        f_idx (int): Selected monopole flux index on `node_idx`.
        ri (int): Gauge rank of `node_idx`.
        flux_indices (np.ndarray): Active flux index chosen per placed node.
        ranks (np.ndarray): Gauge ranks per node.
        flux_arr (np.ndarray): Padded Weyl-chamber monopole fluxes.
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
        pot_hi (np.ndarray): Upper-endpoint edge potentials `(E, max_nf)`.
        pot_lo (np.ndarray): Lower-endpoint edge potentials `(E, max_nf)`.
        step_e_start (np.ndarray): CSR start offsets of backward edges per step.
        step_e_end (np.ndarray): CSR end offsets of backward edges per step.
        step_e_id (np.ndarray): Original edge indices in CSR order.
        step_e_other (np.ndarray): Already-placed neighbor node indices.
        step_e_w (np.ndarray): Edge multiplicities in CSR order.
        step_e_t (np.ndarray): Packed edge type bitmasks in CSR order.
        step_e_self_hi (np.ndarray): `1` if `node_idx > other`, else `0`.

    Returns:
        np.int64: Sum of non-negative potential-shifted backward edge degrees.
    """
    acc = np.int64(0)
    for ptr in range(step_e_start[step], step_e_end[step]):
        e_id = step_e_id[ptr]
        other = step_e_other[ptr]
        f_other = flux_indices[other]
        w = step_e_w[ptr]
        et = step_e_t[ptr]
        if step_e_self_hi[ptr] == 1:
            acc += (
                _div_flux_scale_int64(
                    mixing_dim_2x_numba(
                        flux_arr[node_idx, f_idx],
                        flux_arr[other, f_other],
                        w,
                        ri,
                        ranks[other],
                        et,
                    ),
                    flux_scale,
                )
                - pot_hi[e_id, f_idx]
                - pot_lo[e_id, f_other]
            )
        else:
            acc += (
                _div_flux_scale_int64(
                    mixing_dim_2x_numba(
                        flux_arr[other, f_other],
                        flux_arr[node_idx, f_idx],
                        w,
                        ranks[other],
                        ri,
                        et,
                    ),
                    flux_scale,
                )
                - pot_hi[e_id, f_other]
                - pot_lo[e_id, f_idx]
            )
    return acc


@njit(cache=True)
def _build_parallel_dfs_top_tasks_numba(
    num_nodes: int,
    num_fluxes: np.ndarray,
    coeff_last_nz: np.ndarray,
    dfs_order: np.ndarray,
    num_cpus: int,
) -> tuple[
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.int64,
    np.int64,
    np.int64,
    np.int64,
    np.int64,
    int,
]:
    """Filter active fluxes at the top 1..3 DFS levels for `prange` sharding.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver or branch.
        num_fluxes (np.ndarray): Total flux count per gauge node.
        coeff_last_nz (np.ndarray): Last non-zero polynomial index per flux.
        dfs_order (np.ndarray): Connected anchor-first DFS node permutation.
        num_cpus (int): Requested parallel worker thread count.

    Returns:
        tuple: `(top_levels, valid_f0, valid_f1, valid_f2, n0, n1, n2, n12,
        total_tasks, num_workers)` for top-level `prange` task distribution.
    """
    node0 = dfs_order[0]
    valid_f0 = np.empty(max(1, int(num_fluxes[node0])), dtype=np.int32)
    n0 = np.int64(0)
    for f0 in range(num_fluxes[node0]):
        if coeff_last_nz[node0, f0] >= 0:
            valid_f0[n0] = f0
            n0 += 1

    valid_f1 = np.zeros(1, dtype=np.int32)
    valid_f2 = np.zeros(1, dtype=np.int32)
    if n0 == 0:
        return (
            1,
            valid_f0,
            valid_f1,
            valid_f2,
            np.int64(0),
            np.int64(1),
            np.int64(1),
            np.int64(1),
            np.int64(0),
            1,
        )

    if num_nodes > 1:
        node1 = dfs_order[1]
        valid_f1 = np.empty(max(1, int(num_fluxes[node1])), dtype=np.int32)
        n1 = np.int64(0)
        for f1 in range(num_fluxes[node1]):
            if coeff_last_nz[node1, f1] >= 0:
                valid_f1[n1] = f1
                n1 += 1
        if n1 == 0:
            return (
                2,
                valid_f0,
                valid_f1,
                valid_f2,
                n0,
                np.int64(0),
                np.int64(1),
                np.int64(0),
                np.int64(0),
                1,
            )
    else:
        n1 = np.int64(1)

    # Expand a 3rd DFS level when the top-2 Cartesian product is too narrow
    # (< max(16, 8 * num_cpus)) to keep all worker threads balanced.
    use_3 = num_nodes > 2 and (n0 * n1 < max(16, 8 * int(num_cpus)))
    if use_3:
        node2 = dfs_order[2]
        valid_f2 = np.empty(max(1, int(num_fluxes[node2])), dtype=np.int32)
        n2 = np.int64(0)
        for f2 in range(num_fluxes[node2]):
            if coeff_last_nz[node2, f2] >= 0:
                valid_f2[n2] = f2
                n2 += 1
        if n2 == 0:
            return (
                3,
                valid_f0,
                valid_f1,
                valid_f2,
                n0,
                n1,
                np.int64(0),
                np.int64(0),
                np.int64(0),
                1,
            )
        top_levels = 3
    else:
        n2 = np.int64(1)
        top_levels = 2 if num_nodes > 1 else 1

    n12 = n1 * n2
    total_tasks = n0 * n12
    # Cap prange buckets at 4 * num_cpus so skewed subtrees interleave across
    # strided task assignment without over-allocating per-bucket accumulators.
    num_workers = min(int(total_tasks), max(1, 4 * int(num_cpus)))
    if num_workers < 1:
        num_workers = 1
    return (
        top_levels,
        valid_f0,
        valid_f1,
        valid_f2,
        n0,
        n1,
        n2,
        n12,
        total_tasks,
        num_workers,
    )


@njit(cache=True)
def _extract_peeled_core_tables_numba(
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
    flux_scale: int,
    max_mem_gb: float,
    soft_mem_gb: float,
    keep_node_flux: int,
    is_branch: bool,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
) -> tuple[
    bool,
    int,
    int,
    int,
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Run Phase-1 leaf peeling and extract degree-sorted core flux tables.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver or branch.
        order_2x (int): Target expansion order in `2 * Delta` units.
        ranks (np.ndarray): Gauge ranks per node.
        num_fluxes (np.ndarray): Flux counts per node.
        flux_arr (np.ndarray): Monopole flux array `(N, max_nf, max_rank)`.
        dim2_arr (np.ndarray): Potential-shifted local dimensions `(N, max_nf)`.
        coeff_arr (np.ndarray): Casimir prefactor polynomials.
        edge_u (np.ndarray): Source gauge node indices per edge.
        edge_v (np.ndarray): Target gauge node indices per edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed edge matter representation bitmasks.
        offset (int): Negative-degree buffer offset.
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
        max_mem_gb (float): Hard memory ceiling in GiB (`<= 0` disables).
        soft_mem_gb (float): Soft memory ceiling in GiB (`<= 0` disables).
        keep_node_flux (int): Retained cut-vertex index in branch mode (`-1`
            otherwise).
        is_branch (bool): `True` when evaluating a cut-vertex branch.
        max_cv_shift (int): Maximum non-negative `2*Delta` truncation-order
            allowance (`-min_ext_2x >= 0`) compensating for negative conformal
            dimension contributions from complementary branches at the cut
            vertex.
        cv_shifts (np.ndarray): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex.
        pot_hi (np.ndarray): Upper-endpoint edge potentials `(E, max_nf)`.
        pot_lo (np.ndarray): Lower-endpoint edge potentials `(E, max_nf)`.

    Returns:
        tuple: `(tree_done, status, num_peeled, dp_offset, wlen, arr_size,
        tree_keys, tree_vals, core_nodes, core_nf, core_orig_f, core_bdeg,
        core_span, core_poly)`. `status` is `0` (ok), `1` (soft memory cap),
        `2` (hard memory cap), or `3` (`int64` overflow).
    """
    lim60 = np.int64(1) << np.int64(60)
    if is_branch and keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    eff_order_2x = order_2x + max_cv_shift if is_branch else order_2x
    coeff_width = coeff_arr.shape[2]
    num_edges = len(edge_u)

    dummy_1d_32 = np.zeros(1, dtype=np.int32)
    dummy_2d_32 = np.zeros((1, 1), dtype=np.int32)
    dummy_2d_64 = np.zeros((1, 1), dtype=np.int64)
    dummy_3d_64 = np.zeros((1, 1, 1), dtype=np.int64)

    if num_nodes == 0:
        arr_size_0 = max(eff_order_2x + offset + _SERIES_TAIL_PAD, coeff_width)
        out_k = np.zeros(1, dtype=np.int64)
        if is_branch:
            out_v = np.zeros((1, arr_size_0), dtype=np.int64)
            out_v[0, offset] = 1
        else:
            out_v = np.zeros((1, order_2x + 1), dtype=np.int64)
            out_v[0, 0] = 1
        return (
            True,
            0,
            0,
            8,
            16,
            arr_size_0,
            out_k,
            out_v,
            dummy_1d_32,
            dummy_1d_32,
            dummy_2d_32,
            dummy_2d_64,
            dummy_2d_32,
            dummy_3d_64,
        )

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
        flux_scale,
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
    for i in range(num_nodes):
        nf_i = num_fluxes[i]
        min_d = np.int64(0)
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
                cv_e = coeff_arr[i, f_idx, e2]
                if cv_e != 0:
                    if cv_e >= lim60 or cv_e <= -lim60:
                        return (
                            False,
                            3,
                            num_peeled,
                            0,
                            0,
                            0,
                            np.zeros(1, dtype=np.int64),
                            dummy_2d_64,
                            dummy_1d_32,
                            dummy_1d_32,
                            dummy_2d_32,
                            dummy_2d_64,
                            dummy_2d_32,
                            dummy_3d_64,
                        )
                    if last_c < 0:
                        last_c = np.int32(e2)
            coeff_last_nz[i, f_idx] = last_c
        node_min_d2[i] = min_d

    min_rem_d2 = np.int64(0)
    for i in range(num_nodes):
        min_rem_d2 += node_min_d2[i]
    arr_size = max(
        eff_order_2x + offset - int(min_rem_d2) + _SERIES_TAIL_PAD,
        coeff_width,
    )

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
            p1_bytes += np.int64(num_fluxes[i]) * np.int64(arr_size * 8 + 8)
    if num_peeled > 0:
        p1_bytes += np.int64(2 * arr_size + offset) * np.int64(8)
    if hard_bytes > 0 and p1_bytes > hard_bytes:
        return (
            False,
            2,
            num_peeled,
            0,
            0,
            arr_size,
            np.zeros(1, dtype=np.int64),
            dummy_2d_64,
            dummy_1d_32,
            dummy_1d_32,
            dummy_2d_32,
            dummy_2d_64,
            dummy_2d_32,
            dummy_3d_64,
        )
    if soft_bytes > 0 and p1_bytes > soft_bytes:
        return (
            False,
            1,
            num_peeled,
            0,
            0,
            arr_size,
            np.zeros(1, dtype=np.int64),
            dummy_2d_64,
            dummy_1d_32,
            dummy_1d_32,
            dummy_2d_32,
            dummy_2d_64,
            dummy_2d_32,
            dummy_3d_64,
        )

    s_list = List()
    s_first_list = List()
    s_last_list = List()
    for i in range(num_nodes):
        if needs_s[i] == 1:
            nf_i = num_fluxes[i]
            s_mat = np.zeros((nf_i, arr_size), dtype=np.int64)
            sf_arr = np.full(nf_i, arr_size, dtype=np.int32)
            sl_arr = np.full(nf_i, -1, dtype=np.int32)
            for f_idx in range(nf_i):
                d2 = dim2_arr[i, f_idx]
                last_c = coeff_last_nz[i, f_idx]
                if min_tot[i, f_idx] <= order_2x and last_c >= 0:
                    for e2 in range(last_c + 1):
                        c = coeff_arr[i, f_idx, e2]
                        if c != 0:
                            idx = int(offset + d2 + e2)
                            if 0 <= idx < arr_size:
                                s_mat[f_idx, idx] = c
                                if idx < sf_arr[f_idx]:
                                    sf_arr[f_idx] = idx
                                if idx > sl_arr[f_idx]:
                                    sl_arr[f_idx] = idx
            s_list.append(s_mat)
            s_first_list.append(sf_arr)
            s_last_list.append(sl_arr)
        else:
            s_list.append(np.zeros((1, 1), dtype=np.int64))
            s_first_list.append(np.zeros(1, dtype=np.int32))
            s_last_list.append(np.full(1, -1, dtype=np.int32))

    if num_peeled > 0:
        rem_sub = sub_min.copy()
        m_buf_size = arr_size + offset
        m_buf = np.zeros(m_buf_size, dtype=np.int64)
        new_su_row = np.zeros(arr_size, dtype=np.int64)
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
            s_v_mat = s_list[v]
            sf_v_arr = s_first_list[v]
            sl_v_arr = s_last_list[v]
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

            for f_u in range(nf_u):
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

                if not v_needs_s:
                    for idx_fv in range(n_valid_fv):
                        f_v = valid_fv[idx_fv]
                        mix_dim = np.int64(0)
                        for k_e in range(n_vu_edges):
                            e_id = vu_edge_idx[k_e]
                            mix_dim += (
                                _div_flux_scale_int64(
                                    mixing_dim_2x_numba(
                                        flux_arr[u, f_u],
                                        flux_arr[v, f_v],
                                        vu_edge_w[k_e],
                                        rank_u,
                                        rank_v,
                                        vu_edge_t[k_e],
                                    ),
                                    flux_scale,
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
                                    nv_m, ov_m = _add_int64_checked(
                                        m_buf[m_idx], c2
                                    )
                                    if ov_m or nv_m >= lim60 or nv_m <= -lim60:
                                        return (
                                            False,
                                            3,
                                            num_peeled,
                                            0,
                                            0,
                                            arr_size,
                                            np.zeros(1, dtype=np.int64),
                                            dummy_2d_64,
                                            dummy_1d_32,
                                            dummy_1d_32,
                                            dummy_2d_32,
                                            dummy_2d_64,
                                            dummy_2d_32,
                                            dummy_3d_64,
                                        )
                                    m_buf[m_idx] = nv_m
                                    if m_idx < m_first:
                                        m_first = m_idx
                                    if m_idx > m_last:
                                        m_last = m_idx
                else:
                    for idx_fv in range(n_valid_fv):
                        f_v = valid_fv[idx_fv]
                        vf = sf_v_arr[f_v]
                        vl = sl_v_arr[f_v]
                        mix_dim = np.int64(0)
                        for k_e in range(n_vu_edges):
                            e_id = vu_edge_idx[k_e]
                            mix_dim += (
                                _div_flux_scale_int64(
                                    mixing_dim_2x_numba(
                                        flux_arr[u, f_u],
                                        flux_arr[v, f_v],
                                        vu_edge_w[k_e],
                                        rank_u,
                                        rank_v,
                                        vu_edge_t[k_e],
                                    ),
                                    flux_scale,
                                )
                                - pot_hi[e_id, f_u]
                                - pot_lo[e_id, f_v]
                            )
                        if (vf - offset) + mix_dim > max_m_shift:
                            continue
                        lim_e1 = min(vl, int(offset + max_m_shift - mix_dim))
                        for e1 in range(vf, lim_e1 + 1):
                            c1 = s_v_mat[f_v, e1]
                            if c1 != 0:
                                m_idx = int(e1 + mix_dim)
                                if 0 <= m_idx < m_buf_size:
                                    nv_m, ov_m = _add_int64_checked(
                                        m_buf[m_idx], c1
                                    )
                                    if ov_m or nv_m >= lim60 or nv_m <= -lim60:
                                        return (
                                            False,
                                            3,
                                            num_peeled,
                                            0,
                                            0,
                                            arr_size,
                                            np.zeros(1, dtype=np.int64),
                                            dummy_2d_64,
                                            dummy_1d_32,
                                            dummy_1d_32,
                                            dummy_2d_32,
                                            dummy_2d_64,
                                            dummy_2d_32,
                                            dummy_3d_64,
                                        )
                                    m_buf[m_idx] = nv_m
                                    if m_idx < m_first:
                                        m_first = m_idx
                                    if m_idx > m_last:
                                        m_last = m_idx

                if m_first > m_last:
                    for e_u in range(u_first, u_last + 1):
                        s_u[f_u, e_u] = 0
                    sf_u[f_u] = arr_size
                    sl_u[f_u] = -1
                    continue

                new_first = arr_size
                new_last = -1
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
                                nv_c, ov_c = _mul_add_int64_checked(
                                    new_su_row[dst], cu, cm
                                )
                                if ov_c or nv_c >= lim60 or nv_c <= -lim60:
                                    return (
                                        False,
                                        3,
                                        num_peeled,
                                        0,
                                        0,
                                        arr_size,
                                        np.zeros(1, dtype=np.int64),
                                        dummy_2d_64,
                                        dummy_1d_32,
                                        dummy_1d_32,
                                        dummy_2d_32,
                                        dummy_2d_64,
                                        dummy_2d_32,
                                        dummy_3d_64,
                                    )
                                new_su_row[dst] = nv_c
                                if dst < new_first:
                                    new_first = dst
                                if dst > new_last:
                                    new_last = dst

                for m_idx in range(m_first, m_last + 1):
                    m_buf[m_idx] = 0
                for e_u in range(u_first, u_last + 1):
                    s_u[f_u, e_u] = 0

                act_first = arr_size
                act_last = -1
                if new_first <= new_last:
                    for dst in range(new_first, new_last + 1):
                        v_out = new_su_row[dst]
                        new_su_row[dst] = 0
                        s_u[f_u, dst] = v_out
                        if v_out != 0:
                            if dst < act_first:
                                act_first = dst
                            if dst > act_last:
                                act_last = dst
                sf_u[f_u] = act_first
                sl_u[f_u] = act_last

            if v_needs_s:
                s_list[v] = np.zeros((1, 1), dtype=np.int64)
                s_first_list[v] = np.zeros(1, dtype=np.int32)
                s_last_list[v] = np.full(1, -1, dtype=np.int32)

    if num_peeled == num_nodes - 1 and needs_s[num_nodes - 1] == 1:
        root = num_nodes - 1
        s_root = s_list[root]
        nf_root = num_fluxes[root]
        if is_branch:
            out_keys = np.arange(nf_root, dtype=np.int64)
            return (
                True,
                0,
                num_peeled,
                8,
                16,
                arr_size,
                out_keys,
                s_root,
                dummy_1d_32,
                dummy_1d_32,
                dummy_2d_32,
                dummy_2d_64,
                dummy_2d_32,
                dummy_3d_64,
            )
        out_len = order_2x + 1
        tot_res = np.zeros((1, out_len), dtype=np.int64)
        for f_r in range(nf_root):
            for e in range(out_len):
                if e + offset < arr_size:
                    nv_t, ov_t = _add_int64_checked(
                        tot_res[0, e], s_root[f_r, e + offset]
                    )
                    if ov_t:
                        return (
                            False,
                            3,
                            num_peeled,
                            0,
                            0,
                            arr_size,
                            np.zeros(1, dtype=np.int64),
                            dummy_2d_64,
                            dummy_1d_32,
                            dummy_1d_32,
                            dummy_2d_32,
                            dummy_2d_64,
                            dummy_2d_32,
                            dummy_3d_64,
                        )
                    tot_res[0, e] = nv_t
        return (
            True,
            0,
            num_peeled,
            8,
            16,
            arr_size,
            np.zeros(1, dtype=np.int64),
            tot_res,
            dummy_1d_32,
            dummy_1d_32,
            dummy_2d_32,
            dummy_2d_64,
            dummy_2d_32,
            dummy_3d_64,
        )

    n_core = num_nodes - num_peeled
    core_nodes = np.arange(num_peeled, num_nodes, dtype=np.int32)
    core_nf = np.zeros(n_core, dtype=np.int32)
    neg_sum = np.int64(0)
    max_core_nf = 0

    for c_i in range(n_core):
        nd_i = int(core_nodes[c_i])
        nf_i = int(num_fluxes[nd_i])
        cnt = np.int32(0)
        found_act = False
        min_si = np.int64(0)
        if needs_s[nd_i] == 1:
            sf_arr = s_first_list[nd_i]
            sl_arr = s_last_list[nd_i]
            for f_i in range(nf_i):
                if sf_arr[f_i] <= sl_arr[f_i]:
                    cnt += 1
                    deg_i = np.int64(sf_arr[f_i] - offset)
                    if not found_act or deg_i < min_si:
                        min_si = deg_i
                        found_act = True
        else:
            for f_i in range(nf_i):
                if coeff_last_nz[nd_i, f_i] >= 0:
                    cnt += 1
                    deg_i = np.int64(dim2_arr[nd_i, f_i])
                    if not found_act or deg_i < min_si:
                        min_si = deg_i
                        found_act = True
        if cnt == 0:
            if is_branch:
                return (
                    True,
                    0,
                    num_peeled,
                    8,
                    16,
                    arr_size,
                    np.zeros(0, dtype=np.int64),
                    np.zeros((0, arr_size), dtype=np.int64),
                    dummy_1d_32,
                    dummy_1d_32,
                    dummy_2d_32,
                    dummy_2d_64,
                    dummy_2d_32,
                    dummy_3d_64,
                )
            return (
                True,
                0,
                num_peeled,
                8,
                16,
                arr_size,
                np.zeros(1, dtype=np.int64),
                np.zeros((1, order_2x + 1), dtype=np.int64),
                dummy_1d_32,
                dummy_1d_32,
                dummy_2d_32,
                dummy_2d_64,
                dummy_2d_32,
                dummy_3d_64,
            )
        core_nf[c_i] = cnt
        if cnt > max_core_nf:
            max_core_nf = int(cnt)
        if min_si < 0:
            neg_sum += min_si

    dp_offset = max(8, -int(neg_sum) + 4)
    wlen = int(eff_order_2x) + dp_offset - 2 * int(neg_sum) + 4

    max_span = 1
    for c_i in range(n_core):
        nd_i = int(core_nodes[c_i])
        nf_i = int(num_fluxes[nd_i])
        if needs_s[nd_i] == 1:
            sf_arr = s_first_list[nd_i]
            sl_arr = s_last_list[nd_i]
            for f_i in range(nf_i):
                if sf_arr[f_i] <= sl_arr[f_i]:
                    sp_i = min(int(sl_arr[f_i] - sf_arr[f_i] + 1), wlen)
                    if sp_i > max_span:
                        max_span = sp_i
        else:
            for f_i in range(nf_i):
                last_c = int(coeff_last_nz[nd_i, f_i])
                if last_c >= 0:
                    first_c = 0
                    for e2 in range(last_c + 1):
                        if coeff_arr[nd_i, f_i, e2] != 0:
                            first_c = e2
                            break
                    sp_i = min(last_c - first_c + 1, wlen)
                    if sp_i > max_span:
                        max_span = sp_i

    core_orig_f = np.zeros((n_core, max_core_nf), dtype=np.int32)
    core_bdeg = np.zeros((n_core, max_core_nf), dtype=np.int64)
    core_span = np.zeros((n_core, max_core_nf), dtype=np.int32)
    core_poly = np.zeros((n_core, max_core_nf, max_span), dtype=np.int64)

    raw_orig = np.empty(max_core_nf, dtype=np.int32)
    raw_bdeg = np.empty(max_core_nf, dtype=np.int64)
    raw_span = np.empty(max_core_nf, dtype=np.int32)
    raw_fc = np.empty(max_core_nf, dtype=np.int32)

    for c_i in range(n_core):
        nd_i = int(core_nodes[c_i])
        nf_i = int(num_fluxes[nd_i])
        k_cnt = 0
        if needs_s[nd_i] == 1:
            sf_arr = s_first_list[nd_i]
            sl_arr = s_last_list[nd_i]
            for f_i in range(nf_i):
                sf = int(sf_arr[f_i])
                sl = int(sl_arr[f_i])
                if sf <= sl:
                    sp_i = min(sl - sf + 1, max_span)
                    if sp_i > 0:
                        raw_orig[k_cnt] = f_i
                        raw_bdeg[k_cnt] = np.int64(sf - offset)
                        raw_span[k_cnt] = sp_i
                        raw_fc[k_cnt] = sf
                        k_cnt += 1
        else:
            for f_i in range(nf_i):
                last_c = int(coeff_last_nz[nd_i, f_i])
                if last_c >= 0:
                    first_c = -1
                    for e2 in range(last_c + 1):
                        if coeff_arr[nd_i, f_i, e2] != 0:
                            first_c = e2
                            break
                    if first_c >= 0:
                        sp_i = min(last_c - first_c + 1, max_span)
                        if sp_i > 0:
                            raw_orig[k_cnt] = f_i
                            raw_bdeg[k_cnt] = np.int64(
                                dim2_arr[nd_i, f_i]
                            ) + np.int64(first_c)
                            raw_span[k_cnt] = sp_i
                            raw_fc[k_cnt] = first_c
                            k_cnt += 1

        core_nf[c_i] = k_cnt
        ord_idx = np.argsort(raw_bdeg[:k_cnt])
        s_mat_i = s_list[nd_i]
        has_s_i = needs_s[nd_i] == 1
        for r_out in range(k_cnt):
            sk = int(ord_idx[r_out])
            orig_f = int(raw_orig[sk])
            sp_i = int(raw_span[sk])
            fc = int(raw_fc[sk])
            core_orig_f[c_i, r_out] = orig_f
            core_bdeg[c_i, r_out] = raw_bdeg[sk]
            core_span[c_i, r_out] = sp_i
            if has_s_i:
                for e2 in range(sp_i):
                    core_poly[c_i, r_out, e2] = s_mat_i[orig_f, fc + e2]
            else:
                for e2 in range(sp_i):
                    core_poly[c_i, r_out, e2] = coeff_arr[nd_i, orig_f, fc + e2]

    return (
        False,
        0,
        num_peeled,
        dp_offset,
        wlen,
        arr_size,
        np.zeros(1, dtype=np.int64),
        dummy_2d_64,
        core_nodes,
        core_nf,
        core_orig_f,
        core_bdeg,
        core_span,
        core_poly,
    )


def _build_conditioned_cutset_plan(
    core_nodes: np.ndarray,
    core_nf: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_w: np.ndarray,
    edge_t: np.ndarray,
    keep_node_flux: int,
    is_branch: bool,
) -> dict[str, Any]:
    """Select an optimal feedback vertex cutset `C` and orient forest `G - C`.

    Finds an inclusion-minimal `C` (avoiding `keep_node_flux` in branch mode)
    such that `H = G - C` is an acyclic forest minimizing total conditioned
    forest work, orders `C` along connected low-flux anchors, decomposes `H`
    into rooted tree components, and prebuilds CSR edge arrays for `@njit`.

    Args:
        core_nodes (np.ndarray): Global node indices of the 2-core vertices.
        core_nf (np.ndarray): Active flux counts per 2-core vertex.
        edge_u (np.ndarray): Source gauge node indices per edge.
        edge_v (np.ndarray): Target gauge node indices per edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed edge matter representation bitmasks.
        keep_node_flux (int): Retained cut-vertex index in branch mode.
        is_branch (bool): `True` when evaluating a cut-vertex branch.

    Returns:
        dict[str, Any]: Prebuilt cutset/forest CSR plan dictionary for Numba.
    """
    n_core = len(core_nodes)
    glob_to_core = {int(core_nodes[i]): i for i in range(n_core)}
    keep_c = (
        glob_to_core.get(int(keep_node_flux), -1)
        if (is_branch and keep_node_flux >= 0)
        else -1
    )

    adj_mask = [0] * n_core
    for e_idx in range(len(edge_u)):
        if int(edge_w[e_idx]) <= 0:
            continue
        gu = int(edge_u[e_idx])
        gv = int(edge_v[e_idx])
        if gu != gv and gu in glob_to_core and gv in glob_to_core:
            cu = glob_to_core[gu]
            cv = glob_to_core[gv]
            adj_mask[cu] |= 1 << cv
            adj_mask[cv] |= 1 << cu

    def _is_forest_mask(h_mask: int) -> bool:
        """Check whether the induced subgraph on bitmask `h_mask` is acyclic.

        Args:
            h_mask (int): Bitmask of selected 2-core vertices.

        Returns:
            bool: `True` if the induced subgraph has no cycles, else `False`.
        """
        rem = h_mask
        while rem:
            leaf_found = 0
            m_it = rem
            while m_it:
                lsb = m_it & -m_it
                u = lsb.bit_length() - 1
                m_it ^= lsb
                if (adj_mask[u] & rem).bit_count() <= 1:
                    leaf_found |= lsb
            if leaf_found == 0:
                return False
            rem ^= leaf_found
        return True

    full_mask = (1 << n_core) - 1
    nf_list = [max(1, int(core_nf[i])) for i in range(n_core)]

    def _forest_work(h_mask: int) -> int:
        """Estimate pairwise tree-peeling work on acyclic bitmask `h_mask`.

        Args:
            h_mask (int): Bitmask of residual forest vertices.

        Returns:
            int: Estimated pairwise flux operation count across `h_mask`.
        """
        work = 0
        rem = h_mask
        while rem:
            lsb = rem & -rem
            start_u = lsb.bit_length() - 1
            comp_mask = lsb
            queue = [start_u]
            rem ^= lsb
            while queue:
                curr = queue.pop()
                nbrs = adj_mask[curr] & rem
                while nbrs:
                    nb_lsb = nbrs & -nbrs
                    nb_u = nb_lsb.bit_length() - 1
                    nbrs ^= nb_lsb
                    rem ^= nb_lsb
                    comp_mask |= nb_lsb
                    queue.append(nb_u)
                    work += nf_list[curr] * nf_list[nb_u]
            if keep_c >= 0 and ((comp_mask >> keep_c) & 1):
                root_u = keep_c
            else:
                root_u = max(
                    range(n_core),
                    key=lambda u: (
                        nf_list[u] if ((comp_mask >> u) & 1) else -1,
                        (adj_mask[u] & comp_mask).bit_count(),
                        u,
                    ),
                )
            work += nf_list[root_u]
        return max(1, work)

    elig = [u for u in range(n_core) if u != keep_c]
    best_c_mask = 0
    if _is_forest_mask(full_mask):
        best_c_mask = 0
    # Exhaustive subset search over <= 2^15 = 32,768 candidate feedback vertex
    # sets; larger cores switch to greedy highest-flux cycle breaking below.
    elif len(elig) <= 15:
        best_cost: tuple[int, int, int] | None = None
        n_elig = len(elig)
        for sub in range(1, 1 << n_elig):
            c_mask = 0
            pi_c = 1
            m_it = sub
            while m_it:
                lsb = m_it & -m_it
                idx_e = lsb.bit_length() - 1
                m_it ^= lsb
                u_c = elig[idx_e]
                c_mask |= 1 << u_c
                pi_c *= nf_list[u_c]
            if best_cost is not None and pi_c >= best_cost[0]:
                continue
            h_mask = full_mask ^ c_mask
            if not _is_forest_mask(h_mask):
                continue
            is_minimal = True
            mc_chk = c_mask
            while mc_chk:
                b_chk = mc_chk & -mc_chk
                mc_chk ^= b_chk
                if _is_forest_mask(h_mask | b_chk):
                    is_minimal = False
                    break
            if not is_minimal:
                continue
            ch_work = 0
            mc_it = c_mask
            while mc_it:
                b_c = mc_it & -mc_it
                mc_it ^= b_c
                u_c = b_c.bit_length() - 1
                nb_h = adj_mask[u_c] & h_mask
                while nb_h:
                    b_h = nb_h & -nb_h
                    nb_h ^= b_h
                    ch_work += nf_list[b_h.bit_length() - 1]
            cand_cost = (
                pi_c * (_forest_work(h_mask) + ch_work),
                c_mask.bit_count(),
                pi_c,
            )
            if best_cost is None or cand_cost < best_cost:
                best_cost = cand_cost
                best_c_mask = c_mask
    else:
        cur_h = full_mask
        while not _is_forest_mask(cur_h):
            rem = cur_h
            while rem:
                leaf_bits = 0
                m_it = rem
                while m_it:
                    lsb = m_it & -m_it
                    u = lsb.bit_length() - 1
                    m_it ^= lsb
                    if (adj_mask[u] & rem).bit_count() <= 1:
                        leaf_bits |= lsb
                if leaf_bits == 0:
                    break
                rem ^= leaf_bits
            pick = min(
                (
                    u
                    for u in range(n_core)
                    if ((rem >> u) & 1) and u != keep_c
                ),
                key=lambda u: (
                    nf_list[u] / max(1, (adj_mask[u] & rem).bit_count()),
                    nf_list[u],
                    u,
                ),
            )
            best_c_mask |= 1 << pick
            cur_h ^= 1 << pick
        mc_pr = best_c_mask
        while mc_pr:
            b_pr = mc_pr & -mc_pr
            mc_pr ^= b_pr
            if _is_forest_mask(cur_h | b_pr):
                best_c_mask ^= b_pr
                cur_h |= b_pr

    raw_c = [u for u in range(n_core) if (best_c_mask >> u) & 1]
    h_mask_final = full_mask ^ best_c_mask
    ordered_c: list[int] = []
    placed_c_mask = 0
    touched_h_mask = 0
    rem_c = set(raw_c)
    while rem_c:
        if not ordered_c:
            nxt_c = min(
                rem_c,
                key=lambda u: (nf_list[u], -adj_mask[u].bit_count(), u),
            )
        else:
            nxt_c = max(
                rem_c,
                key=lambda u: (
                    1 if (adj_mask[u] & placed_c_mask) else 0,
                    (adj_mask[u] & placed_c_mask).bit_count(),
                    (adj_mask[u] & touched_h_mask).bit_count(),
                    -nf_list[u],
                    adj_mask[u].bit_count(),
                    -u,
                ),
            )
        ordered_c.append(nxt_c)
        rem_c.remove(nxt_c)
        placed_c_mask |= 1 << nxt_c
        touched_h_mask |= adj_mask[nxt_c] & h_mask_final

    # Decompose H into connected tree components
    raw_comps: list[tuple[bool, int, int, list[int], list[tuple[int, int]]]] = (
        []
    )
    rem_h = h_mask_final
    while rem_h:
        lsb = rem_h & -rem_h
        start_u = lsb.bit_length() - 1
        comp_nodes: list[int] = [start_u]
        comp_mask = lsb
        rem_h ^= lsb
        q_bfs = [start_u]
        while q_bfs:
            curr = q_bfs.pop(0)
            nbrs = adj_mask[curr] & rem_h
            while nbrs:
                nb_lsb = nbrs & -nbrs
                nb_u = nb_lsb.bit_length() - 1
                nbrs ^= nb_lsb
                rem_h ^= nb_lsb
                comp_mask |= nb_lsb
                comp_nodes.append(nb_u)
                q_bfs.append(nb_u)
        has_keep = keep_c >= 0 and ((comp_mask >> keep_c) & 1) != 0
        if has_keep:
            root_c = keep_c
        else:
            root_c = max(
                comp_nodes,
                key=lambda u: (
                    nf_list[u],
                    (adj_mask[u] & comp_mask).bit_count(),
                    u,
                ),
            )
        bfs_tree = [root_c]
        parent_map = {root_c: -1}
        children_map: dict[int, list[int]] = {root_c: []}
        vis_mask = 1 << root_c
        idx_q = 0
        while idx_q < len(bfs_tree):
            curr = bfs_tree[idx_q]
            idx_q += 1
            nbrs = adj_mask[curr] & comp_mask & ~vis_mask
            while nbrs:
                nb_lsb = nbrs & -nbrs
                nb_u = nb_lsb.bit_length() - 1
                nbrs ^= nb_lsb
                vis_mask |= nb_lsb
                parent_map[nb_u] = curr
                children_map[nb_u] = []
                children_map[curr].append(nb_u)
                bfs_tree.append(nb_u)
        sub_nf_map = {u: nf_list[u] for u in bfs_tree}
        for child_c in reversed(bfs_tree[1:]):
            sub_nf_map[parent_map[child_c]] += sub_nf_map[child_c]
        for u in bfs_tree:
            children_map[u].sort(
                key=lambda ch: (sub_nf_map[ch], nf_list[ch], ch)
            )
        ordered_tree: list[int] = []
        peel_pairs: list[tuple[int, int]] = []
        dfs_stk: list[tuple[int, int]] = [(root_c, 0)]
        while dfs_stk:
            u_cur, st_cur = dfs_stk.pop()
            if st_cur == 0:
                ordered_tree.append(u_cur)
                dfs_stk.append((u_cur, 1))
                for ch_c in reversed(children_map[u_cur]):
                    dfs_stk.append((ch_c, 0))
            elif parent_map[u_cur] >= 0:
                peel_pairs.append((u_cur, parent_map[u_cur]))
        comp_weight = sum(nf_list[u] for u in comp_nodes)
        raw_comps.append(
            (has_keep, comp_weight, root_c, ordered_tree, peel_pairs)
        )

    raw_comps.sort(key=lambda item: (1 if item[0] else 0, item[1], item[2]))

    h_list: list[int] = []
    for _, _, _, bfs_nodes, _ in raw_comps:
        h_list.extend(bfs_nodes)
    core_to_h = {c_u: idx_h for idx_h, c_u in enumerate(h_list)}
    core_to_cut = {c_u: idx_d for idx_d, c_u in enumerate(ordered_c)}

    k_cut = len(ordered_c)
    m_h = len(h_list)
    keep_h = core_to_h[keep_c] if (keep_c >= 0 and keep_c in core_to_h) else -1

    pair_edges: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for e_idx in range(len(edge_u)):
        w = int(edge_w[e_idx])
        if w <= 0:
            continue
        gu = int(edge_u[e_idx])
        gv = int(edge_v[e_idx])
        if gu == gv or gu not in glob_to_core or gv not in glob_to_core:
            continue
        key = (gu, gv) if gu < gv else (gv, gu)
        pair_edges.setdefault(key, []).append(
            (e_idx, w, int(edge_t[e_idx]))
        )

    # 1. C-to-C backward edges
    cc_e_start = np.zeros(max(1, k_cut), dtype=np.int32)
    cc_e_end = np.zeros(max(1, k_cut), dtype=np.int32)
    cc_id_l: list[int] = []
    cc_prev_l: list[int] = []
    cc_w_l: list[int] = []
    cc_t_l: list[int] = []
    cc_hi_l: list[int] = []
    for d in range(k_cut):
        cc_e_start[d] = len(cc_id_l)
        gd = int(core_nodes[ordered_c[d]])
        for d_prev in range(d):
            gp = int(core_nodes[ordered_c[d_prev]])
            key = (gd, gp) if gd < gp else (gp, gd)
            for e_id, w, et in pair_edges.get(key, ()):
                cc_id_l.append(e_id)
                cc_prev_l.append(d_prev)
                cc_w_l.append(w)
                cc_t_l.append(et)
                cc_hi_l.append(1 if gd > gp else 0)
        cc_e_end[d] = len(cc_id_l)

    # 2. C-to-H edges sorted by ascending active_nf[u_h] for fast pruning
    ch_nbr_start = np.zeros(max(1, k_cut), dtype=np.int32)
    ch_nbr_end = np.zeros(max(1, k_cut), dtype=np.int32)
    ch_nbr_uh_l: list[int] = []
    ch_e_start_l: list[int] = []
    ch_e_end_l: list[int] = []
    ch_id_l: list[int] = []
    ch_w_l: list[int] = []
    ch_t_l: list[int] = []
    ch_c_hi_l: list[int] = []
    for d in range(k_cut):
        ch_nbr_start[d] = len(ch_nbr_uh_l)
        c_u = ordered_c[d]
        gd = int(core_nodes[c_u])
        nbr_hs = [
            core_to_h[h_c]
            for h_c in h_list
            if ((adj_mask[c_u] >> h_c) & 1) != 0
        ]
        nbr_hs.sort(key=lambda uh: (nf_list[h_list[uh]], uh))
        for uh in nbr_hs:
            gh = int(core_nodes[h_list[uh]])
            key = (gd, gh) if gd < gh else (gh, gd)
            chans = pair_edges.get(key, [])
            if not chans:
                continue
            ch_nbr_uh_l.append(uh)
            ch_e_start_l.append(len(ch_id_l))
            for e_id, w, et in chans:
                ch_id_l.append(e_id)
                ch_w_l.append(w)
                ch_t_l.append(et)
                ch_c_hi_l.append(1 if gd > gh else 0)
            ch_e_end_l.append(len(ch_id_l))
        ch_nbr_end[d] = len(ch_nbr_uh_l)

    # 3. H forest components and leaf-peeling edges
    n_comp = len(raw_comps)
    comp_root_h = np.zeros(max(1, n_comp), dtype=np.int32)
    comp_peel_start = np.zeros(max(1, n_comp), dtype=np.int32)
    comp_peel_end = np.zeros(max(1, n_comp), dtype=np.int32)
    hh_child_l: list[int] = []
    hh_parent_l: list[int] = []
    hh_e_start_l: list[int] = []
    hh_e_end_l: list[int] = []
    hh_id_l: list[int] = []
    hh_w_l: list[int] = []
    hh_t_l: list[int] = []
    hh_par_hi_l: list[int] = []
    has_child_h = np.zeros(max(1, m_h), dtype=np.int8)

    for j, (_, _, root_c, _, peel_pairs) in enumerate(raw_comps):
        comp_root_h[j] = core_to_h[root_c]
        comp_peel_start[j] = len(hh_child_l)
        for child_c, par_c in peel_pairs:
            ch_h = core_to_h[child_c]
            pa_h = core_to_h[par_c]
            has_child_h[pa_h] = 1
            gc = int(core_nodes[child_c])
            gp = int(core_nodes[par_c])
            key = (gc, gp) if gc < gp else (gp, gc)
            hh_child_l.append(ch_h)
            hh_parent_l.append(pa_h)
            hh_e_start_l.append(len(hh_id_l))
            for e_id, w, et in pair_edges.get(key, ()):
                hh_id_l.append(e_id)
                hh_w_l.append(w)
                hh_t_l.append(et)
                hh_par_hi_l.append(1 if gp > gc else 0)
            hh_e_end_l.append(len(hh_id_l))
        comp_peel_end[j] = len(hh_child_l)

    internal_slot_h = np.full(max(1, m_h), -1, dtype=np.int32)
    n_int_h = 0
    for uh in range(m_h):
        if has_child_h[uh] == 1:
            internal_slot_h[uh] = n_int_h
            n_int_h += 1

    def _i32(vals: list[int]) -> np.ndarray:
        """Pack `vals` into a non-empty `int32` NumPy array.

        Args:
            vals (list[int]): Integer values to pack.

        Returns:
            np.ndarray: 1D `int32` array (length `>= 1`).
        """
        return (
            np.array(vals, dtype=np.int32)
            if vals
            else np.zeros(1, dtype=np.int32)
        )

    def _i64(vals: list[int]) -> np.ndarray:
        """Pack `vals` into a non-empty `int64` NumPy array.

        Args:
            vals (list[int]): Integer values to pack.

        Returns:
            np.ndarray: 1D `int64` array (length `>= 1`).
        """
        return (
            np.array(vals, dtype=np.int64)
            if vals
            else np.zeros(1, dtype=np.int64)
        )

    def _i8(vals: list[int]) -> np.ndarray:
        """Pack `vals` into a non-empty `int8` NumPy array.

        Args:
            vals (list[int]): Integer values to pack.

        Returns:
            np.ndarray: 1D `int8` array (length `>= 1`).
        """
        return (
            np.array(vals, dtype=np.int8)
            if vals
            else np.zeros(1, dtype=np.int8)
        )

    return {
        "k_cut": k_cut,
        "m_h": m_h,
        "keep_h": keep_h,
        "n_comp": n_comp,
        "n_int_h": n_int_h,
        "n_peel_h": len(hh_child_l),
        "c_idx_arr": _i32(ordered_c),
        "h_idx_arr": _i32(h_list),
        "cc_e_start": cc_e_start,
        "cc_e_end": cc_e_end,
        "cc_e_id": _i32(cc_id_l),
        "cc_e_prev": _i32(cc_prev_l),
        "cc_e_w": _i32(cc_w_l),
        "cc_e_t": _i64(cc_t_l),
        "cc_e_self_hi": _i8(cc_hi_l),
        "ch_nbr_start": ch_nbr_start,
        "ch_nbr_end": ch_nbr_end,
        "ch_nbr_uh": _i32(ch_nbr_uh_l),
        "ch_e_start": _i32(ch_e_start_l),
        "ch_e_end": _i32(ch_e_end_l),
        "ch_e_id": _i32(ch_id_l),
        "ch_e_w": _i32(ch_w_l),
        "ch_e_t": _i64(ch_t_l),
        "ch_e_c_hi": _i8(ch_c_hi_l),
        "internal_slot_h": internal_slot_h,
        "comp_root_h": comp_root_h,
        "comp_peel_start": comp_peel_start,
        "comp_peel_end": comp_peel_end,
        "hh_peel_child": _i32(hh_child_l),
        "hh_peel_parent": _i32(hh_parent_l),
        "hh_e_start": _i32(hh_e_start_l),
        "hh_e_end": _i32(hh_e_end_l),
        "hh_e_id": _i32(hh_id_l),
        "hh_e_w": _i32(hh_w_l),
        "hh_e_t": _i64(hh_t_l),
        "hh_e_par_hi": _i8(hh_par_hi_l),
        "core_to_cut": core_to_cut,
    }


@njit(cache=True)
def _sort_active_h_row_numba(
    idx_row: np.ndarray,
    bdeg_row: np.ndarray,
    fsub_row: np.ndarray,
    n: int,
) -> None:
    """Sort active H-vertex arrays in-place by ascending `bdeg + fsub`.

    Args:
        idx_row (np.ndarray): Active core flux index row `(max_core_nf,)`.
        bdeg_row (np.ndarray): Active base degree row `(max_core_nf,)`.
        fsub_row (np.ndarray): Accumulated child-subtree minimum degree row.
        n (int): Number of active entries at the front of each row.
    """
    if n <= 1:
        return
    already = True
    prev_k = bdeg_row[0] + fsub_row[0]
    for i in range(1, n):
        cur_k = bdeg_row[i] + fsub_row[i]
        if cur_k < prev_k:
            already = False
            break
        prev_k = cur_k
    if already:
        return
    gaps = (701, 301, 132, 57, 23, 10, 4, 1)
    gap = 1
    while gap < n // 3:
        gap = gap * 3 + 1
    while gap > 701:
        for i in range(gap, n):
            ti = idx_row[i]
            tb = bdeg_row[i]
            tf = fsub_row[i]
            tk = tb + tf
            j = i
            while j >= gap and (bdeg_row[j - gap] + fsub_row[j - gap]) > tk:
                idx_row[j] = idx_row[j - gap]
                bdeg_row[j] = bdeg_row[j - gap]
                fsub_row[j] = fsub_row[j - gap]
                j -= gap
            idx_row[j] = ti
            bdeg_row[j] = tb
            fsub_row[j] = tf
        gap //= 3
    for g in gaps:
        if g >= n:
            continue
        for i in range(g, n):
            ti = idx_row[i]
            tb = bdeg_row[i]
            tf = fsub_row[i]
            tk = tb + tf
            j = i
            while j >= g and (bdeg_row[j - g] + fsub_row[j - g]) > tk:
                idx_row[j] = idx_row[j - g]
                bdeg_row[j] = bdeg_row[j - g]
                fsub_row[j] = fsub_row[j - g]
                j -= g
            idx_row[j] = ti
            bdeg_row[j] = tb
            fsub_row[j] = tf


@njit(cache=True)
def _sort_v_ord_by_sf_numba(
    sf_row: np.ndarray,
    v_ord: np.ndarray,
    n: int,
) -> None:
    """Sort `v_ord[:n]` in-place by ascending `sf_row[v_ord[i]]`.

    Args:
        sf_row (np.ndarray): First non-zero polynomial column per active flux.
        v_ord (np.ndarray): Permutation buffer of active child indices.
        n (int): Number of valid entries in `v_ord`.
    """
    if n <= 1:
        return
    already = True
    prev_k = sf_row[v_ord[0]]
    for i in range(1, n):
        cur_k = sf_row[v_ord[i]]
        if cur_k < prev_k:
            already = False
            break
        prev_k = cur_k
    if already:
        return
    gaps = (701, 301, 132, 57, 23, 10, 4, 1)
    gap = 1
    while gap < n // 3:
        gap = gap * 3 + 1
    while gap > 701:
        for i in range(gap, n):
            tv = v_ord[i]
            tk = sf_row[tv]
            j = i
            while j >= gap and sf_row[v_ord[j - gap]] > tk:
                v_ord[j] = v_ord[j - gap]
                j -= gap
            v_ord[j] = tv
        gap //= 3
    for g in gaps:
        if g >= n:
            continue
        for i in range(g, n):
            tv = v_ord[i]
            tk = sf_row[tv]
            j = i
            while j >= g and sf_row[v_ord[j - g]] > tk:
                v_ord[j] = v_ord[j - g]
                j -= g
            v_ord[j] = tv


@njit(cache=True)
def _conditioned_forest_dp_worker_numba(
    w_id: int,
    n_workers: int,
    order_2x: int,
    eff_order_2x: int,
    offset: int,
    dp_offset: int,
    wlen: int,
    arr_size: int,
    flux_scale: int,
    is_branch: bool,
    keep_h: int,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
    ranks: np.ndarray,
    flux_arr: np.ndarray,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    core_nodes: np.ndarray,
    core_nf: np.ndarray,
    core_orig_f: np.ndarray,
    core_bdeg: np.ndarray,
    core_span: np.ndarray,
    core_poly: np.ndarray,
    k_cut: int,
    m_h: int,
    n_comp: int,
    n_int_h: int,
    n_peel_h: int,
    c_idx_arr: np.ndarray,
    h_idx_arr: np.ndarray,
    cc_e_start: np.ndarray,
    cc_e_end: np.ndarray,
    cc_e_id: np.ndarray,
    cc_e_prev: np.ndarray,
    cc_e_w: np.ndarray,
    cc_e_t: np.ndarray,
    cc_e_self_hi: np.ndarray,
    ch_nbr_start: np.ndarray,
    ch_nbr_end: np.ndarray,
    ch_nbr_uh: np.ndarray,
    ch_e_start: np.ndarray,
    ch_e_end: np.ndarray,
    ch_e_id: np.ndarray,
    ch_e_w: np.ndarray,
    ch_e_t: np.ndarray,
    ch_e_c_hi: np.ndarray,
    internal_slot_h: np.ndarray,
    comp_root_h: np.ndarray,
    comp_peel_start: np.ndarray,
    comp_peel_end: np.ndarray,
    hh_peel_child: np.ndarray,
    hh_peel_parent: np.ndarray,
    hh_e_start: np.ndarray,
    hh_e_end: np.ndarray,
    hh_e_id: np.ndarray,
    hh_e_w: np.ndarray,
    hh_e_t: np.ndarray,
    hh_e_par_hi: np.ndarray,
    out_buf: np.ndarray,
) -> int:
    """Evaluate a worker stride of cutset states via compressed tree peeling.

    Args:
        w_id (int): Worker index in `0 .. n_workers - 1`.
        n_workers (int): Total parallel worker stride count.
        order_2x (int): Target expansion order in `2 * Delta` units.
        eff_order_2x (int): Effective shifted order bound (`order_2x + shift`).
        offset (int): Caller degree buffer offset.
        dp_offset (int): Internal non-negative polynomial buffer offset.
        wlen (int): Polynomial buffer width per state.
        arr_size (int): Branch output row width.
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
        is_branch (bool): `True` when evaluating a cut-vertex branch.
        keep_h (int): Index of `keep_node_flux` in `H` (`-1` if absent).
        max_cv_shift (int): Maximum non-negative `2*Delta` truncation-order
            allowance (`-min_ext_2x >= 0`) compensating for negative conformal
            dimension contributions from complementary branches at the cut
            vertex.
        cv_shifts (np.ndarray): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex.
        ranks (np.ndarray): Gauge ranks per node.
        flux_arr (np.ndarray): Monopole flux array `(N, max_nf, max_rank)`.
        pot_hi (np.ndarray): Upper-endpoint edge potentials.
        pot_lo (np.ndarray): Lower-endpoint edge potentials.
        core_nodes (np.ndarray): Global node indices of 2-core vertices.
        core_nf (np.ndarray): Active flux counts per 2-core vertex.
        core_orig_f (np.ndarray): Original flux indices for core vertices.
        core_bdeg (np.ndarray): Base shifted degrees per core flux.
        core_span (np.ndarray): Polynomial spans per core flux.
        core_poly (np.ndarray): Peeled local polynomials per core flux.
        k_cut (int): Number of cutset vertices in `C`.
        m_h (int): Number of residual forest vertices in `H`.
        n_comp (int): Number of tree components in `H`.
        n_int_h (int): Number of internal (non-leaf) vertices in `H`.
        n_peel_h (int): Number of directed child-to-parent edges in `H`.
        c_idx_arr (np.ndarray): Core indices of cutset vertices `C`.
        h_idx_arr (np.ndarray): Core indices of forest vertices `H`.
        cc_e_start (np.ndarray): CSR start offsets for `C`-to-`C` edges.
        cc_e_end (np.ndarray): CSR end offsets for `C`-to-`C` edges.
        cc_e_id (np.ndarray): Edge IDs for `C`-to-`C` edges.
        cc_e_prev (np.ndarray): Earlier cutset depth indices for `C`-to-`C`.
        cc_e_w (np.ndarray): Multiplicities for `C`-to-`C` edges.
        cc_e_t (np.ndarray): Packed type bitmasks for `C`-to-`C` edges.
        cc_e_self_hi (np.ndarray): Endpoint orientation flags for `C`-to-`C`.
        ch_nbr_start (np.ndarray): Start offsets of `H` neighbors per `C` depth.
        ch_nbr_end (np.ndarray): End offsets of `H` neighbors per `C` depth.
        ch_nbr_uh (np.ndarray): Target `H`-vertex indices for `C`-to-`H` edges.
        ch_e_start (np.ndarray): CSR start offsets for `C`-to-`H` edge groups.
        ch_e_end (np.ndarray): CSR end offsets for `C`-to-`H` edge groups.
        ch_e_id (np.ndarray): Edge IDs for `C`-to-`H` edges.
        ch_e_w (np.ndarray): Multiplicities for `C`-to-`H` edges.
        ch_e_t (np.ndarray): Packed type bitmasks for `C`-to-`H` edges.
        ch_e_c_hi (np.ndarray): Endpoint orientation flags for `C`-to-`H`.
        internal_slot_h (np.ndarray): Scratch slot index per internal `H` node.
        comp_root_h (np.ndarray): Root `H`-vertex index per tree component.
        comp_peel_start (np.ndarray): Start peel step per tree component.
        comp_peel_end (np.ndarray): End peel step per tree component.
        hh_peel_child (np.ndarray): Child `H`-vertex index per peel step.
        hh_peel_parent (np.ndarray): Parent `H`-vertex index per peel step.
        hh_e_start (np.ndarray): CSR start offsets for `H`-to-`H` tree edges.
        hh_e_end (np.ndarray): CSR end offsets for `H`-to-`H` tree edges.
        hh_e_id (np.ndarray): Edge IDs for `H`-to-`H` tree edges.
        hh_e_w (np.ndarray): Multiplicities for `H`-to-`H` tree edges.
        hh_e_t (np.ndarray): Packed type bitmasks for `H`-to-`H` tree edges.
        hh_e_par_hi (np.ndarray): `1` if parent > child globally, else `0`.
        out_buf (np.ndarray): Worker output accumulator `(out_rows, out_cols)`.

    Returns:
        int: Status code (`0` on success, `3` on `int64` overflow).
    """
    inf_val = np.int64(_PEEL_INF_D2)
    max_core_nf = core_orig_f.shape[1]
    n_cv_shifts = len(cv_shifts)

    c_rem_min = np.zeros(k_cut + 1, dtype=np.int64)
    for d in range(k_cut - 1, -1, -1):
        c_rem_min[d] = c_rem_min[d + 1] + core_bdeg[c_idx_arr[d], 0]

    depth_slot = np.zeros((k_cut + 1, max(1, m_h)), dtype=np.int32)
    h_edim_stack = np.zeros(
        (k_cut + 1, max(1, m_h), max(1, max_core_nf)), dtype=np.int64
    )
    h_min_stack = np.zeros((k_cut + 1, max(1, m_h)), dtype=np.int64)
    sum_h_min_stack = np.zeros(k_cut + 1, dtype=np.int64)
    init_h_sum = np.int64(0)
    for uh in range(m_h):
        m0 = core_bdeg[h_idx_arr[uh], 0]
        h_min_stack[0, uh] = m0
        init_h_sum += m0
    sum_h_min_stack[0] = init_h_sum

    c_series = np.zeros((k_cut + 1, wlen), dtype=np.int64)
    c_first = np.full(k_cut + 1, wlen, dtype=np.int32)
    c_last = np.full(k_cut + 1, -1, dtype=np.int32)
    c_series[0, dp_offset] = 1
    c_first[0] = dp_offset
    c_last[0] = dp_offset

    cut_k_chosen = np.zeros(max(1, k_cut), dtype=np.int32)
    cut_orig_f = np.zeros(max(1, k_cut), dtype=np.int32)

    act_idx = np.empty((max(1, m_h), max(1, max_core_nf)), dtype=np.int32)
    act_bdeg = np.empty((max(1, m_h), max(1, max_core_nf)), dtype=np.int64)
    n_act = np.zeros(max(1, m_h), dtype=np.int32)
    sub_h_min = np.zeros(max(1, m_h), dtype=np.int64)
    rem_child_min = np.zeros(max(1, m_h), dtype=np.int64)
    out_u_min = np.zeros(max(1, m_h), dtype=np.int64)
    inited_h = np.zeros(max(1, m_h), dtype=np.int8)
    f_sub_min = np.zeros((max(1, m_h), max(1, max_core_nf)), dtype=np.int64)
    edge_sub_h = np.zeros(
        (max(1, n_peel_h), max(1, max_core_nf)), dtype=np.int64
    )
    v_ord = np.empty(max(1, max_core_nf), dtype=np.int32)

    s_h = np.zeros(
        (max(1, n_int_h), max(1, max_core_nf), wlen), dtype=np.int64
    )
    sf_h = np.full((max(1, n_int_h), max(1, max_core_nf)), wlen, dtype=np.int32)
    sl_h = np.full((max(1, n_int_h), max(1, max_core_nf)), -1, dtype=np.int32)

    m_buf = np.zeros(wlen, dtype=np.int64)
    conv_buf = np.zeros(wlen, dtype=np.int64)
    comp_poly = np.zeros(wlen, dtype=np.int64)
    run_poly = np.zeros(wlen, dtype=np.int64)
    next_run = np.zeros(wlen, dtype=np.int64)

    if k_cut == 0:
        top_levels = 0
        nf0 = np.int64(1)
        nf1 = np.int64(1)
        total_top = np.int64(1)
    elif k_cut >= 2 and n_workers > 1 and core_nf[c_idx_arr[0]] < 4 * n_workers:
        top_levels = 2
        nf0 = np.int64(core_nf[c_idx_arr[0]])
        nf1 = np.int64(core_nf[c_idx_arr[1]])
        total_top = nf0 * nf1
    else:
        top_levels = 1
        nf0 = np.int64(core_nf[c_idx_arr[0]])
        nf1 = np.int64(1)
        total_top = nf0

    top_k = np.zeros(2, dtype=np.int32)

    for task_id in range(w_id, int(total_top), n_workers):
        if top_levels == 1:
            top_k[0] = np.int32(task_id)
        elif top_levels == 2:
            top_k[0] = np.int32(task_id // nf1)
            top_k[1] = np.int32(task_id % nf1)

        ok_top = True
        for d_top in range(top_levels):
            k_c = int(top_k[d_top])
            c_core = int(c_idx_arr[d_top])
            if (
                np.int64(c_first[d_top] - dp_offset)
                + core_bdeg[c_core, k_c]
                + c_rem_min[d_top + 1]
                + sum_h_min_stack[d_top]
                > eff_order_2x
            ):
                ok_top = False
                break
            c_glob = int(core_nodes[c_core])
            orig_fc = int(core_orig_f[c_core, k_c])
            rc = int(ranks[c_glob])
            cc_edim = np.int64(0)
            for ptr in range(cc_e_start[d_top], cc_e_end[d_top]):
                e_id = cc_e_id[ptr]
                d_prev = cc_e_prev[ptr]
                prev_glob = int(core_nodes[c_idx_arr[d_prev]])
                f_prev = cut_orig_f[d_prev]
                w_e = cc_e_w[ptr]
                et = cc_e_t[ptr]
                if cc_e_self_hi[ptr] == 1:
                    cc_edim += (
                        _div_flux_scale_int64(
                            mixing_dim_2x_numba(
                                flux_arr[c_glob, orig_fc],
                                flux_arr[prev_glob, f_prev],
                                w_e,
                                rc,
                                ranks[prev_glob],
                                et,
                            ),
                            flux_scale,
                        )
                        - pot_hi[e_id, orig_fc]
                        - pot_lo[e_id, f_prev]
                    )
                else:
                    cc_edim += (
                        _div_flux_scale_int64(
                            mixing_dim_2x_numba(
                                flux_arr[prev_glob, f_prev],
                                flux_arr[c_glob, orig_fc],
                                w_e,
                                ranks[prev_glob],
                                rc,
                                et,
                            ),
                            flux_scale,
                        )
                        - pot_hi[e_id, f_prev]
                        - pot_lo[e_id, orig_fc]
                    )
            extra_c = core_bdeg[c_core, k_c] + cc_edim
            min_after_d = (
                np.int64(c_first[d_top] - dp_offset)
                + extra_c
                + c_rem_min[d_top + 1]
            )
            if min_after_d + sum_h_min_stack[d_top] > eff_order_2x:
                ok_top = False
                break

            for uh in range(m_h):
                depth_slot[d_top + 1, uh] = depth_slot[d_top, uh]
                h_min_stack[d_top + 1, uh] = h_min_stack[d_top, uh]
            cur_sum_h = sum_h_min_stack[d_top]
            pruned_h = False
            for p in range(ch_nbr_start[d_top], ch_nbr_end[d_top]):
                uh = int(ch_nbr_uh[p])
                h_core = int(h_idx_arr[uh])
                h_glob = int(core_nodes[h_core])
                rh = int(ranks[h_glob])
                nf_uh = int(core_nf[h_core])
                prev_sl = depth_slot[d_top, uh]
                new_sl = d_top + 1
                depth_slot[d_top + 1, uh] = new_sl
                min_u = inf_val
                for kf in range(nf_uh):
                    orig_fh = int(core_orig_f[h_core, kf])
                    ed = h_edim_stack[prev_sl, uh, kf]
                    for ep in range(ch_e_start[p], ch_e_end[p]):
                        e_id = ch_e_id[ep]
                        w_e = ch_e_w[ep]
                        et = ch_e_t[ep]
                        if ch_e_c_hi[ep] == 1:
                            ed += (
                                _div_flux_scale_int64(
                                    mixing_dim_2x_numba(
                                        flux_arr[c_glob, orig_fc],
                                        flux_arr[h_glob, orig_fh],
                                        w_e,
                                        rc,
                                        rh,
                                        et,
                                    ),
                                    flux_scale,
                                )
                                - pot_hi[e_id, orig_fc]
                                - pot_lo[e_id, orig_fh]
                            )
                        else:
                            ed += (
                                _div_flux_scale_int64(
                                    mixing_dim_2x_numba(
                                        flux_arr[h_glob, orig_fh],
                                        flux_arr[c_glob, orig_fc],
                                        w_e,
                                        rh,
                                        rc,
                                        et,
                                    ),
                                    flux_scale,
                                )
                                - pot_hi[e_id, orig_fh]
                                - pot_lo[e_id, orig_fc]
                            )
                    h_edim_stack[new_sl, uh, kf] = ed
                    tb = core_bdeg[h_core, kf] + ed
                    if tb < min_u:
                        min_u = tb
                cur_sum_h += min_u - h_min_stack[d_top, uh]
                h_min_stack[d_top + 1, uh] = min_u
                if min_after_d + cur_sum_h > eff_order_2x:
                    pruned_h = True
                    break
            if pruned_h:
                ok_top = False
                break
            sum_h_min_stack[d_top + 1] = cur_sum_h

            old_cf = c_first[d_top + 1]
            old_cl = c_last[d_top + 1]
            if old_cf <= old_cl:
                c_series[d_top + 1, old_cf : old_cl + 1] = 0
            pf = c_first[d_top]
            pl = c_last[d_top]
            sp_c = int(core_span[c_core, k_c])
            max_c_col = min(
                wlen - 1,
                int(
                    dp_offset
                    + eff_order_2x
                    - c_rem_min[d_top + 1]
                    - cur_sum_h
                ),
            )
            lim_e1 = min(pl, int(max_c_col - extra_c))
            nf_first = np.int32(wlen)
            nf_last = np.int32(-1)
            for e1 in range(pf, lim_e1 + 1):
                v1 = c_series[d_top, e1]
                if v1 == 0:
                    continue
                lim_e2 = min(sp_c - 1, int(max_c_col - extra_c - e1))
                for e2 in range(lim_e2 + 1):
                    v2 = core_poly[c_core, k_c, e2]
                    if v2 != 0:
                        dst = int(e1 + extra_c + e2)
                        if 0 <= dst < wlen:
                            nv_s, ov_s = _mul_add_int64_checked(
                                c_series[d_top + 1, dst], v1, v2
                            )
                            if ov_s:
                                return 3
                            c_series[d_top + 1, dst] = nv_s
                            if dst < nf_first:
                                nf_first = np.int32(dst)
                            if dst > nf_last:
                                nf_last = np.int32(dst)
            c_first[d_top + 1] = nf_first
            c_last[d_top + 1] = nf_last
            if nf_first > nf_last:
                ok_top = False
                break
            cut_k_chosen[d_top] = k_c
            cut_orig_f[d_top] = orig_fc

        if not ok_top:
            continue

        d = top_levels
        k_c = 0
        while True:
            if d == k_cut:
                c_min_deg = np.int64(c_first[k_cut] - dp_offset)
                tot_h_min = sum_h_min_stack[k_cut]
                if c_min_deg + tot_h_min <= eff_order_2x:
                    all_nonempty = True
                    for uh in range(m_h):
                        sl_uh = depth_slot[k_cut, uh]
                        h_core = int(h_idx_arr[uh])
                        nf_uh = int(core_nf[h_core])
                        other_h = tot_h_min - h_min_stack[k_cut, uh]
                        allow_u = eff_order_2x - c_min_deg - other_h
                        cnt_a = np.int32(0)
                        is_keep_u = is_branch and uh == keep_h
                        for kf in range(nf_uh):
                            if sl_uh == 0 and core_bdeg[h_core, kf] > allow_u:
                                break
                            b_tot = (
                                core_bdeg[h_core, kf]
                                + h_edim_stack[sl_uh, uh, kf]
                            )
                            if b_tot > allow_u:
                                continue
                            if is_keep_u:
                                orig_fk = int(core_orig_f[h_core, kf])
                                sh_k = (
                                    cv_shifts[orig_fk]
                                    if orig_fk < n_cv_shifts
                                    else np.int64(max_cv_shift)
                                )
                                if (
                                    c_min_deg + b_tot + other_h
                                    > np.int64(order_2x) + sh_k
                                ):
                                    continue
                            act_idx[uh, cnt_a] = kf
                            act_bdeg[uh, cnt_a] = b_tot
                            cnt_a += 1
                        if cnt_a == 0:
                            all_nonempty = False
                            break
                        n_act[uh] = cnt_a

                    if all_nonempty:
                        run_first = int(c_first[k_cut])
                        run_last = int(c_last[k_cut])
                        run_poly[:wlen] = 0
                        for idx_r in range(run_first, run_last + 1):
                            run_poly[idx_r] = c_series[k_cut, idx_r]

                        for uh in range(m_h):
                            sub_h_min[uh] = h_min_stack[k_cut, uh]
                            inited_h[uh] = 0
                        for s_p in range(n_peel_h):
                            sub_h_min[hh_peel_parent[s_p]] += sub_h_min[
                                hh_peel_child[s_p]
                            ]

                        rem_comp_min = tot_h_min
                        comp_zero = False
                        for j in range(n_comp):
                            root_h = int(comp_root_h[j])
                            rem_comp_min -= sub_h_min[root_h]
                            p_start = int(comp_peel_start[j])
                            p_end = int(comp_peel_end[j])
                            cur_run_min = np.int64(run_first - dp_offset)

                            if p_start < p_end:
                                f_sub_min[root_h, : n_act[root_h]] = 0
                                rem_child_min[root_h] = (
                                    sub_h_min[root_h]
                                    - h_min_stack[k_cut, root_h]
                                )
                                out_u_min[root_h] = cur_run_min + rem_comp_min
                                for s_p in range(p_start, p_end):
                                    ch_h = int(hh_peel_child[s_p])
                                    f_sub_min[ch_h, : n_act[ch_h]] = 0
                                    rem_child_min[ch_h] = (
                                        sub_h_min[ch_h]
                                        - h_min_stack[k_cut, ch_h]
                                    )
                                    out_u_min[ch_h] = (
                                        cur_run_min
                                        + rem_comp_min
                                        + (sub_h_min[root_h] - sub_h_min[ch_h])
                                    )

                                tree_empty = False
                                for s_p in range(p_start, p_end):
                                    v_h = int(hh_peel_child[s_p])
                                    u_h = int(hh_peel_parent[s_p])
                                    rem_child_min[u_h] -= sub_h_min[v_h]
                                    u_core = int(h_idx_arr[u_h])
                                    v_core = int(h_idx_arr[v_h])
                                    u_glob = int(core_nodes[u_core])
                                    v_glob = int(core_nodes[v_core])
                                    ru = int(ranks[u_glob])
                                    rv = int(ranks[v_glob])
                                    na_u = int(n_act[u_h])
                                    na_v = int(n_act[v_h])
                                    if na_u == 0 or na_v == 0:
                                        tree_empty = True
                                        break
                                    is_keep_u = is_branch and u_h == keep_h
                                    rem_other_u = (
                                        out_u_min[u_h] + rem_child_min[u_h]
                                    )

                                    max_allow_v = -inf_val
                                    for a_u in range(na_u):
                                        if is_keep_u:
                                            kf_u0 = int(act_idx[u_h, a_u])
                                            orig_fu0 = int(
                                                core_orig_f[u_core, kf_u0]
                                            )
                                            sh_k0 = (
                                                cv_shifts[orig_fu0]
                                                if orig_fu0 < n_cv_shifts
                                                else np.int64(max_cv_shift)
                                            )
                                            lim_u0 = np.int64(order_2x) + sh_k0
                                        else:
                                            lim_u0 = np.int64(eff_order_2x)
                                        av_bud = (
                                            lim_u0
                                            - act_bdeg[u_h, a_u]
                                            - f_sub_min[u_h, a_u]
                                            - rem_other_u
                                        )
                                        if av_bud > max_allow_v:
                                            max_allow_v = av_bud

                                    write_v = np.int32(0)
                                    for a_v in range(na_v):
                                        if (
                                            act_bdeg[v_h, a_v]
                                            + f_sub_min[v_h, a_v]
                                            <= max_allow_v
                                        ):
                                            if write_v != a_v:
                                                act_idx[v_h, write_v] = (
                                                    act_idx[v_h, a_v]
                                                )
                                                act_bdeg[v_h, write_v] = (
                                                    act_bdeg[v_h, a_v]
                                                )
                                                f_sub_min[v_h, write_v] = (
                                                    f_sub_min[v_h, a_v]
                                                )
                                            write_v += 1
                                    if write_v == 0:
                                        tree_empty = True
                                        break
                                    n_act[v_h] = write_v
                                    na_v = int(write_v)
                                    _sort_active_h_row_numba(
                                        act_idx[v_h],
                                        act_bdeg[v_h],
                                        f_sub_min[v_h],
                                        na_v,
                                    )

                                    ep_s = int(hh_e_start[s_p])
                                    ep_e = int(hh_e_end[s_p])
                                    write_u = np.int32(0)
                                    for a_u in range(na_u):
                                        kf_u = int(act_idx[u_h, a_u])
                                        orig_fu = int(core_orig_f[u_core, kf_u])
                                        if is_keep_u:
                                            sh_k = (
                                                cv_shifts[orig_fu]
                                                if orig_fu < n_cv_shifts
                                                else np.int64(max_cv_shift)
                                            )
                                            lim_u = np.int64(order_2x) + sh_k
                                        else:
                                            lim_u = np.int64(eff_order_2x)
                                        allow_v_u = (
                                            lim_u
                                            - act_bdeg[u_h, a_u]
                                            - f_sub_min[u_h, a_u]
                                            - rem_other_u
                                        )
                                        best_v = allow_v_u + np.int64(1)
                                        for a_v in range(na_v):
                                            base_v = (
                                                act_bdeg[v_h, a_v]
                                                + f_sub_min[v_h, a_v]
                                            )
                                            if base_v >= best_v:
                                                break
                                            kf_v = int(act_idx[v_h, a_v])
                                            orig_fv = int(
                                                core_orig_f[v_core, kf_v]
                                            )
                                            ed = np.int64(0)
                                            for ep in range(ep_s, ep_e):
                                                e_id = hh_e_id[ep]
                                                w_e = hh_e_w[ep]
                                                et = hh_e_t[ep]
                                                if hh_e_par_hi[ep] == 1:
                                                    ed += (
                                                        _div_flux_scale_int64(
                                                            mixing_dim_2x_numba(
                                                                flux_arr[
                                                                    u_glob,
                                                                    orig_fu,
                                                                ],
                                                                flux_arr[
                                                                    v_glob,
                                                                    orig_fv,
                                                                ],
                                                                w_e,
                                                                ru,
                                                                rv,
                                                                et,
                                                            ),
                                                            flux_scale,
                                                        )
                                                        - pot_hi[e_id, orig_fu]
                                                        - pot_lo[e_id, orig_fv]
                                                    )
                                                else:
                                                    ed += (
                                                        _div_flux_scale_int64(
                                                            mixing_dim_2x_numba(
                                                                flux_arr[
                                                                    v_glob,
                                                                    orig_fv,
                                                                ],
                                                                flux_arr[
                                                                    u_glob,
                                                                    orig_fu,
                                                                ],
                                                                w_e,
                                                                rv,
                                                                ru,
                                                                et,
                                                            ),
                                                            flux_scale,
                                                        )
                                                        - pot_hi[e_id, orig_fv]
                                                        - pot_lo[e_id, orig_fu]
                                                    )
                                            cand_v = base_v + ed
                                            if cand_v < best_v:
                                                best_v = cand_v
                                        if best_v <= allow_v_u:
                                            edge_sub_h[s_p, kf_u] = best_v
                                            new_fsub = (
                                                f_sub_min[u_h, a_u] + best_v
                                            )
                                            act_idx[u_h, write_u] = kf_u
                                            act_bdeg[u_h, write_u] = act_bdeg[
                                                u_h, a_u
                                            ]
                                            f_sub_min[u_h, write_u] = new_fsub
                                            write_u += 1
                                    if write_u == 0:
                                        tree_empty = True
                                        break
                                    n_act[u_h] = write_u

                                if tree_empty:
                                    comp_zero = True
                                    break

                            for s_p in range(p_start, p_end):
                                u_h = int(hh_peel_parent[s_p])
                                if inited_h[u_h] == 0:
                                    inited_h[u_h] = 1
                                    slot_u = int(internal_slot_h[u_h])
                                    u_core = int(h_idx_arr[u_h])
                                    na_u = int(n_act[u_h])
                                    for a_u in range(na_u):
                                        s_h[slot_u, a_u, :wlen] = 0
                                        kf_u = int(act_idx[u_h, a_u])
                                        sp_u = int(core_span[u_core, kf_u])
                                        base_u = int(
                                            dp_offset + act_bdeg[u_h, a_u]
                                        )
                                        uf = wlen
                                        ul = -1
                                        for e2 in range(sp_u):
                                            cv_u = core_poly[u_core, kf_u, e2]
                                            if cv_u != 0:
                                                col_u = base_u + e2
                                                if 0 <= col_u < wlen:
                                                    s_h[
                                                        slot_u, a_u, col_u
                                                    ] = cv_u
                                                    if col_u < uf:
                                                        uf = col_u
                                                    if col_u > ul:
                                                        ul = col_u
                                        sf_h[slot_u, a_u] = uf
                                        sl_h[slot_u, a_u] = ul

                            for s_p in range(p_start, p_end):
                                v_h = int(hh_peel_child[s_p])
                                u_h = int(hh_peel_parent[s_p])
                                slot_u = int(internal_slot_h[u_h])
                                slot_v = int(internal_slot_h[v_h])
                                u_core = int(h_idx_arr[u_h])
                                v_core = int(h_idx_arr[v_h])
                                u_glob = int(core_nodes[u_core])
                                v_glob = int(core_nodes[v_core])
                                ru = int(ranks[u_glob])
                                rv = int(ranks[v_glob])
                                na_u = int(n_act[u_h])
                                na_v = int(n_act[v_h])
                                is_keep_u = is_branch and u_h == keep_h
                                ep_s = int(hh_e_start[s_p])
                                ep_e = int(hh_e_end[s_p])
                                cnt_vo = np.int32(0)
                                if slot_v >= 0:
                                    for a_v in range(na_v):
                                        if (
                                            sf_h[slot_v, a_v]
                                            <= sl_h[slot_v, a_v]
                                        ):
                                            v_ord[cnt_vo] = a_v
                                            cnt_vo += 1
                                    _sort_v_ord_by_sf_numba(
                                        sf_h[slot_v], v_ord, int(cnt_vo)
                                    )

                                for a_u in range(na_u):
                                    kf_u = int(act_idx[u_h, a_u])
                                    rem_sub_u = (
                                        f_sub_min[u_h, a_u]
                                        - edge_sub_h[s_p, kf_u]
                                    )
                                    f_sub_min[u_h, a_u] = rem_sub_u
                                    uf = int(sf_h[slot_u, a_u])
                                    ul = int(sl_h[slot_u, a_u])
                                    if uf > ul:
                                        continue
                                    orig_fu = int(core_orig_f[u_core, kf_u])
                                    if is_keep_u:
                                        sh_k = (
                                            cv_shifts[orig_fu]
                                            if orig_fu < n_cv_shifts
                                            else np.int64(max_cv_shift)
                                        )
                                        lim_u = np.int64(order_2x) + sh_k
                                    else:
                                        lim_u = np.int64(eff_order_2x)
                                    max_u_col = min(
                                        wlen - 1,
                                        int(
                                            dp_offset
                                            + lim_u
                                            - out_u_min[u_h]
                                            - rem_sub_u
                                        ),
                                    )
                                    if uf > max_u_col:
                                        s_h[slot_u, a_u, uf : ul + 1] = 0
                                        sf_h[slot_u, a_u] = wlen
                                        sl_h[slot_u, a_u] = -1
                                        continue
                                    max_m_col = dp_offset + (max_u_col - uf)
                                    mf = wlen
                                    ml = -1

                                    if slot_v < 0:
                                        for a_v in range(na_v):
                                            bv = act_bdeg[v_h, a_v]
                                            if dp_offset + bv > max_m_col:
                                                break
                                            kf_v = int(act_idx[v_h, a_v])
                                            orig_fv = int(
                                                core_orig_f[v_core, kf_v]
                                            )
                                            ed = np.int64(0)
                                            for ep in range(ep_s, ep_e):
                                                e_id = hh_e_id[ep]
                                                w_e = hh_e_w[ep]
                                                et = hh_e_t[ep]
                                                if hh_e_par_hi[ep] == 1:
                                                    ed += (
                                                        _div_flux_scale_int64(
                                                            mixing_dim_2x_numba(
                                                                flux_arr[
                                                                    u_glob,
                                                                    orig_fu,
                                                                ],
                                                                flux_arr[
                                                                    v_glob,
                                                                    orig_fv,
                                                                ],
                                                                w_e,
                                                                ru,
                                                                rv,
                                                                et,
                                                            ),
                                                            flux_scale,
                                                        )
                                                        - pot_hi[e_id, orig_fu]
                                                        - pot_lo[e_id, orig_fv]
                                                    )
                                                else:
                                                    ed += (
                                                        _div_flux_scale_int64(
                                                            mixing_dim_2x_numba(
                                                                flux_arr[
                                                                    v_glob,
                                                                    orig_fv,
                                                                ],
                                                                flux_arr[
                                                                    u_glob,
                                                                    orig_fu,
                                                                ],
                                                                w_e,
                                                                rv,
                                                                ru,
                                                                et,
                                                            ),
                                                            flux_scale,
                                                        )
                                                        - pot_hi[e_id, orig_fv]
                                                        - pot_lo[e_id, orig_fu]
                                                    )
                                            base_m = int(dp_offset + bv + ed)
                                            if base_m > max_m_col:
                                                continue
                                            sp_v = int(core_span[v_core, kf_v])
                                            lim_e2 = min(
                                                sp_v - 1, max_m_col - base_m
                                            )
                                            for e2 in range(lim_e2 + 1):
                                                cv_v = core_poly[
                                                    v_core, kf_v, e2
                                                ]
                                                if cv_v != 0:
                                                    mc = base_m + e2
                                                    if 0 <= mc < wlen:
                                                        nv_m, ov_m = (
                                                            _add_int64_checked(
                                                                m_buf[mc], cv_v
                                                            )
                                                        )
                                                        if ov_m:
                                                            return 3
                                                        m_buf[mc] = nv_m
                                                        if mc < mf:
                                                            mf = mc
                                                        if mc > ml:
                                                            ml = mc
                                    else:
                                        for k_vo in range(cnt_vo):
                                            a_v = int(v_ord[k_vo])
                                            vf = int(sf_h[slot_v, a_v])
                                            if vf > max_m_col:
                                                break
                                            vl = int(sl_h[slot_v, a_v])
                                            kf_v = int(act_idx[v_h, a_v])
                                            orig_fv = int(
                                                core_orig_f[v_core, kf_v]
                                            )
                                            ed = np.int64(0)
                                            for ep in range(ep_s, ep_e):
                                                e_id = hh_e_id[ep]
                                                w_e = hh_e_w[ep]
                                                et = hh_e_t[ep]
                                                if hh_e_par_hi[ep] == 1:
                                                    ed += (
                                                        _div_flux_scale_int64(
                                                            mixing_dim_2x_numba(
                                                                flux_arr[
                                                                    u_glob,
                                                                    orig_fu,
                                                                ],
                                                                flux_arr[
                                                                    v_glob,
                                                                    orig_fv,
                                                                ],
                                                                w_e,
                                                                ru,
                                                                rv,
                                                                et,
                                                            ),
                                                            flux_scale,
                                                        )
                                                        - pot_hi[e_id, orig_fu]
                                                        - pot_lo[e_id, orig_fv]
                                                    )
                                                else:
                                                    ed += (
                                                        _div_flux_scale_int64(
                                                            mixing_dim_2x_numba(
                                                                flux_arr[
                                                                    v_glob,
                                                                    orig_fv,
                                                                ],
                                                                flux_arr[
                                                                    u_glob,
                                                                    orig_fu,
                                                                ],
                                                                w_e,
                                                                rv,
                                                                ru,
                                                                et,
                                                            ),
                                                            flux_scale,
                                                        )
                                                        - pot_hi[e_id, orig_fv]
                                                        - pot_lo[e_id, orig_fu]
                                                    )
                                            if vf + ed > max_m_col:
                                                continue
                                            lim_v = min(
                                                vl, int(max_m_col - ed)
                                            )
                                            for ev_c in range(vf, lim_v + 1):
                                                cv_v = s_h[slot_v, a_v, ev_c]
                                                if cv_v != 0:
                                                    mc = int(ev_c + ed)
                                                    if 0 <= mc < wlen:
                                                        nv_m, ov_m = (
                                                            _add_int64_checked(
                                                                m_buf[mc], cv_v
                                                            )
                                                        )
                                                        if ov_m:
                                                            return 3
                                                        m_buf[mc] = nv_m
                                                        if mc < mf:
                                                            mf = mc
                                                        if mc > ml:
                                                            ml = mc

                                    if mf > ml:
                                        s_h[slot_u, a_u, uf : ul + 1] = 0
                                        sf_h[slot_u, a_u] = wlen
                                        sl_h[slot_u, a_u] = -1
                                        continue

                                    nf_u_new = wlen
                                    nl_u_new = -1
                                    lim_eu = min(
                                        ul, dp_offset + max_u_col - mf
                                    )
                                    for eu_c in range(uf, lim_eu + 1):
                                        cu_v = s_h[slot_u, a_u, eu_c]
                                        if cu_v == 0:
                                            continue
                                        lim_mc = min(
                                            ml, dp_offset + max_u_col - eu_c
                                        )
                                        for mc in range(mf, lim_mc + 1):
                                            cm_v = m_buf[mc]
                                            if cm_v != 0:
                                                dst = eu_c + mc - dp_offset
                                                if 0 <= dst <= max_u_col:
                                                    nv_c, ov_c = (
                                                        _mul_add_int64_checked(
                                                            conv_buf[dst],
                                                            cu_v,
                                                            cm_v,
                                                        )
                                                    )
                                                    if ov_c:
                                                        return 3
                                                    conv_buf[dst] = nv_c
                                                    if dst < nf_u_new:
                                                        nf_u_new = dst
                                                    if dst > nl_u_new:
                                                        nl_u_new = dst

                                    m_buf[mf : ml + 1] = 0
                                    s_h[slot_u, a_u, uf : ul + 1] = 0
                                    act_f_u = wlen
                                    act_l_u = -1
                                    if nf_u_new <= nl_u_new:
                                        for dst in range(
                                            nf_u_new, nl_u_new + 1
                                        ):
                                            val_d = conv_buf[dst]
                                            conv_buf[dst] = 0
                                            s_h[slot_u, a_u, dst] = val_d
                                            if val_d != 0:
                                                if dst < act_f_u:
                                                    act_f_u = dst
                                                if dst > act_l_u:
                                                    act_l_u = dst
                                    sf_h[slot_u, a_u] = act_f_u
                                    sl_h[slot_u, a_u] = act_l_u

                            slot_r = int(internal_slot_h[root_h])
                            r_core = int(h_idx_arr[root_h])
                            na_r = int(n_act[root_h])

                            if is_branch and root_h == keep_h:
                                for a_r in range(na_r):
                                    kf_r = int(act_idx[root_h, a_r])
                                    orig_fk = int(core_orig_f[r_core, kf_r])
                                    sh_k = (
                                        cv_shifts[orig_fk]
                                        if orig_fk < n_cv_shifts
                                        else np.int64(max_cv_shift)
                                    )
                                    max_col = min(
                                        wlen - 1,
                                        int(
                                            dp_offset
                                            + np.int64(order_2x)
                                            + sh_k
                                        ),
                                    )
                                    if slot_r < 0:
                                        base_r = int(
                                            dp_offset + act_bdeg[root_h, a_r]
                                        )
                                        sp_r = int(core_span[r_core, kf_r])
                                        for e1 in range(
                                            run_first, run_last + 1
                                        ):
                                            rv1 = run_poly[e1]
                                            if rv1 == 0:
                                                continue
                                            lim_e2 = min(
                                                sp_r - 1,
                                                dp_offset
                                                + max_col
                                                - e1
                                                - base_r,
                                            )
                                            for e2 in range(lim_e2 + 1):
                                                rv2 = core_poly[
                                                    r_core, kf_r, e2
                                                ]
                                                if rv2 != 0:
                                                    dst_c = (
                                                        e1
                                                        + base_r
                                                        + e2
                                                        - 2 * dp_offset
                                                        + offset
                                                    )
                                                    if 0 <= dst_c < arr_size:
                                                        nv_o, ov_o = (
                                                            _mul_add_int64_checked(
                                                                out_buf[
                                                                    orig_fk,
                                                                    dst_c,
                                                                ],
                                                                rv1,
                                                                rv2,
                                                            )
                                                        )
                                                        if ov_o:
                                                            return 3
                                                        out_buf[
                                                            orig_fk, dst_c
                                                        ] = nv_o
                                    else:
                                        rf = int(sf_h[slot_r, a_r])
                                        rl = int(sl_h[slot_r, a_r])
                                        if rf > rl:
                                            continue
                                        for e1 in range(
                                            run_first, run_last + 1
                                        ):
                                            rv1 = run_poly[e1]
                                            if rv1 == 0:
                                                continue
                                            lim_r = min(
                                                rl, dp_offset + max_col - e1
                                            )
                                            for e2 in range(rf, lim_r + 1):
                                                rv2 = s_h[slot_r, a_r, e2]
                                                if rv2 != 0:
                                                    dst_c = (
                                                        e1
                                                        + e2
                                                        - 2 * dp_offset
                                                        + offset
                                                    )
                                                    if 0 <= dst_c < arr_size:
                                                        nv_o, ov_o = (
                                                            _mul_add_int64_checked(
                                                                out_buf[
                                                                    orig_fk,
                                                                    dst_c,
                                                                ],
                                                                rv1,
                                                                rv2,
                                                            )
                                                        )
                                                        if ov_o:
                                                            return 3
                                                        out_buf[
                                                            orig_fk, dst_c
                                                        ] = nv_o
                            else:
                                max_comp_col = min(
                                    wlen - 1,
                                    int(
                                        dp_offset
                                        + eff_order_2x
                                        - cur_run_min
                                        - rem_comp_min
                                    ),
                                )
                                cf = wlen
                                cl = -1
                                if slot_r < 0:
                                    for a_r in range(na_r):
                                        base_r = int(
                                            dp_offset + act_bdeg[root_h, a_r]
                                        )
                                        if base_r > max_comp_col:
                                            continue
                                        kf_r = int(act_idx[root_h, a_r])
                                        sp_r = int(core_span[r_core, kf_r])
                                        lim_e2 = min(
                                            sp_r - 1, max_comp_col - base_r
                                        )
                                        for e2 in range(lim_e2 + 1):
                                            cv_r = core_poly[r_core, kf_r, e2]
                                            if cv_r != 0:
                                                cc = base_r + e2
                                                if 0 <= cc < wlen:
                                                    nv_cp, ov_cp = (
                                                        _add_int64_checked(
                                                            comp_poly[cc], cv_r
                                                        )
                                                    )
                                                    if ov_cp:
                                                        return 3
                                                    comp_poly[cc] = nv_cp
                                                    if cc < cf:
                                                        cf = cc
                                                    if cc > cl:
                                                        cl = cc
                                else:
                                    for a_r in range(na_r):
                                        rf = int(sf_h[slot_r, a_r])
                                        rl = int(sl_h[slot_r, a_r])
                                        if rf > rl or rf > max_comp_col:
                                            continue
                                        lim_r = min(rl, max_comp_col)
                                        for cc in range(rf, lim_r + 1):
                                            cv_r = s_h[slot_r, a_r, cc]
                                            if cv_r != 0:
                                                nv_cp, ov_cp = (
                                                    _add_int64_checked(
                                                        comp_poly[cc], cv_r
                                                    )
                                                )
                                                if ov_cp:
                                                    return 3
                                                comp_poly[cc] = nv_cp
                                                if cc < cf:
                                                    cf = cc
                                                if cc > cl:
                                                    cl = cc

                                if cf > cl:
                                    comp_zero = True
                                    break

                                max_next_col = min(
                                    wlen - 1,
                                    int(
                                        dp_offset
                                        + eff_order_2x
                                        - rem_comp_min
                                    ),
                                )
                                nrf = wlen
                                nrl = -1
                                lim_e1 = min(
                                    run_last, dp_offset + max_next_col - cf
                                )
                                for e1 in range(run_first, lim_e1 + 1):
                                    rv1 = run_poly[e1]
                                    if rv1 == 0:
                                        continue
                                    lim_e2 = min(
                                        cl, dp_offset + max_next_col - e1
                                    )
                                    for e2 in range(cf, lim_e2 + 1):
                                        rv2 = comp_poly[e2]
                                        if rv2 != 0:
                                            dst = e1 + e2 - dp_offset
                                            if 0 <= dst <= max_next_col:
                                                nv_nr, ov_nr = (
                                                    _mul_add_int64_checked(
                                                        next_run[dst], rv1, rv2
                                                    )
                                                )
                                                if ov_nr:
                                                    return 3
                                                next_run[dst] = nv_nr
                                                if dst < nrf:
                                                    nrf = dst
                                                if dst > nrl:
                                                    nrl = dst
                                comp_poly[cf : cl + 1] = 0
                                run_poly[run_first : run_last + 1] = 0
                                act_rf = wlen
                                act_rl = -1
                                if nrf <= nrl:
                                    for dst in range(nrf, nrl + 1):
                                        vr = next_run[dst]
                                        next_run[dst] = 0
                                        run_poly[dst] = vr
                                        if vr != 0:
                                            if dst < act_rf:
                                                act_rf = dst
                                            if dst > act_rl:
                                                act_rl = dst
                                run_first = act_rf
                                run_last = act_rl
                                if run_first > run_last:
                                    comp_zero = True
                                    break

                        if not comp_zero and not is_branch:
                            for e in range(order_2x + 1):
                                col = dp_offset + e
                                if run_first <= col <= run_last:
                                    vr = run_poly[col]
                                    if vr != 0:
                                        nv_o, ov_o = _add_int64_checked(
                                            out_buf[0, e], vr
                                        )
                                        if ov_o:
                                            return 3
                                        out_buf[0, e] = nv_o

                d -= 1
                if d < top_levels:
                    break
                k_c = int(cut_k_chosen[d]) + 1
                continue

            c_core = int(c_idx_arr[d])
            if k_c >= core_nf[c_core]:
                d -= 1
                if d < top_levels:
                    break
                k_c = int(cut_k_chosen[d]) + 1
                continue

            if (
                np.int64(c_first[d] - dp_offset)
                + core_bdeg[c_core, k_c]
                + c_rem_min[d + 1]
                + sum_h_min_stack[d]
                > eff_order_2x
            ):
                d -= 1
                if d < top_levels:
                    break
                k_c = int(cut_k_chosen[d]) + 1
                continue

            c_glob = int(core_nodes[c_core])
            orig_fc = int(core_orig_f[c_core, k_c])
            rc = int(ranks[c_glob])
            cc_edim = np.int64(0)
            for ptr in range(cc_e_start[d], cc_e_end[d]):
                e_id = cc_e_id[ptr]
                d_prev = cc_e_prev[ptr]
                prev_glob = int(core_nodes[c_idx_arr[d_prev]])
                f_prev = cut_orig_f[d_prev]
                w_e = cc_e_w[ptr]
                et = cc_e_t[ptr]
                if cc_e_self_hi[ptr] == 1:
                    cc_edim += (
                        _div_flux_scale_int64(
                            mixing_dim_2x_numba(
                                flux_arr[c_glob, orig_fc],
                                flux_arr[prev_glob, f_prev],
                                w_e,
                                rc,
                                ranks[prev_glob],
                                et,
                            ),
                            flux_scale,
                        )
                        - pot_hi[e_id, orig_fc]
                        - pot_lo[e_id, f_prev]
                    )
                else:
                    cc_edim += (
                        _div_flux_scale_int64(
                            mixing_dim_2x_numba(
                                flux_arr[prev_glob, f_prev],
                                flux_arr[c_glob, orig_fc],
                                w_e,
                                ranks[prev_glob],
                                rc,
                                et,
                            ),
                            flux_scale,
                        )
                        - pot_hi[e_id, f_prev]
                        - pot_lo[e_id, orig_fc]
                    )
            extra_c = core_bdeg[c_core, k_c] + cc_edim
            min_after_d = (
                np.int64(c_first[d] - dp_offset) + extra_c + c_rem_min[d + 1]
            )
            if min_after_d + sum_h_min_stack[d] > eff_order_2x:
                k_c += 1
                continue

            for uh in range(m_h):
                depth_slot[d + 1, uh] = depth_slot[d, uh]
                h_min_stack[d + 1, uh] = h_min_stack[d, uh]
            cur_sum_h = sum_h_min_stack[d]
            pruned_h = False
            for p in range(ch_nbr_start[d], ch_nbr_end[d]):
                uh = int(ch_nbr_uh[p])
                h_core = int(h_idx_arr[uh])
                h_glob = int(core_nodes[h_core])
                rh = int(ranks[h_glob])
                nf_uh = int(core_nf[h_core])
                prev_sl = depth_slot[d, uh]
                new_sl = d + 1
                depth_slot[d + 1, uh] = new_sl
                min_u = inf_val
                for kf in range(nf_uh):
                    orig_fh = int(core_orig_f[h_core, kf])
                    ed = h_edim_stack[prev_sl, uh, kf]
                    for ep in range(ch_e_start[p], ch_e_end[p]):
                        e_id = ch_e_id[ep]
                        w_e = ch_e_w[ep]
                        et = ch_e_t[ep]
                        if ch_e_c_hi[ep] == 1:
                            ed += (
                                _div_flux_scale_int64(
                                    mixing_dim_2x_numba(
                                        flux_arr[c_glob, orig_fc],
                                        flux_arr[h_glob, orig_fh],
                                        w_e,
                                        rc,
                                        rh,
                                        et,
                                    ),
                                    flux_scale,
                                )
                                - pot_hi[e_id, orig_fc]
                                - pot_lo[e_id, orig_fh]
                            )
                        else:
                            ed += (
                                _div_flux_scale_int64(
                                    mixing_dim_2x_numba(
                                        flux_arr[h_glob, orig_fh],
                                        flux_arr[c_glob, orig_fc],
                                        w_e,
                                        rh,
                                        rc,
                                        et,
                                    ),
                                    flux_scale,
                                )
                                - pot_hi[e_id, orig_fh]
                                - pot_lo[e_id, orig_fc]
                            )
                    h_edim_stack[new_sl, uh, kf] = ed
                    tb = core_bdeg[h_core, kf] + ed
                    if tb < min_u:
                        min_u = tb
                cur_sum_h += min_u - h_min_stack[d, uh]
                h_min_stack[d + 1, uh] = min_u
                if min_after_d + cur_sum_h > eff_order_2x:
                    pruned_h = True
                    break
            if pruned_h:
                k_c += 1
                continue
            sum_h_min_stack[d + 1] = cur_sum_h

            old_cf = c_first[d + 1]
            old_cl = c_last[d + 1]
            if old_cf <= old_cl:
                c_series[d + 1, old_cf : old_cl + 1] = 0
            pf = c_first[d]
            pl = c_last[d]
            sp_c = int(core_span[c_core, k_c])
            max_c_col = min(
                wlen - 1,
                int(dp_offset + eff_order_2x - c_rem_min[d + 1] - cur_sum_h),
            )
            lim_e1 = min(pl, int(max_c_col - extra_c))
            nf_first = np.int32(wlen)
            nf_last = np.int32(-1)
            for e1 in range(pf, lim_e1 + 1):
                v1 = c_series[d, e1]
                if v1 == 0:
                    continue
                lim_e2 = min(sp_c - 1, int(max_c_col - extra_c - e1))
                for e2 in range(lim_e2 + 1):
                    v2 = core_poly[c_core, k_c, e2]
                    if v2 != 0:
                        dst = int(e1 + extra_c + e2)
                        if 0 <= dst < wlen:
                            nv_s, ov_s = _mul_add_int64_checked(
                                c_series[d + 1, dst], v1, v2
                            )
                            if ov_s:
                                return 3
                            c_series[d + 1, dst] = nv_s
                            if dst < nf_first:
                                nf_first = np.int32(dst)
                            if dst > nf_last:
                                nf_last = np.int32(dst)
            c_first[d + 1] = nf_first
            c_last[d + 1] = nf_last
            if nf_first > nf_last:
                k_c += 1
                continue
            cut_k_chosen[d] = k_c
            cut_orig_f[d] = orig_fc
            d += 1
            k_c = 0

    return 0


@njit(parallel=True, cache=True)
def _conditioned_forest_dp_parallel_numba(
    n_workers: int,
    order_2x: int,
    eff_order_2x: int,
    offset: int,
    dp_offset: int,
    wlen: int,
    arr_size: int,
    flux_scale: int,
    is_branch: bool,
    keep_h: int,
    max_cv_shift: int,
    cv_shifts: np.ndarray,
    ranks: np.ndarray,
    flux_arr: np.ndarray,
    pot_hi: np.ndarray,
    pot_lo: np.ndarray,
    core_nodes: np.ndarray,
    core_nf: np.ndarray,
    core_orig_f: np.ndarray,
    core_bdeg: np.ndarray,
    core_span: np.ndarray,
    core_poly: np.ndarray,
    k_cut: int,
    m_h: int,
    n_comp: int,
    n_int_h: int,
    n_peel_h: int,
    c_idx_arr: np.ndarray,
    h_idx_arr: np.ndarray,
    cc_e_start: np.ndarray,
    cc_e_end: np.ndarray,
    cc_e_id: np.ndarray,
    cc_e_prev: np.ndarray,
    cc_e_w: np.ndarray,
    cc_e_t: np.ndarray,
    cc_e_self_hi: np.ndarray,
    ch_nbr_start: np.ndarray,
    ch_nbr_end: np.ndarray,
    ch_nbr_uh: np.ndarray,
    ch_e_start: np.ndarray,
    ch_e_end: np.ndarray,
    ch_e_id: np.ndarray,
    ch_e_w: np.ndarray,
    ch_e_t: np.ndarray,
    ch_e_c_hi: np.ndarray,
    internal_slot_h: np.ndarray,
    comp_root_h: np.ndarray,
    comp_peel_start: np.ndarray,
    comp_peel_end: np.ndarray,
    hh_peel_child: np.ndarray,
    hh_peel_parent: np.ndarray,
    hh_e_start: np.ndarray,
    hh_e_end: np.ndarray,
    hh_e_id: np.ndarray,
    hh_e_w: np.ndarray,
    hh_e_t: np.ndarray,
    hh_e_par_hi: np.ndarray,
    kf_size: int,
) -> tuple[np.ndarray, int]:
    """Parallel wrapper sharding cutset states across `n_workers` threads.

    Args:
        n_workers (int): Number of parallel worker threads.
        order_2x (int): Target expansion order in `2 * Delta` units.
        eff_order_2x (int): Effective shifted order bound.
        offset (int): Caller degree buffer offset.
        dp_offset (int): Internal non-negative polynomial buffer offset.
        wlen (int): Polynomial buffer width per state.
        arr_size (int): Branch output row width.
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
        is_branch (bool): `True` when evaluating a cut-vertex branch.
        keep_h (int): Index of `keep_node_flux` in `H` (`-1` if absent).
        max_cv_shift (int): Maximum non-negative `2*Delta` truncation-order
            allowance (`-min_ext_2x >= 0`) compensating for negative conformal
            dimension contributions from complementary branches at the cut
            vertex.
        cv_shifts (np.ndarray): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex.
        ranks (np.ndarray): Gauge ranks per node.
        flux_arr (np.ndarray): Monopole flux array `(N, max_nf, max_rank)`.
        pot_hi (np.ndarray): Upper-endpoint edge potentials.
        pot_lo (np.ndarray): Lower-endpoint edge potentials.
        core_nodes (np.ndarray): Global node indices of 2-core vertices.
        core_nf (np.ndarray): Active flux counts per 2-core vertex.
        core_orig_f (np.ndarray): Original flux indices for core vertices.
        core_bdeg (np.ndarray): Base shifted degrees per core flux.
        core_span (np.ndarray): Polynomial spans per core flux.
        core_poly (np.ndarray): Peeled local polynomials per core flux.
        k_cut (int): Number of cutset vertices in `C`.
        m_h (int): Number of residual forest vertices in `H`.
        n_comp (int): Number of tree components in `H`.
        n_int_h (int): Number of internal vertices in `H`.
        n_peel_h (int): Number of directed child-to-parent edges in `H`.
        c_idx_arr (np.ndarray): Core indices of cutset vertices `C`.
        h_idx_arr (np.ndarray): Core indices of forest vertices `H`.
        cc_e_start (np.ndarray): CSR start offsets for `C`-to-`C` edges.
        cc_e_end (np.ndarray): CSR end offsets for `C`-to-`C` edges.
        cc_e_id (np.ndarray): Edge IDs for `C`-to-`C` edges.
        cc_e_prev (np.ndarray): Earlier cutset depth indices for `C`-to-`C`.
        cc_e_w (np.ndarray): Multiplicities for `C`-to-`C` edges.
        cc_e_t (np.ndarray): Packed type bitmasks for `C`-to-`C` edges.
        cc_e_self_hi (np.ndarray): Endpoint orientation flags for `C`-to-`C`.
        ch_nbr_start (np.ndarray): Start offsets of `H` neighbors per `C` depth.
        ch_nbr_end (np.ndarray): End offsets of `H` neighbors per `C` depth.
        ch_nbr_uh (np.ndarray): Target `H`-vertex indices for `C`-to-`H` edges.
        ch_e_start (np.ndarray): CSR start offsets for `C`-to-`H` edge groups.
        ch_e_end (np.ndarray): CSR end offsets for `C`-to-`H` edge groups.
        ch_e_id (np.ndarray): Edge IDs for `C`-to-`H` edges.
        ch_e_w (np.ndarray): Multiplicities for `C`-to-`H` edges.
        ch_e_t (np.ndarray): Packed type bitmasks for `C`-to-`H` edges.
        ch_e_c_hi (np.ndarray): Endpoint orientation flags for `C`-to-`H`.
        internal_slot_h (np.ndarray): Scratch slot index per internal `H` node.
        comp_root_h (np.ndarray): Root `H`-vertex index per tree component.
        comp_peel_start (np.ndarray): Start peel step per tree component.
        comp_peel_end (np.ndarray): End peel step per tree component.
        hh_peel_child (np.ndarray): Child `H`-vertex index per peel step.
        hh_peel_parent (np.ndarray): Parent `H`-vertex index per peel step.
        hh_e_start (np.ndarray): CSR start offsets for `H`-to-`H` tree edges.
        hh_e_end (np.ndarray): CSR end offsets for `H`-to-`H` tree edges.
        hh_e_id (np.ndarray): Edge IDs for `H`-to-`H` tree edges.
        hh_e_w (np.ndarray): Multiplicities for `H`-to-`H` tree edges.
        hh_e_t (np.ndarray): Packed type bitmasks for `H`-to-`H` tree edges.
        hh_e_par_hi (np.ndarray): `1` if parent > child globally, else `0`.
        kf_size (int): Flux count of `keep_node_flux` in branch mode.

    Returns:
        tuple[np.ndarray, int]: `(merged_output, status_code)` where
        `status_code` is `0` on success or `3` on `int64` overflow.
    """
    out_rows = kf_size if is_branch else 1
    out_cols = arr_size if is_branch else (order_2x + 1)
    worker_out = np.zeros((n_workers, out_rows, out_cols), dtype=np.int64)
    worker_st = np.zeros(n_workers, dtype=np.int32)

    for w_id in prange(n_workers):
        worker_st[w_id] = _conditioned_forest_dp_worker_numba(
            w_id,
            n_workers,
            order_2x,
            eff_order_2x,
            offset,
            dp_offset,
            wlen,
            arr_size,
            flux_scale,
            is_branch,
            keep_h,
            max_cv_shift,
            cv_shifts,
            ranks,
            flux_arr,
            pot_hi,
            pot_lo,
            core_nodes,
            core_nf,
            core_orig_f,
            core_bdeg,
            core_span,
            core_poly,
            k_cut,
            m_h,
            n_comp,
            n_int_h,
            n_peel_h,
            c_idx_arr,
            h_idx_arr,
            cc_e_start,
            cc_e_end,
            cc_e_id,
            cc_e_prev,
            cc_e_w,
            cc_e_t,
            cc_e_self_hi,
            ch_nbr_start,
            ch_nbr_end,
            ch_nbr_uh,
            ch_e_start,
            ch_e_end,
            ch_e_id,
            ch_e_w,
            ch_e_t,
            ch_e_c_hi,
            internal_slot_h,
            comp_root_h,
            comp_peel_start,
            comp_peel_end,
            hh_peel_child,
            hh_peel_parent,
            hh_e_start,
            hh_e_end,
            hh_e_id,
            hh_e_w,
            hh_e_t,
            hh_e_par_hi,
            worker_out[w_id],
        )

    for w_id in range(n_workers):
        if worker_st[w_id] != 0:
            return np.zeros((1, 1), dtype=np.int64), int(worker_st[w_id])

    merged = np.zeros((out_rows, out_cols), dtype=np.int64)
    for w_id in range(n_workers):
        for r in range(out_rows):
            for c in range(out_cols):
                v = worker_out[w_id, r, c]
                if v != 0:
                    nv_m, ov_m = _add_int64_checked(merged[r, c], v)
                    if ov_m:
                        return merged, 3
                    merged[r, c] = nv_m
    return merged, 0


def _run_conditioned_dp_common(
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
    flux_scale: int | bool,
    max_mem_gb: float,
    soft_mem_gb: float,
    is_branch: bool,
    keep_node_flux: int,
    max_cv_shift: int,
    cv_shifts: np.ndarray | None,
    num_cpus: int,
    pot_hi: np.ndarray | None,
    pot_lo: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Shared orchestrator for cycle-cutset conditioned forest-peeling DP.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver or branch.
        order_2x (int): Target expansion order in `2 * Delta` units.
        ranks (np.ndarray): Gauge ranks per node.
        num_fluxes (np.ndarray): Flux counts per node.
        flux_arr (np.ndarray): Monopole flux array `(N, max_nf, max_rank)`.
        dim2_arr (np.ndarray): Potential-shifted local dimensions `(N, max_nf)`.
        coeff_arr (np.ndarray): Casimir prefactor polynomials.
        edge_u (np.ndarray): Source gauge node indices per edge.
        edge_v (np.ndarray): Target gauge node indices per edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed edge matter representation bitmasks.
        offset (int): Degree buffer offset.
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        max_mem_gb (float): Hard memory ceiling in GiB (`<= 0` disables).
        soft_mem_gb (float): Soft memory ceiling in GiB (`<= 0` disables).
        is_branch (bool): `True` when evaluating a cut-vertex branch.
        keep_node_flux (int): Retained cut-vertex index in branch mode.
        max_cv_shift (int): Maximum non-negative `2*Delta` truncation-order
            allowance (`-min_ext_2x >= 0`) compensating for negative conformal
            dimension contributions from complementary branches at the cut
            vertex.
        cv_shifts (np.ndarray | None): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex.
        num_cpus (int): Requested parallel worker thread count.
        pot_hi (np.ndarray | None): Upper-endpoint edge potentials.
        pot_lo (np.ndarray | None): Lower-endpoint edge potentials.

    Returns:
        tuple[np.ndarray, np.ndarray] | np.ndarray: `(valid_keys, valid_arrays)`
        when `is_branch` is `True`, or 1D Hilbert series array of length
        `order_2x + 1` when `is_branch` is `False`.

    Raises:
        TypeError: If `flux_scale` is neither an integer nor a `bool`.
        ValueError: If `flux_scale` is a non-`bool` integer `< 1`.
        MemoryError: If `max_mem_gb > 0` and estimated memory exceeds budget.
        _DPSoftMemoryLimitError: If `max_mem_gb <= 0` and `soft_mem_gb > 0`
            soft ceiling is exceeded.
    """
    f_scale = _normalize_flux_scale(flux_scale)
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
    max_mem_gb = _validate_max_mem_gb(max_mem_gb)

    if is_branch and keep_node_flux == -1 and num_nodes > 0:
        keep_node_flux = num_nodes - 1

    (
        tree_done,
        status,
        _num_peeled,
        dp_offset,
        wlen,
        arr_size,
        tree_keys,
        tree_vals,
        core_nodes,
        core_nf,
        core_orig_f,
        core_bdeg,
        core_span,
        core_poly,
    ) = _extract_peeled_core_tables_numba(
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
        f_scale,
        max_mem_gb,
        soft_mem_gb,
        keep_node_flux if is_branch else -1,
        is_branch,
        max_cv_shift if is_branch else 0,
        cv_shifts_arr,
        pot_hi_arr,
        pot_lo_arr,
    )
    if status == 2:
        raise MemoryError("DP states exceeded memory limit")
    if status == 1:
        raise _DPSoftMemoryLimitError("DP soft memory ceiling exceeded")
    if status == 3:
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
            f_scale,
            is_branch=is_branch,
            is_refined=False,
            keep_node_flux=keep_node_flux,
            max_cv_shift=max_cv_shift,
            cv_shifts=cv_shifts_arr,
            pot_hi=pot_hi_arr,
            pot_lo=pot_lo_arr,
            max_mem_gb=max_mem_gb,
        )
        if isinstance(res_fb, tuple):
            return res_fb
        return np.asarray(res_fb, dtype=object)
    if tree_done:
        return (tree_keys, tree_vals) if is_branch else tree_vals[0]

    plan = _build_conditioned_cutset_plan(
        core_nodes=core_nodes,
        core_nf=core_nf,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_w=edge_w,
        edge_t=edge_t_64,
        keep_node_flux=keep_node_flux,
        is_branch=is_branch,
    )
    k_cut = int(plan["k_cut"])
    m_h = int(plan["m_h"])
    n_int_h = int(plan["n_int_h"])
    max_core_nf = int(core_orig_f.shape[1])
    eff_order_2x = order_2x + max_cv_shift if is_branch else order_2x
    kf_size = int(num_fluxes[keep_node_flux]) if is_branch else 1

    with _configure_numba_threads(num_cpus) as eff_cpus:
        if eff_cpus > 1 and k_cut >= 1:
            c0_nf = int(core_nf[plan["c_idx_arr"][0]])
            c1_nf = (
                int(core_nf[plan["c_idx_arr"][1]])
                if (k_cut >= 2 and c0_nf < 4 * eff_cpus)
                else 1
            )
            n_workers = max(1, min(c0_nf * c1_nf, int(eff_cpus)))
        else:
            n_workers = 1

        out_rows = kf_size if is_branch else 1
        out_cols = arr_size if is_branch else (order_2x + 1)
        per_worker_bytes = (
            (k_cut + 1) * max(1, m_h) * max(1, max_core_nf) * 8
            + max(1, n_int_h) * max(1, max_core_nf) * wlen * 8
            + out_rows * out_cols * 8
        )
        total_est_bytes = (
            flux_arr.nbytes
            + dim2_64.nbytes
            + core_poly.nbytes
            + pot_hi_arr.nbytes
            + pot_lo_arr.nbytes
            + n_workers * per_worker_bytes
        )
        hard_bytes = (
            int(max_mem_gb * 1073741824.0) if max_mem_gb > 0.0 else -1
        )
        soft_bytes = (
            int(soft_mem_gb * 1073741824.0)
            if (max_mem_gb <= 0.0 and soft_mem_gb > 0.0)
            else -1
        )
        if hard_bytes > 0 and total_est_bytes > hard_bytes:
            raise MemoryError("DP states exceeded memory limit")
        if soft_bytes > 0 and total_est_bytes > soft_bytes * max(1, n_workers):
            raise _DPSoftMemoryLimitError(
                "Conditioned DP soft memory ceiling exceeded"
            )

        if n_workers > 1:
            out_mat, st_w = _conditioned_forest_dp_parallel_numba(
                n_workers,
                order_2x,
                eff_order_2x,
                offset,
                dp_offset,
                wlen,
                arr_size,
                f_scale,
                is_branch,
                int(plan["keep_h"]),
                max_cv_shift if is_branch else 0,
                cv_shifts_arr,
                ranks,
                flux_arr,
                pot_hi_arr,
                pot_lo_arr,
                core_nodes,
                core_nf,
                core_orig_f,
                core_bdeg,
                core_span,
                core_poly,
                k_cut,
                m_h,
                int(plan["n_comp"]),
                n_int_h,
                int(plan["n_peel_h"]),
                plan["c_idx_arr"],
                plan["h_idx_arr"],
                plan["cc_e_start"],
                plan["cc_e_end"],
                plan["cc_e_id"],
                plan["cc_e_prev"],
                plan["cc_e_w"],
                plan["cc_e_t"],
                plan["cc_e_self_hi"],
                plan["ch_nbr_start"],
                plan["ch_nbr_end"],
                plan["ch_nbr_uh"],
                plan["ch_e_start"],
                plan["ch_e_end"],
                plan["ch_e_id"],
                plan["ch_e_w"],
                plan["ch_e_t"],
                plan["ch_e_c_hi"],
                plan["internal_slot_h"],
                plan["comp_root_h"],
                plan["comp_peel_start"],
                plan["comp_peel_end"],
                plan["hh_peel_child"],
                plan["hh_peel_parent"],
                plan["hh_e_start"],
                plan["hh_e_end"],
                plan["hh_e_id"],
                plan["hh_e_w"],
                plan["hh_e_t"],
                plan["hh_e_par_hi"],
                kf_size,
            )
        else:
            out_mat = np.zeros((out_rows, out_cols), dtype=np.int64)
            st_w = _conditioned_forest_dp_worker_numba(
                0,
                1,
                order_2x,
                eff_order_2x,
                offset,
                dp_offset,
                wlen,
                arr_size,
                f_scale,
                is_branch,
                int(plan["keep_h"]),
                max_cv_shift if is_branch else 0,
                cv_shifts_arr,
                ranks,
                flux_arr,
                pot_hi_arr,
                pot_lo_arr,
                core_nodes,
                core_nf,
                core_orig_f,
                core_bdeg,
                core_span,
                core_poly,
                k_cut,
                m_h,
                int(plan["n_comp"]),
                n_int_h,
                int(plan["n_peel_h"]),
                plan["c_idx_arr"],
                plan["h_idx_arr"],
                plan["cc_e_start"],
                plan["cc_e_end"],
                plan["cc_e_id"],
                plan["cc_e_prev"],
                plan["cc_e_w"],
                plan["cc_e_t"],
                plan["cc_e_self_hi"],
                plan["ch_nbr_start"],
                plan["ch_nbr_end"],
                plan["ch_nbr_uh"],
                plan["ch_e_start"],
                plan["ch_e_end"],
                plan["ch_e_id"],
                plan["ch_e_w"],
                plan["ch_e_t"],
                plan["ch_e_c_hi"],
                plan["internal_slot_h"],
                plan["comp_root_h"],
                plan["comp_peel_start"],
                plan["comp_peel_end"],
                plan["hh_peel_child"],
                plan["hh_peel_parent"],
                plan["hh_e_start"],
                plan["hh_e_end"],
                plan["hh_e_id"],
                plan["hh_e_w"],
                plan["hh_e_t"],
                plan["hh_e_par_hi"],
                out_mat,
            )

    if st_w == 3:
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
            f_scale,
            is_branch=is_branch,
            is_refined=False,
            keep_node_flux=keep_node_flux,
            max_cv_shift=max_cv_shift,
            cv_shifts=cv_shifts_arr,
            pot_hi=pot_hi_arr,
            pot_lo=pot_lo_arr,
            max_mem_gb=max_mem_gb,
        )
        if isinstance(res_fb, tuple):
            return res_fb
        return np.asarray(res_fb, dtype=object)

    if is_branch:
        out_keys = np.arange(kf_size, dtype=np.int64)
        return out_keys, out_mat
    return out_mat[0]


def compute_conditioned_dp_numba_branch(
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
    flux_scale: int | bool,
    max_mem_gb: float = 0.0,
    keep_node_flux: int = -1,
    max_cv_shift: int = 0,
    num_cpus: int = 1,
    cv_shifts: np.ndarray | None = None,
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    soft_mem_gb: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a cut-vertex branch via cycle-cutset conditioned forest DP.

    Args:
        num_nodes (int): Number of gauge nodes in the branch.
        order_2x (int): Target expansion order in `2 * Delta` units.
        ranks (np.ndarray): Gauge ranks per node.
        num_fluxes (np.ndarray): Flux counts per node.
        flux_arr (np.ndarray): Monopole flux array `(N, max_nf, max_rank)`.
        dim2_arr (np.ndarray): Potential-shifted local dimensions `(N, max_nf)`.
        coeff_arr (np.ndarray): Casimir prefactor polynomials.
        edge_u (np.ndarray): Source gauge node indices per edge.
        edge_v (np.ndarray): Target gauge node indices per edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed edge matter representation bitmasks.
        offset (int): Degree buffer offset.
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        max_mem_gb (float, optional): Hard memory ceiling in GiB. Defaults to
            `0.0`.
        keep_node_flux (int, optional): Retained cut-vertex index. Defaults to
            `-1`.
        max_cv_shift (int, optional): Maximum non-negative `2*Delta`
            truncation-order allowance (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `0`.
        num_cpus (int, optional): Parallel worker count. Defaults to `1`.
        cv_shifts (np.ndarray | None, optional): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `None`.
        pot_hi (np.ndarray | None, optional): Upper-endpoint edge potentials.
            Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Lower-endpoint edge potentials.
            Defaults to `None`.
        soft_mem_gb (float, optional): Soft memory ceiling in GiB. Defaults to
            `0.0`.

    Returns:
        tuple[np.ndarray, np.ndarray]: `(valid_keys, valid_arrays)` keyed by
        monopole index on `keep_node_flux`.
    """
    res = _run_conditioned_dp_common(
        num_nodes=num_nodes,
        order_2x=order_2x,
        ranks=ranks,
        num_fluxes=num_fluxes,
        flux_arr=flux_arr,
        dim2_arr=dim2_arr,
        coeff_arr=coeff_arr,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_w=edge_w,
        edge_t=edge_t,
        offset=offset,
        flux_scale=flux_scale,
        max_mem_gb=max_mem_gb,
        soft_mem_gb=soft_mem_gb,
        is_branch=True,
        keep_node_flux=keep_node_flux,
        max_cv_shift=max_cv_shift,
        cv_shifts=cv_shifts,
        num_cpus=num_cpus,
        pot_hi=pot_hi,
        pot_lo=pot_lo,
    )
    assert isinstance(res, tuple)
    return res


def compute_conditioned_dp_numba(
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
    flux_scale: int | bool,
    max_mem_gb: float = 0.0,
    num_cpus: int = 1,
    pot_hi: np.ndarray | None = None,
    pot_lo: np.ndarray | None = None,
    soft_mem_gb: float = 0.0,
) -> np.ndarray:
    """Evaluate unrefined Coulomb HS via cycle-cutset conditioned forest DP.

    Args:
        num_nodes (int): Number of gauge nodes in the quiver.
        order_2x (int): Target expansion order in `2 * Delta` units.
        ranks (np.ndarray): Gauge ranks per node.
        num_fluxes (np.ndarray): Flux counts per node.
        flux_arr (np.ndarray): Monopole flux array `(N, max_nf, max_rank)`.
        dim2_arr (np.ndarray): Potential-shifted local dimensions `(N, max_nf)`.
        coeff_arr (np.ndarray): Casimir prefactor polynomials.
        edge_u (np.ndarray): Source gauge node indices per edge.
        edge_v (np.ndarray): Target gauge node indices per edge.
        edge_w (np.ndarray): Edge multiplicities.
        edge_t (np.ndarray): Packed edge matter representation bitmasks.
        offset (int): Degree buffer offset.
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        max_mem_gb (float, optional): Hard memory ceiling in GiB. Defaults to
            `0.0`.
        num_cpus (int, optional): Parallel worker count. Defaults to `1`.
        pot_hi (np.ndarray | None, optional): Upper-endpoint edge potentials.
            Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Lower-endpoint edge potentials.
            Defaults to `None`.
        soft_mem_gb (float, optional): Soft memory ceiling in GiB. Defaults to
            `0.0`.

    Returns:
        np.ndarray: 1D Hilbert series coefficient array of length
        `order_2x + 1`.
    """
    res = _run_conditioned_dp_common(
        num_nodes=num_nodes,
        order_2x=order_2x,
        ranks=ranks,
        num_fluxes=num_fluxes,
        flux_arr=flux_arr,
        dim2_arr=dim2_arr,
        coeff_arr=coeff_arr,
        edge_u=edge_u,
        edge_v=edge_v,
        edge_w=edge_w,
        edge_t=edge_t,
        offset=offset,
        flux_scale=flux_scale,
        max_mem_gb=max_mem_gb,
        soft_mem_gb=soft_mem_gb,
        is_branch=False,
        keep_node_flux=-1,
        max_cv_shift=0,
        cv_shifts=None,
        num_cpus=num_cpus,
        pot_hi=pot_hi,
        pot_lo=pot_lo,
    )
    assert isinstance(res, np.ndarray)
    return res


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
        series_size = max(
            eff_order_2x + offset - min_rem + _SERIES_TAIL_PAD, coeff_width
        )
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
    flux_scale: int,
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
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
        keep_node_flux (int): Index of the retained cut-vertex node.
        max_cv_shift (int): Maximum non-negative `2*Delta` truncation-order
            allowance (`-min_ext_2x >= 0`) compensating for negative conformal
            dimension contributions from complementary branches at the cut
            vertex.
        cv_shifts (np.ndarray): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex.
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
        s0 = max(eff_order_2x + offset + _SERIES_TAIL_PAD, coeff_width)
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
        flux_scale,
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
            eff_order_2x + offset - int(min_rem_d2[0]) + _SERIES_TAIL_PAD,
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

    (
        dfs_order,
        step_e_start,
        step_e_end,
        step_e_id,
        step_e_other,
        step_e_w,
        step_e_t,
        step_e_self_hi,
    ) = _build_dfs_step_plan_numba(
        num_nodes,
        num_peeled,
        coeff_last_nz,
        core_node_min,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        keep_node_flux,
    )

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
            f_idx = flux_indices[dfs_order[step]] + 1
            continue

        node_idx = dfs_order[step]
        if f_idx >= num_fluxes[node_idx]:
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[dfs_order[step]] + 1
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

        extra_dim = np.int64(
            dim2_arr[node_idx, f_idx]
        ) + _eval_dfs_step_edges_numba(
            step,
            node_idx,
            f_idx,
            ranks[node_idx],
            flux_indices,
            ranks,
            flux_arr,
            flux_scale,
            pot_hi,
            pot_lo,
            step_e_start,
            step_e_end,
            step_e_id,
            step_e_other,
            step_e_w,
            step_e_t,
            step_e_self_hi,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum non-negative `2*Delta`
            truncation-order allowance (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `0`.
        cv_shifts (np.ndarray | None, optional): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `None`.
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
    f_scale = _normalize_flux_scale(flux_scale)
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
        f_scale,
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
            f_scale,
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
    flux_scale: int,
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
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
        keep_node_flux (int): Index of the retained cut-vertex node.
        max_cv_shift (int): Maximum non-negative `2*Delta` truncation-order
            allowance (`-min_ext_2x >= 0`) compensating for negative conformal
            dimension contributions from complementary branches at the cut
            vertex.
        cv_shifts (np.ndarray): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex.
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
        s0 = max(eff_order_2x + offset + _SERIES_TAIL_PAD, coeff_width)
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
        flux_scale,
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
            eff_order_2x + offset - int(min_rem_d2[0]) + _SERIES_TAIL_PAD,
            coeff_width,
        )
    )
    kf_size = num_fluxes[keep_node_flux]
    out_keys = np.arange(kf_size, dtype=np.int64)

    (
        dfs_order,
        step_e_start,
        step_e_end,
        step_e_id,
        step_e_other,
        step_e_w,
        step_e_t,
        step_e_self_hi,
    ) = _build_dfs_step_plan_numba(
        num_nodes,
        num_peeled,
        coeff_last_nz,
        core_node_min,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        keep_node_flux,
    )
    (
        top_levels,
        valid_f0,
        valid_f1,
        valid_f2,
        _n0_fluxes,
        _n1_fluxes,
        n2_fluxes,
        n12_fluxes,
        total_tasks,
        num_workers,
    ) = _build_parallel_dfs_top_tasks_numba(
        num_nodes, num_fluxes, coeff_last_nz, dfs_order, num_cpus
    )
    if total_tasks == 0:
        return out_keys, np.zeros((kf_size, series_size), dtype=np.int64), False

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
            top_f[1] = valid_f1[rem_12 // n2_fluxes]
            top_f[2] = valid_f2[rem_12 % n2_fluxes]

            ok_top = True
            for s_top in range(top_levels):
                node_idx = dfs_order[s_top]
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

                extra_dim = np.int64(
                    dim2_arr[node_idx, f_idx]
                ) + _eval_dfs_step_edges_numba(
                    s_top,
                    node_idx,
                    f_idx,
                    ranks[node_idx],
                    flux_indices,
                    ranks,
                    flux_arr,
                    flux_scale,
                    pot_hi,
                    pot_lo,
                    step_e_start,
                    step_e_end,
                    step_e_id,
                    step_e_other,
                    step_e_w,
                    step_e_t,
                    step_e_self_hi,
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
                        f_idx = flux_indices[dfs_order[step]] + 1
                        continue
                    node_idx = dfs_order[step]
                    if f_idx >= num_fluxes[node_idx]:
                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[dfs_order[step]] + 1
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
                    extra_dim = np.int64(
                        dim2_arr[node_idx, f_idx]
                    ) + _eval_dfs_step_edges_numba(
                        step,
                        node_idx,
                        f_idx,
                        ranks[node_idx],
                        flux_indices,
                        ranks,
                        flux_arr,
                        flux_scale,
                        pot_hi,
                        pot_lo,
                        step_e_start,
                        step_e_end,
                        step_e_id,
                        step_e_other,
                        step_e_w,
                        step_e_t,
                        step_e_self_hi,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum non-negative `2*Delta`
            truncation-order allowance (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `0`.
        num_cpus (int, optional): Number of parallel CPU threads. Defaults to
            `4`.
        cv_shifts (np.ndarray | None, optional): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `None`.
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
    f_scale = _normalize_flux_scale(flux_scale)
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
            f_scale,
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
                f_scale,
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
    flux_scale: int,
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
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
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
        flux_scale,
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
    (
        dfs_order,
        step_e_start,
        step_e_end,
        step_e_id,
        step_e_other,
        step_e_w,
        step_e_t,
        step_e_self_hi,
    ) = _build_dfs_step_plan_numba(
        num_nodes,
        num_peeled,
        coeff_last_nz,
        core_node_min,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        -1,
    )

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
            f_idx = flux_indices[dfs_order[step]] + 1
            continue

        node_idx = dfs_order[step]
        if f_idx >= num_fluxes[node_idx]:
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[dfs_order[step]] + 1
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

        extra_dim = np.int64(
            dim2_arr[node_idx, f_idx]
        ) + _eval_dfs_step_edges_numba(
            step,
            node_idx,
            f_idx,
            ranks[node_idx],
            flux_indices,
            ranks,
            flux_arr,
            flux_scale,
            pot_hi,
            pot_lo,
            step_e_start,
            step_e_end,
            step_e_id,
            step_e_other,
            step_e_w,
            step_e_t,
            step_e_self_hi,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        pot_hi (np.ndarray | None, optional): Edge potentials for higher-index
            endpoints. Defaults to `None`.
        pot_lo (np.ndarray | None, optional): Edge potentials for lower-index
            endpoints. Defaults to `None`.
        max_mem_gb (float, optional): Maximum memory limit in gigabytes (`0.0`
            disables the cap). Defaults to `0.0`.

    Returns:
        np.ndarray: Unrefined series coefficients up to `order_2x`.
    """
    f_scale = _normalize_flux_scale(flux_scale)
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
        f_scale,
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
            f_scale,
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
    flux_scale: int,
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
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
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
        flux_scale,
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

    (
        dfs_order,
        step_e_start,
        step_e_end,
        step_e_id,
        step_e_other,
        step_e_w,
        step_e_t,
        step_e_self_hi,
    ) = _build_dfs_step_plan_numba(
        num_nodes,
        num_peeled,
        coeff_last_nz,
        core_node_min,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        -1,
    )
    (
        top_levels,
        valid_f0,
        valid_f1,
        valid_f2,
        _n0_fluxes,
        _n1_fluxes,
        n2_fluxes,
        n12_fluxes,
        total_tasks,
        num_workers,
    ) = _build_parallel_dfs_top_tasks_numba(
        num_nodes, num_fluxes, coeff_last_nz, dfs_order, num_cpus
    )
    if total_tasks == 0:
        return np.zeros(order_2x + 1, dtype=np.int64), False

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
            top_f[1] = valid_f1[rem_12 // n2_fluxes]
            top_f[2] = valid_f2[rem_12 % n2_fluxes]

            ok_top = True
            for s_top in range(top_levels):
                node_idx = dfs_order[s_top]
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

                extra_dim = np.int64(
                    dim2_arr[node_idx, f_idx]
                ) + _eval_dfs_step_edges_numba(
                    s_top,
                    node_idx,
                    f_idx,
                    ranks[node_idx],
                    flux_indices,
                    ranks,
                    flux_arr,
                    flux_scale,
                    pot_hi,
                    pot_lo,
                    step_e_start,
                    step_e_end,
                    step_e_id,
                    step_e_other,
                    step_e_w,
                    step_e_t,
                    step_e_self_hi,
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
                        f_idx = flux_indices[dfs_order[step]] + 1
                        continue
                    node_idx = dfs_order[step]
                    if f_idx >= num_fluxes[node_idx]:
                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[dfs_order[step]] + 1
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
                    extra_dim = np.int64(
                        dim2_arr[node_idx, f_idx]
                    ) + _eval_dfs_step_edges_numba(
                        step,
                        node_idx,
                        f_idx,
                        ranks[node_idx],
                        flux_indices,
                        ranks,
                        flux_arr,
                        flux_scale,
                        pot_hi,
                        pot_lo,
                        step_e_start,
                        step_e_end,
                        step_e_id,
                        step_e_other,
                        step_e_w,
                        step_e_t,
                        step_e_self_hi,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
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
    f_scale = _normalize_flux_scale(flux_scale)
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
            f_scale,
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
                f_scale,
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
    flux_scale: int,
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
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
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
        flux_scale,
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
    (
        dfs_order,
        step_e_start,
        step_e_end,
        step_e_id,
        step_e_other,
        step_e_w,
        step_e_t,
        step_e_self_hi,
    ) = _build_dfs_step_plan_numba(
        num_nodes,
        num_peeled,
        coeff_last_nz,
        core_node_min,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        -1,
    )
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
            f_idx = flux_indices[dfs_order[step]] + 1
            continue

        node_idx = dfs_order[step]
        if f_idx >= num_fluxes[node_idx]:
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[dfs_order[step]] + 1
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

        extra_dim = np.int64(
            dim2_arr[node_idx, f_idx]
        ) + _eval_dfs_step_edges_numba(
            step,
            node_idx,
            f_idx,
            ranks[node_idx],
            flux_indices,
            ranks,
            flux_arr,
            flux_scale,
            pot_hi,
            pot_lo,
            step_e_start,
            step_e_end,
            step_e_id,
            step_e_other,
            step_e_w,
            step_e_t,
            step_e_self_hi,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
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
    f_scale = _normalize_flux_scale(flux_scale)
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
        f_scale,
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
            f_scale,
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
    flux_scale: int,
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
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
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
        flux_scale,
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

    (
        dfs_order,
        step_e_start,
        step_e_end,
        step_e_id,
        step_e_other,
        step_e_w,
        step_e_t,
        step_e_self_hi,
    ) = _build_dfs_step_plan_numba(
        num_nodes,
        num_peeled,
        coeff_last_nz,
        core_node_min,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        -1,
    )
    (
        top_levels,
        valid_f0,
        valid_f1,
        valid_f2,
        _n0_fluxes,
        _n1_fluxes,
        n2_fluxes,
        n12_fluxes,
        total_tasks,
        num_workers,
    ) = _build_parallel_dfs_top_tasks_numba(
        num_nodes, num_fluxes, coeff_last_nz, dfs_order, num_cpus
    )
    if total_tasks == 0:
        return final_res, 0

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
            top_f[1] = valid_f1[rem_12 // n2_fluxes]
            top_f[2] = valid_f2[rem_12 % n2_fluxes]

            ok_top = True
            for s_top in range(top_levels):
                node_idx = dfs_order[s_top]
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

                extra_dim = np.int64(
                    dim2_arr[node_idx, f_idx]
                ) + _eval_dfs_step_edges_numba(
                    s_top,
                    node_idx,
                    f_idx,
                    ranks[node_idx],
                    flux_indices,
                    ranks,
                    flux_arr,
                    flux_scale,
                    pot_hi,
                    pot_lo,
                    step_e_start,
                    step_e_end,
                    step_e_id,
                    step_e_other,
                    step_e_w,
                    step_e_t,
                    step_e_self_hi,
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
                        f_idx = flux_indices[dfs_order[step]] + 1
                        continue

                    node_idx = dfs_order[step]
                    if f_idx >= num_fluxes[node_idx]:
                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[dfs_order[step]] + 1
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

                    extra_dim = np.int64(
                        dim2_arr[node_idx, f_idx]
                    ) + _eval_dfs_step_edges_numba(
                        step,
                        node_idx,
                        f_idx,
                        ranks[node_idx],
                        flux_indices,
                        ranks,
                        flux_arr,
                        flux_scale,
                        pot_hi,
                        pot_lo,
                        step_e_start,
                        step_e_end,
                        step_e_id,
                        step_e_other,
                        step_e_w,
                        step_e_t,
                        step_e_self_hi,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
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
    f_scale = _normalize_flux_scale(flux_scale)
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
            f_scale,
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
                f_scale,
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
    flux_scale: int,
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
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
        keep_node_flux (int): Index of the retained cut-vertex node.
        max_cv_shift (int): Maximum non-negative `2*Delta` truncation-order
            allowance (`-min_ext_2x >= 0`) compensating for negative conformal
            dimension contributions from complementary branches at the cut
            vertex.
        cv_shifts (np.ndarray): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex.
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
        flux_scale,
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
    (
        dfs_order,
        step_e_start,
        step_e_end,
        step_e_id,
        step_e_other,
        step_e_w,
        step_e_t,
        step_e_self_hi,
    ) = _build_dfs_step_plan_numba(
        num_nodes,
        num_peeled,
        coeff_last_nz,
        core_node_min,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        keep_node_flux,
    )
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
            f_idx = flux_indices[dfs_order[step]] + 1
            continue

        node_idx = dfs_order[step]
        if f_idx >= num_fluxes[node_idx]:
            step -= 1
            if step < 0:
                break
            f_idx = flux_indices[dfs_order[step]] + 1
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

        extra_dim = np.int64(
            dim2_arr[node_idx, f_idx]
        ) + _eval_dfs_step_edges_numba(
            step,
            node_idx,
            f_idx,
            ranks[node_idx],
            flux_indices,
            ranks,
            flux_arr,
            flux_scale,
            pot_hi,
            pot_lo,
            step_e_start,
            step_e_end,
            step_e_id,
            step_e_other,
            step_e_w,
            step_e_t,
            step_e_self_hi,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum non-negative `2*Delta`
            truncation-order allowance (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `0`.
        cv_shifts (np.ndarray | None, optional): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `None`.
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
    f_scale = _normalize_flux_scale(flux_scale)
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
        f_scale,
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
            f_scale,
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
    flux_scale: int,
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
        flux_scale (int): Positive integer magnetic flux scale `k >= 1`.
        keep_node_flux (int): Index of the retained cut-vertex node.
        max_cv_shift (int): Maximum non-negative `2*Delta` truncation-order
            allowance (`-min_ext_2x >= 0`) compensating for negative conformal
            dimension contributions from complementary branches at the cut
            vertex.
        num_cpus (int): Number of worker threads.
        cv_shifts (np.ndarray): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex.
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
        flux_scale,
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

    (
        dfs_order,
        step_e_start,
        step_e_end,
        step_e_id,
        step_e_other,
        step_e_w,
        step_e_t,
        step_e_self_hi,
    ) = _build_dfs_step_plan_numba(
        num_nodes,
        num_peeled,
        coeff_last_nz,
        core_node_min,
        edge_u,
        edge_v,
        edge_w,
        edge_t,
        keep_node_flux,
    )
    (
        top_levels,
        valid_f0,
        valid_f1,
        valid_f2,
        _n0_fluxes,
        _n1_fluxes,
        n2_fluxes,
        n12_fluxes,
        total_tasks,
        num_workers,
    ) = _build_parallel_dfs_top_tasks_numba(
        num_nodes, num_fluxes, coeff_last_nz, dfs_order, num_cpus
    )
    if total_tasks == 0:
        return merged_res, 0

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
            top_f[1] = valid_f1[rem_12 // n2_fluxes]
            top_f[2] = valid_f2[rem_12 % n2_fluxes]
            cur_eff_order = np.int64(eff_order_2x)

            ok_top = True
            for s_top in range(top_levels):
                node_idx = dfs_order[s_top]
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

                extra_dim = np.int64(
                    dim2_arr[node_idx, f_idx]
                ) + _eval_dfs_step_edges_numba(
                    s_top,
                    node_idx,
                    f_idx,
                    ranks[node_idx],
                    flux_indices,
                    ranks,
                    flux_arr,
                    flux_scale,
                    pot_hi,
                    pot_lo,
                    step_e_start,
                    step_e_end,
                    step_e_id,
                    step_e_other,
                    step_e_w,
                    step_e_t,
                    step_e_self_hi,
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
                        f_idx = flux_indices[dfs_order[step]] + 1
                        continue

                    node_idx = dfs_order[step]
                    if f_idx >= num_fluxes[node_idx]:
                        step -= 1
                        if step < top_levels:
                            break
                        f_idx = flux_indices[dfs_order[step]] + 1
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

                    extra_dim = np.int64(
                        dim2_arr[node_idx, f_idx]
                    ) + _eval_dfs_step_edges_numba(
                        step,
                        node_idx,
                        f_idx,
                        ranks[node_idx],
                        flux_indices,
                        ranks,
                        flux_arr,
                        flux_scale,
                        pot_hi,
                        pot_lo,
                        step_e_start,
                        step_e_end,
                        step_e_id,
                        step_e_other,
                        step_e_w,
                        step_e_t,
                        step_e_self_hi,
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
    flux_scale: int | bool,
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
        flux_scale (int | bool): Positive integer magnetic flux scale `k >= 1`
            (or legacy `bool` `False -> 1`, `True -> 2`).
        keep_node_flux (int, optional): Index of the cut-vertex node whose flux
            index is retained. Defaults to `-1`.
        max_cv_shift (int, optional): Maximum non-negative `2*Delta`
            truncation-order allowance (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `0`.
        num_cpus (int, optional): Number of CPU worker threads. Defaults to `4`.
        cv_shifts (np.ndarray | None, optional): Per-flux non-negative `2*Delta`
            truncation-order allowances (`-min_ext_2x >= 0`) compensating for
            negative conformal dimension contributions from complementary
            branches at the cut vertex. Defaults to `None`.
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
    f_scale = _normalize_flux_scale(flux_scale)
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
            f_scale,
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
                f_scale,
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
