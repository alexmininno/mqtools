"""Topological graph utilities for Coulomb branch Hilbert series evaluation.

Provides cut-vertex detection, branch decomposition of gauge graphs, and
fugacity coordinate mappings across disconnected subquivers.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

# Numba imports
import numpy as np
import sympy as sp


@functools.cache
def _prefactor_cached(
    m_vec: tuple[int, ...],
    grading_var: sp.Symbol,
    algebra: str,
    N: int | None = None,
) -> sp.Expr:
    """Compute the cached rational Casimir prefactor for a flux vector.

    Args:
        m_vec (tuple[int, ...]): Monopole flux vector `m`.
        grading_var (sp.Symbol): Grading variable `t`.
        algebra (str): Gauge algebra label (`"U"`, `"SU"`, `"USp"`, or
            `"SO"`).
        N (int | None, optional): Fundamental dimension `N` for `"SO"`
            gauge nodes. Defaults to `None`.

    Returns:
        sp.Expr: Rational Casimir prefactor `P(t, m)`.
    """
    degrees: list[int] = []
    if algebra in ("U", "SU"):
        counts = Counter(m_vec).values()
        for count in counts:
            degrees.extend(range(1, count + 1))
        if algebra == "SU" and 1 in degrees:
            degrees.remove(1)
    elif algebra in ("USp", "SO"):
        fzeros = sum(1 for x in m_vec if x == 0)
        fnonzeros = [abs(x) for x in m_vec if x != 0]
        counts = Counter(fnonzeros).values()
        if algebra == "SO" and N == 2:
            degrees.append(1)
        else:
            for count in counts:
                degrees.extend(range(1, count + 1))
            if algebra == "USp" and fzeros > 0:
                degrees.extend(2 * j for j in range(1, fzeros + 1))
            elif algebra == "SO" and fzeros > 0:
                if N is not None and N % 2 == 1:
                    degrees.extend(2 * j for j in range(1, fzeros + 1))
                elif fzeros == 1:
                    degrees.append(1)
                else:
                    degrees.append(fzeros)
                    degrees.extend(2 * j for j in range(1, fzeros))

    term = sp.Integer(1)
    for j in sorted(degrees):
        term *= 1 - grading_var**j
    return 1 / term


def prefactor(
    m_vec: Sequence[int] | int,
    grading_var: str | sp.Symbol | None = None,
    algebra: str = "U",
    N: int | None = None,
):
    """Computes the Casimir prefactor P(t, m) for a gauge node.

    If `m_vec` breaks U(N) -> prod_k U(n_k), then
    P(t, m) = prod_k P_{U(n_k)}(0) = prod_k prod_{j=1..n_k} 1/(1 - t^j).
    For SU(N), one overall U(1) factor 1/(1 - t) is removed. For USp(2r)
    and SO(N), non-zero flux blocks contribute U(n_k) factors while zero
    flux components contribute Casimir degrees of the unbroken USp(2*f_0)
    or SO(2*f_0 + epsilon) subgroup.

    Args:
        m_vec (Sequence[int] | int): Flux vector or scalar flux.
        grading_var (str | sp.Symbol | None, optional): Grading variable.
            Defaults to `t`.
        algebra (str, optional): Gauge algebra label (`"U"`, `"SU"`,
            `"USp"`, or `"SO"`). Defaults to `"U"`.
        N (int | None, optional): Fundamental dimension `N` for `"SO"`
            algebras (distinguishing `SO(2r)` from `SO(2r+1)`). Defaults
            to `None`.

    Returns:
        SeriesResult: Casimir prefactor wrapped in `SeriesResult`.
    """
    from mqtools.hilbert_series.result import SeriesResult

    if grading_var is None:
        g_var = sp.Symbol("t")
    elif isinstance(grading_var, str):
        g_var = sp.Symbol(grading_var)
    else:
        g_var = grading_var

    m_tuple = (
        (int(m_vec),)
        if isinstance(m_vec, (int, np.integer))
        else tuple(int(x) for x in m_vec)
    )
    n_val = int(N) if N is not None else None
    return SeriesResult(
        _prefactor_cached(m_tuple, g_var, algebra, n_val), grading_var=g_var
    )


def delta_contribution(
    quiver,
    m_map,
    grading_var=None,
    as_exponent: bool = False,
):
    """Computes the monopole conformal dimension `Delta(m)`.

    Supports Unitary (U, SU) and Orthosymplectic (SO/USp) gauge nodes,
    including epsilon parity indicators for SO(odd). Missing gauge or flavor
    nodes in `m_map` automatically default to zero flux tuples
    `(0, ..., 0)`, and scalar integer fluxes for rank-1 nodes are promoted to
    1-tuples.

    Args:
        quiver (Quiver): Quiver object.
        m_map (dict[int, Sequence[int] | int] | Sequence[Sequence[int] | int]):
            Mapping from `node_index` to flux tuple (or scalar integer for
            rank-1 nodes). Missing nodes default to zero flux.
        grading_var (str | sp.Symbol | None, optional): If provided (and
            `as_exponent=False`), returns the monomial `t^Delta(m)`
            wrapped in `SeriesResult`. Defaults to `None`.
        as_exponent (bool, optional): If `True`, returns `Delta(m)` as
            a Python `int` or `float`. Defaults to `False`.

    Returns:
        int | float | sp.Rational | SeriesResult: Monopole dimension
        `Delta(m)` (or `t^Delta(m)` when `grading_var` is
        specified).
    """
    raw_map = (
        dict(enumerate(m_map))
        if isinstance(m_map, (list, tuple))
        else dict(m_map)
    )
    from mqtools.physics import (
        _unpack_edge_channels,
        _unpack_self_loop_channels,
    )

    def _coerce_flux_val(x: Any) -> int | sp.Expr:
        """Coerce a flux component to an `int` or exact SymPy rational.

        Args:
            x (Any): Raw flux entry (integer, float, or SymPy number).

        Returns:
            int | sp.Expr: Normalized integer or exact rational flux value.
        """
        if isinstance(x, (int, np.integer)):
            return int(x)
        if isinstance(x, float) and x.is_integer():
            return int(x)
        return sp.nsimplify(x)

    norm_map: dict[int, tuple] = {}
    for idx in quiver.graph.nodes():
        node = quiver.graph.nodes[idx]["data"]
        flux_len = node.N if node.algebra == "SU" else node.rank
        if idx not in raw_map or raw_map[idx] is None:
            norm_map[idx] = (0,) * flux_len
        else:
            val = raw_map[idx]
            if isinstance(val, (int, float, np.integer, sp.Basic)):
                c_val = _coerce_flux_val(val)
                norm_map[idx] = (0,) * flux_len if c_val == 0 else (c_val,)
            else:
                norm_map[idx] = tuple(_coerce_flux_val(x) for x in val)

    total = 0

    # Iterate over all edges (including self-loops)
    for u, v, data in quiver.graph.edges(data=True):
        raw_w = data.get("weight", 1)
        m_u = norm_map[u]
        m_v = norm_map[v]

        node_u = quiver.graph.nodes[u]["data"]
        node_v = quiver.graph.nodes[v]["data"]
        alg_u = node_u.algebra
        alg_v = node_v.algebra
        eps_u = getattr(node_u, "epsilon", 0)
        eps_v = getattr(node_v, "epsilon", 0)

        if u != v:
            for w, q_u, q_v in _unpack_edge_channels(
                raw_w, u, v, node_u.is_flavor, node_v.is_flavor
            ):
                if alg_u in ("U", "SU") and alg_v in ("U", "SU"):
                    pair_sum = sum(
                        abs(q_u * x - q_v * y) for x in m_u for y in m_v
                    )
                    total += sp.Rational(1, 2) * w * pair_sum
                else:
                    pair_sum = sum(
                        abs(q_u * x - q_v * y) + abs(q_u * x + q_v * y)
                        for x in m_u
                        for y in m_v
                    )
                    term = sp.Rational(1, 2) * w * pair_sum
                    if eps_u == 1:
                        term += (
                            sp.Rational(1, 2)
                            * w
                            * sum(abs(q_v * y) for y in m_v)
                        )
                    if eps_v == 1:
                        term += (
                            sp.Rational(1, 2)
                            * w
                            * sum(abs(q_u * x) for x in m_u)
                        )
                    total += term
        else:
            # Self-loop
            for w, q_self, rep, _ in _unpack_self_loop_channels(raw_w, alg_u):
                if rep == "determinant":
                    total += sp.Rational(1, 2) * w * abs(q_self * sum(m_u))
                elif abs(q_self) > 1:
                    total += (
                        sp.Rational(1, 2)
                        * w
                        * abs(q_self)
                        * sum(abs(x) for x in m_u)
                    )
                elif alg_u in ("U", "SU"):
                    if rep == "antisymmetric":
                        self_sum = sum(
                            abs(m_u[a] + m_u[b])
                            for a in range(len(m_u))
                            for b in range(a + 1, len(m_u))
                        )
                        total += sp.Rational(1, 2) * w * self_sum
                    elif rep == "symmetric":
                        self_sum = sum(
                            abs(m_u[a] + m_u[b])
                            for a in range(len(m_u))
                            for b in range(a + 1, len(m_u))
                        ) + sum(abs(2 * x) for x in m_u)
                        total += sp.Rational(1, 2) * w * self_sum
                    else:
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
                    if alg_u == "USp" and rep in ("adjoint", "symmetric"):
                        term += 2 * w * sum(abs(x) for x in m_u)
                    elif alg_u == "SO" and rep == "symmetric":
                        term += 2 * w * sum(abs(x) for x in m_u)
                        if eps_u == 1:
                            term += w * sum(abs(x) for x in m_u)
                    elif eps_u == 1:
                        term += w * sum(abs(x) for x in m_u)
                    total += term

    # Vector multiplets
    for i in quiver.graph.nodes():
        node = quiver.graph.nodes[i]["data"]
        if node.is_flavor:
            continue

        m = norm_map[i]
        alg = node.algebra
        eps = getattr(node, "epsilon", 0)

        if alg in ("U", "SU"):
            vec_sum = sum(
                abs(m[a] - m[b])
                for a in range(len(m))
                for b in range(a + 1, len(m))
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

    if as_exponent:
        if isinstance(total, sp.Rational) and total.q == 1:
            return int(total)
        if isinstance(total, (int, np.integer)):
            return int(total)
        return float(total)

    if grading_var is not None:
        from mqtools.hilbert_series.result import SeriesResult

        g_var = (
            sp.Symbol(grading_var, positive=True)
            if isinstance(grading_var, str)
            else grading_var
        )
        return SeriesResult(g_var**total, grading_var=g_var)

    if isinstance(total, sp.Rational) and total.q == 1:
        return int(total)
    return total


def generate_fluxes(
    rank: int, max_flux: int
) -> itertools.combinations_with_replacement[tuple[int, ...]]:
    """Generate Weyl-ordered flux vectors `m_1 >= m_2 >= ... >= m_N`.

    Generates vectors satisfying `|m_i| <= max_flux`.

    Args:
        rank (int): Gauge rank `N` (number of flux components).
        max_flux (int): Maximum absolute flux value `max_flux`.

    Returns:
        itertools.combinations_with_replacement[tuple[int, ...]]: Iterator of
        Weyl-ordered flux tuples.
    """
    rev_range = range(max_flux, -max_flux - 1, -1)
    return itertools.combinations_with_replacement(rev_range, rank)


def mixing_dim_2x(m_u, m_v, edge_weight=1):
    """Computes 2x rescaled mixing dimension from a bifundamental hyper.

    Evaluates the interaction term between adjacent gauge nodes `u` and `v`
    parameterized by their respective magnetic flux vectors `m_u` and `m_v`,
    scaled by the link multiplicity or charge pair (`edge_weight`).

    Args:
        m_u: Tuple of integers (or scalar int) representing the magnetic flux
            at node u.
        m_v: Tuple of integers (or scalar int) representing the magnetic flux
            at node v.
        edge_weight: Integer specifying the multiplicity between u and v, or
            tuple `(q_u, q_v)` / `(multiplicity, q_u, q_v)` specifying
            node charges. Defaults to 1.

    Returns:
        Integer representing the rescaled mixing dimension.
    """
    from mqtools.physics import _unpack_edge_channels

    m_u_tup = (
        (int(m_u),)
        if isinstance(m_u, (int, np.integer))
        else tuple(int(x) for x in m_u)
    )
    m_v_tup = (
        (int(m_v),)
        if isinstance(m_v, (int, np.integer))
        else tuple(int(x) for x in m_v)
    )
    total_mix = 0
    for mult, q_u, q_v in _unpack_edge_channels(
        edge_weight, 0, 1, False, False
    ):
        pair_sum = sum(
            abs(q_u * val_u - q_v * val_v)
            for val_u in m_u_tup
            for val_v in m_v_tup
        )
        total_mix += mult * pair_sum
    return total_mix


@functools.lru_cache(maxsize=32768)
def _cached_prefactor_series_2x(
    degrees_tuple: tuple[int, ...],
    order_2x: int,
) -> tuple[tuple[int, int], ...]:
    """Expand a Casimir degree tuple into sorted `(exp, coeff)` pairs.

    Args:
        degrees_tuple (tuple[int, ...]): Sorted tuple of Casimir generator
            degrees `d >= 2`.
        order_2x (int): Maximum exponent in the `t^2` series expansion.

    Returns:
        tuple[tuple[int, int], ...]: Sorted `(exponent, coefficient)` pairs
        of `prod_{d in degrees_tuple} 1 / (1 - t^d)` truncated at `order_2x`.
    """
    if order_2x < 0:
        return ()
    res: dict[int, int] = {0: 1}
    for d in degrees_tuple:
        if d > order_2x:
            continue
        new_res: dict[int, int] = defaultdict(int)
        for t2_exp, c in res.items():
            for k in range((order_2x - t2_exp) // d + 1):
                new_res[t2_exp + k * d] += c
        res = new_res
    return tuple(sorted(res.items()))


def prefactor_series_2x(m_vec, order_2x, algebra="U", N=None):
    """Generates the Taylor expansion of Casimir prefactor `P(t, m)` for `t^2`.

    Constructs the polynomial expansion of the residual unbroken gauge group
    contribution up to a specified truncation order `order_2x`. The algorithm
    handles varying gauge algebras (U, SU, USp, SO) and properly evaluates the
    invariant polynomials matching the unbroken symmetry dictated by the
    magnetic flux vector `m_vec`.

    Args:
        m_vec: Tuple of integers defining the magnetic fluxes.
        order_2x: Integer setting the maximum exponent in the `t^2` series
            expansion.
        algebra: String denoting the gauge algebra ("U", "SU", "USp", or "SO").
            Defaults to "U".
        N: Integer specifying the fundamental rank/dimension for SO algebras.
            Defaults to None.

    Returns:
        Dictionary mapping the integer exponents of `t^2` to their
        corresponding integer coefficients.
    """
    if isinstance(m_vec, (int, np.integer)):
        m_vec = (int(m_vec),)

    degrees: list[int] = []

    if algebra in ("U", "SU"):
        counts = Counter(m_vec).values()
        for count in counts:
            degrees.extend(2 * j for j in range(1, count + 1))
        if algebra == "SU" and 2 in degrees:
            degrees.remove(2)
    elif algebra in ("USp", "SO"):
        fzeros = sum(1 for x in m_vec if x == 0)
        fnonzeros = [abs(x) for x in m_vec if x != 0]
        counts = Counter(fnonzeros).values()

        if algebra == "SO" and N == 2:
            # SO(2) is abelian, Weyl group is trivial, gauge group is always
            # unbroken U(1)
            degrees.append(2)
        else:
            # Non-zero fluxes contribute U(count) factors
            for count in counts:
                degrees.extend(2 * j for j in range(1, count + 1))

            # Zero fluxes contribute the unbroken group Z
            if algebra == "USp":
                if fzeros > 0:
                    degrees.extend(4 * j for j in range(1, fzeros + 1))
            elif algebra == "SO" and fzeros > 0:
                if N is not None and N % 2 == 1:
                    # SO(2r+1) PB = PC
                    degrees.extend(4 * j for j in range(1, fzeros + 1))
                else:
                    # SO(2r) PD
                    if fzeros == 1:
                        degrees.append(2)
                    else:
                        degrees.append(2 * fzeros)
                        degrees.extend(4 * j for j in range(1, fzeros))

    degrees_tuple = tuple(sorted(degrees))
    return dict(_cached_prefactor_series_2x(degrees_tuple, int(order_2x)))


def _generate_weyl_chamber_fluxes(
    algebra: str,
    flux_len: int,
    mf_u: int,
    half_integer: bool = False,
    n_val: int | None = None,
    fix_last_zero: bool = False,
    doubled_even: bool = False,
    global_form: str | None = None,
) -> list[tuple[int, ...]]:
    """Enumerate dominant Weyl-chamber magnetic flux tuples directly.

    Constructs non-increasing dominant magnetic flux vectors `m` without
    materializing out-of-chamber tuples. Supports `U(N)`, traceless `SU(N)`
    (`sum(m) == 0`), `USp(2r)` and `SO(2r+1)` (`m_a >= 0`), `SO(2r)`
    (`m_{r-2} >= |m_{r-1}|`), and simply connected `Spin(N)` (`sum(m) in 2Z`
    in integer units), as well as `m[-1] == 0` gauge fixing.

    Args:
        algebra (str): Gauge algebra family (`"U"`, `"SU"`, `"USp"`, or
            `"SO"`).
        flux_len (int): Number of flux components (`N` for `"SU"`, Cartan
            rank otherwise).
        mf_u (int): Non-negative integer magnetic flux bound per coordinate.
        half_integer (bool, optional): If `True`, enumerates doubled flux
            coordinates (`2 * m_a`). Defaults to `False`.
        n_val (int | None, optional): Fundamental dimension `N` for `"SO"`
            nodes. Defaults to `None`.
        fix_last_zero (bool, optional): If `True`, restricts to tuples with
            `m[-1] == 0` when `flux_len >= 1`. Defaults to `False`.
        doubled_even (bool, optional): If `True` while `half_integer=True`,
            enumerates doubled even integers in `[-2*mf_u, 2*mf_u]` (for
            unshifted nodes in a mixed half-integer coset) instead of doubled
            odd integers in `[-2*mf_u + 1, 2*mf_u - 1]`. Defaults to `False`.
        global_form (str | None, optional): Global group form (`"Spin"` or
            `None`). Defaults to `None`.

    Returns:
        list[tuple[int, ...]]: Dominant Weyl-chamber flux tuples in descending
        lexicographical order.
    """
    if flux_len <= 0:
        return [()]

    if half_integer:
        if doubled_even:
            bound = 2 * mf_u
            step = 2
            if bound < 0:
                return []
        else:
            if fix_last_zero:
                return []
            bound = 2 * mf_u - 1
            step = 2
            if bound < 1:
                return []
    else:
        bound = mf_u
        step = 1
        if bound < 0:
            return []

    if algebra == "U":
        if fix_last_zero:
            if flux_len == 1:
                return [(0,)]
            return [
                (*p, 0)
                for p in itertools.combinations_with_replacement(
                    range(bound, -1, -step), flux_len - 1
                )
            ]
        return list(
            itertools.combinations_with_replacement(
                range(bound, -bound - 1, -step), flux_len
            )
        )

    if algebra == "SU":
        if half_integer and not doubled_even and flux_len % 2 == 1:
            return []
        if flux_len == 1:
            return [(0,)] if (not half_integer or doubled_even) else []
        res_su: list[tuple[int, ...]] = []
        buf = [0] * flux_len

        def _rec_su(idx: int, prev_m: int, curr_sum: int) -> None:
            """Recursively populate dominant traceless `SU(N)` flux tuples.

            Args:
                idx (int): Current coordinate position in `buf`.
                prev_m (int): Upper bound `m_{idx-1}` from the preceding entry.
                curr_sum (int): Partial sum of `buf[:idx]`.
            """
            rem = flux_len - idx
            if rem == 1:
                m_last = -curr_sum
                if -bound <= m_last <= prev_m and (
                    not fix_last_zero or m_last == 0
                ):
                    buf[idx] = m_last
                    res_su.append(tuple(buf))
                return
            hi = min(prev_m, -curr_sum + (rem - 1) * bound)
            lo = max(-bound, -(curr_sum // rem))
            if fix_last_zero:
                # Since m_{N-1} == 0, all coordinates must be >= 0 and sum to 0
                hi = min(hi, 0)
                lo = max(lo, 0)
            if step == 2:
                if (bound - hi) % 2 != 0:
                    hi -= 1
                if (bound - lo) % 2 != 0:
                    lo += 1
            for m_val in range(hi, lo - 1, -step):
                buf[idx] = m_val
                _rec_su(idx + 1, m_val, curr_sum + m_val)

        _rec_su(0, bound, 0)
        return res_su

    def _filter_spin(
        tuples: list[tuple[int, ...]],
    ) -> list[tuple[int, ...]]:
        """Filter orthogonal dominant fluxes to the `Spin(N)` coroot lattice.

        Args:
            tuples (list[tuple[int, ...]]): Unfiltered `SO(N)` dominant flux
                tuples.

        Returns:
            list[tuple[int, ...]]: Filtered flux tuples when
            `global_form == "Spin"`.
        """
        if algebra != "SO" or global_form != "Spin":
            return tuples
        if not half_integer:
            return [m for m in tuples if sum(m) % 2 == 0]
        if doubled_even:
            return [m for m in tuples if (sum(m) // 2) % 2 == 0]
        return [m for m in tuples if ((sum(m) - flux_len) // 2) % 2 == 0]

    if algebra == "USp" or (
        algebra == "SO" and n_val is not None and n_val % 2 == 1
    ):
        if fix_last_zero:
            if flux_len == 1:
                return _filter_spin([(0,)])
            return _filter_spin(
                [
                    (*p, 0)
                    for p in itertools.combinations_with_replacement(
                        range(bound, -1, -step), flux_len - 1
                    )
                ]
            )
        return _filter_spin(
            list(
                itertools.combinations_with_replacement(
                    range(bound, -1, -step), flux_len
                )
            )
        )

    if algebra == "SO":
        if flux_len == 1:
            if fix_last_zero:
                return _filter_spin([(0,)])
            return _filter_spin([(m,) for m in range(bound, -bound - 1, -step)])
        if fix_last_zero:
            return _filter_spin(
                [
                    (*p, 0)
                    for p in itertools.combinations_with_replacement(
                        range(bound, -1, -step), flux_len - 1
                    )
                ]
            )
        return _filter_spin(
            [
                (*p, m_last)
                for p in itertools.combinations_with_replacement(
                    range(bound, -1, -step), flux_len - 1
                )
                for m_last in range(p[-1], -p[-1] - 1, -step)
            ]
        )

    f_raw = list(
        itertools.combinations_with_replacement(
            range(bound, -bound - 1, -step), flux_len
        )
    )
    if fix_last_zero:
        return [m for m in f_raw if not m or m[-1] == 0]
    return f_raw


def _order_nodes_for_dp(
    gauge_nodes: Sequence[int],
    edge_pairs: Sequence[tuple[int, int]],
    ranks_map: dict[int, int],
    root_node: int | None = None,
) -> tuple[list[int], int]:
    """Order gauge nodes via bottom-up leaf peeling and min-frontier core order.

    Iteratively peels degree-1 gauge leaves `v != root` so that every tree (and
    every tree hair attached to a cyclic core) reduces along single-parent
    transfers, and orders any remaining cyclic core to minimize active frontier
    width with `root` placed last.

    Args:
        gauge_nodes (Sequence[int]): Gauge node identifiers to order.
        edge_pairs (Sequence[tuple[int, int]]): Undirected gauge-to-gauge edge
            endpoint pairs.
        ranks_map (dict[int, int]): Mapping `{node_id: rank}` used for tie
            breaking.
        root_node (int | None, optional): Node required to be placed last
            (e.g. `cut_vertex` during branch evaluation). Defaults to `None`.

    Returns:
        tuple[list[int], int]: Pair `(ordered_nodes, num_peeled)` where the
        first `num_peeled` nodes each have at most one neighbor appearing after
        them in `ordered_nodes`.
    """
    nodes_list = list(gauge_nodes)
    n_total = len(nodes_list)
    if n_total <= 1:
        return nodes_list, 0

    node_set = set(nodes_list)
    adj: dict[int, set[int]] = {u: set() for u in nodes_list}
    for u, v in edge_pairs:
        if u != v and u in node_set and v in node_set:
            adj[u].add(v)
            adj[v].add(u)

    if root_node is not None and root_node in node_set:
        root = root_node
    else:
        root = max(
            nodes_list,
            key=lambda u: (len(adj[u]), ranks_map.get(u, 1), -u),
        )

    remaining = set(nodes_list)
    ordered: list[int] = []

    while len(remaining) > 1:
        leaf_candidates = [
            u
            for u in remaining
            if u != root and len(adj[u] & remaining) <= 1
        ]
        if not leaf_candidates:
            break
        best_leaf = min(
            leaf_candidates,
            key=lambda u: (
                len(adj[u] & remaining),
                ranks_map.get(u, 1),
                u,
            ),
        )
        ordered.append(best_leaf)
        remaining.remove(best_leaf)

    num_peeled = len(ordered)

    if len(remaining) > 1:
        placed = set(ordered)
        while len(remaining) > 1:
            core_candidates = [u for u in remaining if u != root]

            def _frontier_cost(cand: int) -> tuple[int, int, int]:
                """Return the active-frontier cost tuple for `cand`.

                Args:
                    cand (int): Candidate core gauge node index.

                Returns:
                    tuple[int, int, int]: Tuple `(front_cnt, rank, cand)`.
                """
                new_placed = placed | {cand}
                new_rem = remaining - {cand}
                front_cnt = sum(
                    1
                    for w in new_placed
                    if w not in ordered[:num_peeled] and (adj[w] & new_rem)
                )
                return (front_cnt, ranks_map.get(cand, 1), cand)

            best_core = min(core_candidates, key=_frontier_cost)
            ordered.append(best_core)
            placed.add(best_core)
            remaining.remove(best_core)

    ordered.append(root)
    return ordered, num_peeled


def local_monopole_dim_2x(quiver, node_idx, m_vec, flavor_map=None):
    """Evaluates local monopole dimension at a gauge node, rescaled by 2.

    Computes the localized conformal dimension `Delta(m_u)` restricted to
    the topological neighborhood of the node `node_idx`. The algorithm
    aggregates the negative vector multiplet contributions (including roots of
    U, SO, USp algebras) and the positive hypermultiplet contributions arising
    from flavor nodes and self-loops.

    Args:
        quiver: The Quiver object defining the gauge theory structure.
        node_idx: Integer index of the target gauge node.
        m_vec: Tuple of integers (or scalar int) representing the magnetic flux
            at node `node_idx`.
        flavor_map: Dictionary mapping adjacent node indices to flavor
            configurations. Defaults to None (auto-detected from `quiver`).

    Returns:
        Integer representing the 2x rescaled local monopole dimension.
    """
    from mqtools.physics import (
        _unpack_edge_channels,
        _unpack_self_loop_channels,
    )

    if isinstance(m_vec, (int, np.integer)):
        m_vec = (int(m_vec),)
    if flavor_map is None:
        flavor_map = {
            n: True
            for n, d in quiver.graph.nodes(data=True)
            if getattr(d.get("data"), "is_flavor", False)
        }
    node_data = quiver.graph.nodes[node_idx]["data"]
    alg = getattr(node_data, "algebra", "U")
    rank = node_data.rank
    N = getattr(node_data, "N", 2 * rank)

    mixed_2x = 0
    for a in range(len(m_vec)):
        for b in range(a + 1, len(m_vec)):
            if alg in ("SO", "USp"):
                mixed_2x += 2 * (
                    abs(m_vec[a] - m_vec[b]) + abs(m_vec[a] + m_vec[b])
                )
            else:
                mixed_2x += 2 * abs(m_vec[a] - m_vec[b])

    if alg == "SO" and (N % 2 == 1):
        mixed_2x += 2 * sum(abs(x) for x in m_vec)

    term2_2x = mixed_2x
    if alg == "USp":
        term2_2x += 2 * sum(abs(2 * x) for x in m_vec)

    term1_l_2x = 0
    for n1, n2, data in quiver.graph.edges(node_idx, data=True):
        w = data.get("weight", 1)
        if n1 == node_idx and n2 == node_idx:
            for mult, q_self, rep, _ in _unpack_self_loop_channels(w, alg):
                if rep == "determinant":
                    term1_l_2x += 2 * mult * abs(q_self * sum(m_vec))
                elif abs(q_self) > 1:
                    term1_l_2x += (
                        2 * mult * abs(q_self) * sum(abs(x) for x in m_vec)
                    )
                elif alg in ("U", "SU") and rep == "antisymmetric":
                    asym_sum = sum(
                        abs(m_vec[a] + m_vec[b])
                        for a in range(len(m_vec))
                        for b in range(a + 1, len(m_vec))
                    )
                    term1_l_2x += 2 * mult * asym_sum
                elif alg in ("U", "SU") and rep == "symmetric":
                    sym_sum = sum(
                        abs(m_vec[a] + m_vec[b])
                        for a in range(len(m_vec))
                        for b in range(a + 1, len(m_vec))
                    ) + sum(abs(2 * x) for x in m_vec)
                    term1_l_2x += 2 * mult * sym_sum
                elif alg == "SO" and rep == "symmetric":
                    term1_l_2x += (
                        mult
                        * 2
                        * (mixed_2x + 2 * sum(abs(2 * x) for x in m_vec))
                    )
                elif alg == "USp" and rep in ("adjoint", "symmetric"):
                    term1_l_2x += mult * 2 * term2_2x
                else:
                    term1_l_2x += mult * 2 * mixed_2x
        else:
            flavor_n = (
                n2 if n2 in flavor_map else (n1 if n1 in flavor_map else None)
            )
            if flavor_n is not None:
                f_node = quiver.graph.nodes[flavor_n]["data"]
                f_alg = getattr(f_node, "algebra", "U")
                f_rank = f_node.rank
                f_n = getattr(f_node, "N", 2 * f_rank)
                eff_f_n = (
                    2 * f_n
                    if (alg in ("SO", "USp") and f_alg in ("U", "SU"))
                    else f_n
                )
                for mult, q_node, _ in _unpack_edge_channels(
                    w, node_idx, flavor_n, node_data.is_flavor, True
                ):
                    term1_l_2x += (
                        2
                        * mult
                        * abs(q_node)
                        * eff_f_n
                        * sum(abs(x) for x in m_vec)
                    )

    return term1_l_2x // 2 - term2_2x


def _resolve_per_node_max_flux(
    quiver,
    order: int | float,
    max_flux: int | dict[int, int] | None,
    quality: str = "Good",
) -> dict[int, int]:
    """Resolve per-node magnetic flux cutoffs across all gauge nodes.

    An integer `max_flux` sets a uniform cutoff on every gauge node. When
    `max_flux` is `None` or a partial `dict[int, int]`, unmapped nodes
    receive `ceil(r_u * B_u)`, where `r_u >= 1` denotes the component lacing
    multiplier from `r_v / r_u = q_u / q_v` and `B_u` includes both the
    `"Ugly"` factor of 2 and the `SU(N)` (`N >= 3`) Weyl cancellation floor
    `floor(2 * B * (N - 1) / N)`.

    Args:
        quiver (Quiver): The quiver graph representation.
        order (int | float): Truncation order of the `t` expansion.
        max_flux (int | dict[int, int] | None): Uniform integer flux bound,
            per-node `{node_idx: bound}` mapping, or `None` for automatic
            per-node lacing bounds.
        quality (str, optional): Quiver classification (`"Good"`, `"Ugly"`,
            or `"Bad"`). Defaults to `"Good"`.

    Returns:
        dict[int, int]: Mapping from each gauge node index `u` to its
        non-negative integer magnetic flux bound.

    Raises:
        ValueError: If an integer `max_flux` or any entry in a `max_flux`
            dictionary is negative.
    """
    gauge_nodes = [
        idx
        for idx in sorted(quiver.graph.nodes())
        if not quiver.graph.nodes[idx]["data"].is_flavor
    ]
    if not gauge_nodes:
        return {}

    if isinstance(max_flux, (int, np.integer)) and not isinstance(
        max_flux, bool
    ):
        bound = int(max_flux)
        if bound < 0:
            raise ValueError(f"max_flux must be non-negative, got {bound}.")
        return dict.fromkeys(gauge_nodes, bound)

    if isinstance(max_flux, dict) and all(u in max_flux for u in gauge_nodes):
        for k, val in max_flux.items():
            if int(val) < 0:
                raise ValueError(
                    f"max_flux bound for node {k} must be non-negative, "
                    f"got {val}."
                )
        return {u: int(max_flux[u]) for u in gauge_nodes}

    from mqtools.physics import _compute_gauge_lacing_ratios

    base_order = (
        order if isinstance(order, int) else int(math.ceil(float(order)))
    )
    base_flux = 2 * base_order if quality == "Ugly" else base_order
    abs_ratios, _, components = _compute_gauge_lacing_ratios(quiver)

    default_map: dict[int, int] = {}
    for comp, _ in components:
        comp_has_flavor = any(
            quiver.graph.nodes[nb]["data"].is_flavor
            for u in comp
            for nb in quiver.graph.neighbors(u)
        )
        max_su_n = max(
            (
                getattr(quiver.graph.nodes[u]["data"], "N", 0)
                for u in comp
                if getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
                == "SU"
            ),
            default=0,
        )
        if not comp_has_flavor and max_su_n >= 3:
            comp_base = max(
                base_flux,
                (2 * base_flux * (max_su_n - 1)) // max_su_n,
            )
        else:
            comp_base = base_flux

        for u in comp:
            node_d = quiver.graph.nodes[u]["data"]
            node_base = comp_base
            if getattr(node_d, "algebra", "U") == "SU":
                n_u = getattr(node_d, "N", node_d.rank + 1)
                if n_u >= 3:
                    node_base = max(
                        node_base,
                        (2 * base_flux * (n_u - 1)) // n_u,
                    )
            ratio_u = abs_ratios.get(u, Fraction(1, 1))
            default_map[u] = int(math.ceil(ratio_u * node_base))

    if isinstance(max_flux, dict):
        for k, val in max_flux.items():
            if int(val) < 0:
                raise ValueError(
                    f"max_flux bound for node {k} must be non-negative, "
                    f"got {val}."
                )
        return {
            u: (
                int(max_flux[u])
                if u in max_flux
                else default_map.get(u, base_flux)
            )
            for u in gauge_nodes
        }

    return default_map


def _select_auto_decoupling_node(quiver) -> int | bool:
    """Select an eligible `U(N)` gauge node to decouple an overall `U(1)`.

    Restricts candidates to long `U(N)` nodes (`|L_u| == 1`, `r_u == 1`) so
    the gauge slice `m_{u,-1} = 0` meets every integer shift orbit
    `m_v -> m_v + k * L_v` once. Returns the optimal cut-vertex if it is a
    long candidate; otherwise picks maximal rank, breaking ties by lowest
    node index.

    Args:
        quiver (Quiver): The quiver graph representation.

    Returns:
        int | bool: Selected gauge node index, or `False` when the quiver
        contains no gauge nodes.
    """
    from mqtools.physics import _compute_gauge_lacing_ratios

    gauge_nodes = [
        idx
        for idx in sorted(quiver.graph.nodes())
        if not quiver.graph.nodes[idx]["data"].is_flavor
    ]
    if not gauge_nodes:
        return False

    u_nodes = [
        u
        for u in gauge_nodes
        if getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
    ]
    if not u_nodes:
        return gauge_nodes[0]

    abs_ratios, signed_int_lacing, components = _compute_gauge_lacing_ratios(
        quiver
    )
    unframed_consistent_u = [
        u
        for comp, consistent in components
        if consistent
        and not any(
            quiver.graph.nodes[nb]["data"].is_flavor
            for v in comp
            for nb in quiver.graph.neighbors(v)
        )
        for u in comp
        if getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
    ]
    pool = unframed_consistent_u if unframed_consistent_u else u_nodes
    prim_long = [u for u in pool if abs(signed_int_lacing.get(u, 1)) == 1]
    if prim_long:
        candidates = prim_long
    else:
        ratio_one = [
            u for u in pool if abs_ratios.get(u, Fraction(1, 1)) == 1
        ]
        candidates = ratio_one if ratio_one else pool

    cv_best = get_best_cut_vertex(quiver)
    if cv_best is not None and cv_best in candidates:
        return int(cv_best)

    return int(
        max(candidates, key=lambda u: quiver.graph.nodes[u]["data"].rank)
    )


def _u1_decoupling_lacing_weights(quiver, target_node: int) -> dict[int, int]:
    """Compute effective `U(1)` topological fugacity weights on a component.

    Under the decoupled shift `m_{u,a} -> m_{u,a} + k * L_u`, topological
    fugacities on the connected component of `target_node` obey
    `prod_u z_u^(N_u * L_u) = 1`.

    Args:
        quiver (Quiver): The quiver graph representation.
        target_node (int): Gauge node index at which the `U(1)` factor is
            decoupled.

    Returns:
        dict[int, int]: Mapping `{u: N_u * L_u}` across `U(N)` gauge nodes
        in the connected gauge component of `target_node`.
    """
    from mqtools.physics import _compute_gauge_lacing_ratios

    _, signed_int_lacing, components = _compute_gauge_lacing_ratios(quiver)
    for comp, consistent in components:
        if target_node in comp:
            return {
                u: (
                    quiver.graph.nodes[u]["data"].rank
                    * (signed_int_lacing.get(u, 1) if consistent else 1)
                )
                for u in comp
                if getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
            }
    return {}


def estimate_hs_complexity(
    quiver,
    max_flux: int | dict[int, int] | None = 10,
    force_dfs: bool = False,
    decoupling_node: int | bool | None = None,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
) -> bool:
    """Estimates whether Coulomb Branch HS computation will use DFS or DP.

    DFS is parallelizable, whereas DP is non-parallelizable.

    Args:
        quiver (Quiver): The quiver graph representation.
        max_flux (int | dict[int, int] | None): Maximum monopole flux per
            gauge node or `{node_idx: bound}` mapping. Defaults to 10.
        force_dfs (bool): If True, forces depth-first search summation.
            Defaults to False.
        decoupling_node (int | bool | None): Gauge node index or flag for
            decoupling the overall U(1) factor. Defaults to None.
        dp_width_threshold (int): Maximum cutwidth before switching to DFS.
            Defaults to 5.
        dp_state_threshold (int): Maximum state count before switching to DFS.
            Defaults to 1000000.

    Returns:
        bool: True if it will use DFS, False if it will use DP.
    """
    if force_dfs:
        return True

    gauge_nodes = []
    sorted_indices = sorted(quiver.graph.nodes())
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        if not node_data.is_flavor:
            gauge_nodes.append(idx)

    if decoupling_node is None:
        from mqtools.physics import _has_decoupled_u1

        decoupling_node = (
            _select_auto_decoupling_node(quiver)
            if _has_decoupled_u1(quiver)
            else False
        )
    elif decoupling_node is True:
        decoupling_node = _select_auto_decoupling_node(quiver)

    num_nodes = len(gauge_nodes)
    if num_nodes == 0:
        return False

    edge_pairs = [
        (u, v)
        for u, v in quiver.graph.edges()
        if u in gauge_nodes and v in gauge_nodes and u != v
    ]
    ranks_map = {u: quiver.graph.nodes[u]["data"].rank for u in gauge_nodes}
    root_cand = (
        decoupling_node
        if (
            isinstance(decoupling_node, int)
            and not isinstance(decoupling_node, bool)
            and decoupling_node in gauge_nodes
        )
        else None
    )
    gauge_nodes, num_peeled = _order_nodes_for_dp(
        gauge_nodes, edge_pairs, ranks_map, root_node=root_cand
    )

    flux_bound_map = _resolve_per_node_max_flux(
        quiver,
        order=10,
        max_flux=10 if max_flux is None else max_flux,
    )

    node_to_fix = -1
    if (
        isinstance(decoupling_node, int)
        and not isinstance(decoupling_node, bool)
        and decoupling_node in gauge_nodes
    ):
        node_to_fix = gauge_nodes.index(decoupling_node)

    num_fluxes = []
    bits_arr = []
    for i, u in enumerate(gauge_nodes):
        node_u = quiver.graph.nodes[u]["data"]
        rank = node_u.rank
        algebra = getattr(node_u, "algebra", "U")
        flux_len = node_u.N if algebra == "SU" else rank
        mf_u = flux_bound_map.get(u, 10)
        n_val = (
            getattr(node_u, "N", 2 * rank)
            if algebra == "SO"
            else None
        )
        f_list = _generate_weyl_chamber_fluxes(
            algebra=algebra,
            flux_len=flux_len,
            mf_u=mf_u,
            half_integer=False,
            n_val=n_val,
            fix_last_zero=(node_to_fix != -1 and i == node_to_fix),
            global_form=getattr(node_u, "global_form", None),
        )
        nf = len(f_list)
        num_fluxes.append(nf)
        bits_arr.append(int(np.ceil(np.log2(max(nf + 1, 2)))))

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

    max_width = 1 if (num_peeled > 0 and num_nodes > 1) else 0
    max_frontier_bits = 0
    for i in range(num_peeled, num_nodes):
        width = 0
        step_bits = 0
        for j in range(num_peeled, i + 1):
            has_future = False
            for u_idx, v_idx, _ in zip(edge_u, edge_v, edge_w, strict=False):
                if (u_idx == j and v_idx > i) or (v_idx == j and u_idx > i):
                    has_future = True
                    break
            if has_future:
                width += 1
                step_bits += bits_arr[j]
        max_width = max(max_width, width)
        max_frontier_bits = max(max_frontier_bits, step_bits)

    avg_fluxes = sum(num_fluxes) / num_nodes if num_nodes > 0 else 0
    expected_states = avg_fluxes**max_width

    use_dfs = (expected_states > dp_state_threshold) or (
        max_width > dp_width_threshold
    )

    if use_dfs:
        return True

    return max_frontier_bits > 62


def _get_vector_dim_2x(
    m_vec: Sequence[int], algebra: str, N: int | None
) -> int:
    """Compute twice the vector multiplet contribution to `2*Delta(m)`.

    Args:
        m_vec (Sequence[int]): Magnetic flux vector at a single gauge node.
        algebra (str): Gauge algebra family (`"U"`, `"SU"`, `"SO"`, or
            `"USp"`).
        N (int | None): Fundamental dimension `N` (used to check parity for
            SO(N)).

    Returns:
        int: Positive integer `2 * sum_{alpha in Phi^+} |alpha(m)|`
        subtracted by the vector multiplet in `2*Delta(m)`.
    """
    term2_2x = 0
    for a in range(len(m_vec)):
        for b in range(a + 1, len(m_vec)):
            if algebra in ("SO", "USp"):
                term2_2x += 2 * (
                    abs(m_vec[a] - m_vec[b]) + abs(m_vec[a] + m_vec[b])
                )
            else:
                term2_2x += 2 * abs(m_vec[a] - m_vec[b])
    if algebra == "USp":
        term2_2x += 2 * sum(abs(2 * x) for x in m_vec)
    elif algebra == "SO" and (N % 2 == 1):
        term2_2x += 2 * sum(abs(x) for x in m_vec)
    return term2_2x


def get_best_cut_vertex(quiver):
    """Identifies the optimal gauge node to factorize the Coulomb branch.

    Iterates through the gauge nodes to find the cut-vertex that maximizes
    the number of disconnected sub-quiver branches when removed. This
    factorization significantly reduces the complexity of the Hilbert series
    computation by exploiting the additivity of dimensions across disjoint
    sub-sectors.

    Args:
        quiver: The Quiver object to analyze.

    Returns:
        Integer representing the optimal cut-vertex node index, or None if
        no valid articulation point exists.
    """
    from mqtools.hilbert_series.utils.factorization import (
        get_best_cut_vertex as _get_best_cut_vertex,
    )

    return _get_best_cut_vertex(quiver)


def _truncate_poly(expr, grading_var, order):
    """Truncates a polynomial in `grading_var` to degree `order`.

    Args:
        expr: SymPy expression to expand and truncate.
        grading_var: SymPy symbol for the grading variable.
        order: Maximum exponent of `grading_var` retained in the sum.

    Returns:
        SymPy expression with exponents `0 <= k <= order`.
    """
    import sympy as sp

    if expr == 0:
        return sp.Integer(0)

    kept_terms: list[sp.Expr] = []
    fast_ok = True
    for term in sp.Add.make_args(expr):
        if not term.has(grading_var):
            if order >= 0:
                kept_terms.append(term)
            continue
        power = sp.Integer(0)
        for arg in sp.Mul.make_args(term):
            if arg == grading_var:
                power += 1
            elif isinstance(arg, sp.Pow) and arg.base == grading_var:
                power += arg.exp
            elif arg.has(grading_var):
                fast_ok = False
                break
        if not fast_ok:
            break
        if 0 <= power <= order:
            kept_terms.append(term)

    if fast_ok:
        return sp.Add(*kept_terms) if kept_terms else sp.Integer(0)

    expr = sp.expand(expr)
    if expr == 0:
        return sp.Integer(0)

    collected = sp.collect(expr, grading_var, evaluate=False)
    res_terms = []
    for term, coeff in collected.items():
        if term == 1:
            power = 0
        elif term == grading_var:
            power = 1
        elif isinstance(term, sp.Pow) and term.base == grading_var:
            power = term.exp
        else:
            if not term.has(grading_var):
                power = 0
            else:
                continue

        if power >= 0 and power <= order:
            res_terms.append(coeff * term)

    return sp.Add(*res_terms) if res_terms else sp.Integer(0)


def _resolve_half_integer_coset(
    quiver,
    half_integer: (
        bool
        | Sequence[int]
        | set[int]
        | frozenset[int]
        | dict[int, int | bool]
        | None
    ),
) -> set[int]:
    """Resolve the Dirac-admissible Z_2 half-integer magnetic flux coset.

    Determines the set of gauge node indices `u` whose magnetic fluxes take
    half-integer values `m_u in (Z + 1/2)^{r_u}` in the shifted topological
    sector. Nodes `u` with `SO(2r+1)`, `SU(2k+1)`, odd-charge self-loops, or
    odd charge `q_u` on a gauge-gauge bond `(u, v)` whose opposite charge
    `q_v` is even are pinned to integer flux `s_u = 0`, and integer-flux
    pinning propagates across all odd-odd (`(q_u % 2, q_v % 2) == (1, 1)`)
    gauge-gauge bonds.

    Args:
        quiver (Quiver): The quiver graph representation.
        half_integer (bool | Sequence[int] | set[int] | dict | None):
            Half-integer sector specification. `False` returns an empty set;
            `None` auto-activates when `SO(2r)` or `USp(2r)` gauge nodes are
            present without `SO(2r+1)` gauge nodes; `True` starts from all
            gauge nodes; a sequence, set, or `{node_id: phase}` mapping
            starts from the specified subset of gauge nodes.

    Returns:
        set[int]: Dirac-admissible subset of gauge node indices shifted by
        `1/2`.
    """
    from mqtools.physics import (
        _unpack_edge_channels,
        _unpack_self_loop_channels,
    )

    gauge_nodes = [
        n
        for n, d in quiver.graph.nodes(data=True)
        if not getattr(d.get("data"), "is_flavor", False)
    ]
    gauge_set = set(gauge_nodes)
    if half_integer is False or not gauge_set:
        return set()

    if half_integer is None:
        has_ortho = any(
            getattr(quiver.graph.nodes[n]["data"], "algebra", "U")
            in ("SO", "USp")
            for n in gauge_nodes
        )
        has_so_odd = any(
            getattr(quiver.graph.nodes[n]["data"], "algebra", "U") == "SO"
            and getattr(quiver.graph.nodes[n]["data"], "N", 0) % 2 == 1
            for n in gauge_nodes
        )
        has_spin = any(
            getattr(quiver.graph.nodes[n]["data"], "global_form", None)
            == "Spin"
            for n in gauge_nodes
        )
        if not (has_ortho and not has_so_odd and not has_spin):
            return set()
        candidates = set(gauge_set)
    elif half_integer is True:
        candidates = set(gauge_set)
    elif isinstance(half_integer, dict):
        candidates = {
            int(u)
            for u, val in half_integer.items()
            if int(u) in gauge_set
            and (
                int(val) % 2 == 1
                if isinstance(val, int) and not isinstance(val, bool)
                else bool(val)
            )
        }
    else:
        candidates = {int(u) for u in half_integer if int(u) in gauge_set}

    if not candidates:
        return set()

    pinned_zero: set[int] = set(gauge_set - candidates)
    for u in gauge_nodes:
        nd = quiver.graph.nodes[u]["data"]
        alg = getattr(nd, "algebra", "U")
        n_val = getattr(nd, "N", 2 * nd.rank)
        if alg in ("SO", "SU") and n_val % 2 == 1:
            pinned_zero.add(u)

    odd_odd_adj: dict[int, set[int]] = defaultdict(set)
    for u, v, data in quiver.graph.edges(data=True):
        w = data.get("weight", 1)
        if u == v:
            if u in gauge_set:
                nd_u = quiver.graph.nodes[u]["data"]
                alg_u = getattr(nd_u, "algebra", "U")
                n_u = getattr(nd_u, "N", 2 * nd_u.rank)
                for mult, q_self, rep, _ in _unpack_self_loop_channels(
                    w, alg_u
                ):
                    if mult <= 0:
                        continue
                    if alg_u == "U":
                        if rep == "determinant":
                            if (abs(q_self) * n_u) % 2 == 1:
                                pinned_zero.add(u)
                        elif rep in ("antisymmetric", "symmetric"):
                            pass
                        elif abs(q_self) > 1 and abs(q_self) % 2 == 1:
                            pinned_zero.add(u)
        elif u in gauge_set and v in gauge_set:
            for mult, q_u, q_v in _unpack_edge_channels(
                w, u, v, False, False
            ):
                if mult <= 0:
                    continue
                pu, pv = abs(q_u) % 2, abs(q_v) % 2
                if pu == 0 and pv == 1:
                    pinned_zero.add(v)
                elif pu == 1 and pv == 0:
                    pinned_zero.add(u)
                elif pu == 1 and pv == 1:
                    odd_odd_adj[u].add(v)
                    odd_odd_adj[v].add(u)

    queue = list(pinned_zero)
    while queue:
        curr = queue.pop()
        for nb in odd_odd_adj.get(curr, ()):
            if nb not in pinned_zero:
                pinned_zero.add(nb)
                queue.append(nb)

    return gauge_set - pinned_zero
