"""Monopole-formula primitives and flux utilities for Coulomb branch evaluation.

Provides exceptional root/weight tables, Casimir dressing factors (`prefactor`,
`prefactor_series_2x`), conformal dimension primitives (`delta_contribution`,
`local_monopole_dim_2x`, `mixing_dim_2x`), Weyl-chamber flux generators,
per-node lacing flux bounds, DP/DFS routing complexity estimation, and
half-integer magnetic coset resolution.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Any

# Numba imports
import numpy as np
import sympy as sp


_EXCEPTIONAL_ALGEBRAS = ("G2", "F4", "E6", "E7", "E8")
_EXCEPTIONAL_RANK_N: dict[str, tuple[int, int]] = {
    "G2": (2, 7),
    "F4": (4, 26),
    "E6": (6, 27),
    "E7": (7, 56),
    "E8": (8, 248),
}
_PARENTHESIZED_CLASSICAL_PREFIX: dict[str, str] = {
    "u": "U",
    "su": "SU",
    "psu": "PSU",
    "so": "SO",
    "usp": "USp",
}
_CARTAN_SPEC_RE = re.compile(r"^(?P<series>[A-Ga-gUu])_?(?P<rk>\d+)$")
_AD_EXCEPTIONAL_SPEC_RE = re.compile(
    r"^(?P<series>[A-Za-z])_?(?P<rk>\d+)_[Aa][Dd]$"
)
_DISCONNECTED_ORTHO_FORMS = ("O", "O+", "O-", "Pin+", "Pin-")
_FULL_EXCEPTIONAL_CASIMIR_DEGREES: dict[str, tuple[int, ...]] = {
    "G2": (2, 6),
    "F4": (2, 6, 8, 12),
    "E6": (2, 5, 6, 8, 9, 12),
    "E7": (2, 6, 8, 10, 12, 14, 18),
    "E8": (2, 8, 12, 14, 18, 20, 24, 30),
}


def _expected_flux_len(
    alg_s: str, n_s: int | None, rk_s: int | None
) -> int | None:
    """Infer expected flux tuple length when Cartan rank or `N` is known.

    Args:
        alg_s (str): Canonical algebra family.
        n_s (int | None): Defining dimension `N`, if specified.
        rk_s (int | None): Cartan rank, if specified.

    Returns:
        int | None: Expected flux vector length, or `None` if unconstrained.
    """
    if alg_s in _EXCEPTIONAL_RANK_N:
        return _EXCEPTIONAL_RANK_N[alg_s][0]
    if alg_s == "SU":
        if n_s is not None:
            return n_s
        if rk_s is not None:
            return rk_s + 1 if rk_s > 0 else 0
        return None
    if rk_s is not None:
        return rk_s
    if n_s is not None:
        if alg_s == "U":
            return n_s
        if alg_s in ("SO", "USp"):
            return n_s // 2
    return None


@functools.cache
def _exceptional_e_data(
    algebra: str,
) -> tuple[
    tuple[tuple[int, ...], ...],
    int,
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
]:
    """Precompute positive roots and fundamental weights for `E6`, `E7`, `E8`.

    Coordinates `a = (a_1, ..., a_r)` represent the simple-root pairings
    `a_i = alpha_i(m)` in Bourbaki numbering (where nodes `1, 3, 4, 5, 6, ...`
    form the main `A_{r-1}` line and node `2` branches off node `4`).

    Args:
        algebra (str): Exceptional algebra label (`"E6"`, `"E7"`, or `"E8"`).

    Returns:
        tuple: 4-tuple `(pos_roots, det_a, fund_weights_scaled, two_rho)` where
        `pos_roots` are positive root coefficient tuples in the simple-root
        basis, `det_a` is the Cartan determinant (`3`, `2`, or `1`),
        `fund_weights_scaled` are weight linear forms scaled by `det_a` (all
        27 weights of `27` for `E6`, 28 positive weights of `56` for `E7`, or
        120 positive roots for `E8`), and `two_rho` is the sum of positive
        roots in the simple-root basis.
    """
    r = {"E6": 6, "E7": 7, "E8": 8}[algebra]
    a_mat = 2 * np.eye(r, dtype=int)
    edges = [(0, 2), (2, 3), (3, 4), (4, 5), (1, 3)]
    if r >= 7:
        edges.append((5, 6))
    if r == 8:
        edges.append((6, 7))
    for u, v in edges:
        a_mat[u, v] = a_mat[v, u] = -1

    roots = {tuple(1 if i == j else 0 for j in range(r)) for i in range(r)}
    queue = list(roots)
    while queue:
        alpha = queue.pop()
        for i in range(r):
            pairing = sum(alpha[j] * int(a_mat[j, i]) for j in range(r))
            if pairing < 0:
                for k in range(1, -pairing + 1):
                    nxt = list(alpha)
                    nxt[i] += k
                    nxt_t = tuple(nxt)
                    if nxt_t not in roots:
                        roots.add(nxt_t)
                        queue.append(nxt_t)
    pos_roots = tuple(sorted(roots, key=lambda x: (sum(x), x)))
    two_rho = tuple(sum(rt[i] for rt in pos_roots) for i in range(r))

    if algebra == "E8":
        return pos_roots, 1, pos_roots, two_rho

    hw = (1, 0, 0, 0, 0, 0) if algebra == "E6" else (0, 0, 0, 0, 0, 0, 1)
    weights = {hw}
    w_queue = [hw]
    while w_queue:
        mu = w_queue.pop()
        for i in range(r):
            if mu[i] != 0:
                nxt = tuple(mu[j] - mu[i] * int(a_mat[i, j]) for j in range(r))
                if nxt not in weights:
                    weights.add(nxt)
                    w_queue.append(nxt)

    det_a = 3 if algebra == "E6" else 2
    a_adj = np.round(det_a * np.linalg.inv(a_mat)).astype(int)
    all_scaled = [
        tuple(int(x) for x in (np.array(mu, dtype=int) @ a_adj))
        for mu in sorted(weights)
    ]
    if algebra == "E6":
        return pos_roots, det_a, tuple(all_scaled), two_rho

    # For E7 (56), keep one representative from each +- pair (those with > 0
    # sum of coefficients, since a_adj has all positive entries).
    pos_scaled = tuple(
        c
        for c in all_scaled
        if sum(c) > 0 or (sum(c) == 0 and c > tuple(-x for x in c))
    )
    return pos_roots, det_a, pos_scaled, two_rho


def _exceptional_pos_roots(
    algebra: str, m_vec: Sequence[int]
) -> tuple[int, ...]:
    """Evaluate positive roots `alpha(m)` of an exceptional algebra on `m_vec`.

    Args:
        algebra (str): Exceptional algebra (`"G2"`, `"F4"`, `"E6"`, `"E7"`,
            or `"E8"`).
        m_vec (Sequence[int]): Flux vector `m` in the algebra's Cartan
            parameterization.

    Returns:
        tuple[int, ...]: Positive root pairings `alpha(m)` across `Phi^+`.
    """
    if not m_vec:
        return ()
    if algebra == "G2":
        m1, m2 = int(m_vec[0]), int(m_vec[1])
        return (m1, m2, m1 + m2, m1 - m2, 2 * m1 + m2, m1 + 2 * m2)
    if algebra == "F4":
        m1, m2, m3, m4 = (
            int(m_vec[0]),
            int(m_vec[1]),
            int(m_vec[2]),
            int(m_vec[3]),
        )
        long_roots = (
            m1 - m2,
            m1 + m2,
            m1 - m3,
            m1 + m3,
            m1 - m4,
            m1 + m4,
            m2 - m3,
            m2 + m3,
            m2 - m4,
            m2 + m4,
            m3 - m4,
            m3 + m4,
        )
        short_roots = (
            m1,
            m2,
            m3,
            m4,
            (m1 + m2 + m3 + m4) // 2,
            (m1 + m2 + m3 - m4) // 2,
            (m1 + m2 - m3 + m4) // 2,
            (m1 + m2 - m3 - m4) // 2,
            (m1 - m2 + m3 + m4) // 2,
            (m1 - m2 + m3 - m4) // 2,
            (m1 - m2 - m3 + m4) // 2,
            (m1 - m2 - m3 - m4) // 2,
        )
        return long_roots + short_roots
    pos_roots, _, _, _ = _exceptional_e_data(algebra)
    return tuple(
        sum(rt[k] * int(m_vec[k]) for k in range(len(m_vec)))
        for rt in pos_roots
    )


def _exceptional_numba_flux_row(
    algebra: str, m_vec: Sequence[int], *, scaled: bool = False
) -> tuple[int, ...]:
    """Return the fundamental weight vector stored in `flux_arr` for `m_vec`.

    For self-dual exceptional representations (`G2` `7`, `F4` `26`, `E7` `56`,
    `E8` `248`), stores the non-negative half-weights (with pairs of zero
    weights encoded as single `0` entries for `F4` and `E8`, and the single
    zero weight of `G2` handled via `epsilon = 1`). For complex `E6` (`27`),
    stores all 27 signed weights.

    Args:
        algebra (str): Exceptional algebra (`"G2"`, `"F4"`, `"E6"`, `"E7"`,
            or `"E8"`).
        m_vec (Sequence[int]): Flux vector `m`.
        scaled (bool, optional): If True, omits division by `det(A)` on `"E6"`
            (`3`) and `"E7"` (`2`) so `P^v` coweight pairings remain exact
            integers when paired with `det(A)`-divisible edge charges.
            Defaults to False.

    Returns:
        tuple[int, ...]: Weight row for `mixing_dim_2x_numba`.
    """
    if algebra == "G2":
        if not m_vec:
            return (0, 0, 0)
        m1, m2 = int(m_vec[0]), int(m_vec[1])
        return (m1, m2, m1 + m2)
    if algebra == "F4":
        if not m_vec:
            return (0,) * 13
        m1, m2, m3, m4 = (
            int(m_vec[0]),
            int(m_vec[1]),
            int(m_vec[2]),
            int(m_vec[3]),
        )
        return (
            m1,
            m2,
            m3,
            m4,
            (m1 + m2 + m3 + m4) // 2,
            (m1 + m2 + m3 - m4) // 2,
            (m1 + m2 - m3 + m4) // 2,
            (m1 + m2 - m3 - m4) // 2,
            (m1 - m2 + m3 + m4) // 2,
            (m1 - m2 + m3 - m4) // 2,
            (m1 - m2 - m3 + m4) // 2,
            (m1 - m2 - m3 - m4) // 2,
            0,
        )
    if algebra == "E6":
        if not m_vec:
            return (0,) * 27
        _, det_a, w_scaled, _ = _exceptional_e_data("E6")
        if scaled:
            return tuple(
                sum(c[k] * int(m_vec[k]) for k in range(6)) for c in w_scaled
            )
        return tuple(
            sum(c[k] * int(m_vec[k]) for k in range(6)) // det_a
            for c in w_scaled
        )
    if algebra == "E7":
        if not m_vec:
            return (0,) * 28
        _, det_a, w_scaled, _ = _exceptional_e_data("E7")
        if scaled:
            return tuple(
                sum(c[k] * int(m_vec[k]) for k in range(7)) for c in w_scaled
            )
        return tuple(
            sum(c[k] * int(m_vec[k]) for k in range(7)) // det_a
            for c in w_scaled
        )
    if algebra == "E8":
        if not m_vec:
            return (0,) * 124
        pos_roots, _, _, _ = _exceptional_e_data("E8")
        return (
            *(sum(rt[k] * int(m_vec[k]) for k in range(8)) for rt in pos_roots),
            0,
            0,
            0,
            0,
        )
    return tuple(int(x) for x in m_vec)


def _exceptional_full_fund_weights(
    algebra: str, m_vec: Sequence[int]
) -> tuple[int, ...]:
    """Evaluate all `N` weights of the fundamental representation on `m_vec`.

    Args:
        algebra (str): Exceptional algebra (`"G2"`, `"F4"`, `"E6"`, `"E7"`,
            or `"E8"`).
        m_vec (Sequence[int]): Flux vector `m`.

    Returns:
        tuple[int, ...]: Full tuple of `N` fundamental representation weights.
    """
    row = _exceptional_numba_flux_row(algebra, m_vec)
    if algebra == "E6":
        return row
    if algebra == "G2":
        return (*row, 0, *(-x for x in row))
    if algebra == "F4":
        pos = row[:12]
        return (*pos, 0, 0, *(-x for x in pos))
    if algebra == "E7":
        return (*row, *(-x for x in row))
    if algebra == "E8":
        pos = row[:120]
        return (*pos, 0, 0, 0, 0, 0, 0, 0, 0, *(-x for x in pos))
    return row


def _exceptional_full_fund_weights_scaled(
    algebra: str, m_vec: Sequence[int | sp.Expr]
) -> tuple[tuple[int | sp.Expr, ...], int]:
    """Return `(scaled_full_weights, scale_denom)` without floor truncation.

    Evaluates `scale_denom * mu(m)` across all `N` weights `mu` of the
    fundamental representation (`scale_denom = 3` for `E6`, `2` for `E7`, and
    `1` for `G2`, `F4`, `E8`), preserving exactness on fractional coweights in
    `P^v` outside `Q^v` for `Ad(E6)` and `Ad(E7)`.

    Args:
        algebra (str): Exceptional algebra (`"G2"`, `"F4"`, `"E6"`, `"E7"`,
            or `"E8"`).
        m_vec (Sequence[int | sp.Expr]): Flux vector `m` in Cartan coordinates.

    Returns:
        tuple[tuple[int | sp.Expr, ...], int]: Pair
        `(scaled_full_weights, scale_denom)`.
    """
    m_clean = [int(x) if isinstance(x, (int, np.integer)) else x for x in m_vec]
    if algebra == "E6":
        if not m_clean:
            return (0,) * 27, 3
        _, det_a, w_scaled, _ = _exceptional_e_data("E6")
        return (
            tuple(sum(c[k] * m_clean[k] for k in range(6)) for c in w_scaled),
            det_a,
        )
    if algebra == "E7":
        if not m_clean:
            return (0,) * 56, 2
        _, det_a, pos_scaled, _ = _exceptional_e_data("E7")
        pos_vals = tuple(
            sum(c[k] * m_clean[k] for k in range(7)) for c in pos_scaled
        )
        return (*pos_vals, *(-x for x in pos_vals)), det_a
    if all(isinstance(x, int) for x in m_clean):
        return _exceptional_full_fund_weights(algebra, m_clean), 1
    if algebra == "G2":
        m1, m2 = m_clean[0], m_clean[1]
        row_g = (m1, m2, m1 + m2)
        return (*row_g, 0, *(-x for x in row_g)), 1
    if algebra == "F4":
        m1, m2, m3, m4 = m_clean[0], m_clean[1], m_clean[2], m_clean[3]
        half = sp.Rational(1, 2)
        pos_f = (
            m1,
            m2,
            m3,
            m4,
            half * (m1 + m2 + m3 + m4),
            half * (m1 + m2 + m3 - m4),
            half * (m1 + m2 - m3 + m4),
            half * (m1 + m2 - m3 - m4),
            half * (m1 - m2 + m3 + m4),
            half * (m1 - m2 + m3 - m4),
            half * (m1 - m2 - m3 + m4),
            half * (m1 - m2 - m3 - m4),
        )
        return (*pos_f, 0, 0, *(-x for x in pos_f)), 1
    if algebra == "E8":
        pos_roots, _, _, _ = _exceptional_e_data("E8")
        pos_e8 = tuple(
            sum(rt[k] * m_clean[k] for k in range(8)) for rt in pos_roots
        )
        return (*pos_e8, 0, 0, 0, 0, 0, 0, 0, 0, *(-x for x in pos_e8)), 1
    return tuple(m_clean), 1


def _exceptional_flux_row_exact(
    algebra: str, m_vec: Sequence[int | sp.Expr]
) -> tuple[int | sp.Expr, ...]:
    """Return exact rational/integer weight row for `delta_contribution`.

    Args:
        algebra (str): Exceptional algebra (`"G2"`, `"F4"`, `"E6"`, `"E7"`,
            or `"E8"`).
        m_vec (Sequence[int | sp.Expr]): Flux vector `m`.

    Returns:
        tuple[int | sp.Expr, ...]: Exact half-weight or full-weight row
        matching `_exceptional_numba_flux_row` without integer floor truncation
        on fractional coweights.
    """
    if algebra in ("E6", "E7"):
        r_len = 27 if algebra == "E6" else 28
        if not m_vec:
            return (0,) * r_len
        _, det_a, w_scaled, _ = _exceptional_e_data(algebra)
        rk = 6 if algebra == "E6" else 7
        out: list[int | sp.Expr] = []
        for c in w_scaled:
            num = sum(c[k] * m_vec[k] for k in range(rk))
            if isinstance(num, (int, np.integer)):
                n_int = int(num)
                out.append(
                    n_int // det_a
                    if n_int % det_a == 0
                    else sp.Rational(n_int, det_a)
                )
            else:
                out.append(sp.nsimplify(num) / sp.Integer(det_a))
        return tuple(out)
    if all(isinstance(x, (int, np.integer)) for x in m_vec):
        return _exceptional_numba_flux_row(algebra, [int(x) for x in m_vec])
    w_sc, _ = _exceptional_full_fund_weights_scaled(algebra, m_vec)
    if algebra == "G2":
        return w_sc[:3]
    if algebra == "F4":
        return (*w_sc[:12], 0)
    if algebra == "E8":
        return (*w_sc[:120], 0, 0, 0, 0)
    return w_sc


def _validate_node_ad_dirac_quantization(quiver: Any, u: int) -> None:
    """Validate Dirac quantization for an `Ad(E6)` or `Ad(E7)` gauge node.

    Args:
        quiver (Any): `Quiver` object containing `u`.
        u (int): Node index in `quiver.graph`.

    Raises:
        ValueError: If `u` is a gauge node with `global_form == "Ad"` on `E6`
            or `E7` coupled to matter carrying non-trivial center charge.
    """
    nd_u = quiver.graph.nodes[u]["data"]
    if getattr(nd_u, "is_flavor", False):
        return
    alg_u = getattr(nd_u, "algebra", "U")
    gf_u = getattr(nd_u, "global_form", None)
    if gf_u != "Ad" or alg_u not in ("E6", "E7"):
        return

    from mqtools.core import _canonicalize_hyperedge_rep
    from mqtools.physics import (
        _get_quiver_hyperedges,
        _unpack_edge_channels,
        _unpack_self_loop_channels,
    )

    if alg_u == "E6":
        for n1, n2, data in quiver.graph.edges(u, data=True):
            w = data.get("weight", 1)
            if n1 == u and n2 == u:
                for mult, q_self, rep, _ in _unpack_self_loop_channels(
                    w, alg_u
                ):
                    if (
                        mult > 0
                        and rep
                        in (
                            "fundamental",
                            "antifundamental",
                            "symmetric",
                            "antisymmetric",
                        )
                        and int(q_self) % 3 != 0
                    ):
                        raise ValueError(
                            f"Dirac quantization violated on Ad(E6) = E6/Z_3 "
                            f"gauge node {u}: self-loop representation "
                            f"{rep!r} carries non-zero Z_3 center charge so "
                            "<mu, m> is not an integer on P^v(E6)."
                        )
            else:
                v = n2 if n1 == u else n1
                nd_v = quiver.graph.nodes[v]["data"]
                if getattr(nd_v, "N", 0) <= 0:
                    continue
                for mult, q_u, _ in _unpack_edge_channels(
                    w, u, v, False, getattr(nd_v, "is_flavor", False)
                ):
                    if mult > 0 and int(q_u) % 3 != 0:
                        raise ValueError(
                            f"Dirac quantization violated on Ad(E6) = E6/Z_3 "
                            f"gauge node {u}: edge ({u}, {v}) carries "
                            "fundamental 27 matter with non-zero Z_3 center "
                            "charge so <mu, m> is not an integer on P^v(E6)."
                        )
        for he in _get_quiver_hyperedges(quiver):
            if int(he.get("multiplicity", 1)) <= 0:
                continue
            nodes_he = he.get("nodes", ())
            charges_he = he.get("charges", (1,) * len(nodes_he))
            reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
            for u_a, q_a, rep_a in zip(
                nodes_he, charges_he, reps_he, strict=False
            ):
                if u_a == u:
                    r_norm = _canonicalize_hyperedge_rep(rep_a)
                    if r_norm != "adjoint" and int(q_a) % 3 != 0:
                        raise ValueError(
                            f"Dirac quantization violated on Ad(E6) = E6/Z_3 "
                            f"gauge node {u}: hyperedge {nodes_he} leg "
                            f"{r_norm!r} carries non-zero Z_3 center charge "
                            "so <mu, m> is not an integer on P^v(E6)."
                        )
        return

    # alg_u == "E7"
    for n1, n2, data in quiver.graph.edges(u, data=True):
        w = data.get("weight", 1)
        if n1 == u and n2 == u:
            for mult, q_self, rep, _ in _unpack_self_loop_channels(w, alg_u):
                if (
                    mult > 0
                    and rep in ("fundamental", "antifundamental")
                    and int(q_self) % 2 != 0
                ):
                    raise ValueError(
                        f"Dirac quantization violated on Ad(E7) = E7/Z_2 "
                        f"gauge node {u}: self-loop representation {rep!r} "
                        "carries non-zero Z_2 center charge so <mu, m> is "
                        "not an integer on P^v(E7)."
                    )
        else:
            v = n2 if n1 == u else n1
            nd_v = quiver.graph.nodes[v]["data"]
            if getattr(nd_v, "N", 0) <= 0:
                continue
            for mult, q_u, _ in _unpack_edge_channels(
                w, u, v, False, getattr(nd_v, "is_flavor", False)
            ):
                if mult > 0 and int(q_u) % 2 != 0:
                    raise ValueError(
                        f"Dirac quantization violated on Ad(E7) = E7/Z_2 "
                        f"gauge node {u}: edge ({u}, {v}) carries "
                        "fundamental 56 matter with non-zero Z_2 center "
                        "charge so <mu, m> is not an integer on P^v(E7)."
                    )
    for he in _get_quiver_hyperedges(quiver):
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        nodes_he = he.get("nodes", ())
        charges_he = he.get("charges", (1,) * len(nodes_he))
        reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
        z2_charge = 0
        for u_a, q_a, rep_a in zip(nodes_he, charges_he, reps_he, strict=False):
            if u_a == u and _canonicalize_hyperedge_rep(rep_a) in (
                "fundamental",
                "antifundamental",
            ):
                z2_charge += abs(int(q_a))
        if z2_charge % 2 != 0:
            raise ValueError(
                f"Dirac quantization violated on Ad(E7) = E7/Z_2 gauge node "
                f"{u}: hyperedge {nodes_he} attaches an odd Z_2 fundamental "
                "56 charge to the node so <mu, m> is not an integer on "
                "P^v(E7)."
            )


def _validate_exceptional_ad_dirac_quantization(quiver: Any) -> None:
    """Validate Dirac quantization across all `Ad(E6)` / `Ad(E7)` gauge nodes.

    Args:
        quiver (Any): `Quiver` object whose gauge nodes and matter are checked.

    Raises:
        ValueError: If any `Ad(E6)` or `Ad(E7)` gauge node couples to matter
            carrying non-trivial center charge.
    """
    graph = getattr(quiver, "graph", None)
    if graph is None:
        return
    for u in sorted(graph.nodes()):
        _validate_node_ad_dirac_quantization(quiver, u)


@functools.cache
def _exceptional_levi_degrees_from_mask(
    algebra: str, zero_mask: tuple[bool, ...]
) -> tuple[int, ...]:
    """Compute sorted Casimir degrees `(d_1, ..., d_r)` for a Levi subalgebra.

    Args:
        algebra (str): Exceptional algebra (`"G2"`, `"F4"`, `"E6"`, `"E7"`,
            or `"E8"`).
        zero_mask (tuple[bool, ...]): Boolean mask `alpha_i(m) == 0` over the
            simple roots `i = 0, ..., r - 1` of `algebra`.

    Returns:
        tuple[int, ...]: Sorted Casimir degrees `(d_1, ..., d_r)` in `Delta`
        units (`t^d`).
    """
    r = len(zero_mask)
    if all(zero_mask):
        return _FULL_EXCEPTIONAL_CASIMIR_DEGREES[algebra]
    active = {i for i, z in enumerate(zero_mask) if z}
    degrees: list[int] = [1] * (r - len(active))
    if not active:
        return tuple(degrees)

    if algebra == "G2":
        # Any proper non-empty subset has size 1 -> A_1
        degrees.append(2)
        return tuple(sorted(degrees))

    if algebra == "F4":
        edges = [(0, 1), (1, 2), (2, 3)]
    else:
        edges = [(0, 2), (2, 3), (3, 4), (4, 5), (1, 3)]
        if r >= 7:
            edges.append((5, 6))
        if r == 8:
            edges.append((6, 7))

    adj: dict[int, list[int]] = {i: [] for i in active}
    for u, v in edges:
        if u in active and v in active:
            adj[u].append(v)
            adj[v].append(u)

    visited: set[int] = set()
    for start in sorted(active):
        if start in visited:
            continue
        comp: set[int] = set()
        stack = [start]
        while stack:
            curr = stack.pop()
            if curr not in comp:
                comp.add(curr)
                stack.extend(nb for nb in adj[curr] if nb not in comp)
        visited |= comp
        k = len(comp)
        if algebra == "F4" and 1 in comp and 2 in comp:
            # Contains the double bond -> B_k / C_k
            degrees.extend(2 * j for j in range(1, k + 1))
        elif algebra in ("E6", "E7", "E8") and 3 in comp and len(adj[3]) == 3:
            # Contains the trivalent branch node 3 with all 3 neighbors {1,2,4}
            arm1 = 1
            arm2 = 2 if 0 in comp else 1
            arm3 = 0
            for node_idx in (4, 5, 6, 7):
                if node_idx in comp:
                    arm3 += 1
                else:
                    break
            p, q, s = sorted((arm1, arm2, arm3))
            if p == 1 and q == 1:
                # D_k (k >= 4)
                degrees.append(k)
                degrees.extend(2 * j for j in range(1, k))
            elif (p, q, s) == (1, 2, 2):
                degrees.extend(_FULL_EXCEPTIONAL_CASIMIR_DEGREES["E6"])
            elif (p, q, s) == (1, 2, 3):
                degrees.extend(_FULL_EXCEPTIONAL_CASIMIR_DEGREES["E7"])
            else:
                degrees.extend(_FULL_EXCEPTIONAL_CASIMIR_DEGREES["E8"])
        else:
            # Simply-laced linear chain -> A_k
            degrees.extend(range(2, k + 2))

    return tuple(sorted(degrees))


def _exceptional_casimir_degrees(
    algebra: str, m_vec: Sequence[int]
) -> tuple[int, ...]:
    """Return Casimir degrees `(d_1, ..., d_r)` of the unbroken Levi at `m_vec`.

    Args:
        algebra (str): Exceptional algebra (`"G2"`, `"F4"`, `"E6"`, `"E7"`,
            or `"E8"`).
        m_vec (Sequence[int]): Dominant flux vector `m`.

    Returns:
        tuple[int, ...]: Sorted Casimir degrees `(d_1, ..., d_r)` in `Delta`
        units (`t^d`).
    """
    if algebra == "G2":
        if len(m_vec) < 2:
            return _FULL_EXCEPTIONAL_CASIMIR_DEGREES["G2"]
        m1, m2 = abs(int(m_vec[0])), abs(int(m_vec[1]))
        if m1 < m2:
            m1, m2 = m2, m1
        mask = (m2 == 0, m1 == m2)
        return _exceptional_levi_degrees_from_mask("G2", mask)
    if algebra == "F4":
        if len(m_vec) < 4:
            return _FULL_EXCEPTIONAL_CASIMIR_DEGREES["F4"]
        m1, m2, m3, m4 = (
            int(m_vec[0]),
            int(m_vec[1]),
            int(m_vec[2]),
            int(m_vec[3]),
        )
        mask = (
            m2 == m3,
            m3 == m4,
            m4 == 0,
            m1 == m2 + m3 + m4,
        )
        return _exceptional_levi_degrees_from_mask("F4", mask)
    r = {"E6": 6, "E7": 7, "E8": 8}[algebra]
    if len(m_vec) < r:
        return _FULL_EXCEPTIONAL_CASIMIR_DEGREES[algebra]
    mask = tuple(int(m_vec[i]) == 0 for i in range(r))
    return _exceptional_levi_degrees_from_mask(algebra, mask)


def _flux_int_sum(
    m_vec: Sequence[int],
    is_doubled: bool = False,
    is_shifted: bool = False,
    *,
    flux_scale: int | None = None,
    flux_residue: int = 0,
) -> int:
    """Return the integer-normalized coordinate sum `sum_a n_a`.

    For scaled magnetic flux coordinates `M_a = k * n_a + r` with integer
    scale `k >= 1` and residue `0 <= r < k`, recovers `sum_a n_a =
    (sum(m_vec) - r * len(m_vec)) // k`. When `flux_scale` is `None`,
    preserves legacy `is_doubled` / `is_shifted` behavior (`k = 2` when
    `is_doubled` is `True`, else `1`; `r = 1` when `is_doubled and
    is_shifted`, else `0`).

    Args:
        m_vec (Sequence[int]): Flux vector `m` (in integer units, doubled
            `2 * m` units, or `flux_scale * m` units).
        is_doubled (bool, optional): Legacy flag indicating doubled units
            (`2 * m`) when `flux_scale` is `None`. Defaults to `False`.
        is_shifted (bool, optional): Legacy flag indicating half-integer
            shifted entries (`m_a in Z + 1/2`) when `flux_scale` is `None`.
            Defaults to `False`.
        flux_scale (int | None, optional): Positive integer flux denominator
            scale `k >= 1`, overriding `is_doubled` / `is_shifted` when not
            `None`. Defaults to `None`.
        flux_residue (int, optional): Integer coset residue `r` (`M_a == r
            mod k`) used when `flux_scale` is not `None`. Defaults to `0`.

    Returns:
        int: Integer-part coordinate sum `sum_a n_a`.

    Raises:
        TypeError: If `flux_scale` or `flux_residue` is a `bool` or
            non-integer.
        ValueError: If `flux_scale` is `< 1`.
    """
    if flux_scale is not None:
        if isinstance(flux_scale, bool) or not isinstance(
            flux_scale, (int, np.integer)
        ):
            raise TypeError(
                "flux_scale must be an integer >= 1, "
                f"got {type(flux_scale).__name__}."
            )
        if isinstance(flux_residue, bool) or not isinstance(
            flux_residue, (int, np.integer)
        ):
            raise TypeError(
                "flux_residue must be an integer, "
                f"got {type(flux_residue).__name__}."
            )
        eff_scale = int(flux_scale)
        if eff_scale < 1:
            raise ValueError(f"flux_scale must be >= 1, got {eff_scale}.")
        eff_res = int(flux_residue)
    else:
        eff_scale = 2 if is_doubled else 1
        eff_res = 1 if (is_doubled and is_shifted) else 0

    if not m_vec:
        return 0
    s = sum(int(x) for x in m_vec)
    return (s - eff_res * len(m_vec)) // eff_scale


@functools.lru_cache(maxsize=4096)
def _prefactor_cached(
    m_vec: tuple[int, ...],
    grading_var: sp.Symbol,
    algebra: str,
    N: int | None = None,
    global_form: str | None = None,
    parity_eta: int = 0,
) -> sp.Expr:
    """Compute the cached rational Casimir prefactor for a flux vector.

    Args:
        m_vec (tuple[int, ...]): Monopole flux vector `m`.
        grading_var (sp.Symbol): Grading variable `t`.
        algebra (str): Gauge algebra label (`"U"`, `"SU"`, `"USp"`, `"SO"`,
            `"O"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, or `"E8"`).
        N (int | None, optional): Fundamental dimension `N` for `"SO"` / `"O"`
            gauge nodes. Defaults to `None`.
        global_form (str | None, optional): Global group form (`"Spin"`,
            `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, or `None`). Defaults
            to `None`.
        parity_eta (int, optional): Bare monopole charge-conjugation parity
            `eta in {0, 1}` for disconnected orthogonal/Pin groups. Defaults
            to `0`.

    Returns:
        sp.Expr: Rational Casimir prefactor `P(t, m)`.
    """
    is_disc_ortho = algebra in _DISCONNECTED_ORTHO_FORMS or (
        algebra == "SO" and global_form in _DISCONNECTED_ORTHO_FORMS
    )
    eff_alg = "SO" if algebra in _DISCONNECTED_ORTHO_FORMS else algebra

    degrees: list[int] = []
    num_pow = 0
    if eff_alg in _EXCEPTIONAL_ALGEBRAS:
        degrees.extend(_exceptional_casimir_degrees(eff_alg, m_vec))
    elif eff_alg in ("U", "SU"):
        counts = Counter(m_vec).values()
        for count in counts:
            degrees.extend(range(1, count + 1))
        if eff_alg == "SU" and 1 in degrees:
            degrees.remove(1)
    elif eff_alg in ("USp", "SO"):
        fzeros = sum(1 for x in m_vec if x == 0)
        fnonzeros = [abs(x) for x in m_vec if x != 0]
        counts = Counter(fnonzeros).values()
        if is_disc_ortho:
            n_eff = (2 * len(m_vec)) if N is None else int(N)
            if parity_eta % 2 == 1:
                if n_eff % 2 == 1:
                    return sp.Integer(0)
                if fzeros > 0:
                    num_pow = fzeros
            for count in counts:
                degrees.extend(range(1, count + 1))
            if fzeros > 0:
                degrees.extend(2 * j for j in range(1, fzeros + 1))
        elif eff_alg == "SO" and N == 2:
            degrees.append(1)
        else:
            for count in counts:
                degrees.extend(range(1, count + 1))
            if eff_alg == "USp" and fzeros > 0:
                degrees.extend(2 * j for j in range(1, fzeros + 1))
            elif eff_alg == "SO" and fzeros > 0:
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
    num = grading_var**num_pow if num_pow > 0 else sp.Integer(1)
    return num / term


def prefactor(
    m_vec: Sequence[int] | int,
    grading_var: str | sp.Symbol | None = None,
    algebra: str = "U",
    N: int | None = None,
    global_form: str | None = None,
    parity_eta: int = 0,
):
    """Computes the Casimir prefactor P(t, m) for a gauge node.

    If `m_vec` breaks U(N) -> prod_k U(n_k), then
    P(t, m) = prod_k P_{U(n_k)}(0) = prod_k prod_{j=1..n_k} 1/(1 - t^j).
    For SU(N), one overall U(1) factor 1/(1 - t) is removed. For USp(2r)
    and SO(N), non-zero flux blocks contribute U(n_k) factors while zero
    flux components contribute Casimir degrees of the unbroken USp(2*f_0)
    or SO(2*f_0 + epsilon) subgroup. Disconnected orthogonal/Pin groups
    (`O`, `O+`, `O-`, `Pin+`, `Pin-`) project the unbroken `O(2*f_0 + eps)`
    factor onto charge-conjugation parity `parity_eta`. Exceptional groups
    (`G2`, `F4`, `E6`, `E7`, `E8`) use the Casimir degrees of the unbroken
    Levi subgroup `L_m`.

    Args:
        m_vec (Sequence[int] | int): Flux vector or scalar flux.
        grading_var (str | sp.Symbol | None, optional): Grading variable.
            Defaults to `t`.
        algebra (str, optional): Gauge algebra, Cartan label, or node string
            (`"U"`, `"SU"`, `"USp"`, `"SO"`, `"Spin"`, `"O"`, `"O+"`, `"O-"`,
            `"Pin+"`, `"Pin-"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"`,
            Cartan tokens such as `"A2"`, `"B2"`, `"C2"`, `"D2"`, `"U1"`, or
            node specifications such as `"SO(5)"` or `"O+(4)"`). Defaults to
            `"U"`.
        N (int | None, optional): Fundamental dimension `N` for `"SO"` / `"O"`
            algebras (distinguishing `SO(2r)` from `SO(2r+1)`). Defaults
            to `None`.
        global_form (str | None, optional): Global group form (`"Spin"`,
            `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, or `None`). Defaults
            to `None`.
        parity_eta (int, optional): Charge-conjugation parity `eta in {0, 1}`
            for disconnected orthogonal/Pin groups. Defaults to `0`.

    Returns:
        SeriesResult: Casimir prefactor wrapped in `SeriesResult`.

    Raises:
        TypeError: If `m_vec`, `N`, `algebra`, `global_form`, or `parity_eta`
            has an invalid type (including `bool` for integer arguments).
        ValueError: If `algebra`, `N`, or `global_form` is invalid, a flavor
            specification, or mutually inconsistent.
    """
    from mqtools.hilbert_series.result import SeriesResult

    if isinstance(m_vec, (bool, str, bytes)):
        raise TypeError(f"m_vec must not be a {type(m_vec).__name__}.")
    if isinstance(parity_eta, bool) or not isinstance(
        parity_eta, (int, np.integer)
    ):
        raise TypeError(
            f"parity_eta must be an integer, got {type(parity_eta).__name__}."
        )

    if grading_var is None:
        g_var = sp.Symbol("t")
    elif isinstance(grading_var, str):
        g_var = sp.Symbol(grading_var)
    else:
        g_var = grading_var

    alg_norm, n_val, eff_gf, exp_rk = _normalize_flux_primitive_algebra(
        algebra, N=N, global_form=global_form
    )
    if isinstance(m_vec, (int, np.integer)):
        v_i = int(m_vec)
        exp_len = _expected_flux_len(alg_norm, n_val, exp_rk)
        m_tuple: tuple[int, ...] = (
            (0,) * exp_len if v_i == 0 and exp_len is not None else (v_i,)
        )
    else:
        m_list: list[int] = []
        for x in m_vec:
            if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
                raise TypeError(
                    "Flux sequence entries must be integers, "
                    f"got {type(x).__name__}: {x!r}."
                )
            m_list.append(int(x))
        m_tuple = tuple(m_list)

    return SeriesResult(
        _prefactor_cached(
            m_tuple, g_var, alg_norm, n_val, eff_gf, int(parity_eta)
        ),
        grading_var=g_var,
    )


def _get_node_rep_weights_2x(
    m_2x: Sequence[int | sp.Expr],
    node_data: Any,
    rep: str = "fundamental",
    q: int = 1,
) -> tuple[int | sp.Expr, ...]:
    """Evaluate doubled representation weights `2 * q * w(m)` on `m_2x = 2*m`.

    Args:
        m_2x (Sequence[int | sp.Expr]): Doubled magnetic flux vector `2 * m`
            at the node.
        node_data (Any): Node metadata object (`QuiverNode`).
        rep (str, optional): Canonical representation label (`"fundamental"`,
            `"antifundamental"`, `"adjoint"`, `"antisymmetric"`, `"symmetric"`,
            or `"determinant"`). Defaults to `"fundamental"`.
        q (int, optional): Integer charge / weight multiplier on the leg.
            Defaults to `1`.

    Returns:
        tuple[int | sp.Expr, ...]: Tuple of `dim(R)` doubled weight values.
    """
    from mqtools.core import _canonicalize_hyperedge_rep
    from mqtools.physics import _node_rep_dim_and_index

    rep_norm = _canonicalize_hyperedge_rep(rep)
    alg = getattr(node_data, "algebra", "U")
    eff_alg = "SO" if alg in _DISCONNECTED_ORTHO_FORMS else alg
    rank = int(getattr(node_data, "rank", len(m_2x)))
    n_val = int(getattr(node_data, "N", 2 * rank))
    if getattr(node_data, "is_flavor", False) or q == 0 or len(m_2x) == 0:
        dim_r, _, _ = _node_rep_dim_and_index(node_data, rep_norm)
        return (0,) * max(1, int(dim_r))

    if eff_alg in _EXCEPTIONAL_ALGEBRAS:
        if rep_norm == "adjoint":
            pos_roots = _exceptional_pos_roots(eff_alg, m_2x)
            return tuple(
                [q * x for x in pos_roots]
                + [-q * x for x in pos_roots]
                + [0] * rank
            )
        w_sc, sc_den = _exceptional_full_fund_weights_scaled(eff_alg, m_2x)

        def _div_sc(val: int | sp.Expr) -> int | sp.Expr:
            """Divide `val` by `sc_den` preserving exact integers or rationals.

            Args:
                val (int | sp.Expr): Numerator value.

            Returns:
                int | sp.Expr: Exact quotient `val / sc_den`.
            """
            if sc_den == 1:
                return val
            if isinstance(val, (int, np.integer)):
                v_i = int(val)
                return (
                    v_i // sc_den
                    if v_i % sc_den == 0
                    else sp.Rational(v_i, sc_den)
                )
            return sp.nsimplify(val) / sp.Integer(sc_den)

        if rep_norm == "fundamental":
            return tuple(_div_sc(q * x) for x in w_sc)
        if rep_norm == "antifundamental":
            return tuple(_div_sc(-q * x) for x in w_sc)
        if rep_norm == "antisymmetric":
            return tuple(
                _div_sc(q * (w_sc[a] + w_sc[b]))
                for a in range(len(w_sc))
                for b in range(a + 1, len(w_sc))
            )
        if rep_norm == "symmetric":
            return tuple(
                _div_sc(q * (w_sc[a] + w_sc[b]))
                for a in range(len(w_sc))
                for b in range(a, len(w_sc))
            )
        return (0,)

    if eff_alg in ("U", "SU"):
        if rep_norm == "fundamental":
            return tuple(q * x for x in m_2x)
        if rep_norm == "antifundamental":
            return tuple(-q * x for x in m_2x)
        if rep_norm == "determinant":
            return (q * sum(m_2x),)
        if rep_norm == "adjoint":
            n_z = len(m_2x) - 1 if eff_alg == "SU" else len(m_2x)
            return tuple(
                [
                    q * (m_2x[a] - m_2x[b])
                    for a in range(len(m_2x))
                    for b in range(len(m_2x))
                    if a != b
                ]
                + [0] * max(0, n_z)
            )
        if rep_norm == "antisymmetric":
            return tuple(
                q * (m_2x[a] + m_2x[b])
                for a in range(len(m_2x))
                for b in range(a + 1, len(m_2x))
            )
        if rep_norm == "symmetric":
            return tuple(
                [
                    q * (m_2x[a] + m_2x[b])
                    for a in range(len(m_2x))
                    for b in range(a + 1, len(m_2x))
                ]
                + [2 * q * x for x in m_2x]
            )
        return tuple(q * x for x in m_2x)

    if eff_alg == "USp":
        fund_w = [q * x for x in m_2x] + [-q * x for x in m_2x]
        if rep_norm in ("fundamental", "antifundamental"):
            return tuple(fund_w)
        if rep_norm in ("adjoint", "symmetric"):
            return tuple(
                fund_w[a] + fund_w[b]
                for a in range(len(fund_w))
                for b in range(a, len(fund_w))
            )
        if rep_norm == "antisymmetric":
            return tuple(
                fund_w[a] + fund_w[b]
                for a in range(len(fund_w))
                for b in range(a + 1, len(fund_w))
            )
        return (0,)

    if eff_alg == "SO":
        fund_w = (
            [q * x for x in m_2x]
            + [-q * x for x in m_2x]
            + ([0] if n_val % 2 == 1 else [])
        )
        if rep_norm in ("fundamental", "antifundamental"):
            return tuple(fund_w)
        if rep_norm in ("adjoint", "antisymmetric"):
            return tuple(
                fund_w[a] + fund_w[b]
                for a in range(len(fund_w))
                for b in range(a + 1, len(fund_w))
            )
        if rep_norm == "symmetric":
            return tuple(
                fund_w[a] + fund_w[b]
                for a in range(len(fund_w))
                for b in range(a, len(fund_w))
            )
        return (0,)

    return tuple(q * x for x in m_2x)


def _hyperedge_d2_contribution_2x(
    he: dict[str, Any],
    fluxes_2x_by_node: dict[int, tuple[int, ...]],
    quiver: Any,
    flavor_map: dict[int, Any] | None = None,
) -> int:
    """Compute twice the monopole conformal dimension `2*Delta_e(m)` of `he`.

    Args:
        he (dict[str, Any]): Canonical hyperedge dictionary with keys
            `"nodes"`, `"multiplicity"`, `"charges"`, `"matter"`, `"reps"`.
        fluxes_2x_by_node (dict[int, tuple[int, ...]]): Mapping from gauge
            node index `u` to its doubled magnetic flux vector `2 * m_u`.
        quiver (Any): Parent `Quiver` instance.
        flavor_map (dict[int, Any] | None, optional): Set or mapping of flavor
            node indices. Defaults to `None`.

    Returns:
        int: Integer `2 * Delta_e(m)` contribution of the hyperedge.

    Raises:
        ValueError: If an `Ad(E6)` or `Ad(E7)` leg violates Dirac quantization.
    """
    from mqtools.physics import _node_rep_dim_and_index

    mult = int(he.get("multiplicity", 1))
    if mult <= 0:
        return 0
    nodes = he.get("nodes", ())
    charges = he.get("charges", (1,) * len(nodes))
    reps = he.get("reps", ("fundamental",) * len(nodes))
    matter = he.get("matter", "full")

    d_flav = 1
    w_lists: list[tuple[int, ...]] = []
    for u_a, q_a, rep_a in zip(nodes, charges, reps, strict=False):
        if u_a not in quiver.graph:
            return 0
        nd_a = quiver.graph.nodes[u_a]["data"]
        is_flav = (
            (u_a in flavor_map)
            if flavor_map is not None
            else getattr(nd_a, "is_flavor", False)
        )
        if is_flav or u_a not in fluxes_2x_by_node:
            dim_a, _, _ = _node_rep_dim_and_index(nd_a, rep_a)
            d_flav *= max(1, int(dim_a))
        else:
            w_a = _get_node_rep_weights_2x(
                fluxes_2x_by_node[u_a], nd_a, rep_a, int(q_a)
            )
            if any(not isinstance(x, (int, np.integer)) for x in w_a):
                raise ValueError(
                    f"Dirac quantization violated on gauge node {u_a} "
                    f"({nd_a.label}): hyperedge {nodes} has fractional "
                    "weight pairing <mu, m>."
                )
            w_lists.append(tuple(int(x) for x in w_a))

    if not w_lists:
        return 0
    if len(w_lists) == 1:
        sum_abs = sum(abs(x) for x in w_lists[0])
    elif len(w_lists) == 2:
        w0, w1 = w_lists
        sum_abs = sum(abs(x + y) for x in w0 for y in w1)
    elif len(w_lists) == 3:
        w0, w1, w2 = w_lists
        sum_abs = sum(abs(x + y + z) for x in w0 for y in w1 for z in w2)
    else:
        sum_abs = sum(abs(sum(comb)) for comb in itertools.product(*w_lists))

    denom = 4 if matter == "half" else 2
    return (mult * d_flav * sum_abs) // denom


def delta_contribution(
    quiver: Any,
    m_map: Any,
    grading_var: str | sp.Symbol | None = None,
    as_exponent: bool = False,
) -> Any:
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

    Raises:
        TypeError: If any flux entry is a `bool` or non-numeric type.
        ValueError: If `m_map` references an unknown node index or supplies a
            flux tuple with mismatched length.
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

        Raises:
            TypeError: If `x` is a `bool`.
        """
        if isinstance(x, bool):
            raise TypeError("Magnetic flux entry must be numeric, got bool.")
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
            if isinstance(val, bool):
                raise TypeError(
                    f"Magnetic flux on node {idx} must be numeric or a "
                    "sequence, got bool."
                )
            if isinstance(val, (int, float, np.integer, sp.Basic)):
                c_val = _coerce_flux_val(val)
                if c_val == 0:
                    norm_map[idx] = (0,) * flux_len
                elif flux_len == 1:
                    norm_map[idx] = (c_val,)
                else:
                    raise ValueError(
                        f"Node {idx} ({node.label}) expects a flux sequence "
                        f"of length {flux_len}, got non-zero scalar {val!r}."
                    )
            else:
                m_tup = tuple(_coerce_flux_val(x) for x in val)
                if len(m_tup) != flux_len:
                    raise ValueError(
                        f"Node {idx} ({node.label}) expects a flux sequence "
                        f"of length {flux_len}, got length {len(m_tup)}."
                    )
                norm_map[idx] = m_tup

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
            w_u = (
                _exceptional_flux_row_exact(alg_u, m_u)
                if alg_u in _EXCEPTIONAL_ALGEBRAS
                else m_u
            )
            w_v = (
                _exceptional_flux_row_exact(alg_v, m_v)
                if alg_v in _EXCEPTIONAL_ALGEBRAS
                else m_v
            )
            eff_eps_u = 1 if eps_u == 1 else 0
            eff_eps_v = 1 if eps_v == 1 else 0
            for w, q_u, q_v in _unpack_edge_channels(
                raw_w, u, v, node_u.is_flavor, node_v.is_flavor
            ):
                if alg_u in ("U", "SU", "E6") and alg_v in ("U", "SU", "E6"):
                    pair_sum = sum(
                        abs(q_u * x - q_v * y) for x in w_u for y in w_v
                    )
                    total += sp.Rational(1, 2) * w * pair_sum
                else:
                    pair_sum = sum(
                        abs(q_u * x - q_v * y) + abs(q_u * x + q_v * y)
                        for x in w_u
                        for y in w_v
                    )
                    term = sp.Rational(1, 2) * w * pair_sum
                    if eff_eps_u == 1:
                        term += (
                            sp.Rational(1, 2)
                            * w
                            * sum(abs(q_v * y) for y in w_v)
                        )
                    if eff_eps_v == 1:
                        term += (
                            sp.Rational(1, 2)
                            * w
                            * sum(abs(q_u * x) for x in w_u)
                        )
                    total += term
        else:
            # Self-loop
            for w, q_self, rep, _ in _unpack_self_loop_channels(raw_w, alg_u):
                if rep == "determinant":
                    if alg_u in ("U", "SU"):
                        total += sp.Rational(1, 2) * w * abs(q_self * sum(m_u))
                elif alg_u in _EXCEPTIONAL_ALGEBRAS:
                    q_abs_s = max(1, abs(q_self))
                    if rep in (None, "adjoint"):
                        total += (
                            w
                            * q_abs_s
                            * sum(
                                abs(x)
                                for x in _exceptional_pos_roots(alg_u, m_u)
                            )
                        )
                    elif rep in ("fundamental", "antifundamental"):
                        w_sc, sc_den = _exceptional_full_fund_weights_scaled(
                            alg_u, m_u
                        )
                        total += (
                            sp.Rational(1, 2 * sc_den)
                            * w
                            * q_abs_s
                            * sum(abs(x) for x in w_sc)
                        )
                    elif rep in ("antisymmetric", "symmetric"):
                        w_sc, sc_den = _exceptional_full_fund_weights_scaled(
                            alg_u, m_u
                        )
                        self_sum = sum(
                            abs(w_sc[a] + w_sc[b])
                            for a in range(len(w_sc))
                            for b in range(a + 1, len(w_sc))
                        )
                        if rep == "symmetric":
                            self_sum += sum(abs(2 * x) for x in w_sc)
                        total += (
                            sp.Rational(1, 2 * sc_den) * w * q_abs_s * self_sum
                        )
                elif (rep is None and abs(q_self) > 1) or rep in (
                    "fundamental",
                    "antifundamental",
                ):
                    q_abs = max(1, abs(q_self))
                    if alg_u in ("U", "SU"):
                        total += (
                            sp.Rational(1, 2)
                            * w
                            * q_abs
                            * sum(abs(x) for x in m_u)
                        )
                    else:
                        total += w * q_abs * sum(abs(x) for x in m_u)
                elif alg_u in ("U", "SU"):
                    q_abs = max(1, abs(q_self))
                    if rep == "antisymmetric":
                        self_sum = sum(
                            abs(m_u[a] + m_u[b])
                            for a in range(len(m_u))
                            for b in range(a + 1, len(m_u))
                        )
                        total += sp.Rational(1, 2) * w * q_abs * self_sum
                    elif rep == "symmetric":
                        self_sum = sum(
                            abs(m_u[a] + m_u[b])
                            for a in range(len(m_u))
                            for b in range(a + 1, len(m_u))
                        ) + sum(abs(2 * x) for x in m_u)
                        total += sp.Rational(1, 2) * w * q_abs * self_sum
                    else:
                        self_sum = sum(
                            abs(m_u[a] - m_u[b])
                            for a in range(len(m_u))
                            for b in range(a + 1, len(m_u))
                        )
                        total += w * q_abs * self_sum
                else:
                    q_abs = max(1, abs(q_self))
                    self_sum = sum(
                        abs(m_u[a] - m_u[b]) + abs(m_u[a] + m_u[b])
                        for a in range(len(m_u))
                        for b in range(a + 1, len(m_u))
                    )
                    term = w * q_abs * self_sum
                    if alg_u == "USp" and rep in ("adjoint", "symmetric"):
                        term += 2 * w * q_abs * sum(abs(x) for x in m_u)
                    elif alg_u == "SO" and rep == "symmetric":
                        term += 2 * w * q_abs * sum(abs(x) for x in m_u)
                        if eps_u == 1:
                            term += w * q_abs * sum(abs(x) for x in m_u)
                    elif eps_u == 1:
                        term += w * q_abs * sum(abs(x) for x in m_u)
                    total += term

    # Hyperedges
    from mqtools.physics import (
        _get_quiver_hyperedges,
        _node_rep_dim_and_index,
    )

    for he in _get_quiver_hyperedges(quiver):
        mult_he = int(he.get("multiplicity", 1))
        if mult_he <= 0:
            continue
        nodes_he = he.get("nodes", ())
        charges_he = he.get("charges", (1,) * len(nodes_he))
        reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
        matter_he = he.get("matter", "full")
        d_flav_he = 1
        w_lists_he: list[tuple] = []
        valid_he = True
        for u_a, q_a, rep_a in zip(nodes_he, charges_he, reps_he, strict=False):
            if u_a not in quiver.graph:
                valid_he = False
                break
            nd_a = quiver.graph.nodes[u_a]["data"]
            if nd_a.is_flavor:
                dim_a, _, _ = _node_rep_dim_and_index(nd_a, rep_a)
                d_flav_he *= max(1, int(dim_a))
            else:
                m_a_2x = tuple(2 * x for x in norm_map[u_a])
                w_lists_he.append(
                    _get_node_rep_weights_2x(m_a_2x, nd_a, rep_a, int(q_a))
                )
        if not valid_he or not w_lists_he:
            continue
        sum_abs_he = sum(
            abs(sum(comb)) for comb in itertools.product(*w_lists_he)
        )
        denom_he = 8 if matter_he == "half" else 4
        total += sp.Rational(mult_he * d_flav_he, denom_he) * sum_abs_he

    # Vector multiplets
    for i in quiver.graph.nodes():
        node = quiver.graph.nodes[i]["data"]
        if node.is_flavor:
            continue

        m = norm_map[i]
        alg = node.algebra
        eps = getattr(node, "epsilon", 0)

        if alg in _EXCEPTIONAL_ALGEBRAS:
            total -= sum(abs(x) for x in _exceptional_pos_roots(alg, m))
        elif alg in ("U", "SU"):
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


def _normalize_flux_primitive_algebra(
    algebra: str,
    N: int | None = None,
    global_form: str | None = None,
    rank: int | None = None,
) -> tuple[str, int | None, str | None, int | None]:
    """Normalize `(algebra, N, global_form, rank)` for monopole primitives.

    Args:
        algebra (str): Gauge algebra, Cartan label, or group token (`"U"`,
            `"SU"`, `"SO"`, `"USp"`, `"Spin"`, `"O+"`, `"O-"`, `"Pin+"`,
            `"Pin-"`, `"G2"`, `"F4"`, `"E6"`, `"E6_Ad"`, `"E7"`, `"E7_Ad"`,
            `"E8"`, Cartan labels such as `"A2"`, `"B2"`, `"C2"`, `"D2"`,
            `"U1"`, or node strings such as `"SO(5)"`).
        N (int | None, optional): Defining dimension `N`. Defaults to `None`.
        global_form (str | None, optional): Global form override. Defaults to
            `None`.
        rank (int | None, optional): Cartan rank hint. Defaults to `None`.

    Returns:
        tuple[str, int | None, str | None, int | None]: Canonical
        `(alg, eff_N, eff_gf, eff_rank)`.

    Raises:
        TypeError: If `algebra` or `global_form` is not a string, or if `N` or
            `rank` is a `bool` or non-integer.
        ValueError: If `algebra` is empty, a bracketed flavor string, or an
            unsupported node/Cartan specification, if `N` or `rank` is
            negative, or if explicit parameters conflict with `algebra`.
    """
    if not isinstance(algebra, str):
        raise TypeError(
            f"algebra must be a string, got {type(algebra).__name__}."
        )
    if global_form is not None and not isinstance(global_form, str):
        raise TypeError(
            "global_form must be a string or None, "
            f"got {type(global_form).__name__}."
        )
    if N is not None:
        if isinstance(N, bool) or not isinstance(N, (int, np.integer)):
            raise TypeError(
                f"N must be an integer, got {type(N).__name__}: {N!r}."
            )
        eff_n: int | None = int(N)
        if eff_n < 0:
            raise ValueError(f"N must be non-negative, got {eff_n}.")
    else:
        eff_n = None

    if rank is not None:
        if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
            raise TypeError(
                f"rank must be an integer, got {type(rank).__name__}: {rank!r}."
            )
        eff_rk: int | None = int(rank)
        if eff_rk < 0:
            raise ValueError(f"rank must be non-negative, got {eff_rk}.")
    else:
        eff_rk = None

    raw = algebra.strip()
    if not raw:
        raise ValueError("algebra specification must not be empty.")
    if raw.startswith("[") or raw.endswith("]"):
        raise ValueError(
            f"Flavor node specification {algebra!r} is not a gauge algebra."
        )

    parsed_n: int | None = None
    parsed_rk: int | None = None
    parsed_gf: str | None = None
    parsed_gf_ambig: str | None = None

    if "(" in raw or ")" in raw:
        from mqtools.core import QuiverNode

        idx_l = raw.find("(")
        spec_str = raw
        if idx_l > 0:
            prefix = raw[:idx_l].strip()
            canon_prefix = _PARENTHESIZED_CLASSICAL_PREFIX.get(prefix.lower())
            if canon_prefix is not None:
                spec_str = f"{canon_prefix}{raw[idx_l:]}"
        parsed = QuiverNode.from_str(spec_str)
        if parsed.is_flavor:
            raise ValueError(
                f"Flavor node specification {algebra!r} is not a gauge algebra."
            )
        alg_norm = parsed.algebra
        parsed_n = parsed.N
        parsed_rk = parsed.rank
        parsed_gf = parsed.global_form
        if parsed_gf == "O":
            parsed_gf_ambig = "O"
            parsed_gf = "O+"
        elif parsed_gf == "Pin+" and "+" not in raw[: max(0, idx_l)]:
            parsed_gf_ambig = "Pin"
    elif (m_ad := _AD_EXCEPTIONAL_SPEC_RE.match(raw)) is not None:
        cand_ad = f"{m_ad.group('series').upper()}{int(m_ad.group('rk'))}"
        if cand_ad not in ("E6", "E7"):
            raise ValueError(
                f"Unsupported adjoint exceptional specification {algebra!r}."
            )
        alg_norm = cand_ad
        parsed_gf = "Ad"
    elif (m_cartan := _CARTAN_SPEC_RE.match(raw)) is not None:
        series = m_cartan.group("series").upper()
        r_val = int(m_cartan.group("rk"))
        if series == "A":
            alg_norm = "SU"
            parsed_n = 0 if r_val == 0 else r_val + 1
            parsed_rk = r_val
        elif series == "B":
            alg_norm = "SO"
            parsed_n = 2 * r_val + 1
            parsed_rk = r_val
        elif series == "C":
            alg_norm = "USp"
            parsed_n = 2 * r_val
            parsed_rk = r_val
        elif series == "D":
            alg_norm = "SO"
            parsed_n = 2 * r_val
            parsed_rk = r_val
        elif series == "U":
            if r_val != 1:
                raise ValueError(
                    f"Unsupported Cartan label {algebra!r}; "
                    f"use 'U({r_val})' instead."
                )
            alg_norm = "U"
            parsed_n = 1
            parsed_rk = 1
        else:
            cand_exc = f"{series}{r_val}"
            if cand_exc not in _EXCEPTIONAL_RANK_N:
                raise ValueError(
                    f"Unsupported exceptional Cartan label {algebra!r}."
                )
            alg_norm = cand_exc
            parsed_rk, parsed_n = _EXCEPTIONAL_RANK_N[cand_exc]
    else:
        up = raw.upper()
        if up == "SPIN":
            alg_norm = "SO"
            parsed_gf = "Spin"
        elif up in ("O", "O+", "O-"):
            alg_norm = "SO"
            if up == "O":
                parsed_gf = "O+"
                parsed_gf_ambig = "O"
            else:
                parsed_gf = up
        elif up in ("PIN", "PIN+", "PIN-"):
            alg_norm = "SO"
            if up == "PIN":
                parsed_gf = "Pin+"
                parsed_gf_ambig = "Pin"
            else:
                parsed_gf = "Pin" + up[3:]
        elif up in ("U", "SU", "SO"):
            alg_norm = up
        elif up == "USP":
            alg_norm = "USp"
        elif up == "SP":
            raise ValueError(
                f"Unsupported algebra {algebra!r}; "
                "use 'USp' (with USp(2) = SU(2)) instead."
            )
        else:
            alg_norm = raw

    if global_form is not None:
        gf_clean = global_form.strip()
        gf_up = gf_clean.upper()
        if gf_up == "O":
            cand_gf = "O+"
            cand_ambig: str | None = "O"
        elif gf_up in ("O+", "O-", "SO"):
            cand_gf = gf_up
            cand_ambig = None
        elif gf_up == "PIN":
            cand_gf = "Pin+"
            cand_ambig = "Pin"
        elif gf_up in ("PIN+", "PIN-"):
            cand_gf = "Pin" + gf_up[3:]
            cand_ambig = None
        elif gf_up == "SPIN":
            cand_gf = "Spin"
            cand_ambig = None
        elif gf_up in ("AD", "ADJOINT"):
            cand_gf = "Ad"
            cand_ambig = None
        elif gf_up in ("SC", "SIMPLYCONNECTED", "SIMPLY_CONNECTED"):
            cand_gf = "SC"
            cand_ambig = None
        elif gf_up == "PSU":
            cand_gf = "PSU"
            cand_ambig = None
        elif (
            m_su_zf := re.match(
                r"^SU\s*/\s*Z_?(\d+)$", gf_clean, re.IGNORECASE
            )
        ) is not None:
            cand_gf = f"SU/Z{int(m_su_zf.group(1))}"
            cand_ambig = None
        elif (
            m_u_zf := re.match(r"^U\s*/\s*Z_?(\d+)$", gf_clean, re.IGNORECASE)
        ) is not None:
            cand_gf = f"U/Z{int(m_u_zf.group(1))}"
            cand_ambig = None
        else:
            raise ValueError(
                f"Unsupported global_form {global_form!r} for {alg_norm!r}."
            )

        if alg_norm == "SO":
            if cand_gf not in ("SO", "Spin", "O+", "O-", "Pin+", "Pin-"):
                raise ValueError(
                    f"Unsupported global_form {global_form!r} for 'SO'."
                )
            if parsed_gf is not None:
                if parsed_gf_ambig == "O":
                    if cand_gf not in ("O+", "O-"):
                        raise ValueError(
                            f"Conflicting global_form={global_form!r} "
                            f"for {algebra!r}."
                        )
                    eff_gf: str | None = (
                        parsed_gf if cand_ambig == "O" else cand_gf
                    )
                elif parsed_gf_ambig == "Pin":
                    if cand_gf not in ("Pin+", "Pin-"):
                        raise ValueError(
                            f"Conflicting global_form={global_form!r} "
                            f"for {algebra!r}."
                        )
                    eff_gf = parsed_gf if cand_ambig == "Pin" else cand_gf
                else:
                    ok_ambig = (
                        cand_ambig == "O" and parsed_gf in ("O+", "O-")
                    ) or (
                        cand_ambig == "Pin" and parsed_gf in ("Pin+", "Pin-")
                    )
                    if cand_gf != parsed_gf and not ok_ambig:
                        raise ValueError(
                            f"Conflicting global_form={global_form!r} "
                            f"for {algebra!r}."
                        )
                    eff_gf = parsed_gf
            else:
                eff_gf = None if cand_gf == "SO" else cand_gf
        elif alg_norm in ("E6", "E7"):
            if cand_gf not in ("Ad", "SC"):
                raise ValueError(
                    f"Unsupported global_form {global_form!r} "
                    f"for {alg_norm!r}."
                )
            if parsed_gf == "Ad" and cand_gf == "SC":
                raise ValueError(
                    f"Conflicting global_form={global_form!r} "
                    f"for {algebra!r}."
                )
            eff_gf = "Ad" if cand_gf == "Ad" else None
        elif alg_norm in ("U", "SU", "USp", "G2", "F4", "E8"):
            if cand_gf == "SC" and alg_norm != "U":
                if parsed_gf is not None:
                    raise ValueError(
                        f"Conflicting global_form={global_form!r} "
                        f"for {algebra!r}."
                    )
                eff_gf = None
            elif alg_norm == "SU" and (
                cand_gf == "PSU" or cand_gf.startswith("SU/Z")
            ):
                n_ref = parsed_n if parsed_n is not None else eff_n
                if cand_gf == "PSU":
                    norm_su_gf: str | None = "PSU"
                else:
                    d_su = int(cand_gf[4:])
                    if d_su < 1:
                        raise ValueError(
                            f"Invalid cyclic divisor in global_form="
                            f"{global_form!r}."
                        )
                    if n_ref is not None and n_ref > 0 and n_ref % d_su != 0:
                        raise ValueError(
                            f"Cyclic divisor {d_su} in global_form="
                            f"{global_form!r} must divide N={n_ref}."
                        )
                    if d_su == 1:
                        norm_su_gf = None
                    elif n_ref is not None and d_su == n_ref:
                        norm_su_gf = "PSU"
                    else:
                        norm_su_gf = f"SU/Z{d_su}"
                if parsed_gf is not None and parsed_gf != norm_su_gf:
                    raise ValueError(
                        f"Conflicting global_form={global_form!r} "
                        f"for {algebra!r}."
                    )
                eff_gf = norm_su_gf
            elif alg_norm == "U" and cand_gf.startswith("U/Z"):
                d_u = int(cand_gf[3:])
                if d_u < 1:
                    raise ValueError(
                        f"Invalid cyclic divisor in global_form="
                        f"{global_form!r}."
                    )
                norm_u_gf = None if d_u == 1 else f"U/Z{d_u}"
                if parsed_gf is not None and parsed_gf != norm_u_gf:
                    raise ValueError(
                        f"Conflicting global_form={global_form!r} "
                        f"for {algebra!r}."
                    )
                eff_gf = norm_u_gf
            else:
                raise ValueError(
                    f"global_form={global_form!r} is not supported "
                    f"for algebra={alg_norm!r}."
                )
        else:
            eff_gf = None if cand_gf in ("SO", "SC") else cand_gf
    else:
        eff_gf = parsed_gf

    if parsed_n is not None:
        if eff_n is not None and eff_n != parsed_n:
            raise ValueError(
                f"Explicit N={eff_n} conflicts with algebra {algebra!r} "
                f"(expected N={parsed_n})."
            )
        eff_n = parsed_n
    if parsed_rk is not None:
        if eff_rk is not None and eff_rk != parsed_rk:
            raise ValueError(
                f"Explicit rank={eff_rk} conflicts with algebra {algebra!r} "
                f"(expected rank={parsed_rk})."
            )
        eff_rk = parsed_rk

    if alg_norm in _EXCEPTIONAL_RANK_N:
        exp_rk, exp_n = _EXCEPTIONAL_RANK_N[alg_norm]
        if eff_rk is not None and eff_rk != exp_rk:
            raise ValueError(
                f"Inconsistent rank={eff_rk} for {alg_norm} "
                f"(expected rank={exp_rk})."
            )
        if eff_n is not None and eff_n != exp_n:
            raise ValueError(
                f"Inconsistent N={eff_n} for {alg_norm} (expected N={exp_n})."
            )
    elif alg_norm == "U":
        if eff_n is not None and eff_rk is not None and eff_n != eff_rk:
            raise ValueError(
                f"Inconsistent rank={eff_rk} and N={eff_n} for 'U' "
                "(expected N == rank)."
            )
    elif alg_norm == "SU":
        if eff_n == 1:
            raise ValueError("SU(N) requires N >= 2 (or N = 0), got N=1.")
        if eff_n is not None and eff_rk is not None:
            exp_n_su = eff_rk + 1 if eff_rk > 0 else 0
            if eff_n != exp_n_su:
                raise ValueError(
                    f"Inconsistent rank={eff_rk} and N={eff_n} for 'SU' "
                    f"(expected N={exp_n_su})."
                )
    elif alg_norm == "USp":
        if eff_n is not None and eff_n % 2 != 0:
            raise ValueError(
                "USp(N) requires an even dimension N = 2*rank, "
                f"got N={eff_n}."
            )
        if eff_n is not None and eff_rk is not None and eff_n != 2 * eff_rk:
            raise ValueError(
                f"Inconsistent rank={eff_rk} and N={eff_n} for 'USp' "
                f"(expected N={2 * eff_rk})."
            )
    elif alg_norm == "SO":
        if (
            eff_n is not None
            and eff_rk is not None
            and (eff_n // 2) != eff_rk
        ):
            raise ValueError(
                f"Inconsistent rank={eff_rk} and N={eff_n} for 'SO' "
                f"(expected rank={eff_n // 2})."
            )
        if eff_gf in ("Spin", "Pin+", "Pin-"):
            if eff_n is not None and eff_n < 2:
                raise ValueError(
                    f"global_form={eff_gf!r} requires N >= 2, got N={eff_n}."
                )
            if eff_n is None and eff_rk == 0:
                raise ValueError(
                    f"global_form={eff_gf!r} requires rank >= 1 (N >= 2), "
                    "got rank=0."
                )

    return alg_norm, eff_n, eff_gf, eff_rk


def generate_fluxes(
    rank: int,
    max_flux: int,
    *,
    algebra: str = "U",
    N: int | None = None,
    global_form: str | None = None,
    half_integer: bool = False,
    flux_scale: int | None = None,
    flux_residue: int = 0,
    trace_target: int = 0,
) -> Iterator[tuple[int | sp.Rational, ...]]:
    """Generate dominant Weyl-chamber magnetic flux tuples `m`.

    When called with default keyword arguments (`algebra="U"`,
    `global_form=None`, `half_integer=False`, `flux_scale=None`, `N=None`),
    returns a lazy `itertools.combinations_with_replacement` iterator over
    non-increasing integer tuples `m_1 >= m_2 >= ... >= m_rank` with
    `|m_i| <= max_flux`. For general classical, spin/pin, and exceptional
    gauge groups, shifted half-integer cosets (`half_integer=True`), or
    fractional `Z_k` cosets (`flux_scale=k`, `flux_residue=r`), delegates to
    `_generate_weyl_chamber_fluxes`.

    Args:
        rank (int): Cartan rank `r` (number of flux components, or `N - 1` for
            `SU(N)` when `N` is omitted).
        max_flux (int): Maximum absolute flux value `max_flux`.
        algebra (str, optional): Gauge algebra, Cartan label, or node string
            (`"U"`, `"SU"`, `"PSU(N)"`, `"SO"`, `"USp"`, `"Spin"`, `"O+"`,
            `"O-"`, `"Pin+"`, `"Pin-"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`,
            `"E8"`, Cartan labels such as `"A2"`, `"B2"`, `"C2"`, `"D2"`,
            `"U1"`, or node strings such as `"SO(5)"`). Defaults to `"U"`.
        N (int | None, optional): Defining dimension `N` (disambiguating
            `SO(2r)` vs `SO(2r+1)` and setting `SU(N)` tuple length). Defaults
            to `None`.
        global_form (str | None, optional): Global group form (`"Spin"`,
            `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, `"Ad"`, `"PSU"`, `"SU/Z{d}"`,
            `"U/Z{k}"`, or `None`). Defaults to `None`.
        half_integer (bool, optional): If `True` (and `flux_scale` is `None`),
            enumerates the shifted half-integer coset `(Z + 1/2)^r` as exact
            `sp.Rational` tuples. Defaults to `False`.
        flux_scale (int | None, optional): Optional positive integer flux
            denominator `k >= 1` (`m_a = M_a / k` with `M_a == flux_residue
            mod k`). Defaults to `None`.
        flux_residue (int, optional): Residue `0 <= r < flux_scale` when
            `flux_scale` is specified. Defaults to `0`.
        trace_target (int, optional): Target scaled coordinate sum
            `sum(M_a) == trace_target` for `"SU"` nodes. Defaults to `0`.

    Returns:
        Iterator[tuple[int | sp.Rational, ...]]: Iterator of dominant
        Weyl-chamber magnetic flux tuples.

    Raises:
        TypeError: If `rank`, `max_flux`, `N`, `flux_scale`, `flux_residue`,
            or `trace_target` is a `bool` or non-integer, if `half_integer` is
            not a `bool`, or if `algebra` or `global_form` has an invalid
            type.
        ValueError: If `rank` or `N` is negative, if `flux_scale < 1` or
            `flux_residue` is outside `[0, flux_scale)`, or if `algebra`, `N`,
            `rank`, and `global_form` are invalid or mutually inconsistent.
    """
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
        raise TypeError(
            f"rank must be an integer, got {type(rank).__name__}: {rank!r}."
        )
    if isinstance(max_flux, bool) or not isinstance(
        max_flux, (int, np.integer)
    ):
        raise TypeError(
            "max_flux must be an integer, "
            f"got {type(max_flux).__name__}: {max_flux!r}."
        )
    if not isinstance(half_integer, bool):
        raise TypeError(
            f"half_integer must be a bool, got {type(half_integer).__name__}."
        )
    if flux_scale is not None:
        if isinstance(flux_scale, bool) or not isinstance(
            flux_scale, (int, np.integer)
        ):
            raise TypeError(
                "flux_scale must be an integer >= 1, "
                f"got {type(flux_scale).__name__}."
            )
        if int(flux_scale) < 1:
            raise ValueError(
                f"flux_scale must be >= 1, got {int(flux_scale)}."
            )
    if isinstance(flux_residue, bool) or not isinstance(
        flux_residue, (int, np.integer)
    ):
        raise TypeError(
            "flux_residue must be an integer, "
            f"got {type(flux_residue).__name__}."
        )
    if isinstance(trace_target, bool) or not isinstance(
        trace_target, (int, np.integer)
    ):
        raise TypeError(
            "trace_target must be an integer, "
            f"got {type(trace_target).__name__}."
        )
    rk_in = int(rank)
    mf_in = int(max_flux)
    if rk_in < 0:
        raise ValueError(f"rank must be non-negative, got {rk_in}.")

    if (
        algebra == "U"
        and N is None
        and global_form is None
        and not half_integer
        and flux_scale is None
        and int(flux_residue) == 0
        and int(trace_target) == 0
    ):
        rev_range = range(mf_in, -mf_in - 1, -1)
        return itertools.combinations_with_replacement(rev_range, rk_in)

    alg_norm, eff_n, eff_gf, eff_rk = _normalize_flux_primitive_algebra(
        algebra, N=N, global_form=global_form, rank=rk_in
    )
    rk_val = eff_rk if eff_rk is not None else rk_in
    if alg_norm == "SU":
        flux_len = (
            eff_n if eff_n is not None else (rk_val + 1 if rk_val >= 1 else 0)
        )
    else:
        flux_len = rk_val
    n_val = (
        eff_n
        if eff_n is not None
        else (2 * flux_len if alg_norm == "SO" else None)
    )
    raw_tuples = _generate_weyl_chamber_fluxes(
        algebra=alg_norm,
        flux_len=flux_len,
        mf_u=mf_in,
        half_integer=half_integer,
        n_val=n_val,
        global_form=eff_gf,
        flux_scale=flux_scale,
        flux_residue=int(flux_residue),
        trace_target=int(trace_target),
    )
    if flux_scale is not None:
        k_val = int(flux_scale)
        if k_val > 1:
            return iter(
                tuple(sp.Rational(x, k_val) for x in tup)
                for tup in raw_tuples
            )
        return iter(raw_tuples)
    if half_integer:
        return iter(
            tuple(sp.Rational(x, 2) for x in tup) for tup in raw_tuples
        )
    return iter(raw_tuples)


def mixing_dim_2x(
    m_u: Any,
    m_v: Any,
    edge_weight: Any = 1,
    *extra_args: Any,
    u_algebra: str = "U",
    v_algebra: str = "U",
    u_n: int | None = None,
    v_n: int | None = None,
    **kwargs: Any,
) -> int | sp.Rational:
    """Compute the `2x` rescaled hypermultiplet mixing dimension on an edge.

    Supports two calling conventions:
    1. `mixing_dim_2x(m_u, m_v, edge_weight=1, *, u_algebra="U",
       v_algebra="U", u_N=None, v_N=None)` for standalone magnetic flux tuples
       `m_u`, `m_v` across unitary, orthosymplectic, or exceptional endpoints.
    2. `mixing_dim_2x(quiver, u, v, m_u, m_v[, edge_weight])` reading endpoint
       algebras, `SO(2r+1)` parities, flavor flags, and edge multiplicity/charge
       directly from `quiver`.

    Args:
        m_u (Any): Magnetic flux tuple/scalar at node `u`, or a `Quiver`
            instance when using the 5-argument `(quiver, u, v, m_u, m_v)` form.
        m_v (Any): Magnetic flux tuple/scalar at node `v`, or source node index
            `u` in the `Quiver` form.
        edge_weight (Any, optional): Edge multiplicity `w` or charge tuple
            `(q_u, q_v)` / `(w, q_u, q_v)`, or target node index `v` in the
            `Quiver` form. Defaults to `1`.
        *extra_args (Any): Remaining positional `(m_u, m_v[, edge_weight])`
            arguments when `m_u` is a `Quiver`.
        u_algebra (str, optional): Endpoint algebra at `u` in standalone mode.
            Defaults to `"U"`.
        v_algebra (str, optional): Endpoint algebra at `v` in standalone mode.
            Defaults to `"U"`.
        u_n (int | None, optional): Defining dimension `N_u` at `u` (also
            accepted via keyword `u_N`). Defaults to `None`.
        v_n (int | None, optional): Defining dimension `N_v` at `v` (also
            accepted via keyword `v_N`). Defaults to `None`.
        **kwargs (Any): Optional uppercase aliases `u_N` and `v_N` for `u_n`
            and `v_n`.

    Returns:
        int | sp.Rational: Doubled edge hypermultiplet conformal dimension
        `2 * Delta_mix(u, v; m_u, m_v)`.

    Raises:
        TypeError: If unexpected positional or keyword arguments are passed, or
            if boolean or invalid-type values are supplied for fluxes,
            endpoint algebras, or defining dimensions.
        ValueError: If standalone endpoint algebra/dimension specifications are
            invalid, flavor-bracketed, or inconsistent with flux tuple lengths.
    """
    from mqtools.core import CoreQuiver
    from mqtools.physics import _unpack_edge_channels

    eff_u_n = kwargs.pop("u_N", u_n)
    eff_v_n = kwargs.pop("v_N", v_n)
    if kwargs:
        bad_kw = next(iter(kwargs))
        raise TypeError(
            f"mixing_dim_2x() got an unexpected keyword argument {bad_kw!r}"
        )

    def _coerce_mix_flux(
        raw_f: Any, exp_len: int | None = None
    ) -> tuple[Any, ...]:
        """Normalize scalar or sequence flux `raw_f` into a numeric tuple.

        Args:
            raw_f (Any): Scalar integer/rational or sequence of flux entries.
            exp_len (int | None, optional): Expected length when `raw_f == 0`.

        Returns:
            tuple[Any, ...]: Exact `int` or `sp.Rational` flux tuple.

        Raises:
            TypeError: If `raw_f` or any sequence entry is a `bool`.
        """
        if isinstance(raw_f, (bool, str, bytes)):
            raise TypeError(
                f"Flux value must not be a {type(raw_f).__name__}."
            )
        if isinstance(raw_f, (int, np.integer)):
            v_i = int(raw_f)
            if v_i == 0 and exp_len is not None:
                return (0,) * exp_len
            return (v_i,)
        if isinstance(raw_f, (float, sp.Basic)):
            r_v = sp.nsimplify(raw_f, rational=True)
            v_c = int(r_v) if getattr(r_v, "is_Integer", False) else r_v
            if v_c == 0 and exp_len is not None:
                return (0,) * exp_len
            return (v_c,)
        out_l: list[Any] = []
        for item in raw_f:
            if isinstance(item, bool):
                raise TypeError("Flux sequence entries must not be bool.")
            if isinstance(item, (int, np.integer)):
                out_l.append(int(item))
            else:
                r_i = sp.nsimplify(item, rational=True)
                out_l.append(
                    int(r_i) if getattr(r_i, "is_Integer", False) else r_i
                )
        return tuple(out_l)

    if isinstance(m_u, CoreQuiver) or hasattr(m_u, "graph"):
        quiver_obj = m_u
        if len(extra_args) not in (2, 3):
            raise TypeError(
                "Quiver form expects mixing_dim_2x(quiver, u, v, m_u, m_v"
                "[, edge_weight])."
            )
        u_idx = int(m_v)
        v_idx = int(edge_weight)
        flux_u_raw = extra_args[0]
        flux_v_raw = extra_args[1]
        if len(extra_args) == 3:
            eff_weight = extra_args[2]
        elif u_idx != v_idx and quiver_obj.graph.has_edge(u_idx, v_idx):
            eff_weight = quiver_obj.graph.edges[u_idx, v_idx].get("weight", 1)
        else:
            return 0
        nd_u = quiver_obj.graph.nodes[u_idx]["data"]
        nd_v = quiver_obj.graph.nodes[v_idx]["data"]
        alg_u = nd_u.algebra
        alg_v = nd_v.algebra
        eps_u = 1 if getattr(nd_u, "epsilon", 0) == 1 else 0
        eps_v = 1 if getattr(nd_v, "epsilon", 0) == 1 else 0
        is_flav_u = bool(getattr(nd_u, "is_flavor", False))
        is_flav_v = bool(getattr(nd_v, "is_flavor", False))
        len_u = nd_u.N if alg_u == "SU" else nd_u.rank
        len_v = nd_v.N if alg_v == "SU" else nd_v.rank
        m_u_tup = _coerce_mix_flux(flux_u_raw, exp_len=len_u)
        m_v_tup = _coerce_mix_flux(flux_v_raw, exp_len=len_v)
    else:
        if extra_args:
            raise TypeError(
                f"mixing_dim_2x() received unexpected positional arguments "
                f"{extra_args!r}."
            )
        u_idx, v_idx = 0, 1
        eff_weight = edge_weight
        is_flav_u, is_flav_v = False, False
        alg_u, eff_un, _, rk_u = _normalize_flux_primitive_algebra(
            u_algebra, N=eff_u_n
        )
        alg_v, eff_vn, _, rk_v = _normalize_flux_primitive_algebra(
            v_algebra, N=eff_v_n
        )
        eps_u = (
            1
            if (
                alg_u == "G2"
                or (alg_u == "SO" and eff_un is not None and eff_un % 2 == 1)
            )
            else 0
        )
        eps_v = (
            1
            if (
                alg_v == "G2"
                or (alg_v == "SO" and eff_vn is not None and eff_vn % 2 == 1)
            )
            else 0
        )

        len_u = _expected_flux_len(alg_u, eff_un, rk_u)
        len_v = _expected_flux_len(alg_v, eff_vn, rk_v)
        m_u_tup = _coerce_mix_flux(m_u, exp_len=len_u)
        m_v_tup = _coerce_mix_flux(m_v, exp_len=len_v)
        if len_u is not None and len(m_u_tup) != len_u:
            raise ValueError(
                f"Endpoint u ({u_algebra!r}) expects a flux vector of length "
                f"{len_u}, got length {len(m_u_tup)}."
            )
        if len_v is not None and len(m_v_tup) != len_v:
            raise ValueError(
                f"Endpoint v ({v_algebra!r}) expects a flux vector of length "
                f"{len_v}, got length {len(m_v_tup)}."
            )

    w_u = (
        _exceptional_flux_row_exact(alg_u, m_u_tup)
        if alg_u in _EXCEPTIONAL_ALGEBRAS
        else m_u_tup
    )
    w_v = (
        _exceptional_flux_row_exact(alg_v, m_v_tup)
        if alg_v in _EXCEPTIONAL_ALGEBRAS
        else m_v_tup
    )

    total_mix: Any = 0
    for mult, q_u, q_v in _unpack_edge_channels(
        eff_weight, u_idx, v_idx, is_flav_u, is_flav_v
    ):
        if alg_u in ("U", "SU", "E6") and alg_v in ("U", "SU", "E6"):
            pair_sum = sum(abs(q_u * x - q_v * y) for x in w_u for y in w_v)
            total_mix += mult * pair_sum
        else:
            pair_sum = sum(
                abs(q_u * x - q_v * y) + abs(q_u * x + q_v * y)
                for x in w_u
                for y in w_v
            )
            term = mult * pair_sum
            if eps_u == 1:
                term += mult * sum(abs(q_v * y) for y in w_v)
            if eps_v == 1:
                term += mult * sum(abs(q_u * x) for x in w_u)
            total_mix += term

    if isinstance(total_mix, sp.Rational) and total_mix.q == 1:
        return int(total_mix)
    if isinstance(total_mix, (int, np.integer)):
        return int(total_mix)
    return total_mix


@functools.lru_cache(maxsize=4096)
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


def _clear_coulomb_caches() -> None:
    """Clear internal LRU caches for Casimir prefactor evaluations."""
    _prefactor_cached.cache_clear()
    _cached_prefactor_series_2x.cache_clear()


def prefactor_series_2x(
    m_vec,
    order_2x,
    algebra="U",
    N=None,
    global_form=None,
    parity_eta=0,
):
    """Generates the Taylor expansion of Casimir prefactor `P(t, m)` for `t^2`.

    Constructs the polynomial expansion of the residual unbroken gauge group
    contribution up to a specified truncation order `order_2x`. The algorithm
    handles varying gauge algebras (`U`, `SU`, `USp`, `SO`, `O`, `G2`, `F4`,
    `E6`, `E7`, `E8`) and global forms (`Spin`, `O`, `O+`, `O-`, `Pin+`,
    `Pin-`) and evaluates the invariant polynomials matching the unbroken
    symmetry dictated by the magnetic flux vector `m_vec`.

    Args:
        m_vec (Sequence[int] | int): Tuple or scalar of integers defining the
            magnetic fluxes.
        order_2x (int): Integer setting the maximum exponent in the `t^2`
            series expansion.
        algebra (str, optional): String denoting the gauge algebra, Cartan
            label, or node specification (`"U"`, `"SU"`, `"USp"`, `"SO"`,
            `"Spin"`, `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, `"G2"`,
            `"F4"`, `"E6"`, `"E7"`, `"E8"`, Cartan tokens such as `"B2"`, or
            node strings such as `"SO(5)"` or `"O+(4)"`). Defaults to `"U"`.
        N (int | None, optional): Integer specifying the fundamental dimension
            for `SO` / `O` algebras. Defaults to `None`.
        global_form (str | None, optional): Optional global group form
            (`"Spin"`, `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, or `None`).
            Defaults to `None`.
        parity_eta (int, optional): Bare monopole charge-conjugation parity
            `eta in {0, 1}` for disconnected orthogonal/Pin groups. Defaults
            to `0`.

    Returns:
        dict[int, int]: Dictionary mapping the integer exponents of `t^2` to
        their corresponding integer coefficients.

    Raises:
        TypeError: If `m_vec`, `order_2x`, `N`, `algebra`, `global_form`, or
            `parity_eta` has an invalid type (including `bool` for integer
            arguments).
        ValueError: If `algebra`, `N`, or `global_form` is invalid, a flavor
            specification, or mutually inconsistent.
    """
    if isinstance(m_vec, (bool, str, bytes)):
        raise TypeError(f"m_vec must not be a {type(m_vec).__name__}.")
    if isinstance(order_2x, bool) or not isinstance(
        order_2x, (int, np.integer)
    ):
        raise TypeError(
            f"order_2x must be an integer, got {type(order_2x).__name__}."
        )
    if isinstance(parity_eta, bool) or not isinstance(
        parity_eta, (int, np.integer)
    ):
        raise TypeError(
            f"parity_eta must be an integer, got {type(parity_eta).__name__}."
        )

    exp_rk: int | None = None
    if (
        algebra not in ("U", "SU", "SO", "USp", "G2", "F4", "E6", "E7", "E8")
        or isinstance(N, bool)
        or (
            N is not None
            and (
                not isinstance(N, (int, np.integer))
                or N < 0
                or (algebra == "USp" and N % 2 != 0)
                or (algebra == "SU" and N == 1)
                or (
                    algebra in _EXCEPTIONAL_RANK_N
                    and _EXCEPTIONAL_RANK_N[algebra][1] != N
                )
            )
        )
        or (
            global_form is not None
            and (
                not isinstance(global_form, str)
                or global_form
                not in (
                    "Spin",
                    "O+",
                    "O-",
                    "Pin+",
                    "Pin-",
                    "Ad",
                )
                or (algebra == "SO" and global_form == "Ad")
                or (algebra in ("E6", "E7") and global_form != "Ad")
                or algebra not in ("SO", "E6", "E7")
                or (
                    algebra == "SO"
                    and N is not None
                    and N < 2
                    and global_form in ("Spin", "Pin+", "Pin-")
                )
            )
        )
    ):
        algebra, N, global_form, exp_rk = _normalize_flux_primitive_algebra(
            algebra, N=N, global_form=global_form
        )

    if isinstance(m_vec, (int, np.integer)):
        v_i = int(m_vec)
        exp_len = _expected_flux_len(algebra, N, exp_rk)
        m_vec = (0,) * exp_len if v_i == 0 and exp_len is not None else (v_i,)
    elif type(m_vec) is not tuple or not all(type(x) is int for x in m_vec):
        m_list: list[int] = []
        for x in m_vec:
            if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
                raise TypeError(
                    "Flux sequence entries must be integers, "
                    f"got {type(x).__name__}: {x!r}."
                )
            m_list.append(int(x))
        m_vec = tuple(m_list)

    is_disc_ortho = algebra in _DISCONNECTED_ORTHO_FORMS or (
        algebra == "SO" and global_form in _DISCONNECTED_ORTHO_FORMS
    )
    eff_alg = "SO" if algebra in _DISCONNECTED_ORTHO_FORMS else algebra

    degrees: list[int] = []
    shift_2x = 0

    if eff_alg in _EXCEPTIONAL_ALGEBRAS:
        degrees.extend(
            2 * d for d in _exceptional_casimir_degrees(eff_alg, m_vec)
        )
    elif eff_alg in ("U", "SU"):
        counts = Counter(m_vec).values()
        for count in counts:
            degrees.extend(2 * j for j in range(1, count + 1))
        if eff_alg == "SU" and 2 in degrees:
            degrees.remove(2)
    elif eff_alg in ("USp", "SO"):
        fzeros = sum(1 for x in m_vec if x == 0)
        fnonzeros = [abs(x) for x in m_vec if x != 0]
        counts = Counter(fnonzeros).values()

        if is_disc_ortho:
            n_eff = (2 * len(m_vec)) if N is None else int(N)
            if int(parity_eta) % 2 == 1:
                if n_eff % 2 == 1:
                    return {}
                if fzeros > 0:
                    shift_2x = 2 * fzeros
            for count in counts:
                degrees.extend(2 * j for j in range(1, count + 1))
            if fzeros > 0:
                degrees.extend(4 * j for j in range(1, fzeros + 1))
        elif eff_alg == "SO" and N == 2:
            # SO(2) is abelian, Weyl group is trivial, gauge group is always
            # unbroken U(1)
            degrees.append(2)
        else:
            # Non-zero fluxes contribute U(count) factors
            for count in counts:
                degrees.extend(2 * j for j in range(1, count + 1))

            # Zero fluxes contribute the unbroken group Z
            if eff_alg == "USp":
                if fzeros > 0:
                    degrees.extend(4 * j for j in range(1, fzeros + 1))
            elif eff_alg == "SO" and fzeros > 0:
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
    rem_order = int(order_2x) - shift_2x
    if rem_order < 0:
        return {}
    base_pairs = _cached_prefactor_series_2x(degrees_tuple, rem_order)
    if shift_2x == 0:
        return dict(base_pairs)
    return {e + shift_2x: c for e, c in base_pairs}


def _generate_weyl_chamber_fluxes(
    algebra: str,
    flux_len: int,
    mf_u: int,
    half_integer: bool = False,
    n_val: int | None = None,
    fix_last_zero: bool = False,
    doubled_even: bool = False,
    global_form: str | None = None,
    fix_any_zero: bool = False,
    flux_scale: int | None = None,
    flux_residue: int = 0,
    trace_target: int = 0,
) -> list[tuple[int, ...]]:
    """Enumerate dominant Weyl-chamber magnetic flux tuples directly.

    Constructs non-increasing dominant magnetic flux vectors `m` without
    materializing out-of-chamber tuples. Supports `U(N)`, traceless or
    trace-shifted `SU(N)` (`sum(m) == trace_target`), `USp(2r)`, `SO(2r+1)`,
    and disconnected `O(N)` / `Pin(N)` (`m_a >= 0`), `SO(2r)`
    (`m_{r-2} >= |m_{r-1}|`), simply connected `Spin(N)` and `Pin+/Pin-(N)`
    (`sum(m) in 2Z` in integer units), and exceptional `G2`, `F4`, `E6`,
    `E7`, `E8`, as well as general `Z_k`-scaled cosets (`M_a = k * n_a + r_u`
    with `flux_scale=k`, `flux_residue=r_u`).

    Args:
        algebra (str): Gauge algebra family (`"U"`, `"SU"`, `"USp"`, `"SO"`,
            `"O"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, or `"E8"`).
        flux_len (int): Number of flux components (`N` for `"SU"`, Cartan
            rank otherwise).
        mf_u (int): Non-negative integer magnetic flux bound per coordinate.
        half_integer (bool, optional): Legacy flag enumerating doubled flux
            coordinates (`2 * m_a`) when `flux_scale` is `None`. Defaults to
            `False`.
        n_val (int | None, optional): Fundamental dimension `N` for `"SO"`
            nodes. Defaults to `None`.
        fix_last_zero (bool, optional): If `True`, restricts to tuples with
            `m[-1] == 0` (or `m[-1] == flux_residue` on `"U"` when
            `flux_scale` is active) when `flux_len >= 1`. Defaults to `False`.
        doubled_even (bool, optional): If `True` while `half_integer=True`
            (and `flux_scale` is `None`), enumerates doubled even integers in
            `[-2*mf_u, 2*mf_u]` instead of doubled odd integers. Defaults to
            `False`.
        global_form (str | None, optional): Global group form (`"Spin"`,
            `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, `"Ad"`, `"PSU"`,
            `"SU/Z{d}"`, `"U/Z{k}"`, or `None`). Defaults to `None`.
        fix_any_zero (bool, optional): If `True`, restricts to tuples that
            contain at least one `0` coordinate (`0 in m`). Defaults to
            `False`.
        flux_scale (int | None, optional): Positive integer flux denominator
            scale `k >= 1` (`M_a = k * m_a`). When `None`, falls back to
            `half_integer` / `doubled_even`. Defaults to `None`.
        flux_residue (int, optional): Coset residue `0 <= r_u < flux_scale`
            satisfying `M_a == r_u (mod flux_scale)`. Defaults to `0`.
        trace_target (int, optional): Target scaled coordinate sum
            `sum_a M_a == trace_target` for `"SU"`. Defaults to `0`.

    Returns:
        list[tuple[int, ...]]: Dominant Weyl-chamber flux tuples in descending
        lexicographical order.

    Raises:
        TypeError: If `flux_scale`, `flux_residue`, or `trace_target` is a
            `bool` or non-integer.
        ValueError: If `flux_scale < 1` or `flux_residue` lies outside
            `[0, flux_scale)`.
    """
    if isinstance(flux_residue, bool) or not isinstance(
        flux_residue, (int, np.integer)
    ):
        raise TypeError(
            "flux_residue must be an integer, "
            f"got {type(flux_residue).__name__}."
        )
    if isinstance(trace_target, bool) or not isinstance(
        trace_target, (int, np.integer)
    ):
        raise TypeError(
            "trace_target must be an integer, "
            f"got {type(trace_target).__name__}."
        )
    t_target = int(trace_target)

    if flux_scale is not None:
        if isinstance(flux_scale, bool) or not isinstance(
            flux_scale, (int, np.integer)
        ):
            raise TypeError(
                "flux_scale must be an integer >= 1, "
                f"got {type(flux_scale).__name__}."
            )
        k_sc = int(flux_scale)
        if k_sc < 1:
            raise ValueError(f"flux_scale must be >= 1, got {k_sc}.")
        r_u = int(flux_residue)
        if r_u < 0 or r_u >= k_sc:
            raise ValueError(
                f"flux_residue must satisfy 0 <= flux_residue < {k_sc}, "
                f"got {r_u}."
            )
    elif int(flux_residue) != 0 or t_target != 0:
        k_sc = 2 if half_integer else 1
        r_u = (
            int(flux_residue)
            if int(flux_residue) != 0
            else (1 if (half_integer and not doubled_even) else 0)
        )
        if r_u < 0 or r_u >= k_sc:
            raise ValueError(
                f"flux_residue must satisfy 0 <= flux_residue < {k_sc}, "
                f"got {r_u}."
            )
    else:
        k_sc = 0
        r_u = 0

    if k_sc >= 1:
        if flux_len <= 0:
            if r_u != 0 or (algebra == "SU" and t_target != 0):
                return []
            return [()]
        if mf_u < 0:
            return []
        if fix_any_zero and r_u != 0:
            return []

        def _filter_any_z_scaled(
            tuples: list[tuple[int, ...]],
        ) -> list[tuple[int, ...]]:
            """Filter scaled flux tuples to those containing `0` if requested.

            Args:
                tuples (list[tuple[int, ...]]): Candidate scaled flux tuples.

            Returns:
                list[tuple[int, ...]]: Filtered scaled flux tuples.
            """
            if not fix_any_zero:
                return tuples
            return [m for m in tuples if 0 in m]

        if algebra in _EXCEPTIONAL_ALGEBRAS:
            if r_u != 0:
                return []
            base_ex = _generate_weyl_chamber_fluxes(
                algebra=algebra,
                flux_len=flux_len,
                mf_u=mf_u,
                half_integer=False,
                n_val=n_val,
                fix_last_zero=fix_last_zero,
                doubled_even=False,
                global_form=global_form,
                fix_any_zero=fix_any_zero,
            )
            if k_sc == 1:
                return base_ex
            return [tuple(k_sc * x for x in tup) for tup in base_ex]

        sc_bound = (
            int(round(mf_u * k_sc))
            if isinstance(mf_u, float)
            else int(mf_u) * k_sc
        )
        hi_top = sc_bound - ((sc_bound - r_u) % k_sc)
        lo_bot = -sc_bound + ((r_u - (-sc_bound)) % k_sc)
        if hi_top < lo_bot:
            return []

        if algebra == "U":
            if fix_last_zero:
                if not (lo_bot <= r_u <= hi_top):
                    return []
                if flux_len == 1:
                    return _filter_any_z_scaled([(r_u,)])
                return _filter_any_z_scaled(
                    [
                        (*p, r_u)
                        for p in itertools.combinations_with_replacement(
                            range(hi_top, r_u - 1, -k_sc), flux_len - 1
                        )
                    ]
                )
            return _filter_any_z_scaled(
                list(
                    itertools.combinations_with_replacement(
                        range(hi_top, lo_bot - 1, -k_sc), flux_len
                    )
                )
            )

        if algebra == "SU":
            if (t_target - flux_len * r_u) % k_sc != 0:
                return []
            pin_su = r_u
            if flux_len == 1:
                if lo_bot <= t_target <= hi_top and (
                    not fix_last_zero or t_target == pin_su
                ):
                    return _filter_any_z_scaled([(t_target,)])
                return []
            if fix_last_zero and not (lo_bot <= pin_su <= hi_top):
                return []
            res_su_sc: list[tuple[int, ...]] = []
            buf_sc = [0] * flux_len
            eff_lo_su = pin_su if fix_last_zero else lo_bot

            def _rec_su_scaled(
                idx: int, prev_m: int, curr_sum: int
            ) -> None:
                """Recursively enumerate scaled `SU(N)` dominant flux tuples.

                Args:
                    idx (int): Current coordinate index in `buf_sc`.
                    prev_m (int): Preceding entry upper bound `M_{idx-1}`.
                    curr_sum (int): Partial sum of `buf_sc[:idx]`.
                """
                rem = flux_len - idx
                rem_sum = t_target - curr_sum
                if rem == 1:
                    m_last = rem_sum
                    if (
                        eff_lo_su <= m_last <= prev_m
                        and (m_last - r_u) % k_sc == 0
                        and (not fix_last_zero or m_last == pin_su)
                    ):
                        buf_sc[idx] = m_last
                        res_su_sc.append(tuple(buf_sc))
                    return
                hi_raw = min(prev_m, rem_sum - (rem - 1) * eff_lo_su)
                if fix_last_zero:
                    rem_free = rem - 1
                    ceil_lb = -((-(rem_sum - pin_su)) // rem_free)
                else:
                    ceil_lb = -((-rem_sum) // rem)
                lo_raw = max(eff_lo_su, ceil_lb)
                hi_s = hi_raw - ((hi_raw - r_u) % k_sc)
                lo_s = lo_raw + ((r_u - lo_raw) % k_sc)
                if hi_s < lo_s:
                    return
                for m_val in range(hi_s, lo_s - 1, -k_sc):
                    buf_sc[idx] = m_val
                    _rec_su_scaled(idx + 1, m_val, curr_sum + m_val)

            _rec_su_scaled(0, hi_top, 0)
            return _filter_any_z_scaled(res_su_sc)

        is_disc_sc = algebra in _DISCONNECTED_ORTHO_FORMS or (
            algebra == "SO" and global_form in _DISCONNECTED_ORTHO_FORMS
        )
        eff_alg_sc = "SO" if algebra in _DISCONNECTED_ORTHO_FORMS else algebra

        def _filter_spin_scaled(
            tuples: list[tuple[int, ...]],
        ) -> list[tuple[int, ...]]:
            """Filter scaled orthogonal fluxes to `Spin(N)` / `Pin(N)` lattice.

            Args:
                tuples (list[tuple[int, ...]]): Unfiltered scaled dominant
                    flux tuples.

            Returns:
                list[tuple[int, ...]]: Spin/Pin-filtered scaled flux tuples.
            """
            if eff_alg_sc != "SO" or global_form not in (
                "Spin",
                "Pin+",
                "Pin-",
            ):
                return _filter_any_z_scaled(tuples)
            if r_u != 0 and global_form in ("Pin+", "Pin-"):
                return _filter_any_z_scaled(tuples)
            return _filter_any_z_scaled(
                [
                    m
                    for m in tuples
                    if ((sum(m) - flux_len * r_u) // k_sc) % 2 == 0
                ]
            )

        if eff_alg_sc == "USp":
            if (2 * r_u) % k_sc != 0:
                return []
            if fix_last_zero:
                if r_u != 0 or hi_top < 0:
                    return []
                if flux_len == 1:
                    return _filter_any_z_scaled([(0,)])
                return _filter_any_z_scaled(
                    [
                        (*p, 0)
                        for p in itertools.combinations_with_replacement(
                            range(hi_top, -1, -k_sc), flux_len - 1
                        )
                    ]
                )
            if hi_top < r_u:
                return []
            return _filter_any_z_scaled(
                list(
                    itertools.combinations_with_replacement(
                        range(hi_top, r_u - 1, -k_sc), flux_len
                    )
                )
            )

        if eff_alg_sc == "SO":
            n_eff_so = n_val if n_val is not None else 2 * flux_len
            if n_eff_so % 2 == 1:
                if r_u != 0:
                    return []
                if fix_last_zero:
                    if hi_top < 0:
                        return []
                    if flux_len == 1:
                        return _filter_spin_scaled([(0,)])
                    return _filter_spin_scaled(
                        [
                            (*p, 0)
                            for p in itertools.combinations_with_replacement(
                                range(hi_top, -1, -k_sc), flux_len - 1
                            )
                        ]
                    )
                if hi_top < 0:
                    return []
                return _filter_spin_scaled(
                    list(
                        itertools.combinations_with_replacement(
                            range(hi_top, -1, -k_sc), flux_len
                        )
                    )
                )
            if is_disc_sc:
                if (2 * r_u) % k_sc != 0:
                    return []
                if (
                    global_form in ("O", "O+", "O-")
                    or algebra in ("O", "O+", "O-")
                ) and r_u != 0:
                    return []
                if fix_last_zero:
                    if r_u != 0 or hi_top < 0:
                        return []
                    if flux_len == 1:
                        return _filter_spin_scaled([(0,)])
                    return _filter_spin_scaled(
                        [
                            (*p, 0)
                            for p in itertools.combinations_with_replacement(
                                range(hi_top, -1, -k_sc), flux_len - 1
                            )
                        ]
                    )
                if hi_top < r_u:
                    return []
                return _filter_spin_scaled(
                    list(
                        itertools.combinations_with_replacement(
                            range(hi_top, r_u - 1, -k_sc), flux_len
                        )
                    )
                )
            if flux_len == 1:
                if (
                    global_form in ("Spin", "Pin+", "Pin-")
                    and (2 * r_u) % k_sc != 0
                ):
                    return []
                if fix_last_zero:
                    if not (lo_bot <= 0 <= hi_top) or r_u != 0:
                        return []
                    return _filter_spin_scaled([(0,)])
                return _filter_spin_scaled(
                    [(m,) for m in range(hi_top, lo_bot - 1, -k_sc)]
                )
            if (2 * r_u) % k_sc != 0:
                return []
            if fix_last_zero:
                if r_u != 0 or hi_top < 0:
                    return []
                return _filter_spin_scaled(
                    [
                        (*p, 0)
                        for p in itertools.combinations_with_replacement(
                            range(hi_top, -1, -k_sc), flux_len - 1
                        )
                    ]
                )
            if hi_top < r_u:
                return []
            return _filter_spin_scaled(
                [
                    (*p, m_last)
                    for p in itertools.combinations_with_replacement(
                        range(hi_top, r_u - 1, -k_sc), flux_len - 1
                    )
                    for m_last in range(p[-1], -p[-1] - 1, -k_sc)
                ]
            )

        f_raw_sc = list(
            itertools.combinations_with_replacement(
                range(hi_top, lo_bot - 1, -k_sc), flux_len
            )
        )
        if fix_last_zero:
            return [m for m in f_raw_sc if not m or m[-1] == 0]
        return _filter_any_z_scaled(f_raw_sc)

    if flux_len <= 0:
        if half_integer and not doubled_even:
            return []
        return [()]

    def _filter_any_z(
        tuples: list[tuple[int, ...]],
    ) -> list[tuple[int, ...]]:
        """Filter dominant flux tuples to those containing `0` if requested.

        Args:
            tuples (list[tuple[int, ...]]): Candidate dominant flux tuples.

        Returns:
            list[tuple[int, ...]]: Filtered flux tuples.
        """
        if not fix_any_zero:
            return tuples
        return [m for m in tuples if 0 in m]

    if algebra in _EXCEPTIONAL_ALGEBRAS:
        if half_integer and not doubled_even:
            return []
        if mf_u < 0:
            return []
        scale = 2 if (half_integer and doubled_even) else 1
        b_eff = mf_u
        if algebra == "G2":
            res_ex = [
                (scale * m1, scale * m2)
                for m1 in range(b_eff, -1, -1)
                for m2 in range(0 if fix_last_zero else m1, -1, -1)
            ]
            return _filter_any_z(res_ex)
        if algebra == "F4":
            res_ex = [
                (scale * m1, scale * m2, scale * m3, scale * m4)
                for m1 in range(b_eff, -1, -1)
                for m2 in range(m1, -1, -1)
                for m3 in range(min(m2, m1 - m2), -1, -1)
                for m4 in range(
                    0 if fix_last_zero else min(m3, m1 - m2 - m3), -1, -1
                )
                if (m1 + m2 + m3 + m4) % 2 == 0
            ]
            return _filter_any_z(res_ex)
        if algebra == "E6":
            lim = 4 * b_eff if global_form == "Ad" else 3 * b_eff
            res_e6: list[tuple[int, ...]] = []
            for a3 in range(lim // 6, -1, -1):
                r3_1 = lim - 6 * a3
                for a2 in range(r3_1 // 5, -1, -1):
                    r2_1 = r3_1 - 5 * a2
                    r2_2 = lim - 6 * a3 - 4 * a2
                    for a4 in range(min(r2_1 // 4, r2_2 // 5), -1, -1):
                        r4_1 = r2_1 - 4 * a4
                        r4_2 = r2_2 - 5 * a4
                        for a0 in range(min(r4_1 // 4, r4_2 // 2), -1, -1):
                            r0_1 = r4_1 - 4 * a0
                            r0_2 = r4_2 - 2 * a0
                            for a5 in (
                                (0,)
                                if fix_last_zero
                                else range(min(r0_1 // 2, r0_2 // 4), -1, -1)
                            ):
                                if (
                                    global_form != "Ad"
                                    and (a0 - a2 + a4 - a5) % 3 != 0
                                ):
                                    continue
                                r5 = min(r0_1 - 2 * a5, r0_2 - 4 * a5)
                                for a1 in range(r5 // 3, -1, -1):
                                    res_e6.append(
                                        (
                                            scale * a0,
                                            scale * a1,
                                            scale * a2,
                                            scale * a3,
                                            scale * a4,
                                            scale * a5,
                                        )
                                    )
            return _filter_any_z(res_e6)
        if algebra == "E7":
            lim = 3 * b_eff if global_form == "Ad" else 2 * b_eff
            res_e7: list[tuple[int, ...]] = []
            c_e7 = (2, 3, 4, 6, 5, 4, 3)
            buf7 = [0] * 7

            def _rec_e7(idx: int, rem_b: int) -> None:
                """Recursively enumerate dominant E7 root-pairing tuples.

                Args:
                    idx (int): Current simple-root coordinate index (0..7).
                    rem_b (int): Remaining fundamental height budget.
                """
                if idx == 7:
                    if (
                        global_form == "Ad"
                        or (buf7[1] + buf7[4] + buf7[6]) % 2 == 0
                    ):
                        res_e7.append(tuple(scale * x for x in buf7))
                    return
                hi_i = 0 if (fix_last_zero and idx == 6) else rem_b // c_e7[idx]
                for v in range(hi_i, -1, -1):
                    buf7[idx] = v
                    _rec_e7(idx + 1, rem_b - v * c_e7[idx])

            _rec_e7(0, lim)
            return _filter_any_z(res_e7)
        if algebra == "E8":
            lim = b_eff
            res_e8: list[tuple[int, ...]] = []
            c_e8 = (2, 3, 4, 6, 5, 4, 3, 2)
            buf8 = [0] * 8

            def _rec_e8(idx: int, rem_b: int) -> None:
                """Recursively enumerate dominant E8 root-pairing tuples.

                Args:
                    idx (int): Current simple-root coordinate index (0..8).
                    rem_b (int): Remaining fundamental height budget.
                """
                if idx == 8:
                    res_e8.append(tuple(scale * x for x in buf8))
                    return
                hi_i = 0 if (fix_last_zero and idx == 7) else rem_b // c_e8[idx]
                for v in range(hi_i, -1, -1):
                    buf8[idx] = v
                    _rec_e8(idx + 1, rem_b - v * c_e8[idx])

            _rec_e8(0, lim)
            return _filter_any_z(res_e8)

    if half_integer:
        if doubled_even:
            bound = 2 * mf_u
            step = 2
            if bound < 0:
                return []
        else:
            if fix_last_zero or fix_any_zero:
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
        return _filter_any_z(
            list(
                itertools.combinations_with_replacement(
                    range(bound, -bound - 1, -step), flux_len
                )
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
        return _filter_any_z(res_su)

    is_disc_ortho = algebra in _DISCONNECTED_ORTHO_FORMS or (
        algebra == "SO" and global_form in _DISCONNECTED_ORTHO_FORMS
    )
    eff_alg = "SO" if algebra in _DISCONNECTED_ORTHO_FORMS else algebra

    def _filter_spin(
        tuples: list[tuple[int, ...]],
    ) -> list[tuple[int, ...]]:
        """Filter orthogonal dominant fluxes to `Spin(N)` / `Pin(N)` lattice.

        Args:
            tuples (list[tuple[int, ...]]): Unfiltered `SO(N)` / `O(N)` dominant
                flux tuples.

        Returns:
            list[tuple[int, ...]]: Filtered flux tuples when `global_form` is
            `"Spin"`, `"Pin+"`, or `"Pin-"`.
        """
        if eff_alg != "SO" or global_form not in ("Spin", "Pin+", "Pin-"):
            return _filter_any_z(tuples)
        if not half_integer:
            return _filter_any_z([m for m in tuples if sum(m) % 2 == 0])
        if doubled_even:
            return _filter_any_z([m for m in tuples if (sum(m) // 2) % 2 == 0])
        if global_form in ("Pin+", "Pin-"):
            return _filter_any_z(tuples)
        return _filter_any_z(
            [m for m in tuples if ((sum(m) - flux_len) // 2) % 2 == 0]
        )

    if (
        eff_alg == "USp"
        or is_disc_ortho
        or (eff_alg == "SO" and n_val is not None and n_val % 2 == 1)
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

    if eff_alg == "SO":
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
    return _filter_any_z(f_raw)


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
            u for u in remaining if u != root and len(adj[u] & remaining) <= 1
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
    """Compute the local monopole dimension at a gauge node, rescaled by 2.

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

    Raises:
        ValueError: If an `Ad(E6)` or `Ad(E7)` node carries matter violating
            Dirac quantization, or if a rank-2 tensor weight sum is odd.
    """
    from mqtools.physics import (
        _unpack_edge_channels,
        _unpack_self_loop_channels,
    )

    if isinstance(node_idx, bool) or not isinstance(
        node_idx, (int, np.integer)
    ):
        raise ValueError(f"Node {node_idx!r} is not a valid node index.")
    node_idx = int(node_idx)
    if node_idx not in quiver.graph:
        raise ValueError(f"Node {node_idx} is not in the quiver.")
    node_data = quiver.graph.nodes[node_idx]["data"]
    if getattr(node_data, "is_flavor", False):
        raise ValueError(
            f"Node {node_idx} is a flavor node; local_monopole_dim_2x "
            "requires a gauge node."
        )
    alg = getattr(node_data, "algebra", "U")
    rank = node_data.rank
    N = getattr(node_data, "N", 2 * rank)
    flux_len = N if alg == "SU" else rank
    if isinstance(m_vec, bool):
        raise TypeError("m_vec must be an integer or sequence, got bool.")
    if isinstance(m_vec, (int, np.integer)):
        s_val = int(m_vec)
        if s_val == 0:
            m_vec = (0,) * flux_len
        elif flux_len == 1:
            m_vec = (s_val,)
        else:
            raise ValueError(
                f"Gauge node {node_idx} ({node_data.label}) expects a flux "
                f"sequence of length {flux_len}, got non-zero scalar {m_vec!r}."
            )
    else:
        m_items = list(m_vec)
        if any(isinstance(x, bool) for x in m_items):
            raise TypeError("Flux sequence entries must not be bool.")
        if len(m_items) != flux_len:
            raise ValueError(
                f"Gauge node {node_idx} ({node_data.label}) expects a flux "
                f"sequence of length {flux_len}, got length {len(m_items)}."
            )
        m_vec = tuple(int(x) for x in m_items)
    if flavor_map is None:
        flavor_map = {
            n: True
            for n, d in quiver.graph.nodes(data=True)
            if getattr(d.get("data"), "is_flavor", False)
        }

    mixed_2x = 0
    if alg in _EXCEPTIONAL_ALGEBRAS:
        _validate_node_ad_dirac_quantization(quiver, node_idx)
        pos_roots = _exceptional_pos_roots(alg, m_vec)
        term2_2x = 2 * sum(abs(x) for x in pos_roots)
        mixed_2x = term2_2x
        w_sc, sc_den = _exceptional_full_fund_weights_scaled(alg, m_vec)
    else:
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
        w_sc = ()
        sc_den = 1

    self_dual_algs = ("SO", "USp", "G2", "F4", "E7", "E8")
    term1_l_2x = 0
    for n1, n2, data in quiver.graph.edges(node_idx, data=True):
        w = data.get("weight", 1)
        if n1 == node_idx and n2 == node_idx:
            for mult, q_self, rep, _ in _unpack_self_loop_channels(w, alg):
                if mult <= 0:
                    continue
                if alg in _EXCEPTIONAL_ALGEBRAS:
                    q_abs = max(1, abs(q_self))
                    if rep in ("fundamental", "antifundamental"):
                        if any((q_abs * int(x)) % sc_den != 0 for x in w_sc):
                            raise ValueError(
                                f"Dirac quantization violated on node "
                                f"{node_idx} ({node_data.label}): flux "
                                f"{m_vec} has fractional fundamental pairing "
                                "<mu, m>."
                            )
                        fund_sum = sum(
                            abs(q_abs * int(x)) // sc_den for x in w_sc
                        )
                        term1_l_2x += 2 * mult * fund_sum
                    elif rep == "symmetric":
                        sym_sum = 0
                        for a in range(len(w_sc)):
                            for b in range(a, len(w_sc)):
                                s_ab = q_abs * (int(w_sc[a]) + int(w_sc[b]))
                                if s_ab % sc_den != 0:
                                    raise ValueError(
                                        f"Dirac quantization violated on node "
                                        f"{node_idx} ({node_data.label}): "
                                        f"flux {m_vec} has fractional Sym^2 "
                                        "pairing <mu, m>."
                                    )
                                sym_sum += abs(s_ab) // sc_den
                        term1_l_2x += 2 * mult * sym_sum
                    elif rep == "antisymmetric":
                        asym_sum = 0
                        for a in range(len(w_sc)):
                            for b in range(a + 1, len(w_sc)):
                                s_ab = q_abs * (int(w_sc[a]) + int(w_sc[b]))
                                if s_ab % sc_den != 0:
                                    raise ValueError(
                                        f"Dirac quantization violated on node "
                                        f"{node_idx} ({node_data.label}): "
                                        f"flux {m_vec} has fractional "
                                        "Lambda^2 pairing <mu, m>."
                                    )
                                asym_sum += abs(s_ab) // sc_den
                        term1_l_2x += 2 * mult * asym_sum
                    else:
                        term1_l_2x += mult * 2 * q_abs * term2_2x
                elif rep == "determinant":
                    if alg in ("U", "SU"):
                        term1_l_2x += 2 * mult * abs(q_self * sum(m_vec))
                elif (rep is None and abs(q_self) > 1) or rep in (
                    "fundamental",
                    "antifundamental",
                ):
                    q_abs = max(1, abs(q_self))
                    factor_f = 2 if alg in ("SO", "USp") else 1
                    term1_l_2x += (
                        2 * mult * q_abs * factor_f * sum(abs(x) for x in m_vec)
                    )
                elif alg in ("U", "SU") and rep == "antisymmetric":
                    q_abs = max(1, abs(q_self))
                    asym_sum = sum(
                        abs(m_vec[a] + m_vec[b])
                        for a in range(len(m_vec))
                        for b in range(a + 1, len(m_vec))
                    )
                    term1_l_2x += 2 * mult * q_abs * asym_sum
                elif alg in ("U", "SU") and rep == "symmetric":
                    q_abs = max(1, abs(q_self))
                    sym_sum = sum(
                        abs(m_vec[a] + m_vec[b])
                        for a in range(len(m_vec))
                        for b in range(a + 1, len(m_vec))
                    ) + sum(abs(2 * x) for x in m_vec)
                    term1_l_2x += 2 * mult * q_abs * sym_sum
                elif alg == "SO" and rep == "symmetric":
                    q_abs = max(1, abs(q_self))
                    term1_l_2x += (
                        mult
                        * 2
                        * q_abs
                        * (mixed_2x + 2 * sum(abs(2 * x) for x in m_vec))
                    )
                elif alg == "USp" and rep in ("adjoint", "symmetric"):
                    q_abs = max(1, abs(q_self))
                    term1_l_2x += mult * 2 * q_abs * term2_2x
                else:
                    q_abs = max(1, abs(q_self))
                    term1_l_2x += mult * 2 * q_abs * mixed_2x
        else:
            other_n = n2 if n1 == node_idx else n1
            flavor_n = (
                n2 if n2 in flavor_map else (n1 if n1 in flavor_map else None)
            )
            if flavor_n is not None:
                f_node = quiver.graph.nodes[flavor_n]["data"]
                f_alg = getattr(f_node, "algebra", "U")
                f_rank = f_node.rank
                f_n = getattr(f_node, "N", 2 * f_rank)
                both_sd = alg in self_dual_algs and f_alg in self_dual_algs
                if alg in _EXCEPTIONAL_ALGEBRAS:
                    sd_scale = 1 if both_sd else 2
                    for mult, q_node, _ in _unpack_edge_channels(
                        w, node_idx, flavor_n, node_data.is_flavor, True
                    ):
                        if mult <= 0 or f_n <= 0:
                            continue
                        q_abs = abs(q_node)
                        if any((q_abs * int(x)) % sc_den != 0 for x in w_sc):
                            raise ValueError(
                                f"Dirac quantization violated on node "
                                f"{node_idx} ({node_data.label}): flux "
                                f"{m_vec} has fractional fundamental pairing "
                                "<mu, m>."
                            )
                        fund_sum = sum(
                            abs(q_abs * int(x)) // sc_den for x in w_sc
                        )
                        term1_l_2x += sd_scale * mult * f_n * fund_sum
                else:
                    eff_f_n = (
                        2 * f_n
                        if (alg in ("SO", "USp") and not both_sd)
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
            elif alg in _EXCEPTIONAL_ALGEBRAS and sc_den > 1:
                nb_node = quiver.graph.nodes[other_n]["data"]
                if getattr(nb_node, "N", 0) > 0:
                    for mult, q_node, _ in _unpack_edge_channels(
                        w,
                        node_idx,
                        other_n,
                        node_data.is_flavor,
                        getattr(nb_node, "is_flavor", False),
                    ):
                        if mult > 0 and any(
                            (abs(q_node) * int(x)) % sc_den != 0 for x in w_sc
                        ):
                            raise ValueError(
                                f"Dirac quantization violated on node "
                                f"{node_idx} ({node_data.label}): flux "
                                f"{m_vec} has fractional fundamental pairing "
                                f"<mu, m> on edge ({node_idx}, {other_n})."
                            )

    from mqtools.physics import _get_quiver_hyperedges

    hyperedges = _get_quiver_hyperedges(quiver)
    if hyperedges:
        m_2x_local = {node_idx: tuple(2 * int(x) for x in m_vec)}
        for he in hyperedges:
            active_g = {
                u_a
                for u_a in he.get("nodes", ())
                if u_a in quiver.graph and u_a not in flavor_map
            }
            if active_g == {node_idx}:
                term1_l_2x += 2 * _hyperedge_d2_contribution_2x(
                    he, m_2x_local, quiver, flavor_map
                )

    return term1_l_2x // 2 - term2_2x


def _resolve_per_node_max_flux(
    quiver,
    order: int | float,
    max_flux: int | dict[int, int] | None,
    quality: str = "Good",
    ungauge_mode: str = "standard",
) -> dict[int, int]:
    """Resolve per-node magnetic flux cutoffs across all gauge nodes.

    An integer `max_flux` sets a uniform cutoff on every gauge node. When
    `max_flux` is `None` or a partial `dict[int, int]`, unmapped nodes
    receive `ceil(r_u * B_u)`, where `r_u >= 1` denotes the component lacing
    multiplier from `r_v / r_u = q_u / q_v` and `B_u` includes both the
    `"Ugly"` factor of 2 and the `SU(N)` (`N >= 3`) Weyl cancellation bound
    `ceil(2 * B * (N - 1) / N)`.

    Args:
        quiver (Quiver): The quiver graph representation.
        order (int | float): Truncation order of the `t` expansion.
        max_flux (int | dict[int, int] | None): Uniform integer flux bound,
            per-node `{node_idx: bound}` mapping, or `None` for automatic
            per-node lacing bounds.
        quality (str, optional): Quiver classification (`"Good"`, `"Ugly"`,
            or `"Bad"`). Defaults to `"Good"`.
        ungauge_mode (str, optional): Overall `U(1)` ungauging mode
            (`"standard"` or `"fixed-charge"`). Defaults to `"standard"`.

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

    from mqtools.physics import (
        _compute_gauge_lacing_ratios,
        _get_quiver_hyperedges,
    )

    base_order = (
        order if isinstance(order, int) else int(math.ceil(float(order)))
    )
    um_norm = str(ungauge_mode or "standard").strip().lower().replace("_", "-")
    is_fixed_charge = um_norm == "fixed-charge"
    base_flux = (
        2 * base_order if (quality == "Ugly" or is_fixed_charge) else base_order
    )
    abs_ratios, _, components = _compute_gauge_lacing_ratios(quiver)
    hyperedges = _get_quiver_hyperedges(quiver)
    abs_ratios_2e: dict[int, Fraction] | None = None
    if hyperedges:
        abs_ratios_2e, _, _ = _compute_gauge_lacing_ratios(
            quiver, include_hyperedges=False
        )

    default_map: dict[int, int] = {}
    for comp, _ in components:
        comp_set = set(comp)
        comp_has_flavor = any(
            quiver.graph.nodes[nb]["data"].is_flavor
            for u in comp
            for nb in quiver.graph.neighbors(u)
        ) or any(
            any(
                u_a in quiver.graph
                and quiver.graph.nodes[u_a]["data"].is_flavor
                for u_a in he.get("nodes", ())
            )
            for he in hyperedges
            if any(u_a in comp_set for u_a in he.get("nodes", ()))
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
        comp_active_hes = [
            he
            for he in hyperedges
            if int(he.get("multiplicity", 1)) > 0
            and any(u_a in comp_set for u_a in he.get("nodes", ()))
        ]
        max_he_gauge_legs = max(
            (
                sum(1 for u_a in he.get("nodes", ()) if u_a in comp_set)
                for he in comp_active_hes
            ),
            default=0,
        )
        unit_charge_hes = all(
            all(
                abs(int(q_a)) <= 1
                and (
                    rep_a is None
                    or str(rep_a).strip().lower()
                    in (
                        "fundamental",
                        "fund",
                        "f",
                        "vector",
                        "antifundamental",
                        "antifund",
                        "af",
                        "adjoint",
                        "adj",
                    )
                )
                for q_a, rep_a in zip(
                    he.get("charges", (1,) * len(he.get("nodes", ()))),
                    he.get(
                        "reps", ("fundamental",) * len(he.get("nodes", ()))
                    ),
                    strict=False,
                )
            )
            for he in comp_active_hes
        )
        comp_ratios = (
            abs_ratios_2e
            if (abs_ratios_2e is not None and unit_charge_hes)
            else abs_ratios
        )
        comp_base = base_flux
        if not comp_has_flavor and max_su_n >= 3:
            comp_base = max(
                comp_base,
                (2 * base_flux * (max_su_n - 1) + max_su_n - 1) // max_su_n,
            )
        if max_he_gauge_legs >= 2:
            comp_base = max(
                comp_base,
                4 * base_order if is_fixed_charge else 2 * base_order,
            )

        has_spin_doubled = any(
            getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "SO"
            and getattr(quiver.graph.nodes[u]["data"], "global_form", None)
            in ("Spin", "Pin+", "Pin-")
            and (
                quiver.graph.nodes[u]["data"].rank == 1
                or (
                    quiver.graph.nodes[u]["data"].excess_number is not None
                    and quiver.graph.nodes[u]["data"].excess_number < 0
                )
            )
            for u in comp
        )
        if has_spin_doubled:
            comp_base = max(comp_base, 2 * base_order)

        for u in comp:
            node_d = quiver.graph.nodes[u]["data"]
            node_base = comp_base
            if getattr(node_d, "algebra", "U") == "SU":
                n_u = getattr(node_d, "N", node_d.rank + 1)
                if n_u >= 3:
                    node_base = max(
                        node_base,
                        (2 * base_flux * (n_u - 1) + n_u - 1) // n_u,
                    )
            ratio_u = comp_ratios.get(u, Fraction(1, 1))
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


def _select_auto_decoupling_node_for_component(
    quiver,
    comp: Sequence[int],
    *,
    abs_ratios: dict[int, Fraction] | None = None,
    signed_int_lacing: dict[int, int] | None = None,
    cv_best: int | None = None,
) -> int | bool:
    """Select an eligible long `U(N)` node inside a single gauge component.

    Args:
        quiver (Quiver): The quiver graph representation.
        comp (Sequence[int]): Gauge node indices in the target component.
        abs_ratios (dict[int, Fraction] | None, optional): Precomputed
            positive lacing ratios. Defaults to `None`.
        signed_int_lacing (dict[int, int] | None, optional): Precomputed
            cleared-denominator integer lacing weights. Defaults to `None`.
        cv_best (int | None, optional): Precomputed optimal cut-vertex.
            Defaults to `None`.

    Returns:
        int | bool: Selected gauge node index in `comp`, or `False` if `comp`
        contains no `U(N)` gauge nodes.
    """
    from mqtools.physics import _compute_gauge_lacing_ratios

    u_pool = [
        int(u)
        for u in sorted(comp)
        if not quiver.graph.nodes[u]["data"].is_flavor
        and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
    ]
    if not u_pool:
        return False
    if abs_ratios is None or signed_int_lacing is None:
        abs_ratios, signed_int_lacing, _ = _compute_gauge_lacing_ratios(quiver)
    prim_long = [u for u in u_pool if abs(signed_int_lacing.get(u, 1)) == 1]
    if prim_long:
        candidates = prim_long
    else:
        ratio_one = [
            u for u in u_pool if abs_ratios.get(u, Fraction(1, 1)) == 1
        ]
        candidates = ratio_one if ratio_one else u_pool

    if cv_best is None:
        from ...utils.factorization import _get_best_cut_vertex_graph

        cv_best = _get_best_cut_vertex_graph(quiver)
    if cv_best is not None and cv_best in candidates:
        return int(cv_best)
    return int(
        max(candidates, key=lambda u: quiver.graph.nodes[u]["data"].rank)
    )


def _compute_abelian_matter_kernel_fallback(
    quiver,
) -> tuple[list[dict[int, int]], list[int]]:
    """Compute the rational abelian matter kernel and unimodular pivot nodes.

    Solves the linear neutrality system across all `U(N)` (`N > 0`) gauge nodes
    subject to 2-node gauge-gauge edges (`q_u L_u - q_v L_v = 0`), gauge-flavor
    and `U`-non-`U` edges (`q_u L_u = 0`), charged self-loops, and active
    multi-leg hyperedges (`sum_{a in U_gauge} ab_s_a L_{u_a} = 0`).

    Args:
        quiver (Quiver): The quiver graph representation.

    Returns:
        tuple[list[dict[int, int]], list[int]]: Pair
        `(basis_vectors, pivot_nodes)` of `k = dim ker_Q(M)` primitive integer
        shift maps `{u: shift_u}` and `k` distinct `U(N)` pivot node IDs
        `[p_0, ..., p_{k-1}]` with `L_j[p_i] == 0` for `i != j` and
        `L_j[p_j] > 0`.
    """
    import mqtools.physics as _phys

    fn = getattr(_phys, "_compute_abelian_matter_kernel", None)
    if fn is not None:
        return fn(quiver)

    from mqtools.physics import (
        _compute_gauge_lacing_ratios,
        _get_quiver_hyperedges,
        _node_rep_dim_and_index,
        _unpack_edge_channels,
        _unpack_self_loop_channels,
    )

    _, _, components = _compute_gauge_lacing_ratios(quiver)
    if not components:
        return [], []

    active_hyperedges = [
        he
        for he in _get_quiver_hyperedges(quiver)
        if int(he.get("multiplicity", 1)) > 0
        and all(
            getattr(quiver.graph.nodes[u_a]["data"], "N", 0) > 0
            for u_a in he.get("nodes", ())
        )
    ]

    u_nodes = [
        int(u)
        for u in sorted(quiver.graph.nodes())
        if not quiver.graph.nodes[u]["data"].is_flavor
        and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
        and getattr(
            quiver.graph.nodes[u]["data"],
            "N",
            quiver.graph.nodes[u]["data"].rank,
        )
        > 0
    ]
    if not u_nodes:
        return [], []

    # Order columns with higher-rank nodes first so RREF leaves lower-rank
    # independent nodes as the free variables (pivot_nodes).
    ordered_u = sorted(
        u_nodes,
        key=lambda u: (
            -int(
                getattr(
                    quiver.graph.nodes[u]["data"],
                    "N",
                    quiver.graph.nodes[u]["data"].rank,
                )
            ),
            -u,
        ),
    )
    col_of = {u: idx for idx, u in enumerate(ordered_u)}
    n_cols = len(ordered_u)
    rows: list[list[Fraction]] = []

    for u, v, edata in quiver.graph.edges(data=True):
        nd_u = quiver.graph.nodes[u]["data"]
        nd_v = quiver.graph.nodes[v]["data"]
        if getattr(nd_u, "N", 0) <= 0 or getattr(nd_v, "N", 0) <= 0:
            continue
        w = edata.get("weight", 1)
        if u == v:
            if u in col_of:
                for mult, q_self, rep, _ in _unpack_self_loop_channels(w, "U"):
                    if mult <= 0 or q_self == 0:
                        continue
                    if rep in (None, "adjoint"):
                        continue
                    row = [Fraction(0, 1)] * n_cols
                    row[col_of[u]] = Fraction(1, 1)
                    rows.append(row)
        else:
            for mult, q_u, q_v in _unpack_edge_channels(
                w, u, v, nd_u.is_flavor, nd_v.is_flavor
            ):
                if mult <= 0:
                    continue
                row = [Fraction(0, 1)] * n_cols
                if u in col_of:
                    row[col_of[u]] += Fraction(int(q_u), 1)
                if v in col_of:
                    row[col_of[v]] -= Fraction(int(q_v), 1)
                if any(x != 0 for x in row):
                    rows.append(row)

    for he in active_hyperedges:
        he_nodes = he["nodes"]
        he_charges = he.get("charges", (1,) * len(he_nodes))
        he_reps = he.get("reps", ("fundamental",) * len(he_nodes))
        row = [Fraction(0, 1)] * n_cols
        for u_a, q_a, rep_a in zip(he_nodes, he_charges, he_reps, strict=False):
            if u_a not in col_of:
                continue
            nd_a = quiver.graph.nodes[u_a]["data"]
            _, _, ab_s = _node_rep_dim_and_index(nd_a, rep_a, int(q_a))
            row[col_of[u_a]] += Fraction(int(ab_s), 1)
        if any(x != 0 for x in row):
            rows.append(row)

    piv_cols: list[int] = []
    r_idx = 0
    for c_idx in range(n_cols):
        piv = next(
            (i for i in range(r_idx, len(rows)) if rows[i][c_idx] != 0),
            None,
        )
        if piv is None:
            continue
        rows[r_idx], rows[piv] = rows[piv], rows[r_idx]
        pv = rows[r_idx][c_idx]
        rows[r_idx] = [val / pv for val in rows[r_idx]]
        for i in range(len(rows)):
            if i != r_idx and rows[i][c_idx] != 0:
                fac = rows[i][c_idx]
                rows[i] = [
                    rows[i][j] - fac * rows[r_idx][j] for j in range(n_cols)
                ]
        piv_cols.append(c_idx)
        r_idx += 1

    free_cols = [c for c in range(n_cols) if c not in piv_cols]
    if not free_cols:
        return [], []

    # Order free columns in ascending node order for deterministic pivots
    free_cols.sort(
        key=lambda c: (
            quiver.graph.nodes[ordered_u[c]]["data"].rank,
            ordered_u[c],
        )
    )

    raw_basis: list[dict[int, Fraction]] = []
    pivots: list[int] = []
    for fc in free_cols:
        vec_f: dict[int, Fraction] = {ordered_u[fc]: Fraction(1, 1)}
        for p_row, p_col in enumerate(piv_cols):
            val = -rows[p_row][fc]
            if val != 0:
                vec_f[ordered_u[p_col]] = val
        raw_basis.append(vec_f)
        pivots.append(ordered_u[fc])

    # If any free pivot ended up on a short node (non-unit integer entry after
    # clearing denominators), swap to an isolated long node in that vector
    # (`L_i[v] == 0` for `i != j`) with minimal `|L_j[v]|`.
    basis_vectors: list[dict[int, int]] = []
    for j, vec_f in enumerate(raw_basis):
        denom_lcm = 1
        for val in vec_f.values():
            denom_lcm = math.lcm(denom_lcm, val.denominator)
        int_vec = {
            u: int(val * denom_lcm) for u, val in vec_f.items() if val != 0
        }
        g_all = 0
        for v_int in int_vec.values():
            g_all = math.gcd(g_all, abs(v_int))
        if g_all > 1:
            int_vec = {u: v_int // g_all for u, v_int in int_vec.items()}
        p_j = pivots[j]
        if abs(int_vec.get(p_j, 0)) > 1:
            iso_cands = [
                u_cand
                for u_cand, v_cand in int_vec.items()
                if v_cand != 0
                and all(
                    raw_basis[i_other].get(u_cand, 0) == 0
                    for i_other in range(len(raw_basis))
                    if i_other != j
                )
            ]
            if iso_cands:
                best_u = min(
                    iso_cands,
                    key=lambda u_c: (
                        abs(int_vec[u_c]),
                        quiver.graph.nodes[u_c]["data"].rank,
                        u_c,
                    ),
                )
                if abs(int_vec[best_u]) < abs(int_vec[p_j]):
                    pivots[j] = best_u
                    p_j = best_u
        if int_vec.get(p_j, 0) < 0:
            int_vec = {u: -v_int for u, v_int in int_vec.items()}
        basis_vectors.append(dict(sorted(int_vec.items())))

    return basis_vectors, pivots


def _get_abelian_matter_kernel(
    quiver,
) -> tuple[list[dict[int, int]], list[int]]:
    """Return `(basis_vectors, pivot_nodes)` of the abelian matter kernel.

    Args:
        quiver (Quiver): The quiver graph representation.

    Returns:
        tuple[list[dict[int, int]], list[int]]: Primitive integer kernel basis
        maps and corresponding distinct unitary pivot node indices.
    """
    return _compute_abelian_matter_kernel_fallback(quiver)


def _select_decoupling_nodes_per_component(quiver) -> list[int]:
    """Select decoupling `U(N)` pivot nodes across the abelian matter kernel.

    Preserves cut-vertex and long-node preferences on standard 1D unframed
    unitary components while returning valid `k`-dimensional kernel pivots on
    framed residual-`U(1)` quivers (e.g. `Tri233`) and multi-`U(1)` hyperedge
    quivers (e.g. `Tri223-tail`).

    Args:
        quiver (Quiver): The quiver graph representation.

    Returns:
        list[int]: Selected unitary decoupling node indices, one per
        independent decoupled `U(1)` direction in the abelian matter kernel.
    """
    from mqtools.physics import _compute_gauge_lacing_ratios

    from ...utils.factorization import _get_best_cut_vertex_graph

    basis_vectors, pivot_nodes = _get_abelian_matter_kernel(quiver)
    if not basis_vectors:
        return []

    _, _, components = _compute_gauge_lacing_ratios(quiver)
    cv_best = _get_best_cut_vertex_graph(quiver)
    out: list[int] = []
    used_j: set[int] = set()

    for comp, _ in components:
        comp_set = set(comp)
        js = [
            j
            for j, b in enumerate(basis_vectors)
            if j not in used_j and any(u in comp_set for u in b)
        ]
        if not js:
            continue
        used_j.update(js)
        if len(js) == 1:
            j0 = js[0]
            vec = basis_vectors[j0]
            supp = [u for u in sorted(vec) if vec[u] != 0]
            if not supp:
                continue
            min_abs = min(abs(vec[u]) for u in supp)
            cands = [u for u in supp if abs(vec[u]) == min_abs]
            if len(supp) == len(comp) and all(
                getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
                for u in comp
            ):
                if cv_best is not None and cv_best in cands:
                    out.append(int(cv_best))
                else:
                    out.append(
                        int(
                            max(
                                cands,
                                key=lambda u: quiver.graph.nodes[u][
                                    "data"
                                ].rank,
                            )
                        )
                    )
            else:
                p0 = pivot_nodes[j0] if j0 < len(pivot_nodes) else -1
                if p0 in cands:
                    out.append(int(p0))
                elif cv_best is not None and cv_best in cands:
                    out.append(int(cv_best))
                else:
                    out.append(
                        int(
                            min(
                                cands,
                                key=lambda u: (
                                    quiver.graph.nodes[u]["data"].rank,
                                    u,
                                ),
                            )
                        )
                    )
        else:
            for j in js:
                vec = basis_vectors[j]
                p_j = pivot_nodes[j] if j < len(pivot_nodes) else -1
                if p_j in vec and vec[p_j] != 0:
                    iso_cands = [
                        u_c
                        for u_c, v_c in vec.items()
                        if v_c != 0
                        and all(
                            basis_vectors[i_o].get(u_c, 0) == 0
                            for i_o in js
                            if i_o != j
                        )
                    ]
                    if iso_cands and abs(vec[p_j]) > 1:
                        p_j = min(
                            iso_cands,
                            key=lambda u_c: (
                                abs(vec[u_c]),
                                quiver.graph.nodes[u_c]["data"].rank,
                                u_c,
                            ),
                        )
                    out.append(int(p_j))

    for j in range(len(basis_vectors)):
        if j not in used_j and j < len(pivot_nodes):
            out.append(int(pivot_nodes[j]))
    return out


def _select_auto_decoupling_node(quiver) -> int | bool:
    """Select an eligible `U(N)` gauge node to decouple an overall `U(1)`.

    Restricts candidates strictly to kernel-participating `U(N)` gauge pivots
    whenever the abelian matter kernel is non-trivial, so flavor-pinned or
    non-unitary nodes are never chosen. Falls back to general `U(N)` gauge
    nodes only when invoked explicitly on a quiver with zero decoupled `U(1)`
    directions.

    Args:
        quiver (Quiver): The quiver graph representation.

    Returns:
        int | bool: Selected gauge node index, or `False` when the quiver
        contains no gauge nodes.
    """
    from mqtools.physics import _compute_gauge_lacing_ratios

    from ...utils.factorization import _get_best_cut_vertex_graph

    gauge_nodes = [
        idx
        for idx in sorted(quiver.graph.nodes())
        if not quiver.graph.nodes[idx]["data"].is_flavor
    ]
    if not gauge_nodes:
        return False

    per_comp = _select_decoupling_nodes_per_component(quiver)
    if per_comp:
        cv_best = _get_best_cut_vertex_graph(quiver)
        if cv_best is not None and cv_best in per_comp:
            return int(cv_best)
        return int(
            max(per_comp, key=lambda u: quiver.graph.nodes[u]["data"].rank)
        )

    u_nodes = [
        u
        for u in gauge_nodes
        if getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
    ]
    if not u_nodes:
        return gauge_nodes[0]

    abs_ratios, signed_int_lacing, _ = _compute_gauge_lacing_ratios(quiver)
    prim_long = [u for u in u_nodes if abs(signed_int_lacing.get(u, 1)) == 1]
    if prim_long:
        candidates = prim_long
    else:
        ratio_one = [
            u for u in u_nodes if abs_ratios.get(u, Fraction(1, 1)) == 1
        ]
        candidates = ratio_one if ratio_one else u_nodes

    cv_best = _get_best_cut_vertex_graph(quiver)
    if cv_best is not None and cv_best in candidates:
        return int(cv_best)

    return int(
        max(candidates, key=lambda u: quiver.graph.nodes[u]["data"].rank)
    )


def _u1_decoupling_lacing_weights(quiver, target_node: int) -> dict[int, int]:
    """Compute effective `U(1)` topological fugacity weights for `target_node`.

    Under a decoupled kernel shift `m_{u,a} -> m_{u,a} + k * L_u`, topological
    fugacities obey `prod_u z_u^(N_u * L_u) = 1`. Uses the exact abelian matter
    kernel basis vector active at `target_node` when one exists, falling back
    to component lacing ratios only when forced on a node outside the kernel.

    Args:
        quiver (Quiver): The quiver graph representation.
        target_node (int): Gauge node index at which the `U(1)` factor is
            decoupled.

    Returns:
        dict[int, int]: Mapping `{u: N_u * L_u}` across participating `U(N)`
        gauge nodes.
    """
    if target_node not in quiver.graph:
        return {}

    basis_vectors, _ = _get_abelian_matter_kernel(quiver)
    matching = [
        vec for vec in basis_vectors if vec.get(int(target_node), 0) != 0
    ]
    if len(matching) == 1:
        vec = matching[0]
        sgn = -1 if all(v <= 0 for v in vec.values()) else 1
        return {
            u: int(quiver.graph.nodes[u]["data"].rank * sgn * val)
            for u, val in vec.items()
            if val != 0
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
        }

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


def _solve_u1_fugacity_elimination(
    quiver,
    fixed_groups: Sequence[Sequence[int]],
    all_groups: Sequence[Sequence[int]],
    refined_set: set[int] | None = None,
) -> dict[int, dict[int, Fraction]]:
    """Solve `k x k` rational topological fugacity elimination for fixed groups.

    Given `basis_vectors` `{L_j}` of the abelian matter kernel, each `L_j`
    imposes `prod_u z_{rep(u)}^(N_u * L_{j,u}) = 1`. Performs rational Gaussian
    elimination so every fixed group fugacity `z_{min(G_f)}` is expressed purely
    in terms of the remaining unfixed refined group fugacities `z_{min(G_r)}`.

    Args:
        quiver (Quiver): The quiver graph representation.
        fixed_groups (Sequence[Sequence[int]]): Disjoint decoupled node groups
            (singleton lists, twisted cycles, or wreathing orbits).
        all_groups (Sequence[Sequence[int]]): All disjoint node groups carrying
            candidate topological fugacities.
        refined_set (set[int] | None, optional): Active refined node set on
            unfixed groups (`None` treats all `U` nodes as refined). Defaults
            to `None`.

    Returns:
        dict[int, dict[int, Fraction]]: Mapping `{rep_fixed: {rep_unfixed:
        exponent}}` such that `z_{rep_fixed} = prod z_{rep_unfixed}^exponent`.
    """
    if not fixed_groups:
        return {}

    fixed_tuples = [
        tuple(int(u) for u in g if u in quiver.graph) for g in fixed_groups
    ]
    fixed_tuples = [g for g in fixed_tuples if g]
    if not fixed_tuples:
        return {}

    fixed_reps = [min(g) for g in fixed_tuples]
    fixed_rep_set = set(fixed_reps)

    unfixed_tuples: list[tuple[int, ...]] = []
    unfixed_reps: list[int] = []
    for g in all_groups:
        gt = tuple(int(u) for u in g if u in quiver.graph)
        if not gt:
            continue
        rep_g = min(gt)
        if rep_g in fixed_rep_set:
            continue
        if refined_set is not None and not any(u in refined_set for u in gt):
            continue
        if not any(
            not quiver.graph.nodes[u]["data"].is_flavor
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
            for u in gt
        ):
            continue
        unfixed_tuples.append(gt)
        unfixed_reps.append(rep_g)

    n_fix = len(fixed_tuples)
    n_unfix = len(unfixed_tuples)
    n_tot = n_fix + n_unfix

    basis_vectors, _ = _get_abelian_matter_kernel(quiver)
    out_map: dict[int, dict[int, Fraction]] = {}
    solved_fix_indices: set[int] = set()

    if basis_vectors:
        rows: list[list[Fraction]] = []
        for vec in basis_vectors:
            row = [Fraction(0, 1)] * n_tot
            for f_i, gt in enumerate(fixed_tuples):
                w_sum = sum(
                    quiver.graph.nodes[u]["data"].rank * vec.get(u, 0)
                    for u in gt
                    if not quiver.graph.nodes[u]["data"].is_flavor
                    and getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
                    == "U"
                )
                row[f_i] = Fraction(int(w_sum), 1)
            for u_i, gt in enumerate(unfixed_tuples):
                w_sum = sum(
                    quiver.graph.nodes[u]["data"].rank * vec.get(u, 0)
                    for u in gt
                    if not quiver.graph.nodes[u]["data"].is_flavor
                    and getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
                    == "U"
                    and (refined_set is None or u in refined_set)
                )
                row[n_fix + u_i] = Fraction(int(w_sum), 1)
            if any(row[f_i] != 0 for f_i in range(n_fix)):
                rows.append(row)

        piv_cols: list[int] = []
        r_idx = 0
        for c_idx in range(n_fix):
            piv = next(
                (i for i in range(r_idx, len(rows)) if rows[i][c_idx] != 0),
                None,
            )
            if piv is None:
                continue
            rows[r_idx], rows[piv] = rows[piv], rows[r_idx]
            pv = rows[r_idx][c_idx]
            rows[r_idx] = [val / pv for val in rows[r_idx]]
            for i in range(len(rows)):
                if i != r_idx and rows[i][c_idx] != 0:
                    fac = rows[i][c_idx]
                    rows[i] = [
                        rows[i][j] - fac * rows[r_idx][j] for j in range(n_tot)
                    ]
            piv_cols.append(c_idx)
            r_idx += 1

        for p_row, p_col in enumerate(piv_cols):
            if any(
                rows[p_row][other_f] != 0
                for other_f in range(n_fix)
                if other_f != p_col
            ):
                continue
            rhs_dict: dict[int, Fraction] = {}
            for u_i in range(n_unfix):
                coeff = -rows[p_row][n_fix + u_i]
                if coeff != 0:
                    rhs_dict[unfixed_reps[u_i]] = coeff
            out_map[fixed_reps[p_col]] = rhs_dict
            solved_fix_indices.add(p_col)

    # Fallback for any explicitly forced decoupling group outside the kernel
    for f_i, gt in enumerate(fixed_tuples):
        if f_i in solved_fix_indices:
            continue
        has_u = any(
            not quiver.graph.nodes[u]["data"].is_flavor
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
            for u in gt
        )
        if not has_u:
            continue
        u1_w: dict[int, int] = {}
        for u_cf in gt:
            u1_w.update(_u1_decoupling_lacing_weights(quiver, u_cf))
        r0_tot = sum(
            u1_w.get(u, quiver.graph.nodes[u]["data"].rank)
            for u in gt
            if not quiver.graph.nodes[u]["data"].is_flavor
            and getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
        )
        rhs_fb: dict[int, Fraction] = {}
        if r0_tot != 0:
            for u_i, ug_t in enumerate(unfixed_tuples):
                ri_tot = sum(
                    u1_w.get(u, quiver.graph.nodes[u]["data"].rank)
                    for u in ug_t
                    if not quiver.graph.nodes[u]["data"].is_flavor
                    and getattr(quiver.graph.nodes[u]["data"], "algebra", "U")
                    == "U"
                    and (refined_set is None or u in refined_set)
                    and (not u1_w or u in u1_w)
                )
                if ri_tot != 0:
                    rhs_fb[unfixed_reps[u_i]] = Fraction(-ri_tot, r0_tot)
        out_map[fixed_reps[f_i]] = rhs_fb

    return out_map


def _count_weyl_chamber_fluxes(
    algebra: str,
    flux_len: int,
    mf_u: int,
    half_integer: bool = False,
    n_val: int | None = None,
    fix_last_zero: bool = False,
    doubled_even: bool = False,
    global_form: str | None = None,
    fix_any_zero: bool = False,
    flux_scale: int | None = None,
    flux_residue: int = 0,
    trace_target: int = 0,
) -> int:
    """Count dominant Weyl-chamber magnetic flux tuples without allocation.

    Uses closed-form binomial formulas for standard classical and `G_2`
    lattices when unconstrained, falling back to
    `len(_generate_weyl_chamber_fluxes(...))` for trace-constrained,
    spin-filtered, or exceptional lattices.

    Args:
        algebra (str): Gauge algebra family (`"U"`, `"SU"`, `"USp"`, `"SO"`,
            `"O"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, or `"E8"`).
        flux_len (int): Number of flux components (`N` for `"SU"`, Cartan
            rank otherwise).
        mf_u (int): Non-negative integer magnetic flux bound per coordinate.
        half_integer (bool, optional): Whether fluxes lie in doubled
            coordinates (`2 * m_a`) when `flux_scale` is `None`. Defaults to
            `False`.
        n_val (int | None, optional): Fundamental dimension `N` for `"SO"`
            nodes. Defaults to `None`.
        fix_last_zero (bool, optional): Whether `m[-1] == 0` (or
            `m[-1] == flux_residue` on `"U"` when `flux_scale` is active) is
            enforced. Defaults to `False`.
        doubled_even (bool, optional): Whether `half_integer=True` enumerates
            doubled even integers when `flux_scale` is `None`. Defaults to
            `False`.
        global_form (str | None, optional): Global group form (`"Spin"`,
            `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, `"Ad"`, `"PSU"`,
            `"SU/Z{d}"`, `"U/Z{k}"`, or `None`). Defaults to `None`.
        fix_any_zero (bool, optional): Whether `0 in m` is enforced. Defaults
            to `False`.
        flux_scale (int | None, optional): Positive integer flux denominator
            scale `k >= 1`. Defaults to `None`.
        flux_residue (int, optional): Coset residue `0 <= r_u < flux_scale`.
            Defaults to `0`.
        trace_target (int, optional): Target scaled coordinate sum
            `sum_a M_a == trace_target` for `"SU"`. Defaults to `0`.

    Returns:
        int: Exact cardinality of `_generate_weyl_chamber_fluxes(...)`.
    """
    if (
        flux_scale is not None
        or (
            not isinstance(flux_residue, bool)
            and isinstance(flux_residue, (int, np.integer))
            and int(flux_residue) != 0
        )
        or (
            not isinstance(trace_target, bool)
            and isinstance(trace_target, (int, np.integer))
            and int(trace_target) != 0
        )
        or isinstance(flux_residue, bool)
        or not isinstance(flux_residue, (int, np.integer))
        or isinstance(trace_target, bool)
        or not isinstance(trace_target, (int, np.integer))
    ):
        if (
            flux_scale is not None
            and not isinstance(flux_scale, bool)
            and isinstance(flux_scale, (int, np.integer))
            and not isinstance(flux_residue, bool)
            and isinstance(flux_residue, (int, np.integer))
            and not isinstance(trace_target, bool)
            and isinstance(trace_target, (int, np.integer))
            and not fix_any_zero
        ):
            k_c = int(flux_scale)
            r_c = int(flux_residue)
            t_c = int(trace_target)
            if k_c >= 1 and 0 <= r_c < k_c:
                if flux_len <= 0:
                    if r_c != 0 or (algebra == "SU" and t_c != 0):
                        return 0
                    return 1
                if mf_u < 0:
                    return 0
                sc_b = (
                    int(round(mf_u * k_c))
                    if isinstance(mf_u, float)
                    else int(mf_u) * k_c
                )
                hi_t = sc_b - ((sc_b - r_c) % k_c)
                lo_b = -sc_b + ((r_c - (-sc_b)) % k_c)
                if hi_t < lo_b:
                    return 0
                if algebra == "U":
                    if fix_last_zero:
                        if not (lo_b <= r_c <= hi_t):
                            return 0
                        if flux_len == 1:
                            return 1
                        n_pos = (hi_t - r_c) // k_c + 1
                        return math.comb(n_pos + flux_len - 2, flux_len - 1)
                    n_pts = (hi_t - lo_b) // k_c + 1
                    return math.comb(n_pts + flux_len - 1, flux_len)
                if algebra == "SU":
                    if (t_c - flux_len * r_c) % k_c != 0:
                        return 0
                    if flux_len == 1:
                        if lo_b <= t_c <= hi_t and (
                            not fix_last_zero or t_c == r_c
                        ):
                            return 1
                        return 0
                    if fix_last_zero and not (lo_b <= r_c <= hi_t):
                        return 0
                    eff_lo_c = r_c if fix_last_zero else lo_b
                    memo_su: dict[tuple[int, int, int], int] = {}

                    def _cnt_su(
                        rem: int, prev_m: int, rem_sum: int
                    ) -> int:
                        """Count scaled `SU(N)` completions via memoized DP.

                        Args:
                            rem (int): Remaining coordinate slots.
                            prev_m (int): Upper bound from previous entry.
                            rem_sum (int): Remaining target scaled sum.

                        Returns:
                            int: Number of valid dominant completions.
                        """
                        if rem == 1:
                            return int(
                                eff_lo_c <= rem_sum <= prev_m
                                and (rem_sum - r_c) % k_c == 0
                                and (not fix_last_zero or rem_sum == r_c)
                            )
                        key = (rem, prev_m, rem_sum)
                        cached = memo_su.get(key)
                        if cached is not None:
                            return cached
                        hi_r = min(prev_m, rem_sum - (rem - 1) * eff_lo_c)
                        if fix_last_zero:
                            lb_r = -((-(rem_sum - r_c)) // (rem - 1))
                        else:
                            lb_r = -((-rem_sum) // rem)
                        lo_r = max(eff_lo_c, lb_r)
                        hi_s = hi_r - ((hi_r - r_c) % k_c)
                        lo_s = lo_r + ((r_c - lo_r) % k_c)
                        tot_c = 0
                        if hi_s >= lo_s:
                            for mv in range(hi_s, lo_s - 1, -k_c):
                                tot_c += _cnt_su(rem - 1, mv, rem_sum - mv)
                        memo_su[key] = tot_c
                        return tot_c

                    return _cnt_su(flux_len, hi_t, t_c)
                is_disc_c = algebra in _DISCONNECTED_ORTHO_FORMS or (
                    algebra == "SO" and global_form in _DISCONNECTED_ORTHO_FORMS
                )
                eff_alg_c = (
                    "SO" if algebra in _DISCONNECTED_ORTHO_FORMS else algebra
                )
                if eff_alg_c == "USp":
                    if (2 * r_c) % k_c != 0:
                        return 0
                    if fix_last_zero:
                        if r_c != 0 or hi_t < 0:
                            return 0
                        if flux_len == 1:
                            return 1
                        n_pos = hi_t // k_c + 1
                        return math.comb(n_pos + flux_len - 2, flux_len - 1)
                    if hi_t < r_c:
                        return 0
                    n_pos = (hi_t - r_c) // k_c + 1
                    return math.comb(n_pos + flux_len - 1, flux_len)
                if eff_alg_c == "SO" and global_form not in (
                    "Spin",
                    "Pin+",
                    "Pin-",
                ):
                    n_so_c = n_val if n_val is not None else 2 * flux_len
                    if n_so_c % 2 == 1:
                        if r_c != 0 or hi_t < 0:
                            return 0
                        n_pos = hi_t // k_c + 1
                        if fix_last_zero:
                            return (
                                1
                                if flux_len == 1
                                else math.comb(
                                    n_pos + flux_len - 2, flux_len - 1
                                )
                            )
                        return math.comb(n_pos + flux_len - 1, flux_len)
                    if is_disc_c:
                        if (2 * r_c) % k_c != 0:
                            return 0
                        if (
                            global_form in ("O", "O+", "O-")
                            or algebra in ("O", "O+", "O-")
                        ) and r_c != 0:
                            return 0
                        if fix_last_zero:
                            if r_c != 0 or hi_t < 0:
                                return 0
                            if flux_len == 1:
                                return 1
                            n_pos = hi_t // k_c + 1
                            return math.comb(
                                n_pos + flux_len - 2, flux_len - 1
                            )
                        if hi_t < r_c:
                            return 0
                        n_pos = (hi_t - r_c) // k_c + 1
                        return math.comb(n_pos + flux_len - 1, flux_len)
                    if flux_len == 1:
                        if fix_last_zero:
                            return int(lo_b <= 0 <= hi_t and r_c == 0)
                        return (hi_t - lo_b) // k_c + 1
                    if (2 * r_c) % k_c != 0:
                        return 0
                    if fix_last_zero:
                        if r_c != 0 or hi_t < 0:
                            return 0
                        n_pos = hi_t // k_c + 1
                        return math.comb(n_pos + flux_len - 2, flux_len - 1)
                    if hi_t < r_c:
                        return 0
                    n_pos = (hi_t - r_c) // k_c + 1
                    return sum(
                        ((2 * (r_c + j * k_c)) // k_c + 1)
                        * math.comb(n_pos - j + flux_len - 3, flux_len - 2)
                        for j in range(n_pos)
                    )
        return len(
            _generate_weyl_chamber_fluxes(
                algebra=algebra,
                flux_len=flux_len,
                mf_u=mf_u,
                half_integer=half_integer,
                n_val=n_val,
                fix_last_zero=fix_last_zero,
                doubled_even=doubled_even,
                global_form=global_form,
                fix_any_zero=fix_any_zero,
                flux_scale=flux_scale,
                flux_residue=flux_residue,
                trace_target=trace_target,
            )
        )

    if flux_len <= 0:
        return 0 if (half_integer and not doubled_even) else 1
    if mf_u < 0:
        return 0

    if not half_integer and not fix_any_zero:
        if algebra == "U":
            if fix_last_zero:
                return (
                    1
                    if flux_len == 1
                    else math.comb(mf_u + flux_len - 1, flux_len - 1)
                )
            return math.comb(2 * mf_u + flux_len, flux_len)

        is_disc_ortho = algebra in _DISCONNECTED_ORTHO_FORMS or (
            algebra == "SO" and global_form in _DISCONNECTED_ORTHO_FORMS
        )
        eff_alg = "SO" if algebra in _DISCONNECTED_ORTHO_FORMS else algebra
        if eff_alg in ("USp", "SO") and global_form not in (
            "Spin",
            "Pin+",
            "Pin-",
        ):
            if (
                eff_alg == "USp"
                or is_disc_ortho
                or (n_val is not None and n_val % 2 == 1)
            ):
                if fix_last_zero:
                    return (
                        1
                        if flux_len == 1
                        else math.comb(mf_u + flux_len - 1, flux_len - 1)
                    )
                return math.comb(mf_u + flux_len, flux_len)
            if flux_len == 1:
                return 1 if fix_last_zero else 2 * mf_u + 1
            if fix_last_zero:
                return math.comb(mf_u + flux_len - 1, flux_len - 1)
            return sum(
                (2 * k + 1) * math.comb(mf_u - k + flux_len - 2, flux_len - 2)
                for k in range(mf_u + 1)
            )

        if algebra == "G2":
            return (
                (mf_u + 1) if fix_last_zero else ((mf_u + 1) * (mf_u + 2)) // 2
            )

    return len(
        _generate_weyl_chamber_fluxes(
            algebra=algebra,
            flux_len=flux_len,
            mf_u=mf_u,
            half_integer=half_integer,
            n_val=n_val,
            fix_last_zero=fix_last_zero,
            doubled_even=doubled_even,
            global_form=global_form,
            fix_any_zero=fix_any_zero,
        )
    )


def estimate_hs_complexity(
    quiver,
    max_flux: int | dict[int, int] | None = None,
    force_dfs: bool = False,
    decoupling_node: int | bool | None = None,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    order: int | float = 10,
    refined: bool | Sequence[int] | set[int] | None = False,
) -> bool:
    """Estimate whether Coulomb-branch routing bypasses flat-slab DP for DFS.

    Mirrors the single-block routing decision in `coulomb_hs`: returns `True`
    immediately when `force_dfs` is `True`, when `refined` activates fugacity
    refinement (which always dispatches to the hash-table DFS kernels), or when
    `quiver` contains any multi-gauge hyperedge (which routes to hyperedge
    DFS). Otherwise evaluates bottom-up degree-1 leaf peeling and calls
    `_should_use_dfs_from_active` to check packed 62-bit frontier width,
    peeled-parent transfer size, optimal core cutwidth (`dp_width_threshold`),
    and worst-case active frontier states (`dp_state_threshold`). Note that
    `coulomb_hs` decomposes `quiver` at cut-vertices (`get_best_cut_vertex`)
    before routing each biconnected branch independently.

    Args:
        quiver (Quiver): The quiver graph representation.
        max_flux (int | dict[int, int] | None, optional): Maximum monopole flux
            per gauge node, `{node_idx: bound}` mapping, or `None` for
            automatic lacing- and quality-scaled bounds. Defaults to `None`.
        force_dfs (bool, optional): If `True`, forces depth-first search
            summation. Defaults to `False`.
        decoupling_node (int | bool | None, optional): Gauge node index or flag
            for decoupling the overall `U(1)` factor. Defaults to `None`.
        dp_width_threshold (int, optional): Maximum active-frontier cutwidth
            before bypassing flat-slab DP. Defaults to `5`.
        dp_state_threshold (int, optional): Maximum active-frontier state count
            before bypassing flat-slab DP. Defaults to `1000000`.
        order (int | float, optional): Series truncation order in `t` used for
            automatic `max_flux` resolution when `max_flux` is `None`. Defaults
            to `10`.
        refined (bool | Sequence[int] | set[int] | None, optional): Refinement
            selector (`True`, `False`, `None` inheriting `quiver.hs_kwargs`, or
            a collection of gauge node indices). Active refinement always
            routes to DFS (`True`). Defaults to `False`.

    Returns:
        bool: `True` if routing bypasses flat-slab DP (selecting DFS or
        conditioned DP), `False` if routing selects flat-slab DP.
    """
    from mqtools.hilbert_series.branches.coulomb.evaluation import (
        _compute_optimal_core_order,
        _should_use_dfs_from_active,
    )
    from mqtools.hilbert_series.utils.utils import (
        _extract_quiver_hs_kwargs,
        _validate_hs_order,
    )
    from mqtools.physics import _get_quiver_hyperedges

    order = _validate_hs_order(order)
    if force_dfs:
        return True

    gauge_nodes = []
    sorted_indices = sorted(quiver.graph.nodes())
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        if not node_data.is_flavor:
            gauge_nodes.append(idx)

    num_nodes = len(gauge_nodes)
    if num_nodes == 0:
        return False

    gauge_set = set(gauge_nodes)
    eff_refined = (
        _extract_quiver_hs_kwargs(quiver).get("refined", False)
        if refined is None
        else refined
    )
    if eff_refined is True:
        return True
    if (
        isinstance(eff_refined, (Sequence, set, frozenset))
        and not isinstance(eff_refined, (str, bytes))
        and any(int(u) in gauge_set for u in eff_refined)
    ):
        return True

    hyperedges = _get_quiver_hyperedges(quiver)
    for he in hyperedges:
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        he_g = [u_a for u_a in he.get("nodes", ()) if u_a in gauge_set]
        if len(he_g) >= 2:
            return True

    if decoupling_node is None:
        from mqtools.physics import _has_decoupled_u1

        decoupling_node = (
            _select_auto_decoupling_node(quiver)
            if _has_decoupled_u1(quiver)
            else False
        )
    elif decoupling_node is True:
        decoupling_node = _select_auto_decoupling_node(quiver)

    edge_pairs = [
        (u, v)
        for u, v in quiver.graph.edges()
        if u in gauge_set and v in gauge_set and u != v
    ]

    ranks_map = {u: quiver.graph.nodes[u]["data"].rank for u in gauge_nodes}
    root_cand = (
        decoupling_node
        if (
            isinstance(decoupling_node, int)
            and not isinstance(decoupling_node, bool)
            and decoupling_node in gauge_set
        )
        else None
    )
    gauge_nodes, num_peeled = _order_nodes_for_dp(
        gauge_nodes, edge_pairs, ranks_map, root_node=root_cand
    )

    quality = (
        quiver.classify_quiver()
        if hasattr(quiver, "classify_quiver")
        else None
    )
    flux_bound_map = _resolve_per_node_max_flux(
        quiver,
        order=order,
        max_flux=max_flux,
        quality=quality,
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
        n_val = getattr(node_u, "N", 2 * rank) if algebra == "SO" else None
        nf = _count_weyl_chamber_fluxes(
            algebra=algebra,
            flux_len=flux_len,
            mf_u=mf_u,
            half_integer=False,
            n_val=n_val,
            fix_last_zero=(node_to_fix != -1 and i == node_to_fix),
            global_form=getattr(node_u, "global_form", None),
        )
        num_fluxes.append(nf)
        bits_arr.append(int(np.ceil(np.log2(max(nf + 1, 2)))))

    edge_u, edge_v = [], []
    processed = set()
    for u, v in edge_pairs:
        edge = (u, v) if u < v else (v, u)
        if edge not in processed:
            processed.add(edge)
            edge_u.append(gauge_nodes.index(u))
            edge_v.append(gauge_nodes.index(v))

    edge_u_arr = np.array(edge_u, dtype=np.int32)
    edge_v_arr = np.array(edge_v, dtype=np.int32)
    nf_arr = np.array(num_fluxes, dtype=np.int64)
    bits_np = np.array(bits_arr, dtype=np.int32)

    peel_parent = np.full(num_nodes, -1, dtype=np.int32)
    for v_idx in range(num_peeled):
        for u_e, v_e in zip(edge_u, edge_v, strict=False):
            if u_e == v_idx and v_e > v_idx:
                peel_parent[v_idx] = v_e
                break
            if v_e == v_idx and u_e > v_idx:
                peel_parent[v_idx] = u_e
                break

    _, max_width, max_frontier_bits, max_active_states = (
        _compute_optimal_core_order(
            num_nodes=num_nodes,
            num_peeled=num_peeled,
            active_nf=nf_arr,
            bits_arr=bits_np,
            edge_u=edge_u_arr,
            edge_v=edge_v_arr,
        )
    )
    return _should_use_dfs_from_active(
        num_nodes=num_nodes,
        num_peeled=num_peeled,
        peel_parent=peel_parent,
        num_fluxes=nf_arr,
        active_nf=nf_arr,
        edge_u=edge_u_arr,
        edge_v=edge_v_arr,
        max_frontier_bits=max_frontier_bits,
        force_dfs=force_dfs,
        dp_width_threshold=dp_width_threshold,
        dp_state_threshold=dp_state_threshold,
        max_width=max_width,
        max_active_states=max_active_states,
    )


def _get_vector_dim_2x(
    m_vec: Sequence[int], algebra: str, N: int | None
) -> int:
    """Compute twice the vector multiplet contribution to `2*Delta(m)`.

    Args:
        m_vec (Sequence[int]): Magnetic flux vector at a single gauge node.
        algebra (str): Gauge algebra family (`"U"`, `"SU"`, `"SO"`, `"USp"`,
            `"G2"`, `"F4"`, `"E6"`, `"E7"`, or `"E8"`).
        N (int | None): Fundamental dimension `N` (used to check parity for
            SO(N)).

    Returns:
        int: Positive integer `2 * sum_{alpha in Phi^+} |alpha(m)|`
        subtracted by the vector multiplet in `2*Delta(m)`.
    """
    if algebra in _EXCEPTIONAL_ALGEBRAS:
        return 2 * sum(abs(x) for x in _exceptional_pos_roots(algebra, m_vec))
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


def _resolve_half_integer_cosets(
    quiver,
    half_integer: (
        bool
        | Sequence[int]
        | set[int]
        | frozenset[int]
        | dict[int, int | bool]
        | None
    ),
    cc_nodes: set[int] | frozenset[int] | None = None,
) -> list[set[int]]:
    """Resolve all non-empty Dirac-admissible Z_2^k half-integer flux cosets.

    Solves the exact `F_2` matter-kernel nullspace across gauge nodes subject
    to single-node lattice/global-form pinning, pairwise 2-edge charge-parity
    equations, multi-leg hyperedge Dirac-quantization parity rows, and even
    `4 * Delta` integrality.

    Args:
        quiver (Quiver): The quiver graph representation.
        half_integer (bool | Sequence[int] | set[int] | dict | None):
            Half-integer sector specification. `False` returns `[]`; `None`
            solves the `F_2` nullspace on connected gauge components containing
            at least one `"SO"` or `"USp"` gauge node; `True` solves the `F_2`
            nullspace across all gauge nodes; an explicit collection or dict
            validates that single shift mask `S` and returns `[S]`.
        cc_nodes (set[int] | frozenset[int] | None, optional): Gauge nodes
            twisted by `Z_2` charge conjugation where the shifted coset is
            forbidden (`SO(2r)` and odd-rank `U(2k+1)`/`SU(2k+1)`). Defaults
            to `None`.

    Returns:
        list[set[int]]: Non-empty Dirac-admissible half-integer shift masks
        `[S_1, ..., S_{2^k - 1}]` ordered by descending cardinality and then
        lexicographically.

    Raises:
        ValueError: If `half_integer` references a non-gauge node, if an
            explicit shift mask violates Dirac quantization or even `4 * Delta`,
            or if `half_integer is True` (with `not cc_nodes`) admits zero
            non-empty cosets.
    """
    from mqtools.physics import (
        _get_quiver_hyperedges,
        _unpack_edge_channels,
        _unpack_self_loop_channels,
    )

    gauge_nodes = sorted(
        n
        for n, d in quiver.graph.nodes(data=True)
        if not getattr(d.get("data"), "is_flavor", False)
    )
    gauge_set = set(gauge_nodes)
    if half_integer is False or not gauge_set:
        return []

    hyperedges = _get_quiver_hyperedges(quiver)
    explicit_mask = False
    candidates: set[int] = set()
    pinned_zero: set[int] = set()

    if half_integer is None:
        has_any_ortho = any(
            getattr(quiver.graph.nodes[n]["data"], "algebra", "U")
            in ("SO", "USp")
            for n in gauge_nodes
        )
        if not has_any_ortho:
            return []
        # Pin pure non-orthosymplectic connected gauge components so
        # disconnected quivers match component-factorized evaluation.
        g_adj: dict[int, set[int]] = defaultdict(set)
        for u, v, edata in quiver.graph.edges(data=True):
            if u != v and u in gauge_set and v in gauge_set:
                w = edata.get("weight", 1)
                if any(
                    m_e > 0
                    for m_e, _, _ in _unpack_edge_channels(
                        w, u, v, False, False
                    )
                ):
                    g_adj[u].add(v)
                    g_adj[v].add(u)
        for he in hyperedges:
            if int(he.get("multiplicity", 1)) <= 0:
                continue
            he_g = [u_a for u_a in he.get("nodes", ()) if u_a in gauge_set]
            for i_a in range(len(he_g)):
                for i_b in range(i_a + 1, len(he_g)):
                    if he_g[i_a] != he_g[i_b]:
                        g_adj[he_g[i_a]].add(he_g[i_b])
                        g_adj[he_g[i_b]].add(he_g[i_a])
        vis_g: set[int] = set()
        for root_g in gauge_nodes:
            if root_g in vis_g:
                continue
            comp_g: list[int] = []
            q_g = [root_g]
            vis_g.add(root_g)
            while q_g:
                cur_g = q_g.pop()
                comp_g.append(cur_g)
                for nb_g in g_adj.get(cur_g, ()):
                    if nb_g not in vis_g:
                        vis_g.add(nb_g)
                        q_g.append(nb_g)
            if not any(
                getattr(quiver.graph.nodes[n]["data"], "algebra", "U")
                in ("SO", "USp")
                for n in comp_g
            ):
                pinned_zero.update(comp_g)
    elif half_integer is not True:
        if isinstance(half_integer, dict):
            explicit_mask = True
            for u_raw in half_integer:
                if int(u_raw) not in gauge_set:
                    raise ValueError(
                        f"half_integer references non-gauge node {u_raw}."
                    )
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
            if not candidates:
                return []
            pinned_zero.update(gauge_set - candidates)
        else:
            explicit_mask = True
            for u_raw in half_integer:
                if int(u_raw) not in gauge_set:
                    raise ValueError(
                        f"half_integer references non-gauge node {u_raw}."
                    )
            candidates = {int(u) for u in half_integer if int(u) in gauge_set}
            if not candidates:
                return []
            pinned_zero.update(gauge_set - candidates)

    flavor_map = {
        n: 0
        for n, d in quiver.graph.nodes(data=True)
        if getattr(d.get("data"), "is_flavor", False)
    }
    cc_set = set(cc_nodes) if cc_nodes else set()

    for u in gauge_nodes:
        nd = quiver.graph.nodes[u]["data"]
        alg = getattr(nd, "algebra", "U")
        gf = getattr(nd, "global_form", None)
        n_val = getattr(nd, "N", 2 * nd.rank)
        if (
            nd.rank <= 0
            or n_val <= 0
            or alg in _EXCEPTIONAL_ALGEBRAS
            or (alg in ("SO", "SU") and n_val % 2 == 1)
            or gf in ("Spin", "O", "O+", "O-", "Pin+", "Pin-")
        ):
            pinned_zero.add(u)
            continue
        if u in cc_set and (
            alg in ("SO", "O") or (alg in ("U", "SU") and n_val % 2 == 1)
        ):
            pinned_zero.add(u)
            continue
        flux_len = n_val if alg == "SU" else nd.rank
        try:
            d4_loc = local_monopole_dim_2x(
                quiver, u, (1,) * flux_len, flavor_map
            )
        except ValueError:
            pinned_zero.add(u)
            continue
        if d4_loc % 2 != 0:
            pinned_zero.add(u)

    odd_odd_pairs: list[tuple[int, int]] = []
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
                        elif (
                            rep not in ("antisymmetric", "symmetric", "adjoint")
                            and abs(q_self) > 1
                            and abs(q_self) % 2 == 1
                        ):
                            pinned_zero.add(u)
        elif u in gauge_set and v in gauge_set:
            for mult, q_u, q_v in _unpack_edge_channels(w, u, v, False, False):
                if mult <= 0:
                    continue
                pu, pv = abs(q_u) % 2, abs(q_v) % 2
                if pu == 0 and pv == 1:
                    pinned_zero.add(v)
                elif pu == 1 and pv == 0:
                    pinned_zero.add(u)
                elif pu == 1 and pv == 1:
                    odd_odd_pairs.append((u, v))
        else:
            g_node = u if u in gauge_set else v
            f_node = v if u in gauge_set else u
            if g_node in gauge_set and f_node in flavor_map:
                f_nd = quiver.graph.nodes[f_node]["data"]
                f_alg = getattr(f_nd, "algebra", "U")
                f_n = getattr(f_nd, "N", 2 * f_nd.rank)
                if f_alg in ("SO", "O") and f_n % 2 == 1:
                    for mult, q_g, _ in _unpack_edge_channels(
                        w, g_node, f_node, False, True
                    ):
                        if mult > 0 and abs(q_g) % 2 == 1:
                            pinned_zero.add(g_node)

    active_hes: list[dict] = []
    he_gauge_parities: list[dict[int, int]] = []
    for he in hyperedges:
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        nodes_he = he.get("nodes", ())
        if any(
            getattr(quiver.graph.nodes[u_a]["data"], "N", 0) <= 0
            for u_a in nodes_he
        ):
            continue
        charges_he = he.get("charges", (1,) * len(nodes_he))
        reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
        has_odd_so_flav = False
        par_map: dict[int, int] = {}
        for u_a, q_a, rep_a in zip(
            nodes_he, charges_he, reps_he, strict=False
        ):
            if u_a in flavor_map:
                f_nd = quiver.graph.nodes[u_a]["data"]
                f_alg = getattr(f_nd, "algebra", "U")
                f_n = getattr(f_nd, "N", 2 * f_nd.rank)
                if (
                    f_alg in ("SO", "O")
                    and f_n % 2 == 1
                    and abs(int(q_a)) % 2 == 1
                ):
                    has_odd_so_flav = True
                continue
            if u_a not in gauge_set:
                continue
            nd_a = quiver.graph.nodes[u_a]["data"]
            n_a = getattr(nd_a, "N", 2 * nd_a.rank)
            r_clean = (
                "fundamental"
                if rep_a is None
                else str(rep_a).strip().lower().replace("-", "_")
            )
            if r_clean in (
                "fundamental",
                "fund",
                "f",
                "vector",
                "antifundamental",
                "antifund",
                "af",
            ):
                p_a = abs(int(q_a)) % 2
            elif r_clean in ("determinant", "det"):
                p_a = (
                    (abs(int(q_a)) * int(n_a)) % 2
                    if getattr(nd_a, "algebra", "U") == "U"
                    else 0
                )
            else:
                p_a = 0
            if p_a == 1:
                par_map[u_a] = par_map.get(u_a, 0) ^ 1
        if has_odd_so_flav:
            for u_a in nodes_he:
                if u_a in gauge_set:
                    pinned_zero.add(u_a)
        else:
            active_hes.append(he)
            he_gauge_parities.append(par_map)

    flux_len_map = {
        u: (
            getattr(
                quiver.graph.nodes[u]["data"],
                "N",
                quiver.graph.nodes[u]["data"].rank + 1,
            )
            if getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "SU"
            else quiver.graph.nodes[u]["data"].rank
        )
        for u in gauge_nodes
    }

    def _hyperedges_even_d4(s_set: set[int]) -> bool:
        """Check whether all active hyperedges satisfy even `4 * Delta`.

        Args:
            s_set (set[int]): Candidate half-integer shifted gauge node set.

        Returns:
            bool: `True` if every active hyperedge has even `4 * Delta`.
        """
        if not active_hes:
            return True
        m_test = {
            u: (
                (1,) * flux_len_map[u]
                if u in s_set
                else (0,) * flux_len_map[u]
            )
            for u in gauge_nodes
        }
        for he in active_hes:
            if not any(u_a in s_set for u_a in he.get("nodes", ())):
                continue
            d2_he = _hyperedge_d2_contribution_2x(
                he, m_test, quiver, flavor_map
            )
            if d2_he % 2 != 0:
                return False
        return True

    if explicit_mask:
        bad_nodes: set[int] = set(candidates & pinned_zero)
        for u, v in odd_odd_pairs:
            if (u in candidates) != (v in candidates):
                bad_nodes.update({u, v} & candidates)
        for he, par_map in zip(active_hes, he_gauge_parities, strict=False):
            odd_cnt = sum(
                1
                for u_a, p_a in par_map.items()
                if p_a == 1 and u_a in candidates
            )
            if odd_cnt % 2 == 1:
                bad_nodes.update(set(he.get("nodes", ())) & candidates)
        if not bad_nodes and not _hyperedges_even_d4(candidates):
            bad_nodes.update(candidates)
        if bad_nodes:
            rejected = sorted(bad_nodes)
            raise ValueError(
                "Half-integer magnetic flux coset is inadmissible on "
                f"requested gauge node(s) {rejected}: violates Dirac "
                "quantization or produces quarter-integer conformal "
                "dimension (odd 4*Delta)."
            )
        return [set(candidates)]

    # Propagate pinned_zero across 2-node odd-odd edges first
    odd_adj: dict[int, set[int]] = defaultdict(set)
    for u, v in odd_odd_pairs:
        odd_adj[u].add(v)
        odd_adj[v].add(u)
    q_pin = list(pinned_zero)
    while q_pin:
        cur_p = q_pin.pop()
        for nb_p in odd_adj.get(cur_p, ()):
            if nb_p not in pinned_zero:
                pinned_zero.add(nb_p)
                q_pin.append(nb_p)

    dec_pref_set = set(_select_decoupling_nodes_per_component(quiver))
    free_vars = [
        u for u in gauge_nodes if u not in pinned_zero and u not in dec_pref_set
    ] + [u for u in gauge_nodes if u not in pinned_zero and u in dec_pref_set]
    if not free_vars:
        if half_integer is True and not cc_set:
            raise ValueError(
                "Half-integer magnetic flux coset (half_integer=True) is "
                "inadmissible on this quiver: all gauge nodes are pinned to "
                "integer fluxes by Dirac quantization or odd 4*Delta."
            )
        return []

    var_to_bit = {u: idx for idx, u in enumerate(free_vars)}
    m_bits = len(free_vars)
    f2_basis: dict[int, int] = {}

    def _add_f2_row(mask: int) -> None:
        """Insert a bitmask parity equation into the `F_2` RREF basis.

        Args:
            mask (int): Bitmask encoding an `F_2` linear parity row.
        """
        cur = mask
        for piv_b in sorted(f2_basis.keys(), reverse=True):
            if (cur >> piv_b) & 1:
                cur ^= f2_basis[piv_b]
        if cur != 0:
            top_b = cur.bit_length() - 1
            for piv_b in list(f2_basis.keys()):
                if (f2_basis[piv_b] >> top_b) & 1:
                    f2_basis[piv_b] ^= cur
            f2_basis[top_b] = cur

    for u, v in odd_odd_pairs:
        if u in var_to_bit and v in var_to_bit and u != v:
            _add_f2_row((1 << var_to_bit[u]) | (1 << var_to_bit[v]))

    for par_map in he_gauge_parities:
        row_m = 0
        for u_a, p_a in par_map.items():
            if p_a == 1 and u_a in var_to_bit:
                row_m |= 1 << var_to_bit[u_a]
        if row_m != 0:
            _add_f2_row(row_m)

    # Quotient out mod-2 images of the continuous U(1)^k matter kernel K_0 so
    # half-integer shifts gauge-equivalent to K_0 are not emitted as discrete
    # pi_0(K) = K / K_0 cosets.
    basis_k0, _ = _get_abelian_matter_kernel(quiver)
    if basis_k0:
        k0_rref: dict[int, int] = {}
        for vec_k0 in basis_k0:
            cur_k0 = 0
            for u_k, val_k in vec_k0.items():
                if (int(val_k) & 1) and u_k in var_to_bit:
                    cur_k0 |= 1 << var_to_bit[u_k]
            for piv_k in sorted(k0_rref.keys(), reverse=True):
                if (cur_k0 >> piv_k) & 1:
                    cur_k0 ^= k0_rref[piv_k]
            if cur_k0 != 0:
                top_k = cur_k0.bit_length() - 1
                k0_rref[top_k] = cur_k0
        for piv_k in k0_rref:
            _add_f2_row(1 << piv_k)

    piv_bit_set = set(f2_basis.keys())
    free_bits = [b for b in range(m_bits) if b not in piv_bit_set]
    null_vecs: list[int] = []
    for fb in free_bits:
        v_mask = 1 << fb
        for piv_b, row_m in f2_basis.items():
            if (row_m >> fb) & 1:
                v_mask |= 1 << piv_b
        null_vecs.append(v_mask)

    cosets: list[set[int]] = []
    k_null = len(null_vecs)
    for combo in range(1, 1 << k_null):
        s_mask = 0
        for j_b in range(k_null):
            if (combo >> j_b) & 1:
                s_mask ^= null_vecs[j_b]
        if s_mask == 0:
            continue
        s_set = {free_vars[b] for b in range(m_bits) if (s_mask >> b) & 1}
        if _hyperedges_even_d4(s_set):
            cosets.append(s_set)

    cosets.sort(key=lambda s: (-len(s), tuple(sorted(s))))
    if not cosets and half_integer is True and not cc_set:
        raise ValueError(
            "Half-integer magnetic flux coset (half_integer=True) is "
            "inadmissible on this quiver: all gauge nodes are pinned to "
            "integer fluxes by Dirac quantization or odd 4*Delta."
        )
    return cosets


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
    cc_nodes: set[int] | frozenset[int] | None = None,
) -> set[int]:
    """Resolve the primary Dirac-admissible Z_2 half-integer flux coset.

    Thin single-coset wrapper around `_resolve_half_integer_cosets` returning
    the first non-empty admissible shift mask or `set()` when none exists.

    Args:
        quiver (Quiver): The quiver graph representation.
        half_integer (bool | Sequence[int] | set[int] | dict | None):
            Half-integer sector specification.
        cc_nodes (set[int] | frozenset[int] | None, optional): Gauge nodes
            twisted by `Z_2` charge conjugation. Defaults to `None`.

    Returns:
        set[int]: First non-empty Dirac-admissible shift mask, or `set()`.
    """
    cosets = _resolve_half_integer_cosets(
        quiver, half_integer, cc_nodes=cc_nodes
    )
    return cosets[0] if cosets else set()


def _resolve_cyclic_flux_cosets(
    quiver: Any,
    cyclic_quotient: Any = None,
    *,
    cc_nodes: set[int] | frozenset[int] | None = None,
) -> tuple[int, list[dict[int, int]]]:
    """Resolve Dirac-admissible `Z_k` fractional magnetic flux cosets.

    Solves the linear congruence system `A r == 0 (mod k)` over `(Z / kZ)^|V_G|`
    combining intrinsic gauge-node global forms (`"PSU"`, `"SU/Z{d}"`,
    `"U/Z{d}"`) with `cyclic_quotient`, subject to single-node center/Weyl
    constraints, pairwise 2-edge, flavor-edge, self-loop, and multi-leg
    hyperedge Dirac-quantization congruences, half-integral conformal
    dimensions (`2 * Delta(m) in Z`), and quotienting by the `(mod k)` image
    of the continuous `U(1)` abelian matter kernel `K_0`.

    Args:
        quiver (CoreQuiver): Quiver graph representation.
        cyclic_quotient (int | Sequence[int] | Mapping[int, int] | None):
            Cyclic center-quotient specification. `None` or `1` uses intrinsic
            node `global_form` divisors only; an integer `q_k >= 2` applies an
            overall `Z_{q_k}` quotient across all gauge nodes; a sequence or
            set of gauge node IDs targets those specific nodes (`d_u = N_u` on
            `SU(N_u)`); a mapping `{u: d_u}` specifies explicit per-node cyclic
            divisors `d_u >= 1`. Defaults to `None`.
        cc_nodes (set[int] | frozenset[int] | None, optional): Gauge nodes
            twisted by `Z_2` charge conjugation (`m_{u,a} -> -m_{u,N+1-a}`).
            Defaults to `None`.

    Returns:
        tuple[int, list[dict[int, int]]]: Pair `(flux_scale_k,
        coset_residue_maps)` with minimal denominator `flux_scale_k >= 1` and
        coset residue dictionaries `{u: r_u}` (`0 <= r_u < flux_scale_k`),
        always placing the trivial zero coset `{u: 0 for u in gauge_nodes}` at
        index `0`.

    Raises:
        TypeError: If `cyclic_quotient` or any node index / divisor entry is a
            `bool` or unsupported type.
        ValueError: If an integer `cyclic_quotient < 1`, if a referenced node
            is not a gauge node in `quiver`, or if a divisor `d_u` is `< 1` or
            incompatible with the gauge node's center (such as `d_u` not
            dividing `N_u` on `SU(N_u)`).
    """
    from mqtools.core import _canonicalize_hyperedge_rep
    from mqtools.physics import (
        _get_quiver_hyperedges,
        _unpack_edge_channels,
        _unpack_self_loop_channels,
    )

    try:
        from ...utils.utils import _integer_smith_normal_form
    except ImportError:
        from ..higgs.evaluation import _integer_smith_normal_form

    if isinstance(cyclic_quotient, bool):
        raise TypeError(
            "cyclic_quotient must be an int >= 1, sequence, mapping, or "
            "None, not bool."
        )

    def _nd_get(nd_obj: Any, attr: str, default: Any = None) -> Any:
        """Read `attr` from either a `QuiverNode` object or a mapping spec.

        Args:
            nd_obj (Any): Node metadata object or mapping.
            attr (str): Attribute or key name.
            default (Any, optional): Fallback value. Defaults to `None`.

        Returns:
            Any: Attribute value or `default`.
        """
        if isinstance(nd_obj, Mapping):
            return nd_obj.get(attr, default)
        return getattr(nd_obj, attr, default)

    def _ext_gcd(a_in: int, b_in: int) -> tuple[int, int, int]:
        """Compute `(g, x, y)` satisfying `a_in * x + b_in * y == g >= 0`.

        Args:
            a_in (int): First integer operand.
            b_in (int): Second integer operand.

        Returns:
            tuple[int, int, int]: Triple `(gcd, bezout_x, bezout_y)`.
        """
        old_r, r_cur = a_in, b_in
        old_s, s_cur = 1, 0
        old_t, t_cur = 0, 1
        while r_cur != 0:
            q_div = old_r // r_cur
            old_r, r_cur = r_cur, old_r - q_div * r_cur
            old_s, s_cur = s_cur, old_s - q_div * s_cur
            old_t, t_cur = t_cur, old_t - q_div * t_cur
        if old_r < 0:
            return -old_r, -old_s, -old_t
        return old_r, old_s, old_t

    all_n: dict[int, int] = {}
    node_alg: dict[int, str] = {}
    node_rk: dict[int, int] = {}
    node_n: dict[int, int] = {}
    node_gf: dict[int, str | None] = {}
    d_intr: dict[int, int | None] = {}
    gauge_nodes: list[int] = []
    flavor_map: dict[int, int] = {}

    for u_id in sorted(quiver.graph.nodes()):
        nd = quiver.graph.nodes[u_id].get("data")
        alg_u = str(_nd_get(nd, "algebra", "U"))
        rk_u = int(_nd_get(nd, "rank", 0))
        def_n = (
            (rk_u + 1 if rk_u > 0 else 0)
            if alg_u == "SU"
            else (rk_u if alg_u == "U" else 2 * rk_u)
        )
        n_raw = _nd_get(nd, "N", def_n)
        n_u = int(def_n if n_raw is None else n_raw)
        all_n[u_id] = n_u
        if bool(_nd_get(nd, "is_flavor", False)):
            flavor_map[u_id] = 0
            continue
        gauge_nodes.append(u_id)
        node_alg[u_id] = alg_u
        node_rk[u_id] = rk_u
        node_n[u_id] = n_u
        gf_raw = _nd_get(nd, "global_form", None)
        gf_u = str(gf_raw).strip() if isinstance(gf_raw, str) else None
        node_gf[u_id] = gf_u

        intr_d: int | None = None
        if gf_u is not None:
            gf_up = gf_u.upper()
            if alg_u == "SU":
                if gf_up == "PSU":
                    intr_d = n_u if n_u >= 2 else None
                elif (
                    m_su := re.match(
                        r"^(?:SU\s*/\s*)?Z_?(\d+)$", gf_u, re.IGNORECASE
                    )
                ) is not None:
                    d_parsed = int(m_su.group(1))
                    if d_parsed < 1 or (n_u > 0 and n_u % d_parsed != 0):
                        raise ValueError(
                            f"Invalid cyclic global_form={gf_u!r} on "
                            f"SU({n_u}) gauge node {u_id}."
                        )
                    intr_d = d_parsed if d_parsed >= 2 else None
            elif (
                alg_u == "U"
                and (
                    m_u := re.match(
                        r"^(?:U\s*/\s*)?Z_?(\d+)$", gf_u, re.IGNORECASE
                    )
                )
                is not None
            ):
                d_parsed = int(m_u.group(1))
                if d_parsed < 1:
                    raise ValueError(
                        f"Invalid cyclic global_form={gf_u!r} on "
                        f"U({n_u}) gauge node {u_id}."
                    )
                intr_d = d_parsed if d_parsed >= 2 else None
        d_intr[u_id] = intr_d

    gauge_set = set(gauge_nodes)
    mode = "none"
    q_k = 1
    map_div: dict[int, int] = {}
    seq_div: dict[int, int] = {}

    if cyclic_quotient is None:
        mode = "none"
    elif isinstance(cyclic_quotient, (int, np.integer)):
        q_k = int(cyclic_quotient)
        if q_k < 1:
            raise ValueError(
                f"cyclic_quotient integer order must be >= 1, got {q_k}."
            )
        mode = "none" if q_k == 1 else "overall_int"
    elif isinstance(cyclic_quotient, Mapping):
        mode = "mapping"
        for u_raw, d_raw in cyclic_quotient.items():
            if isinstance(u_raw, bool) or not isinstance(
                u_raw, (int, np.integer)
            ):
                raise TypeError(
                    "cyclic_quotient node key must be an int, "
                    f"got {type(u_raw).__name__}."
                )
            if isinstance(d_raw, bool) or not isinstance(
                d_raw, (int, np.integer)
            ):
                raise TypeError(
                    "cyclic_quotient divisor must be an int >= 1, "
                    f"got {type(d_raw).__name__}."
                )
            u_k = int(u_raw)
            if u_k not in gauge_set:
                raise ValueError(
                    f"cyclic_quotient references non-gauge node {u_raw!r}."
                )
            d_val = int(d_raw)
            if d_val < 1:
                raise ValueError(
                    f"cyclic_quotient divisor for node {u_k} must be >= 1, "
                    f"got {d_val}."
                )
            alg_k = node_alg[u_k]
            n_k = node_n[u_k]
            gf_k = node_gf[u_k]
            if alg_k == "SU":
                if n_k <= 0 or n_k % d_val != 0:
                    raise ValueError(
                        f"cyclic_quotient divisor {d_val} does not divide "
                        f"N={n_k} on SU({n_k}) gauge node {u_k}."
                    )
            elif alg_k in ("SO", "USp") and alg_k not in (
                _DISCONNECTED_ORTHO_FORMS
            ):
                is_pinned_os = gf_k in (
                    "Spin",
                    "O",
                    "O+",
                    "O-",
                    "Pin+",
                    "Pin-",
                ) or (alg_k == "SO" and n_k % 2 == 1)
                if (is_pinned_os and d_val != 1) or (
                    not is_pinned_os and d_val not in (1, 2)
                ):
                    raise ValueError(
                        f"cyclic_quotient divisor {d_val} is inadmissible on "
                        f"{alg_k}({n_k}) gauge node {u_k}."
                    )
            elif alg_k != "U" and d_val != 1:
                raise ValueError(
                    f"cyclic_quotient divisor {d_val} is inadmissible on "
                    f"{alg_k} gauge node {u_k}."
                )
            map_div[u_k] = d_val
    elif isinstance(
        cyclic_quotient, (Sequence, set, frozenset)
    ) and not isinstance(cyclic_quotient, (str, bytes)):
        mode = "sequence"
        for u_raw in cyclic_quotient:
            if isinstance(u_raw, bool) or not isinstance(
                u_raw, (int, np.integer)
            ):
                raise TypeError(
                    "cyclic_quotient sequence entries must be int gauge node "
                    f"IDs, got {type(u_raw).__name__}."
                )
            u_k = int(u_raw)
            if u_k not in gauge_set:
                raise ValueError(
                    f"cyclic_quotient references non-gauge node {u_raw!r}."
                )
            alg_k = node_alg[u_k]
            n_k = node_n[u_k]
            gf_k = node_gf[u_k]
            if alg_k == "SU":
                d_seq = max(1, n_k)
            elif alg_k == "U":
                d_seq = (
                    d_intr[u_k] if d_intr[u_k] is not None else max(1, n_k)
                )
            elif (
                alg_k in ("SO", "USp")
                and alg_k not in _DISCONNECTED_ORTHO_FORMS
                and gf_k not in ("Spin", "O", "O+", "O-", "Pin+", "Pin-")
                and not (alg_k == "SO" and n_k % 2 == 1)
            ):
                d_seq = 2
            else:
                d_seq = 1
            seq_div[u_k] = math.lcm(seq_div.get(u_k, 1), d_seq)
    else:
        raise TypeError(
            "cyclic_quotient must be an int >= 1, sequence, mapping, or "
            f"None, got {type(cyclic_quotient).__name__}."
        )

    if not gauge_nodes:
        return 1, [{}]

    hyperedges = _get_quiver_hyperedges(quiver)
    active_hes: list[dict[str, Any]] = []
    g_adj: dict[int, set[int]] = defaultdict(set)
    for u, v, edata in quiver.graph.edges(data=True):
        if u != v and u in gauge_set and v in gauge_set:
            if all_n.get(u, 0) <= 0 or all_n.get(v, 0) <= 0:
                continue
            w = edata.get("weight", 1)
            if any(
                m_e > 0
                for m_e, _, _ in _unpack_edge_channels(w, u, v, False, False)
            ):
                g_adj[u].add(v)
                g_adj[v].add(u)
    for he in hyperedges:
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        nodes_he = he.get("nodes", ())
        if any(all_n.get(u_a, 0) <= 0 for u_a in nodes_he):
            continue
        active_hes.append(he)
        he_g = [u_a for u_a in nodes_he if u_a in gauge_set]
        for i_a in range(len(he_g)):
            for i_b in range(i_a + 1, len(he_g)):
                if he_g[i_a] != he_g[i_b]:
                    g_adj[he_g[i_a]].add(he_g[i_b])
                    g_adj[he_g[i_b]].add(he_g[i_a])

    comp_of: dict[int, int] = {}
    k_comp: list[int] = []
    k_global = q_k if mode == "overall_int" else 1
    for root_g in gauge_nodes:
        if root_g in comp_of:
            continue
        c_idx = len(k_comp)
        comp_nodes: list[int] = []
        stack_g = [root_g]
        comp_of[root_g] = c_idx
        while stack_g:
            cur_g = stack_g.pop()
            comp_nodes.append(cur_g)
            for nb_g in g_adj.get(cur_g, ()):
                if nb_g not in comp_of:
                    comp_of[nb_g] = c_idx
                    stack_g.append(nb_g)
        kc_val = q_k if mode == "overall_int" else 1
        for u_c in comp_nodes:
            if d_intr[u_c] is not None:
                kc_val = math.lcm(kc_val, int(d_intr[u_c]))
            if u_c in map_div:
                kc_val = math.lcm(kc_val, map_div[u_c])
            if u_c in seq_div:
                kc_val = math.lcm(kc_val, seq_div[u_c])
        k_comp.append(kc_val)
        k_global = math.lcm(k_global, kc_val)

    if k_global <= 1:
        return 1, [dict.fromkeys(gauge_nodes, 0)]

    m_g = len(gauge_nodes)
    col_of = {u: idx for idx, u in enumerate(gauge_nodes)}
    cc_set = set(cc_nodes) if cc_nodes else set()
    mat_rows: list[list[int]] = []

    def _add_mono_congruence(col_idx: int, coeff: int) -> None:
        """Append single-variable congruence `(coeff * r_col) == 0 (mod k)`.

        Args:
            col_idx (int): Column index of the target gauge node.
            coeff (int): Integer multiplier on `r_col`.
        """
        c_mod = int(coeff) % k_global
        if c_mod != 0:
            row = [0] * m_g
            row[col_idx] = c_mod
            mat_rows.append(row)

    for u in gauge_nodes:
        c_u = col_of[u]
        alg_u = node_alg[u]
        rk_u = node_rk[u]
        n_u = node_n[u]
        gf_u = node_gf[u]
        intr_u = d_intr[u]
        kc_u = k_comp[comp_of[u]]

        if rk_u <= 0 or n_u <= 0:
            _add_mono_congruence(c_u, 1)
            continue

        if u in cc_set:
            if alg_u in ("SO", "O") or (
                alg_u in ("U", "SU") and n_u % 2 == 1
            ):
                _add_mono_congruence(c_u, 1)
            else:
                _add_mono_congruence(c_u, 2)

        if alg_u == "U":
            if mode == "mapping" and u in map_div:
                d_eff = map_div[u]
            elif mode == "sequence" and u in seq_div:
                d_eff = seq_div[u]
            elif mode == "overall_int":
                d_eff = math.lcm(q_k, intr_u or 1)
            elif intr_u is not None:
                d_eff = intr_u
            else:
                d_eff = kc_u
            _add_mono_congruence(c_u, d_eff)
        elif alg_u == "SU":
            if mode == "mapping" and u in map_div:
                d_eff = map_div[u]
            elif mode == "sequence" and u in seq_div:
                d_eff = n_u
            elif mode == "overall_int":
                d_eff = math.lcm(intr_u or 1, math.gcd(n_u, q_k))
            elif intr_u is not None:
                d_eff = intr_u
            else:
                d_eff = 1
            _add_mono_congruence(c_u, d_eff)
        elif (
            alg_u in ("SO", "USp")
            and alg_u not in _DISCONNECTED_ORTHO_FORMS
            and gf_u not in ("Spin", "O", "O+", "O-", "Pin+", "Pin-")
            and not (alg_u == "SO" and n_u % 2 == 1)
        ):
            d_eff = (
                map_div[u]
                if (mode == "mapping" and u in map_div)
                else math.gcd(2, kc_u)
            )
            _add_mono_congruence(c_u, d_eff)
        else:
            _add_mono_congruence(c_u, 1)

    for u, v, edata in quiver.graph.edges(data=True):
        if all_n.get(u, 0) <= 0 or all_n.get(v, 0) <= 0:
            continue
        w = edata.get("weight", 1)
        if u == v:
            if u in gauge_set:
                alg_u = node_alg[u]
                n_u = node_n[u]
                c_u = col_of[u]
                for mult, q_self, rep, _ in _unpack_self_loop_channels(
                    w, alg_u
                ):
                    if mult <= 0 or q_self == 0:
                        continue
                    if rep == "determinant":
                        if alg_u in ("U", "SU"):
                            _add_mono_congruence(c_u, int(q_self) * n_u)
                    elif (rep is None and abs(q_self) > 1) or rep in (
                        "fundamental",
                        "antifundamental",
                    ):
                        _add_mono_congruence(c_u, int(q_self))
                    elif rep in ("symmetric", "antisymmetric"):
                        _add_mono_congruence(c_u, 2 * int(q_self))
        elif u in gauge_set and v in gauge_set:
            alg_u = node_alg[u]
            alg_v = node_alg[v]
            c_u = col_of[u]
            c_v = col_of[v]
            both_complex = alg_u in ("U", "SU", "E6") and alg_v in (
                "U",
                "SU",
                "E6",
            )
            for mult, q_u, q_v in _unpack_edge_channels(
                w, u, v, False, False
            ):
                if mult <= 0:
                    continue
                row_diff = [0] * m_g
                row_diff[c_u] = (row_diff[c_u] + int(q_u)) % k_global
                row_diff[c_v] = (row_diff[c_v] - int(q_v)) % k_global
                if any(x != 0 for x in row_diff):
                    mat_rows.append(row_diff)
                if not both_complex:
                    row_sum = [0] * m_g
                    row_sum[c_u] = (row_sum[c_u] + int(q_u)) % k_global
                    row_sum[c_v] = (row_sum[c_v] + int(q_v)) % k_global
                    if any(x != 0 for x in row_sum):
                        mat_rows.append(row_sum)
        else:
            g_node = u if u in gauge_set else v
            f_node = v if u in gauge_set else u
            if g_node in gauge_set and f_node in flavor_map:
                for mult, q_g, _ in _unpack_edge_channels(
                    w, g_node, f_node, False, True
                ):
                    if mult > 0:
                        _add_mono_congruence(col_of[g_node], int(q_g))

    for he in active_hes:
        nodes_he = he.get("nodes", ())
        charges_he = he.get("charges", (1,) * len(nodes_he))
        reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
        row_he = [0] * m_g
        for u_a, q_a, rep_a in zip(
            nodes_he, charges_he, reps_he, strict=False
        ):
            if u_a not in gauge_set:
                continue
            r_norm = _canonicalize_hyperedge_rep(rep_a)
            alg_a = node_alg[u_a]
            n_a = node_n[u_a]
            q_int = int(q_a)
            if r_norm == "fundamental":
                c_a = q_int
            elif r_norm == "antifundamental":
                c_a = -q_int
            elif r_norm in ("symmetric", "antisymmetric"):
                c_a = 2 * q_int
            elif r_norm == "determinant":
                c_a = (n_a * q_int) if alg_a in ("U", "SU") else 0
            else:
                c_a = 0
            row_he[col_of[u_a]] = (row_he[col_of[u_a]] + c_a) % k_global
        if any(x != 0 for x in row_he):
            mat_rows.append(row_he)

    for j_col in range(m_g):
        id_row = [0] * m_g
        id_row[j_col] = k_global
        mat_rows.append(id_row)

    diag_d, w_mat = _integer_smith_normal_form(mat_rows)
    z_ranges: list[range] = []
    for j_col in range(m_g):
        d_j = diag_d[j_col] if j_col < len(diag_d) else k_global
        g_j = math.gcd(k_global, d_j)
        step_j = k_global // g_j
        z_ranges.append(range(0, k_global, step_j))

    if all(len(zr) == 1 for zr in z_ranges):
        return 1, [dict.fromkeys(gauge_nodes, 0)]

    flux_len_map = {
        u: (node_n[u] if node_alg[u] == "SU" else node_rk[u])
        for u in gauge_nodes
    }

    def _build_rep_flux(
        r_tup: tuple[int, ...],
    ) -> dict[int, tuple[int | sp.Rational, ...]]:
        """Construct minimal rational representative flux map for `r_tup`.

        Args:
            r_tup (tuple[int, ...]): Candidate residue vector in `(Z/kZ)^m_g`.

        Returns:
            dict[int, tuple[int | sp.Rational, ...]]: Minimal representative
            flux tuple per gauge node.
        """
        m_rep: dict[int, tuple[int | sp.Rational, ...]] = {}
        for j_idx, u in enumerate(gauge_nodes):
            r_u = r_tup[j_idx]
            f_len = flux_len_map[u]
            if r_u == 0 or f_len <= 0:
                m_rep[u] = (0,) * f_len
                continue
            alg_u = node_alg[u]
            if alg_u == "SU":
                c_neg = (f_len * r_u) // k_global
                m_rep[u] = (sp.Rational(r_u, k_global),) * (
                    f_len - c_neg
                ) + (sp.Rational(r_u - k_global, k_global),) * c_neg
            elif alg_u == "U" and u in cc_set and f_len % 2 == 0:
                half_f = f_len // 2
                m_rep[u] = (sp.Rational(r_u, k_global),) * half_f + (
                    sp.Rational(r_u - k_global, k_global),
                ) * half_f
            else:
                m_rep[u] = (sp.Rational(r_u, k_global),) * f_len
        return m_rep

    def _is_half_integral_delta(r_tup: tuple[int, ...]) -> bool:
        """Verify hyperedge Dirac integrality and `2 * Delta(m) in Z`.

        Args:
            r_tup (tuple[int, ...]): Candidate residue tuple in `(Z/kZ)^m_g`.

        Returns:
            bool: `True` if `r_tup` satisfies exact Dirac quantization and
            half-integral monopole conformal dimension.
        """
        if all(x == 0 for x in r_tup):
            return True
        m_rep = _build_rep_flux(r_tup)
        if active_hes:
            for he in active_hes:
                nodes_he = he.get("nodes", ())
                if not any(
                    u_a in gauge_set and r_tup[col_of[u_a]] != 0
                    for u_a in nodes_he
                ):
                    continue
                charges_he = he.get("charges", (1,) * len(nodes_he))
                reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
                base_sum = sp.Integer(0)
                for u_a, q_a, rep_a in zip(
                    nodes_he, charges_he, reps_he, strict=False
                ):
                    if u_a not in gauge_set:
                        continue
                    nd_a = quiver.graph.nodes[u_a]["data"]
                    m_2x_a = tuple(2 * x for x in m_rep[u_a])
                    w_a = _get_node_rep_weights_2x(
                        m_2x_a, nd_a, rep_a, int(q_a)
                    )
                    w0 = sp.nsimplify(w_a[0], rational=True)
                    base_sum += w0
                    for w_item in w_a[1:]:
                        diff_half = sp.nsimplify(
                            (w_item - w0) / 2, rational=True
                        )
                        if not bool(diff_half.is_integer):
                            return False
                if not bool(
                    sp.nsimplify(base_sum / 2, rational=True).is_integer
                ):
                    return False
        two_delta = sp.nsimplify(
            2 * delta_contribution(quiver, m_rep), rational=True
        )
        return bool(two_delta.is_integer)

    admissible_r: list[tuple[int, ...]] = []
    for z_vec in itertools.product(*z_ranges):
        r_cand = tuple(
            sum(w_mat[i_r][j_c] * z_vec[j_c] for j_c in range(m_g)) % k_global
            for i_r in range(m_g)
        )
        if _is_half_integral_delta(r_cand):
            admissible_r.append(r_cand)

    basis_k0, _ = _get_abelian_matter_kernel(quiver)
    active_k0: list[dict[int, int]] = []
    if basis_k0:
        if not cc_set:
            active_k0 = list(basis_k0)
        else:
            cc_list = sorted(u for u in cc_set if u in gauge_set)
            if not cc_list:
                active_k0 = list(basis_k0)
            else:
                cc_mat = sp.Matrix(
                    [
                        [int(vec.get(u_c, 0)) for vec in basis_k0]
                        for u_c in cc_list
                    ]
                )
                for null_v in cc_mat.nullspace():
                    lcm_d = 1
                    for entry in null_v:
                        lcm_d = math.lcm(lcm_d, int(sp.fraction(entry)[1]))
                    comb_map: dict[int, int] = {}
                    for b_idx, vec in enumerate(basis_k0):
                        mult_b = int(null_v[b_idx] * lcm_d)
                        if mult_b != 0:
                            for u_b, val_b in vec.items():
                                comb_map[u_b] = (
                                    comb_map.get(u_b, 0) + mult_b * int(val_b)
                                )
                    comb_map = {
                        u_b: val_b
                        for u_b, val_b in comb_map.items()
                        if val_b != 0
                    }
                    if comb_map:
                        active_k0.append(comb_map)

    if active_k0:
        k0_supp = {
            u_k for vec in active_k0 for u_k, val_k in vec.items() if val_k != 0
        }
        dec_pivs = [
            u_p
            for u_p in _select_decoupling_nodes_per_component(quiver)
            if u_p in col_of and u_p in k0_supp and u_p not in cc_set
        ]
        dec_piv_set = set(dec_pivs)
        ordered_cols = [col_of[u_p] for u_p in dec_pivs] + [
            c_i
            for c_i in range(m_g)
            if gauge_nodes[c_i] not in dec_piv_set
        ]
        inv_order = [0] * m_g
        for pos_i, orig_c in enumerate(ordered_cols):
            inv_order[orig_c] = pos_i

        howell: dict[int, list[int]] = {}
        for vec in active_k0:
            init_v = [
                int(vec.get(gauge_nodes[orig_c], 0)) % k_global
                for orig_c in ordered_cols
            ]
            if not any(x != 0 for x in init_v):
                continue
            work = [init_v]
            while work:
                v_cur = work.pop()
                for c_pos in range(m_g):
                    vc = v_cur[c_pos] % k_global
                    v_cur[c_pos] = vc
                    if vc == 0:
                        continue
                    if c_pos not in howell:
                        g_h, _al, be = _ext_gcd(k_global, vc)
                        a_pr = k_global // g_h
                        howell[c_pos] = [(be * x) % k_global for x in v_cur]
                        v_cur = [(a_pr * x) % k_global for x in v_cur]
                    else:
                        h_c = howell[c_pos]
                        hc_v = h_c[c_pos]
                        if vc % hc_v == 0:
                            q_h = vc // hc_v
                            v_cur = [
                                (v_cur[j] - q_h * h_c[j]) % k_global
                                for j in range(m_g)
                            ]
                        else:
                            g_h, al, be = _ext_gcd(hc_v, vc)
                            a_pr = hc_v // g_h
                            b_pr = vc // g_h
                            h_upd = [
                                (al * h_c[j] + be * v_cur[j]) % k_global
                                for j in range(m_g)
                            ]
                            v_rem = [
                                (-b_pr * h_c[j] + a_pr * v_cur[j]) % k_global
                                for j in range(m_g)
                            ]
                            howell[c_pos] = h_upd
                            kill_m = k_global // g_h
                            work.append(
                                [(kill_m * x) % k_global for x in h_upd]
                            )
                            v_cur = v_rem

        reduced_set: set[tuple[int, ...]] = set()
        for r_tup in admissible_r:
            r_perm = [r_tup[orig_c] for orig_c in ordered_cols]
            for c_pos in range(m_g):
                if c_pos in howell:
                    h_c = howell[c_pos]
                    q_r = r_perm[c_pos] // h_c[c_pos]
                    if q_r != 0:
                        r_perm = [
                            (r_perm[j] - q_r * h_c[j]) % k_global
                            for j in range(m_g)
                        ]
            r_orig = tuple(r_perm[inv_order[j]] for j in range(m_g))
            reduced_set.add(r_orig)
        canon_reps = list(reduced_set)
    else:
        canon_reps = list(set(admissible_r))

    zero_tup = (0,) * m_g
    if zero_tup not in canon_reps:
        canon_reps.append(zero_tup)

    canon_reps.sort(key=lambda r_t: (0 if r_t == zero_tup else 1, r_t))

    g_red = k_global
    for r_t in canon_reps:
        for val_r in r_t:
            g_red = math.gcd(g_red, val_r)
    if g_red > 1:
        k_out = k_global // g_red
        canon_reps = [
            tuple(val_r // g_red for val_r in r_t) for r_t in canon_reps
        ]
    else:
        k_out = k_global

    return k_out, [
        {gauge_nodes[j]: r_t[j] for j in range(m_g)} for r_t in canon_reps
    ]


def _compute_twisted_abelian_kernel_action(
    quiver,
    basis_vecs: Sequence[dict[int, int]],
    perm_map: dict[int, int],
    cc_nodes: set[int] | frozenset[int],
    cycles: Sequence[Sequence[int]],
    prefer_cycle_idx: int = -1,
    forbid_cc_cycles: bool = True,
) -> tuple[list[int], list[int]]:
    """Compute twisted `gamma`-action and unimodular invariant cycle pivots.

    Evaluates the rational linear operator `P_gamma` induced by `perm_map` (and
    unitary charge-conjugation signs on `cc_nodes`) on the continuous abelian
    matter kernel `k_0 = span(basis_vecs)`, returning the exact integer
    characteristic polynomial `det(I - z * P_gamma)` together with unimodular
    cycle indices spanning the `gamma`-invariant kernel `k_0^gamma`.

    Args:
        quiver (Quiver): The quiver graph representation.
        basis_vecs (Sequence[dict[int, int]]): Basis vectors of `K_0`.
        perm_map (dict[int, int]): Automorphism vertex map `u -> gamma(u)`.
        cc_nodes (set[int] | frozenset[int]): Nodes carrying charge conjugation.
        cycles (Sequence[Sequence[int]]): Disjoint gauge cycles of `gamma`.
        prefer_cycle_idx (int, optional): Preferred cut-vertex cycle index.
            Defaults to `-1`.
        forbid_cc_cycles (bool, optional): Exclude cycles intersecting
            `cc_nodes` from pivot selection. Defaults to `True`.

    Returns:
        tuple[list[int], list[int]]: Pair `(inv_pivot_cycles, det_coeffs)` where
        `inv_pivot_cycles` lists `dim(k_0^gamma)` pivot cycle indices and
        `det_coeffs` gives `[q_0, ..., q_k]` of `det(I - z * P_gamma)`.
    """
    k_dim = len(basis_vecs)
    if k_dim == 0:
        return [], [1]

    u_support = sorted(
        {u for vec in basis_vecs for u, val in vec.items() if val != 0}
    )
    if not u_support:
        return [], [1]

    b_mat = sp.Matrix(
        [[int(vec.get(u, 0)) for u in u_support] for vec in basis_vecs]
    )
    perm_inv = {v: k_u for k_u, v in perm_map.items()}
    img_mat = sp.Matrix(
        [
            [
                (-1 if perm_inv.get(u, u) in cc_nodes else 1)
                * int(vec.get(perm_inv.get(u, u), 0))
                for u in u_support
            ]
            for vec in basis_vecs
        ]
    )
    bt_b = b_mat * b_mat.T
    p_mat = img_mat * b_mat.T * bt_b.inv()
    z_sym = sp.Symbol("_z_k0")
    det_poly = sp.expand((sp.eye(k_dim) - z_sym * p_mat).det())
    det_coeffs = [
        int(
            sp.nsimplify(
                det_poly.subs(z_sym, 0)
                if d_i == 0
                else det_poly.coeff(z_sym, d_i),
                rational=True,
            )
        )
        for d_i in range(k_dim + 1)
    ]

    left_null = (sp.eye(k_dim) - p_mat).T.nullspace()
    if not left_null:
        return [], det_coeffs

    elig_cycles: list[int] = []
    for idx, cyc in enumerate(cycles):
        if not cyc:
            continue
        nd0 = quiver.graph.nodes[cyc[0]]["data"]
        if getattr(nd0, "algebra", "U") != "U":
            continue
        if forbid_cc_cycles and any(u_c in cc_nodes for u_c in cyc):
            continue
        e_diag = 0
        p_par = 0
        for u_c in cyc:
            e_diag += -1 if p_par else 1
            if u_c in cc_nodes:
                p_par ^= 1
        if e_diag == 0:
            continue
        elig_cycles.append(idx)

    if not elig_cycles:
        return [], det_coeffs

    elig_cycles.sort(
        key=lambda c_i: (
            0 if c_i == prefer_cycle_idx else 1,
            len(cycles[c_i]),
            quiver.graph.nodes[cycles[c_i][0]]["data"].rank,
            min(cycles[c_i]),
        )
    )
    u_pos = {u: pos for pos, u in enumerate(u_support)}
    proj_rows: list[list[sp.Rational]] = []
    for c_vec in left_null:
        v_row = c_vec.T * b_mat
        p_row = [
            sp.nsimplify(v_row[0, u_pos[cycles[c_i][0]]], rational=True)
            if cycles[c_i][0] in u_pos
            else sp.Integer(0)
            for c_i in elig_cycles
        ]
        if any(val != 0 for val in p_row):
            proj_rows.append(p_row)

    if not proj_rows:
        return [], det_coeffs

    rref_m, piv_cols = sp.Matrix(proj_rows).rref()
    r_inv = len(piv_cols)
    if r_inv == 0:
        return [], det_coeffs
    r_basis = rref_m[:r_inv, :]
    n_elig = len(elig_cycles)

    chosen_cols: tuple[int, ...] | None = None
    best_fallback: tuple[int, tuple[int, ...]] | None = None
    for comb in itertools.combinations(range(n_elig), r_inv):
        sub_m = r_basis[:, list(comb)]
        det_s = sub_m.det()
        if det_s == 0:
            continue
        norm_m = sub_m.inv() * r_basis
        if all(bool(val.is_integer) for val in norm_m):
            chosen_cols = comb
            break
        denom_prod = 1
        for val in norm_m:
            denom_prod = math.lcm(denom_prod, int(sp.fraction(val)[1]))
        if best_fallback is None or denom_prod < best_fallback[0]:
            best_fallback = (denom_prod, comb)

    if chosen_cols is None:
        chosen_cols = (
            best_fallback[1]
            if best_fallback is not None
            else tuple(int(c) for c in piv_cols)
        )
    return [elig_cycles[c] for c in chosen_cols], det_coeffs
