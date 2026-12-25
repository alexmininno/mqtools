"""Finite-order Lie algebra automorphisms, Kac diagrams, and diagram lifts.

Implements Victor Kac's classification of finite-order automorphisms of simple
Lie algebras via untwisted and twisted affine Kac--Moody labelings
`N = ell * sum_{i=0..m} a_i s_i`, diagram outer and affine automorphism groups,
and the canonical Chevalley lift homomorphism
`rho_hat: Aut(tilde_D_g) -> Aut(g)` together with H-averaging projectors and
fixed-point reductive subalgebra identification.
"""

from __future__ import annotations

import contextlib
import functools
import math
import numbers
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
from networkx.algorithms import isomorphism

from ..analysis import SubgroupList, SymmetryGroup
from .groups import (
    GlobalLieGroup,
    _normalize_semisimple_components,
)
from .properties import (
    dim_of,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    kac_marks,
    rank_of,
    valid_affine_twists,
)
from .representations import Representation
from .root_space import RootSpace


if TYPE_CHECKING:
    from pathlib import Path

    from .anomalies import LiftingObstruction


__all__ = [
    "AffineDiagramHomomorphism",
    "KacAutomorphism",
    "affine_diagram_automorphisms",
    "canonical_automorphism_lift",
    "kac_automorphism",
    "kac_automorphisms",
    "outer_automorphism_group",
]


def _require_int(value: Any, name: str) -> int:
    """Validate that `value` is an integer (rejecting `bool` and `float`).

    Args:
        value (Any): Candidate integer value.
        name (str): Parameter name for error diagnostics.

    Returns:
        int: Coerced Python `int`.

    Raises:
        TypeError: If `value` is a `bool` or non-integral object.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}: {value!r}."
        )
    return int(value)


def _prime_divisors(num: int) -> list[int]:
    """Return distinct prime divisors of a positive integer `num`.

    Args:
        num (int): Positive integer `>= 1`.

    Returns:
        list[int]: Sorted distinct prime factors dividing `num`.
    """
    out: list[int] = []
    rem = int(num)
    if rem <= 1:
        return out
    d = 2
    while d * d <= rem:
        if rem % d == 0:
            out.append(d)
            while rem % d == 0:
                rem //= d
        d += 1 if d == 2 else 2
    if rem > 1:
        out.append(rem)
    return out


def _perm_dict_to_cycles(
    mapping: dict[int, int],
    nodes: Sequence[int],
) -> list[tuple[int, ...]]:
    """Convert a node bijection dictionary into sorted disjoint cycles.

    Args:
        mapping (dict[int, int]): Bijection `node -> image`.
        nodes (Sequence[int]): Ordered domain node indices.

    Returns:
        list[tuple[int, ...]]: Non-trivial disjoint cycles (`len >= 2`).

    Raises:
        ValueError: If `mapping` is not a bijection on `nodes`.
    """
    node_list = [int(n) for n in nodes]
    node_set = set(node_list)
    if set(mapping.keys()) != node_set or set(mapping.values()) != node_set:
        raise ValueError(
            f"Permutation mapping {mapping!r} is not a bijection on nodes "
            f"{node_list!r}."
        )
    visited: set[int] = set()
    cycles: list[tuple[int, ...]] = []
    for start in node_list:
        if start in visited or mapping[start] == start:
            visited.add(start)
            continue
        cur = start
        cyc: list[int] = []
        while cur not in visited:
            visited.add(cur)
            cyc.append(cur)
            cur = mapping[cur]
        if len(cyc) > 1:
            min_pos = min(range(len(cyc)), key=lambda idx: cyc[idx])
            rot = tuple(cyc[min_pos:] + cyc[:min_pos])
            cycles.append(rot)
    cycles.sort()
    return cycles


def _cycles_to_perm_dict(
    cycles: Sequence[Sequence[int]],
    nodes: Sequence[int],
) -> dict[int, int]:
    """Convert disjoint cycle notation into a full node bijection dictionary.

    Args:
        cycles (Sequence[Sequence[int]]): Disjoint cycle tuples.
        nodes (Sequence[int]): Full node domain.

    Returns:
        dict[int, int]: Mapping `{u: sigma(u)}` over all `u in nodes`.

    Raises:
        TypeError: If `cycles` or any cycle element has an invalid type.
        ValueError: If a cycle references a node outside `nodes` or cycles
            are not pairwise disjoint.
    """
    if isinstance(cycles, (str, bytes)) or not isinstance(cycles, Sequence):
        raise TypeError(
            f"Cycles must be a sequence of disjoint integer tuples, got "
            f"{cycles!r}."
        )
    node_set = {int(n) for n in nodes}
    mapping = {int(n): int(n) for n in nodes}
    seen_in_cycles: set[int] = set()
    for cyc in cycles:
        if isinstance(cyc, (str, bytes)) or not isinstance(cyc, Sequence):
            raise TypeError(
                f"Each cycle must be a sequence of integer node indices, got "
                f"{cyc!r}."
            )
        cyc_ints: list[int] = []
        for u in cyc:
            if isinstance(u, bool) or not isinstance(u, numbers.Integral):
                raise TypeError(
                    f"Cycle node indices must be integers, got {u!r} in "
                    f"{cyc!r}."
                )
            u_int = int(u)
            if u_int not in node_set:
                raise ValueError(
                    f"Cycle {tuple(cyc)!r} references node outside domain "
                    f"{list(nodes)!r}."
                )
            if u_int in seen_in_cycles:
                raise ValueError(
                    f"Cycles must be pairwise disjoint; duplicate node "
                    f"{u_int} in {cycles!r}."
                )
            seen_in_cycles.add(u_int)
            cyc_ints.append(u_int)
        if len(cyc_ints) <= 1:
            continue
        for idx, u_int in enumerate(cyc_ints):
            mapping[u_int] = cyc_ints[(idx + 1) % len(cyc_ints)]
    return mapping


def _compose_perm_dicts(
    p1: dict[int, int],
    p2: dict[int, int],
) -> dict[int, int]:
    """Return the composition `(p1 o p2)(u) = p1[p2[u]]`.

    Args:
        p1 (dict[int, int]): Left bijection.
        p2 (dict[int, int]): Right bijection.

    Returns:
        dict[int, int]: Composed bijection dictionary.
    """
    return {u: p1[v] for u, v in p2.items()}


def _invert_perm_dict(p: dict[int, int]) -> dict[int, int]:
    """Return the inverse bijection `p^-1`.

    Args:
        p (dict[int, int]): Node bijection dictionary.

    Returns:
        dict[int, int]: Inverse bijection `{p[u]: u}`.
    """
    return {v: u for u, v in p.items()}


def _perm_dict_order(p: dict[int, int]) -> int:
    """Return the multiplicative order of a finite permutation `p`.

    Args:
        p (dict[int, int]): Node bijection dictionary.

    Returns:
        int: Positive integer order.
    """
    cycles = _perm_dict_to_cycles(p, sorted(p))
    if not cycles:
        return 1
    return math.lcm(*(len(c) for c in cycles))


def _cartan_automorphism_dicts(
    cm: np.ndarray,
    nodes: Sequence[int],
    *,
    component_ids: Sequence[int] | None = None,
    allow_factor_permutations: bool = True,
) -> list[dict[int, int]]:
    """Find all node permutations `pi` preserving `cm[pi, pi] == cm`.

    Args:
        cm (np.ndarray): Square integer Cartan or generalized Cartan matrix.
        nodes (Sequence[int]): Node labels corresponding to rows `0..n-1`.
        component_ids (Sequence[int] | None, optional): Optional component
            tag per row used to forbid cross-factor permutations when
            `allow_factor_permutations=False`. Defaults to None.
        allow_factor_permutations (bool, optional): Whether isomorphic
            connected components may be permuted. Defaults to True.

    Returns:
        list[dict[int, int]]: Sorted list of node bijection dictionaries.
    """
    n = int(cm.shape[0])
    graph = nx.DiGraph()
    for i in range(n):
        comp_tag = (
            0
            if (allow_factor_permutations or component_ids is None)
            else int(component_ids[i])
        )
        graph.add_node(i, diag=int(cm[i, i]), comp=comp_tag)
    for i in range(n):
        for j in range(n):
            if i != j and int(cm[i, j]) != 0:
                graph.add_edge(i, j, w=int(cm[i, j]))

    gm = isomorphism.DiGraphMatcher(
        graph,
        graph,
        node_match=lambda a, b: (
            a["diag"] == b["diag"] and a["comp"] == b["comp"]
        ),
        edge_match=lambda a, b: a["w"] == b["w"],
    )
    raw_maps: list[tuple[tuple[tuple[int, ...], ...], dict[int, int]]] = []
    for iso in gm.isomorphisms_iter():
        d = {int(nodes[i]): int(nodes[iso[i]]) for i in range(n)}
        cyc = tuple(_perm_dict_to_cycles(d, nodes))
        raw_maps.append((cyc, d))
    raw_maps.sort(key=lambda item: (len(item[0]), item[0]))
    return [item[1] for item in raw_maps]


def _identify_connected_cartan(cm: np.ndarray) -> str:
    """Identify the canonical Cartan label of a connected finite Cartan matrix.

    Rank-2 double-bonded diagrams (`so(5) ~= usp(4)`) are standardized to
    `"B2"` and rank-3 connected simply-laced diagrams (`so(6) ~= su(4)`) to
    `"A3"`, matching `mqtools.identify_algebra`.

    Args:
        cm (np.ndarray): Connected finite Cartan matrix (`r x r`).

    Returns:
        str: Canonical simple Lie algebra label (`"A1"`, `"B2"`, `"F4"`, ...).
    """
    r = int(cm.shape[0])
    if r == 1:
        return "A1"
    if np.any(cm == -3):
        return "G2"
    if np.any(cm == -2):
        if r == 2:
            return "B2"
        if r == 4:
            deg1 = [i for i in range(r) if int(np.sum(cm[i] < 0)) == 1]
            if all(
                not np.any(cm[i] == -2) and not np.any(cm[:, i] == -2)
                for i in deg1
            ):
                return "F4"
        # Convention A[i, j] = 2(alpha_i, alpha_j)/(alpha_j, alpha_j):
        # cm[i, j] == -2 means (alpha_i, alpha_i) = 2 * (alpha_j, alpha_j),
        # so node i is LONG and node j is SHORT.
        # In B_r (r >= 3), the unique short root sits at a leaf (deg(j) == 1);
        # in C_r (r >= 3), the unique long root sits at a leaf (deg(i) == 1).
        for i in range(r):
            for j in range(r):
                if int(cm[i, j]) == -2:
                    deg_short = int(np.sum(cm[j] < 0))
                    return f"B{r}" if deg_short == 1 else f"C{r}"
    max_deg = max(int(np.sum(cm[i] < 0)) for i in range(r))
    if max_deg <= 2:
        return f"A{r}"
    det = int(round(float(np.linalg.det(cm))))
    if det == 4:
        return f"D{r}"
    if r in (6, 7, 8) and det == 9 - r:
        return f"E{r}"
    return f"A{r}"


def _format_reductive_factors(
    semisimple_factors: Sequence[str],
    u1_rank: int,
) -> tuple[str, str]:
    """Format semisimple and abelian factors into canonical `mqtools` strings.

    Args:
        semisimple_factors (Sequence[str]): Simple Cartan component labels.
        u1_rank (int): Number of abelian `u(1)` summands.

    Returns:
        tuple[str, str]: Tuple `(full_reductive_str, semisimple_only_str)`
        where trivial components evaluate to `"0"`.
    """
    ss_sorted = sorted(str(f) for f in semisimple_factors if f)
    ss_str = " + ".join(ss_sorted) if ss_sorted else "0"
    all_parts = list(ss_sorted) + ["U1"] * int(u1_rank)
    full_str = " + ".join(all_parts) if all_parts else "0"
    return full_str, ss_str


@functools.lru_cache(maxsize=64)
def _cached_kac_diagram_data(
    algebra: str,
    twist: int,
    slansky: bool,
) -> tuple[
    np.ndarray,
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
    tuple[tuple[tuple[int, ...], int], ...],
]:
    """Precompute affine Cartan, Kac marks, and `g^[0]`/`g^[1]` root weights.

    Args:
        algebra (str): Canonical simple Cartan label (`"A2"`, `"E6"`, ...).
        twist (int): Diagram twist order `1`, `2`, or `3`.
        slansky (bool): Slansky numbering flag.

    Returns:
        tuple: `(tilde_A, marks, g0_pos_roots, g0_perm, g1_k_vecs_with_mult)`.
    """
    rs = RootSpace(algebra, slansky=slansky)
    tilde_a = rs.affine_cartan_matrix(twist=twist)
    marks = rs.kac_marks(twist=twist, dual=False, include_affine=True)

    if twist == 1:
        pos = tuple(
            tuple(int(x) for x in r) for r in rs.get_positive_roots_simple()
        )
        perm = tuple(range(rs.rank))
        return tilde_a, marks, pos, perm, ()

    m_sub = tilde_a[1:, 1:]
    m_rk = int(m_sub.shape[0])
    g0_name = _identify_connected_cartan(m_sub)
    rs0 = RootSpace(g0_name, slansky=False)

    # Match rows/cols of rs0.cartan_matrix to m_sub: m_sub[perm, perm] == A_rs0
    g_src = nx.DiGraph()
    g_dst = nx.DiGraph()
    for i in range(m_rk):
        g_src.add_node(i)
        g_dst.add_node(i)
    for i in range(m_rk):
        for j in range(m_rk):
            if i != j and int(rs0.cartan_matrix[i, j]) != 0:
                g_src.add_edge(i, j, w=int(rs0.cartan_matrix[i, j]))
            if i != j and int(m_sub[i, j]) != 0:
                g_dst.add_edge(i, j, w=int(m_sub[i, j]))
    gm = isomorphism.DiGraphMatcher(
        g_src, g_dst, edge_match=lambda a, b: a["w"] == b["w"]
    )
    iso = next(gm.isomorphisms_iter())
    perm = tuple(int(iso[i]) for i in range(m_rk))

    pos0 = tuple(
        tuple(int(x) for x in r) for r in rs0.get_positive_roots_simple()
    )

    # Highest weight of g^[1] as an irreducible g^[0]-module:
    # psi = sum_{i=1..m} a_i alpha_i (since a_0 = 1 across all twisted families)
    psi_alpha = np.array([marks[1 + perm[i]] for i in range(m_rk)], dtype=int)
    psi_dynkin = tuple(int(x) for x in (psi_alpha @ rs0.cartan_matrix))
    rep1 = Representation(rs0, psi_dynkin)
    inv_a0 = np.linalg.inv(rs0.cartan_matrix.astype(float))
    psi_dyn_arr = np.array(psi_dynkin, dtype=float)

    g1_items: list[tuple[tuple[int, ...], int]] = []
    for w_dyn, mult in rep1.weights.items():
        w_arr = np.array(w_dyn, dtype=float)
        # w = -psi + sum_i k_i alpha_i => (w + psi)_dyn = k @ A_rs0
        k_vec = np.rint((w_arr + psi_dyn_arr) @ inv_a0).astype(int)
        g1_items.append((tuple(int(x) for x in k_vec), int(mult)))

    return tilde_a, marks, pos0, perm, tuple(g1_items)


def _fixed_subalgebra_from_kac(
    algebra: str,
    twist: int,
    kac_labels: Sequence[int],
    slansky: bool,
) -> tuple[str, str, int]:
    """Compute the fixed-point reductive subalgebra `g^sigma` from Kac labels.

    Deleting every node `i` with `s_i > 0` from `tilde_A^(ell)` leaves the
    semisimple Dynkin diagram of `[g^sigma, g^sigma]`, and the abelian center
    dimension equals `m - |{i : s_i == 0}|` where `m = len(kac_labels) - 1`.

    Args:
        algebra (str): Canonical simple Cartan label.
        twist (int): Twist order `1`, `2`, or `3`.
        kac_labels (Sequence[int]): Non-negative Kac integers `(s_0, ..., s_m)`.
        slansky (bool): Slansky numbering flag.

    Returns:
        tuple[str, str, int]: `(fixed_subalgebra, fixed_semisimple_part,
        fixed_u1_rank)`.
    """
    tilde_a, _, _, _, _ = _cached_kac_diagram_data(algebra, twist, slansky)
    m = len(kac_labels) - 1
    zero_nodes = [i for i, val in enumerate(kac_labels) if int(val) == 0]
    u1_rank = m - len(zero_nodes)
    if not zero_nodes:
        full_str, ss_str = _format_reductive_factors([], u1_rank)
        return full_str, ss_str, u1_rank

    sub_cm = tilde_a[np.ix_(zero_nodes, zero_nodes)]
    graph = nx.Graph()
    graph.add_nodes_from(range(len(zero_nodes)))
    for i in range(len(zero_nodes)):
        for j in range(i + 1, len(zero_nodes)):
            if int(sub_cm[i, j]) != 0 or int(sub_cm[j, i]) != 0:
                graph.add_edge(i, j)

    factors: list[str] = []
    for comp in nx.connected_components(graph):
        idxs = sorted(comp)
        comp_cm = sub_cm[np.ix_(idxs, idxs)]
        factors.append(_identify_connected_cartan(comp_cm))

    full_str, ss_str = _format_reductive_factors(factors, u1_rank)
    return full_str, ss_str, u1_rank


def _grading_dimensions_from_kac(
    algebra: str,
    twist: int,
    order: int,
    kac_labels: Sequence[int],
    slansky: bool,
) -> tuple[int, ...]:
    """Compute the Z_N eigenspace dimensions `(dim g_0, ..., dim g_{N-1})`.

    Args:
        algebra (str): Canonical simple Cartan label.
        twist (int): Twist order `1`, `2`, or `3`.
        order (int): Automorphism period `N = ell * sum_i a_i s_i`.
        kac_labels (Sequence[int]): Non-negative Kac integers `(s_0, ..., s_m)`.
        slansky (bool): Slansky numbering flag.

    Returns:
        tuple[int, ...]: Dimensions `(d_0, d_1, ..., d_{N-1})` summing to
        `dim_of(algebra)`.
    """
    _, _, pos0, perm, g1_items = _cached_kac_diagram_data(
        algebra, twist, slansky
    )
    dims = [0] * int(order)
    m = len(perm)
    s_rs0 = [int(kac_labels[1 + perm[i]]) for i in range(m)]

    # Cartan of g^[0] sits in degree 0
    dims[0] += m
    for rt in pos0:
        deg = sum(rt[i] * s_rs0[i] for i in range(m)) % order
        dims[deg] += 1
        dims[(-deg) % order] += 1

    if twist >= 2:
        s0 = int(kac_labels[0])
        for k_vec, mult in g1_items:
            deg1 = (s0 + sum(k_vec[i] * s_rs0[i] for i in range(m))) % order
            dims[deg1] += mult
            if twist == 3:
                dims[(-deg1) % order] += mult

    return tuple(dims)


@dataclass(frozen=True)
class KacAutomorphism:
    """Finite-order automorphism of a simple Lie algebra in Kac coordinates.

    Represents a homomorphism `Z_N -> Aut(g)` parameterized by an affine
    diagram twist `twist in {1, 2, 3}` and non-negative integer Kac labels
    `kac_labels = (s_0, s_1, ..., s_m)` satisfying
    `order == twist * sum_{i=0..m} a_i s_i`.

    Attributes:
        algebra (str): Canonical simple Cartan identifier (`"A2"`, `"E6"`).
        order (int): Cyclic period `N = twist * sum_i a_i s_i`.
        effective_order (int): Exact adjoint order `N / gcd(s_0, ..., s_m)` of
            the image automorphism in `Aut(g)`.
        twist (int): Outer diagram twist order `1` (inner), `2`, or `3`.
        kac_labels (tuple[int, ...]): Non-negative Kac integers
            `(s_0, s_1, ..., s_m)` ordered with `s_0` on the affine node.
        slansky (bool): Whether finite simple roots follow Slansky numbering.
    """

    algebra: str
    order: int
    effective_order: int
    twist: int
    kac_labels: tuple[int, ...]
    slansky: bool = False

    def __post_init__(self) -> None:
        """Canonicalize `algebra` and validate Kac diagram invariants.

        Raises:
            TypeError: If integer parameters or Kac label entries are booleans
                or non-integral objects, or if `kac_labels` is not a sequence.
            ValueError: If `algebra` is non-simple, `twist` is unsupported, or
                `order`/`effective_order` mismatch `kac_labels` and Kac marks.
        """
        tw = _require_int(self.twist, "twist")
        ord_v = _require_int(self.order, "order")
        eff_v = _require_int(self.effective_order, "effective_order")
        use_sl = bool(self.slansky)

        alg_c, _, _ = _split_twisted_simple_spec(self.algebra, tw, use_sl)
        allowed = valid_affine_twists(alg_c)
        if tw not in allowed:
            raise ValueError(
                f"Twist {tw} is invalid for {alg_c}; valid twists are "
                f"{allowed}."
            )
        if isinstance(self.kac_labels, (str, bytes)) or not isinstance(
            self.kac_labels, Sequence
        ):
            raise TypeError(
                f"kac_labels must be a sequence of integers, got "
                f"{self.kac_labels!r}."
            )
        s_tup = tuple(
            _require_int(x, "kac_labels entry") for x in self.kac_labels
        )
        marks = kac_marks(
            alg_c,
            twist=tw,
            dual=False,
            include_affine=True,
            slansky=use_sl,
        )
        if len(s_tup) != len(marks):
            raise ValueError(
                f"Kac label tuple {s_tup!r} must have length {len(marks)} for "
                f"{alg_c}^({tw}), got {len(s_tup)}."
            )
        if any(x < 0 for x in s_tup):
            raise ValueError(
                f"Kac labels must be non-negative integers, got {s_tup!r}."
            )
        weighted = sum(a_i * s_i for a_i, s_i in zip(marks, s_tup, strict=True))
        if weighted < 1:
            raise ValueError("Kac labels cannot be identically zero.")
        expected_ord = tw * weighted
        if ord_v != expected_ord:
            raise ValueError(
                f"KacAutomorphism order={ord_v} does not match "
                f"twist * sum(a_i * s_i) = {expected_ord}."
            )
        expected_eff = expected_ord // math.gcd(*s_tup)
        if eff_v != expected_eff:
            raise ValueError(
                f"KacAutomorphism effective_order={eff_v} does not match "
                f"order // gcd(kac_labels) = {expected_eff}."
            )

        object.__setattr__(self, "algebra", alg_c)
        object.__setattr__(self, "order", ord_v)
        object.__setattr__(self, "effective_order", eff_v)
        object.__setattr__(self, "twist", tw)
        object.__setattr__(self, "kac_labels", s_tup)
        object.__setattr__(self, "slansky", use_sl)

    @property
    def is_inner(self) -> bool:
        """Check whether the automorphism lies in `Inn(g)` (`twist == 1`).

        Returns:
            bool: True if `self.twist == 1`, False otherwise.
        """
        return self.twist == 1

    @property
    def is_outer(self) -> bool:
        """Check whether the automorphism projects non-trivially to `Out(g)`.

        Returns:
            bool: True if `self.twist > 1`, False otherwise.
        """
        return self.twist > 1

    @property
    def is_faithful(self) -> bool:
        """Check whether `Z_N -> Aut(g)` is injective (`gcd(kac_labels) == 1`).

        Returns:
            bool: True if `self.effective_order == self.order`.
        """
        return self.effective_order == self.order

    @property
    def fixed_subalgebra(self) -> str:
        """Return the reductive fixed-point subalgebra `g^sigma`.

        Returns:
            str: Canonical Cartan direct-sum string (e.g. `"D4 + U1 + U1"`,
            `"F4"`, `"B2"`).
        """
        full_str, _, _ = _fixed_subalgebra_from_kac(
            self.algebra, self.twist, self.kac_labels, self.slansky
        )
        return full_str

    @property
    def fixed_semisimple_part(self) -> str:
        """Return the derived semisimple subalgebra `[g^sigma, g^sigma]`.

        Returns:
            str: Canonical semisimple Cartan string, or `"0"` when `g^sigma`
            is purely abelian.
        """
        _, ss_str, _ = _fixed_subalgebra_from_kac(
            self.algebra, self.twist, self.kac_labels, self.slansky
        )
        return ss_str

    @property
    def fixed_u1_rank(self) -> int:
        """Return the abelian center dimension `dim z(g^sigma)`.

        Returns:
            int: Number of `u(1)` factors in `g^sigma`.
        """
        _, _, u1_rk = _fixed_subalgebra_from_kac(
            self.algebra, self.twist, self.kac_labels, self.slansky
        )
        return u1_rk

    @property
    def grading_dimensions(self) -> tuple[int, ...]:
        """Return the Z_N-grading dimensions `(dim g_0, ..., dim g_{N-1})`.

        Returns:
            tuple[int, ...]: Eigenspace dimensions for eigenvalues
            `exp(2 pi i k / N)` (`k = 0, ..., N - 1`).
        """
        return _grading_dimensions_from_kac(
            self.algebra,
            self.twist,
            self.order,
            self.kac_labels,
            self.slansky,
        )

    @property
    def active_nodes(self) -> tuple[int, ...]:
        """Return affine diagram node indices `i` with `kac_labels[i] > 0`.

        Returns:
            tuple[int, ...]: Sorted indices of deleted/active Kac nodes.
        """
        return tuple(i for i, val in enumerate(self.kac_labels) if val > 0)

    @property
    def zero_nodes(self) -> tuple[int, ...]:
        """Return affine diagram node indices `i` with `kac_labels[i] == 0`.

        Returns:
            tuple[int, ...]: Sorted indices of surviving zero-label Kac nodes.
        """
        return tuple(i for i, val in enumerate(self.kac_labels) if val == 0)

    @property
    def coweight(self) -> tuple[int, ...] | None:
        """Return the finite coweight `(s_1, ..., s_r)` for inner morphisms.

        Returns:
            tuple[int, ...] | None: Fundamental-coweight coefficients
            `sum_{i=1..r} s_i omega_i^v` when `self.twist == 1`, or `None` for
            outer automorphisms (`self.twist > 1`).
        """
        if self.twist != 1:
            return None
        return self.kac_labels[1:]

    def in_bourbaki(self) -> KacAutomorphism:
        """Return an equivalent `KacAutomorphism` in Bourbaki node ordering.

        Returns:
            KacAutomorphism: Instance with `slansky=False`.
        """
        if not self.slansky:
            return self
        if self.twist != 1:
            return KacAutomorphism(
                algebra=self.algebra,
                order=self.order,
                effective_order=self.effective_order,
                twist=self.twist,
                kac_labels=self.kac_labels,
                slansky=False,
            )
        fin = tuple(
            int(x)
            for x in dynkin_slansky_to_bourbaki(
                self.algebra, self.kac_labels[1:]
            )
        )
        return KacAutomorphism(
            algebra=self.algebra,
            order=self.order,
            effective_order=self.effective_order,
            twist=self.twist,
            kac_labels=(self.kac_labels[0], *fin),
            slansky=False,
        )

    def in_slansky(self) -> KacAutomorphism:
        """Return an equivalent `KacAutomorphism` in Slansky node ordering.

        Returns:
            KacAutomorphism: Instance with `slansky=True`.
        """
        if self.slansky:
            return self
        if self.twist != 1:
            return KacAutomorphism(
                algebra=self.algebra,
                order=self.order,
                effective_order=self.effective_order,
                twist=self.twist,
                kac_labels=self.kac_labels,
                slansky=True,
            )
        fin = tuple(
            int(x)
            for x in dynkin_bourbaki_to_slansky(
                self.algebra, self.kac_labels[1:]
            )
        )
        return KacAutomorphism(
            algebra=self.algebra,
            order=self.order,
            effective_order=self.effective_order,
            twist=self.twist,
            kac_labels=(self.kac_labels[0], *fin),
            slansky=True,
        )

    def _bourbaki_key(
        self,
    ) -> tuple[str, int, int, int, tuple[int, ...]]:
        """Return canonical Bourbaki identity tuple for equality and hashing.

        Returns:
            tuple[str, int, int, int, tuple[int, ...]]: Normalized tuple
            `(algebra, order, effective_order, twist, kac_labels)`.
        """
        b = self.in_bourbaki()
        return (
            b.algebra,
            b.order,
            b.effective_order,
            b.twist,
            b.kac_labels,
        )

    def __eq__(self, other: object) -> bool:
        """Compare two `KacAutomorphism` instances in Bourbaki coordinates.

        Args:
            other (object): Object to compare against.

        Returns:
            bool: True if `other` represents the same Kac automorphism.
        """
        if not isinstance(other, KacAutomorphism):
            return NotImplemented
        return self._bourbaki_key() == other._bourbaki_key()

    def __hash__(self) -> int:
        """Hash this `KacAutomorphism` in canonical Bourbaki coordinates.

        Returns:
            int: Hash value independent of `self.slansky`.
        """
        return hash(self._bourbaki_key())

    def lifting_obstruction(
        self,
        global_group: GlobalLieGroup | str | RootSpace | None = None,
        *,
        order: int | None = None,
        warn: bool = True,
    ) -> LiftingObstruction:
        """Compute the Stiefel--Whitney lifting obstruction for `self`.

        Args:
            global_group (GlobalLieGroup | str | RootSpace | None, optional):
                Target global Lie group `G = G_sc / Z_quot`. When `None`,
                defaults to `adjoint_group(self.algebra)`. Defaults to None.
            order (int | None, optional): Optional explicit cyclic period
                divisible by `self.order`. Defaults to None.
            warn (bool, optional): Emit `MqtoolsWarning` diagnostics when
                enabled. Defaults to `True`.

        Returns:
            LiftingObstruction: Cohomological obstruction record.
        """
        from .anomalies import lifting_obstruction

        return lifting_obstruction(
            self,
            global_group=global_group,
            order=order,
            warn=warn,
        )

    def plot_dynkin(self, **kwargs: Any) -> Any:
        """Plot the affine Kac diagram decorated with `self.kac_labels`.

        Nodes with positive Kac labels `s_i > 0` can be highlighted or deleted
        by forwarding `plot_dynkin` keyword arguments.

        Args:
            **kwargs (Any): Keyword arguments forwarded to
                `mqtools.plot_dynkin`.

        Returns:
            Figure | None: Matplotlib `Figure` when `return_fig=True`, else
            `None`.
        """
        from .plotting import plot_dynkin

        return plot_dynkin(self, **kwargs)

    def summary(self) -> str:
        """Return a multi-line text summary of `KacAutomorphism`.

        Returns:
            str: Formatted ASCII summary of Kac labels, order, twist, and fixed
            subalgebra.
        """
        kind = "inner" if self.is_inner else f"outer (twist={self.twist})"
        lines = [
            f"KacAutomorphism({self.algebra}^({self.twist}))",
            f"  Order / effective : {self.order} / {self.effective_order} "
            f"({kind})",
            f"  Kac labels        : {self.kac_labels} (slansky={self.slansky})",
            f"  Fixed subalgebra  : {self.fixed_subalgebra}",
            f"  Grading dims      : {self.grading_dimensions}",
        ]
        return "\n".join(lines)

    def _repr_latex_(self) -> str:
        """Return inline LaTeX summary of `KacAutomorphism` for Jupyter.

        Returns:
            str: LaTeX math string summarizing Kac labels and `g^sigma`.
        """
        lbls = ", ".join(str(x) for x in self.kac_labels)
        return (
            rf"$\sigma \in \mathrm{{Aut}}(\text{{{self.algebra}}}),\ "
            rf"\text{{diagram}} = \text{{{self.algebra}}}^{{({self.twist})}},\ "
            rf"N = {self.order},\ \mathbf{{s}} = ({lbls}),\ "
            rf"\mathfrak{{g}}^\sigma = \text{{{self.fixed_subalgebra}}}$"
        )

    def _repr_html_(self) -> str:
        """Return HTML diagnostic table of `KacAutomorphism` for Jupyter.

        Returns:
            str: HTML table string.
        """
        kind = "inner" if self.is_inner else f"outer (twist {self.twist})"
        return (
            "<div style='margin:4px 0'>"
            f"<strong>KacAutomorphism({self.algebra}^({self.twist}))</strong>"
            "<table style='border-collapse:collapse;margin-top:4px'>"
            "<tr><td style='padding:2px 8px'><strong>Order</strong></td>"
            f"<td style='padding:2px 8px'>{self.order} "
            f"(effective {self.effective_order}, {kind})</td></tr>"
            "<tr><td style='padding:2px 8px'><strong>Kac labels</strong></td>"
            f"<td style='padding:2px 8px'>{self.kac_labels}</td></tr>"
            "<tr><td style='padding:2px 8px'><strong>Fixed subalgebra"
            "</strong></td>"
            f"<td style='padding:2px 8px'>{self.fixed_subalgebra}</td></tr>"
            "<tr><td style='padding:2px 8px'><strong>Grading dimensions"
            "</strong></td>"
            f"<td style='padding:2px 8px'>{self.grading_dimensions}</td></tr>"
            "</table></div>"
        )

    def save(
        self,
        path: str | Path,
        format: str | None = None,
        **kwargs: Any,
    ) -> Path:
        """Save this `KacAutomorphism` to disk (`.mqdb`, `.json`, or `.pkl`).

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from mqtools.io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)


def _simple_inner_diagram_dicts(
    algebra: str,
    slansky: bool = False,
) -> list[dict[int, int]]:
    """Return the inner subgroup `Omega(g) <= Aut(tilde_D_g)` on `0..r`.

    `Omega(g)` is normal in `Aut(tilde_D_g)`, acts simply transitively on the
    minuscule affine nodes `{i : a_i == 1}`, and is canonically isomorphic to
    the universal-cover center `Z(G_sc) ~= P^v / Q^v` via `omega |->
    [omega_{omega(0)}^v]`.

    Args:
        algebra (str): Canonical simple Cartan label (`"A2"`, `"D5"`, `"E6"`).
        slansky (bool, optional): Slansky numbering flag. Defaults to False.

    Returns:
        list[dict[int, int]]: Permutation dictionaries on `0..r`.
    """
    rs = RootSpace(algebra, slansky=slansky)
    r = rs.rank
    nodes = list(range(r + 1))
    fam = algebra[0]

    if fam == "A":
        n_mod = r + 1
        dicts = [{i: (i + k) % n_mod for i in nodes} for k in range(n_mod)]
        dicts.sort(
            key=lambda d: (
                len(_perm_dict_to_cycles(d, nodes)),
                _perm_dict_to_cycles(d, nodes),
            )
        )
        return dicts

    if fam == "D" and r >= 3:
        # Bourbaki and Slansky coincide on D_r (leaves 0, 1 and r-1, r)
        id_map = {i: i for i in nodes}
        vec_map = dict(id_map)
        vec_map[0], vec_map[1] = 1, 0
        vec_map[r - 1], vec_map[r] = r, r - 1

        if r % 2 == 1:
            gen_map = dict(id_map)
            gen_map[0] = r - 1
            gen_map[r - 1] = 1
            gen_map[1] = r
            gen_map[r] = 0
            for j in range(2, r - 1):
                gen_map[j] = r - j
            gen_inv = _invert_perm_dict(gen_map)
            dicts = [id_map, vec_map, gen_map, gen_inv]
        else:
            sp_s = dict(id_map)
            sp_s[0], sp_s[r - 1] = r - 1, 0
            sp_s[1], sp_s[r] = r, 1
            sp_c = dict(id_map)
            sp_c[0], sp_c[r] = r, 0
            sp_c[1], sp_c[r - 1] = r - 1, 1
            for j in range(2, r - 1):
                sp_s[j] = r - j
                sp_c[j] = r - j
            dicts = [id_map, vec_map, sp_s, sp_c]

        dicts.sort(
            key=lambda d: (
                len(_perm_dict_to_cycles(d, nodes)),
                _perm_dict_to_cycles(d, nodes),
            )
        )
        return dicts

    tilde_a = rs.affine_cartan_matrix(twist=1)
    all_dicts = _cartan_automorphism_dicts(tilde_a, nodes)
    if algebra == "E6":
        return [d for d in all_dicts if _perm_dict_order(d) in (1, 3)]
    return all_dicts


def outer_automorphism_group(
    algebra: str | RootSpace,
    *,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
) -> SymmetryGroup:
    """Return the finite Dynkin diagram automorphism group `Out(g)`.

    Acts on 1-based finite simple-root node indices `[1, ..., R]` matching
    `plot_dynkin(..., affine=False)`. Semisimple direct sums (`"A2 + A2"`,
    `"D2"`, `"SO(4)"`) include permutations of isomorphic simple factors when
    `allow_factor_permutations=True`.

    Args:
        algebra (str | RootSpace): Simple or semisimple Lie algebra
            specification.
        allow_factor_permutations (bool, optional): If True, allow diagram
            symmetries that permute isomorphic simple ideals. Defaults to True.
        slansky (bool | None, optional): Slansky node numbering convention.
            Inherits `algebra.slansky` when `algebra` is a `RootSpace`, else
            defaults to False. Defaults to None.

    Returns:
        SymmetryGroup: Finite group `Out(g) ~= Aut(g) / Inn(g)` in disjoint
        cycle notation over `[1, ..., R]`.
    """
    canon, comps, use_slansky = _normalize_semisimple_components(
        algebra, slansky=slansky
    )
    rs = RootSpace(canon, slansky=use_slansky)
    nodes = list(range(1, rs.rank + 1))
    comp_ids: list[int] = []
    for idx, comp in enumerate(comps):
        comp_ids.extend([idx] * rank_of(comp))
    dicts = _cartan_automorphism_dicts(
        rs.cartan_matrix,
        nodes,
        component_ids=comp_ids,
        allow_factor_permutations=allow_factor_permutations,
    )
    cycles = [_perm_dict_to_cycles(d, nodes) for d in dicts]
    sg_out = SymmetryGroup(cycles, nodes=nodes)
    sg_out._algebra = canon
    sg_out._slansky = use_slansky
    return sg_out


def affine_diagram_automorphisms(
    algebra: str | RootSpace,
    *,
    twist: int | None = None,
    inner_only: bool = False,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
) -> SymmetryGroup:
    """Return the automorphism group `Aut(tilde_D_g)` of an affine diagram.

    For a simple Lie algebra with `twist=1` (or twisted `twist in {2, 3}`),
    nodes are 0-based `[0, 1, ..., m]` where `0` is the affine extension node
    and `1..m` are the finite nodes. For a semisimple Lie algebra (`twist=1`),
    nodes are 0-based `[0, ..., sum_p (r_p + 1) - 1]` formed by concatenating
    each simple factor's `(r_p + 1)`-node untwisted affine diagram.

    Args:
        algebra (str | RootSpace): Simple or semisimple Lie algebra
            specification (optionally carrying `"^(1)"`, `"^(2)"`, `"^(3)"`).
        twist (int | None, optional): Diagram twist order `1`, `2`, or `3`.
            Defaults to `1` (or parsed `"^(ell)"` suffix).
        inner_only (bool, optional): If True, return the normal subgroup
            `Omega(g) ~= Z(G_sc)` of diagram automorphisms lifting to
            `Inn(g)` (requires `twist == 1`). Defaults to False.
        allow_factor_permutations (bool, optional): If True, allow symmetries
            exchanging isomorphic simple factors of a semisimple algebra.
            Ignored when `inner_only=True` since factor permutations are outer.
            Defaults to True.
        slansky (bool | None, optional): Slansky numbering flag. Defaults to
            None.

    Returns:
        SymmetryGroup: Diagram automorphism group in disjoint cycle notation.

    Raises:
        ValueError: If `twist > 1` is requested on a non-simple algebra or with
            `inner_only=True`.
    """
    parsed_twist: int | None = None
    raw_alg: str | RootSpace = algebra
    if isinstance(algebra, str):
        m_tw = re.match(r"^(.+?)\^\(\s*(\d+)\s*\)\s*$", algebra.strip())
        if m_tw:
            raw_alg = m_tw.group(1).strip()
            parsed_twist = int(m_tw.group(2))

    if twist is not None:
        twist = _require_int(twist, "twist")
    if (
        twist is not None
        and parsed_twist is not None
        and twist != parsed_twist
    ):
        raise ValueError(
            f"Conflicting twist={twist} and suffix '^({parsed_twist})' in "
            f"{algebra!r}."
        )
    eff_twist = (
        int(twist)
        if twist is not None
        else (parsed_twist if parsed_twist is not None else 1)
    )

    _, comps, use_slansky = _normalize_semisimple_components(
        raw_alg, slansky=slansky
    )
    if eff_twist != 1:
        if len(comps) != 1:
            raise ValueError(
                "Twisted affine diagram automorphisms (twist > 1) are defined "
                f"only for simple Lie algebras, got {raw_alg!r}."
            )
        if inner_only:
            raise ValueError(
                "inner_only=True requires twist=1 because twisted affine "
                "diagrams encode outer automorphisms."
            )
        rs_tw = RootSpace(comps[0], slansky=use_slansky)
        tilde_tw = rs_tw.affine_cartan_matrix(twist=eff_twist)
        nodes_tw = list(range(int(tilde_tw.shape[0])))
        dicts_tw = _cartan_automorphism_dicts(tilde_tw, nodes_tw)
        sg_tw = SymmetryGroup(
            [_perm_dict_to_cycles(d, nodes_tw) for d in dicts_tw],
            nodes=nodes_tw,
        )
        sg_tw._slansky = use_slansky
        sg_tw._algebra = " + ".join(comps)
        return sg_tw

    if inner_only:
        factor_dicts: list[list[dict[int, int]]] = []
        offset = 0
        all_nodes: list[int] = []
        for comp in comps:
            r_c = rank_of(comp)
            loc_dicts = _simple_inner_diagram_dicts(comp, slansky=use_slansky)
            shifted = [
                {offset + k: offset + v for k, v in d.items()}
                for d in loc_dicts
            ]
            factor_dicts.append(shifted)
            all_nodes.extend(range(offset, offset + r_c + 1))
            offset += r_c + 1

        import itertools

        prod_cycles: list[list[tuple[int, ...]]] = []
        for combo in itertools.product(*factor_dicts):
            merged: dict[int, int] = {}
            for part in combo:
                merged.update(part)
            prod_cycles.append(_perm_dict_to_cycles(merged, all_nodes))
        prod_cycles.sort(key=lambda cyc: (len(cyc), cyc))
        sg_in = SymmetryGroup(prod_cycles, nodes=all_nodes)
        sg_in._slansky = use_slansky
        sg_in._algebra = " + ".join(comps)
        return sg_in

    blocks: list[np.ndarray] = []
    comp_ids: list[int] = []
    for idx, comp in enumerate(comps):
        rs_c = RootSpace(comp, slansky=use_slansky)
        blk = rs_c.affine_cartan_matrix(twist=1)
        blocks.append(blk)
        comp_ids.extend([idx] * int(blk.shape[0]))

    total_n = sum(int(b.shape[0]) for b in blocks)
    big_cm = np.zeros((total_n, total_n), dtype=int)
    pos = 0
    for blk in blocks:
        sz = int(blk.shape[0])
        big_cm[pos : pos + sz, pos : pos + sz] = blk
        pos += sz

    nodes = list(range(total_n))
    dicts = _cartan_automorphism_dicts(
        big_cm,
        nodes,
        component_ids=comp_ids,
        allow_factor_permutations=allow_factor_permutations,
    )
    sg_all = SymmetryGroup(
        [_perm_dict_to_cycles(d, nodes) for d in dicts],
        nodes=nodes,
    )
    sg_all._slansky = use_slansky
    sg_all._algebra = " + ".join(comps)
    return sg_all


def _solve_weighted_sum(
    weights: Sequence[int],
    target: int,
) -> list[tuple[int, ...]]:
    """Enumerate all non-negative integer tuples `s` with `weights . s = M`.

    Args:
        weights (Sequence[int]): Positive integer Kac marks `(a_0, ..., a_m)`.
        target (int): Non-negative integer sum `M`.

    Returns:
        list[tuple[int, ...]]: All non-negative integer solution tuples.
    """
    m_len = len(weights)
    results: list[tuple[int, ...]] = []
    prefix: list[int] = []

    def _backtrack(idx: int, rem: int) -> None:
        """Recursively assign Kac label `s_{idx}` using remaining sum `rem`.

        Args:
            idx (int): Current node position in `weights`.
            rem (int): Remaining non-negative weighted target.
        """
        if idx == m_len - 1:
            w_last = int(weights[idx])
            if rem % w_last == 0:
                results.append((*prefix, rem // w_last))
            return
        w_cur = int(weights[idx])
        max_val = rem // w_cur
        for val in range(max_val + 1):
            prefix.append(val)
            _backtrack(idx + 1, rem - val * w_cur)
            prefix.pop()

    _backtrack(0, int(target))
    return results


def _split_twisted_simple_spec(
    algebra: str | RootSpace,
    twist: int | None,
    slansky: bool | None,
) -> tuple[str, int | None, bool]:
    """Parse an optional `^(ell)` suffix on a simple algebra specification.

    Args:
        algebra (str | RootSpace): Algebra identifier (`"E6"`, `"E6^(2)"`,
            `"D4^(3)"`, `"SU(5)^(2)"`) or `RootSpace`.
        twist (int | None): Explicit twist parameter, if supplied.
        slansky (bool | None): Explicit Slansky flag, if supplied.

    Returns:
        tuple[str, int | None, bool]: Canonical simple Cartan label, resolved
        twist (or `None`), and boolean `slansky` flag.

    Raises:
        ValueError: If `algebra` is non-simple or if an inline `^(ell)` suffix
            conflicts with `twist`.
    """
    if twist is not None:
        twist = _require_int(twist, "twist")
    inline_tw: int | None = None
    raw_alg: str | RootSpace = algebra
    if isinstance(algebra, str):
        m_tw = re.match(r"^(.+?)\^\(\s*(\d+)\s*\)\s*$", algebra.strip())
        if m_tw:
            raw_alg = m_tw.group(1).strip()
            inline_tw = int(m_tw.group(2))
            if twist is not None and twist != inline_tw:
                raise ValueError(
                    f"Inline twist ^({inline_tw}) in {algebra!r} conflicts "
                    f"with explicit twist={twist}."
                )
    eff_tw = inline_tw if twist is None else twist
    use_slansky = (
        bool(getattr(raw_alg, "slansky", False))
        if slansky is None
        else bool(slansky)
    )
    canon, comps, use_slansky = _normalize_semisimple_components(
        raw_alg, slansky=use_slansky
    )
    if len(comps) != 1:
        raise ValueError(
            "Kac diagram classification applies to simple Lie algebras; got "
            f"non-simple {canon!r}."
        )
    return comps[0], eff_tw, use_slansky


def kac_automorphism(
    algebra: str | RootSpace,
    kac_labels: Sequence[int],
    *,
    twist: int | None = None,
    slansky: bool | None = None,
) -> KacAutomorphism:
    """Construct a `KacAutomorphism` from its Kac label tuple.

    Top-level factory validating `kac_labels = (s_0, ..., s_m)` against the
    affine Kac marks `(a_0, ..., a_m)` of `g^(ell)` and computing its exact
    period `N = ell * sum_{i=0..m} a_i s_i` and adjoint effective order
    `N / gcd(s_0, ..., s_m)` without requiring container-class imports.

    Args:
        algebra (str | RootSpace): Simple Lie algebra or twisted affine string
            (`"E6"`, `"E6^(2)"`, `"D4^(3)"`, `"SU(5)^(2)"`) or `RootSpace`.
        kac_labels (Sequence[int]): Non-negative integer Kac labels
            `(s_0, s_1, ..., s_m)` with `s_0` on the affine node.
        twist (int | None, optional): Outer diagram twist `ell in {1, 2, 3}`.
            When `None`, inferred from an `"^(ell)"` suffix on `algebra` if
            present, else `1`. Defaults to None.
        slansky (bool | None, optional): Slansky numbering flag for untwisted
            `ell = 1` finite roots. Defaults to None.

    Returns:
        KacAutomorphism: Validated finite-order Kac automorphism descriptor.

    Raises:
        ValueError: If `algebra` is non-simple, `twist` is invalid, or
            `kac_labels` has invalid length, negative entries, or all zeros.
    """
    alg, parsed_tw, use_slansky = _split_twisted_simple_spec(
        algebra, twist, slansky
    )
    ell = 1 if parsed_tw is None else parsed_tw
    allowed = valid_affine_twists(alg)
    if ell not in allowed:
        raise ValueError(
            f"Twist {ell} is invalid for {alg}; valid twists are {allowed}."
        )
    marks = kac_marks(
        alg,
        twist=ell,
        dual=False,
        include_affine=True,
        slansky=use_slansky,
    )
    if isinstance(kac_labels, (str, bytes)) or not isinstance(
        kac_labels, Sequence
    ):
        raise TypeError(
            f"kac_labels must be a sequence of integers, got {kac_labels!r}."
        )
    s_tup = tuple(_require_int(x, "kac_labels entry") for x in kac_labels)
    if len(s_tup) != len(marks):
        raise ValueError(
            f"Kac label tuple {s_tup!r} must have length {len(marks)} for "
            f"{alg}^({ell}), got {len(s_tup)}."
        )
    if any(x < 0 for x in s_tup):
        raise ValueError(
            f"Kac labels must be non-negative integers, got {s_tup!r}."
        )
    weighted = sum(a_i * s_i for a_i, s_i in zip(marks, s_tup, strict=True))
    if weighted < 1:
        raise ValueError("Kac labels cannot be identically zero.")
    n_ord = ell * weighted
    eff_ord = n_ord // math.gcd(*s_tup)
    return KacAutomorphism(
        algebra=alg,
        order=n_ord,
        effective_order=eff_ord,
        twist=ell,
        kac_labels=s_tup,
        slansky=use_slansky,
    )


def kac_automorphisms(
    algebra: str | RootSpace,
    order: int,
    *,
    twist: int | None = None,
    faithful_only: bool = True,
    adjoint_faithful: bool = False,
    include_outer: bool = True,
    conjugacy: str | GlobalLieGroup = "aut",
    slansky: bool | None = None,
) -> list[KacAutomorphism]:
    """Classify finite-order automorphisms of a simple algebra by Kac labels.

    Enumerates non-negative integer tuples `s = (s_0, ..., s_m)` satisfying
    `order == ell * sum_{i=0..m} a_i s_i` on the affine Kac--Moody diagram
    `X_r^(ell)` (`ell = twist in {1, 2, 3}`), deduplicated according to the
    requested conjugacy relation:

    - `"aut"`: Conjugacy classes in the full automorphism group `Aut(g)`
      (orbits of `s` under `Aut(X_r^(ell))`).
    - `"inn"`: Conjugacy classes in `Inn(g) = G_adj` (orbits of `s` under the
      inner diagram subgroup `Omega(g) ~= Z(G_sc)` for `ell = 1`, and under
      `Aut(X_r^(ell))` within the canonical pinned Kac outer coset for
      `ell > 1`).
    - `"none"`: All raw Kac label tuples without diagram-symmetry quotienting.
    - `GlobalLieGroup` (or global group string such as `"SO(10)"`, `"PSU(3)"`,
      `"SU(3)"`): Inner homomorphisms `Z_order -> G = G_sc / Z_quot` up to
      `G`-conjugacy (filters `ell = 1` tuples to `[sum_{i=1..r} s_i omega_i^v]
      in Z_quot` and quotients by `{omega in Omega(g) : z_omega in Z_quot}`).

    Args:
        algebra (str | RootSpace): Simple Lie algebra specification (`"A2"`,
            `"D4"`, `"E6"`, `"E6^(2)"`, `"SO(10)"`, etc.).
        order (int): Positive cyclic period `N >= 1`.
        twist (int | None, optional): Restrict to a single twist `ell in
            {1, 2, 3}`. When `None`, enumerates `twist = 1` and (if
            `include_outer=True`) all valid outer twists `ell > 1` dividing
            `order` (unless an inline `"^(ell)"` suffix is present on
            `algebra`). Defaults to None.
        faithful_only (bool, optional): When `conjugacy` is `"aut"`, `"inn"`,
            or `"none"`, retains tuples whose image in `Aut(g)` has exact order
            `order` (`gcd(s_0, ..., s_m) == 1`). When `conjugacy` is a
            `GlobalLieGroup`, retains homomorphisms `Z_order -> G` whose image
            in `G = G_sc / Z_quot` has exact order `order` (including central
            and non-adjoint elements of order `order` in `G`). If False,
            includes all homomorphisms `Z_order -> Aut(g)` (or `Z_order -> G`).
            Defaults to True.
        adjoint_faithful (bool, optional): If True, enforces exact order
            `order` in the adjoint group `Aut(g)` (`gcd(s_0, ..., s_m) == 1`)
            even when `conjugacy` is a `GlobalLieGroup`. Defaults to False.
        include_outer (bool, optional): Whether outer twists `ell in {2, 3}`
            are included when `twist is None`. Ignored when `conjugacy` is a
            connected `GlobalLieGroup`. Defaults to True.
        conjugacy (str | GlobalLieGroup, optional): `"aut"`, `"inn"`, `"none"`,
            a `GlobalLieGroup` instance, or a global Lie group name string.
            Defaults to `"aut"`.
        slansky (bool | None, optional): Slansky numbering flag. Defaults to
            None.

    Returns:
        list[KacAutomorphism]: Canonical `KacAutomorphism` representatives.

    Raises:
        TypeError: If `order` or `twist` is a boolean or non-integral value.
        ValueError: If `order < 1`, `algebra` is not simple, `twist` is invalid
            for `algebra`, or `conjugacy` does not match `algebra`.
    """
    n_ord = _require_int(order, "order")
    if n_ord < 1:
        raise ValueError(f"Automorphism order must be >= 1, got {order!r}.")

    alg, twist, use_slansky = _split_twisted_simple_spec(
        algebra, twist, slansky
    )

    global_grp: GlobalLieGroup | None = None
    conj_mode: str
    if isinstance(conjugacy, GlobalLieGroup):
        global_grp = conjugacy
        conj_mode = "group"
    elif isinstance(conjugacy, str):
        low = conjugacy.strip().lower()
        if low in {"aut", "inn", "none"}:
            conj_mode = low
        else:
            global_grp = GlobalLieGroup(conjugacy, slansky=use_slansky)
            conj_mode = "group"
    else:
        raise ValueError(f"Unsupported conjugacy specification: {conjugacy!r}.")

    if global_grp is not None:
        if global_grp.algebra != alg:
            raise ValueError(
                f"GlobalLieGroup {global_grp.name!r} (algebra "
                f"{global_grp.algebra!r}) does not match {alg!r}."
            )
        if global_grp.slansky != use_slansky:
            global_grp = GlobalLieGroup(global_grp, slansky=use_slansky)

    allowed_twists = valid_affine_twists(alg)
    if twist is not None:
        tw = _require_int(twist, "twist")
        if tw not in allowed_twists:
            raise ValueError(
                f"Twist {tw} is invalid for {alg}; valid twists are "
                f"{allowed_twists}."
            )
        if global_grp is not None and tw != 1:
            raise ValueError(
                f"Connected GlobalLieGroup conjugacy ({global_grp.name!r}) "
                "supports only inner automorphisms (twist=1)."
            )
        twists_to_run = [tw] if n_ord % tw == 0 else []
    elif global_grp is not None or not include_outer:
        twists_to_run = [1]
    else:
        twists_to_run = [tw for tw in allowed_twists if n_ord % tw == 0]

    out_list: list[KacAutomorphism] = []
    for ell in twists_to_run:
        m_sum = n_ord // ell
        marks = kac_marks(
            alg,
            twist=ell,
            dual=False,
            include_affine=True,
            slansky=use_slansky,
        )
        raw_tuples = _solve_weighted_sum(marks, m_sum)

        nodes_aff = list(range(len(marks)))
        if conj_mode == "group":
            assert global_grp is not None
            cnt = global_grp.universal_cover_center
            q_set = set(global_grp.quotient_subgroup)
            adm_tuples: list[tuple[int, ...]] = []
            for s_tup in raw_tuples:
                if cnt.project_coweight(s_tup[1:]) not in q_set:
                    continue
                g_div = math.gcd(*s_tup)
                if adjoint_faithful:
                    if g_div != 1:
                        continue
                elif faithful_only and g_div > 1:
                    drops_order = any(
                        cnt.project_coweight(
                            tuple(val // p for val in s_tup[1:])
                        )
                        in q_set
                        for p in _prime_divisors(g_div)
                    )
                    if drops_order:
                        continue
                adm_tuples.append(s_tup)
            if not adm_tuples:
                continue
            omega_dicts = _simple_inner_diagram_dicts(alg, slansky=use_slansky)
            omega_g: list[dict[int, int]] = []
            for d in omega_dicts:
                img0 = d[0]
                if img0 == 0:
                    z_omega = cnt.identity
                else:
                    cw = tuple(
                        1 if j == img0 - 1 else 0 for j in range(cnt.rank)
                    )
                    z_omega = cnt.project_coweight(cw)
                if z_omega in q_set:
                    omega_g.append(d)
            reps = _quotient_kac_orbits(adm_tuples, omega_g, nodes_aff)
        else:
            req_adj = faithful_only or adjoint_faithful
            filtered = [
                s_tup
                for s_tup in raw_tuples
                if not req_adj or (n_ord // math.gcd(*s_tup)) == n_ord
            ]
            if not filtered:
                continue
            if conj_mode == "none":
                reps = list(filtered)
            elif conj_mode == "inn" and ell == 1:
                omega_dicts = _simple_inner_diagram_dicts(
                    alg, slansky=use_slansky
                )
                reps = _quotient_kac_orbits(filtered, omega_dicts, nodes_aff)
            else:
                sym_grp = affine_diagram_automorphisms(
                    alg, twist=ell, inner_only=False, slansky=use_slansky
                )
                sym_dicts = sym_grp.to_dicts(nodes_aff)
                reps = _quotient_kac_orbits(filtered, sym_dicts, nodes_aff)

        # Order canonically: decreasing s_0, then decreasing s_1..s_m
        reps.sort(reverse=True)
        for s_tup in reps:
            eff_ord = n_ord // math.gcd(*s_tup)
            out_list.append(
                KacAutomorphism(
                    algebra=alg,
                    order=n_ord,
                    effective_order=eff_ord,
                    twist=ell,
                    kac_labels=s_tup,
                    slansky=use_slansky,
                )
            )

    return out_list


def _quotient_kac_orbits(
    tuples: Sequence[tuple[int, ...]],
    perm_dicts: Sequence[dict[int, int]],
    nodes: Sequence[int],
) -> list[tuple[int, ...]]:
    """Select the lexicographically maximal element of each diagram orbit.

    Maximizing `(s_0, s_1, ..., s_m)` prioritizes placing weight on the affine
    root `s_0` first (so the trivial class selects `(N, 0, ..., 0)`), and
    breaks ties toward lower-index simple roots `s_1, s_2, ...`.

    Args:
        tuples (Sequence[tuple[int, ...]]): Candidate Kac label tuples.
        perm_dicts (Sequence[dict[int, int]]): Diagram permutation group.
        nodes (Sequence[int]): Node indices `0..m`.

    Returns:
        list[tuple[int, ...]]: Deduplicated canonical orbit representatives.
    """
    seen: set[tuple[int, ...]] = set()
    reps: list[tuple[int, ...]] = []
    for s_tup in tuples:
        if s_tup in seen:
            continue
        orbit: set[tuple[int, ...]] = set()
        for d in perm_dicts:
            # Permuting nodes by d moves label at i to d[i]: s'[d[i]] = s[i]
            perm_s = [0] * len(nodes)
            for i in nodes:
                perm_s[d[i]] = s_tup[i]
            orbit.add(tuple(perm_s))
        seen.update(orbit)
        reps.append(max(orbit))
    return reps


@functools.lru_cache(maxsize=64)
def _build_simple_chevalley_data(
    algebra: str,
    slansky: bool,
) -> tuple[
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[tuple[int, ...], np.ndarray],
]:
    """Construct exact integer Chevalley structure constants and diagram lifts.

    Builds a Carter--Chevalley basis `{H_1, ..., H_r} U {E_beta : beta in Phi}`
    of `algebra` using height-lexicographic extraspecial pairs (`N_{e1, f1} =
    p_1 + 1`), together with the exact integer monomial matrix `rho_hat(gamma)`
    for every `gamma in Aut(tilde_D_g)`.

    Args:
        algebra (str): Canonical simple Cartan label.
        slansky (bool): Slansky numbering flag.

    Returns:
        tuple: `(dim, rank, idx_c, idx_a, idx_b, vals, perm_to_int_matrix)`
        where `(idx_c, idx_a, idx_b, vals)` encode non-zero Lie brackets
        `[B_a, B_b] = sum_c C_{c,a,b} B_c`, and `perm_to_int_matrix[perm_tup]`
        is the exact `dim x dim` integer matrix of `rho_hat(gamma)`.

    Raises:
        RuntimeError: If no global sign `c in {1, -1}` closes the Chevalley
            diagram lift recursion.
    """
    rs = RootSpace(algebra, slansky=slansky)
    r_rk = rs.rank
    a_mat = rs.cartan_matrix
    d_vec = rs.D_int
    s_sym = a_mat @ np.diag(d_vec)

    def _bil(u: tuple[int, ...], v: tuple[int, ...]) -> int:
        """Compute the symmetrized integer Killing-scaled root pairing.

        Args:
            u (tuple[int, ...]): First root in simple-root coordinates.
            v (tuple[int, ...]): Second root in simple-root coordinates.

        Returns:
            int: Integer inner product `u^T A diag(D) v`.
        """
        return int(np.array(u, dtype=int) @ s_sym @ np.array(v, dtype=int))

    pos = sorted(
        (tuple(int(x) for x in rt) for rt in rs.get_positive_roots_simple()),
        key=lambda rt: (sum(rt), rt),
    )
    pos_idx = {rt: idx for idx, rt in enumerate(pos)}
    neg = [tuple(-x for x in rt) for rt in pos]
    all_roots = set(pos) | set(neg)

    n_struct: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    extraspecial: dict[
        tuple[int, ...], tuple[tuple[int, ...], tuple[int, ...]]
    ] = {}

    def _get_n(u: tuple[int, ...], v: tuple[int, ...]) -> int:
        """Return the Carter--Chevalley structure constant `N_{u, v}`.

        Args:
            u (tuple[int, ...]): Left root vector label.
            v (tuple[int, ...]): Right root vector label.

        Returns:
            int: Exact integer `N_{u, v}` (`0` when `u + v` is not a root).
        """
        if u not in all_roots or v not in all_roots:
            return 0
        c_rt = tuple(u[k] + v[k] for k in range(r_rk))
        if c_rt not in all_roots:
            return 0
        if (u, v) in n_struct:
            return n_struct[(u, v)]
        mc_rt = tuple(-x for x in c_rt)
        if (u in pos_idx) == (mc_rt in pos_idx):
            return (-n_struct[(u, mc_rt)] * _bil(c_rt, c_rt)) // _bil(v, v)
        return (n_struct[(v, mc_rt)] * _bil(c_rt, c_rt)) // _bil(u, u)

    for s_rt in pos:
        if sum(s_rt) <= 1:
            continue
        pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for e_rt in pos:
            f_rt = tuple(s_rt[k] - e_rt[k] for k in range(r_rk))
            if f_rt in pos_idx and pos_idx[e_rt] < pos_idx[f_rt]:
                pairs.append((e_rt, f_rt))
        e1, f1 = min(pairs, key=lambda pair: pos_idx[pair[0]])
        extraspecial[s_rt] = (e1, f1)

        p1 = 0
        while tuple(f1[k] - (p1 + 1) * e1[k] for k in range(r_rk)) in all_roots:
            p1 += 1
        me1 = tuple(-x for x in e1)
        mf1 = tuple(-x for x in f1)
        n_struct[(e1, f1)] = p1 + 1
        n_struct[(f1, e1)] = -(p1 + 1)
        n_struct[(me1, mf1)] = -(p1 + 1)
        n_struct[(mf1, me1)] = p1 + 1

        for e2, f2 in pairs:
            if (e2, f2) == (e1, f1):
                continue
            me2 = tuple(-x for x in e2)
            mf2 = tuple(-x for x in f2)
            f1_minus_e2 = tuple(f1[k] - e2[k] for k in range(r_rk))
            e1_minus_e2 = tuple(e1[k] - e2[k] for k in range(r_rk))
            t1 = _get_n(f1, me2) * _get_n(e1, f1_minus_e2)
            t2 = _get_n(e1, me2) * _get_n(f1, e1_minus_e2)
            val = (-(t1 - t2) * _bil(s_rt, s_rt)) // ((p1 + 1) * _bil(f2, f2))
            n_struct[(e2, f2)] = val
            n_struct[(f2, e2)] = -val
            n_struct[(me2, mf2)] = -val
            n_struct[(mf2, me2)] = val

    dim = r_rk + 2 * len(pos)
    root_list = pos + neg
    root_col = {rt: r_rk + idx for idx, rt in enumerate(root_list)}

    list_c: list[int] = []
    list_a: list[int] = []
    list_b: list[int] = []
    list_v: list[float] = []

    for i in range(r_rk):
        for rt in root_list:
            # [H_i, E_rt] = <rt, alpha_i^v> E_rt = sum_k rt_k A[k, i] E_rt
            val = sum(rt[k] * int(a_mat[k, i]) for k in range(r_rk))
            if val != 0:
                col_r = root_col[rt]
                list_c.append(col_r)
                list_a.append(i)
                list_b.append(col_r)
                list_v.append(float(val))
                list_c.append(col_r)
                list_a.append(col_r)
                list_b.append(i)
                list_v.append(float(-val))

    for rt in pos:
        mrt = tuple(-x for x in rt)
        d_rt = _bil(rt, rt) // 2
        col_p = root_col[rt]
        col_m = root_col[mrt]
        for k in range(r_rk):
            coeff = (rt[k] * int(d_vec[k])) // d_rt
            if coeff != 0:
                list_c.append(k)
                list_a.append(col_p)
                list_b.append(col_m)
                list_v.append(float(coeff))
                list_c.append(k)
                list_a.append(col_m)
                list_b.append(col_p)
                list_v.append(float(-coeff))

    for rt_a in root_list:
        col_a = root_col[rt_a]
        for rt_b in root_list:
            val = _get_n(rt_a, rt_b)
            if val != 0:
                rt_c = tuple(rt_a[k] + rt_b[k] for k in range(r_rk))
                list_c.append(root_col[rt_c])
                list_a.append(col_a)
                list_b.append(root_col[rt_b])
                list_v.append(float(val))

    tilde_a = rs.affine_cartan_matrix(twist=1)
    nodes_aff = list(range(r_rk + 1))
    perm_dicts = _cartan_automorphism_dicts(tilde_a, nodes_aff)

    theta = pos[-1]
    d_theta = _bil(theta, theta) // 2
    comarks_fin = [(theta[k] * int(d_vec[k])) // d_theta for k in range(r_rk)]
    aff_roots = [tuple(-x for x in theta)] + [
        tuple(1 if j == i else 0 for j in range(r_rk)) for i in range(r_rk)
    ]

    perm_mats: dict[tuple[int, ...], np.ndarray] = {}
    for p_dict in perm_dicts:
        perm_tup = tuple(p_dict[i] for i in range(r_rk + 1))
        l_mat = np.column_stack(
            [
                np.array(aff_roots[perm_tup[i]], dtype=int)
                for i in range(1, r_rk + 1)
            ]
        )
        chosen_eta: dict[tuple[int, ...], int] | None = None
        for c_sign in (1, -1):
            eta: dict[tuple[int, ...], int] = {}
            for i in range(1, r_rk + 1):
                sr = aff_roots[i]
                eta[sr] = c_sign
                eta[tuple(-x for x in sr)] = c_sign
            ok = True
            for s_rt in pos:
                if sum(s_rt) <= 1:
                    continue
                e1, f1 = extraspecial[s_rt]
                le1 = tuple(int(x) for x in (l_mat @ np.array(e1, dtype=int)))
                lf1 = tuple(int(x) for x in (l_mat @ np.array(f1, dtype=int)))
                num = eta[e1] * eta[f1] * _get_n(le1, lf1)
                den = n_struct[(e1, f1)]
                if num % den != 0 or abs(num // den) != 1:
                    ok = False
                    break
                eta[s_rt] = num // den
                eta[tuple(-x for x in s_rt)] = eta[s_rt]
            if ok and eta[aff_roots[0]] == c_sign:
                chosen_eta = eta
                break

        if chosen_eta is None:
            raise RuntimeError(
                f"Failed to lift diagram permutation {perm_tup} on {algebra}."
            )

        mat = np.zeros((dim, dim), dtype=int)
        for i in range(1, r_rk + 1):
            gi = perm_tup[i]
            if gi >= 1:
                mat[gi - 1, i - 1] = 1
            else:
                for k in range(r_rk):
                    mat[k, i - 1] = -comarks_fin[k]
        for rt in root_list:
            l_rt = tuple(int(x) for x in (l_mat @ np.array(rt, dtype=int)))
            mat[root_col[l_rt], root_col[rt]] = chosen_eta[rt]
        perm_mats[perm_tup] = mat

    return (
        dim,
        r_rk,
        np.array(list_c, dtype=int),
        np.array(list_a, dtype=int),
        np.array(list_b, dtype=int),
        np.array(list_v, dtype=float),
        perm_mats,
    )


def _identify_simple_root_system(
    rank_p: int,
    n_roots: int,
    sq_lengths: Sequence[float],
) -> str:
    """Identify a simple complex Lie algebra from rank, root count, and lengths.

    Args:
        rank_p (int): Rank of the connected root component.
        n_roots (int): Total number of non-zero roots (`|Phi| = 2 |Phi^+|`).
        sq_lengths (Sequence[float]): Positive Killing squared lengths
            `|(alpha, alpha)_K|` of all roots in the component.

    Returns:
        str: Canonical simple Cartan label (`"A1"`, `"B2"`, `"F4"`, ...).

    Raises:
        RuntimeError: If `(rank_p, n_roots, sq_lengths)` matches no simple
            Cartan--Killing root system.
    """
    min_l = min(sq_lengths)
    max_l = max(sq_lengths)
    ratio = round(max_l / min_l)
    if ratio == 3 and rank_p == 2 and n_roots == 12:
        return "G2"
    if ratio == 2:
        if rank_p == 2 and n_roots == 8:
            return "B2"
        n_long = sum(
            1 for val in sq_lengths if abs(val - max_l) < abs(val - min_l)
        )
        if rank_p == 4 and n_roots == 48 and n_long == 24:
            return "F4"
        n_short = n_roots - n_long
        return f"B{rank_p}" if n_long > n_short else f"C{rank_p}"
    if n_roots == rank_p * (rank_p + 1):
        return f"A{rank_p}"
    if rank_p >= 4 and n_roots == 2 * rank_p * (rank_p - 1):
        return f"D{rank_p}"
    if rank_p == 6 and n_roots == 72:
        return "E6"
    if rank_p == 7 and n_roots == 126:
        return "E7"
    if rank_p == 8 and n_roots == 240:
        return "E8"
    raise RuntimeError(
        f"Unidentified simple root component (rank={rank_p}, "
        f"n_roots={n_roots}, length_ratio={ratio})."
    )


def _identify_projected_subalgebra(
    dim_total: int,
    idx_c: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    vals: np.ndarray,
    proj: np.ndarray,
    full_components: Sequence[str],
) -> str:
    """Identify the reductive fixed-point Lie subalgebra `f = Im(proj)`.

    Splits `f = z(f) + [f, f]` via the nullspace and Killing range of the
    restricted Lie bracket, extracts a regular abelian Cartan subalgebra `h` of
    `[f, f]`, and partitions the complexified root covectors into connected
    orthogonal components under the inverse Killing metric `K_h^-1`.

    Args:
        dim_total (int): Ambient Lie algebra dimension `D`.
        idx_c (np.ndarray): Output indices of non-zero ambient brackets.
        idx_a (np.ndarray): Left input indices of non-zero ambient brackets.
        idx_b (np.ndarray): Right input indices of non-zero ambient brackets.
        vals (np.ndarray): Structure coefficients of non-zero ambient brackets.
        proj (np.ndarray): Idempotent `D x D` projector `P_H`.
        full_components (Sequence[str]): Ambient simple components (returned
            immediately when `rank(proj) == dim_total`).

    Returns:
        str: Canonical reductive Cartan string (e.g. `"D4 + U1 + U1"`, `"F4"`,
        `"B2 + B2"`, `"0"`).

    Raises:
        RuntimeError: If no regular Cartan subalgebra is isolated in `[f, f]`.
    """
    d_sub = int(round(float(np.trace(proj))))
    if d_sub == 0:
        return "0"
    if d_sub == dim_total:
        return " + ".join(sorted(full_components))

    u_svd, _, _ = np.linalg.svd(proj, full_matrices=False)
    q_bas = u_svd[:, :d_sub]

    # Fast sparse-to-subspace contraction C_sub[p, q, m]
    qc = vals[:, None] * q_bas[idx_c, :]
    t_ab = np.zeros((dim_total * dim_total, d_sub), dtype=float)
    np.add.at(t_ab, idx_a * dim_total + idx_b, qc)
    # t_qm[q, b, p] = sum_a Q[a, q] * T[a, b, p]
    t_bp = (q_bas.T @ t_ab.reshape(dim_total, dim_total * d_sub)).reshape(
        d_sub, dim_total, d_sub
    )
    c_sub = np.einsum("bm,qbp->pqm", q_bas, t_bp, optimize=True)

    # Abelian center z(f) = {x : ad_x == 0}; non-zero Chevalley structure
    # singular values are O(1), so 1e-6 isolates exact null vectors from
    # float64 SVD roundoff (~1e-15).
    s_cent = np.linalg.svd(
        c_sub.reshape(d_sub * d_sub, d_sub), compute_uv=False
    )
    u1_rank = int(np.sum(s_cent < 1e-6))
    if u1_rank == d_sub:
        return " + ".join(["U1"] * u1_rank)

    # Derived semisimple ideal s = [f, f] = Im(K)
    k_mat = np.einsum("pqr,rmp->qm", c_sub, c_sub)
    u_k, _, _ = np.linalg.svd(k_mat, full_matrices=False)
    ds = d_sub - u1_rank
    s_bas = u_k[:, :ds]
    c_ss = np.einsum(
        "ap,bq,cm,abc->pqm", s_bas, s_bas, s_bas, c_sub, optimize=True
    )
    k_ss = s_bas.T @ k_mat @ s_bas

    h_bas: np.ndarray | None = None
    ad_h: list[np.ndarray] = []
    evals = np.empty(0, dtype=complex)
    evecs = np.empty((ds, 0), dtype=complex)

    # Deterministically sample irrational trigonometric directions in [f, f]
    # without mutating global RNG state until x_reg is regular semisimple, so
    # ker(ad_{x_reg}) (singular values < 1e-6) spans an abelian Cartan
    # subalgebra h (|[h, h]| <= 1e-5) with non-degenerate Killing metric K_h.
    for seed in range(1, 32):
        x_reg = np.sin(np.arange(1, ds + 1, dtype=float) * (seed * 1.37 + 0.41))
        ad_x = np.einsum("q,pqm->pm", x_reg, c_ss)
        _, sx, vhx = np.linalg.svd(ad_x, full_matrices=False)
        r_cand = int(np.sum(sx < 1e-6))
        if r_cand == 0:
            continue
        h_cand = vhx.T[:, -r_cand:]
        ab_err = float(
            np.max(np.abs(np.einsum("ap,bq,cab->pqc", h_cand, h_cand, c_ss)))
        )
        if ab_err > 1e-5:
            continue
        k_h = h_cand.T @ k_ss @ h_cand
        if np.linalg.cond(k_h) > 1e6:
            continue
        cand_ad_h = [
            np.einsum("q,pqm->pm", h_cand[:, p], c_ss) for p in range(r_cand)
        ]
        # Generic Cartan combination separates the r_cand zero Cartan weights
        # (|eval| < 1e-5) from O(1) root eigenvalues (|eval| >= 1e-5).
        comb = sum((1.13 + 0.71 * p) * cand_ad_h[p] for p in range(r_cand))
        cand_evals, cand_evecs = np.linalg.eig(comb)
        if int(np.sum(np.abs(cand_evals) < 1e-5)) == r_cand:
            h_bas = h_cand
            ad_h = cand_ad_h
            evals = cand_evals
            evecs = cand_evecs
            break

    if h_bas is None:
        raise RuntimeError(
            "Failed to isolate a regular Cartan subalgebra in Im(P_H)."
        )

    r_s = int(h_bas.shape[1])
    k_h_inv = np.linalg.inv(h_bas.T @ k_ss @ h_bas)
    root_vecs = evecs[:, np.abs(evals) >= 1e-5]
    n_tot_roots = int(root_vecs.shape[1])
    alphas = np.zeros((n_tot_roots, r_s), dtype=complex)
    for k in range(n_tot_roots):
        vk = root_vecs[:, k]
        vk = vk / np.linalg.norm(vk)
        for p in range(r_s):
            alphas[k, p] = np.vdot(vk, ad_h[p] @ vk)

    gram = (alphas @ k_h_inv @ alphas.T).real
    root_graph = nx.Graph()
    root_graph.add_nodes_from(range(n_tot_roots))
    for k in range(n_tot_roots):
        for m_idx in range(k + 1, n_tot_roots):
            if abs(float(gram[k, m_idx])) > 1e-5:
                root_graph.add_edge(k, m_idx)

    factors: list[str] = []
    for comp in nx.connected_components(root_graph):
        idxs = sorted(comp)
        s_alpha = np.linalg.svd(alphas[idxs, :], compute_uv=False)
        r_p = int(np.sum(s_alpha > 1e-5))
        sq_lens = [abs(float(gram[i, i])) for i in idxs]
        factors.append(_identify_simple_root_system(r_p, len(idxs), sq_lens))

    full_str, _ = _format_reductive_factors(factors, u1_rank)
    return full_str


class AffineDiagramHomomorphism:
    """Canonical homomorphism `rho_hat: Aut(tilde_D_g) -> Aut(g)`.

    Represents the exact Chevalley-basis lift of untwisted affine Dynkin
    diagram symmetries into `GL(g)` for any simple or semisimple Lie algebra
    `g = g_1 + ... + g_K`. Supports group-averaging projectors
    `P_H = (1 / |H|) sum_{h in H} rho_hat(h)` and exact reductive fixed-point
    subalgebra identification `g^{rho_hat(H)} = Im(P_H)` for arbitrary (not
    necessarily cyclic or abelian) subgroups `H <= Aut(tilde_D_g)`.
    """

    def __init__(
        self,
        algebra: str | RootSpace,
        *,
        allow_factor_permutations: bool = True,
        slansky: bool | None = None,
    ) -> None:
        """Initialize the canonical Chevalley lift `rho_hat` for `algebra`.

        Args:
            algebra (str | RootSpace): Simple or semisimple Lie algebra
                specification (`"E6"`, `"D5"`, `"A2 + A1"`, `"SO(4)"`).
            allow_factor_permutations (bool, optional): Whether symmetries
                exchanging isomorphic simple ideals are included in
                `self.group`. Defaults to True.
            slansky (bool | None, optional): Slansky numbering flag. Defaults
                to None.
        """
        canon, comps, use_slansky = _normalize_semisimple_components(
            algebra, slansky=slansky
        )
        self.algebra: str = canon
        self.components: tuple[str, ...] = tuple(comps)
        self.slansky: bool = use_slansky
        self.allow_factor_permutations: bool = bool(allow_factor_permutations)

        self.group: SymmetryGroup = affine_diagram_automorphisms(
            canon,
            twist=1,
            inner_only=False,
            allow_factor_permutations=allow_factor_permutations,
            slansky=use_slansky,
        )
        self.inner_group: SymmetryGroup = affine_diagram_automorphisms(
            canon,
            twist=1,
            inner_only=True,
            slansky=use_slansky,
        )
        self.outer_group: SymmetryGroup = outer_automorphism_group(
            canon,
            allow_factor_permutations=allow_factor_permutations,
            slansky=use_slansky,
        )
        self.nodes: tuple[int, ...] = tuple(self.group.nodes)

        node_ranges: list[tuple[int, ...]] = []
        dim_ranges: list[tuple[int, int]] = []
        n_off = 0
        d_off = 0

        list_c: list[np.ndarray] = []
        list_a: list[np.ndarray] = []
        list_b: list[np.ndarray] = []
        list_v: list[np.ndarray] = []
        self._comp_perm_mats: list[dict[tuple[int, ...], np.ndarray]] = []

        for comp in self.components:
            dim_c, r_c, ic, ia, ib, iv, p_mats = _build_simple_chevalley_data(
                comp, self.slansky
            )
            node_ranges.append(tuple(range(n_off, n_off + r_c + 1)))
            dim_ranges.append((d_off, d_off + dim_c))
            list_c.append(ic + d_off)
            list_a.append(ia + d_off)
            list_b.append(ib + d_off)
            list_v.append(iv)
            self._comp_perm_mats.append(p_mats)
            n_off += r_c + 1
            d_off += dim_c

        self.component_node_ranges: tuple[tuple[int, ...], ...] = tuple(
            node_ranges
        )
        self._dim_ranges: tuple[tuple[int, int], ...] = tuple(dim_ranges)
        self.dimension: int = d_off
        self._idx_c: np.ndarray = np.concatenate(list_c)
        self._idx_a: np.ndarray = np.concatenate(list_a)
        self._idx_b: np.ndarray = np.concatenate(list_b)
        self._vals: np.ndarray = np.concatenate(list_v)

        self._group_dicts: dict[
            tuple[tuple[int, ...], ...], dict[int, int]
        ] = {}
        for d in self.group.to_dicts(list(self.nodes)):
            cyc_key = tuple(_perm_dict_to_cycles(d, self.nodes))
            self._group_dicts[cyc_key] = d

        self._inner_keys: frozenset[tuple[tuple[int, ...], ...]] = frozenset(
            tuple(_perm_dict_to_cycles(d, self.nodes))
            for d in self.inner_group.to_dicts(list(self.nodes))
        )
        self._matrix_cache: dict[tuple[tuple[int, ...], ...], np.ndarray] = {}
        self._fixed_cache: dict[
            tuple[tuple[tuple[int, ...], ...], ...], str
        ] = {}

    def _normalize_element(
        self,
        elem: Sequence[Sequence[int]] | dict[int, int],
    ) -> tuple[tuple[tuple[int, ...], ...], dict[int, int]]:
        """Validate and canonicalize a single diagram automorphism element.

        Args:
            elem (Sequence[Sequence[int]] | dict[int, int]): Disjoint cycle
                list (e.g. `[(0, 1, 2)]` or `[]`) or node bijection dictionary.

        Returns:
            tuple[tuple[tuple[int, ...], ...], dict[int, int]]: Canonical cycle
            key and full node dictionary.

        Raises:
            ValueError: If `elem` does not belong to `self.group`.
        """
        if isinstance(elem, (str, bytes)):
            raise TypeError(
                f"Diagram automorphism element cannot be a string or bytes, "
                f"got {elem!r}."
            )
        if isinstance(elem, dict):
            node_set = {int(n) for n in self.nodes}
            norm_in: dict[int, int] = {}
            for k_raw, v_raw in elem.items():
                if (
                    isinstance(k_raw, bool)
                    or isinstance(v_raw, bool)
                    or not isinstance(k_raw, numbers.Integral)
                    or not isinstance(v_raw, numbers.Integral)
                ):
                    raise TypeError(
                        f"Permutation dict keys and values must be integers, "
                        f"got {elem!r}."
                    )
                k_int, v_int = int(k_raw), int(v_raw)
                if k_int not in node_set or v_int not in node_set:
                    raise ValueError(
                        f"Permutation dict {elem!r} references node outside "
                        f"domain {list(self.nodes)!r}."
                    )
                norm_in[k_int] = v_int
            p_dict = {int(n): norm_in.get(int(n), int(n)) for n in self.nodes}
            if set(p_dict.values()) != node_set:
                raise ValueError(
                    f"Permutation dict {elem!r} is not a bijection on nodes "
                    f"{list(self.nodes)!r}."
                )
        else:
            p_dict = _cycles_to_perm_dict(elem, self.nodes)
        cyc_key = tuple(_perm_dict_to_cycles(p_dict, self.nodes))
        if cyc_key not in self._group_dicts:
            raise ValueError(
                f"Element {list(cyc_key)!r} is not a valid diagram "
                f"automorphism of {self.algebra!r} (allow_factor_permutations="
                f"{self.allow_factor_permutations})."
            )
        return cyc_key, self._group_dicts[cyc_key]

    def _normalize_subgroup_elements(
        self,
        subgroup: SymmetryGroup
        | Sequence[Sequence[Sequence[int]]]
        | Sequence[Sequence[int]],
    ) -> list[tuple[tuple[tuple[int, ...], ...], dict[int, int]]]:
        """Normalize a `SymmetryGroup`, list of elements, or single element.

        When a single element (such as `[(1, 6), (3, 5)]`) is passed, expands it
        into the cyclic subgroup `<elem>` it generates.

        Args:
            subgroup: `SymmetryGroup`, sequence of cycle-notation elements, or
                a single cycle-notation element.

        Returns:
            list[tuple[tuple[tuple[int, ...], ...], dict[int, int]]]: Closed
            set of `(cycle_key, perm_dict)` elements.

        Raises:
            TypeError: If `subgroup` is a string or bytes.
            ValueError: If any generator is not a valid diagram automorphism.
        """
        raw_elems: list[Any]
        if isinstance(subgroup, (str, bytes)):
            raise TypeError(
                f"Diagram subgroup cannot be a string or bytes, got "
                f"{subgroup!r}; pass a SymmetryGroup or cycle list."
            )
        if isinstance(subgroup, SymmetryGroup):
            raw_elems = list(subgroup)
        elif isinstance(subgroup, dict):
            raw_elems = [subgroup]
        elif len(subgroup) == 0:
            raw_elems = [[]]
        elif all(
            isinstance(cyc, (tuple, list))
            and len(cyc) >= 1
            and all(
                isinstance(node, numbers.Integral)
                and not isinstance(node, bool)
                for node in cyc
            )
            for cyc in subgroup
        ):
            # Single non-identity element in cycle notation -> generate <elem>
            raw_elems = [subgroup]
        else:
            raw_elems = list(subgroup)

        gens = [self._normalize_element(e)[1] for e in raw_elems]
        id_dict = {n: n for n in self.nodes}
        id_key = ()
        closed: dict[tuple[tuple[int, ...], ...], dict[int, int]] = {
            id_key: id_dict
        }
        queue = [id_dict]
        while queue:
            cur = queue.pop()
            for g_map in gens:
                nxt = _compose_perm_dicts(cur, g_map)
                nxt_key = tuple(_perm_dict_to_cycles(nxt, self.nodes))
                if nxt_key not in closed:
                    closed[nxt_key] = nxt
                    queue.append(nxt)
        return sorted(closed.items(), key=lambda item: (len(item[0]), item[0]))

    def align_quiver(self, quiver: Any) -> dict[int, int]:
        """Compute a node bijection from an affine `Quiver` to `self`.

        Matches an unframed untwisted affine Dynkin `Quiver` (or uniform integer
        scaling thereof) to the extended Cartan node indices `self.nodes`
        preserving bond multiplicities and normalized Kac marks or dual comarks.

        Args:
            quiver (Any): Unframed affine Dynkin `Quiver` instance.

        Returns:
            dict[int, int]: Deterministic `{quiver_node: cartan_node}` map.

        Raises:
            ValueError: If `quiver` has flavor nodes, mismatched node count, or
                is not graph-isomorphic to the extended Dynkin diagram of
                `self.algebra`.
        """
        flavor = getattr(quiver, "flavor_nodes", {})
        if len(flavor) > 0:
            raise ValueError(
                "align_quiver requires an unframed affine Dynkin quiver "
                "without flavor nodes."
            )
        if int(getattr(quiver, "free_hypers", 0) or 0) != 0:
            raise ValueError(
                "align_quiver requires an affine Dynkin quiver without "
                "decoupled free_hypers."
            )
        if len(getattr(quiver, "hyperedges", ()) or ()) > 0:
            raise ValueError(
                "align_quiver requires a standard affine Dynkin quiver "
                "without multi-node hyperedges."
            )
        for nd_obj in getattr(quiver, "nodes", ()):
            if getattr(nd_obj, "is_flavor", False):
                continue
            nd_alg = getattr(nd_obj, "algebra", "U")
            if nd_alg != "U":
                raise ValueError(
                    "align_quiver requires unitary U(N) gauge nodes on "
                    f"affine Dynkin quivers, got {nd_alg!r}."
                )
        n_dict = dict(quiver.N_dict)
        q_nodes = sorted(n_dict.keys())
        if len(q_nodes) != len(self.nodes):
            raise ValueError(
                f"Quiver has {len(q_nodes)} gauge nodes, expected "
                f"{len(self.nodes)} for extended {self.algebra!r}."
            )

        from ..physics import _unpack_edge_channels

        g_quiv = nx.DiGraph()
        for u in q_nodes:
            g_quiv.add_node(u)
        for u, v, data in quiver.edges(data=True):
            if u == v:
                raise ValueError(
                    "Extended Dynkin diagrams do not have self-loops."
                )
            u_i, v_i = int(u), int(v)
            w_raw = data.get("weight", 1)
            q_pair = data.get("charges")
            if q_pair is not None:
                c_u, c_v = abs(int(q_pair[0])), abs(int(q_pair[1]))
                oriented = c_u != c_v
            else:
                chans = _unpack_edge_channels(w_raw, u_i, v_i)
                charge_pairs = {(c[1], c[2]) for c in chans if c[0] > 0}
                if len(charge_pairs) > 1:
                    raise ValueError(
                        f"Extended Dynkin diagram edge ({u_i}, {v_i}) cannot "
                        f"carry heterogeneous charge channels "
                        f"{sorted(charge_pairs)}."
                    )
                w_mult = sum(c[0] for c in chans if c[0] > 0)
                q_u, q_v = (chans[0][1], chans[0][2]) if chans else (1, 1)
                c_u = w_mult * abs(q_u)
                c_v = w_mult * abs(q_v)
                oriented = abs(q_u) != abs(q_v)
            bond_w = max(c_u, c_v)
            g_quiv.add_edge(
                u_i, v_i, bond=bond_w, oriented=oriented, pair=(c_u, c_v)
            )
            g_quiv.add_edge(
                v_i, u_i, bond=bond_w, oriented=oriented, pair=(c_v, c_u)
            )

        for cc in nx.weakly_connected_components(g_quiv):
            g_scale = math.gcd(*(int(n_dict[u]) for u in cc))
            if g_scale < 1:
                raise ValueError("Quiver node ranks must be positive integers.")
            for u in cc:
                g_quiv.nodes[u]["mark"] = int(n_dict[u]) // g_scale

        # Each simple component in mqtools.affine_dynkin_quiver uses dual Kac
        # comarks (or standard Kac marks for legacy/custom inputs).
        comp_mark_options: list[list[tuple[int, ...]]] = []
        comp_aff_mats: list[np.ndarray] = []
        for comp in self.components:
            rs_c = RootSpace(comp, slansky=self.slansky)
            comp_aff_mats.append(rs_c.affine_cartan_matrix(twist=1))
            m_std = kac_marks(
                comp,
                twist=1,
                dual=False,
                include_affine=True,
                slansky=self.slansky,
            )
            m_dual = kac_marks(
                comp,
                twist=1,
                dual=True,
                include_affine=True,
                slansky=self.slansky,
            )
            opts = [m_std]
            if m_dual != m_std:
                opts.append(m_dual)
            comp_mark_options.append(opts)

        import itertools

        best_map: dict[int, int] | None = None
        best_vec: tuple[int, ...] | None = None
        for marks_choice in itertools.product(*comp_mark_options):
            g_cartan = nx.DiGraph()
            for comp_nodes, aff_mat, m_vec in zip(
                self.component_node_ranges,
                comp_aff_mats,
                marks_choice,
                strict=True,
            ):
                for loc_i, c_node in enumerate(comp_nodes):
                    g_cartan.add_node(c_node, mark=int(m_vec[loc_i]))
                m_cnt = len(comp_nodes)
                for i in range(m_cnt):
                    for j in range(i + 1, m_cnt):
                        if aff_mat[i, j] != 0 or aff_mat[j, i] != 0:
                            aij = abs(int(aff_mat[i, j]))
                            aji = abs(int(aff_mat[j, i]))
                            bond = max(aij, aji)
                            g_cartan.add_edge(
                                comp_nodes[i],
                                comp_nodes[j],
                                bond=bond,
                                pair=(aij, aji),
                            )
                            g_cartan.add_edge(
                                comp_nodes[j],
                                comp_nodes[i],
                                bond=bond,
                                pair=(aji, aij),
                            )

            matcher = isomorphism.DiGraphMatcher(
                g_quiv,
                g_cartan,
                node_match=lambda a, b: a["mark"] == b["mark"],
                edge_match=lambda a, b: (
                    a["pair"] == b["pair"]
                    if a["oriented"]
                    else a["bond"] == b["bond"]
                ),
            )
            for mapping in matcher.isomorphisms_iter():
                cand = {int(u): int(mapping[u]) for u in q_nodes}
                vec = tuple(cand[u] for u in q_nodes)
                if best_vec is None or vec < best_vec:
                    best_vec = vec
                    best_map = cand
            if best_map is not None:
                return best_map

        raise ValueError(
            f"Quiver is not isomorphic to the untwisted affine Dynkin diagram "
            f"of {self.algebra!r}."
        )

    def _translate_quiver_input(
        self,
        item: Any,
        quiver: Any,
    ) -> Any:
        """Translate a quiver-indexed symmetry element or subgroup into `self`.

        Args:
            item (Any): `SymmetryGroup`, list of cycle elements, single cycle
                element, or node mapping dict indexed by `quiver` vertices.
            quiver (Any): Affine Dynkin `Quiver` instance.

        Returns:
            Any: Translated `SymmetryGroup`, cycle list, or dict on
            `self.nodes`.
        """
        phi = self.align_quiver(quiver)
        if isinstance(item, dict):
            return {phi[int(k)]: phi[int(v)] for k, v in item.items()}
        if isinstance(item, SymmetryGroup):
            mapped_elems = [
                [[phi[int(u)] for u in cyc] for cyc in elem] for elem in item
            ]
            sg = SymmetryGroup(mapped_elems, nodes=list(self.nodes))
            sg._algebra = self.algebra
            sg._slansky = self.slansky
            return sg
        seq = list(item)
        if len(seq) == 0:
            return []
        if all(
            isinstance(cyc, (tuple, list))
            and len(cyc) >= 1
            and all(
                isinstance(u, numbers.Integral) and not isinstance(u, bool)
                for u in cyc
            )
            for cyc in seq
        ):
            return [[phi[int(u)] for u in cyc] for cyc in seq]
        return [[[phi[int(u)] for u in cyc] for cyc in elem] for elem in seq]

    def from_quiver_symmetry(
        self,
        quiver: Any,
        subgroup: Any,
    ) -> SymmetryGroup:
        """Convert a quiver `SymmetryGroup` into Cartan diagram indices.

        Args:
            quiver (Any): Unframed affine Dynkin `Quiver` instance.
            subgroup (Any): `SymmetryGroup`, list of cycle elements, or single
                cycle element indexed by `quiver` node IDs.

        Returns:
            SymmetryGroup: Closed diagram `SymmetryGroup` on `self.nodes`.
        """
        translated = self._translate_quiver_input(subgroup, quiver)
        if isinstance(translated, SymmetryGroup):
            return translated
        elems = self._normalize_subgroup_elements(translated)
        cycs = [[list(c) for c in key] for key, _ in elems]
        sg = SymmetryGroup(cycs, nodes=list(self.nodes))
        sg._algebra = self.algebra
        sg._slansky = self.slansky
        return sg

    def matrix(
        self,
        elem: Sequence[Sequence[int]] | dict[int, int],
        *,
        quiver: Any | None = None,
    ) -> np.ndarray:
        """Return the `dim(g) x dim(g)` integer matrix `rho_hat(elem)`.

        Args:
            elem (Sequence[Sequence[int]] | dict[int, int]): Diagram
                automorphism in cycle notation (e.g. `[(0, 1, 2)]`) or node
                mapping dictionary.
            quiver (Any | None, optional): Optional affine Dynkin `Quiver` used
                to translate `elem` from quiver node IDs. Defaults to None.

        Returns:
            np.ndarray: Exact integer monomial matrix representing
            `rho_hat(elem)` on the direct-sum Chevalley basis of `self.algebra`.
        """
        if quiver is not None:
            elem = self._translate_quiver_input(elem, quiver)
        cyc_key, p_dict = self._normalize_element(elem)
        if cyc_key in self._matrix_cache:
            return self._matrix_cache[cyc_key].copy()

        big_mat = np.zeros((self.dimension, self.dimension), dtype=int)
        for src_p, src_nodes in enumerate(self.component_node_ranges):
            img_first = p_dict[src_nodes[0]]
            dst_p = next(
                q
                for q, q_nodes in enumerate(self.component_node_ranges)
                if img_first in q_nodes
            )
            dst_nodes = self.component_node_ranges[dst_p]
            dst_base = dst_nodes[0]
            local_perm = tuple(p_dict[u] - dst_base for u in src_nodes)
            block_mat = self._comp_perm_mats[src_p][local_perm]
            r0, r1 = self._dim_ranges[dst_p]
            c0, c1 = self._dim_ranges[src_p]
            big_mat[r0:r1, c0:c1] = block_mat

        self._matrix_cache[cyc_key] = big_mat
        return big_mat.copy()

    def is_inner(
        self,
        elem_or_subgroup: SymmetryGroup
        | Sequence[Sequence[Sequence[int]]]
        | Sequence[Sequence[int]]
        | dict[int, int],
        *,
        quiver: Any | None = None,
    ) -> bool:
        """Check whether an element or subgroup lifts into `Inn(g)`.

        Args:
            elem_or_subgroup: Single diagram automorphism element or subgroup.
            quiver (Any | None, optional): Optional affine Dynkin `Quiver` used
                to translate quiver node IDs. Defaults to None.

        Returns:
            bool: True if every element lies in `Omega(g)`, False otherwise.
        """
        if quiver is not None:
            elem_or_subgroup = self._translate_quiver_input(
                elem_or_subgroup, quiver
            )
        if isinstance(elem_or_subgroup, dict):
            key, _ = self._normalize_element(elem_or_subgroup)
            return key in self._inner_keys
        elems = self._normalize_subgroup_elements(elem_or_subgroup)
        return all(key in self._inner_keys for key, _ in elems)

    def outer_order(
        self,
        elem: Sequence[Sequence[int]] | dict[int, int],
        *,
        quiver: Any | None = None,
    ) -> int:
        """Return the order of `[rho_hat(elem)]` in `Out(g) = Aut(g) / Inn(g)`.

        Args:
            elem (Sequence[Sequence[int]] | dict[int, int]): Diagram
                automorphism element.
            quiver (Any | None, optional): Optional affine Dynkin `Quiver` used
                to translate quiver node IDs. Defaults to None.

        Returns:
            int: Smallest positive integer `k` with `elem^k in Omega(g)`.

        Raises:
            ValueError: If `elem` is not in `self.group`.
            RuntimeError: If no power up to `self.group.order` enters
                `Omega(g)`.
        """
        if quiver is not None:
            elem = self._translate_quiver_input(elem, quiver)
        _, p_dict = self._normalize_element(elem)
        cur = {n: n for n in self.nodes}
        for k in range(1, self.group.order + 1):
            cur = _compose_perm_dicts(cur, p_dict)
            key = tuple(_perm_dict_to_cycles(cur, self.nodes))
            if key in self._inner_keys:
                return k
        raise RuntimeError("Failed to compute outer order in finite group.")

    def projector(
        self,
        subgroup: SymmetryGroup
        | Sequence[Sequence[Sequence[int]]]
        | Sequence[Sequence[int]],
        *,
        quiver: Any | None = None,
    ) -> np.ndarray:
        """Compute the idempotent `H`-averaging projector `P_H` on `g`.

        Evaluates `P_H = (1 / |H|) sum_{h in H} rho_hat(h)`, satisfying
        `P_H @ P_H == P_H` and `Im(P_H) == g^{rho_hat(H)}`.

        Args:
            subgroup: `SymmetryGroup`, list of cycle elements, or a single cycle
                element (which generates its cyclic subgroup).
            quiver (Any | None, optional): Optional affine Dynkin `Quiver` used
                to translate quiver node IDs. Defaults to None.

        Returns:
            np.ndarray: Floating-point `dim(g) x dim(g)` projection matrix.
        """
        if quiver is not None:
            subgroup = self._translate_quiver_input(subgroup, quiver)
        elems = self._normalize_subgroup_elements(subgroup)
        acc = np.zeros((self.dimension, self.dimension), dtype=float)
        for _, p_dict in elems:
            acc += self.matrix(p_dict).astype(float)
        return acc / float(len(elems))

    def fixed_point_subalgebra(
        self,
        subgroup: SymmetryGroup
        | Sequence[Sequence[Sequence[int]]]
        | Sequence[Sequence[int]],
        *,
        quiver: Any | None = None,
    ) -> str:
        """Identify the reductive fixed-point subalgebra `g^{rho_hat(H)}`.

        Args:
            subgroup: `SymmetryGroup`, list of cycle elements, or a single cycle
                element.
            quiver (Any | None, optional): Optional affine Dynkin `Quiver` used
                to translate quiver node IDs. Defaults to None.

        Returns:
            str: Canonical reductive Cartan string (e.g. `"F4"`,
            `"D4 + U1 + U1"`, `"D4"`, `"B2 + B2"`, `"0"`).
        """
        if quiver is not None:
            subgroup = self._translate_quiver_input(subgroup, quiver)
        elems = self._normalize_subgroup_elements(subgroup)
        sub_key = tuple(key for key, _ in elems)
        if sub_key in self._fixed_cache:
            return self._fixed_cache[sub_key]

        acc = np.zeros((self.dimension, self.dimension), dtype=float)
        for _, p_dict in elems:
            acc += self.matrix(p_dict).astype(float)
        proj = acc / float(len(elems))
        identified = _identify_projected_subalgebra(
            self.dimension,
            self._idx_c,
            self._idx_a,
            self._idx_b,
            self._vals,
            proj,
            self.components,
        )
        self._fixed_cache[sub_key] = identified
        return identified

    def to_kac_automorphism(
        self,
        elem: Sequence[Sequence[int]] | dict[int, int],
        *,
        conjugacy: str = "aut",
        quiver: Any | None = None,
    ) -> KacAutomorphism:
        """Convert a simple diagram automorphism into Kac coordinates.

        Finds the unique `KacAutomorphism` representing the conjugacy class of
        `rho_hat(elem)` in `Aut(g)` (`conjugacy="aut"`) or, for inner diagram
        automorphisms `elem in Omega(g)`, in `Inn(g)` (`conjugacy="inn"`).

        Args:
            elem (Sequence[Sequence[int]] | dict[int, int]): Diagram
                automorphism element.
            conjugacy (str, optional): `"aut"` or `"inn"`. Defaults to `"aut"`.
            quiver (Any | None, optional): Optional affine Dynkin `Quiver` used
                to translate quiver node IDs. Defaults to None.

        Returns:
            KacAutomorphism: Matching Kac diagram descriptor.

        Raises:
            ValueError: If `self.algebra` is not simple, or if `conjugacy` is
                invalid.
        """
        if quiver is not None:
            elem = self._translate_quiver_input(elem, quiver)
        if len(self.components) != 1:
            raise ValueError(
                "KacAutomorphism conversion requires a simple Lie algebra; "
                f"got {self.algebra!r}."
            )
        conj = conjugacy.strip().lower()
        if conj not in {"aut", "inn"}:
            raise ValueError(
                f"conjugacy must be 'aut' or 'inn', got {conjugacy!r}."
            )

        alg = self.components[0]
        cyc_key, p_dict = self._normalize_element(elem)
        n_ord = _perm_dict_order(p_dict)
        if n_ord == 1:
            r_rk = rank_of(alg)
            return KacAutomorphism(
                algebra=alg,
                order=1,
                effective_order=1,
                twist=1,
                kac_labels=(1,) + (0,) * r_rk,
                slansky=self.slansky,
            )

        ell = self.outer_order(p_dict)
        if conj == "inn" and (ell > 1 or cyc_key not in self._inner_keys):
            raise ValueError(
                f"to_kac_automorphism(..., conjugacy='inn') requires an "
                f"inner diagram automorphism in Omega({alg}) (twist == 1), "
                f"got outer element {list(cyc_key)!r} (twist={ell}); pass "
                "conjugacy='aut' instead."
            )
        # On even D_{2m}, the three involutions of Omega(D_{2m}) = Z_2 x Z_2
        # map 0 -> target in {1, 2m-1, 2m} with Kac tuple s_0 = s_target = 1.
        if (
            conj == "inn"
            and ell == 1
            and alg.startswith("D")
            and rank_of(alg) % 2 == 0
            and cyc_key in self._inner_keys
        ):
            r_rk = rank_of(alg)
            target = p_dict[0]
            labels = tuple(
                1 if i in (0, target) else 0 for i in range(r_rk + 1)
            )
            return KacAutomorphism(
                algebra=alg,
                order=2,
                effective_order=2,
                twist=1,
                kac_labels=labels,
                slansky=self.slansky,
            )

        mat = self.matrix(p_dict).astype(float)
        evals = np.linalg.eigvals(mat)
        eig_dims = [0] * n_ord
        for ev in evals:
            angle = math.atan2(float(ev.imag), float(ev.real))
            if angle < 0.0:
                angle += 2.0 * math.pi
            k_deg = round(angle * n_ord / (2.0 * math.pi)) % n_ord
            eig_dims[k_deg] += 1
        eig_tup = tuple(eig_dims)

        fixed_alg = self.fixed_point_subalgebra(list(cyc_key))
        cands = kac_automorphisms(
            alg,
            order=n_ord,
            twist=ell,
            faithful_only=True,
            conjugacy=conj,
            slansky=self.slansky,
        )
        for cand in cands:
            if (
                cand.fixed_subalgebra == fixed_alg
                and cand.grading_dimensions == eig_tup
            ):
                return cand

        raise RuntimeError(
            f"No KacAutomorphism matched diagram element {list(cyc_key)!r} on "
            f"{alg!r} (fixed={fixed_alg!r}, grading={eig_tup!r})."
        )

    def lifting_obstruction(
        self,
        subgroup: SymmetryGroup
        | Sequence[Sequence[Sequence[int]]]
        | Sequence[Sequence[int]]
        | dict[int, int],
        global_group: GlobalLieGroup | str | RootSpace | None = None,
        *,
        order: int | None = None,
        quiver: Any | None = None,
        warn: bool = True,
    ) -> LiftingObstruction:
        """Compute the Stiefel--Whitney lifting obstruction of `subgroup`.

        Args:
            subgroup (SymmetryGroup | Sequence[Any] | dict[int, int]): Diagram
                symmetry subgroup, cycle element, or node bijection dictionary.
            global_group (GlobalLieGroup | str | RootSpace | None, optional):
                Target global Lie group `G = G_sc / Z_quot`. When `None`,
                defaults to `adjoint_group(self.algebra)`. Defaults to None.
            order (int | None, optional): Optional explicit cyclic period `N`.
                Defaults to None.
            quiver (Any | None, optional): Optional affine Dynkin `Quiver` used
                to translate `subgroup` from quiver node IDs. Defaults to None.
            warn (bool, optional): Emit `MqtoolsWarning` when outer diagram
                automorphisms are ignored or `H_inn` is non-cyclic. Defaults to
                `True`.

        Returns:
            LiftingObstruction: Cohomological obstruction record over
            `H_inn = H cap Omega(g)`.

        Raises:
            ValueError: If `subgroup` is invalid for `self.algebra` or
                mismatches `global_group`.
        """
        from .anomalies import lifting_obstruction
        from .groups import adjoint_group

        sub_alg = getattr(subgroup, "_algebra", None)
        if sub_alg is not None and sub_alg != self.algebra:
            raise ValueError(
                f"SymmetryGroup algebra {sub_alg!r} does not match "
                f"homomorphism algebra {self.algebra!r}."
            )
        if quiver is not None:
            sg = self.from_quiver_symmetry(quiver, subgroup)
        else:
            elems = self._normalize_subgroup_elements(subgroup)
            sg = SymmetryGroup(
                [list(key) for key, _ in elems], nodes=list(self.nodes)
            )
            sg._algebra = self.algebra
            sg._slansky = self.slansky
        target_grp = (
            adjoint_group(self.algebra, slansky=self.slansky)
            if global_group is None
            else global_group
        )
        return lifting_obstruction(
            sg,
            global_group=target_grp,
            order=order,
            slansky=self.slansky,
            warn=warn,
        )

    def conjugacy_classes_of_subgroups(self) -> SubgroupList:
        """Return one `SymmetryGroup` per subgroup conjugacy class.

        Two subgroups `H_1, H_2 <= Aut(tilde_D_g)` are conjugate when
        `g H_1 g^-1 = H_2` for some `g in Aut(tilde_D_g)`.

        Returns:
            SubgroupList: Conjugacy class representatives ordered by subgroup
            cardinality and cycle representation.
        """
        all_subs = self.group.subgroups(list(self.nodes))
        g_dicts = list(self._group_dicts.values())
        g_invs = [_invert_perm_dict(g) for g in g_dicts]

        seen_classes: set[frozenset[tuple[tuple[int, ...], ...]]] = set()
        reps: list[SymmetryGroup] = []

        for sub in all_subs:
            sub_dicts = sub.to_dicts(list(self.nodes))
            sub_set = frozenset(
                tuple(_perm_dict_to_cycles(h, self.nodes)) for h in sub_dicts
            )
            if sub_set in seen_classes:
                continue

            orbit_sets: list[frozenset[tuple[tuple[int, ...], ...]]] = []
            for g_map, g_inv in zip(g_dicts, g_invs, strict=True):
                conj_keys = frozenset(
                    tuple(
                        _perm_dict_to_cycles(
                            _compose_perm_dicts(
                                g_map, _compose_perm_dicts(h, g_inv)
                            ),
                            self.nodes,
                        )
                    )
                    for h in sub_dicts
                )
                seen_classes.add(conj_keys)
                orbit_sets.append(conj_keys)

            best_set = min(
                orbit_sets,
                key=lambda fs: sorted(fs, key=lambda cyc: (len(cyc), cyc)),
            )
            sorted_cycs = [
                list(cyc)
                for cyc in sorted(best_set, key=lambda cyc: (len(cyc), cyc))
            ]
            sg = SymmetryGroup(sorted_cycs, nodes=list(self.nodes))
            sg._algebra = self.algebra
            sg._slansky = self.slansky
            reps.append(sg)

        reps.sort(key=lambda sg_item: (sg_item.order, list(sg_item)))
        res_list = SubgroupList(reps)
        res_list._ambient = self.group
        with contextlib.suppress(AttributeError):
            res_list.ambient = self.group
        return res_list

    def subgroups_summary(
        self,
        *,
        up_to_conjugacy: bool = True,
    ) -> list[dict[str, Any]]:
        """Summarize fixed-point subalgebras over subgroups of `Aut(tilde_D_g)`.

        Args:
            up_to_conjugacy (bool, optional): If True, report one entry per
                `Aut(tilde_D_g)`-conjugacy class of subgroups. If False, report
                every distinct subgroup. Defaults to True.

        Returns:
            list[dict[str, Any]]: Records containing `"subgroup"`, `"name"`,
            `"order"`, `"is_inner"`, `"fixed_subalgebra"`, `"fixed_dimension"`,
            and `"fixed_rank"`.
        """
        subs = (
            self.conjugacy_classes_of_subgroups()
            if up_to_conjugacy
            else list(self.group.subgroups(list(self.nodes)))
        )
        rows: list[dict[str, Any]] = []
        for sub in subs:
            if getattr(sub, "_algebra", None) is None:
                sub._algebra = self.algebra
                sub._slansky = self.slansky
            f_alg = self.fixed_point_subalgebra(sub)
            f_dim = 0 if f_alg == "0" else dim_of(f_alg)
            f_rk = (
                0
                if f_alg == "0"
                else sum(
                    1 if part == "U1" else rank_of(part)
                    for part in f_alg.split(" + ")
                )
            )
            rows.append(
                {
                    "subgroup": sub,
                    "name": sub.name,
                    "order": sub.order,
                    "is_inner": self.is_inner(sub),
                    "fixed_subalgebra": f_alg,
                    "fixed_dimension": f_dim,
                    "fixed_rank": f_rk,
                }
            )
        return rows

    def summary(self) -> str:
        """Return a multi-line text summary of `AffineDiagramHomomorphism`.

        Returns:
            str: Formatted ASCII summary of Chevalley dimension, diagram group,
            inner subgroup, and outer quotient.
        """
        lines = [
            f"AffineDiagramHomomorphism({self.algebra})",
            f"  Chevalley dim     : {self.dimension}",
            f"  Diagram group     : {self.group.name} "
            f"(order {self.group.order})",
            f"  Inner subgroup    : {self.inner_group.name} "
            f"(order {self.inner_group.order})",
            f"  Outer group       : {self.outer_group.name} "
            f"(order {self.outer_group.order})",
        ]
        return "\n".join(lines)

    def _repr_latex_(self) -> str:
        """Return inline LaTeX summary of `AffineDiagramHomomorphism`.

        Returns:
            str: LaTeX math string summarizing `rho_hat`.
        """
        return (
            rf"$\widehat{{\rho}} : \mathrm{{Aut}}(\widetilde{{D}}("
            rf"\text{{{self.algebra}}})) \cong \text{{{self.group.name}}} "
            rf"\hookrightarrow \mathrm{{Aut}}(\text{{{self.algebra}}}) "
            rf"\quad (\dim \mathfrak{{g}} = {self.dimension})$"
        )

    def _repr_html_(self) -> str:
        """Return HTML diagnostic table of `AffineDiagramHomomorphism`.

        Returns:
            str: HTML table string.
        """
        rows = self.subgroups_summary(up_to_conjugacy=True)
        tr_html = "".join(
            "<tr>"
            f"<td style='padding:2px 8px'>{r['name']}</td>"
            f"<td style='padding:2px 8px;text-align:right'>{r['order']}</td>"
            f"<td style='padding:2px 8px'>{'Yes' if r['is_inner'] else 'No'}"
            "</td>"
            f"<td style='padding:2px 8px'>{r['fixed_subalgebra']}</td>"
            f"<td style='padding:2px 8px;text-align:right'>"
            f"{r['fixed_dimension']}</td>"
            "</tr>"
            for r in rows
        )
        return (
            "<div style='margin:4px 0'>"
            f"<strong>AffineDiagramHomomorphism({self.algebra})</strong> "
            f"(dim = {self.dimension}, Aut = {self.group.name}, "
            f"order = {self.group.order})"
            "<table style='border-collapse:collapse;margin-top:4px'>"
            "<tr><th style='padding:2px 8px;text-align:left'>Subgroup</th>"
            "<th style='padding:2px 8px;text-align:right'>Order</th>"
            "<th style='padding:2px 8px;text-align:left'>Inner</th>"
            "<th style='padding:2px 8px;text-align:left'>Fixed subalgebra</th>"
            "<th style='padding:2px 8px;text-align:right'>dim</th></tr>"
            f"{tr_html}</table></div>"
        )

    def __repr__(self) -> str:
        """Return string summary of `AffineDiagramHomomorphism`.

        Returns:
            str: Concise summary of algebra, dimension, and diagram group.
        """
        return (
            f"AffineDiagramHomomorphism(algebra={self.algebra!r}, "
            f"dim={self.dimension}, group={self.group.name!r}, "
            f"order={self.group.order})"
        )

    def save(
        self,
        path: str | Path,
        format: str | None = None,
        **kwargs: Any,
    ) -> Path:
        """Save this `AffineDiagramHomomorphism` to disk (`.mqdb` or `.json`).

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from mqtools.io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)


def canonical_automorphism_lift(
    algebra: str | RootSpace,
    *,
    allow_factor_permutations: bool = True,
    slansky: bool | None = None,
) -> AffineDiagramHomomorphism:
    """Construct the canonical homomorphism `rho_hat: Aut(tilde_D_g) -> Aut(g)`.

    Args:
        algebra (str | RootSpace): Simple or semisimple Lie algebra
            specification (`"E6"`, `"D5"`, `"A2 + A1"`, `"SO(4)"`).
        allow_factor_permutations (bool, optional): Whether diagram symmetries
            exchanging isomorphic simple ideals are included. Defaults to True.
        slansky (bool | None, optional): Slansky numbering flag. Defaults to
            None.

    Returns:
        AffineDiagramHomomorphism: Exact Chevalley lift object with `.matrix()`,
        `.projector()`, `.fixed_point_subalgebra()`, and `.subgroups_summary()`.
    """
    return AffineDiagramHomomorphism(
        algebra,
        allow_factor_permutations=allow_factor_permutations,
        slansky=slansky,
    )
