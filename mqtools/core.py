"""Core data structures representing quiver nodes, edges, and topologies.

Defines the foundational QuiverNode and CoreQuiver container classes that encode
gauge algebra assignments, flavor flags, and adjacency data for moduli spaces.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np


_ALLOWED_ALGEBRAS = ("U", "SU", "SO", "Spin", "USp")
_NODE_SPEC_RE = re.compile(
    r"^\s*(?P<flavor>\[)?\s*"
    r"(?:(?P<alg>[A-Za-z]+)\s*\(\s*(?P<N>\d+)\s*\)|(?P<bare_N>\d+))"
    r"\s*(?P<flavor_close>\])?\s*$"
)


def _resolve_algebra_rank_n(
    algebra: str,
    rank: int | None,
    N: int | None,
    epsilon: int | None,
    global_form: str | None = None,
) -> tuple[str, int, int, str | None]:
    """Validate algebra, Cartan rank, defining dimension N, and parity epsilon.

    Args:
        algebra (str): Gauge or flavor Lie algebra label (`"U"`, `"SU"`,
            `"SO"`, `"Spin"`, or `"USp"`).
        rank (int | None): Cartan rank r of the algebra.
        N (int | None): Fundamental representation dimension N.
        epsilon (int | None): Parity indicator (0 or 1) for orthogonal groups.
        global_form (str | None, optional): Global group form override (`"SO"`,
            `"Spin"`, or `None`). Defaults to `None`.

    Returns:
        tuple[str, int, int, str | None]: Normalized
        `(algebra, rank, epsilon, global_form)`.

    Raises:
        ValueError: If the algebra or global form is unsupported or parameters
            conflict.
    """
    if algebra not in _ALLOWED_ALGEBRAS:
        raise ValueError(
            f"Unsupported algebra {algebra!r}. Allowed algebras are "
            f"{_ALLOWED_ALGEBRAS} (use 'SO' or 'Spin' instead of 'O' and "
            "'USp' with USp(2) = SU(2) instead of 'Sp')."
        )

    resolved_gf = global_form
    if algebra == "Spin":
        algebra = "SO"
        if resolved_gf is None:
            resolved_gf = "Spin"

    if resolved_gf is not None:
        if resolved_gf not in ("SO", "Spin"):
            raise ValueError(
                f"Unsupported global_form {resolved_gf!r}. Allowed values are "
                "'SO', 'Spin', or None."
            )
        if resolved_gf == "Spin" and algebra != "SO":
            raise ValueError(
                "global_form='Spin' is only valid for orthogonal ('SO'/'Spin') "
                "nodes."
            )
        if resolved_gf == "SO":
            resolved_gf = None

    eps = 0 if epsilon is None else epsilon
    if eps not in (0, 1):
        raise ValueError(f"epsilon must be 0 or 1, got {eps}")
    if eps == 1 and algebra != "SO":
        raise ValueError("epsilon can only be 1 for SO gauge groups (SO(odd))")

    if N is not None and rank is None:
        if N < 0:
            raise ValueError(f"Dimension N must be non-negative, got {N}")
        if algebra == "U":
            rank = N
        elif algebra == "SU":
            if N == 1:
                raise ValueError("SU(N) requires N >= 2 (or N = 0)")
            rank = N - 1 if N > 0 else 0
        elif algebra == "SO":
            rank = N // 2
            eps = N % 2
        elif algebra == "USp":
            if N % 2 != 0:
                raise ValueError(
                    f"USp(N) requires an even dimension N = 2r, got N={N}"
                )
            rank = N // 2
            eps = 0
    elif rank is not None and N is not None:
        if algebra == "U":
            expected_n = rank
        elif algebra == "SU":
            expected_n = rank + 1 if rank > 0 else 0
        elif algebra == "SO":
            if epsilon is None:
                eps = N % 2
            expected_n = 2 * rank + eps
        else:
            expected_n = 2 * rank
        if expected_n != N:
            raise ValueError(
                f"Inconsistent rank={rank} and N={N} for algebra={algebra!r} "
                f"(expected N={expected_n})."
            )
    elif rank is None and N is None:
        raise ValueError("Either 'rank' or 'N' must be provided to QuiverNode.")

    assert rank is not None
    if rank < 0:
        raise ValueError(f"rank must be non-negative, got {rank}")

    return algebra, rank, eps, resolved_gf


@dataclass(init=False, eq=False)
class QuiverNode:
    """Data class representing a single gauge or flavor node in a quiver.

    Stores the Cartan rank `rank` (r), the Lie algebra family `algebra` (U, SU,
    SO, or USp), the orthogonal parity flag `epsilon` (epsilon in {0, 1}), and
    the optional global Lie group form `global_form` (`"Spin"` for simply
    connected `Spin(N)` nodes, `None` for default `SO(N)`), while exposing the
    fundamental representation dimension `N`:

    * U(N): rank = N, N = rank.
    * SU(N): rank = N - 1, N = rank + 1.
    * SO(N) / Spin(N): rank = floor(N / 2), epsilon = N mod 2,
      N = 2*rank + epsilon.
    * USp(2r): rank = r = N / 2, epsilon = 0, N = 2r (following the convention
      USp(2) ~= SU(2)).

    Attributes:
        rank (int): Cartan rank r of the Lie algebra.
        is_flavor (bool): True if the node is a flavor node (drawn as a square).
        is_rebalancing (bool): True if the node was inserted for rebalancing.
        excess_number (int | float | None): Node excess e_i (balance parameter).
        cluster (str | None): Cluster identifier for grouped nodes.
        algebra (str): Lie algebra type (`"U"`, `"SU"`, `"SO"`, `"USp"`).
        epsilon (int): Parity indicator N mod 2 in {0, 1} for SO(N) nodes.
        global_form (str | None): Global group form (`"Spin"` or `None`).
    """

    rank: int
    is_flavor: bool = False
    is_rebalancing: bool = False
    excess_number: int | float | None = None
    cluster: str | None = None
    algebra: str = "U"
    epsilon: int = 0
    global_form: str | None = None

    def __init__(
        self,
        rank: int | str | None = None,
        is_flavor: bool = False,
        is_rebalancing: bool = False,
        excess_number: int | float | None = None,
        cluster: str | None = None,
        algebra: str = "U",
        epsilon: int | None = None,
        *,
        N: int | None = None,
        global_form: str | None = None,
    ) -> None:
        """Initialize a QuiverNode from rank, defining dimension N, or string.

        Args:
            rank (int | str | None): Cartan rank r, or a string specification
                such as `"U(2)"`, `"[SU(3)]"`, `"SO(5)"`, `"Spin(7)"`, or
                `"USp(4)"`.
            is_flavor (bool): Whether the node is a flavor node. Defaults to
                False.
            is_rebalancing (bool): Whether the node is a rebalancing node.
                Defaults to False.
            excess_number (int | float | None): Precomputed excess number.
                Defaults to None.
            cluster (str | None): Cluster label. Defaults to None.
            algebra (str): Lie algebra family (`"U"`, `"SU"`, `"SO"`, `"Spin"`,
                `"USp"`). Defaults to `"U"`.
            epsilon (int | None): Parity indicator for `"SO"` algebras.
                Defaults to None (inferred from `N` or set to 0).
            N (int | None): Defining representation dimension N. If given
                instead of `rank`, `rank` and `epsilon` are derived
                automatically.
            global_form (str | None, optional): Global group form (`"SO"`,
                `"Spin"`, or `None`). Defaults to `None`.
        """
        if isinstance(rank, str):
            parsed = self.from_str(rank)
            self.rank = parsed.rank
            self.is_flavor = parsed.is_flavor or is_flavor
            self.is_rebalancing = is_rebalancing
            self.excess_number = excess_number
            self.cluster = cluster
            self.algebra = parsed.algebra
            self.epsilon = parsed.epsilon
            gf = parsed.global_form if global_form is None else global_form
            self.global_form = None if gf == "SO" else gf
            return

        alg, resolved_rank, eps, resolved_gf = _resolve_algebra_rank_n(
            algebra=algebra,
            rank=rank,
            N=N,
            epsilon=epsilon,
            global_form=global_form,
        )
        self.rank = resolved_rank
        self.is_flavor = is_flavor
        self.is_rebalancing = is_rebalancing
        self.excess_number = excess_number
        self.cluster = cluster
        self.algebra = alg
        self.epsilon = eps
        self.global_form = resolved_gf

    @classmethod
    def from_str(cls, spec: str) -> QuiverNode:
        """Parse a concise string specification into a QuiverNode.

        Supports gauge strings such as `"U(2)"`, `"SU(3)"`, `"SO(5)"`,
        `"Spin(6)"`, `"USp(4)"`, or bare integer strings `"2"`, and bracketed
        flavor strings such as `"[U(3)]"`, `"[SO(8)]"`, `"[Spin(7)]"`, or
        `"[4]"`.

        Args:
            spec (str): Node specification string.

        Returns:
            QuiverNode: Constructed node instance.

        Raises:
            ValueError: If the specification string is malformed or uses an
                unsupported algebra.
        """
        match = _NODE_SPEC_RE.match(spec)
        if not match:
            raise ValueError(
                f"Invalid QuiverNode specification {spec!r}. Expected forms "
                "like 'U(2)', '[SU(3)]', 'SO(5)', 'Spin(7)', 'USp(4)', '2', "
                "or '[3]'."
            )
        has_open = match.group("flavor") is not None
        has_close = match.group("flavor_close") is not None
        if has_open != has_close:
            raise ValueError(
                f"Mismatched brackets in QuiverNode specification {spec!r}."
            )
        is_flavor = has_open
        bare_n = match.group("bare_N")
        if bare_n is not None:
            return cls(N=int(bare_n), algebra="U", is_flavor=is_flavor)

        alg = match.group("alg")
        dim_n = int(match.group("N"))
        return cls(N=dim_n, algebra=alg, is_flavor=is_flavor)

    @property
    def N(self) -> int:
        """Return the fundamental representation dimension N.

        Returns:
            int: Defining dimension N (r for U(r), r+1 for SU(r+1),
            2r+epsilon for SO(2r+epsilon), and 2r for USp(2r)).
        """
        if self.algebra == "U":
            return self.rank
        if self.algebra == "SU":
            return self.rank + 1 if self.rank > 0 else 0
        if self.algebra == "USp":
            return 2 * self.rank
        if self.algebra == "SO":
            return 2 * self.rank + self.epsilon
        return self.rank

    @N.setter
    def N(self, value: int) -> None:
        """Update rank and epsilon from a new defining dimension N.

        Args:
            value (int): New fundamental representation dimension N.
        """
        _, resolved_rank, eps, _ = _resolve_algebra_rank_n(
            algebra=self.algebra,
            rank=None,
            N=value,
            epsilon=None,
            global_form=self.global_form,
        )
        self.rank = resolved_rank
        self.epsilon = eps

    @property
    def is_gauge(self) -> bool:
        """Return True if this node is a gauge node (not a flavor node).

        Returns:
            bool: True if `self.is_flavor` is False, False otherwise.
        """
        return not self.is_flavor

    @property
    def label(self) -> str:
        """Return the human-readable algebra label of the node.

        Returns:
            str: Label such as `"U(2)"`, `"SO(5)"`, `"Spin(7)"`, or
            `"[USp(4)]"`.
        """
        disp_alg = "Spin" if self.global_form == "Spin" else self.algebra
        core = f"{disp_alg}({self.N})"
        return f"[{core}]" if self.is_flavor else core

    @property
    def latex(self) -> str:
        r"""Return the LaTeX-formatted algebra label of the node.

        Returns:
            str: LaTeX string such as `r"\mathrm{U}(2)"` or
            `r"[\mathrm{SO}(5)]"`.
        """
        disp_alg = "Spin" if self.global_form == "Spin" else self.algebra
        core = rf"\mathrm{{{disp_alg}}}({self.N})"
        return f"[{core}]" if self.is_flavor else core

    def __str__(self) -> str:
        """Return the concise human-readable node label.

        Returns:
            str: Node label string.
        """
        return self.label

    def __repr__(self) -> str:
        """Return a detailed representation with algebra, role, rank, and N.

        Returns:
            str: Detailed string representation of the `QuiverNode`.
        """
        role = "flavor" if self.is_flavor else "gauge"
        parts = [f"{self.label}", role, f"rank={self.rank}", f"N={self.N}"]
        if self.excess_number is not None:
            parts.append(f"excess={self.excess_number}")
        if self.is_rebalancing:
            parts.append("rebalancing")
        if self.cluster is not None:
            parts.append(f"cluster={self.cluster!r}")
        return f"QuiverNode({', '.join(parts)})"

    def __eq__(self, other: object) -> bool:
        """Compare two `QuiverNode` instances by algebra, rank, and role.

        If both nodes have an assigned `excess_number`, those are also
        compared; if either node is standalone (`excess_number is None`), only
        intrinsic node attributes are compared so that
        `Quiver("SO(5)")[0] == QuiverNode("SO(5)")`.

        Args:
            other (object): Object to compare against.

        Returns:
            bool: `True` if both nodes represent the same gauge/flavor node.
        """
        if not isinstance(other, QuiverNode):
            return NotImplemented
        intrinsic_eq = (
            self.rank == other.rank
            and self.is_flavor == other.is_flavor
            and self.is_rebalancing == other.is_rebalancing
            and self.algebra == other.algebra
            and self.epsilon == other.epsilon
            and self.global_form == other.global_form
        )
        if not intrinsic_eq:
            return False
        if (
            self.cluster is not None
            and other.cluster is not None
            and self.cluster != other.cluster
        ):
            return False
        if self.excess_number is not None and other.excess_number is not None:
            return self.excess_number == other.excess_number
        return True

    def __hash__(self) -> int:
        """Return the object identity hash.

        Returns:
            int: Identity hash of this node instance.
        """
        return hash(id(self))


class EdgeList(list):
    """List of `(u, v, weight)` edge tuples that is also callable.

    Iterating over `quiver.edges` yields `(u, v, weight)` triples directly,
    while calling `quiver.edges(data=True)` or `quiver.edges(data=False)`
    emulates the NetworkX `Graph.edges` interface.
    """

    def __call__(
        self, data: bool = False
    ) -> list[tuple[int, int]] | list[tuple[int, int, dict[str, Any]]]:
        """Return edges in NetworkX format when called as a method.

        Args:
            data (bool): If True, include edge attribute dictionaries
                `{"weight": w}`. Defaults to False.

        Returns:
            list: List of `(u, v)` pairs or `(u, v, {"weight": w})` triples.
        """
        if data:
            return [(u, v, {"weight": w}) for u, v, w in self]
        return [(u, v) for u, v, _ in self]


class CoreQuiver:
    """Core Quiver class handling graph structure and basic operations.

    Represents a quiver diagram as a `networkx.Graph` whose nodes store
    `QuiverNode` instances under the `"data"` key and whose edges carry a
    `"weight"` attribute encoding link multiplicity or charge pairs.
    """

    def __init__(
        self,
        node_list: list[QuiverNode | int | str | dict[str, Any]],
        edges_list: list[tuple[int, int] | tuple[int, int, Any]],
        graph_type: str = "A",
    ) -> None:
        """Initialize the CoreQuiver.

        Args:
            node_list (list[QuiverNode | int | str | dict[str, Any]]): Sequence
                of `QuiverNode` objects, integers (cast to gauge `U(N)` nodes),
                node strings (parsed via `QuiverNode.from_str`), or keyword
                dictionaries.
            edges_list (list[tuple[int, int] | tuple[int, int, Any]]): Sequence
                of edges given as `(u, v)` (default weight 1) or
                `(u, v, weight)`.
            graph_type (str): Quiver family identifier (e.g. `"A"` for simply
                laced or `"B"`, `"C"`, `"D"` for folded quivers). Defaults to
                `"A"`.

        Raises:
            TypeError: If an element of `node_list` cannot be coerced into a
                `QuiverNode`.
        """
        self.graph_type = graph_type
        self.graph = nx.Graph()

        for i, node in enumerate(node_list):
            if isinstance(node, QuiverNode):
                qnode = node
            elif isinstance(node, (int, np.integer)):
                qnode = QuiverNode(rank=int(node))
            elif isinstance(node, str):
                qnode = QuiverNode.from_str(node)
            elif isinstance(node, dict):
                qnode = QuiverNode(**node)
            else:
                raise TypeError(
                    f"Unsupported node specification at index {i}: {node!r}"
                )
            self.graph.add_node(i, data=qnode)

        from .physics import _unpack_edge_channels, _unpack_self_loop_channels

        for edge in edges_list:
            u, v = edge[0], edge[1]
            weight = edge[2] if len(edge) > 2 else 1
            if u == v:
                is_multi_self = (
                    isinstance(weight, (tuple, list))
                    and len(weight) > 0
                    and all(
                        isinstance(item, (tuple, list, dict))
                        for item in weight
                    )
                )
                if self.graph.has_edge(u, u) or is_multi_self:
                    raw_self: list[tuple[int, int, str | None, bool]] = []
                    if self.graph.has_edge(u, u):
                        old_w = self.graph.edges[u, u].get("weight", 1)
                        raw_self.extend(_unpack_self_loop_channels(old_w))
                    raw_self.extend(_unpack_self_loop_channels(weight))
                    merged_self: dict[
                        tuple[int, str | None, bool], int
                    ] = {}
                    for m_s, q_s, rep_s, tr_s in raw_self:
                        if m_s > 0:
                            key_s = (q_s, rep_s, tr_s)
                            merged_self[key_s] = (
                                merged_self.get(key_s, 0) + m_s
                            )
                    if not merged_self:
                        continue
                    if len(merged_self) == 1:
                        (q_s, rep_s, tr_s), m_s = next(
                            iter(merged_self.items())
                        )
                        if tr_s:
                            weight = (m_s, q_s, q_s, rep_s, True)
                        elif rep_s is not None:
                            weight = (m_s, q_s, q_s, rep_s)
                        elif q_s != 1:
                            weight = (m_s, q_s, q_s)
                        else:
                            weight = m_s
                    else:
                        weight = tuple(
                            (m_s, q_s, q_s, rep_s, True)
                            if tr_s
                            else (
                                (m_s, q_s, q_s, rep_s)
                                if rep_s is not None
                                else (m_s, q_s, q_s)
                            )
                            for (q_s, rep_s, tr_s), m_s in merged_self.items()
                        )
                    self.graph.add_edge(u, u, weight=weight)
                elif isinstance(weight, dict) or (
                    isinstance(weight, tuple)
                    and len(weight) >= 2
                    and (isinstance(weight[1], str) or len(weight) >= 4)
                ):
                    mult, q_s, rep_s, tr_s = _unpack_self_loop_channels(
                        weight
                    )[0]
                    if mult <= 0:
                        continue
                    if tr_s:
                        weight = (mult, q_s, q_s, rep_s, True)
                    elif rep_s is not None:
                        weight = (mult, q_s, q_s, rep_s)
                    elif q_s != 1:
                        weight = (mult, q_s, q_s)
                    else:
                        weight = mult
                    self.graph.add_edge(u, u, weight=weight)
                elif isinstance(weight, tuple) or weight > 0:
                    self.graph.add_edge(u, u, weight=weight)
                continue

            is_multi_edge = (
                isinstance(weight, (tuple, list))
                and len(weight) > 0
                and all(isinstance(item, (tuple, list)) for item in weight)
            )
            if self.graph.has_edge(u, v) or is_multi_edge:
                u_lo, u_hi = (u, v) if u < v else (v, u)
                is_lo_f = (
                    self.graph.nodes[u_lo]["data"].is_flavor
                    if u_lo in self.graph
                    else False
                )
                is_hi_f = (
                    self.graph.nodes[u_hi]["data"].is_flavor
                    if u_hi in self.graph
                    else False
                )
                is_u_f = (
                    self.graph.nodes[u]["data"].is_flavor
                    if u in self.graph
                    else False
                )
                is_v_f = (
                    self.graph.nodes[v]["data"].is_flavor
                    if v in self.graph
                    else False
                )
                raw_ch: list[tuple[int, int, int]] = []
                if self.graph.has_edge(u_lo, u_hi):
                    old_w = self.graph.edges[u_lo, u_hi].get("weight", 1)
                    raw_ch.extend(
                        _unpack_edge_channels(
                            old_w, u_lo, u_hi, is_lo_f, is_hi_f
                        )
                    )
                for m_e, q_u, q_v in _unpack_edge_channels(
                    weight, u, v, is_u_f, is_v_f
                ):
                    q_lo, q_hi = (q_u, q_v) if u < v else (q_v, q_u)
                    raw_ch.append((m_e, q_lo, q_hi))
                merged_ch: dict[tuple[int, int], int] = {}
                for m_e, q_lo, q_hi in raw_ch:
                    if m_e > 0:
                        key_e = (q_lo, q_hi)
                        merged_ch[key_e] = merged_ch.get(key_e, 0) + m_e
                if not merged_ch:
                    continue
                if len(merged_ch) == 1:
                    (q_lo, q_hi), m_e = next(iter(merged_ch.items()))
                    stored_w: Any = (
                        m_e
                        if (q_lo == 1 and q_hi == 1)
                        else (m_e, q_lo, q_hi)
                    )
                else:
                    stored_w = tuple(
                        (m_e, q_lo, q_hi)
                        for (q_lo, q_hi), m_e in merged_ch.items()
                    )
                self.graph.add_edge(u_lo, u_hi, weight=stored_w)
                continue

            if isinstance(weight, tuple):
                if u > v:
                    if len(weight) == 3:
                        weight = (weight[0], weight[2], weight[1])
                    elif len(weight) == 2:
                        weight = (weight[1], weight[0])
                if len(weight) == 3:
                    m_e, q0, q1 = (
                        int(weight[0]),
                        int(weight[1]),
                        int(weight[2]),
                    )
                    if m_e <= 0:
                        continue
                    if q0 < 0:
                        weight = (m_e, -q0, -q1)
                elif len(weight) == 2:
                    q0, q1 = int(weight[0]), int(weight[1])
                    if q0 < 0:
                        weight = (-q0, -q1)
            if isinstance(weight, tuple) or weight > 0:
                self.graph.add_edge(u, v, weight=weight)

    @property
    def n(self) -> int:
        """Return the total number of nodes currently in the quiver.

        Returns:
            int: Total node count.
        """
        return self.graph.number_of_nodes()

    @property
    def nodes(self) -> list[QuiverNode]:
        """Return QuiverNode objects ordered by graph index.

        Returns:
            list[QuiverNode]: Nodes ordered by ascending vertex index.
        """
        return [self.graph.nodes[i]["data"] for i in sorted(self.graph.nodes())]

    @property
    def nodes_data(self) -> list[QuiverNode]:
        """Return dynamic compatibility accessor for quiver nodes.

        Returns:
            list[QuiverNode]: Nodes ordered by ascending vertex index.
        """
        return self.nodes

    @property
    def edges(self) -> EdgeList:
        """Return the list of `(u, v, weight)` triples in the quiver.

        Returns:
            EdgeList: Callable list of `(u, v, weight)` edge tuples.
        """
        return EdgeList(
            (u, v, data.get("weight", 1))
            for u, v, data in self.graph.edges(data=True)
        )

    @property
    def gauge_nodes(self) -> dict[int, QuiverNode]:
        """Return mapping of gauge node indices to QuiverNode instances.

        Returns:
            dict[int, QuiverNode]: Dictionary of gauge nodes keyed by index.
        """
        return {
            i: self.graph.nodes[i]["data"]
            for i in sorted(self.graph.nodes())
            if not self.graph.nodes[i]["data"].is_flavor
        }

    @property
    def flavor_nodes(self) -> dict[int, QuiverNode]:
        """Return mapping of flavor node indices to QuiverNode instances.

        Returns:
            dict[int, QuiverNode]: Dictionary of flavor nodes keyed by index.
        """
        return {
            i: self.graph.nodes[i]["data"]
            for i in sorted(self.graph.nodes())
            if self.graph.nodes[i]["data"].is_flavor
        }

    @property
    def ranks(self) -> dict[int, int]:
        """Return mapping of node indices to Cartan ranks `rank`.

        Returns:
            dict[int, int]: Node index to Cartan rank dictionary.
        """
        return {
            i: self.graph.nodes[i]["data"].rank
            for i in sorted(self.graph.nodes())
        }

    @property
    def N_dict(self) -> dict[int, int]:  # noqa: N802
        """Return mapping of node indices to defining dimensions `N`.

        Returns:
            dict[int, int]: Node index to fundamental dimension dictionary.
        """
        return {
            i: self.graph.nodes[i]["data"].N for i in sorted(self.graph.nodes())
        }

    def adjacency_matrix(self, absent_value: float = 0.0) -> np.ndarray:
        """Return the adjacency matrix of the quiver as a 2D NumPy array.

        Args:
            absent_value (float): Value placed at entries with no edge between
                distinct nodes. Defaults to `0.0`.

        Returns:
            np.ndarray: n x n adjacency matrix indexed in sorted node order
            (with directed hypermultiplet charge weights `mult * q_u` at
            `[u, v]` and `mult * q_v` at `[v, u]` for non-simply-laced bonds).
        """
        from .physics import _unpack_edge_weight

        node_ids = sorted(self.graph.nodes())
        idx_map = {nid: pos for pos, nid in enumerate(node_ids)}
        n = len(node_ids)
        adj = np.full((n, n), absent_value, dtype=float)
        np.fill_diagonal(adj, 0.0)

        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1)
            nu = self.graph.nodes[u]["data"]
            nv = self.graph.nodes[v]["data"]
            mult, q_u, q_v = _unpack_edge_weight(
                w, u, v, nu.is_flavor, nv.is_flavor
            )
            iu, iv = idx_map[u], idx_map[v]
            adj[iu, iv] = float(mult * q_u)
            adj[iv, iu] = float(mult * q_v)
        return adj

    def get_adj_matrix(self) -> list[list[float]]:
        """Return the legacy adjacency matrix with `np.inf` for absent edges.

        Returns:
            list[list[float]]: 2D list representing the adjacency matrix.
        """
        from .physics import _unpack_edge_weight

        n = self.n
        adj = np.full((n, n), np.inf)
        np.fill_diagonal(adj, 0)

        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1)
            nu = self.graph.nodes[u]["data"]
            nv = self.graph.nodes[v]["data"]
            mult, q_u, q_v = _unpack_edge_weight(
                w, u, v, nu.is_flavor, nv.is_flavor
            )
            adj[u][v] = float(mult * q_u)
            adj[v][u] = float(mult * q_v)
        return adj.tolist()

    def copy(self) -> CoreQuiver:
        """Return a deep copy of the quiver.

        Returns:
            CoreQuiver: Deep copy of this quiver instance.
        """
        return copy.deepcopy(self)

    def drop_zeros(self, inplace: bool = True) -> CoreQuiver:
        """Remove nodes with rank 0 (or N == 0) and re-index remaining nodes.

        Args:
            inplace (bool): If True, mutate this quiver in place and return
                `self`. If False, return a pruned copy without modifying
                `self`. Defaults to True.

        Returns:
            CoreQuiver: The pruned quiver instance.
        """
        target = self if inplace else self.copy()
        nodes_to_remove = [
            n
            for n, data in target.graph.nodes(data=True)
            if data["data"].N == 0 or data["data"].rank == 0
        ]

        if not nodes_to_remove:
            return target

        target.graph.remove_nodes_from(nodes_to_remove)

        mapping = {
            old_idx: new_idx
            for new_idx, old_idx in enumerate(sorted(target.graph.nodes()))
        }
        target.graph = nx.relabel_nodes(target.graph, mapping)
        return target

    def __len__(self) -> int:
        """Return the number of nodes in the quiver.

        Returns:
            int: Total node count.
        """
        return self.graph.number_of_nodes()

    def __iter__(self) -> Iterator[QuiverNode]:
        """Iterate over the QuiverNode instances in sorted node index order.

        Returns:
            Iterator[QuiverNode]: Iterator over `QuiverNode` instances.
        """
        return iter(self.nodes)

    def __contains__(self, item: int | QuiverNode) -> bool:
        """Check whether a node index or QuiverNode belongs to the quiver.

        Args:
            item (int | QuiverNode): Graph vertex index or `QuiverNode`
                instance.

        Returns:
            bool: True if `item` is present in the quiver, False otherwise.
        """
        if isinstance(item, QuiverNode):
            return any(
                data["data"] is item or data["data"] == item
                for _, data in self.graph.nodes(data=True)
            )
        return item in self.graph

    def __getitem__(self, node_id: int) -> QuiverNode:
        """Return the QuiverNode stored at graph vertex `node_id`.

        Args:
            node_id (int): Graph vertex identifier.

        Returns:
            QuiverNode: The node data stored at `node_id`.

        Raises:
            KeyError: If `node_id` is not a vertex in `self.graph`.
        """
        if node_id not in self.graph:
            raise KeyError(f"Node index {node_id} not found in quiver.")
        return self.graph.nodes[node_id]["data"]
