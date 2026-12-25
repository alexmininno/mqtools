"""Free spinor magnetic quivers, Spin(N) SQCD quivers, and implosion builders.

Implements orthosymplectic free spinor magnetic quivers `Q_2`, `Q_4`, `Q_8`,
and `Q_16`, polymerized finite- and infinite-coupling `Spin(N)` SQCD magnetic
quivers (`0 <= N <= 7`, Akhond--Bennett--Hanany `arXiv:2608.11482`), and
universal or leg-wise hyper-Kahler implosion quivers (Bourget--Dancer--
Grimminger--Hanany--Kirwan--Zhong `arXiv:2103.05458` and `arXiv:2112.10825`).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ..core import QuiverNode
from ..physics import _unpack_edge_channels
from ..quiver import Quiver


if TYPE_CHECKING:
    from ..union import QuiverUnion


__all__ = [
    "implosion_quiver",
    "spin_magnetic_quiver",
    "spinor_free_quiver",
]


def _require_int(value: Any, name: str) -> int:
    """Validate that `value` is a non-boolean integer.

    Args:
        value (Any): Candidate integer parameter.
        name (str): Parameter name for error messages.

    Returns:
        int: Validated Python `int`.

    Raises:
        TypeError: If `value` is a `bool` or not an `int`.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}: {value!r}."
        )
    return value


def _d(k: int) -> QuiverNode:
    """Create a `D_k = SO(2k)` gauge node.

    Args:
        k (int): Cartan rank `k >= 1`.

    Returns:
        QuiverNode: Orthogonal gauge node `SO(2k)`.
    """
    return QuiverNode(N=2 * k, algebra="SO")


def _c(k: int) -> QuiverNode:
    """Create a `C_k = USp(2k)` gauge node.

    Args:
        k (int): Cartan rank `k >= 1`.

    Returns:
        QuiverNode: Symplectic gauge node `USp(2k)`.
    """
    return QuiverNode(N=2 * k, algebra="USp")


def _u(k: int, *, is_flavor: bool = False) -> QuiverNode:
    """Create a `U(k)` gauge or flavor node.

    Args:
        k (int): Unitary rank `k >= 1`.
        is_flavor (bool, optional): Whether the node is a flavor node.
            Defaults to `False`.

    Returns:
        QuiverNode: Unitary node `U(k)` or `[U(k)]`.
    """
    return QuiverNode(rank=k, algebra="U", is_flavor=is_flavor)


def _os_quiver(
    nodes: list[QuiverNode],
    edges: list[tuple[int, int, int]],
) -> Quiver:
    """Build an orthosymplectic `Quiver` with `graph_type='OS'`.

    Args:
        nodes (list[QuiverNode]): Ordered gauge/flavor node specifications.
        edges (list[tuple[int, int, int]]): `(u, v, weight)` edge triples.

    Returns:
        Quiver: Initialized `Quiver` with `graph_type="OS"`.
    """
    return Quiver(nodes, edges, graph_type="OS")


def _wrap_multi_cone(
    cones: list[Quiver],
    *,
    return_union: bool,
    intersections: dict[frozenset[int], Quiver] | None = None,
    label: str | None = None,
) -> QuiverUnion | list[Quiver]:
    """Package multi-cone magnetic quivers as `QuiverUnion` or `list[Quiver]`.

    Args:
        cones (list[Quiver]): Irreducible cone quivers.
        return_union (bool): If `True`, wrap in `QuiverUnion`; otherwise return
            `cones` as a list.
        intersections (dict[frozenset[int], Quiver] | None, optional): Explicit
            intersection quivers indexed by cone index subsets. Defaults to
            `None`.
        label (str | None, optional): Optional union label. Defaults to `None`.

    Returns:
        QuiverUnion | list[Quiver]: Multi-cone union or plain list of cones.
    """
    if not return_union:
        return cones
    from ..union import QuiverUnion

    return QuiverUnion(cones, intersections=intersections, label=label)


def spinor_free_quiver(n_s: int) -> Quiver:
    """Construct the free spinor magnetic quiver `Q_{n_s}` for `Spin(0)`.

    Builds the smooth orthosymplectic building-block quivers from Table 1 of
    `arXiv:2608.11482` whose Coulomb branches equal flat quaternionic space
    `H^{n_s}` (`dim_cb == n_s`) for `n_s in {2, 4, 8, 16}`:

    * `n_s == 2`: `D_1 - D_1` (`dim_cb == 2`).
    * `n_s == 4`: `C_1` star with three `D_1` leaves (`dim_cb == 4`).
    * `n_s == 8`: `D_2` star with three `C_1 - D_1` legs (`dim_cb == 8`).
    * `n_s == 16`: `D_3` hub with two `C_2 - D_2 - C_1 - D_1` legs and one
      `C_1` leaf (`dim_cb == 16`).

    Args:
        n_s (int): Number of free spinor hypermultiplets (`2`, `4`, `8`, or
            `16`).

    Returns:
        Quiver: Orthosymplectic magnetic quiver `Q_{n_s}` tagged with
        `q.graph.graph["spinor_block_ns"] = n_s`.

    Raises:
        TypeError: If `n_s` is not an integer.
        ValueError: If `n_s` is not in `(2, 4, 8, 16)`.
    """
    ns = _require_int(n_s, "n_s")
    if ns == 2:
        q = _os_quiver([_d(1), _d(1)], [(0, 1, 1)])
    elif ns == 4:
        q = _os_quiver(
            [_d(1), _c(1), _d(1), _d(1)],
            [(0, 1, 1), (1, 2, 1), (1, 3, 1)],
        )
    elif ns == 8:
        q = _os_quiver(
            [_d(2), _c(1), _d(1), _c(1), _d(1), _c(1), _d(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (0, 3, 1),
                (3, 4, 1),
                (0, 5, 1),
                (5, 6, 1),
            ],
        )
    elif ns == 16:
        q = _os_quiver(
            [
                _d(3),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
                _c(1),
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (0, 5, 1),
                (5, 6, 1),
                (6, 7, 1),
                (7, 8, 1),
                (0, 9, 1),
            ],
        )
    else:
        raise ValueError(
            f"spinor_free_quiver requires n_s in (2, 4, 8, 16), got {ns}."
        )
    q.graph.graph["spinor_block_ns"] = ns
    return q


def _spin2_quiver(n_s: int) -> Quiver:
    """Construct `Spin(2)` magnetic quivers from Tables 2 and 3.

    Args:
        n_s (int): Number of spinor hypermultiplets
            (`n_s in {4, 5, 6, 8, 9, 10, 12, 16, 17, 18, 20, 24, 32}`).

    Returns:
        Quiver: Magnetic quiver with `CB = a_{n_s - 1}` (`dim_cb == n_s - 1`).

    Raises:
        ValueError: If `n_s` is not a supported `Spin(2)` spinor count.
    """
    if n_s == 4:
        return _os_quiver([_u(1), _d(1), _u(1)], [(0, 1, 1), (1, 2, 1)])
    if n_s == 5:
        q = _os_quiver(
            [_u(1, is_flavor=True), _u(1), _c(1), _d(1), _d(1)],
            [(1, 2, 1), (2, 3, 1), (2, 4, 1)],
        )
        q.add_edge(1, 0, 1, charges=(2, 1))
        q.compute_excess()
        q.compute_connection()
        return q
    if n_s == 6:
        return _os_quiver(
            [_u(1), _d(1), _c(1), _d(1), _d(1)],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1), (2, 4, 1)],
        )
    if n_s == 8:
        return _os_quiver(
            [_d(1), _d(1), _c(1), _d(1), _c(1), _d(1), _d(1)],
            [
                (0, 2, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (4, 6, 1),
            ],
        )
    if n_s == 9:
        q = _os_quiver(
            [
                _u(1, is_flavor=True),
                _u(1),
                _c(1),
                _d(2),
                _c(1),
                _d(1),
                _c(1),
                _d(1),
            ],
            [
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (3, 6, 1),
                (6, 7, 1),
            ],
        )
        q.add_edge(1, 0, 1, charges=(2, 1))
        q.compute_excess()
        q.compute_connection()
        return q
    if n_s == 10:
        return _os_quiver(
            [_u(1), _d(1), _c(1), _d(2), _c(1), _d(1), _c(1), _d(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (3, 6, 1),
                (6, 7, 1),
            ],
        )
    if n_s == 12:
        return _os_quiver(
            [
                _d(1),
                _d(1),
                _c(1),
                _d(1),
                _c(1),
                _d(2),
                _c(1),
                _d(1),
                _c(1),
                _d(1),
            ],
            [
                (0, 2, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (5, 6, 1),
                (6, 7, 1),
                (5, 8, 1),
                (8, 9, 1),
            ],
        )
    if n_s == 16:
        return _os_quiver(
            [
                _d(1),
                _c(1),
                _d(1),
                _c(1),
                _d(2),
                _c(1),
                _d(1),
                _c(1),
                _d(2),
                _c(1),
                _d(1),
                _c(1),
                _d(1),
            ],
            [
                (0, 1, 1),
                (1, 4, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (5, 6, 1),
                (6, 7, 1),
                (7, 8, 1),
                (8, 9, 1),
                (9, 10, 1),
                (8, 11, 1),
                (11, 12, 1),
            ],
        )
    if n_s == 17:
        # Q_16 with outer D_1 (node 4) replaced by U(1) -(2,1)- [U(1)]
        q = _os_quiver(
            [
                _d(3),
                _c(2),
                _d(2),
                _c(1),
                _u(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
                _c(1),
                _u(1, is_flavor=True),
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (0, 5, 1),
                (5, 6, 1),
                (6, 7, 1),
                (7, 8, 1),
                (0, 9, 1),
            ],
        )
        q.add_edge(4, 10, 1, charges=(2, 1))
        q.compute_excess()
        q.compute_connection()
        return q
    if n_s == 18:
        q = spinor_free_quiver(16)
        q.graph.graph.pop("spinor_block_ns", None)
        q.graph.add_node(10, data=_u(1))
        q.add_edge(4, 10, 1)
        q.compute_excess()
        q.compute_connection()
        return q
    if n_s == 20:
        q = spinor_free_quiver(16)
        q.graph.graph.pop("spinor_block_ns", None)
        q.graph.add_node(10, data=_c(1))
        q.graph.add_node(11, data=_d(1))
        q.graph.add_node(12, data=_d(1))
        q.add_edge(4, 10, 1)
        q.add_edge(10, 11, 1)
        q.add_edge(10, 12, 1)
        q.compute_excess()
        q.compute_connection()
        return q
    if n_s == 24:
        q = spinor_free_quiver(16)
        q.graph.graph.pop("spinor_block_ns", None)
        extra = [_c(1), _d(2), _c(1), _d(1), _c(1), _d(1)]
        for idx_off, nd in enumerate(extra, start=10):
            q.graph.add_node(idx_off, data=nd)
        for u_e, v_e in (
            (4, 10),
            (10, 11),
            (11, 12),
            (12, 13),
            (11, 14),
            (14, 15),
        ):
            q.add_edge(u_e, v_e, 1)
        q.compute_excess()
        q.compute_connection()
        return q
    if n_s == 32:
        # Two copies of (Q_16 minus one outer D_1) sharing central D_1 (node 0)
        nodes = [_d(1)]
        edges: list[tuple[int, int, int]] = []
        for arm in range(2):
            base = 1 + 9 * arm
            # base+0: C1, +1: D2, +2: C2, +3: D3, +4: C1(leaf),
            # +5: C2, +6: D2, +7: C1, +8: D1
            nodes.extend([
                _c(1),
                _d(2),
                _c(2),
                _d(3),
                _c(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
            ])
            edges.extend([
                (0, base, 1),
                (base, base + 1, 1),
                (base + 1, base + 2, 1),
                (base + 2, base + 3, 1),
                (base + 3, base + 4, 1),
                (base + 3, base + 5, 1),
                (base + 5, base + 6, 1),
                (base + 6, base + 7, 1),
                (base + 7, base + 8, 1),
            ])
        return _os_quiver(nodes, edges)
    raise ValueError(
        "Unsupported n_s for Spin(2): expected one of "
        "(4, 5, 6, 8, 9, 10, 12, 16, 17, 18, 20, 24, 32), "
        f"got {n_s}."
    )


def _spin3_quiver(n_s: int) -> Quiver:
    """Construct `Spin(3)` magnetic quivers from Table 4.

    Args:
        n_s (int): Number of spinor hypermultiplets
            (`n_s in {5, 6, 8, 9, 10, 12, 16}`).

    Returns:
        Quiver: Magnetic quiver with `CB = d_{n_s}` (`dim_cb == 2*n_s - 3`).

    Raises:
        ValueError: If `n_s` is not a supported `Spin(3)` spinor count.
    """
    if n_s == 5:
        return _os_quiver(
            [_d(2), _u(1), _c(1), _d(1), _c(1), _d(1)],
            [(0, 1, 1), (0, 2, 1), (2, 3, 1), (0, 4, 1), (4, 5, 1)],
        )
    if n_s == 6:
        return _os_quiver(
            [_d(2), _c(1), _d(1), _c(1), _d(1), _c(1), _d(1), _d(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (0, 3, 1),
                (3, 4, 1),
                (0, 5, 1),
                (5, 6, 1),
                (5, 7, 1),
            ],
        )
    if n_s == 8:
        return _os_quiver(
            [
                _d(2),
                _c(1),
                _d(1),
                _c(1),
                _d(1),
                _c(1),
                _d(2),
                _c(1),
                _d(1),
                _c(1),
                _d(1),
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (0, 3, 1),
                (3, 4, 1),
                (0, 5, 1),
                (5, 6, 1),
                (6, 7, 1),
                (7, 8, 1),
                (6, 9, 1),
                (9, 10, 1),
            ],
        )
    if n_s == 9:
        return _os_quiver(
            [
                _d(3),
                _c(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
                _c(2),
                _d(2),
                _u(1),
            ],
            [
                (0, 1, 1),
                (0, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (0, 6, 1),
                (6, 7, 1),
                (7, 8, 1),
            ],
        )
    if n_s == 10:
        return _os_quiver(
            [
                _d(3),
                _c(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
                _d(1),
            ],
            [
                (0, 1, 1),
                (0, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (0, 6, 1),
                (6, 7, 1),
                (7, 8, 1),
                (8, 9, 1),
                (8, 10, 1),
            ],
        )
    if n_s == 12:
        return _os_quiver(
            [
                _d(3),
                _c(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
                _c(2),
                _d(2),
                _c(1),
                _d(2),
                _c(1),
                _d(1),
                _c(1),
                _d(1),
            ],
            [
                (0, 1, 1),
                (0, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (0, 6, 1),
                (6, 7, 1),
                (7, 8, 1),
                (8, 9, 1),
                (9, 10, 1),
                (10, 11, 1),
                (9, 12, 1),
                (12, 13, 1),
            ],
        )
    if n_s == 16:
        nodes = [_c(1)]
        edges: list[tuple[int, int, int]] = []
        for arm in range(2):
            base = 1 + 8 * arm
            nodes.extend([
                _d(2),
                _c(2),
                _d(3),
                _c(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
            ])
            edges.extend([
                (0, base, 1),
                (base, base + 1, 1),
                (base + 1, base + 2, 1),
                (base + 2, base + 3, 1),
                (base + 2, base + 4, 1),
                (base + 4, base + 5, 1),
                (base + 5, base + 6, 1),
                (base + 6, base + 7, 1),
            ])
        return _os_quiver(nodes, edges)
    raise ValueError(
        "Unsupported n_s for Spin(3): expected one of "
        f"(5, 6, 8, 9, 10, 12, 16), got {n_s}."
    )


def _spin4_quiver(n_s: int | tuple[int, int]) -> Quiver:
    """Construct `Spin(4)` magnetic quivers from Table 5.

    Args:
        n_s (int | tuple[int, int]): Chiral spinor pair `(N_S, N_C)` (or
            symmetric integer `k` treated as `(k, k)`).

    Returns:
        Quiver: Magnetic quiver with `CB = d_{N_S} x d_{N_C}`.

    Raises:
        TypeError: If `n_s` is neither an `int` nor a 2-tuple of `int`.
        ValueError: If `(N_S, N_C)` is not a supported `Spin(4)` pair.
    """
    if isinstance(n_s, tuple):
        if len(n_s) != 2:
            raise ValueError(
                f"Spin(4) spinor tuple must have length 2, got {n_s!r}."
            )
        ns_a = _require_int(n_s[0], "n_s[0]")
        ns_b = _require_int(n_s[1], "n_s[1]")
    else:
        ns_val = _require_int(n_s, "n_s")
        ns_a, ns_b = ns_val, ns_val

    pair = (min(ns_a, ns_b), max(ns_a, ns_b))
    if pair == (2, 3):
        return _os_quiver(
            [_d(1), _c(1), _u(1), _d(1)],
            [(0, 1, 1), (1, 2, 2), (2, 3, 1)],
        )
    if pair == (3, 3):
        return _os_quiver(
            [_d(1), _c(1), _d(1), _c(1), _d(1), _d(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (1, 5, 1),
                (5, 3, 1),
            ],
        )
    if pair == (4, 4):
        return _os_quiver(
            [
                _d(2),
                _c(1),
                _d(1),
                _c(1),
                _d(1),
                _c(1),
                _d(1),
                _c(1),
                _d(1),
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (0, 3, 1),
                (3, 4, 1),
                (0, 5, 1),
                (5, 6, 1),
                (0, 7, 1),
                (7, 8, 1),
            ],
        )
    if pair == (4, 5):
        return _os_quiver(
            [_d(1), _c(1), _d(2), _c(2), _d(3), _c(1), _c(1), _u(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (4, 6, 1),
                (4, 7, 1),
            ],
        )
    if pair == (5, 5):
        return _os_quiver(
            [
                _d(1),
                _c(2),
                _d(1),
                _d(3),
                _c(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (1, 3, 1),
                (3, 4, 1),
                (3, 5, 1),
                (5, 6, 1),
                (6, 7, 1),
                (7, 8, 1),
            ],
        )
    if pair == (6, 6):
        return _os_quiver(
            [
                _d(3),
                _c(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
                _c(1),
                _d(1),
            ],
            [
                (0, 1, 1),
                (0, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (0, 6, 1),
                (6, 7, 1),
                (7, 8, 1),
                (8, 9, 1),
                (7, 10, 1),
                (10, 11, 1),
            ],
        )
    if pair == (8, 8):
        nodes = [_d(2)]
        edges: list[tuple[int, int, int]] = []
        for arm in range(2):
            base = 1 + 7 * arm
            nodes.extend([
                _c(2),
                _d(3),
                _c(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
            ])
            edges.extend([
                (0, base, 1),
                (base, base + 1, 1),
                (base + 1, base + 2, 1),
                (base + 1, base + 3, 1),
                (base + 3, base + 4, 1),
                (base + 4, base + 5, 1),
                (base + 5, base + 6, 1),
            ])
        return _os_quiver(nodes, edges)
    raise ValueError(
        "Unsupported chiral spinor counts n_s for Spin(4): expected one of "
        "{(2, 3), (3, 3), (4, 4), (5, 4), (5, 5), (6, 6), (8, 8)}, "
        f"got {n_s!r}."
    )


def _spin5_quiver(
    n_s: int,
    *,
    infinite_coupling: bool,
    return_union: bool,
) -> Quiver | QuiverUnion | list[Quiver]:
    """Construct `Spin(5)` magnetic quivers from Section 3.3.2.

    Args:
        n_s (int): Number of spinor hypermultiplets (`n_s in {4, 5, 6, 8}`).
        infinite_coupling (bool): If `True`, return the 5d infinite-coupling
            magnetic quiver (`n_s in {4, 5, 6}`).
        return_union (bool): Whether multi-cone results return `QuiverUnion`.

    Returns:
        Quiver | QuiverUnion | list[Quiver]: Single-cone `Quiver` or 2-cone
        union/list for `n_s == 4`.

    Raises:
        ValueError: If `(n_s, infinite_coupling)` is unsupported.
    """
    fc_cone4 = _os_quiver(
        [_d(1), _d(1), _c(1), _c(1), _d(1), _d(1)],
        [(0, 2, 1), (1, 2, 1), (2, 3, 2), (3, 4, 1), (3, 5, 1)],
    )
    d4_inter = _os_quiver(
        [_c(1), _d(1), _d(1), _d(1), _d(1)],
        [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)],
    )
    if not infinite_coupling:
        if n_s == 4:
            return _wrap_multi_cone(
                [fc_cone4, fc_cone4.copy()],
                return_union=return_union,
                intersections={frozenset({0, 1}): d4_inter},
                label="Spin(5)+4S_FC",
            )
        if n_s == 5:
            return _os_quiver(
                [_d(1), _c(1), _d(2), _c(2), _d(2), _c(1), _d(1)],
                [
                    (0, 1, 1),
                    (1, 2, 1),
                    (2, 3, 1),
                    (3, 4, 1),
                    (4, 5, 1),
                    (5, 6, 1),
                    (6, 3, 1),
                ],
            )
        if n_s == 6:
            return _os_quiver(
                [
                    _d(1),
                    _c(1),
                    _d(2),
                    _c(2),
                    _d(3),
                    _c(1),
                    _c(1),
                    _d(1),
                    _c(1),
                    _d(1),
                ],
                [
                    (0, 1, 1),
                    (1, 2, 1),
                    (2, 3, 1),
                    (3, 4, 1),
                    (4, 5, 1),
                    (4, 6, 1),
                    (6, 7, 1),
                    (4, 8, 1),
                    (8, 9, 1),
                ],
            )
        if n_s == 8:
            return _os_quiver(
                [
                    _d(1),
                    _c(1),
                    _d(2),
                    _c(2),
                    _d(3),
                    _c(1),
                    _c(2),
                    _d(3),
                    _c(1),
                    _c(2),
                    _d(2),
                    _c(1),
                    _d(1),
                ],
                [
                    (0, 1, 1),
                    (1, 2, 1),
                    (2, 3, 1),
                    (3, 4, 1),
                    (4, 5, 1),
                    (4, 6, 1),
                    (6, 7, 1),
                    (7, 8, 1),
                    (7, 9, 1),
                    (9, 10, 1),
                    (10, 11, 1),
                    (11, 12, 1),
                ],
            )
        raise ValueError(
            "Unsupported n_s for finite-coupling Spin(5): expected one of "
            f"(4, 5, 6, 8), got {n_s}."
        )

    if n_s == 4:
        ic_cone = _os_quiver(
            [_d(1), _d(1), _c(1), _u(2), _u(1), _u(1)],
            [(0, 2, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (3, 5, 1)],
        )
        ic_cone.add_matter(3, "antisymmetric", count=1)
        ic_cone.compute_excess()
        ic_cone.compute_connection()
        return _wrap_multi_cone(
            [fc_cone4, ic_cone],
            return_union=return_union,
            intersections={frozenset({0, 1}): d4_inter},
            label="Spin(5)+4S_IC",
        )
    if n_s == 5:
        return _os_quiver(
            [_d(1), _c(1), _d(2), _c(2), _d(2), _c(1), _u(1), _u(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (3, 6, 1),
                (6, 7, 1),
                (7, 5, 1),
            ],
        )
    if n_s == 6:
        return _os_quiver(
            [
                _d(1),
                _c(1),
                _d(2),
                _c(2),
                _d(3),
                _c(1),
                _d(1),
                _c(2),
                _u(2),
                _u(1),
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (5, 6, 1),
                (4, 7, 1),
                (7, 8, 1),
                (8, 9, 1),
            ],
        )
    raise ValueError(
        "Unsupported n_s for infinite-coupling Spin(5): expected one of "
        f"(4, 5, 6), got {n_s}."
    )


def _spin6_quiver(
    n_s: int,
    *,
    return_union: bool,
) -> Quiver | QuiverUnion | list[Quiver]:
    """Construct finite-coupling `Spin(6)` magnetic quivers (Section 3.4.1).

    Args:
        n_s (int): Number of spinor hypermultiplets (`n_s in {5, 6, 8}`).
        return_union (bool): Whether multi-cone results return `QuiverUnion`.

    Returns:
        Quiver | QuiverUnion | list[Quiver]: 2-cone union/list for `n_s in
        {5, 6}` or single `Quiver` for `n_s == 8`.

    Raises:
        ValueError: If `n_s` is not in `(5, 6, 8)`.
    """
    if n_s == 5:
        baryonic = _os_quiver(
            [_c(1), _d(1), _d(1), _d(1), _c(1)],
            [(0, 1, 1), (0, 2, 1), (0, 3, 1), (3, 4, 3)],
        )
        mesonic = _os_quiver(
            [_d(1), _c(1), _d(2), _c(1), _u(1)],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 2, 1)],
        )
        return _wrap_multi_cone(
            [baryonic, mesonic],
            return_union=return_union,
            intersections={frozenset({0, 1}): _spin2_quiver(5)},
            label="Spin(6)+5S_FC",
        )
    if n_s == 6:
        baryonic = _os_quiver(
            [_d(1), _c(1), _d(2), _c(1), _d(1), _c(1), _d(1), _c(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (2, 5, 1),
                (5, 6, 1),
                (6, 7, 1),
                (7, 3, 2),
            ],
        )
        mesonic = _os_quiver(
            [_d(1), _c(1), _d(2), _c(2), _d(1), _c(1), _d(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (3, 5, 2),
                (5, 6, 1),
            ],
        )
        q_inter6 = _os_quiver(
            [_d(1), _c(1), _d(2), _c(1), _d(1), _c(1), _d(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (2, 5, 1),
                (5, 4, 1),
                (5, 6, 1),
            ],
        )
        return _wrap_multi_cone(
            [baryonic, mesonic],
            return_union=return_union,
            intersections={frozenset({0, 1}): q_inter6},
            label="Spin(6)+6S_FC",
        )
    if n_s == 8:
        return _os_quiver(
            [
                _d(1),
                _c(1),
                _d(2),
                _c(2),
                _d(3),
                _c(1),
                _c(1),
                _c(2),
                _d(2),
                _c(1),
                _d(1),
            ],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (4, 6, 1),
                (4, 7, 1),
                (7, 8, 1),
                (8, 9, 1),
                (9, 10, 1),
            ],
        )
    raise ValueError(
        "Unsupported n_s for finite-coupling Spin(6): expected one of "
        f"(5, 6, 8), got {n_s}."
    )


def _spin7_quiver(
    n_s: int,
    *,
    infinite_coupling: bool,
    return_union: bool,
) -> Quiver | QuiverUnion | list[Quiver]:
    """Construct `Spin(7)` magnetic quivers from Section 3.4.2.

    Args:
        n_s (int): Number of spinor hypermultiplets (`n_s in {3, 4}`).
        infinite_coupling (bool): If `True`, construct the 5d
            infinite-coupling magnetic quiver.
        return_union (bool): Whether multi-cone results return `QuiverUnion`.

    Returns:
        Quiver | QuiverUnion | list[Quiver]: Single-cone `Quiver` for `n_s ==
        3` or 2-cone union/list for `n_s == 4`.

    Raises:
        ValueError: If `n_s` is not in `(3, 4)`.
    """
    if n_s == 3:
        if not infinite_coupling:
            return _os_quiver(
                [_d(1), _c(1), _d(2), _c(1), _d(1)],
                [(0, 1, 1), (1, 2, 1), (2, 3, 2), (3, 4, 1)],
            )
        q_ic3 = _os_quiver(
            [_d(1), _c(1), _d(2), _u(2), _u(1)],
            [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1)],
        )
        q_ic3.add_matter(3, "antisymmetric", count=2)
        q_ic3.compute_excess()
        q_ic3.compute_connection()
        return q_ic3

    if n_s == 4:
        cone1 = _os_quiver(
            [_d(1), _c(1), _d(2), _c(2), _c(1), _d(2), _c(1), _d(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 2),
                (3, 5, 1),
                (5, 6, 1),
                (6, 7, 1),
            ],
        )
        q_inter = _os_quiver(
            [_d(1), _c(1), _d(2), _c(1), _d(2), _c(1), _d(1), _c(1)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (5, 6, 1),
                (2, 7, 1),
                (7, 4, 1),
            ],
        )
        if not infinite_coupling:
            cone2 = _os_quiver(
                [
                    _d(1),
                    _c(1),
                    _d(2),
                    _c(1),
                    _d(2),
                    _c(1),
                    _d(1),
                    _c(1),
                    _c(1),
                ],
                [
                    (0, 1, 1),
                    (1, 2, 1),
                    (2, 3, 1),
                    (3, 4, 1),
                    (4, 5, 1),
                    (5, 6, 1),
                    (2, 7, 1),
                    (7, 8, 2),
                    (8, 4, 1),
                ],
            )
            return _wrap_multi_cone(
                [cone1, cone2],
                return_union=return_union,
                intersections={frozenset({0, 1}): q_inter},
                label="Spin(7)+4S_FC",
            )

        ic_cone2 = _os_quiver(
            [_d(1), _c(1), _d(2), _c(2), _d(2), _c(1), _d(1), _u(2)],
            [
                (0, 1, 1),
                (1, 2, 1),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (5, 6, 1),
                (3, 7, 1),
            ],
        )
        ic_cone2.add_matter(7, "antisymmetric", count=1)
        ic_cone2.compute_excess()
        ic_cone2.compute_connection()
        return _wrap_multi_cone(
            [cone1, ic_cone2],
            return_union=return_union,
            intersections={frozenset({0, 1}): q_inter},
            label="Spin(7)+4S_IC",
        )

    raise ValueError(
        f"Unsupported n_s for Spin(7): expected 3 or 4, got {n_s}."
    )


def spin_magnetic_quiver(
    N: int,
    n_s: int | tuple[int, int] = 0,
    n_v: int = 0,
    *,
    infinite_coupling: bool = False,
    return_union: bool = True,
) -> Quiver | QuiverUnion | list[Quiver]:
    """Construct a `Spin(N)` SQCD magnetic quiver with spinor matter.

    Implements the polymerized finite- and infinite-coupling magnetic quivers
    for `Spin(N)` gauge theories with spinor hypermultiplets from
    `arXiv:2608.11482` (`N in {0, 2, 3, 4, 5, 6, 7}`, `n_v == 0`). Multi-cone
    Higgs branches return a `QuiverUnion` equipped with their explicit
    intersection quivers (`Spin(5)` with `n_s == 4`, `Spin(6)` with
    `n_s in {5, 6}`, and `Spin(7)` with `n_s == 4`) or `list[Quiver]` when
    `return_union=False`.

    Args:
        N (int): Defining orthogonal dimension of `Spin(N)`
            (`N in {0, 2, 3, 4, 5, 6, 7}`).
        n_s (int | tuple[int, int], optional): Number of spinor
            hypermultiplets, or `(N_S, N_C)` chiral spinor pair for `Spin(4)`.
            Defaults to `0`.
        n_v (int, optional): Number of vector hypermultiplets (`0` for the
            pure-spinor catalog of `arXiv:2608.11482`). Defaults to `0`.
        infinite_coupling (bool, optional): If `True`, construct the 5d
            infinite-coupling magnetic quiver (supported for `Spin(5)` with
            `n_s in {4, 5, 6}` and `Spin(7)` with `n_s in {3, 4}`). Defaults
            to `False`.
        return_union (bool, optional): If `True`, wrap multi-cone results in a
            `QuiverUnion`; if `False`, return `list[Quiver]`. Defaults to
            `True`.

    Returns:
        Quiver | QuiverUnion | list[Quiver]: Magnetic quiver or multi-cone
        union describing the electric Higgs branch.

    Raises:
        TypeError: If `N`, `n_v`, or `n_s` has an invalid type.
        ValueError: If `(N, n_s, n_v, infinite_coupling)` is not in the
            supported `arXiv:2608.11482` catalog.
    """
    n_val = _require_int(N, "N")
    nv_val = _require_int(n_v, "n_v")
    if nv_val < 0:
        raise ValueError(f"n_v must be >= 0, got {nv_val}.")
    if nv_val != 0:
        raise ValueError(
            f"spin_magnetic_quiver currently supports pure-spinor (n_v=0) "
            f"quivers from arXiv:2608.11482 for Spin(N) with N in "
            f"(0, 2, 3, 4, 5, 6, 7), got N={n_val}, n_s={n_s!r}, n_v={nv_val}."
        )

    if n_val == 0:
        if infinite_coupling:
            raise ValueError(
                "infinite_coupling=True is not applicable to free Spin(0)."
            )
        if isinstance(n_s, tuple):
            raise ValueError(
                f"Spin(0) expects an integer n_s in (2, 4, 8, 16), got {n_s!r}."
            )
        return spinor_free_quiver(_require_int(n_s, "n_s"))

    if n_val == 4:
        if infinite_coupling:
            raise ValueError(
                "infinite_coupling=True is not tabulated for Spin(4) in "
                "arXiv:2608.11482 (supported for Spin(5) and Spin(7))."
            )
        return _spin4_quiver(n_s)

    if isinstance(n_s, tuple):
        raise ValueError(
            f"Chiral spinor tuple n_s={n_s!r} is only supported for Spin(4), "
            f"got Spin({n_val})."
        )
    ns_int = _require_int(n_s, "n_s")

    if n_val == 2:
        if infinite_coupling:
            raise ValueError(
                "infinite_coupling=True is not applicable to Spin(2)."
            )
        return _spin2_quiver(ns_int)
    if n_val == 3:
        if infinite_coupling:
            raise ValueError(
                "infinite_coupling=True is not tabulated for Spin(3) in "
                "arXiv:2608.11482 (supported for Spin(5) and Spin(7))."
            )
        return _spin3_quiver(ns_int)
    if n_val == 5:
        return _spin5_quiver(
            ns_int,
            infinite_coupling=infinite_coupling,
            return_union=return_union,
        )
    if n_val == 6:
        if infinite_coupling:
            raise ValueError(
                "infinite_coupling=True is not tabulated for Spin(6) in "
                "arXiv:2608.11482 (supported for Spin(5) and Spin(7))."
            )
        return _spin6_quiver(ns_int, return_union=return_union)
    if n_val == 7:
        return _spin7_quiver(
            ns_int,
            infinite_coupling=infinite_coupling,
            return_union=return_union,
        )

    raise ValueError(
        f"Unsupported Spin(N) group Spin({n_val}); supported N values in "
        "arXiv:2608.11482 are N in (0, 2, 3, 4, 5, 6, 7)."
    )


def _universal_su_implosion(n: int) -> Quiver:
    """Construct the universal hyper-Kahler implosion quiver for `SU(n)`.

    Builds the unframed unitary quiver `U(1) - U(2) - ... - U(n-1)` with a
    bouquet of `n` `U(1)` gauge nodes attached to `U(n-1)`, giving
    `dim_cb == (n^2 + n - 2) // 2`.

    Args:
        n (int): Special unitary parameter `n >= 2`.

    Returns:
        Quiver: Universal `SU(n)` implosion magnetic quiver.
    """
    nodes = [_u(r) for r in range(1, n)] + [_u(1) for _ in range(n)]
    edges = [(i, i + 1, 1) for i in range(n - 2)]
    apex = n - 2
    for b_idx in range(n - 1, 2 * n - 1):
        edges.append((apex, b_idx, 1))
    q = Quiver(nodes, edges)
    q.graph.graph["implosion_group"] = f"SU({n})"
    return q


def _universal_so_even_implosion(n: int) -> Quiver:
    """Construct the universal hyper-Kahler implosion quiver for `SO(2n)`.

    Builds the alternating orthosymplectic tail
    `SO(2) - USp(2) - ... - SO(2n-2) - USp(2n-2)` coupled to a bouquet of `n`
    `U(1)` gauge nodes on `USp(2n-2)` (`arXiv:2103.05458` Section 2), giving
    `dim_cb == n^2`.

    Args:
        n (int): Cartan rank `n >= 2` of `SO(2n)`.

    Returns:
        Quiver: Universal `SO(2n)` implosion magnetic quiver.
    """
    nodes: list[QuiverNode] = []
    for k in range(1, n):
        nodes.append(_d(k))
        nodes.append(_c(k))
    apex = len(nodes) - 1
    edges = [(i, i + 1, 1) for i in range(apex)]
    for _ in range(n):
        b_idx = len(nodes)
        nodes.append(_u(1))
        edges.append((apex, b_idx, 1))
    q = _os_quiver(nodes, edges)
    q.graph.graph["implosion_group"] = f"SO({2 * n})"
    return q


def _parse_implosion_group_string(group: str) -> Quiver:
    """Parse a Lie group or Cartan token into its universal implosion quiver.

    Args:
        group (str): Group or Cartan string (`"SU(n)"`, `"SL(n)"`, `"A_r"`,
            `"SO(2n)"`, `"Spin(2n)"`, or `"D_n"`).

    Returns:
        Quiver: Universal hyper-Kahler implosion magnetic quiver.

    Raises:
        ValueError: If `group` is empty or unsupported.
    """
    compact = re.sub(r"\s+", "", group.strip())
    if not compact:
        raise ValueError("Implosion target group string cannot be empty.")

    m_su = re.match(r"^(?:SU|SL)\((\d+)\)$", compact, re.IGNORECASE)
    if m_su:
        n_val = int(m_su.group(1))
        if n_val < 2:
            raise ValueError(
                f"SU(n) universal implosion requires n >= 2, got {group!r}."
            )
        return _universal_su_implosion(n_val)

    m_a = re.match(r"^A_?(\d+)$", compact, re.IGNORECASE)
    if m_a:
        rk = int(m_a.group(1))
        if rk < 1:
            raise ValueError(
                f"A_r universal implosion requires r >= 1, got {group!r}."
            )
        return _universal_su_implosion(rk + 1)

    m_so = re.match(r"^(?:SO|Spin)\((\d+)\)$", compact, re.IGNORECASE)
    if m_so:
        dim_val = int(m_so.group(1))
        if dim_val == 3 and compact.lower().startswith("spin"):
            return _universal_su_implosion(2)
        if dim_val < 4 or dim_val % 2 != 0:
            raise ValueError(
                "Orthogonal universal implosion requires even SO(2n) with "
                f"2n >= 4, got {group!r}."
            )
        return _universal_so_even_implosion(dim_val // 2)

    m_d = re.match(r"^D_?(\d+)$", compact, re.IGNORECASE)
    if m_d:
        rk = int(m_d.group(1))
        if rk < 2:
            raise ValueError(
                f"D_n universal implosion requires n >= 2, got {group!r}."
            )
        return _universal_so_even_implosion(rk)

    raise ValueError(
        f"Unsupported universal implosion group {group!r}; expected 'SU(n)', "
        "'A_r', 'SO(2n)', or 'D_n'."
    )


def _is_unit_simply_laced_edge(q: Quiver, u: int, v: int) -> bool:
    """Return True if `(u, v)` is a unit-weight simply-laced edge in `q`.

    Args:
        q (Quiver): Target quiver.
        u (int): First endpoint node index.
        v (int): Second endpoint node index.

    Returns:
        bool: True when `(u, v)` exists with unit multiplicity and unit
        charges.
    """
    if not q.graph.has_edge(u, v):
        return False
    w = q.graph[u][v].get("weight", 1)
    return w in (1, (1, 1), (1, 1, 1))


def _validate_su_leg_path(
    q: Quiver,
    path: list[int],
    he_nodes: set[int],
) -> bool:
    """Verify whether `path` is a valid `[1, 2, ..., n]` unitary staircase.

    The interior nodes `path[:-1]` must be gauge `U(1), ..., U(n-1)` nodes
    carrying no self-loops, hyperedges, or external branches. The terminal
    node `path[-1]` must be either a gauge `U(n)` node or a flavor `[U(n)]`
    node connected to `path[-2]` by a unit edge.

    Args:
        q (Quiver): Input quiver.
        path (list[int]): Ordered candidate node sequence `[v_1, ..., v_n]`.
        he_nodes (set[int]): Set of nodes participating in active hyperedges.

    Returns:
        bool: True if `path` forms a valid `[1, ..., n]` leg.
    """
    n = len(path)
    if n < 2 or len(set(path)) != n:
        return False
    g = q.graph
    for idx, u in enumerate(path, start=1):
        if u not in g or u in he_nodes or g.has_edge(u, u):
            return False
        nd = g.nodes[u]["data"]
        if nd.algebra != "U" or nd.rank != idx:
            return False
        if idx < n:
            if nd.is_flavor:
                return False
            exp_deg = 1 if idx == 1 else 2
            if g.degree(u) != exp_deg:
                return False
        if idx > 1 and not _is_unit_simply_laced_edge(q, path[idx - 2], u):
            return False
    return True


def _find_maximal_su_leg(q: Quiver) -> list[int] | None:
    """Locate a maximal external `[1, 2, ..., n]` `SU(n)` leg in `q`.

    Prioritizes gauge staircases `[U(1), ..., U(n)]` whose apex `U(n)` has at
    least one surviving neighbor outside the leg, falling back to framed
    `[U(1), ..., U(n-1), [U(n)]]` or bare `[U(1), ..., U(n)]` chains.

    Args:
        q (Quiver): Input quiver to inspect.

    Returns:
        list[int] | None: Selected leg node sequence `[v_1, ..., v_n]`, or
        `None` if no valid `SU(n >= 2)` leg exists.
    """
    g = q.graph
    he_nodes = {
        u
        for he in g.graph.get("hyperedges", [])
        if int(he.get("multiplicity", 1)) > 0
        for u in he.get("nodes", ())
    }

    attached_candidates: list[list[int]] = []
    standalone_candidates: list[list[int]] = []

    leaves = [
        u
        for u in sorted(g.nodes())
        if u not in he_nodes
        and not g.has_edge(u, u)
        and g.degree(u) == 1
        and not g.nodes[u]["data"].is_flavor
        and g.nodes[u]["data"].algebra == "U"
        and g.nodes[u]["data"].rank == 1
    ]

    for leaf in leaves:
        path = [leaf]
        prev = -1
        cur = leaf
        while True:
            nbs = [nb for nb in sorted(g.neighbors(cur)) if nb != prev]
            if len(nbs) != 1:
                break
            nxt = nbs[0]
            if nxt in he_nodes or g.has_edge(nxt, nxt):
                break
            if not _is_unit_simply_laced_edge(q, cur, nxt):
                break
            nd_nxt = g.nodes[nxt]["data"]
            exp_rk = len(path) + 1
            if nd_nxt.algebra != "U" or nd_nxt.rank != exp_rk:
                break
            path.append(nxt)
            if nd_nxt.is_flavor or g.degree(nxt) != 2:
                break
            prev, cur = cur, nxt

        if len(path) >= 2 and _validate_su_leg_path(q, path, he_nodes):
            apex = path[-1]
            nd_apex = g.nodes[apex]["data"]
            ext_nbs = [nb for nb in g.neighbors(apex) if nb != path[-2]]
            if not nd_apex.is_flavor and len(ext_nbs) >= 1:
                attached_candidates.append(path)
            elif len(path) == q.n:
                standalone_candidates.append(path)

    if attached_candidates:
        attached_candidates.sort(key=lambda p: (-len(p), p))
        return attached_candidates[0]
    if standalone_candidates:
        standalone_candidates.sort(key=lambda p: (-len(p), p))
        return standalone_candidates[0]
    return None


def _apply_su_leg_implosion(q: Quiver, leg: list[int]) -> Quiver:
    """Implode a validated `[1, 2, ..., n]` leg on `q`.

    When the apex `v_n = U(n)` is connected to a non-empty remainder of `q`,
    deletes `v_1, ..., v_n` and attaches `n` `U(1)` gauge nodes to every
    surviving neighbor of `v_n` (reducing `dim_cb` by `n(n-1)/2`). When `q` is
    solely the chain `(1)-...-(n-1)-[n]` or `(1)-...-(n)`, replaces `v_n` with
    `n` `U(1)` gauge nodes attached to `v_{n-1}`.

    Args:
        q (Quiver): Input quiver.
        leg (list[int]): Validated leg node indices `[v_1, ..., v_n]`.

    Returns:
        Quiver: New imploded `Quiver` with contiguous node indices `0 .. m-1`.
    """
    n = len(leg)
    apex = leg[-1]
    leg_set = set(leg)
    g = q.graph
    nd_apex = g.nodes[apex]["data"]
    ext_neighbors: list[tuple[int, Any]] = []
    for nb in sorted(g.neighbors(apex)):
        if nb in leg_set:
            continue
        raw_w = g[apex][nb].get("weight", 1)
        channels = _unpack_edge_channels(
            raw_w,
            nb,
            apex,
            g.nodes[nb]["data"].is_flavor,
            nd_apex.is_flavor,
        )
        if len(channels) == 1:
            m_c, q_nb, q_ax = channels[0]
            w_oriented: Any = (
                m_c if (q_nb == 1 and q_ax == 1) else (m_c, q_nb, q_ax)
            )
        else:
            w_oriented = tuple(
                (m_c, q_nb, q_ax) for m_c, q_nb, q_ax in channels
            )
        ext_neighbors.append((nb, w_oriented))

    if not nd_apex.is_flavor and ext_neighbors:
        remove_set = leg_set
        attach_targets = ext_neighbors
    else:
        # Standalone T[SU(n)] chain (framed [n] or bare unframed (n)): replace
        # only the apex node with a bouquet of n U(1) gauge nodes.
        remove_set = {apex}
        attach_targets = [(leg[-2], 1)]

    surviving = [u for u in sorted(g.nodes()) if u not in remove_set]
    remap = {old_u: new_i for new_i, old_u in enumerate(surviving)}

    new_nodes = [copy.deepcopy(g.nodes[old_u]["data"]) for old_u in surviving]
    new_edges: list[tuple[int, int, Any]] = []
    for u, v, d in g.edges(data=True):
        if u in remove_set or v in remove_set:
            continue
        w_copy = copy.deepcopy(d.get("weight", 1))
        ru, rv = remap[u], remap[v]
        new_edges.append((min(ru, rv), max(ru, rv), w_copy))

    for _ in range(n):
        b_idx = len(new_nodes)
        new_nodes.append(_u(1))
        for old_nb, w_nb in attach_targets:
            new_edges.append((remap[old_nb], b_idx, copy.deepcopy(w_nb)))

    new_hyperedges = [
        {
            **copy.deepcopy(he),
            "nodes": tuple(remap[u] for u in he["nodes"]),
        }
        for he in g.graph.get("hyperedges", [])
        if all(u in remap for u in he.get("nodes", ()))
    ]

    res = Quiver(
        new_nodes,
        new_edges,
        graph_type=q.graph_type,
        hyperedges=new_hyperedges or None,
        free_hypers=q.free_hypers,
    )
    res.graph.graph["imploded_leg_rank"] = n
    return res


def implosion_quiver(
    target: str | Quiver,
    *,
    leg_nodes: Sequence[int] | None = None,
) -> Quiver:
    """Construct a universal or leg-wise hyper-Kahler implosion magnetic quiver.

    Supports two modes (`arXiv:2103.05458`, `arXiv:2112.10825`):

    1. **Universal implosion from group name** (`target` is a `str`):
       * `"SU(n)"` / `"A_{n-1}"` (`n >= 2`): builds the unframed unitary quiver
         `U(1) - ... - U(n-1)` attached to a bouquet of `n` `U(1)` gauge nodes
         (`dim_cb == (n^2 + n - 2) // 2`).
       * `"SO(2n)"` / `"D_n"` (`n >= 2`): builds the alternating
         orthosymplectic tail `SO(2) - USp(2) - ... - USp(2n-2)` attached to a
         bouquet of `n` `U(1)` gauge nodes (`dim_cb == n^2`).
    2. **Maximal `SU(n)` leg implosion on an existing quiver** (`target` is a
       `Quiver`): locates (or validates `leg_nodes`) a maximal external
       `[1, 2, ..., n]` `SU(n)` staircase leg, deletes the leg `U(1)-...-U(n)`,
       and replaces `U(n)` with `n` separate `U(1)` gauge nodes connected to
       its surviving neighbors, reducing `dim_cb` by `n(n - 1) // 2`.

    Args:
        target (str | Quiver): Classical group/Cartan label (`"SU(3)"`,
            `"SU(4)"`, `"A2"`, `"SO(8)"`, `"D4"`) or a `Quiver` carrying a
            maximal `[1, 2, ..., n]` `SU(n)` leg.
        leg_nodes (Sequence[int] | None, optional): Explicit ordered node
            indices `[v_1, v_2, ..., v_n]` (from leaf `U(1)` to apex `U(n)`)
            of the leg to implode when `target` is a `Quiver`. Defaults to
            `None` (automatic detection of the longest maximal `SU(n)` leg).

    Returns:
        Quiver: The hyper-Kahler imploded magnetic quiver.

    Raises:
        TypeError: If `target` is neither a `str` nor a `Quiver`.
        ValueError: If `leg_nodes` is supplied with a `str` target, if the
            group string is unsupported, or if `target` carries no valid
            maximal `[1, 2, ..., n]` leg.
    """
    if isinstance(target, str):
        if leg_nodes is not None:
            raise ValueError(
                "leg_nodes cannot be specified when target is a group string."
            )
        return _parse_implosion_group_string(target)

    if not isinstance(target, Quiver):
        raise TypeError(
            f"target must be a group str or Quiver, "
            f"got {type(target).__name__}: {target!r}."
        )

    he_nodes = {
        u
        for he in target.graph.graph.get("hyperedges", [])
        if int(he.get("multiplicity", 1)) > 0
        for u in he.get("nodes", ())
    }

    if leg_nodes is not None:
        leg = [_require_int(u, "leg_nodes element") for u in leg_nodes]
        if not _validate_su_leg_path(target, leg, he_nodes):
            raise ValueError(
                f"Supplied leg_nodes={leg!r} do not form a valid external "
                "[1, 2, ..., n] unitary staircase leg."
            )
        apex = leg[-1]
        nd_apex = target.graph.nodes[apex]["data"]
        ext_nbs = [
            nb for nb in target.graph.neighbors(apex) if nb not in set(leg)
        ]
        if nd_apex.is_flavor and ext_nbs:
            raise ValueError(
                f"Flavor apex node {apex} in leg_nodes={leg!r} cannot have "
                "additional external neighbors."
            )
        return _apply_su_leg_implosion(target, leg)

    auto_leg = _find_maximal_su_leg(target)
    if auto_leg is not None:
        return _apply_su_leg_implosion(target, auto_leg)

    # Fallback: framed T[SO(2n)] -> universal SO(2n) implosion
    if target.n >= 3 and target.n % 2 == 1:
        rk = (target.n + 1) // 2
        is_t_so_even = True
        for i in range(target.n - 1):
            nd_i = target.nodes[i]
            exp_alg = "SO" if i % 2 == 0 else "USp"
            exp_n = 2 * ((i // 2) + 1)
            if (
                nd_i.is_flavor
                or nd_i.algebra != exp_alg
                or exp_n != nd_i.N
                or (i > 0 and not target.graph.has_edge(i - 1, i))
            ):
                is_t_so_even = False
                break
        nd_last = target.nodes[target.n - 1]
        if (
            is_t_so_even
            and nd_last.is_flavor
            and nd_last.algebra == "SO"
            and 2 * rk == nd_last.N
            and target.graph.has_edge(target.n - 2, target.n - 1)
        ):
            return _universal_so_even_implosion(rk)

    raise ValueError(
        "Quiver does not carry a maximal [1, 2, ..., n] SU(n) leg eligible "
        "for implosion."
    )
