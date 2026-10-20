r"""Physical invariants and moduli space dimensions for quiver gauge theories.

Computes node balance vectors, global flavor symmetry ranks, and exact
Higgs and Coulomb branch quaternionic dimensions for 3d N=4 gauge theories.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from .quiver import Quiver


def _unpack_edge_weight(
    w: int | tuple[int, ...],
    u: int,
    v: int,
    is_u_flavor: bool = False,
    is_v_flavor: bool = False,
) -> tuple[int, int, int]:
    """Unpack an edge weight into ``(multiplicity, q_u, q_v)``.

    Args:
        w (int | tuple[int, ...]): Raw edge weight stored on a ``Quiver``
            multigraph edge, given either as an integer multiplicity or as a
            charge tuple.
        u (int): First endpoint node index of the edge.
        v (int): Second endpoint node index of the edge.
        is_u_flavor (bool, optional): Whether ``u`` is a flavor node
            (``u < 0``). Defaults to ``False``.
        is_v_flavor (bool, optional): Whether ``v`` is a flavor node
            (``v < 0``). Defaults to ``False``.

    Returns:
        tuple[int, int, int]: Unpacked ``(multiplicity, q_u, q_v)`` tuple
        aligned with endpoints ``u`` and ``v``.
    """
    if not isinstance(w, tuple):
        return int(w), 1, 1
    if len(w) == 3:
        mult, q0, q1 = int(w[0]), int(w[1]), int(w[2])
        if u > v:
            q0, q1 = q1, q0
        return mult, q0, q1
    if u == v:
        q, mult = int(w[0]), int(w[1])
        return mult, q, q
    q0, q1 = int(w[0]), int(w[1])
    if u > v:
        q0, q1 = q1, q0
    if is_u_flavor and not is_v_flavor and q1 == 1 and q0 > 1:
        q0, q1 = 1, q0
    elif is_v_flavor and not is_u_flavor and q0 == 1 and q1 > 1:
        q0, q1 = q1, 1
    return 1, q0, q1


def _has_non_unit_charges(quiver: Quiver) -> bool:
    """Return True if any edge in the quiver carries non-unit U(1) charges.

    Args:
        quiver (Quiver): Quiver object whose gauge-gauge and gauge-flavor
            edges are inspected.

    Returns:
        bool: ``True`` if any edge carries a hypermultiplet charge different
        from 1, ``False`` otherwise.
    """
    for u, v, data in quiver.graph.edges(data=True):
        w = data.get("weight", 1)
        if isinstance(w, tuple):
            node_u = quiver.graph.nodes[u]["data"]
            node_v = quiver.graph.nodes[v]["data"]
            _, q_u, q_v = _unpack_edge_weight(
                w, u, v, node_u.is_flavor, node_v.is_flavor
            )
            if (u == v and q_u > 1) or (u != v and q_u != q_v):
                return True
    return False


def _compute_node_excess(quiver: Quiver, node_idx: int) -> int:
    r"""Compute node excess for a single gauge node from algebra and neighbors.

    The excess number $e_i$ measures the flavor balance at node $i$:

    * $\mathrm{U}(N)$: $e_{\mathrm{U}(N)} = N_f - 2N$
    * $\mathrm{SU}(N)$: $e_{\mathrm{SU}(N)} = N_f - 2N + 1$
    * $\mathrm{SO}(N)$: $e_{\mathrm{SO}(N)} = \lfloor N_f / 2 \rfloor - N + 1$
    * $\mathrm{USp}(2r)$:
      $e_{\mathrm{USp}(2r)} = \lfloor N_f / 2 \rfloor - 2r - 1$

    where $N_f$ is the sum of neighbor fundamental dimensions $N_j$ weighted by
    edge multiplicity, charge $q_i$, and self-loop adjoint contributions.

    Args:
        quiver (Quiver): The quiver object.
        node_idx (int): Graph index of the target node.

    Returns:
        int: Computed excess number $e_i$.
    """
    node_data = quiver.graph.nodes[node_idx]["data"]

    n_f = 0
    for neighbor in quiver.graph.neighbors(node_idx):
        w = quiver.graph.edges[node_idx, neighbor].get("weight", 1)
        neigh_node = quiver.graph.nodes[neighbor]["data"]
        mult, q_node, _ = _unpack_edge_weight(
            w, node_idx, neighbor, node_data.is_flavor, neigh_node.is_flavor
        )
        if neighbor == node_idx:
            if isinstance(w, tuple) and q_node > 1:
                n_f += mult * q_node * node_data.N
            elif node_data.algebra == "SO":
                n_f += 2 * mult * max(0, node_data.N - 1)
            elif node_data.algebra == "USp":
                n_f += 2 * mult * max(0, node_data.N - 2)
            else:
                n_f += 2 * mult * node_data.N
        else:
            neigh_eff_n = neigh_node.N
            if node_data.algebra in ("SO", "USp") and neigh_node.algebra in (
                "U",
                "SU",
            ):
                neigh_eff_n = 2 * neigh_node.N
            n_f += mult * q_node * neigh_eff_n

    if node_data.algebra == "SO":
        return (n_f // 2) - node_data.N + 1
    if node_data.algebra == "USp":
        return (n_f // 2) - node_data.N - 1
    if node_data.algebra == "SU":
        return n_f - 2 * node_data.N + 1
    return n_f - 2 * node_data.N


def compute_excess(quiver: Quiver) -> dict[int, int]:
    """Compute and assign excess numbers for all gauge nodes in the quiver.

    Updates ``excess_number`` in place on every gauge node (setting flavor
    nodes to ``None``) and returns a dictionary mapping gauge node indices to
    their computed excess numbers.

    Args:
        quiver (Quiver): The quiver object to update.

    Returns:
        dict[int, int]: Mapping ``{gauge_node_id: excess_number}``.
    """
    excess_map: dict[int, int] = {}
    for i in sorted(quiver.graph.nodes()):
        node = quiver.graph.nodes[i]["data"]
        if node.is_flavor:
            node.excess_number = None
        else:
            excess = _compute_node_excess(quiver, i)
            node.excess_number = excess
            excess_map[i] = excess
    return excess_map


def dim_cb(quiver: Quiver) -> int:
    r"""Compute the quaternionic dimension of the Coulomb branch.

    Evaluates $\dim_{\mathbb{H}} \mathcal{C} = \sum_{v \in \text{gauge}} r_v
    - \delta_{\text{decouple}}$, where $r_v$ is the Cartan rank of gauge node
    $v$ ($N$ for $\mathrm{U}(N)$, $N-1$ for $\mathrm{SU}(N)$, $\lfloor N/2
    \rfloor$ for $\mathrm{SO}(N)$, $r$ for $\mathrm{USp}(2r)$) and
    $\delta_{\text{decouple}} = 1$ if and only if the quiver is unframed,
    every gauge node is $\mathrm{U}(N)$, and all edges carry equal charges.

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        int: Quaternionic dimension of the Coulomb branch.
    """
    if quiver.n == 0:
        return 0

    gauge_nodes = [node for node in quiver.nodes if not node.is_flavor]
    if not gauge_nodes:
        return 0

    has_flavor = any(node.is_flavor and node.N > 0 for node in quiver.nodes)
    all_unitary = all(node.algebra == "U" for node in gauge_nodes)
    non_unit = _has_non_unit_charges(quiver)

    decouple = 1 if (not has_flavor and all_unitary and not non_unit) else 0

    return sum(node.rank for node in gauge_nodes) - decouple


def dim_hb(quiver: Quiver) -> int:
    r"""Compute the quaternionic dimension of the Higgs branch.

    Evaluates $\dim_{\mathbb{H}} \mathcal{H} = n_H - n_V$ across unitary,
    special unitary, orthosymplectic, and mixed unitary-orthosymplectic
    quivers. Each gauge node $G_i$ contributes $\dim(G_i)$ to $n_V$ ($N^2$ for
    $\mathrm{U}(N)$, $N^2 - 1$ for $\mathrm{SU}(N)$, $N(N-1)/2$ for
    $\mathrm{SO}(N)$, $r(2r+1)$ for $\mathrm{USp}(2r)$), self-loops `@`
    contribute $a_{ii} \dim(G_i)$ to $n_H$, and an overall $\mathrm{U}(1)$
    decouples ($-1$ to $n_V$) when all gauge nodes are $\mathrm{U}(N)$, no
    flavor nodes are present, and all edges carry equal charges.

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        int: Quaternionic dimension of the Higgs branch.

    Raises:
        ValueError: If an orthosymplectic quiver has an odd number of
            half-hypermultiplets.
    """
    if quiver.n == 0:
        return 0

    gauge_nodes = [node for node in quiver.nodes if not node.is_flavor]
    has_flavor = any(node.is_flavor and node.N > 0 for node in quiver.nodes)
    all_unitary = (
        all(node.algebra == "U" for node in gauge_nodes)
        and len(gauge_nodes) > 0
    )
    non_unit = _has_non_unit_charges(quiver)

    dim_h = 0.0
    if not has_flavor and all_unitary and not non_unit:
        dim_h += 1.0

    for u, v, data in quiver.graph.edges(data=True):
        if u != v:
            w = data.get("weight", 1)
            node_u = quiver.graph.nodes[u]["data"]
            node_v = quiver.graph.nodes[v]["data"]
            mult, _, _ = _unpack_edge_weight(
                w, u, v, node_u.is_flavor, node_v.is_flavor
            )
            if node_u.algebra in ("SO", "USp") and node_v.algebra in (
                "SO",
                "USp",
            ):
                dim_h += 0.5 * mult * node_u.N * node_v.N
            else:
                dim_h += float(mult * node_u.N * node_v.N)

    for i in quiver.graph.nodes():
        node = quiver.graph.nodes[i]["data"]
        if not node.is_flavor:
            if node.algebra == "U":
                dim_g = node.N**2
            elif node.algebra == "SU":
                dim_g = (node.N**2 - 1) if node.N > 0 else 0
            elif node.algebra == "USp":
                dim_g = node.rank * (2 * node.rank + 1)
            else:
                e_i = getattr(node, "epsilon", 0)
                dim_g = node.rank * (2 * node.rank - 1 + 2 * e_i)

            nh_self = 0.0
            if quiver.graph.has_edge(i, i):
                w_self = quiver.graph.edges[i, i].get("weight", 1)
                mult, q_self, _ = _unpack_edge_weight(
                    w_self, i, i, node.is_flavor, node.is_flavor
                )
                if isinstance(w_self, tuple) and q_self > 1:
                    nh_self = float(mult * node.N)
                else:
                    nh_self = float(mult * dim_g)

            dim_h += nh_self - float(dim_g)

    if dim_h % 1 != 0:
        raise ValueError(
            "Anomalous theory: odd number of half-hypermultiplets detected."
        )

    return int(dim_h)


def validate_excess(quiver: Quiver, strict: bool = False) -> None:
    """Validate whether any gauge node in the quiver has negative excess.

    Args:
        quiver (Quiver): The quiver object.
        strict (bool): If True, raises a ValueError when underbalanced nodes are
            found. Defaults to False.

    Raises:
        ValueError: If ``strict`` is True and the quiver is underbalanced.
    """
    ub_nodes = [
        i
        for i, node in quiver.graph.nodes(data=True)
        if node["data"].excess_number is not None
        and node["data"].excess_number < 0
        and not node["data"].is_flavor
    ]
    if ub_nodes and strict:
        msg = f"This is an underbalanced quiver. See nodes: {ub_nodes}"
        raise ValueError(msg)


def classify_quiver(quiver: Quiver) -> str:
    r"""Classify quiver balance from the excess numbers of its gauge nodes.

    Classes:
        - ``'Good'``: All gauge nodes satisfy $e_i \ge 0$.
        - ``'Ugly'``: At least one gauge node has $e_i = -1$ and none has
          $e_i < -1$.
        - ``'Bad'``: At least one gauge node has $e_i < -1$.

    Args:
        quiver (Quiver): The quiver object to classify.

    Returns:
        str: Classification label (``'Good'``, ``'Bad'``, or ``'Ugly'``).
    """
    has_ugly = False
    for _i, node in quiver.graph.nodes(data=True):
        exc = node["data"].excess_number
        if exc is not None and not node["data"].is_flavor:
            if exc < -1:
                return "Bad"
            if exc == -1:
                has_ugly = True

    return "Ugly" if has_ugly else "Good"
