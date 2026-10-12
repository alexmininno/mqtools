r"""Physical invariants and moduli space dimensions for quiver gauge theories.

Computes node balance vectors, global flavor symmetry ranks, and exact
Higgs and Coulomb branch quaternionic dimensions for 3d N=4 gauge theories.
"""

from .core import Quiver


def _compute_node_excess(quiver: Quiver, node_idx: int) -> int:
    """Compute the excess number for a single node based on its algebra and neighbors.

    The excess number represents the balance of flavors:
        - For U(N): N_f - 2N
        - For SO(N): N_f - N + 1
        - For USp(2N): N_f - 2N - 1
    (Where N_f is the sum of neighbor fundamental dimensions connected to the node, weighted by edge multiplicity).

    Args:
        quiver (Quiver): The quiver object.
        node_idx (int): The index of the node in the quiver graph.

    Returns:
        int: The computed excess number for the node.
    """
    node_data = quiver.graph.nodes[node_idx]["data"]

    n_f = 0
    for neighbor in quiver.graph.neighbors(node_idx):
        w = quiver.graph.edges[node_idx, neighbor].get("weight", 1)
        neigh_node = quiver.graph.nodes[neighbor]["data"]
        n_f += w * neigh_node.N

    if node_data.algebra == "SO":
        return (n_f // 2) - node_data.N + 1
    elif node_data.algebra == "USp":
        return (n_f // 2) - node_data.N - 1
    else:
        # Default is U
        return n_f - 2 * node_data.N


def compute_excess(quiver: Quiver) -> None:
    """Computes and assigns excess numbers to all nodes in the quiver.

    This function iterates through all nodes in the quiver and updates their
    `excess_number` attribute in place.

    Args:
        quiver (Quiver): The quiver object to update.
    """
    for i in quiver.graph.nodes():
        excess = _compute_node_excess(quiver, i)
        quiver.graph.nodes[i]["data"].excess_number = excess


def dim_cb(quiver: Quiver) -> int:
    """Compute the dimension of the Coulomb Branch of the quiver.

    Formula for Unitary: sum(rank_v for gauge nodes) - decouple
    (Where decouple is 1 if there are no flavor nodes).
    Formula for Orthosymplectic: sum(rank_v for gauge nodes) (no decouple).

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        int: The dimension of the Coulomb Branch.
    """
    if quiver.n == 0:
        return 0

    has_flavor = any(node.is_flavor and node.rank > 0 for node in quiver.nodes)
    is_orthosymplectic = any(
        node.algebra in ("SO", "USp") for node in quiver.nodes
    )

    decouple = 1 if not has_flavor and not is_orthosymplectic else 0

    return (
        sum(node.rank for node in quiver.nodes if not node.is_flavor) - decouple
    )


def dim_hb(quiver: Quiver) -> int:
    """Compute the dimension of the Higgs Branch of the quiver.

    Args:
        quiver (Quiver): The quiver object.

    Returns:
        int: The dimension of the Higgs Branch.
    """
    if quiver.n == 0:
        return 0

    is_orthosymplectic = any(
        node.algebra in ("SO", "USp") for node in quiver.nodes
    )

    if not is_orthosymplectic:
        # Standard unitary formula
        has_flavor = any(
            node.is_flavor and node.rank > 0 for node in quiver.nodes
        )
        decouple = -1 if not has_flavor else 0

        nv = (
            sum(node.rank**2 for node in quiver.nodes if not node.is_flavor)
            + decouple
        )

        nh = 0
        for u, v, data in quiver.graph.edges(data=True):
            w = data.get("weight", 1)
            rank_u = quiver.graph.nodes[u]["data"].rank
            rank_v = quiver.graph.nodes[v]["data"].rank
            nh += rank_u * rank_v * w

        return nh - nv

    # Orthosymplectic formula
    dim_H = 0.0

    # Bifundamentals (u != v)
    for u, v, data in quiver.graph.edges(data=True):
        if u != v:
            w = data.get("weight", 1)
            node_u = quiver.graph.nodes[u]["data"]
            node_v = quiver.graph.nodes[v]["data"]
            e_u = getattr(node_u, "epsilon", 0)
            e_v = getattr(node_v, "epsilon", 0)
            dim_H += 0.5 * w * (2 * node_u.rank + e_u) * (2 * node_v.rank + e_v)

    # Self-loops and Vector multiplets
    for i in quiver.graph.nodes():
        node = quiver.graph.nodes[i]["data"]
        if not node.is_flavor:
            if quiver.graph.has_edge(i, i):
                A_ii = quiver.graph.edges[i, i].get("weight", 1)
            else:
                A_ii = 0

            e_i = getattr(node, "epsilon", 0)
            s_i = 1 if node.algebra == "USp" else -1
            dim_H += (A_ii - 1) * node.rank * (2 * node.rank + s_i + 2 * e_i)

    if dim_H % 1 != 0:
        raise ValueError(
            "Anomalous theory: odd number of half-hypermultiplets detected."
        )

    return int(dim_H)


def validate_excess(quiver: Quiver, strict: bool = False):
    """Validates if any gauge node in the quiver has a negative excess (underbalanced).

    Args:
        quiver (Quiver): The quiver object.
        strict (bool): If True, raises a ValueError when underbalanced nodes are found. Defaults to False.

    Raises:
        ValueError: If strict is True and the quiver is underbalanced.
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
    """Classifies the quiver balance based on the excess numbers of its gauge nodes.

    Classes:
        - 'Good': No underbalanced nodes (all gauge nodes have excess >= 0).
        - 'Ugly': At least one node has excess == -1, but no node has excess < -1.
        - 'Bad': At least one node has excess < -1.

    Args:
        quiver (Quiver): The quiver object to classify.

    Returns:
        str: The classification string ('Good', 'Bad', or 'Ugly').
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
