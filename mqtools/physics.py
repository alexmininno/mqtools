from .core import Quiver


def _compute_node_excess(quiver: Quiver, node_idx: int) -> int:
    """
    Compute excess number for a single node.
    Excess_i = (sum_{j} A_ij * rank_j) - 2 * rank_i
    """
    node_rank = quiver.graph.nodes[node_idx]["data"].rank
    xcs = 0
    for neighbor in quiver.graph.neighbors(node_idx):
        w = quiver.graph.edges[node_idx, neighbor].get("weight", 1)
        neigh_rank = quiver.graph.nodes[neighbor]["data"].rank
        xcs += w * neigh_rank

    return xcs - 2 * node_rank


def compute_excess(quiver: Quiver):
    """Computes and assigns excess numbers to all nodes in the quiver."""
    for i in quiver.graph.nodes():
        excess = _compute_node_excess(quiver, i)
        quiver.graph.nodes[i]["data"].excess_number = excess


def dim_hb(quiver: Quiver) -> int:
    """
    Compute dimension of Higgs Branch.
    """
    if quiver.n == 0:
        return 0

    has_flavor = any(node.is_flavor and node.rank > 0 for node in quiver.nodes)
    decouple = -1 if not has_flavor else 0
    
    nv = sum(node.rank**2 for node in quiver.nodes if not node.is_flavor) + decouple

    nh = 0
    # Iterate over edges
    for u, v, data in quiver.graph.edges(data=True):
        w = data.get("weight", 1)
        rank_u = quiver.graph.nodes[u]["data"].rank
        rank_v = quiver.graph.nodes[v]["data"].rank
        nh += rank_u * rank_v * w

    return nh - nv


def dim_cb(quiver: Quiver) -> int:
    """Compute dimension of Coulomb Branch."""
    if quiver.n == 0:
        return 0

    has_flavor = any(node.is_flavor and node.rank > 0 for node in quiver.nodes)
    decouple = 1 if not has_flavor else 0
    
    return sum(node.rank for node in quiver.nodes if not node.is_flavor) - decouple


def validate_excess(quiver: Quiver, strict: bool = False):
    """
    Checks if any node has negative excess (underbalanced).
    Raises ValueError if strict is True.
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
    """
    Classify the quiver as 'Good', 'Bad', or 'Ugly'.
      - 'Bad' if there is at least one node with excess < -1 (Short-circuits).
      - 'Ugly' if there are nodes with excess = -1 and no nodes with excess < -1.
      - 'Good' if no underbalanced nodes (all excess >= 0).
    """
    has_ugly = False
    for i, node in quiver.graph.nodes(data=True):
        exc = node["data"].excess_number
        if exc is not None and not node["data"].is_flavor:
            if exc < -1:
                return "Bad"
            if exc == -1:
                has_ugly = True
    
    return "Ugly" if has_ugly else "Good"
