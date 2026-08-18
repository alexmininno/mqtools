from dataclasses import dataclass
from typing import List, Union, Tuple, Optional
import networkx as nx
import numpy as np


@dataclass
class QuiverNode:
    """
    Data class for a node in the quiver.
    """

    rank: int
    is_flavor: bool = False
    is_rebalancing: bool = False
    excess_number: Optional[int] = None
    cluster: Optional[str] = None
    algebra: str = "U"  # "U", "SO", "USp"

    def __hash__(self):
        # Allow usage as dictionary key if needed, though usually we use index
        return hash(id(self))


class Quiver:
    """
    Core Quiver class handling graph structure and basic operations.
    """

    def __init__(
        self,
        node_list: List[QuiverNode],
        edges_list: List[Union[Tuple[int, int], Tuple[int, int, int]]],
        strict_validation: bool = False,
    ):
        """
        Initialize the Quiver.

            node_list: List of QuiverNode objects.
            edges_list: List of edges.
                Each edge can be (u, v) or (u, v, weight).
        """
        self.nodes_data = node_list
        # We use a Graph where 'weight' represents the number of edges
        self.graph = nx.Graph()

        # Add nodes with their attributes
        for i, node in enumerate(node_list):
            if isinstance(node, int):
                node = QuiverNode(rank=node)
            self.graph.add_node(i, data=node)

        # Add edges
        for edge in edges_list:
            u, v = edge[0], edge[1]
            weight = edge[2] if len(edge) > 2 else 1
            if weight > 0:
                self.graph.add_edge(u, v, weight=weight)

        # Note: Computation of excess and connection is deferred to the caller
        # or specific methods, allowing this class to be lightweight.
        # However, for backward compatibility when wrapped, those might be called.

    @property
    def n(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def nodes(self) -> List[QuiverNode]:
        # Return nodes in order of indices 0..n-1
        return [self.graph.nodes[i]["data"] for i in sorted(self.graph.nodes())]

    def get_adj_matrix(self):
        """Returns the adjacency matrix as expected by legacy code
        (inf for no edge)."""
        n = self.n
        # Initialize with infinity per legacy convention
        adj = np.full((n, n), np.inf)
        # Set diagonal to 0
        np.fill_diagonal(adj, 0)

        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1)
            adj[u][v] = w
            adj[v][u] = w
        return adj.tolist()

    def drop_zeros(self):
        """Remove nodes with rank 0 and re-index the graph."""
        nodes_to_remove = [
            n for n, data in self.graph.nodes(data=True) if data["data"].rank == 0
        ]

        if not nodes_to_remove:
            return

        self.graph.remove_nodes_from(nodes_to_remove)

        # Re-index nodes to be 0..M-1
        mapping = {
            old_idx: new_idx
            for new_idx, old_idx in enumerate(sorted(self.graph.nodes()))
        }
        self.graph = nx.relabel_nodes(self.graph, mapping)

        # Note: Does NOT automatically recompute excess/connection.
