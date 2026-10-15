r"""Core data structures representing quiver nodes, edges, and topologies.

Defines the foundational QuiverNode and Quiver container classes that encode
gauge algebra assignments, flavor flags, and adjacency data for moduli spaces.
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass
class QuiverNode:
    """Data class representing a single node in a quiver.

    Attributes:
        rank (int): The rank of the node (e.g., N in U(N)).
        is_flavor (bool): True if the node is a flavor node (typically denoted
            with a square). Defaults to False.
        is_rebalancing (bool): True if the node is used for rebalancing.
            Defaults to False.
        excess_number (Optional[int]): The excess number of the node, computed
            based on its neighbors and algebra. Defaults to None.
        cluster (Optional[str]): The identifier of the cluster the node belongs
            to. Defaults to None.
        algebra (str): The gauge algebra associated with the node. Defaults to
            "U" (options: "U", "SO", "USp").
    """

    rank: int
    is_flavor: bool = False
    is_rebalancing: bool = False
    excess_number: int | None = None
    cluster: str | None = None
    algebra: str = "U"  # "U", "SO", "USp"
    epsilon: int = 0

    def __post_init__(self):
        """Validate gauge algebra and parity parameters."""
        if self.epsilon not in (0, 1):
            raise ValueError(f"epsilon must be 0 or 1, got {self.epsilon}")
        if self.epsilon == 1 and self.algebra != "SO":
            raise ValueError(
                "epsilon can only be 1 for SO gauge groups (SO(odd))"
            )

    @property
    def N(self) -> int:
        """Returns the fundamental representation dimension N.

        For U(r), N = r.
        For SO(2r+e), N = 2r + e.
        For USp(2r), N = 2r.
        """
        if self.algebra == "U":
            return self.rank
        elif self.algebra == "USp":
            return 2 * self.rank
        elif self.algebra == "SO":
            return 2 * self.rank + self.epsilon
        return self.rank

    def __hash__(self):
        """Return the object identity hash."""
        return hash(id(self))


class CoreQuiver:
    """Core Quiver class handling graph structure and basic operations.

    This class serves as the foundational data structure for a quiver,
    represented as a `networkx` Graph where nodes contain `QuiverNode`
    instances and edges have a `weight` attribute representing the multiplicity.
    """

    def __init__(
        self,
        node_list: list[QuiverNode],
        edges_list: list[tuple[int, int] | tuple[int, int, int]],
        strict_validation: bool = False,
        graph_type: str = "A",
    ):
        """Initialize the Quiver.

        Args:
            node_list (List[QuiverNode]): List of `QuiverNode` objects or
                integers (which will be cast to ranks).
            edges_list (List[Union[Tuple[int, int], Tuple[int, int, int]]]):
                List of edges. Each edge can be a tuple `(u, v)` (default
                weight 1) or `(u, v, weight)`.
            strict_validation (bool): If True, triggers strict validation of the
                quiver properties (implemented in subclasses). Defaults to
                False.
            graph_type (str): Type of the quiver graph (e.g., 'A' for simply
                laced, 'B', 'C', 'D' for folded quivers). Defaults to 'A'.
        """
        self.nodes_data = node_list
        self.graph_type = graph_type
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
        # However, for backward compatibility when wrapped, those might be
        # called.

    @property
    def n(self) -> int:
        """int: The number of nodes currently in the quiver."""
        return self.graph.number_of_nodes()

    @property
    def nodes(self) -> list[QuiverNode]:
        """List[QuiverNode]: QuiverNode objects ordered by graph indices."""
        # Return nodes in order of indices 0..n-1
        return [self.graph.nodes[i]["data"] for i in sorted(self.graph.nodes())]

    def get_adj_matrix(self) -> list[list[float]]:
        """Returns the adjacency matrix representation of the quiver.

        Legacy convention is maintained: absent edges are represented by
        `np.inf` instead of `0`, and the diagonal elements are `0`.

        Returns:
            List[List[float]]: A 2D list representing the adjacency matrix.
        """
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

    def drop_zeros(self) -> None:
        """Remove nodes with rank 0 and re-index the remaining nodes.

        Note:
            This method does NOT automatically recompute excess or connection
            properties. Subclasses may override this to include those
            computations.
        """
        nodes_to_remove = [
            n
            for n, data in self.graph.nodes(data=True)
            if data["data"].rank == 0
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


# Temporary backward-compatibility alias; will be removed in a future release.
Quiver = CoreQuiver
