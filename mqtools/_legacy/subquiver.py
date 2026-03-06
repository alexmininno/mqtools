from dataclasses import dataclass
from typing import List, Generator, Union

import networkx as nx
from .quiver import Quiver
from .node import QuiverNode


@dataclass
class SubQuiver:
    """
    Represents a connected subgraph of a parent Quiver.
    """

    parent_quiver: Quiver
    node_indices: List[int]  # Indices of nodes in the parent quiver
    graph: nx.Graph  # The induced subgraph (shape)

    @property
    def n(self) -> int:
        return self.graph.number_of_nodes()

    def get_quiver(self, ranks: Union[int, List[int]] = None) -> Quiver:
        """
        Converts the subgraph into a standalone Quiver object.
        Preserves ranks and types from parent by default.

        Args:
            ranks (Union[int, List[int]], optional):
                New ranks to assign to the subquiver nodes.
                If int: assigned to all nodes.
                If list: assigned individually (order matches sorted
                    node_indices).
                If None: original ranks from parent are preserved.
        """
        # Mapping from old index (in parent) to new index (0..n-1)
        mapping = {
            old_idx: new_idx
            for new_idx, old_idx in enumerate(sorted(self.node_indices))
        }

        # Handle ranks argument
        new_ranks = None
        if isinstance(ranks, int):
            new_ranks = [ranks] * self.n
        elif isinstance(ranks, list):
            if len(ranks) != self.n:
                raise ValueError(
                    f"Ranks list must have length {self.n}, got {len(ranks)}"
                )
            new_ranks = ranks

        # Create new nodes
        new_nodes = []
        for i, old_idx in enumerate(sorted(self.node_indices)):
            # Deep copy data from parent
            parent_node_data = self.parent_quiver.graph.nodes[old_idx]["data"]
            rank = parent_node_data.rank if new_ranks is None else new_ranks[i]
            new_node = QuiverNode(
                rank=rank,
                is_flavor=parent_node_data.is_flavor,
                is_rebalancing=parent_node_data.is_rebalancing,
            )
            new_nodes.append(new_node)
        # Create new edges
        new_edges = []
        # Iterate over edges in the subgraph
        for u, v, data in self.graph.edges(data=True):
            if u in mapping and v in mapping:
                weight = data.get("weight", 1)
                new_edges.append((mapping[u], mapping[v], weight))
        return Quiver(new_nodes, new_edges)


class SubQuiverIterator:
    def __init__(self, quiver: Quiver, min_nodes: int = 2, max_nodes: int = None):
        """Initialize the iterator.

        Args:
            quiver (Quiver): The parent quiver.
            min_nodes (int, optional): Minimum size of subquivers. Defaults to 2.
            max_nodes (int, optional): Maximum size of subquivers. Defaults to None (all).
        """
        self.quiver = quiver
        self.min_nodes = max(1, min_nodes)
        self.max_nodes = max_nodes if max_nodes is not None else quiver.n

        # Validate range
        if self.min_nodes > self.max_nodes:
            raise ValueError("min_nodes must be <= max_nodes")

    def __iter__(self) -> Generator[SubQuiver, None, None]:
        """
        Yields SubQuiver objects ordered by size.
        """
        # We use a set of frozensets to keep track of visited node combinations
        # to avoid duplicates.
        visited = set()

        # Queue for BFS-like exploration of sizes: List of (set_of_indices)
        # We start with all single nodes
        current_layer = []
        for i in self.quiver.graph.nodes():
            subset = frozenset([i])
            current_layer.append(subset)
            visited.add(subset)

        # Process layers by size
        size = 1
        while size <= self.max_nodes and current_layer:
            next_layer = []

            for nodes_subset in current_layer:
                # 1. Yield current if size matches criteria
                if size >= self.min_nodes:
                    # Construct SubQuiver
                    indices = sorted(list(nodes_subset))
                    subgraph = self.quiver.graph.subgraph(indices).copy()
                    yield SubQuiver(self.quiver, indices, subgraph)

                # 2. Generate next size candidates
                # Extended node (affine): usually attached to the end of the
                # longest tail? Or is Affine E8 the specific dynkin diagram
                # with specific node weights?
                # "Affine E8 shaped quiver" usually refers to the diagram
                # structure.
                # E8 is 3 tails: (2, 3, 6) in terms of node counts including
                # center?
                # Lengths from center: 1, 2, 5. Total nodes: 1 + 1 + 2 + 5 = 9.
                # Affine adds one node. Usually extending the longest tail or
                # specific weighting.
                # Let's verify standard E8 diagram first (9 nodes).
                # Only if we haven't reached max size
                if size < self.max_nodes:
                    # Find all neighbors of the current subset
                    # A neighbor is a node not in subset that is connected to
                    # at least one node in subset
                    potential_expansions = set()
                    for node in nodes_subset:
                        for neighbor in self.quiver.graph.neighbors(node):
                            if neighbor not in nodes_subset:
                                potential_expansions.add(neighbor)

                    # Create new connected subsets
                    for neighbor in potential_expansions:
                        new_subset = set(nodes_subset)
                        new_subset.add(neighbor)
                        new_frozen = frozenset(new_subset)

                        if new_frozen not in visited:
                            visited.add(new_frozen)
                            next_layer.append(new_frozen)

            current_layer = next_layer
            size += 1

    def count(self) -> int:
        return sum(1 for _ in self)

    def to_list(self) -> List[SubQuiver]:
        return list(self)
