r"""Subquiver data structures and subgraph iteration utilities.

Encapsulates matched subquiver instances and provides generators to iterate
over valid topological embeddings of Dynkin diagrams inside parent quivers.
"""

from collections.abc import Generator
from dataclasses import dataclass

import networkx as nx

from ..quiver import Quiver, QuiverNode


@dataclass
class SubQuiver:
    """Represents a connected subgraph of a parent `Quiver`.

    This dataclass holds the indices of the parent quiver's nodes that make up
    the subgraph, as well as the induced `networkx.Graph` itself.

    Attributes:
        quiver (Quiver): The original quiver from which this subquiver
            was extracted.
        node_indices (List[int]): The original node indices from the parent
            quiver.
        graph (nx.Graph): The induced subgraph containing the subquiver
            topology.
    """

    quiver: Quiver
    node_indices: list[int]  # Indices of nodes in the parent quiver
    graph: nx.Graph  # The induced subgraph (shape)

    @property
    def n(self) -> int:
        """Retrieves the node cardinality of the induced subquiver.

        Returns:
            int: The total number of nodes present in the subgraph.
        """
        return self.graph.number_of_nodes()

    def get_quiver(self, ranks: int | list[int] | None = None) -> Quiver:
        """Converts the subgraph into a standalone `Quiver` object.

        By default, it preserves the node ranks, algebras, and flavor status
        from the parent.

        Args:
            ranks (Union[int, List[int]], optional):
                New ranks to assign to the subquiver nodes.
                - If int: the same rank is assigned to all nodes.
                - If list: assigned individually (order must match the
                  sorted `node_indices`).
                - If None: original ranks from the parent are preserved.

        Returns:
            Quiver: A new standalone Quiver instance.

        Raises:
            ValueError: If `ranks` is a list and its length does not match the
                number of nodes.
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
            parent_node_data = self.quiver.graph.nodes[old_idx]["data"]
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
    r"""Iterate over connected induced subquivers of a parent quiver.

    Generates all connected induced subgraphs with node cardinality within
    the interval $[k_{\text{min}}, k_{\text{max}}]$, yielding smaller
    subquivers prior to larger ones via breadth-first search over node subsets.
    """

    def __init__(
        self, quiver: Quiver, min_nodes: int = 2, max_nodes: int | None = None
    ):
        """Initialize the iterator.

        Args:
            quiver (Quiver): The parent quiver.
            min_nodes (int, optional): Minimum size of subquivers. Defaults to
                2.
            max_nodes (int, optional): Maximum size of subquivers. Defaults to
                None (all).
        """
        self.quiver = quiver
        self.min_nodes = max(1, min_nodes)
        self.max_nodes = max_nodes if max_nodes is not None else quiver.n

        # Validate range
        if self.min_nodes > self.max_nodes:
            raise ValueError("min_nodes must be <= max_nodes")

    def __iter__(self) -> Generator[SubQuiver]:
        """Yields `SubQuiver` objects representing connected subgraphs.

        The generation is ordered by size. It is performed using a
        breadth-first search (BFS) approach over subsets of nodes, ensuring
        that all subquivers of size `k` are yielded before `k+1`.

        Yields:
            SubQuiver: A connected subgraph of the parent quiver.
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
                    indices = sorted(nodes_subset)
                    subgraph = self.quiver.graph.subgraph(indices).copy()
                    yield SubQuiver(
                        self.quiver,
                        indices,
                        subgraph,
                    )

                # 2. Generate next size candidates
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
        """Evaluates the total number of subquivers generated by the iterator.

        Returns:
            int: The scalar count of yielded subquivers.
        """
        return sum(1 for _ in self)

    def to_list(self) -> list[SubQuiver]:
        """Materializes the subquiver generator stream into a list.

        Returns:
            List[SubQuiver]: The comprehensive ordered list of all evaluated
                subquivers.
        """
        return list(self)

    def __len__(self) -> int:
        """Return the total number of subquivers yielded by the iterator."""
        return self.count()

    def __getitem__(self, index: int | slice) -> SubQuiver | list[SubQuiver]:
        """Index or slice into the materialized list of subquivers."""
        return self.to_list()[index]

    def __repr__(self) -> str:
        """Return a concise summary string of the subquiver iterator."""
        return (
            f"SubQuiverIterator(n_parent={self.quiver.n}, "
            f"min_nodes={self.min_nodes}, max_nodes={self.max_nodes})"
        )

