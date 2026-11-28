"""Subquiver data structures and subgraph iteration utilities.

Encapsulates matched subquiver instances and provides generators to iterate
over valid topological embeddings of Dynkin diagrams inside parent quivers.
"""

import copy
from collections.abc import Generator
from typing import Any

import networkx as nx

from ..core import _remap_hs_kwargs
from ..physics import dim_hb as _dim_hb
from ..quiver import Quiver, QuiverNode


def _extract_subquiver_hs_kwargs(
    quiver: Quiver,
    node_map: dict[int, int],
) -> dict[str, Any]:
    """Remap parent `hs_kwargs` onto an induced subquiver vertex numbering.

    Args:
        quiver (Quiver): Parent quiver instance.
        node_map (dict[int, int]): Mapping `{parent_idx: local_idx}` for
            vertices in the subquiver.

    Returns:
        dict[str, Any]: Remapped `hs_kwargs` dictionary for the subquiver.
    """
    if not quiver.hs_kwargs:
        return {}
    remapped = _remap_hs_kwargs(quiver.hs_kwargs, node_map)
    if len(node_map) < quiver.n:
        for whole_key in ("group", "subgroup", "generators", "wreathed"):
            remapped.pop(whole_key, None)
        if str(remapped.get("branch", "")).startswith("wreathed"):
            remapped.pop("branch", None)
    hi_val = remapped.get("half_integer")
    if isinstance(hi_val, (list, tuple, set, frozenset)):
        mapped_hi = [
            node_map[int(u)]
            for u in hi_val
            if isinstance(u, int)
            and not isinstance(u, bool)
            and int(u) in node_map
        ]
        if mapped_hi:
            remapped["half_integer"] = (
                type(hi_val)(mapped_hi)
                if isinstance(hi_val, (tuple, set, frozenset))
                else mapped_hi
            )
        else:
            remapped["half_integer"] = False
    return remapped


class SubQuiver(Quiver):
    """Induced subquiver Q_sub subset Q.

    Inherits from `Quiver` so that dimension calculations (`dim_cb`, `dim_hb`),
    balance classification (`classify_quiver`), Hilbert series evaluation
    (`hilbert_series`), and plotting (`plot`, `to_tikz`) operate directly on the
    subquiver without explicit conversion. The topological embedding into the
    parent graph is tracked through `node_indices` and the parent-indexed
    `subgraph`.

    Attributes:
        quiver (Quiver): The parent quiver from which this subquiver was
            extracted.
        parent_quiver (Quiver): Alias for `quiver`.
        node_indices (list[int]): Node indices in the parent quiver.
        subgraph (nx.Graph): Induced subgraph carrying the original parent
            node indices.
    """

    def __init__(
        self,
        quiver: Quiver,
        node_indices: list[int],
        graph: nx.Graph | None = None,
        mapping: dict[int, int] | None = None,
    ) -> None:
        """Initialize the induced SubQuiver as a full-featured Quiver.

        Args:
            quiver (Quiver): Parent quiver instance.
            node_indices (list[int]): Indices of the parent quiver nodes that
                form the induced subgraph.
            graph (nx.Graph | None, optional): Pre-sliced induced subgraph of
                `quiver.graph`. If `None`, extracted automatically via
                `quiver.graph.subgraph(node_indices).copy()`.
            mapping (dict[int, int] | None, optional): Optional isomorphism map
                `{parent_node_idx: template_node_idx}` attached during
                template matching. Defaults to `None`.

        Raises:
            TypeError: If `quiver` is not a `Quiver` or `node_indices` contains
                non-integers.
            ValueError: If `node_indices` contains unknown or duplicate parent
                node IDs.
        """
        if not isinstance(quiver, Quiver):
            raise TypeError(
                f"Expected Quiver instance, got {type(quiver).__name__}."
            )
        raw_indices = list(node_indices)
        seen_indices: set[int] = set()
        clean_indices: list[int] = []
        for idx in raw_indices:
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise TypeError(
                    "SubQuiver node_indices must be integers, "
                    f"got {type(idx).__name__}: {idx!r}."
                )
            if idx not in quiver.graph:
                raise ValueError(
                    f"Node index {idx} is not present in parent quiver."
                )
            if idx in seen_indices:
                raise ValueError(
                    f"Duplicate node index {idx} in SubQuiver node_indices."
                )
            seen_indices.add(idx)
            clean_indices.append(idx)

        self.quiver = quiver
        self.parent_quiver = quiver
        self.node_indices = clean_indices
        if graph is None:
            graph = quiver.graph.subgraph(self.node_indices).copy()
        self.subgraph = graph
        if mapping is not None:
            self.mapping = mapping

        sorted_indices = sorted(self.node_indices)
        self.parent_to_local = {
            old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)
        }
        self.local_to_parent = dict(enumerate(sorted_indices))

        new_nodes: list[QuiverNode] = []
        for old_idx in sorted_indices:
            parent_node_data = quiver.graph.nodes[old_idx]["data"]
            new_nodes.append(
                QuiverNode(
                    rank=parent_node_data.rank,
                    is_flavor=parent_node_data.is_flavor,
                    is_rebalancing=parent_node_data.is_rebalancing,
                    algebra=parent_node_data.algebra,
                    epsilon=parent_node_data.epsilon,
                    global_form=parent_node_data.global_form,
                    discrete_theta=parent_node_data.discrete_theta,
                )
            )

        new_edges: list[tuple[int, int, int | tuple]] = []
        for u, v, data in self.subgraph.edges(data=True):
            if u in self.parent_to_local and v in self.parent_to_local:
                u_lo, u_hi = (u, v) if u <= v else (v, u)
                weight = data.get("weight", 1)
                new_edges.append(
                    (
                        self.parent_to_local[u_lo],
                        self.parent_to_local[u_hi],
                        weight,
                    )
                )

        sub_fh = (
            quiver.free_hypers if len(sorted_indices) == quiver.n else 0
        )
        sub_hs_kw = _extract_subquiver_hs_kwargs(quiver, self.parent_to_local)
        super().__init__(
            new_nodes,
            new_edges,
            graph_type=quiver.graph_type,
            free_hypers=sub_fh,
            hs_kwargs=sub_hs_kw or None,
        )
        induced_hes = []
        for he in quiver.hyperedges:
            if all(u in self.parent_to_local for u in he["nodes"]):
                he_cp = copy.deepcopy(he)
                he_cp["nodes"] = tuple(
                    self.parent_to_local[u] for u in he["nodes"]
                )
                induced_hes.append(he_cp)
        if induced_hes:
            self.graph.graph["hyperedges"] = induced_hes
            self.compute_excess()

    def get_quiver(self, ranks: int | list[int] | None = None) -> Quiver:
        """Convert the subgraph into a standalone `Quiver`.

        By default, preserves the node ranks, algebras, parities, flavor
        flags, and induced multi-node hyperedges from the parent quiver.

        Args:
            ranks (int | list[int] | None, optional): New ranks to assign to
                the subquiver nodes:
                - If `int`: the same rank is assigned to all nodes.
                - If `list`: assigned individually in sorted `node_indices`
                  order.
                - If `None`: original ranks from the parent are preserved.

        Returns:
            Quiver: A standalone `Quiver` instance.

        Raises:
            ValueError: If `ranks` is a list whose length does not equal
                `self.n`.
        """
        sorted_indices = sorted(self.node_indices)
        mapping = {
            old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)
        }

        new_ranks = None
        if isinstance(ranks, int):
            new_ranks = [ranks] * self.n
        elif isinstance(ranks, list):
            if len(ranks) != self.n:
                raise ValueError(
                    f"Ranks list must have length {self.n}, got {len(ranks)}"
                )
            new_ranks = ranks

        new_nodes = []
        for i, old_idx in enumerate(sorted_indices):
            parent_node_data = self.quiver.graph.nodes[old_idx]["data"]
            rank = parent_node_data.rank if new_ranks is None else new_ranks[i]
            new_node = QuiverNode(
                rank=rank,
                is_flavor=parent_node_data.is_flavor,
                is_rebalancing=parent_node_data.is_rebalancing,
                algebra=parent_node_data.algebra,
                epsilon=parent_node_data.epsilon,
                global_form=parent_node_data.global_form,
                discrete_theta=parent_node_data.discrete_theta,
            )
            new_nodes.append(new_node)

        new_edges = []
        for u, v, data in self.subgraph.edges(data=True):
            if u in mapping and v in mapping:
                u_lo, u_hi = (u, v) if u <= v else (v, u)
                weight = data.get("weight", 1)
                new_edges.append((mapping[u_lo], mapping[u_hi], weight))
        sub_fh = (
            self.quiver.free_hypers
            if len(sorted_indices) == self.quiver.n
            else 0
        )
        sub_hs_kw = _extract_subquiver_hs_kwargs(self.quiver, mapping)
        out = Quiver(
            new_nodes,
            new_edges,
            graph_type=self.quiver.graph_type,
            free_hypers=sub_fh,
            hs_kwargs=sub_hs_kw or None,
        )
        induced_hes = []
        for he in self.quiver.hyperedges:
            if all(u in mapping for u in he["nodes"]):
                he_cp = copy.deepcopy(he)
                he_cp["nodes"] = tuple(mapping[u] for u in he["nodes"])
                induced_hes.append(he_cp)
        if induced_hes:
            out.graph.graph["hyperedges"] = induced_hes
            out.compute_excess()
        return out

    def __repr__(self) -> str:
        """Return a concise summary string of the subquiver.

        Returns:
            str: Formatted summary including node indices, labels, balance
            status, and branch dimensions.
        """
        nodes_str = ", ".join(
            f"{p_idx}: {nd.label}"
            for p_idx, nd in zip(
                sorted(self.node_indices), self.nodes, strict=False
            )
        )
        mapping_val = getattr(self, "mapping", None)
        mapping_str = (
            f", mapping={mapping_val}" if mapping_val is not None else ""
        )
        hb_val = _dim_hb(self, warn=False)
        return (
            f"SubQuiver(node_indices={self.node_indices}, "
            f"nodes=[{nodes_str}], status={self.status!r}, "
            f"dim_cb={int(self.dim_cb)}, "
            f"dim_hb={hb_val}{mapping_str})"
        )


class SubQuiverIterator:
    """Iterate over connected induced subquivers of a parent quiver.

    Generates all connected induced subgraphs with node cardinality within
    the interval [k_min, k_max], yielding smaller subquivers prior to larger
    ones via breadth-first search over node subsets.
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

        Raises:
            TypeError: If `quiver` is not a `Quiver` or `min_nodes`/`max_nodes`
                is not an integer.
            ValueError: If an explicit `max_nodes` is smaller than `min_nodes`.
        """
        if not isinstance(quiver, Quiver):
            raise TypeError(
                f"Expected Quiver instance, got {type(quiver).__name__}."
            )
        if isinstance(min_nodes, bool) or not isinstance(min_nodes, int):
            raise TypeError(
                f"min_nodes must be an integer, got {type(min_nodes).__name__}."
            )
        if max_nodes is not None and (
            isinstance(max_nodes, bool) or not isinstance(max_nodes, int)
        ):
            raise TypeError(
                f"max_nodes must be an integer, got {type(max_nodes).__name__}."
            )
        self.quiver = quiver
        self.min_nodes = max(1, min_nodes)
        if max_nodes is not None:
            if self.min_nodes > max_nodes:
                raise ValueError("min_nodes must be <= max_nodes")
            self.max_nodes = min(max_nodes, quiver.n)
        else:
            self.max_nodes = quiver.n

    def __iter__(self) -> Generator[SubQuiver]:
        """Yields `SubQuiver` objects representing connected subgraphs.

        The generation is ordered by size. It is performed using a
        breadth-first search (BFS) approach over subsets of nodes, ensuring
        that all subquivers of size `k` are yielded before `k+1`.

        Yields:
            SubQuiver: A connected subgraph of the parent quiver.
        """
        if self.quiver.n < self.min_nodes or self.max_nodes < self.min_nodes:
            return
        visited: set[frozenset[int]] = set()
        layers: dict[int, list[frozenset[int]]] = {}
        first_layer: list[frozenset[int]] = []
        for i in self.quiver.graph.nodes():
            subset = frozenset([i])
            first_layer.append(subset)
            visited.add(subset)
        if first_layer:
            layers[1] = first_layer

        active_hes = self.quiver.hyperedges

        # Process layers by exact node cardinality
        for size in range(1, self.max_nodes + 1):
            current_layer = layers.get(size, [])
            if not current_layer:
                continue

            for nodes_subset in current_layer:
                # 1. Yield current if size matches criteria and induced
                # subhypergraph is connected
                if size >= self.min_nodes:
                    indices = sorted(nodes_subset)
                    subgraph = self.quiver.graph.subgraph(indices).copy()
                    sub = SubQuiver(
                        self.quiver,
                        indices,
                        subgraph,
                    )
                    if size == 1 or len(sub.connected_components()) == 1:
                        yield sub

                # 2. Generate connected expansion candidates
                if size < self.max_nodes:
                    potential_expansions = set()
                    for node in nodes_subset:
                        for neighbor in self.quiver.graph.neighbors(node):
                            if neighbor not in nodes_subset:
                                potential_expansions.add(neighbor)
                    for neighbor in sorted(potential_expansions):
                        new_frozen = nodes_subset | {neighbor}
                        if new_frozen not in visited:
                            visited.add(new_frozen)
                            layers.setdefault(len(new_frozen), []).append(
                                new_frozen
                            )

                    for he in active_hes:
                        he_set = frozenset(he["nodes"])
                        if (
                            bool(nodes_subset & he_set)
                            and not he_set.issubset(nodes_subset)
                        ):
                            new_frozen = nodes_subset | he_set
                            if (
                                len(new_frozen) <= self.max_nodes
                                and new_frozen not in visited
                            ):
                                visited.add(new_frozen)
                                layers.setdefault(len(new_frozen), []).append(
                                    new_frozen
                                )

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

    def get_subquivers_of_size(
        self, k: int, connected: bool = True
    ) -> list[SubQuiver]:
        """Return all induced subquivers with exactly `k` nodes.

        Args:
            k (int): Target node count (1 <= k <= |V|).
            connected (bool): If True, return only connected induced subgraphs.
                Defaults to True.

        Returns:
            list[SubQuiver]: Induced `SubQuiver` instances of size `k`.
        """
        if k < 1 or k > self.quiver.n:
            return []
        if connected:
            it = SubQuiverIterator(self.quiver, min_nodes=k, max_nodes=k)
            return list(it)
        from itertools import combinations

        results: list[SubQuiver] = []
        for combo in combinations(sorted(self.quiver.graph.nodes()), k):
            indices = list(combo)
            subgraph = self.quiver.graph.subgraph(indices).copy()
            results.append(SubQuiver(self.quiver, indices, subgraph))
        return results

    def get_all_connected_subquivers(self) -> list[SubQuiver]:
        """Return all connected induced subquivers across the configured range.

        Returns:
            list[SubQuiver]: Materialized list of connected `SubQuiver`
            objects.
        """
        return list(self)

    def __len__(self) -> int:
        """Return the total number of subquivers yielded by the iterator.

        Returns:
            int: Total count of connected induced subquivers.
        """
        return self.count()

    def __getitem__(self, index: int | slice) -> SubQuiver | list[SubQuiver]:
        """Index or slice into the materialized list of subquivers.

        Args:
            index (int | slice): Zero-based integer index or slice.

        Returns:
            SubQuiver | list[SubQuiver]: Selected subquiver or list of
            subquivers.
        """
        return self.to_list()[index]

    def __repr__(self) -> str:
        """Return a concise summary string of the subquiver iterator.

        Returns:
            str: String representation displaying parent size and node bounds.
        """
        return (
            f"SubQuiverIterator(n_parent={self.quiver.n}, "
            f"min_nodes={self.min_nodes}, max_nodes={self.max_nodes})"
        )
