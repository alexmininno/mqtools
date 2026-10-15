r"""Base classes and plotting foundations for quiver transition diagrams.

Provides graph-building workflows, layout engines, and Matplotlib rendering
utilities for hierarchical moduli space directed graphs.
"""

import matplotlib.pyplot as plt
import networkx as nx

from ..quiver import Quiver
from ..utils import sort_algebra_labels


class BaseDiagram:
    """Base class for hierarchical diagram generation.

    This class provides the core engine for maintaining a directed graph of
    `Quiver` objects (theories). It handles isomorphism checking,
    Weisfeiler-Lehman hashing for fast node lookups, and provides robust layout
    and plotting capabilities (hierarchical, dimensional, circular, spring).
    """

    def __init__(self, quiver: Quiver):
        """Initializes the diagram engine for a given parent quiver.

        Args:
            quiver (Quiver): The initial quiver defining the parent
                theory.
        """
        self.parent_quiver = quiver
        self.quiver = quiver
        self.graph = nx.DiGraph()
        # theory_store: {node_id: Quiver}
        self.theory_store: dict[int, Quiver] = {}
        # hash_map: {hash_str: [node_id1, node_id2, ...]}
        self.hash_map: dict[str, list[int]] = {}
        self._node_counter = 0

    def _get_quiver_hash(self, quiver: Quiver) -> str:
        """Generates a Weisfeiler-Lehman graph hash for a quiver."""
        g = quiver.graph.copy()
        for i, data in g.nodes(data=True):
            # Include rank, flavor, and rebalancing flag in node label.
            # Hasse uses full label. Deformer excludes is_rebalancing for iso?
            # Actually Deformer uses full label for HASH, but stricter iso
            # check?
            # No, DeformerDiagram `_get_quiver_hash` EXCLUDED is_rebalancing
            # from iso?
            # Wait, DeformerDiagram `_are_isomorphic` commentary said:
            # "Ignore is_rebalancing for isomorphism".
            # HasseDiagram `_are_isomorphic` checked it.
            # We should probably default to checking everything, and
            # subclass overrides if needed.
            # But simpler: make hash inclusive, and isomorphism check
            # configurable.

            node_data = data["data"]
            f_str = f"{node_data.rank}_{node_data.is_flavor}"
            label = f"{f_str}_{node_data.is_rebalancing}"
            g.nodes[i]["label"] = label

        # We use weight as edge attribute
        return nx.weisfeiler_lehman_graph_hash(
            g, node_attr="label", edge_attr="weight"
        )

    def _are_isomorphic(self, quiver1: Quiver, quiver2: Quiver) -> bool:
        """Checks if two quivers are isomorphic.

        Default implementation checks rank, flavor, and rebalancing.
        Override in subclasses if needed.
        """
        if quiver1.n != quiver2.n:
            return False

        def node_match(d1, d2):
            n1, n2 = d1["data"], d2["data"]
            return (
                n1.rank == n2.rank
                and n1.is_flavor == n2.is_flavor
                and n1.is_rebalancing == n2.is_rebalancing
            )

        def edge_match(d1, d2):
            return d1.get("weight", 1) == d2.get("weight", 1)

        nm = nx.isomorphism.GraphMatcher(
            quiver1.graph,
            quiver2.graph,
            node_match=node_match,
            edge_match=edge_match,
        )
        return nm.is_isomorphic()

    def _find_existing_node(self, quiver: Quiver) -> int | None:
        q_hash = self._get_quiver_hash(quiver)
        if q_hash not in self.hash_map:
            return None

        for node_id in self.hash_map[q_hash]:
            if self._are_isomorphic(quiver, self.theory_store[node_id]):
                return node_id
        return None

    def _add_quiver_node(self, quiver: Quiver) -> int:
        existing_id = self._find_existing_node(quiver)
        if existing_id is not None:
            return existing_id

        node_id = self._node_counter
        self._node_counter += 1

        self.theory_store[node_id] = quiver

        q_hash = self._get_quiver_hash(quiver)
        if q_hash not in self.hash_map:
            self.hash_map[q_hash] = []
        self.hash_map[q_hash].append(node_id)

        self.graph.add_node(node_id)
        return node_id

    def build(self, **kwargs):
        """Constructs the hierarchical directed graph of theories.

        This method must be overridden by subclasses to define the specific
        generation algorithm.

        Args:
            **kwargs: Additional parameters for diagram generation.

        Raises:
            NotImplementedError: Subclasses must implement this method.
        """
        raise NotImplementedError("Subclasses must implement build.")

    def _get_levels(self) -> dict[int, int]:
        """Computes the topological level of each node in the directed graph.

        The level corresponds to the longest path from the source node (node
        0). In the presence of a cycle, the computation falls back to the
        shortest path length from the source.

        Returns:
            Dict[int, int]: A dictionary mapping node IDs to their topological
                level.
        """
        levels = {0: 0}
        try:
            for node in nx.topological_sort(self.graph):
                if node == 0:
                    continue
                preds = list(self.graph.predecessors(node))
                if preds:
                    levels[node] = max(levels[p] for p in preds) + 1
                else:
                    levels[node] = 0
        except nx.NetworkXUnfeasible:
            # Cycle detected
            levels = dict(nx.single_source_shortest_path_length(self.graph, 0))
        return levels

    def _hierarchical_layout(self) -> dict[int, list[float]]:
        """Computes a hierarchical layout for the directed graph.

        Nodes are arranged into horizontal layers according to their
        topological level.

        Returns:
            Dict[int, List[float]]: A dictionary mapping node IDs to $(x, y)$
                coordinates.
        """
        levels = self._get_levels()
        level_map = {}
        for node, level in levels.items():
            if level not in level_map:
                level_map[level] = []
            level_map[level].append(node)

        pos = {}
        max_level = max(level_map.keys()) if level_map else 0

        for level, nodes in level_map.items():
            y = 1.0 - (level / max_level if max_level > 0 else 0)
            width = len(nodes)
            for i, node in enumerate(sorted(nodes)):
                x = (i + 0.5) / width if width > 0 else 0.5
                pos[node] = [x, y]
        return pos

    def _dimension_layout(self) -> dict[int, list[float]]:
        r"""Computes a layout based on the Higgs branch dimension.

        Nodes are arranged into horizontal layers corresponding to
        $\dim_{\mathbb{H}} \mathcal{H}$.

        Returns:
            Dict[int, List[float]]: A dictionary mapping node IDs to $(x, y)$
                coordinates.
        """
        pos = {}
        dims = {i: q.dim_hb() for i, q in self.theory_store.items()}
        # Handle empty case
        if not dims:
            return {}

        max_dim = max(dims.values())
        min_dim = min(dims.values())
        span = max_dim - min_dim

        dim_map = {}
        for node_id, dim in dims.items():
            if dim not in dim_map:
                dim_map[dim] = []
            dim_map[dim].append(node_id)

        for dim, nodes in dim_map.items():
            y = (dim - min_dim) / span if span > 0 else 0.5
            width = len(nodes)
            for i, node in enumerate(sorted(nodes)):
                x = (i + 0.5) / width if width > 0 else 0.5
                pos[node] = [x, y]
        return pos

    def plot(
        self,
        filename: str | None = None,
        layout: str = "hierarchical",
        draw_quivers: bool = False,
        quiver_size: float = 0.15,
        hide_nodes: bool = False,
        title: str = "Diagram",
        node_color: str = "lightblue",
    ):
        """Plots the directed graph diagram of theories.

        Args:
            filename (str, optional): If provided, saves the plot to this file
                path. Otherwise, displays the plot interactively.
            layout (str): The graph layout algorithm to use. Options are
                'hierarchical', 'dimension', 'circular', or 'spring'. Defaults
                to 'hierarchical'.
            draw_quivers (bool): If True, draws mini quiver plots inside the
                diagram nodes.
            quiver_size (float): The relative size of the mini quivers when
                `draw_quivers=True`.
            hide_nodes (bool): If True, hides the underlying networkx nodes
                when drawing quivers.
            title (str): The title of the plot.
            node_color (str): The color of the networkx nodes.
        """
        if layout == "hierarchical":
            pos = self._hierarchical_layout()
        elif layout == "dimension":
            pos = self._dimension_layout()
        elif layout == "circular":
            pos = nx.circular_layout(self.graph)
        else:
            try:
                pos = nx.spring_layout(self.graph)
            except ImportError:
                pos = nx.circular_layout(self.graph)

        plt.figure(figsize=(12, 8))

        node_size_q = max(50, int(300 * quiver_size))
        font_size_q = max(4, int(40 * quiver_size))

        if not (draw_quivers and hide_nodes):
            nx.draw_networkx_nodes(
                self.graph, pos, node_size=700, node_color=node_color
            )
            nx.draw_networkx_labels(self.graph, pos)

        solid_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") == "solid"
        ]
        dashed_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") == "dashed"
        ]

        if solid_edges:
            nx.draw_networkx_edges(
                self.graph,
                pos,
                edgelist=solid_edges,
                arrowstyle="->",
                arrowsize=20,
                style="solid",
            )
        if dashed_edges:
            nx.draw_networkx_edges(
                self.graph,
                pos,
                edgelist=dashed_edges,
                arrowstyle="->",
                arrowsize=20,
                style="dashed",
            )
        edge_labels = {
            (u, v): ", ".join(sort_algebra_labels(d.get("types", [])))
            for u, v, d in self.graph.edges(data=True)
        }
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels)

        if draw_quivers:
            ax = plt.gca()
            for node_id, p in pos.items():
                q = self.theory_store[node_id]
                trans = ax.transData.transform(p)
                trans_axes = ax.transAxes.inverted().transform(trans)
                size = quiver_size
                box_ax = ax.inset_axes(
                    [
                        trans_axes[0] - size / 2,
                        trans_axes[1] - size / 2,
                        size,
                        size,
                    ]
                )
                q.plot(ax=box_ax, node_size=node_size_q, font_size=font_size_q)
                box_ax.set_axis_off()
                if hide_nodes:
                    box_ax.set_title(f"Node {node_id}", fontsize=8, pad=0)
                for spine in box_ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color("gray")
                    spine.set_linewidth(0.5)

        plt.title(title)
        if filename:
            plt.savefig(filename)
            print(f"{title} saved to {filename}")
        else:
            plt.show()

    def get_minimal_theories(self) -> list[int]:
        """Returns the node IDs of the minimal theories in the diagram.

        A minimal theory is defined as a node with no outgoing edges
        (out-degree 0).

        Returns:
            List[int]: A list of node IDs corresponding to minimal theories.
        """
        return [n for n in self.graph.nodes() if self.graph.out_degree(n) == 0]

    def plot_theory_gallery(self, cols: int = 3, filename: str | None = None):
        """Plots a grid gallery of distinct theory quivers in the diagram.

        Args:
            cols (int): The number of columns in the gallery grid. Defaults
                to 3.
            filename (str, optional): If provided, saves the gallery to this
                file.
        """
        node_ids = sorted(self.theory_store.keys())
        num_theories = len(node_ids)
        rows = (num_theories + cols - 1) // cols

        _fig, axes = plt.subplots(
            rows, cols, figsize=(cols * 4, rows * 4), squeeze=False
        )
        axes_flat = axes.flatten()

        for i, node_id in enumerate(node_ids):
            ax = axes_flat[i]
            q = self.theory_store[node_id]
            q.plot(ax=ax)
            ax.set_title(f"Node {node_id}")

        for i in range(num_theories, len(axes_flat)):
            axes_flat[i].axis("off")

        plt.tight_layout()
        if filename:
            plt.savefig(filename)
            print(f"Theory gallery saved to {filename}")
        else:
            plt.show()
