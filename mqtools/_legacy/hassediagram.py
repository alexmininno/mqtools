import networkx as nx
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
from .quiver import Quiver
from .deformer import QuiverSubtraction
from .utils import sort_algebra_labels


class HasseDiagram:
    """
    Constructs a Hasse diagram of quiver subtractions starting from a
    parent theory.
    """

    def __init__(self, parent_quiver: Quiver):
        self.parent_quiver = parent_quiver
        self.graph = nx.DiGraph()
        # theory_store: {node_id: Quiver}
        self.theory_store: Dict[int, Quiver] = {}
        # hash_map: {hash_str: [node_id1, node_id2, ...]}
        self.hash_map: Dict[str, List[int]] = {}
        self._node_counter = 0

    def _get_quiver_hash(self, q: Quiver) -> str:
        """
        Generates a Weisfeiler-Lehman graph hash for a quiver.
        """
        g = q.graph.copy()
        for i, data in g.nodes(data=True):
            # Include rank, flavor, and rebalancing flag in node label
            node_data = data["data"]
            f_str = f"{node_data.rank}_{node_data.is_flavor}"
            label = f"{f_str}_{node_data.is_rebalancing}"
            g.nodes[i]["label"] = label

        # We use weight as edge attribute
        return nx.weisfeiler_lehman_graph_hash(g, node_attr="label", edge_attr="weight")

    def _are_isomorphic(self, q1: Quiver, q2: Quiver) -> bool:
        """
        Checks if two quivers are isomorphic, including node ranks
        and edge weights.
        """
        if q1.n != q2.n:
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
            q1.graph, q2.graph, node_match=node_match, edge_match=edge_match
        )
        return nm.is_isomorphic()

    def _find_existing_node(self, quiver: Quiver) -> Optional[int]:
        """
        Finds the node ID of a quiver if it already exists in the diagram.
        """
        q_hash = self._get_quiver_hash(quiver)
        if q_hash not in self.hash_map:
            return None

        # Check potential candidates for actual isomorphism
        for node_id in self.hash_map[q_hash]:
            if self._are_isomorphic(quiver, self.theory_store[node_id]):
                return node_id
        return None

    def _add_quiver_node(self, quiver: Quiver) -> int:
        """
        Adds a quiver to the diagram if it doesn't exist, and returns
        its node ID.
        """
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

    def build(
        self,
        rank_limit: int = 10,
        algebra: Optional[List[str]] = None,
        max_depth: Optional[int] = None,
    ):
        """
        Recursively builds the Hasse diagram.
        """
        root_id = self._add_quiver_node(self.parent_quiver)
        queue = [(root_id, 0)]
        processed = set()

        while queue:
            current_id, depth = queue.pop(0)

            if max_depth is not None and depth >= max_depth:
                continue

            if current_id in processed:
                continue

            processed.add(current_id)
            current_quiver = self.theory_store[current_id]

            sub_tool = QuiverSubtraction(current_quiver)
            for name, sub, template in sub_tool.find_subtractions(
                rank_limit=rank_limit, algebra=algebra
            ):
                result_quiver = sub_tool.apply_subtraction(sub, template)
                result_id = self._add_quiver_node(result_quiver)
                # Add edge with subtraction type
                if not self.graph.has_edge(current_id, result_id):
                    self.graph.add_edge(current_id, result_id, types=[name])
                else:
                    edge_data = self.graph.get_edge_data(current_id, result_id)
                    if name not in edge_data["types"]:
                        edge_data["types"].append(name)

                if result_id not in processed:
                    queue.append((result_id, depth + 1))

    def _get_levels(self) -> Dict[int, int]:
        """
        Computes levels for each node in the DAG using the longest path
        from the root. This is standard for Hasse diagrams.
        """
        levels = {0: 0}
        # DAG longest path leveling
        for node in nx.topological_sort(self.graph):
            if node == 0:
                continue
            preds = list(self.graph.predecessors(node))
            if preds:
                levels[node] = max(levels[p] for p in preds) + 1
            else:
                levels[node] = 0
        return levels

    def _hierarchical_layout(self) -> Dict[int, List[float]]:
        """
        Computes a hierarchical (top-down) layout for the graph.
        """
        levels = self._get_levels()

        # Reverse map: level -> [nodes]
        level_map = {}
        for node, level in levels.items():
            if level not in level_map:
                level_map[level] = []
            level_map[level].append(node)

        pos = {}
        max_level = max(level_map.keys()) if level_map else 0

        for level, nodes in level_map.items():
            # Y coordinate based on level (top-down)
            y = 1.0 - (level / max_level if max_level > 0 else 0)
            # X coordinate: spread nodes evenly
            width = len(nodes)
            for i, node in enumerate(sorted(nodes)):
                x = (i + 0.5) / width if width > 0 else 0.5
                pos[node] = [x, y]

        return pos

    def _dimension_layout(self) -> Dict[int, List[float]]:
        """
        Computes a layout where vertical position is based on Higgs Branch
        dimension.
        """
        pos = {}
        dims = {i: q.dimHB() for i, q in self.theory_store.items()}
        max_dim = max(dims.values()) if dims else 1
        min_dim = min(dims.values()) if dims else 0
        span = max_dim - min_dim

        # Group by dimension for X-spread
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
        filename: Optional[str] = None,
        layout: str = "hierarchical",
        draw_quivers: bool = False,
        quiver_size: float = 0.15,
        hide_nodes: bool = False,
    ):
        """
        Plots the Hasse diagram.

        Args:
            filename (str, optional): If provided, saves the plot to this file.
            layout (str): The layout algorithm to use: "hierarchical" (longest
                path), "dimension" (by dimHB), "spring", or "circular".
                Defaults to "hierarchical".
            draw_quivers (bool): If True, draws a miniature quiver plot at each
                node of the Hasse diagram. Defaults to False.
            quiver_size (float): The relative size of the inset quiver plots.
                Defaults to 0.15.
            hide_nodes (bool): If True, hides the background node circles and
                labels, showing only the quivers. Defaults to False.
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

        # Scaling for inset quivers
        node_size_q = max(50, int(300 * quiver_size))
        font_size_q = max(4, int(40 * quiver_size))

        if not (draw_quivers and hide_nodes):
            nx.draw_networkx_nodes(
                self.graph, pos, node_size=700, node_color="lightblue"
            )
            nx.draw_networkx_labels(self.graph, pos)

        nx.draw_networkx_edges(self.graph, pos, arrowstyle="->", arrowsize=20)
        edge_labels = {
            (u, v): ", ".join(sort_algebra_labels(d["types"]))
            for u, v, d in self.graph.edges(data=True)
        }
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels)

        if draw_quivers:
            # We add inset axes for each node
            ax = plt.gca()
            for node_id, p in pos.items():
                q = self.theory_store[node_id]

                # Position transformations for inset placement
                trans = ax.transData.transform(p)
                trans_axes = ax.transAxes.inverted().transform(trans)

                # Small box around the node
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

                # If nodes are hidden, add the node ID as a title
                if hide_nodes:
                    box_ax.set_title(f"Node {node_id}", fontsize=8, pad=0)

                # Draw a subtle border
                for spine in box_ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color("gray")
                    spine.set_linewidth(0.5)

        plt.title("Hasse Diagram of Quiver Subtractions")
        if filename:
            plt.savefig(filename)
            print(f"Hasse diagram saved to {filename}")
        else:
            plt.show()

    def get_minimal_theories(self) -> List[int]:
        """
        Returns the IDs of the minimal theories (leaf nodes in the
        Hasse diagram).
        """
        return [n for n in self.graph.nodes() if self.graph.out_degree(n) == 0]

    def plot_theory_gallery(self, cols: int = 3, filename: Optional[str] = None):
        """
        Plots all quivers in the diagram in a grid layout.

        Args:
            cols (int): Number of columns in the grid. Defaults to 3.
            filename (str, optional): If provided, saves the plot to this file.
        """
        node_ids = sorted(self.theory_store.keys())
        num_theories = len(node_ids)
        rows = (num_theories + cols - 1) // cols

        fig, axes = plt.subplots(
            rows, cols, figsize=(cols * 4, rows * 4), squeeze=False
        )
        axes_flat = axes.flatten()

        for i, node_id in enumerate(node_ids):
            ax = axes_flat[i]
            q = self.theory_store[node_id]
            q.plot(ax=ax)
            ax.set_title(f"Node {node_id}")

        # Hide unused subplots
        for i in range(num_theories, len(axes_flat)):
            axes_flat[i].axis("off")

        plt.tight_layout()
        if filename:
            plt.savefig(filename)
            print(f"Theory gallery saved to {filename}")
        else:
            plt.show()
