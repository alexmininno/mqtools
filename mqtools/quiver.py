r"""User-facing Quiver class integrating topological, physical, and plot tools.

Extends the core quiver graph representation with methods for computing moduli
space dimensions, balance vectors, unframing operations, and visual rendering.
"""

from __future__ import annotations

# Re-export QuiverNode and CoreQuiver functionality
from .core import CoreQuiver, QuiverNode


class Quiver(CoreQuiver):
    """Full-featured Quiver class for analytical, physical, and visual logic.

    This class inherits from `CoreQuiver` and acts as the primary user-facing
    class for Quiver representations. It integrates logic from the `physics`,
    `analysis`, and `plotting` modules directly as instance methods.
    """

    def __init__(
        self,
        node_list: list[QuiverNode],
        edges_list: list[tuple[int, int] | tuple[int, int, int]],
        strict: bool = False,
        graph_type: str = "A",
    ):
        """Initializes the Quiver, computing node excesses and connectivity.

        Args:
            node_list (list[QuiverNode]): Node specifications defining gauge
                algebras, ranks, and flavor types.
            edges_list (list[tuple[int, int] | tuple[int, int, int]]): Edge
                connections and associated hypermultiplet multiplicities.
            strict (bool): If True, raises on underbalanced gauge
                nodes. Defaults to False.
            graph_type (str): Dynkin classification or family identifier
                (e.g., 'A', 'B', 'C', 'D'). Defaults to 'A'.
        """
        super().__init__(node_list, edges_list, strict, graph_type)
        self.compute_excess()
        self.compute_connection()

        self.validate_excess(strict=strict)

    def validate_excess(self, strict: bool = False) -> None:
        """Validates if the quiver has any underbalanced gauge nodes.

        Args:
            strict (bool): If True, raises a ValueError when underbalanced
                nodes are present. Defaults to False.
        """
        return physics.validate_excess(self, strict)

    def classify_quiver(self) -> str:
        """Classifies quiver balance ('Good', 'Bad', or 'Ugly') via excess.

        Returns:
            str: The classification.
        """
        return physics.classify_quiver(self)

    def dim_hb(self) -> int:
        """Computes the dimension of the Higgs Branch.

        Returns:
            int: The dimension of the Higgs Branch.
        """
        return physics.dim_hb(self)

    def dim_cb(self) -> int:
        """Computes the dimension of the Coulomb Branch.

        Returns:
            int: The dimension of the Coulomb Branch.
        """
        return physics.dim_cb(self)

    # Temporary backward-compatibility aliases; will be removed in a future
    # release.
    dimHB = dim_hb  # noqa: N815
    dimCB = dim_cb  # noqa: N815

    def _compute_node_excess(self, node_idx: int) -> int:
        """Compute excess number for a single node based on its algebra.

        (Internal method exposed for backward compatibility).
        """
        return physics._compute_node_excess(self, node_idx)

    def compute_excess(self) -> None:
        """Computes and assigns excess numbers to all nodes in the quiver."""
        physics.compute_excess(self)

    def compute_connection(self) -> None:
        """Assigns cluster IDs to connected components of the quiver graph.

        Updates `self.ncc` with the total number of connected components.
        """
        self.ncc = analysis.compute_connection(self)

    def drop_zeros(self) -> None:
        """Removes nodes with rank 0 and re-indexes the graph.

        Recomputes excess numbers and connected components.
        """
        super().drop_zeros()
        self.compute_excess()
        self.compute_connection()

    def unframe(self):
        r"""Maps a framed quiver $\mathcal{Q}$ to its unframed form.

        Transforms framed quiver $\mathcal{Q}$ into $\widetilde{\mathcal{Q}}$.

        This operation substitutes the non-compact flavor symmetries with a
        compact, decoupled center-of-mass $\text{U}(1)$ gauge node. The
        algorithm preserves all internal gauge nodes in their original sequence.
        Flavor nodes are excised. In their place, a single $\text{U}(1)$ gauge
        node is introduced.

        To preserve the total number of hypermultiplets in the moduli space, the
        algorithm rescales incident edge weights. An edge of weight $w$
        terminating on a flavor node of rank $r_f$ becomes an edge of weight
        $w r_f$ connected to the new $\text{U}(1)$ node. This rescaling ensures
        the hypermultiplet count $w r_g r_f$ is strictly conserved in the
        unframed limit.

        If $\mathcal{Q}$ is already unframed, the method returns a deep copy.

        Returns:
            Quiver: A new Quiver instance representing the unframed moduli
                space.
        """
        import copy

        new_nodes = []
        gauge_mapping = {}

        for i, node in enumerate(self.nodes):
            if not node.is_flavor:
                gauge_mapping[i] = len(new_nodes)
                new_nodes.append(copy.deepcopy(node))

        # If there are no flavor nodes, return a copy of self
        if len(new_nodes) == len(self.nodes):
            return copy.deepcopy(self)

        u1_node = QuiverNode(rank=1, is_flavor=False, algebra="U")
        u1_idx = len(new_nodes)
        new_nodes.append(u1_node)

        new_edges = []
        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1)
            u_node = self.nodes[u]
            v_node = self.nodes[v]

            if not u_node.is_flavor and not v_node.is_flavor:
                new_edges.append((gauge_mapping[u], gauge_mapping[v], w))
            elif u_node.is_flavor and not v_node.is_flavor:
                new_edges.append((u1_idx, gauge_mapping[v], w * u_node.rank))
            elif v_node.is_flavor and not u_node.is_flavor:
                new_edges.append((gauge_mapping[u], u1_idx, w * v_node.rank))

        return self.__class__(new_nodes, new_edges, graph_type=self.graph_type)

    def find_center_node(self) -> int | None:
        """Identifies the central node of a star-shaped quiver."""
        return analysis.find_center_node(self)

    # Temporary backward-compatibility alias; will be removed in a future
    # release.
    _find_center_node = find_center_node

    def is_star_shaped(self) -> bool:
        """Checks if the quiver is star-shaped."""
        return analysis.is_star_shaped(self)

    def get_legs_lengths(self) -> list[int]:
        """Returns sorted list of leg lengths connected to central node."""
        return analysis.get_legs_lengths(self)

    def is_scaled_affine(self) -> bool:
        """Checks if quiver is a non-trivially scaled affine Dynkin diagram."""
        return analysis.is_scaled_affine(self)

    def is_e_shaped(self, algebra: str) -> bool:
        """Checks if quiver matches specified E-series leg structure."""
        return analysis.is_e_shaped(self, algebra)

    # Temporary backward-compatibility alias; will be removed in a future
    # release.
    is_E_shaped = is_e_shaped  # noqa: N815

    def get_generating_partitions(self) -> list[list[int]]:
        """Recovers the partitions rho that generate the tails (legs)."""
        return analysis.get_generating_partitions(self)

    def plot(
        self,
        label: str = "rank",
        ax=None,
        node_size: int = 500,
        font_size: int = 12,
    ) -> None:
        """Plots the quiver using NetworkX and Matplotlib.

        Args:
            label (str): The node attribute to display as label (e.g., 'rank'
                or 'excess_number').
            ax (matplotlib.axes.Axes, optional): The axes to plot on. If None,
                uses current axes.
            node_size (int): Size of the nodes.
            font_size (int): Size of the font for node labels.
        """
        plotting.plot_quiver(
            self, label=label, ax=ax, node_size=node_size, font_size=font_size
        )

    def get_subgroups(self) -> list[list[list[tuple[int, ...]]]]:
        """Computes structural automorphism subgroups of the quiver.

        Each subgroup is represented as a list of permutations (disjoint
        cycle tuples), sorted by subgroup order.

        Returns:
            List[List[List[Tuple[int, ...]]]]: A list of all closed subgroups.
        """
        from .analysis import find_all_subgroups, get_symmetries

        group_cycles = get_symmetries(self)
        nodes = list(self.graph.nodes())
        return find_all_subgroups(group_cycles, nodes)

    def get_symmetries(self) -> list[list[tuple[int, ...]]]:
        """Computes the structural automorphism group of the quiver.

        Returns:
            list[list[tuple[int, ...]]]: Non-trivial node permutations in
                disjoint cycle notation.
        """
        return analysis.get_symmetries(self)

    def get_wl_hash(self, include_rebalancing: bool = True) -> str:
        """Computes the Weisfeiler--Lehman graph hash of the quiver.

        Args:
            include_rebalancing (bool, optional): Whether to include
                `is_rebalancing` in node labels. Defaults to True.

        Returns:
            str: Hexadecimal Weisfeiler--Lehman graph hash string.
        """
        return analysis.get_wl_hash(
            self, include_rebalancing=include_rebalancing
        )

    def is_isomorphic(
        self, other: Quiver, include_rebalancing: bool = True
    ) -> bool:
        """Checks whether this quiver is graph-isomorphic to `other`.

        Args:
            other (Quiver): The quiver to compare against.
            include_rebalancing (bool, optional): Whether nodes must also match
                on `is_rebalancing`. Defaults to True.

        Returns:
            bool: True if the quivers are isomorphic, False otherwise.
        """
        return analysis.are_isomorphic(
            self, other, include_rebalancing=include_rebalancing
        )


from . import analysis, physics, plotting  # noqa: E402

