from typing import List, Union, Tuple, Optional
import networkx as nx
import numpy as np

# Re-export QuiverNode and CoreQuiver functionality
from .core import Quiver as CoreQuiver, QuiverNode
from . import physics
from . import analysis
from . import plotting


class Quiver(CoreQuiver):
    """
    Full-featured Quiver class providing analytical, physical, and visual operations.

    This class inherits from `CoreQuiver` and acts as the primary user-facing class
    for Quiver representations. It integrates logic from the `physics`, `analysis`, 
    and `plotting` modules directly as instance methods for convenience.
    """

    def __init__(
        self,
        node_list: List[QuiverNode],
        edges_list: List[Union[Tuple[int, int], Tuple[int, int, int]]],
        strict_validation: bool = False,
    ):
        super().__init__(node_list, edges_list, strict_validation)
        self.compute_excess()
        self.compute_connection()

        self.validate_excess(strict=strict_validation)

    def validate_excess(self, strict: bool = False) -> None:
        """
        Validates if the quiver has any underbalanced gauge nodes.

        Args:
            strict (bool): If True, raises a ValueError when underbalanced nodes are present. Defaults to False.
        """
        return physics.validate_excess(self, strict)

    def classify_quiver(self) -> str:
        """
        Classifies the quiver balance ('Good', 'Bad', or 'Ugly') based on excess numbers.

        Returns:
            str: The classification.
        """
        return physics.classify_quiver(self)

    def dimHB(self) -> int:
        """
        Computes the dimension of the Higgs Branch.

        Returns:
            int: The dimension of the Higgs Branch.
        """
        return physics.dim_hb(self)

    def dimCB(self) -> int:
        """
        Computes the dimension of the Coulomb Branch.

        Returns:
            int: The dimension of the Coulomb Branch.
        """
        return physics.dim_cb(self)

    def _compute_node_excess(self, node_idx: int) -> int:
        """
        Compute excess number for a single node based on its algebra.
        (Internal method exposed for backward compatibility).
        """
        return physics._compute_node_excess(self, node_idx)

    def compute_excess(self) -> None:
        """
        Computes and assigns excess numbers to all nodes in the quiver.
        """
        physics.compute_excess(self)

    def compute_connection(self) -> None:
        """
        Assigns cluster IDs to connected components of the quiver graph.
        Updates `self.ncc` with the total number of connected components.
        """
        self.ncc = analysis.compute_connection(self)

    def drop_zeros(self) -> None:
        """
        Removes nodes with rank 0, re-indexes the graph, and recomputes
        excess numbers and connected components.
        """
        super().drop_zeros()
        self.compute_excess()
        self.compute_connection()

    def _find_center_node(self) -> Union[int, None]:
        """Identifies the central node of a star-shaped quiver."""
        return analysis.find_center_node(self)

    def is_star_shaped(self) -> bool:
        """Checks if the quiver is star-shaped."""
        return analysis.is_star_shaped(self)

    def get_legs_lengths(self) -> List[int]:
        """Returns a sorted list of the lengths of the legs connected to the central node."""
        return analysis.get_legs_lengths(self)

    def is_scaled_affine(self) -> bool:
        """Checks if the quiver is a non-trivially scaled affine Dynkin diagram."""
        return analysis.is_scaled_affine(self)

    def is_E_shaped(self, series: str) -> bool:
        """Checks if the quiver matches the specified E-series leg structure (e.g., 'E6', 'E7', 'E8')."""
        return analysis.is_e_shaped(self, series)

    def get_generating_partitions(self) -> List[List[int]]:
        """Recovers the partitions rho that generate the tails (legs)."""
        return analysis.get_generating_partitions(self)

    def plot(
        self,
        label: str = "rank",
        ax=None,
        node_size: int = 500,
        font_size: int = 12,
    ) -> None:
        """
        Plots the quiver using NetworkX and Matplotlib.

        Args:
            label (str): The node attribute to display as label (e.g., 'rank' or 'excess_number').
            ax (matplotlib.axes.Axes, optional): The axes to plot on. If None, uses current axes.
            node_size (int): Size of the nodes.
            font_size (int): Size of the font for node labels.
        """
        plotting.plot_quiver(
            self, label=label, ax=ax, node_size=node_size, font_size=font_size
        )

    def get_subgroups(self) -> List[List[List[Tuple[int, ...]]]]:
        """
        Computes the structural automorphism group of the quiver and returns
        a list of all possible subgroups. 
        
        Each subgroup is represented as a list of permutations (disjoint cycle tuples), 
        sorted by subgroup order.

        Returns:
            List[List[List[Tuple[int, ...]]]]: A list of all closed subgroups.
        """
        from .analysis import get_symmetries, find_all_subgroups
        
        group_cycles = get_symmetries(self)
        nodes = list(self.graph.nodes())
        return find_all_subgroups(group_cycles, nodes)
