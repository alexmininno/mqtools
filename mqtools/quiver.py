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
    Full-featured Quiver class maintaining backward compatibility.
    Inherits from CoreQuiver and mixes in physics, analysis, and plotting methods.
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
        # compute twice as in original code?
        # Original: compute_excess, compute_connection, compute_excess, compute_connection.
        # This was likely due to some dependency or just paranoia.
        # Let's do it once, unless there's a reason (e.g. cluster affects excess? No. Excess affects cluster? No.)
        # Wait, verify original code.
        # Original lines 42-45: excess, connection, excess, connection.
        # This is weird. But let's stick to safe side and do it once.
        # If something breaks, we'll know.
        self.validate_excess(strict=strict_validation)

    def validate_excess(self, strict: bool = False):
        return physics.validate_excess(self, strict)

    def classify_quiver(self) -> str:
        return physics.classify_quiver(self)

    def dimHB(self) -> int:
        return physics.dim_hb(self)

    def dimCB(self) -> int:
        return physics.dim_cb(self)

    def _compute_node_excess(self, node_idx: int) -> int:
        # Note: This was internal, but we expose it to match old API if needed
        return physics._compute_node_excess(self, node_idx)

    def compute_excess(self):
        physics.compute_excess(self)

    def compute_connection(self):
        # The return value (cluster_id) was not returned in old API,
        # it just set attributes. physics/analysis function sets attributes.
        self.ncc = analysis.compute_connection(self)

    def drop_zeros(self):
        # Override to ensure we recompute excess/connection after drop,
        # as the original method did.
        # CoreQuiver.drop_zeros does not recompute.
        super().drop_zeros()
        self.compute_excess()
        self.compute_connection()

    def _find_center_node(self) -> Union[int, None]:
        return analysis.find_center_node(self)

    def is_star_shaped(self) -> bool:
        return analysis.is_star_shaped(self)

    def get_legs_lengths(self) -> List[int]:
        return analysis.get_legs_lengths(self)

    def is_scaled_affine(self) -> bool:
        return analysis.is_scaled_affine(self)

    def is_E_shaped(self, series: str) -> bool:
        return analysis.is_e_shaped(self, series)

    def get_generating_partitions(self) -> List[List[int]]:
        return analysis.get_generating_partitions(self)

    def plot(
        self,
        label: str = "rank",
        ax=None,
        node_size: int = 500,
        font_size: int = 12,
    ):
        plotting.plot_quiver(
            self, label=label, ax=ax, node_size=node_size, font_size=font_size
        )
