r"""Deformer diagram generation tracking full quiver mutation networks.

Constructs directed state-space graphs capturing elementary quiver
deformations and leaf transitions across parent and daughter theories.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from ..deformation.deformer import QuiverDeformer
from ..quiver import Quiver
from .base import BaseDiagram


class DeformerDiagram(BaseDiagram):
    """Constructs a directed graph of valid quiver deformations (transitions).

    This diagram represents the flow from a parent quiver to smaller quivers
    via scaled Dynkin subtractions. The resulting diagram maps the landscape
    of accessible Good theories with matching Higgs Branch dimensions.
    """

    def _get_quiver_hash(self, quiver: Quiver) -> str:
        """Generate a Weisfeiler--Lehman hash ignoring ``is_rebalancing``.

        Args:
            quiver (Quiver): The quiver graph to hash.

        Returns:
            str: Hexadecimal Weisfeiler--Lehman graph hash.
        """
        return quiver.get_wl_hash(include_rebalancing=False)

    def _are_isomorphic(self, quiver1: Quiver, quiver2: Quiver) -> bool:
        """Check whether two quivers are isomorphic ignoring ``is_rebalancing``.

        Physically, quivers with the same rank and flavor structure are
        identical even if the rebalancing flag differs.

        Args:
            quiver1 (Quiver): First quiver graph.
            quiver2 (Quiver): Second quiver graph.

        Returns:
            bool: True if ``quiver1`` and ``quiver2`` are isomorphic.
        """
        return quiver1.is_isomorphic(quiver2, include_rebalancing=False)

    def build(
        self,
        rank_limit: int = 10,
        algebra: str | list[str] | None = None,
        max_depth: int | None = None,
    ) -> DeformerDiagram:
        """Recursively build diagram by applying ``QuiverDeformer``.

        Valid transitions are retained only if the resulting quiver is:
        1. Connected.
        2. Classified as a 'Good' theory.
        3. Possesses the exact same Higgs Branch dimension as the original
           parent quiver.
        4. Is not a scaled affine quiver (to prevent infinite looping or
           trivial deformations).

        Args:
            rank_limit (int): The maximum rank of Dynkin templates to consider
                for subtraction. Defaults to 10.
            algebra (Union[str, List[str]], optional): Specific algebra
                families to search for during subtraction.
            max_depth (int, optional): The maximum depth to traverse in the
                deformation tree.

        Returns:
            DeformerDiagram: The populated diagram instance (``self``).
        """
        self._reset_state()
        root_id = self._add_quiver_node(self.quiver)
        target_hb = self.quiver.dim_hb()

        queue = [(root_id, 0)]
        processed = set()

        while queue:
            current_id, depth = queue.pop(0)

            if max_depth is not None and depth >= max_depth:
                continue

            if current_id in processed:
                continue

            current_quiver = self.theory_store[current_id]
            # Additional stopping condition: single node
            if current_quiver.n <= 1:
                processed.add(current_id)
                continue

            processed.add(current_id)

            deformer = QuiverDeformer(current_quiver)

            for (
                name,
                _,
                _,
                multiplier,
                result_quiver,
            ) in deformer.find_subtractions(
                check_hb=True, rank_limit=rank_limit, algebra=algebra
            ):
                # Check constraints

                # 1. Connected
                if not nx.is_connected(result_quiver.graph):
                    continue

                # 2. Good
                if result_quiver.classify_quiver() != "Good":
                    continue

                # 3. Same HB Dimension (Double check)
                if result_quiver.dim_hb() != target_hb:
                    continue

                # 4. Not Scaled Affine
                if result_quiver.is_scaled_affine():
                    continue

                result_id = self._add_quiver_node(result_quiver)
                edge_label = f"{name} (x{multiplier})"

                if not self.graph.has_edge(current_id, result_id):
                    self.graph.add_edge(
                        current_id, result_id, types=[edge_label]
                    )
                else:
                    edge_data = self.graph.get_edge_data(current_id, result_id)
                    if edge_label not in edge_data["types"]:
                        edge_data["types"].append(edge_label)

                if result_id not in processed:
                    queue.append((result_id, depth + 1))

        self._built = True
        return self

    def plot(self, **kwargs: Any) -> Any:
        """Render the directed graph of valid quiver deformations.

        Nodes are labelled by their respective quiver geometries and connected
        by directed edges that correspond to the applied scaled Dynkin
        subtractions.

        Args:
            **kwargs (Any): Arbitrary keyword arguments passed directly to the
                ``BaseDiagram.plot`` method.

        Returns:
            Any: Result returned by :meth:`BaseDiagram.plot`.
        """
        self._ensure_built()
        if "title" not in kwargs:
            kwargs["title"] = "Deformer Diagram of Quiver Deformations"
        if "node_color" not in kwargs:
            kwargs["node_color"] = "lightgreen"
        return super().plot(**kwargs)
