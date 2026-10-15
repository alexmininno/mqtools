r"""Deformer diagram generation tracking full quiver mutation networks.

Constructs directed state-space graphs capturing elementary quiver
deformations and leaf transitions across parent and daughter theories.
"""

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
        """Generates a graph hash for a quiver, ignoring is_rebalancing."""
        g = quiver.graph.copy()
        for i, data in g.nodes(data=True):
            node_data = data["data"]
            # Exclude is_rebalancing from label
            label = f"{node_data.rank}_{node_data.is_flavor}"
            g.nodes[i]["label"] = label

        return nx.weisfeiler_lehman_graph_hash(
            g, node_attr="label", edge_attr="weight"
        )

    def _are_isomorphic(self, quiver1: Quiver, quiver2: Quiver) -> bool:
        """Override to ignore is_rebalancing in node matching.

        Physically, quivers with the same rank and flavor structure are
        identical even if the rebalancing flag differs.
        """
        if quiver1.n != quiver2.n:
            return False

        def node_match(d1, d2):
            n1, n2 = d1["data"], d2["data"]
            return (
                n1.rank == n2.rank and n1.is_flavor == n2.is_flavor
                # Ignore is_rebalancing for isomorphism in Deformation Diagram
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

    def build(self, max_depth: int | None = None, rank_limit: int = 10):
        """Recursively builds diagram by applying `QuiverDeformer`.

        Valid transitions are retained only if the resulting quiver is:
        1. Connected.
        2. Classified as a 'Good' theory.
        3. Possesses the exact same Higgs Branch dimension as the original
           parent quiver.
        4. Is not a scaled affine quiver (to prevent infinite looping or
           trivial deformations).

        Args:
            max_depth (int, optional): The maximum depth to traverse in the
                deformation tree.
            rank_limit (int): The maximum rank of Dynkin templates to consider
                for subtraction.
        """
        root_id = self._add_quiver_node(self.parent_quiver)
        target_hb = self.parent_quiver.dim_hb()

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
                check_hb=True, rank_limit=rank_limit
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

    def plot(self, **kwargs):
        """Renders the directed graph of valid quiver deformations.

        Nodes are labelled by their respective quiver geometries and connected
        by directed edges that correspond to the applied scaled Dynkin
        subtractions.

        Args:
            **kwargs: Arbitrary keyword arguments passed directly to the
                `BaseDiagram.plot` method.
        """
        if "title" not in kwargs:
            kwargs["title"] = "Deformer Diagram of Quiver Deformations"
        if "node_color" not in kwargs:
            kwargs["node_color"] = "lightgreen"
        super().plot(**kwargs)
