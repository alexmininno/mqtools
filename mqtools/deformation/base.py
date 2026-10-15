r"""Base classes and topological traversal algorithms for quiver deformations.

Provides abstract deformer interfaces and graph-walking routines, including
external leg identification and subgraph matching for Kraft--Procesi
transitions.
"""

from collections.abc import Generator

import networkx as nx

from ..generation.dynkin import AffineDynkinQuivers, DynkinDiagram
from ..quiver import Quiver
from ..utils import sort_algebra_labels
from .subquiver import SubQuiver


class BaseDeformer:
    """Base class for Quiver deformations and subtractions.

    This class provides shared logic for identifying subquivers and matching
    them against finite or affine Dynkin templates. It is intended to be
    subclassed by specific deformation implementations (e.g.,
    `QuiverSubtraction`, `QuiverDeformer`).
    """

    def __init__(self, quiver: Quiver):
        """Initializes the `BaseDeformer` with a specified `Quiver` instance.

        Establishes the topological structure of the gauge theory for
        subsequent deformation evaluations.

        Args:
            quiver (Quiver): The physical quiver defining the gauge and flavor
                nodes of the theory.
        """
        self.quiver = quiver

    def _get_templates(
        self,
        rank_limit: int,
        algebra: str | list[str] | None = None,
        include_affine: bool = True,
        include_finite: bool = False,
    ) -> list[tuple[str, Quiver]]:
        """Retrieves and sorts Dynkin quiver templates based on criteria.

        Args:
            rank_limit (int): The maximum rank (size) of the templates to
                generate.
            algebra (Union[str, List[str]], optional): Specific algebra
                families to include (e.g., 'A', 'D', 'E'). If None, all are
                included.
            include_affine (bool): Whether to include affine Dynkin diagrams.
                Defaults to True.
            include_finite (bool): Whether to include finite Dynkin diagrams.
                Defaults to False.

        Returns:
            List[Tuple[str, Quiver]]: A sorted list of tuples containing the
                template name and the `Quiver` object.
        """
        templates = []
        if include_finite:
            templates.extend(
                list(DynkinDiagram.get_templates(rank_limit, algebra))
            )
        if include_affine:
            templates.extend(
                list(AffineDynkinQuivers.get_templates(rank_limit, algebra))
            )

        # Sort by algebra priority
        templates.sort(key=lambda t: sort_algebra_labels([t[0]])[0])
        return templates

    def _match_subgraph(
        self, subquiver: SubQuiver, template: Quiver
    ) -> Generator[dict]:
        """Yields isomorphic mappings from subquiver nodes to template nodes.

        The matching considers the graph connectivity and numerical edge
        weights.

        Args:
            subquiver (SubQuiver): The subquiver to match.
            template (Quiver): The Dynkin template to match against.

        Yields:
            dict: A mapping dictionary of the form
                `{parent_node_idx: template_node_idx}`.
        """
        # Match by connectivity and edge weights
        em = nx.isomorphism.numerical_edge_match("weight", 1)
        sub_g = subquiver.graph
        template_g = template.graph

        matcher = nx.isomorphism.GraphMatcher(sub_g, template_g, edge_match=em)

        if matcher.is_isomorphic():
            yield from matcher.isomorphisms_iter()

    def _is_physically_valid(self, subquiver: SubQuiver) -> bool:
        """Checks if the subquiver contains a physical (non-rebalancing) node.

        A subquiver consisting entirely of rebalancing nodes (U(1) gauge
        nodes added during previous subtractions) is usually not physically
        meaningful to subtract again.

        Args:
            subquiver (SubQuiver): The subquiver to check.

        Returns:
            bool: True if it contains at least one physical node, False
                otherwise.
        """
        for q_idx in subquiver.node_indices:
            q_node = self.quiver.graph.nodes[q_idx]["data"]
            if not q_node.is_rebalancing:
                return True
        return False

    def _find_external_legs(self) -> list[list[int]]:
        r"""Traces the quiver graph to extract all external legs.

        An external leg constitutes a one-dimensional sub-quiver extending
        from a leaf node to the nearest junction node. We initiate a
        depth-first search starting from every node $n_i$ with degree
        $\text{deg}(n_i) = 1$. The walk proceeds strictly along adjacent
        nodes $n_j$ satisfying $\text{deg}(n_j) \leq 2$. It terminates
        immediately upon intersecting a junction node $n_k$ where
        $\text{deg}(n_k) > 2$.

        Returns:
            List[List[int]]: A collection of paths, explicitly delineating
                the topological sequence $n_i \to \dots \to n_k$ for each leg.
        """
        legs = []
        g = self.quiver.graph

        leaf_nodes = [n for n in g.nodes() if g.degree(n) == 1]

        for leaf in leaf_nodes:
            current = leaf
            path = [current]
            visited = {current}

            while True:
                neighbors = [
                    n for n in g.neighbors(current) if n not in visited
                ]
                if not neighbors:
                    break

                next_node = neighbors[0]
                path.append(next_node)
                visited.add(next_node)

                if g.degree(next_node) > 2:
                    break

                current = next_node

            legs.append(path)

        return legs
