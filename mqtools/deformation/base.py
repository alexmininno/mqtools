from typing import List, Union, Generator, Tuple
import networkx as nx

from ..quiver import Quiver
from ..utils import sort_algebra_labels
from ..generation.dynkin import AffineDynkinQuivers, DynkinDiagram
from .subquiver import SubQuiver, SubQuiverIterator


class BaseDeformer:
    """
    Base class for Quiver deformations and subtractions.
    Provides shared logic for finding subquivers and matching templates.
    """

    def __init__(self, quiver: Quiver):
        self.quiver = quiver

    def _get_templates(
        self,
        rank_limit: int,
        algebra: Union[str, List[str]] = None,
        include_affine: bool = True,
        include_finite: bool = False,
    ) -> List[Tuple[str, Quiver]]:
        """
        Retrieves and sorts templates based on criteria.
        """
        templates = []
        if include_finite:
            templates.extend(list(DynkinDiagram.get_templates(rank_limit, algebra)))
        if include_affine:
            templates.extend(
                list(AffineDynkinQuivers.get_templates(rank_limit, algebra))
            )

        # Sort by algebra priority
        templates.sort(key=lambda t: sort_algebra_labels([t[0]])[0])
        return templates

    def _match_subgraph(
        self, sub: SubQuiver, template: Quiver
    ) -> Generator[dict, None, None]:
        """
        Yields all isomorphic mappings from subquiver nodes to template nodes.
        Mapping: {parent_node_idx: template_node_idx}
        """
        # Match by connectivity and edge weights
        em = nx.isomorphism.numerical_edge_match("weight", 1)
        sub_g = sub.graph
        template_g = template.graph

        matcher = nx.isomorphism.GraphMatcher(sub_g, template_g, edge_match=em)

        if matcher.is_isomorphic():
            yield from matcher.isomorphisms_iter()

    def _is_physically_valid(self, sub: SubQuiver) -> bool:
        """
        Checks if the subquiver contains at least one physical (non-rebalancing) node.
        """
        for q_idx in sub.node_indices:
            q_node = self.quiver.graph.nodes[q_idx]["data"]
            if not q_node.is_rebalancing:
                return True
        return False
