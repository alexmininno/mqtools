from typing import List, Tuple, Generator, Union
import copy
import networkx as nx

from ..quiver import Quiver, QuiverNode
from .subquiver import SubQuiverIterator, SubQuiver
from .base import BaseDeformer


class QuiverSubtraction(BaseDeformer):
    """
    Identifies and subtracts Affine Dynkin subquivers while preserving excess.
    """

    def find_subtractions(
        self,
        rank_limit: int = 10,
        algebra: Union[str, List[str]] = None,
        keep_connected: bool = False,
    ) -> Generator[Tuple[str, SubQuiver, Quiver], None, None]:
        """
        Yields (algebra_name, subquiver_obj, template_quiver) for all valid
        subtractions.
        """
        # 1. Get Subquivers (min_nodes=1 for Subtraction)
        it = SubQuiverIterator(self.quiver, min_nodes=1)

        # 2. Get Templates (Affine Only)
        templates = self._get_templates(
            rank_limit, algebra, include_affine=True, include_finite=False
        )

        seen_subtractions = set()

        for sub in it:
            if not self._is_physically_valid(sub):
                continue

            for name, template in templates:
                if sub.n != template.n:
                    continue

                for mapping in self._match_subgraph(sub, template):
                    # Check ranks: q >= t
                    valid_ranks = True
                    signature = []

                    for q_idx, t_idx in mapping.items():
                        q_data = self.quiver.graph.nodes[q_idx]["data"]
                        t_data = template.graph.nodes[t_idx]["data"]
                        if q_data.rank < t_data.rank:
                            valid_ranks = False
                            break
                        signature.append((q_idx, t_data.rank))

                    if valid_ranks:
                        # Unique signature
                        sig_key = (name, tuple(sorted(signature)))
                        if sig_key in seen_subtractions:
                            continue
                        seen_subtractions.add(sig_key)

                        sub_with_mapping = copy.copy(sub)
                        sub_with_mapping.mapping = mapping

                        if keep_connected:
                            parent_g = self.quiver.graph.copy()
                            parent_g.remove_nodes_from(sub.node_indices)
                            if parent_g.number_of_nodes() > 0 and not nx.is_connected(
                                parent_g
                            ):
                                continue

                        yield name, sub_with_mapping, template

    def apply_subtraction(self, sub: SubQuiver, template: Quiver) -> Quiver:
        """
        Performs the subtraction and rebalances with a U(1) node.
        """
        if not hasattr(sub, "mapping"):
            raise ValueError("SubQuiver must have mapping. Use find_subtractions.")

        mapping = sub.mapping
        result = copy.deepcopy(self.quiver)

        # 1. Rank Subtraction
        for q_idx, t_idx in mapping.items():
            t_rank = template.graph.nodes[t_idx]["data"].rank
            result.graph.nodes[q_idx]["data"].rank -= t_rank

        # 2. Identify remaining nodes (non-flavor)
        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
        ]

        # 3. Add U(1) rebalancing node
        u1_idx = result.n
        u1_node = QuiverNode(rank=1, is_rebalancing=True)
        result.graph.add_node(u1_idx, data=u1_node)

        # Compute current excess after rank subtraction
        result.compute_excess()

        # Target excess is original excess
        original_excess = {
            i: self.quiver.graph.nodes[i]["data"].excess_number for i in remaining_nodes
        }

        # 4. Connect U(1) to restore excess
        for i in remaining_nodes:
            target = original_excess[i]
            current = result.graph.nodes[i]["data"].excess_number
            diff = target - current

            if diff > 0:
                result.graph.add_edge(i, u1_idx, weight=diff)

        # Cleanup
        result.compute_excess()
        result.compute_connection()
        result.drop_zeros()

        return result
