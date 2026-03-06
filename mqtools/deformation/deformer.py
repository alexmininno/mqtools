from typing import List, Tuple, Generator, Union
import copy
import networkx as nx

from ..quiver import Quiver, QuiverNode
from .subquiver import SubQuiverIterator, SubQuiver
from .base import BaseDeformer


class QuiverDeformer(BaseDeformer):
    """
    Identifies and subtracts Dynkin subquivers where ranks are multiplied by m.
    Rebalances with a U(m) node.
    """

    def find_subtractions(
        self,
        m: int = None,
        rank_limit: int = 10,
        algebra: Union[str, List[str]] = None,
        keep_connected: bool = False,
        include_affine: bool = True,
        check_hb: bool = True,
    ) -> Generator[Tuple[str, SubQuiver, Quiver, int, Quiver], None, None]:
        """
        Yields (algebra_name, subquiver_obj, template_quiver, multiplier,
                result_quiver)
        """
        # 1. Get Subquivers (min_nodes=2 for Deformer)
        it = SubQuiverIterator(self.quiver, min_nodes=2)

        # 2. Get Templates (Affine + Finite)
        templates = self._get_templates(
            rank_limit, algebra, include_affine=include_affine, include_finite=True
        )

        # Determine multipliers
        if m is not None:
            multipliers = [m]
        else:
            max_rank = max((n.rank for n in self.quiver.nodes), default=1)
            multipliers = list(range(1, max_rank + 1))

        seen_subtractions = set()

        for sub in it:
            if not self._is_physically_valid(sub):
                continue

            for name, template in templates:
                if sub.n != template.n:
                    continue

                for mapping in self._match_subgraph(sub, template):
                    for multiplier in multipliers:
                        # Check rank condition: q >= m * t
                        valid_ranks = True
                        signature = []

                        for q_idx, t_idx in mapping.items():
                            q_data = self.quiver.graph.nodes[q_idx]["data"]
                            t_data = template.graph.nodes[t_idx]["data"]
                            if q_data.rank < multiplier * t_data.rank:
                                valid_ranks = False
                                break
                            signature.append((q_idx, t_data.rank))

                        if valid_ranks:
                            # Unique signature includes multiplier
                            sig_key = (name, tuple(sorted(signature)), multiplier)
                            if sig_key in seen_subtractions:
                                continue
                            seen_subtractions.add(sig_key)

                            sub_with_mapping = copy.copy(sub)
                            sub_with_mapping.mapping = mapping

                            if keep_connected:
                                parent_g = self.quiver.graph.copy()
                                parent_g.remove_nodes_from(sub.node_indices)
                                if (
                                    parent_g.number_of_nodes() > 0
                                    and not nx.is_connected(parent_g)
                                ):
                                    continue

                            # Trial subtraction
                            result = self.apply_subtraction(
                                sub_with_mapping, template, multiplier, check_hb
                            )
                            if result is not None:
                                yield (
                                    name,
                                    sub_with_mapping,
                                    template,
                                    multiplier,
                                    result,
                                )

    def apply_subtraction(
        self, sub: SubQuiver, template: Quiver, m: int, check_hb: bool = True
    ) -> Quiver:
        """
        Performs the subtraction scaled by m and rebalances
        with a U(m) node.
        """
        if not hasattr(sub, "mapping"):
            raise ValueError("SubQuiver must have mapping. Use find_subtractions.")

        mapping = sub.mapping
        result = copy.deepcopy(self.quiver)

        dimHBorg = self.quiver.dimHB()

        # 1. Rank Subtraction (scaled by m)
        for q_idx, t_idx in mapping.items():
            t_rank = template.graph.nodes[t_idx]["data"].rank
            result.graph.nodes[q_idx]["data"].rank -= m * t_rank

        # 2. Identify remaining nodes (non-flavor)
        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
        ]

        # 3. Add U(m) rebalancing node
        um_idx = result.n
        um_node = QuiverNode(rank=m, is_rebalancing=True)
        result.graph.add_node(um_idx, data=um_node)

        # Compute excess
        result.compute_excess()

        original_excess = {
            i: self.quiver.graph.nodes[i]["data"].excess_number for i in remaining_nodes
        }

        # 4. Connect U(m)
        for i in remaining_nodes:
            target = original_excess[i]
            current = result.graph.nodes[i]["data"].excess_number
            diff = target - current

            if diff > 0:
                if diff % m != 0:
                    # Warning? Users might want log.
                    pass

                weight = diff // m
                if weight > 0:
                    result.graph.add_edge(i, um_idx, weight=weight)

        if check_hb and result.dimHB() != dimHBorg:
            return None

        # Cleanup
        result.compute_excess()
        result.compute_connection()
        result.drop_zeros()

        return result
