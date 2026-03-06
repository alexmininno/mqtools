import networkx as nx
import copy
from typing import List, Tuple, Generator, Union
from .quiver import Quiver
from .node import QuiverNode
from .database import DynkinDiagram, AffineDynkinQuivers
from .subquiver import SubQuiverIterator, SubQuiver
from .utils import sort_algebra_labels


class QuiverSubtraction:
    """
    Identifies and subtracts Affine Dynkin subquivers while preserving excess.
    """

    def __init__(self, quiver: Quiver):
        self.quiver = quiver

    def find_subtractions(
        self,
        rank_limit: int = 10,
        algebra: Union[str, List[str]] = None,
        keep_connected: bool = False,
    ) -> Generator[Tuple[str, SubQuiver, Quiver], None, None]:
        """
        Yields (algebra_name, subquiver_obj, template_quiver) for all valid
        subtractions. A subtraction is valid if the subgraph matches the
        template AND ranks satisfy quiver_rank >= template_rank.
        """
        # Get all subgraphs (including single nodes) up to parent size
        it = SubQuiverIterator(self.quiver, min_nodes=1)

        # Get potential templates (Affine only)
        templates = list(AffineDynkinQuivers.get_templates(rank_limit, algebra))

        # Ensure templates follow standard priority: A, D, E, C, B, F, G
        # We sort by the name (first element of the tuple)
        templates.sort(key=lambda t: sort_algebra_labels([t[0]])[0])

        seen_subtractions = set()

        for sub in it:
            sub_g = sub.graph
            for name, template in templates:
                if sub.n != template.n:
                    continue

                # IMPORTANT: We cannot subtract a subquiver that is ONLY
                # composed of rebalancing nodes. A valid subtraction must
                # reduce the rank of at least one physical node.
                all_rebalancing = True
                for q_idx in sub.node_indices:
                    q_node = self.quiver.graph.nodes[q_idx]["data"]
                    if not q_node.is_rebalancing:
                        all_rebalancing = False
                        break
                if all_rebalancing:
                    continue

                # Use networkx isomorphism to match shapes
                # We match by connectivity and edge weights
                em = nx.isomorphism.numerical_edge_match("weight", 1)
                matcher = nx.isomorphism.GraphMatcher(
                    sub_g, template.graph, edge_match=em
                )

                if matcher.is_isomorphic():
                    # For each possible mapping (symmetry)
                    for mapping in matcher.isomorphisms_iter():
                        # mapping is {parent_node_idx: template_node_idx}
                        # Check rank condition: parent_rank >= template_rank
                        valid_ranks = True
                        for q_idx, t_idx in mapping.items():
                            q_data = self.quiver.graph.nodes[q_idx]["data"]
                            t_data = template.graph.nodes[t_idx]["data"]
                            if q_data.rank < t_data.rank:
                                valid_ranks = False
                                break

                        if valid_ranks:
                            # Define uniqueness: same set of nodes and same
                            # rank reduction on each node.
                            signature = []
                            for q_idx, t_idx in mapping.items():
                                t_data = template.graph.nodes[t_idx]["data"]
                                t_rank = t_data.rank
                                signature.append((q_idx, t_rank))

                            # Signature as sorted tuple of (idx, rank)
                            sig_key = (name, tuple(sorted(signature)))

                            if sig_key in seen_subtractions:
                                continue
                            seen_subtractions.add(sig_key)

                            # mapping is {parent_node_idx: template_node_idx}
                            sub_with_mapping = copy.copy(sub)
                            sub_with_mapping.mapping = mapping

                            if keep_connected:
                                # Pre-check connectivity if requested
                                # We can't easily check full result here, so we
                                # might skip or do a trial subtraction.
                                # Checking if parent - sub is connected:
                                parent_g = self.quiver.graph.copy()
                                parent_g.remove_nodes_from(sub.node_indices)
                                if (
                                    parent_g.number_of_nodes() > 0
                                    and not nx.is_connected(parent_g)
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
        # We only rebalance GAUGE nodes.
        # Flavor nodes don't have excess in the same way?
        # Actually, the user says "remaining nodes of the quiver".
        # Typically excess is defined for gauge nodes.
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
                # To restore excess, we add edges to the U(1) rank-1 node
                # e_new = e_current + edge_weight * 1
                result.graph.add_edge(i, u1_idx, weight=diff)

        # Cleanup: recompute excess, connections, and drop zeros
        result.compute_excess()
        result.compute_connection()
        result.drop_zeros()

        return result


class QuiverDeformer:
    """
    Identifies and subtracts Dynkin subquivers where ranks are multiplied by m.
    Rebalances with a U(m) node.
    """

    def __init__(self, quiver: Quiver):
        self.quiver = quiver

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
        for all valid subtractions. A subtraction is valid if the subgraph
        matches the template AND ranks satisfy quiver_rank >= m * template_rank
        AND the Higgs Branch dimension is preserved (if check_hb is True).
        """
        # Get all connected subgraphs of size 2 up to parent size
        it = SubQuiverIterator(self.quiver, min_nodes=2)

        # Get potential templates
        templates = list(DynkinDiagram.get_templates(rank_limit, algebra))
        if include_affine:
            templates.extend(
                list(AffineDynkinQuivers.get_templates(rank_limit, algebra))
            )

        # Ensure templates follow standard priority: A, D, E, C, B, F, G
        templates.sort(key=lambda t: sort_algebra_labels([t[0]])[0])

        # Determine multipliers to check
        if m is not None:
            multipliers = [m]
        else:
            # Check all m from 1 to max rank in the quiver
            max_rank = max((n.rank for n in self.quiver.nodes), default=1)
            multipliers = list(range(1, max_rank + 1))

        seen_subtractions = set()

        for sub in it:
            sub_g = sub.graph
            for name, template in templates:
                if sub.n != template.n:
                    continue

                # IMPORTANT: A valid subtraction must contain at least one
                # physical (non-rebalancing) node.
                all_rebalancing = True
                for q_idx in sub.node_indices:
                    q_node = self.quiver.graph.nodes[q_idx]["data"]
                    if not q_node.is_rebalancing:
                        all_rebalancing = False
                        break
                if all_rebalancing:
                    continue

                # Use networkx isomorphism to match shapes
                em = nx.isomorphism.numerical_edge_match("weight", 1)
                matcher = nx.isomorphism.GraphMatcher(
                    sub_g, template.graph, edge_match=em
                )

                if matcher.is_isomorphic():
                    # For each possible mapping (symmetry)
                    for mapping in matcher.isomorphisms_iter():
                        # mapping is {parent_node_idx: template_node_idx}

                        for multiplier in multipliers:
                            # Check rank condition:
                            # parent_rank >= multiplier * template_rank
                            valid_ranks = True
                            for q_idx, t_idx in mapping.items():
                                q_data = self.quiver.graph.nodes[q_idx]["data"]
                                t_data = template.graph.nodes[t_idx]["data"]
                                if q_data.rank < multiplier * t_data.rank:
                                    valid_ranks = False
                                    break

                            if valid_ranks:
                                # Define uniqueness signature
                                signature = []
                                for q_idx, t_idx in mapping.items():
                                    t_node = template.graph.nodes[t_idx]
                                    t_data = t_node["data"]
                                    t_rank = t_data.rank
                                    signature.append((q_idx, t_rank))

                                # Signature includes the multiplier
                                sig_key = (
                                    name,
                                    tuple(sorted(signature)),
                                    multiplier,
                                )

                                if sig_key in seen_subtractions:
                                    continue
                                seen_subtractions.add(sig_key)

                                # Mapping: {parent_node_idx: template_node_idx}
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

                                # Trial subtraction to verify dimHB preservation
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

        # 1. Rank Subtraction (scaled by multiplier m)
        for q_idx, t_idx in mapping.items():
            t_rank = template.graph.nodes[t_idx]["data"].rank
            result.graph.nodes[q_idx]["data"].rank -= m * t_rank

        # 2. Identify remaining nodes (non-flavor) for rebalancing
        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
        ]

        # 3. Add U(m) rebalancing node (rank m)
        um_idx = result.n
        um_node = QuiverNode(rank=m, is_rebalancing=True)
        result.graph.add_node(um_idx, data=um_node)

        # Compute current excess after rank subtraction
        result.compute_excess()

        # Target excess is original excess
        original_excess = {
            i: self.quiver.graph.nodes[i]["data"].excess_number for i in remaining_nodes
        }

        # 4. Connect U(m) to restore excess
        for i in remaining_nodes:
            target = original_excess[i]
            current = result.graph.nodes[i]["data"].excess_number
            diff = target - current

            if diff > 0:
                # To restore excess, we add edges to the U(m) rank-m node
                # e_new = e_current + edge_weight * m
                # So edge_weight = diff / m
                if diff % m != 0:
                    print(
                        f"Warning: Excess diff {diff} for node {i} "
                        f"is not divisible by multiplier {m}."
                    )

                weight = diff // m
                if weight > 0:
                    result.graph.add_edge(i, um_idx, weight=weight)

        if check_hb and result.dimHB() != dimHBorg:
            return None

        # Cleanup: recompute excess, connections, and drop zeros
        result.compute_excess()
        result.compute_connection()
        result.drop_zeros()

        return result
