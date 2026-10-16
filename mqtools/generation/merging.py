r"""Star quiver merger combining multiple T_rho_sigma theories.

Glues multiple 3d N=4 boundary theories into star-shaped quivers by identifying
common gauge and flavor nodes across shared junctions.
"""

from ..quiver import Quiver, QuiverNode
from .t_rho_sigma import t_so_even, t_so_odd, t_su, t_usp


class TRhoSigmaMerger:
    """Utility to merge multiple T^sigma_rho[G] quivers into a star quiver."""

    @staticmethod
    def merge(
        partitions: list[list[int]], central_node_type: str = "U"
    ) -> Quiver:
        """Merges partitions `rho` into a star Quiver by gauging flavor nodes.

        Args:
            partitions (list[list[int]]): List of integer partitions, where each
                partition corresponds to a T[G] tail.
            central_node_type (str): Type of the central node. Options:
                "U", "SO_even", "USp", "SO_odd".

        Returns:
            Quiver: A merged `Quiver` representing the star-shaped theory.

        Raises:
            ValueError: If `partitions` is empty, or if not all partitions sum
                to the same `N`.
        """
        if not partitions:
            raise ValueError("partitions cannot be empty")

        # Determine N
        n_val = sum(partitions[0])
        for i, rho in enumerate(partitions):
            if sum(rho) != n_val:
                raise ValueError(
                    f"All partitions must sum to the same N={n_val}. "
                    f"partitions[{i}] sums to {sum(rho)}."
                )

        if central_node_type == "U":
            central_node = QuiverNode(rank=n_val, is_flavor=False, algebra="U")
            flavor_n_val = n_val
            flavor_alg = "U"
            tail_func = t_su
        elif central_node_type == "SO_even":
            central_node = QuiverNode(
                rank=n_val // 2, is_flavor=False, algebra="SO", epsilon=0
            )
            flavor_n_val = n_val
            flavor_alg = "SO"
            tail_func = t_so_even
        elif central_node_type == "USp":
            central_node = QuiverNode(
                rank=n_val // 2, is_flavor=False, algebra="USp"
            )
            flavor_n_val = n_val
            flavor_alg = "USp"
            tail_func = t_usp
        elif central_node_type == "SO_odd":
            central_node = QuiverNode(
                rank=n_val // 2, is_flavor=False, algebra="SO", epsilon=1
            )
            flavor_n_val = n_val - 1
            flavor_alg = "SO"
            tail_func = t_so_odd
        else:
            raise ValueError(f"Unknown central_node_type: {central_node_type}")

        merged_nodes = [central_node]
        merged_edges = []
        central_idx = 0

        for rho in partitions:
            # Generate sub-quiver
            sub_q = tail_func(rho)

            # Find the flavor node(s)
            flavor_nodes_indices = [
                i
                for i, n in enumerate(sub_q.nodes)
                if n.is_flavor
                and getattr(n, "N", n.rank) == flavor_n_val
                and n.algebra == flavor_alg
            ]

            if not flavor_nodes_indices:
                raise ValueError(
                    f"No flavor nodes found in {tail_func.__name__}({rho}) "
                    f"with N={flavor_n_val} and alg={flavor_alg}. "
                    "Cannot gauge."
                )

            flavor_idx = flavor_nodes_indices[0]

            # Map old indices to new indices
            mapping = {}

            for i, node in enumerate(sub_q.nodes):
                if i == flavor_idx:
                    continue  # Skip adding this node

                new_node = QuiverNode(
                    rank=node.rank,
                    is_flavor=node.is_flavor,
                    algebra=node.algebra,
                    epsilon=getattr(node, "epsilon", 0),
                )

                merged_nodes.append(new_node)
                mapping[i] = len(merged_nodes) - 1

            # Add edges
            for u, v, data in sub_q.graph.edges(data=True):
                w = data.get("weight", 1)

                if u == flavor_idx:
                    if v in mapping:
                        merged_edges.append((central_idx, mapping[v], w))
                elif v == flavor_idx:
                    if u in mapping:
                        merged_edges.append((mapping[u], central_idx, w))
                else:
                    if u in mapping and v in mapping:
                        merged_edges.append((mapping[u], mapping[v], w))

        return Quiver(merged_nodes, merged_edges, strict=False)
