r"""Star quiver merger combining multiple T_rho_sigma theories.

Glues multiple 3d N=4 boundary theories into star-shaped quivers by identifying
common gauge and flavor nodes across shared junctions.
"""

from ..quiver import Quiver, QuiverNode
from .t_rho_sigma import t_so_even, t_so_odd, t_su, t_usp, t_usp_prime


class TRhoSigmaMerger:
    """Utility to merge multiple T^sigma_rho[G] quivers into a star quiver."""

    @staticmethod
    def merge(
        partitions: list[list[int]], central_node_type: str = "U"
    ) -> Quiver:
        r"""Merges partitions `rho` into a star Quiver by gauging flavor nodes.

        Args:
            partitions (list[list[int]]): List of integer partitions, where each
                partition corresponds to a $T_\\rho[G]$ tail:
                - `"U"`: A-partitions of $N$ for $T_\\rho[SU(N)]$.
                - `"SO_even"`: D-partitions of $2N$ for $T_\\rho[SO(2N)]$.
                - `"USp"`: B-partitions of $2N+1$ for $T_\\rho[USp(2N)]$.
                - `"SO_odd"`: C-partitions of $2N$ for $T_\\rho[SO(2N+1)]$.
                - `"USp_prime"`: C-partitions of $2N$ for $T_\\rho[USp'(2N)]$.
            central_node_type (str): Type of the central node. Options:
                `"U"`, `"SO_even"`, `"USp"`, `"SO_odd"`, `"USp_prime"`.

        Returns:
            Quiver: A merged `Quiver` representing the star-shaped theory.

        Raises:
            ValueError: If `partitions` is empty, if not all partitions sum
                to the same value, or if any partition is invalid for the
                specified `central_node_type`.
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
            flavor_n_val = n_val - 1
            central_node = QuiverNode(
                rank=flavor_n_val // 2, is_flavor=False, algebra="USp"
            )
            flavor_alg = "USp"
            tail_func = t_usp
        elif central_node_type == "SO_odd":
            flavor_n_val = n_val + 1
            central_node = QuiverNode(
                rank=flavor_n_val // 2, is_flavor=False, algebra="SO", epsilon=1
            )
            flavor_alg = "SO"
            tail_func = t_so_odd
        elif central_node_type == "USp_prime":
            flavor_n_val = n_val
            central_node = QuiverNode(
                rank=flavor_n_val // 2, is_flavor=False, algebra="USp"
            )
            flavor_alg = "USp"
            tail_func = t_usp_prime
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
