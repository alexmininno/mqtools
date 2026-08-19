from typing import List
from ..quiver import Quiver, QuiverNode
from .t_rho_sigma import TSU


class TSUMerger:
    """
    Utility for merging multiple T[SU(N)] quivers into a single star-shaped quiver.
    """
    @staticmethod
    def merge(rho_list: List[List[int]]) -> Quiver:
        """
        Merges a list of partitions `rho` into a star-shaped Quiver by gauging the SU(N) flavor nodes.
        
        The procedure is:
        1. Determine `N` from the first `rho` (sum of elements). Verify all `rho` sum to `N`.
        2. Create a central gauge node of rank `N`.
        3. For each `rho`:
           a. Generate the `TSU(rho)` quiver.
           b. Identify the flavor node (rank `N`, `is_flavor=True`).
           c. Remove the flavor node.
           d. Connect the flavor node's neighbors to the newly created central node.

        Args:
            rho_list (List[List[int]]): List of integer partitions, where each partition 
                corresponds to a T[SU(N)] tail.

        Returns:
            Quiver: A single merged `Quiver` object representing the star-shaped theory.
            
        Raises:
            ValueError: If `rho_list` is empty, or if not all partitions sum to the same `N`.
        """
        if not rho_list:
            raise ValueError("rho_list cannot be empty")

        # Determine N
        n_val = sum(rho_list[0])
        for i, rho in enumerate(rho_list):
            if sum(rho) != n_val:
                raise ValueError(
                    f"All partitions must sum to the same N={n_val}. "
                    f"rho_list[{i}] sums to {sum(rho)}."
                )

        # Central Gauge Node (will be at index 0 after re-indexing)
        # We'll build a collected list of nodes and edges.
        # Let's start with the central node.
        central_node = QuiverNode(rank=n_val, is_flavor=False)
        merged_nodes = [central_node]
        merged_edges = []

        # Central node index in the new list is 0
        central_idx = 0

        for rho in rho_list:
            # Generate sub-quiver
            # Note: We rely on TSU returning a Quiver where the flavor
            # node is marked.
            sub_q = TSU(rho)

            # Find the flavor node(s)
            # In T[SU(N)], there should be exactly one flavor node of rank N
            # Actually TSU(rho) produces one flavor node per step if f_rank > 0.
            # But the "gauging" usually refers to the specific flavor node
            # that represents the SU(N) symmetry.
            # Linear quiver: (v1)-(v2)-...-(v_{N-1})-[N].
            # The [N] is the flavor node.
            #
            # The prompt says "ignoring the flavor node U(N)... gauging
            # procedure is to attach ... to a node with rank N".
            # This implies we assume there is ONE relevant flavor node of rank N.
            # Let's find it.

            flavor_nodes_indices = [
                i for i, n in enumerate(sub_q.nodes) if n.is_flavor and n.rank == n_val
            ]

            if not flavor_nodes_indices:
                # If no flavor node of rank N found, maybe split?
                all_flavors = [(i, n) for i, n in enumerate(sub_q.nodes) if n.is_flavor]
                # If multiple flavors, we might need heuristic.
                # e.g. rho=[1,1,1] -> nodes: (1)-(2)-[3]. Flavor is rank 3 (N).
                # So we expect exactly one flavor node of rank N.
                if not all_flavors:
                    raise ValueError(
                        f"No flavor nodes found in TSU({rho}). Cannot gauge."
                    )
                # Warn if multiple
                if len(all_flavors) > 1:
                    # Filter for rank N
                    flavs_n = [x for x in all_flavors if x[1].rank == n_val]
                    if len(flavs_n) == 1:
                        flavor_idx = flavs_n[0][0]
                    else:
                        raise ValueError(
                            f"Ambiguous flavor nodes in TSU({rho}): "
                            f"{all_flavors}. Expected one of rank {n_val}."
                        )
                else:
                    flavor_idx = all_flavors[0][0]
            else:
                flavor_idx = flavor_nodes_indices[0]

            # Map old indices to new indices
            # We exclude the flavor node from the new node list
            # Map: old_idx -> new_idx (in merged_nodes)
            mapping = {}

            for i, node in enumerate(sub_q.nodes):
                if i == flavor_idx:
                    continue  # Skip adding this node

                # Copy node (reset excess/cluster just in case)
                new_node = QuiverNode(rank=node.rank, is_flavor=node.is_flavor)
                # Note: other flavor nodes (if any) are kept as flavor?
                # Preserved unless they are the one being gauged.

                merged_nodes.append(new_node)
                mapping[i] = len(merged_nodes) - 1

            # Add edges
            # Get edges from sub_q
            # sub_q.graph is a networkx graph
            for u, v, data in sub_q.graph.edges(data=True):
                w = data.get("weight", 1)

                # Check if edge connects to the removed flavor node
                if u == flavor_idx:
                    # Connect v's mapped node to Central Node
                    if v in mapping:
                        merged_edges.append((central_idx, mapping[v], w))
                elif v == flavor_idx:
                    # Connect u's mapped node to Central Node
                    if u in mapping:
                        merged_edges.append((mapping[u], central_idx, w))
                else:
                    # Internal edge
                    if u in mapping and v in mapping:
                        merged_edges.append((mapping[u], mapping[v], w))

        return Quiver(merged_nodes, merged_edges, strict_validation=False)
