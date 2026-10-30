"""Star quiver merger combining multiple T_rho_sigma theories.

Glues multiple 3d N=4 boundary theories into star-shaped quivers by identifying
common gauge and flavor nodes across shared junctions.
"""

import re

from ..quiver import Quiver, QuiverNode
from .t_rho_sigma import t_so_even, t_so_odd, t_su, t_usp, t_usp_prime


def _normalize_central_node_type(central_node_type: str) -> str:
    """Normalize central node algebra aliases to canonical merger keys.

    Args:
        central_node_type (str): Raw central gauge group type string (e.g.,
            `'u'`, `'su'`, `'so_even'`, `'so_odd'`, `'usp'`,
            `'usp_prime'`).

    Returns:
        str: Canonical central node type key (`'U'`, `'SO_even'`,
        `'SO_odd'`, `'USp'`, or `'USp_prime'`).

    Raises:
        ValueError: If `central_node_type` is empty or not a supported gauge
            group alias.
    """
    if not isinstance(central_node_type, str) or not central_node_type.strip():
        raise ValueError(f"Unknown central_node_type: {central_node_type!r}")
    compact = re.sub(r"\s+", "", central_node_type.strip().upper())
    if (
        compact in ("U", "SU", "SL", "A")
        or re.match(r"^A_?\d+$", compact)
        or re.match(r"^(?:U|SU|SL)\(\d+\)$", compact)
    ):
        return "U"
    if compact in ("SO_EVEN", "SO", "D", "SO(2N)") or re.match(
        r"^D_?\d+$", compact
    ):
        return "SO_even"
    if compact in ("USP_PRIME", "C_PRIME", "USP'", "SP'") or re.match(
        r"^(?:USP_PRIME|C_PRIME|USP'|SP')\(\d+\)$", compact
    ):
        return "USp_prime"
    if (
        compact in ("USP", "SP", "C", "USP(2N)", "SP(2N)")
        or re.match(r"^C_?\d+$", compact)
        or re.match(r"^(?:USP|SP)\(\d+\)$", compact)
    ):
        return "USp"
    if compact in ("SO_ODD", "B", "SO(2N+1)") or re.match(r"^B_?\d+$", compact):
        return "SO_odd"
    m_so = re.match(r"^SO\((\d+)\)$", compact)
    if m_so:
        return "SO_odd" if int(m_so.group(1)) % 2 == 1 else "SO_even"
    raise ValueError(f"Unknown central_node_type: {central_node_type}")


class TRhoSigmaMerger:
    """Utility to merge multiple T_rho^sigma[G] quivers into a star quiver."""

    @staticmethod
    def merge(
        partitions: list[list[int]] | Quiver,
        central_node_type: str = "U",
        *,
        algebra: str | None = None,
    ) -> Quiver:
        """Merges partitions `rho` into a star Quiver by gauging flavor nodes.

        Args:
            partitions (list[list[int]] | Quiver): List of integer partitions,
                where each partition corresponds to a `T_rho[G]` tail:
                - `"U"`: A-partitions of `N` for `T_rho[SU(N)]`.
                - `"SO_even"`: D-partitions of `2N` for `T_rho[SO(2N)]`.
                - `"USp"`: B-partitions of `2N+1` for `T_rho[USp(2N)]`.
                - `"SO_odd"`: C-partitions of `2N` for `T_rho[SO(2N+1)]`.
                - `"USp_prime"`: C-partitions of `2N` for `T_rho[USp'(2N)]`.
                If a `Quiver` instance is passed, a copy is returned directly.
            central_node_type (str, optional): Type of the central node.
                Accepts `"U"` (`"SU"`, `"A"`), `"SO_even"` (`"D"`), `"USp"`
                (`"C"`), `"SO_odd"` (`"B"`), or `"USp_prime"`. Defaults to
                `"U"`.
            algebra (str | None, optional): Alias for `central_node_type`.

        Returns:
            Quiver: A merged `Quiver` representing the star-shaped theory.

        Raises:
            ValueError: If `partitions` is empty, if not all partitions sum
                to the same value, or if any partition is invalid for the
                specified `central_node_type`.
        """
        if isinstance(partitions, Quiver):
            q_copy = partitions.copy()
            if hasattr(partitions, "generating_partitions"):
                q_copy.generating_partitions = [
                    list(p) for p in partitions.generating_partitions
                ]
            return q_copy

        if not partitions:
            raise ValueError("partitions cannot be empty")

        if algebra is not None:
            central_node_type = algebra
        central_node_type = _normalize_central_node_type(central_node_type)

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

        g_type = (
            "OS"
            if any(n.algebra in ("SO", "USp") for n in merged_nodes)
            else "A"
        )
        q = Quiver(merged_nodes, merged_edges, strict=False, graph_type=g_type)
        q.generating_partitions = [list(p) for p in partitions]
        return q


def star_quiver(
    partitions: list[list[int]] | Quiver,
    central_node_type: str = "U",
    *,
    algebra: str | None = None,
) -> Quiver:
    """Construct a star-shaped quiver by gauging `T_rho[G]` tail flavors.

    Convenience wrapper around `TRhoSigmaMerger.merge`.

    Args:
        partitions (list[list[int]] | Quiver): List of integer partitions
            defining the `T_rho[G]` legs attached to the central gauge node.
        central_node_type (str, optional): Lie algebra type of the central
            gauge node (`"U"`/`"SU"`, `"SO_even"`/`"D"`, `"USp"`/`"C"`,
            `"SO_odd"`/`"B"`, or `"USp_prime"`). Defaults to `"U"`.
        algebra (str | None, optional): Alias for `central_node_type`.

    Returns:
        Quiver: The merged star-shaped `Quiver`.
    """
    return TRhoSigmaMerger.merge(
        partitions, central_node_type=central_node_type, algebra=algebra
    )
