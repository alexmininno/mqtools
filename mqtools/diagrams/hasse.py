r"""Hasse diagram construction for quiver subtraction and symplectic leaves.

Builds partially ordered sets of theories reachable via affine Dynkin and
quotient quiver subtractions, mapping the geometry of moduli spaces.
"""

from __future__ import annotations

from typing import Any

from ..deformation.subtraction import QuiverSubtraction
from .base import BaseDiagram


class HasseDiagram(BaseDiagram):
    """Constructs a Hasse diagram of quiver subtractions.

    This diagram represents the partially ordered set of theories reachable
    via affine Dynkin quiver subtractions. It is often used to map out the
    symplectic leaves of the moduli space (e.g., nilpotent orbit closures).
    """

    def build(
        self,
        rank_limit: int = 10,
        algebra: list[str] | None = None,
        max_depth: int | None = None,
        quotient_templates: list[tuple] | None = None,
        quotient_depth_limit: int = 0,
        allowed_transitions: list[str] | None = None,
    ) -> HasseDiagram:
        """Recursively build the Hasse diagram via ``QuiverSubtraction``.

        It starts with the parent quiver at the root and recursively finds all
        valid affine subtractions. The result is a directed acyclic graph
        mapping the hierarchy of accessible quivers. If quotient transitions
        are enabled via ``allowed_transitions``, it will also evaluate and
        branch the graph using quotient subtractions for the provided
        ``quotient_templates``, represented visually by dashed edges.

        Args:
            rank_limit (int): The maximum rank of affine Dynkin templates to
                consider. Defaults to 10.
            algebra (List[str], optional): Specific algebra families to
                restrict the search to.
            max_depth (int, optional): The maximum recursion depth for diagram
                generation.
            quotient_templates (List[tuple], optional): Templates required for
                quotient subtractions.
            quotient_depth_limit (int): Maximum depth to apply quotient
                subtractions.
            allowed_transitions (List[str], optional): List of allowed
                transitions, e.g., ["kraft_procesi", "unitary", "classical",
                "orthosymplectic"].

        Returns:
            HasseDiagram: The populated Hasse diagram instance (``self``).
        """
        if allowed_transitions is None:
            allowed_transitions = ["kraft_procesi"]

        self._reset_state()
        root_quiver = (
            self.quiver.unframe() if self.quiver.flavor_nodes else self.quiver
        )
        root_id = self._add_quiver_node(root_quiver)
        queue = [(root_id, 0)]
        processed = set()

        while queue:
            current_id, depth = queue.pop(0)

            if max_depth is not None and depth >= max_depth:
                continue

            if current_id in processed:
                continue

            processed.add(current_id)
            current_quiver = self.theory_store[current_id]

            # 1. Standard Quiver Subtraction (KP Transitions -> Solid lines)
            if "kraft_procesi" in allowed_transitions:
                sub_tool = QuiverSubtraction(current_quiver)
                for name, sub, template in sub_tool.find_subtractions(
                    rank_limit=rank_limit, algebra=algebra
                ):
                    result_quiver = sub_tool.apply_subtraction(sub, template)
                    result_id = self._add_quiver_node(result_quiver)

                    # Add edge with subtraction type
                    if not self.graph.has_edge(current_id, result_id):
                        self.graph.add_edge(
                            current_id, result_id, types=[name], style="solid"
                        )
                    else:
                        edge_data = self.graph.get_edge_data(
                            current_id, result_id
                        )
                        if name not in edge_data["types"]:
                            edge_data["types"].append(name)

                    if result_id not in processed:
                        queue.append((result_id, depth + 1))

            # 2. Quotient Quiver Subtraction (HKQ Transitions -> Dashed lines)
            # Only apply quotient jumps up to the allowed depth limit to
            # prevent unphysical infinite recursion.
            if quotient_templates and depth <= quotient_depth_limit:
                from ..deformation.quotient import (
                    ClassicalQuotientSubtraction,
                    OrthosymplecticQuotientSubtraction,
                    UnitaryQuotientSubtraction,
                )

                for name, template in quotient_templates:
                    q_tools = []

                    if (
                        "unitary" in allowed_transitions
                        and "SU" in name
                        and not name.endswith("_OS")
                    ):
                        q_tools.append(
                            UnitaryQuotientSubtraction(current_quiver)
                        )

                    if "classical" in allowed_transitions:
                        if name.startswith("USp"):
                            q_tools.append(
                                ClassicalQuotientSubtraction(
                                    current_quiver,
                                    target_graph_type="C",
                                    subtraction_type="USp",
                                )
                            )
                        elif name.startswith("SO"):
                            q_tools.append(
                                ClassicalQuotientSubtraction(
                                    current_quiver,
                                    target_graph_type="B",
                                    subtraction_type="SO",
                                )
                            )

                    if (
                        "orthosymplectic" in allowed_transitions
                        and name.endswith("_OS")
                    ):
                        q_tools.append(
                            OrthosymplecticQuotientSubtraction(current_quiver)
                        )

                    for q_tool in q_tools:
                        for (
                            sub_name,
                            union_subs,
                            match_template,
                        ) in q_tool.find_subtractions([(name, template)]):
                            result_quiver = q_tool.apply_subtraction(
                                union_subs, match_template
                            )
                            result_id = self._add_quiver_node(result_quiver)

                            if not self.graph.has_edge(current_id, result_id):
                                self.graph.add_edge(
                                    current_id,
                                    result_id,
                                    types=[sub_name],
                                    style="dashed",
                                )
                            else:
                                edge_data = self.graph.get_edge_data(
                                    current_id, result_id
                                )
                                if sub_name not in edge_data["types"]:
                                    edge_data["types"].append(sub_name)

                            if result_id not in processed:
                                queue.append((result_id, depth + 1))

        self._built = True
        return self

    def plot(self, **kwargs: Any) -> Any:
        """Render the topological structure of the computed Hasse diagram.

        This method visually instantiates the partially ordered set of theories
        computed via quiver subtraction. It inherits the graph generation
        routines from the base diagram class while enforcing the standard
        topological presentation properties characteristic of Hasse diagrams.

        Args:
            **kwargs (Any): Arbitrary keyword arguments passed to the
                underlying plotting backend. Overrides default title and color
                if specified.

        Returns:
            Any: Result returned by :meth:`BaseDiagram.plot`.
        """
        self._ensure_built()
        if "title" not in kwargs:
            kwargs["title"] = "Hasse Diagram of Quiver Subtractions"
        if "node_color" not in kwargs:
            kwargs["node_color"] = "lightblue"
        return super().plot(**kwargs)

    def identify_nilpotent_orbit(self, algebra: str) -> list[str]:
        """Attempts to identify the nilpotent orbit of this Hasse diagram.

        It does this by calculating the complex dimension of the Coulomb branch
        (which is the dimension of the orbit closure) and searching the catalog.

        Args:
            algebra: The flavor symmetry algebra (e.g. 'A2', 'B3', 'C4',
                'D5', 'E6', 'F4').

        Returns:
            A list of matching partitions or Bala-Carter labels.
        """
        from ..liealgebras.nilpotent_orbits import NilpotentOrbitCatalog

        self._ensure_built()
        target_dim = self.quiver.dim_cb()
        return NilpotentOrbitCatalog.identify_orbit(algebra, target_dim)

    def _spine_summary_info(self) -> tuple[int, int]:
        """Return ``(num_spines, max_spine_len)`` for this Hasse diagram.

        Returns:
            tuple[int, int]: Number of extracted spines and maximum spine
            length.
        """
        spines = self.get_spines()
        max_len = max((len(v) for v in spines.values()), default=0)
        return len(spines), max_len

    def get_spines(self) -> dict:
        r"""Extracts maximal totally ordered sub-chains from the Hasse diagram.

        Isolates the primary physical decay sequence generated by standard
        Kraft-Procesi (KP) transitions, mapped to solid edges in the directed
        acyclic graph (DAG). For moduli space jumps governed by quotient
        subtractions (mapped to dashed edges), the algorithm computes the
        longest linear transition sequence originating from the ultraviolet
        (UV) root, traversing the quotient jump, and cascading down to the
        infrared (IR) trivial theory.

        Topologically, the primary KP spine is computed as the longest path of
        the edge-induced solid subgraph. For quotient spines, the algorithm
        identifies the shortest path from the root to the pre-jump state
        within the solid subgraph, concatenates the quotient transition, and
        appends the longest directed path within the sub-DAG accessible from
        the post-jump state.

        Returns:
            dict: A dictionary mapping branch identifiers to an ordered
                list of elementary transition labels (e.g., ``['a_5', 'd_4',
                'SU(2)']``).
        """
        import networkx as nx

        self._ensure_built()

        roots = [n for n, d in self.graph.in_degree() if d == 0]
        if not roots:
            return {}
        main_root = roots[0]

        spines = {}

        # 1. Main KP Branch (solid edges only)
        solid_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") == "solid"
        ]
        trunk_dag = self.graph.edge_subgraph(solid_edges)

        if trunk_dag.number_of_nodes() > 0 and main_root in trunk_dag:
            try:
                # Restrict to nodes reachable from main_root
                reachable = nx.descendants(trunk_dag, main_root) | {main_root}
                sub_trunk = trunk_dag.subgraph(reachable)
                longest_trunk = nx.dag_longest_path(sub_trunk)
                path_labels = []
                for i in range(len(longest_trunk) - 1):
                    edge_data = self.graph.get_edge_data(
                        longest_trunk[i], longest_trunk[i + 1]
                    )
                    path_labels.append(edge_data.get("types", [""])[0])
                if path_labels:
                    spines["Main KP Branch"] = path_labels
            except nx.NetworkXUnfeasible:
                pass

        # 2. Paths for each Quotient branch (dashed edges)
        dashed_edges = [
            (u, v, d)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style") == "dashed"
        ]
        for u, v, d in dashed_edges:
            branch_name = d.get("types", ["Unknown"])[0]

            # Subgraph starting from v
            branch_reachable = nx.descendants(self.graph, v) | {v}
            branch_dag = self.graph.subgraph(branch_reachable)

            try:
                # Prepend the solid transition path from root to u
                try:
                    path_to_u = nx.shortest_path(trunk_dag, main_root, u)
                    root_to_u_labels = []
                    for i in range(len(path_to_u) - 1):
                        e_data = self.graph.get_edge_data(
                            path_to_u[i], path_to_u[i + 1]
                        )
                        root_to_u_labels.append(e_data.get("types", [""])[0])
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    root_to_u_labels = []

                longest_path = nx.dag_longest_path(branch_dag)
                path_labels = root_to_u_labels + [
                    branch_name
                ]  # Path to jump + jump label

                for i in range(len(longest_path) - 1):
                    e_data = self.graph.get_edge_data(
                        longest_path[i], longest_path[i + 1]
                    )
                    path_labels.append(e_data.get("types", [""])[0])

                spines[f"Quotient Jump: {branch_name} (from node {u})"] = (
                    path_labels
                )
            except nx.NetworkXUnfeasible:
                continue

        return spines
