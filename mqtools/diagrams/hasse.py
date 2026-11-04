"""Hasse diagram construction for quiver subtraction and symplectic leaves.

Builds partially ordered sets of theories reachable via affine Dynkin,
Kleinian surface singularity, and quotient quiver subtractions, mapping the
symplectic stratification of 3d N=4 moduli spaces.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..deformation.subtraction import QuiverSubtraction
from ..quiver import Quiver
from .base import BaseDiagram


if TYPE_CHECKING:
    from ..liealgebras.nilpotent_orbits import NilpotentOrbitList


def _filter_quotient_spec_by_families(
    q_spec: Any,
    families: set[str],
    is_os_quiver: bool,
) -> tuple[Any, list[str] | None]:
    """Resolve `quotients` / `quotient_templates` against allowed families.

    Args:
        q_spec (Any): User-supplied quotient specification (`None`, `True`,
            `str`, `Quiver`, or list of strings/`Quiver`s/`(name, Quiver)`
            tuples).
        families (set[str]): Active quotient transition families (`"unitary"`,
            `"classical"`, `"orthosymplectic"`).
        is_os_quiver (bool): Whether the current quiver is orthosymplectic.

    Returns:
        tuple[Any, list[str] | None]: Pair `(templates_arg, algebra_arg)` ready
        for `Quiver.available_quotients`.
    """
    if is_os_quiver:
        if "orthosymplectic" not in families:
            return [], None
        if q_spec is None or q_spec is True:
            return None, None
        return q_spec, None

    allowed_alg: list[str] = []
    if "unitary" in families:
        allowed_alg.append("SU")
    if "classical" in families:
        allowed_alg.extend(["USp", "SO"])
    if not allowed_alg:
        return [], None

    if q_spec is None or q_spec is True:
        return None, allowed_alg

    def token_ok(tok: str) -> bool:
        """Check whether a quotient label belongs to an active family.

        Args:
            tok (str): Quotient group or template name.

        Returns:
            bool: `True` if `tok` matches an active quotient family.
        """
        cls = Quiver._classify_quotient_token(tok)
        if cls == "SU":
            return "unitary" in families
        if cls in ("USp", "SO"):
            return "classical" in families
        if cls == "OS":
            return "orthosymplectic" in families
        return False

    if isinstance(q_spec, str):
        return (q_spec, None) if token_ok(q_spec) else ([], None)
    if isinstance(q_spec, Quiver):
        t_os = q_spec.graph_type == "OS" or any(
            n.algebra in ("SO", "USp") for n in q_spec.nodes
        )
        if t_os:
            return (
                (q_spec, None) if "orthosymplectic" in families else ([], None)
            )
        return q_spec, (allowed_alg[0] if len(allowed_alg) == 1 else None)
    if isinstance(q_spec, list):
        if not q_spec:
            return [], None
        if isinstance(q_spec[0], str):
            kept = [s for s in q_spec if token_ok(str(s))]
            return kept, None
        if isinstance(q_spec[0], tuple):
            kept_pairs = []
            for nm, tmpl in q_spec:
                t_os = tmpl.graph_type == "OS" or any(
                    n.algebra in ("SO", "USp") for n in tmpl.nodes
                )
                if t_os:
                    if "orthosymplectic" in families:
                        kept_pairs.append((nm, tmpl))
                elif token_ok(str(nm)):
                    kept_pairs.append((nm, tmpl))
            return kept_pairs, None
    return q_spec, None


class HasseDiagram(BaseDiagram):
    """Constructs a Hasse diagram of Coulomb-branch quiver subtractions.

    Represents the partially ordered set of 3d N=4 magnetic quivers reachable
    via affine Dynkin and Kleinian Kraft--Procesi transitions (solid directed
    edges) together with optional unitary, classical, or orthosymplectic
    quotient quiver subtractions (dashed directed edges).
    """

    def build(
        self,
        rank_limit: int | None = 10,
        algebra: str | list[str] | None = None,
        max_depth: int | None = None,
        quotient_templates: Any = None,
        quotient_depth_limit: int = 0,
        allowed_transitions: list[str] | None = None,
        *,
        quotients: Any = None,
        max_quotient_jumps: int | None = 1,
        include_kleinian: bool | None = None,
    ) -> HasseDiagram:
        """Recursively build the Hasse diagram via quiver subtraction.

        Starts from the prepared parent quiver at the UV root (`Q0`) and
        recursively enumerates valid Kraft--Procesi subtractions (solid edges)
        and optional quotient subtractions (dashed edges), deduplicating
        isomorphic daughter theories via Weisfeiler--Lehman graph hashes.

        Args:
            rank_limit (int | None, optional): Maximum Cartan rank of affine
                Dynkin templates to consider. If `None`, scales automatically
                with the active quiver size. Defaults to `10`.
            algebra (str | list[str] | None, optional): Optional Cartan series
                or slice filter for Kraft--Procesi transitions (e.g.
                `["A", "D", "E"]`). Defaults to `None`.
            max_depth (int | None, optional): Maximum BFS depth from the root
                theory. Defaults to `None`.
            quotient_templates (Any, optional): Quotient templates specified as
                group name(s) (e.g. `"SU(2)"`, `["SU(2)", "USp(4)"]`), template
                `Quiver`(s), or `(name, Quiver)` pairs. Defaults to `None`.
            quotient_depth_limit (int): Maximum BFS depth at which quotient
                jumps may originate (`0` restricts quotient jumps to the root
                theory `Q0`). Defaults to `0`.
            allowed_transitions (list[str] | None, optional): Active transition
                families chosen from `"kraft_procesi"`, `"unitary"`,
                `"classical"`, and `"orthosymplectic"`. When `None`, defaults
                to `["kraft_procesi"]` and automatically enables matching
                quotient families if `quotients` or `quotient_templates` is
                provided. Defaults to `None`.
            quotients (Any, optional): Ergonomic alias for `quotient_templates`
                accepting `"SU(2)"`, `["SU(2)", "SU(3)"]`, `True` (all default
                quotients up to rank 4), `Quiver`, or `(name, Quiver)` pairs.
                Defaults to `None`.
            max_quotient_jumps (int | None, optional): Maximum cumulative
                number of quotient jumps permitted along any single root-to-leaf
                path (`None` removes the bound). Defaults to `1`.
            include_kleinian (bool | None, optional): Whether to include
                two-node multi-edge Kleinian surface singularity slices
                `A_{k-1}` (`U(1) =k= U(1)` for `k >= 3`). When `None`,
                automatically enables Kleinian slices (with simply-laced ADE
                affine slices unless `algebra` is specified) on framed unitary
                `graph_type == "A"` quivers such as `T_rho^sigma[SU(N)]`.
                Defaults to `None`.

        Returns:
            HasseDiagram: The populated Hasse diagram instance (`self`).
        """
        q_spec = quotients if quotients is not None else quotient_templates
        root_is_os = self.quiver.graph_type == "OS" or any(
            n.algebra in ("SO", "USp") for n in self.quiver.nodes
        )

        if include_kleinian is None:
            use_kleinian = (
                not root_is_os
                and self.quiver.graph_type == "A"
                and bool(self.quiver.flavor_nodes)
            )
        else:
            use_kleinian = bool(include_kleinian)

        if (
            algebra is None
            and use_kleinian
            and not root_is_os
            and self.quiver.graph_type == "A"
        ):
            eff_kp_algebra: str | list[str] | None = ["A", "D", "E"]
        else:
            eff_kp_algebra = algebra

        if allowed_transitions is None:
            transitions = ["kraft_procesi"]
            if q_spec is not None and q_spec is not False:
                if root_is_os:
                    transitions.append("orthosymplectic")
                else:
                    transitions.extend(["unitary", "classical"])
        else:
            transitions = [t.strip().lower() for t in allowed_transitions]

        quotient_families = {
            "unitary",
            "classical",
            "orthosymplectic",
        } & set(transitions)
        quotients_enabled = (
            bool(quotient_families)
            and q_spec is not False
            and (q_spec is not None or allowed_transitions is not None)
        )
        default_q_rank = min(rank_limit, 4) if rank_limit is not None else 4

        self._reset_state()
        root_quiver = self.quiver._prepare_for_deformation()
        root_id = self._add_quiver_node(root_quiver)
        queue: list[tuple[int, int, int]] = [(root_id, 0, 0)]
        kp_processed: set[int] = set()
        quot_processed: set[int] = set()

        while queue:
            current_id, depth, q_jumps = queue.pop(0)

            if max_depth is not None and depth >= max_depth:
                continue

            current_quiver = self.theory_store[current_id]

            # 1. Standard Kraft--Procesi Subtraction (solid edges)
            if (
                "kraft_procesi" in transitions
                and current_id not in kp_processed
            ):
                kp_processed.add(current_id)
                sub_tool = QuiverSubtraction(current_quiver)
                for name, sub, template in sub_tool.find_subtractions(
                    rank_limit=rank_limit,
                    algebra=eff_kp_algebra,
                    include_kleinian=use_kleinian,
                ):
                    result_quiver = sub_tool.apply_subtraction(sub, template)
                    result_id = self._add_quiver_node(result_quiver)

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

                    queue.append((result_id, depth + 1, q_jumps))

            # 2. Quotient Quiver Subtraction (dashed edges)
            can_jump = (
                quotients_enabled
                and current_id not in quot_processed
                and depth <= quotient_depth_limit
                and (max_quotient_jumps is None or q_jumps < max_quotient_jumps)
            )
            if can_jump:
                quot_processed.add(current_id)
                curr_is_os = current_quiver.graph_type == "OS" or any(
                    n.algebra in ("SO", "USp") for n in current_quiver.nodes
                )
                tmpl_arg, alg_arg = _filter_quotient_spec_by_families(
                    q_spec, quotient_families, curr_is_os
                )
                if tmpl_arg != []:
                    q_matches = current_quiver.available_quotients(
                        templates=tmpl_arg,
                        rank_limit=(
                            default_q_rank
                            if tmpl_arg is None
                            else (rank_limit or 10)
                        ),
                        algebra=alg_arg,
                    )
                    for m in q_matches:
                        sub_name = m.name
                        result_quiver = m.apply()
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

                        queue.append((result_id, depth + 1, q_jumps + 1))

        self._built = True
        return self

    def plot(self, **kwargs: Any) -> Any:
        """Render the topological structure of the computed Hasse diagram.

        Args:
            **kwargs (Any): Keyword arguments forwarded to `BaseDiagram.plot`
                (e.g. `layout="hierarchical" | "dimension" | "dim_cb" |
                "dim_hb"`, `draw_quivers=True`, `quiver_size`, `figsize`,
                `filename`, `show`, `return_fig`).

        Returns:
            Any: Result returned by `BaseDiagram.plot`.
        """
        self._ensure_built()
        if "title" not in kwargs:
            kwargs["title"] = "Hasse Diagram of Quiver Subtractions"
        if "node_color" not in kwargs:
            kwargs["node_color"] = "lightblue"
        return super().plot(**kwargs)

    def plot_spines(
        self,
        filename: str | None = None,
        spine_choice: int | str | None = None,
        side_by_side: bool = False,
        save_to: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Render one or more maximal spines extracted from this Hasse diagram.

        Fluent wrapper around `interactive_spine_plot`.

        Args:
            filename (str | None, optional): Output path for saving the plot.
                Defaults to `None`.
            spine_choice (int | str | None, optional): Spine selector (`0`,
                `1..N`, `"longest"`, `"main"`, `"all"`, or exact spine key).
                Defaults to `None`.
            side_by_side (bool): When `spine_choice="all"`, render all spines
                as side-by-side panels in one figure if `True`. Defaults to
                `False`.
            save_to (str | None, optional): Alias for `filename`. Defaults to
                `None`.
            **kwargs (Any): Additional rendering options forwarded to
                `HasseDiagram.plot` (e.g. `layout`, `draw_quivers`, `show`,
                `return_fig`).

        Returns:
            Any: Matplotlib `Figure` (or `list[Figure]`) when
            `return_fig=True`, else `None`.
        """
        from .cli import interactive_spine_plot

        return interactive_spine_plot(
            self,
            filename=filename,
            spine_choice=spine_choice,
            side_by_side=side_by_side,
            save_to=save_to,
            **kwargs,
        )

    def identify_nilpotent_orbit(
        self,
        algebra: str,
        *,
        warn: bool = True,
    ) -> NilpotentOrbitList:
        """Identify nilpotent orbits matching the root Coulomb branch dimension.

        Evaluates the complex dimension `dim_C = 2 * dim_cb()` of the root
        magnetic quiver's Coulomb branch and queries `NilpotentOrbitCatalog`
        for orbits of `algebra` with matching complex dimension. Note that this
        lookup compares only the total Coulomb branch dimension and does not
        verify Hasse diagram graph isomorphism or elementary slice transitions;
        when multiple equidimensional orbits match `dim_C`, an `MqtoolsWarning`
        is emitted if `warn=True`.

        Args:
            algebra (str): Target Lie algebra or group name (e.g. `"A3"`,
                `"SU(4)"`, `"SO(8)"`, `"E6"`, `"F4"`).
            warn (bool, optional): Emit `MqtoolsWarning` when multiple
                equidimensional orbits match `dim_C`. Defaults to `True`.

        Returns:
            NilpotentOrbitList: Matching `NilpotentOrbit` entries for
            `algebra`.
        """
        from ..liealgebras.nilpotent_orbits import NilpotentOrbitCatalog
        from ..utils import _emit_user_warning

        self._ensure_built()
        target_dim = int(2 * self.quiver.dim_cb())
        orbits = NilpotentOrbitCatalog.identify_orbit(algebra, target_dim)
        if len(orbits) > 1:
            labels = [o.label for o in orbits]
            _emit_user_warning(
                f"HasseDiagram.identify_nilpotent_orbit({algebra!r}) matched "
                f"{len(orbits)} equidimensional nilpotent orbits at "
                f"dim_C = {target_dim} ({labels}); matching compares only "
                "total Coulomb branch dimension and does not check Hasse "
                "diagram topology or slice labels.",
                warn=warn,
                stacklevel=2,
            )
        return orbits

    def _spine_summary_info(self) -> tuple[int, int]:
        """Return `(num_spines, max_spine_len)` for this Hasse diagram.

        Returns:
            tuple[int, int]: Number of extracted spines and maximum spine
            length.
        """
        spines = self.get_spines()
        max_len = max((len(v) for v in spines.values()), default=0)
        return len(spines), max_len

    def get_spines(self) -> dict[str, list[str]]:
        """Extract maximal totally ordered transition chains (spines).

        Isolates the primary Kraft--Procesi decay sequence along solid edges
        from the UV root to the IR minimal leaf, together with maximal chains
        traversing each dashed quotient jump.

        Returns:
            dict[str, list[str]]: Mapping from spine identifier (e.g.
            `"Main KP Branch"` or `"Quotient Jump: SU(2) (Q0 -> Q2)"`) to its
            ordered sequence of elementary transition labels.
        """
        import networkx as nx

        self._ensure_built()

        roots = [n for n, d in self.graph.in_degree() if d == 0]
        if not roots:
            return {}
        main_root = roots[0]

        spines: dict[str, list[str]] = {}

        # 1. Main KP Branch (solid edges only)
        solid_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") == "solid"
        ]
        trunk_dag = self.graph.edge_subgraph(solid_edges)

        if trunk_dag.number_of_nodes() > 0 and main_root in trunk_dag:
            try:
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
            branch_types = d.get("types", ["Unknown"]) or ["Unknown"]
            branch_reachable = nx.descendants(self.graph, v) | {v}
            branch_dag = self.graph.subgraph(branch_reachable)

            try:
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
                tail_labels = []
                for i in range(len(longest_path) - 1):
                    e_data = self.graph.get_edge_data(
                        longest_path[i], longest_path[i + 1]
                    )
                    tail_labels.append(e_data.get("types", [""])[0])

                for branch_name in branch_types:
                    key = f"Quotient Jump: {branch_name} (Q{u} -> Q{v})"
                    spines[key] = root_to_u_labels + [branch_name] + tail_labels
            except nx.NetworkXUnfeasible:
                continue

        return spines
