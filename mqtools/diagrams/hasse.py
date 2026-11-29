"""Hasse diagram construction for quiver subtraction and symplectic leaves.

Builds partially ordered sets of theories reachable via affine Dynkin,
Kleinian surface singularity, and quotient quiver subtractions, mapping the
symplectic stratification of 3d N=4 moduli spaces.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..deformation.subtraction import QuiverSubtraction
from ..physics import _unpack_edge_channels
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
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        max_depth: int | None = None,
        quotient_templates: Any = None,
        quotient_depth_limit: int = 0,
        allowed_transitions: list[str] | None = None,
        *,
        quotients: Any = None,
        max_quotient_jumps: int | None = 1,
        include_kleinian: bool | None = None,
        allow_bad_quivers: bool = False,
    ) -> HasseDiagram:
        """Recursively build the Hasse diagram via quiver subtraction.

        Starts from the prepared parent quiver at the UV root (`Q0`) and
        recursively enumerates valid Kraft--Procesi subtractions (solid edges)
        and optional quotient subtractions (dashed edges), deduplicating
        isomorphic daughter theories via Weisfeiler--Lehman graph hashes.

        Args:
            rank_limit (int | None, optional): Maximum Cartan rank of affine
                Dynkin templates to consider. If `None`, scales automatically
                with the active quiver size. Defaults to `None`.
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
                automatically enables Kleinian slices on framed or multi-edge
                unitary `graph_type == "A"` quivers while preserving
                non-simply-laced affine templates whenever non-simply-laced
                edges are present. Defaults to `None`.
            allow_bad_quivers (bool): If `False`, raises `ValueError` when the
                root quiver is classified as `"Bad"` and filters out any
                intermediate or leaf quivers classified as `"Bad"`. Defaults
                to `False`.

        Returns:
            HasseDiagram: The populated Hasse diagram instance (`self`).

        Raises:
            ValueError: If `allow_bad_quivers=False` and the root quiver is
                classified as `"Bad"`.
        """
        if self._build_kwargs:
            if rank_limit is None and "rank_limit" in self._build_kwargs:
                rank_limit = self._build_kwargs["rank_limit"]
            if algebra is None and "algebra" in self._build_kwargs:
                algebra = self._build_kwargs["algebra"]
            if max_depth is None and "max_depth" in self._build_kwargs:
                max_depth = self._build_kwargs["max_depth"]
            if (
                quotient_templates is None
                and "quotient_templates" in self._build_kwargs
            ):
                quotient_templates = self._build_kwargs["quotient_templates"]
            if (
                quotient_depth_limit == 0
                and "quotient_depth_limit" in self._build_kwargs
            ):
                quotient_depth_limit = self._build_kwargs[
                    "quotient_depth_limit"
                ]
            if (
                allowed_transitions is None
                and "allowed_transitions" in self._build_kwargs
            ):
                allowed_transitions = self._build_kwargs["allowed_transitions"]
            if quotients is None and "quotients" in self._build_kwargs:
                quotients = self._build_kwargs["quotients"]
            if (
                max_quotient_jumps == 1
                and "max_quotient_jumps" in self._build_kwargs
            ):
                max_quotient_jumps = self._build_kwargs["max_quotient_jumps"]
            if (
                include_kleinian is None
                and "include_kleinian" in self._build_kwargs
            ):
                include_kleinian = self._build_kwargs["include_kleinian"]
            if (
                allow_bad_quivers is False
                and "allow_bad_quivers" in self._build_kwargs
            ):
                allow_bad_quivers = self._build_kwargs["allow_bad_quivers"]

        q_spec = quotients if quotients is not None else quotient_templates
        root_is_os = self.quiver.graph_type == "OS" or any(
            n.algebra in ("SO", "USp") for n in self.quiver.nodes
        )
        root_quiver = self.quiver._prepare_for_deformation()
        if not allow_bad_quivers and root_quiver.classify_quiver() == "Bad":
            raise ValueError(
                "Root quiver is classified as 'Bad'; pass "
                "allow_bad_quivers=True to build a Hasse diagram from a bad "
                "quiver."
            )
        root_has_flavors = bool(self.quiver.flavor_nodes)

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
        root_id = self._add_quiver_node(root_quiver)
        queue: list[tuple[int, int, int]] = [(root_id, 0, 0)]
        kp_processed: set[int] = set()
        quot_processed: set[int] = set()

        while queue:
            current_id, depth, q_jumps = queue.pop(0)

            if max_depth is not None and depth >= max_depth:
                continue

            current_quiver = self.theory_store[current_id]
            if current_quiver.n == 0:
                continue

            # 1. Standard Kraft--Procesi Subtraction (solid edges)
            if (
                "kraft_procesi" in transitions
                and current_id not in kp_processed
            ):
                kp_processed.add(current_id)
                curr_is_os = current_quiver.graph_type == "OS" or any(
                    n.algebra in ("SO", "USp") for n in current_quiver.nodes
                )
                curr_has_nsl = any(
                    u != v
                    and any(
                        abs(qu) != 1 or abs(qv) != 1
                        for _, qu, qv in _unpack_edge_channels(
                            d.get("weight", 1),
                            u,
                            v,
                            current_quiver.graph.nodes[u]["data"].is_flavor,
                            current_quiver.graph.nodes[v]["data"].is_flavor,
                        )
                    )
                    for u, v, d in current_quiver.graph.edges(data=True)
                )
                curr_has_int_multiedge = any(
                    u != v
                    and isinstance(d.get("weight", 1), int)
                    and not isinstance(d.get("weight", 1), bool)
                    and d.get("weight", 1) >= 3
                    for u, v, d in current_quiver.graph.edges(data=True)
                )
                if include_kleinian is None:
                    curr_use_kleinian = not curr_is_os and (
                        (current_quiver.graph_type == "A" and root_has_flavors)
                        or curr_has_int_multiedge
                    )
                else:
                    curr_use_kleinian = bool(include_kleinian)

                if (
                    algebra is None
                    and curr_use_kleinian
                    and not curr_is_os
                    and not curr_has_nsl
                ):
                    curr_kp_algebra: str | list[str] | None = ["A", "D", "E"]
                else:
                    curr_kp_algebra = algebra

                sub_tool = QuiverSubtraction(current_quiver)
                for name, sub, template in sub_tool.find_subtractions(
                    rank_limit=rank_limit,
                    algebra=curr_kp_algebra,
                    include_kleinian=curr_use_kleinian,
                    allow_bad_quivers=allow_bad_quivers,
                ):
                    result_quiver = sub_tool.apply_subtraction(
                        sub,
                        template,
                        allow_bad_quivers=allow_bad_quivers,
                    )
                    result_id = self._add_quiver_node(result_quiver)

                    if not self.graph.has_edge(current_id, result_id):
                        self.graph.add_edge(
                            current_id,
                            result_id,
                            types=[name],
                            kp_types=[name],
                            style="solid",
                        )
                    else:
                        edge_data = self.graph.get_edge_data(
                            current_id, result_id
                        )
                        kp_list = edge_data.setdefault("kp_types", [])
                        if name not in kp_list:
                            kp_list.append(name)
                        if name not in edge_data["types"]:
                            edge_data["types"].append(name)
                        if edge_data.get("style") == "dashed":
                            edge_data["style"] = "both"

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
                        for result_quiver in m.branches():
                            result_id = self._add_quiver_node(result_quiver)

                            if not self.graph.has_edge(current_id, result_id):
                                self.graph.add_edge(
                                    current_id,
                                    result_id,
                                    types=[sub_name],
                                    quotient_types=[sub_name],
                                    style="dashed",
                                )
                            else:
                                edge_data = self.graph.get_edge_data(
                                    current_id, result_id
                                )
                                q_list = edge_data.setdefault(
                                    "quotient_types", []
                                )
                                if sub_name not in q_list:
                                    q_list.append(sub_name)
                                if sub_name not in edge_data["types"]:
                                    edge_data["types"].append(sub_name)
                                if edge_data.get("style", "solid") == "solid":
                                    edge_data["style"] = "both"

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

    def _kp_transitive_reduction(
        self, target_dim: int
    ) -> tuple[Any, int] | None:
        """Build the dimension-graded transitive reduction of the KP sub-DAG.

        Args:
            target_dim (int): Complex Coulomb-branch dimension `2 * dim_cb()`
                of the UV root theory.

        Returns:
            tuple[nx.DiGraph, int] | None: Pair `(kp_tr, min_rel_dim)` where
            `kp_tr` has node attribute `rel_dim` and sorted `kp_sig` edge
            labels, or `None` if no root node exists.
        """
        import networkx as nx

        from ..utils import sort_algebra_labels

        roots = [n for n, d in self.graph.in_degree() if d == 0]
        if not roots:
            return None
        root_id = roots[0]
        kp_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") in ("solid", "both")
        ]
        kp_sub = nx.DiGraph()
        kp_sub.add_node(root_id)
        kp_sub.add_edges_from(kp_edges)
        if root_id not in kp_sub:
            return None
        reachable = nx.descendants(kp_sub, root_id) | {root_id}
        kp_dag = kp_sub.subgraph(reachable).copy()
        if not nx.is_directed_acyclic_graph(kp_dag):
            return None

        tr_raw = nx.transitive_reduction(kp_dag)
        root_cb = float(self.theory_store[root_id].dim_cb)
        kp_tr = nx.DiGraph()
        rel_dims: list[int] = []
        for nid in kp_dag.nodes():
            cur_cb = float(self.theory_store[nid].dim_cb)
            rel_d = int(round(target_dim - 2.0 * (root_cb - cur_cb)))
            kp_tr.add_node(nid, rel_dim=rel_d)
            rel_dims.append(rel_d)
        for u, v in tr_raw.edges():
            ed = self.graph.get_edge_data(u, v) or {}
            raw_lbls = ed.get("kp_types") or ed.get("types") or []
            sig = tuple(sort_algebra_labels([str(x) for x in raw_lbls]))
            kp_tr.add_edge(u, v, kp_sig=sig)
        return kp_tr, (min(rel_dims) if rel_dims else target_dim)

    def identify_nilpotent_orbit(
        self,
        algebra: str,
        *,
        check_poset: bool = True,
        warn: bool = True,
    ) -> NilpotentOrbitList:
        """Identify nilpotent orbits matching the root Coulomb branch and poset.

        Evaluates the complex dimension `dim_C = 2 * dim_cb` of the root
        magnetic quiver's Coulomb branch, queries `NilpotentOrbitCatalog` for
        orbits of `algebra` with matching complex dimension, and when
        `check_poset=True` and multiple equidimensional candidates exist,
        disambiguates them by testing directed graph isomorphism of the
        Kraft--Procesi Hasse diagram against candidate orbit closure posets
        (including elementary slice labels for `A_r` closures).

        Args:
            algebra (str): Target Lie algebra or group name (e.g. `"A5"`,
                `"SU(6)"`, `"SO(8)"`, `"E6"`, `"F4"`).
            check_poset (bool, optional): Disambiguate equidimensional
                candidate orbits using Hasse-poset and slice-label isomorphism.
                Defaults to `True`.
            warn (bool, optional): Emit `MqtoolsWarning` when ambiguity remains
                or when the computed Hasse diagram is incomplete relative to
                the candidate closure posets. Defaults to `True`.

        Returns:
            NilpotentOrbitList: Matching `NilpotentOrbit` entries for
            `algebra`.
        """
        import networkx as nx

        from ..liealgebras.nilpotent_orbits import (
            NilpotentOrbit,
            NilpotentOrbitCatalog,
            NilpotentOrbitList,
        )
        from ..utils import _emit_user_warning

        self._ensure_built()
        target_dim = int(round(2 * float(self.quiver.dim_cb)))
        orbits = NilpotentOrbitCatalog.identify_orbit(algebra, target_dim)
        if len(orbits) <= 1:
            return orbits

        if not check_poset:
            labels = [o.label for o in orbits]
            _emit_user_warning(
                f"HasseDiagram.identify_nilpotent_orbit({algebra!r}, "
                f"check_poset=False) matched {len(orbits)} equidimensional "
                f"nilpotent orbits at dim_C = {target_dim} ({labels}).",
                warn=warn,
                stacklevel=2,
            )
            return orbits

        kp_info = self._kp_transitive_reduction(target_dim)
        if kp_info is None or kp_info[0].number_of_nodes() <= 1:
            labels = [o.label for o in orbits]
            _emit_user_warning(
                f"HasseDiagram.identify_nilpotent_orbit({algebra!r}) matched "
                f"{len(orbits)} equidimensional nilpotent orbits at "
                f"dim_C = {target_dim} ({labels}); the computed KP Hasse "
                "diagram has no non-trivial transitions to disambiguate them.",
                warn=warn,
                stacklevel=2,
            )
            return orbits

        kp_tr, min_rel_dim = kp_info
        candidates: list[NilpotentOrbit] = list(orbits)
        poset_mismatch = False

        # Stage 1: Exact analytic Brylawski/KP slice-labeled DAG match for A_r
        if orbits.algebra.startswith("A"):
            a_matches: list[NilpotentOrbit] = []
            for cand in candidates:
                cand_tr = NilpotentOrbitCatalog.closure_hasse_diagram(
                    orbits.algebra,
                    root_orbit=cand,
                    min_dim=min_rel_dim,
                )
                matcher = nx.isomorphism.DiGraphMatcher(
                    kp_tr,
                    cand_tr,
                    node_match=lambda a, b: a["rel_dim"] == b["dim"],
                    edge_match=lambda a, b: (
                        b.get("slice") is not None
                        and a["kp_sig"] == (b["slice"],)
                    ),
                )
                if matcher.is_isomorphic():
                    a_matches.append(cand)
            if a_matches:
                candidates = a_matches

        # Stage 2: General dim-graded closure poset isomorphism
        # (A..D, G2, F4, E6..E8)
        if not poset_mismatch and len(candidates) > 1:
            b_matches: list[NilpotentOrbit] = []
            for cand in candidates:
                cand_tr = NilpotentOrbitCatalog.closure_hasse_diagram(
                    orbits.algebra,
                    root_orbit=cand,
                    min_dim=min_rel_dim,
                )
                matcher = nx.isomorphism.DiGraphMatcher(
                    kp_tr,
                    cand_tr,
                    node_match=lambda a, b: a["rel_dim"] == b["dim"],
                )
                if matcher.is_isomorphic():
                    b_matches.append(cand)
            if b_matches:
                candidates = b_matches
            else:
                poset_mismatch = True

        if not poset_mismatch and len(candidates) == 1:
            return NilpotentOrbitList(candidates, algebra=orbits.algebra)

        if not poset_mismatch and 1 < len(candidates) < len(orbits):
            narrowed = NilpotentOrbitList(candidates, algebra=orbits.algebra)
            labels = [o.label for o in narrowed]
            _emit_user_warning(
                f"HasseDiagram.identify_nilpotent_orbit({algebra!r}) "
                f"narrowed equidimensional candidates at dim_C = {target_dim} "
                f"to {len(narrowed)} orbits with isomorphic closure posets "
                f"({labels}).",
                warn=warn,
                stacklevel=2,
            )
            return narrowed

        labels = [o.label for o in orbits]
        if poset_mismatch:
            _emit_user_warning(
                f"HasseDiagram.identify_nilpotent_orbit({algebra!r}) matched "
                f"{len(orbits)} equidimensional nilpotent orbits at "
                f"dim_C = {target_dim} ({labels}), and the computed KP Hasse "
                "diagram did not match a complete candidate closure poset.",
                warn=warn,
                stacklevel=2,
            )
        else:
            _emit_user_warning(
                f"HasseDiagram.identify_nilpotent_orbit({algebra!r}) matched "
                f"{len(orbits)} equidimensional nilpotent orbits at "
                f"dim_C = {target_dim} ({labels}) sharing isomorphic closure "
                "posets.",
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

        # 1. Main KP Branch (solid or dual-mode edges)
        solid_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") in ("solid", "both")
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
                    kp_lbls = edge_data.get("kp_types") or edge_data.get(
                        "types", [""]
                    )
                    path_labels.append(kp_lbls[0])
                if path_labels:
                    spines["Main KP Branch"] = path_labels
            except nx.NetworkXUnfeasible:
                # Guard against non-DAG subgraphs when extracting main spine
                longest_trunk = []

        # 2. Paths for each Quotient branch (dashed or dual-mode edges)
        dashed_edges = [
            (u, v, d)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style") in ("dashed", "both")
        ]
        for u, v, d in dashed_edges:
            branch_types = (
                d.get("quotient_types")
                or d.get("types", ["Unknown"])
                or ["Unknown"]
            )

            try:
                try:
                    path_to_u = nx.shortest_path(trunk_dag, main_root, u)
                    root_to_u_labels = []
                    for i in range(len(path_to_u) - 1):
                        e_data = self.graph.get_edge_data(
                            path_to_u[i], path_to_u[i + 1]
                        )
                        kp_lbls = e_data.get("kp_types") or e_data.get(
                            "types", [""]
                        )
                        root_to_u_labels.append(kp_lbls[0])
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    # Node u is reached via an earlier quotient jump, not KP
                    try:
                        path_to_u = nx.shortest_path(self.graph, main_root, u)
                        root_to_u_labels = []
                        for i in range(len(path_to_u) - 1):
                            e_data = self.graph.get_edge_data(
                                path_to_u[i], path_to_u[i + 1]
                            )
                            step_lbls = (
                                e_data.get("kp_types")
                                or e_data.get("quotient_types")
                                or e_data.get("types", [""])
                            )
                            root_to_u_labels.append(step_lbls[0])
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        # Disconnected node u has no path from main_root
                        root_to_u_labels = []

                if v in trunk_dag and trunk_dag.out_degree(v) > 0:
                    kp_reachable = nx.descendants(trunk_dag, v) | {v}
                    tail_dag = trunk_dag.subgraph(kp_reachable)
                    longest_path = nx.dag_longest_path(tail_dag)
                elif self.graph.out_degree(v) == 0:
                    longest_path = [v]
                else:
                    branch_reachable = nx.descendants(self.graph, v) | {v}
                    branch_dag = self.graph.subgraph(branch_reachable)
                    longest_path = nx.dag_longest_path(branch_dag)

                tail_labels = []
                for i in range(len(longest_path) - 1):
                    e_data = self.graph.get_edge_data(
                        longest_path[i], longest_path[i + 1]
                    )
                    t_lbls = (
                        e_data.get("kp_types")
                        or e_data.get("quotient_types")
                        or e_data.get("types", [""])
                    )
                    tail_labels.append(t_lbls[0])

                for branch_name in branch_types:
                    key = f"Quotient Jump: {branch_name} (Q{u} -> Q{v})"
                    spines[key] = root_to_u_labels + [branch_name] + tail_labels
            except nx.NetworkXUnfeasible:
                # Skip spine extraction if cyclic transitions violate DAG order
                continue

        return spines
