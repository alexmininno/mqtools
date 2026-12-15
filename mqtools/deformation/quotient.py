"""Hyper-Kahler quotient subtraction engine for magnetic quivers.

Implements unitary, classical, and orthosymplectic quotient subtractions
governed by external leg and junction matching rules with node rebalancing.
"""

import copy
import math
import re
from collections.abc import Generator
from fractions import Fraction
from typing import Any

import networkx as nx

from ..physics import (
    _compute_gauge_lacing_ratios,
    _get_quiver_hyperedges,
    _unpack_edge_channels,
)
from ..quiver import Quiver, QuiverNode
from ..utils import _emit_user_warning
from .base import (
    BaseDeformer,
    SubtractionMatch,
    SubtractionMatchList,
    _find_match_by_name,
    pack_disjoint_quivers,
)
from .subquiver import SubQuiver


class BaseQuotientSubtraction(BaseDeformer):
    """Base class for evaluating quotient quiver subtractions on moduli space.

    It implements topological matching algorithms---specifically the External
    Leg Rule and the Junction Rule---which govern how singular or
    negative-rank configurations intersect with the parent quiver topology.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
        rebalancing_mode (str, optional): Rebalancing node convention
            (`"unitary"` or `"orthosymplectic"`). Defaults to `"unitary"`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            notices on rebalancing discrepancies. Defaults to `True`.
    """

    def _match_quotient_subgraph(self, template: Quiver) -> Generator[dict]:
        """Yields valid graph mappings obeying External Leg and Junction Rules.

        Subtracting a quotient quiver Q from a parent quiver G requires
        aligning Q along the external topological boundaries of G. Assuming Q
        has a linear topology, we extract leaf nodes n in Q satisfying
        deg(n) <= 1 and trace external legs of G via depth-first search.
        Alignment maps the leaf of Q to a corresponding leaf in G. If the path
        intersects a junction v in G with deg(v) > 2, the Junction Rule
        dictates that the mapped node u in Q carries rank rank(u) <= 2.

        Args:
            template (Quiver): The linear quotient quiver Q acting as the
                subtraction template.

        Yields:
            dict: Valid index mappings from parent nodes to template nodes.
        """
        # 1. Identify leaf nodes of the template
        t_g = template.graph
        t_leaves = [n for n in t_g.nodes() if t_g.degree(n) <= 1]
        if not t_leaves:
            return  # Template is not a valid line/leg structure

        t_start = t_leaves[0]

        # Build the sequence of nodes for the template path
        t_path = [t_start]
        t_visited = {t_start}
        current_t = t_start
        while True:
            neighbors = [
                n for n in t_g.neighbors(current_t) if n not in t_visited
            ]
            if not neighbors:
                break
            current_t = neighbors[0]
            t_path.append(current_t)
            t_visited.add(current_t)

        if len(t_path) != template.n:
            # Quotient subtraction templates must form a linear chain
            return

        # 2. Get external legs of the target quiver
        q_legs = self._find_external_legs()
        q_g = self.quiver.graph
        t_is_os = template.graph_type == "OS" or any(
            n.algebra in ("SO", "USp") for n in template.nodes
        )
        q_is_os = self.quiver.graph_type == "OS" or any(
            not n.is_flavor and n.algebra in ("SO", "USp")
            for n in self.quiver.nodes
        )
        if t_is_os != q_is_os:
            return
        enforce_os = t_is_os or q_is_os

        abs_ratios, _, comps = _compute_gauge_lacing_ratios(self.quiver)
        consistent_nodes = {
            u for comp_nodes, c_ok in comps if c_ok for u in comp_nodes
        }
        hyperedge_nodes = {
            u for he in _get_quiver_hyperedges(self.quiver) for u in he["nodes"]
        }

        t_ranks = [t_g.nodes[tn]["data"].rank for tn in t_path]
        is_classical_staircase = isinstance(
            self, ClassicalQuotientSubtraction
        ) or t_ranks == list(range(1, len(t_ranks) + 1))
        peak_idx = t_ranks.index(max(t_ranks)) if t_ranks else 0

        os_asc_end = 0
        if enforce_os:
            for s_i, tn in enumerate(t_path):
                td = t_g.nodes[tn]["data"]
                exp_alg = "SO" if s_i % 2 == 0 else "USp"
                exp_n = 2 * ((s_i // 2) + 1)
                if td.algebra == exp_alg and exp_n == td.N:
                    os_asc_end = s_i
                else:
                    break

        all_gauge_nodes = {
            u for u, d in q_g.nodes(data=True) if not d["data"].is_flavor
        }

        # DFS to find paths in target matching the template length
        def find_paths(
            quiver: int, path_idx: int, current_mapping: dict, visited: set
        ):
            """Traces parent paths matching template length via DFS.

            Enforces unit-weight simply-laced long-root gauge edges, excludes
            flavor nodes, verifies external-leg rank staircases, checks
            orthosymplectic algebra and parity alignment when applicable, and
            applies the Junction Rule.

            Args:
                quiver (int): Current node index in the parent quiver.
                path_idx (int): Current index along the template path sequence.
                current_mapping (dict): Mapping from parent indices to template
                    indices.
                visited (set): Set of parent nodes already visited to prevent
                    cycles.

            Yields:
                dict: Completed mapping dictionary once sequence reaches full
                    template length.
            """
            q_data = q_g.nodes[quiver]["data"]
            if q_data.is_flavor:
                return

            t_node = t_path[path_idx]
            t_data = t_g.nodes[t_node]["data"]

            has_flavor_nb = any(
                q_g.nodes[nb]["data"].is_flavor for nb in q_g.neighbors(quiver)
            )
            gauge_deg = sum(
                1
                for nb in q_g.neighbors(quiver)
                if nb != quiver and not q_g.nodes[nb]["data"].is_flavor
            )

            if enforce_os:
                if (
                    q_data.algebra != t_data.algebra
                    or q_data.N < t_data.N
                    or (q_data.N - t_data.N) % 2 != 0
                    or has_flavor_nb
                ):
                    return
                if path_idx <= os_asc_end and (
                    q_data.N != t_data.N or q_data.excess_number != 0
                ):
                    return
                if gauge_deg > 2 and path_idx < len(t_path) - 2:
                    return
            else:
                if q_data.algebra != "U":
                    return
                if quiver in consistent_nodes and abs_ratios.get(
                    quiver, Fraction(1, 1)
                ) != Fraction(1, 1):
                    return
                if is_classical_staircase:
                    if q_data.rank != t_data.rank or gauge_deg > 2:
                        return
                    if path_idx < len(t_path) - 1 and (
                        has_flavor_nb or q_data.excess_number != 0
                    ):
                        return
                    if path_idx == len(t_path) - 1:
                        path_nodes = visited | {quiver}
                        rem_gauge = all_gauge_nodes - path_nodes
                        for nb in q_g.neighbors(quiver):
                            if (
                                nb in path_nodes
                                or q_g.nodes[nb]["data"].is_flavor
                            ):
                                continue
                            chans = _unpack_edge_channels(
                                q_g[quiver][nb].get("weight", 1),
                                quiver,
                                nb,
                                False,
                                False,
                            )
                            if chans == [(1, 1, 1)]:
                                continue
                            nb_data = q_g.nodes[nb]["data"]
                            is_cb_remnant = (
                                rem_gauge == {nb}
                                and nb_data.algebra == "U"
                                and nb_data.rank == 1
                                and not q_g.has_edge(nb, nb)
                                and nb not in hyperedge_nodes
                                and len(chans) == 1
                                and chans[0][1] == 1
                                and chans[0][2] == 1
                            )
                            if not is_cb_remnant:
                                return
                else:
                    if path_idx <= peak_idx:
                        if q_data.rank != t_data.rank:
                            return
                        if path_idx < peak_idx and has_flavor_nb:
                            return
                    elif q_data.rank < t_data.rank:
                        return
                    if gauge_deg > 2 and path_idx < len(t_path) - 2:
                        return

            if q_g.has_edge(quiver, quiver) or quiver in hyperedge_nodes:
                return

            next_mapping = current_mapping.copy()
            next_mapping[quiver] = t_node
            if path_idx == len(t_path) - 1:
                yield next_mapping
                return

            next_visited = visited | {quiver}

            # Continue to gauge neighbors along unit-weight simply-laced edges
            for neighbor in q_g.neighbors(quiver):
                if (
                    neighbor not in next_visited
                    and not q_g.nodes[neighbor]["data"].is_flavor
                    and _unpack_edge_channels(
                        q_g[quiver][neighbor].get("weight", 1),
                        quiver,
                        neighbor,
                        False,
                        False,
                    )
                    == [(1, 1, 1)]
                ):
                    yield from find_paths(
                        neighbor,
                        path_idx + 1,
                        next_mapping,
                        next_visited,
                    )

        seen_mappings = []
        for leg in q_legs:
            q_leaf = leg[0]
            # Must map template leaf to target leaf
            for mapping in find_paths(q_leaf, 0, {}, set()):
                # Ensure uniqueness
                if mapping not in seen_mappings:
                    seen_mappings.append(mapping)
                    yield mapping

    def _resolve_quotient_templates(
        self,
        templates: (
            list[tuple[str, Quiver]] | list[str] | str | Quiver | None
        ) = None,
        rank_limit: int = 10,
        algebra: str | list[str] | None = None,
    ) -> list[tuple[str, Quiver]]:
        """Resolve flexible quotient template arguments into pairs.

        Args:
            templates (list[tuple[str, Quiver]] | list[str] | str | Quiver):
                Explicit template pairs, algebra family name(s), a single
                template `Quiver`, or `None` to query default quotient
                templates. Defaults to None.
            rank_limit (int): Maximum template rank when resolving templates
                from `QuotientQuivers`. Defaults to 10.
            algebra (str | list[str] | None): Optional algebra filter when
                `templates` is `None`. Defaults to None.

        Returns:
            list[tuple[str, Quiver]]: Resolved list of
            `(name, template_quiver)` pairs.
        """
        from ..generation.quotients import QuotientQuivers

        is_os = (
            isinstance(self, OrthosymplecticQuotientSubtraction)
            or self.quiver.graph_type == "OS"
            or any(
                not n.is_flavor and n.algebra in ("SO", "USp")
                for n in self.quiver.nodes
            )
        )
        if templates is None:
            alg = algebra
            if alg is None and not is_os:
                if isinstance(self, ClassicalQuotientSubtraction):
                    alg = self.subtraction_type
                else:
                    alg = "SU"
            return QuotientQuivers.get_templates(
                rank_limit=rank_limit, algebra=alg, orthosymplectic=is_os
            )
        if isinstance(templates, Quiver):
            return [("quotient", templates)]
        if isinstance(templates, str):
            os_flag = is_os or templates.strip().upper().endswith("_OS")
            return QuotientQuivers.get_templates(
                rank_limit=rank_limit,
                algebra=templates,
                orthosymplectic=os_flag,
            )
        if (
            isinstance(templates, list)
            and templates
            and isinstance(templates[0], str)
        ):
            return QuotientQuivers.get_templates(
                rank_limit=rank_limit, algebra=templates, orthosymplectic=is_os
            )
        return [
            (str(pair[0]), pair[1])
            for pair in templates
            if isinstance(pair, tuple) and len(pair) == 2
        ]

    def _iter_subtractions(
        self,
        templates: (
            list[tuple[str, Quiver]] | list[str] | str | Quiver | None
        ) = None,
        keep_connected: bool = False,
        *,
        rank_limit: int = 10,
        algebra: str | list[str] | None = None,
        allow_bad_quivers: bool = False,
    ) -> Generator[SubtractionMatch]:
        """Yield valid quotient subtractions as SubtractionMatch items.

        Args:
            templates (list[tuple[str, Quiver]] | list[str] | str | Quiver):
                Quotient quiver templates available for subtraction. Defaults
                to None.
            keep_connected (bool): If True, only retain subtractions that
                preserve connectivity of the parent quiver. Defaults to False.
            rank_limit (int): Maximum template rank when resolving
                `templates`. Defaults to 10.
            algebra (str | list[str] | None): Optional algebra filter when
                `templates` is `None`. Defaults to None.
            allow_bad_quivers (bool): If False, discard matches whose resulting
                branch quiver is classified as `"Bad"`. Defaults to False.

        Yields:
            SubtractionMatch: Quotient subtraction match bundling
            `(name, union_subs, template)`.
        """
        resolved_templates = self._resolve_quotient_templates(
            templates=templates, rank_limit=rank_limit, algebra=algebra
        )
        q_is_os = self.quiver.graph_type == "OS" or any(
            not n.is_flavor and n.algebra in ("SO", "USp")
            for n in self.quiver.nodes
        )
        has_concrete_rebalance = (
            type(self)._rebalance is not BaseQuotientSubtraction._rebalance
        )

        for name, template in resolved_templates:
            q_legs = self._find_external_legs()
            all_mappings = list(self._match_quotient_subgraph(template))
            t_leaves = [
                n
                for n in template.graph.nodes()
                if template.graph.degree(n) <= 1
            ]
            t_start = t_leaves[0] if t_leaves else None

            for leg in q_legs:
                q_leaf = leg[0]
                seen_signatures = set()
                union_subs: list[tuple[SubQuiver, Quiver | None]] = []

                for mapping in all_mappings:
                    if mapping.get(q_leaf) != t_start:
                        continue

                    # Validate ranks / defining dimensions
                    valid_ranks = True
                    signature = []
                    for q_idx, t_idx in mapping.items():
                        q_data = self.quiver.graph.nodes[q_idx]["data"]
                        t_data = template.graph.nodes[t_idx]["data"]
                        if q_data.algebra in ("SO", "USp"):
                            if (
                                q_data.N < t_data.N
                                or (q_data.N - t_data.N) % 2 != 0
                            ):
                                valid_ranks = False
                                break
                            signature.append((q_idx, t_data.N))
                        else:
                            if q_data.rank < t_data.rank:
                                valid_ranks = False
                                break
                            signature.append((q_idx, t_data.rank))

                    if valid_ranks:
                        sig_key = (name, tuple(sorted(signature)))
                        if sig_key in seen_signatures:
                            continue
                        seen_signatures.add(sig_key)

                        indices = list(mapping.keys())
                        subgraph = self.quiver.graph.subgraph(indices).copy()
                        sub = SubQuiver(
                            self.quiver, indices, subgraph, mapping=mapping
                        )
                        if not self._is_physically_valid(sub):
                            continue

                        branch_q: Quiver | None = None
                        if has_concrete_rebalance and (
                            not allow_bad_quivers or keep_connected
                        ):
                            prev_warn = self.warn
                            self.warn = False
                            try:
                                branch_q = self._evaluate_single_branch(
                                    sub,
                                    template,
                                    is_os=q_is_os,
                                    template_name=name,
                                )
                            finally:
                                self.warn = prev_warn
                            if not allow_bad_quivers and (
                                branch_q.classify_quiver() == "Bad"
                                or any(
                                    not nd.is_flavor
                                    and (nd.excess_number or 0) < 0
                                    for nd in branch_q.nodes
                                )
                            ):
                                continue

                        union_subs.append((sub, branch_q))

                if union_subs:
                    subs_only = [s for s, _ in union_subs]
                    if keep_connected:
                        if len(subs_only) > 1:
                            continue
                        s0, b0 = union_subs[0]
                        if b0 is not None:
                            if b0.ncc > 1:
                                continue
                        else:
                            depleted = [
                                q_idx
                                for q_idx, t_idx in s0.mapping.items()
                                if (
                                    self.quiver.graph.nodes[q_idx]["data"].N
                                    - template.graph.nodes[t_idx]["data"].N
                                )
                                <= 0
                            ]
                            parent_g = self.quiver.graph.copy()
                            parent_g.remove_nodes_from(depleted)
                            for he in _get_quiver_hyperedges(self.quiver):
                                if int(he.get("multiplicity", 1)) <= 0:
                                    continue
                                live_he = [
                                    u
                                    for u in he.get("nodes", ())
                                    if u in parent_g
                                ]
                                for idx_a in range(len(live_he)):
                                    for idx_b in range(idx_a + 1, len(live_he)):
                                        parent_g.add_edge(
                                            live_he[idx_a], live_he[idx_b]
                                        )
                            if (
                                parent_g.number_of_nodes() > 0
                                and not nx.is_connected(parent_g)
                            ):
                                continue
                    yield SubtractionMatch(
                        (name, subs_only, template),
                        mode="quotient",
                        deformer=self,
                    )

    def find_subtractions(
        self,
        templates: (
            list[tuple[str, Quiver]] | list[str] | str | Quiver | None
        ) = None,
        keep_connected: bool = False,
        *,
        rank_limit: int = 10,
        algebra: str | list[str] | None = None,
        allow_bad_quivers: bool = False,
    ) -> SubtractionMatchList:
        """Return valid quotient quiver subtractions on the parent quiver.

        If a subtraction extends past a junction, multiple alignments may
        exist. The Union Rule dictates that these are grouped together as a
        list of `SubQuiver` branches. Each element of the returned list is a
        `SubtractionMatch` that unpacks as `(name, union_subs, template)` and
        exposes `.name`, `.nodes`, `.mapping`, `.template`, `.mode`, and
        `.apply()`.

        Args:
            templates (list[tuple[str, Quiver]] | list[str] | str | Quiver):
                Quotient quiver templates available for subtraction. If `None`,
                automatically resolves templates from
                `QuotientQuivers.get_templates` matching this engine.
            keep_connected (bool): If True, only retain subtractions that keep
                the resulting quiver connected. Defaults to False.
            rank_limit (int): Maximum template rank when `templates` is `None`
                or a family string. Defaults to 10.
            algebra (str | list[str] | None): Optional algebra filter when
                `templates` is `None`. Defaults to None.
            allow_bad_quivers (bool): If False, discard matches whose resulting
                branch quiver is classified as `"Bad"`. Defaults to False.

        Returns:
            SubtractionMatchList: List of valid `SubtractionMatch` instances.
        """
        return SubtractionMatchList(
            self._iter_subtractions(
                templates=templates,
                keep_connected=keep_connected,
                rank_limit=rank_limit,
                algebra=algebra,
                allow_bad_quivers=allow_bad_quivers,
            )
        )

    def _rebalance(
        self,
        quiver: Quiver,
        remaining_nodes: list[int],
        original_excess: dict,
        *,
        subtracted_nodes: set[int] | None = None,
        pre_ratios: dict[int, Fraction] | None = None,
        template_name: str | None = None,
    ) -> None:
        """Hook defining gauge node rebalancing post-subtraction.

        Subtracting a quotient subgraph leaves remaining nodes N subset G with
        an excess deficit. We rebalance the quiver to restore the original
        excess configuration E for non-flavor nodes. Subclasses override this
        method to inject appropriate gauge nodes (e.g. U(1) or C_1) and add
        edges to absorb the deficit.

        Args:
            quiver (Quiver): The intermediate quiver object post-rank
                subtraction.
            remaining_nodes (list[int]): Integer indices of surviving
                non-flavor gauge nodes.
            original_excess (dict): Mapping from gauge node index to initial
                topological excess before subtraction.
            subtracted_nodes (set[int] | None, optional): Indices of parent
                gauge nodes participating in the subtracted template. Defaults
                to `None`.
            pre_ratios (dict[int, Fraction] | None, optional): Pre-subtraction
                root-length ratios from `_compute_gauge_lacing_ratios`.
                Defaults to `None`.
            template_name (str | None, optional): Optional explicit quotient
                template label used by subclasses to infer rebalancing mode.
                Defaults to `None`.

        Raises:
            NotImplementedError: Always raised in the abstract base class.
        """
        raise NotImplementedError("Subclasses must implement _rebalance.")

    def _evaluate_single_branch(
        self,
        sub: SubQuiver,
        template: Quiver,
        *,
        is_os: bool,
        template_name: str | None = None,
    ) -> Quiver:
        """Evaluate a single quotient branch subquiver into a child `Quiver`.

        Args:
            sub (SubQuiver): Matched subquiver carrying `.mapping`.
            template (Quiver): Quotient template quiver.
            is_os (bool): Whether the parent quiver is orthosymplectic.
            template_name (str | None, optional): Optional quotient template
                label forwarded to `_rebalance`. Defaults to `None`.

        Returns:
            Quiver: Rebalanced child quiver for this single cone branch.

        Raises:
            ValueError: If `sub` does not carry a node mapping.
        """
        if getattr(sub, "mapping", None) is None:
            raise ValueError(
                "SubQuiver must have mapping. Use find_subtractions."
            )

        if not isinstance(template, Quiver):
            raise TypeError(
                f"Expected template Quiver, got {type(template).__name__}."
            )
        sub_map = dict(sub.mapping)
        if not sub_map:
            raise ValueError(
                "Quotient subtraction node mapping cannot be empty."
            )
        if len(set(sub_map.values())) != len(sub_map):
            raise ValueError(
                "Quotient subtraction node mapping must be injective on "
                "template nodes."
            )
        for q_idx, t_idx in sub_map.items():
            if q_idx not in self.quiver.graph:
                raise ValueError(
                    f"Node index {q_idx} not found in parent quiver."
                )
            if t_idx not in template.graph:
                raise ValueError(
                    f"Template node index {t_idx} not found in template quiver."
                )
            if self.quiver.graph.has_edge(q_idx, q_idx):
                raise ValueError(
                    f"Quotient subtraction cannot act on node {q_idx} "
                    "carrying a self-loop."
                )
            q_check = self.quiver.graph.nodes[q_idx]["data"]
            t_check = template.graph.nodes[t_idx]["data"]
            if q_check.is_flavor or t_check.is_flavor:
                raise ValueError(
                    f"Quotient subtraction cannot act on flavor node {q_idx}."
                )
            if q_check.algebra != t_check.algebra:
                raise ValueError(
                    f"Algebra mismatch at node {q_idx}: parent "
                    f"{q_check.algebra!r} vs template {t_check.algebra!r}."
                )
            if q_check.algebra in ("SO", "USp"):
                if q_check.N < t_check.N:
                    raise ValueError(
                        f"Insufficient defining dimension at node {q_idx}: "
                        f"{q_check.label} < {t_check.label}."
                    )
            elif q_check.rank < t_check.rank:
                raise ValueError(
                    f"Insufficient rank at node {q_idx}: "
                    f"{q_check.label} < {t_check.label}."
                )
        if self._nodes_touch_hyperedge(self.quiver, sub_map.keys()):
            raise ValueError(
                "Quotient subtraction cannot act on nodes incident to an "
                "active multi-node hyperedge."
            )

        if is_os:
            result = copy.deepcopy(self.quiver)
        elif any(n.is_flavor for n in self.quiver.nodes):
            gauge_map: dict[int, int] = {}
            g_cnt = 0
            for idx, nd in enumerate(self.quiver.nodes):
                if not nd.is_flavor:
                    gauge_map[idx] = g_cnt
                    g_cnt += 1
            result = self.quiver.unframe()
            sub_map = {gauge_map[q_i]: t_i for q_i, t_i in sub_map.items()}
        else:
            result = copy.deepcopy(self.quiver)

        pre_ratios, _, pre_comps = _compute_gauge_lacing_ratios(result)
        eff_ratios = {
            u: pre_ratios[u]
            for comp_nodes, c_ok in pre_comps
            if c_ok
            for u in comp_nodes
        } or None

        # Rank / Defining-Dimension Subtraction
        for q_idx, t_idx in sub_map.items():
            q_node = result.graph.nodes[q_idx]["data"]
            t_node = template.graph.nodes[t_idx]["data"]
            if q_node.algebra in ("SO", "USp"):
                new_n = q_node.N - t_node.N
                if new_n == 0:
                    q_node.global_form = None
                    q_node.discrete_theta = None
                elif new_n == 1:
                    if q_node.global_form in ("Spin", "Pin+", "Pin-"):
                        q_node.global_form = {
                            "Spin": None,
                            "Pin+": "O+",
                            "Pin-": "O-",
                        }[q_node.global_form]
                    if q_node.global_form is None:
                        q_node.discrete_theta = None
                q_node.N = new_n
            else:
                q_node.rank -= t_node.rank

        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
        ]

        original_excess = {
            i: result.graph.nodes[i]["data"].excess_number
            for i in remaining_nodes
        }

        # Recompute excess post rank reduction
        result.compute_excess()

        self._rebalance(
            result,
            remaining_nodes,
            original_excess,
            subtracted_nodes=set(sub_map.keys()),
            pre_ratios=eff_ratios,
            template_name=template_name,
        )

        result.drop_zeros()
        if (
            result.n == 1
            and result.graph.number_of_edges() == 0
            and not result.hyperedges
            and not result.nodes[0].is_flavor
            and result.nodes[0].algebra == "U"
            and result.nodes[0].N == 1
        ):
            result.graph.remove_node(next(iter(result.graph.nodes())))
        result.compute_excess()
        result.compute_connection()
        return result

    def apply_branches(
        self,
        subquiver: (
            list[SubQuiver]
            | SubQuiver
            | Quiver
            | SubtractionMatch
            | dict[int, int]
            | str
            | int
        ),
        template: Quiver | None = None,
        *,
        mapping: dict[int, int] | None = None,
        rank_limit: int = 10,
        keep_connected: bool = False,
    ) -> list[Quiver]:
        """Evaluate a quotient subtraction and return individual cone branches.

        Args:
            subquiver (Any): Target quotient subtraction specification.
            template (Quiver | None, optional): Quotient template quiver when
                `subquiver` is a `SubQuiver` (list) or mapping `dict`.
                Defaults to `None`.
            mapping (dict[int, int] | None, optional): Explicit node mapping
                when `subquiver` is a standalone template `Quiver`. Defaults
                to `None`.
            rank_limit (int): Maximum template rank when resolving `subquiver`
                by `str` or `int`. Defaults to 10.
            keep_connected (bool): Connectivity filter when resolving
                `subquiver` by `str` or `int`. Defaults to False.

        Returns:
            list[Quiver]: List of connected cone `Quiver` instances.

        Raises:
            ValueError: If required template/mapping information is missing or
                no valid quotient subtraction matches.
        """
        matched_name: str | None = None
        if isinstance(subquiver, SubtractionMatch):
            template = subquiver.template
            sub_list = subquiver.subquivers
            matched_name = subquiver.name
        elif isinstance(subquiver, int) and not isinstance(subquiver, bool):
            matches = self.find_subtractions(
                keep_connected=keep_connected, rank_limit=rank_limit
            )
            return self.apply_branches(matches[subquiver])
        elif isinstance(subquiver, str):
            matches = self.find_subtractions(
                keep_connected=keep_connected, rank_limit=rank_limit
            )
            try:
                matched = _find_match_by_name(matches, subquiver)
            except ValueError:
                targeted = self.find_subtractions(
                    templates=subquiver,
                    keep_connected=keep_connected,
                    rank_limit=rank_limit,
                )
                matched = _find_match_by_name(targeted, subquiver)
            return self.apply_branches(matched)
        elif isinstance(subquiver, dict):
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a mapping "
                    "dictionary."
                )
            indices = list(subquiver.keys())
            subgraph = self.quiver.graph.subgraph(indices).copy()
            sub_list = [
                SubQuiver(self.quiver, indices, subgraph, mapping=subquiver)
            ]
        elif isinstance(subquiver, SubQuiver):
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a "
                    "SubQuiver."
                )
            sub_list = [subquiver]
        elif isinstance(subquiver, Quiver):
            template = subquiver
            if mapping is not None:
                indices = list(mapping.keys())
                subgraph = self.quiver.graph.subgraph(indices).copy()
                sub_list = [
                    SubQuiver(self.quiver, indices, subgraph, mapping=mapping)
                ]
            else:
                matches = self.find_subtractions(
                    templates=subquiver,
                    keep_connected=keep_connected,
                    rank_limit=rank_limit,
                )
                if not matches:
                    raise ValueError(
                        "No valid quotient subtraction found for the "
                        "provided template Quiver."
                    )
                return self.apply_branches(matches[0])
        else:
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a list "
                    "of SubQuivers."
                )
            sub_list = list(subquiver)

        is_os = self.quiver.graph_type == "OS" or any(
            not n.is_flavor and n.algebra in ("SO", "USp")
            for n in self.quiver.nodes
        )
        return [
            self._evaluate_single_branch(
                sub, template, is_os=is_os, template_name=matched_name
            )
            for sub in sub_list
        ]

    def apply_subtraction(
        self,
        subquiver: (
            list[SubQuiver]
            | SubQuiver
            | Quiver
            | SubtractionMatch
            | dict[int, int]
            | str
            | int
        ),
        template: Quiver | None = None,
        *,
        mapping: dict[int, int] | None = None,
        rank_limit: int = 10,
        keep_connected: bool = False,
        return_all: bool = False,
    ) -> Quiver | list[Quiver]:
        """Apply subtraction to all subquivers in the union.

        Returns the disjoint union of the resulting quivers, representing the
        union of the moduli spaces (or `list[Quiver]` of individual cones when
        `return_all=True`; `apply_branches` or `match.branches()` also return
        the individual cones).

        Args:
            subquiver (list[SubQuiver] | SubQuiver | Quiver | SubtractionMatch):
                Target quotient subtraction specification:
                - `SubtractionMatch`: applied directly.
                - `str`: quotient group/algebra name (e.g. `"SU(2)"`,
                  `"USp(4)"`), automatically matched against
                  `find_subtractions`.
                - `int`: 0-based index into `find_subtractions`.
                - `Quiver`: standalone quotient template quiver matched
                  against `find_subtractions` (or applied directly when
                  `mapping` is supplied).
                - `dict[int, int]`: explicit node map `{q_idx: t_idx}` paired
                  with `template`.
                - `SubQuiver` or `list[SubQuiver]`: matched subquiver
                  branch(es) paired with `template`.
            template (Quiver | None, optional): The quotient template quiver
                to subtract when `subquiver` is a `SubQuiver` (list) or
                mapping `dict`. Defaults to `None`.
            mapping (dict[int, int] | None, optional): Explicit node mapping
                `{q_idx: t_idx}` when `subquiver` is a standalone `Quiver`
                template. Defaults to `None`.
            rank_limit (int): Maximum template rank when resolving `subquiver`
                by `str` or `int`. Defaults to 10.
            keep_connected (bool): Connectivity filter when resolving
                `subquiver` by `str` or `int`. Defaults to False.
            return_all (bool): If `True`, return `list[Quiver]` of individual
                cone quivers instead of packing multiple cones into a disjoint
                union. Defaults to False.

        Returns:
            Quiver | list[Quiver]: Disjoint union of the subtracted quivers, or
            `list[Quiver]` when `return_all=True`.

        Raises:
            ValueError: If `template` is omitted when applying a raw mapping
                or `SubQuiver`, if a `SubQuiver` lacks a node mapping, or if a
                string or template `subquiver` matches no valid subtraction.
        """
        result_quivers = self.apply_branches(
            subquiver,
            template=template,
            mapping=mapping,
            rank_limit=rank_limit,
            keep_connected=keep_connected,
        )

        if return_all:
            return list(result_quivers)
        return pack_disjoint_quivers(result_quivers)


class UnitaryQuotientSubtraction(BaseQuotientSubtraction):
    """Implements SU(n) quotient quiver subtraction.

    To rebalance the configuration, the algorithm connects a single long-root
    U(1) gauge node to restore the original excess configuration of the
    surviving nodes.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
        rebalancing_mode (str, optional): Rebalancing node convention
            (`"unitary"` or `"orthosymplectic"`). Defaults to `"unitary"`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            notices on rebalancing discrepancies. Defaults to `True`.
    """

    def _rebalance(
        self,
        quiver: Quiver,
        remaining_nodes: list[int],
        original_excess: dict,
        *,
        subtracted_nodes: set[int] | None = None,
        pre_ratios: dict[int, Fraction] | None = None,
        template_name: str | None = None,
    ) -> None:
        """Rebalance a unitary quiver by attaching a long-root U(1) gauge node.

        Args:
            quiver (Quiver): Intermediate unframed quiver after rank
                subtraction.
            remaining_nodes (list[int]): Indices of surviving non-flavor gauge
                nodes.
            original_excess (dict): Mapping from surviving node index to its
                pre-subtraction topological excess.
            subtracted_nodes (set[int] | None, optional): Subtracted parent
                node indices (unused for `SU(n)`). Defaults to `None`.
            pre_ratios (dict[int, Fraction] | None, optional): Pre-subtraction
                root-length ratios. Defaults to `None`.
            template_name (str | None, optional): Optional explicit quotient
                template label (unused for `SU(n)`). Defaults to `None`.
        """
        _ = (subtracted_nodes, template_name)
        live_remaining = [
            i for i in remaining_nodes if quiver.graph.nodes[i]["data"].N > 0
        ]
        quiver.compute_excess()
        diffs = {
            i: int(
                original_excess[i] - quiver.graph.nodes[i]["data"].excess_number
            )
            for i in live_remaining
        }
        if not any(d > 0 for d in diffs.values()):
            return

        u1_idx = quiver.n
        u1_node = QuiverNode(rank=1, is_rebalancing=True)
        quiver.graph.add_node(u1_idx, data=u1_node)

        for i in live_remaining:
            diff = diffs[i]
            if diff > 0:
                r_i = (
                    pre_ratios[i]
                    if (pre_ratios is not None and i in pre_ratios)
                    else Fraction(1, 1)
                )
                k_i = int(r_i) if r_i.denominator == 1 and r_i > 1 else 1
                edge_w: Any = diff if k_i == 1 else (diff, 1, k_i)
                quiver.add_edge(i, u1_idx, edge_w)


class ClassicalQuotientSubtraction(BaseQuotientSubtraction):
    """Implements classical quotient quiver subtractions.

    Supports USp(2n), SO(2n), and SO(2n+1) configurations. For USp
    subtractions, the junction gauge node U(j) splits into U(ceil(j/2)) and
    U(floor(j/2)), preserving all incident edges. For SO subtractions, the
    non-simply-laced lace factor on edges incident to the surviving junction
    node doubles, identifying the junction as a long root.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
        target_graph_type (str | None, optional): The algebraic type of the
            resulting graph (defaults to `"D"` for `"USp"` and `"C"` for
            `"SO"`).
        subtraction_type (str, optional): Classical family subtracted (`"SO"`
            or `"USp"`). Defaults to `"SO"`.
    """

    @staticmethod
    def _canonicalize_subtraction_type(subtraction_type: str) -> str:
        """Canonicalize a classical quotient family token to `'SO'` or `'USp'`.

        Args:
            subtraction_type (str): Classical family or group token (`"SO"`,
                `"B"`, `"D"`, `"SO(4)"`, `"USp"`, `"Sp"`, `"C"`, `"USp(4)"`).

        Returns:
            str: Canonical `"SO"` or `"USp"` identifier.

        Raises:
            ValueError: If `subtraction_type` is not a valid classical `SO` or
                `USp` quotient family specification.
        """
        if (
            not isinstance(subtraction_type, str)
            or not subtraction_type.strip()
        ):
            raise ValueError(
                f"Invalid classical subtraction_type {subtraction_type!r}; "
                "expected 'SO' or 'USp'."
            )
        u = subtraction_type.strip().upper()
        if (
            u in ("USP", "SP", "C", "USP(2N)", "SP(2N)")
            or re.match(r"^(?:USP|SP)\s*\(\s*\d+\s*\)$", u)
            or re.match(r"^C_?\d+$", u)
        ):
            return "USp"
        if (
            u in ("SO", "B", "D", "SO(2N)", "SO(2N+1)", "SO_EVEN", "SO_ODD")
            or re.match(r"^SO\s*\(\s*\d+\s*\)$", u)
            or re.match(r"^[BD]_?\d+$", u)
        ):
            return "SO"
        raise ValueError(
            f"Unsupported classical subtraction_type {subtraction_type!r}; "
            "expected 'SO' or 'USp'."
        )

    def __init__(
        self,
        quiver: Quiver,
        target_graph_type: str | None = None,
        subtraction_type: str = "SO",
    ):
        """Initializes the classical quotient quiver subtraction engine.

        Args:
            quiver (Quiver): The parent quiver subject to quotient subtraction.
            target_graph_type (str | None): The Cartan classification of the
                folded quiver (e.g., `"C"`, `"D"`). Defaults to `"D"` when
                `subtraction_type == "USp"` (splitting a junction node into a
                D-type fork) and `"C"` otherwise (folding an `SO` junction onto
                a long root).
            subtraction_type (str): Classical family subtracted (`"SO"` or
                `"USp"`). Defaults to `"SO"`.
        """
        super().__init__(quiver)
        canon_type = self._canonicalize_subtraction_type(subtraction_type)
        self._explicit_target_graph_type = target_graph_type
        if target_graph_type is None:
            target_graph_type = "D" if canon_type == "USp" else "C"
        self.target_graph_type = target_graph_type
        self.subtraction_type = canon_type

    def _rebalance(
        self,
        quiver: Quiver,
        remaining_nodes: list[int],
        original_excess: dict,
        *,
        subtracted_nodes: set[int] | None = None,
        pre_ratios: dict[int, Fraction] | None = None,
        template_name: str | None = None,
    ) -> None:
        """Rebalance a classical quotient subtraction via splitting or folding.

        For USp subtractions, splits the junction node U(j) into U(ceil(j/2))
        and U(floor(j/2)). For SO subtractions, doubles the non-simply-laced
        lace factor oriented away from the surviving junction node (identifying
        the junction as a long root).

        Args:
            quiver (Quiver): Intermediate unframed quiver after rank
                subtraction.
            remaining_nodes (list[int]): Indices of surviving non-flavor gauge
                nodes.
            original_excess (dict): Mapping from surviving node index to its
                pre-subtraction topological excess.
            subtracted_nodes (set[int] | None, optional): Subtracted parent
                node indices. Defaults to `None`.
            pre_ratios (dict[int, Fraction] | None, optional): Pre-subtraction
                root-length ratios. Defaults to `None`.
            template_name (str | None, optional): Optional explicit quotient
                template label used to infer `"USp"` vs `"SO"` rebalancing.
                Defaults to `None`.
        """
        _ = (subtracted_nodes, pre_ratios)
        eff_type = self.subtraction_type
        if isinstance(template_name, str) and template_name.strip():
            fam = Quiver._classify_quotient_token(template_name)
            if fam in ("USp", "SO"):
                eff_type = fam
        if self._explicit_target_graph_type is not None:
            quiver.graph_type = self._explicit_target_graph_type
        else:
            quiver.graph_type = "D" if eff_type == "USp" else "C"
        live_remaining = [
            i for i in remaining_nodes if quiver.graph.nodes[i]["data"].N > 0
        ]

        if eff_type == "USp":
            junctions = [
                i
                for i in live_remaining
                if quiver.graph.nodes[i]["data"].excess_number
                < original_excess[i]
            ]
            if not junctions:
                return
            j_node_idx = junctions[0]
            j_node_data = quiver.graph.nodes[j_node_idx]["data"]
            j_rank = j_node_data.rank

            rank_1 = math.ceil(j_rank / 2)
            rank_2 = math.floor(j_rank / 2)
            j_node_data.rank = rank_1

            if rank_2 > 0:
                new_idx = quiver.n
                new_node_data = QuiverNode(rank=rank_2)
                new_node_data.is_flavor = j_node_data.is_flavor
                quiver.graph.add_node(new_idx, data=new_node_data)

                for neighbor in list(quiver.graph.neighbors(j_node_idx)):
                    nb_data = quiver.graph.nodes[neighbor]["data"]
                    if not nb_data.is_flavor and nb_data.N <= 0:
                        continue
                    weight = quiver.graph[j_node_idx][neighbor].get("weight", 1)
                    if neighbor == j_node_idx:
                        quiver.add_edge(new_idx, new_idx, weight)
                        continue
                    chans = _unpack_edge_channels(
                        weight,
                        j_node_idx,
                        neighbor,
                        j_node_data.is_flavor,
                        nb_data.is_flavor,
                    )
                    if len(chans) == 1:
                        m_e, q_j, q_nb = chans[0]
                        new_w: Any = (
                            m_e
                            if (q_j == 1 and q_nb == 1)
                            else (m_e, q_j, q_nb)
                        )
                    else:
                        new_w = tuple(chans)
                    quiver.add_edge(new_idx, neighbor, new_w)

        elif eff_type == "SO":
            junctions = [
                i
                for i in live_remaining
                if quiver.graph.nodes[i]["data"].excess_number
                < original_excess[i]
            ]
            if not junctions:
                return
            j_node_idx = junctions[0]
            j_is_fl = quiver.graph.nodes[j_node_idx]["data"].is_flavor

            for neighbor in list(quiver.graph.neighbors(j_node_idx)):
                if neighbor == j_node_idx:
                    continue
                nb_data = quiver.graph.nodes[neighbor]["data"]
                if not nb_data.is_flavor and nb_data.N <= 0:
                    continue
                weight = quiver.graph[j_node_idx][neighbor].get("weight", 1)
                chans = _unpack_edge_channels(
                    weight, j_node_idx, neighbor, j_is_fl, nb_data.is_flavor
                )
                doubled = []
                for m_e, q_j, q_nb in chans:
                    raw_qj = 2 * abs(q_j)
                    raw_qnb = abs(q_nb)
                    g_ch = math.gcd(raw_qj, raw_qnb)
                    doubled.append((m_e, raw_qj // g_ch, raw_qnb // g_ch))
                if len(doubled) == 1:
                    m0, qj0, qnb0 = doubled[0]
                    new_w_so: Any = (
                        m0 if (qj0 == 1 and qnb0 == 1) else (m0, qj0, qnb0)
                    )
                else:
                    new_w_so = tuple(doubled)
                quiver.graph.remove_edge(j_node_idx, neighbor)
                quiver.add_edge(j_node_idx, neighbor, new_w_so)


class OrthosymplecticQuotientSubtraction(BaseQuotientSubtraction):
    """Implements quotient quiver subtraction for orthosymplectic theories.

    To rebalance the configuration and preserve the alternating algebra,
    the engine connects a C_1 (i.e., USp(2)) gauge node to unsubtracted
    surviving gauge nodes (`weight = diff` in half-hypermultiplets on
    surviving `SO` and even-deficit `USp` nodes, rounding odd `diff` on `USp`
    spectators up to `diff + 1` with an `MqtoolsWarning`).

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
        rebalancing_mode (str, optional): Rebalancing node convention
            (`"unitary"` or `"orthosymplectic"`). Defaults to `"unitary"`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            notices on odd-deficit `USp(2)` rebalancing. Defaults to `True`.
    """

    def _rebalance(
        self,
        quiver: Quiver,
        remaining_nodes: list[int],
        original_excess: dict,
        *,
        subtracted_nodes: set[int] | None = None,
        pre_ratios: dict[int, Fraction] | None = None,
        template_name: str | None = None,
    ) -> None:
        """Rebalance an orthosymplectic quiver by attaching a C_1 gauge node.

        Args:
            quiver (Quiver): Intermediate quiver after rank subtraction.
            remaining_nodes (list[int]): Indices of surviving non-flavor gauge
                nodes.
            original_excess (dict): Mapping from surviving node index to its
                pre-subtraction topological excess.
            subtracted_nodes (set[int] | None, optional): Indices of parent
                gauge nodes participating in the subtracted template. Defaults
                to `None`.
            pre_ratios (dict[int, Fraction] | None, optional): Pre-subtraction
                root-length ratios (unused for OS). Defaults to `None`.
            template_name (str | None, optional): Optional explicit quotient
                template label (unused for OS). Defaults to `None`.
        """
        _ = (pre_ratios, template_name)
        quiver.graph_type = "OS"
        sub_set = subtracted_nodes or set()
        quiver.compute_excess()

        live_unsubtracted = [
            i
            for i in remaining_nodes
            if i not in sub_set and quiver.graph.nodes[i]["data"].N > 0
        ]
        diffs = {
            i: int(
                original_excess[i] - quiver.graph.nodes[i]["data"].excess_number
            )
            for i in live_unsubtracted
        }
        if not any(d > 0 for d in diffs.values()):
            return

        c1_idx = quiver.n
        c1_node = QuiverNode(rank=1, algebra="USp", is_rebalancing=True)
        quiver.graph.add_node(c1_idx, data=c1_node)

        for i in live_unsubtracted:
            diff = diffs[i]
            if diff > 0:
                i_alg = quiver.graph.nodes[i]["data"].algebra
                edge_w = diff
                if i_alg == "USp" and diff % 2 != 0:
                    edge_w = diff + 1
                    _emit_user_warning(
                        f"Orthosymplectic USp(2) rebalancing found an odd "
                        f"half-hypermultiplet deficit diff={diff} on "
                        f"surviving USp node {i}; rounding weight up to "
                        f"{edge_w} to form an integer full hypermultiplet.",
                        warn=self.warn,
                    )
                quiver.add_edge(i, c1_idx, edge_w)
