"""Hyper-Kahler quotient subtraction engine for magnetic quivers.

Implements unitary, classical, and orthosymplectic quotient subtractions
governed by external leg and junction matching rules with node rebalancing.
"""

import copy
from collections.abc import Generator

import networkx as nx

from ..quiver import Quiver, QuiverNode
from .base import (
    BaseDeformer,
    SubtractionMatch,
    SubtractionMatchList,
    _find_match_by_name,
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
        enforce_os = t_is_os or q_is_os

        # DFS to find paths in target matching the template length
        def find_paths(
            quiver: int, path_idx: int, current_mapping: dict, visited: set
        ):
            """Traces parent paths matching template length via DFS.

            Enforces unit-weight simply-laced gauge edges, excludes flavor
            nodes, checks orthosymplectic algebra and parity alignment when
            applicable, and applies the Junction Rule (`rank(t) <= 2` whenever
            `deg_gauge(q) > 2`).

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

            if enforce_os and (
                q_data.algebra != t_data.algebra
                or q_data.N < t_data.N
                or (q_data.N - t_data.N) % 2 != 0
            ):
                return

            gauge_deg = sum(
                1
                for nb in q_g.neighbors(quiver)
                if not q_g.nodes[nb]["data"].is_flavor
            )
            if gauge_deg > 2 and t_data.rank > 2:
                return

            next_mapping = current_mapping.copy()
            next_mapping[quiver] = t_node
            if path_idx == len(t_path) - 1:
                yield next_mapping
                return

            next_visited = visited | {quiver}

            # Continue to gauge neighbors along unit-weight edges
            for neighbor in q_g.neighbors(quiver):
                if (
                    neighbor not in next_visited
                    and not q_g.nodes[neighbor]["data"].is_flavor
                    and q_g[quiver][neighbor].get("weight", 1) == 1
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
        return list(templates)  # type: ignore[arg-type]

    def _iter_subtractions(
        self,
        templates: (
            list[tuple[str, Quiver]] | list[str] | str | Quiver | None
        ) = None,
        keep_connected: bool = False,
        *,
        rank_limit: int = 10,
        algebra: str | list[str] | None = None,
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

        Yields:
            SubtractionMatch: Quotient subtraction match bundling
            `(name, union_subs, template)`.
        """
        resolved_templates = self._resolve_quotient_templates(
            templates=templates, rank_limit=rank_limit, algebra=algebra
        )
        seen_signatures = set()

        for name, template in resolved_templates:
            q_legs = self._find_external_legs()

            for leg in q_legs:
                q_leaf = leg[0]

                # Collect all valid subquivers starting from this leaf
                union_subs = []

                for mapping in self._match_quotient_subgraph(template):
                    # Only collect mappings starting from this specific leaf
                    # (Though _match_quotient_subgraph yields all, we filter
                    # here by leaf)
                    # The mapping maps q_idx -> t_idx. We know t_path[0] maps
                    # to q_leaf.
                    t_leaves = [
                        n
                        for n in template.graph.nodes()
                        if template.graph.degree(n) <= 1
                    ]
                    t_start = t_leaves[0] if t_leaves else None
                    if mapping.get(q_leaf) != t_start:
                        continue

                    # Validate ranks
                    valid_ranks = True
                    signature = []
                    for q_idx, t_idx in mapping.items():
                        q_data = self.quiver.graph.nodes[q_idx]["data"]
                        t_data = template.graph.nodes[t_idx]["data"]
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

                        # Connectivity check
                        if keep_connected:
                            parent_g = self.quiver.graph.copy()
                            parent_g.remove_nodes_from(sub.node_indices)
                            if (
                                parent_g.number_of_nodes() > 0
                                and not nx.is_connected(parent_g)
                            ):
                                continue

                        union_subs.append(sub)

                if union_subs:
                    yield SubtractionMatch(
                        (name, union_subs, template),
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

        Returns:
            SubtractionMatchList: List of valid `SubtractionMatch` instances.
        """
        return SubtractionMatchList(
            self._iter_subtractions(
                templates=templates,
                keep_connected=keep_connected,
                rank_limit=rank_limit,
                algebra=algebra,
            )
        )

    def _rebalance(
        self, quiver: Quiver, remaining_nodes: list[int], original_excess: dict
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

        Raises:
            NotImplementedError: Always raised in the abstract base class.
        """
        raise NotImplementedError("Subclasses must implement _rebalance.")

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
    ) -> Quiver:
        """Apply subtraction to all subquivers in the union.

        Returns the disjoint union of the resulting quivers, representing the
        union of the moduli spaces.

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

        Returns:
            Quiver: Disjoint union of the subtracted quivers.

        Raises:
            ValueError: If `template` is omitted when applying a raw mapping
                or `SubQuiver`, if a `SubQuiver` lacks a node mapping, or if a
                string or template `subquiver` matches no valid subtraction.
        """
        if isinstance(subquiver, SubtractionMatch):
            template = subquiver.template
            sub_list = subquiver.subquivers
        elif isinstance(subquiver, int) and not isinstance(subquiver, bool):
            matches = self.find_subtractions(
                keep_connected=keep_connected, rank_limit=rank_limit
            )
            return self.apply_subtraction(matches[subquiver])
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
            return self.apply_subtraction(matched)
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
                return self.apply_subtraction(matches[0])
        else:
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a list "
                    "of SubQuivers."
                )
            sub_list = list(subquiver)

        result_quivers = []
        is_os = self.quiver.graph_type == "OS" or any(
            not n.is_flavor and n.algebra in ("SO", "USp")
            for n in self.quiver.nodes
        )

        for sub in sub_list:
            if getattr(sub, "mapping", None) is None:
                raise ValueError(
                    "SubQuiver must have mapping. Use find_subtractions."
                )

            sub_map = dict(sub.mapping)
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

            # Rank Subtraction
            for q_idx, t_idx in sub_map.items():
                t_rank = template.graph.nodes[t_idx]["data"].rank
                result.graph.nodes[q_idx]["data"].rank -= t_rank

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

            self._rebalance(result, remaining_nodes, original_excess)

            result.compute_excess()
            result.compute_connection()
            result.drop_zeros()

            result_quivers.append(result)

        # Combine all result quivers into a single disjoint union Quiver
        if len(result_quivers) == 1:
            return result_quivers[0]

        combined_graph = result_quivers[0].graph.copy()
        for i in range(1, len(result_quivers)):
            combined_graph = nx.disjoint_union(
                combined_graph, result_quivers[i].graph
            )

        # Rebuild nodes and edges from the combined networkx graph
        nodes = []
        edges = []
        for _n, data in combined_graph.nodes(data=True):
            nodes.append(copy.deepcopy(data["data"]))

        for u, v, data in combined_graph.edges(data=True):
            edges.append((u, v, data.get("weight", 1)))

        final_quiver = self.quiver.__class__(
            nodes, edges, graph_type=result_quivers[0].graph_type
        )
        return final_quiver


class UnitaryQuotientSubtraction(BaseQuotientSubtraction):
    """Implements SU(n) quotient quiver subtraction.

    To rebalance the configuration, the algorithm connects a single U(1) gauge
    node to restore the original excess configuration of the surviving nodes.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
    """

    def _rebalance(
        self, quiver: Quiver, remaining_nodes: list[int], original_excess: dict
    ) -> None:
        """Rebalance a unitary quiver by attaching a U(1) gauge node.

        Args:
            quiver (Quiver): Intermediate unframed quiver after rank
                subtraction.
            remaining_nodes (list[int]): Indices of surviving non-flavor gauge
                nodes.
            original_excess (dict): Mapping from surviving node index to its
                pre-subtraction topological excess.
        """
        # Adds a single U(1) gauge node
        u1_idx = quiver.n
        u1_node = QuiverNode(rank=1, is_rebalancing=True)
        quiver.graph.add_node(u1_idx, data=u1_node)

        quiver.compute_excess()

        for i in remaining_nodes:
            target = original_excess[i]
            current = quiver.graph.nodes[i]["data"].excess_number
            diff = target - current
            if diff > 0:
                quiver.graph.add_edge(i, u1_idx, weight=diff)


class ClassicalQuotientSubtraction(BaseQuotientSubtraction):
    """Implements classical quotient quiver subtractions.

    Supports USp(2n), SO(2n), and SO(2n+1) configurations. For USp
    subtractions, the junction gauge node U(j) splits into U(ceil(j/2)) and
    U(floor(j/2)), preserving all incident edges. For SO subtractions, the
    connecting edge weights double, identifying the junction as a long root.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
        target_graph_type (str): The algebraic type of the resulting
            graph (e.g., "B", "C").
    """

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
                folded quiver (e.g., `"B"`, `"C"`). Defaults to `"C"` when
                `subtraction_type == "USp"` and `"B"` otherwise.
            subtraction_type (str): Classical family subtracted (`"SO"` or
                `"USp"`). Defaults to `"SO"`.
        """
        super().__init__(quiver)
        if target_graph_type is None:
            target_graph_type = (
                "C" if subtraction_type.strip().upper() == "USP" else "B"
            )
        self.target_graph_type = target_graph_type
        self.subtraction_type = subtraction_type

    def _rebalance(
        self, quiver: Quiver, remaining_nodes: list[int], original_excess: dict
    ) -> None:
        """Rebalance a classical quotient subtraction via folding or splitting.

        For USp subtractions, splits the junction node U(j) into U(ceil(j/2))
        and U(floor(j/2)). For SO subtractions, doubles the multiplicity of
        edges incident to the junction node.

        Args:
            quiver (Quiver): Intermediate unframed quiver after rank
                subtraction.
            remaining_nodes (list[int]): Indices of surviving non-flavor gauge
                nodes.
            original_excess (dict): Mapping from surviving node index to its
                pre-subtraction topological excess.
        """
        quiver.graph_type = self.target_graph_type
        import math

        if self.subtraction_type == "USp":
            # Find the junction node (the only remaining node that was
            # connected to the subtracted leg). Since the subtracted nodes
            # are gone, the node that lost excess is the junction.
            junctions = [
                i
                for i in remaining_nodes
                if quiver.graph.nodes[i]["data"].excess_number
                < original_excess[i]
            ]
            if not junctions:
                return
            j_node_idx = junctions[0]
            j_node_data = quiver.graph.nodes[j_node_idx]["data"]
            j_rank = j_node_data.rank

            # Split U(j) into U(ceil(j/2)) and U(floor(j/2))
            rank_1 = math.ceil(j_rank / 2)
            rank_2 = math.floor(j_rank / 2)

            # Update the original node to rank_1
            j_node_data.rank = rank_1

            if rank_2 > 0:
                # Add the second node
                new_idx = quiver.n
                new_node_data = QuiverNode(rank=rank_2)
                # Copy properties
                new_node_data.is_flavor = j_node_data.is_flavor
                quiver.graph.add_node(new_idx, data=new_node_data)

                # Inherit all edges
                for neighbor in list(quiver.graph.neighbors(j_node_idx)):
                    weight = quiver.graph[j_node_idx][neighbor].get("weight", 1)
                    quiver.graph.add_edge(new_idx, neighbor, weight=weight)

        elif self.subtraction_type in ["SO(2n)", "SO(2n+1)", "SO"]:
            # Double non-simply laced-ness for edges connected to the junction
            junctions = [
                i
                for i in remaining_nodes
                if quiver.graph.nodes[i]["data"].excess_number
                < original_excess[i]
            ]
            if not junctions:
                return
            j_node_idx = junctions[0]

            for neighbor in list(quiver.graph.neighbors(j_node_idx)):
                weight = quiver.graph[j_node_idx][neighbor].get("weight", 1)
                quiver.graph[j_node_idx][neighbor]["weight"] = weight * 2


class OrthosymplecticQuotientSubtraction(BaseQuotientSubtraction):
    """Implements quotient quiver subtraction for orthosymplectic theories.

    To rebalance the configuration and preserve the alternating algebra,
    the engine connects a C_1 (i.e., USp(2)) gauge node to the surviving
    junction nodes.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
    """

    def _rebalance(
        self, quiver: Quiver, remaining_nodes: list[int], original_excess: dict
    ) -> None:
        """Rebalance an orthosymplectic quiver by attaching a C_1 gauge node.

        Args:
            quiver (Quiver): Intermediate unframed quiver after rank
                subtraction.
            remaining_nodes (list[int]): Indices of surviving non-flavor gauge
                nodes.
            original_excess (dict): Mapping from surviving node index to its
                pre-subtraction topological excess.
        """
        # Adds a C1 (USp(2)) gauge node
        quiver.graph_type = "OS"
        c1_idx = quiver.n
        # rank=1 for USp means USp(2), which is C1
        c1_node = QuiverNode(rank=1, algebra="USp", is_rebalancing=True)
        quiver.graph.add_node(c1_idx, data=c1_node)

        quiver.compute_excess()

        for i in remaining_nodes:
            target = original_excess[i]
            current = quiver.graph.nodes[i]["data"].excess_number
            diff = target - current
            if diff > 0:
                quiver.graph.add_edge(i, c1_idx, weight=diff)
