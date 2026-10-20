r"""Hyper-K\"ahler quotient subtraction engine for magnetic quivers.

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
    r"""Base class for evaluating quotient quiver subtractions on moduli space.

    It implements topological matching algorithms---specifically the External
    Leg Rule and the Junction Rule---which govern how singular or
    negative-rank configurations intersect with the parent quiver topology.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
    """

    def _match_quotient_subgraph(self, template: Quiver) -> Generator[dict]:
        r"""Yields valid graph mappings obeying External Leg and Junction Rules.

        Subtracting a quotient quiver $\mathcal{Q}$ from a parent quiver
        $\mathcal{G}$ requires aligning $\mathcal{Q}$ along the external
        topological boundaries of $\mathcal{G}$. Assuming $\mathcal{Q}$ has a
        linear topology, we extract leaf nodes $n \in \mathcal{Q}$ satisfying
        $\text{deg}(n) \le 1$ and trace external legs of $\mathcal{G}$ via
        depth-first search. Alignment maps the leaf of $\mathcal{Q}$ to a
        corresponding leaf in $\mathcal{G}$. If the path intersects a junction
        $v \in \mathcal{G}$ with $\text{deg}(v) > 2$, the Junction Rule
        dictates that the mapped node $u \in \mathcal{Q}$ carries rank
        $\text{rank}(u) \le 2$.

        Args:
            template (Quiver): The linear quotient quiver $\mathcal{Q}$ acting
                as the subtraction template.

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

        # DFS to find paths in target matching the template length
        def find_paths(
            quiver: int, path_idx: int, current_mapping: dict, visited: set
        ):
            r"""Traces parent paths matching template length via DFS.

            This topological trace enforces two strict conditions. Edges
            traversed between parent nodes have unit weight, restricting paths
            to simply-laced connections. The trace also enforces the Junction
            Rule: if a parent node $q$ is a junction ($\text{deg}(q) > 2$), the
            corresponding template node $t$ must satisfy $\text{rank}(t) \le 2$.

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
            if path_idx == len(t_path):
                yield current_mapping
                return

            t_node = t_path[path_idx]
            current_mapping[quiver] = t_node
            visited.add(quiver)

            # Check Junction Rule: if quiver is a junction, t_node must
            # be trailing rank <= 2.
            # For a linear template 1..n..1, trailing means after the peak.
            # We approximate this physically: if degree > 2, t_rank must
            # be <= 2.
            # (A rigorous check would ensure it's on the descending slope,
            # but rank <= 2 is standard)
            if q_g.degree(quiver) > 2 and t_g.nodes[t_node]["data"].rank > 2:
                visited.remove(quiver)
                return

            # Continue to neighbors
            for neighbor in q_g.neighbors(quiver):
                # Single edge rule: edge weight must be 1
                if (
                    neighbor not in visited
                    and q_g[quiver][neighbor].get("weight", 1) == 1
                ):
                    yield from find_paths(
                        neighbor,
                        path_idx + 1,
                        current_mapping.copy(),
                        visited.copy(),
                    )

            visited.remove(quiver)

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
                template :class:`Quiver`, or ``None`` to query default
                quotient templates. Defaults to None.
            rank_limit (int): Maximum template rank when resolving templates
                from :class:`~mqtools.generation.quotients.QuotientQuivers`.
                Defaults to 10.
            algebra (str | list[str] | None): Optional algebra filter when
                ``templates`` is ``None``. Defaults to None.

        Returns:
            list[tuple[str, Quiver]]: Resolved list of
            ``(name, template_quiver)`` pairs.
        """
        from ..generation.quotients import QuotientQuivers

        is_os = (
            isinstance(self, OrthosymplecticQuotientSubtraction)
            or self.quiver.graph_type == "OS"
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
                ``templates``. Defaults to 10.
            algebra (str | list[str] | None): Optional algebra filter when
                ``templates`` is ``None``. Defaults to None.

        Yields:
            SubtractionMatch: Quotient subtraction match bundling
            ``(name, union_subs, template)``.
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
        r"""Return valid quotient quiver subtractions on the parent quiver.

        If a subtraction extends past a junction, multiple alignments may
        exist. The Union Rule dictates that these are grouped together as a
        list of :class:`~mqtools.deformation.subquiver.SubQuiver` branches.
        Each element of the returned list is a
        :class:`~mqtools.deformation.base.SubtractionMatch` that unpacks as
        ``(name, union_subs, template)`` and exposes ``.name``, ``.nodes``,
        ``.mapping``, ``.template``, ``.mode``, and ``.apply()``.

        Args:
            templates (list[tuple[str, Quiver]] | list[str] | str | Quiver):
                Quotient quiver templates available for subtraction. If
                ``None``, automatically resolves templates from
                :meth:`~mqtools.generation.quotients.QuotientQuivers.get_templates`
                matching this engine.
            keep_connected (bool): If True, only retain subtractions that keep
                the resulting quiver connected. Defaults to False.
            rank_limit (int): Maximum template rank when ``templates`` is
                ``None`` or a family string. Defaults to 10.
            algebra (str | list[str] | None): Optional algebra filter when
                ``templates`` is ``None``. Defaults to None.

        Returns:
            SubtractionMatchList: List of valid :class:`SubtractionMatch`
            instances.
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
        r"""Hook defining gauge node rebalancing post-subtraction.

        Subtracting a quotient subgraph leaves remaining nodes
        $\mathcal{N} \subset \mathcal{G}$ with an excess deficit. We rebalance
        the quiver to restore the original excess configuration $\mathcal{E}$
        for non-flavor nodes. Subclasses override this method to inject
        appropriate gauge nodes (e.g. $\text{U}(1)$ or $C_1$) and add edges to
        absorb the deficit.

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
            | SubtractionMatch
            | dict[int, int]
            | str
            | int
        ),
        template: Quiver | None = None,
        *,
        rank_limit: int = 10,
        keep_connected: bool = False,
    ) -> Quiver:
        r"""Apply subtraction to all subquivers in the union.

        Returns the disjoint union of the resulting quivers, representing the
        union of the moduli spaces.

        Args:
            subquiver (list[SubQuiver] | SubQuiver | SubtractionMatch | dict):
                Target quotient subtraction specification:
                - :class:`~mqtools.deformation.base.SubtractionMatch`: applied
                  directly.
                - ``str``: quotient group/algebra name (e.g. ``"SU(2)"``,
                  ``"USp(4)"``), automatically matched against
                  :meth:`find_subtractions`.
                - ``int``: 0-based index into :meth:`find_subtractions`.
                - ``dict[int, int]``: explicit node map ``{q_idx: t_idx}``
                  paired with ``template``.
                - :class:`~mqtools.deformation.subquiver.SubQuiver` or
                  ``list[SubQuiver]``: matched subquiver branch(es) paired with
                  ``template``.
            template (Quiver | None, optional): The quotient template quiver
                to subtract when ``subquiver`` is a ``SubQuiver`` (list) or
                mapping ``dict``. Defaults to ``None``.
            rank_limit (int): Maximum template rank when resolving ``subquiver``
                by ``str`` or ``int``. Defaults to 10.
            keep_connected (bool): Connectivity filter when resolving
                ``subquiver`` by ``str`` or ``int``. Defaults to False.

        Returns:
            Quiver: Disjoint union of the subtracted quivers.

        Raises:
            ValueError: If ``template`` is omitted when applying a raw mapping
                or :class:`SubQuiver`, if a :class:`SubQuiver` lacks a node
                mapping, or if a string ``subquiver`` name matches no valid
                subtraction.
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
        else:
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a list "
                    "of SubQuivers."
                )
            sub_list = list(subquiver)

        result_quivers = []

        for sub in sub_list:
            if getattr(sub, "mapping", None) is None:
                raise ValueError(
                    "SubQuiver must have mapping. Use find_subtractions."
                )

            mapping = sub.mapping
            # For quotient quiver subtraction, target must be unframed.
            result = self.quiver.unframe()

            # Rank Subtraction
            for q_idx, t_idx in mapping.items():
                t_rank = template.graph.nodes[t_idx]["data"].rank
                result.graph.nodes[q_idx]["data"].rank -= t_rank

            remaining_nodes = [
                i
                for i in result.graph.nodes()
                if not result.graph.nodes[i]["data"].is_flavor
            ]

            # We assume result excess is 0 for unframed nodes, but original
            # excess must be tracked from before rank reduction.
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
            nodes, edges, graph_type=self.quiver.graph_type
        )
        return final_quiver


class UnitaryQuotientSubtraction(BaseQuotientSubtraction):
    r"""Implements $\text{SU}(n)$ quotient quiver subtraction.

    To rebalance the configuration, the algorithm connects a single
    $\text{U}(1)$ gauge node to restore the original excess configuration
    of the surviving nodes.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
    """

    def _rebalance(
        self, quiver: Quiver, remaining_nodes: list[int], original_excess: dict
    ) -> None:
        r"""Rebalance a unitary quiver by attaching a $\text{U}(1)$ gauge node.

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
    r"""Implements classical quotient quiver subtractions.

    Supports $\text{USp}(2n)$, $\text{SO}(2n)$, and $\text{SO}(2n+1)$
    configurations. For $\text{USp}$ subtractions, the junction gauge node
    $\text{U}(j)$ splits into $\text{U}(\lceil j/2 \rceil)$ and
    $\text{U}(\lfloor j/2 \rfloor)$, preserving all incident edges. For
    $\text{SO}$ subtractions, the connecting edge weights double,
    identifying the junction as a long root.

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
                folded quiver (e.g., ``"B"``, ``"C"``). Defaults to ``"C"``
                when ``subtraction_type == "USp"`` and ``"B"`` otherwise.
            subtraction_type (str): Classical family subtracted (``"SO"`` or
                ``"USp"``). Defaults to ``"SO"``.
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
        r"""Rebalance a classical quotient subtraction via folding or splitting.

        For $\text{USp}$ subtractions, splits the junction node $\text{U}(j)$
        into $\text{U}(\lceil j/2 \rceil)$ and $\text{U}(\lfloor j/2 \rfloor)$.
        For $\text{SO}$ subtractions, doubles the multiplicity of edges
        incident to the junction node.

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
    r"""Implements quotient quiver subtraction for orthosymplectic theories.

    To rebalance the configuration and preserve the alternating algebra,
    the engine connects a $C_1$ (i.e., $\text{USp}(2)$) gauge node to the
    surviving junction nodes.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
    """

    def _rebalance(
        self, quiver: Quiver, remaining_nodes: list[int], original_excess: dict
    ) -> None:
        r"""Rebalance an orthosymplectic quiver by attaching a $C_1$ gauge node.

        Args:
            quiver (Quiver): Intermediate unframed quiver after rank
                subtraction.
            remaining_nodes (list[int]): Indices of surviving non-flavor gauge
                nodes.
            original_excess (dict): Mapping from surviving node index to its
                pre-subtraction topological excess.
        """
        # Adds a C1 (USp(2)) gauge node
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
