"""Quiver subtraction algorithms for Kraft--Procesi elementary transitions.

Subtracts affine Dynkin subquivers from 3d N=4 magnetic quivers and restores
gauge balance via node rebalancing rules on spectator nodes.
"""

import copy
import warnings
from collections.abc import Generator
from fractions import Fraction
from typing import Any

from ..liealgebras.properties import canonicalize_algebra
from ..physics import _compute_gauge_lacing_ratios
from ..quiver import Quiver, QuiverNode
from ..utils import MqtoolsWarning, _emit_user_warning, sort_algebra_labels
from .base import (
    BaseDeformer,
    SubtractionMatch,
    SubtractionMatchList,
    _find_match_by_name,
)
from .subquiver import SubQuiver


def _kleinian_matches_algebra(rk: int, algebra: str | list[str] | None) -> bool:
    """Check whether Kleinian slice `A_{rk}` passes an `algebra` filter.

    Args:
        rk (int): Kleinian index `k - 1 >= 2` for `C^2 / Z_k` (`U(1) =k= U(1)`).
        algebra (str | list[str] | None): Optional algebra family or slice
            filter.

    Returns:
        bool: `True` if `A_{rk}` is permitted by `algebra`.
    """
    if algebra is None:
        return True
    tokens = [algebra] if isinstance(algebra, str) else list(algebra)
    target = f"A{rk}"
    for tok in tokens:
        s = tok.strip()
        if s.endswith("^(1)"):
            continue
        u = s.upper().replace("_", "")
        if u in ("A", "SU", "SL", "U") or u == target:
            return True
        try:
            if canonicalize_algebra(s) == target:
                return True
        except ValueError:
            # Custom non-Cartan slice tokens fail canonicalize_algebra
            continue
    return False


class QuiverSubtraction(BaseDeformer):
    """Engine for identifying and performing Affine Dynkin Quiver Subtractions.

    This class provides the mechanism to find valid affine Dynkin subquivers
    within the parent quiver and "subtract" them by reducing node ranks and
    inserting a U(1) rebalancing node to preserve the excess of the remaining
    gauge nodes.
    """

    def _iter_subtractions(
        self,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        templates: (
            Quiver
            | list[tuple[str, Quiver]]
            | list[Quiver]
            | str
            | list[str]
            | None
        ) = None,
        include_kleinian: bool = False,
        allow_bad_quivers: bool = False,
    ) -> Generator[SubtractionMatch]:
        """Yield valid affine quiver subtractions as SubtractionMatch items.

        Args:
            rank_limit (int | None, optional): Maximum algebra rank considered
                when generating affine Dynkin templates. If `None`, scales to
                `max(10, self.quiver.n)`. Defaults to `None`.
            algebra (str | list[str] | None, optional): Specific algebra label
                or list of labels to restrict the template search. Defaults to
                `None`.
            keep_connected (bool, optional): If `True`, discards subtraction
                results that disconnect the quiver. Defaults to `False`.
            templates (Quiver | list | str | None, optional): Explicit template
                `Quiver`, list of `(name, Quiver)` pairs, or slice name(s)
                overriding the default affine template catalog. Defaults to
                `None`.
            include_kleinian (bool, optional): If `True`, include two-node
                multi-edge Kleinian surface singularity templates `A_{k-1}`
                (`U(1) =k= U(1)` for `k >= 3`) representing `C^2 / Z_k`
                elementary slices on simply-laced unitary quivers. Defaults to
                `False`.
            allow_bad_quivers (bool, optional): If `False`, return no matches
                when the parent quiver is `"Bad"` and discard candidate
                subtractions whose resulting quiver is `"Bad"`. Defaults to
                `False`.

        Yields:
            SubtractionMatch: Valid affine or custom quiver subtraction match.
        """
        if self.quiver.n < 1:
            return
        if not allow_bad_quivers and self.quiver.classify_quiver() == "Bad":
            return
        int_weights = sorted(
            {
                d.get("weight", 1)
                for _u, _v, d in self.quiver.graph.edges(data=True)
                if isinstance(d.get("weight", 1), int)
                and not isinstance(d.get("weight", 1), bool)
                and d.get("weight", 1) >= 3
            }
        )
        max_klein = max((w - 1 for w in int_weights), default=0)
        eff_limit = (
            max(10, self.quiver.n, max_klein if include_kleinian else 0)
            if rank_limit is None
            else rank_limit
        )
        # 1. Get Templates (Affine Only unless custom templates supplied)
        resolved_templates = self._get_templates(
            eff_limit,
            algebra,
            include_affine=True,
            include_finite=False,
            templates=templates,
        )
        if include_kleinian and templates is None and int_weights:
            existing_names = {nm for nm, _ in resolved_templates}
            klein_cap = (
                max_klein if rank_limit is None else max(eff_limit, max_klein)
            )
            for w in int_weights:
                rk = w - 1
                if rk <= klein_cap and _kleinian_matches_algebra(rk, algebra):
                    k_name = f"A{rk}"
                    if k_name not in existing_names:
                        k_tmpl = Quiver(
                            [QuiverNode(rank=1), QuiverNode(rank=1)],
                            [(0, 1, w)],
                        )
                        resolved_templates.append((k_name, k_tmpl))
                        existing_names.add(k_name)
            resolved_templates.sort(
                key=lambda pair: sort_algebra_labels([pair[0]])[0]
            )

        if not resolved_templates:
            return

        templates_by_sig: dict[
            tuple[int, int, tuple[int, ...]], list[tuple[str, Quiver]]
        ] = {}
        min_t_n = self.quiver.n + 1
        max_t_n = 0
        for name, template in resolved_templates:
            tn = template.n
            if tn > self.quiver.n:
                continue
            min_t_n = min(min_t_n, tn)
            max_t_n = max(max_t_n, tn)
            t_sig = (
                tn,
                template.graph.number_of_edges(),
                tuple(sorted(d for _, d in template.graph.degree())),
            )
            templates_by_sig.setdefault(t_sig, []).append((name, template))

        if not templates_by_sig or min_t_n > max_t_n:
            return

        # 2. Traverse connected gauge-only node subsets up to max_t_n
        g = self.quiver.graph
        gauge_vertices = [
            idx for idx in g.nodes() if not g.nodes[idx]["data"].is_flavor
        ]
        gauge_set = set(gauge_vertices)
        if len(gauge_vertices) < min_t_n:
            return

        seen_subtractions = set()
        visited_subsets: set[frozenset[int]] = set()
        current_layer: list[frozenset[int]] = []
        for idx in gauge_vertices:
            fs = frozenset([idx])
            current_layer.append(fs)
            visited_subsets.add(fs)

        size = 1
        while size <= max_t_n and current_layer:
            next_layer: list[frozenset[int]] = []
            for nodes_subset in current_layer:
                if self._nodes_touch_hyperedge(self.quiver, nodes_subset):
                    continue
                if size >= min_t_n and (
                    size >= 2
                    or any(
                        not g.nodes[i]["data"].is_rebalancing
                        for i in nodes_subset
                    )
                ):
                    sub_view = g.subgraph(nodes_subset)
                    sub_sig = (
                        size,
                        sub_view.number_of_edges(),
                        tuple(sorted(d for _, d in sub_view.degree())),
                    )
                    cand_templates = templates_by_sig.get(sub_sig)
                    if cand_templates:
                        indices = sorted(nodes_subset)
                        sub = SubQuiver(self.quiver, indices, sub_view.copy())
                        for name, template in cand_templates:
                            t_is_os = template.graph_type == "OS" or any(
                                n.algebra in ("SO", "USp")
                                for n in template.nodes
                            )
                            for mapping in self._match_subgraph(sub, template):
                                valid_ranks = True
                                signature = []
                                for q_idx, t_idx in mapping.items():
                                    q_data = g.nodes[q_idx]["data"]
                                    t_data = template.graph.nodes[t_idx]["data"]
                                    if q_data.algebra != t_data.algebra:
                                        valid_ranks = False
                                        break
                                    if t_is_os and (
                                        q_data.N < t_data.N
                                        or (q_data.N - t_data.N) % 2 != 0
                                    ):
                                        valid_ranks = False
                                        break
                                    if q_data.rank < t_data.rank:
                                        valid_ranks = False
                                        break
                                    signature.append(
                                        (
                                            q_idx,
                                            t_data.N
                                            if t_is_os
                                            else t_data.rank,
                                        )
                                    )

                                if valid_ranks:
                                    sig_key = (name, tuple(sorted(signature)))
                                    if sig_key in seen_subtractions:
                                        continue
                                    seen_subtractions.add(sig_key)

                                    sub_with_mapping = copy.copy(sub)
                                    sub_with_mapping.mapping = mapping

                                    cached_cand: Quiver | None = None
                                    if (
                                        not allow_bad_quivers
                                        or keep_connected
                                    ):
                                        with warnings.catch_warnings(
                                            record=True
                                        ) as probe_warns:
                                            warnings.simplefilter(
                                                "always", MqtoolsWarning
                                            )
                                            res_cand = self.apply_subtraction(
                                                sub_with_mapping,
                                                template,
                                                allow_bad_quivers=True,
                                            )
                                        if (
                                            keep_connected
                                            and res_cand.ncc > 1
                                        ):
                                            continue
                                        if (
                                            not allow_bad_quivers
                                            and res_cand.classify_quiver()
                                            == "Bad"
                                        ):
                                            continue
                                        if not probe_warns:
                                            cached_cand = res_cand

                                    yield SubtractionMatch(
                                        (name, sub_with_mapping, template),
                                        mode="subtract",
                                        deformer=self,
                                        result=cached_cand,
                                    )

                if size < max_t_n:
                    expansions: set[int] = set()
                    for node in nodes_subset:
                        for nb in g.neighbors(node):
                            if nb in gauge_set and nb not in nodes_subset:
                                expansions.add(nb)
                    for nb in expansions:
                        nf = nodes_subset | {nb}
                        if nf not in visited_subsets:
                            visited_subsets.add(nf)
                            next_layer.append(nf)

            current_layer = next_layer
            size += 1

    def find_subtractions(
        self,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        templates: (
            Quiver
            | list[tuple[str, Quiver]]
            | list[Quiver]
            | str
            | list[str]
            | None
        ) = None,
        include_kleinian: bool = False,
        allow_bad_quivers: bool = False,
    ) -> SubtractionMatchList:
        """Return all valid affine quiver subtractions on the parent quiver.

        A subtraction is valid if the target subquiver matches an affine
        Dynkin (or user-supplied) template and the ranks of the subquiver nodes
        are greater than or equal to the template's. Each element is a
        `SubtractionMatch` that unpacks as `(name, subquiver, template)` and
        also exposes `.name`, `.nodes`, `.mapping`, `.template`, `.mode`, and
        `.apply()`.

        Args:
            rank_limit (int | None): The maximum rank size of templates to
                consider. If `None`, scales to `max(10, self.quiver.n)`.
                Defaults to `None`.
            algebra (str | list[str] | None, optional): Specific algebra
                families or slice names to search for.
            keep_connected (bool): If True, only retain subtractions that do
                not disconnect the remaining parent quiver. Defaults to False.
            templates (Quiver | list | str | None, optional): Optional custom
                template `Quiver` or list of `(name, Quiver)` pairs. Defaults
                to `None`.
            include_kleinian (bool): If True, include two-node multi-edge
                Kleinian surface singularity slices `A_{k-1}`
                (`U(1) =k= U(1)` for `k >= 3`). Defaults to False.
            allow_bad_quivers (bool): If False, exclude subtractions when the
                parent or resulting child quiver is classified as `"Bad"`.
                Defaults to False.

        Returns:
            SubtractionMatchList: List of valid `SubtractionMatch` instances.
        """
        return SubtractionMatchList(
            self._iter_subtractions(
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                templates=templates,
                include_kleinian=include_kleinian,
                allow_bad_quivers=allow_bad_quivers,
            )
        )

    def _rebalance(
        self,
        quiver: Quiver,
        remaining_nodes: list[int],
        original_excess: dict,
        *,
        pre_ratios: dict[int, Fraction] | None = None,
    ) -> None:
        """Restores the excess invariants of the nodes surviving subtraction.

        An affine Dynkin subtraction reduces the ranks of selected gauge
        nodes, inherently altering the topological excess e_i of the adjacent
        remaining nodes. When at least one surviving gauge node suffers a
        positive excess deficit (`diff > 0`), a new rebalancing gauge node is
        introduced to restore the original excess configuration; when no
        surviving node requires rebalancing (including complete subtraction to
        the trivial `Quiver([])` theory), no isolated node is added.

        For unitary graphs, attaches a long-root U(1) gauge node with directed
        non-simply-laced charges `(diff, 1, k_i)` toward shorter surviving
        nodes (`k_i > 1`). For orthosymplectic (OS) quivers, inserts a
        `C_1 ~= USp(2)` gauge node (`weight = diff` in half-hypermultiplets on
        surviving `SO` and even-deficit `USp` nodes, rounding odd `diff` on
        `USp` spectators up to `diff + 1` with an `MqtoolsWarning`).

        Args:
            quiver (Quiver): The active quiver undergoing subtraction.
            remaining_nodes (list[int]): The indices of the nodes that survive
                the subtraction.
            original_excess (dict): A mapping of node indices to their
                pre-subtraction excess values.
            pre_ratios (dict[int, Fraction] | None, optional): Pre-subtraction
                root-length ratios from `_compute_gauge_lacing_ratios`.
                Defaults to `None`.
        """
        gauge_nodes = [n for n in self.quiver.nodes if not n.is_flavor]
        is_os = self.quiver.graph_type == "OS" or (
            bool(gauge_nodes)
            and all(n.algebra in ("SO", "USp") for n in gauge_nodes)
        )
        live_remaining = [
            i for i in remaining_nodes if quiver.graph.nodes[i]["data"].N > 0
        ]

        # Compute current excess after rank subtraction
        quiver.compute_excess()
        diffs = {
            i: int(
                original_excess[i] - quiver.graph.nodes[i]["data"].excess_number
            )
            for i in live_remaining
        }
        has_positive_diff = any(d > 0 for d in diffs.values())

        if is_os:
            quiver.graph_type = "OS"
        if not has_positive_diff:
            return

        if is_os:
            rebalance_idx = quiver.n
            rebalance_node = QuiverNode(
                rank=1, algebra="USp", is_rebalancing=True
            )
            quiver.graph.add_node(rebalance_idx, data=rebalance_node)
            for i in live_remaining:
                diff = diffs[i]
                if diff > 0:
                    i_alg = quiver.graph.nodes[i]["data"].algebra
                    edge_w = diff
                    if i_alg == "USp" and diff % 2 != 0:
                        edge_w = diff + 1
                        _emit_user_warning(
                            f"Orthosymplectic USp(2) rebalancing found an "
                            f"odd half-hypermultiplet deficit diff={diff} on "
                            f"surviving USp node {i}; rounding weight up to "
                            f"{edge_w} to form an integer full hypermultiplet.",
                            warn=self.warn,
                        )
                    quiver.add_edge(i, rebalance_idx, edge_w)
            return

        rebalance_idx = quiver.n
        rebalance_node = QuiverNode(rank=1, algebra="U", is_rebalancing=True)
        quiver.graph.add_node(rebalance_idx, data=rebalance_node)

        for i in live_remaining:
            diff = diffs[i]
            if diff > 0:
                r_i = (
                    pre_ratios[i]
                    if (pre_ratios is not None and i in pre_ratios)
                    else Fraction(1, 1)
                )
                k_i = int(r_i) if r_i.denominator == 1 and r_i > 1 else 1
                edge_w_u: Any = diff if k_i == 1 else (diff, 1, k_i)
                quiver.add_edge(i, rebalance_idx, edge_w_u)

    def apply_subtraction(
        self,
        subquiver: (
            SubQuiver | Quiver | SubtractionMatch | dict[int, int] | str | int
        ),
        template: Quiver | None = None,
        *,
        mapping: dict[int, int] | None = None,
        rank_limit: int | None = None,
        keep_connected: bool = False,
        include_kleinian: bool = False,
        allow_bad_quivers: bool = False,
    ) -> Quiver:
        """Performs the subtraction operation and rebalances the quiver.

        The ranks of the target nodes are reduced by the template ranks. When
        surviving gauge nodes suffer an excess deficit, a new rebalancing node
        is connected to restore their original excess numbers.

        Args:
            subquiver (Any): Target subtraction specification
                (`SubtractionMatch`, `str`, `int`, `Quiver`, `dict`, or
                `SubQuiver`):
                - `SubtractionMatch`: applied directly without needing
                  `template`.
                - `str`: slice or algebra label (e.g. `"a2"`, `"E6^(1)"`),
                  automatically matched against `find_subtractions`.
                - `int`: 0-based index into `find_subtractions`.
                - `Quiver`: standalone template quiver matched automatically
                  (or applied directly when `mapping` is supplied).
                - `dict[int, int]`: explicit node map `{q_idx: t_idx}` paired
                  with `template`.
                - `SubQuiver`: matched subquiver carrying `.mapping` paired
                  with `template`.
            template (Quiver | None, optional): The affine template to subtract
                when `subquiver` is a `SubQuiver` or mapping `dict`. Defaults
                to `None`.
            mapping (dict[int, int] | None, optional): Explicit node mapping
                `{q_idx: t_idx}` when `subquiver` is a standalone `Quiver`
                template. Defaults to `None`.
            rank_limit (int | None): Maximum rank when resolving `subquiver`
                by `str` or `int`. Defaults to `None`.
            keep_connected (bool): Connectivity filter when resolving
                `subquiver` by `str` or `int`. Defaults to False.
            include_kleinian (bool): If True, include Kleinian `A_{k-1}`
                (`U(1) =k= U(1)` for `k >= 3`) slices when resolving
                `subquiver` by `str` or `int`. Defaults to False.
            allow_bad_quivers (bool): If False, raise `ValueError` if either
                the parent quiver or the resulting child quiver is `"Bad"`.
                Defaults to False.

        Returns:
            Quiver: A new `Quiver` instance representing the state after
            subtraction.

        Raises:
            ValueError: If no matching subtraction is found, required mapping
                or template information is missing, or `allow_bad_quivers=False`
                and the parent or resulting quiver is classified as `"Bad"`.
            IndexError: If an integer index is out of range.
        """
        if not allow_bad_quivers and self.quiver.classify_quiver() == "Bad":
            raise ValueError(
                "Parent quiver is classified as 'Bad'; pass "
                "allow_bad_quivers=True to perform Kraft--Procesi subtraction "
                "on bad quivers."
            )
        if isinstance(subquiver, SubtractionMatch):
            if (
                subquiver._result is not None
                and subquiver._deformer is self
                and not self._nodes_touch_hyperedge(
                    self.quiver, subquiver.mapping.keys()
                )
                and (
                    allow_bad_quivers
                    or subquiver._result.classify_quiver() != "Bad"
                )
            ):
                return subquiver._result
            template = subquiver.template
            node_map = subquiver.mapping
        elif isinstance(subquiver, int) and not isinstance(subquiver, bool):
            matches = self.find_subtractions(
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                include_kleinian=include_kleinian,
                allow_bad_quivers=allow_bad_quivers,
            )
            return self.apply_subtraction(
                matches[subquiver], allow_bad_quivers=allow_bad_quivers
            )
        elif isinstance(subquiver, str):
            matches = self.find_subtractions(
                rank_limit=rank_limit,
                algebra=subquiver,
                keep_connected=keep_connected,
                include_kleinian=include_kleinian,
                allow_bad_quivers=allow_bad_quivers,
            )
            if not matches:
                matches = self.find_subtractions(
                    rank_limit=rank_limit,
                    keep_connected=keep_connected,
                    include_kleinian=include_kleinian,
                    allow_bad_quivers=allow_bad_quivers,
                )
            matched = _find_match_by_name(matches, subquiver)
            return self.apply_subtraction(
                matched, allow_bad_quivers=allow_bad_quivers
            )
        elif isinstance(subquiver, dict):
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a mapping "
                    "dictionary."
                )
            node_map = subquiver
        elif isinstance(subquiver, SubQuiver):
            if getattr(subquiver, "mapping", None) is None:
                raise ValueError(
                    "SubQuiver must have mapping. Use find_subtractions."
                )
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a "
                    "SubQuiver."
                )
            node_map = subquiver.mapping
        elif isinstance(subquiver, Quiver):
            template = subquiver
            if mapping is not None:
                node_map = mapping
            else:
                matches = self.find_subtractions(
                    templates=subquiver,
                    keep_connected=keep_connected,
                    allow_bad_quivers=allow_bad_quivers,
                )
                if not matches:
                    raise ValueError(
                        "No valid subtraction found for the provided "
                        "template Quiver."
                    )
                return self.apply_subtraction(
                    matches[0], allow_bad_quivers=allow_bad_quivers
                )
        else:
            raise ValueError(f"Unsupported subtraction target {subquiver!r}.")

        if not isinstance(template, Quiver):
            raise TypeError(
                f"Expected template Quiver, got {type(template).__name__}."
            )
        if not node_map:
            raise ValueError("Subtraction node mapping cannot be empty.")
        if len(set(node_map.values())) != len(node_map):
            raise ValueError(
                "Subtraction node mapping must be injective on template nodes."
            )

        for q_idx, t_idx in node_map.items():
            if q_idx not in self.quiver.graph:
                raise ValueError(
                    f"Node index {q_idx} not found in parent quiver."
                )
            if t_idx not in template.graph:
                raise ValueError(
                    f"Template node index {t_idx} not found in template quiver."
                )
            if self.quiver.graph.has_edge(
                q_idx, q_idx
            ) and not template.graph.has_edge(t_idx, t_idx):
                raise ValueError(
                    f"Kraft--Procesi subtraction cannot act on node {q_idx} "
                    "carrying a self-loop."
                )
            q_check = self.quiver.graph.nodes[q_idx]["data"]
            t_check = template.graph.nodes[t_idx]["data"]
            if q_check.is_flavor or t_check.is_flavor:
                raise ValueError(
                    f"Kraft--Procesi subtraction cannot act on flavor node "
                    f"{q_idx}."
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

        if self._nodes_touch_hyperedge(self.quiver, node_map.keys()):
            raise ValueError(
                "Kraft--Procesi subtraction cannot act on nodes incident to "
                "an active multi-node hyperedge."
            )

        pre_ratios, _, pre_comps = _compute_gauge_lacing_ratios(self.quiver)
        eff_ratios = {
            u: pre_ratios[u]
            for comp_nodes, c_ok in pre_comps
            if c_ok
            for u in comp_nodes
        } or None
        result = copy.deepcopy(self.quiver)

        # 1. Rank / Defining-Dimension Subtraction
        for q_idx, t_idx in node_map.items():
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

        # 2. Identify remaining nodes (non-flavor)
        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
        ]

        # Compute current excess after rank subtraction
        result.compute_excess()

        # Target excess is original excess
        original_excess = {
            i: self.quiver.graph.nodes[i]["data"].excess_number
            for i in remaining_nodes
        }

        # 3. Connect rebalancing node to restore excess
        self._rebalance(
            result,
            remaining_nodes,
            original_excess,
            pre_ratios=eff_ratios,
        )

        # Cleanup
        result.drop_zeros()
        result.compute_excess()
        result.compute_connection()

        if not allow_bad_quivers and result.classify_quiver() == "Bad":
            raise ValueError(
                "Resulting quiver after subtraction is classified as 'Bad'; "
                "pass allow_bad_quivers=True to retain bad subtraction "
                "results."
            )

        return result
