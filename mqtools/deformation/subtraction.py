"""Quiver subtraction algorithms for Kraft--Procesi elementary transitions.

Subtracts affine Dynkin subquivers from 3d N=4 magnetic quivers and restores
gauge balance via node rebalancing rules on spectator nodes.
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
from .subquiver import SubQuiver, SubQuiverIterator


class QuiverSubtraction(BaseDeformer):
    """Engine for identifying and performing Affine Dynkin Quiver Subtractions.

    This class provides the mechanism to find valid affine Dynkin subquivers
    within the parent quiver and "subtract" them by reducing node ranks and
    inserting a U(1) rebalancing node to preserve the excess of the remaining
    gauge nodes.
    """

    def _iter_subtractions(
        self,
        rank_limit: int | None = 10,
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
    ) -> Generator[SubtractionMatch]:
        """Yield valid affine quiver subtractions as SubtractionMatch items.

        Args:
            rank_limit (int | None, optional): Maximum algebra rank considered
                when generating affine Dynkin templates. If `None`, scales to
                `max(10, self.quiver.n)`. Defaults to 10.
            algebra (str | list[str] | None, optional): Specific algebra label
                or list of labels to restrict the template search. Defaults to
                `None`.
            keep_connected (bool, optional): If `True`, discards subtraction
                results that disconnect the quiver. Defaults to `False`.
            templates (Quiver | list | str | None, optional): Explicit template
                `Quiver`, list of `(name, Quiver)` pairs, or slice name(s)
                overriding the default affine template catalog. Defaults to
                `None`.

        Yields:
            SubtractionMatch: Valid affine or custom quiver subtraction match.
        """
        if self.quiver.n < 1:
            return
        eff_limit = max(10, self.quiver.n) if rank_limit is None else rank_limit
        # 1. Get Subquivers (min_nodes=1 for Subtraction)
        it = SubQuiverIterator(self.quiver, min_nodes=1)

        # 2. Get Templates (Affine Only unless custom templates supplied)
        resolved_templates = self._get_templates(
            eff_limit,
            algebra,
            include_affine=True,
            include_finite=False,
            templates=templates,
        )

        seen_subtractions = set()

        for sub in it:
            if not self._is_physically_valid(sub):
                continue

            for name, template in resolved_templates:
                if sub.n != template.n:
                    continue

                t_is_os = template.graph_type == "OS" or any(
                    n.algebra in ("SO", "USp") for n in template.nodes
                )

                for mapping in self._match_subgraph(sub, template):
                    # Check ranks: q >= t (plus OS algebra/parity compatibility)
                    valid_ranks = True
                    signature = []

                    for q_idx, t_idx in mapping.items():
                        q_data = self.quiver.graph.nodes[q_idx]["data"]
                        t_data = template.graph.nodes[t_idx]["data"]
                        if t_is_os and (
                            q_data.algebra != t_data.algebra
                            or q_data.N < t_data.N
                            or (q_data.N - t_data.N) % 2 != 0
                        ):
                            valid_ranks = False
                            break
                        if q_data.rank < t_data.rank:
                            valid_ranks = False
                            break
                        if (
                            q_data.algebra == "SO"
                            and getattr(q_data, "epsilon", 0) == 1
                            and q_data.rank == t_data.rank
                        ):
                            valid_ranks = False
                            break
                        signature.append((q_idx, t_data.rank))

                    if valid_ranks:
                        sig_key = (name, tuple(sorted(signature)))
                        if sig_key in seen_subtractions:
                            continue
                        seen_subtractions.add(sig_key)

                        sub_with_mapping = copy.copy(sub)
                        sub_with_mapping.mapping = mapping

                        if keep_connected:
                            parent_g = self.quiver.graph.copy()
                            parent_g.remove_nodes_from(sub.node_indices)
                            if (
                                parent_g.number_of_nodes() > 0
                                and not nx.is_connected(parent_g)
                            ):
                                continue

                        yield SubtractionMatch(
                            (name, sub_with_mapping, template),
                            mode="subtract",
                            deformer=self,
                        )

    def find_subtractions(
        self,
        rank_limit: int | None = 10,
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
                Defaults to 10.
            algebra (str | list[str] | None, optional): Specific algebra
                families or slice names to search for.
            keep_connected (bool): If True, only retain subtractions that do
                not disconnect the remaining parent quiver. Defaults to False.
            templates (Quiver | list | str | None, optional): Optional custom
                template `Quiver` or list of `(name, Quiver)` pairs. Defaults
                to `None`.

        Returns:
            SubtractionMatchList: List of valid `SubtractionMatch` instances.
        """
        return SubtractionMatchList(
            self._iter_subtractions(
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                templates=templates,
            )
        )

    def _rebalance(
        self, quiver: Quiver, remaining_nodes: list[int], original_excess: dict
    ) -> None:
        """Restores the excess invariants of the nodes surviving subtraction.

        An affine Dynkin subtraction reduces the ranks of selected gauge
        nodes, inherently altering the topological excess e_i of the adjacent
        remaining nodes. A new rebalancing gauge node is introduced to strictly
        restore this original excess configuration.

        The chosen gauge algebra depends on the overarching structure of the
        parent quiver. For standard unitary graphs, the algorithm attaches a
        U(1) gauge node. For orthosymplectic (OS) quivers undergoing standard
        Kraft--Procesi transitions, preserving the OS algebra mandates the
        insertion of a C_1 ~= USp(2) gauge node. The method computes the
        rank-depleted excess and links weighted edges from the surviving nodes
        to the rebalancing node such that Delta e_i = 0.

        Args:
            quiver (Quiver): The active quiver undergoing subtraction.
            remaining_nodes (list[int]): The indices of the nodes that survive
                the subtraction.
            original_excess (dict): A mapping of node indices to their
                pre-subtraction excess values.
        """
        rebalance_idx = quiver.n
        gauge_nodes = [n for n in self.quiver.nodes if not n.is_flavor]
        is_os = self.quiver.graph_type == "OS" or (
            bool(gauge_nodes)
            and all(n.algebra in ("SO", "USp") for n in gauge_nodes)
        )
        if is_os:
            quiver.graph_type = "OS"
            rebalance_node = QuiverNode(
                rank=1, algebra="USp", is_rebalancing=True
            )
        else:
            rebalance_node = QuiverNode(
                rank=1, algebra="U", is_rebalancing=True
            )

        quiver.graph.add_node(rebalance_idx, data=rebalance_node)

        # Compute current excess after rank subtraction
        quiver.compute_excess()

        # Connect rebalancing node to restore excess
        for i in remaining_nodes:
            target = original_excess[i]
            current = quiver.graph.nodes[i]["data"].excess_number
            diff = target - current

            if diff > 0:
                quiver.graph.add_edge(i, rebalance_idx, weight=diff)

    def apply_subtraction(
        self,
        subquiver: (
            SubQuiver | Quiver | SubtractionMatch | dict[int, int] | str | int
        ),
        template: Quiver | None = None,
        *,
        mapping: dict[int, int] | None = None,
        rank_limit: int | None = 10,
        keep_connected: bool = False,
    ) -> Quiver:
        """Performs the subtraction operation and rebalances the quiver.

        The ranks of the target nodes are reduced by the template ranks. A
        new rebalancing node is introduced and connected to the remaining
        nodes to ensure their excess numbers remain unchanged.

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
                by `str` or `int`. Defaults to 10.
            keep_connected (bool): Connectivity filter when resolving
                `subquiver` by `str` or `int`. Defaults to False.

        Returns:
            Quiver: A new `Quiver` instance representing the state after
            subtraction.

        Raises:
            ValueError: If no matching subtraction is found or required mapping
                or template information is missing.
            IndexError: If an integer index is out of range.
        """
        if isinstance(subquiver, SubtractionMatch):
            template = subquiver.template
            node_map = subquiver.mapping
        elif isinstance(subquiver, int) and not isinstance(subquiver, bool):
            matches = self.find_subtractions(
                rank_limit=rank_limit, keep_connected=keep_connected
            )
            return self.apply_subtraction(matches[subquiver])
        elif isinstance(subquiver, str):
            matches = self.find_subtractions(
                rank_limit=rank_limit,
                algebra=subquiver,
                keep_connected=keep_connected,
            )
            if not matches:
                matches = self.find_subtractions(
                    rank_limit=rank_limit, keep_connected=keep_connected
                )
            matched = _find_match_by_name(matches, subquiver)
            return self.apply_subtraction(matched)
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
                    templates=subquiver, keep_connected=keep_connected
                )
                if not matches:
                    raise ValueError(
                        "No valid subtraction found for the provided "
                        "template Quiver."
                    )
                return self.apply_subtraction(matches[0])
        else:
            raise ValueError(f"Unsupported subtraction target {subquiver!r}.")

        result = copy.deepcopy(self.quiver)

        # 1. Rank Subtraction
        for q_idx, t_idx in node_map.items():
            t_rank = template.graph.nodes[t_idx]["data"].rank
            result.graph.nodes[q_idx]["data"].rank -= t_rank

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

        # 4. Connect U(1) to restore excess
        self._rebalance(result, remaining_nodes, original_excess)

        # Cleanup
        result.compute_excess()
        result.compute_connection()
        result.drop_zeros()

        return result
