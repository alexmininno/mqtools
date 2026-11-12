"""Quiver deformation engine driving Kraft--Procesi, Higgs, and FI flows.

Implements combinatorial subgraph subtraction for finite, affine, and general
non-necessarily-good quiver templates, together with multi-node
Fayet--Iliopoulos (FI) deformations preserving the Higgs branch dimension.
"""

from __future__ import annotations

import copy
import math
import re
from collections import deque
from collections.abc import Generator, Mapping, Sequence
from fractions import Fraction
from itertools import combinations
from typing import Any

import networkx as nx

from ..generation.dynkin import DynkinDiagram
from ..physics import (
    _compute_gauge_lacing_ratios,
    _unpack_edge_channels,
    _unpack_self_loop_channels,
)
from ..physics import dim_hb as _dim_hb
from ..quiver import Quiver, QuiverNode
from ..utils import _emit_user_warning
from .base import (
    BaseDeformer,
    SubtractionMatch,
    SubtractionMatchList,
    _find_match_by_name,
)
from .subquiver import SubQuiver, SubQuiverIterator


class QuiverDeformer(BaseDeformer):
    """Engine for identifying and performing quiver deformations and FI flows.

    Supports scaled subtractions of finite Dynkin diagrams, affine Dynkin
    diagrams, and arbitrary user-supplied (non-necessarily-good) quiver
    templates with `U(m)` rebalancing, as well as multi-step Fayet--Iliopoulos
    (FI) deformations specified by active gauge node subsets `fi_nodes`.
    """

    def _iter_subtractions(
        self,
        multiplicity: int | None = None,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        include_affine: bool = True,
        check_hb: bool = True,
        *,
        templates: (
            Quiver
            | list[tuple[str, Quiver]]
            | list[Quiver]
            | str
            | list[str]
            | None
        ) = None,
        fi_only: bool = False,
        freeze_rebalancing: bool = False,
        allow_bad_quivers: bool = False,
        allow_bad_leaves: bool = False,
    ) -> Generator[SubtractionMatch]:
        """Yield valid quiver deformations as 5-element SubtractionMatch items.

        Args:
            multiplicity (int | None, optional): Multiplicity factor scaling
                the subtracted template ranks. If `None`, searches over all
                admissible multiplicities from `1` up to the maximum parent
                rank. Defaults to `None`.
            rank_limit (int | None, optional): Maximum algebra rank considered
                when generating candidate Dynkin templates. If `None`, scales
                automatically to `max(10, self.quiver.n)`. Defaults to `None`.
            algebra (str | list[str] | None, optional): Specific algebra label
                or list of labels to restrict the template search. Defaults to
                `None`.
            keep_connected (bool, optional): If `True`, discards subtraction
                results that disconnect the quiver. Defaults to `False`.
            include_affine (bool, optional): If `True`, includes unframed
                affine Dynkin templates alongside finite slices. Ignored when
                `fi_only=True`. Defaults to `True`.
            check_hb (bool, optional): If `True`, enforces Higgs branch
                dimension conservation across the deformation step. Defaults
                to `True`.
            templates (Quiver | list | str | None, optional): Explicit custom
                (non-necessarily-good) template `Quiver`, list of `Quiver`
                objects, or `(name, Quiver)` pairs. Defaults to `None`.
            fi_only (bool, optional): If `True`, restricts built-in template
                generation strictly to finite (non-good) FI templates by
                disabling affine templates. Defaults to `False`.
            freeze_rebalancing (bool, optional): If `True`, excludes nodes
                with `is_rebalancing=True` from template matching and leaves
                their excess unmodified during `U(m)` rebalancing. Defaults to
                `False`.
            allow_bad_quivers (bool, optional): When `check_hb=True`, if
                `False`, returns empty when the parent quiver is `"Bad"`.
                Defaults to `False`.
            allow_bad_leaves (bool, optional): When `check_hb=True`, if
                `False`, discards candidate results classified as `"Bad"`.
                Defaults to `False`.

        Yields:
            SubtractionMatch: Validated 5-tuple deformation match.
        """
        if (
            check_hb
            and not allow_bad_quivers
            and self.quiver.classify_quiver() == "Bad"
        ):
            return

        eff_limit = max(10, self.quiver.n) if rank_limit is None else rank_limit
        eff_affine = False if fi_only else include_affine

        resolved_templates = self._get_templates(
            eff_limit,
            algebra,
            include_affine=eff_affine,
            include_finite=True,
            templates=templates,
        )
        if (
            templates is None
            and any(nm == "C2" for nm, _ in resolved_templates)
            and any(
                d.get("weight", 1) == 2
                and isinstance(d.get("weight", 1), int)
                and not isinstance(d.get("weight", 1), bool)
                for _u, _v, d in self.quiver.graph.edges(data=True)
            )
        ):
            resolved_templates = [
                *resolved_templates,
                (
                    "C2",
                    Quiver(
                        [QuiverNode(rank=2), QuiverNode(rank=1)],
                        [(0, 1, 2)],
                    ),
                ),
            ]
        if not resolved_templates:
            return

        min_sub_nodes = max(
            1, min((t.n for _, t in resolved_templates), default=2)
        )
        if self.quiver.n < min_sub_nodes:
            return

        max_sub_nodes = min(
            self.quiver.n,
            max((t.n for _, t in resolved_templates), default=self.quiver.n),
        )
        if min_sub_nodes > max_sub_nodes:
            return

        it = SubQuiverIterator(
            self.quiver, min_nodes=min_sub_nodes, max_nodes=max_sub_nodes
        )

        if multiplicity is not None:
            multipliers = [multiplicity]
        else:
            max_rank = max((n.rank for n in self.quiver.nodes), default=1)
            multipliers = list(range(1, max_rank + 1))

        templates_by_sig: dict[
            tuple[int, int, tuple[int, ...]], list[tuple[str, Quiver]]
        ] = {}
        for name, template in resolved_templates:
            t_sig = (
                template.n,
                template.graph.number_of_edges(),
                tuple(sorted(d for _, d in template.graph.degree())),
            )
            templates_by_sig.setdefault(t_sig, []).append((name, template))

        seen_subtractions = set()

        for sub in it:
            if not self._is_physically_valid(sub):
                continue
            if freeze_rebalancing and any(
                self.quiver.graph.nodes[idx]["data"].is_rebalancing
                for idx in sub.node_indices
            ):
                continue

            sub_sig = (
                sub.n,
                sub.graph.number_of_edges(),
                tuple(sorted(d for _, d in sub.graph.degree())),
            )
            cand_templates = templates_by_sig.get(sub_sig)
            if not cand_templates:
                continue

            for name, template in cand_templates:
                for mapping in self._match_subgraph(sub, template):
                    for multiplier in multipliers:
                        valid_ranks = True
                        signature = []

                        for q_idx, t_idx in mapping.items():
                            q_data = self.quiver.graph.nodes[q_idx]["data"]
                            t_data = template.graph.nodes[t_idx]["data"]
                            if (
                                q_data.algebra != t_data.algebra
                                or q_data.rank < multiplier * t_data.rank
                            ):
                                valid_ranks = False
                                break
                            signature.append((q_idx, t_data.rank))

                        if valid_ranks:
                            sig_key = (
                                name,
                                tuple(sorted(signature)),
                                multiplier,
                            )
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

                            result = self.apply_subtraction(
                                sub_with_mapping,
                                template,
                                multiplier,
                                check_hb,
                                freeze_rebalancing=freeze_rebalancing,
                                strict_divisibility=True,
                            )
                            if result is not None:
                                if (
                                    check_hb
                                    and not allow_bad_leaves
                                    and result.classify_quiver() == "Bad"
                                ):
                                    continue
                                yield SubtractionMatch(
                                    (
                                        name,
                                        sub_with_mapping,
                                        template,
                                        multiplier,
                                        result,
                                    ),
                                    mode="deform",
                                    deformer=self,
                                    multiplicity=multiplier,
                                    result=result,
                                )

    def find_subtractions(
        self,
        multiplicity: int | None = None,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        include_affine: bool = True,
        check_hb: bool = True,
        *,
        templates: (
            Quiver
            | list[tuple[str, Quiver]]
            | list[Quiver]
            | str
            | list[str]
            | None
        ) = None,
        fi_only: bool = False,
        freeze_rebalancing: bool = False,
        allow_bad_quivers: bool = False,
        allow_bad_leaves: bool = False,
    ) -> SubtractionMatchList:
        """Return all valid quiver deformations (transitions and FI moves).

        A deformation is valid if the target subquiver matches a finite Dynkin,
        affine Dynkin, or user-supplied template and the node ranks satisfy
        `rank(q) >= multiplicity * rank(t)`. Each element is a
        `SubtractionMatch` that unpacks as `(algebra_name, subquiver_obj,
        template_quiver, multiplier, result_quiver)` and exposes `.name`,
        `.nodes`, `.mapping`, `.template`, `.mode`, `.multiplicity`, `.result`,
        and `.apply()`.

        Args:
            multiplicity (int | None, optional): Fixed multiplier `m`. If
                `None`, sweeps from `1` up to the maximum parent node rank.
            rank_limit (int | None, optional): Maximum rank size of Dynkin
                templates to consider. If `None`, scales automatically to
                `max(10, self.quiver.n)`. Defaults to `None`.
            algebra (str | list[str] | None, optional): Specific algebra
                families or slice names to search for.
            keep_connected (bool): If `True`, retain only deformations that do
                not disconnect the parent quiver. Defaults to `False`.
            include_affine (bool): Whether to include affine templates.
                Defaults to `True`.
            check_hb (bool): If `True`, filters out transitions that alter the
                quaternionic Higgs branch dimension. Defaults to `True`.
            templates (Quiver | list | str | None, optional): Custom
                (non-necessarily-good) template `Quiver`, list of `Quiver`
                objects, or `(name, Quiver)` pairs. Defaults to `None`.
            fi_only (bool): If `True`, restricts built-in templates strictly
                to finite (non-good) FI templates (`include_affine=False`).
                Defaults to `False`.
            freeze_rebalancing (bool): If `True`, freezes existing rebalancing
                nodes (`is_rebalancing=True`) during matching and `U(m)` excess
                restoration for multi-step FI deformations. Defaults to
                `False`.
            allow_bad_quivers (bool): When `check_hb=True`, if `False`, returns
                an empty list when the parent quiver is `"Bad"`. Defaults to
                `False`.
            allow_bad_leaves (bool): When `check_hb=True`, if `False`, discards
                candidate results classified as `"Bad"`. Defaults to `False`.

        Returns:
            SubtractionMatchList: List of valid `SubtractionMatch` instances.
        """
        return SubtractionMatchList(
            self._iter_subtractions(
                multiplicity=multiplicity,
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                include_affine=include_affine,
                check_hb=check_hb,
                templates=templates,
                fi_only=fi_only,
                freeze_rebalancing=freeze_rebalancing,
                allow_bad_quivers=allow_bad_quivers,
                allow_bad_leaves=allow_bad_leaves,
            )
        )

    @staticmethod
    def _count_unit_adjoint_loops(quiver: Quiver, node_idx: int) -> int:
        """Count charge-1 adjoint self-loops attached to `node_idx`.

        Args:
            quiver (Quiver): Active quiver graph.
            node_idx (int): Vertex identifier in `quiver.graph`.

        Returns:
            int: Total multiplicity of unit-charge adjoint self-loops on
                `node_idx`.
        """
        if not quiver.graph.has_edge(node_idx, node_idx):
            return 0
        w = quiver.graph[node_idx][node_idx].get("weight", 1)
        alg = quiver.graph.nodes[node_idx]["data"].algebra
        return sum(
            mult_s
            for mult_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(w, alg)
            if rep_s in (None, "adjoint") and abs(q_s) == 1 and not tr_s
        )

    @staticmethod
    def _unit_edge_multiplicity(quiver: Quiver, u: int, v: int) -> int | None:
        """Return unit-charge bifundamental multiplicity between `u` and `v`.

        Args:
            quiver (Quiver): Active quiver graph.
            u (int): First gauge node index.
            v (int): Second gauge node index (`u != v`).

        Returns:
            int | None: Total multiplicity if `(u, v)` is present and every
                channel has unit charges `(1, 1)`, `0` if absent, or `None` if
                any channel carries non-unit charges.
        """
        if u == v or not quiver.graph.has_edge(u, v):
            return 0
        w = quiver.graph[u][v].get("weight", 1)
        nu = quiver.graph.nodes[u]["data"]
        nv = quiver.graph.nodes[v]["data"]
        total = 0
        for mult_e, q_u, q_v in _unpack_edge_channels(
            w, u, v, nu.is_flavor, nv.is_flavor
        ):
            if mult_e <= 0:
                continue
            if q_u != 1 or q_v != 1:
                return None
            total += mult_e
        return total

    @classmethod
    def _compute_fi_loop_count(
        cls, quiver: Quiver, s_vec: Mapping[int, int]
    ) -> int | None:
        """Compute rebalancing adjoint self-loop count `h_loops(s)`.

        Evaluates `1 + sum_{u<v} w_{uv} s_u s_v + sum_u ell_u s_u^2 - sum_u
        s_u^2` on the subtracted rank vector `s_vec`. Returns `None` if two
        nodes in `supp(s_vec)` are joined by a non-simply-laced edge.

        Args:
            quiver (Quiver): Active unitary quiver before subtraction.
            s_vec (Mapping[int, int]): Unscaled positive integer template ranks
                keyed by parent node index.

        Returns:
            int | None: Adjoint loop count `h_loops`, or `None` if `supp(s_vec)`
                spans a non-unit-charge bond.
        """
        supp = [idx for idx, val in s_vec.items() if val > 0]
        if not supp:
            return 0
        supp_set = set(supp)
        edge_term = 0
        for u, v in quiver.graph.edges():
            if u == v or u not in supp_set or v not in supp_set:
                continue
            w_uv = cls._unit_edge_multiplicity(quiver, u, v)
            if w_uv is None:
                return None
            edge_term += w_uv * s_vec[u] * s_vec[v]
        loop_term = sum(
            cls._count_unit_adjoint_loops(quiver, u) * (s_vec[u] ** 2)
            for u in supp
        )
        diag_term = sum(s_vec[u] ** 2 for u in supp)
        return 1 + edge_term + loop_term - diag_term

    @classmethod
    def _apply_raw_step_with_map(
        cls,
        quiver: Quiver,
        template: Quiver,
        mapping: dict[int, int],
        multiplicity: int,
        *,
        freeze_rebalancing: bool = True,
        attach_fi_loops: bool = False,
    ) -> tuple[Quiver, dict[int, int]] | None:
        """Apply one scaled subtraction step and track post-prune node indices.

        Args:
            quiver (Quiver): Active unitary quiver before this step.
            template (Quiver): Template quiver to subtract.
            mapping (dict[int, int]): Node index map `{q_idx: t_idx}`.
            multiplicity (int): Positive integer scaling factor `m`.
            freeze_rebalancing (bool): If `True`, do not connect the new `U(m)`
                rebalancing node to prior rebalancing nodes. Defaults to
                `True`.
            attach_fi_loops (bool): If `True`, attach `h_loops(s)` adjoint
                self-loops to the `U(m)` rebalancing node so multi-edge and
                adjoint-loop FI moves conserve `n_H - n_V`. Defaults to
                `False`.

        Returns:
            tuple[Quiver, dict[int, int]] | None: Pair `(result, index_map)`
                mapping surviving old node indices to new post-`drop_zeros`
                indices, or `None` if ranks go negative, `h_loops < 0`, or
                positive excess deficits are not divisible by `multiplicity`.
        """
        s_vec: dict[int, int] = {}
        for q_idx, t_idx in mapping.items():
            t_rank = template.graph.nodes[t_idx]["data"].rank
            if t_rank > 0:
                s_vec[q_idx] = t_rank

        h_loops = 0
        if attach_fi_loops:
            h_calc = cls._compute_fi_loop_count(quiver, s_vec)
            if h_calc is None or h_calc < 0:
                return None
            h_loops = h_calc

        quiver.compute_excess()
        pre_ratios, _, _ = _compute_gauge_lacing_ratios(quiver)
        res = copy.deepcopy(quiver)
        for q_idx, t_rank in s_vec.items():
            new_rank = res.graph.nodes[q_idx]["data"].rank - (
                multiplicity * t_rank
            )
            if new_rank < 0:
                return None
            res.graph.nodes[q_idx]["data"].rank = new_rank

        remaining_nodes = [
            i
            for i in res.graph.nodes()
            if not res.graph.nodes[i]["data"].is_flavor
            and not (
                freeze_rebalancing and res.graph.nodes[i]["data"].is_rebalancing
            )
        ]

        um_idx = res.n
        um_node = QuiverNode(rank=multiplicity, is_rebalancing=True)
        res.graph.add_node(um_idx, data=um_node)
        if attach_fi_loops and h_loops > 0:
            res.add_edge(um_idx, um_idx, h_loops)
        res.compute_excess()

        orig_excess = {
            i: quiver.graph.nodes[i]["data"].excess_number
            for i in remaining_nodes
        }

        for i in remaining_nodes:
            new_n = res.graph.nodes[i]["data"].N
            if new_n <= 0:
                continue
            target = orig_excess[i]
            current = res.graph.nodes[i]["data"].excess_number
            diff = int(target - current)
            orig_n = quiver.graph.nodes[i]["data"].N
            if orig_n >= 2 and new_n == 1:
                diff -= 2 * cls._count_unit_adjoint_loops(quiver, i)
            if diff > 0:
                if diff % multiplicity != 0:
                    return None
                weight = diff // multiplicity
                if weight > 0:
                    r_i = pre_ratios.get(i, Fraction(1, 1))
                    k_i = int(r_i) if r_i.denominator == 1 and r_i > 1 else 1
                    edge_w: Any = weight if k_i == 1 else (weight, 1, k_i)
                    res.add_edge(i, um_idx, edge_w)

        surviving = sorted(
            idx for idx, d in res.graph.nodes(data=True) if d["data"].N > 0
        )
        index_map = {
            old_idx: new_idx for new_idx, old_idx in enumerate(surviving)
        }
        res.drop_zeros()
        res.compute_excess()
        res.compute_connection()
        return res, index_map

    @classmethod
    def _iter_fi_a_paths(
        cls,
        quiver: Quiver,
        start: int,
        end: int,
        min_rank: int,
        *,
        freeze_rebalancing: bool = True,
        forbidden: set[int] | None = None,
    ) -> list[list[int]]:
        """Enumerate chordless unit-charge gauge paths of rank >= `min_rank`.

        Args:
            quiver (Quiver): Active quiver graph.
            start (int): Starting gauge node index.
            end (int): Target gauge node index.
            min_rank (int): Minimum required gauge rank along the chain.
            freeze_rebalancing (bool): If `True`, forbid traversing nodes with
                `is_rebalancing=True`. Defaults to `True`.
            forbidden (set[int] | None): Optional set of excluded node indices.
                Defaults to `None`.

        Returns:
            list[list[int]]: Inclusion-minimal simple paths `[start, ..., end]`
                ordered by length.
        """
        blocked = forbidden or set()
        g = quiver.graph
        valid_nodes: set[int] = set()
        for idx in g.nodes():
            if idx in blocked:
                continue
            nd = g.nodes[idx]["data"]
            if nd.is_flavor or nd.algebra != "U" or nd.rank < min_rank:
                continue
            if freeze_rebalancing and nd.is_rebalancing:
                continue
            valid_nodes.add(idx)

        if start not in valid_nodes or end not in valid_nodes:
            return []
        if start == end:
            return [[start]]

        adj: dict[int, list[int]] = {u: [] for u in valid_nodes}
        for u, v in g.edges():
            if u == v or u not in valid_nodes or v not in valid_nodes:
                continue
            w_uv = cls._unit_edge_multiplicity(quiver, u, v)
            if w_uv is not None and w_uv >= 1:
                adj[u].append(v)
                adj[v].append(u)
        for u in adj:
            adj[u].sort()

        results: list[list[int]] = []
        queue: deque[list[int]] = deque([[start]])
        max_paths = 64
        while queue and len(results) < max_paths:
            path = queue.popleft()
            curr = path[-1]
            if curr == end:
                results.append(path)
                continue
            prior_non_adj = set(path[:-1])
            for nb in adj[curr]:
                if nb in path:
                    continue
                if any(p in prior_non_adj for p in adj[nb]):
                    continue
                queue.append([*path, nb])
        return results

    @classmethod
    def _find_fi_a_path(
        cls,
        quiver: Quiver,
        start: int,
        end: int,
        min_rank: int,
        *,
        freeze_rebalancing: bool = True,
        forbidden: set[int] | None = None,
    ) -> list[int] | None:
        """Find shortest unit-charge gauge path of rank >= `min_rank`.

        Args:
            quiver (Quiver): Active quiver graph.
            start (int): Starting gauge node index.
            end (int): Target gauge node index.
            min_rank (int): Minimum required gauge rank along the chain.
            freeze_rebalancing (bool): If `True`, forbid traversing nodes with
                `is_rebalancing=True`. Defaults to `True`.
            forbidden (set[int] | None): Optional set of excluded node indices.
                Defaults to `None`.

        Returns:
            list[int] | None: Shortest valid node path `[start, ..., end]`, or
                `None` if no valid chain exists.
        """
        paths = cls._iter_fi_a_paths(
            quiver,
            start,
            end,
            min_rank,
            freeze_rebalancing=freeze_rebalancing,
            forbidden=forbidden,
        )
        return paths[0] if paths else None

    @classmethod
    def _build_template_from_s_vec(
        cls, quiver: Quiver, s_vec: Mapping[int, int]
    ) -> tuple[Quiver, dict[int, int]]:
        """Construct an induced unitary template quiver from rank vector `s`.

        Args:
            quiver (Quiver): Parent quiver providing edge structure.
            s_vec (Mapping[int, int]): Unscaled positive integer template ranks
                on parent gauge nodes.

        Returns:
            tuple[Quiver, dict[int, int]]: Pair `(template_quiver, mapping)`
                with `{parent_idx: template_idx}`.
        """
        supp = sorted(idx for idx, val in s_vec.items() if val > 0)
        mapping = {q_idx: loc_idx for loc_idx, q_idx in enumerate(supp)}
        t_nodes = [QuiverNode(rank=int(s_vec[q_idx])) for q_idx in supp]
        t_edges: list[tuple[int, int, Any]] = []
        for u, v, d in quiver.graph.edges(data=True):
            if u in mapping and v in mapping:
                t_edges.append((mapping[u], mapping[v], d.get("weight", 1)))
        return Quiver(t_nodes, t_edges), mapping

    @classmethod
    def _iter_fi_d_mappings(
        cls,
        quiver: Quiver,
        u_small: int,
        v_large: int,
        multiplicity: int,
        *,
        freeze_rebalancing: bool = True,
    ) -> Generator[tuple[Quiver, dict[int, int]]]:
        """Yield `(template, mapping)` embeddings for `(m, 2m)` D-type flows.

        Supports both adjacent `(m, 2m)` pairs and non-adjacent `(m, 2m)` pairs
        joined by a rank `>= m` unitary tail `u_small - ... - v_large`, walking
        along a rank `>= 2*m` spine from `v_large` to any junction admitting
        two distinct non-used neighbors of rank `>= m` (or treating `u_small`
        itself as one of the fork leaves when `v_large` already has another
        rank `>= m` leaf and a rank `>= m` tail).

        Args:
            quiver (Quiver): Active quiver graph.
            u_small (int): Endpoint node index subtracted at rank `m`.
            v_large (int): Spine node index subtracted at rank `2*m`.
            multiplicity (int): Rank multiplier `m`.
            freeze_rebalancing (bool): If `True`, skip rebalancing nodes.
                Defaults to `True`.

        Yields:
            tuple[Quiver, dict[int, int]]: Template quiver and parent-to-local
                mapping `{q_idx: t_idx}`.
        """
        g = quiver.graph
        if u_small not in g or v_large not in g:
            return
        u_data = g.nodes[u_small]["data"]
        v_data = g.nodes[v_large]["data"]
        if (
            u_data.is_flavor
            or v_data.is_flavor
            or u_data.algebra != "U"
            or v_data.algebra != "U"
        ):
            return
        if freeze_rebalancing and (
            u_data.is_rebalancing or v_data.is_rebalancing
        ):
            return
        if u_data.rank < multiplicity or v_data.rank < 2 * multiplicity:
            return

        tail_paths = cls._iter_fi_a_paths(
            quiver,
            u_small,
            v_large,
            multiplicity,
            freeze_rebalancing=freeze_rebalancing,
        )
        if not tail_paths:
            return

        seen_vecs: set[tuple[tuple[int, int], ...]] = set()
        for tail in tail_paths:
            tail_only = tail[:-1]
            queue: deque[list[int]] = deque([[v_large]])
            while queue:
                spine = queue.popleft()
                end_node = spine[-1]
                used = {*tail_only, *spine}

                fork_candidates = []
                for nb in sorted(g.neighbors(end_node)):
                    if nb in used:
                        continue
                    w_en = cls._unit_edge_multiplicity(quiver, end_node, nb)
                    if w_en != 1:
                        continue
                    nb_data = g.nodes[nb]["data"]
                    if (
                        nb_data.is_flavor
                        or nb_data.algebra != "U"
                        or nb_data.rank < multiplicity
                    ):
                        continue
                    if freeze_rebalancing and nb_data.is_rebalancing:
                        continue
                    fork_candidates.append(nb)

                if len(fork_candidates) >= 2:
                    for f1, f2 in combinations(fork_candidates, 2):
                        s_vec: dict[int, int] = dict.fromkeys(tail_only, 1)
                        for s_id in spine:
                            s_vec[s_id] = 2
                        s_vec[f1] = 1
                        s_vec[f2] = 1
                        key = tuple(sorted(s_vec.items()))
                        if key in seen_vecs:
                            continue
                        seen_vecs.add(key)
                        if len(tail_only) == 1:
                            d_rank = len(spine) + 3
                            d_tmpl = DynkinDiagram.get_dn(d_rank)
                            d_map: dict[int, int] = {tail_only[0]: 0}
                            for s_idx, s_node in enumerate(spine, start=1):
                                d_map[s_node] = s_idx
                            d_map[f1] = d_rank - 2
                            d_map[f2] = d_rank - 1
                            yield d_tmpl, d_map
                        else:
                            yield cls._build_template_from_s_vec(quiver, s_vec)

                for nb in fork_candidates:
                    if g.nodes[nb]["data"].rank >= 2 * multiplicity:
                        queue.append([*spine, nb])

    @classmethod
    def _solve_2node_fi_extremal(
        cls,
        quiver: Quiver,
        u: int,
        v: int,
        *,
        freeze_rebalancing: bool = True,
    ) -> tuple[int, list[dict[int, int]], bool]:
        """Solve for pointwise-minimal 2-node FI subtraction vectors `min S`.

        For active unitary gauge nodes `(u, v)` with ranks `(r_u, r_v)`, sets
        `m = gcd(r_u, r_v)`, `a_u = r_u // m`, `a_v = r_v // m` and finds all
        inclusion/pointwise minimal connected vectors `0 <= s_w <= N_w // m`
        satisfying `s_u = a_u`, `s_v = a_v`, non-negative inactive rebalancing
        `d_w(s) >= 0` for `w != u, v` with `s_w > 0`, active full-rank bounds
        on `u` and `v`, and `h_loops(s) >= 0`.

        Args:
            quiver (Quiver): Parent unitary quiver.
            u (int): First active gauge node index.
            v (int): Second active gauge node index.
            freeze_rebalancing (bool): If `True`, exclude prior rebalancing
                nodes (`is_rebalancing=True`). Defaults to `True`.

        Returns:
            tuple[int, list[dict[int, int]], bool]: Triple `(m, min_vectors,
                complete)` giving the gcd multiplicity `m`, pointwise-minimal
                vectors `s`, and whether the search completed exhaustively.
        """
        r_u, r_v = quiver[u].rank, quiver[v].rank
        m = math.gcd(r_u, r_v)
        a_u, a_v = r_u // m, r_v // m

        avail = [
            i
            for i in sorted(quiver.graph.nodes())
            if not quiver.graph.nodes[i]["data"].is_flavor
            and quiver.graph.nodes[i]["data"].algebra == "U"
            and not (
                freeze_rebalancing
                and quiver.graph.nodes[i]["data"].is_rebalancing
            )
            and quiver.graph.nodes[i]["data"].rank >= m
        ]
        if u not in avail or v not in avail:
            return m, [], True

        avail_set = set(avail)
        w_map: dict[int, dict[int, int]] = {i: {} for i in avail}
        ell_map: dict[int, int] = {
            i: cls._count_unit_adjoint_loops(quiver, i) for i in avail
        }
        for x, y in quiver.graph.edges():
            if x == y or x not in avail_set or y not in avail_set:
                continue
            w_xy = cls._unit_edge_multiplicity(quiver, x, y)
            if w_xy is not None and w_xy > 0:
                w_map[x][y] = w_xy
                w_map[y][x] = w_xy

        # Fast exact characterization when (a_u, a_v) == (1, 1)
        if a_u == 1 and a_v == 1:
            paths = cls._iter_fi_a_paths(
                quiver, u, v, m, freeze_rebalancing=freeze_rebalancing
            )
            vecs = [dict.fromkeys(p, 1) for p in paths]
            return m, vecs, True

        ub: dict[int, int] = {i: quiver[i].rank // m for i in avail}
        ub[u] = a_u
        ub[v] = a_v

        changed = True
        while changed:
            changed = False
            for w in avail:
                if w in (u, v) or ub[w] == 0:
                    continue
                if ell_map[w] == 0:
                    max_nb = (
                        sum(w_ij * ub[j] for j, w_ij in w_map[w].items()) // 2
                    )
                    if max_nb < ub[w]:
                        ub[w] = max(0, max_nb)
                        changed = True

        active_avail = {i for i in avail if ub[i] > 0}
        if u not in active_avail or v not in active_avail:
            return m, [], True

        sub_g = nx.Graph()
        for i in active_avail:
            sub_g.add_node(i)
            for j, w_ij in w_map[i].items():
                if j in active_avail and i < j and w_ij > 0:
                    sub_g.add_edge(i, j, weight=w_ij)

        if not nx.has_path(sub_g, u, v):
            return m, [], True
        comp_nodes = sorted(nx.node_connected_component(sub_g, u))
        sub_g = sub_g.subgraph(comp_nodes).copy()
        w_sub: dict[int, dict[int, int]] = {
            i: {j: w_map[i][j] for j in sub_g.neighbors(i)} for i in comp_nodes
        }

        if (
            sum(w_ij * ub[j] for j, w_ij in w_sub[u].items())
            + 2 * ell_map[u] * a_u
            < a_u
        ):
            return m, [], True
        if (
            sum(w_ij * ub[j] for j, w_ij in w_sub[v].items())
            + 2 * ell_map[v] * a_v
            < a_v
        ):
            return m, [], True

        shortest_uv = nx.shortest_path(sub_g, u, v)
        seen_ord = set(shortest_uv)
        order = list(shortest_uv)
        bfs_q: deque[int] = deque(shortest_uv)
        while bfs_q:
            curr = bfs_q.popleft()
            for nb in sorted(w_sub[curr]):
                if nb not in seen_ord:
                    seen_ord.add(nb)
                    order.append(nb)
                    bfs_q.append(nb)

        pos = {nid: idx for idx, nid in enumerate(order)}
        must_pos: set[int] = {u, v}
        for cand in comp_nodes:
            if cand in (u, v):
                continue
            tmp_g = sub_g.copy()
            tmp_g.remove_node(cand)
            if not nx.has_path(tmp_g, u, v):
                must_pos.add(cand)

        parent_cut: dict[int, int] = {}
        for cand in comp_nodes:
            if cand in (u, v):
                continue
            earlier_nbs = [nb for nb in w_sub[cand] if pos[nb] < pos[cand]]
            tmp_g = sub_g.copy()
            for enb in earlier_nbs:
                tmp_g.remove_node(enb)
            if (
                len(earlier_nbs) == 1
                and cand in tmp_g
                and not (
                    (u in tmp_g and nx.has_path(tmp_g, cand, u))
                    or (v in tmp_g and nx.has_path(tmp_g, cand, v))
                )
            ):
                parent_cut[cand] = earlier_nbs[0]

        checks_at: list[list[int]] = [[] for _ in order]
        for y in comp_nodes:
            last_idx = max([pos[y], *(pos[nb] for nb in w_sub[y])])
            checks_at[last_idx].append(y)

        # For each node at step idx, identify neighbors `y` for which `node`
        # is the final unassigned neighbor (`last_idx == idx` and `pos[y] <
        # idx`) so `d_y >= 0` provides a direct lower bound on `s[node]`.
        lb_drivers: list[list[tuple[int, int]]] = [[] for _ in order]
        for idx, node in enumerate(order):
            for y in checks_at[idx]:
                if y != node and y not in (u, v) and node in w_sub[y]:
                    lb_drivers[idx].append((y, w_sub[y][node]))

        cur_s: dict[int, int] = {}
        valid_vecs: list[dict[int, int]] = []
        visits = 0
        max_visits = 60_000
        exhausted = True

        def _node_ok(y: int) -> bool:
            """Check balance/rank inequality on fully assigned node `y`.

            Args:
                y (int): Node index whose closed neighborhood is assigned.

            Returns:
                bool: `True` if `y` satisfies the FI-meson rank condition.
            """
            sy = cur_s[y]
            nb_sum = sum(w_ij * cur_s[j] for j, w_ij in w_sub[y].items())
            if y == u:
                return nb_sum + 2 * ell_map[u] * a_u >= a_u
            if y == v:
                return nb_sum + 2 * ell_map[v] * a_v >= a_v
            if sy == 0:
                return True
            return nb_sum + 2 * (ell_map[y] - 1) * sy >= 0

        def _dfs(idx: int) -> None:
            """Depth-first branch-and-bound over ordered gauge nodes.

            Args:
                idx (int): Current position in `order`.
            """
            nonlocal visits, exhausted
            if visits >= max_visits:
                exhausted = False
                return
            visits += 1

            if idx == len(order):
                supp_nodes = [k for k, val in cur_s.items() if val > 0]
                if len(supp_nodes) < 2 or not nx.is_connected(
                    sub_g.subgraph(supp_nodes)
                ):
                    return
                h_val = cls._compute_fi_loop_count(quiver, cur_s)
                if h_val is not None and h_val >= 0:
                    valid_vecs.append(
                        {k: val for k, val in cur_s.items() if val > 0}
                    )
                return

            node = order[idx]
            if node == u:
                lo, hi = a_u, a_u
            elif node == v:
                lo, hi = a_v, a_v
            elif node in parent_cut and cur_s[parent_cut[node]] == 0:
                lo, hi = 0, 0
            else:
                lo = 1 if node in must_pos else 0
                hi = ub[node]
                for y, w_yn in lb_drivers[idx]:
                    sy = cur_s[y]
                    if sy > 0:
                        other_sum = sum(
                            w_yj * cur_s[j]
                            for j, w_yj in w_sub[y].items()
                            if j != node
                        )
                        req = 2 * (1 - ell_map[y]) * sy - other_sum
                        if req > 0:
                            lo = max(lo, (req + w_yn - 1) // w_yn)

            if lo > hi:
                return

            for val in range(lo, hi + 1):
                cur_s[node] = val
                if all(_node_ok(y) for y in checks_at[idx]):
                    _dfs(idx + 1)
                del cur_s[node]

        _dfs(0)

        valid_vecs.sort(key=lambda d: (sum(d.values()), sorted(d.items())))
        minimal: list[dict[int, int]] = []
        for cand_v in valid_vecs:
            if any(
                all(m_v.get(k, 0) <= cand_v.get(k, 0) for k in m_v)
                for m_v in minimal
            ):
                continue
            minimal.append(cand_v)
        return m, minimal, exhausted

    @classmethod
    def _iter_weighted_fi_cascades(
        cls,
        quiver: Quiver,
        zeta_map: dict[int, int],
        *,
        max_states: int = 96,
    ) -> list[Quiver]:
        """Execute frozen multi-step FI cascades for weighted FI vectors.

        Given an active unitary gauge map `{node_idx: zeta_i}` satisfying
        `sum_i N_i * zeta_i == 0`, iteratively pairs a positive-FI node and a
        negative-FI node of minimum `N_i * |zeta_i|` weight (or minimum rank
        along a valid path), applies a frozen `U(m)` FI subtraction, and
        updates residual FI weights until all active weights vanish.

        Args:
            quiver (Quiver): Starting unitary quiver.
            zeta_map (dict[int, int]): Non-zero integer FI weights keyed by
                gauge node index (`sum_i N_i * zeta_i == 0`).
            max_states (int): Upper bound on intermediate branch states.
                Defaults to 96.

        Returns:
            list[Quiver]: Candidate terminal quivers after exhausting FI flow.
        """
        results: list[Quiver] = []
        visited_states = 0

        def _rec(cur_q: Quiver, cur_z: dict[int, int]) -> None:
            """Recursively reduce active positive/negative FI node pairs.

            Args:
                cur_q (Quiver): Current intermediate quiver.
                cur_z (dict[int, int]): Active `{node_idx: zeta_i}` map.
            """
            nonlocal visited_states
            if visited_states >= max_states:
                return
            visited_states += 1

            active = {
                idx: z
                for idx, z in cur_z.items()
                if z != 0 and idx in cur_q.graph and cur_q[idx].rank > 0
            }
            if not active:
                results.append(cur_q)
                return

            pos_nodes = sorted(
                (i for i, z in active.items() if z > 0),
                key=lambda i: (cur_q[i].rank * active[i], cur_q[i].rank, i),
            )
            neg_nodes = sorted(
                (i for i, z in active.items() if z < 0),
                key=lambda i: (cur_q[i].rank * (-active[i]), cur_q[i].rank, i),
            )
            if not pos_nodes or not neg_nodes:
                return

            if len(pos_nodes) == 1 and len(neg_nodes) == 1:
                u_p, v_n = pos_nodes[0], neg_nodes[0]
                m_val, vecs, _ = cls._solve_2node_fi_extremal(
                    cur_q, u_p, v_n, freeze_rebalancing=True
                )
                for s_vec in vecs:
                    tmpl, mp = cls._build_template_from_s_vec(cur_q, s_vec)
                    step = cls._apply_raw_step_with_map(
                        cur_q,
                        tmpl,
                        mp,
                        m_val,
                        freeze_rebalancing=True,
                        attach_fi_loops=True,
                    )
                    if step is not None:
                        results.append(step[0])
                return

            # Pair smallest-flux node against compatible opposite-sign targets
            choose_pos = (
                cur_q[pos_nodes[0]].rank * active[pos_nodes[0]]
                <= cur_q[neg_nodes[0]].rank * (-active[neg_nodes[0]])
            )
            src_list = pos_nodes[:2] if choose_pos else neg_nodes[:2]
            dst_list = neg_nodes if choose_pos else pos_nodes

            for src in src_list:
                z_src = abs(active[src])
                r_src = cur_q[src].rank
                for dst in dst_list:
                    z_dst = abs(active[dst])
                    r_dst = cur_q[dst].rank
                    if z_src == z_dst and r_src <= r_dst:
                        m_step = r_src
                        other_active = set(active) - {src, dst}
                        forbid = {
                            x
                            for x in other_active
                            if cur_q[x].rank < m_step + 1
                        }
                        paths = cls._iter_fi_a_paths(
                            cur_q,
                            src,
                            dst,
                            m_step,
                            freeze_rebalancing=True,
                            forbidden=forbid,
                        )
                        for path in paths[:4]:
                            t_an = DynkinDiagram.get_an(len(path))
                            mp_an = {
                                nid: pos_i for pos_i, nid in enumerate(path)
                            }
                            step = cls._apply_raw_step_with_map(
                                cur_q,
                                t_an,
                                mp_an,
                                m_step,
                                freeze_rebalancing=True,
                                attach_fi_loops=True,
                            )
                            if step is None:
                                continue
                            nxt_q, idx_map = step
                            nxt_z: dict[int, int] = {}
                            for old_i, z_val in active.items():
                                if old_i == src:
                                    continue
                                if old_i == dst and r_dst == m_step:
                                    continue
                                if old_i in idx_map:
                                    nxt_z[idx_map[old_i]] = z_val
                            _rec(nxt_q, nxt_z)
                    elif r_src * z_src <= r_dst * z_dst and (
                        (r_src * z_src) % z_dst == 0
                    ):
                        d_rank_sub = (r_src * z_src) // z_dst
                        m_gcd = math.gcd(r_src, d_rank_sub)
                        if r_src == d_rank_sub:
                            continue
                        # Build a virtual subproblem where `dst` is capped at
                        # `d_rank_sub` by temporarily adjusting its rank copy.
                        virt_q = copy.deepcopy(cur_q)
                        virt_q.graph.nodes[dst]["data"].rank = d_rank_sub
                        _, vecs, _ = cls._solve_2node_fi_extremal(
                            virt_q, src, dst, freeze_rebalancing=True
                        )
                        for s_vec in vecs[:4]:
                            tmpl, mp = cls._build_template_from_s_vec(
                                cur_q, s_vec
                            )
                            step = cls._apply_raw_step_with_map(
                                cur_q,
                                tmpl,
                                mp,
                                m_gcd,
                                freeze_rebalancing=True,
                                attach_fi_loops=True,
                            )
                            if step is None:
                                continue
                            nxt_q, idx_map = step
                            nxt_z = {}
                            for old_i, z_val in active.items():
                                if old_i == src:
                                    continue
                                if old_i == dst and r_dst == d_rank_sub:
                                    continue
                                if old_i in idx_map:
                                    nxt_z[idx_map[old_i]] = z_val
                            _rec(nxt_q, nxt_z)

        _rec(quiver, zeta_map)
        return results

    @staticmethod
    def _pack_disjoint_quivers(branches: list[Quiver]) -> Quiver:
        """Pack multiple branch quivers into a disjoint-union `Quiver`.

        Args:
            branches (list[Quiver]): Non-empty list of deformed branch quivers.

        Returns:
            Quiver: Single branch when `len(branches) == 1`, or disjoint union
                preserving node metadata, edges, and hyperedges otherwise.
        """
        if len(branches) == 1:
            return branches[0]

        nodes: list[QuiverNode] = []
        edges: list[tuple[int, int, Any]] = []
        hyperedges: list[dict[str, Any]] = []
        offset = 0
        for br in branches:
            idx_remap: dict[int, int] = {}
            for loc_i, orig_id in enumerate(sorted(br.graph.nodes())):
                idx_remap[orig_id] = offset + loc_i
                nodes.append(copy.deepcopy(br.graph.nodes[orig_id]["data"]))
            for u, v, d in br.graph.edges(data=True):
                edges.append((idx_remap[u], idx_remap[v], d.get("weight", 1)))
            for he in br.graph.graph.get("hyperedges", []):
                he_copy = copy.deepcopy(he)
                he_copy["nodes"] = tuple(idx_remap[n] for n in he["nodes"])
                hyperedges.append(he_copy)
            offset += len(idx_remap)

        return Quiver(
            nodes,
            edges,
            graph_type=branches[0].graph_type,
            hyperedges=hyperedges or None,
        )

    def deform_fi_branches(
        self,
        fi_nodes: Sequence[int] | Mapping[int, int],
        *,
        check_hb: bool = True,
        reset_flags: bool = True,
    ) -> list[Quiver]:
        """Compute all non-isomorphic extremal IR branches of an FI deformation.

        Supports:
        - Arbitrary 2-node unitary FI deformations `(u, v)` of any gauge ranks
          `(r_u, r_v)` via the exact extremal FI-meson solver (`min S`),
          including non-adjacent `(m, 2m)` D-type flows, general `(a_u, a_v)`
          multi-branch E-type flows, and multi-edge/adjoint-loop free
          hypermultiplet production.
        - 3-node balanced-tail (`2 * N_b = N_u + N_w`) and additive
          (`N_u + N_v = N_w`) flows.
        - 4-node balanced central trivalent junctions
          (`2 * N_b = N_a + N_c + N_d`).
        - General `k`-node (`k >= 3`, including `k >= 5`) additive/partition
          flows (`sum_{i in A} N_i = sum_{j in B} N_j`) and explicit weighted
          FI dictionaries `{node_idx: zeta_i}` satisfying
          `sum_i N_i * zeta_i == 0`.

        Args:
            fi_nodes (Sequence[int] | Mapping[int, int]): Either a sequence of
                `>= 2` distinct unitary gauge node indices or a mapping
                `{node_idx: zeta_i}` of non-zero integer FI parameters.
            check_hb (bool): If `True`, retains only branches whose quaternionic
                Higgs branch dimension equals `self.quiver.dim_hb()`. Defaults
                to `True`.
            reset_flags (bool): If `True`, clears `is_rebalancing` flags on all
                returned branch quivers. Defaults to `True`.

        Returns:
            list[Quiver]: Non-empty list of non-isomorphic deformed `Quiver`
                branches.

        Raises:
            ValueError: If `fi_nodes` has fewer than 2 active nodes, contains
                duplicates or non-unitary/flavor nodes, violates FI neutrality
                or rank rules, or admits no `dim_hb`-preserving deformation.
        """
        q0 = self.quiver
        explicit_zeta: dict[int, int] | None = None
        if isinstance(fi_nodes, Mapping):
            explicit_zeta = {
                int(k): int(v) for k, v in fi_nodes.items() if int(v) != 0
            }
            nodes_seq = list(explicit_zeta.keys())
        else:
            nodes_seq = [int(i) for i in fi_nodes]

        if len(nodes_seq) < 2 or len(set(nodes_seq)) != len(nodes_seq):
            raise ValueError(
                "fi_nodes must contain at least 2 distinct gauge node "
                f"indices, got {nodes_seq}."
            )

        for idx in nodes_seq:
            if idx not in q0.graph:
                raise ValueError(f"Node index {idx} not found in quiver.")
            nd = q0.graph.nodes[idx]["data"]
            if nd.is_flavor or nd.algebra != "U":
                raise ValueError(
                    f"FI node {idx} ({nd}) must be a unitary gauge node."
                )

        if explicit_zeta is not None:
            flux_sum = sum(q0[i].rank * z for i, z in explicit_zeta.items())
            if flux_sum != 0:
                raise ValueError(
                    "Weighted fi_nodes must satisfy sum_i N_i * zeta_i == 0; "
                    f"got sum={flux_sum} for {explicit_zeta}."
                )

        orig_hb = _dim_hb(q0, warn=False)
        parent_is_bad = q0.classify_quiver() == "Bad"
        branches: list[Quiver] = []

        def _hb_ok(cand_q: Quiver) -> bool:
            """Check Higgs branch conservation and non-badness when `check_hb`.

            Args:
                cand_q (Quiver): Candidate deformed quiver.

            Returns:
                bool: `True` when `not check_hb` or `cand_q` matches `orig_hb`.
            """
            if not check_hb:
                return True
            is_decoupled_u1 = (
                cand_q.n == 1
                and not cand_q.nodes[0].is_flavor
                and cand_q.nodes[0].algebra == "U"
                and cand_q.nodes[0].N == 1
            )
            if (
                not parent_is_bad
                and not is_decoupled_u1
                and cand_q.classify_quiver() == "Bad"
            ):
                return False
            cand_hb = _dim_hb(cand_q, warn=False)
            return orig_hb is not None and cand_hb == orig_hb

        def _record(cand_q: Quiver) -> None:
            """Validate and deduplicate a candidate branch quiver.

            Args:
                cand_q (Quiver): Candidate deformed quiver.
            """
            if not _hb_ok(cand_q):
                return
            out_q = copy.deepcopy(cand_q)
            if reset_flags:
                for nd_i in out_q.nodes:
                    nd_i.is_rebalancing = False
            if not any(
                out_q.is_isomorphic(b, include_rebalancing=False)
                for b in branches
            ):
                branches.append(out_q)

        if explicit_zeta is not None and len(nodes_seq) >= 3:
            for cand in self._iter_weighted_fi_cascades(q0, explicit_zeta):
                _record(cand)
            if not branches:
                raise ValueError(
                    f"No valid FI deformation preserving the Higgs branch "
                    f"(dim_hb={orig_hb}) found for fi_nodes={explicit_zeta}."
                )
            return branches

        if len(nodes_seq) == 2:
            u, v = nodes_seq
            m_gcd, min_vecs, complete = self._solve_2node_fi_extremal(
                q0, u, v, freeze_rebalancing=True
            )
            for s_vec in min_vecs:
                tmpl, mp = self._build_template_from_s_vec(q0, s_vec)
                step_out = self._apply_raw_step_with_map(
                    q0,
                    tmpl,
                    mp,
                    m_gcd,
                    freeze_rebalancing=True,
                    attach_fi_loops=True,
                )
                if step_out is not None:
                    _record(step_out[0])

            r_u, r_v = q0[u].rank, q0[v].rank
            if not complete and (r_u == 2 * r_v or r_v == 2 * r_u):
                u_small, v_large = (v, u) if r_u == 2 * r_v else (u, v)
                m = q0[u_small].rank
                for d_tmpl, d_map in self._iter_fi_d_mappings(
                    q0, u_small, v_large, m, freeze_rebalancing=True
                ):
                    step_out = self._apply_raw_step_with_map(
                        q0,
                        d_tmpl,
                        d_map,
                        m,
                        freeze_rebalancing=True,
                        attach_fi_loops=True,
                    )
                    if step_out is not None:
                        _record(step_out[0])

        elif len(nodes_seq) == 3:
            u, b, w = sorted(nodes_seq, key=lambda idx: q0[idx].rank)
            r_u, r_b, r_w = q0[u].rank, q0[b].rank, q0[w].rank

            # Rule 3: Balanced tail node (u - b - w with 2 * r_b == r_u + r_w)
            w_ub = self._unit_edge_multiplicity(q0, u, b)
            w_bw = self._unit_edge_multiplicity(q0, b, w)
            is_adj_chain = (
                r_u < r_b < r_w
                and 2 * r_b == r_u + r_w
                and w_ub == 1
                and w_bw == 1
            )
            if is_adj_chain:
                a3 = DynkinDiagram.get_an(3)
                step1 = self._apply_raw_step_with_map(
                    q0,
                    a3,
                    {u: 0, b: 1, w: 2},
                    r_u,
                    freeze_rebalancing=True,
                    attach_fi_loops=True,
                )
                if step1 is not None:
                    mid, map1 = step1
                    b_mid = map1.get(b)
                    w_mid = map1.get(w)
                    m2 = r_b - r_u
                    if b_mid is not None and w_mid is not None:
                        m_d, vecs_d, _ = self._solve_2node_fi_extremal(
                            mid, b_mid, w_mid, freeze_rebalancing=True
                        )
                        for s_vec in vecs_d:
                            d_tmpl, d_map = self._build_template_from_s_vec(
                                mid, s_vec
                            )
                            step2 = self._apply_raw_step_with_map(
                                mid,
                                d_tmpl,
                                d_map,
                                m_d,
                                freeze_rebalancing=True,
                                attach_fi_loops=True,
                            )
                            if step2 is not None:
                                _record(step2[0])
                        if not branches:
                            for d_tmpl, d_map in self._iter_fi_d_mappings(
                                mid, b_mid, w_mid, m2, freeze_rebalancing=True
                            ):
                                step2 = self._apply_raw_step_with_map(
                                    mid,
                                    d_tmpl,
                                    d_map,
                                    m2,
                                    freeze_rebalancing=True,
                                    attach_fi_loops=True,
                                )
                                if step2 is not None:
                                    _record(step2[0])

            # Rule 4: Additive 3-node FI (r_u + r_b == r_w)
            if r_u + r_b == r_w:
                pair_orders = [((b, r_b), (u, r_u)), ((u, r_u), (b, r_b))]
                for (n1, m1), (n2, m2) in pair_orders:
                    forbid = {n2} if q0[n2].rank < m1 + m2 else set()
                    paths1 = self._iter_fi_a_paths(
                        q0,
                        n1,
                        w,
                        m1,
                        freeze_rebalancing=True,
                        forbidden=forbid,
                    )
                    for path1 in paths1:
                        t1 = DynkinDiagram.get_an(len(path1))
                        map_p1 = {nid: pos for pos, nid in enumerate(path1)}
                        step1 = self._apply_raw_step_with_map(
                            q0,
                            t1,
                            map_p1,
                            m1,
                            freeze_rebalancing=True,
                            attach_fi_loops=True,
                        )
                        if step1 is None:
                            continue
                        mid, idx_map = step1
                        if n2 not in idx_map or w not in idx_map:
                            continue
                        n2_mid, w_mid = idx_map[n2], idx_map[w]
                        paths2 = self._iter_fi_a_paths(
                            mid, n2_mid, w_mid, m2, freeze_rebalancing=True
                        )
                        for path2 in paths2:
                            t2 = DynkinDiagram.get_an(len(path2))
                            map_p2 = {
                                nid: pos for pos, nid in enumerate(path2)
                            }
                            step2 = self._apply_raw_step_with_map(
                                mid,
                                t2,
                                map_p2,
                                m2,
                                freeze_rebalancing=True,
                                attach_fi_loops=True,
                            )
                            if step2 is not None:
                                _record(step2[0])

            if not branches and not is_adj_chain and r_u + r_b != r_w:
                raise ValueError(
                    f"Unsupported 3-node FI ranks ({r_u}, {r_b}, {r_w}); "
                    "expected N_1 + N_2 = N_3, adjacent 2*N_2 = N_1 + N_3, "
                    "or explicit {node: zeta} dictionary."
                )

        else:
            # Rule 5: 4-node balanced central trivalent node
            if len(nodes_seq) == 4:
                center_b: int | None = None
                for cand_b in nodes_seq:
                    others = [x for x in nodes_seq if x != cand_b]
                    if all(
                        self._unit_edge_multiplicity(q0, cand_b, x) == 1
                        for x in others
                    ):
                        center_b = cand_b
                        break
                if center_b is not None:
                    neighbors = sorted(
                        [x for x in nodes_seq if x != center_b],
                        key=lambda idx: q0[idx].rank,
                        reverse=True,
                    )
                    a_id, c_id, d_id = neighbors
                    r_a, r_b, r_c, r_d = (
                        q0[a_id].rank,
                        q0[center_b].rank,
                        q0[c_id].rank,
                        q0[d_id].rank,
                    )
                    if 2 * r_b == r_a + r_c + r_d and r_b > r_a:
                        m1 = r_a + r_c - r_b
                        m2 = r_b - r_a
                        m3 = r_b - r_c
                        if m1 > 0 and m2 > 0 and m3 > 0:
                            a3 = DynkinDiagram.get_an(3)
                            s1 = self._apply_raw_step_with_map(
                                q0,
                                a3,
                                {a_id: 0, center_b: 1, c_id: 2},
                                m1,
                                freeze_rebalancing=True,
                                attach_fi_loops=True,
                            )
                            if s1 is not None:
                                q1, map1 = s1
                                s2 = self._apply_raw_step_with_map(
                                    q1,
                                    a3,
                                    {
                                        map1[d_id]: 0,
                                        map1[center_b]: 1,
                                        map1[c_id]: 2,
                                    },
                                    m2,
                                    freeze_rebalancing=True,
                                    attach_fi_loops=True,
                                )
                                if s2 is not None:
                                    q2, map2 = s2
                                    s3 = self._apply_raw_step_with_map(
                                        q2,
                                        a3,
                                        {
                                            map2[map1[a_id]]: 0,
                                            map2[map1[center_b]]: 1,
                                            map2[map1[d_id]]: 2,
                                        },
                                        m3,
                                        freeze_rebalancing=True,
                                        attach_fi_loops=True,
                                    )
                                    if s3 is not None:
                                        _record(s3[0])

            # General k-node (k >= 4, including k >= 5) +/-1 partition cascades
            if not branches:
                total_r = sum(q0[i].rank for i in nodes_seq)
                if total_r % 2 == 0 and len(nodes_seq) <= 10:
                    half_r = total_r // 2
                    first_id = nodes_seq[0]
                    rest_ids = nodes_seq[1:]
                    valid_partitions: list[dict[int, int]] = []
                    for k_sub in range(len(rest_ids)):
                        for comb in combinations(rest_ids, k_sub):
                            pos_grp = (first_id, *comb)
                            if sum(q0[i].rank for i in pos_grp) == half_r:
                                pos_set = set(pos_grp)
                                z_cand = {
                                    i: (1 if i in pos_set else -1)
                                    for i in nodes_seq
                                }
                                valid_partitions.append(z_cand)
                    if not valid_partitions:
                        raise ValueError(
                            f"Unsupported {len(nodes_seq)}-node FI ranks "
                            f"{[q0[i].rank for i in nodes_seq]}; pass an "
                            "explicit {node: zeta} dictionary with "
                            "sum_i N_i * zeta_i == 0."
                        )
                    for z_cand in valid_partitions[:6]:
                        for cand in self._iter_weighted_fi_cascades(
                            q0, z_cand
                        ):
                            _record(cand)
                else:
                    raise ValueError(
                        f"Unsupported {len(nodes_seq)}-node FI ranks "
                        f"{[q0[i].rank for i in nodes_seq]}; pass an explicit "
                        "{node: zeta} dictionary with sum_i N_i * zeta_i == 0."
                    )

        if not branches:
            raise ValueError(
                f"No valid FI deformation preserving the Higgs branch "
                f"(dim_hb={orig_hb}) found for fi_nodes={nodes_seq}."
            )

        return branches

    def deform_fi(
        self,
        fi_nodes: Sequence[int] | Mapping[int, int],
        *,
        check_hb: bool = True,
        reset_flags: bool = True,
        return_all: bool = False,
    ) -> Quiver | list[Quiver]:
        """Execute a Fayet--Iliopoulos (FI) deformation on active gauge nodes.

        Computes all extremal IR magnetic quiver branches preserving the Higgs
        branch dimension (`deform_fi_branches`). When `return_all=True`,
        returns the full `list[Quiver]` of non-isomorphic extremal branches;
        when `return_all=False` (default), returns the single branch `Quiver`
        directly if unique, or packs multiple branches into a disjoint-union
        `Quiver` (whose individual cones can be extracted via
        `Quiver.connected_components()`).

        Args:
            fi_nodes (Sequence[int] | Mapping[int, int]): Sequence of `>= 2`
                distinct unitary gauge node indices, or a mapping
                `{node_idx: zeta_i}` satisfying `sum_i N_i * zeta_i == 0`.
            check_hb (bool): If `True`, verifies that the final quaternionic
                Higgs branch dimension equals `self.quiver.dim_hb()`. Defaults
                to `True`.
            reset_flags (bool): If `True`, clears `is_rebalancing` flags on the
                returned quiver(s) once the FI move completes. Defaults to
                `True`.
            return_all (bool): If `True`, return `list[Quiver]` containing all
                non-isomorphic extremal branches. Defaults to `False`.

        Returns:
            Quiver | list[Quiver]: Deformed magnetic quiver (or list of
                extremal branch quivers when `return_all=True`).

        Raises:
            ValueError: If `fi_nodes` has invalid cardinality, references
                non-unitary or flavor nodes, violates FI rank/neutrality rules,
                or changes the Higgs branch dimension when `check_hb=True`.
        """
        branches = self.deform_fi_branches(
            fi_nodes, check_hb=check_hb, reset_flags=reset_flags
        )
        if return_all:
            return branches
        return self._pack_disjoint_quivers(branches)

    def apply_subtraction(
        self,
        subquiver: (
            SubQuiver
            | Quiver
            | SubtractionMatch
            | dict[int, int]
            | str
            | int
            | None
        ) = None,
        template: Quiver | None = None,
        multiplicity: int | None = None,
        check_hb: bool = True,
        *,
        mapping: dict[int, int] | None = None,
        fi_nodes: Sequence[int] | Mapping[int, int] | None = None,
        fi_only: bool = False,
        freeze_rebalancing: bool = False,
        mode: str | None = None,
        rank_limit: int | None = None,
        keep_connected: bool = False,
        include_affine: bool = True,
        strict_divisibility: bool = False,
        return_all: bool = False,
        warn: bool | None = None,
    ) -> Quiver | list[Quiver] | None:
        """Perform a scaled template subtraction or multi-node FI deformation.

        Reduces target node ranks by `multiplicity * template_ranks` and adds a
        long-root `U(multiplicity)` rebalancing node connected to surviving
        non-flavor (and, when `freeze_rebalancing=True`, non-rebalancing) nodes
        with edge multiplicity `(target_excess - current_excess) //
        multiplicity`. When `fi_nodes` is supplied, delegates directly to
        `deform_fi`.

        Args:
            subquiver (Any): Target deformation specification:
                - `SubtractionMatch`: applied directly.
                - `str`: algebra/slice name (e.g. `"D5"`, `"A1^(1)"`),
                  automatically matched against `find_subtractions`.
                - `int`: 0-based index into `find_subtractions`.
                - `Quiver`: standalone (non-necessarily-good) template quiver
                  matched automatically or applied using `mapping`.
                - `dict[int, int]`: explicit node map `{q_idx: t_idx}` paired
                  with `template`.
                - `SubQuiver`: matched subquiver carrying `.mapping` paired
                  with `template`.
                - `None`: permitted when `fi_nodes` is provided.
            template (Quiver | None, optional): Template quiver when
                `subquiver` is a `SubQuiver` or mapping `dict`.
            multiplicity (int | None, optional): Multiplier `m` for the
                template ranks. When `None`, matches any valid `m >= 1` for
                `str`/`int`/`Quiver` targets and defaults to `1` for explicit
                `dict`/`SubQuiver` mappings. Defaults to `None`.
            check_hb (bool): If `True` and the resulting Higgs branch dimension
                differs from the original, returns `None` (or raises
                `ValueError` for `fi_nodes`). Defaults to `True`.
            mapping (dict[int, int] | None, optional): Explicit node mapping
                `{q_idx: t_idx}` when `subquiver` is a standalone `Quiver`
                template. Defaults to `None`.
            fi_nodes (Sequence[int] | Mapping[int, int] | None, optional):
                Active gauge node indices `[i_1, ...]` or `{node_idx: zeta_i}`
                triggering a Fayet--Iliopoulos deformation via `deform_fi`.
                Defaults to `None`.
            fi_only (bool): If `True`, restricts built-in searches to finite
                (non-good) FI templates. Defaults to `False`.
            freeze_rebalancing (bool): If `True`, freezes prior rebalancing
                nodes (`is_rebalancing=True`) during matching and `U(m)` excess
                restoration. Defaults to `False`.
            mode (str | None, optional): Optional mode tag compatibility
                parameter. Defaults to `None`.
            rank_limit (int | None, optional): Maximum Dynkin template rank
                when resolving `subquiver` by `str` or `int`. If `None`, scales
                to `max(10, self.quiver.n)`. Defaults to `None`.
            keep_connected (bool): Connectivity filter when resolving
                `subquiver` by `str` or `int`. Defaults to `False`.
            include_affine (bool): Whether to include affine templates when
                resolving `subquiver` by `str` or `int`. Defaults to `True`.
            strict_divisibility (bool): If `True`, reject candidate mappings
                whose excess deficit is not divisible by `multiplicity` by
                returning `None` without warning. Defaults to `False`.
            return_all (bool): Forwarded to `deform_fi` when `fi_nodes` is
                provided. Defaults to `False`.
            warn (bool | None, optional): Per-call override for diagnostic
                rebalancing `MqtoolsWarning` (`UserWarning`) notices. When
                `None`, inherits `self.warn`. Defaults to `None`.

        Returns:
            Quiver | list[Quiver] | None: The deformed `Quiver` (or
                `list[Quiver]` when `fi_nodes` is supplied with
                `return_all=True`), or `None` if `check_hb` or
                `strict_divisibility` rejects an explicit single-step mapping.

        Raises:
            ValueError: If `subquiver` is unmatched, lacks a required
                `template` or `mapping`, or `fi_nodes` fails validation.
        """
        _ = mode
        eff_warn = self.warn if warn is None else warn
        if fi_nodes is not None:
            return self.deform_fi(
                fi_nodes, check_hb=check_hb, return_all=return_all
            )

        if subquiver is None:
            raise ValueError(
                "Either subquiver target or fi_nodes must be provided."
            )

        if isinstance(subquiver, SubtractionMatch):
            template = subquiver.template
            eff_mult = subquiver.multiplicity
            node_map = subquiver.mapping
        elif isinstance(subquiver, int) and not isinstance(subquiver, bool):
            matches = self.find_subtractions(
                multiplicity=multiplicity,
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                include_affine=include_affine,
                check_hb=check_hb,
                fi_only=fi_only,
                freeze_rebalancing=freeze_rebalancing,
            )
            return self.apply_subtraction(
                matches[subquiver],
                check_hb=check_hb,
                freeze_rebalancing=freeze_rebalancing,
                warn=warn,
            )
        elif isinstance(subquiver, str):
            if re.match(r"^\s*(SU|SO|USP|SP)\s*\(", subquiver, re.IGNORECASE):
                _emit_user_warning(
                    (
                        f"Classical group string {subquiver!r} passed to "
                        "deform()/QuiverDeformer is interpreted as a Dynkin "
                        "deformation slice; use quotient() or "
                        "quotient_subtract() for hyper-Kahler quotient "
                        "subtraction."
                    ),
                    warn=eff_warn,
                    stacklevel=2,
                )
            matches = self.find_subtractions(
                multiplicity=multiplicity,
                rank_limit=rank_limit,
                algebra=subquiver,
                keep_connected=keep_connected,
                include_affine=include_affine,
                check_hb=check_hb,
                fi_only=fi_only,
                freeze_rebalancing=freeze_rebalancing,
            )
            if not matches:
                matches = self.find_subtractions(
                    multiplicity=multiplicity,
                    rank_limit=rank_limit,
                    keep_connected=keep_connected,
                    include_affine=include_affine,
                    check_hb=check_hb,
                    fi_only=fi_only,
                    freeze_rebalancing=freeze_rebalancing,
                )
            matched = _find_match_by_name(matches, subquiver)
            return self.apply_subtraction(
                matched,
                check_hb=check_hb,
                freeze_rebalancing=freeze_rebalancing,
                warn=warn,
            )
        elif isinstance(subquiver, dict):
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a mapping "
                    "dictionary."
                )
            node_map = subquiver
            eff_mult = 1 if multiplicity is None else multiplicity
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
            eff_mult = 1 if multiplicity is None else multiplicity
        elif isinstance(subquiver, Quiver):
            template = subquiver
            if mapping is not None:
                node_map = mapping
                eff_mult = 1 if multiplicity is None else multiplicity
            else:
                matches = self.find_subtractions(
                    multiplicity=multiplicity,
                    keep_connected=keep_connected,
                    check_hb=check_hb,
                    templates=subquiver,
                    freeze_rebalancing=freeze_rebalancing,
                )
                if not matches:
                    raise ValueError(
                        "No valid deformation found for the provided "
                        "template Quiver."
                    )
                return self.apply_subtraction(
                    matches[0],
                    check_hb=check_hb,
                    freeze_rebalancing=freeze_rebalancing,
                    warn=warn,
                )
        else:
            raise ValueError(f"Unsupported deformation target {subquiver!r}.")

        pre_ratios, _, _ = _compute_gauge_lacing_ratios(self.quiver)
        result = copy.deepcopy(self.quiver)
        dim_hb_orig = _dim_hb(self.quiver, warn=False)

        # 1. Rank Subtraction (scaled by eff_mult)
        for q_idx, t_idx in node_map.items():
            q_node = result.graph.nodes[q_idx]["data"]
            t_node = template.graph.nodes[t_idx]["data"]
            if q_node.algebra != t_node.algebra:
                raise ValueError(
                    f"Algebra mismatch on node {q_idx}: parent has "
                    f"{q_node.algebra!r}, template has {t_node.algebra!r}."
                )
            if q_node.algebra != "U":
                raise ValueError(
                    "QuiverDeformer supports unitary gauge nodes only; got "
                    f"{q_node.algebra!r} on node {q_idx}."
                )
            q_node.rank -= eff_mult * t_node.rank
            if q_node.rank < 0:
                raise ValueError(
                    f"Negative rank {q_node.rank} on node {q_idx} after "
                    f"subtracting {eff_mult} * {t_node.rank}."
                )

        # 2. Identify remaining unitary gauge nodes
        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
            and result.graph.nodes[i]["data"].algebra == "U"
            and not (
                freeze_rebalancing
                and result.graph.nodes[i]["data"].is_rebalancing
            )
        ]

        # 3. Add long-root U(eff_mult) rebalancing node
        um_idx = result.n
        um_node = QuiverNode(rank=eff_mult, is_rebalancing=True)
        result.graph.add_node(um_idx, data=um_node)

        # Compute excess
        result.compute_excess()

        original_excess = {
            i: self.quiver.graph.nodes[i]["data"].excess_number
            for i in remaining_nodes
        }

        # 4. Connect U(eff_mult) with root-length-preserving NSL charges
        for i in remaining_nodes:
            new_n = result.graph.nodes[i]["data"].N
            if new_n <= 0:
                continue
            target = original_excess[i]
            current = result.graph.nodes[i]["data"].excess_number
            diff = int(target - current)
            orig_n = self.quiver.graph.nodes[i]["data"].N
            if orig_n >= 2 and new_n == 1:
                diff -= 2 * self._count_unit_adjoint_loops(self.quiver, i)

            if diff > 0:
                if diff % eff_mult != 0:
                    if strict_divisibility:
                        return None
                    _emit_user_warning(
                        (
                            f"Rebalancing edge weight discrepancy: diff {diff}"
                            " is not divisible by multiplier "
                            f"{eff_mult}."
                        ),
                        warn=eff_warn,
                        stacklevel=2,
                    )

                weight = diff // eff_mult
                if weight > 0:
                    r_i = pre_ratios.get(i, Fraction(1, 1))
                    k_i = int(r_i) if r_i.denominator == 1 and r_i > 1 else 1
                    edge_w: Any = weight if k_i == 1 else (weight, 1, k_i)
                    result.add_edge(i, um_idx, edge_w)

        # Cleanup zero-rank nodes before evaluating Higgs branch conservation
        result.drop_zeros()
        result.compute_excess()
        result.compute_connection()

        if check_hb and (
            dim_hb_orig is None or _dim_hb(result, warn=False) != dim_hb_orig
        ):
            return None

        return result
