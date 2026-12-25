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
    _get_quiver_hyperedges,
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
    pack_disjoint_quivers,
)
from .subquiver import SubQuiver, SubQuiverIterator


class QuiverDeformer(BaseDeformer):
    """Engine for identifying and performing quiver deformations and FI flows.

    Supports scaled subtractions of finite Dynkin diagrams, affine Dynkin
    diagrams, and arbitrary user-supplied (non-necessarily-good) quiver
    templates with `U(m)` rebalancing, as well as multi-step Fayet--Iliopoulos
    (FI) deformations specified by active gauge node subsets `fi_nodes`.
    """

    @staticmethod
    def _non_loop_signature(
        quiver_obj: Quiver,
    ) -> tuple[int, int, tuple[int, ...]]:
        """Compute `(n, non_loop_edges, sorted_non_loop_degrees)` signature.

        Args:
            quiver_obj (Quiver): Quiver or subquiver to summarize.

        Returns:
            tuple[int, int, tuple[int, ...]]: Node count, non-self-loop edge
            count, and sorted simple non-loop vertex degrees.
        """
        g_loc = quiver_obj.graph
        deg = dict.fromkeys(g_loc.nodes(), 0)
        n_edges = 0
        for u, v in g_loc.edges():
            if u != v:
                n_edges += 1
                deg[u] += 1
                deg[v] += 1
        return (quiver_obj.n, n_edges, tuple(sorted(deg.values())))

    def _is_unit_charge_unitary_template(self, template: Quiver) -> bool:
        """Check if `template` has only `U(N)` nodes and unit-charge edges.

        Args:
            template (Quiver): Candidate template quiver.

        Returns:
            bool: `True` if all nodes have `algebra == "U"` and all non-loop
            edges have unit charges `(1, 1)`.
        """
        if any(nd.algebra != "U" for nd in template.nodes):
            return False
        if _get_quiver_hyperedges(template) or any(
            self._has_non_unit_adjoint_matter(template, tu)
            for tu in template.graph.nodes()
        ):
            return False
        for u, v in template.graph.edges():
            if u == v:
                continue
            if self._unit_edge_multiplicity(template, u, v) is None:
                return False
        return True

    def _match_deform_subgraph(
        self,
        subquiver: SubQuiver,
        template: Quiver,
        *,
        allow_multiedge_excess: bool = True,
        skip_exact_a1_affine: bool = False,
    ) -> Generator[dict[int, int]]:
        """Yield node mappings `{parent_idx: template_idx}` for deformations.

        For affine or non-simply-laced templates (`allow_multiedge_excess`
        disabled or non-unit charges present), requires exact edge-multiplicity
        isomorphism via `_match_subgraph`. For finite unit-charge unitary
        templates, permits parent multi-edges `w_sub >= w_template >= 1` and
        parent adjoint self-loops `ell_sub >= ell_template` so multi-edge FI
        transitions generating free hypermultiplets or `U(m)` adjoints are
        matched automatically.

        Args:
            subquiver (SubQuiver): Candidate induced subquiver.
            template (Quiver): Candidate deformation template.
            allow_multiedge_excess (bool): Allow `w_sub >= w_template` and
                `ell_sub >= ell_template` on unit-charge unitary templates.
                Defaults to `True`.
            skip_exact_a1_affine (bool): When `True` and `template` is 2-node
                `A2` (`(1)-(1)`), skip pure `w_sub == 2` matches without
                self-loops because `"A1^(1)"` already covers them. Defaults to
                `False`.

        Yields:
            dict[int, int]: Node mapping `{parent_node_idx: template_node_idx}`.
        """
        if (
            not allow_multiedge_excess
            or not self._is_unit_charge_unitary_template(template)
        ):
            yield from self._match_subgraph(subquiver, template)
            return

        raw_sub_g = getattr(subquiver, "subgraph", subquiver.graph)
        if any(
            raw_sub_g.nodes[u]["data"].algebra != "U"
            or self._has_non_unit_adjoint_matter(self.quiver, u)
            for u in raw_sub_g.nodes()
        ):
            return

        sub_simple = nx.Graph()
        for u in raw_sub_g.nodes():
            sub_simple.add_node(
                u, ell=self._count_unit_adjoint_loops(self.quiver, u)
            )
        for u, v in raw_sub_g.edges():
            if u == v:
                continue
            w_uv = self._unit_edge_multiplicity(self.quiver, u, v)
            if w_uv is None:
                return
            sub_simple.add_edge(u, v, mult=w_uv)

        tmpl_simple = nx.Graph()
        for tu in template.graph.nodes():
            tmpl_simple.add_node(
                tu, ell=self._count_unit_adjoint_loops(template, tu)
            )
        for tu, tv in template.graph.edges():
            if tu == tv:
                continue
            w_t = self._unit_edge_multiplicity(template, tu, tv)
            if w_t is None:
                return
            tmpl_simple.add_edge(tu, tv, mult=w_t)

        matcher = nx.isomorphism.GraphMatcher(
            sub_simple,
            tmpl_simple,
            node_match=lambda n1, n2: n1["ell"] >= n2["ell"],
            edge_match=lambda e1, e2: e1["mult"] >= e2["mult"],
        )
        for mp in matcher.isomorphisms_iter():
            if skip_exact_a1_affine and template.n == 2:
                u0, u1 = list(mp.keys())
                if (
                    sub_simple[u0][u1]["mult"] == 2
                    and sub_simple.nodes[u0]["ell"] == 0
                    and sub_simple.nodes[u1]["ell"] == 0
                ):
                    continue
            yield mp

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
        unit_ranks: bool | str = False,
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
                disabling affine templates and excluding stationary
                `delta_cb == 0` 1-node `A1` self-maps. Defaults to `False`.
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
            unit_ranks (bool | str, optional): Controls finite non-A Dynkin
                template node ranks (`False` for dual Kac comarks, `True` for
                all-unit ranks, or `"both"` for their deduplicated union).
                Defaults to `False`.

        Yields:
            SubtractionMatch: Validated 5-tuple deformation match.

        Raises:
            TypeError: If `multiplicity` is not an integer.
            ValueError: If `multiplicity` is less than `1`.
        """
        if multiplicity is not None:
            if isinstance(multiplicity, bool) or not isinstance(
                multiplicity, int
            ):
                raise TypeError(
                    "multiplicity must be an integer >= 1, "
                    f"got {type(multiplicity).__name__}: {multiplicity!r}."
                )
            if multiplicity < 1:
                raise ValueError(
                    f"multiplicity must be >= 1, got {multiplicity}."
                )

        if (
            check_hb
            and not allow_bad_quivers
            and self.quiver.classify_quiver() == "Bad"
        ):
            return

        eff_limit = max(10, self.quiver.n) if rank_limit is None else rank_limit
        eff_affine = False if fi_only else include_affine
        fi_double_name = "FI_(2)==(1)"

        want_fi_double = False
        if (
            templates is None
            and eff_limit >= 2
            and unit_ranks is not True
            and any(
                d.get("weight", 1) == 2
                and isinstance(d.get("weight", 1), int)
                and not isinstance(d.get("weight", 1), bool)
                for _u, _v, d in self.quiver.graph.edges(data=True)
            )
        ):
            if algebra is None:
                want_fi_double = True
            else:
                alg_tokens = (
                    [algebra] if isinstance(algebra, str) else list(algebra)
                )
                norm_fi_dbl = fi_double_name.replace(" ", "").lower()
                want_fi_double = any(
                    isinstance(tok, str)
                    and tok.strip().replace(" ", "").lower() == norm_fi_dbl
                    for tok in alg_tokens
                )

        resolved_templates = self._get_templates(
            eff_limit,
            algebra,
            include_affine=eff_affine,
            include_finite=True,
            templates=templates,
            unit_ranks=unit_ranks,
        )
        if want_fi_double:
            resolved_templates = [
                *resolved_templates,
                (
                    fi_double_name,
                    Quiver(
                        [QuiverNode(rank=2), QuiverNode(rank=1)],
                        [(0, 1, 2)],
                    ),
                ),
            ]
        if not resolved_templates:
            return

        has_a1_affine = any(nm == "A1^(1)" for nm, _ in resolved_templates)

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
            t_sig = self._non_loop_signature(template)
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

            sub_sig = self._non_loop_signature(sub)
            cand_templates = templates_by_sig.get(sub_sig)
            if not cand_templates:
                continue

            for name, template in cand_templates:
                allow_excess = (
                    not name.endswith("^(1)") and name != fi_double_name
                )
                for mapping in self._match_deform_subgraph(
                    sub,
                    template,
                    allow_multiedge_excess=allow_excess,
                    skip_exact_a1_affine=(has_a1_affine and name == "A2"),
                ):
                    for multiplier in multipliers:
                        valid_ranks = True
                        signature = []

                        for q_idx, t_idx in mapping.items():
                            q_data = self.quiver.graph.nodes[q_idx]["data"]
                            t_data = template.graph.nodes[t_idx]["data"]
                            if (
                                q_data.algebra != t_data.algebra
                                or q_data.rank < multiplier * t_data.rank
                                or (
                                    t_data.rank > 0
                                    and self._has_non_unit_adjoint_matter(
                                        self.quiver, q_idx
                                    )
                                )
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

                            result = self.apply_subtraction(
                                sub_with_mapping,
                                template,
                                multiplier,
                                check_hb,
                                freeze_rebalancing=freeze_rebalancing,
                                strict_divisibility=True,
                                allow_bad_quivers=allow_bad_quivers,
                                allow_bad_leaves=allow_bad_leaves,
                            )
                            if result is not None:
                                if fi_only and (
                                    int(result.dim_cb)
                                    >= int(self.quiver.dim_cb)
                                ):
                                    continue
                                if keep_connected and result.ncc > 1:
                                    continue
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
        unit_ranks: bool | str = False,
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
                to finite (non-good) FI templates (`include_affine=False`) and
                excludes stationary `delta_cb == 0` 1-node `A1` self-maps.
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
            unit_ranks (bool | str): Controls finite non-A Dynkin template node
                ranks (`False` for dual Kac comarks, `True` for all-unit ranks,
                or `"both"` for their deduplicated union). Defaults to `False`.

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
                unit_ranks=unit_ranks,
            )
        )

    @classmethod
    def _has_non_unit_adjoint_matter(
        cls, quiver: Quiver, node_idx: int
    ) -> bool:
        """Check if `node_idx` carries non-unit-adjoint matter or hyperedges.

        Args:
            quiver (Quiver): Active quiver graph.
            node_idx (int): Vertex identifier in `quiver.graph`.

        Returns:
            bool: `True` if `node_idx` participates in an active multi-node
                hyperedge or carries any positive-multiplicity self-loop
                channel other than a non-traceless unit-charge (`|q| == 1`)
                adjoint hypermultiplet; `False` otherwise.
        """
        if any(
            node_idx in he["nodes"] for he in _get_quiver_hyperedges(quiver)
        ):
            return True
        if quiver.graph.has_edge(node_idx, node_idx):
            w = quiver.graph[node_idx][node_idx].get("weight", 1)
            alg = quiver.graph.nodes[node_idx]["data"].algebra
            for mult_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(w, alg):
                if mult_s <= 0:
                    continue
                if not (
                    rep_s in (None, "adjoint") and abs(q_s) == 1 and not tr_s
                ):
                    return True
        return False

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

    @staticmethod
    def _strip_u1_neutral_loops_to_free_hypers(
        quiver: Quiver, node_idx: int
    ) -> None:
        """Convert neutral adjoint loops on a `U(1)` node into `free_hypers`.

        When a unitary gauge node shrinks from `U(N >= 2)` to `U(1)`, any
        unit-charge non-traceless adjoint self-loop becomes uncharged under
        `U(1)` and decouples as a free hypermultiplet (`quiver.free_hypers +=
        mult`), while zero-dimensional traceless-adjoint or antisymmetric
        `U(1)` self-loops vanish. Genuinely charged `U(1)` self-loops (such as
        charge-2 rank-2 symmetric matter) are retained on `node_idx`.

        Args:
            quiver (Quiver): Mutable quiver being rebalanced.
            node_idx (int): Gauge node identifier in `quiver.graph`.
        """
        if not quiver.graph.has_edge(node_idx, node_idx):
            return
        nd = quiver.graph.nodes[node_idx]["data"]
        if nd.is_flavor or nd.algebra != "U" or nd.N != 1:
            return
        w = quiver.graph[node_idx][node_idx].get("weight", 1)
        if isinstance(w, int) and not isinstance(w, bool):
            quiver.graph.remove_edge(node_idx, node_idx)
            if w > 0:
                quiver.free_hypers += int(w)
            return

        if (
            isinstance(w, (tuple, list))
            and len(w) > 0
            and all(isinstance(item, (tuple, list, dict)) for item in w)
        ):
            raw_items = list(w)
        else:
            raw_items = [w]

        kept_items: list[Any] = []
        for item in raw_items:
            keep_this = False
            for mult_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(
                item, "U"
            ):
                if mult_s <= 0:
                    continue
                if rep_s in (None, "adjoint") and tr_s:
                    continue
                elif rep_s in (None, "adjoint") and abs(q_s) == 1:
                    quiver.free_hypers += mult_s
                elif rep_s == "antisymmetric":
                    continue
                else:
                    keep_this = True
            if keep_this:
                kept_items.append(item)

        if not kept_items:
            quiver.graph.remove_edge(node_idx, node_idx)
        elif len(kept_items) == 1:
            quiver.graph[node_idx][node_idx]["weight"] = kept_items[0]
        else:
            quiver.graph[node_idx][node_idx]["weight"] = tuple(kept_items)

    @classmethod
    def _finalize_unitary_rebalancing(
        cls,
        orig_quiver: Quiver,
        res: Quiver,
        s_vec: Mapping[int, int],
        um_idx: int,
        eff_mult: int,
        *,
        attach_fi_loops: bool,
        strict_hb: bool,
    ) -> bool:
        """Finalize `U(1)` self-loops, FI `h_loops`, and isolated `U(m)`.

        Args:
            orig_quiver (Quiver): Parent unitary quiver prior to rank reduction.
            res (Quiver): Mutable quiver after rank reduction and `um_idx`
                rebalancing edge attachment.
            s_vec (Mapping[int, int]): Unscaled positive integer template ranks
                keyed by parent node index.
            um_idx (int): Node index of the newly added `U(eff_mult)`
                rebalancing node in `res.graph`.
            eff_mult (int): Rebalancing gauge rank `m >= 1`.
            attach_fi_loops (bool): Whether to account for `h_loops(s)` free
                hypermultiplets (`m == 1`) or `U(m)` adjoint self-loops
                (`m >= 2`).
            strict_hb (bool): Whether negative `h_loops` / `free_hypers`
                deficits should immediately invalidate the step.

        Returns:
            bool: `True` if rebalancing succeeded, or `False` if rejected by
                negative loop/hypermultiplet accounting.
        """
        for i in list(res.graph.nodes()):
            if i == um_idx:
                continue
            nd_res = res.graph.nodes[i]["data"]
            if nd_res.is_flavor or nd_res.N != 1:
                continue
            if orig_quiver.graph.nodes[i]["data"].N >= 2:
                cls._strip_u1_neutral_loops_to_free_hypers(res, i)

        if not attach_fi_loops:
            return True

        h_calc = cls._compute_fi_loop_count(orig_quiver, s_vec)
        has_rebal_edges = res.graph.degree(um_idx) > 0

        if h_calc is None:
            return True

        if has_rebal_edges:
            if h_calc < 0:
                if strict_hb:
                    return False
                h_calc = 0
            if eff_mult == 1:
                res.free_hypers += h_calc
            elif h_calc > 0:
                res.add_edge(um_idx, um_idx, h_calc)
            return True

        # Zero rebalancing edges (`um_idx` is isolated from surviving nodes):
        g_orig = nx.Graph()
        for idx, d in orig_quiver.graph.nodes(data=True):
            if not d["data"].is_flavor and d["data"].N > 0:
                g_orig.add_node(idx)
        for u, v in orig_quiver.graph.edges():
            if u != v and u in g_orig and v in g_orig:
                g_orig.add_edge(u, v)

        supp = {idx for idx, val in s_vec.items() if val > 0 and idx in g_orig}
        comp_nodes: set[int] = set()
        k_before = 0
        for comp in nx.connected_components(g_orig):
            if comp & supp:
                comp_nodes.update(comp)
                k_before += 1

        surv_comp = [
            idx for idx in comp_nodes if res.graph.nodes[idx]["data"].N > 0
        ]
        k_after = (
            nx.number_connected_components(g_orig.subgraph(surv_comp))
            if surv_comp
            else 0
        )
        delta_k = k_before - k_after

        if k_after == 0:
            if eff_mult == 1:
                eff_h = delta_k + h_calc - 1
                if eff_h < 0:
                    if strict_hb:
                        return False
                    eff_h = 0
                res.free_hypers += eff_h
                res.graph.remove_node(um_idx)
            else:
                if h_calc > 0:
                    res.add_edge(um_idx, um_idx, h_calc)
                elif strict_hb:
                    return False
            return True

        eff_h = delta_k + (eff_mult**2) * (h_calc - 1)
        if eff_h < 0:
            if strict_hb:
                return False
            eff_h = 0
        res.free_hypers += eff_h
        res.graph.remove_node(um_idx)
        return True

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
            attach_fi_loops (bool): If `True`, convert abelian `h_loops(s)` into
                `free_hypers` (or attach `h_loops(s)` adjoint self-loops to
                `U(m)` for `m >= 2`) and drop decoupled abelian rebalancing
                `U(1)` nodes on complete Higgsing so `dim_hb` is conserved.
                Defaults to `False`.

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
                if cls._has_non_unit_adjoint_matter(quiver, q_idx):
                    return None
                s_vec[q_idx] = t_rank

        if attach_fi_loops:
            h_calc = cls._compute_fi_loop_count(quiver, s_vec)
            if h_calc is None or h_calc < 0:
                return None

        quiver.compute_excess()
        pre_ratios, _, pre_comps = _compute_gauge_lacing_ratios(quiver)
        eff_ratios = {
            u: pre_ratios[u]
            for comp_nodes, c_ok in pre_comps
            if c_ok
            for u in comp_nodes
        }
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
                    r_i = eff_ratios.get(i, Fraction(1, 1))
                    k_i = int(r_i) if r_i.denominator == 1 and r_i > 1 else 1
                    edge_w: Any = weight if k_i == 1 else (weight, 1, k_i)
                    res.add_edge(i, um_idx, edge_w)

        if not cls._finalize_unitary_rebalancing(
            quiver,
            res,
            s_vec,
            um_idx,
            multiplicity,
            attach_fi_loops=attach_fi_loops,
            strict_hb=True,
        ):
            return None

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
        max_paths: int = 64,
        warn: bool = True,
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
            max_paths (int): Upper bound on chordless `(start, end)` paths
                enumerated to avoid exponential blowup on cycle-rich graphs.
                Defaults to `64`.
            warn (bool): If `True`, emit an `MqtoolsWarning` when `max_paths`
                truncates the BFS frontier. Defaults to `True`.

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
            if cls._has_non_unit_adjoint_matter(quiver, idx):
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
        # Bound chordless path enumeration at 64 paths by default: tree and
        # low-genus magnetic quivers admit only O(1) chordless spines, whereas
        # dense cyclic multigraphs can have exponentially many induced paths.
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
        if len(results) >= max_paths and queue:
            _emit_user_warning(
                f"Chordless FI path search between nodes ({start}, {end}) "
                f"reached max_paths={max_paths}; remaining candidate paths "
                "were truncated.",
                warn=warn,
                stacklevel=2,
            )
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
        warn: bool = True,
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
            warn (bool): Whether to emit truncation warnings. Defaults to
                `True`.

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
            warn=warn,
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
                u_lo, u_hi = (u, v) if u <= v else (v, u)
                t_edges.append(
                    (mapping[u_lo], mapping[u_hi], d.get("weight", 1))
                )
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
        max_paths: int = 64,
        warn: bool = True,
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
            max_paths (int): Upper bound on chordless tail paths enumerated.
                Defaults to `64`.
            warn (bool): Whether to emit truncation warnings. Defaults to
                `True`.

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
        if cls._has_non_unit_adjoint_matter(
            quiver, u_small
        ) or cls._has_non_unit_adjoint_matter(quiver, v_large):
            return

        tail_paths = cls._iter_fi_a_paths(
            quiver,
            u_small,
            v_large,
            multiplicity,
            freeze_rebalancing=freeze_rebalancing,
            max_paths=max_paths,
            warn=warn,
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
                    if cls._has_non_unit_adjoint_matter(quiver, nb):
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
        max_visits: int = 60_000,
        max_paths: int = 64,
        warn: bool = True,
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
            max_visits (int): Upper bound on branch-and-bound DFS node visits
                over `0 <= s_w <= N_w // m`. Defaults to `60_000`.
            max_paths (int): Upper bound on chordless `(u, v)` paths when
                `(a_u, a_v) == (1, 1)`. Defaults to `64`.
            warn (bool): If `True`, emit an `MqtoolsWarning` when `max_visits`
                truncates the branch-and-bound tree. Defaults to `True`.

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
            and not cls._has_non_unit_adjoint_matter(quiver, i)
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
                quiver,
                u,
                v,
                m,
                freeze_rebalancing=freeze_rebalancing,
                max_paths=max_paths,
                warn=warn,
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
        # Cap branch-and-bound DFS expansions at 60,000 node visits by default
        # so large cyclic integer boxes `0 <= s_w <= N_w // m` remain sub-100ms
        # in pure Python before falling back to structured D-type spine walks.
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
        if not exhausted:
            _emit_user_warning(
                f"2-node FI extremal solver reached max_visits={max_visits} "
                f"on nodes ({u}, {v}); branch-and-bound search was truncated.",
                warn=warn,
                stacklevel=2,
            )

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
    def _iter_chains_through_pivot(
        cls,
        quiver: Quiver,
        left_id: int,
        pivot_id: int,
        right_id: int,
        min_rank: int,
        *,
        freeze_rebalancing: bool = True,
        forbidden: set[int] | None = None,
        max_paths: int = 64,
        warn: bool = True,
    ) -> list[list[int]]:
        """Enumerate simple unit-charge chains traversing `pivot_id`.

        Args:
            quiver (Quiver): Active unitary quiver graph.
            left_id (int): First endpoint gauge node index.
            pivot_id (int): Intermediate pivot gauge node index.
            right_id (int): Second endpoint gauge node index.
            min_rank (int): Minimum required gauge rank along both segments.
            freeze_rebalancing (bool): Whether to exclude nodes with
                `is_rebalancing=True`. Defaults to `True`.
            forbidden (set[int] | None): Optional excluded node set. Defaults
                to `None`.
            max_paths (int): Upper bound on chordless segment paths enumerated.
                Defaults to `64`.
            warn (bool): Whether to emit truncation warnings. Defaults to
                `True`.

        Returns:
            list[list[int]]: Simple gauge paths traversing `pivot_id`.
        """
        base_forbid = set(forbidden or ())
        p_left = cls._iter_fi_a_paths(
            quiver,
            left_id,
            pivot_id,
            min_rank,
            freeze_rebalancing=freeze_rebalancing,
            forbidden=base_forbid | {right_id},
            max_paths=max_paths,
            warn=warn,
        )
        if not p_left:
            return []
        p_right = cls._iter_fi_a_paths(
            quiver,
            pivot_id,
            right_id,
            min_rank,
            freeze_rebalancing=freeze_rebalancing,
            forbidden=base_forbid | {left_id},
            max_paths=max_paths,
            warn=warn,
        )
        if not p_right:
            return []

        chains: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        for pl in p_left:
            left_prefix = set(pl[:-1])
            for pr in p_right:
                if left_prefix & set(pr[1:]):
                    continue
                comb = [*pl[:-1], *pr]
                tup = tuple(comb)
                if tup not in seen:
                    seen.add(tup)
                    chains.append(comb)
        chains.sort(key=len)
        return chains

    @classmethod
    def _iter_weighted_fi_cascades(
        cls,
        quiver: Quiver,
        zeta_map: dict[int, int],
        *,
        max_states: int = 256,
        max_paths: int = 64,
        max_visits: int = 60_000,
        warn: bool = True,
    ) -> list[Quiver]:
        """Execute multi-step FI cascades for weighted FI vectors.

        Given an active unitary gauge map `{node_idx: zeta_i}` satisfying
        `sum_i N_i * zeta_i == 0`, iteratively pairs positive-FI and
        negative-FI nodes, applies frozen `U(m)` FI subtractions (falling back
        to unfrozen traversal across prior rebalancing bridges only when no
        frozen move exists), and memoizes intermediate `(WL_hash, active_zeta)`
        states until all active FI weights vanish.

        Args:
            quiver (Quiver): Starting unitary quiver.
            zeta_map (dict[int, int]): Non-zero integer FI weights keyed by
                gauge node index (`sum_i N_i * zeta_i == 0`).
            max_states (int): Upper bound on distinct intermediate states
                explored across alternative +/- node pairing orders. Defaults
                to `256`.
            max_paths (int): Upper bound on chordless FI paths per step.
                Defaults to `64`.
            max_visits (int): Upper bound on 2-node extremal DFS visits per
                step. Defaults to `60_000`.
            warn (bool): If `True`, emit an `MqtoolsWarning` when `max_states`
                truncates intermediate state exploration. Defaults to `True`.

        Returns:
            list[Quiver]: Candidate terminal quivers after exhausting FI flow.
        """
        results: list[Quiver] = []
        # Bound memoized `(WL_hash, active_zeta)` intermediate cascade states
        # at 256 by default to prevent factorial branching over equivalent
        # positive/negative pairing permutations in multi-node FI cascades.
        seen_states: set[tuple[str, tuple[tuple[int, int, bool, int], ...]]] = (
            set()
        )
        truncated_states = False

        def _rec(cur_q: Quiver, cur_z: dict[int, int]) -> None:
            """Recursively reduce active positive/negative FI node pairs.

            Args:
                cur_q (Quiver): Current intermediate quiver.
                cur_z (dict[int, int]): Active `{node_idx: zeta_i}` map.
            """
            nonlocal truncated_states
            if len(seen_states) >= max_states:
                truncated_states = True
                return

            active = {
                idx: z
                for idx, z in cur_z.items()
                if z != 0 and idx in cur_q.graph and cur_q[idx].rank > 0
            }
            if not active:
                results.append(cur_q)
                return

            state_sig = (
                cur_q.get_wl_hash(include_rebalancing=True),
                tuple(
                    sorted(
                        (
                            idx,
                            cur_q[idx].rank,
                            bool(cur_q[idx].is_rebalancing),
                            z,
                        )
                        for idx, z in active.items()
                    )
                ),
            )
            if state_sig in seen_states:
                return
            seen_states.add(state_sig)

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
                for freeze_flag in (True, False):
                    produced = False
                    m_val, vecs, _ = cls._solve_2node_fi_extremal(
                        cur_q,
                        u_p,
                        v_n,
                        freeze_rebalancing=freeze_flag,
                        max_visits=max_visits,
                        max_paths=max_paths,
                        warn=warn,
                    )
                    for s_vec in vecs:
                        tmpl, mp = cls._build_template_from_s_vec(cur_q, s_vec)
                        step = cls._apply_raw_step_with_map(
                            cur_q,
                            tmpl,
                            mp,
                            m_val,
                            freeze_rebalancing=freeze_flag,
                            attach_fi_loops=True,
                        )
                        if step is not None:
                            results.append(step[0])
                            produced = True
                    if produced:
                        break
                return

            choose_pos = cur_q[pos_nodes[0]].rank * active[
                pos_nodes[0]
            ] <= cur_q[neg_nodes[0]].rank * (-active[neg_nodes[0]])
            src_list = pos_nodes if choose_pos else neg_nodes
            dst_list = neg_nodes if choose_pos else pos_nodes

            next_branches: list[tuple[Quiver, dict[int, int]]] = []
            for freeze_flag in (True, False):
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
                                freeze_rebalancing=freeze_flag,
                                forbidden=forbid,
                                max_paths=max_paths,
                                warn=warn,
                            )
                            for path in paths:
                                t_an = DynkinDiagram.get_an(len(path))
                                mp_an = {
                                    nid: pos_i for pos_i, nid in enumerate(path)
                                }
                                step = cls._apply_raw_step_with_map(
                                    cur_q,
                                    t_an,
                                    mp_an,
                                    m_step,
                                    freeze_rebalancing=freeze_flag,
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
                                next_branches.append((nxt_q, nxt_z))
                        elif r_src == r_dst and z_src < z_dst:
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
                                freeze_rebalancing=freeze_flag,
                                forbidden=forbid,
                                max_paths=max_paths,
                                warn=warn,
                            )
                            for path in paths:
                                t_an = DynkinDiagram.get_an(len(path))
                                mp_an = {
                                    nid: pos_i for pos_i, nid in enumerate(path)
                                }
                                um_orig_idx = cur_q.n
                                step = cls._apply_raw_step_with_map(
                                    cur_q,
                                    t_an,
                                    mp_an,
                                    m_step,
                                    freeze_rebalancing=freeze_flag,
                                    attach_fi_loops=True,
                                )
                                if step is None:
                                    continue
                                nxt_q, idx_map = step
                                if um_orig_idx not in idx_map:
                                    continue
                                nxt_z = {}
                                for old_i, z_val in active.items():
                                    if old_i in (src, dst):
                                        continue
                                    if old_i in idx_map:
                                        nxt_z[idx_map[old_i]] = z_val
                                nxt_z[idx_map[um_orig_idx]] = (
                                    active[src] + active[dst]
                                )
                                next_branches.append((nxt_q, nxt_z))
                        elif r_src * z_src <= r_dst * z_dst and (
                            (r_src * z_src) % z_dst == 0
                        ):
                            d_rank_sub = (r_src * z_src) // z_dst
                            m_gcd = math.gcd(r_src, d_rank_sub)
                            if r_src == d_rank_sub:
                                continue
                            virt_q = copy.deepcopy(cur_q)
                            virt_q.graph.nodes[dst]["data"].rank = d_rank_sub
                            _, vecs, _ = cls._solve_2node_fi_extremal(
                                virt_q,
                                src,
                                dst,
                                freeze_rebalancing=freeze_flag,
                                max_visits=max_visits,
                                max_paths=max_paths,
                                warn=warn,
                            )
                            for s_vec in vecs:
                                tmpl, mp = cls._build_template_from_s_vec(
                                    cur_q, s_vec
                                )
                                step = cls._apply_raw_step_with_map(
                                    cur_q,
                                    tmpl,
                                    mp,
                                    m_gcd,
                                    freeze_rebalancing=freeze_flag,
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
                                next_branches.append((nxt_q, nxt_z))
                if next_branches:
                    break

            for nxt_q, nxt_z in next_branches:
                _rec(nxt_q, nxt_z)

        _rec(quiver, zeta_map)
        if truncated_states:
            _emit_user_warning(
                f"Weighted FI cascade reached max_states={max_states}; "
                "intermediate state exploration was truncated.",
                warn=warn,
                stacklevel=2,
            )
        return results

    @staticmethod
    def _pack_disjoint_quivers(branches: list[Quiver]) -> Quiver:
        """Pack multiple branch quivers into a disjoint-union `Quiver`.

        Args:
            branches (list[Quiver]): Non-empty list of deformed branch quivers.

        Returns:
            Quiver: Single branch when `len(branches) == 1`, or disjoint union
                preserving node metadata, edges, hyperedges, and `free_hypers`
                otherwise.
        """
        return pack_disjoint_quivers(branches)

    def deform_fi_branches(
        self,
        fi_nodes: Sequence[int] | Mapping[int, int],
        *,
        check_hb: bool = True,
        reset_flags: bool = True,
        freeze_rebalancing: bool = False,
        allow_bad_quivers: bool = False,
        allow_bad_leaves: bool = False,
        max_paths: int = 64,
        max_visits: int = 60_000,
        max_states: int = 256,
    ) -> list[Quiver]:
        """Compute all non-isomorphic extremal IR branches of an FI deformation.

        Supports:
        - Arbitrary 2-node unitary FI deformations `(u, v)` of any gauge ranks
          `(r_u, r_v)` via the exact extremal FI-meson solver (`min S`),
          including non-adjacent `(m, 2m)` D-type flows, general `(a_u, a_v)`
          multi-branch E-type flows, and multi-edge/adjoint-loop free
          hypermultiplet (`free_hypers`) production.
        - 3-node adjacent or non-adjacent balanced-tail (`2 * N_b = N_u + N_w`)
          and additive (`N_u + N_v = N_w`) flows.
        - 4-node adjacent or non-adjacent balanced central junctions
          (`2 * N_b = N_a + N_c + N_d`).
        - General `k`-node (`3 <= k <= 10`, including `k >= 5`) automatic
          `+/-1` partition flows (`sum_{i in A} N_i = sum_{j in B} N_j`,
          testing at most `2^(k - 1) <= 512` sign partitions) and explicit
          weighted FI dictionaries `{node_idx: zeta_i}` satisfying
          `sum_i N_i * zeta_i == 0` for arbitrary `k >= 2`.

        Internal complexity guards bound chordless spine searches
        (`max_paths = 64`), 2-node extremal DFS visits (`max_visits = 60_000`),
        and weighted FI cascade memoization (`max_states = 256`), emitting an
        `MqtoolsWarning` (when `self.warn` is `True`) if any search limit is
        reached.

        Args:
            fi_nodes (Sequence[int] | Mapping[int, int]): Either a sequence of
                `>= 2` distinct unitary gauge node indices (up to `10` nodes
                for automatic `+/-1` subset partitioning) or a mapping
                `{node_idx: zeta_i}` of non-zero integer FI parameters.
            check_hb (bool): If `True`, retains only branches whose quaternionic
                Higgs branch dimension equals `self.quiver.dim_hb`. Defaults
                to `True`.
            reset_flags (bool): If `True`, clears `is_rebalancing` flags on all
                returned branch quivers. Defaults to `True`.
            freeze_rebalancing (bool): If `True`, preserves existing
                `is_rebalancing=True` markers on input nodes and excludes them
                from template matching and `U(m)` excess restoration. Defaults
                to `False`.
            allow_bad_quivers (bool): If `False`, raises `ValueError` when the
                parent quiver is classified as `"Bad"`. Defaults to `False`.
            allow_bad_leaves (bool): If `False`, filters out candidate leaves
                classified as `"Bad"`. Defaults to `False`.
            max_paths (int): Upper bound on chordless FI path enumeration.
                Defaults to `64`.
            max_visits (int): Upper bound on 2-node extremal DFS node visits.
                Defaults to `60_000`.
            max_states (int): Upper bound on memoized intermediate cascade
                states. Defaults to `256`.

        Returns:
            list[Quiver]: Non-empty list of non-isomorphic deformed `Quiver`
                branches.

        Raises:
            ValueError: If `fi_nodes` has fewer than 2 active nodes, contains
                duplicates or non-unitary/flavor nodes, exceeds the `<= 10`
                active-node cap for automatic `+/-1` partition enumeration on
                sequence inputs, starts from a `"Bad"` parent when
                `allow_bad_quivers=False`, violates FI neutrality or rank
                rules, or admits no `dim_hb`-preserving deformation.
        """
        q0 = copy.deepcopy(self.quiver)
        if not freeze_rebalancing:
            for nd_init in q0.nodes:
                nd_init.is_rebalancing = False
        parent_is_bad = q0.classify_quiver() == "Bad"
        if parent_is_bad and not allow_bad_quivers:
            raise ValueError(
                "Parent quiver is classified as 'Bad'; pass "
                "allow_bad_quivers=True to run FI deformations on bad quivers."
            )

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
            if freeze_rebalancing and nd.is_rebalancing:
                raise ValueError(
                    f"FI node {idx} ({nd}) is marked as a rebalancing node "
                    "and cannot be deformed when freeze_rebalancing=True."
                )

        if explicit_zeta is not None:
            flux_sum = sum(q0[i].rank * z for i, z in explicit_zeta.items())
            if flux_sum != 0:
                raise ValueError(
                    "Weighted fi_nodes must satisfy sum_i N_i * zeta_i == 0; "
                    f"got sum={flux_sum} for {explicit_zeta}."
                )

        orig_hb = _dim_hb(q0, warn=False)
        branches: list[Quiver] = []

        def _hb_ok(cand_q: Quiver) -> bool:
            """Check Higgs branch conservation and non-badness.

            Args:
                cand_q (Quiver): Candidate deformed quiver.

            Returns:
                bool: `True` when `cand_q` passes badness and `dim_hb` checks.
            """
            if not check_hb:
                return not (
                    not allow_bad_leaves
                    and not parent_is_bad
                    and cand_q.classify_quiver() == "Bad"
                )
            if not allow_bad_leaves and cand_q.classify_quiver() == "Bad":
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
            for cand in self._iter_weighted_fi_cascades(
                q0,
                explicit_zeta,
                max_states=max_states,
                max_paths=max_paths,
                max_visits=max_visits,
                warn=self.warn,
            ):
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
                q0,
                u,
                v,
                freeze_rebalancing=True,
                max_visits=max_visits,
                max_paths=max_paths,
                warn=self.warn,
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
                    q0,
                    u_small,
                    v_large,
                    m,
                    freeze_rebalancing=True,
                    max_paths=max_paths,
                    warn=self.warn,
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

            # Rule 3: Balanced pivot (u - ... - b - ... - w, 2*r_b == r_u + r_w)
            is_bal_3 = r_u < r_b < r_w and 2 * r_b == r_u + r_w
            if is_bal_3:
                chains_ubw = self._iter_chains_through_pivot(
                    q0,
                    u,
                    b,
                    w,
                    r_u,
                    freeze_rebalancing=True,
                    max_paths=max_paths,
                    warn=self.warn,
                )
                for chain in chains_ubw:
                    t_c = DynkinDiagram.get_an(len(chain))
                    mp_c = {nid: pos_i for pos_i, nid in enumerate(chain)}
                    step1 = self._apply_raw_step_with_map(
                        q0,
                        t_c,
                        mp_c,
                        r_u,
                        freeze_rebalancing=True,
                        attach_fi_loops=True,
                    )
                    if step1 is None:
                        continue
                    mid, map1 = step1
                    b_mid = map1.get(b)
                    w_mid = map1.get(w)
                    m2 = r_b - r_u
                    if b_mid is None or w_mid is None:
                        continue
                    for freeze_flag in (True, False):
                        before_cnt = len(branches)
                        m_d, vecs_d, comp_d = self._solve_2node_fi_extremal(
                            mid,
                            b_mid,
                            w_mid,
                            freeze_rebalancing=freeze_flag,
                            max_visits=max_visits,
                            max_paths=max_paths,
                            warn=self.warn,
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
                                freeze_rebalancing=freeze_flag,
                                attach_fi_loops=True,
                            )
                            if step2 is not None:
                                _record(step2[0])
                        if not comp_d and len(branches) == before_cnt:
                            for d_tmpl, d_map in self._iter_fi_d_mappings(
                                mid,
                                b_mid,
                                w_mid,
                                m2,
                                freeze_rebalancing=freeze_flag,
                                max_paths=max_paths,
                                warn=self.warn,
                            ):
                                step2 = self._apply_raw_step_with_map(
                                    mid,
                                    d_tmpl,
                                    d_map,
                                    m2,
                                    freeze_rebalancing=freeze_flag,
                                    attach_fi_loops=True,
                                )
                                if step2 is not None:
                                    _record(step2[0])
                        if len(branches) > before_cnt:
                            break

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
                        max_paths=max_paths,
                        warn=self.warn,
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
                        for freeze_flag in (True, False):
                            before_cnt = len(branches)
                            paths2 = self._iter_fi_a_paths(
                                mid,
                                n2_mid,
                                w_mid,
                                m2,
                                freeze_rebalancing=freeze_flag,
                                max_paths=max_paths,
                                warn=self.warn,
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
                                    freeze_rebalancing=freeze_flag,
                                    attach_fi_loops=True,
                                )
                                if step2 is not None:
                                    _record(step2[0])
                            if len(branches) > before_cnt:
                                break

            if not branches and not is_bal_3 and r_u + r_b != r_w:
                raise ValueError(
                    f"Unsupported 3-node FI ranks ({r_u}, {r_b}, {r_w}); "
                    "expected N_1 + N_2 = N_3, 2*N_2 = N_1 + N_3, "
                    "or explicit {node: zeta} dictionary."
                )

        else:
            is_bal_4 = False
            # Rule 5: 4-node balanced central junction (adjacent / non-adjacent)
            if len(nodes_seq) == 4:
                by_desc = sorted(
                    nodes_seq, key=lambda idx: q0[idx].rank, reverse=True
                )
                center_b = by_desc[0]
                a_id, c_id, d_id = by_desc[1], by_desc[2], by_desc[3]
                r_b, r_a, r_c, r_d = (
                    q0[center_b].rank,
                    q0[a_id].rank,
                    q0[c_id].rank,
                    q0[d_id].rank,
                )
                if 2 * r_b == r_a + r_c + r_d and r_b > r_a:
                    m1 = r_a + r_c - r_b
                    m2 = r_b - r_a
                    m3 = r_b - r_c
                    if m1 > 0 and m2 > 0 and m3 > 0:
                        is_bal_4 = True
                        forb1 = {d_id} if r_d < m1 + m2 + m3 else set()
                        chains1 = self._iter_chains_through_pivot(
                            q0,
                            a_id,
                            center_b,
                            c_id,
                            m1,
                            freeze_rebalancing=True,
                            forbidden=forb1,
                            max_paths=max_paths,
                            warn=self.warn,
                        )
                        for ch1 in chains1:
                            t1 = DynkinDiagram.get_an(len(ch1))
                            mp1 = {nid: pos for pos, nid in enumerate(ch1)}
                            s1 = self._apply_raw_step_with_map(
                                q0,
                                t1,
                                mp1,
                                m1,
                                freeze_rebalancing=True,
                                attach_fi_loops=True,
                            )
                            if s1 is None:
                                continue
                            q1, map1 = s1
                            if (
                                d_id not in map1
                                or center_b not in map1
                                or c_id not in map1
                                or a_id not in map1
                            ):
                                continue
                            d1, b1, c1, a1 = (
                                map1[d_id],
                                map1[center_b],
                                map1[c_id],
                                map1[a_id],
                            )
                            forb2 = {a1} if q1[a1].rank < m2 + m3 else set()
                            chains2 = self._iter_chains_through_pivot(
                                q1,
                                d1,
                                b1,
                                c1,
                                m2,
                                freeze_rebalancing=True,
                                forbidden=forb2,
                                max_paths=max_paths,
                                warn=self.warn,
                            )
                            for ch2 in chains2:
                                t2 = DynkinDiagram.get_an(len(ch2))
                                mp2 = {nid: pos for pos, nid in enumerate(ch2)}
                                s2 = self._apply_raw_step_with_map(
                                    q1,
                                    t2,
                                    mp2,
                                    m2,
                                    freeze_rebalancing=True,
                                    attach_fi_loops=True,
                                )
                                if s2 is None:
                                    continue
                                q2, map2 = s2
                                if (
                                    a1 not in map2
                                    or b1 not in map2
                                    or d1 not in map2
                                ):
                                    continue
                                a2, b2, d2 = map2[a1], map2[b1], map2[d1]
                                for freeze_flag in (True, False):
                                    before_cnt = len(branches)
                                    chains3 = self._iter_chains_through_pivot(
                                        q2,
                                        a2,
                                        b2,
                                        d2,
                                        m3,
                                        freeze_rebalancing=freeze_flag,
                                        max_paths=max_paths,
                                        warn=self.warn,
                                    )
                                    for ch3 in chains3:
                                        t3 = DynkinDiagram.get_an(len(ch3))
                                        mp3 = {
                                            nid: pos
                                            for pos, nid in enumerate(ch3)
                                        }
                                        s3 = self._apply_raw_step_with_map(
                                            q2,
                                            t3,
                                            mp3,
                                            m3,
                                            freeze_rebalancing=freeze_flag,
                                            attach_fi_loops=True,
                                        )
                                        if s3 is not None:
                                            _record(s3[0])
                                    if len(branches) > before_cnt:
                                        break
                        if not branches:
                            for cand in self._iter_weighted_fi_cascades(
                                q0,
                                {center_b: -2, a_id: 1, c_id: 1, d_id: 1},
                                max_states=max_states,
                                max_paths=max_paths,
                                max_visits=max_visits,
                                warn=self.warn,
                            ):
                                _record(cand)

            # General k-node (4 <= k <= 10) +/-1 partition cascades: fixing
            # `nodes_seq[0]` to +1 bounds automatic subset enumeration at
            # `2^(k - 1) <= 512` sign assignments; larger active sets require
            # an explicit `{node: zeta}` dictionary.
            if not branches:
                if len(nodes_seq) > 10 and not is_bal_4:
                    raise ValueError(
                        f"Automatic +/-1 FI partition search is capped at "
                        f"<= 10 active nodes (2^(k-1) <= 512 subsets), got "
                        f"{len(nodes_seq)} nodes ({nodes_seq}); pass an "
                        "explicit {node: zeta} dictionary with "
                        "sum_i N_i * zeta_i == 0."
                    )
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
                    if not valid_partitions and not is_bal_4:
                        raise ValueError(
                            f"Unsupported {len(nodes_seq)}-node FI ranks "
                            f"{[q0[i].rank for i in nodes_seq]}; pass an "
                            "explicit {node: zeta} dictionary with "
                            "sum_i N_i * zeta_i == 0."
                        )
                    for z_cand in valid_partitions:
                        for cand in self._iter_weighted_fi_cascades(
                            q0,
                            z_cand,
                            max_states=max_states,
                            max_paths=max_paths,
                            max_visits=max_visits,
                            warn=self.warn,
                        ):
                            _record(cand)
                elif not is_bal_4:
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
        freeze_rebalancing: bool = False,
        return_all: bool = False,
        allow_bad_quivers: bool = False,
        allow_bad_leaves: bool = False,
        max_paths: int = 64,
        max_visits: int = 60_000,
        max_states: int = 256,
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
                Higgs branch dimension equals `self.quiver.dim_hb`. Defaults
                to `True`.
            reset_flags (bool): If `True`, clears `is_rebalancing` flags on the
                returned quiver(s) once the FI move completes. Defaults to
                `True`.
            freeze_rebalancing (bool): If `True`, preserves existing
                `is_rebalancing=True` markers on input nodes and excludes them
                from template matching and `U(m)` excess restoration. Defaults
                to `False`.
            return_all (bool): If `True`, return `list[Quiver]` containing all
                non-isomorphic extremal branches. Defaults to `False`.
            allow_bad_quivers (bool): If `False`, raises `ValueError` when the
                parent quiver is classified as `"Bad"`. Defaults to `False`.
            allow_bad_leaves (bool): If `False`, filters out candidate leaves
                classified as `"Bad"`. Defaults to `False`.
            max_paths (int): Upper bound on chordless FI path enumeration.
                Defaults to `64`.
            max_visits (int): Upper bound on 2-node extremal DFS node visits.
                Defaults to `60_000`.
            max_states (int): Upper bound on memoized intermediate cascade
                states. Defaults to `256`.

        Returns:
            Quiver | list[Quiver]: Deformed magnetic quiver (or list of
                extremal branch quivers when `return_all=True`).

        Raises:
            ValueError: If `fi_nodes` has invalid cardinality, references
                non-unitary or flavor nodes, starts from a `"Bad"` parent when
                `allow_bad_quivers=False`, violates FI rank/neutrality rules,
                or changes the Higgs branch dimension when `check_hb=True`.
        """
        branches = self.deform_fi_branches(
            fi_nodes,
            check_hb=check_hb,
            reset_flags=reset_flags,
            freeze_rebalancing=freeze_rebalancing,
            allow_bad_quivers=allow_bad_quivers,
            allow_bad_leaves=allow_bad_leaves,
            max_paths=max_paths,
            max_visits=max_visits,
            max_states=max_states,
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
        allow_bad_quivers: bool = False,
        allow_bad_leaves: bool = False,
        unit_ranks: bool | str = False,
        warn: bool | None = None,
    ) -> Quiver | list[Quiver] | None:
        """Perform a scaled template subtraction or multi-node FI deformation.

        Reduces target node ranks by `multiplicity * template_ranks` and adds a
        long-root `U(multiplicity)` rebalancing node connected to surviving
        non-flavor (and, when `freeze_rebalancing=True`, non-rebalancing) nodes
        with edge multiplicity `(target_excess - current_excess) //
        multiplicity`. For finite (non-good) FI templates, accounts for
        `h_loops(s)` free hypermultiplets (`multiplicity == 1`) or `U(m)`
        adjoint self-loops (`multiplicity >= 2`) and drops decoupled `U(1)`
        rebalancing nodes upon complete Higgsing. When `fi_nodes` is supplied,
        delegates directly to `deform_fi`.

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
                (non-good) FI templates and excludes stationary
                `delta_cb == 0` 1-node `A1` self-maps. Defaults to `False`.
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
            allow_bad_quivers (bool): Whether to permit deformations starting
                from `"Bad"` parent quivers. Defaults to `False`.
            allow_bad_leaves (bool): Whether to retain candidate leaves
                classified as `"Bad"`. Defaults to `False`.
            unit_ranks (bool | str): Finite Dynkin template rank convention
                (`False` for Kac / highest-root marks, `True` for all-`U(1)`
                templates, or `"both"`). Defaults to `False`.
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
        if multiplicity is not None:
            if isinstance(multiplicity, bool) or not isinstance(
                multiplicity, int
            ):
                raise TypeError(
                    "multiplicity must be an integer >= 1, "
                    f"got {type(multiplicity).__name__}: {multiplicity!r}."
                )
            if multiplicity < 1:
                raise ValueError(
                    f"multiplicity must be >= 1, got {multiplicity}."
                )
        if fi_nodes is not None:
            return self.deform_fi(
                fi_nodes,
                check_hb=check_hb,
                freeze_rebalancing=freeze_rebalancing,
                return_all=return_all,
                allow_bad_quivers=allow_bad_quivers,
                allow_bad_leaves=allow_bad_leaves,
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
                allow_bad_quivers=allow_bad_quivers,
                allow_bad_leaves=allow_bad_leaves,
                unit_ranks=unit_ranks,
            )
            return self.apply_subtraction(
                matches[subquiver],
                check_hb=check_hb,
                freeze_rebalancing=freeze_rebalancing,
                allow_bad_quivers=allow_bad_quivers,
                allow_bad_leaves=allow_bad_leaves,
                unit_ranks=unit_ranks,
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
                allow_bad_quivers=allow_bad_quivers,
                allow_bad_leaves=allow_bad_leaves,
                unit_ranks=unit_ranks,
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
                    allow_bad_quivers=allow_bad_quivers,
                    allow_bad_leaves=allow_bad_leaves,
                    unit_ranks=unit_ranks,
                )
            matched = _find_match_by_name(matches, subquiver)
            return self.apply_subtraction(
                matched,
                check_hb=check_hb,
                freeze_rebalancing=freeze_rebalancing,
                allow_bad_quivers=allow_bad_quivers,
                allow_bad_leaves=allow_bad_leaves,
                unit_ranks=unit_ranks,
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
                    allow_bad_quivers=allow_bad_quivers,
                    allow_bad_leaves=allow_bad_leaves,
                    unit_ranks=unit_ranks,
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
                    allow_bad_quivers=allow_bad_quivers,
                    allow_bad_leaves=allow_bad_leaves,
                    unit_ranks=unit_ranks,
                    warn=warn,
                )
        else:
            raise ValueError(f"Unsupported deformation target {subquiver!r}.")

        self.quiver.compute_excess()
        pre_ratios, _, pre_comps = _compute_gauge_lacing_ratios(self.quiver)
        eff_ratios = {
            u: pre_ratios[u]
            for comp_nodes, c_ok in pre_comps
            if c_ok
            for u in comp_nodes
        }
        result = copy.deepcopy(self.quiver)
        dim_hb_orig = _dim_hb(self.quiver, warn=False)
        s_vec: dict[int, int] = {}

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
            if t_node.rank > 0:
                if self._has_non_unit_adjoint_matter(self.quiver, q_idx):
                    raise ValueError(
                        f"Cannot deform node {q_idx} carrying non-unit/"
                        "non-adjoint tensor matter or incident to an "
                        "active hyperedge."
                    )
                s_vec[q_idx] = t_node.rank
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
                    r_i = eff_ratios.get(i, Fraction(1, 1))
                    k_i = int(r_i) if r_i.denominator == 1 and r_i > 1 else 1
                    edge_w: Any = weight if k_i == 1 else (weight, 1, k_i)
                    result.add_edge(i, um_idx, edge_w)

        is_fi_template = template.classify_quiver() != "Good"
        if not self._finalize_unitary_rebalancing(
            self.quiver,
            result,
            s_vec,
            um_idx,
            eff_mult,
            attach_fi_loops=is_fi_template,
            strict_hb=check_hb,
        ):
            return None

        # Cleanup zero-rank nodes before evaluating Higgs branch conservation
        result.drop_zeros()
        result.compute_excess()
        result.compute_connection()

        if check_hb:
            if not allow_bad_leaves and result.classify_quiver() == "Bad":
                return None
            if (
                dim_hb_orig is None
                or _dim_hb(result, warn=False) != dim_hb_orig
            ):
                return None

        return result
