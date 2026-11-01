"""Quiver deformation engine driving Kraft--Procesi, Higgs, and FI flows.

Implements combinatorial subgraph subtraction for finite, affine, and general
non-necessarily-good quiver templates, together with multi-node
Fayet--Iliopoulos (FI) deformations preserving the Higgs branch dimension.
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Generator, Sequence
from itertools import combinations

import networkx as nx

from ..generation.dynkin import DynkinDiagram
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

        Yields:
            SubtractionMatch: Validated 5-tuple deformation match.
        """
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
                            if q_data.rank < multiplier * t_data.rank:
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
                            )
                            if result is not None:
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
            allow_bad_quivers (bool): Optional compatibility flag. Defaults to
                `False`.
            allow_bad_leaves (bool): Optional compatibility flag. Defaults to
                `False`.

        Returns:
            SubtractionMatchList: List of valid `SubtractionMatch` instances.
        """
        _ = (allow_bad_quivers, allow_bad_leaves)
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
            )
        )

    @staticmethod
    def _apply_raw_step_with_map(
        quiver: Quiver,
        template: Quiver,
        mapping: dict[int, int],
        multiplicity: int,
        *,
        freeze_rebalancing: bool = True,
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

        Returns:
            tuple[Quiver, dict[int, int]] | None: Pair `(result, index_map)`
                mapping surviving old node indices to new post-`drop_zeros`
                indices, or `None` if ranks go negative or excess deficits are
                not divisible by `multiplicity`.
        """
        res = copy.deepcopy(quiver)
        for q_idx, t_idx in mapping.items():
            t_rank = template.graph.nodes[t_idx]["data"].rank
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
            target = orig_excess[i]
            current = res.graph.nodes[i]["data"].excess_number
            diff = target - current
            if diff > 0:
                if diff % multiplicity != 0:
                    return None
                weight = diff // multiplicity
                if weight > 0:
                    res.graph.add_edge(i, um_idx, weight=weight)

        surviving = sorted(
            idx
            for idx, d in res.graph.nodes(data=True)
            if d["data"].N > 0 and d["data"].rank > 0
        )
        index_map = {
            old_idx: new_idx for new_idx, old_idx in enumerate(surviving)
        }
        res.drop_zeros()
        return res, index_map

    @staticmethod
    def _find_fi_a_path(
        quiver: Quiver,
        start: int,
        end: int,
        min_rank: int,
        *,
        freeze_rebalancing: bool = True,
        forbidden: set[int] | None = None,
    ) -> list[int] | None:
        """Find shortest unit-weight gauge path of rank >= `min_rank`.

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
        blocked = forbidden or set()
        g = quiver.graph
        for ep in (start, end):
            if ep not in g or ep in blocked:
                return None
            nd = g.nodes[ep]["data"]
            if nd.is_flavor or nd.rank < min_rank:
                return None
            if freeze_rebalancing and nd.is_rebalancing:
                return None

        queue: deque[list[int]] = deque([[start]])
        visited = {start}
        while queue:
            path = queue.popleft()
            curr = path[-1]
            if curr == end:
                return path
            for nb in sorted(g.neighbors(curr)):
                if nb in visited or nb in blocked:
                    continue
                if g[curr][nb].get("weight", 1) != 1:
                    continue
                nb_data = g.nodes[nb]["data"]
                if nb_data.is_flavor or nb_data.rank < min_rank:
                    continue
                if freeze_rebalancing and nb_data.is_rebalancing:
                    continue
                visited.add(nb)
                queue.append([*path, nb])
        return None

    @staticmethod
    def _iter_fi_d_mappings(
        quiver: Quiver,
        u_small: int,
        v_large: int,
        multiplicity: int,
        *,
        freeze_rebalancing: bool = True,
    ) -> Generator[tuple[Quiver, dict[int, int]]]:
        """Yield candidate `(D_l_template, mapping)` embeddings from `(m, 2m)`.

        Walks from `u_small` (rank >= `m`) into adjacent `v_large` (rank >=
        `2*m`) along unit-weight spine nodes of rank >= `2*m` to any junction
        endpoint admitting two distinct non-spine neighbors of rank >= `m`.

        Args:
            quiver (Quiver): Active quiver graph.
            u_small (int): Leaf endpoint node index subtracted at rank `m`.
            v_large (int): Adjacent spine start node index subtracted at rank
                `2*m`.
            multiplicity (int): Rank multiplier `m`.
            freeze_rebalancing (bool): If `True`, skip rebalancing nodes.
                Defaults to `True`.

        Yields:
            tuple[Quiver, dict[int, int]]: Finite `D_l` template quiver and
                parent-to-template mapping `{q_idx: t_idx}`.
        """
        g = quiver.graph
        if not g.has_edge(u_small, v_large):
            return
        if g[u_small][v_large].get("weight", 1) != 1:
            return

        u_data = g.nodes[u_small]["data"]
        v_data = g.nodes[v_large]["data"]
        if u_data.is_flavor or v_data.is_flavor:
            return
        if freeze_rebalancing and (
            u_data.is_rebalancing or v_data.is_rebalancing
        ):
            return
        if u_data.rank < multiplicity or v_data.rank < 2 * multiplicity:
            return

        queue: deque[list[int]] = deque([[v_large]])
        while queue:
            spine = queue.popleft()
            end_node = spine[-1]
            used = {u_small, *spine}

            fork_candidates = []
            for nb in sorted(g.neighbors(end_node)):
                if nb in used:
                    continue
                if g[end_node][nb].get("weight", 1) != 1:
                    continue
                nb_data = g.nodes[nb]["data"]
                if nb_data.is_flavor or nb_data.rank < multiplicity:
                    continue
                if freeze_rebalancing and nb_data.is_rebalancing:
                    continue
                fork_candidates.append(nb)

            if len(fork_candidates) >= 2:
                d_rank = len(spine) + 3
                d_tmpl = DynkinDiagram.get_dn(d_rank)
                for f1, f2 in combinations(fork_candidates, 2):
                    mapping: dict[int, int] = {u_small: 0}
                    for s_idx, s_node in enumerate(spine, start=1):
                        mapping[s_node] = s_idx
                    mapping[f1] = d_rank - 2
                    mapping[f2] = d_rank - 1
                    yield d_tmpl, mapping

            for nb in fork_candidates:
                if g.nodes[nb]["data"].rank >= 2 * multiplicity:
                    queue.append([*spine, nb])

    def deform_fi(
        self,
        fi_nodes: Sequence[int],
        *,
        check_hb: bool = True,
        reset_flags: bool = True,
    ) -> Quiver:
        """Execute a Fayet--Iliopoulos (FI) deformation on active gauge nodes.

        Implements the five unitary magnetic quiver FI subtraction rules for 2,
        3, or 4 active gauge nodes (`sum_i N_i * xi_i = 0`):

        1. Two equal-rank nodes `(m, m)`: subtracts `m * A_l` along the
           shortest valid unit-weight gauge chain connecting them, rebalancing
           with a single `U(m)` node.
        2. Two adjacent `(m, 2m)` nodes: walks along a rank `>= 2m` spine to a
           fork with two neighbors of rank `>= m` and subtracts `m * D_l`,
           rebalancing with `U(m)`.
        3. Three adjacent balanced-tail nodes `(u, b, w)` satisfying
           `2 * N_b = N_u + N_w` with `N_u < N_b < N_w`: subtracts `N_u * A_3`
           on `(u, b, w)` followed by `(N_b - N_u) * D_l` from `(b', w')` with
           frozen intermediate rebalancing.
        4. Three additive-rank nodes `(u, v, w)` satisfying `N_u + N_v = N_w`:
           subtracts `N_v * A_{l_1}` along `(v <-> w)` followed by
           `N_u * A_{l_2}` along `(u' <-> w')` with frozen intermediate
           rebalancing.
        5. Four-node balanced trivalent junction `(a, b, c, d)` with `b`
           adjacent to `a, c, d` and `2 * N_b = N_a + N_c + N_d` (`N_d <= N_c
           <= N_a < N_b`): performs three sequential frozen `A_3` subtractions
           with multiplicities `m_1 = N_a + N_c - N_b` on `(a, b, c)`,
           `m_2 = N_b - N_a` on `(d', b', c')`, and `m_3 = N_b - N_c` on
           `(a'', b'', d'')`.

        Args:
            fi_nodes (Sequence[int]): Sequence of 2, 3, or 4 distinct unitary
                gauge node indices carrying non-zero FI parameters.
            check_hb (bool): If `True`, verifies that the final quaternionic
                Higgs branch dimension equals `self.quiver.dim_hb()`. Defaults
                to `True`.
            reset_flags (bool): If `True`, clears `is_rebalancing` flags on the
                returned quiver once the compound FI move completes. Defaults
                to `True`.

        Returns:
            Quiver: Resulting magnetic quiver after the FI deformation.

        Raises:
            ValueError: If `fi_nodes` has invalid cardinality, references
                non-unitary or flavor nodes, violates rank/topology rules, or
                changes the Higgs branch dimension when `check_hb=True`.
        """
        q0 = self.quiver
        nodes_seq = [int(i) for i in fi_nodes]
        if len(nodes_seq) not in (2, 3, 4) or len(set(nodes_seq)) != len(
            nodes_seq
        ):
            raise ValueError(
                "fi_nodes must contain 2, 3, or 4 distinct gauge node "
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

        orig_hb = _dim_hb(q0, warn=False)
        final_res: Quiver | None = None

        def _hb_ok(cand_q: Quiver) -> bool:
            """Check Higgs branch dimension conservation when `check_hb` is set.

            Args:
                cand_q (Quiver): Candidate deformed quiver.

            Returns:
                bool: `True` when `not check_hb` or `cand_q` matches `orig_hb`.
            """
            if not check_hb:
                return True
            cand_hb = _dim_hb(cand_q, warn=False)
            return orig_hb is not None and cand_hb == orig_hb

        if len(nodes_seq) == 2:
            u, v = nodes_seq
            r_u, r_v = q0[u].rank, q0[v].rank
            if r_u == r_v:
                m = r_u
                path = self._find_fi_a_path(
                    q0, u, v, m, freeze_rebalancing=True
                )
                if path is None:
                    raise ValueError(
                        f"No valid unit-weight gauge path of rank >= {m} "
                        f"connecting FI nodes ({u}, {v})."
                    )
                tmpl = DynkinDiagram.get_an(len(path))
                mapping = {node_id: pos for pos, node_id in enumerate(path)}
                step_out = self._apply_raw_step_with_map(
                    q0, tmpl, mapping, m, freeze_rebalancing=True
                )
                if step_out is not None:
                    cand, _ = step_out
                    if _hb_ok(cand):
                        final_res = cand
            elif r_u == 2 * r_v or r_v == 2 * r_u:
                u_small, v_large = (v, u) if r_u == 2 * r_v else (u, v)
                m = q0[u_small].rank
                for d_tmpl, d_map in self._iter_fi_d_mappings(
                    q0, u_small, v_large, m, freeze_rebalancing=True
                ):
                    step_out = self._apply_raw_step_with_map(
                        q0, d_tmpl, d_map, m, freeze_rebalancing=True
                    )
                    if step_out is not None:
                        cand, _ = step_out
                        if _hb_ok(cand):
                            final_res = cand
                            break
            else:
                raise ValueError(
                    f"Unsupported 2-node FI ranks ({r_u}, {r_v}); expected "
                    "(m, m) or adjacent (m, 2m)."
                )

        elif len(nodes_seq) == 3:
            u, b, w = sorted(nodes_seq, key=lambda idx: q0[idx].rank)
            r_u, r_b, r_w = q0[u].rank, q0[b].rank, q0[w].rank

            # Rule 3: Balanced tail node (u - b - w with 2 * r_b == r_u + r_w)
            is_adj_chain = (
                r_u < r_b < r_w
                and 2 * r_b == r_u + r_w
                and q0.graph.has_edge(u, b)
                and q0.graph.has_edge(b, w)
                and q0.graph[u][b].get("weight", 1) == 1
                and q0.graph[b][w].get("weight", 1) == 1
            )
            if is_adj_chain:
                a3 = DynkinDiagram.get_an(3)
                step1 = self._apply_raw_step_with_map(
                    q0,
                    a3,
                    {u: 0, b: 1, w: 2},
                    r_u,
                    freeze_rebalancing=True,
                )
                if step1 is not None:
                    mid, map1 = step1
                    b_mid = map1.get(b)
                    w_mid = map1.get(w)
                    m2 = r_b - r_u
                    if b_mid is not None and w_mid is not None:
                        for d_tmpl, d_map in self._iter_fi_d_mappings(
                            mid, b_mid, w_mid, m2, freeze_rebalancing=True
                        ):
                            step2 = self._apply_raw_step_with_map(
                                mid,
                                d_tmpl,
                                d_map,
                                m2,
                                freeze_rebalancing=True,
                            )
                            if step2 is not None:
                                cand, _ = step2
                                if _hb_ok(cand):
                                    final_res = cand
                                    break

            # Rule 4: Additive 3-node FI (r_u + r_b == r_w)
            if final_res is None and r_u + r_b == r_w:
                pair_orders = [((b, r_b), (u, r_u)), ((u, r_u), (b, r_b))]
                for (n1, m1), (n2, m2) in pair_orders:
                    forbid = {n2} if q0[n2].rank < m1 + m2 else set()
                    path1 = self._find_fi_a_path(
                        q0,
                        n1,
                        w,
                        m1,
                        freeze_rebalancing=True,
                        forbidden=forbid,
                    )
                    if path1 is None:
                        continue
                    t1 = DynkinDiagram.get_an(len(path1))
                    map_p1 = {nid: pos for pos, nid in enumerate(path1)}
                    step1 = self._apply_raw_step_with_map(
                        q0, t1, map_p1, m1, freeze_rebalancing=True
                    )
                    if step1 is None:
                        continue
                    mid, idx_map = step1
                    if n2 not in idx_map or w not in idx_map:
                        continue
                    n2_mid, w_mid = idx_map[n2], idx_map[w]
                    path2 = self._find_fi_a_path(
                        mid, n2_mid, w_mid, m2, freeze_rebalancing=True
                    )
                    if path2 is None:
                        continue
                    t2 = DynkinDiagram.get_an(len(path2))
                    map_p2 = {nid: pos for pos, nid in enumerate(path2)}
                    step2 = self._apply_raw_step_with_map(
                        mid, t2, map_p2, m2, freeze_rebalancing=True
                    )
                    if step2 is not None:
                        cand, _ = step2
                        if _hb_ok(cand):
                            final_res = cand
                            break

            if final_res is None and not is_adj_chain and r_u + r_b != r_w:
                raise ValueError(
                    f"Unsupported 3-node FI ranks ({r_u}, {r_b}, {r_w}); "
                    "expected N_1 + N_2 = N_3 or adjacent 2*N_2 = N_1 + N_3."
                )

        else:
            # Rule 5: 4-node balanced central trivalent node
            center_b: int | None = None
            for cand_b in nodes_seq:
                others = [x for x in nodes_seq if x != cand_b]
                if all(
                    q0.graph.has_edge(cand_b, x)
                    and q0.graph[cand_b][x].get("weight", 1) == 1
                    for x in others
                ):
                    center_b = cand_b
                    break
            if center_b is None:
                raise ValueError(
                    "4-node FI deformation requires one central node "
                    f"adjacent via unit-weight edges to the other three: "
                    f"{nodes_seq}."
                )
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
            if 2 * r_b != r_a + r_c + r_d or r_b <= r_a:
                raise ValueError(
                    "4-node FI deformation requires central balance "
                    "2*N_b = N_a + N_c + N_d with N_b > max(N_a, N_c, N_d); "
                    f"got N_b={r_b}, neighbors=({r_a}, {r_c}, {r_d})."
                )
            m1 = r_a + r_c - r_b
            m2 = r_b - r_a
            m3 = r_b - r_c
            if m1 <= 0 or m2 <= 0 or m3 <= 0:
                raise ValueError(
                    f"Non-positive 4-node FI step multiplicities "
                    f"({m1}, {m2}, {m3}) for ranks ({r_a}, {r_b}, {r_c}, "
                    f"{r_d})."
                )
            a3 = DynkinDiagram.get_an(3)
            s1 = self._apply_raw_step_with_map(
                q0,
                a3,
                {a_id: 0, center_b: 1, c_id: 2},
                m1,
                freeze_rebalancing=True,
            )
            if s1 is not None:
                q1, map1 = s1
                s2 = self._apply_raw_step_with_map(
                    q1,
                    a3,
                    {map1[d_id]: 0, map1[center_b]: 1, map1[c_id]: 2},
                    m2,
                    freeze_rebalancing=True,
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
                    )
                    if s3 is not None:
                        cand, _ = s3
                        if _hb_ok(cand):
                            final_res = cand

        if final_res is None:
            raise ValueError(
                f"No valid FI deformation preserving the Higgs branch "
                f"(dim_hb={orig_hb}) found for fi_nodes={nodes_seq}."
            )

        if reset_flags:
            for nd in final_res.nodes:
                nd.is_rebalancing = False

        return final_res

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
        fi_nodes: Sequence[int] | None = None,
        fi_only: bool = False,
        freeze_rebalancing: bool = False,
        mode: str | None = None,
        rank_limit: int | None = None,
        keep_connected: bool = False,
        include_affine: bool = True,
        warn: bool | None = None,
    ) -> Quiver | None:
        """Perform a scaled template subtraction or multi-node FI deformation.

        Reduces target node ranks by `multiplicity * template_ranks` and adds a
        `U(multiplicity)` rebalancing node connected to surviving non-flavor
        (and, when `freeze_rebalancing=True`, non-rebalancing) nodes with edge
        multiplicity `(target_excess - current_excess) // multiplicity`. When
        `fi_nodes` is supplied, delegates directly to `deform_fi`.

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
            fi_nodes (Sequence[int] | None, optional): Active gauge node
                indices `[i_1, ...]` triggering a Fayet--Iliopoulos deformation
                via `deform_fi`. Defaults to `None`.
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
            warn (bool | None, optional): Per-call override for diagnostic
                rebalancing `MqtoolsWarning` (`UserWarning`) notices. When
                `None`, inherits `self.warn`. Defaults to `None`.

        Returns:
            Quiver | None: The deformed `Quiver`, or `None` if `check_hb`
                rejects an explicit single-step mapping.

        Raises:
            ValueError: If `subquiver` is unmatched, lacks a required
                `template` or `mapping`, or `fi_nodes` fails validation.
        """
        _ = mode
        if fi_nodes is not None:
            return self.deform_fi(fi_nodes, check_hb=check_hb)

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

        result = copy.deepcopy(self.quiver)
        dim_hb_orig = _dim_hb(self.quiver, warn=False)

        # 1. Rank Subtraction (scaled by eff_mult)
        for q_idx, t_idx in node_map.items():
            t_rank = template.graph.nodes[t_idx]["data"].rank
            result.graph.nodes[q_idx]["data"].rank -= eff_mult * t_rank

        # 2. Identify remaining nodes (non-flavor, and non-frozen rebalancing)
        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
            and not (
                freeze_rebalancing
                and result.graph.nodes[i]["data"].is_rebalancing
            )
        ]

        # 3. Add U(eff_mult) rebalancing node
        um_idx = result.n
        um_node = QuiverNode(rank=eff_mult, is_rebalancing=True)
        result.graph.add_node(um_idx, data=um_node)

        # Compute excess
        result.compute_excess()

        original_excess = {
            i: self.quiver.graph.nodes[i]["data"].excess_number
            for i in remaining_nodes
        }

        # 4. Connect U(eff_mult)
        for i in remaining_nodes:
            target = original_excess[i]
            current = result.graph.nodes[i]["data"].excess_number
            diff = target - current

            if diff > 0:
                if diff % eff_mult != 0:
                    eff_warn = self.warn if warn is None else warn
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
                    result.graph.add_edge(i, um_idx, weight=weight)

        if check_hb and (
            dim_hb_orig is None or _dim_hb(result, warn=False) != dim_hb_orig
        ):
            return None

        # Cleanup
        result.compute_excess()
        result.compute_connection()
        result.drop_zeros()

        return result
