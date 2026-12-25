"""Quiver subtraction algorithms for Kraft--Procesi elementary transitions.

Subtracts affine Dynkin, orthosymplectic, and exotic elementary slice
subquivers from 3d N=4 magnetic quivers and restores gauge balance via node
rebalancing rules on spectator nodes.
"""

from __future__ import annotations

import copy
import math
import re
import warnings
from collections.abc import Generator
from fractions import Fraction
from typing import Any

import networkx as nx

from ..analysis import _to_directed_charge_graph
from ..generation.dynkin import AffineDynkinQuivers
from ..generation.slices import (
    ElementarySliceQuivers,
    OrthosymplecticSliceQuivers,
    os_slice_quivers,
)
from ..liealgebras.properties import canonicalize_algebra
from ..physics import (
    _compute_gauge_lacing_ratios,
    _find_parity_anomalous_nodes,
    _get_quiver_hyperedges,
    _unpack_edge_channels,
    _unpack_self_loop_channels,
)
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
            # Custom non-Cartan slice tokens fail canonicalize_algebra.
            continue
    return False


def _is_orthosymplectic_quiver(quiver: Quiver) -> bool:
    """Return whether `quiver` is an orthosymplectic magnetic quiver.

    Args:
        quiver (Quiver): Target quiver instance to inspect.

    Returns:
        bool: `True` when `quiver.graph_type == "OS"` or every non-flavor
            gauge node belongs to `("SO", "USp")`.
    """
    if quiver.graph_type == "OS":
        return True
    gauge_nodes = [n for n in quiver.nodes if not n.is_flavor]
    return bool(gauge_nodes) and all(
        n.algebra in ("SO", "USp") for n in gauge_nodes
    )


def _os_kleinian_requested(algebra: str | list[str] | None) -> bool:
    """Return whether `algebra` explicitly requests an OS Kleinian slice.

    Args:
        algebra (str | list[str] | None): Optional slice or family filter.

    Returns:
        bool: `True` if any filter token explicitly names an uppercase
            Kleinian `"A..."` or `"D..."` slice without `"^(1)"`.
    """
    if algebra is None:
        return False
    tokens = [algebra] if isinstance(algebra, str) else list(algebra)
    for tok in tokens:
        s = tok.strip()
        if s.endswith("^(1)"):
            continue
        for suf in ("_OS", "_os"):
            if s.endswith(suf):
                s = s[: -len(suf)].strip()
        clean = s.replace("_", "").replace("{", "").replace("}", "")
        if clean in ("A", "D") or re.match(r"^[AD]\d+$", clean):
            return True
    return False


def _non_loop_graph_signature(
    graph: nx.Graph,
) -> tuple[int, int, tuple[int, ...]]:
    """Compute a self-loop-invariant `(n_nodes, n_edges, degrees)` signature.

    Args:
        graph (nx.Graph): Target NetworkX graph or subgraph view.

    Returns:
        tuple[int, int, tuple[int, ...]]: Node count, non-self-loop edge count,
            and sorted non-self-loop vertex degrees.
    """
    deg_map: dict[Any, int] = dict.fromkeys(graph.nodes(), 0)
    edge_cnt = 0
    for u, v in graph.edges():
        if u != v:
            edge_cnt += 1
            deg_map[u] += 1
            deg_map[v] += 1
    return (
        graph.number_of_nodes(),
        edge_cnt,
        tuple(sorted(deg_map.values())),
    )


def _strip_graph_self_loops(graph: nx.Graph) -> nx.Graph:
    """Return a shallow graph copy with all self-loop edges `(u, u)` removed.

    Args:
        graph (nx.Graph): Input quiver graph or induced subgraph.

    Returns:
        nx.Graph: Copy of `graph` without `(u, u)` self-loop edges.
    """
    copied = graph.copy()
    loop_nodes = [u for u in copied.nodes() if copied.has_edge(u, u)]
    for u in loop_nodes:
        copied.remove_edge(u, u)
    return copied


def _count_adjoint_self_loops(graph: nx.Graph, node_idx: int) -> int:
    """Count unit-charge adjoint self-loop hypermultiplets on `node_idx`.

    Args:
        graph (nx.Graph): Quiver graph containing `node_idx`.
        node_idx (int): Vertex index to inspect.

    Returns:
        int: Total unit-charge adjoint self-loop multiplicity on `node_idx`
        (`0` if loop-free).
    """
    if not graph.has_edge(node_idx, node_idx):
        return 0
    raw_w = graph[node_idx][node_idx].get("weight", 1)
    alg = graph.nodes[node_idx]["data"].algebra
    return sum(
        mult
        for mult, _q, _rep, _half in _unpack_self_loop_channels(raw_w, alg)
        if mult > 0 and abs(int(_q)) == 1 and _rep in (None, "adjoint")
    )


class QuiverSubtraction(BaseDeformer):
    """Engine for identifying and performing Kraft--Procesi quiver subtractions.

    Supports untwisted and twisted affine Dynkin templates, built-in
    orthosymplectic elementary slices (with `D <-> B` parity-flipping `SO(N)`
    transitions and optional flavor rebalancing), exotic unitary/NSL ICSS
    slices, and sub-multiplicity loop/NSL multi-edge subtractions.
    """

    def _resolve_builtin_os_templates(
        self,
        eff_limit: int,
        algebra: str | list[str] | None,
        *,
        include_kleinian: bool,
    ) -> tuple[list[tuple[str, Quiver]], set[str]]:
        """Populate built-in pure-gauge orthosymplectic subtraction templates.

        Args:
            eff_limit (int): Effective maximum Cartan rank bound.
            algebra (str | list[str] | None): Optional algebra or slice filter.
            include_kleinian (bool): Whether to include `dim_cb == 1` Kleinian
                loop slices (`A_{2m-1}` and `D_m`).

        Returns:
            tuple[list[tuple[str, Quiver]], set[str]]: List of `(name, Quiver)`
                pairs and set of linear gauge-difference `*_sub` template names.
        """
        has_flavor = any(n.is_flavor for n in self.quiver.nodes)
        keep_klein = include_kleinian or _os_kleinian_requested(algebra)
        raw_items = os_slice_quivers(
            rank_limit=eff_limit,
            algebra=algebra,
            unique=False,
            framed=False,
            subtraction_chains=has_flavor,
        ).items()

        resolved: list[tuple[str, Quiver]] = []
        sub_chain_names: set[str] = set()
        for nm, tq in raw_items:
            if any(nd.is_flavor for nd in tq.nodes):
                continue
            if not keep_klein and re.match(r"^[AD]\d+$", nm):
                continue
            resolved.append((nm, tq))
            if nm.endswith("_sub"):
                sub_chain_names.add(nm)

        if (
            has_flavor
            and eff_limit >= 3
            and OrthosymplecticSliceQuivers._matches_filter("d3_sub", algebra)
        ):
            d3_chain = Quiver(
                [
                    QuiverNode(N=2, algebra="SO"),
                    QuiverNode(N=2, algebra="USp"),
                    QuiverNode(N=2, algebra="SO"),
                ],
                [(0, 1, 1), (1, 2, 1)],
                graph_type="OS",
            )
            resolved.append(("d3_sub", d3_chain))
            sub_chain_names.add("d3_sub")

        return resolved, sub_chain_names

    def _extend_with_exotic_slices(
        self,
        resolved_templates: list[tuple[str, Quiver]],
        eff_limit: int,
        algebra: str | list[str] | None,
        *,
        include_kleinian: bool,
        include_submultiplicity: bool,
        prefer_slice_names: bool = False,
    ) -> list[tuple[str, Quiver]]:
        """Append exotic ICSS, twisted affine, and coprime `(p, q)` slices.

        Args:
            resolved_templates (list[tuple[str, Quiver]]): Base template list.
            eff_limit (int): Maximum Cartan rank / parameter bound.
            algebra (str | list[str] | None): Optional slice/algebra filter.
            include_kleinian (bool): Whether to include Kleinian `A_m` and
                `Kleinian_D_m` templates.
            include_submultiplicity (bool): Whether to include 2-node coprime
                `(1, p, q)` realizations of the non-normal slice `"m"`.
            prefer_slice_names (bool, optional): If `True`, prioritize
                canonical `ElementarySliceQuivers` names (`"a2"`, `"c3"`,
                `"d3"`, `"af4"`) over `"^(1)"`/`"^(2)"` affine labels. Defaults
                to `False`.

        Returns:
            list[tuple[str, Quiver]]: Deduplicated list of `(name, Quiver)`
                templates.
        """
        max_nsl_q = 1
        coprime_pq: set[tuple[int, int]] = set()
        for u, v, d in self.quiver.graph.edges(data=True):
            if u == v:
                continue
            for mult, q_u, q_v in _unpack_edge_channels(
                d.get("weight", 1), u, v
            ):
                max_nsl_q = max(max_nsl_q, q_u, q_v)
                if (
                    mult == 1
                    and q_u >= 2
                    and q_v >= 2
                    and math.gcd(q_u, q_v) == 1
                ):
                    lo_q, hi_q = (q_u, q_v) if q_u <= q_v else (q_v, q_u)
                    coprime_pq.add((lo_q, hi_q))

        max_loops = max(
            (
                _count_adjoint_self_loops(self.quiver.graph, idx)
                for idx in self.quiver.graph.nodes()
            ),
            default=0,
        )

        seen_hashes: set[str] = set()
        out: list[tuple[str, Quiver]] = []

        def _add_pair(lbl: str, tq: Quiver) -> None:
            """Insert `(lbl, tq)` if its structural WL hash is unseen.

            Args:
                lbl (str): Template label.
                tq (Quiver): Template quiver.
            """
            h_val = tq.get_wl_hash(include_rebalancing=False)
            if h_val not in seen_hashes:
                seen_hashes.add(h_val)
                out.append((lbl, tq))

        if not prefer_slice_names:
            for nm, tq in resolved_templates:
                _add_pair(nm, tq)

        keep_klein_a = include_kleinian or _os_kleinian_requested(algebra)
        for nm, tq in ElementarySliceQuivers.get_templates(
            rank_limit=max(eff_limit, max_nsl_q),
            algebra=algebra,
            include_non_normal=False,
        ):
            if not keep_klein_a and re.match(r"^A\d+$", nm):
                continue
            _add_pair(nm, tq)

        for nm_tw, tq_tw in AffineDynkinQuivers.get_templates(
            eff_limit, algebra, include_twisted=True
        ):
            lbl_tw = (
                "d3"
                if (prefer_slice_names and nm_tw in ("A3^(2)", "D3^(2)"))
                else nm_tw
            )
            _add_pair(lbl_tw, tq_tw)

        if max_nsl_q >= 2 and eff_limit >= 3:
            for k1 in range(1, max_nsl_q + 1):
                for k2 in range(k1, max_nsl_q + 1):
                    if k1 + k2 < 4:
                        continue
                    j_lbl = (
                        "d3"
                        if (prefer_slice_names and k1 == 2 and k2 == 2)
                        else f"J_{{{k1},{k2}}}"
                    )
                    if ElementarySliceQuivers._matches_filter(
                        j_lbl, algebra
                    ) or ElementarySliceQuivers._matches_filter(
                        f"J_{{{k1},{k2}}}", algebra
                    ):
                        _add_pair(
                            j_lbl, ElementarySliceQuivers.j_slice(k1, k2)
                        )

        if include_kleinian and max_loops >= 2:
            for m_d in range(3, max_loops + 2):
                d_lbl = f"Kleinian_D{m_d}"
                if (
                    algebra is None
                    or ElementarySliceQuivers._matches_filter(d_lbl, algebra)
                    or _os_kleinian_requested(algebra)
                ):
                    _add_pair(d_lbl, ElementarySliceQuivers.kleinian_d(m_d))

        if prefer_slice_names:
            for nm, tq in resolved_templates:
                _add_pair(nm, tq)

        if (
            include_submultiplicity
            and coprime_pq
            and ElementarySliceQuivers._matches_filter("m", algebra)
        ):
            for p_val, q_val in sorted(coprime_pq):
                pq_tmpl = Quiver(
                    [QuiverNode(rank=1), QuiverNode(rank=1)],
                    [(0, 1, (1, p_val, q_val))],
                )
                _add_pair("m", pq_tmpl)

        return out

    def _match_subgraph_for_subtraction(
        self,
        subquiver: SubQuiver,
        template: Quiver,
        *,
        include_submultiplicity: bool = False,
    ) -> Generator[dict[int, int]]:
        """Yield valid mappings `{parent_idx: template_idx}` for subtraction.

        When `include_submultiplicity=False`, delegates directly to exact
        `self._match_subgraph`. When `include_submultiplicity=True`, also
        supports:
        1. Neutral self-loop tolerance on `U(1)` template nodes matching
           adjoint-looped parent `U(k)@` gauge nodes (`2209.15016` Sec. 4).
        2. Two-node NSL multi-edge `(m, 1, l)` / `(m, l, 1)` matching against
           Kleinian `A_{m-1}` (`U(1) =m= U(1)`, `m >= 2`, `2209.15016`
           Eq. (4.4)).

        Args:
            subquiver (SubQuiver): Candidate gauge-only subquiver of
                `self.quiver`.
            template (Quiver): Elementary slice template quiver.
            include_submultiplicity (bool, optional): Enable loop-tolerant and
                NSL-Kleinian matching. Defaults to `False`.

        Yields:
            dict[int, int]: Node index mapping `{parent_node_idx: t_node_idx}`.
        """
        if not include_submultiplicity:
            yield from self._match_subgraph(subquiver, template)
            return

        seen_maps: set[tuple[tuple[int, int], ...]] = set()
        for exact_mp in self._match_subgraph(subquiver, template):
            sig = tuple(sorted(exact_mp.items()))
            if sig not in seen_maps:
                seen_maps.add(sig)
                yield exact_mp

        parent_hes = _get_quiver_hyperedges(self.quiver)
        if parent_hes:
            sub_set = set(subquiver.node_indices)
            for he in parent_hes:
                overlap = len(set(he["nodes"]) & sub_set)
                if 0 < overlap < len(he["nodes"]):
                    return
                if overlap == len(he["nodes"]) and not _get_quiver_hyperedges(
                    template
                ):
                    return

        raw_sub_g = getattr(subquiver, "subgraph", subquiver.graph)

        # Check 2-node NSL multi-edge `(m, 1, l)` / `(m, l, 1)` against `A_m`
        if (
            template.n == 2
            and raw_sub_g.number_of_nodes() == 2
            and not _get_quiver_hyperedges(template)
            and not template.graph.has_edge(0, 0)
            and not template.graph.has_edge(1, 1)
            and template.graph.has_edge(0, 1)
        ):
            t0 = template.graph.nodes[0]["data"]
            t1 = template.graph.nodes[1]["data"]
            tw = template.graph[0][1].get("weight", 1)
            if (
                t0.algebra == "U"
                and t1.algebra == "U"
                and t0.rank == 1
                and t1.rank == 1
                and isinstance(tw, int)
                and not isinstance(tw, bool)
                and tw >= 2
            ):
                u_a, u_b = sorted(raw_sub_g.nodes())
                qa = raw_sub_g.nodes[u_a]["data"]
                qb = raw_sub_g.nodes[u_b]["data"]
                if (
                    qa.algebra == "U"
                    and qb.algebra == "U"
                    and raw_sub_g.has_edge(u_a, u_b)
                ):
                    chs = _unpack_edge_channels(
                        raw_sub_g[u_a][u_b].get("weight", 1), u_a, u_b
                    )
                    if len(chs) == 1:
                        m_q, q_a, q_b = chs[0]
                        if m_q == tw and 1 in (q_a, q_b):
                            cand_mp = {u_a: 0, u_b: 1}
                            sig_k = tuple(sorted(cand_mp.items()))
                            if sig_k not in seen_maps:
                                seen_maps.add(sig_k)
                                yield cand_mp

        # Check loop-tolerant matching for `U(1)` template nodes
        has_sub_loop = any(raw_sub_g.has_edge(u, u) for u in raw_sub_g.nodes())
        if not has_sub_loop:
            return
        can_tolerate_loop = any(
            template.graph.nodes[ti]["data"].algebra == "U"
            and template.graph.nodes[ti]["data"].rank == 1
            and not template.graph.has_edge(ti, ti)
            for ti in template.graph.nodes()
        )
        if not can_tolerate_loop:
            return

        sub_no_loops = _strip_graph_self_loops(raw_sub_g)
        tmpl_no_loops = _strip_graph_self_loops(template.graph)
        sub_dg = _to_directed_charge_graph(sub_no_loops)
        tmpl_dg = _to_directed_charge_graph(tmpl_no_loops)
        for u in sub_dg.nodes():
            if isinstance(u, tuple) and len(u) > 0 and u[0] == "__hyperedge__":
                continue
            sub_dg.nodes[u]["algebra"] = raw_sub_g.nodes[u]["data"].algebra
        for v in tmpl_dg.nodes():
            if isinstance(v, tuple) and len(v) > 0 and v[0] == "__hyperedge__":
                continue
            tmpl_dg.nodes[v]["algebra"] = template.graph.nodes[v][
                "data"
            ].algebra

        matcher = nx.isomorphism.DiGraphMatcher(
            sub_dg,
            tmpl_dg,
            node_match=lambda n1, n2: (
                n1.get("hyperedge_spec") == n2.get("hyperedge_spec")
                if ("hyperedge_spec" in n1 or "hyperedge_spec" in n2)
                else (n1.get("algebra", "U") == n2.get("algebra", "U"))
            ),
            edge_match=lambda e1, e2: (
                e1.get("weight", 1) == e2.get("weight", 1)
            ),
        )
        if not matcher.is_isomorphic():
            return

        for raw_mp in matcher.isomorphisms_iter():
            clean_mp = {
                int(k): int(val)
                for k, val in raw_mp.items()
                if not (
                    isinstance(k, tuple)
                    and len(k) > 0
                    and k[0] == "__hyperedge__"
                )
            }
            loops_ok = True
            for q_idx, t_idx in clean_mp.items():
                q_has = raw_sub_g.has_edge(q_idx, q_idx)
                t_has = template.graph.has_edge(t_idx, t_idx)
                if q_has and t_has:
                    if raw_sub_g[q_idx][q_idx].get(
                        "weight", 1
                    ) != template.graph[t_idx][t_idx].get("weight", 1):
                        loops_ok = False
                        break
                elif t_has and not q_has:
                    loops_ok = False
                    break
                elif q_has and not t_has:
                    td = template.graph.nodes[t_idx]["data"]
                    if td.algebra != "U" or td.rank != 1:
                        loops_ok = False
                        break
            if loops_ok:
                sig = tuple(sorted(clean_mp.items()))
                if sig not in seen_maps:
                    seen_maps.add(sig)
                    yield clean_mp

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
        include_submultiplicity: bool = False,
        include_exotic_slices: bool = False,
        allow_bad_quivers: bool = False,
    ) -> Generator[SubtractionMatch]:
        """Yield valid Kraft--Procesi quiver subtractions as SubtractionMatch.

        Args:
            rank_limit (int | None, optional): Maximum algebra rank considered
                when generating templates. If `None`, scales automatically with
                quiver size and edge multiplicities. Defaults to `None`.
            algebra (str | list[str] | None, optional): Specific algebra label
                or list of labels to restrict the template search. Defaults to
                `None`.
            keep_connected (bool, optional): If `True`, discards subtraction
                results that disconnect the quiver. Defaults to `False`.
            templates (Quiver | list | str | None, optional): Explicit template
                `Quiver`, list of `(name, Quiver)` pairs, or slice name(s)
                overriding the default template catalog. Defaults to `None`.
            include_kleinian (bool, optional): If `True`, include Kleinian
                surface singularity templates (`A_{k-1}` on unitary quivers;
                `A_{2m-1}` and `D_m` on orthosymplectic quivers). Defaults to
                `False`.
            include_submultiplicity (bool, optional): If `True`, allow
                loop-tolerant `U(1)` template matching on `U(k)@` parent nodes
                and NSL multi-edge `(m, 1, l)` Kleinian matching. Defaults to
                `False`.
            include_exotic_slices (bool, optional): If `True`, include twisted
                affine and ICSS elementary slices from `ElementarySliceQuivers`
                (`ag2`, `cg2`, `ac_n`, `af4`, `cf4`, `ae6`, `gb_n`, `gc_n`,
                `gd_n`, `Y(d)`, `J_{k1,k2}`). Defaults to `False`.
            allow_bad_quivers (bool, optional): If `False`, return no matches
                when the parent quiver is `"Bad"` and discard candidate
                subtractions whose resulting quiver is `"Bad"`. Defaults to
                `False`.

        Yields:
            SubtractionMatch: Valid quiver subtraction match.
        """
        if self.quiver.n < 1:
            return
        if not allow_bad_quivers and self.quiver.classify_quiver() == "Bad":
            return

        is_os = _is_orthosymplectic_quiver(self.quiver)
        multi_weights: set[int] = set()
        for u, v, d in self.quiver.graph.edges(data=True):
            if u == v:
                continue
            w_raw = d.get("weight", 1)
            if (
                isinstance(w_raw, int)
                and not isinstance(w_raw, bool)
                and w_raw >= 3
            ):
                multi_weights.add(w_raw)
            elif include_submultiplicity:
                for m_ch, q_u, q_v in _unpack_edge_channels(w_raw, u, v):
                    if m_ch >= 2 and 1 in (q_u, q_v):
                        multi_weights.add(m_ch)

        int_weights = sorted(multi_weights)
        max_klein = max((w - 1 for w in int_weights), default=0)
        max_os_rk = (
            max(
                (n.rank for n in self.quiver.nodes if not n.is_flavor),
                default=0,
            )
            if is_os
            else 0
        )
        eff_limit = (
            max(
                10,
                self.quiver.n,
                max_os_rk,
                max_klein if include_kleinian else 0,
            )
            if rank_limit is None
            else rank_limit
        )

        sub_chain_names: set[str] = set()
        if is_os and templates is None:
            resolved_templates, sub_chain_names = (
                self._resolve_builtin_os_templates(
                    eff_limit,
                    algebra,
                    include_kleinian=include_kleinian,
                )
            )
        else:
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
                    max_klein
                    if rank_limit is None
                    else max(eff_limit, max_klein)
                )
                for w in int_weights:
                    rk = w - 1
                    if (
                        2 <= rk <= klein_cap
                        and _kleinian_matches_algebra(rk, algebra)
                    ):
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
            if include_exotic_slices and templates is None and not is_os:
                resolved_templates = self._extend_with_exotic_slices(
                    resolved_templates,
                    eff_limit,
                    algebra,
                    include_kleinian=include_kleinian,
                    include_submultiplicity=include_submultiplicity,
                    prefer_slice_names=False,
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
                _non_loop_graph_signature(template.graph)
                if include_submultiplicity
                else (
                    tn,
                    template.graph.number_of_edges(),
                    tuple(sorted(d for _, d in template.graph.degree())),
                )
            )
            templates_by_sig.setdefault(t_sig, []).append((name, template))

        if not templates_by_sig or min_t_n > max_t_n:
            return

        g = self.quiver.graph
        gauge_vertices = [
            idx for idx in g.nodes() if not g.nodes[idx]["data"].is_flavor
        ]
        gauge_set = set(gauge_vertices)
        if len(gauge_vertices) < min_t_n:
            return

        seen_subtractions: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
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
                        _non_loop_graph_signature(sub_view)
                        if include_submultiplicity
                        else (
                            size,
                            sub_view.number_of_edges(),
                            tuple(sorted(d for _, d in sub_view.degree())),
                        )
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
                            t_has_edges = (
                                template.graph.number_of_edges() >= 1
                            )
                            is_sub_chain = name in sub_chain_names
                            for mapping in self._match_subgraph_for_subtraction(
                                sub,
                                template,
                                include_submultiplicity=include_submultiplicity,
                            ):
                                valid_ranks = True
                                has_parity_flip = False
                                signature: list[tuple[int, int]] = []
                                for q_idx, t_idx in mapping.items():
                                    q_data = g.nodes[q_idx]["data"]
                                    t_data = template.graph.nodes[t_idx]["data"]
                                    if q_data.algebra != t_data.algebra:
                                        valid_ranks = False
                                        break
                                    if t_is_os:
                                        if q_data.N < t_data.N:
                                            valid_ranks = False
                                            break
                                        if (q_data.N - t_data.N) % 2 != 0:
                                            if (
                                                q_data.algebra != "SO"
                                                or not t_has_edges
                                            ):
                                                valid_ranks = False
                                                break
                                            has_parity_flip = True
                                    elif q_data.rank < t_data.rank:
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

                                if not valid_ranks:
                                    continue

                                sig_key = (name, tuple(sorted(signature)))
                                if sig_key in seen_subtractions:
                                    continue

                                sub_with_mapping = copy.copy(sub)
                                sub_with_mapping.mapping = mapping

                                cached_cand: Quiver | None = None
                                need_probe = (
                                    not allow_bad_quivers
                                    or keep_connected
                                    or has_parity_flip
                                    or is_sub_chain
                                )
                                if need_probe:
                                    with warnings.catch_warnings(
                                        record=True
                                    ) as probe_warns:
                                        warnings.simplefilter(
                                            "always", MqtoolsWarning
                                        )
                                        res_cand = self.apply_subtraction(
                                            sub_with_mapping,
                                            template,
                                            include_submultiplicity=(
                                                include_submultiplicity
                                            ),
                                            allow_bad_quivers=True,
                                        )
                                    if keep_connected and res_cand.ncc > 1:
                                        continue
                                    if (
                                        not allow_bad_quivers
                                        and res_cand.classify_quiver() == "Bad"
                                    ):
                                        continue
                                    if (
                                        t_is_os
                                        and (
                                            not allow_bad_quivers
                                            or has_parity_flip
                                            or is_sub_chain
                                        )
                                        and _find_parity_anomalous_nodes(
                                            res_cand
                                        )
                                    ):
                                        continue
                                    if has_parity_flip and (
                                        res_cand.classify_quiver() == "Bad"
                                    ):
                                        continue
                                    if is_sub_chain:
                                        if probe_warns:
                                            continue
                                        delta_val = int(
                                            self.quiver.dim_cb
                                            - res_cand.dim_cb
                                        )
                                        if delta_val != int(template.dim_cb):
                                            continue
                                    if not probe_warns:
                                        cached_cand = res_cand

                                seen_subtractions.add(sig_key)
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
        include_submultiplicity: bool = False,
        include_exotic_slices: bool = False,
        allow_bad_quivers: bool = False,
    ) -> SubtractionMatchList:
        """Return all valid Kraft--Procesi subtractions on the parent quiver.

        A subtraction is valid if the target subquiver matches an affine
        Dynkin, orthosymplectic, exotic ICSS, or user-supplied template and
        the ranks (or defining dimensions) of the subquiver nodes are greater
        than or equal to the template's. Each element is a `SubtractionMatch`
        that unpacks as `(name, subquiver, template)` and exposes `.name`,
        `.nodes`, `.mapping`, `.template`, `.mode`, and `.apply()`.

        Args:
            rank_limit (int | None): Maximum rank size of templates to
                consider. If `None`, scales to `max(10, self.quiver.n)`.
                Defaults to `None`.
            algebra (str | list[str] | None, optional): Specific algebra
                families or slice names to search for. Defaults to `None`.
            keep_connected (bool): If `True`, only retain subtractions that do
                not disconnect the remaining parent quiver. Defaults to
                `False`.
            templates (Quiver | list | str | None, optional): Optional custom
                template `Quiver` or list of `(name, Quiver)` pairs. Defaults
                to `None`.
            include_kleinian (bool): If `True`, include Kleinian surface
                singularity slices (`A_{k-1}` on unitary quivers; `A_{2m-1}`
                and `D_m` on orthosymplectic quivers). Defaults to `False`.
            include_submultiplicity (bool): If `True`, enable loop-tolerant
                `U(1)` matching on `U(k)@` nodes and NSL multi-edge Kleinian
                matching. Defaults to `False`.
            include_exotic_slices (bool): If `True`, include twisted affine and
                ICSS slices from `ElementarySliceQuivers`. Defaults to `False`.
            allow_bad_quivers (bool): If `False`, exclude subtractions when the
                parent or resulting child quiver is classified as `"Bad"`.
                Defaults to `False`.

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
                include_submultiplicity=include_submultiplicity,
                include_exotic_slices=include_exotic_slices,
                allow_bad_quivers=allow_bad_quivers,
            )
        )

    def _rebalance(
        self,
        quiver: Quiver,
        remaining_nodes: list[int],
        original_excess: dict[int, Any],
        *,
        pre_ratios: dict[int, Fraction] | None = None,
    ) -> None:
        """Restore excess invariants of gauge nodes surviving subtraction.

        For unitary graphs, attaches a long-root `U(1)` gauge node with
        directed non-simply-laced charges `(diff, 1, k_i)` toward shorter
        surviving nodes (`k_i > 1`). For orthosymplectic (OS) quivers, inserts
        a `C_1 ~= USp(2)` gauge node by default (or attaches `[SO(diff)]` /
        `[USp(diff)]` flavor nodes when `self.rebalancing_mode` is `"flavor"`
        or `"framed"`).

        Args:
            quiver (Quiver): Active quiver undergoing subtraction.
            remaining_nodes (list[int]): Indices of non-flavor nodes present
                before zero-rank pruning.
            original_excess (dict[int, Any]): Mapping of node indices to their
                target pre-subtraction excess values.
            pre_ratios (dict[int, Fraction] | None, optional): Pre-subtraction
                root-length ratios from `_compute_gauge_lacing_ratios`.
                Defaults to `None`.
        """
        is_os = _is_orthosymplectic_quiver(self.quiver)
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
        half_diffs = {
            i: round(
                2
                * float(
                    original_excess[i]
                    - quiver.graph.nodes[i]["data"].excess_number
                )
            )
            for i in live_remaining
        }
        mode_low = self.rebalancing_mode.strip().lower() if is_os else ""
        use_os_flavor = is_os and mode_low in ("flavor", "framed")
        has_positive_diff = (
            any(d > 0 for d in half_diffs.values())
            if is_os
            else any(d > 0 for d in diffs.values())
        )

        if is_os:
            quiver.graph_type = "OS"
        if not has_positive_diff:
            return

        if is_os:
            if use_os_flavor:
                for i in live_remaining:
                    h_diff = half_diffs[i]
                    if h_diff <= 0:
                        continue
                    i_alg = quiver.graph.nodes[i]["data"].algebra
                    flav_idx = quiver.n
                    if i_alg == "USp":
                        flav_node = QuiverNode(
                            N=h_diff,
                            algebra="SO",
                            is_flavor=True,
                            is_rebalancing=True,
                        )
                        quiver.graph.add_node(flav_idx, data=flav_node)
                        quiver.add_edge(i, flav_idx, 1)
                    else:
                        usp_dim = h_diff
                        if h_diff % 2 != 0:
                            usp_dim = h_diff + 1
                            _emit_user_warning(
                                f"Orthosymplectic flavor rebalancing found an "
                                f"odd half-hypermultiplet deficit "
                                f"diff={h_diff} on surviving SO node {i}; "
                                f"rounding flavor up to USp({usp_dim}).",
                                warn=self.warn,
                            )
                        flav_node = QuiverNode(
                            N=usp_dim,
                            algebra="USp",
                            is_flavor=True,
                            is_rebalancing=True,
                        )
                        quiver.graph.add_node(flav_idx, data=flav_node)
                        quiver.add_edge(i, flav_idx, 1)
                return

            rebalance_idx = quiver.n
            rebalance_node = QuiverNode(
                rank=1, algebra="USp", is_rebalancing=True
            )
            quiver.graph.add_node(rebalance_idx, data=rebalance_node)
            for i in live_remaining:
                h_diff = half_diffs[i]
                if h_diff > 0:
                    i_alg = quiver.graph.nodes[i]["data"].algebra
                    if i_alg == "USp":
                        edge_w = 2 * ((h_diff + 3) // 4)
                        if h_diff % 4 != 0:
                            diff_str = (
                                f"{h_diff // 2}"
                                if h_diff % 2 == 0
                                else f"{h_diff / 2:.1f}"
                            )
                            _emit_user_warning(
                                f"Orthosymplectic USp(2) rebalancing found an "
                                f"odd half-hypermultiplet deficit "
                                f"diff={diff_str} (half_diff={h_diff}) on "
                                f"surviving USp node {i}; rounding weight up "
                                f"to {edge_w} to form an integer full "
                                f"hypermultiplet.",
                                warn=self.warn,
                            )
                    else:
                        edge_w = (h_diff + 1) // 2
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
                if k_i == 1:
                    quiver.add_edge(i, rebalance_idx, diff)
                else:
                    quiver.add_edge(
                        i, rebalance_idx, diff, charges=(1, k_i)
                    )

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
        include_submultiplicity: bool = False,
        include_exotic_slices: bool = False,
        allow_bad_quivers: bool = False,
    ) -> Quiver:
        """Perform the subtraction operation and rebalance the quiver.

        The ranks (or defining dimensions for `SO`/`USp`) of the target nodes
        are reduced by the template values. When surviving gauge nodes suffer
        an excess deficit, a rebalancing node is connected to restore their
        original excess numbers.

        Args:
            subquiver (Any): Target subtraction specification
                (`SubtractionMatch`, `str`, `int`, `Quiver`, `dict`, or
                `SubQuiver`).
            template (Quiver | None, optional): Template quiver to subtract
                when `subquiver` is a `SubQuiver` or mapping `dict`. Defaults
                to `None`.
            mapping (dict[int, int] | None, optional): Explicit node mapping
                `{q_idx: t_idx}` when `subquiver` is a standalone `Quiver`
                template. Defaults to `None`.
            rank_limit (int | None): Maximum rank when resolving `subquiver`
                by `str` or `int`. Defaults to `None`.
            keep_connected (bool): Connectivity filter when resolving
                `subquiver` by `str` or `int`. Defaults to `False`.
            include_kleinian (bool): If `True`, include Kleinian slices when
                resolving `subquiver` by `str` or `int`. Defaults to `False`.
            include_submultiplicity (bool): If `True`, allow loop-tolerant
                `U(1)` subtraction on `U(k)@` parent nodes. Defaults to
                `False`.
            include_exotic_slices (bool): If `True`, include exotic ICSS and
                twisted affine slices when resolving by `str` or `int`.
                Defaults to `False`.
            allow_bad_quivers (bool): If `False`, raise `ValueError` if either
                the parent quiver or the resulting child quiver is `"Bad"`.
                Defaults to `False`.

        Returns:
            Quiver: New `Quiver` instance representing the post-subtraction
                theory.

        Raises:
            TypeError: If `template` is not a `Quiver` instance.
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
                include_submultiplicity=include_submultiplicity,
                include_exotic_slices=include_exotic_slices,
                allow_bad_quivers=allow_bad_quivers,
            )
            return self.apply_subtraction(
                matches[subquiver],
                include_submultiplicity=include_submultiplicity,
                allow_bad_quivers=allow_bad_quivers,
            )
        elif isinstance(subquiver, str):
            matches = self.find_subtractions(
                rank_limit=rank_limit,
                algebra=subquiver,
                keep_connected=keep_connected,
                include_kleinian=include_kleinian,
                include_submultiplicity=include_submultiplicity,
                include_exotic_slices=include_exotic_slices,
                allow_bad_quivers=allow_bad_quivers,
            )
            if not matches:
                matches = self.find_subtractions(
                    rank_limit=rank_limit,
                    keep_connected=keep_connected,
                    include_kleinian=include_kleinian,
                    include_submultiplicity=include_submultiplicity,
                    include_exotic_slices=include_exotic_slices,
                    allow_bad_quivers=allow_bad_quivers,
                )
            matched = _find_match_by_name(matches, subquiver)
            return self.apply_subtraction(
                matched,
                include_submultiplicity=include_submultiplicity,
                allow_bad_quivers=allow_bad_quivers,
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
                    include_submultiplicity=include_submultiplicity,
                    allow_bad_quivers=allow_bad_quivers,
                )
                if not matches:
                    raise ValueError(
                        "No valid subtraction found for the provided "
                        "template Quiver."
                    )
                return self.apply_subtraction(
                    matches[0],
                    include_submultiplicity=include_submultiplicity,
                    allow_bad_quivers=allow_bad_quivers,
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
            q_check = self.quiver.graph.nodes[q_idx]["data"]
            t_check = template.graph.nodes[t_idx]["data"]
            if self.quiver.graph.has_edge(
                q_idx, q_idx
            ) and not template.graph.has_edge(t_idx, t_idx):
                can_tol = (
                    include_submultiplicity
                    and q_check.algebra == "U"
                    and t_check.algebra == "U"
                    and t_check.rank == 1
                )
                if not can_tol:
                    raise ValueError(
                        f"Kraft--Procesi subtraction cannot act on node "
                        f"{q_idx} carrying a self-loop."
                    )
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

        loop_u2_to_u1_adj: dict[int, int] = {}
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
                pre_rk = q_node.rank
                post_rk = pre_rk - t_node.rank
                if (
                    include_submultiplicity
                    and pre_rk >= 2
                    and post_rk == 1
                    and result.graph.has_edge(q_idx, q_idx)
                    and not template.graph.has_edge(t_idx, t_idx)
                ):
                    g_loops = _count_adjoint_self_loops(result.graph, q_idx)
                    if g_loops >= 1:
                        loop_u2_to_u1_adj[q_idx] = 2 * g_loops
                q_node.rank = post_rk

        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
        ]

        result.compute_excess()

        original_excess = {
            i: (
                self.quiver.graph.nodes[i]["data"].excess_number
                - loop_u2_to_u1_adj.get(i, 0)
            )
            for i in remaining_nodes
        }

        self._rebalance(
            result,
            remaining_nodes,
            original_excess,
            pre_ratios=eff_ratios,
        )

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
