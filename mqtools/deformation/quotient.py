"""Hyper-Kahler quotient subtraction engine for magnetic quivers.

Implements unitary, abelian, classical, half-flavor symplectic, product-group,
and framed/unframed orthosymplectic quotient subtractions governed by external
leg, junction, multi-junction, and union rules with node rebalancing.
"""

import copy
import math
import re
from collections.abc import Generator
from fractions import Fraction
from typing import Any

import networkx as nx

from ..generation.quotients import (
    _parse_half_flavor_usp_rank,
    _parse_product_quotient_spec,
)
from ..physics import (
    _compute_gauge_lacing_ratios,
    _get_quiver_hyperedges,
    _unpack_edge_channels,
    _unpack_self_loop_channels,
)
from ..quiver import Quiver, QuiverNode
from ..union import QuiverUnion
from ..utils import _emit_user_warning
from .base import (
    BaseDeformer,
    SubtractionMatch,
    SubtractionMatchList,
    _find_match_by_name,
    pack_disjoint_quivers,
)
from .subquiver import SubQuiver


__all__ = [
    "BaseQuotientSubtraction",
    "ClassicalQuotientSubtraction",
    "OrthosymplecticQuotientSubtraction",
    "ProductGroupQuotientSubtraction",
    "UnitaryQuotientSubtraction",
]


def _extract_linear_template_path(template: Quiver) -> list[int] | None:
    """Extract a canonically oriented linear vertex path from `template`.

    For asymmetric non-orthosymplectic chains (such as `[1, 2, 3]` or
    `[1, 2, 3, 4, 1]`), orients the sequence so the ascending staircase from
    smaller leaf rank toward the peak comes first.

    Args:
        template (Quiver): Candidate linear quotient template quiver.

    Returns:
        list[int] | None: Ordered template vertex indices from start leaf to
        terminal leaf, or `None` if `template` is not a linear chain.
    """
    t_g = template.graph
    if template.n == 0:
        return None
    t_leaves = [n for n in t_g.nodes() if t_g.degree(n) <= 1]
    if not t_leaves:
        return None

    t_start = t_leaves[0]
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
        return None

    t_is_os = template.graph_type == "OS" or any(
        n.algebra in ("SO", "USp") for n in template.nodes
    )
    if not t_is_os and len(t_path) >= 2:
        ranks_fwd = [t_g.nodes[u]["data"].rank for u in t_path]
        ranks_rev = list(reversed(ranks_fwd))
        if ranks_fwd != ranks_rev:
            peak_fwd = ranks_fwd.index(max(ranks_fwd))
            peak_rev = ranks_rev.index(max(ranks_rev))
            if ranks_rev[0] < ranks_fwd[0] or (
                ranks_rev[0] == ranks_fwd[0] and peak_rev > peak_fwd
            ):
                t_path = list(reversed(t_path))
    return t_path


def _is_pure_adjoint_self_loop(weight: Any, algebra: str = "U") -> bool:
    """Check whether a self-loop edge weight consists solely of adjoint matter.

    Args:
        weight (Any): Raw self-loop weight stored on `(u, u)`.
        algebra (str, optional): Host gauge algebra. Defaults to `"U"`.

    Returns:
        bool: `True` if every channel has unit charge and adjoint
        representation, `False` otherwise.
    """
    chans = _unpack_self_loop_channels(weight, algebra)
    return bool(chans) and all(
        mult > 0 and abs(q_s) == 1 and rep in (None, "adjoint")
        for mult, q_s, rep, _ in chans
    )


def _infer_template_kind(
    deformer: "BaseQuotientSubtraction",
    template: Quiver,
    template_name: str | None = None,
    *,
    framed_override: bool | None = None,
) -> str:
    """Classify the quotient subtraction regime for `(deformer, template)`.

    Args:
        deformer (BaseQuotientSubtraction): Active quotient subtraction engine.
        template (Quiver): Quotient template quiver.
        template_name (str | None, optional): Optional explicit group or
            template label. Defaults to `None`.
        framed_override (bool | None, optional): Optional framed-OS flag
            override. Defaults to `None`.

    Returns:
        str: Canonical regime tag in `{"OS_framed", "OS_unframed",
        "U_product", "SU_product", "U(1)", "U", "USp_half", "USp", "SO",
        "SU"}`.
    """
    tagged = template.graph.graph.get("quotient_kind")
    if isinstance(tagged, str) and tagged in (
        "OS_framed",
        "OS_unframed",
        "U_product",
        "SU_product",
        "U(1)",
        "U",
        "USp_half",
    ):
        return tagged

    t_is_os = template.graph_type == "OS" or any(
        n.algebra in ("SO", "USp") for n in template.nodes
    )
    if t_is_os:
        eff_fr = (
            bool(getattr(deformer, "framed", False))
            if framed_override is None
            else bool(framed_override)
        )
        if eff_fr or (
            isinstance(template_name, str)
            and template_name.strip().upper().endswith("_FRAMED")
        ):
            return "OS_framed"
        return "OS_unframed"

    if isinstance(template_name, str) and template_name.strip():
        compact = re.sub(r"\s+", "", template_name.strip())
        if _parse_half_flavor_usp_rank(compact) is not None:
            return "USp_half"
        prod_spec = _parse_product_quotient_spec(compact)
        if prod_spec is not None:
            return "U_product" if prod_spec[0] == "U" else "SU_product"
        m_u = re.match(r"^U\((\d+)\)$", compact, re.IGNORECASE)
        if m_u:
            return "U(1)" if int(m_u.group(1)) == 1 else "U"

    if isinstance(deformer, ProductGroupQuotientSubtraction):
        fam = deformer._effective_product_family()
        return "U_product" if fam == "U" else "SU_product"

    if isinstance(deformer, ClassicalQuotientSubtraction):
        if isinstance(template_name, str) and template_name.strip():
            compact = re.sub(r"\s+", "", template_name.strip())
            if _parse_half_flavor_usp_rank(compact) is not None:
                return "USp_half"
            tok_fam = Quiver._classify_quotient_token(template_name)
            if tok_fam in ("USp", "SO"):
                return tok_fam
        return deformer.subtraction_type

    if isinstance(template_name, str) and template_name.strip():
        tok_fam = Quiver._classify_quotient_token(template_name)
        if tok_fam in ("USp", "SO"):
            return tok_fam

    return "SU"


def _infer_product_params(
    template: Quiver,
    t_path: list[int],
    template_name: str | None = None,
) -> tuple[int, int]:
    """Extract normalized `(n_hi, n_lo)` ranks (`n_hi >= n_lo >= 1`).

    Args:
        template (Quiver): Product-group quotient template quiver.
        t_path (list[int]): Canonically oriented linear template path.
        template_name (str | None, optional): Optional template label.
            Defaults to `None`.

    Returns:
        tuple[int, int]: Normalized factor ranks `(n_hi, n_lo)`.

    Raises:
        ValueError: If `template` does not encode a valid product-group chain.
    """
    params = template.graph.graph.get("quotient_params")
    if (
        isinstance(params, tuple)
        and len(params) == 2
        and all(isinstance(x, int) and x >= 1 for x in params)
    ):
        p1, p2 = int(params[0]), int(params[1])
        return (p1, p2) if p1 >= p2 else (p2, p1)

    if isinstance(template_name, str) and template_name.strip():
        compact = re.sub(r"\s+", "", template_name.strip())
        spec = _parse_product_quotient_spec(compact)
        if spec is not None:
            _, n1, n2 = spec
            return (n1, n2) if n1 >= n2 else (n2, n1)

    t_ranks = [template.graph.nodes[u]["data"].rank for u in t_path]
    if not t_ranks:
        raise ValueError("Product-group quotient template cannot be empty.")
    if t_ranks == list(range(1, len(t_ranks) + 1)) and len(t_ranks) % 2 == 1:
        n_eq = (len(t_ranks) + 1) // 2
        return (n_eq, n_eq)

    peak_val = max(t_ranks)
    peak_pos = t_ranks.index(peak_val)
    if peak_pos + 1 < len(t_ranks):
        d_val = t_ranks[peak_pos + 1]
        sum_val = peak_val + 1
        if (sum_val + d_val) % 2 == 0 and sum_val > d_val >= 1:
            n_hi = (sum_val + d_val) // 2
            n_lo = (sum_val - d_val) // 2
            exp = list(range(1, n_hi + n_lo)) + list(
                range(n_hi - n_lo, 0, -1)
            )
            if t_ranks == exp:
                return (n_hi, n_lo)

    raise ValueError(
        "Template ranks do not match a valid U(n)xU(n') or SU(n)xSU(n') "
        f"product quotient chain: {t_ranks}."
    )


def _find_unframed_framing_u1(
    quiver: Quiver,
    excluded: set[int],
    eff_ratios: dict[int, Fraction] | None,
) -> int | None:
    """Find a deterministic unsubtracted long-root `U(1)` gauge node to frame.

    Args:
        quiver (Quiver): Unframed parent or intermediate quiver.
        excluded (set[int]): Vertex indices excluded from framing (such as
            subtracted leg nodes and any node undergoing symplectization).
        eff_ratios (dict[int, Fraction] | None): Consistent per-node root
            length ratios, or `None` when simply-laced.

    Returns:
        int | None: First eligible `U(1)` vertex index, or `None` if none
        exists.
    """
    he_nodes = {
        u for he in _get_quiver_hyperedges(quiver) for u in he["nodes"]
    }
    for u in sorted(quiver.graph.nodes()):
        if u in excluded or u in he_nodes or quiver.graph.has_edge(u, u):
            continue
        nd = quiver.graph.nodes[u]["data"]
        if nd.is_flavor or nd.algebra != "U" or nd.rank != 1:
            continue
        if eff_ratios is not None and eff_ratios.get(
            u, Fraction(1, 1)
        ) != Fraction(1, 1):
            continue
        return u
    return None


def _canonical_channel_weight(
    chans: list[tuple[int, int, int]],
) -> Any:
    """Format canonical `(u_lo, u_hi)` channels into a `Quiver` edge weight.

    Args:
        chans (list[tuple[int, int, int]]): Non-empty list of
            `(multiplicity, q_lo, q_hi)` channels ordered for `u_lo < u_hi`.

    Returns:
        Any: Scalar integer multiplicity, 3-tuple `(m, q_lo, q_hi)`, or nested
        channel tuple.
    """
    if len(chans) == 1:
        m0, q_lo, q_hi = chans[0]
        return m0 if (q_lo == 1 and q_hi == 1) else (m0, q_lo, q_hi)
    return tuple(chans)


def _attach_or_merge_unitary_flavor(
    quiver: Quiver,
    gauge_idx: int,
    diff: int,
    ratio: Fraction,
) -> None:
    """Rebalance unitary `gauge_idx` by adding or extending `[U(...)]` flavor.

    Args:
        quiver (Quiver): Framed target quiver being rebalanced in place.
        gauge_idx (int): Surviving unitary gauge node index.
        diff (int): Positive excess deficit to restore.
        ratio (Fraction): Pre-subtraction root-length ratio of `gauge_idx`.
    """
    if diff <= 0:
        return
    k_i = int(ratio) if ratio.denominator == 1 and ratio > 1 else 1
    if k_i == 1:
        for nb in sorted(quiver.graph.neighbors(gauge_idx)):
            if nb == gauge_idx:
                continue
            nb_nd = quiver.graph.nodes[nb]["data"]
            if (
                nb_nd.is_flavor
                and nb_nd.algebra == "U"
                and quiver.graph.degree(nb) == 1
                and _unpack_edge_channels(
                    quiver.graph[gauge_idx][nb].get("weight", 1),
                    gauge_idx,
                    nb,
                    False,
                    True,
                )
                == [(1, 1, 1)]
            ):
                nb_nd.rank += diff
                return
        fl_idx = quiver.n
        fl_node = QuiverNode(
            rank=diff, algebra="U", is_flavor=True, is_rebalancing=True
        )
        quiver.graph.add_node(fl_idx, data=fl_node)
        quiver.add_edge(min(gauge_idx, fl_idx), max(gauge_idx, fl_idx), 1)
    else:
        fl_idx = quiver.n
        fl_node = QuiverNode(
            rank=1, algebra="U", is_flavor=True, is_rebalancing=True
        )
        quiver.graph.add_node(fl_idx, data=fl_node)
        u_lo, u_hi = (
            (gauge_idx, fl_idx) if gauge_idx < fl_idx else (fl_idx, gauge_idx)
        )
        q_lo, q_hi = (1, k_i) if gauge_idx < fl_idx else (k_i, 1)
        quiver.add_edge(u_lo, u_hi, (diff, q_lo, q_hi))


def _rebalance_product_quiver(
    quiver: Quiver,
    remaining_nodes: list[int],
    original_excess: dict[int, Any],
    *,
    symp_idx: int | None,
    is_u_product: bool,
    pre_ratios: dict[int, Fraction] | None = None,
) -> None:
    """Rebalance a mixed unitary-symplectic quiver after product subtraction.

    Restores pre-subtraction balance on all surviving gauge nodes, accounting
    for the `+1` Gaiotto--Witten excess offset of symplectized `USp(2n')`
    nodes (`N_f = 2n' + 2` full hypermultiplets when balanced).

    Args:
        quiver (Quiver): Intermediate quiver after rank subtraction and
            `U(2n') -> USp(2n')` symplectization.
        remaining_nodes (list[int]): Surviving non-flavor gauge node indices.
        original_excess (dict[int, Any]): Pre-subtraction excess dictionary.
        symp_idx (int | None): Index of the symplectized `USp(2n')` node.
        is_u_product (bool): `True` for framed `U(n)xU(n')` flavor
            rebalancing, `False` for unframed `SU(n)xSU(n')` `U(1)` gauge
            rebalancing.
        pre_ratios (dict[int, Fraction] | None, optional): Pre-subtraction
            root-length ratios. Defaults to `None`.
    """
    live_remaining = [
        i for i in remaining_nodes if quiver.graph.nodes[i]["data"].N > 0
    ]
    quiver.compute_excess()
    diffs: dict[int, int] = {}
    for i in live_remaining:
        target_e = original_excess[i] + (1 if i == symp_idx else 0)
        cur_e = quiver.graph.nodes[i]["data"].excess_number
        diffs[i] = int(round(float(target_e) - float(cur_e)))

    if is_u_product:
        if symp_idx is not None and symp_idx in quiver.graph:
            s_diff = max(diffs.get(symp_idx, 0), 0)
            deg1_u_flavors: list[tuple[int, int]] = []
            for nb in sorted(quiver.graph.neighbors(symp_idx)):
                if nb == symp_idx:
                    continue
                nb_nd = quiver.graph.nodes[nb]["data"]
                if (
                    nb_nd.is_flavor
                    and nb_nd.algebra == "U"
                    and quiver.graph.degree(nb) == 1
                ):
                    chans = _unpack_edge_channels(
                        quiver.graph[symp_idx][nb].get("weight", 1),
                        symp_idx,
                        nb,
                        False,
                        True,
                    )
                    if (
                        len(chans) == 1
                        and chans[0][1] == 1
                        and chans[0][2] == 1
                    ):
                        deg1_u_flavors.append((nb, chans[0][0] * nb_nd.rank))
            if deg1_u_flavors or s_diff > 0:
                total_full = sum(h for _, h in deg1_u_flavors) + s_diff
                for nb_id, _ in deg1_u_flavors:
                    quiver.graph.remove_node(nb_id)
                new_id = max(quiver.graph.nodes(), default=-1) + 1
                so_fl = QuiverNode(
                    N=2 * total_full,
                    algebra="SO",
                    is_flavor=True,
                    is_rebalancing=(s_diff > 0),
                )
                quiver.graph.add_node(new_id, data=so_fl)
                quiver.add_edge(
                    min(symp_idx, new_id), max(symp_idx, new_id), 1
                )

        for i in live_remaining:
            if i == symp_idx:
                continue
            d_i = diffs.get(i, 0)
            if d_i > 0:
                r_i = (
                    pre_ratios[i]
                    if (pre_ratios is not None and i in pre_ratios)
                    else Fraction(1, 1)
                )
                _attach_or_merge_unitary_flavor(quiver, i, d_i, r_i)

        if any(
            not quiver.graph.nodes[u]["data"].is_flavor
            for u in quiver.graph.nodes()
        ):
            mapping_relabel = {
                old_u: new_u
                for new_u, old_u in enumerate(quiver.graph.nodes())
            }
            if any(k != v for k, v in mapping_relabel.items()):
                quiver.graph = nx.relabel_nodes(
                    quiver.graph, mapping_relabel, copy=True
                )
        return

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
            if k_i == 1:
                quiver.add_edge(min(i, u1_idx), max(i, u1_idx), diff)
            else:
                u_lo, u_hi = (i, u1_idx) if i < u1_idx else (u1_idx, i)
                q_lo, q_hi = (1, k_i) if i < u1_idx else (k_i, 1)
                quiver.add_edge(u_lo, u_hi, (diff, q_lo, q_hi))


class BaseQuotientSubtraction(BaseDeformer):
    """Base class for evaluating quotient quiver subtractions on moduli space.

    Implements topological matching algorithms---specifically the External Leg,
    Junction, Multi-Junction, and Union Rules---which govern how quotient
    quiver chains align against external legs and junctions of a parent quiver.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
        rebalancing_mode (str, optional): Rebalancing node convention
            (`"unitary"` or `"orthosymplectic"`). Defaults to `"unitary"`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            notices on rebalancing discrepancies. Defaults to `True`.
        allow_multi_junction (bool, optional): If `True`, allow descending
            quotient tails with template rank `<= 2` to traverse multiple
            junctions when all obligatory Union Rule branches succeed.
            Defaults to `True`.
    """

    def __init__(
        self,
        quiver: Quiver,
        rebalancing_mode: str = "unitary",
        *,
        warn: bool = True,
        allow_multi_junction: bool = True,
    ) -> None:
        """Initialize the quotient quiver subtraction engine.

        Args:
            quiver (Quiver): Parent magnetic quiver.
            rebalancing_mode (str, optional): Rebalancing node convention
                (`"unitary"` or `"orthosymplectic"`). Defaults to `"unitary"`.
            warn (bool, optional): Whether to emit diagnostic warnings.
                Defaults to `True`.
            allow_multi_junction (bool, optional): Whether descending quotient
                tails may traverse multiple junctions. Defaults to `True`.
        """
        super().__init__(quiver, rebalancing_mode=rebalancing_mode, warn=warn)
        self.allow_multi_junction: bool = bool(allow_multi_junction)
        self.framed: bool = False

    def _match_quotient_subgraph(
        self,
        template: Quiver,
        *,
        template_name: str | None = None,
        framed: bool | None = None,
    ) -> Generator[dict]:
        """Yield valid graph mappings obeying External Leg and Junction Rules.

        Aligns a linear quotient quiver `Q` from each external gauge leaf of
        `self.quiver`, enforcing long-root single-edge constraints, ascending
        staircase balance, regime-specific terminal and parity guards, the
        Adjoint Hypers Rule on surviving descending-tail nodes, and the
        recursive Multi-Junction Union Rule when extending past junctions.

        Args:
            template (Quiver): Linear quotient quiver `Q` acting as the
                subtraction template.
            template_name (str | None, optional): Optional explicit quotient
                template label used to disambiguate quotient regimes. Defaults
                to `None`.
            framed (bool | None, optional): Optional framed-OS flag override.
                Defaults to `None`.

        Yields:
            dict: Valid index mappings `{parent_node_idx: template_node_idx}`.
        """
        t_path = _extract_linear_template_path(template)
        if t_path is None:
            return

        t_g = template.graph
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

        kind = _infer_template_kind(
            self, template, template_name, framed_override=framed
        )

        abs_ratios, _, comps = _compute_gauge_lacing_ratios(self.quiver)
        consistent_nodes = {
            u for comp_nodes, c_ok in comps if c_ok for u in comp_nodes
        }
        eff_ratios = {u: abs_ratios[u] for u in consistent_nodes} or None
        hyperedge_nodes = {
            u for he in _get_quiver_hyperedges(self.quiver) for u in he["nodes"]
        }

        t_ranks = [t_g.nodes[tn]["data"].rank for tn in t_path]
        is_product = kind in ("U_product", "SU_product")
        prod_params: tuple[int, int] | None = None
        if is_product:
            try:
                prod_params = _infer_product_params(
                    template, t_path, template_name
                )
            except ValueError:
                # Template does not match valid product-group rank parameters.
                return

        is_classical_staircase = not is_product and (
            kind in ("SO", "USp", "USp_half")
            or (
                kind not in ("U(1)", "U")
                and (
                    isinstance(self, ClassicalQuotientSubtraction)
                    or (
                        len(t_ranks) >= 2
                        and t_ranks == list(range(1, len(t_ranks) + 1))
                    )
                )
            )
        )
        peak_idx = t_ranks.index(max(t_ranks)) if t_ranks else 0

        os_asc_end = 0
        os_framed_mid = len(t_path) // 2
        if enforce_os and kind != "OS_framed":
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
        parent_is_framed = any(nd.is_flavor for nd in self.quiver.nodes)

        def _validate_classical_terminal(
            u_node: int, path_nodes: set[int], t_rk: int
        ) -> bool:
            """Check terminal node rules for classical staircase quotients.

            Args:
                u_node (int): Terminal parent vertex index at `len(t_path) - 1`.
                path_nodes (set[int]): Set of matched parent vertices.
                t_rk (int): Template rank at the terminal position.

            Returns:
                bool: `True` if terminal constraints hold, `False` otherwise.
            """
            rem_gauge = all_gauge_nodes - path_nodes
            if kind != "USp_half" and rem_gauge:
                has_fl = any(
                    q_g.nodes[nb]["data"].is_flavor
                    for nb in q_g.neighbors(u_node)
                )
                if has_fl:
                    return False

            eff_adj_rank = 0
            for nb in q_g.neighbors(u_node):
                if nb == u_node or nb in path_nodes:
                    continue
                nb_data = q_g.nodes[nb]["data"]
                chans = _unpack_edge_channels(
                    q_g[u_node][nb].get("weight", 1),
                    u_node,
                    nb,
                    False,
                    nb_data.is_flavor,
                )
                if nb_data.is_flavor:
                    for m_c, _, q_nb_c in chans:
                        eff_adj_rank += m_c * abs(q_nb_c) * nb_data.rank
                    continue
                if chans == [(1, 1, 1)]:
                    eff_adj_rank += nb_data.rank
                    continue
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
                    return False
                eff_adj_rank += chans[0][0] * nb_data.rank

            return not (kind == "SO" and eff_adj_rank < t_rk + 1)

        def find_subtree(
            u_node: int,
            path_idx: int,
            current_mapping: dict[int, int],
            visited: set[int],
        ) -> list[dict[int, int]] | None:
            """Recursively match `t_path[path_idx:]` enforcing the Union Rule.

            Args:
                u_node (int): Current parent quiver vertex index.
                path_idx (int): Current index along `t_path`.
                current_mapping (dict[int, int]): Partial `{q_idx: t_idx}` map.
                visited (set[int]): Visited parent vertices along this branch.

            Returns:
                list[dict[int, int]] | None: Non-empty list of valid complete
                mappings for this subtree, or `None` if this node or any
                obligatory Union Rule branch below a junction fails.
            """
            q_data = q_g.nodes[u_node]["data"]
            if q_data.is_flavor or u_node in hyperedge_nodes:
                return None

            t_node = t_path[path_idx]
            t_data = t_g.nodes[t_node]["data"]

            has_flavor_nb = any(
                q_g.nodes[nb]["data"].is_flavor for nb in q_g.neighbors(u_node)
            )
            gauge_deg = sum(
                1
                for nb in q_g.neighbors(u_node)
                if nb != u_node and not q_g.nodes[nb]["data"].is_flavor
            )

            has_self_loop = q_g.has_edge(u_node, u_node)
            if has_self_loop:
                allow_tail_loop = (
                    not enforce_os
                    and not is_classical_staircase
                    and not is_product
                    and len(t_path) >= 3
                    and path_idx > peak_idx
                    and q_data.algebra == "U"
                    and (q_data.rank - t_data.rank) >= 1
                    and _is_pure_adjoint_self_loop(
                        q_g[u_node][u_node].get("weight", 1), "U"
                    )
                )
                if not allow_tail_loop:
                    return None

            path_nodes = visited | {u_node}

            if enforce_os:
                if (
                    q_data.algebra != t_data.algebra
                    or q_data.N < t_data.N
                    or (q_data.N - t_data.N) % 2 != 0
                ):
                    return None
                if kind == "OS_framed":
                    if path_idx < len(t_path) - 1 and has_flavor_nb:
                        return None
                    if path_idx < os_framed_mid:
                        if q_data.N != t_data.N or gauge_deg > 2:
                            return None
                        if q_data.excess_number != t_data.excess_number:
                            return None
                    elif path_idx == os_framed_mid and path_idx < (
                        len(t_path) - 1
                    ):
                        if q_data.N != t_data.N:
                            return None
                    if gauge_deg > 2 and path_idx < len(t_path) - 2:
                        return None
                else:
                    if has_flavor_nb:
                        return None
                    if path_idx <= os_asc_end and (
                        q_data.N != t_data.N or q_data.excess_number != 0
                    ):
                        return None
                    if gauge_deg > 2 and path_idx < len(t_path) - 2:
                        return None
            else:
                if q_data.algebra != "U":
                    return None
                if u_node in consistent_nodes and abs_ratios.get(
                    u_node, Fraction(1, 1)
                ) != Fraction(1, 1):
                    return None

                if is_product:
                    if prod_params is None:
                        return None
                    n_hi, n_lo = prod_params
                    exp_rank = path_idx + 1
                    if (
                        q_data.rank != exp_rank
                        or gauge_deg > 2
                        or has_flavor_nb
                        or q_data.excess_number != 0
                    ):
                        return None
                    if path_idx == len(t_path) - 1:
                        surv_nbs = [
                            nb
                            for nb in q_g.neighbors(u_node)
                            if nb != u_node
                            and nb not in path_nodes
                            and not q_g.nodes[nb]["data"].is_flavor
                        ]
                        if len(surv_nbs) != 1:
                            return None
                        s_nb = surv_nbs[0]
                        s_nd = q_g.nodes[s_nb]["data"]
                        if (
                            _unpack_edge_channels(
                                q_g[u_node][s_nb].get("weight", 1),
                                u_node,
                                s_nb,
                                False,
                                False,
                            )
                            != [(1, 1, 1)]
                            or s_nd.algebra != "U"
                        ):
                            return None
                        if n_hi == n_lo:
                            if (
                                s_nd.rank != 2 * n_hi
                                or q_g.has_edge(s_nb, s_nb)
                                or s_nb in hyperedge_nodes
                            ):
                                return None
                        elif s_nd.rank < 2 * n_hi:
                            return None
                        if kind == "U_product" and not parent_is_framed:
                            excl = set(path_nodes)
                            if n_hi == n_lo:
                                excl.add(s_nb)
                            if (
                                _find_unframed_framing_u1(
                                    self.quiver, excl, eff_ratios
                                )
                                is None
                            ):
                                return None
                elif is_classical_staircase:
                    if q_data.rank != t_data.rank:
                        return None
                    if gauge_deg > 2 and not (
                        kind == "USp_half" and path_idx == len(t_path) - 1
                    ):
                        return None
                    if path_idx < len(t_path) - 1 and (
                        has_flavor_nb or q_data.excess_number != 0
                    ):
                        return None
                    if path_idx == len(t_path) - 1 and not (
                        _validate_classical_terminal(
                            u_node, path_nodes, t_data.rank
                        )
                    ):
                        return None
                else:
                    if path_idx <= peak_idx:
                        if q_data.rank != t_data.rank:
                            return None
                        if path_idx < peak_idx and has_flavor_nb:
                            return None
                    elif q_data.rank < t_data.rank:
                        return None

                    if gauge_deg > 2 and path_idx < len(t_path) - 1:
                        if path_idx < peak_idx or t_data.rank > 2:
                            return None
                        if (
                            not self.allow_multi_junction
                            and path_idx < len(t_path) - 2
                        ):
                            return None

                    if (
                        path_idx == len(t_path) - 1
                        and kind in ("U(1)", "U")
                        and not parent_is_framed
                        and _find_unframed_framing_u1(
                            self.quiver, set(path_nodes), eff_ratios
                        )
                        is None
                    ):
                        return None

            next_mapping = current_mapping.copy()
            next_mapping[u_node] = t_node
            if path_idx == len(t_path) - 1:
                return [next_mapping]

            t_next_data = t_g.nodes[t_path[path_idx + 1]]["data"]
            unit_nbs: list[int] = []
            for neighbor in q_g.neighbors(u_node):
                if (
                    neighbor == u_node
                    or neighbor in path_nodes
                    or q_g.nodes[neighbor]["data"].is_flavor
                ):
                    continue
                if _unpack_edge_channels(
                    q_g[u_node][neighbor].get("weight", 1),
                    u_node,
                    neighbor,
                    False,
                    False,
                ) != [(1, 1, 1)]:
                    continue
                nb_nd = q_g.nodes[neighbor]["data"]
                if (
                    enforce_os
                    and nb_nd.algebra == "SO"
                    and nb_nd.N == 1
                    and t_next_data.N % 2 == 0
                ):
                    continue
                unit_nbs.append(neighbor)

            if not unit_nbs:
                return None

            if len(unit_nbs) == 1:
                return find_subtree(
                    unit_nbs[0], path_idx + 1, next_mapping, path_nodes
                )

            combined_mappings: list[dict[int, int]] = []
            for neighbor in unit_nbs:
                sub_res = find_subtree(
                    neighbor, path_idx + 1, next_mapping, path_nodes
                )
                if sub_res is None:
                    return None
                combined_mappings.extend(sub_res)
            return combined_mappings or None

        seen_mappings: list[dict[int, int]] = []
        for leg in q_legs:
            q_leaf = leg[0]
            subtree_res = find_subtree(q_leaf, 0, {}, set())
            if subtree_res is None:
                continue
            for mapping in subtree_res:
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
        *,
        framed: bool | None = None,
    ) -> list[tuple[str, Quiver]]:
        """Resolve flexible quotient template arguments into `(name, Quiver)`.

        Args:
            templates (list[tuple[str, Quiver]] | list[str] | str | Quiver):
                Explicit template pairs, algebra family name(s), a single
                template `Quiver`, or `None` to query default quotient
                templates. Defaults to `None`.
            rank_limit (int): Maximum template rank when resolving templates
                from `QuotientQuivers`. Defaults to `10`.
            algebra (str | list[str] | None): Optional algebra filter when
                `templates` is `None`. Defaults to `None`.
            framed (bool | None, optional): Optional framed-OS template flag
                override. Defaults to `None`.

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
        eff_framed = (
            bool(self.framed) if framed is None else bool(framed)
        ) and is_os
        parent_has_flavor = any(nd.is_flavor for nd in self.quiver.nodes)

        def _resolve_single_os_token(tok: str) -> list[tuple[str, Quiver]]:
            """Resolve an orthosymplectic quotient token (unframed or framed).

            Args:
                tok (str): Group or family token.

            Returns:
                list[tuple[str, Quiver]]: Resolved `(name, template)` pairs.

            Raises:
                ValueError: If `tok` is not a supported orthosymplectic
                    quotient group or family.
            """
            clean = tok.strip()
            if clean.upper().endswith("_FRAMED"):
                base_tok = clean[:-7].strip()
                return QuotientQuivers.get_templates(
                    rank_limit=rank_limit,
                    algebra=base_tok,
                    orthosymplectic=True,
                    framed=True,
                )
            if eff_framed:
                return QuotientQuivers.get_templates(
                    rank_limit=rank_limit,
                    algebra=clean,
                    orthosymplectic=True,
                    framed=True,
                )
            try:
                return QuotientQuivers.get_templates(
                    rank_limit=rank_limit,
                    algebra=clean,
                    orthosymplectic=True,
                    framed=False,
                )
            except ValueError:
                if parent_has_flavor:
                    return QuotientQuivers.get_templates(
                        rank_limit=rank_limit,
                        algebra=clean,
                        orthosymplectic=True,
                        framed=True,
                    )
                raise

        if templates is None:
            if isinstance(self, ProductGroupQuotientSubtraction) and not is_os:
                return self._default_product_templates(
                    rank_limit=rank_limit, algebra=algebra
                )
            alg = algebra
            if alg is None and not is_os:
                if isinstance(self, ClassicalQuotientSubtraction):
                    alg = (
                        "USp_half"
                        if self.subtraction_type == "USp_half"
                        else self.subtraction_type
                    )
                else:
                    alg = "SU"
            return QuotientQuivers.get_templates(
                rank_limit=rank_limit,
                algebra=alg,
                orthosymplectic=is_os,
                framed=eff_framed,
            )
        if isinstance(templates, Quiver):
            grp = templates.graph.graph.get("quotient_group")
            lbl = str(grp) if isinstance(grp, str) and grp else "quotient"
            return [(lbl, templates)]
        if isinstance(templates, str):
            os_flag = is_os or templates.strip().upper().endswith("_OS")
            if os_flag:
                return _resolve_single_os_token(templates)
            return QuotientQuivers.get_templates(
                rank_limit=rank_limit,
                algebra=templates,
                orthosymplectic=False,
            )
        if (
            isinstance(templates, list)
            and templates
            and isinstance(templates[0], str)
        ):
            if is_os:
                out_os: list[tuple[str, Quiver]] = []
                for tok in templates:
                    out_os.extend(_resolve_single_os_token(str(tok)))
                return out_os
            return QuotientQuivers.get_templates(
                rank_limit=rank_limit, algebra=templates, orthosymplectic=False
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
        framed: bool | None = None,
    ) -> Generator[SubtractionMatch]:
        """Yield valid quotient subtractions as `SubtractionMatch` items.

        Args:
            templates (list[tuple[str, Quiver]] | list[str] | str | Quiver):
                Quotient quiver templates available for subtraction. Defaults
                to `None`.
            keep_connected (bool): If `True`, only retain subtractions that
                preserve connectivity of the parent quiver. Defaults to
                `False`.
            rank_limit (int): Maximum template rank when resolving
                `templates`. Defaults to `10`.
            algebra (str | list[str] | None): Optional algebra filter when
                `templates` is `None`. Defaults to `None`.
            allow_bad_quivers (bool): If `False`, discard matches whose
                resulting branch quiver is classified as `"Bad"`. Defaults to
                `False`.
            framed (bool | None, optional): Optional framed-OS template flag
                override. Defaults to `None`.

        Yields:
            SubtractionMatch: Quotient subtraction match bundling
            `(name, union_subs, template)`.
        """
        resolved_templates = self._resolve_quotient_templates(
            templates=templates,
            rank_limit=rank_limit,
            algebra=algebra,
            framed=framed,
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
            all_mappings = list(
                self._match_quotient_subgraph(
                    template, template_name=name, framed=framed
                )
            )
            t_path = _extract_linear_template_path(template)
            t_start = t_path[0] if t_path else None

            for leg in q_legs:
                q_leaf = leg[0]
                leg_mappings = [
                    mp for mp in all_mappings if mp.get(q_leaf) == t_start
                ]
                if not leg_mappings:
                    continue

                is_junction_union = len(leg_mappings) >= 2
                union_rejected = False
                seen_signatures: set[Any] = set()
                union_subs: list[tuple[SubQuiver, Quiver | None]] = []

                for mapping in leg_mappings:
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

                    if not valid_ranks:
                        if is_junction_union:
                            union_rejected = True
                            break
                        continue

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
                        if is_junction_union:
                            union_rejected = True
                            break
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
                                framed=framed,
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
                            if is_junction_union:
                                union_rejected = True
                                break
                            continue

                    union_subs.append((sub, branch_q))

                if union_rejected:
                    continue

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
        framed: bool | None = None,
    ) -> SubtractionMatchList:
        """Return valid quotient quiver subtractions on the parent quiver.

        If a subtraction extends past one or more junctions, all valid
        alignments required by the Union Rule are grouped together as a list of
        `SubQuiver` branches on the returned `SubtractionMatch`.

        Args:
            templates (list[tuple[str, Quiver]] | list[str] | str | Quiver):
                Quotient quiver templates available for subtraction. If `None`,
                automatically resolves templates from
                `QuotientQuivers.get_templates` matching this engine.
            keep_connected (bool): If `True`, only retain subtractions that
                keep the resulting quiver connected. Defaults to `False`.
            rank_limit (int): Maximum template rank when `templates` is `None`
                or a family string. Defaults to `10`.
            algebra (str | list[str] | None): Optional algebra filter when
                `templates` is `None`. Defaults to `None`.
            allow_bad_quivers (bool): If `False`, discard matches whose
                resulting branch quiver is classified as `"Bad"`. Defaults to
                `False`.
            framed (bool | None, optional): Optional framed-OS template flag
                override. Defaults to `None`.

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
                framed=framed,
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
        quotient_kind: str | None = None,
        symplectized_node: int | None = None,
    ) -> None:
        """Hook defining gauge or flavor node rebalancing post-subtraction.

        Args:
            quiver (Quiver): Intermediate quiver object post-rank subtraction.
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
            quotient_kind (str | None, optional): Resolved quotient regime tag.
                Defaults to `None`.
            symplectized_node (int | None, optional): Index of any gauge node
                symplectized during product-group subtraction. Defaults to
                `None`.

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
        framed: bool | None = None,
    ) -> Quiver:
        """Evaluate a single quotient branch subquiver into a child `Quiver`.

        Args:
            sub (SubQuiver): Matched subquiver carrying `.mapping`.
            template (Quiver): Quotient template quiver.
            is_os (bool): Whether the parent quiver is orthosymplectic.
            template_name (str | None, optional): Optional quotient template
                label forwarded to `_rebalance`. Defaults to `None`.
            framed (bool | None, optional): Optional framed-OS flag override.
                Defaults to `None`.

        Returns:
            Quiver: Rebalanced child quiver for this single cone branch.

        Raises:
            TypeError: If `template` is not a `Quiver`.
            ValueError: If `sub` lacks a valid mapping or violates node/algebra
                subtraction invariants.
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

        kind = _infer_template_kind(
            self, template, template_name, framed_override=framed
        )
        t_path = _extract_linear_template_path(template)
        descending_tail_t_nodes: set[int] = set()
        if t_path is not None and len(t_path) >= 3 and not is_os:
            t_ranks = [template.graph.nodes[u]["data"].rank for u in t_path]
            peak_pos = t_ranks.index(max(t_ranks))
            descending_tail_t_nodes = set(t_path[peak_pos + 1 :])

        for q_idx, t_idx in sub_map.items():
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
            if self.quiver.graph.has_edge(q_idx, q_idx):
                allow_loop = (
                    not is_os
                    and kind not in (
                        "SO",
                        "USp",
                        "USp_half",
                        "U_product",
                        "SU_product",
                    )
                    and t_idx in descending_tail_t_nodes
                    and not q_check.is_flavor
                    and not t_check.is_flavor
                    and q_check.algebra == "U"
                    and (q_check.rank - t_check.rank) >= 1
                    and _is_pure_adjoint_self_loop(
                        self.quiver.graph[q_idx][q_idx].get("weight", 1), "U"
                    )
                )
                if not allow_loop:
                    raise ValueError(
                        f"Quotient subtraction cannot act on node {q_idx} "
                        "carrying a self-loop."
                    )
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
                if (
                    kind == "OS_framed"
                    and (q_check.N - t_check.N) % 2 != 0
                ):
                    raise ValueError(
                        f"Parity mismatch at framed OS node {q_idx}: "
                        f"{q_check.label} vs {t_check.label}."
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

        should_unframe = (
            not is_os
            and kind in ("SU", "SU_product")
            and any(n.is_flavor for n in self.quiver.nodes)
        )
        if should_unframe:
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

        symp_idx: int | None = None
        prod_params: tuple[int, int] | None = None
        if kind in ("U_product", "SU_product"):
            if t_path is None:
                raise ValueError(
                    "Product-group quotient template must be a linear chain."
                )
            prod_params = _infer_product_params(
                template, t_path, template_name
            )
            n_hi, n_lo = prod_params
            inv_sub = {t_i: q_i for q_i, t_i in sub_map.items()}
            if n_hi > n_lo:
                symp_t = t_path[n_hi + n_lo - 1]
                if symp_t not in inv_sub:
                    raise ValueError(
                        "Product-group quotient mapping does not cover the "
                        "symplectization node."
                    )
                symp_idx = inv_sub[symp_t]
            else:
                last_t = t_path[-1]
                if last_t not in inv_sub:
                    raise ValueError(
                        "Product-group quotient mapping does not cover the "
                        "terminal template node."
                    )
                last_q = inv_sub[last_t]
                surv_nbs = [
                    nb
                    for nb in result.graph.neighbors(last_q)
                    if nb != last_q
                    and nb not in sub_map
                    and not result.graph.nodes[nb]["data"].is_flavor
                ]
                if len(surv_nbs) != 1:
                    raise ValueError(
                        "Equal-rank product-group quotient requires a unique "
                        "surviving adjacent gauge node to symplectize."
                    )
                symp_idx = surv_nbs[0]

        if (
            not is_os
            and kind in ("U(1)", "U", "U_product")
            and not any(nd.is_flavor for nd in result.nodes)
        ):
            excl = set(sub_map.keys())
            if symp_idx is not None:
                excl.add(symp_idx)
            frame_u1 = _find_unframed_framing_u1(result, excl, eff_ratios)
            if frame_u1 is None:
                raise ValueError(
                    f"Cannot perform {kind} quotient on an unframed quiver "
                    "with no unsubtracted long-root U(1) node to fix the "
                    "overall U(1) center-of-mass gauge symmetry."
                )
            result.graph.nodes[frame_u1]["data"].is_flavor = True
            result.compute_excess()

        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
        ]
        original_excess = {
            i: result.graph.nodes[i]["data"].excess_number
            for i in remaining_nodes
        }

        usp_half_terminal_t: int | None = None
        if kind == "USp_half" and t_path is not None and len(t_path) >= 2:
            t_rks = [template.graph.nodes[u]["data"].rank for u in t_path]
            if t_rks == list(range(1, len(t_rks) + 1)) and len(t_rks) % 2 == 0:
                usp_half_terminal_t = t_path[-1]

        # Rank / Defining-Dimension Subtraction
        for q_idx, t_idx in sub_map.items():
            q_node = result.graph.nodes[q_idx]["data"]
            t_node = template.graph.nodes[t_idx]["data"]
            if q_node.algebra in ("SO", "USp"):
                if kind == "OS_framed" and q_node.algebra == "SO":
                    r_res = q_node.rank - t_node.rank
                    if r_res == 0:
                        new_n = 0
                    elif q_node.N % 2 == 0:
                        new_n = 2 * r_res + 1
                    else:
                        new_n = 2 * r_res
                else:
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
            elif (
                usp_half_terminal_t is not None
                and t_idx == usp_half_terminal_t
            ):
                q_node.rank -= t_node.rank // 2
            else:
                q_node.rank -= t_node.rank

        if symp_idx is not None and prod_params is not None:
            _, n_lo = prod_params
            s_nd = result.graph.nodes[symp_idx]["data"]
            if s_nd.algebra != "U" or s_nd.rank != 2 * n_lo:
                raise ValueError(
                    f"Symplectization target node {symp_idx} must have "
                    f"residual gauge group U({2 * n_lo}), got {s_nd.label}."
                )
            result.graph.nodes[symp_idx]["data"] = QuiverNode(
                N=2 * n_lo, algebra="USp"
            )

        # Recompute excess post rank reduction
        result.compute_excess()

        self._rebalance(
            result,
            remaining_nodes,
            original_excess,
            subtracted_nodes=set(sub_map.keys()),
            pre_ratios=eff_ratios,
            template_name=template_name,
            quotient_kind=kind,
            symplectized_node=symp_idx,
        )

        result.drop_zeros()
        if (
            not is_os
            and not result.hyperedges
            and not any(not nd.is_flavor for nd in result.nodes)
        ):
            result.graph.clear()
        elif (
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
        framed: bool | None = None,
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
                by `str` or `int`. Defaults to `10`.
            keep_connected (bool): Connectivity filter when resolving
                `subquiver` by `str` or `int`. Defaults to `False`.
            framed (bool | None, optional): Optional framed-OS template flag
                override. Defaults to `None`.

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
                keep_connected=keep_connected,
                rank_limit=rank_limit,
                framed=framed,
            )
            return self.apply_branches(matches[subquiver], framed=framed)
        elif isinstance(subquiver, str):
            matches = self.find_subtractions(
                keep_connected=keep_connected,
                rank_limit=rank_limit,
                framed=framed,
            )
            try:
                matched = _find_match_by_name(matches, subquiver)
            except ValueError:
                # Target template was not in the default rank-bounded catalog;
                # retry with the explicit target template specification.
                targeted = self.find_subtractions(
                    templates=subquiver,
                    keep_connected=keep_connected,
                    rank_limit=rank_limit,
                    framed=framed,
                )
                matched = _find_match_by_name(targeted, subquiver)
            return self.apply_branches(matched, framed=framed)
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
                    framed=framed,
                )
                if not matches:
                    raise ValueError(
                        "No valid quotient subtraction found for the "
                        "provided template Quiver."
                    )
                return self.apply_branches(matches[0], framed=framed)
        else:
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a list "
                    "of SubQuivers."
                )
            sub_list = list(subquiver)

        if matched_name is None and isinstance(template, Quiver):
            grp = template.graph.graph.get("quotient_group")
            if isinstance(grp, str) and grp:
                matched_name = grp

        is_os = self.quiver.graph_type == "OS" or any(
            not n.is_flavor and n.algebra in ("SO", "USp")
            for n in self.quiver.nodes
        )
        return [
            self._evaluate_single_branch(
                sub,
                template,
                is_os=is_os,
                template_name=matched_name,
                framed=framed,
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
        return_union: bool = True,
        framed: bool | None = None,
    ) -> Quiver | QuiverUnion | list[Quiver]:
        """Apply subtraction to all subquivers in the quotient match.

        Returns a single `Quiver` when the quotient produces one irreducible
        cone, or a first-class `QuiverUnion` when a multi-branch junction
        produces two or more cones (`return_union=True`), `list[Quiver]` when
        `return_all=True`, or a packed multi-component `Quiver` when
        `return_union=False`.

        Args:
            subquiver (list[SubQuiver] | SubQuiver | Quiver | SubtractionMatch):
                Target quotient subtraction specification (`SubtractionMatch`,
                group name `str`, match index `int`, template `Quiver`,
                mapping `dict[int, int]`, or `SubQuiver` / `list[SubQuiver]`).
            template (Quiver | None, optional): Quotient template quiver when
                `subquiver` is a `SubQuiver` (list) or mapping `dict`.
                Defaults to `None`.
            mapping (dict[int, int] | None, optional): Explicit node mapping
                `{q_idx: t_idx}` when `subquiver` is a standalone `Quiver`
                template. Defaults to `None`.
            rank_limit (int): Maximum template rank when resolving `subquiver`
                by `str` or `int`. Defaults to `10`.
            keep_connected (bool): Connectivity filter when resolving
                `subquiver` by `str` or `int`. Defaults to `False`.
            return_all (bool): If `True`, return `list[Quiver]` of individual
                cone quivers. Defaults to `False`.
            return_union (bool): When `return_all=False` and two or more cones
                are produced, if `True`, return a `QuiverUnion` container
                supporting exact inclusion-exclusion Hilbert series; if
                `False`, return `pack_disjoint_quivers(result_quivers)`.
                Defaults to `True`.
            framed (bool | None, optional): Optional framed-OS template flag
                override. Defaults to `None`.

        Returns:
            Quiver | QuiverUnion | list[Quiver]: Single `Quiver`, multi-cone
            `QuiverUnion`, packed disjoint `Quiver`, or `list[Quiver]`.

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
            framed=framed,
        )

        if return_all:
            return list(result_quivers)
        if len(result_quivers) == 1:
            return result_quivers[0]
        if return_union:
            union_lbl: str | None = None
            if isinstance(subquiver, SubtractionMatch):
                union_lbl = subquiver.name
            elif isinstance(subquiver, str):
                union_lbl = subquiver
            elif isinstance(subquiver, Quiver):
                grp = subquiver.graph.graph.get("quotient_group")
                if isinstance(grp, str) and grp:
                    union_lbl = grp
            elif isinstance(template, Quiver):
                grp = template.graph.graph.get("quotient_group")
                if isinstance(grp, str) and grp:
                    union_lbl = grp
            return QuiverUnion(result_quivers, label=union_lbl)
        return pack_disjoint_quivers(result_quivers)


class UnitaryQuotientSubtraction(BaseQuotientSubtraction):
    """Implements `SU(n)`, `U(1)`, `U(n)`, and unitary product subtractions.

    For `SU(n)` quotients, unframes framed targets and attaches a single
    long-root `U(1)` gauge rebalancing node (`Delta dim_CB = n^2 - 1`). For
    `U(1)` and `U(n)` quotients, preserves framing (or fixes `U(1)_COM` on an
    unsubtracted long-root `U(1)` gauge node) and rebalances with `[U(...)]`
    flavor framing (`Delta dim_CB = n^2`). Also delegates `U(n)xU(n')` and
    `SU(n)xSU(n')` product templates automatically.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
        rebalancing_mode (str, optional): Rebalancing node convention
            (`"unitary"` or `"orthosymplectic"`). Defaults to `"unitary"`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            notices on rebalancing discrepancies. Defaults to `True`.
        allow_multi_junction (bool, optional): If `True`, allow multi-junction
            descending-tail alignments obeying the Union Rule. Defaults to
            `True`.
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
        quotient_kind: str | None = None,
        symplectized_node: int | None = None,
    ) -> None:
        """Rebalance a unitary quotient via `U(1)` gauge or `[U(...)]` flavor.

        Args:
            quiver (Quiver): Intermediate quiver after rank subtraction.
            remaining_nodes (list[int]): Indices of surviving non-flavor gauge
                nodes.
            original_excess (dict): Mapping from surviving node index to its
                pre-subtraction topological excess.
            subtracted_nodes (set[int] | None, optional): Subtracted parent
                node indices. Defaults to `None`.
            pre_ratios (dict[int, Fraction] | None, optional): Pre-subtraction
                root-length ratios. Defaults to `None`.
            template_name (str | None, optional): Optional explicit quotient
                template label. Defaults to `None`.
            quotient_kind (str | None, optional): Resolved quotient regime tag.
                Defaults to `None`.
            symplectized_node (int | None, optional): Symplectized node index
                when delegating product-group templates. Defaults to `None`.
        """
        _ = (subtracted_nodes, template_name)
        if quotient_kind in ("U_product", "SU_product"):
            _rebalance_product_quiver(
                quiver,
                remaining_nodes,
                original_excess,
                symp_idx=symplectized_node,
                is_u_product=(quotient_kind == "U_product"),
                pre_ratios=pre_ratios,
            )
            return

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

        if quotient_kind in ("U(1)", "U"):
            for i in live_remaining:
                diff = diffs[i]
                if diff > 0:
                    r_i = (
                        pre_ratios[i]
                        if (pre_ratios is not None and i in pre_ratios)
                        else Fraction(1, 1)
                    )
                    _attach_or_merge_unitary_flavor(quiver, i, diff, r_i)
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
                if k_i == 1:
                    quiver.add_edge(min(i, u1_idx), max(i, u1_idx), diff)
                else:
                    u_lo, u_hi = (i, u1_idx) if i < u1_idx else (u1_idx, i)
                    q_lo, q_hi = (1, k_i) if i < u1_idx else (k_i, 1)
                    quiver.add_edge(u_lo, u_hi, (diff, q_lo, q_hi))


class ClassicalQuotientSubtraction(BaseQuotientSubtraction):
    """Implements classical `USp(2n)`, `USp(2n)+1/2F`, and `SO(m)` quotients.

    Acts directly on framed and unframed unitary quivers without unframing or
    adding `U(1)` gauge rebalancing nodes:

    * `USp` (`USp(2n)`): splits each deficit junction node `U(j)` into
      `U(ceil(j/2))` and `U(floor(j/2))`, preserving incident charges and
      decomposing any adjoint self-loop into self-loops plus bipartite links.
    * `SO` (`SO(2n)` and `SO(2n+1)`): doubles the non-simply-laced lace factor
      on edges incident to each deficit junction node, identifying the junction
      as a long root.
    * `USp_half` (`USp(2n)+1/2F`): halves the terminal `U(2n)` node to `U(n)`
      and doubles the non-simply-laced lace factor oriented toward `U(n)`,
      identifying `U(n)` as a short root.

    Args:
        quiver (Quiver): The parent quiver from which the quotient
            structure is subtracted.
        target_graph_type (str | None, optional): Cartan graph classification
            of the resulting quiver (defaults to `"D"` for `"USp"`, `"B"` for
            `"USp_half"`, and `"C"` for `"SO"`).
        subtraction_type (str, optional): Classical family subtracted (`"SO"`,
            `"USp"`, or `"USp_half"`). Defaults to `"SO"`.
        allow_multi_junction (bool, optional): Whether multi-junction regimes
            are enabled. Defaults to `True`.
    """

    @staticmethod
    def _canonicalize_subtraction_type(subtraction_type: str) -> str:
        """Canonicalize a classical quotient token to `'SO'` or `'USp*'`.

        Args:
            subtraction_type (str): Classical family or group token (`"SO"`,
                `"B"`, `"D"`, `"SO(4)"`, `"USp"`, `"Sp"`, `"C"`, `"USp(4)"`,
                `"USp_half"`, `"USp(2)+1/2F"`, `"Sp(1)+1/2F"`).

        Returns:
            str: Canonical `"SO"`, `"USp"`, or `"USp_half"` identifier.

        Raises:
            ValueError: If `subtraction_type` is not a valid classical
                quotient family specification.
        """
        if (
            not isinstance(subtraction_type, str)
            or not subtraction_type.strip()
        ):
            raise ValueError(
                f"Invalid classical subtraction_type {subtraction_type!r}; "
                "expected 'SO', 'USp', or 'USp_half'."
            )
        compact = re.sub(r"\s+", "", subtraction_type.strip())
        if _parse_half_flavor_usp_rank(compact) is not None:
            return "USp_half"
        u_comp = compact.upper()
        if u_comp in (
            "USP_HALF",
            "USP+1/2F",
            "SP+1/2F",
            "C+1/2F",
            "USP+1/2",
            "SP+1/2",
            "C+1/2",
            "USP(2N)+1/2F",
            "SP(N)+1/2F",
            "C_N+1/2F",
        ):
            return "USp_half"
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
            "expected 'SO', 'USp', or 'USp_half'."
        )

    def __init__(
        self,
        quiver: Quiver,
        target_graph_type: str | None = None,
        subtraction_type: str = "SO",
        *,
        allow_multi_junction: bool = True,
    ) -> None:
        """Initialize the classical quotient quiver subtraction engine.

        Args:
            quiver (Quiver): Parent quiver subject to quotient subtraction.
            target_graph_type (str | None, optional): Cartan classification of
                the folded or split quiver (`"C"`, `"D"`, `"B"`). Defaults to
                `"D"` for `"USp"`, `"B"` for `"USp_half"`, and `"C"` for
                `"SO"`.
            subtraction_type (str, optional): Classical family subtracted
                (`"SO"`, `"USp"`, or `"USp_half"`). Defaults to `"SO"`.
            allow_multi_junction (bool, optional): Whether multi-junction
                traversal is enabled. Defaults to `True`.
        """
        super().__init__(quiver, allow_multi_junction=allow_multi_junction)
        canon_type = self._canonicalize_subtraction_type(subtraction_type)
        self._explicit_target_graph_type = target_graph_type
        if target_graph_type is None:
            if canon_type == "USp":
                target_graph_type = "D"
            elif canon_type == "USp_half":
                target_graph_type = "B"
            else:
                target_graph_type = "C"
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
        quotient_kind: str | None = None,
        symplectized_node: int | None = None,
    ) -> None:
        """Rebalance a classical quotient via node splitting or lace scaling.

        Args:
            quiver (Quiver): Intermediate quiver after rank subtraction.
            remaining_nodes (list[int]): Indices of surviving non-flavor gauge
                nodes.
            original_excess (dict): Mapping from surviving node index to its
                pre-subtraction topological excess.
            subtracted_nodes (set[int] | None, optional): Subtracted parent
                node indices. Defaults to `None`.
            pre_ratios (dict[int, Fraction] | None, optional): Pre-subtraction
                root-length ratios. Defaults to `None`.
            template_name (str | None, optional): Optional explicit quotient
                template label. Defaults to `None`.
            quotient_kind (str | None, optional): Resolved quotient regime tag.
                Defaults to `None`.
            symplectized_node (int | None, optional): Unused for classical
                quotients. Defaults to `None`.
        """
        _ = (pre_ratios, symplectized_node)
        eff_type = self.subtraction_type
        if quotient_kind in ("USp", "SO", "USp_half"):
            eff_type = quotient_kind
        elif isinstance(template_name, str) and template_name.strip():
            compact = re.sub(r"\s+", "", template_name.strip())
            if _parse_half_flavor_usp_rank(compact) is not None:
                eff_type = "USp_half"
            else:
                fam = Quiver._classify_quotient_token(template_name)
                if fam in ("USp", "SO"):
                    eff_type = fam

        if self._explicit_target_graph_type is not None:
            quiver.graph_type = self._explicit_target_graph_type
        elif eff_type == "USp":
            quiver.graph_type = "D"
        elif eff_type == "USp_half":
            quiver.graph_type = "B"
        else:
            quiver.graph_type = "C"

        live_remaining = [
            i for i in remaining_nodes if quiver.graph.nodes[i]["data"].N > 0
        ]
        sub_set = subtracted_nodes or set()

        if eff_type == "USp":
            junctions = [
                i
                for i in live_remaining
                if quiver.graph.nodes[i]["data"].excess_number
                < original_excess[i]
            ]
            for j_node_idx in junctions:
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
                        weight = quiver.graph[j_node_idx][neighbor].get(
                            "weight", 1
                        )
                        if neighbor == j_node_idx:
                            quiver.add_edge(new_idx, new_idx, weight)
                            if _is_pure_adjoint_self_loop(weight, "U"):
                                m_loop = sum(
                                    mult
                                    for mult, _, _, _ in (
                                        _unpack_self_loop_channels(weight, "U")
                                    )
                                )
                                if m_loop > 0:
                                    quiver.add_edge(
                                        min(j_node_idx, new_idx),
                                        max(j_node_idx, new_idx),
                                        2 * m_loop,
                                    )
                            continue
                        chans = _unpack_edge_channels(
                            weight,
                            j_node_idx,
                            neighbor,
                            j_node_data.is_flavor,
                            nb_data.is_flavor,
                        )
                        u_lo, u_hi = (
                            (neighbor, new_idx)
                            if neighbor < new_idx
                            else (new_idx, neighbor)
                        )
                        canon_chans = [
                            (
                                m_e,
                                q_nb if neighbor < new_idx else q_j,
                                q_j if neighbor < new_idx else q_nb,
                            )
                            for m_e, q_j, q_nb in chans
                        ]
                        quiver.add_edge(
                            u_lo,
                            u_hi,
                            _canonical_channel_weight(canon_chans),
                        )

        elif eff_type == "SO":
            j_set = {
                i
                for i in live_remaining
                if quiver.graph.nodes[i]["data"].excess_number
                < original_excess[i]
            }
            if not j_set:
                return
            incident_edges: list[tuple[int, int]] = []
            for u, v in list(quiver.graph.edges()):
                if u == v or (u not in j_set and v not in j_set):
                    continue
                u_nd = quiver.graph.nodes[u]["data"]
                v_nd = quiver.graph.nodes[v]["data"]
                if (not u_nd.is_flavor and u_nd.N <= 0) or (
                    not v_nd.is_flavor and v_nd.N <= 0
                ):
                    continue
                incident_edges.append((min(u, v), max(u, v)))

            for u_lo, u_hi in incident_edges:
                if not quiver.graph.has_edge(u_lo, u_hi):
                    continue
                lo_nd = quiver.graph.nodes[u_lo]["data"]
                hi_nd = quiver.graph.nodes[u_hi]["data"]
                weight = quiver.graph[u_lo][u_hi].get("weight", 1)
                chans = _unpack_edge_channels(
                    weight, u_lo, u_hi, lo_nd.is_flavor, hi_nd.is_flavor
                )
                mult_lo = 2 if u_lo in j_set else 1
                mult_hi = 2 if u_hi in j_set else 1
                doubled: list[tuple[int, int, int]] = []
                for m_e, q_lo, q_hi in chans:
                    raw_lo = mult_lo * abs(q_lo)
                    raw_hi = mult_hi * abs(q_hi)
                    g_ch = math.gcd(raw_lo, raw_hi)
                    doubled.append((m_e, raw_lo // g_ch, raw_hi // g_ch))
                quiver.graph.remove_edge(u_lo, u_hi)
                quiver.add_edge(
                    u_lo, u_hi, _canonical_channel_weight(doubled)
                )

        elif eff_type == "USp_half":
            halved_surviving = {i for i in live_remaining if i in sub_set}
            if halved_surviving:
                short_set = halved_surviving
            else:
                short_set = {
                    i
                    for i in live_remaining
                    if quiver.graph.nodes[i]["data"].excess_number
                    < original_excess[i]
                }
                for s_idx in short_set:
                    s_nd = quiver.graph.nodes[s_idx]["data"]
                    s_nd.rank = max(s_nd.rank // 2, 0)
                short_set = {
                    i
                    for i in short_set
                    if quiver.graph.nodes[i]["data"].N > 0
                }
            if not short_set:
                return

            incident_short: list[tuple[int, int]] = []
            for u, v in list(quiver.graph.edges()):
                if u == v or (u not in short_set and v not in short_set):
                    continue
                u_nd = quiver.graph.nodes[u]["data"]
                v_nd = quiver.graph.nodes[v]["data"]
                if (not u_nd.is_flavor and u_nd.N <= 0) or (
                    not v_nd.is_flavor and v_nd.N <= 0
                ):
                    continue
                incident_short.append((min(u, v), max(u, v)))

            for u_lo, u_hi in incident_short:
                if not quiver.graph.has_edge(u_lo, u_hi):
                    continue
                lo_nd = quiver.graph.nodes[u_lo]["data"]
                hi_nd = quiver.graph.nodes[u_hi]["data"]
                weight = quiver.graph[u_lo][u_hi].get("weight", 1)
                chans = _unpack_edge_channels(
                    weight, u_lo, u_hi, lo_nd.is_flavor, hi_nd.is_flavor
                )
                mult_lo = 1 if u_lo in short_set else 2
                mult_hi = 1 if u_hi in short_set else 2
                halved_ch: list[tuple[int, int, int]] = []
                for m_e, q_lo, q_hi in chans:
                    raw_lo = mult_lo * abs(q_lo)
                    raw_hi = mult_hi * abs(q_hi)
                    g_ch = math.gcd(raw_lo, raw_hi)
                    halved_ch.append((m_e, raw_lo // g_ch, raw_hi // g_ch))
                quiver.graph.remove_edge(u_lo, u_hi)
                quiver.add_edge(
                    u_lo, u_hi, _canonical_channel_weight(halved_ch)
                )


class ProductGroupQuotientSubtraction(BaseQuotientSubtraction):
    """Implements `U(n)xU(n')` and `SU(n)xSU(n')` product-group quotients.

    Subtracts the asymmetric chain `[1, 2, ..., n + n' - 1, n - n', ..., 1]`
    (`n >= n' >= 1`) from a maximal unitary external leg up to at least
    `U(2n)`, symplectizes the residual `U(2n')` node to `USp(2n')`, and
    rebalances using flavor framing for `U(n)xU(n')`
    (`Delta dim_CB = n^2 + (n')^2`) or a single `U(1)` gauge node for
    `SU(n)xSU(n')` (`Delta dim_CB = (n^2 - 1) + ((n')^2 - 1)`).

    Args:
        quiver (Quiver): Parent unitary magnetic quiver.
        product_family (str | None, optional): Product family selector (`"U"`,
            `"SU"`, or `None` to infer `"U"` on framed quivers and `"SU"` on
            unframed quivers). Defaults to `None`.
        rebalancing_mode (str, optional): Rebalancing node convention.
            Defaults to `"unitary"`.
        warn (bool, optional): Whether to emit diagnostic warnings. Defaults
            to `True`.
        allow_multi_junction (bool, optional): Whether multi-junction regimes
            are enabled. Defaults to `True`.
    """

    @staticmethod
    def _canonicalize_product_family(product_family: str) -> str:
        """Normalize a product-group family selector to `'U'` or `'SU'`.

        Args:
            product_family (str): Raw selector (`"U"`, `"UxU"`, `"U_product"`,
                `"SU"`, `"SUxSU"`, `"SU_product"`).

        Returns:
            str: Canonical `"U"` or `"SU"`.

        Raises:
            ValueError: If `product_family` is not a valid unitary product
                family string.
        """
        if not isinstance(product_family, str) or not product_family.strip():
            raise ValueError(
                f"Invalid product_family {product_family!r}; expected 'U' or "
                "'SU'."
            )
        comp = re.sub(r"\s+", "", product_family.strip().upper())
        if comp in ("U", "UXU", "U*U", "U_PRODUCT"):
            return "U"
        if comp in ("SU", "SL", "SUXSU", "SU*SU", "SU_PRODUCT", "AXA"):
            return "SU"
        spec = _parse_product_quotient_spec(comp)
        if spec is not None:
            return spec[0]
        raise ValueError(
            f"Unsupported product_family {product_family!r}; expected 'U' or "
            "'SU'."
        )

    def __init__(
        self,
        quiver: Quiver,
        product_family: str | None = None,
        rebalancing_mode: str = "unitary",
        *,
        warn: bool = True,
        allow_multi_junction: bool = True,
    ) -> None:
        """Initialize the product-group quotient subtraction engine.

        Args:
            quiver (Quiver): Parent unitary magnetic quiver.
            product_family (str | None, optional): Explicit `"U"` or `"SU"`
                selector, or `None` to infer from framing. Defaults to `None`.
            rebalancing_mode (str, optional): Rebalancing mode. Defaults to
                `"unitary"`.
            warn (bool, optional): Whether to emit diagnostic warnings.
                Defaults to `True`.
            allow_multi_junction (bool, optional): Whether multi-junction
                traversal is enabled. Defaults to `True`.
        """
        super().__init__(
            quiver,
            rebalancing_mode=rebalancing_mode,
            warn=warn,
            allow_multi_junction=allow_multi_junction,
        )
        self.product_family: str | None = (
            None
            if product_family is None
            else self._canonicalize_product_family(product_family)
        )

    def _effective_product_family(self) -> str:
        """Return `'U'` or `'SU'` for default template generation.

        Returns:
            str: `"U"` or `"SU"`.
        """
        if self.product_family is not None:
            return self.product_family
        return (
            "U"
            if any(nd.is_flavor for nd in self.quiver.nodes)
            else "SU"
        )

    def _default_product_templates(
        self,
        rank_limit: int = 10,
        algebra: str | list[str] | None = None,
    ) -> list[tuple[str, Quiver]]:
        """Enumerate `(name, template)` pairs for product-group discovery.

        Args:
            rank_limit (int, optional): Maximum single-factor Cartan rank.
                Defaults to `10`.
            algebra (str | list[str] | None, optional): Optional explicit
                product token or family filter. Defaults to `None`.

        Returns:
            list[tuple[str, Quiver]]: Ordered list of product templates.
        """
        from ..generation.quotients import QuotientQuivers

        if algebra is not None:
            algs = [algebra] if isinstance(algebra, str) else list(algebra)
            resolved: list[tuple[str, Quiver]] = []
            for tok in algs:
                comp = re.sub(r"\s+", "", tok.strip().upper())
                if comp in ("U", "UXU", "U*U", "U_PRODUCT"):
                    for n_hi in range(1, rank_limit + 1):
                        for n_lo in range(1, n_hi + 1):
                            resolved.append((
                                f"U({n_hi})xU({n_lo})",
                                QuotientQuivers.get_product_u(n_hi, n_lo),
                            ))
                elif comp in (
                    "SU",
                    "SL",
                    "SUXSU",
                    "SU*SU",
                    "SU_PRODUCT",
                    "AXA",
                ):
                    for n_hi in range(2, rank_limit + 2):
                        for n_lo in range(2, n_hi + 1):
                            resolved.append((
                                f"SU({n_hi})xSU({n_lo})",
                                QuotientQuivers.get_product_su(n_hi, n_lo),
                            ))
                else:
                    q_p = QuotientQuivers.get(tok)
                    lbl = str(
                        q_p.graph.graph.get("quotient_group", tok.strip())
                    )
                    resolved.append((lbl, q_p))
            return resolved

        fam = self._effective_product_family()
        out: list[tuple[str, Quiver]] = []
        if fam == "U":
            for n_hi in range(1, rank_limit + 1):
                for n_lo in range(1, n_hi + 1):
                    out.append((
                        f"U({n_hi})xU({n_lo})",
                        QuotientQuivers.get_product_u(n_hi, n_lo),
                    ))
        else:
            for n_hi in range(2, rank_limit + 2):
                for n_lo in range(2, n_hi + 1):
                    out.append((
                        f"SU({n_hi})xSU({n_lo})",
                        QuotientQuivers.get_product_su(n_hi, n_lo),
                    ))
        return out

    def _rebalance(
        self,
        quiver: Quiver,
        remaining_nodes: list[int],
        original_excess: dict,
        *,
        subtracted_nodes: set[int] | None = None,
        pre_ratios: dict[int, Fraction] | None = None,
        template_name: str | None = None,
        quotient_kind: str | None = None,
        symplectized_node: int | None = None,
    ) -> None:
        """Rebalance a product-group quotient after `U(2n') -> USp(2n')`.

        Args:
            quiver (Quiver): Intermediate mixed quiver after rank subtraction
                and symplectization.
            remaining_nodes (list[int]): Surviving non-flavor gauge node
                indices.
            original_excess (dict): Pre-subtraction gauge node excess map.
            subtracted_nodes (set[int] | None, optional): Subtracted node
                indices. Defaults to `None`.
            pre_ratios (dict[int, Fraction] | None, optional): Pre-subtraction
                root-length ratios. Defaults to `None`.
            template_name (str | None, optional): Optional template label.
                Defaults to `None`.
            quotient_kind (str | None, optional): `"U_product"` or
                `"SU_product"`. Defaults to `None`.
            symplectized_node (int | None, optional): Symplectized `USp(2n')`
                node index. Defaults to `None`.
        """
        _ = (subtracted_nodes, template_name)
        is_u_prod = (
            quotient_kind == "U_product"
            if quotient_kind in ("U_product", "SU_product")
            else (self._effective_product_family() == "U")
        )
        _rebalance_product_quiver(
            quiver,
            remaining_nodes,
            original_excess,
            symp_idx=symplectized_node,
            is_u_product=is_u_prod,
            pre_ratios=pre_ratios,
        )


class OrthosymplecticQuotientSubtraction(BaseQuotientSubtraction):
    """Implements unframed and framed orthosymplectic quotient subtractions.

    Supports two orthosymplectic regimes:

    * Unframed regime (`framed=False`, default): subtracts `SU(2)`, `SU(3)`,
      `G2`, and `SO(7)` orthosymplectic quotient templates and attaches a
      `C_1` (`USp(2)`) gauge rebalancing node to unsubtracted surviving gauge
      nodes (`weight = diff` on `SO` and even-deficit `USp` nodes, rounding odd
      `diff` on `USp` spectators up to `diff + 1` with an `MqtoolsWarning`).
    * Framed classical regime (`framed=True` or `quotient_kind="OS_framed"`):
      subtracts framed `SO(2n)`, `SO(2n+1)`, and `USp(2n)` cylinder templates
      with `D_n - D_m -> B_{n-m}` and `B_n - B_m -> D_{n-m}` parity shifts,
      rebalancing all surviving gauge nodes (including partially subtracted
      nodes) with `[SO(N_fl)]` (`[B_0]`, `[D_1]`, ...) and `[USp(2k)]`
      (`[C_k]`) flavor nodes.

    Args:
        quiver (Quiver): The parent orthosymplectic quiver.
        rebalancing_mode (str, optional): Rebalancing node convention
            (`"unitary"` or `"orthosymplectic"`). Defaults to `"unitary"`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            notices on odd-deficit `USp` rebalancing. Defaults to `True`.
        framed (bool, optional): If `True`, default to framed classical
            orthosymplectic quotient templates (`SO(2n)`, `SO(2n+1)`,
            `USp(2n)`) and flavor rebalancing. Defaults to `False`.
        allow_multi_junction (bool, optional): Whether multi-junction regimes
            are enabled. Defaults to `True`.
    """

    def __init__(
        self,
        quiver: Quiver,
        rebalancing_mode: str = "unitary",
        *,
        warn: bool = True,
        framed: bool = False,
        allow_multi_junction: bool = True,
    ) -> None:
        """Initialize the orthosymplectic quotient subtraction engine.

        Args:
            quiver (Quiver): Parent orthosymplectic quiver.
            rebalancing_mode (str, optional): Rebalancing mode. Defaults to
                `"unitary"`.
            warn (bool, optional): Whether to emit diagnostic warnings.
                Defaults to `True`.
            framed (bool, optional): Whether to use framed classical OS
                quotient templates by default. Defaults to `False`.
            allow_multi_junction (bool, optional): Whether multi-junction
                traversal is enabled. Defaults to `True`.
        """
        super().__init__(
            quiver,
            rebalancing_mode=rebalancing_mode,
            warn=warn,
            allow_multi_junction=allow_multi_junction,
        )
        self.framed: bool = bool(framed)

    def _rebalance(
        self,
        quiver: Quiver,
        remaining_nodes: list[int],
        original_excess: dict,
        *,
        subtracted_nodes: set[int] | None = None,
        pre_ratios: dict[int, Fraction] | None = None,
        template_name: str | None = None,
        quotient_kind: str | None = None,
        symplectized_node: int | None = None,
    ) -> None:
        """Rebalance an orthosymplectic quiver via `C_1` gauge or OS flavors.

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
                template label. Defaults to `None`.
            quotient_kind (str | None, optional): `"OS_framed"` or
                `"OS_unframed"`. Defaults to `None`.
            symplectized_node (int | None, optional): Unused for OS. Defaults
                to `None`.
        """
        _ = (pre_ratios, template_name, symplectized_node)
        quiver.graph_type = "OS"
        sub_set = subtracted_nodes or set()
        quiver.compute_excess()

        if quotient_kind == "OS_framed" or (
            quotient_kind is None and self.framed
        ):
            live_all = [
                i
                for i in remaining_nodes
                if quiver.graph.nodes[i]["data"].N > 0
            ]
            for i in live_all:
                nd_i = quiver.graph.nodes[i]["data"]
                delta_e = float(original_excess[i]) - float(
                    nd_i.excess_number
                )
                n_fl = int(round(2.0 * delta_e))
                if n_fl <= 0:
                    continue
                if nd_i.algebra == "USp":
                    fl_idx = quiver.n
                    fl_nd = QuiverNode(
                        N=n_fl,
                        algebra="SO",
                        is_flavor=True,
                        is_rebalancing=True,
                    )
                    quiver.graph.add_node(fl_idx, data=fl_nd)
                    quiver.add_edge(min(i, fl_idx), max(i, fl_idx), 1)
                else:
                    if n_fl % 2 != 0:
                        n_fl += 1
                    fl_idx = quiver.n
                    fl_nd = QuiverNode(
                        N=n_fl,
                        algebra="USp",
                        is_flavor=True,
                        is_rebalancing=True,
                    )
                    quiver.graph.add_node(fl_idx, data=fl_nd)
                    quiver.add_edge(min(i, fl_idx), max(i, fl_idx), 1)
            return

        live_unsubtracted = [
            i
            for i in remaining_nodes
            if i not in sub_set and quiver.graph.nodes[i]["data"].N > 0
        ]
        half_diffs = {
            i: round(
                2.0
                * float(
                    original_excess[i]
                    - quiver.graph.nodes[i]["data"].excess_number
                )
            )
            for i in live_unsubtracted
        }
        if not any(d > 0 for d in half_diffs.values()):
            return

        c1_idx = quiver.n
        c1_node = QuiverNode(rank=1, algebra="USp", is_rebalancing=True)
        quiver.graph.add_node(c1_idx, data=c1_node)

        for i in live_unsubtracted:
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
                            f"Orthosymplectic USp(2) rebalancing found an odd "
                            f"half-hypermultiplet deficit diff={diff_str} "
                            f"(half_diff={h_diff}) on surviving USp node {i}; "
                            f"rounding weight up to {edge_w} to form an "
                            f"integer full hypermultiplet.",
                            warn=self.warn,
                        )
                else:
                    edge_w = (h_diff + 1) // 2
                quiver.add_edge(i, c1_idx, edge_w)
