"""General utility routines for sorting and formatting algebra labels.

Provides canonical sorting functions for classical and exceptional Lie algebra
series according to standard classification precedence.
"""

import re
from collections.abc import Sequence
from typing import Any

import networkx as nx
import sympy as sp


def symbols(
    names: str | Sequence[str],
    positive: bool = True,
    **assumptions: Any,
) -> Any:
    """Constructs SymPy symbolic variables for grading and fugacities.

    Variables are instantiated with `positive=True` by default to match the
    positivity convention used for topological and flavor fugacities
    z_i, x_i in R_{>0} across Hilbert series and Weyl character evaluations.

    Args:
        names (str | Sequence[str]): Space- or comma-delimited symbol names,
            range specifications (e.g. `"z0:3"`), or a sequence of strings.
        positive (bool, optional): If True, assigns `positive=True` unless
            conflicting sign assumptions are specified in `assumptions`. If
            False, omits the positivity constraint. Defaults to True.
        assumptions (Any): Keyword assumptions forwarded to `sympy.symbols`.

    Returns:
        sp.Symbol | tuple[sp.Symbol, ...] | list[sp.Symbol]: The instantiated
            SymPy symbol or collection of symbols.
    """
    eff_assumptions = dict(assumptions)
    if positive and not any(
        eff_assumptions.get(k) is True
        for k in ("negative", "nonpositive", "zero", "imaginary")
    ):
        eff_assumptions.setdefault("positive", True)
    return sp.symbols(names, **eff_assumptions)


def var(
    names: str | Sequence[str],
    positive: bool = True,
    **assumptions: Any,
) -> Any:
    """Constructs SymPy symbolic variables (alias for `symbols`).

    Instantiates symbolic grading variables or fugacities with `positive=True`
    by default without mutating the caller's global namespace.

    Args:
        names (str | Sequence[str]): Space- or comma-delimited symbol names,
            range specifications, or a sequence of strings.
        positive (bool, optional): If True, assigns `positive=True` to the
            generated symbols. Defaults to True.
        assumptions (Any): Keyword assumptions forwarded to `sympy.symbols`.

    Returns:
        sp.Symbol | tuple[sp.Symbol, ...] | list[sp.Symbol]: The instantiated
            SymPy symbol or collection of symbols.
    """
    return symbols(names, positive=positive, **assumptions)


def sort_algebra_labels(labels: list[str]) -> list[str]:
    """Sort Lie algebra and slice labels by Cartan series and numerical rank.

    The series priority order is `A`, `D`, `E`, `C`, `B`, `F`, `G`, followed by
    non-Cartan group labels (such as `SU(2)` or `USp(4)`). Within each series,
    finite labels precede affine `^(1)` labels and lower numerical ranks
    precede higher numerical ranks (e.g. `A2^(1)` before `A10^(1)`).

    Args:
        labels (list[str]): Algebra or transition labels to sort.

    Returns:
        list[str]: Sorted list of algebra labels.
    """
    priority = {"A": 1, "D": 2, "E": 3, "C": 4, "B": 5, "F": 6, "G": 7}

    def get_key(label: str) -> tuple[int, int, int, str]:
        """Compute the sorting key tuple for a Lie algebra label.

        Args:
            label (str): Algebra label string.

        Returns:
            tuple[int, int, int, str]: Key
            `(series_priority, is_affine, rank_num, label)`.
        """
        s = label.strip()
        num_match = re.search(r"(\d+)", s)
        rank_num = int(num_match.group(1)) if num_match else 0
        match = re.match(r"^([A-G])(?:_?\d|\b)", s)
        if match:
            alg = match.group(1)
            p = priority.get(alg, 8)
            is_affine = 1 if "^(1)" in s else 0
            return (p, is_affine, rank_num, s)
        return (10, 0, rank_num, s)

    return sorted(labels, key=get_key)


def dual_partition(partition: list[int]) -> list[int]:
    """Computes the transpose partition lambda^T of a partition lambda.

    For a non-increasing partition lambda = [lambda_1, ..., lambda_k] with
    lambda_1 >= ... >= lambda_k > 0, the dual partition
    lambda^T = [lambda_1^T, ..., lambda_{lambda_1}^T] has parts
    lambda_j^T = |{i | lambda_i >= j}| for 1 <= j <= lambda_1.

    Args:
        partition (list[int]): Input integer partition lambda. Zero parts are
            ignored and non-zero parts are sorted in descending order before
            transposition.

    Returns:
        list[int]: The transpose partition lambda^T in non-increasing order.
    """
    p = sorted([x for x in partition if x > 0], reverse=True)
    if not p:
        return []
    return [sum(1 for x in p if x >= i) for i in range(1, p[0] + 1)]


_EDGE_TOKEN_RE = re.compile(r"(\s*(?:=\d+=|~(\d+)~|=+|-)\s*)")
_NODE_WITH_LOOP_RE = re.compile(r"^\s*(?P<core>.*?)\s*(?:@(?P<loop>\d*))?\s*$")


_INLINE_FLAVOR_RE = re.compile(r"^(?P<main>.+?)\(\s*(?P<flav>\[[^\]]+\])\s*\)$")


def _parse_single_node_token(
    token: str,
) -> tuple[Any, int, Any | None]:
    """Parse a single node token (with optional `@` loop or inline flavor).

    Args:
        token (str): Node specification token.

    Returns:
        tuple[Any, int, Any | None]: Tuple
            `(node, self_loop_weight, inline_flavor_node)`.

    Raises:
        ValueError: If `token` cannot be parsed as a valid node
            specification.
    """
    from .core import QuiverNode

    m = _NODE_WITH_LOOP_RE.match(token)
    if not m:
        raise ValueError(f"Invalid node token {token!r} in quiver string.")
    core = m.group("core").strip()
    loop_str = m.group("loop")
    loop_weight = 0 if loop_str is None else (int(loop_str) if loop_str else 1)

    inline_flavor = None
    m_flav = _INLINE_FLAVOR_RE.match(core)
    if m_flav:
        core = m_flav.group("main").strip()
        inline_flavor = QuiverNode.from_str(m_flav.group("flav").strip())

    if core.startswith("(") and core.endswith(")"):
        inner = core[1:-1].strip()
        node = QuiverNode.from_str(inner)
        node.is_flavor = False
    else:
        node = QuiverNode.from_str(core)

    return node, loop_weight, inline_flavor


def _parse_edge_connector(conn: str) -> int | tuple[int, int]:
    """Parse an edge connector string into a weight or charge tuple.

    Args:
        conn (str): Edge connector string.

    Returns:
        int | tuple[int, int]: Edge multiplicity or directed charge tuple.

    Raises:
        ValueError: If `conn` is not a supported edge connector.
    """
    c = conn.strip()
    if c == "-":
        return 1
    if c.startswith("=") and c.endswith("=") and c[1:-1].isdigit():
        return int(c[1:-1])
    if c in ("=", "=="):
        return 2
    if set(c) == {"="}:
        return len(c)
    if c.startswith("~") and c.endswith("~") and c[1:-1].isdigit():
        return (int(c[1:-1]), 1)
    raise ValueError(f"Unsupported edge connector {conn!r} in quiver string.")


def _parse_quiver_string(
    spec: str,
) -> tuple[list[Any], list[tuple[int, int, Any]]]:
    """Parse a linear quiver string into node and edge lists.

    Args:
        spec (str): Quiver string specification.

    Returns:
        tuple[list[Any], list[tuple[int, int, Any]]]: Parsed node list and
            weighted edge list.

    Raises:
        ValueError: If `spec` contains an empty or malformed node or edge
            token.
    """
    parts = _EDGE_TOKEN_RE.split(spec.strip())
    nodes: list[Any] = []
    edges: list[tuple[int, int, Any]] = []
    inline_flavors: list[tuple[int, Any]] = []
    chain_ids: list[int] = []
    chain_weights: list[Any] = []

    idx = 0
    while idx < len(parts):
        node_tok = parts[idx]
        if not node_tok or not node_tok.strip():
            raise ValueError(f"Empty node token in quiver string {spec!r}.")
        node, loop_w, flav_node = _parse_single_node_token(node_tok)
        cur_node_id = len(nodes)
        nodes.append(node)
        chain_ids.append(cur_node_id)
        if loop_w > 0:
            edges.append((cur_node_id, cur_node_id, loop_w))
        if flav_node is not None:
            inline_flavors.append((cur_node_id, flav_node))

        if idx + 1 < len(parts):
            conn_tok = parts[idx + 1]
            w = _parse_edge_connector(conn_tok)
            chain_weights.append(w)
        idx += 3

    for pos, w in enumerate(chain_weights):
        edges.append((chain_ids[pos], chain_ids[pos + 1], w))

    for parent_id, flav_node in inline_flavors:
        flav_id = len(nodes)
        nodes.append(flav_node)
        edges.append((parent_id, flav_id, 1))

    return nodes, edges


def _format_edge_ascii(weight: Any) -> str:
    """Format an edge weight as an ASCII connector.

    Args:
        weight (Any): Integer multiplicity or charge tuple.

    Returns:
        str: ASCII edge connector string.
    """
    if isinstance(weight, tuple):
        return f"~{weight[0]}~"
    if weight == 1:
        return " - "
    if weight == 2:
        return " = "
    if weight == 3:
        return " === "
    return f" ={weight}= "


def _format_node_ascii(node: Any, self_loop: int = 0) -> str:
    """Format a QuiverNode for ASCII quiver display.

    Args:
        node (Any): `QuiverNode` instance.
        self_loop (int, optional): Number of adjoint self-loops on the node.
            Defaults to 0.

    Returns:
        str: ASCII node token string.
    """
    base = (
        node.label
        if node.is_flavor
        else (f"({node.N})" if node.algebra == "U" else f"({node.label})")
    )
    if self_loop == 1:
        return f"{base}@"
    if self_loop > 1:
        return f"{base}@{self_loop}"
    return base


def _format_quiver_repr(quiver: Any) -> str:
    """Build a single-line summary representation for a Quiver.

    Args:
        quiver (Any): `Quiver` instance.

    Returns:
        str: Single-line representation string.
    """
    node_ids = sorted(quiver.graph.nodes())
    node_str = ", ".join(
        f"{i}:{quiver.graph.nodes[i]['data'].label}" for i in node_ids
    )
    edges_str = ", ".join(
        f"{u}-{v}" if w == 1 else f"{u}-{v}({w})" for u, v, w in quiver.edges
    )
    try:
        dim_c = quiver.dim_cb()
        dim_h = quiver.dim_hb()
        balance = quiver.classify_quiver()
        return (
            f"Quiver(nodes=[{node_str}], edges=[{edges_str}], "
            f"dim_cb={dim_c}, dim_hb={dim_h}, balance={balance!r})"
        )
    except (ValueError, TypeError, AttributeError):
        return f"Quiver(nodes=[{node_str}], edges=[{edges_str}])"


def _format_quiver_str(quiver: Any) -> str:
    """Build a multi-line human-readable summary of a Quiver.

    Args:
        quiver (Any): `Quiver` instance.

    Returns:
        str: Multi-line ASCII summary string.
    """
    if quiver.n == 0:
        return "Quiver(empty)"

    node_ids = sorted(quiver.graph.nodes())
    self_loops = {
        u: data.get("weight", 1)
        for u, v, data in quiver.graph.edges(data=True)
        if u == v
    }
    simple_g = quiver.graph.copy()
    for u in list(self_loops):
        simple_g.remove_edge(u, u)

    degrees = dict(simple_g.degree())
    is_path = quiver.n == 1 or (
        simple_g.number_of_edges() == quiver.n - 1
        and all(d <= 2 for d in degrees.values())
        and sum(1 for d in degrees.values() if d == 1) == 2
    )

    if is_path:
        if quiver.n == 1:
            order = node_ids
        else:
            endpoints = [n for n in node_ids if degrees[n] == 1]
            start = endpoints[0]
            order = [start]
            prev = None
            curr = start
            while len(order) < quiver.n:
                nbrs = [
                    nb for nb in sorted(simple_g.neighbors(curr)) if nb != prev
                ]
                if not nbrs:
                    break
                prev, curr = curr, nbrs[0]
                order.append(curr)
        parts = []
        for idx, nid in enumerate(order):
            nd = quiver.graph.nodes[nid]["data"]
            parts.append(_format_node_ascii(nd, self_loops.get(nid, 0)))
            if idx + 1 < len(order):
                nxt = order[idx + 1]
                w = simple_g.edges[nid, nxt].get("weight", 1)
                parts.append(_format_edge_ascii(w))
        diagram_line = "".join(parts)
    else:
        edge_parts = []
        for u, v, w in quiver.edges:
            nu = quiver.graph.nodes[u]["data"].label
            nv = quiver.graph.nodes[v]["data"].label
            conn = _format_edge_ascii(w).strip()
            edge_parts.append(f"{u}:{nu} {conn} {v}:{nv}")
        diagram_line = (
            ", ".join(edge_parts)
            if edge_parts
            else ", ".join(
                f"{i}:{quiver.graph.nodes[i]['data'].label}" for i in node_ids
            )
        )

    exc_str = ", ".join(f"{i}:{e}" for i, e in quiver.excess.items())
    try:
        dim_c = quiver.dim_cb()
        dim_h = quiver.dim_hb()
        bal = quiver.classify_quiver()
        meta = (
            f"dim_CB = {dim_c} | dim_HB = {dim_h} | "
            f"balance = {bal} (excess: {{{exc_str}}})"
        )
    except (ValueError, TypeError, AttributeError):
        meta = f"excess: {{{exc_str}}}"

    return f"{diagram_line}\n{meta}"


def _format_quiver_html(quiver: Any) -> str:
    """Render an HTML summary table of the Quiver for Jupyter notebooks.

    Args:
        quiver (Any): `Quiver` instance.

    Returns:
        str: HTML summary table string.
    """
    node_ids = sorted(quiver.graph.nodes())
    rows = []
    for i in node_ids:
        nd = quiver.graph.nodes[i]["data"]
        role = "Flavor" if nd.is_flavor else "Gauge"
        exc = "-" if nd.is_flavor else str(nd.excess_number)
        nbrs = ", ".join(
            f"{v}"
            if quiver.graph.edges[i, v].get("weight", 1) == 1
            else f"{v} (x{quiver.graph.edges[i, v].get('weight', 1)})"
            for v in sorted(quiver.graph.neighbors(i))
        )
        rows.append(
            f"<tr><td style='padding:2px 8px;'>{i}</td>"
            f"<td style='padding:2px 8px;'><code>{nd.label}</code></td>"
            f"<td style='padding:2px 8px;'>{role}</td>"
            f"<td style='padding:2px 8px;'>{nd.rank}</td>"
            f"<td style='padding:2px 8px;'>{nd.N}</td>"
            f"<td style='padding:2px 8px;'>{exc}</td>"
            f"<td style='padding:2px 8px;'>{nbrs}</td></tr>"
        )
    try:
        dim_c = quiver.dim_cb()
        dim_h = quiver.dim_hb()
        bal = quiver.classify_quiver()
        header = (
            f"<div><strong>Quiver</strong> ({quiver.n} nodes, "
            f"{len(quiver.edges)} edges) &mdash; "
            f"<code>dim_CB = {dim_c}</code>, "
            f"<code>dim_HB = {dim_h}</code>, "
            f"balance: <strong>{bal}</strong></div>"
        )
    except (ValueError, TypeError, AttributeError):
        header = (
            f"<div><strong>Quiver</strong> ({quiver.n} nodes, "
            f"{len(quiver.edges)} edges)</div>"
        )

    table = (
        "<table style='margin-top:4px;border-collapse:collapse;'>"
        "<thead><tr>"
        "<th style='padding:2px 8px;text-align:left;'>ID</th>"
        "<th style='padding:2px 8px;text-align:left;'>Node</th>"
        "<th style='padding:2px 8px;text-align:left;'>Role</th>"
        "<th style='padding:2px 8px;text-align:left;'>rank</th>"
        "<th style='padding:2px 8px;text-align:left;'>N</th>"
        "<th style='padding:2px 8px;text-align:left;'>Excess</th>"
        "<th style='padding:2px 8px;text-align:left;'>Neighbors</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )
    return f"<div>{header}{table}</div>"


def _compute_tikz_positions(
    quiver: Any, scale: float
) -> dict[int, tuple[float, float]]:
    """Compute 2D coordinates for TikZ quiver export.

    Args:
        quiver (Any): `Quiver` instance.
        scale (float): Grid coordinate spacing in centimeters.

    Returns:
        dict[int, tuple[float, float]]: Mapping from node ID to `(x, y)`
            coordinates.
    """
    node_ids = sorted(quiver.graph.nodes())
    if not node_ids:
        return {}

    gauge_ids = [
        i for i in node_ids if not quiver.graph.nodes[i]["data"].is_flavor
    ]
    flavor_ids = [
        i for i in node_ids if quiver.graph.nodes[i]["data"].is_flavor
    ]

    pos: dict[int, tuple[float, float]] = {}
    if not gauge_ids:
        for idx, fid in enumerate(flavor_ids):
            pos[fid] = (idx * scale, 0.0)
        return pos

    g_sub = quiver.graph.subgraph(gauge_ids).copy()
    for u in list(g_sub.nodes()):
        if g_sub.has_edge(u, u):
            g_sub.remove_edge(u, u)

    degs = dict(g_sub.degree())
    is_linear_gauge = len(gauge_ids) == 1 or (
        g_sub.number_of_edges() == len(gauge_ids) - 1
        and all(d <= 2 for d in degs.values())
        and sum(1 for d in degs.values() if d == 1) == 2
    )

    if is_linear_gauge:
        if len(gauge_ids) == 1:
            g_order = gauge_ids
        else:
            ends = [n for n in gauge_ids if degs[n] == 1]
            curr = ends[0]
            g_order = [curr]
            prev = None
            while len(g_order) < len(gauge_ids):
                nbrs = [
                    nb for nb in sorted(g_sub.neighbors(curr)) if nb != prev
                ]
                if not nbrs:
                    break
                prev, curr = curr, nbrs[0]
                g_order.append(curr)
        for idx, gid in enumerate(g_order):
            pos[gid] = (round(idx * scale, 3), 0.0)
    else:
        raw_pos = nx.kamada_kawai_layout(g_sub)
        for gid, (x, y) in raw_pos.items():
            pos[gid] = (
                round(float(x) * scale * 2, 3),
                round(float(y) * scale * 2, 3),
            )

    # Place flavor nodes above (or offset around) their adjacent gauge nodes
    flavor_counts_at_gauge: dict[int, int] = {}
    for fid in flavor_ids:
        g_nbrs = [nb for nb in sorted(quiver.graph.neighbors(fid)) if nb in pos]
        if len(g_nbrs) == 1:
            gid = g_nbrs[0]
            k = flavor_counts_at_gauge.get(gid, 0)
            flavor_counts_at_gauge[gid] = k + 1
            gx, gy = pos[gid]
            sign = 1.0 if k % 2 == 0 else -1.0
            x_shift = ((k // 2) * 0.6) * scale
            pos[fid] = (round(gx + x_shift, 3), round(gy + sign * scale, 3))
        elif g_nbrs:
            avg_x = sum(pos[g][0] for g in g_nbrs) / len(g_nbrs)
            avg_y = sum(pos[g][1] for g in g_nbrs) / len(g_nbrs) + scale
            pos[fid] = (round(avg_x, 3), round(avg_y, 3))
        else:
            pos[fid] = (0.0, round(scale, 3))

    return pos


def tikz_preamble() -> str:
    r"""Return the standard LaTeX preamble and `\tikzset` for quiver diagrams.

    Returns:
        str: LaTeX package imports and `\tikzset` style definitions.
    """
    return (
        "% =================================================================="
        "====\n"
        "% Tableaux, Quivers, and Graphics (TikZ)\n"
        "% =================================================================="
        "====\n"
        r"\usepackage[vcentermath]{youngtab}" + "\n"
        r"\usepackage[boxsize=.8em]{ytableau}" + "\n"
        r"\usepackage[all]{xy}" + "\n"
        r"\usepackage{tikz,tikz-cd}" + "\n"
        r"\usetikzlibrary{arrows,shapes.misc,positioning,"
        r"decorations.pathmorphing,decorations.markings,"
        r"decorations.pathreplacing,matrix,patterns,backgrounds,calc}" + "\n"
        r"\usepackage{pgfplots}" + "\n"
        r"\pgfplotsset{compat=1.18}" + "\n"
        r"\usepgfplotslibrary{fillbetween}" + "\n\n"
        "% =================================================================="
        "====\n"
        "% TikZ Styles Configuration\n"
        "% =================================================================="
        "====\n"
        r"\tikzset{" + "\n"
        r"    scale cd/.style={every label/.append style={scale=#1}, "
        r"cells={nodes={scale=#1}}}," + "\n"
        r"    gauge/.style={rounded rectangle, draw=black!100, thick, "
        r"minimum size=2mm}," + "\n"
        r"    gaugeD/.style={rounded rectangle, draw=black!100,double,thick,"
        r"minimum size=2mm}," + "\n"
        r"    empty/.style={rounded rectangle, draw=white!100, thick, "
        r"minimum size=2mm}," + "\n"
        r"    flavor/.style={rectangle, draw=black!100, thick, "
        r"minimum size=2mm}," + "\n"
        r"    flavorD/.style={rectangle, draw=black!100, double,thick, "
        r"minimum size=2mm}," + "\n"
        r"    node/.style={circle, thick, draw=black!100,fill=white!100,  "
        r"minimum size=2mm, inner sep=0pt}," + "\n"
        r"    sqnode/.style={rectangle, thick, draw=black!100,fill=white!100,  "
        r"minimum size=2mm, inner sep=0pt}," + "\n"
        r"    sonode/.style={circle, thick, draw=black!100,fill=red!100,  "
        r"minimum size=2mm, inner sep=0pt}," + "\n"
        r"    spnode/.style={circle, thick, draw=black!100,fill=blue!100,  "
        r"minimum size=2mm, inner sep=0pt}," + "\n"
        r"    fnode/.style={rectangle, thick, draw=black!100,fill=white!100,  "
        r"minimum size=2mm, inner sep=0pt}," + "\n"
        r"    tnode/.style={rounded rectangle, outer sep=0pt, thick, "
        r"minimum size=2mm}," + "\n"
        r"    brace/.style={decoration={brace, mirror},decorate}," + "\n"
        r"    ncbar angle/.initial=90," + "\n"
        r"    ncbar/.style={" + "\n"
        r"        to path=(\tikztostart)" + "\n"
        r"        -- ($(\tikztostart)!#1!\pgfkeysvalueof{/tikz/ncbar angle}:"
        r"(\tikztotarget)$)" + "\n"
        r"        -- ($(\tikztotarget)!($(\tikztostart)!#1!\pgfkeysvalueof"
        r"{/tikz/ncbar angle}:(\tikztotarget)$)!\pgfkeysvalueof"
        r"{/tikz/ncbar angle}:(\tikztostart)$)" + "\n"
        r"        -- (\tikztotarget)" + "\n"
        r"    }," + "\n"
        r"    ncbar/.default=0.5cm," + "\n"
        r"    square left brace/.style={ncbar=0.2cm}," + "\n"
        r"    square right brace/.style={ncbar=-0.2cm}," + "\n"
        r"    snake it/.style={decorate, decoration={snake, amplitude=.4mm, "
        r"segment length=2mm, post length=0mm,pre length=0mm}}" + "\n"
        r"}"
    )


def _export_quiver_tikz(
    quiver: Any,
    include_preamble: bool = False,
    baseline: str = "0",
    font: str = r"\footnotesize",
    style: str = "hanany-witten",
    scale: float = 1.5,
    show_excess: bool = False,
    filename: str | None = None,
) -> str:
    r"""Generate a LaTeX TikZ code block representing the quiver diagram.

    Args:
        quiver (Any): `Quiver` instance to export.
        include_preamble (bool, optional): If `True`, prepend LaTeX package
            and TikZ style definitions. Defaults to `False`.
        baseline (str, optional): TikZ baseline option. Defaults to `"0"`.
        font (str, optional): TikZ font size macro. Defaults to
            `r"\footnotesize"`.
        style (str, optional): Visual style preset. Defaults to
            `"hanany-witten"`.
        scale (float, optional): Coordinate spacing in centimeters. Defaults
            to `1.5`.
        show_excess (bool, optional): If `True`, display gauge node excess
            numbers. Defaults to `False`.
        filename (str | None, optional): Output `.tex` file path. Defaults to
            `None`.

    Returns:
        str: Complete TikZ `tikzpicture` source block.
    """
    pos = _compute_tikz_positions(quiver, scale=scale)
    node_ids = sorted(quiver.graph.nodes())

    lines = [rf"\begin{{tikzpicture}}[baseline={baseline},font={font}]"]

    # Determine if nodes lie on horizontal backbone vs vertical branch
    for idx_pos, i in enumerate(node_ids):
        nd = quiver.graph.nodes[i]["data"]
        x, y = pos.get(i, (0.0, 0.0))
        shape = "sqnode" if nd.is_flavor else "node"
        lbl_dir = "right" if abs(y) > 1e-6 else "below"
        lbl_text = f"${nd.N}$"
        if show_excess and not nd.is_flavor and nd.excess_number is not None:
            lbl_text = f"${nd.N}\\,(e={nd.excess_number})$"

        color_attr = ""
        if nd.algebra == "SO":
            color_attr = ",fill=red"
        elif nd.algebra == "USp":
            color_attr = ",fill=blue"
        elif style == "colored" and not nd.is_flavor:
            color_attr = ",fill=cyan!15"

        if idx_pos == 0:
            lines.append(
                f"    \\node[{shape}, label={lbl_dir}:{{{lbl_text}}}"
                f"{color_attr}] (n{i}) at ({x}, {y}) {{}};"
            )
        else:
            lines.append(
                f"    \\node[{shape}, label={lbl_dir}:{{{lbl_text}}}"
                f"{color_attr}] (n{i}) at ({x}, {y}) {{}};"
            )

    for u, v, w in quiver.edges:
        if u == v:
            snake = ", snake it" if (isinstance(w, tuple) and 2 in w) else ""
            lines.append(
                f"    \\draw{f'[{snake[2:]}]' if snake else ''} (n{u}) "
                f"to[out=45, in=135, loop, min distance=5mm] (n{u});"
            )
        elif isinstance(w, tuple) and 2 in w:
            lines.append(f"    \\draw[snake it] (n{u}) -- (n{v});")
        elif isinstance(w, tuple):
            lines.append(
                f"    \\draw (n{u}) -- node[midway, above] "
                f"{{$\\scriptstyle ({w[0]},{w[1]})$}} (n{v});"
            )
        elif w == 1:
            lines.append(f"    \\draw (n{u}) -- (n{v});")
        else:
            lines.append(
                f"    \\draw (n{u}) -- node[midway, above] {{${w}$}} (n{v});"
            )

    lines.append(r"\end{tikzpicture}")
    tikz_code = "\n".join(lines)
    if include_preamble:
        tikz_code = tikz_preamble() + "\n\n" + tikz_code

    if filename is not None:
        with open(filename, "w", encoding="utf-8") as fh:
            fh.write(tikz_code + "\n")

    return tikz_code


def to_tikz(
    quiver: Any,
    include_preamble: bool = False,
    baseline: str = "0",
    font: str = r"\footnotesize",
    style: str = "hanany-witten",
    scale: float = 1.5,
    show_excess: bool = False,
    filename: str | None = None,
) -> str:
    r"""Export a Quiver object to a LaTeX TikZ `tikzpicture` code block.

    Args:
        quiver (Quiver): The quiver to export.
        include_preamble (bool): If True, prepend the standard LaTeX package
            and `\tikzset` definitions. Defaults to False.
        baseline (str): TikZ baseline option. Defaults to `"0"`.
        font (str): TikZ font command. Defaults to `r"\footnotesize"`.
        style (str): Visual style preset. Defaults to `"hanany-witten"`.
        scale (float): Coordinate spacing in centimeters. Defaults to `1.5`.
        show_excess (bool): If True, annotate gauge nodes with excess numbers.
            Defaults to False.
        filename (str | None): Optional file path to save the `.tex` output.
            Defaults to None.

    Returns:
        str: Complete TikZ `tikzpicture` source string.
    """
    return _export_quiver_tikz(
        quiver,
        include_preamble=include_preamble,
        baseline=baseline,
        font=font,
        style=style,
        scale=scale,
        show_excess=show_excess,
        filename=filename,
    )


__all__ = [
    "dual_partition",
    "sort_algebra_labels",
    "symbols",
    "tikz_preamble",
    "to_tikz",
    "var",
]
