"""Symbolic, DSL parsing, color/TikZ export, and warning utilities.

Provides SymPy variable constructors (`symbols`, `var`), Cartan algebra label
sorting (`sort_algebra_labels`) and partition transposition (`dual_partition`),
quiver string DSL parsing and ASCII/HTML/LaTeX/TikZ formatters (`to_tikz`,
`tikz_preamble`), `xcolor`/RGB color normalization, and `MqtoolsWarning`
diagnostic controls (`set_warnings`, `mute_warnings`).
"""

import ast
import contextvars
import html
import math
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.colors as mcolors
import networkx as nx
import numpy as np
import sympy as sp


def symbols(
    names: str | Sequence[str],
    positive: bool | None = None,
    **assumptions: Any,
) -> Any:
    """Constructs SymPy symbolic variables for grading and fugacities.

    Variables are instantiated with `positive=True` by default to match the
    positivity convention used for topological and flavor fugacities
    z_i, x_i in R_{>0} across Hilbert series and Weyl character evaluations.

    Args:
        names (str | Sequence[str]): Space- or comma-delimited symbol names,
            range specifications (e.g. `"z0:3"`), or a sequence of strings.
        positive (bool | None, optional): If True or None, assigns
            `positive=True` unless conflicting sign or domain assumptions are
            specified in `assumptions`. If False, omits the positivity
            constraint. Defaults to None.
        assumptions (Any): Keyword assumptions forwarded to `sympy.symbols`.

    Returns:
        sp.Symbol | tuple[sp.Symbol, ...] | list[sp.Symbol]: The instantiated
            SymPy symbol or collection of symbols.
    """
    eff_assumptions = dict(assumptions)
    hard_conflicts = ("negative", "nonpositive", "zero", "imaginary")
    soft_conflicts = (
        *hard_conflicts,
        "nonnegative",
        "complex",
        "real",
        "extended_real",
        "even",
    )
    if positive is None:
        if not any(eff_assumptions.get(k) is True for k in soft_conflicts):
            eff_assumptions.setdefault("positive", True)
    elif positive and not any(
        eff_assumptions.get(k) is True for k in hard_conflicts
    ):
        eff_assumptions.setdefault("positive", True)
    return sp.symbols(names, **eff_assumptions)


def var(
    names: str | Sequence[str],
    positive: bool | None = None,
    **assumptions: Any,
) -> Any:
    """Constructs SymPy symbolic variables (alias for `symbols`).

    Instantiates symbolic grading variables or fugacities with `positive=True`
    by default without mutating the caller's global namespace.

    Args:
        names (str | Sequence[str]): Space- or comma-delimited symbol names,
            range specifications, or a sequence of strings.
        positive (bool | None, optional): If True or None, assigns
            `positive=True` unless conflicting domain assumptions are given.
            Defaults to None.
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
    finite labels precede untwisted affine `^(1)` and twisted affine `^(2)`,
    `^(3)` labels, and lower numerical ranks precede higher numerical ranks
    (e.g. `A2^(1)` before `A10^(1)`).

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
            `(series_priority, affine_order, rank_num, label)`.
        """
        s = label.strip()
        aff_match = re.search(r"\^\((\d+)\)", s)
        aff_order = int(aff_match.group(1)) if aff_match else 0
        prefix = s[: aff_match.start()] if aff_match else s
        match = re.match(r"^([A-Ga-g])(?:_?(\d+)|\b)", prefix)
        if match:
            alg = match.group(1).upper()
            p = priority[alg]
            rank_num = int(match.group(2)) if match.group(2) else 0
            return (p, aff_order, rank_num, s)
        num_match = re.search(r"(\d+)", prefix)
        rank_num = int(num_match.group(1)) if num_match else 0
        return (10, aff_order, rank_num, s)

    return sorted(labels, key=get_key)


def dual_partition(partition: Sequence[int]) -> list[int]:
    """Computes the transpose partition lambda^T of a partition lambda.

    For a non-increasing partition lambda = [lambda_1, ..., lambda_k] with
    lambda_1 >= ... >= lambda_k > 0, the dual partition
    lambda^T = [lambda_1^T, ..., lambda_{lambda_1}^T] has parts
    lambda_j^T = |{i | lambda_i >= j}| for 1 <= j <= lambda_1.

    Args:
        partition (Sequence[int]): Input integer partition lambda. Zero parts
            are ignored and non-zero parts are sorted in descending order
            before transposition.

    Returns:
        list[int]: The transpose partition lambda^T in non-increasing order.

    Raises:
        TypeError: If `partition` is not a sequence of non-boolean integers.
        ValueError: If any part in `partition` is negative (`< 0`).
    """
    if isinstance(partition, (str, bytes)) or not isinstance(
        partition, Sequence
    ):
        raise TypeError(
            "partition must be a sequence of non-negative integers, "
            f"got {type(partition).__name__}."
        )
    cleaned: list[int] = []
    for x in partition:
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
            raise TypeError(
                "partition elements must be integers, "
                f"got {type(x).__name__}: {x!r}."
            )
        xi = int(x)
        if xi < 0:
            raise ValueError(
                f"partition elements must be non-negative (>= 0), got {xi}."
            )
        if xi > 0:
            cleaned.append(xi)
    p = sorted(cleaned, reverse=True)
    if not p:
        return []
    return [sum(1 for x in p if x >= i) for i in range(1, p[0] + 1)]


# Single outer capture group (with all inner groups non-capturing) ensures
# `_EDGE_TOKEN_RE.split` alternates `[node_0, conn_0, node_1, ...]` (stride 2).
_EDGE_TOKEN_RE = re.compile(
    r"(\s*(?:"
    r"<=\d+="
    r"|=\d+=>"
    r"|=(?:\d+x)?\(\s*[+-]?\d+\s*,\s*[+-]?\d+\s*\)"
    r"(?:\s*\+\s*(?:\d+x)?\(\s*[+-]?\d+\s*,\s*[+-]?\d+\s*\))*="
    r"|=\((?:\(\s*\d+\s*,\s*[+-]?\d+\s*,\s*[+-]?\d+\s*\)\s*,?\s*)+\)="
    r"|=\d+="
    r"|~\d+~"
    r"|(?<![qQ])(?<!dec)=+"
    r"|(?<!\bO)(?<!\bPin)(?<!=)(?<!\()(?<!,)-"
    r")\s*)",
    re.IGNORECASE,
)
_LOOP_REP_ALT = (
    r"fund|fundamental|antifund|antifundamental|adj|adjoint|"
    r"asym|antisym|antisymmetric|sym|symmetric|det|determinant"
)
_LOOP_SUFFIX_RE = re.compile(
    rf"@(?P<m1>\d*)"
    rf"(?:(?P<tr>tr|traceless_)(?P<rep_tr>{_LOOP_REP_ALT})"
    rf"|(?P<rep>{_LOOP_REP_ALT}))?"
    rf"(?P<m2>\d*)"
    rf"(?:\(\s*(?:q\s*=\s*(?P<q>[+-]?\d+)"
    rf"|(?P<qm>\d+)\s*,\s*(?P<q0>[+-]?\d+)\s*,\s*(?P<q1>[+-]?\d+))\s*\))?\s*$",
    re.IGNORECASE,
)


_INLINE_FLAVOR_RE = re.compile(
    r"^(?P<main>.+?)\(\s*(?P<flav>\[[^\]]+\](?:\s*\{[^{}]+\})?)\s*\)$"
)
_TOKEN_DEC_RE = re.compile(
    r"\s*\{\s*dec\s*=\s*(?P<dec>[^{}]*?)\s*\}\s*$",
    re.IGNORECASE,
)
_TOKEN_META_RE = re.compile(r"\s*\{(?P<body>[^{}]*)\}\s*$")


def _split_top_level_commas(text: str) -> list[str]:
    """Split `text` on commas outside `(...)`, `[...]`, and `{...}`.

    Args:
        text (str): Input string to split.

    Returns:
        list[str]: Non-empty stripped top-level comma-delimited segments.
    """
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            seg = text[start:idx].strip()
            parts.append(seg)
            start = idx + 1
    tail = text[start:].strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _split_top_level_double_dash(text: str) -> list[str]:
    """Split `text` on `--` outside `(...)`, `[...]`, and `{...}`.

    Args:
        text (str): Hyperedge legs substring.

    Returns:
        list[str]: Stripped leg specification tokens.
    """
    parts: list[str] = []
    depth = 0
    start = 0
    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and text[idx : idx + 2] == "--":
            parts.append(text[start:idx].strip())
            idx += 2
            start = idx
            continue
        idx += 1
    parts.append(text[start:].strip())
    return parts


def _mask_braces_for_edge_split(
    text: str,
) -> tuple[str, dict[str, str]]:
    """Temporarily replace `{...}` blocks so `_EDGE_TOKEN_RE` ignores them.

    Args:
        text (str): Quiver chain or clause string.

    Returns:
        tuple[str, dict[str, str]]: Masked string and placeholder map.
    """
    placeholders: dict[str, str] = {}

    def _repl(match: re.Match[str]) -> str:
        """Replace a brace block with an alphanumeric placeholder.

        Args:
            match (re.Match[str]): Regex match over `{...}`.

        Returns:
            str: Placeholder token.
        """
        key = f"__MQBRACE{len(placeholders)}__"
        placeholders[key] = match.group(0)
        return key

    masked = re.sub(r"\{[^{}]*\}", _repl, text)
    return masked, placeholders


def _unmask_braces(text: str, placeholders: dict[str, str]) -> str:
    """Restore `{...}` placeholders produced by `_mask_braces_for_edge_split`.

    Args:
        text (str): Masked substring.
        placeholders (dict[str, str]): Placeholder restoration dictionary.

    Returns:
        str: Restored substring.
    """
    out = text
    for key, val in placeholders.items():
        if key in out:
            out = out.replace(key, val)
    return out


def _strip_token_meta_suffix(
    text: str,
    raw_token: str,
    *,
    allow_leg_attrs: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Strip trailing `{...}` node/leg metadata blocks from `text`.

    Args:
        text (str): Working token substring.
        raw_token (str): Original full token for error diagnostics.
        allow_leg_attrs (bool, optional): Whether `q=<int>` and `rep=<name>`
            hyperedge leg attributes are permitted. Defaults to `False`.

    Returns:
        tuple[str, dict[str, Any]]: Pair `(stripped_text, meta_dict)` with
        optional keys `"dec"`, `"rebal"`, `"theta"`, `"q"`, and `"rep"`.

    Raises:
        ValueError: If `{...}` contains malformed or conflicting metadata.
    """
    meta: dict[str, Any] = {}
    cur = text
    while True:
        m_meta = _TOKEN_META_RE.search(cur)
        if m_meta is None:
            break
        body = m_meta.group("body").strip()
        if not body:
            raise ValueError(
                f"Empty metadata braces in node token {raw_token!r}."
            )
        for item in _split_top_level_commas(body):
            if not item:
                raise ValueError(
                    f"Empty metadata entry in node token {raw_token!r}."
                )
            low = item.lower()
            if low in ("rebal", "rebalancing"):
                meta["rebal"] = True
                continue
            if "=" not in item:
                raise ValueError(
                    f"Unsupported metadata entry {item!r} in {raw_token!r}."
                )
            k_raw, v_raw = item.split("=", 1)
            k_norm = k_raw.strip().lower()
            v_str = v_raw.strip()
            if k_norm == "dec":
                if not v_str:
                    raise ValueError(
                        f"Empty decoration tag in node token {raw_token!r}."
                    )
                if "dec" in meta and meta["dec"] != v_str:
                    raise ValueError(
                        "Conflicting decoration tags in node token "
                        f"{raw_token!r}."
                    )
                meta["dec"] = v_str
            elif k_norm in ("rebal", "rebalancing"):
                meta["rebal"] = v_str.lower() in ("1", "true", "yes")
            elif k_norm in ("theta", "discrete_theta"):
                if v_str not in ("+", "-"):
                    raise ValueError(
                        f"Invalid discrete theta {v_str!r} in {raw_token!r}."
                    )
                meta["theta"] = v_str
            elif allow_leg_attrs and k_norm in ("q", "charge"):
                meta["q"] = int(v_str)
            elif allow_leg_attrs and k_norm == "rep":
                if not v_str:
                    raise ValueError(
                        f"Empty rep attribute in leg token {raw_token!r}."
                    )
                meta["rep"] = v_str
            else:
                raise ValueError(
                    f"Unsupported metadata key {k_raw.strip()!r} in "
                    f"{raw_token!r}."
                )
        cur = cur[: m_meta.start()].strip()
    return cur, meta


def _strip_token_dec_suffix(
    text: str, raw_token: str
) -> tuple[str, str | None]:
    """Strip an optional trailing `{dec=<tag>}` from `text`.

    Args:
        text (str): Working token substring.
        raw_token (str): Original full token for error diagnostics.

    Returns:
        tuple[str, str | None]: Pair `(stripped_text, decoration_tag)`.

    Raises:
        ValueError: If `{dec=...}` is present with an empty tag.
    """
    stripped, meta = _strip_token_meta_suffix(text, raw_token)
    return stripped, meta.get("dec")


def _apply_node_meta(node: Any, meta: dict[str, Any], raw_token: str) -> None:
    """Apply parsed `{...}` metadata onto a `QuiverNode`.

    Args:
        node (Any): Target `QuiverNode` instance.
        meta (dict[str, Any]): Metadata dictionary from
            `_strip_token_meta_suffix`.
        raw_token (str): Original token string for error diagnostics.

    Raises:
        ValueError: If decoration tags conflict or `theta` is invalid for the
            node algebra.
    """
    token_dec = meta.get("dec")
    if token_dec is not None:
        if node.decoration is not None and node.decoration != token_dec:
            raise ValueError(
                f"Conflicting decoration tags in node token {raw_token!r}."
            )
        node.decoration = token_dec
    if meta.get("rebal"):
        node.is_rebalancing = True
    if "theta" in meta:
        if node.algebra not in ("SO", "O"):
            raise ValueError(
                f"theta={meta['theta']!r} is only valid on orthogonal nodes "
                f"in {raw_token!r}."
            )
        node.discrete_theta = meta["theta"]


def _merge_token_meta(
    acc: dict[str, Any], new_meta: dict[str, Any], raw_token: str
) -> None:
    """Merge `new_meta` into `acc`, raising on conflicting values.

    Args:
        acc (dict[str, Any]): Destination metadata dictionary.
        new_meta (dict[str, Any]): Newly extracted metadata entries.
        raw_token (str): Original token string for error diagnostics.

    Raises:
        ValueError: If decoration tags conflict across suffix positions.
    """
    for k, v in new_meta.items():
        if k == "dec" and "dec" in acc and acc["dec"] != v:
            raise ValueError(
                f"Conflicting decoration tags in node token {raw_token!r}."
            )
        acc[k] = v


def _parse_single_node_token(
    token: str,
) -> tuple[Any, Any, Any | None]:
    """Parse a single node token (with optional `@` loop or inline flavor).

    Args:
        token (str): Node specification token.

    Returns:
        tuple[Any, Any, Any | None]: Tuple
            `(node, self_loop_weight, inline_flavor_node)`.

    Raises:
        ValueError: If `token` cannot be parsed as a valid node
            specification.
    """
    from .core import QuiverNode
    from .physics import _normalize_self_loop_rep

    def _parse_inline_flav(flav_str: str) -> Any:
        """Parse an inline flavor node token with optional `{...}` metadata.

        Args:
            flav_str (str): Inline flavor substring such as `"[U(2)]{rebal}"`.

        Returns:
            QuiverNode: Parsed flavor `QuiverNode`.
        """
        f_base, f_meta = _strip_token_meta_suffix(flav_str.strip(), flav_str)
        f_node = QuiverNode.from_str(f_base)
        _apply_node_meta(f_node, f_meta, flav_str)
        return f_node

    loop_channels: list[Any] = []
    inline_flavor = None
    meta_acc: dict[str, Any] = {}
    cur, outer_meta = _strip_token_meta_suffix(token.strip(), token)
    _merge_token_meta(meta_acc, outer_meta, token)
    m_flav_outer = _INLINE_FLAVOR_RE.match(cur)
    if m_flav_outer and "@" in m_flav_outer.group("main"):
        cur = m_flav_outer.group("main").strip()
        inline_flavor = _parse_inline_flav(m_flav_outer.group("flav"))

    while "@" in cur:
        m = _LOOP_SUFFIX_RE.search(cur)
        if not m:
            raise ValueError(f"Invalid node token {token!r} in quiver string.")
        m1 = m.group("m1") or ""
        m2 = m.group("m2") or ""
        if m1 and m2:
            raise ValueError(f"Invalid node token {token!r} in quiver string.")
        m_str = m1 or m2
        mult = int(m_str) if m_str else 1
        tr_flag = m.group("tr") is not None
        rep_raw = m.group("rep_tr") or m.group("rep")
        if m.group("qm") is not None:
            mult = int(m.group("qm"))
            q_val = int(m.group("q0"))
        elif m.group("q") is not None:
            q_val = int(m.group("q"))
        else:
            q_val = 1
        if q_val == 0:
            raise ValueError(
                "Matter channel charge cannot be 0 (use quiver.free_hypers "
                "for gauge-neutral free hypermultiplets)."
            )
        if rep_raw or tr_flag:
            norm_r = _normalize_self_loop_rep(rep_raw)
            if tr_flag:
                loop_channels.append((mult, q_val, norm_r or "adjoint", True))
            else:
                loop_channels.append((mult, q_val, norm_r))
        elif q_val != 1:
            loop_channels.append((mult, q_val, q_val))
        else:
            loop_channels.append(mult)
        cur = cur[: m.start()].strip()

    loop_channels.reverse()
    core, post_loop_meta = _strip_token_meta_suffix(cur, token)
    _merge_token_meta(meta_acc, post_loop_meta, token)

    if not loop_channels:
        loop_weight: Any = 0
    elif len(loop_channels) == 1:
        loop_weight = loop_channels[0]
    else:
        loop_weight = tuple(
            (ch, 1, 1) if isinstance(ch, int) else ch for ch in loop_channels
        )

    if inline_flavor is None:
        m_flav = _INLINE_FLAVOR_RE.match(core)
        if m_flav:
            core = m_flav.group("main").strip()
            inline_flavor = _parse_inline_flav(m_flav.group("flav"))

    core, pre_flav_meta = _strip_token_meta_suffix(core, token)
    _merge_token_meta(meta_acc, pre_flav_meta, token)

    if core.startswith("(") and core.endswith(")"):
        inner = core[1:-1].strip()
        node = QuiverNode.from_str(inner)
        node.is_flavor = False
    else:
        node = QuiverNode.from_str(core)

    _apply_node_meta(node, meta_acc, token)

    return node, loop_weight, inline_flavor


def _parse_edge_connector(conn: str) -> Any:
    """Parse an edge connector string into a weight or charge tuple.

    Args:
        conn (str): Edge connector string.

    Returns:
        Any: Edge multiplicity or directed charge tuple.

    Raises:
        ValueError: If `conn` is not a supported edge connector.
    """
    c = conn.strip()
    if c == "-":
        return 1
    m_left = re.match(r"^<=(\d+)=$", c)
    if m_left:
        return (1, 1, int(m_left.group(1)))
    m_right = re.match(r"^=(\d+)=>$", c)
    if m_right:
        return (1, int(m_right.group(1)), 1)
    m_pair = re.match(
        r"^=(?:(\d+)x)?\(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)=$",
        c,
        re.IGNORECASE,
    )
    if m_pair:
        mult_e = int(m_pair.group(1)) if m_pair.group(1) else 1
        return (mult_e, int(m_pair.group(2)), int(m_pair.group(3)))
    m_plus = re.match(
        r"^=((?:(?:\d+x)?\(\s*[+-]?\d+\s*,\s*[+-]?\d+\s*\)"
        r"(?:\s*\+\s*(?:\d+x)?\(\s*[+-]?\d+\s*,\s*[+-]?\d+\s*\))+))=$",
        c,
        re.IGNORECASE,
    )
    if m_plus:
        ch_matches = re.findall(
            r"(?:(\d+)x)?\(\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)",
            m_plus.group(1),
            re.IGNORECASE,
        )
        return tuple(
            (int(m_s) if m_s else 1, int(q0_s), int(q1_s))
            for m_s, q0_s, q1_s in ch_matches
        )
    m_multi = re.match(
        r"^=\(((?:\(\s*\d+\s*,\s*[+-]?\d+\s*,\s*[+-]?\d+\s*\)\s*,?\s*)+)\)=$",
        c,
    )
    if m_multi:
        triples = re.findall(
            r"\(\s*(\d+)\s*,\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*\)",
            m_multi.group(1),
        )
        return tuple((int(a), int(b), int(d)) for a, b, d in triples)
    if c.startswith("=") and c.endswith("=") and c[1:-1].isdigit():
        return int(c[1:-1])
    if c in ("=", "=="):
        return 2
    if set(c) == {"="}:
        return len(c)
    if c.startswith("~") and c.endswith("~") and c[1:-1].isdigit():
        return (int(c[1:-1]), 1)
    raise ValueError(f"Unsupported edge connector {conn!r} in quiver string.")


def _append_loop_edge_if_nonzero(
    edges: list[Any], node_id: int, loop_w: Any
) -> None:
    """Append a self-loop `(node_id, node_id, loop_w)` when `loop_w` is active.

    Args:
        edges (list[Any]): Mutable edge list being assembled.
        node_id (int): Host vertex index.
        loop_w (Any): Parsed self-loop weight from `_parse_single_node_token`.
    """
    if isinstance(loop_w, tuple) and len(loop_w) > 0:
        if isinstance(loop_w[0], tuple) or loop_w[0] > 0:
            edges.append((node_id, node_id, loop_w))
    elif isinstance(loop_w, int) and loop_w > 0:
        edges.append((node_id, node_id, loop_w))


def _parse_indexed_quiver_clauses(
    clauses: list[str], spec: str
) -> tuple[list[Any], list[Any]]:
    """Parse indexed comma-separated quiver clauses into `(nodes, edges)`.

    Supports binary/chain clauses `0:(2) - 1:(1)`, standalone vertices
    `2:(1)@2`, and hyperedges `hyperedge[full, x1, ...](0:(2) -- 1:(2) ...)`.

    Args:
        clauses (list[str]): Top-level comma-split clause strings.
        spec (str): Full input quiver specification for error messages.

    Returns:
        tuple[list[Any], list[Any]]: Contiguous node list `0 .. max_id` and
        parsed edge / hyperedge list.

    Raises:
        ValueError: If any clause is empty, malformed, defines conflicting
            node attributes for the same vertex index, or leaves gaps in
            `0 .. max_id`.
    """
    from .analysis import _canonical_quiver_node_key
    from .core import _canonicalize_hyperedge_rep

    nodes_by_id: dict[int, Any] = {}
    edges: list[Any] = []
    inline_flavors: list[tuple[int, Any]] = []

    def _register_indexed_token(raw_tok: str) -> int:
        """Parse `<id>:<node_token>` and register its vertex and self-loop.

        Args:
            raw_tok (str): Indexed node token string.

        Returns:
            int: Parsed non-negative integer vertex ID.

        Raises:
            ValueError: If `raw_tok` lacks an `<id>:` prefix or conflicts with
                a previously registered vertex at the same index.
        """
        m_idx = re.match(r"^\s*(\d+)\s*:\s*(.+?)\s*$", raw_tok)
        if not m_idx:
            raise ValueError(
                f"Expected indexed node token '<id>:<node>' in {spec!r}, "
                f"got {raw_tok!r}."
            )
        nid = int(m_idx.group(1))
        node_body = m_idx.group(2)
        node, loop_w, flav_node = _parse_single_node_token(node_body)
        if nid in nodes_by_id:
            prev_key = _canonical_quiver_node_key(
                nodes_by_id[nid],
                include_rebalancing=True,
                include_decoration=True,
            )
            new_key = _canonical_quiver_node_key(
                node,
                include_rebalancing=True,
                include_decoration=True,
            )
            if prev_key != new_key:
                raise ValueError(
                    f"Conflicting definitions for vertex {nid} in {spec!r}: "
                    f"{nodes_by_id[nid]!r} vs {node!r}."
                )
        else:
            nodes_by_id[nid] = node
        _append_loop_edge_if_nonzero(edges, nid, loop_w)
        if flav_node is not None:
            inline_flavors.append((nid, flav_node))
        return nid

    he_re = re.compile(
        r"^hyperedge\s*\[(?P<hdr>[^\]]*)\]\s*\((?P<legs>.*)\)\s*$",
        re.IGNORECASE,
    )

    for clause in clauses:
        if not clause:
            raise ValueError(
                f"Empty comma-delimited clause in quiver string {spec!r}."
            )
        m_he = he_re.match(clause)
        if m_he:
            hdr_str = m_he.group("hdr").strip()
            legs_str = m_he.group("legs").strip()
            matter = "full"
            mult = 1
            hdr_charges: list[int] | None = None
            hdr_reps: list[str] | None = None
            if hdr_str:
                for h_tok in _split_top_level_commas(hdr_str):
                    if not h_tok:
                        continue
                    low_h = h_tok.lower()
                    if low_h in ("full", "half"):
                        matter = low_h
                    elif re.fullmatch(r"x\s*\d+", low_h):
                        mult = int(low_h[1:].strip())
                    elif "=" in h_tok:
                        hk, hv = h_tok.split("=", 1)
                        hk_l = hk.strip().lower()
                        hv_s = hv.strip()
                        if hk_l in ("mult", "multiplicity"):
                            mult = int(hv_s)
                        elif hk_l == "matter" and hv_s.lower() in (
                            "full",
                            "half",
                        ):
                            matter = hv_s.lower()
                        elif hk_l == "charges":
                            if not (
                                hv_s.startswith("(") and hv_s.endswith(")")
                            ):
                                raise ValueError(
                                    f"Malformed hyperedge charges {hv_s!r} "
                                    f"in {spec!r}."
                                )
                            hdr_charges = [
                                int(x.strip())
                                for x in hv_s[1:-1].split(",")
                                if x.strip()
                            ]
                        elif hk_l == "reps":
                            if not (
                                hv_s.startswith("(") and hv_s.endswith(")")
                            ):
                                raise ValueError(
                                    f"Malformed hyperedge reps {hv_s!r} "
                                    f"in {spec!r}."
                                )
                            hdr_reps = [
                                _canonicalize_hyperedge_rep(x.strip())
                                for x in hv_s[1:-1].split(",")
                                if x.strip()
                            ]
                        else:
                            raise ValueError(
                                f"Unsupported hyperedge option {h_tok!r} "
                                f"in {spec!r}."
                            )
                    else:
                        raise ValueError(
                            f"Unsupported hyperedge header token {h_tok!r} "
                            f"in {spec!r}."
                        )

            raw_legs = _split_top_level_double_dash(legs_str)
            if len(raw_legs) < 2 or any(not lg for lg in raw_legs):
                raise ValueError(
                    f"Hyperedge requires >= 2 valid legs in {clause!r}."
                )
            leg_nodes: list[int] = []
            leg_charges: list[int] = []
            leg_reps: list[str] = []
            has_leg_q = False
            has_leg_r = False
            for lg in raw_legs:
                lg_stripped, lg_meta = _strip_token_meta_suffix(
                    lg, lg, allow_leg_attrs=True
                )
                node_meta_items: list[str] = []
                if "dec" in lg_meta:
                    node_meta_items.append(f"dec={lg_meta['dec']}")
                if lg_meta.get("rebal"):
                    node_meta_items.append("rebal")
                if "theta" in lg_meta:
                    node_meta_items.append(f"theta={lg_meta['theta']}")
                rebuilt = (
                    f"{lg_stripped}{{{','.join(node_meta_items)}}}"
                    if node_meta_items
                    else lg_stripped
                )
                u_leg = _register_indexed_token(rebuilt)
                leg_nodes.append(u_leg)
                if "q" in lg_meta:
                    has_leg_q = True
                if "rep" in lg_meta:
                    has_leg_r = True
                leg_charges.append(int(lg_meta.get("q", 1)))
                leg_reps.append(
                    _canonicalize_hyperedge_rep(
                        lg_meta.get("rep", "fundamental")
                    )
                )

            final_q = (
                tuple(hdr_charges)
                if hdr_charges is not None
                else tuple(leg_charges if has_leg_q else [1] * len(leg_nodes))
            )
            final_r = (
                tuple(hdr_reps)
                if hdr_reps is not None
                else tuple(
                    leg_reps
                    if has_leg_r
                    else ["fundamental"] * len(leg_nodes)
                )
            )
            if len(final_q) != len(leg_nodes) or len(final_r) != len(
                leg_nodes
            ):
                raise ValueError(
                    f"Hyperedge charges/reps length mismatch in {clause!r}."
                )
            edges.append(
                (tuple(leg_nodes), mult, final_q, matter, final_r)
            )
            continue

        masked_c, brace_map = _mask_braces_for_edge_split(clause)
        parts = _EDGE_TOKEN_RE.split(masked_c)
        chain_ids: list[int] = []
        chain_weights: list[Any] = []
        idx = 0
        while idx < len(parts):
            node_tok = _unmask_braces(parts[idx], brace_map)
            if not node_tok or not node_tok.strip():
                raise ValueError(
                    f"Empty node token in clause {clause!r} of {spec!r}."
                )
            uid = _register_indexed_token(node_tok)
            chain_ids.append(uid)
            if idx + 1 < len(parts):
                conn_tok = _unmask_braces(parts[idx + 1], brace_map)
                chain_weights.append(_parse_edge_connector(conn_tok))
            idx += 2
        for pos, w in enumerate(chain_weights):
            edges.append((chain_ids[pos], chain_ids[pos + 1], w))

    if not nodes_by_id:
        raise ValueError(f"No vertices parsed from quiver string {spec!r}.")
    max_id = max(nodes_by_id)
    missing = [i for i in range(max_id + 1) if i not in nodes_by_id]
    if missing:
        raise ValueError(
            f"Indexed quiver string {spec!r} is missing vertex indices "
            f"{missing}."
        )
    nodes = [nodes_by_id[i] for i in range(max_id + 1)]
    for parent_id, flav_node in inline_flavors:
        flav_id = len(nodes)
        nodes.append(flav_node)
        edges.append((parent_id, flav_id, 1))
    return nodes, edges


_FREE_CLAUSE_HEAD_RE = re.compile(
    r"^(?P<cnt>\d+)\s+"
    r"(?:"
    r"(?P<tw>"
    r"twisted_free(?:\s+hypers?)?"
    r"|free_twisted(?:\s+hypers?)?"
    r"|free\s+twisted(?:\s+hypers?)?"
    r"|twisted\s+free(?:\s+hypers?)?"
    r")"
    r"|(?P<fh>free(?:\s+hypers?)?)"
    r")(?=\s|$|/|\{)",
    re.IGNORECASE,
)


def _format_free_sector_quotient(quotient: Any) -> str:
    """Format a normalized free-sector quotient as an ASCII suffix.

    Args:
        quotient (Any): Normalized quotient (`None`, `int`, `tuple[int, ...]`,
            or `{"orders": ..., "charges": ...}`).

    Returns:
        str: Formatted suffix string (empty when `quotient is None`).
    """
    if quotient is None:
        return ""
    if isinstance(quotient, int):
        return f" / Z{quotient}"
    if isinstance(quotient, tuple):
        if len(quotient) == 1:
            return f" / (Z{quotient[0]})"
        inner_z = " x ".join(f"Z{k}" for k in quotient)
        return f" / ({inner_z})"
    if isinstance(quotient, Mapping):
        ord_s = ",".join(str(int(k)) for k in quotient["orders"])
        chg_s = ",".join(
            "(" + ",".join(str(int(q)) for q in row) + ")"
            for row in quotient["charges"]
        )
        return f" {{quot=orders:({ord_s});charges:({chg_s})}}"
    return ""


def _parse_free_sector_quotient_tail(
    tail: str, n_hypers: int, spec: str
) -> Any:
    """Parse an optional quotient suffix on a free-hypermultiplet clause.

    Args:
        tail (str): Stripped suffix following the free-sector keyword.
        n_hypers (int): Parsed hypermultiplet count on this clause.
        spec (str): Full input quiver string for error reporting.

    Returns:
        int | tuple[int, ...] | dict[str, Any] | None: Canonical normalized
        quotient value.

    Raises:
        ValueError: If `tail` is malformed or fails quotient validation.
    """
    from .core import _normalize_free_sector_quotient

    t_clean = tail.strip()
    if not t_clean:
        return None

    m_brace = re.fullmatch(
        r"\{\s*quot\s*=\s*(?P<body>.*)\s*\}",
        t_clean,
        re.IGNORECASE,
    )
    if m_brace is not None:
        body = m_brace.group("body").strip()
        m_oc = re.fullmatch(
            r"orders\s*:\s*\((?P<ords>[^()]*)\)\s*;\s*"
            r"charges\s*:\s*\((?P<chgs>.*)\)",
            body,
            re.IGNORECASE,
        )
        if m_oc is not None:
            ords_raw = m_oc.group("ords").strip()
            chgs_raw = m_oc.group("chgs").strip()
            try:
                orders = [
                    int(x.strip())
                    for x in ords_raw.split(",")
                    if x.strip()
                ]
            except ValueError as exc:
                raise ValueError(
                    f"Malformed orders in free-sector quotient {t_clean!r} "
                    f"of {spec!r}."
                ) from exc
            if chgs_raw:
                rem_chk = re.sub(r"\([^()]*\)", "", chgs_raw)
                if rem_chk.replace(",", "").strip():
                    raise ValueError(
                        f"Malformed charges in free-sector quotient "
                        f"{t_clean!r} of {spec!r}."
                    )
                row_strs = re.findall(r"\(([^()]*)\)", chgs_raw)
                try:
                    charges = [
                        [
                            int(x.strip())
                            for x in r_s.split(",")
                            if x.strip()
                        ]
                        for r_s in row_strs
                    ]
                except ValueError as exc:
                    raise ValueError(
                        f"Malformed charge integer in free-sector quotient "
                        f"{t_clean!r} of {spec!r}."
                    ) from exc
            else:
                charges = []
            try:
                return _normalize_free_sector_quotient(
                    {"orders": orders, "charges": charges},
                    n_hypers=n_hypers,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(str(exc)) from exc

        try:
            lit_val = ast.literal_eval(body)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(
                f"Malformed {{quot=...}} free-sector suffix {t_clean!r} "
                f"in {spec!r}."
            ) from exc
        try:
            return _normalize_free_sector_quotient(lit_val, n_hypers=n_hypers)
        except (TypeError, ValueError) as exc:
            raise ValueError(str(exc)) from exc

    if not t_clean.startswith("/"):
        raise ValueError(
            f"Malformed free-sector quotient suffix {t_clean!r} in {spec!r}."
        )
    rhs = t_clean[1:].strip()
    is_paren = rhs.startswith("(") and rhs.endswith(")")
    inner = rhs[1:-1].strip() if is_paren else rhs
    if not inner:
        raise ValueError(
            f"Empty free-sector quotient suffix {t_clean!r} in {spec!r}."
        )
    parts_z = re.split(r"\s*(?:x|\*|\u00d7)\s*", inner, flags=re.IGNORECASE)
    z_ords: list[int] = []
    for p_z in parts_z:
        m_z = re.fullmatch(r"[Zz]_?([+-]?\d+)", p_z.strip())
        if m_z is None:
            raise ValueError(
                f"Invalid cyclic factor {p_z!r} in free-sector quotient "
                f"{t_clean!r} of {spec!r}."
            )
        z_ords.append(int(m_z.group(1)))

    raw_q: Any = z_ords if (is_paren or len(z_ords) >= 2) else z_ords[0]
    try:
        return _normalize_free_sector_quotient(raw_q, n_hypers=n_hypers)
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc


def _try_parse_free_clause(
    clause_text: str, spec: str
) -> tuple[bool, int, Any] | None:
    """Parse `clause_text` if it begins with a free-hypermultiplet header.

    Args:
        clause_text (str): Candidate free-sector clause without leading `+`.
        spec (str): Full input quiver string for error diagnostics.

    Returns:
        tuple[bool, int, Any] | None: `(is_twisted, count, quotient)` if
        `clause_text` starts with a free-sector header, else `None`.
    """
    m_head = _FREE_CLAUSE_HEAD_RE.match(clause_text.strip())
    if m_head is None:
        return None
    cnt = int(m_head.group("cnt"))
    is_twisted = m_head.group("tw") is not None
    tail = clause_text.strip()[m_head.end() :]
    quot = _parse_free_sector_quotient_tail(tail, cnt, spec)
    return is_twisted, cnt, quot


def _find_rightmost_top_level_plus(text: str) -> int | None:
    """Locate the rightmost top-level `+` outside `()`, `[]`, and `{}`.

    Args:
        text (str): Working quiver diagram line.

    Returns:
        int | None: Character index of the rightmost top-level `+`, or `None`.
    """
    depth = 0
    last_plus: int | None = None
    for idx, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == "+":
            prev_c = text[idx - 1] if idx > 0 else " "
            if prev_c.isspace() or idx == 0:
                last_plus = idx
    return last_plus


def _parse_quiver_string_with_free_sectors(
    spec: str,
) -> tuple[list[Any], list[Any], int, int, Any, Any]:
    """Parse a quiver string into nodes, edges, and dual free sectors.

    Args:
        spec (str): Linear or indexed quiver string (including `str(q)`).

    Returns:
        tuple[list[Any], list[Any], int, int, Any, Any]: Tuple
        `(nodes, edges, free_hypers, free_twisted_hypers,
        free_hypers_quotient, free_twisted_hypers_quotient)`.

    Raises:
        ValueError: If `spec` is empty or contains malformed tokens.
    """
    raw_lines = [ln.strip() for ln in spec.strip().splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError(f"Empty quiver string {spec!r}.")
    first_line = raw_lines[0]
    for extra in raw_lines[1:]:
        if not (extra.startswith("dim_CB") or extra.startswith("excess:")):
            raise ValueError(
                f"Unexpected extra line {extra!r} in quiver string {spec!r}."
            )
    if first_line == "Empty Quiver":
        return [], [], 0, 0, None, None

    parsed_free_clauses: list[tuple[bool, int, Any]] = []
    while first_line:
        plus_pos = _find_rightmost_top_level_plus(first_line)
        if plus_pos is None:
            break
        rhs = first_line[plus_pos + 1 :].strip()
        parsed_rhs = _try_parse_free_clause(rhs, spec)
        if parsed_rhs is None:
            break
        parsed_free_clauses.append(parsed_rhs)
        first_line = first_line[:plus_pos].strip()

    if first_line:
        parsed_whole = _try_parse_free_clause(first_line, spec)
        if parsed_whole is not None:
            parsed_free_clauses.append(parsed_whole)
            first_line = ""

    parsed_free_clauses.reverse()
    free_hypers = 0
    free_twisted_hypers = 0
    fh_quot: Any = None
    fth_quot: Any = None
    seen_fh_clause = False
    seen_fth_clause = False
    for is_tw, cnt, quot in parsed_free_clauses:
        if is_tw:
            if seen_fth_clause and (fth_quot is not None or quot is not None):
                raise ValueError(
                    "Duplicate quotiented twisted-free hypermultiplet "
                    f"clauses in {spec!r}."
                )
            seen_fth_clause = True
            free_twisted_hypers += cnt
            if quot is not None:
                fth_quot = quot
        else:
            if seen_fh_clause and (fh_quot is not None or quot is not None):
                raise ValueError(
                    "Duplicate quotiented free hypermultiplet clauses in "
                    f"{spec!r}."
                )
            seen_fh_clause = True
            free_hypers += cnt
            if quot is not None:
                fh_quot = quot

    if not first_line:
        return (
            [],
            [],
            free_hypers,
            free_twisted_hypers,
            fh_quot,
            fth_quot,
        )

    clauses = _split_top_level_commas(first_line)
    is_indexed = len(clauses) > 1 or bool(
        clauses
        and re.match(
            r"^(?:hyperedge\s*\[|\d+\s*:)", clauses[0], re.IGNORECASE
        )
    )
    if is_indexed:
        nodes_idx, edges_idx = _parse_indexed_quiver_clauses(clauses, spec)
        return (
            nodes_idx,
            edges_idx,
            free_hypers,
            free_twisted_hypers,
            fh_quot,
            fth_quot,
        )

    masked_line, brace_map = _mask_braces_for_edge_split(first_line)
    parts = _EDGE_TOKEN_RE.split(masked_line)
    nodes: list[Any] = []
    edges: list[Any] = []
    inline_flavors: list[tuple[int, Any]] = []
    chain_ids: list[int] = []
    chain_weights: list[Any] = []

    idx = 0
    while idx < len(parts):
        node_tok = _unmask_braces(parts[idx], brace_map)
        if not node_tok or not node_tok.strip():
            raise ValueError(f"Empty node token in quiver string {spec!r}.")
        node, loop_w, flav_node = _parse_single_node_token(node_tok)
        cur_node_id = len(nodes)
        nodes.append(node)
        chain_ids.append(cur_node_id)
        _append_loop_edge_if_nonzero(edges, cur_node_id, loop_w)
        if flav_node is not None:
            inline_flavors.append((cur_node_id, flav_node))

        if idx + 1 < len(parts):
            conn_tok = _unmask_braces(parts[idx + 1], brace_map)
            w = _parse_edge_connector(conn_tok)
            chain_weights.append(w)
        idx += 2

    for pos, w in enumerate(chain_weights):
        edges.append((chain_ids[pos], chain_ids[pos + 1], w))

    for parent_id, flav_node in inline_flavors:
        flav_id = len(nodes)
        nodes.append(flav_node)
        edges.append((parent_id, flav_id, 1))

    return (
        nodes,
        edges,
        free_hypers,
        free_twisted_hypers,
        fh_quot,
        fth_quot,
    )


def _parse_quiver_string_full(
    spec: str,
) -> tuple[list[Any], list[tuple[int, int, Any]], int]:
    """Parse a quiver string (including `str(q)` output) into nodes and edges.

    Args:
        spec (str): Quiver string specification.

    Returns:
        tuple[list[Any], list[tuple[int, int, Any]], int]: Parsed node list,
        weighted edge/hyperedge list, and decoupled `free_hypers` count.

    Raises:
        ValueError: If `spec` contains an empty or malformed node or edge
            token.
    """
    nodes, edges, free_hypers, _, _, _ = _parse_quiver_string_with_free_sectors(
        spec
    )
    return nodes, edges, free_hypers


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
    nodes, edges, _ = _parse_quiver_string_full(spec)
    return nodes, edges


def _format_edge_ascii(weight: Any) -> str:
    """Format an edge weight as an ASCII connector.

    Args:
        weight (Any): Integer multiplicity or charge tuple.

    Returns:
        str: ASCII edge connector string.
    """
    if isinstance(weight, tuple):
        if len(weight) > 0 and all(
            isinstance(ch, (tuple, list)) for ch in weight
        ):
            inner = ",".join(str(tuple(ch)) for ch in weight)
            return f" =({inner})= "
        if len(weight) == 3:
            mult, q0, q1 = weight
            if (q0, q1) == (1, 1):
                weight = mult
            elif mult == 1:
                return f" =({q0},{q1})= "
            else:
                return f" ={mult}x({q0},{q1})= "
        else:
            if weight[1] == 1:
                return f"~{weight[0]}~"
            return f" =({weight[0]},{weight[1]})= "
    if weight == 1:
        return " - "
    if weight == 2:
        return " = "
    if weight == 3:
        return " === "
    return f" ={weight}= "


def _format_single_loop_suffix(
    mult: int,
    q_s: int,
    rep_s: str | None,
    tr_s: bool,
) -> str:
    """Format a single unpacked self-loop channel as an `@` ASCII suffix.

    Args:
        mult (int): Channel multiplicity.
        q_s (int): Integer charge of the channel.
        rep_s (str | None): Canonical representation name or `None`.
        tr_s (bool): Whether the channel is traceless.

    Returns:
        str: Concise `@...` suffix string (empty if `mult <= 0`).
    """
    if mult <= 0:
        return ""
    if rep_s is None and not tr_s:
        if q_s == 1:
            return "@" if mult == 1 else f"@{mult}"
        return f"@(q={q_s})" if mult == 1 else f"@{mult}(q={q_s})"
    short_rep = {
        "fundamental": "fund",
        "antifundamental": "antifund",
        "adjoint": "adj",
        "antisymmetric": "asym",
        "symmetric": "sym",
        "determinant": "det",
    }.get(rep_s or "adjoint", rep_s or "adj")
    if tr_s:
        short_rep = f"tr{short_rep}"
    m_prefix = str(mult) if mult > 1 else ""
    q_suffix = f"(q={q_s})" if q_s != 1 else ""
    return f"@{m_prefix}{short_rep}{q_suffix}"


def _format_node_ascii(
    node: Any,
    self_loop: Any = 0,
    *,
    indexed: bool = False,
    include_rebalancing: bool = False,
) -> str:
    """Format a QuiverNode for ASCII quiver display.

    Args:
        node (Any): `QuiverNode` instance.
        self_loop (Any, optional): Adjoint self-loop multiplicity or charge
            tuple on the node. Defaults to 0.
        indexed (bool, optional): Whether the token follows an `<id>:` vertex
            prefix (using `node.label` such as `U(1)` instead of `(1)`).
            Defaults to `False`.
        include_rebalancing (bool, optional): Whether to include a `rebal`
            metadata tag when `node.is_rebalancing` is `True`. Defaults to
            `False`.

    Returns:
        str: ASCII node token string.
    """
    dec = getattr(node, "decoration", None)
    meta_parts: list[str] = []
    if dec is not None:
        meta_parts.append(f"dec={dec}")
    if include_rebalancing and getattr(node, "is_rebalancing", False):
        meta_parts.append("rebal")
    if getattr(node, "discrete_theta", None) in (
        "-",
        "1",
        "pi",
        1,
        True,
    ) and getattr(node, "global_form", None) not in ("O-", "Pin-"):
        meta_parts.append("theta=-")
    meta_str = f"{{{','.join(meta_parts)}}}" if meta_parts else ""
    if node.is_flavor or indexed:
        base = f"{node.label}{meta_str}"
    else:
        core_lbl = (
            f"({node.N})"
            if (
                node.algebra == "U"
                and getattr(node, "global_form", None) is None
            )
            else f"({node.label})"
        )
        base = f"{core_lbl}{meta_str}"
    if not self_loop:
        return base
    from .physics import _unpack_self_loop_channels

    channels = _unpack_self_loop_channels(
        self_loop, getattr(node, "algebra", None)
    )
    suffixes = "".join(
        _format_single_loop_suffix(m_c, q_c, r_c, tr_c)
        for m_c, q_c, r_c, tr_c in channels
    )
    return f"{base}{suffixes}"


def _format_quiver_repr(quiver: Any) -> str:
    """Build a single-line summary representation for a Quiver.

    Args:
        quiver (Any): `Quiver` instance.

    Returns:
        str: Single-line representation string.
    """
    if hasattr(quiver, "to_packed_quiver"):
        quiver = quiver.to_packed_quiver()

    node_ids = sorted(quiver.graph.nodes())
    node_str = ", ".join(
        f"{i}:{quiver.graph.nodes[i]['data'].decorated_label}"
        for i in node_ids
    )
    edge_tokens: list[str] = []
    for edge in quiver.edges:
        if isinstance(edge[0], (tuple, list)):
            nodes_tup, mult, _charges, matter, _reps = edge
            he_str = "-".join(str(u) for u in nodes_tup)
            edge_tokens.append(
                f"({he_str})" if mult == 1 else f"({he_str})(x{mult},{matter})"
            )
        else:
            u, v, w = edge
            edge_tokens.append(f"{u}-{v}" if w == 1 else f"{u}-{v}({w})")
    edges_str = ", ".join(edge_tokens)
    fh = int(getattr(quiver, "free_hypers", 0))
    fth = int(getattr(quiver, "free_twisted_hypers", 0))
    fh_q = getattr(quiver, "free_hypers_quotient", None)
    fth_q = getattr(quiver, "free_twisted_hypers_quotient", None)
    extra_tails: list[str] = []
    if fh > 0:
        extra_tails.append(f"free_hypers={fh}")
    if fh_q is not None:
        extra_tails.append(f"free_hypers_quotient={fh_q!r}")
    if fth > 0:
        extra_tails.append(f"free_twisted_hypers={fth}")
    if fth_q is not None:
        extra_tails.append(f"free_twisted_hypers_quotient={fth_q!r}")
    if not hasattr(quiver, "dim_cb"):
        fh_tail = f", {', '.join(extra_tails)}" if extra_tails else ""
        return (
            f"{type(quiver).__name__}("
            f"nodes=[{node_str}], edges=[{edges_str}]{fh_tail})"
        )
    from . import physics

    fh_part = f"{', '.join(extra_tails)}, " if extra_tails else ""
    dim_c = int(quiver.dim_cb)
    balance = quiver.classify_quiver()
    try:
        dim_h_val: Any = physics.dim_hb(quiver, warn=False)
    except ValueError:
        # Witten-anomalous orthosymplectic quivers with an odd number of
        # half-hypermultiplets raise ValueError in physics.dim_hb; report
        # 'anomalous' while keeping dim_cb and balance intact.
        dim_h_val = "anomalous"
    return (
        f"Quiver(nodes=[{node_str}], edges=[{edges_str}], {fh_part}"
        f"dim_cb={dim_c}, dim_hb={dim_h_val!r}, balance={balance!r})"
    )


def _try_format_framed_gauge_path(
    quiver: Any,
    simple_g: Any,
    node_ids: list[int],
    self_loops: dict[int, Any],
) -> str | None:
    """Format a framed linear gauge chain with inline `([Flavor])` tokens.

    Args:
        quiver (Any): `Quiver` instance.
        simple_g (Any): Loop-free copy of `quiver.graph`.
        node_ids (list[int]): Sorted node identifiers.
        self_loops (dict[int, Any]): Mapping from node ID to self-loop weight.

    Returns:
        str | None: Compact inline chain string if `quiver` is a linear gauge
        chain with degree-1 unit-weight flavor attachments, else `None`.
    """
    if getattr(quiver, "hyperedges", None):
        return None
    gauge_ids = [
        n for n in node_ids if not quiver.graph.nodes[n]["data"].is_flavor
    ]
    flavor_ids = [
        n for n in node_ids if quiver.graph.nodes[n]["data"].is_flavor
    ]
    if not gauge_ids or not flavor_ids:
        return None

    gauge_set = set(gauge_ids)
    flavor_by_gauge: dict[int, int] = {}
    for fid in flavor_ids:
        if fid in self_loops or simple_g.degree(fid) != 1:
            return None
        g_nbr = next(iter(simple_g.neighbors(fid)))
        if g_nbr not in gauge_set or g_nbr in flavor_by_gauge:
            return None
        w_fg = simple_g.edges[fid, g_nbr].get("weight", 1)
        if w_fg not in (1, (1, 1, 1)):
            return None
        flavor_by_gauge[g_nbr] = fid

    gauge_g = simple_g.subgraph(gauge_ids)
    gauge_degs = dict(gauge_g.degree())
    is_gauge_path = len(gauge_ids) == 1 or (
        gauge_g.number_of_edges() == len(gauge_ids) - 1
        and all(d <= 2 for d in gauge_degs.values())
        and sum(1 for d in gauge_degs.values() if d == 1) == 2
    )
    if not is_gauge_path:
        return None

    if len(gauge_ids) == 1:
        order = gauge_ids
    else:
        endpoints = [n for n in gauge_ids if gauge_degs[n] == 1]
        curr = endpoints[0]
        order = [curr]
        prev = None
        while len(order) < len(gauge_ids):
            nbrs = [nb for nb in sorted(gauge_g.neighbors(curr)) if nb != prev]
            if not nbrs:
                break
            prev, curr = curr, nbrs[0]
            order.append(curr)

    from .physics import _unpack_edge_channels

    parts: list[str] = []
    for idx, nid in enumerate(order):
        nd = quiver.graph.nodes[nid]["data"]
        base_str = _format_node_ascii(nd, 0)
        nd_str = base_str
        if nid in flavor_by_gauge:
            flav_nd = quiver.graph.nodes[flavor_by_gauge[nid]]["data"]
            nd_str = f"{nd_str}({_format_node_ascii(flav_nd, 0)})"
        loop_val = self_loops.get(nid, 0)
        if loop_val:
            full_str = _format_node_ascii(nd, loop_val)
            nd_str = f"{nd_str}{full_str[len(base_str) :]}"
        parts.append(nd_str)
        if idx + 1 < len(order):
            nxt = order[idx + 1]
            w = gauge_g.edges[nid, nxt].get("weight", 1)
            if isinstance(w, tuple):
                nd_nxt = quiver.graph.nodes[nxt]["data"]
                chans = _unpack_edge_channels(
                    w, nid, nxt, nd.is_flavor, nd_nxt.is_flavor
                )
                w = chans[0] if len(chans) == 1 else tuple(chans)
            parts.append(_format_edge_ascii(w))
    return "".join(parts)


def _format_quiver_str(quiver: Any) -> str:
    """Build a multi-line human-readable summary of a Quiver.

    Args:
        quiver (Any): `Quiver` instance.

    Returns:
        str: Multi-line ASCII summary string.
    """
    fh = int(getattr(quiver, "free_hypers", 0))
    fth = int(getattr(quiver, "free_twisted_hypers", 0))
    fh_q = getattr(quiver, "free_hypers_quotient", None)
    fth_q = getattr(quiver, "free_twisted_hypers_quotient", None)
    if quiver.n == 0:
        free_segs: list[str] = []
        if fh > 0 or fh_q is not None:
            noun = "free hyper" if fh == 1 else "free hypers"
            free_segs.append(
                f"{fh} {noun}{_format_free_sector_quotient(fh_q)}"
            )
        if fth > 0 or fth_q is not None:
            t_noun = (
                "free twisted hyper" if fth == 1 else "free twisted hypers"
            )
            free_segs.append(
                f"{fth} {t_noun}{_format_free_sector_quotient(fth_q)}"
            )
        if free_segs:
            hdr = " + ".join(free_segs)
            if not hasattr(quiver, "dim_cb"):
                return hdr
            return (
                f"{hdr}\n"
                f"dim_CB = {fth} | dim_HB = {fh} | "
                "balance = Good (excess: {})"
            )
        return "Empty Quiver"

    if hasattr(quiver, "to_packed_quiver"):
        quiver = quiver.to_packed_quiver()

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
    is_path_candidate = not getattr(quiver, "hyperedges", None) and (
        quiver.n == 1
        or (
            simple_g.number_of_edges() == quiver.n - 1
            and all(d <= 2 for d in degrees.values())
            and sum(1 for d in degrees.values() if d == 1) == 2
        )
    )
    path_order: list[int] | None = None
    if is_path_candidate:
        if quiver.n == 1:
            cand_order = list(node_ids)
        else:
            endpoints = [n for n in node_ids if degrees[n] == 1]
            start = endpoints[0]
            cand_order = [start]
            prev = None
            curr = start
            while len(cand_order) < quiver.n:
                nbrs = [
                    nb for nb in sorted(simple_g.neighbors(curr)) if nb != prev
                ]
                if not nbrs:
                    break
                prev, curr = curr, nbrs[0]
                cand_order.append(curr)
        path_order = cand_order

    if path_order is not None:
        from .physics import _unpack_edge_channels

        parts = []
        for idx, nid in enumerate(path_order):
            nd = quiver.graph.nodes[nid]["data"]
            parts.append(_format_node_ascii(nd, self_loops.get(nid, 0)))
            if idx + 1 < len(path_order):
                nxt = path_order[idx + 1]
                w = simple_g.edges[nid, nxt].get("weight", 1)
                if isinstance(w, tuple):
                    nd_nxt = quiver.graph.nodes[nxt]["data"]
                    chans = _unpack_edge_channels(
                        w, nid, nxt, nd.is_flavor, nd_nxt.is_flavor
                    )
                    w = chans[0] if len(chans) == 1 else tuple(chans)
                parts.append(_format_edge_ascii(w))
        diagram_line = "".join(parts)
    elif (
        framed_line := _try_format_framed_gauge_path(
            quiver, simple_g, node_ids, self_loops
        )
    ) is not None:
        diagram_line = framed_line
    else:
        from .physics import _unpack_edge_channels

        emitted_nodes: set[int] = set()

        def _fmt_indexed_vertex(u_id: int) -> str:
            """Format vertex `u_id`, attaching its self-loop on first emission.

            Args:
                u_id (int): Graph vertex identifier.

            Returns:
                str: Indexed vertex token such as `'0:(2)@'` or `'1:[U(3)]'`.
            """
            nd_obj = quiver.graph.nodes[u_id]["data"]
            if u_id not in emitted_nodes:
                emitted_nodes.add(u_id)
                loop_w = self_loops.get(u_id, 0)
                return (
                    f"{u_id}:{_format_node_ascii(nd_obj, loop_w, indexed=True)}"
                )
            return f"{u_id}:{_format_node_ascii(nd_obj, 0, indexed=True)}"

        edge_parts: list[str] = []
        for edge in quiver.edges:
            if isinstance(edge[0], (tuple, list)):
                nodes_tup, mult, charges, matter, reps = edge
                leg_str = " -- ".join(
                    _fmt_indexed_vertex(int(u)) for u in nodes_tup
                )
                hdr_parts = [str(matter), f"x{mult}"]
                if any(int(q) != 1 for q in charges):
                    q_inner = ",".join(str(int(q)) for q in charges)
                    hdr_parts.append(f"charges=({q_inner})")
                if any(str(r) != "fundamental" for r in reps):
                    r_inner = ",".join(str(r) for r in reps)
                    hdr_parts.append(f"reps=({r_inner})")
                hdr_fmt = ", ".join(hdr_parts)
                edge_parts.append(f"hyperedge[{hdr_fmt}]({leg_str})")
                continue
            u, v, w = edge
            if u == v:
                continue
            nd_u = quiver.graph.nodes[u]["data"]
            nd_v = quiver.graph.nodes[v]["data"]
            nu_tok = _fmt_indexed_vertex(u)
            nv_tok = _fmt_indexed_vertex(v)
            if isinstance(w, tuple):
                chans = _unpack_edge_channels(
                    w, u, v, nd_u.is_flavor, nd_v.is_flavor
                )
                w_disp: Any = chans[0] if len(chans) == 1 else tuple(chans)
            else:
                w_disp = w
            conn = _format_edge_ascii(w_disp).strip()
            edge_parts.append(f"{nu_tok} {conn} {nv_tok}")

        for i in node_ids:
            if i not in emitted_nodes:
                edge_parts.append(_fmt_indexed_vertex(i))

        diagram_line = ", ".join(edge_parts)

    if fh > 0 or fh_q is not None:
        noun = "free hyper" if fh == 1 else "free hypers"
        q_sfx = _format_free_sector_quotient(fh_q)
        diagram_line = f"{diagram_line} + {fh} {noun}{q_sfx}"
    if fth > 0 or fth_q is not None:
        t_noun = "free twisted hyper" if fth == 1 else "free twisted hypers"
        tq_sfx = _format_free_sector_quotient(fth_q)
        diagram_line = f"{diagram_line} + {fth} {t_noun}{tq_sfx}"

    if not hasattr(quiver, "dim_cb"):
        return diagram_line

    from . import physics

    exc_str = ", ".join(f"{i}:{e}" for i, e in quiver.excess.items())
    dim_c = int(quiver.dim_cb)
    bal = quiver.classify_quiver()
    try:
        dim_h = physics.dim_hb(quiver, warn=False)
        dim_h_str = "N/A" if dim_h is None else str(dim_h)
    except ValueError:
        # Witten-anomalous orthosymplectic quivers with an odd number of
        # half-hypermultiplets raise ValueError in physics.dim_hb; display
        # 'anomalous' while preserving dim_CB, balance, and node excesses.
        dim_h_str = "anomalous"
    meta = (
        f"dim_CB = {dim_c} | dim_HB = {dim_h_str} | "
        f"balance = {bal} (excess: {{{exc_str}}})"
    )

    return f"{diagram_line}\n{meta}"


def _format_node_inline_latex(node: Any, self_loop: Any = 0) -> str:
    r"""Format a single `QuiverNode` and optional self-loop as inline LaTeX.

    Args:
        node (Any): `QuiverNode` instance.
        self_loop (Any, optional): Self-loop weight on `node`. Defaults to `0`.

    Returns:
        str: Inline LaTeX token for `node` and its self-loop channels.
    """
    base = node.latex
    dec = getattr(node, "decoration", None)
    if dec is not None:
        base = rf"\underline{{{base}}}_{{\mathrm{{dec}}={dec}}}"
    if not self_loop:
        return base
    from .physics import _unpack_self_loop_channels

    rep_tex_map = {
        "fundamental": r"\text{fund}",
        "antifundamental": r"\overline{\text{fund}}",
        "adjoint": r"\text{adj}",
        "antisymmetric": r"\Lambda^2",
        "symmetric": r"\mathrm{Sym}^2",
        "determinant": r"\det",
    }
    channels = [
        c
        for c in _unpack_self_loop_channels(
            self_loop, getattr(node, "algebra", None)
        )
        if c[0] > 0
    ]
    if not channels:
        return base
    if len(channels) == 1 and channels[0][2] is None and not channels[0][3]:
        m0, q0, _, _ = channels[0]
        if q0 == 1:
            return rf"{base}\text{{@}}" if m0 == 1 else rf"{base}\text{{@{m0}}}"
    parts: list[str] = []
    for m_c, q_c, r_c, tr_c in channels:
        if r_c is None and not tr_c:
            tok = (
                str(m_c)
                if q_c == 1
                else (f"{m_c}\\,(q={q_c})" if m_c > 1 else f"q={q_c}")
            )
        else:
            rt = rep_tex_map.get(r_c or "adjoint", r_c or "adj")
            if tr_c:
                rt = rf"{rt}_{{0}}"
            if q_c != 1:
                rt = rf"{rt}(q={q_c})"
            tok = f"{m_c}\\,{rt}" if m_c > 1 else rt
        parts.append(tok)
    return rf"{base}^{{[{'+'.join(parts)}]}}"


def _format_edge_inline_latex(channels: list[tuple[int, int, int]]) -> str:
    r"""Format unpacked 2-node edge channels as an inline LaTeX connector.

    Args:
        channels (list[tuple[int, int, int]]): Unpacked `(mult, q_u, q_v)`
            channel tuples.

    Returns:
        str: Inline LaTeX edge connector string.
    """
    active = [c for c in channels if c[0] > 0]
    if not active:
        return " - "
    if len(active) == 1:
        mult, q0, q1 = active[0]
        if (q0, q1) == (1, 1):
            if mult == 1:
                return " - "
            if mult == 2:
                return " = "
            return rf" \stackrel{{{mult}}}{{-}} "
        lbl = f"({q0},{q1})" if mult == 1 else rf"{mult}\times({q0},{q1})"
        return rf" \stackrel{{{lbl}}}{{\sim}} "
    lbl_multi = "+".join(
        f"({q0},{q1})" if m == 1 else rf"{m}\times({q0},{q1})"
        for m, q0, q1 in active
    )
    return rf" \stackrel{{{lbl_multi}}}{{-}} "


def _format_quiver_inline_latex(quiver: Any) -> str:
    r"""Format a `Quiver` as an inline LaTeX math string.

    Encodes actual 2-node edges, self-loops, multi-node hyperedges, `\sqcup`
    separators between disconnected components, and decoupled `free_hypers`.

    Args:
        quiver (Any): `Quiver` instance.

    Returns:
        str: Inline LaTeX representation of `quiver`.
    """
    from . import physics

    fh = int(getattr(quiver, "free_hypers", 0))
    if quiver.n == 0:
        if fh > 0:
            noun = "free hyper" if fh == 1 else "free hypers"
            return rf"{fh}\text{{ {noun}}}"
        return r"\emptyset"

    self_loops = {
        u: data.get("weight", 1)
        for u, v, data in quiver.graph.edges(data=True)
        if u == v
    }
    simple_g = quiver.graph.copy()
    for u in list(self_loops):
        simple_g.remove_edge(u, u)

    hyperedges = physics._get_quiver_hyperedges(quiver)
    aux_g = simple_g.copy()
    for he in hyperedges:
        he_nodes = list(he.get("nodes", ()))
        for idx_h in range(len(he_nodes) - 1):
            aux_g.add_edge(he_nodes[idx_h], he_nodes[idx_h + 1])

    comps = sorted(
        (sorted(c) for c in nx.connected_components(aux_g)),
        key=lambda c: c[0],
    )
    comp_strs: list[str] = []
    for comp in comps:
        comp_set = set(comp)
        comp_hes = [
            he
            for he in hyperedges
            if all(u in comp_set for u in he.get("nodes", ()))
        ]
        sub_g = simple_g.subgraph(comp)
        degs = dict(sub_g.degree())
        is_comp_path = not comp_hes and (
            len(comp) == 1
            or (
                sub_g.number_of_edges() == len(comp) - 1
                and all(d <= 2 for d in degs.values())
                and sum(1 for d in degs.values() if d == 1) == 2
            )
        )
        if is_comp_path:
            if len(comp) == 1:
                order = comp
            else:
                ends = [n for n in comp if degs[n] == 1]
                order = [ends[0]]
                prev = None
                curr = ends[0]
                while len(order) < len(comp):
                    nbrs = [
                        nb for nb in sorted(sub_g.neighbors(curr)) if nb != prev
                    ]
                    if not nbrs:
                        break
                    prev, curr = curr, nbrs[0]
                    order.append(curr)
            parts: list[str] = []
            for idx_p, nid in enumerate(order):
                nd = quiver.graph.nodes[nid]["data"]
                parts.append(
                    _format_node_inline_latex(nd, self_loops.get(nid, 0))
                )
                if idx_p + 1 < len(order):
                    nxt = order[idx_p + 1]
                    w = sub_g.edges[nid, nxt].get("weight", 1)
                    nd_nxt = quiver.graph.nodes[nxt]["data"]
                    chans = physics._unpack_edge_channels(
                        w, nid, nxt, nd.is_flavor, nd_nxt.is_flavor
                    )
                    parts.append(_format_edge_inline_latex(chans))
            comp_strs.append("".join(parts))
        else:
            tokens: list[str] = []
            shown_loops: set[int] = set()
            for u, v, data in sorted(
                sub_g.edges(data=True),
                key=lambda e: (min(e[0], e[1]), max(e[0], e[1])),
            ):
                u_lo, v_hi = (u, v) if u < v else (v, u)
                nd_u = quiver.graph.nodes[u_lo]["data"]
                nd_v = quiver.graph.nodes[v_hi]["data"]
                lu = (
                    self_loops.get(u_lo, 0)
                    if u_lo not in shown_loops
                    else 0
                )
                lv = (
                    self_loops.get(v_hi, 0)
                    if v_hi not in shown_loops
                    else 0
                )
                shown_loops.update((u_lo, v_hi))
                chans = physics._unpack_edge_channels(
                    data.get("weight", 1),
                    u_lo,
                    v_hi,
                    nd_u.is_flavor,
                    nd_v.is_flavor,
                )
                conn_tex = _format_edge_inline_latex(chans)
                u_tex = _format_node_inline_latex(nd_u, lu)
                v_tex = _format_node_inline_latex(nd_v, lv)
                tokens.append(f"{u_lo}:{u_tex}{conn_tex}{v_hi}:{v_tex}")
            for nid in comp:
                if nid in self_loops and nid not in shown_loops:
                    nd = quiver.graph.nodes[nid]["data"]
                    n_tex = _format_node_inline_latex(nd, self_loops[nid])
                    tokens.append(f"{nid}:{n_tex}")
                    shown_loops.add(nid)
            for he in comp_hes:
                legs_tex = ", ".join(
                    f"{u}:{quiver.graph.nodes[u]['data'].latex}"
                    for u in he["nodes"]
                )
                m_he = int(he["multiplicity"])
                tag_tex = (
                    rf"{m_he}\times\text{{{he['matter']}}}"
                    if m_he > 1
                    else rf"\text{{{he['matter']}}}"
                )
                tokens.append(rf"\mathrm{{HE}}_{{{tag_tex}}}({legs_tex})")
            comp_strs.append(", ".join(tokens))

    body = r" \sqcup ".join(comp_strs)
    if fh > 0:
        noun = "free hyper" if fh == 1 else "free hypers"
        body = rf"{body} + {fh}\text{{ {noun}}}"
    return body


def _format_quiver_html(quiver: Any) -> str:
    """Render an HTML summary table of the Quiver for Jupyter notebooks.

    Args:
        quiver (Any): `Quiver` instance.

    Returns:
        str: HTML summary table string.
    """
    from . import physics

    if hasattr(quiver, "compute_excess"):
        quiver.compute_excess()
    if hasattr(quiver, "to_packed_quiver"):
        quiver = quiver.to_packed_quiver()

    node_ids = sorted(quiver.graph.nodes())
    hyperedges = physics._get_quiver_hyperedges(quiver)
    rows = []
    for i in node_ids:
        nd = quiver.graph.nodes[i]["data"]
        role = "Flavor" if nd.is_flavor else "Gauge"
        exc = "-" if nd.is_flavor else str(nd.excess_number)
        nbr_tokens: list[str] = []
        for v in sorted(quiver.graph.neighbors(i)):
            ew = quiver.graph.edges[i, v].get("weight", 1)
            if v == i:
                self_ch = physics._unpack_self_loop_channels(ew, nd.algebra)
                loop_lbl = "".join(
                    _format_single_loop_suffix(m_c, q_c, r_c, tr_c)
                    for m_c, q_c, r_c, tr_c in self_ch
                )
                nbr_tokens.append(
                    f"{i}" if loop_lbl == "@" else f"{i} ({loop_lbl})"
                )
                continue
            nd_v = quiver.graph.nodes[v]["data"]
            chans = physics._unpack_edge_channels(
                ew, i, v, nd.is_flavor, nd_v.is_flavor
            )
            if len(chans) == 1:
                mult, qi, qv = chans[0]
                if (qi, qv) == (1, 1):
                    nbr_tokens.append(f"{v}" if mult == 1 else f"{v} (x{mult})")
                elif mult == 1:
                    nbr_tokens.append(f"{v} (({qi},{qv}))")
                else:
                    nbr_tokens.append(f"{v} (x{mult} ({qi},{qv}))")
            else:
                ch_str = "+".join(
                    f"({qi},{qv})" if m == 1 else f"x{m}({qi},{qv})"
                    for m, qi, qv in chans
                )
                nbr_tokens.append(f"{v} ({ch_str})")
        for he in hyperedges:
            if i in he["nodes"]:
                others = [str(u) for u in he["nodes"] if u != i]
                m_he = int(he["multiplicity"])
                tag = f"x{m_he},{he['matter']}" if m_he > 1 else he["matter"]
                nbr_tokens.append(f"[{','.join(others)}] ({tag})")
        nbrs = ", ".join(nbr_tokens)
        disp_lbl = html.escape(nd.decorated_label)
        rows.append(
            f"<tr><td style='padding:2px 8px;'>{i}</td>"
            f"<td style='padding:2px 8px;'><code>{disp_lbl}</code></td>"
            f"<td style='padding:2px 8px;'>{role}</td>"
            f"<td style='padding:2px 8px;'>{nd.rank}</td>"
            f"<td style='padding:2px 8px;'>{nd.N}</td>"
            f"<td style='padding:2px 8px;'>{exc}</td>"
            f"<td style='padding:2px 8px;'>{nbrs}</td></tr>"
        )
    fh = int(getattr(quiver, "free_hypers", 0))
    fh_html = f", + {fh} free hyper{'s' if fh != 1 else ''}" if fh > 0 else ""
    if not hasattr(quiver, "dim_cb"):
        header = (
            f"<div><strong>{type(quiver).__name__}</strong> ({quiver.n} nodes, "
            f"{len(quiver.edges)} edges{fh_html})</div>"
        )
    else:
        dim_c = int(quiver.dim_cb)
        bal = quiver.classify_quiver()
        try:
            dim_h = physics.dim_hb(quiver, warn=False)
            dim_h_str = "N/A" if dim_h is None else str(dim_h)
        except ValueError:
            # Witten-anomalous half-hypermultiplet counts raise ValueError in
            # physics.dim_hb; display dim_HB = anomalous while preserving
            # dim_CB and balance in notebook HTML summaries.
            dim_h_str = "anomalous"
        header = (
            f"<div><strong>Quiver</strong> ({quiver.n} nodes, "
            f"{len(quiver.edges)} edges{fh_html}) &mdash; "
            f"<code>dim_CB = {dim_c}</code>, "
            f"<code>dim_HB = {dim_h_str}</code>, "
            f"balance: <strong>{bal}</strong></div>"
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


def _refine_nontree_positions(
    graph: Any,
    raw_pos: Mapping[Any, Sequence[float]],
    unit_scale: float = 1.0,
) -> dict[Any, tuple[float, float]]:
    """Enforce minimum pairwise clearance and horizontal orientation on cycles.

    Scales non-tree components (`len >= 3` and `edges >= nodes`) so the mean
    edge length is at least `1.55 * unit_scale`, runs 25 steps of short-range
    pairwise repulsion for any pair closer than `1.45 * unit_scale`, and
    rotates the principal inertia axis horizontally (`width >= height`).

    Args:
        graph (Any): Induced loop-free NetworkX graph of the component.
        raw_pos (Mapping[Any, Sequence[float]]): Initial 2D coordinates.
        unit_scale (float, optional): Coordinate spacing unit (`1.0` in
            Matplotlib data units or `scale` in TikZ centimeters). Defaults to
            `1.0`.

    Returns:
        dict[Any, tuple[float, float]]: Refined `{node_id: (x, y)}` mapping.
    """
    pts: dict[Any, list[float]] = {
        k: [float(v[0]), float(v[1])] for k, v in raw_pos.items()
    }
    n_pts = len(pts)
    edges = [
        (u, v)
        for u, v in graph.edges()
        if u != v and u in pts and v in pts
    ]
    if n_pts < 3 or len(edges) < n_pts:
        return {k: (xy[0], xy[1]) for k, xy in pts.items()}

    mean_e = sum(
        math.hypot(pts[u][0] - pts[v][0], pts[u][1] - pts[v][1])
        for u, v in edges
    ) / len(edges)
    min_mean = 1.55 * unit_scale
    if 1e-9 < mean_e < min_mean:
        sc = min_mean / mean_e
        for xy in pts.values():
            xy[0] *= sc
            xy[1] *= sc

    keys = list(pts.keys())
    min_d = 1.45 * unit_scale
    target_d = 1.48 * unit_scale
    for _ in range(25):
        disp = {k: [0.0, 0.0] for k in keys}
        moved = False
        for idx_a, ua in enumerate(keys):
            xa, ya = pts[ua]
            for ub in keys[idx_a + 1 :]:
                xb, yb = pts[ub]
                dx = xb - xa
                dy = yb - ya
                d = math.hypot(dx, dy)
                if d < min_d:
                    moved = True
                    if d < 1e-6:
                        ang = 0.7 * float(idx_a + 1)
                        ux, uy = math.cos(ang), math.sin(ang)
                    else:
                        ux, uy = dx / d, dy / d
                    push = 0.52 * (target_d - d)
                    disp[ua][0] -= push * ux
                    disp[ua][1] -= push * uy
                    disp[ub][0] += push * ux
                    disp[ub][1] += push * uy
        if not moved:
            break
        for k in keys:
            pts[k][0] += disp[k][0]
            pts[k][1] += disp[k][1]

    cx = sum(xy[0] for xy in pts.values()) / n_pts
    cy = sum(xy[1] for xy in pts.values()) / n_pts
    sxx = sum((xy[0] - cx) ** 2 for xy in pts.values())
    syy = sum((xy[1] - cy) ** 2 for xy in pts.values())
    sxy = sum((xy[0] - cx) * (xy[1] - cy) for xy in pts.values())
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ct, st = math.cos(-theta), math.sin(-theta)
    rot: dict[Any, tuple[float, float]] = {}
    for k, (px, py) in pts.items():
        rx = (px - cx) * ct - (py - cy) * st
        ry = (px - cx) * st + (py - cy) * ct
        rot[k] = (rx, ry)

    xs_r = [xy[0] for xy in rot.values()]
    ys_r = [xy[1] for xy in rot.values()]
    if (max(ys_r) - min(ys_r)) > (max(xs_r) - min(xs_r)) + 1e-6:
        rot = {k: (ry, -rx) for k, (rx, ry) in rot.items()}
    return rot


def _pack_component_positions(
    comp_layouts: Sequence[dict[int, tuple[float, float]]],
    gap: float,
    *,
    round_digits: int | None = None,
) -> dict[int, tuple[float, float]]:
    """Arrange per-component node coordinates into non-overlapping grid slots.

    Stacks `3` flat horizontal chains (`max_width >= 1.8` and `max_height <=
    0.8` in unit-gap coordinates) or `2` extra-wide horizontal components
    (`sum_widths >= 10.0` and `max_height <= 2.2`) vertically with clearance
    `gap_y = 1.65 * (gap / 1.8)`. Otherwise uses a single horizontal row for
    `2..3` components and a 2-column grid for `>= 4` components.

    Args:
        comp_layouts (Sequence[dict[int, tuple[float, float]]]): Per-component
            `{node_id: (x, y)}` coordinate dictionaries.
        gap (float): Minimum empty gap between component bounding boxes.
        round_digits (int | None, optional): Optional decimal rounding digits
            applied to output coordinates. Defaults to `None`.

    Returns:
        dict[int, tuple[float, float]]: Combined non-overlapping `{node_id:
        (x, y)}` coordinate dictionary.
    """
    n_comps = len(comp_layouts)
    if n_comps == 0:
        return {}
    if n_comps == 1:
        return dict(comp_layouts[0])

    bounds: list[tuple[float, float, float, float, float, float]] = []
    for c_pos in comp_layouts:
        xs = [pt[0] for pt in c_pos.values()]
        ys = [pt[1] for pt in c_pos.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        w_c = max_x - min_x
        h_c = max_y - min_y
        bounds.append((min_x, max_x, min_y, max_y, w_c, h_c))

    unit_sc = max(gap / 1.8, 1e-6)
    comp_widths = [b[4] for b in bounds]
    comp_heights = [b[5] for b in bounds]
    stack_vert = (
        n_comps == 3
        and max(comp_widths) >= 1.8 * unit_sc - 1e-6
        and max(comp_heights) <= 0.8 * unit_sc + 1e-6
    ) or (
        n_comps == 2
        and sum(comp_widths) >= 10.0 * unit_sc - 1e-6
        and max(comp_heights) <= 2.2 * unit_sc + 1e-6
    )

    out: dict[int, tuple[float, float]] = {}
    if stack_vert:
        gap_y = 1.65 * unit_sc
        max_w = max(comp_widths)
        y_top = 0.0
        for c_pos, (min_x, _, _, max_y, w_c, h_c) in zip(
            comp_layouts, bounds, strict=True
        ):
            x_origin = 0.5 * (max_w - w_c)
            for nid, (px, py) in c_pos.items():
                nx_val = (px - min_x) + x_origin
                ny_val = (py - max_y) + y_top
                if round_digits is not None:
                    nx_val = round(nx_val, round_digits)
                    ny_val = round(ny_val, round_digits)
                out[nid] = (nx_val, ny_val)
            y_top -= h_c + gap_y
        return out

    if n_comps <= 3:
        x_cursor = 0.0
        for c_pos, (min_x, _, min_y, max_y, w_c, _) in zip(
            comp_layouts, bounds, strict=True
        ):
            mid_y = 0.5 * (min_y + max_y)
            for nid, (px, py) in c_pos.items():
                nx_val = (px - min_x) + x_cursor
                ny_val = py - mid_y
                if round_digits is not None:
                    nx_val = round(nx_val, round_digits)
                    ny_val = round(ny_val, round_digits)
                out[nid] = (nx_val, ny_val)
            x_cursor += w_c + gap
        return out

    n_rows = (n_comps + 1) // 2
    col_w = [
        max(
            (bounds[i][4] for i in range(col, n_comps, 2)),
            default=0.0,
        )
        for col in (0, 1)
    ]
    row_h = [
        max(
            bounds[2 * r][5],
            bounds[2 * r + 1][5] if 2 * r + 1 < n_comps else 0.0,
        )
        for r in range(n_rows)
    ]
    col_x = [0.0, col_w[0] + gap]
    row_y = [0.0] * n_rows
    for r in range(1, n_rows):
        row_y[r] = row_y[r - 1] - (0.5 * row_h[r - 1] + gap + 0.5 * row_h[r])

    for c_idx, (c_pos, (min_x, _, min_y, max_y, w_c, _)) in enumerate(
        zip(comp_layouts, bounds, strict=True)
    ):
        r_idx = c_idx // 2
        col_idx = c_idx % 2
        x_origin = col_x[col_idx] + 0.5 * (col_w[col_idx] - w_c)
        mid_y = 0.5 * (min_y + max_y)
        y_center = row_y[r_idx]
        for nid, (px, py) in c_pos.items():
            nx_val = (px - min_x) + x_origin
            ny_val = (py - mid_y) + y_center
            if round_digits is not None:
                nx_val = round(nx_val, round_digits)
                ny_val = round(ny_val, round_digits)
            out[nid] = (nx_val, ny_val)
    return out


def _extract_component_core_quiver(
    quiver: Any,
    comp_nodes: Sequence[int],
) -> tuple[Any, dict[int, int]]:
    """Extract an induced `CoreQuiver` for a connected node subset.

    Args:
        quiver (Any): Source `Quiver` or `CoreQuiver` instance.
        comp_nodes (Sequence[int]): Sorted node IDs of the connected component.

    Returns:
        tuple[CoreQuiver, dict[int, int]]: Induced `CoreQuiver` on indices
        `0..len(comp_nodes)-1` and inverse map `{local_idx: orig_node_id}`.
    """
    import copy

    from . import physics
    from .core import CoreQuiver

    comp_list = list(comp_nodes)
    fwd = {orig: loc for loc, orig in enumerate(comp_list)}
    inv = dict(enumerate(comp_list))
    comp_set = set(comp_list)

    sub_nodes = [
        copy.deepcopy(quiver.graph.nodes[orig]["data"]) for orig in comp_list
    ]
    sub_edges: list[tuple[int, int, Any]] = []
    for u, v, d in quiver.graph.edges(data=True):
        if u in comp_set and v in comp_set:
            sub_edges.append((fwd[u], fwd[v], d.get("weight", 1)))

    sub_hes: list[dict[str, Any]] = []
    for he in physics._get_quiver_hyperedges(quiver):
        he_nodes = tuple(he.get("nodes", ()))
        if he_nodes and all(u in comp_set for u in he_nodes):
            he_cp = copy.deepcopy(he)
            he_cp["nodes"] = tuple(fwd[u] for u in he_nodes)
            sub_hes.append(he_cp)

    sub_q = CoreQuiver(
        sub_nodes,
        sub_edges,
        graph_type=getattr(quiver, "graph_type", "A"),
        hyperedges=sub_hes or None,
    )
    sub_dec_groups: list[dict[str, Any]] = []
    for grp in getattr(quiver, "decoration_groups", []):
        mapped_g = tuple(
            sorted(fwd[u] for u in grp.get("nodes", ()) if u in fwd)
        )
        if mapped_g:
            sub_dec_groups.append(
                {
                    "id": str(grp["id"]),
                    "nodes": mapped_g,
                    "color": grp.get("color"),
                }
            )
    if sub_dec_groups:
        sub_q.graph.graph["decoration_groups"] = sub_dec_groups
    return sub_q, inv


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
    if hasattr(quiver, "to_packed_quiver"):
        quiver = quiver.to_packed_quiver()

    node_ids = sorted(quiver.graph.nodes())
    if not node_ids:
        return {}

    from . import physics

    hyperedges = physics._get_quiver_hyperedges(quiver)
    simple_g = quiver.graph.copy()
    for u in list(simple_g.nodes()):
        if simple_g.has_edge(u, u):
            simple_g.remove_edge(u, u)
    for he in hyperedges:
        he_nodes = [u for u in he.get("nodes", ()) if u in simple_g]
        for idx_a in range(len(he_nodes)):
            for idx_b in range(idx_a + 1, len(he_nodes)):
                simple_g.add_edge(he_nodes[idx_a], he_nodes[idx_b])

    if len(simple_g) > 1 and not nx.is_connected(simple_g):
        comp_layouts: list[dict[int, tuple[float, float]]] = []
        for comp in sorted(nx.connected_components(simple_g), key=min):
            c_nodes = sorted(comp)
            sub_q, inv_map = _extract_component_core_quiver(quiver, c_nodes)
            sub_pos = _compute_tikz_positions(sub_q, scale=scale)
            comp_layouts.append(
                {inv_map[loc_id]: xy for loc_id, xy in sub_pos.items()}
            )
        return _pack_component_positions(
            comp_layouts,
            gap=1.8 * scale,
            round_digits=3,
        )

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
    is_linear_gauge = not hyperedges and (
        len(gauge_ids) == 1
        or (
            g_sub.number_of_edges() == len(gauge_ids) - 1
            and all(d <= 2 for d in degs.values())
            and sum(1 for d in degs.values() if d == 1) == 2
        )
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
        g_layout = g_sub.copy()
        for he_idx, he in enumerate(hyperedges):
            he_g_nodes = [u for u in he.get("nodes", ()) if u in g_sub]
            if len(he_g_nodes) >= 2:
                hub_key = ("he", he_idx)
                g_layout.add_node(hub_key)
                for u_g in he_g_nodes:
                    g_layout.add_edge(hub_key, u_g)
        # Kamada-Kawai normalizes vertices into [-1, 1]; multiply by 2 * scale
        # so branch diameters match linear `scale` spacing in centimeters.
        raw_pos = nx.kamada_kawai_layout(g_layout, weight=None)
        scaled_g = {
            gid: (
                float(raw_pos[gid][0]) * scale * 2.0,
                float(raw_pos[gid][1]) * scale * 2.0,
            )
            for gid in gauge_ids
        }
        if g_sub.number_of_edges() >= len(gauge_ids) and len(gauge_ids) >= 3:
            scaled_g = _refine_nontree_positions(
                g_sub, scaled_g, unit_scale=scale
            )
        for gid in gauge_ids:
            x, y = scaled_g[gid]
            pos[gid] = (round(float(x), 3), round(float(y), 3))

    # Place flavor nodes above (or offset around) their adjacent gauge nodes
    flavor_counts_at_gauge: dict[int, int] = {}
    for fid in flavor_ids:
        nbr_set = {nb for nb in quiver.graph.neighbors(fid) if nb in pos}
        for he in hyperedges:
            if fid in he.get("nodes", ()):
                nbr_set.update(u for u in he.get("nodes", ()) if u in pos)
        g_nbrs = sorted(nbr_set)
        if len(g_nbrs) == 1:
            gid = g_nbrs[0]
            k = flavor_counts_at_gauge.get(gid, 0)
            flavor_counts_at_gauge[gid] = k + 1
            gx, gy = pos[gid]
            # Alternate above/below (+scale / -scale) and stagger extra flavor
            # squares horizontally by 0.6 * scale so adjacent boxes stay clear.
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


def _cmyk_to_rgb(
    c: float,
    m: float,
    y: float,
    k: float,
) -> tuple[float, float, float]:
    """Convert CMYK coordinates in `[0.0, 1.0]^4` to `xcolor` RGB floats.

    Evaluates the `xcolor` subtraction rule `r = 1 - min(1, c + k)`,
    `g = 1 - min(1, m + k)`, `b = 1 - min(1, y + k)`.

    Args:
        c (float): Cyan component in `[0.0, 1.0]`.
        m (float): Magenta component in `[0.0, 1.0]`.
        y (float): Yellow component in `[0.0, 1.0]`.
        k (float): Key (black) component in `[0.0, 1.0]`.

    Returns:
        tuple[float, float, float]: Normalized `(r, g, b)` floats in
        `[0.0, 1.0]`.
    """
    return (
        max(0.0, 1.0 - min(1.0, c + k)),
        max(0.0, 1.0 - min(1.0, m + k)),
        max(0.0, 1.0 - min(1.0, y + k)),
    )


# 19 base colors defined unconditionally in LaTeX xcolor.sty
_XCOLOR_BASE_RGB: dict[str, tuple[float, float, float]] = {
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "brown": (0.75, 0.5, 0.25),
    "lime": (0.75, 1.0, 0.0),
    "orange": (1.0, 0.5, 0.0),
    "pink": (1.0, 0.75, 0.75),
    "purple": (0.75, 0.0, 0.25),
    "teal": (0.0, 0.5, 0.5),
    "violet": (0.5, 0.0, 0.5),
    "cyan": (0.0, 1.0, 1.0),
    "magenta": (1.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "olive": (0.5, 0.5, 0.0),
    "black": (0.0, 0.0, 0.0),
    "darkgray": (0.25, 0.25, 0.25),
    "gray": (0.5, 0.5, 0.5),
    "lightgray": (0.75, 0.75, 0.75),
    "white": (1.0, 1.0, 1.0),
}

_XCOLOR_BASE_ALIASES: dict[str, str] = {
    "grey": "gray",
    "darkgrey": "darkgray",
    "lightgrey": "lightgray",
}

# 68 named colors from LaTeX dvipsnam.def (xcolor [dvipsnames] palette)
_XCOLOR_DVIPS_CMYK: dict[str, tuple[float, float, float, float]] = {
    "GreenYellow": (0.15, 0.0, 0.69, 0.0),
    "Yellow": (0.0, 0.0, 1.0, 0.0),
    "Goldenrod": (0.0, 0.10, 0.84, 0.0),
    "Dandelion": (0.0, 0.29, 0.84, 0.0),
    "Apricot": (0.0, 0.32, 0.52, 0.0),
    "Peach": (0.0, 0.50, 0.70, 0.0),
    "Melon": (0.0, 0.46, 0.50, 0.0),
    "YellowOrange": (0.0, 0.42, 1.0, 0.0),
    "Orange": (0.0, 0.61, 0.87, 0.0),
    "BurntOrange": (0.0, 0.51, 1.0, 0.0),
    "Bittersweet": (0.0, 0.75, 1.0, 0.24),
    "RedOrange": (0.0, 0.77, 0.87, 0.0),
    "Mahogany": (0.0, 0.85, 0.87, 0.35),
    "Maroon": (0.0, 0.87, 0.68, 0.32),
    "BrickRed": (0.0, 0.89, 0.94, 0.28),
    "Red": (0.0, 1.0, 1.0, 0.0),
    "OrangeRed": (0.0, 1.0, 0.50, 0.0),
    "RubineRed": (0.0, 1.0, 0.13, 0.0),
    "WildStrawberry": (0.0, 0.96, 0.39, 0.0),
    "Salmon": (0.0, 0.53, 0.38, 0.0),
    "CarnationPink": (0.0, 0.63, 0.0, 0.0),
    "Magenta": (0.0, 1.0, 0.0, 0.0),
    "VioletRed": (0.0, 0.81, 0.0, 0.0),
    "Rhodamine": (0.0, 0.82, 0.0, 0.0),
    "Mulberry": (0.34, 0.90, 0.0, 0.02),
    "RedViolet": (0.07, 0.90, 0.0, 0.34),
    "Fuchsia": (0.47, 0.91, 0.0, 0.08),
    "Lavender": (0.0, 0.48, 0.0, 0.0),
    "Thistle": (0.12, 0.59, 0.0, 0.0),
    "Orchid": (0.32, 0.64, 0.0, 0.0),
    "DarkOrchid": (0.40, 0.80, 0.20, 0.0),
    "Purple": (0.45, 0.86, 0.0, 0.0),
    "Plum": (0.50, 1.0, 0.0, 0.0),
    "Violet": (0.79, 0.88, 0.0, 0.0),
    "RoyalPurple": (0.75, 0.90, 0.0, 0.0),
    "BlueViolet": (0.86, 0.91, 0.0, 0.04),
    "Periwinkle": (0.57, 0.55, 0.0, 0.0),
    "CadetBlue": (0.62, 0.57, 0.23, 0.0),
    "CornflowerBlue": (0.65, 0.13, 0.0, 0.0),
    "MidnightBlue": (0.98, 0.13, 0.0, 0.43),
    "NavyBlue": (0.94, 0.54, 0.0, 0.0),
    "RoyalBlue": (1.0, 0.50, 0.0, 0.0),
    "Blue": (1.0, 1.0, 0.0, 0.0),
    "Cerulean": (0.94, 0.11, 0.0, 0.0),
    "Cyan": (1.0, 0.0, 0.0, 0.0),
    "ProcessBlue": (0.96, 0.0, 0.0, 0.0),
    "SkyBlue": (0.62, 0.0, 0.12, 0.0),
    "Turquoise": (0.85, 0.0, 0.20, 0.0),
    "TealBlue": (0.86, 0.0, 0.34, 0.02),
    "Aquamarine": (0.82, 0.0, 0.30, 0.0),
    "BlueGreen": (0.85, 0.0, 0.33, 0.0),
    "Emerald": (1.0, 0.0, 0.50, 0.0),
    "JungleGreen": (0.99, 0.0, 0.52, 0.0),
    "SeaGreen": (0.69, 0.0, 0.50, 0.0),
    "Green": (1.0, 0.0, 1.0, 0.0),
    "ForestGreen": (0.91, 0.0, 0.88, 0.12),
    "PineGreen": (0.92, 0.0, 0.59, 0.25),
    "LimeGreen": (0.50, 0.0, 1.0, 0.0),
    "YellowGreen": (0.44, 0.0, 0.74, 0.0),
    "SpringGreen": (0.26, 0.0, 0.76, 0.0),
    "OliveGreen": (0.64, 0.0, 0.95, 0.40),
    "RawSienna": (0.0, 0.72, 1.0, 0.45),
    "Sepia": (0.0, 0.83, 1.0, 0.70),
    "Brown": (0.0, 0.81, 1.0, 0.60),
    "Tan": (0.14, 0.42, 0.56, 0.0),
    "Gray": (0.0, 0.0, 0.0, 0.50),
    "Black": (0.0, 0.0, 0.0, 1.0),
    "White": (0.0, 0.0, 0.0, 0.0),
}

_XCOLOR_DVIPS_RGB: dict[str, tuple[float, float, float]] = {
    name: _cmyk_to_rgb(*cmyk) for name, cmyk in _XCOLOR_DVIPS_CMYK.items()
}
_XCOLOR_DVIPS_LOWER: dict[str, tuple[float, float, float]] = {
    name.lower(): rgb for name, rgb in _XCOLOR_DVIPS_RGB.items()
}
_HEX_DIGITS_RE = re.compile(r"^[0-9a-fA-F]+$")


def _is_numeric_color_seq(obj: Any) -> bool:
    """Return True if `obj` is a 3- or 4-element numeric RGB/RGBA sequence.

    Args:
        obj (Any): Candidate color specification object.

    Returns:
        bool: True if `obj` is a non-string sequence of 3 or 4 numeric scalars
        (excluding `bool`), False otherwise.
    """
    return (
        isinstance(obj, Sequence)
        and not isinstance(obj, (str, bytes))
        and len(obj) in (3, 4)
        and all(
            isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, bool)
            for v in obj
        )
    )


def _parse_hex_digits(
    raw_hex: str, original: str
) -> tuple[float, float, float, float]:
    """Decode 3-, 4-, 6-, or 8-digit hexadecimal RGB(A) strings into floats.

    Args:
        raw_hex (str): Hexadecimal string stripped of any `#` or `0x` prefix.
        original (str): Original user-supplied string for error messages.

    Returns:
        tuple[float, float, float, float]: Normalized `(r, g, b, a)` floats in
        `[0.0, 1.0]`.

    Raises:
        ValueError: If `raw_hex` does not contain 3, 4, 6, or 8 hex digits.
    """
    if len(raw_hex) not in (3, 4, 6, 8) or not _HEX_DIGITS_RE.match(raw_hex):
        raise ValueError(
            f"Invalid HTML hexadecimal color {original!r}. Expected '#RRGGBB', "
            "'RRGGBB', '#RGB', '#RGBA', or '#RRGGBBAA'."
        )
    if len(raw_hex) == 3:
        r, g, b = (int(ch * 2, 16) / 255.0 for ch in raw_hex)
        return (r, g, b, 1.0)
    if len(raw_hex) == 4:
        r, g, b, a = (int(ch * 2, 16) / 255.0 for ch in raw_hex)
        return (r, g, b, a)
    r = int(raw_hex[0:2], 16) / 255.0
    g = int(raw_hex[2:4], 16) / 255.0
    b = int(raw_hex[4:6], 16) / 255.0
    a = int(raw_hex[6:8], 16) / 255.0 if len(raw_hex) == 8 else 1.0
    return (r, g, b, a)


def _parse_atomic_color_str(
    token: str,
) -> tuple[tuple[float, float, float, float], str | None]:
    """Resolve a single non-mixed color string to RGBA and optional TikZ name.

    Resolution order: `#`/`0x` HTML hex -> exact-case `xcolor` base ->
    exact-case `xcolor` `dvipsnames` -> case-insensitive `xcolor` base ->
    case-insensitive `xcolor` `dvipsnames` -> bare 6-digit HTML hex ->
    Matplotlib/CSS4 named color fallback.

    Args:
        token (str): Atomic color name or HTML hexadecimal string.

    Returns:
        tuple[tuple[float, float, float, float], str | None]: Normalized
        `(r, g, b, a)` tuple and canonical base-`xcolor` TikZ name (or `None`
        when TikZ requires an explicit hexadecimal color definition).

    Raises:
        ValueError: If `token` is empty or cannot be resolved to a valid color.
    """
    s = token.strip()
    if not s:
        raise ValueError("Color specification string cannot be empty.")

    if s.startswith("#"):
        return (_parse_hex_digits(s[1:], token), None)
    if s.lower().startswith("0x"):
        return (_parse_hex_digits(s[2:], token), None)

    if s in _XCOLOR_BASE_RGB:
        r, g, b = _XCOLOR_BASE_RGB[s]
        return ((r, g, b, 1.0), s)
    if s in _XCOLOR_BASE_ALIASES:
        canon = _XCOLOR_BASE_ALIASES[s]
        r, g, b = _XCOLOR_BASE_RGB[canon]
        return ((r, g, b, 1.0), canon)
    if s in _XCOLOR_DVIPS_RGB:
        r, g, b = _XCOLOR_DVIPS_RGB[s]
        return ((r, g, b, 1.0), None)

    sl = s.lower()
    if sl in _XCOLOR_BASE_RGB:
        r, g, b = _XCOLOR_BASE_RGB[sl]
        return ((r, g, b, 1.0), sl)
    if sl in _XCOLOR_BASE_ALIASES:
        canon = _XCOLOR_BASE_ALIASES[sl]
        r, g, b = _XCOLOR_BASE_RGB[canon]
        return ((r, g, b, 1.0), canon)
    if sl in _XCOLOR_DVIPS_LOWER:
        r, g, b = _XCOLOR_DVIPS_LOWER[sl]
        return ((r, g, b, 1.0), None)

    if len(s) == 6 and _HEX_DIGITS_RE.match(s):
        return (_parse_hex_digits(s, token), None)

    try:
        rgba = mcolors.to_rgba(s)
        return (
            (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])),
            None,
        )
    except ValueError as exc:
        raise ValueError(
            f"Unrecognized color specification {token!r}. Expected an xcolor "
            "color name, HTML hex code ('#RRGGBB'), or RGB tuple."
        ) from exc


def _parse_color_spec(
    spec: Any,
) -> tuple[tuple[float, float, float, float], str | None]:
    """Parse a color specification into RGBA floats and optional TikZ token.

    Supports:
    * `xcolor` base names (`"red"`, `"blue"`, `"teal"`, `"orange"`, `"purple"`,
      `"darkgray"`, ...) and `dvipsnames` (`"BrickRed"`, `"RoyalBlue"`, ...).
    * `xcolor` tint/mix chains `"color1!p[!color2!...]"` with `p` in `[0, 100]`
      (a trailing `!p` mixes against `"white"`).
    * HTML hexadecimal strings (`"#RRGGBB"`, `"RRGGBB"`, `"#RGB"`, `"#RGBA"`,
      `"#RRGGBBAA"`).
    * RGB and RGBA sequences: all-integer RGB triples `(R, G, B)` are
      interpreted as 8-bit values in `[0, 255]` (`xcolor` `RGB` convention),
      whereas triples containing any `float` `(r, g, b)` are interpreted as
      normalized values in `[0.0, 1.0]` (`xcolor` `rgb` / Mathematica
      convention). An optional fourth alpha entry lies in `[0.0, 1.0]` (or
      `[0, 255]` when all four entries are integers with `alpha > 1`).

    Args:
        spec (Any): Color name, `xcolor` mix string, HTML hex code, or
            RGB/RGBA sequence.

    Returns:
        tuple[tuple[float, float, float, float], str | None]: Normalized
        `(r, g, b, a)` floats in `[0.0, 1.0]` and a direct base-`xcolor` TikZ
        expression if representable without custom definitions, else `None`.

    Raises:
        ValueError: If `spec` has out-of-range RGB/mix numbers or invalid
            syntax.
        TypeError: If `spec` is neither a string nor a numeric RGB/RGBA
            sequence.
    """
    if isinstance(spec, str):
        s = spec.strip()
        if "!" not in s:
            return _parse_atomic_color_str(s)

        parts = [p.strip() for p in s.split("!")]
        if len(parts) < 2 or not parts[0]:
            raise ValueError(f"Invalid xcolor mix expression {spec!r}.")
        (r0, g0, b0, a0), t0 = _parse_atomic_color_str(parts[0])
        curr_rgb = (r0, g0, b0)
        all_base = t0 is not None
        tikz_tokens = [t0] if t0 is not None else []

        idx = 1
        while idx < len(parts):
            pct_str = parts[idx]
            try:
                pct = float(pct_str)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid percentage {pct_str!r} in xcolor mix {spec!r}."
                ) from exc
            if not (0.0 <= pct <= 100.0):
                raise ValueError(
                    f"xcolor mix percentage must lie in [0, 100], got {pct} "
                    f"in {spec!r}."
                )
            tikz_tokens.append(pct_str)
            if idx + 1 < len(parts):
                if not parts[idx + 1]:
                    raise ValueError(f"Invalid xcolor mix expression {spec!r}.")
                (rp, gp, bp, _), tp = _parse_atomic_color_str(parts[idx + 1])
                partner_rgb = (rp, gp, bp)
                if tp is not None:
                    tikz_tokens.append(tp)
                else:
                    all_base = False
                idx += 2
            else:
                partner_rgb = (1.0, 1.0, 1.0)
                idx += 1
            w = pct / 100.0
            curr_rgb = (
                w * curr_rgb[0] + (1.0 - w) * partner_rgb[0],
                w * curr_rgb[1] + (1.0 - w) * partner_rgb[1],
                w * curr_rgb[2] + (1.0 - w) * partner_rgb[2],
            )
        tikz_direct = "!".join(tikz_tokens) if all_base else None
        return ((curr_rgb[0], curr_rgb[1], curr_rgb[2], a0), tikz_direct)

    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        if not _is_numeric_color_seq(spec):
            raise ValueError(
                f"Invalid RGB/RGBA sequence {spec!r}. Expected 3 or 4 numeric "
                "components."
            )
        rgb_raw = (spec[0], spec[1], spec[2])
        all_ints = all(
            isinstance(v, (int, np.integer)) and not isinstance(v, bool)
            for v in rgb_raw
        )
        if all_ints:
            ints = [int(v) for v in rgb_raw]
            if any(v < 0 or v > 255 for v in ints):
                raise ValueError(
                    f"8-bit integer RGB components must lie in [0, 255], got "
                    f"{spec!r}."
                )
            r, g, b = (v / 255.0 for v in ints)
        else:
            floats = [float(v) for v in rgb_raw]
            if any(v < 0.0 or v > 1.0 for v in floats):
                raise ValueError(
                    f"Normalized float RGB components must lie in [0.0, 1.0], "
                    f"got {spec!r} (pass integers in [0, 255] for 8-bit RGB)."
                )
            r, g, b = floats[0], floats[1], floats[2]

        if len(spec) == 4:
            a_raw = spec[3]
            if (
                all_ints
                and isinstance(a_raw, (int, np.integer))
                and not isinstance(a_raw, bool)
                and int(a_raw) > 1
            ):
                a_int = int(a_raw)
                if a_int > 255:
                    raise ValueError(
                        f"Integer alpha must lie in [0, 255], got {a_int} in "
                        f"{spec!r}."
                    )
                a = a_int / 255.0
            else:
                a = float(a_raw)
                if not (0.0 <= a <= 1.0):
                    raise ValueError(
                        f"Alpha component must lie in [0.0, 1.0], got {a_raw!r}"
                        f" in {spec!r}."
                    )
        else:
            a = 1.0
        return ((r, g, b, a), None)

    raise TypeError(
        f"Unsupported color specification {spec!r} of type "
        f"{type(spec).__name__}."
    )


_COLOR_MAP_KEY_ALIASES: dict[str, str] = {
    "u": "U",
    "su": "SU",
    "psu": "PSU",
    "u/su": "U/SU",
    "u_su": "U/SU",
    "so": "SO",
    "o": "O",
    "o+": "O+",
    "o-": "O-",
    "spin": "Spin",
    "pin": "Pin",
    "pin+": "Pin+",
    "pin-": "Pin-",
    "so_o": "SO_O",
    "so_o+": "SO_O+",
    "so_o-": "SO_O-",
    "so_spin": "SO_Spin",
    "so_pin": "SO_Pin",
    "so_pin+": "SO_Pin+",
    "so_pin-": "SO_Pin-",
    "usp": "USp",
    "sp": "USp",
    "g2": "G2",
    "g_2": "G2",
    "f4": "F4",
    "f_4": "F4",
    "e6": "E6",
    "e_6": "E6",
    "e6_ad": "E6_Ad",
    "e_6_ad": "E6_Ad",
    "e7": "E7",
    "e_7": "E7",
    "e7_ad": "E7_Ad",
    "e_7_ad": "E7_Ad",
    "ad": "Ad",
    "e8": "E8",
    "e_8": "E8",
    "rebalancing": "rebalancing",
    "rebal": "rebalancing",
    "rebalanced": "rebalancing",
    "gauge": "gauge",
    "flavor": "flavor",
    "flavour": "flavor",
    "default": "default",
    "all": "default",
}


def _normalize_color_dict_key(key: Any) -> int | tuple[int, ...] | str:
    """Normalize a `node_color` dictionary key to a node ID or selector tag.

    Args:
        key (Any): Integer node index, non-empty `tuple` or `frozenset` of
            integer node indices, or string selector (`"U"`, `"SU"`,
            `"U/SU"`, `"SO"`, `"O"`, `"O+"`, `"O-"`, `"Spin"`, `"Pin"`,
            `"Pin+"`, `"Pin-"`, `"USp"`, `"G2"`, `"F4"`, `"E6"`, `"E6_Ad"`,
            `"E7"`, `"E7_Ad"`, `"Ad"`, `"E8"`, `"rebalancing"` / `"rebal"` /
            `"rebalanced"`, `"gauge"`, `"flavor"`, `"default"`, or `"all"`).

    Returns:
        int | tuple[int, ...] | str: Normalized integer node index, tuple of
        integer node indices, or canonical selector tag.

    Raises:
        ValueError: If `key` is an empty tuple/frozenset or an unrecognized
            string selector.
        TypeError: If `key` is not an `int`, `tuple`/`frozenset` of `int`, or
            `str` (or contains booleans).
    """
    if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        return int(key)
    if isinstance(key, (tuple, frozenset)):
        if len(key) == 0:
            raise ValueError(
                "Tuple or frozenset node_color dictionary key cannot be empty."
            )
        items_out: list[int] = []
        for elem in key:
            if isinstance(elem, bool) or not isinstance(
                elem, (int, np.integer)
            ):
                raise TypeError(
                    "Tuple or frozenset node_color key elements must be "
                    f"integers, got {elem!r} in {key!r}."
                )
            items_out.append(int(elem))
        if isinstance(key, frozenset):
            items_out.sort()
        return tuple(items_out)
    if isinstance(key, str):
        norm = _COLOR_MAP_KEY_ALIASES.get(key.strip().lower())
        if norm is not None:
            return norm
        raise ValueError(
            f"Unrecognized node_color dictionary key {key!r}. Expected an "
            "integer node index, a non-empty tuple of integer node indices, "
            "or one of 'U', 'SU', 'U/SU', 'SO', 'O', 'O+', 'O-', 'Spin', "
            "'Pin', 'Pin+', 'Pin-', 'USp', 'G2', 'F4', 'E6', 'E6_Ad', 'E7', "
            "'E7_Ad', 'Ad', 'E8', 'rebalancing', 'gauge', 'flavor', "
            "'default', or 'all'."
        )
    raise TypeError(
        f"Unsupported node_color dictionary key {key!r}; expected int, "
        "tuple[int, ...], frozenset[int], or str."
    )


def _resolve_node_color_overrides(
    quiver: Any,
    node_color: Any,
) -> dict[int, tuple[tuple[float, float, float, float], str | None]]:
    """Resolve user `node_color` overrides for each matched quiver node.

    Precedence for dictionary mappings: explicit scalar `node_id` > tuple or
    frozenset key containing `node_id` > `"rebalancing"` (when
    `is_rebalancing` is `True`) > exact global form (`f"{algebra}_{gf}"`,
    `gf`, `"O"`/`"Pin"`) > exact `algebra` > `"U/SU"` > role (`"flavor"` /
    `"gauge"`) > `"default"` / `"all"`. Nodes without an applicable override
    are omitted from the returned dictionary so callers can apply
    backend-specific defaults.

    Args:
        quiver (Any): Target `Quiver` instance.
        node_color (Any): `None`, a single color specification, a sequence of
            per-node color specifications aligned with `quiver.graph.nodes()`,
            or a mapping from node indices / index tuples / `"rebalancing"` /
            algebra names / roles to color specifications.

    Returns:
        dict[int, tuple[tuple[float, float, float, float], str | None]]:
        Mapping `{node_id: (rgba, tikz_direct)}` for all overridden nodes.

    Raises:
        ValueError: If a per-node `node_color` sequence does not match the
            number of nodes in `quiver`, or if any color specification or key
            is invalid.
        TypeError: If `node_color` or any mapping key has an invalid type.
    """
    if node_color is None:
        return {}

    graph_nodes = list(quiver.graph.nodes())
    if isinstance(node_color, Mapping):
        parsed_map: dict[
            int | str, tuple[tuple[float, float, float, float], str | None]
        ] = {}
        tuple_entries: list[
            tuple[
                tuple[int, ...],
                tuple[tuple[float, float, float, float], str | None],
            ]
        ] = []
        for raw_k, raw_v in node_color.items():
            if raw_v is None:
                continue
            norm_k = _normalize_color_dict_key(raw_k)
            parsed_col = _parse_color_spec(raw_v)
            if isinstance(norm_k, tuple):
                tuple_entries.append((norm_k, parsed_col))
            else:
                parsed_map[norm_k] = parsed_col

        resolved: dict[
            int, tuple[tuple[float, float, float, float], str | None]
        ] = {}
        for nid in graph_nodes:
            if nid in parsed_map:
                resolved[nid] = parsed_map[nid]
                continue
            matched_tup = next(
                (col for tup_k, col in tuple_entries if nid in tup_k),
                None,
            )
            if matched_tup is not None:
                resolved[nid] = matched_tup
                continue

            nd = quiver.graph.nodes[nid]["data"]
            role_key = "flavor" if nd.is_flavor else "gauge"
            candidates: list[int | str] = []
            if bool(getattr(nd, "is_rebalancing", False)):
                candidates.append("rebalancing")
            gf_nd = getattr(nd, "global_form", None)
            if gf_nd is not None:
                candidates.append(f"{nd.algebra}_{gf_nd}")
                candidates.append(gf_nd)
                if gf_nd in ("O+", "O-"):
                    candidates.append("O")
                elif gf_nd in ("Pin+", "Pin-"):
                    candidates.append("Pin")
            candidates.append(nd.algebra)
            if nd.algebra in ("U", "SU"):
                candidates.append("U/SU")
            candidates.extend([role_key, "default"])
            for cand in candidates:
                if cand in parsed_map:
                    resolved[nid] = parsed_map[cand]
                    break
        return resolved

    if isinstance(node_color, str) or _is_numeric_color_seq(node_color):
        uniform = _parse_color_spec(node_color)
        return dict.fromkeys(graph_nodes, uniform)

    if isinstance(node_color, Sequence) and not isinstance(
        node_color, (str, bytes)
    ):
        seq = list(node_color)
        if len(seq) != len(graph_nodes):
            raise ValueError(
                f"Sequence node_color length ({len(seq)}) must match the "
                f"number of quiver nodes ({len(graph_nodes)})."
            )
        return {
            nid: _parse_color_spec(col)
            for nid, col in zip(graph_nodes, seq, strict=True)
            if col is not None
        }

    raise TypeError(
        f"Unsupported node_color {node_color!r}. Expected None, a color "
        "string, an RGB/RGBA tuple, a sequence of per-node colors, or a dict."
    )


def _tikz_angular_clearance_deg(
    cand_deg: float, inc_angles_deg: Sequence[float]
) -> float:
    """Return the minimum angular distance in degrees to any incident ray.

    Args:
        cand_deg (float): Candidate cardinal direction angle in degrees.
        inc_angles_deg (Sequence[float]): Incident ray angles in degrees.

    Returns:
        float: Minimum wrapped distance in `[0.0, 180.0]` rounded to `1e-4`.
    """
    if not inc_angles_deg:
        return 180.0
    min_d = 180.0
    for ang in inc_angles_deg:
        diff = abs(cand_deg - ang) % 360.0
        if diff > 180.0:
            diff = 360.0 - diff
        if diff < min_d:
            min_d = diff
    return round(min_d, 4)


def _choose_tikz_label_direction(
    y_coord: float,
    inc_angles_deg: Sequence[float],
) -> str:
    """Select a cardinal TikZ `label=` anchor avoiding incident edges.

    Horizontal-spine nodes (`|y| <= 1e-6`) default to `"below"` and off-spine
    nodes (`|y| > 1e-6`) default to `"right"` whenever that default clears
    every incident edge, loop, or hyperedge spoke by at least `35` degrees.
    When an incident ray lies within `< 35` degrees of the default direction
    (such as a leftward star branch pointing back right toward its hub), picks
    the cardinal anchor maximizing minimum angular clearance.

    Args:
        y_coord (float): Vertical TikZ coordinate `y` of the node.
        inc_angles_deg (Sequence[float]): Outward angles in degrees of all
            incident edges, self-loops, and hyperedge spokes at the node.

    Returns:
        str: Cardinal TikZ label direction (`"below"`, `"right"`, `"above"`,
        or `"left"`).
    """
    # Treat |y| <= 1e-6 as the y = 0 horizontal backbone up to float rounding.
    is_off_spine = abs(y_coord) > 1e-6
    default_dir = "right" if is_off_spine else "below"
    default_deg = 0.0 if is_off_spine else -90.0
    if _tikz_angular_clearance_deg(default_deg, inc_angles_deg) >= 35.0:
        return default_dir

    candidates = (
        (("above", 90.0), ("left", 180.0), ("below", -90.0), ("right", 0.0))
        if is_off_spine
        else (
            ("below", -90.0),
            ("right", 0.0),
            ("above", 90.0),
            ("left", 180.0),
        )
    )
    best_dir = default_dir
    best_clr = -1.0
    for cand_name, cand_deg in candidates:
        clr = _tikz_angular_clearance_deg(cand_deg, inc_angles_deg)
        if clr > best_clr:
            best_clr = clr
            best_dir = cand_name
    return best_dir


def _export_quiver_tikz(
    quiver: Any,
    include_preamble: bool = False,
    baseline: str = "0",
    font: str = r"\footnotesize",
    style: str = "hanany-witten",
    scale: float = 1.5,
    show_excess: bool = False,
    filename: str | None = None,
    node_color: Any = None,
) -> str:
    r"""Generate a LaTeX TikZ code block representing the quiver diagram.

    Args:
        quiver (Any): `Quiver` instance (or linear quiver string) to export.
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
        node_color (Any, optional): Custom node fill color specification
            (uniform color, per-node sequence, or dictionary keyed by node ID,
            non-empty tuple/frozenset of node IDs, `"rebalancing"`, algebra
            `"U"`, `"SU"`, `"U/SU"`, `"SO"`, `"USp"`, `"G2"`, `"F4"`, `"E6"`,
            `"E7"`, `"E8"`, role `"gauge"`, `"flavor"`, or `"default"` /
            `"all"`). Accepts `xcolor` base and `dvipsnames` names,
            `"color1!p[!color2]"` mixes, HTML hex strings (`"#RRGGBB"`), 8-bit
            integer RGB triples `(R, G, B)` in `[0, 255]`, or normalized float
            RGB triples `(r, g, b)` in `[0.0, 1.0]`. Base `xcolor`
            names/mixes emit `fill=<name>` directly; HTML, RGB, and
            `dvipsnames` specs emit scoped `\definecolor` declarations inside
            the `tikzpicture` environment. Defaults to `None` (opaque `"red"`
            for `SO`, opaque `"blue"` for `USp`, `"green!35"` for exceptional
            `G2`..`E8` nodes, and `"white"` or `"cyan!15"` for `U`/`SU`).

    Returns:
        str: Complete TikZ `tikzpicture` source block.
    """
    if isinstance(quiver, str):
        from .quiver import Quiver as _Quiver

        quiver = _Quiver(quiver)

    from . import physics

    if show_excess and hasattr(quiver, "compute_excess"):
        physics.compute_excess(quiver)

    overrides = _resolve_node_color_overrides(quiver, node_color)
    pos = _compute_tikz_positions(quiver, scale=scale)
    if hasattr(quiver, "to_packed_quiver"):
        quiver = quiver.to_packed_quiver()

    node_ids = sorted(quiver.graph.nodes())

    header = rf"\begin{{tikzpicture}}[baseline={baseline},font={font}]"
    definecolor_lines: list[str] = []
    hex_to_tikz_name: dict[str, str] = {}
    node_lines: list[str] = []

    # Precompute hyperedge hub coordinates so node label anchors also avoid
    # hyperedge spokes; stagger multiple hubs on a 3x3 grid (0.12 * scale step)
    # and lift by 0.35 * scale if a centroid lands on an existing node.
    resolved_hyperedges: list[
        tuple[int, dict[str, Any], list[int], float, float]
    ] = []
    for he_idx, he in enumerate(physics._get_quiver_hyperedges(quiver)):
        he_nodes = [u for u in he.get("nodes", ()) if u in pos]
        if len(he_nodes) < 2:
            continue
        cx = sum(pos[u][0] for u in he_nodes) / len(he_nodes)
        cy = sum(pos[u][1] for u in he_nodes) / len(he_nodes)
        if he_idx > 0:
            cx += 0.12 * scale * ((he_idx % 3) - 1)
            cy += 0.12 * scale * (((he_idx // 3) % 3) - 1)
        if any(
            abs(cx - px) < 0.08 * scale and abs(cy - py) < 0.08 * scale
            for px, py in pos.values()
        ):
            cy += 0.35 * scale
        resolved_hyperedges.append(
            (he_idx, he, he_nodes, round(cx, 3), round(cy, 3))
        )

    # Select cardinal label anchors: horizontal-spine nodes (|y| <= 1e-6)
    # default to "below" and off-spine nodes default to "right", switching to
    # the widest-clearance cardinal side if an edge lies within < 35 deg.
    dec_group_colors: dict[str, str] = {
        str(grp["id"]): str(grp["color"])
        for grp in getattr(quiver, "decoration_groups", [])
        if grp.get("id") is not None and grp.get("color")
    }
    distinct_decs = {
        getattr(quiver.graph.nodes[n]["data"], "decoration", None)
        for n in node_ids
    } - {None}

    for i in node_ids:
        nd = quiver.graph.nodes[i]["data"]
        x, y = pos.get(i, (0.0, 0.0))
        shape = "sqnode" if nd.is_flavor else "node"
        inc_angles_deg: list[float] = []
        for nb in quiver.graph.neighbors(i):
            if nb == i:
                # TikZ self-loops exit upward (`out=45, in=135` around +90 deg).
                inc_angles_deg.append(90.0)
            elif nb in pos:
                nx_x, nx_y = pos[nb]
                if math.hypot(nx_x - x, nx_y - y) > 1e-9:
                    inc_angles_deg.append(
                        math.degrees(math.atan2(nx_y - y, nx_x - x))
                    )
        for _he_idx, _he, he_nodes, hx, hy in resolved_hyperedges:
            if i in he_nodes and math.hypot(hx - x, hy - y) > 1e-9:
                inc_angles_deg.append(math.degrees(math.atan2(hy - y, hx - x)))
        lbl_dir = _choose_tikz_label_direction(y, inc_angles_deg)
        gf_nd = getattr(nd, "global_form", None)
        dt_nd = getattr(nd, "discrete_theta", None)
        dec_nd = getattr(nd, "decoration", None)
        if (
            nd.algebra in ("SU", "G2", "F4", "E6", "E7", "E8")
            or dt_nd is not None
            or gf_nd is not None
        ):
            base_lbl = nd.latex.strip("[]")
        else:
            base_lbl = f"{nd.N}"
        if dec_nd is not None and len(distinct_decs) > 1:
            base_lbl = f"{base_lbl}^{{\\scriptscriptstyle ({dec_nd})}}"
        lbl_text = f"${base_lbl}$"
        if show_excess and not nd.is_flavor and nd.excess_number is not None:
            lbl_text = f"${base_lbl}\\,(e={nd.excess_number})$"

        color_attr = ""
        if i in overrides:
            rgba_ov, tikz_direct = overrides[i]
            if tikz_direct is not None:
                color_attr = f",fill={tikz_direct}"
            else:
                hex_code = (
                    f"{round(rgba_ov[0] * 255):02X}"
                    f"{round(rgba_ov[1] * 255):02X}"
                    f"{round(rgba_ov[2] * 255):02X}"
                )
                cname = hex_to_tikz_name.get(hex_code)
                if cname is None:
                    cname = f"mqcol{len(hex_to_tikz_name) + 1}"
                    hex_to_tikz_name[hex_code] = cname
                    definecolor_lines.append(
                        f"    \\definecolor{{{cname}}}{{HTML}}{{{hex_code}}}"
                    )
                color_attr = f",fill={cname}"
        elif dec_nd is not None and dec_nd in dec_group_colors:
            rgba_dc, tikz_dc = _parse_color_spec(dec_group_colors[dec_nd])
            if tikz_dc is not None:
                color_attr = f",fill={tikz_dc}"
            else:
                hex_dc = (
                    f"{round(rgba_dc[0] * 255):02X}"
                    f"{round(rgba_dc[1] * 255):02X}"
                    f"{round(rgba_dc[2] * 255):02X}"
                )
                cname_dc = hex_to_tikz_name.get(hex_dc)
                if cname_dc is None:
                    cname_dc = f"mqcol{len(hex_to_tikz_name) + 1}"
                    hex_to_tikz_name[hex_dc] = cname_dc
                    definecolor_lines.append(
                        f"    \\definecolor{{{cname_dc}}}{{HTML}}{{{hex_dc}}}"
                    )
                color_attr = f",fill={cname_dc}"
        elif nd.algebra == "SO":
            color_attr = ",fill=red"
        elif nd.algebra == "USp":
            color_attr = ",fill=blue"
        elif nd.algebra in ("G2", "F4", "E6", "E7", "E8"):
            color_attr = ",fill=green!35"
        elif dec_nd is not None:
            color_attr = ",fill=orange!25"
        elif style == "colored" and not nd.is_flavor:
            color_attr = ",fill=cyan!15"

        dec_attr = ",double" if dec_nd is not None else ""
        node_lines.append(
            f"    \\node[{shape}, label={lbl_dir}:{{{lbl_text}}}"
            f"{color_attr}{dec_attr}] (n{i}) at ({x}, {y}) {{}};"
        )

    lines = [header, *definecolor_lines, *node_lines]

    rep_tex_map = {
        "fundamental": r"\text{fund}",
        "antifundamental": r"\overline{\text{fund}}",
        "adjoint": r"\text{adj}",
        "antisymmetric": r"\Lambda^2",
        "symmetric": r"\mathrm{Sym}^2",
        "determinant": r"\det",
    }
    for edge in quiver.edges:
        if isinstance(edge[0], (tuple, list)):
            continue
        u, v, w = edge
        nd_u = quiver.graph.nodes[u]["data"]
        nd_v = quiver.graph.nodes[v]["data"]
        if u == v:
            self_ch = physics._unpack_self_loop_channels(w, nd_u.algebra)
            is_bare_q2 = (
                len(self_ch) == 1
                and self_ch[0][0] == 1
                and abs(self_ch[0][1]) == 2
                and self_ch[0][2] is None
                and not self_ch[0][3]
            )
            has_q2 = any(abs(q_c) == 2 for _, q_c, _, _ in self_ch)
            snake_opt = "[snake it]" if has_q2 else ""
            if self_ch == [(1, 1, None, False)] or is_bare_q2:
                lines.append(
                    f"    \\draw{snake_opt} (n{u}) "
                    f"to[out=45, in=135, loop, min distance=5mm] (n{u});"
                )
            else:
                loop_parts: list[str] = []
                for m_c, q_c, r_c, tr_c in self_ch:
                    if m_c <= 0:
                        continue
                    if r_c is None and not tr_c:
                        tok = (
                            str(m_c)
                            if q_c == 1
                            else (
                                f"{m_c}\\,(q={q_c})" if m_c > 1 else f"q={q_c}"
                            )
                        )
                    else:
                        rt = rep_tex_map.get(r_c or "adjoint", r_c or "adj")
                        if tr_c:
                            rt = rf"{rt}_{{0}}"
                        if q_c != 1:
                            rt = rf"{rt}(q={q_c})"
                        tok = f"{m_c}\\,{rt}" if m_c > 1 else rt
                    loop_parts.append(tok)
                loop_lbl = "+".join(loop_parts)
                lines.append(
                    f"    \\draw{snake_opt} (n{u}) "
                    f"to[out=45, in=135, loop, min distance=5mm] "
                    f"node[above] {{$\\scriptstyle {loop_lbl}$}} (n{u});"
                )
        else:
            chans = physics._unpack_edge_channels(
                w, u, v, nd_u.is_flavor, nd_v.is_flavor
            )
            if len(chans) == 1:
                mult, q0, q1 = chans[0]
                if (q0, q1) == (1, 1):
                    if mult == 1:
                        lines.append(f"    \\draw (n{u}) -- (n{v});")
                    else:
                        lines.append(
                            f"    \\draw (n{u}) -- node[midway, above] "
                            f"{{${mult}$}} (n{v});"
                        )
                elif (
                    mult == 1
                    and q0 * q1 > 0
                    and sorted((abs(q0), abs(q1))) == [1, 2]
                ):
                    lines.append(f"    \\draw[snake it] (n{u}) -- (n{v});")
                else:
                    lbl = (
                        f"({q0},{q1})"
                        if mult == 1
                        else f"{mult}\\times({q0},{q1})"
                    )
                    lines.append(
                        f"    \\draw (n{u}) -- node[midway, above] "
                        f"{{$\\scriptstyle {lbl}$}} (n{v});"
                    )
            else:
                lbl = "+".join(
                    f"({c[1]},{c[2]})"
                    if c[0] == 1
                    else f"{c[0]}\\times({c[1]},{c[2]})"
                    for c in chans
                )
                lines.append(
                    f"    \\draw (n{u}) -- node[midway, above] "
                    f"{{$\\scriptstyle {lbl}$}} (n{v});"
                )

    for he_idx, he, he_nodes, cx_r, cy_r in resolved_hyperedges:
        mult_he = int(he.get("multiplicity", 1))
        hub_lbl = (
            f", label=above:{{$\\scriptstyle {mult_he}$}}"
            if mult_he > 1
            else ""
        )
        lines.append(
            f"    \\node[circle, fill=black, inner sep=1.2pt{hub_lbl}] "
            f"(he{he_idx}) at ({cx_r}, {cy_r}) {{}};"
        )
        draw_opt = "[dashed]" if he.get("matter") == "half" else ""
        for u_leg in he_nodes:
            lines.append(f"    \\draw{draw_opt} (he{he_idx}) -- (n{u_leg});")

    fh = int(getattr(quiver, "free_hypers", 0))
    if quiver.n == 0:
        if fh > 0:
            lines.append(
                f"    \\node at (0.0, 0.0) "
                f"{{$\\\\varnothing\\\\; (+{fh}\\\\text{{ free}})$}};".replace(
                    "\\\\", "\\"
                )
            )
        else:
            lines.append(r"    \node at (0.0, 0.0) {$\varnothing$};")
    elif fh > 0 and pos:
        noun = "free hyper" if fh == 1 else "free hypers"
        # Offset decoupled free-hyper text 0.6 * scale past the rightmost
        # node so it clears node rims and right-hand node labels.
        max_x = max(coords[0] for coords in pos.values())
        lines.append(
            f"    \\node[right] at ({round(max_x + 0.6 * scale, 3)}, 0.0) "
            f"{{$+\\,{fh}\\text{{ {noun}}}$}};"
        )

    lines.append(r"\end{tikzpicture}")
    tikz_code = "\n".join(lines)
    if include_preamble:
        tikz_code = tikz_preamble() + "\n\n" + tikz_code

    if filename is not None:
        with open(filename, "w", encoding="utf-8") as fh_out:
            fh_out.write(tikz_code + "\n")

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
    node_color: Any = None,
    *,
    layout: str = "hierarchical",
    show_dim: bool = True,
) -> str:
    r"""Export a Quiver or diagram to a LaTeX TikZ `tikzpicture` code block.

    Args:
        quiver (Quiver | BaseDiagram | str): The quiver (or linear quiver
            string, `HasseDiagram`, or `DeformerDiagram`) to export.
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
        node_color (Any, optional): Custom node fill color specification
            (single color, per-node sequence, or dictionary keyed by node ID,
            non-empty tuple/frozenset of node IDs, `"rebalancing"`, algebra
            `"U"`, `"SU"`, `"U/SU"`, `"SO"`, `"USp"`, `"G2"`, `"F4"`, `"E6"`,
            `"E7"`, `"E8"`, role `"gauge"`, `"flavor"`, or `"default"` /
            `"all"`). Supports `xcolor` base and `dvipsnames` names,
            `"color1!p[!color2]"` mixes, HTML hex codes (`"#RRGGBB"`), 8-bit
            integer RGB triples `(R, G, B)` in `[0, 255]`, and normalized float
            RGB triples `(r, g, b)` in `[0.0, 1.0]`. Base `xcolor`
            names/mixes emit `fill=<name>` directly, whereas HTML, RGB, and
            `dvipsnames` colors emit scoped `\definecolor` lines inside the
            `tikzpicture` block. Defaults to None (opaque `"red"` for `SO`,
            opaque `"blue"` for `USp`, and `"green!35"` for exceptional
            `G2`..`E8` nodes).
        layout (str, optional): Diagram layout mode (`"hierarchical"`,
            `"dimension"`, `"dim_cb"`, `"dim_hb"`, `"circular"`, or
            `"spring"`) forwarded when `quiver` is a `BaseDiagram`. Defaults
            to `"hierarchical"`.
        show_dim (bool, optional): Whether to include `(d=...)` dimension
            badges inside diagram node labels when `quiver` is a
            `BaseDiagram`. Defaults to `True`.

    Returns:
        str: Complete TikZ `tikzpicture` source string.
    """
    from .diagrams.base import BaseDiagram as _BaseDiagram
    from .union import QuiverUnion as _QuiverUnion

    if isinstance(quiver, _QuiverUnion):
        return quiver.to_tikz(
            include_preamble=include_preamble,
            baseline=baseline,
            font=font,
            style=style,
            scale=scale,
            show_excess=show_excess,
            filename=filename,
            node_color=node_color,
        )
    if isinstance(quiver, _BaseDiagram):
        return quiver.to_tikz(
            layout=layout,
            include_preamble=include_preamble,
            baseline=baseline,
            font=font,
            scale=scale,
            show_dim=show_dim,
            filename=filename,
            node_color=node_color,
        )
    return _export_quiver_tikz(
        quiver,
        include_preamble=include_preamble,
        baseline=baseline,
        font=font,
        style=style,
        scale=scale,
        show_excess=show_excess,
        filename=filename,
        node_color=node_color,
    )


class MqtoolsWarning(UserWarning):
    """Warning category for non-fatal `mqtools` consistency checks.

    Subclasses `UserWarning` so standard `UserWarning` filters continue to
    match. Filtering on `category=MqtoolsWarning` silences `mqtools`
    diagnostics across interactive notebooks and batch pipelines regardless of
    caller `stacklevel`, leaving warnings from external libraries untouched.
    """


_GLOBAL_WARNINGS_ENABLED: bool = True
_WARNINGS_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_mqtools_warnings_enabled", default=True
)


def _are_warnings_enabled(warn: bool = True) -> bool:
    """Check whether `mqtools` `UserWarning` emission is currently active.

    Args:
        warn (bool, optional): Per-call warning flag. Defaults to `True`.

    Returns:
        bool: `True` when per-call, scoped, and session-wide gates are enabled.
    """
    return bool(warn and _GLOBAL_WARNINGS_ENABLED and _WARNINGS_CTX.get())


def _emit_user_warning(
    message: str,
    *,
    warn: bool = True,
    stacklevel: int = 2,
) -> None:
    """Emit an `MqtoolsWarning` if per-call, scoped, and global gates permit.

    Args:
        message (str): Diagnostic warning text.
        warn (bool, optional): Per-call warning flag. Defaults to `True`.
        stacklevel (int, optional): Caller stack offset relative to the public
            entry point invoking `_emit_user_warning`. Defaults to `2`.
    """
    if not _are_warnings_enabled(warn):
        return
    warnings.warn(message, MqtoolsWarning, stacklevel=stacklevel + 1)


def set_warnings(enabled: bool = True) -> bool:
    """Set the session-wide `mqtools` `UserWarning` state.

    Toggles global emission of `MqtoolsWarning` diagnostics across Higgs branch
    dimension and Hilbert series evaluators, `'Ugly'` and `'Bad'` Coulomb
    branch balance checks, mixed Coulomb refinement, wreathed symmetry-breaking
    `decoupling_node` fallbacks, plethystic logarithms, and quiver deformation
    rebalancing. Passing `enabled=False` suppresses `stderr` warning output
    during batch or database pipelines; passing `enabled=True` restores default
    warning emission.

    Args:
        enabled (bool, optional): Target session-wide warning state. Defaults
            to `True`.

    Returns:
        bool: Updated session-wide warning state.
    """
    global _GLOBAL_WARNINGS_ENABLED
    _GLOBAL_WARNINGS_ENABLED = bool(enabled)
    return _GLOBAL_WARNINGS_ENABLED


class _MuteWarningsContext:
    """Scoped context manager suppressing diagnostic `MqtoolsWarning` output.

    Silences non-fatal `mqtools` physical diagnostics inside a `with` block
    without altering return values (such as `None` for undefined Higgs branch
    quantities or `SeriesResult` objects) or masking warnings from external
    packages.
    """

    def __init__(self) -> None:
        """Initialize the context-manager state tokens."""
        self._token: contextvars.Token[bool] | None = None

    def __enter__(self) -> "_MuteWarningsContext":
        """Enter the muted context and suppress `MqtoolsWarning` emissions.

        Returns:
            _MuteWarningsContext: Active warning-suppression context manager.
        """
        self._token = _WARNINGS_CTX.set(False)
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_val: Any,
        exc_tb: Any,
    ) -> None:
        """Restore the prior warning context state on block exit.

        Args:
            exc_type (Any): Exception class raised inside the `with` block.
            exc_val (Any): Exception instance raised inside the `with` block.
            exc_tb (Any): Traceback associated with `exc_val`.
        """
        del exc_type, exc_val, exc_tb
        if self._token is not None:
            _WARNINGS_CTX.reset(self._token)
            self._token = None


def mute_warnings(*, permanent: bool = False) -> _MuteWarningsContext:
    """Suppress `MqtoolsWarning` (`UserWarning`) warnings.

    Silences non-fatal diagnostics (non-Lagrangian non-simply-laced bonds,
    incomplete Higgsing `n_H - n_V < 0`, F-term syzygy negativity, `'Ugly'` and
    `'Bad'` Coulomb branch balance checks, mixed orthosymplectic-unitary `Z_2`
    Coulomb refinement, wreathed symmetry-breaking `decoupling_node` fallbacks,
    `c_0 != 1` plethystic normalization, and `U(m)` rebalancing remainder
    checks). Used as a context manager (`with mute_warnings():`), restores the
    previous warning state on exit; when `permanent=True`, disables `mqtools`
    warning output across the active Python session until `set_warnings(True)`
    is called.

    Args:
        permanent (bool, optional): If `True`, disable `mqtools` warnings
            session-wide immediately in addition to returning a reusable
            context manager. Defaults to `False`.

    Returns:
        _MuteWarningsContext: Context manager suppressing `MqtoolsWarning`
        inside a `with` statement.
    """
    if permanent:
        set_warnings(False)
    return _MuteWarningsContext()


__all__ = [
    "MqtoolsWarning",
    "dual_partition",
    "mute_warnings",
    "set_warnings",
    "sort_algebra_labels",
    "symbols",
    "tikz_preamble",
    "to_tikz",
    "var",
]
