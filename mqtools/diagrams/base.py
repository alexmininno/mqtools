"""Base classes and plotting foundations for quiver transition diagrams.

Provides graph-building workflows, layout engines, and Matplotlib rendering
utilities for hierarchical moduli space directed graphs.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx

from ..physics import dim_hb as _dim_hb
from ..plotting import _resolve_quiver_layout, _safe_plt_show
from ..quiver import Quiver
from ..utils import (
    _is_numeric_color_seq,
    _parse_color_spec,
    sort_algebra_labels,
    tikz_preamble,
)


if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _strip_slice_decorations(raw: str) -> tuple[int, str]:
    """Extract `(multiplicity, core_token)` from a raw slice label.

    Handles `(k)S`, `kS`, `k*S`, `k(S)`, `[kS]^+`, `[kS]^++`, `(S)`, trailing
    `(xN)`, and `_OS` / `_framed` / `_electric` / `_KP` suffixes.

    Args:
        raw (str): Raw transition slice label.

    Returns:
        tuple[int, str]: Positive integer union multiplicity and stripped core
        slice identifier.
    """
    s = raw.strip()
    if not s:
        return 1, ""

    mult = 1
    m_x = re.match(r"^(.*?)\s*\(x(\d+)\)$", s)
    if m_x:
        s = m_x.group(1).strip()
        mult *= int(m_x.group(2))

    m_brk = re.match(r"^\[(.+)\]\^\++$", s)
    if m_brk:
        s = m_brk.group(1).strip()

    while True:
        m_par = re.match(r"^\(([^()]+)\)$", s)
        if m_par:
            s = m_par.group(1).strip()
        else:
            break

    m_kp = re.match(r"^\((\d+)\)\s*(.+)$", s)
    if m_kp:
        mult *= int(m_kp.group(1))
        s = m_kp.group(2).strip()
    else:
        m_np = re.match(r"^(\d+)\(([^()]+)\)$", s)
        if m_np:
            mult *= int(m_np.group(1))
            s = m_np.group(2).strip()
        else:
            m_lead = re.match(r"^(\d+)\s*\*?\s*([A-Za-z].*)$", s)
            if m_lead:
                mult *= int(m_lead.group(1))
                s = m_lead.group(2).strip()

    while True:
        m_par2 = re.match(r"^\(([^()]+)\)$", s)
        if m_par2:
            s = m_par2.group(1).strip()
        else:
            break

    for suf in ("_OS", "_os", "_framed", "_electric", "_KP", "_sub"):
        if s.endswith(suf) and len(s) > len(suf):
            s = s[: -len(suf)].strip()

    return mult, s


def _canonical_slice_keys(label: str) -> frozenset[str]:
    """Map a raw KP, decorated, decay, or FJLS slice label to synonym keys.

    Normalizes affine Cartan labels (`A1^(1) -> A1`, `Ak^(1) -> ak`, etc.),
    low-rank coincidences (`a1 == c1 == A1`, `b2 == c2`, `d3 == a3`,
    `D3 == A3`, `D2 == 2A1`), Kleinian outer-automorphism FJLS forms
    (`Bk == A_{2k-1}^+`, `Ck == D_{k+1}^+`, `F4 == E6^+`, `G2 == D4^++`),
    cone-union notations (`2A1 == [2A1]^+ == (2)A1`, `3A1 == [3A1]^++`), and
    exotic slice synonyms (`m == A0`, `h_{2,2} == a2/S2`, `cg2 == ac_2 == a2^+`,
    `ac_k == ak^+`, `ae6 == e6^+`, `ag2 == d4^++ / chi`, `Y(4) == tau`).

    Args:
        label (str): Candidate slice label string.

    Returns:
        frozenset[str]: Non-empty set of canonical equivalence keys (or empty
        frozenset if `label` is blank).
    """
    mult, core = _strip_slice_decorations(label)
    if not core:
        return frozenset()

    s = core.replace(" ", "")

    # Affine untwisted & twisted Dynkin labels -> minimal-orbit slice tokens
    m_aff = re.match(r"^([A-Za-z]+)_?(\d+)\^\((\d+)\)$", s)
    if m_aff:
        fam = m_aff.group(1).upper()
        rk = int(m_aff.group(2))
        tw = int(m_aff.group(3))
        if tw == 1:
            if fam in ("A", "C") and rk == 1:
                s = "A1"
            elif fam == "B" and rk == 2:
                s = "c2"
            elif fam == "D" and rk == 3:
                s = "a3"
            else:
                s = f"{fam.lower()}{rk}"
        elif tw == 2:
            if fam == "A":
                s = "A1" if rk == 1 else f"a{rk}"
            elif fam == "D":
                s = "a3" if rk == 3 else f"d{rk}"
            elif fam == "E" and rk == 6:
                s = "e6"
        elif tw == 3 and fam == "D" and rk == 4:
            s = "d4"

    # Exotic & non-normal FJLS / ElementarySliceQuivers synonyms
    if s in ("m", "A0", "A_0"):
        keys = {"m"}
    elif s == "m'":
        keys = {"m'"}
    elif s in ("Y(4)", "tau"):
        keys = {"tau"}
    elif s == "mu":
        keys = {"mu"}
    elif s in ("chi",):
        keys = {"chi", "ag2_chi"}
    elif s in ("d4^++", "d_4^++"):
        keys = {"d4^++", "ag2_d4pp"}
    elif s in ("ag2", "ag_2"):
        keys = {"ag2", "ag2_chi", "ag2_d4pp"}
    elif s in ("cg2", "cg_2", "ac_2", "ac2", "a2^+", "a_2^+"):
        keys = {"a2^+"}
    elif s in ("ae6", "ae_6", "e6^+", "e_6^+"):
        keys = {"e6^+"}
    elif s in ("cf4", "cf_4", "f4^+", "f_4^+"):
        keys = {"f4^+"}
    elif re.match(r"^(?:ac_?|a_?)(\d+)\+?$", s) and (
        s.startswith("ac") or s.endswith("^+")
    ):
        m_ack = re.match(r"^(?:ac_?|a_?)(\d+)(?:\^\+)?$", s)
        rk_ac = int(m_ack.group(1)) if m_ack else 2
        keys = {"A1"} if rk_ac == 1 else {f"a{rk_ac}^+"}
    elif re.match(r"^h_?\{?(\d+),(\d+)\}?$", s):
        m_h = re.match(r"^h_?\{?(\d+),(\d+)\}?$", s)
        k_h = int(m_h.group(1)) if m_h else 2
        l_h = int(m_h.group(2)) if m_h else 2
        keys = {f"h_{k_h}_{l_h}"}
        if l_h == 2:
            keys.add(f"a{k_h}/S2")
    elif re.match(r"^a_?(\d+)/S_?(\d+)$", s):
        m_orb = re.match(r"^a_?(\d+)/S_?(\d+)$", s)
        k_o = int(m_orb.group(1)) if m_orb else 2
        l_o = int(m_orb.group(2)) if m_orb else 2
        keys = {f"a{k_o}/S{l_o}"}
        if l_o == 2:
            keys.add(f"h_{k_o}_2")
    elif s in ("E6^+", "E_6^+", "F4", "F_4"):
        keys = {"F4"}
    elif s in ("D4^++", "D_4^++", "G2", "G_2"):
        keys = {"G2"}
    elif re.match(r"^A_?(\d+)\^\+$", s):
        m_ap = re.match(r"^A_?(\d+)\^\+$", s)
        rk_ap = int(m_ap.group(1)) if m_ap else 1
        if rk_ap % 2 == 1 and rk_ap >= 3:
            b_rk = (rk_ap + 1) // 2
            keys = {"B2", "C2"} if b_rk == 2 else {f"B{b_rk}"}
        else:
            keys = {f"A{rk_ap}^+"}
    elif re.match(r"^D_?(\d+)\^\+$", s):
        m_dp = re.match(r"^D_?(\d+)\^\+$", s)
        rk_dp = int(m_dp.group(1)) if m_dp else 3
        c_rk = rk_dp - 1
        if c_rk == 1:
            keys = {"A1"}
        elif c_rk == 2:
            keys = {"B2", "C2"}
        else:
            keys = {f"C{c_rk}"}
    else:
        s_clean = s.replace("{", "").replace("}", "").replace("_", "")
        m_kl = re.match(r"^([ABCDEFG])(\d+)$", s_clean)
        m_mn = re.match(r"^([abcdefg])(\d+)$", s_clean)
        if m_kl:
            fam_k, rk_k = m_kl.group(1), int(m_kl.group(2))
            if fam_k in ("A", "B", "C") and rk_k == 1:
                keys = {"A1"}
            elif fam_k == "D" and rk_k == 2:
                mult *= 2
                keys = {"A1"}
            elif fam_k == "D" and rk_k == 3:
                keys = {"A3"}
            elif fam_k in ("B", "C") and rk_k == 2:
                keys = {"B2", "C2"}
            else:
                keys = {f"{fam_k}{rk_k}"}
        elif m_mn:
            fam_m, rk_m = m_mn.group(1), int(m_mn.group(2))
            if fam_m in ("a", "b", "c") and rk_m == 1:
                keys = {"A1"}
            elif fam_m == "d" and rk_m == 2:
                mult *= 2
                keys = {"A1"}
            elif fam_m == "d" and rk_m == 3:
                keys = {"a3"}
            elif fam_m in ("b", "c") and rk_m == 2:
                keys = {"c2"}
            else:
                keys = {f"{fam_m}{rk_m}"}
        else:
            keys = {s_clean}

    if mult > 1:
        return frozenset(f"{mult}*{k}" for k in keys)
    return frozenset(keys)


def _slices_equivalent(slice_a: str, slice_b: str) -> bool:
    """Test whether two slice labels represent the same singularity geometry.

    Args:
        slice_a (str): First slice label (e.g. `"A1^(1)"`, `"2A1"`, `"Y(4)"`).
        slice_b (str): Second slice label (e.g. `"A1"`, `"[2A1]^+"`, `"tau"`).

    Returns:
        bool: `True` if `slice_a` and `slice_b` share a canonical slice key.
    """
    keys_a = _canonical_slice_keys(slice_a)
    keys_b = _canonical_slice_keys(slice_b)
    return bool(keys_a and keys_b and (keys_a & keys_b))


def _edge_slice_lists_equivalent(
    list_a: list[str] | tuple[str, ...],
    list_b: list[str] | tuple[str, ...],
) -> bool:
    """Check bijection equivalence between two multi-label edge slice lists.

    Args:
        list_a (list[str] | tuple[str, ...]): Slice labels on first edge.
        list_b (list[str] | tuple[str, ...]): Slice labels on second edge.

    Returns:
        bool: `True` if both lists are non-empty, have equal length, and admit
        a pairwise slice-equivalence matching.
    """
    if not list_a or not list_b or len(list_a) != len(list_b):
        return False
    if len(list_a) == 1:
        return _slices_equivalent(list_a[0], list_b[0])

    used = [False] * len(list_b)

    def _match_from(idx: int) -> bool:
        """Backtrack pairwise slice equivalence from index `idx`.

        Args:
            idx (int): Current index in `list_a`.

        Returns:
            bool: `True` if `list_a[idx:]` matches unused entries of `list_b`.
        """
        if idx == len(list_a):
            return True
        tok_a = list_a[idx]
        for j, tok_b in enumerate(list_b):
            if not used[j] and _slices_equivalent(tok_a, tok_b):
                used[j] = True
                if _match_from(idx + 1):
                    return True
                used[j] = False
        return False

    return _match_from(0)


def _is_stratification_edge(edata: dict[str, Any]) -> bool:
    """Return whether `edata` belongs to the moduli-space leaf stratification.

    Includes solid KP/decay edges, dual-mode `"both"` edges, dotted Higgs
    phase edges, and dashed `DecayAndFission` fission covering edges, while
    excluding external hyper-Kahler quotient jumps.

    Args:
        edata (dict[str, Any]): Edge attribute dictionary on `HasseDiagram`.

    Returns:
        bool: `True` if the edge is a moduli-space stratification transition.
    """
    style = edata.get("style", "solid")
    if style in ("solid", "both", "dotted"):
        return True
    return bool(
        edata.get("kind") == "fission" or edata.get("fission_types")
    )


def _extract_edge_slice_labels(edata: dict[str, Any]) -> list[str]:
    """Extract stratification slice labels from a diagram or orbit edge.

    Args:
        edata (dict[str, Any]): Edge attribute dictionary from `BaseDiagram`,
            `HasseDiagram`, `OrbitHasseDiagram`, or
            `NilpotentOrbitCatalog.closure_hasse_diagram`.

    Returns:
        list[str]: Ordered list of slice label strings on the edge.
    """
    if "slice" in edata and edata["slice"] is not None:
        return [str(edata["slice"])]
    if "fjls_slice" in edata and edata["fjls_slice"] is not None:
        return [str(edata["fjls_slice"])]
    if "kp_sig" in edata and edata["kp_sig"]:
        return [str(x) for x in edata["kp_sig"]]
    for key in (
        "kp_types",
        "higgs_types",
        "decay_types",
        "fission_types",
        "types",
    ):
        vals = edata.get(key)
        if vals:
            return [str(x) for x in vals]
    if "label" in edata and edata["label"] is not None:
        return [str(edata["label"])]
    return []


def _format_diagram_edge_label_latex(label: str) -> str:
    """Format a diagram transition label for LaTeX math mode inside TikZ.

    Args:
        label (str): Raw transition slice or deformation label (e.g. `"A3"`,
            `"A1^(1)"`, `"SU(2)"`, `"2A1"`, `"[2A1]^+"`, `"a2/S2"`, `"Y(4)"`,
            `"J_{2,3}"`, `"U(3)xU(2)"`, `"tau"`).

    Returns:
        str: LaTeX math-mode token with properly braced subscripts/superscripts.
    """
    s = label.strip()
    if not s:
        return ""
    m_mult = re.match(r"^(.*?)\s*\(x(\d+)\)$", s)
    if m_mult:
        base_tex = _format_diagram_edge_label_latex(m_mult.group(1))
        return f"{base_tex}\\; (\\times {m_mult.group(2)})"
    if re.match(r"^[A-Za-z]+\(\d+\)(?:\s*x\s*[A-Za-z]+\(\d+\))+$", s):
        parts = [p.strip() for p in re.split(r"\s*x\s*", s)]
        return "\\times".join(
            _format_diagram_edge_label_latex(p) for p in parts
        )
    if "/" in s:
        lhs, rhs = s.split("/", 1)
        return (
            f"{_format_diagram_edge_label_latex(lhs)}/"
            f"{_format_diagram_edge_label_latex(rhs)}"
        )
    m_brk_plus = re.match(r"^\[(.+)\]\^(\++)$", s)
    if m_brk_plus:
        inner_tex = _format_diagram_edge_label_latex(m_brk_plus.group(1))
        return f"[{inner_tex}]^{{{m_brk_plus.group(2)}}}"
    m_plus = re.match(r"^(.+?)\^(\++)$", s)
    if m_plus:
        inner_tex = _format_diagram_edge_label_latex(m_plus.group(1))
        return f"{inner_tex}^{{{m_plus.group(2)}}}"
    m_paren = re.match(r"^\(([^()]+)\)$", s)
    if m_paren:
        return f"({_format_diagram_edge_label_latex(m_paren.group(1))})"
    m_k_paren = re.match(r"^\((\d+)\)\s*(.+)$", s)
    if m_k_paren:
        rest_tex = _format_diagram_edge_label_latex(m_k_paren.group(2))
        return f"({m_k_paren.group(1)}){rest_tex}"
    m_num_paren = re.match(r"^(\d+)\(([^()]+)\)$", s)
    if m_num_paren:
        inner_tex = _format_diagram_edge_label_latex(m_num_paren.group(2))
        return f"{m_num_paren.group(1)}({inner_tex})"
    m_lead_k = re.match(r"^(\d+)\s*\*?\s*([A-Za-z\[\\].*)$", s)
    if m_lead_k:
        rest_tex = _format_diagram_edge_label_latex(m_lead_k.group(2))
        return f"{m_lead_k.group(1)}{rest_tex}"
    if s in ("tau", "mu", "chi"):
        return f"\\{s}"
    if s in ("m", "m'"):
        return s
    m_y = re.match(r"^Y\((\d+)\)$", s)
    if m_y:
        return f"\\mathcal{{Y}}({m_y.group(1)})"
    m_j = re.match(r"^J_?\{?(\d+,\d+)\}?$", s)
    if m_j:
        return f"\\mathcal{{J}}_{{{m_j.group(1)}}}"
    m_gslice = re.match(r"^(gb|gc|gd|cg|ag)_?(\d+)$", s)
    if m_gslice:
        return f"{m_gslice.group(1)}_{{{m_gslice.group(2)}}}"
    m_aff = re.match(r"^([A-Za-z]+)_?(\d+)\^\((\d+)\)$", s)
    if m_aff:
        return f"{m_aff.group(1)}_{{{m_aff.group(2)}}}^{{({m_aff.group(3)})}}"
    m_cartan = re.match(r"^([A-Za-z]+)(\d+)$", s)
    if m_cartan:
        return f"{m_cartan.group(1)}_{{{m_cartan.group(2)}}}"
    m_grp = re.match(r"^([A-Za-z]+)\((\d+)\)$", s)
    if m_grp:
        return f"\\mathrm{{{m_grp.group(1)}}}({m_grp.group(2)})"
    if "_" not in s or "_{" in s:
        return s
    base, sub = s.split("_", 1)
    if (
        len(base) >= 2
        and base[0].isalpha()
        and base[1:].isdigit()
        and not sub.isdigit()
    ):
        return f"{base[0]}_{{{base[1:]}}}^{{\\text{{{sub}}}}}"
    if sub.isdigit() or len(sub) == 1:
        return f"{base}_{{{sub}}}"
    return f"{base}_{{\\text{{{sub}}}}}"


def _short_diagonal_pill_offset(
    dx_px: float, dy_px: float
) -> tuple[float, float, str, str]:
    """Compute a shaft-clearing `7 pt` normal offset for a short diagonal edge.

    Chooses the upward-pointing unit normal `(nx_u, ny_u)` (`ny_u >= 0`) and
    matches horizontal/vertical text alignment to the normal quadrant so the
    entire horizontal pill box lies on one side of the directed shaft.

    Args:
        dx_px (float): Display-pixel horizontal delta `x_target - x_source`.
        dy_px (float): Display-pixel vertical delta `y_target - y_source`.

    Returns:
        tuple[float, float, str, str]: Offset `(off_x_pt, off_y_pt)` in points
        and `(ha, va)` text alignment strings.
    """
    seg_px = max(math.hypot(dx_px, dy_px), 1e-6)
    n1x, n1y = -dy_px / seg_px, dx_px / seg_px
    if n1y < -1e-6 or (abs(n1y) <= 1e-6 and n1x < 0.0):
        nx_u, ny_u = -n1x, -n1y
    else:
        nx_u, ny_u = n1x, n1y
    ha_str = "left" if nx_u >= 0.0 else "right"
    va_str = "bottom" if ny_u > 0.55 else "center"
    return (7.0 * nx_u, 7.0 * ny_u, ha_str, va_str)


def _normalize_diagram_key(key: int | str) -> int | str:
    """Normalize a diagram node identifier (e.g. `0`, `"Q0"`, `"0"`).

    Args:
        key (int | str): Diagram node key (integer ID or `"Q0"`/`"0"`
            string alias).

    Returns:
        int | str: Integer node ID if parseable, otherwise the original string
            key.
    """
    if isinstance(key, int):
        return key
    if isinstance(key, str):
        s = key.strip()
        if len(s) > 1 and s[0] in ("Q", "q") and s[1:].isdigit():
            return int(s[1:])
        if s.isdigit():
            return int(s)
    return key


class _TheoryStore(dict):
    """Dictionary mapping integer node IDs (and `'Q0'` aliases) to Quivers."""

    def __getitem__(self, key: int | str) -> Quiver:
        """Retrieves a stored quiver theory by integer ID or string alias.

        Args:
            key (int | str): Node ID or `"Q0"` string alias.

        Returns:
            Quiver: Stored quiver theory instance.
        """
        norm = _normalize_diagram_key(key)
        return super().__getitem__(norm)

    def __contains__(self, key: object) -> bool:
        """Checks whether a node ID or string alias exists in the store.

        Args:
            key (object): Candidate node ID or string alias.

        Returns:
            bool: True if the normalized key exists in the store.
        """
        if isinstance(key, (int, str)):
            norm = _normalize_diagram_key(key)
            return super().__contains__(norm)
        return super().__contains__(key)

    def get(self, key: int | str, default: Any = None) -> Any:
        """Returns the quiver theory for `key` if present, else `default`.

        Args:
            key (int | str): Node ID or `"Q0"` string alias.
            default (Any, optional): Fallback value when `key` is absent.
                Defaults to None.

        Returns:
            Any: Stored `Quiver` instance or `default`.
        """
        norm = _normalize_diagram_key(key)
        return super().get(norm, default)


class BaseDiagram:
    """Base class for hierarchical diagram generation.

    Maintains a directed graph of `Quiver` objects (theories), deduplicating
    nodes via Weisfeiler--Lehman hashing and isomorphism checks, and providing
    hierarchical, dimensional, circular, and spring layouts.
    """

    def __init__(
        self,
        quiver: Quiver,
        auto_build: bool = False,
        **build_kwargs: Any,
    ) -> None:
        """Initialize the diagram engine for a given parent quiver.

        Args:
            quiver (Quiver): The initial quiver defining the parent theory.
            auto_build (bool): If True, immediately call `self.build()` upon
                initialization. Defaults to False.
            **build_kwargs (Any): Default keyword arguments forwarded to
                `build` when built automatically or lazily.
        """
        self.quiver = quiver
        self._built: bool = False
        self._build_kwargs: dict[str, Any] = dict(build_kwargs)
        self.graph: nx.DiGraph = nx.DiGraph()
        self.theory_store: _TheoryStore = _TheoryStore()
        self.hash_map: dict[str, list[int]] = {}
        self._node_counter: int = 0
        if auto_build:
            self.build(**self._build_kwargs)

    def _reset_state(self) -> None:
        """Reset internal graph and theory stores before building."""
        self.graph = nx.DiGraph()
        self.theory_store = _TheoryStore()
        self.hash_map = {}
        self._node_counter = 0

    def _ensure_built(self) -> None:
        """Lazily build the diagram if it has not been constructed yet."""
        if (
            not self._built
            and len(self.theory_store) == 0
            and type(self) is not BaseDiagram
        ):
            self.build(**self._build_kwargs)

    @property
    def parent_quiver(self) -> Quiver:
        """Compatibility property for original `parent_quiver` access.

        Returns:
            Quiver: Root quiver theory of the diagram.
        """
        return self.quiver

    @property
    def diagram(self) -> nx.DiGraph:
        """Return the underlying NetworkX `DiGraph` (alias for `graph`).

        Returns:
            nx.DiGraph: Directed transition graph.
        """
        self._ensure_built()
        return self.graph

    @property
    def nodes(self) -> list[int]:
        """Return the list of node IDs in the diagram.

        Returns:
            list[int]: Integer node IDs in the diagram.
        """
        self._ensure_built()
        return list(self.graph.nodes())

    @property
    def edges(self) -> list[tuple[int, int, dict[str, Any]]]:
        """Return the list of directed transition edges `(u, v, data)`.

        Returns:
            list[tuple[int, int, dict[str, Any]]]: Directed edges with
                metadata dictionaries.
        """
        self._ensure_built()
        return [(u, v, dict(d)) for u, v, d in self.graph.edges(data=True)]

    @property
    def theories(self) -> _TheoryStore:
        """Return mapping of diagram node IDs (`0` or `'Q0'`) to Quivers.

        Returns:
            _TheoryStore: Dictionary-like mapping of node IDs to `Quiver`
                instances.
        """
        self._ensure_built()
        return self.theory_store

    def __len__(self) -> int:
        """Return the number of quiver theories in the diagram.

        Returns:
            int: Number of distinct quiver theories.
        """
        self._ensure_built()
        return len(self.theory_store)

    def __iter__(self) -> Iterator[int]:
        """Iterate over the integer node IDs in the diagram.

        Returns:
            Iterator[int]: Iterator over integer node IDs.
        """
        self._ensure_built()
        return iter(self.theory_store)

    def __contains__(self, key: int | str) -> bool:
        """Check whether a node ID (`0` or `'Q0'`) is in the diagram.

        Args:
            key (int | str): Node ID or `"Q0"` string alias.

        Returns:
            bool: True if the node exists in the diagram.
        """
        self._ensure_built()
        return key in self.theory_store

    def __getitem__(self, key: int | str) -> Quiver:
        """Retrieve a Quiver by integer ID `0` or string label `'Q0'`.

        Args:
            key (int | str): Node ID or `"Q0"` string alias.

        Returns:
            Quiver: Stored quiver theory instance.

        Raises:
            KeyError: If `key` is not present in the diagram.
        """
        self._ensure_built()
        if key not in self.theory_store:
            raise KeyError(
                f"Theory node {key!r} not found in {self.__class__.__name__}."
            )
        return self.theory_store[key]

    def _get_quiver_hash(self, quiver: Quiver) -> str:
        """Generate a Weisfeiler--Lehman graph hash for a quiver.

        Ignores `is_rebalancing` history flags so physically identical magnetic
        quivers reached along different subtraction paths deduplicate cleanly.

        Args:
            quiver (Quiver): Quiver theory to hash.

        Returns:
            str: Hexadecimal Weisfeiler--Lehman graph hash.
        """
        return quiver.get_wl_hash(include_rebalancing=False)

    def _are_isomorphic(self, quiver1: Quiver, quiver2: Quiver) -> bool:
        """Check whether two quivers are isomorphic ignoring `is_rebalancing`.

        Args:
            quiver1 (Quiver): First quiver theory.
            quiver2 (Quiver): Second quiver theory.

        Returns:
            bool: True if the two quivers are topologically isomorphic.
        """
        return quiver1.is_isomorphic(quiver2, include_rebalancing=False)

    def _find_existing_node(self, quiver: Quiver) -> int | None:
        """Searches for an existing node ID isomorphic to `quiver`.

        Args:
            quiver (Quiver): Candidate quiver theory.

        Returns:
            int | None: Matching integer node ID if present, otherwise None.
        """
        q_hash = self._get_quiver_hash(quiver)
        if q_hash not in self.hash_map:
            return None

        for node_id in self.hash_map[q_hash]:
            if self._are_isomorphic(quiver, self.theory_store[node_id]):
                return node_id
        return None

    def _add_quiver_node(self, quiver: Quiver) -> int:
        """Inserts `quiver` into the diagram or returns its existing node ID.

        Args:
            quiver (Quiver): Quiver theory to register.

        Returns:
            int: Assigned or existing integer node ID.
        """
        existing_id = self._find_existing_node(quiver)
        if existing_id is not None:
            return existing_id

        node_id = self._node_counter
        self._node_counter += 1

        self.theory_store[node_id] = quiver

        q_hash = self._get_quiver_hash(quiver)
        if q_hash not in self.hash_map:
            self.hash_map[q_hash] = []
        self.hash_map[q_hash].append(node_id)

        self.graph.add_node(node_id)
        return node_id

    def build(self, **kwargs: Any) -> BaseDiagram:
        """Construct the hierarchical directed graph of theories.

        Args:
            **kwargs (Any): Additional parameters for diagram generation.

        Raises:
            NotImplementedError: Subclasses must implement this method.
        """
        raise NotImplementedError("Subclasses must implement build.")

    def _get_levels(self) -> dict[int, int]:
        """Compute the topological level of each node in the directed graph.

        The level corresponds to the longest path from the source node (node
        0). In the presence of a cycle, the computation falls back to the
        shortest path length from the source.

        Returns:
            dict[int, int]: Dictionary mapping node IDs to their topological
            level.
        """
        if not self.graph.nodes:
            return {}
        levels: dict[int, int] = {}
        try:
            for node in nx.topological_sort(self.graph):
                preds = list(self.graph.predecessors(node))
                if preds:
                    levels[node] = max(levels[p] for p in preds) + 1
                else:
                    levels[node] = 0
        except nx.NetworkXUnfeasible:
            # Graph contains directed cycles; fall back to shortest-path depth
            # from zero-in-degree (or lowest-indexed) root nodes.
            sources = [n for n, deg in self.graph.in_degree() if deg == 0]
            if not sources:
                sources = [0 if 0 in self.graph else min(self.graph.nodes)]
            levels = dict(
                nx.multi_source_dijkstra_path_length(
                    self.graph, sources, weight=None
                )
            )
            for node in self.graph.nodes:
                levels.setdefault(node, 0)
        return levels

    def _hierarchical_layout(self) -> dict[int, list[float]]:
        """Compute a hierarchical layout for the directed graph.

        Nodes are arranged into horizontal layers according to their
        topological level.

        Returns:
            dict[int, list[float]]: Dictionary mapping node IDs to (x, y)
            coordinates.
        """
        levels = self._get_levels()
        level_map: dict[int, list[int]] = {}
        for node, level in levels.items():
            if level not in level_map:
                level_map[level] = []
            level_map[level].append(node)

        pos: dict[int, list[float]] = {}
        max_level = max(level_map.keys()) if level_map else 0

        for level, nodes in level_map.items():
            y = 1.0 - (level / max_level if max_level > 0 else 0)
            width = len(nodes)
            for i, node in enumerate(sorted(nodes)):
                x = (i + 0.5) / width if width > 0 else 0.5
                pos[node] = [x, y]
        return pos

    def _dimension_layout(self, branch: str = "cb") -> dict[int, list[float]]:
        """Compute a vertical layout stratified by moduli-space dimension.

        Nodes are arranged into horizontal layers ordered by their quaternionic
        Coulomb branch dimension `dim_cb()` (when `branch="cb"`, placing the
        maximum UV dimension at `y = 1.0` and minimum IR dimension at
        `y = 0.0`) or Higgs branch dimension `dim_hb()` (when `branch="hb"`).

        Args:
            branch (str): Moduli-space branch selector (`"cb"` or `"hb"`).
                Defaults to `"cb"`.

        Returns:
            dict[int, list[float]]: Dictionary mapping node IDs to `(x, y)`
            coordinates.

        Raises:
            ValueError: If `branch` is neither `"cb"` nor `"hb"`.
        """
        if branch not in ("cb", "hb"):
            raise ValueError(
                f"Unsupported dimension branch {branch!r}; expected 'cb' or "
                "'hb'."
            )
        pos: dict[int, list[float]] = {}
        active_nodes = [i for i in self.graph.nodes() if i in self.theory_store]
        if not active_nodes:
            return {}
        use_node_dim = bool(self.graph.graph.get("use_node_dim"))
        dims: dict[int, int] = {}
        for i in active_nodes:
            ndata = self.graph.nodes[i]
            if use_node_dim and "dim" in ndata:
                dims[i] = int(ndata["dim"])
            elif branch == "cb":
                dims[i] = int(self.theory_store[i].dim_cb)
            else:
                hb_v = _dim_hb(self.theory_store[i], warn=False)
                dims[i] = 0 if hb_v is None else int(hb_v)

        max_dim = max(dims.values())
        min_dim = min(dims.values())
        span = max_dim - min_dim

        dim_map: dict[int, list[int]] = {}
        for node_id, dim in dims.items():
            if dim not in dim_map:
                dim_map[dim] = []
            dim_map[dim].append(node_id)

        sorted_dims = sorted(dim_map.keys())
        n_strata = len(sorted_dims)
        y_by_dim: dict[int, float] = {}
        if n_strata <= 1 or span <= 0:
            for d_val in sorted_dims:
                y_by_dim[d_val] = 0.5
        else:
            y_by_dim[sorted_dims[0]] = 0.0
            acc = 0.0
            for idx_s in range(1, n_strata):
                delta_d = sorted_dims[idx_s] - sorted_dims[idx_s - 1]
                acc += 0.68 / (n_strata - 1) + 0.32 * (delta_d / span)
                y_by_dim[sorted_dims[idx_s]] = acc
            top_val = y_by_dim[sorted_dims[-1]]
            if top_val > 0.0:
                for d_val in sorted_dims[1:-1]:
                    y_by_dim[d_val] = y_by_dim[d_val] / top_val
            y_by_dim[sorted_dims[-1]] = 1.0

        for dim, nodes in dim_map.items():
            y = y_by_dim[dim]
            width = len(nodes)
            for i, node in enumerate(sorted(nodes)):
                x = (i + 0.5) / width if width > 0 else 0.5
                pos[node] = [x, y]
        return pos

    def plot(
        self,
        filename: str | None = None,
        layout: str = "hierarchical",
        draw_quivers: bool = False,
        quiver_size: float = 0.15,
        hide_nodes: bool = False,
        title: str = "Diagram",
        node_color: Any = "lightblue",
        ax: Any = None,
        figsize: tuple[float, float] | None = None,
        save_to: str | None = None,
        dpi: int = 300,
        show: bool = True,
        return_fig: bool = False,
        node_size: int = 700,
        quiver_node_size: int | float | None = None,
        quiver_font_size: int | float | None = None,
        quiver_label: str = "N",
        gauge_shape: str = "o",
        flavor_shape: str = "s",
        quiver_node_color: Any = None,
        quiver_node_alpha: float | None = None,
    ) -> Figure | None:
        """Plot the directed graph diagram of theories.

        Args:
            filename (str | None, optional): If provided, saves the plot to
                this file path. Defaults to None.
            layout (str): Graph layout algorithm (`"hierarchical"`,
                `"dimension"`, `"dim_cb"`, `"dim_hb"`, `"circular"`, or
                `"spring"`). `"dimension"` and `"dim_cb"` stratify vertically
                by quaternionic Coulomb branch dimension `dim_cb`, while
                `"dim_hb"` stratifies by `dim_hb`. Defaults to
                `"hierarchical"`.
            draw_quivers (bool): If True, renders each poset node as a clean
                rounded callout card containing its mini quiver plot (or an
                empty-set symbol for the 0-node empty quiver) without drawing
                clashing NetworkX background circles or integer digits.
                Defaults to False.
            quiver_size (float): Relative size of the mini quivers when
                `draw_quivers=True`. Defaults to 0.15.
            hide_nodes (bool): If True when `draw_quivers=True`, omits the
                compact `Q{i} (d=...)` header badge inside each callout card.
                Defaults to False.
            title (str): Title of the plot. Defaults to `"Diagram"`.
            node_color (Any): Fill color of the NetworkX diagram vertices
                (`xcolor` name/mix, HTML hex, RGB tuple, or per-vertex color
                sequence). Defaults to `"lightblue"`.
            ax (Any, optional): Target Matplotlib `Axes`. If None, creates a
                new figure. Defaults to None.
            figsize (tuple[float, float] | None, optional): Figure size
                `(width, height)` in inches. Defaults to `(12, 8)`.
            save_to (str | None, optional): Alias for `filename`. Defaults to
                None.
            dpi (int): Resolution in dots per inch when saving to `filename`.
                Defaults to 300.
            show (bool): Whether to call `plt.show()` when `filename` is None
                and `ax` was not externally provided. Defaults to True.
            return_fig (bool): If True, return the `matplotlib.figure.Figure`
                instance. Defaults to False.
            node_size (int): Marker area in `pt^2` for diagram vertices when
                `not (draw_quivers and hide_nodes)`. Defaults to `700`.
            quiver_node_size (int | float | None, optional): Marker area in
                `pt^2` for quiver nodes inside `draw_quivers=True` insets. When
                `None`, scales adaptively with `quiver_size` and each theory's
                node count so edges remain unobstructed. Defaults to `None`.
            quiver_font_size (int | None, optional): Font size for quiver node
                labels inside `draw_quivers=True` insets. When `None`, scales
                with `quiver_size`. Defaults to `None`.
            quiver_label (str): Node label mode passed to inset `Quiver.plot`
                calls. Defaults to `"N"`.
            gauge_shape (str): Matplotlib marker style for inset gauge nodes.
                Defaults to `"o"`.
            flavor_shape (str): Matplotlib marker style for inset flavor nodes.
                Defaults to `"s"`.
            quiver_node_color (Any, optional): Custom node fill color
                specification forwarded as `node_color` to inset `Quiver.plot`
                calls when `draw_quivers=True`. Defaults to `None`.
            quiver_node_alpha (float | None, optional): Explicit node fill
                opacity in `[0.0, 1.0]` forwarded as `node_alpha` to inset
                `Quiver.plot` calls when `draw_quivers=True`. Defaults to
                `None`.

        Returns:
            Figure | None: The Matplotlib `Figure` if `return_fig=True`,
            else None.

        Raises:
            ValueError: If `layout` is not a recognized layout mode.
        """
        if filename is None and save_to is not None:
            filename = save_to
        self._ensure_built()

        if layout == "hierarchical":
            pos = self._hierarchical_layout()
        elif layout in ("dimension", "dim_cb"):
            pos = self._dimension_layout(branch="cb")
        elif layout == "dim_hb":
            pos = self._dimension_layout(branch="hb")
        elif layout == "circular":
            pos = nx.circular_layout(self.graph)
        elif layout == "spring":
            try:
                pos = nx.spring_layout(self.graph, seed=42)
            except ImportError:
                # Fall back to circular layout when SciPy is not installed
                pos = nx.circular_layout(self.graph)
        else:
            raise ValueError(
                f"Unsupported diagram layout {layout!r}. Expected "
                "'hierarchical', 'dimension', 'dim_cb', 'dim_hb', 'circular', "
                "or 'spring'."
            )

        created_fig = ax is None
        if created_fig:
            if figsize is None and pos:
                y_levels = sorted({round(float(c[1]), 4) for c in pos.values()})
                if draw_quivers:
                    row_counts = [
                        sum(
                            1
                            for c in pos.values()
                            if abs(float(c[1]) - yv) < 1e-3
                        )
                        for yv in y_levels
                    ]
                    auto_w = max(10.5, 3.8 * max(row_counts, default=1))
                    auto_h = max(9.8, 2.75 * max(len(y_levels), 1))
                    eff_figsize: tuple[float, float] = (
                        min(auto_w, 18.0),
                        min(auto_h, 22.0),
                    )
                else:
                    eff_figsize = (
                        12.0,
                        min(max(8.5, 1.65 * max(len(y_levels), 1)), 18.0),
                    )
            else:
                eff_figsize = figsize or (12, 8)
            fig, ax = plt.subplots(figsize=eff_figsize)
        else:
            fig = ax.figure

        solid_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") == "solid"
        ]
        dashed_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") == "dashed"
        ]
        dotted_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") == "dotted"
        ]
        both_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") == "both"
        ]

        if not draw_quivers:
            diag_node_color: Any = (
                mcolors.to_hex(
                    _parse_color_spec(node_color)[0], keep_alpha=True
                )
                if (
                    isinstance(node_color, str)
                    or _is_numeric_color_seq(node_color)
                )
                else node_color
            )
            if pos:
                xs_d = [float(c[0]) for c in pos.values()]
                ys_d = [float(c[1]) for c in pos.values()]
                x_min_d, x_max_d = min(xs_d), max(xs_d)
                y_min_d, y_max_d = min(ys_d), max(ys_d)
                if x_max_d - x_min_d < 0.25:
                    x_mid_d = 0.5 * (x_min_d + x_max_d)
                    ax.set_xlim(x_mid_d - 0.55, x_mid_d + 0.55)
                else:
                    x_sp_d = x_max_d - x_min_d
                    ax.set_xlim(
                        x_min_d - 0.26 * x_sp_d, x_max_d + 0.26 * x_sp_d
                    )
                if y_max_d - y_min_d < 1e-6:
                    ax.set_ylim(y_min_d - 0.5, y_max_d + 0.5)
                else:
                    y_sp_d = y_max_d - y_min_d
                    ax.set_ylim(
                        y_min_d - 0.14 * y_sp_d, y_max_d + 0.14 * y_sp_d
                    )

            n_coll = nx.draw_networkx_nodes(
                self.graph,
                pos,
                node_size=node_size,
                node_color=diag_node_color,
                ax=ax,
            )
            if n_coll is not None:
                n_coll.set_zorder(3)
            n_lbls = nx.draw_networkx_labels(self.graph, pos, ax=ax)
            for txt_n in n_lbls.values():
                txt_n.set_zorder(4)

            fig_dpi = float(fig.dpi) if fig is not None else 100.0
            r_node_px = max(
                0.5 * math.sqrt(max(float(node_size), 16.0)) * fig_dpi / 72.0,
                6.0,
            )
            px_pos = {
                nid: tuple(float(v) for v in ax.transData.transform(xy))
                for nid, xy in pos.items()
            }

            def _is_node_blocked(u_id: int, v_id: int) -> bool:
                """Check if straight segment `u_id -> v_id` passes near a node.

                Args:
                    u_id (int): Source diagram node identifier.
                    v_id (int): Target diagram node identifier.

                Returns:
                    bool: True if an intermediate vertex lies within
                    `2.2 * r_node_px` of segment `u_id -> v_id`.
                """
                ux, uy = px_pos[u_id]
                vx, vy = px_pos[v_id]
                dx = vx - ux
                dy = vy - uy
                seg_sq = dx * dx + dy * dy
                if seg_sq < 1e-6:
                    return False
                for w_id, (wx, wy) in px_pos.items():
                    if w_id in (u_id, v_id):
                        continue
                    t_proj = ((wx - ux) * dx + (wy - uy) * dy) / seg_sq
                    if t_proj <= 0.06 or t_proj >= 0.94:
                        continue
                    cx_p = ux + t_proj * dx
                    cy_p = uy + t_proj * dy
                    if math.hypot(wx - cx_p, wy - cy_p) < 2.2 * r_node_px:
                        return True
                return False

            def _bezier_data_xy(
                u_id: int, v_id: int, rad: float, t_val: float
            ) -> tuple[float, float]:
                """Evaluate `arc3,rad=...` quadratic Bezier point in data space.

                Args:
                    u_id (int): Source diagram node identifier.
                    v_id (int): Target diagram node identifier.
                    rad (float): Matplotlib `arc3` curvature radius.
                    t_val (float): Curve parameter in `(0.0, 1.0)`.

                Returns:
                    tuple[float, float]: Data `(x, y)` coordinates on the arc.
                """
                p0x, p0y = px_pos[u_id]
                p2x, p2y = px_pos[v_id]
                dx = p2x - p0x
                dy = p2y - p0y
                p1x = 0.5 * (p0x + p2x) + rad * dy
                p1y = 0.5 * (p0y + p2y) - rad * dx
                om_t = 1.0 - t_val
                bx = (
                    om_t * om_t * p0x
                    + 2.0 * om_t * t_val * p1x
                    + t_val * t_val * p2x
                )
                by = (
                    om_t * om_t * p0y
                    + 2.0 * om_t * t_val * p1y
                    + t_val * t_val * p2y
                )
                dx_out, dy_out = ax.transData.inverted().transform((bx, by))
                return (float(dx_out), float(dy_out))

            skip_count = 0
            edge_rad_map: dict[tuple[int, int], float] = {}
            grouped_edges: dict[
                tuple[str, float, str | None], list[tuple[int, int]]
            ] = {}
            for edgelist, lstyle in (
                (solid_edges, "solid"),
                (dashed_edges, "dashed"),
                (dotted_edges, "dotted"),
            ):
                for u, v in edgelist:
                    if u not in px_pos or v not in px_pos:
                        continue
                    if _is_node_blocked(u, v):
                        seg_len_px = max(
                            math.hypot(
                                px_pos[v][0] - px_pos[u][0],
                                px_pos[v][1] - px_pos[u][1],
                            ),
                            1.0,
                        )
                        lane = skip_count // 2
                        side = -1.0 if skip_count % 2 == 0 else 1.0
                        bow_px = (3.4 + 2.1 * lane) * r_node_px
                        mag_rad = round(
                            max(0.26, min(0.95, 2.0 * bow_px / seg_len_px)), 3
                        )
                        rad_uv = side * mag_rad
                        skip_count += 1
                    else:
                        rad_uv = 0.0
                    edge_rad_map[(u, v)] = rad_uv
                    ecolor = (self.graph.get_edge_data(u, v) or {}).get(
                        "color"
                    )
                    grouped_edges.setdefault(
                        (lstyle, rad_uv, ecolor), []
                    ).append((u, v))

            for (lstyle, rad_uv, ecolor), elist in grouped_edges.items():
                edge_kw: dict[str, Any] = {
                    "edgelist": elist,
                    "arrowstyle": "->",
                    "arrowsize": 20,
                    "style": lstyle,
                    "connectionstyle": f"arc3,rad={rad_uv}",
                    "ax": ax,
                }
                if ecolor is not None:
                    edge_kw["edge_color"] = ecolor
                nx.draw_networkx_edges(self.graph, pos, **edge_kw)

            pill_bbox = {
                "boxstyle": "round,pad=0.16",
                "fc": "white",
                "ec": "#cbd5e1",
                "lw": 0.5,
                "alpha": 0.92,
            }

            right_skip_spans: list[tuple[float, float, float]] = []
            for (us, vs), rad_s in edge_rad_map.items():
                if abs(rad_s) <= 1e-4:
                    continue
                dy_s = px_pos[vs][1] - px_pos[us][1]
                if rad_s * dy_s > 0.0:
                    xm_s = 0.5 * (px_pos[us][0] + px_pos[vs][0])
                    ylo_s = min(px_pos[us][1], px_pos[vs][1])
                    yhi_s = max(px_pos[us][1], px_pos[vs][1])
                    right_skip_spans.append((xm_s, ylo_s, yhi_s))

            out_fan: dict[int, list[tuple[int, int]]] = {}
            in_fan: dict[int, list[tuple[int, int]]] = {}
            for u, v, d in self.graph.edges(data=True):
                if d.get("style", "solid") == "both":
                    continue
                if u in pos and v in pos:
                    out_fan.setdefault(u, []).append((u, v))
                    in_fan.setdefault(v, []).append((u, v))
            for fan_list in out_fan.values():
                fan_list.sort(key=lambda e: (pos[e[1]][0], e[1]))
            for fan_list in in_fan.values():
                fan_list.sort(key=lambda e: (pos[e[0]][0], e[0]))

            diag_stagger = (0.42, 0.34, 0.50)
            placed_lbl_px: list[tuple[float, float]] = []
            for (u, v), rad_uv in edge_rad_map.items():
                d = self.graph.get_edge_data(u, v) or {}
                e_lbl = ", ".join(sort_algebra_labels(d.get("types", [])))
                if not e_lbl:
                    continue
                ux_p, uy_p = px_pos[u]
                vx_p, vy_p = px_pos[v]
                dx_px = vx_p - ux_p
                dy_px = vy_p - uy_p

                if abs(rad_uv) > 1e-4:
                    apex_xy = _bezier_data_xy(u, v, rad_uv, 0.50)
                    apex_px = tuple(
                        float(val) for val in ax.transData.transform(apex_xy)
                    )
                    placed_lbl_px.append(apex_px)
                    ax.text(
                        apex_xy[0],
                        apex_xy[1],
                        e_lbl,
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color="#0f172a",
                        bbox=pill_bbox,
                        zorder=5,
                    )
                    continue

                if abs(dx_px) < 18.0:
                    xm_d, ym_d = _bezier_data_xy(u, v, 0.0, 0.50)
                    xm_p = 0.5 * (ux_p + vx_p)
                    ylo_e = min(uy_p, vy_p)
                    yhi_e = max(uy_p, vy_p)
                    right_busy = any(
                        abs(xs_c - xm_p) < 42.0
                        and ylo_e < ys_hi - 4.0
                        and yhi_e > ys_lo + 4.0
                        for xs_c, ys_lo, ys_hi in right_skip_spans
                    )
                    x_off_pt = -6.0 if right_busy else 6.0
                    ha_v = "right" if right_busy else "left"
                    off_px = x_off_pt * fig_dpi / 72.0
                    placed_lbl_px.append(
                        (
                            xm_p + off_px + (-20.0 if right_busy else 20.0),
                            0.5 * (uy_p + vy_p),
                        )
                    )
                    ax.annotate(
                        e_lbl,
                        xy=(xm_d, ym_d),
                        xycoords="data",
                        xytext=(x_off_pt, 0.0),
                        textcoords="offset points",
                        ha=ha_v,
                        va="center",
                        fontsize=8.5,
                        color="#0f172a",
                        bbox=pill_bbox,
                        zorder=5,
                        annotation_clip=False,
                    )
                    continue

                edge_len_px = max(
                    0.0, math.hypot(dx_px, dy_px) - 2.0 * r_node_px
                )
                if edge_len_px < 65.0:
                    xm_d, ym_d = _bezier_data_xy(u, v, 0.0, 0.45)
                    ox_pt, oy_pt, ha_d, va_d = _short_diagonal_pill_offset(
                        dx_px, dy_px
                    )
                    ax.annotate(
                        e_lbl,
                        xy=(xm_d, ym_d),
                        xycoords="data",
                        xytext=(ox_pt, oy_pt),
                        textcoords="offset points",
                        ha=ha_d,
                        va=va_d,
                        fontsize=8.5,
                        color="#0f172a",
                        bbox=pill_bbox,
                        zorder=5,
                        annotation_clip=False,
                    )
                    continue

                fan_u = out_fan.get(u, [])
                fan_v = in_fan.get(v, [])
                if len(fan_u) > 1:
                    idx_t = fan_u.index((u, v))
                    base_t = diag_stagger[idx_t % 3]
                elif len(fan_v) > 1:
                    idx_t = fan_v.index((u, v))
                    base_t = diag_stagger[idx_t % 3]
                else:
                    base_t = 0.42

                cand_ts = (base_t, 0.42, 0.34, 0.50, 0.28)
                best_xy = _bezier_data_xy(u, v, 0.0, base_t)
                best_px = tuple(
                    float(val) for val in ax.transData.transform(best_xy)
                )
                for ct in cand_ts:
                    c_xy = _bezier_data_xy(u, v, 0.0, ct)
                    c_px = tuple(
                        float(val) for val in ax.transData.transform(c_xy)
                    )
                    node_clash = any(
                        math.hypot(c_px[0] - npx, c_px[1] - npy)
                        < 1.35 * r_node_px
                        for npx, npy in px_pos.values()
                    )
                    lbl_clash = any(
                        abs(c_px[0] - lpx) < 52.0 and abs(c_px[1] - lpy) < 18.0
                        for lpx, lpy in placed_lbl_px
                    )
                    if not node_clash and not lbl_clash:
                        best_xy = c_xy
                        best_px = c_px
                        break
                placed_lbl_px.append(best_px)
                ax.text(
                    best_xy[0],
                    best_xy[1],
                    e_lbl,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#0f172a",
                    bbox=pill_bbox,
                    zorder=5,
                )

            for u, v in both_edges:
                if u not in px_pos or v not in px_pos:
                    continue
                seg_both_px = max(
                    math.hypot(
                        px_pos[v][0] - px_pos[u][0],
                        px_pos[v][1] - px_pos[u][1],
                    ),
                    1.0,
                )
                rad_both = round(
                    max(0.28, min(0.65, 58.0 / seg_both_px)), 3
                )
                nx.draw_networkx_edges(
                    self.graph,
                    pos,
                    edgelist=[(u, v)],
                    arrowstyle="->",
                    arrowsize=20,
                    style="solid",
                    connectionstyle=f"arc3,rad={rad_both}",
                    ax=ax,
                )
                nx.draw_networkx_edges(
                    self.graph,
                    pos,
                    edgelist=[(u, v)],
                    arrowstyle="->",
                    arrowsize=20,
                    style="dashed",
                    connectionstyle=f"arc3,rad={-rad_both}",
                    ax=ax,
                )
                d = self.graph.get_edge_data(u, v) or {}
                kp_raw = d.get("kp_types") or d.get("types", [])
                q_raw = d.get("quotient_types") or d.get("types", [])
                kp_lbl = ", ".join(sort_algebra_labels(kp_raw))
                q_lbl = ", ".join(sort_algebra_labels(q_raw))
                if kp_lbl:
                    lx_kp, ly_kp = _bezier_data_xy(u, v, rad_both, 0.50)
                    ax.text(
                        lx_kp,
                        ly_kp,
                        kp_lbl,
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color="#0f172a",
                        bbox=pill_bbox,
                        zorder=5,
                    )
                if q_lbl:
                    lx_q, ly_q = _bezier_data_xy(u, v, -rad_both, 0.50)
                    ax.text(
                        lx_q,
                        ly_q,
                        q_lbl,
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color="#0f172a",
                        bbox=pill_bbox,
                        zorder=5,
                    )
        else:
            ax.set_axis_off()
            if pos:
                xs = [float(coords[0]) for coords in pos.values()]
                ys = [float(coords[1]) for coords in pos.values()]
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                pad_x = max(0.16, 0.70 * float(quiver_size))
                pad_y = max(0.13, 0.52 * float(quiver_size))
                if x_max - x_min <= 1e-6:
                    ax.set_xlim(x_min - 0.5, x_max + 0.5)
                else:
                    x_span = x_max - x_min
                    ax.set_xlim(
                        x_min - pad_x * x_span, x_max + pad_x * x_span
                    )
                if y_max - y_min <= 1e-6:
                    ax.set_ylim(y_min - 0.5, y_max + 0.5)
                else:
                    y_span = y_max - y_min
                    ax.set_ylim(
                        y_min - pad_y * y_span, y_max + pad_y * y_span
                    )

            card_fc = "#f8fafc"
            card_ec = "#94a3b8"
            if isinstance(node_color, str) or _is_numeric_color_seq(node_color):
                rgba_base = _parse_color_spec(node_color)[0]
                card_fc = mcolors.to_hex(
                    (
                        0.90 + 0.10 * rgba_base[0],
                        0.90 + 0.10 * rgba_base[1],
                        0.90 + 0.10 * rgba_base[2],
                        1.0,
                    ),
                    keep_alpha=False,
                )
                card_ec = mcolors.to_hex(
                    (
                        0.58 * 0.58 + 0.42 * rgba_base[0],
                        0.64 * 0.58 + 0.42 * rgba_base[1],
                        0.72 * 0.58 + 0.42 * rgba_base[2],
                        1.0,
                    ),
                    keep_alpha=False,
                )

            raw_centers: dict[int, tuple[float, float]] = {}
            for node_id, p in pos.items():
                trans = ax.transData.transform(p)
                cx_r, cy_r = ax.transAxes.inverted().transform(trans)
                raw_centers[node_id] = (float(cx_r), float(cy_r))

            ax_bbox = ax.get_window_extent()
            ax_w_px = (
                float(ax_bbox.width) if ax_bbox.width > 1.0 else 600.0
            )
            ax_h_px = (
                float(ax_bbox.height) if ax_bbox.height > 1.0 else 600.0
            )
            hw_ratio = ax_h_px / ax_w_px
            center_ids = list(raw_centers.keys())
            min_pair_dist = 1.0
            for idx_a, nid_a in enumerate(center_ids):
                xa, ya = raw_centers[nid_a]
                for nid_b in center_ids[idx_a + 1 :]:
                    xb, yb = raw_centers[nid_b]
                    d_ab = math.hypot(xa - xb, ya - yb)
                    if d_ab > 1e-6 and d_ab < min_pair_dist:
                        min_pair_dist = d_ab

            pad_box = min(0.004, 0.035 * min_pair_dist)
            base_h = max(float(quiver_size) * 1.15, 0.025)
            y_levels_ax = sorted(
                {round(cy_v, 4) for _, cy_v in raw_centers.values()}
            )
            if len(y_levels_ax) >= 2:
                min_dy_strata = min(
                    y_levels_ax[i + 1] - y_levels_ax[i]
                    for i in range(len(y_levels_ax) - 1)
                )
                base_h = min(
                    base_h, max(0.015, 0.56 * min_dy_strata - 2.0 * pad_box)
                )

            for _, cy_v in raw_centers.values():
                m_cy = min(cy_v, 1.0 - cy_v)
                if m_cy > 0.02:
                    base_h = min(base_h, 2.0 * (m_cy - pad_box - 0.005))

            init_w = max(float(quiver_size) * 1.55 * hw_ratio, 0.025)
            for idx_a, nid_a in enumerate(center_ids):
                xa, ya = raw_centers[nid_a]
                for nid_b in center_ids[idx_a + 1 :]:
                    xb, yb = raw_centers[nid_b]
                    dx_ab = abs(xa - xb)
                    dy_ab = abs(ya - yb)
                    if dx_ab < 0.78 * init_w and dy_ab > 1e-6:
                        cap_h = max(0.008, 0.56 * dy_ab - 2.0 * pad_box)
                        base_h = min(base_h, cap_h)

            min_w_asp = 0.65 * base_h * hw_ratio
            max_w_asp = 1.85 * base_h * hw_ratio
            base_w = min(max(1.55 * base_h * hw_ratio, min_w_asp), max_w_asp)

            for idx_a, nid_a in enumerate(center_ids):
                xa, ya = raw_centers[nid_a]
                for nid_b in center_ids[idx_a + 1 :]:
                    xb, yb = raw_centers[nid_b]
                    dx_ab = abs(xa - xb)
                    dy_ab = abs(ya - yb)
                    if (
                        dy_ab < (base_h + 2.0 * pad_box) / 0.56
                        and dx_ab > 1e-6
                    ):
                        cap_w = max(0.008, 0.74 * dx_ab - 2.0 * pad_box)
                        base_w = min(base_w, cap_w)

            if (base_w * ax_w_px) < 0.65 * (base_h * ax_h_px):
                base_h = min(base_h, (base_w * ax_w_px) / (0.65 * ax_h_px))

            diag_scale = 1.0
            for idx_a, nid_a in enumerate(center_ids):
                xa, ya = raw_centers[nid_a]
                for nid_b in center_ids[idx_a + 1 :]:
                    xb, yb = raw_centers[nid_b]
                    dx_ab = abs(xa - xb)
                    dy_ab = abs(ya - yb)
                    if dx_ab < 1e-6 and dy_ab < 1e-6:
                        continue
                    rx = (0.76 * dx_ab - 2.0 * pad_box) / max(base_w, 1e-6)
                    ry = (0.56 * dy_ab - 2.0 * pad_box) / max(base_h, 1e-6)
                    pair_ok = max(rx, ry)
                    if 0.0 < pair_ok < diag_scale:
                        diag_scale = pair_ok
            if diag_scale < 1.0:
                base_w *= diag_scale
                base_h *= diag_scale

            eff_q_size = base_h / 1.06

            card_geom: dict[int, tuple[float, float, float, float]] = {}
            for node_id, (cx, cy) in raw_centers.items():
                q = self.theory_store[node_id]
                if q.n == 0:
                    card_w = min(base_w, base_w * 0.72)
                    card_h = min(base_h, base_h * 0.80)
                else:
                    card_w = base_w
                    card_h = base_h
                card_geom[node_id] = (cx, cy, float(card_w), float(card_h))

            def _edge_blocked_by_other_card(u_id: int, v_id: int) -> bool:
                """Return True if segment `u_id -> v_id` crosses a card.

                Args:
                    u_id (int): Source diagram node identifier.
                    v_id (int): Target diagram node identifier.

                Returns:
                    bool: True if an intermediate callout card intersects the
                        segment between `u_id` and `v_id`.
                """
                ux, uy, _, _ = card_geom[u_id]
                vx, vy, _, _ = card_geom[v_id]
                dx = vx - ux
                dy = vy - uy
                seg_sq = dx * dx + dy * dy
                if seg_sq < 1e-9:
                    return False
                for w_id, (wx, wy, ww, wh) in card_geom.items():
                    if w_id in (u_id, v_id):
                        continue
                    t_proj = ((wx - ux) * dx + (wy - uy) * dy) / seg_sq
                    if t_proj <= 0.08 or t_proj >= 0.92:
                        continue
                    px = ux + t_proj * dx
                    py = uy + t_proj * dy
                    if (
                        abs(wx - px) < 0.62 * ww + pad_box
                        and abs(wy - py) < 0.62 * wh + pad_box
                    ):
                        return True
                return False

            def _ray_box_endpoints(
                u_id: int, v_id: int
            ) -> tuple[tuple[float, float], tuple[float, float]]:
                """Clip directed edge `(u_id, v_id)` to outer card borders.

                Args:
                    u_id (int): Source diagram node identifier.
                    v_id (int): Target diagram node identifier.

                Returns:
                    tuple[tuple[float, float], tuple[float, float]]: Clipped
                        `(start_xy, end_xy)` endpoints in axes coordinates.
                """
                ux, uy, uw, uh = card_geom[u_id]
                vx, vy, vw, vh = card_geom[v_id]
                dx = vx - ux
                dy = vy - uy
                hw_u = 0.5 * uw + pad_box
                hh_u = 0.5 * uh + pad_box
                hw_v = 0.5 * vw + pad_box
                hh_v = 0.5 * vh + pad_box
                tu_x = hw_u / abs(dx) if abs(dx) > 1e-9 else float("inf")
                tu_y = hh_u / abs(dy) if abs(dy) > 1e-9 else float("inf")
                tv_x = hw_v / abs(dx) if abs(dx) > 1e-9 else float("inf")
                tv_y = hh_v / abs(dy) if abs(dy) > 1e-9 else float("inf")
                t_u = min(tu_x, tu_y)
                t_v = min(tv_x, tv_y)
                if t_u + t_v >= 0.90:
                    scale_t = 0.84 / max(t_u + t_v, 1e-9)
                    t_u *= scale_t
                    t_v *= scale_t
                return (
                    (ux + t_u * dx, uy + t_u * dy),
                    (vx - t_v * dx, vy - t_v * dy),
                )

            def _axes_bezier_xy(
                sx_a: float,
                sy_a: float,
                tx_a: float,
                ty_a: float,
                rad_a: float,
                t_val: float,
            ) -> tuple[float, float]:
                """Evaluate `arc3,rad=...` display Bezier point in `transAxes`.

                Args:
                    sx_a (float): Source x-coordinate in `transAxes`.
                    sy_a (float): Source y-coordinate in `transAxes`.
                    tx_a (float): Target x-coordinate in `transAxes`.
                    ty_a (float): Target y-coordinate in `transAxes`.
                    rad_a (float): Curvature parameter of `arc3`.
                    t_val (float): Curve parameter in `(0.0, 1.0)`.

                Returns:
                    tuple[float, float]: Point `(x, y)` in `transAxes` units.
                """
                p0 = ax.transAxes.transform((sx_a, sy_a))
                p2 = ax.transAxes.transform((tx_a, ty_a))
                dx_d = float(p2[0] - p0[0])
                dy_d = float(p2[1] - p0[1])
                p1x = 0.5 * float(p0[0] + p2[0]) + rad_a * dy_d
                p1y = 0.5 * float(p0[1] + p2[1]) - rad_a * dx_d
                om_t = 1.0 - t_val
                bx = (
                    om_t * om_t * float(p0[0])
                    + 2.0 * om_t * t_val * p1x
                    + t_val * t_val * float(p2[0])
                )
                by = (
                    om_t * om_t * float(p0[1])
                    + 2.0 * om_t * t_val * p1y
                    + t_val * t_val * float(p2[1])
                )
                ax_xy = ax.transAxes.inverted().transform((bx, by))
                return (float(ax_xy[0]), float(ax_xy[1]))

            lbl_font = max(6.5, min(9.0, round(68.0 * eff_q_size, 1)))
            callout_lbl_bbox = {
                "boxstyle": "round,pad=0.16",
                "fc": "white",
                "ec": "#cbd5e1",
                "lw": 0.5,
                "alpha": 0.92,
            }

            blocked_count = 0
            blocked_rads = (-0.26, 0.26, -0.36, 0.36, -0.46, 0.46)
            prepared_edges: list[
                tuple[int, int, str, float, float, float, float, float]
            ] = []
            right_skip_cards: list[tuple[float, float, float]] = []
            for edgelist, lstyle in (
                (solid_edges, "solid"),
                (dashed_edges, "dashed"),
                (dotted_edges, "dotted"),
            ):
                for u, v in edgelist:
                    if u not in card_geom or v not in card_geom:
                        continue
                    if _edge_blocked_by_other_card(u, v):
                        rad_b = blocked_rads[blocked_count % len(blocked_rads)]
                        blocked_count += 1
                        ux, uy, uw, _ = card_geom[u]
                        vx, vy, vw, _ = card_geom[v]
                        side_sign = 1.0 if rad_b < 0.0 else -1.0
                        sx = ux + side_sign * (0.5 * uw + pad_box)
                        sy = uy
                        tx = vx + side_sign * (0.5 * vw + pad_box)
                        ty = vy
                        p_s = ax.transAxes.transform((sx, sy))
                        p_t = ax.transAxes.transform((tx, ty))
                        if rad_b * float(p_t[1] - p_s[1]) > 0.0:
                            xc_p = float(
                                ax.transAxes.transform(
                                    (0.5 * (ux + vx), 0.5 * (uy + vy))
                                )[0]
                            )
                            right_skip_cards.append(
                                (
                                    xc_p,
                                    min(float(p_s[1]), float(p_t[1])),
                                    max(float(p_s[1]), float(p_t[1])),
                                )
                            )
                    else:
                        rad_b = 0.0
                        (sx, sy), (tx, ty) = _ray_box_endpoints(u, v)
                    prepared_edges.append(
                        (u, v, lstyle, rad_b, sx, sy, tx, ty)
                    )

            placed_card_lbl_px: list[tuple[float, float]] = []
            for u, v, lstyle, rad_b, sx, sy, tx, ty in prepared_edges:
                e_data = self.graph.get_edge_data(u, v) or {}
                e_col = e_data.get("color", "#1e293b")
                arrow = mpatches.FancyArrowPatch(
                    (sx, sy),
                    (tx, ty),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    shrinkA=2.0,
                    shrinkB=2.0,
                    linewidth=1.15,
                    linestyle=lstyle,
                    connectionstyle=f"arc3,rad={rad_b}",
                    color=e_col,
                    transform=ax.transAxes,
                    zorder=2,
                    clip_on=False,
                )
                ax.add_patch(arrow)
                e_lbl = ", ".join(
                    sort_algebra_labels(e_data.get("types", []))
                )
                if not e_lbl:
                    continue

                p_s = ax.transAxes.transform((sx, sy))
                p_t = ax.transAxes.transform((tx, ty))
                dx_px = float(p_t[0] - p_s[0])
                dy_px = float(p_t[1] - p_s[1])

                if abs(rad_b) > 1e-4:
                    lx, ly = _axes_bezier_xy(sx, sy, tx, ty, rad_b, 0.50)
                    lp = ax.transAxes.transform((lx, ly))
                    placed_card_lbl_px.append((float(lp[0]), float(lp[1])))
                    ax.text(
                        lx,
                        ly,
                        e_lbl,
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=lbl_font,
                        color="#0f172a",
                        bbox=callout_lbl_bbox,
                        zorder=5,
                    )
                elif abs(dx_px) < 18.0:
                    xm_a = 0.5 * (sx + tx)
                    ym_a = 0.5 * (sy + ty)
                    xm_p = 0.5 * float(p_s[0] + p_t[0])
                    ylo_p = min(float(p_s[1]), float(p_t[1]))
                    yhi_p = max(float(p_s[1]), float(p_t[1]))
                    right_busy = any(
                        abs(xs_c - xm_p) < 42.0
                        and ylo_p < ys_hi - 4.0
                        and yhi_p > ys_lo + 4.0
                        for xs_c, ys_lo, ys_hi in right_skip_cards
                    )
                    x_off_pt = -6.0 if right_busy else 6.0
                    ha_v = "right" if right_busy else "left"
                    ax.annotate(
                        e_lbl,
                        xy=(xm_a, ym_a),
                        xycoords=ax.transAxes,
                        xytext=(x_off_pt, 0.0),
                        textcoords="offset points",
                        ha=ha_v,
                        va="center",
                        fontsize=lbl_font,
                        color="#0f172a",
                        bbox=callout_lbl_bbox,
                        zorder=5,
                        annotation_clip=False,
                    )
                else:
                    edge_len_px = math.hypot(dx_px, dy_px)
                    if edge_len_px < 65.0:
                        xm_a = sx + 0.45 * (tx - sx)
                        ym_a = sy + 0.45 * (ty - sy)
                        ox_pt, oy_pt, ha_d, va_d = _short_diagonal_pill_offset(
                            dx_px, dy_px
                        )
                        ax.annotate(
                            e_lbl,
                            xy=(xm_a, ym_a),
                            xycoords=ax.transAxes,
                            xytext=(ox_pt, oy_pt),
                            textcoords="offset points",
                            ha=ha_d,
                            va=va_d,
                            fontsize=lbl_font,
                            color="#0f172a",
                            bbox=callout_lbl_bbox,
                            zorder=5,
                            annotation_clip=False,
                        )
                    else:
                        best_t = 0.42
                        for ct in (0.42, 0.34, 0.50):
                            cx_a = sx + ct * (tx - sx)
                            cy_a = sy + ct * (ty - sy)
                            cp = ax.transAxes.transform((cx_a, cy_a))
                            if not any(
                                abs(float(cp[0]) - lpx) < 46.0
                                and abs(float(cp[1]) - lpy) < 16.0
                                for lpx, lpy in placed_card_lbl_px
                            ):
                                best_t = ct
                                break
                        lx = sx + best_t * (tx - sx)
                        ly = sy + best_t * (ty - sy)
                        lp = ax.transAxes.transform((lx, ly))
                        placed_card_lbl_px.append((float(lp[0]), float(lp[1])))
                        ax.text(
                            lx,
                            ly,
                            e_lbl,
                            transform=ax.transAxes,
                            ha="center",
                            va="center",
                            fontsize=lbl_font,
                            color="#0f172a",
                            bbox=callout_lbl_bbox,
                            zorder=5,
                        )

            for u, v in both_edges:
                if u not in card_geom or v not in card_geom:
                    continue
                (sx, sy), (tx, ty) = _ray_box_endpoints(u, v)
                p_s = ax.transAxes.transform((sx, sy))
                p_t = ax.transAxes.transform((tx, ty))
                seg_both_px = max(
                    math.hypot(
                        float(p_t[0] - p_s[0]), float(p_t[1] - p_s[1])
                    ),
                    1.0,
                )
                rad_both = round(
                    max(0.28, min(0.65, 58.0 / seg_both_px)), 3
                )
                for rad_val, lstyle in (
                    (rad_both, "solid"),
                    (-rad_both, "dashed"),
                ):
                    arrow = mpatches.FancyArrowPatch(
                        (sx, sy),
                        (tx, ty),
                        arrowstyle="-|>",
                        mutation_scale=12,
                        shrinkA=2.0,
                        shrinkB=2.0,
                        linewidth=1.15,
                        linestyle=lstyle,
                        connectionstyle=f"arc3,rad={rad_val}",
                        color="#1e293b",
                        transform=ax.transAxes,
                        zorder=2,
                        clip_on=False,
                    )
                    ax.add_patch(arrow)
                d = self.graph.get_edge_data(u, v) or {}
                kp_raw = d.get("kp_types") or d.get("types", [])
                q_raw = d.get("quotient_types") or d.get("types", [])
                kp_lbl = ", ".join(sort_algebra_labels(kp_raw))
                q_lbl = ", ".join(sort_algebra_labels(q_raw))
                if kp_lbl:
                    lx_kp, ly_kp = _axes_bezier_xy(
                        sx, sy, tx, ty, rad_both, 0.50
                    )
                    ax.text(
                        lx_kp,
                        ly_kp,
                        kp_lbl,
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=lbl_font,
                        color="#0f172a",
                        bbox=callout_lbl_bbox,
                        zorder=5,
                    )
                if q_lbl:
                    lx_q, ly_q = _axes_bezier_xy(
                        sx, sy, tx, ty, -rad_both, 0.50
                    )
                    ax.text(
                        lx_q,
                        ly_q,
                        q_lbl,
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=lbl_font,
                        color="#0f172a",
                        bbox=callout_lbl_bbox,
                        zorder=5,
                    )

            fig_dpi = float(fig.dpi) if fig is not None else 100.0
            ax_pos_box = ax.get_position()
            ax_w_pt = (
                float(fig.get_figwidth()) * 72.0 * float(ax_pos_box.width)
            )
            ax_h_pt = (
                float(fig.get_figheight()) * 72.0 * float(ax_pos_box.height)
            )

            for node_id, (cx, cy, w_b, h_b) in card_geom.items():
                q = self.theory_store[node_id]
                x0_b = cx - 0.5 * w_b
                y0_b = cy - 0.5 * h_b
                card = mpatches.FancyBboxPatch(
                    (x0_b, y0_b),
                    w_b,
                    h_b,
                    boxstyle=f"round,pad={pad_box},rounding_size=0.016",
                    facecolor=card_fc,
                    edgecolor=card_ec,
                    linewidth=0.95,
                    transform=ax.transAxes,
                    zorder=3,
                    clip_on=False,
                )
                ax.add_patch(card)

                card_w_pt = max(ax_w_pt * w_b, 14.0)
                card_h_pt = max(ax_h_pt * h_b, 14.0)
                hdr_font = max(
                    5.5,
                    min(8.5, 0.14 * card_h_pt, card_w_pt / 6.2),
                )

                if not hide_nodes:
                    if layout == "dim_hb":
                        hb_v = _dim_hb(q, warn=False)
                        d_str = "N/A" if hb_v is None else str(hb_v)
                    else:
                        d_str = str(int(q.dim_cb))
                    ax.text(
                        cx,
                        y0_b + h_b * 0.885,
                        f"Q{node_id} (d={d_str})",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=hdr_font,
                        color="#334155",
                        zorder=4,
                    )

                if q.n == 0:
                    fh_cnt = int(getattr(q, "free_hypers", 0))
                    empty_lbl = (
                        r"$\varnothing$"
                        if fh_cnt == 0
                        else rf"$\varnothing$ (+{fh_cnt})"
                    )
                    body_y = (
                        cy if hide_nodes else (y0_b + 0.43 * h_b)
                    )
                    ax.text(
                        cx,
                        body_y,
                        empty_lbl,
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=max(8.5, min(13.0, 0.28 * card_h_pt)),
                        color="#334155",
                        zorder=4,
                    )
                    continue

                inset_w = 0.92 * w_b
                inset_h = 0.90 * h_b if hide_nodes else 0.76 * h_b
                box_ax = ax.inset_axes(
                    [
                        x0_b + 0.04 * w_b,
                        y0_b + 0.05 * h_b,
                        inset_w,
                        inset_h,
                    ],
                    zorder=4,
                )
                box_ax.patch.set_alpha(0.0)

                pos_q = _resolve_quiver_layout(q, layout="auto")
                inset_w_px = max(ax_w_px * inset_w, 8.0)
                inset_h_px = max(ax_h_px * inset_h, 8.0)
                if quiver_node_size is not None:
                    eff_node_q: int | float = quiver_node_size
                    r_px_eff = (
                        0.5
                        * math.sqrt(max(float(eff_node_q), 4.0))
                        * fig_dpi
                        / 72.0
                    )
                else:
                    if len(pos_q) <= 1:
                        r_px_cap = min(
                            7.5 * fig_dpi / 72.0,
                            0.28 * min(inset_w_px, inset_h_px),
                        )
                    else:
                        xs_q = [pt[0] for pt in pos_q.values()]
                        ys_q = [pt[1] for pt in pos_q.values()]
                        x_min_q = min(xs_q)
                        y_min_q = min(ys_q)
                        x_sp_q = max(xs_q) - x_min_q
                        y_sp_q = max(ys_q) - y_min_q
                        m_x = 0.12 if x_sp_q > 6.0 else 0.20
                        has_loop_q = any(
                            u_l == v_l for u_l, v_l in q.graph.edges()
                        )
                        loop_fac = 0.85 if has_loop_q else 1.0
                        usable_w_px = (
                            min(
                                inset_w_px * 0.78,
                                inset_w_px / (1.0 + 2.0 * m_x),
                            )
                            * loop_fac
                        )
                        usable_h_px = (
                            min(inset_h_px * 0.78, inset_h_px / 1.40)
                            * loop_fac
                        )
                        px_q = {
                            uid: (
                                (
                                    (xy_q[0] - x_min_q) / x_sp_q * usable_w_px
                                    if x_sp_q > 1e-6
                                    else 0.5 * usable_w_px
                                ),
                                (
                                    (xy_q[1] - y_min_q) / y_sp_q * usable_h_px
                                    if y_sp_q > 1e-6
                                    else 0.5 * usable_h_px
                                ),
                            )
                            for uid, xy_q in pos_q.items()
                        }
                        q_ids = list(px_q.keys())
                        min_pair_px = min(
                            math.hypot(
                                px_q[ua][0] - px_q[ub][0],
                                px_q[ua][1] - px_q[ub][1],
                            )
                            for ia, ua in enumerate(q_ids)
                            for ub in q_ids[ia + 1 :]
                        )
                        h_r_cap_px = inset_h_px * (
                            0.22 if y_sp_q > 1e-6 else 0.30
                        )
                        has_multi_e = any(
                            u_e != v_e
                            and (
                                isinstance(d_e.get("weight", 1), tuple)
                                or (
                                    isinstance(
                                        d_e.get("weight", 1), (int, float)
                                    )
                                    and d_e.get("weight", 1) > 1
                                )
                            )
                            for u_e, v_e, d_e in q.graph.edges(data=True)
                        )
                        sep_fac = 3.25 if has_multi_e else 2.65
                        r_px_cap = min(
                            7.75 * fig_dpi / 72.0,
                            h_r_cap_px,
                            min_pair_px / sep_fac,
                        )
                    r_pt_cap = max(1.4, r_px_cap * 72.0 / fig_dpi)
                    eff_node_q = round((2.0 * r_pt_cap) ** 2, 2)
                    r_px_eff = r_pt_cap * fig_dpi / 72.0

                r_pt_eff = r_px_eff * 72.0 / fig_dpi
                if quiver_font_size is not None:
                    eff_font_q_card: int | float = (
                        quiver_font_size
                        if quiver_node_size is not None
                        else min(
                            float(quiver_font_size),
                            max(4.2, round(r_pt_eff * 1.22, 1)),
                        )
                    )
                else:
                    eff_font_q_card = max(
                        4.2, min(8.5, round(r_pt_eff * 1.12, 1))
                    )
                q.plot(
                    ax=box_ax,
                    layout=pos_q,
                    label=quiver_label,
                    node_size=eff_node_q,
                    font_size=eff_font_q_card,
                    gauge_shape=gauge_shape,
                    flavor_shape=flavor_shape,
                    edge_width=0.95,
                    node_color=quiver_node_color,
                    node_alpha=quiver_node_alpha,
                    show=False,
                    show_legend=False,
                )
                box_ax.set_axis_off()

        if title:
            ax.set_title(title)
        if filename:
            fig.savefig(filename, dpi=dpi, bbox_inches="tight")
            if created_fig:
                plt.close(fig)
        elif created_fig and show:
            _safe_plt_show(fig)
        elif created_fig:
            plt.close(fig)
        if return_fig:
            return fig
        return None

    def get_minimal_theories(self) -> list[Any]:
        """Return the node IDs of the minimal theories in the diagram.

        A minimal theory is defined as a node with no outgoing edges
        (out-degree 0).

        Returns:
            list[Any]: Node IDs corresponding to minimal theories.
        """
        self._ensure_built()
        return [n for n in self.graph.nodes() if self.graph.out_degree(n) == 0]

    def get_maximal_theories(self) -> list[Any]:
        """Return the node IDs of the maximal theories in the diagram.

        A maximal theory is defined as a root node with no incoming edges
        (in-degree 0).

        Returns:
            list[Any]: Node IDs corresponding to maximal theories.
        """
        self._ensure_built()
        return [n for n in self.graph.nodes() if self.graph.in_degree(n) == 0]

    def is_isomorphic(
        self,
        other: BaseDiagram | nx.DiGraph,
        *,
        match_slices: bool = True,
        use_transitive_reduction: bool = True,
    ) -> bool:
        """Test poset and slice-label isomorphism against another diagram.

        Supports cross-comparing `HasseDiagram`, `OrbitHasseDiagram`,
        `DeformerDiagram`, `BaseDiagram`, and NetworkX `DiGraph` instances as
        slice-labeled directed acyclic graphs.

        Args:
            other (BaseDiagram | nx.DiGraph): Target diagram container or
                NetworkX `DiGraph` to compare against.
            match_slices (bool, optional): If `True`, require covering edges
                to carry canonically equivalent elementary slice labels.
                Defaults to `True`.
            use_transitive_reduction (bool, optional): If `True`, transitively
                reduce both directed graphs to covering relations before
                testing isomorphism. Defaults to `True`.

        Returns:
            bool: `True` if the two diagrams are isomorphic.

        Raises:
            TypeError: If `other` is not a `BaseDiagram` or `nx.DiGraph`.
        """
        from .hasse import HasseDiagram

        self._ensure_built()

        def _to_clean_dag(obj: Any) -> nx.DiGraph:
            """Extract a slice-annotated stratification `DiGraph` from `obj`.

            Args:
                obj (Any): Diagram container or `nx.DiGraph`.

            Returns:
                nx.DiGraph: Extracted directed graph with `"slices"` edge
                attributes.

            Raises:
                TypeError: If `obj` has no compatible directed graph.
            """
            if isinstance(obj, HasseDiagram):
                obj._ensure_built()
                src_g = obj.graph
                is_hd = True
            elif isinstance(obj, BaseDiagram) or (
                hasattr(obj, "graph") and isinstance(obj.graph, nx.DiGraph)
            ):
                if hasattr(obj, "_ensure_built"):
                    obj._ensure_built()
                src_g = obj.graph
                is_hd = False
            elif isinstance(obj, nx.DiGraph):
                src_g = obj
                is_hd = False
            else:
                raise TypeError(
                    "Expected BaseDiagram, HasseDiagram, OrbitHasseDiagram, "
                    f"or nx.DiGraph for is_isomorphic, got "
                    f"{type(obj).__name__}."
                )

            dag = nx.DiGraph()
            dag.add_nodes_from(src_g.nodes())
            edge_slices: dict[tuple[Any, Any], list[str]] = {}
            for u, v, d in src_g.edges(data=True):
                if is_hd and not _is_stratification_edge(d):
                    continue
                dag.add_edge(u, v)
                edge_slices[(u, v)] = _extract_edge_slice_labels(d)

            if (
                use_transitive_reduction
                and dag.number_of_edges() > 0
                and nx.is_directed_acyclic_graph(dag)
            ):
                tr_g = nx.transitive_reduction(dag)
            else:
                tr_g = dag.copy()

            out_g = nx.DiGraph()
            out_g.add_nodes_from(tr_g.nodes())
            for u, v in tr_g.edges():
                out_g.add_edge(u, v, slices=edge_slices.get((u, v), []))
            return out_g

        g1 = _to_clean_dag(self)
        g2 = _to_clean_dag(other)

        if (
            g1.number_of_nodes() != g2.number_of_nodes()
            or g1.number_of_edges() != g2.number_of_edges()
        ):
            return False

        if not match_slices:
            return bool(nx.is_isomorphic(g1, g2))

        matcher = nx.isomorphism.DiGraphMatcher(
            g1,
            g2,
            edge_match=lambda e1, e2: _edge_slice_lists_equivalent(
                e1["slices"], e2["slices"]
            ),
        )
        return bool(matcher.is_isomorphic())

    def plot_theory_gallery(
        self,
        cols: int = 3,
        filename: str | None = None,
        save_to: str | None = None,
        figsize: tuple[float, float] | None = None,
        dpi: int = 300,
        show: bool = True,
        return_fig: bool = False,
        label: str = "N",
        node_size: int | float = 350,
        flavor_node_size: int | float | None = None,
        font_size: int = 8,
        layout: str | dict[int, tuple[float, float]] = "auto",
        gauge_shape: str = "o",
        flavor_shape: str = "s",
        edge_width: float = 1.5,
        node_color: Any = None,
        node_alpha: float | None = None,
    ) -> Figure | None:
        """Plot a grid gallery of distinct theory quivers in the diagram.

        Args:
            cols (int): Number of columns in the gallery grid. Defaults to 3.
            filename (str | None, optional): If provided, saves the gallery to
                this file. Defaults to None.
            save_to (str | None, optional): Alias for `filename`. Defaults to
                None.
            figsize (tuple[float, float] | None, optional): Explicit figure
                size `(width, height)` in inches. Defaults to None.
            dpi (int): Resolution in dots per inch when saving. Defaults to 300.
            show (bool): Whether to call `plt.show()` when `filename` is None.
                Defaults to True.
            return_fig (bool): If True, return the `matplotlib.figure.Figure`
                instance. Defaults to False.
            label (str): Node label mode passed to `Quiver.plot`. Defaults to
                `"N"`.
            node_size (int | float): Marker area in `pt^2` for gallery quiver
                nodes. Defaults to `350` so multi-node subplot quivers keep all
                edges clearly visible.
            flavor_node_size (int | float | None, optional): Optional separate
                marker area in `pt^2` for flavor framing nodes. Defaults to
                `None`.
            font_size (int): Font size for gallery node and edge labels.
                Defaults to `8`.
            layout (str | dict): Layout mode forwarded to `Quiver.plot`.
                Defaults to `"auto"`.
            gauge_shape (str): Matplotlib marker style for gauge nodes.
                Defaults to `"o"`.
            flavor_shape (str): Matplotlib marker style for flavor nodes.
                Defaults to `"s"`.
            edge_width (float): Line width of quiver edges in points. Defaults
                to `1.5`.
            node_color (Any, optional): Custom node fill color specification
                forwarded to `Quiver.plot` for each panel. Defaults to `None`.
            node_alpha (float | None, optional): Explicit node fill opacity in
                `[0.0, 1.0]` forwarded to `Quiver.plot` for each panel.
                Defaults to `None`.

        Returns:
            Figure | None: The Matplotlib `Figure` if `return_fig=True`,
            else None.

        Raises:
            TypeError: If `cols` is not an integer.
            ValueError: If `cols` is less than `1`.
        """
        if isinstance(cols, bool) or not isinstance(cols, int):
            raise TypeError(
                f"cols must be an integer >= 1, got {type(cols).__name__}."
            )
        if cols < 1:
            raise ValueError(f"cols must be >= 1, got {cols}.")
        if filename is None and save_to is not None:
            filename = save_to
        self._ensure_built()
        node_ids = sorted(
            n for n in self.graph.nodes() if n in self.theory_store
        )
        num_theories = len(node_ids)
        if num_theories == 0:
            fig, _ax = plt.subplots(figsize=figsize or (4, 4))
            if filename:
                fig.savefig(filename, dpi=dpi, bbox_inches="tight")
                plt.close(fig)
            elif show:
                _safe_plt_show(fig)
            else:
                plt.close(fig)
            return fig if return_fig else None

        rows = (num_theories + cols - 1) // cols
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=figsize or (cols * 4, rows * 4),
            squeeze=False,
        )
        axes_flat = axes.flatten()

        for i, node_id in enumerate(node_ids):
            ax = axes_flat[i]
            q = self.theory_store[node_id]
            q.plot(
                ax=ax,
                layout=layout,
                label=label,
                node_size=node_size,
                flavor_node_size=flavor_node_size,
                font_size=font_size,
                gauge_shape=gauge_shape,
                flavor_shape=flavor_shape,
                edge_width=edge_width,
                node_color=node_color,
                node_alpha=node_alpha,
                show=False,
                show_legend=False,
            )
            ax.set_title(f"Q{node_id} (Node {node_id})")

        for i in range(num_theories, len(axes_flat)):
            axes_flat[i].axis("off")

        plt.tight_layout()
        if filename:
            fig.savefig(filename, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        elif show:
            _safe_plt_show(fig)
        else:
            plt.close(fig)
        if return_fig:
            return fig
        return None

    def _compute_tikz_layout(
        self, layout: str, scale: float
    ) -> dict[int, tuple[float, float]]:
        """Compute 2D coordinates in centimeters for TikZ diagram export.

        Args:
            layout (str): Layout algorithm (`"dimension"`, `"dim_cb"`,
                `"dim_hb"`, `"hierarchical"`, `"circular"`, or `"spring"`).
            scale (float): Layer spacing scale in centimeters.

        Returns:
            dict[int, tuple[float, float]]: Mapping from node ID to `(x, y)`
            TikZ coordinates.

        Raises:
            ValueError: If `layout` is not a recognized layout mode.
        """
        active_nodes = [
            i for i in sorted(self.graph.nodes()) if i in self.theory_store
        ]
        if not active_nodes:
            return {}

        layers: list[list[int]] = []
        if layout == "hierarchical":
            levels = self._get_levels()
            for lvl in sorted({levels[n] for n in active_nodes}):
                layers.append(
                    sorted(n for n in active_nodes if levels[n] == lvl)
                )
        elif layout in ("dimension", "dim_cb", "dim_hb"):
            branch = "hb" if layout == "dim_hb" else "cb"
            use_node_dim = bool(self.graph.graph.get("use_node_dim"))
            dims: dict[int, int] = {}
            for nid in active_nodes:
                ndata = self.graph.nodes[nid]
                if use_node_dim and "dim" in ndata:
                    dims[nid] = int(ndata["dim"])
                elif branch == "cb":
                    dims[nid] = int(self.theory_store[nid].dim_cb)
                else:
                    hb_v = _dim_hb(self.theory_store[nid], warn=False)
                    dims[nid] = 0 if hb_v is None else int(hb_v)
            for d_val in sorted(set(dims.values()), reverse=True):
                layers.append(
                    sorted(n for n in active_nodes if dims[n] == d_val)
                )
        elif layout in ("circular", "spring"):
            if layout == "circular":
                raw = nx.circular_layout(self.graph)
            else:
                try:
                    raw = nx.spring_layout(self.graph, seed=42)
                except ImportError:
                    # Fall back to circular layout when SciPy is not installed
                    raw = nx.circular_layout(self.graph)
            return {
                nid: (
                    round(float(raw[nid][0]) * scale * 2.0, 3),
                    round(float(raw[nid][1]) * scale * 2.0, 3),
                )
                for nid in active_nodes
            }
        else:
            raise ValueError(
                f"Unsupported diagram layout {layout!r}. Expected "
                "'hierarchical', 'dimension', 'dim_cb', 'dim_hb', 'circular', "
                "or 'spring'."
            )

        pos: dict[int, tuple[float, float]] = {}
        levels = self._get_levels()
        level_groups: dict[int, list[int]] = {}
        for n in active_nodes:
            level_groups.setdefault(levels.get(n, 0), []).append(n)
        for grp in level_groups.values():
            grp.sort()

        num_layers = len(layers)
        for r_idx, row_nodes in enumerate(layers):
            y_val = round((num_layers - 1 - r_idx) * scale, 3)
            if abs(y_val) < 1e-9:
                y_val = 0.0
            w = len(row_nodes)
            for c_idx, nid in enumerate(row_nodes):
                if w == 1 and layout in ("dimension", "dim_cb", "dim_hb"):
                    lvl_nodes = level_groups.get(levels.get(nid, 0), [nid])
                    lw = len(lvl_nodes)
                    lc_idx = lvl_nodes.index(nid)
                    x_val = round((lc_idx - (lw - 1) / 2.0) * scale * 1.4, 3)
                else:
                    x_val = round((c_idx - (w - 1) / 2.0) * scale * 1.4, 3)
                if abs(x_val) < 1e-9:
                    x_val = 0.0
                pos[nid] = (x_val, y_val)
        return pos

    def to_tikz(
        self,
        layout: str = "dimension",
        include_preamble: bool = False,
        baseline: str = "0",
        font: str = r"\footnotesize",
        scale: float = 1.5,
        show_dim: bool = True,
        filename: str | None = None,
        node_color: Any = None,
    ) -> str:
        r"""Export the transition diagram to a LaTeX TikZ `tikzpicture` block.

        Args:
            layout (str, optional): Diagram layout mode (`"dimension"`,
                `"dim_cb"`, `"dim_hb"`, `"hierarchical"`, `"circular"`, or
                `"spring"`). Defaults to `"dimension"`.
            include_preamble (bool, optional): If `True`, prepend the standard
                LaTeX package and `\tikzset` definitions. Defaults to `False`.
            baseline (str, optional): TikZ baseline option. Defaults to `"0"`.
            font (str, optional): TikZ font size macro. Defaults to
                `r"\footnotesize"`.
            scale (float, optional): Vertical layer spacing in centimeters.
                Defaults to `1.5`.
            show_dim (bool, optional): If `True`, include the branch dimension
                `(d=...)` inside each theory node label. Defaults to `True`.
            filename (str | None, optional): Output `.tex` file path. Defaults
                to `None`.
            node_color (Any, optional): Fill color specification for diagram
                theory boxes: `None` (`"cyan!10"`), a uniform color (`xcolor`
                name/mix, HTML hex, or RGB tuple), a `{nid: color}` mapping
                (keyed by integer ID `0`, `"Q0"`, or `"default"`/`"all"`), or a
                per-node color sequence. Defaults to `None`.

        Returns:
            str: Complete TikZ `tikzpicture` source string.

        Raises:
            ValueError: If a per-node `node_color` sequence length does not
                match the number of placed diagram nodes.
            TypeError: If `node_color` has an unsupported type.
        """
        self._ensure_built()
        pos = self._compute_tikz_layout(layout=layout, scale=scale)
        placed_nids = [
            nid for nid in sorted(self.theory_store.keys()) if nid in pos
        ]
        header = rf"\begin{{tikzpicture}}[baseline={baseline},font={font}]"
        definecolor_lines: list[str] = []
        fill_by_nid: dict[int, str] = dict.fromkeys(placed_nids, "cyan!10")

        def _register_diag_color(spec_v: Any, cname: str) -> str:
            """Resolve `spec_v` to a TikZ fill token or scoped HTML color name.

            Args:
                spec_v (Any): Single color specification.
                cname (str): Scoped TikZ color macro name when hexadecimal
                    registration is needed.

            Returns:
                str: TikZ `fill=` color name or `xcolor` mix expression.
            """
            rgba_ov, tikz_direct = _parse_color_spec(spec_v)
            if tikz_direct is not None:
                return tikz_direct
            hex_code = (
                f"{round(rgba_ov[0] * 255):02X}"
                f"{round(rgba_ov[1] * 255):02X}"
                f"{round(rgba_ov[2] * 255):02X}"
            )
            definecolor_lines.append(
                f"    \\definecolor{{{cname}}}{{HTML}}{{{hex_code}}}"
            )
            return cname

        if node_color is not None:
            if isinstance(node_color, str) or _is_numeric_color_seq(
                node_color
            ):
                tok = _register_diag_color(node_color, "mqdiagcol")
                fill_by_nid = dict.fromkeys(placed_nids, tok)
            elif isinstance(node_color, Mapping):
                norm_map: dict[int | str, Any] = {}
                for raw_k, raw_v in node_color.items():
                    if raw_v is None:
                        continue
                    if isinstance(raw_k, str) and raw_k.strip().lower() in (
                        "default",
                        "all",
                    ):
                        norm_map["default"] = raw_v
                    else:
                        norm_map[_normalize_diagram_key(raw_k)] = raw_v
                default_tok = (
                    _register_diag_color(norm_map["default"], "mqdiagcoldef")
                    if "default" in norm_map
                    else "cyan!10"
                )
                for nid in placed_nids:
                    if nid in norm_map:
                        fill_by_nid[nid] = _register_diag_color(
                            norm_map[nid], f"mqdiagcol{nid}"
                        )
                    else:
                        fill_by_nid[nid] = default_tok
            elif isinstance(node_color, Sequence) and not isinstance(
                node_color, (str, bytes)
            ):
                seq_c = list(node_color)
                if len(seq_c) != len(placed_nids):
                    raise ValueError(
                        f"Sequence node_color length ({len(seq_c)}) must "
                        f"match the number of diagram nodes "
                        f"({len(placed_nids)})."
                    )
                for nid, item_c in zip(placed_nids, seq_c, strict=True):
                    if item_c is not None:
                        fill_by_nid[nid] = _register_diag_color(
                            item_c, f"mqdiagcol{nid}"
                        )
            else:
                raise TypeError(
                    f"Unsupported node_color {node_color!r} in "
                    "BaseDiagram.to_tikz."
                )

        lines: list[str] = [header, *definecolor_lines]
        for nid in placed_nids:
            x, y = pos[nid]
            q = self.theory_store[nid]
            if show_dim:
                ndata = self.graph.nodes[nid]
                if bool(self.graph.graph.get("use_node_dim")) and (
                    "dim" in ndata
                ):
                    d_str = str(int(ndata["dim"]))
                elif layout == "dim_hb":
                    hb_v = _dim_hb(q, warn=False)
                    d_str = "N/A" if hb_v is None else str(hb_v)
                else:
                    d_str = str(int(q.dim_cb))
                lbl = f"$Q_{{{nid}}}\\; (d={d_str})$"
            else:
                lbl = f"$Q_{{{nid}}}$"
            lines.append(
                "    \\node[draw=black, thick, rounded corners=3pt, "
                f"fill={fill_by_nid[nid]}, inner sep=3pt] "
                f"(Q{nid}) at ({x}, {y}) {{{lbl}}};"
            )

        for u, v, d in self.graph.edges(data=True):
            if u not in pos or v not in pos:
                continue
            edge_style = d.get("style", "solid")
            if edge_style == "both":
                kp_raw = sort_algebra_labels(
                    d.get("kp_types") or d.get("types", [])
                )
                q_raw = sort_algebra_labels(
                    d.get("quotient_types") or d.get("types", [])
                )
                kp_tex = ", ".join(
                    _format_diagram_edge_label_latex(t) for t in kp_raw
                )
                q_tex = ", ".join(
                    _format_diagram_edge_label_latex(t) for t in q_raw
                )
                kp_style = "->, >=stealth, thick, bend left=18"
                q_style = "->, >=stealth, thick, dashed, bend right=18"
                if kp_tex:
                    lines.append(
                        f"    \\draw[{kp_style}] (Q{u}) to "
                        "node[midway, left] "
                        f"{{$\\\\scriptstyle {kp_tex}$}} (Q{v});".replace(
                            "\\\\", "\\"
                        )
                    )
                else:
                    lines.append(f"    \\draw[{kp_style}] (Q{u}) to (Q{v});")
                if q_tex:
                    lines.append(
                        f"    \\draw[{q_style}] (Q{u}) to "
                        "node[midway, right] "
                        f"{{$\\\\scriptstyle {q_tex}$}} (Q{v});".replace(
                            "\\\\", "\\"
                        )
                    )
                else:
                    lines.append(f"    \\draw[{q_style}] (Q{u}) to (Q{v});")
                continue
            if edge_style == "dashed":
                style_str = "->, >=stealth, thick, dashed"
            elif edge_style == "dotted":
                style_str = "->, >=stealth, thick, dotted"
            else:
                style_str = "->, >=stealth, thick"
            tikz_ecol = d.get("tikz_color")
            if tikz_ecol:
                style_str = f"{style_str}, draw={tikz_ecol}"
            raw_types = sort_algebra_labels(d.get("types", []))
            lbl_tex = ", ".join(
                _format_diagram_edge_label_latex(t) for t in raw_types
            )
            xu, yu = pos[u]
            xv, yv = pos[v]
            collinear_skip = abs(xu - xv) < 1e-6 and any(
                w not in (u, v)
                and abs(pos[w][0] - xu) < 1e-6
                and min(yu, yv) + 1e-6 < pos[w][1] < max(yu, yv) - 1e-6
                for w in pos
            )
            if collinear_skip:
                style_str = f"{style_str}, bend right=35"
                side = "left"
            elif abs(yu - yv) < 1e-6:
                side = "above"
            elif xv < xu - 1e-6:
                side = "left"
            else:
                side = "right"
            if lbl_tex:
                conn = "to" if collinear_skip else "--"
                lines.append(
                    f"    \\draw[{style_str}] (Q{u}) {conn} "
                    f"node[midway, {side}] "
                    f"{{$\\\\scriptstyle {lbl_tex}$}} (Q{v});".replace(
                        "\\\\", "\\"
                    )
                )
            else:
                lines.append(
                    f"    \\draw[{style_str}] (Q{u}) to (Q{v});"
                    if collinear_skip
                    else f"    \\draw[{style_str}] (Q{u}) -- (Q{v});"
                )

        lines.append(r"\end{tikzpicture}")
        tikz_code = "\n".join(lines)
        if include_preamble:
            tikz_code = tikz_preamble() + "\n\n" + tikz_code
        if filename is not None:
            with open(filename, "w", encoding="utf-8") as fh:
                fh.write(tikz_code + "\n")
        return tikz_code

    def to_latex(self, **kwargs: Any) -> str:
        """Alias for `to_tikz()`.

        Args:
            **kwargs (Any): Keyword arguments forwarded to `to_tikz()`.

        Returns:
            str: Complete TikZ `tikzpicture` source string.
        """
        return self.to_tikz(**kwargs)

    def _spine_summary_info(self) -> tuple[int, int] | None:
        """Return `(num_spines, max_spine_len)` if supported by subclass.

        Returns:
            tuple[int, int] | None: Spine count and maximum spine length, or
                None if not applicable.
        """
        return None

    def __repr__(self) -> str:
        """Return a concise single-line summary of the diagram.

        Returns:
            str: Single-line developer summary string.
        """
        cls_name = self.__class__.__name__
        if not self._built and len(self.theory_store) == 0:
            return f"{cls_name}(root={self.quiver!r}, built=False)"
        n_nodes = self.graph.number_of_nodes()
        n_edges = self.graph.number_of_edges()
        min_ids = [
            f"Q{n}" for n in self.graph.nodes() if self.graph.out_degree(n) == 0
        ]
        spine_info = self._spine_summary_info()
        if spine_info is not None:
            n_spines, max_len = spine_info
            return (
                f"{cls_name}(theories={n_nodes}, transitions={n_edges}, "
                f"minimal={min_ids}, spines={n_spines}, "
                f"max_spine_length={max_len})"
            )
        return (
            f"{cls_name}(theories={n_nodes}, transitions={n_edges}, "
            f"minimal={min_ids})"
        )

    def __str__(self) -> str:
        """Return a human-readable multi-line summary of the diagram.

        Returns:
            str: Multi-line summary string.
        """
        cls_name = self.__class__.__name__
        if not self._built and len(self.theory_store) == 0:
            return (
                f"{cls_name} (unbuilt -- call .build(), .plot(), or index "
                f"diagram['Q0'] to construct)\nRoot: {self.quiver!r}"
            )
        n_nodes = self.graph.number_of_nodes()
        n_edges = self.graph.number_of_edges()
        min_nodes = [
            n for n in self.graph.nodes() if self.graph.out_degree(n) == 0
        ]
        min_parts = []
        for n in min_nodes:
            hb_v = _dim_hb(self.theory_store[n], warn=False)
            hb_s = "N/A" if hb_v is None else str(hb_v)
            min_parts.append(
                f"Q{n} (dim_CB={self.theory_store[n].dim_cb}, dim_HB={hb_s})"
            )
        min_str = ", ".join(min_parts)
        lines = [
            f"{cls_name}: {n_nodes} theories, {n_edges} transitions",
            f"Minimal theories: {min_str or 'none'}",
        ]
        spine_info = self._spine_summary_info()
        if spine_info is not None:
            n_spines, max_len = spine_info
            lines.append(
                f"Spines: {n_spines} (max length: {max_len} transitions)"
            )
        if n_edges > 0:
            edge_strs = [
                f"Q{u} -> Q{v} [{', '.join(d.get('types', []))}]"
                for u, v, d in self.graph.edges(data=True)
            ]
            lines.append("Transitions: " + "; ".join(edge_strs))
        return "\n".join(lines)

    def summary(self) -> str:
        """Build the diagram if needed and return a multi-line text summary.

        Returns:
            str: Formatted multi-line summary of theories, leaves, spines, and
            transitions.
        """
        self._ensure_built()
        return str(self)

    def _repr_html_(self) -> str:
        """Render an HTML summary table of the diagram for Jupyter notebooks.

        Returns:
            str: HTML summary table string.
        """
        cls_name = self.__class__.__name__
        if not self._built and len(self.theory_store) == 0:
            return (
                f"<div><strong>{cls_name}</strong> (unbuilt &mdash; call "
                "<code>.build()</code>, <code>.plot()</code>, or index "
                "<code>['Q0']</code> to construct)</div>"
            )
        n_nodes = self.graph.number_of_nodes()
        n_edges = self.graph.number_of_edges()
        min_nodes = [
            f"Q{n}" for n in self.graph.nodes() if self.graph.out_degree(n) == 0
        ]
        spine_info = self._spine_summary_info()
        spine_html = ""
        if spine_info is not None:
            n_spines, max_len = spine_info
            spine_html = (
                f", <code>spines = {n_spines}</code> (max length {max_len})"
            )

        header = (
            f"<div><strong>{cls_name}</strong> ({n_nodes} theories, "
            f"{n_edges} transitions) &mdash; minimal: "
            f"<code>{', '.join(min_nodes) or 'none'}</code>{spine_html}</div>"
        )
        rows = []
        for nid in sorted(self.theory_store.keys()):
            q = self.theory_store[nid]
            is_min = self.graph.out_degree(nid) == 0
            if is_min:
                role = "Minimal (leaf)"
            elif nid == 0:
                role = "Root"
            else:
                role = "Intermediate"
            out_transitions = ", ".join(
                f"Q{v} ({', '.join(self.graph.edges[nid, v].get('types', []))})"
                for v in sorted(self.graph.successors(nid))
            )
            nodes_desc = ", ".join(nd.label for nd in q.nodes)
            trans_cell = out_transitions or "-"
            hb_v = _dim_hb(q, warn=False)
            hb_s = "N/A" if hb_v is None else str(hb_v)
            rows.append(
                f"<tr><td style='padding:2px 8px;'><code>Q{nid}</code></td>"
                f"<td style='padding:2px 8px;'>{role}</td>"
                f"<td style='padding:2px 8px;'><code>{nodes_desc}</code></td>"
                f"<td style='padding:2px 8px;'>{q.dim_cb}</td>"
                f"<td style='padding:2px 8px;'>{hb_s}</td>"
                f"<td style='padding:2px 8px;'>{trans_cell}</td></tr>"
            )
        table = (
            "<table style='margin-top:4px;border-collapse:collapse;'>"
            "<thead><tr>"
            "<th style='padding:2px 8px;text-align:left;'>ID</th>"
            "<th style='padding:2px 8px;text-align:left;'>Role</th>"
            "<th style='padding:2px 8px;text-align:left;'>Nodes</th>"
            "<th style='padding:2px 8px;text-align:left;'>dim_CB</th>"
            "<th style='padding:2px 8px;text-align:left;'>dim_HB</th>"
            "<th style='padding:2px 8px;text-align:left;'>Transitions</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        )
        return f"<div>{header}{table}</div>"

    def save(
        self,
        path: Any,
        format: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Save this diagram to disk in `.mqdb`, `.json`, or `.pkl` format.

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Inferred from `path` extension when
                `None`. Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from ..io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)

    @classmethod
    def load(
        cls,
        path: Any,
        format: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Load a diagram (`BaseDiagram`, `HasseDiagram`, `DeformerDiagram`).

        Args:
            path (str | Path): Source filesystem path (`.mqdb`, `.json`, or
                `.pkl`).
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Auto-detected when `None`. Defaults
                to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.load`.

        Returns:
            BaseDiagram: Hydrated diagram instance of type `cls`.

        Raises:
            TypeError: If the loaded object is not an instance of `cls`.
        """
        from ..io import load as _load_mqtools

        loaded = _load_mqtools(path, format=format, **kwargs)
        if not isinstance(loaded, cls):
            raise TypeError(
                f"Loaded object from {path!r} has type "
                f"{type(loaded).__name__}, expected {cls.__name__}."
            )
        return loaded
