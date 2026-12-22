"""Hasse diagram construction for quiver subtraction and symplectic leaves.

Builds partially ordered sets of theories reachable via Kraft--Procesi quiver
subtraction, decorated quiver subtraction, decay and fission, direct
Higgs-branch subtraction, combined Coulomb x Higgs phase stratifications,
discrete diagram wreathing, and symmetry mitosis.
"""

from __future__ import annotations

import copy
import re
from collections import deque
from typing import TYPE_CHECKING, Any

import networkx as nx

from .. import analysis
from ..deformation.decay_fission import DecayAndFission
from ..deformation.decorated_subtraction import DecoratedQuiverSubtraction
from ..deformation.higgs_subtraction import (
    HiggsBranchSubtraction,
    namikawa_weyl_group,
)
from ..deformation.orbifolds import brane_lock_cones
from ..deformation.subtraction import QuiverSubtraction
from ..physics import _unpack_edge_channels
from ..physics import dim_hb as _dim_hb
from ..quiver import Quiver
from ..union import QuiverUnion
from ..utils import _emit_user_warning, sort_algebra_labels
from .base import BaseDiagram


if TYPE_CHECKING:
    from ..liealgebras.nilpotent_orbits import (
        NilpotentOrbitList,
        OrbitHasseDiagram,
    )


def _unpack_match_branches(match: Any, **kwargs: Any) -> list[Quiver]:
    """Unpack all daughter `Quiver` cones from a subtraction match.

    Handles both `Quiver` and multi-cone `QuiverUnion` results so multi-cone
    quotient or subtraction branches are never collapsed or lost.

    Args:
        match (Any): Subtraction match or transition object supporting
            `.branches(...)` or `.apply(...)`.
        **kwargs (Any): Keyword arguments forwarded to `.branches` or `.apply`.

    Returns:
        list[Quiver]: Individual daughter `Quiver` instances.
    """
    raw_items: list[Any]
    if hasattr(match, "branches"):
        raw_items = list(match.branches(**kwargs))
    elif hasattr(match, "apply"):
        applied = match.apply(**kwargs)
        raw_items = [applied] if applied is not None else []
    else:
        res = getattr(match, "result", None)
        raw_items = [res] if res is not None else []

    cones: list[Quiver] = []
    for item in raw_items:
        if item is None:
            continue
        if isinstance(item, QuiverUnion):
            cones.extend(c.copy() for c in item.cones)
        elif isinstance(item, Quiver):
            cones.append(item)
    return cones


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
    elif s == "chi":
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


def _dualize_slice_label(label: str) -> str:
    """Map an elementary slice label to its 3d mirror / FJLS dual slice.

    Implements Langlands-dual Kleinian-surface <-> minimal-nilpotent-orbit
    inversion (`A_k <-> a_k`, `D_k <-> d_k`, `E_k <-> e_k`, `B_k <-> c_k`,
    `C_k <-> b_k`, `F_4 <-> f_4`, `G_2 <-> g_2`, with `A_1 <-> A_1`).

    Args:
        label (str): Input slice label (e.g. `"A3"`, `"A3^(1)"`, `"B3"`,
            `"c3"`, `"2A2"`).

    Returns:
        str: 3d mirror dual slice label.
    """
    mult, core = _strip_slice_decorations(label)
    if not core:
        return label

    prefix = f"{mult}" if mult > 1 else ""
    s = core.replace(" ", "")

    # Normalize affine notation to minimal-orbit tokens first
    m_aff = re.match(r"^([A-Za-z]+)_?(\d+)\^\((\d+)\)$", s)
    if m_aff:
        fam_a = m_aff.group(1).upper()
        rk_a = int(m_aff.group(2))
        tw_a = int(m_aff.group(3))
        if tw_a == 1:
            if fam_a in ("A", "C") and rk_a == 1:
                s = "A1"
            else:
                s = f"{fam_a.lower()}{rk_a}"
        elif tw_a == 2:
            if fam_a == "A":
                s = "A1" if rk_a == 1 else f"a{rk_a}"
            elif fam_a == "D":
                s = "a3" if rk_a == 3 else f"d{rk_a}"
            elif fam_a == "E" and rk_a == 6:
                s = "e6"
        elif tw_a == 3 and fam_a == "D" and rk_a == 4:
            s = "d4"

    # Normalize FJLS Kleinian outer-automorphism notation
    if s in ("E6^+", "E_6^+"):
        s = "F4"
    elif s in ("D4^++", "D_4^++"):
        s = "G2"
    else:
        m_ap = re.match(r"^A_?(\d+)\^\+$", s)
        m_dp = re.match(r"^D_?(\d+)\^\+$", s)
        if m_ap and int(m_ap.group(1)) >= 3 and int(m_ap.group(1)) % 2 == 1:
            s = f"B{(int(m_ap.group(1)) + 1) // 2}"
        elif m_dp and int(m_dp.group(1)) >= 3:
            s = f"C{int(m_dp.group(1)) - 1}"

    s_clean = s.replace("{", "").replace("}", "").replace("_", "")
    m_up = re.match(r"^([ABCDEFG])(\d+)$", s_clean)
    if m_up:
        fam_u, rk_u = m_up.group(1), int(m_up.group(2))
        if fam_u in ("A", "B", "C") and rk_u == 1:
            return f"{prefix}A1"
        if fam_u == "D" and rk_u == 2:
            eff_m = 2 * mult
            return f"{eff_m}A1"
        if fam_u == "D" and rk_u == 3:
            return f"{prefix}a3"
        if fam_u == "B":
            return f"{prefix}c{rk_u}"
        if fam_u == "C":
            return f"{prefix}b{rk_u}"
        return f"{prefix}{fam_u.lower()}{rk_u}"

    m_lo = re.match(r"^([abcdefg])(\d+)$", s_clean)
    if m_lo:
        fam_l, rk_l = m_lo.group(1), int(m_lo.group(2))
        if fam_l in ("a", "b", "c") and rk_l == 1:
            return f"{prefix}A1"
        if fam_l == "d" and rk_l == 2:
            eff_m = 2 * mult
            return f"{eff_m}A1"
        if fam_l == "d" and rk_l == 3:
            return f"{prefix}A3"
        if fam_l == "b":
            return f"{prefix}C{rk_l}"
        if fam_l == "c":
            return f"{prefix}B{rk_l}"
        return f"{prefix}{fam_l.upper()}{rk_l}"

    return label


def _slice_quaternionic_dim(label: str) -> int | None:
    """Return the quaternionic dimension `dim_H` of a known elementary slice.

    Args:
        label (str): Elementary slice label.

    Returns:
        int | None: Quaternionic slice dimension if known, otherwise `None`.
    """
    _mult, core = _strip_slice_decorations(label)
    if not core:
        return None
    s = core.replace(" ", "")

    m_aff = re.match(r"^([A-Za-z]+)_?(\d+)\^\((\d+)\)$", s)
    if m_aff:
        fam_a = m_aff.group(1).upper()
        rk_a = int(m_aff.group(2))
        tw_a = int(m_aff.group(3))
        if tw_a == 1:
            s = "A1" if (fam_a in ("A", "C") and rk_a == 1) else (
                f"{fam_a.lower()}{rk_a}"
            )
        elif tw_a == 2:
            if fam_a == "A":
                s = "A1" if rk_a == 1 else f"a{rk_a}"
            elif fam_a == "D":
                s = "a3" if rk_a == 3 else f"d{rk_a}"
            elif fam_a == "E" and rk_a == 6:
                s = "e6"
        elif tw_a == 3 and fam_a == "D" and rk_a == 4:
            s = "d4"

    if s in ("m", "m'", "A0", "A_0", "E6^+", "D4^++"):
        return 1
    if s in ("Y(4)", "tau", "cg2", "ac_2", "a2^+", "h_{2,2}", "a2/S2"):
        return 2
    if s in ("ag2", "d4^++", "chi"):
        return 5
    if s in ("ae6", "e6^+"):
        return 11
    if re.match(r"^[AD]\d+\^\+$", s.replace("_", "")):
        return 1
    m_ack = re.match(r"^(?:ac_?|a_?)(\d+)\^\+$", s)
    if m_ack:
        return int(m_ack.group(1))
    m_ack2 = re.match(r"^ac_?(\d+)$", s)
    if m_ack2:
        return int(m_ack2.group(1))

    s_clean = s.replace("{", "").replace("}", "").replace("_", "")
    if re.match(r"^[ABCDEFG]\d+$", s_clean):
        return 1
    m_lo = re.match(r"^([abcdefg])(\d+)$", s_clean)
    if m_lo:
        fam_l, rk_l = m_lo.group(1), int(m_lo.group(2))
        if fam_l == "a":
            return rk_l
        if fam_l == "b":
            return 1 if rk_l <= 1 else (2 * rk_l - 2)
        if fam_l == "c":
            return rk_l
        if fam_l == "d":
            return 1 if rk_l <= 2 else (2 * rk_l - 3)
        if fam_l == "g" and rk_l == 2:
            return 3
        if fam_l == "f" and rk_l == 4:
            return 8
        if fam_l == "e":
            return {6: 11, 7: 17, 8: 29}.get(rk_l)
    return None


def _normalize_kleinian_for_namikawa(label: str) -> str:
    """Normalize FJLS or OS Kleinian surface tokens for `namikawa_weyl_group`.

    Args:
        label (str): Raw slice label on a top codimension-1 covering edge.

    Returns:
        str: Token understood by `namikawa_weyl_group` (e.g. `"B3"`, `"C3"`,
        `"F4"`, `"G2"`, `"A3"`, `"A1"`).
    """
    s = label.strip()
    for suf in ("_OS", "_os", "_framed", "_electric", "_KP", "_sub"):
        if s.endswith(suf) and len(s) > len(suf):
            s = s[: -len(suf)].strip()
    while True:
        m_par = re.match(r"^\(([^()]+)\)$", s)
        if m_par:
            s = m_par.group(1).strip()
        else:
            break
    s_ns = s.replace(" ", "")
    if s_ns in ("E6^+", "E_6^+"):
        return "F4"
    if s_ns in ("D4^++", "D_4^++"):
        return "G2"
    m_ap = re.match(r"^A_?(\d+)\^\+$", s_ns)
    if m_ap and int(m_ap.group(1)) >= 3 and int(m_ap.group(1)) % 2 == 1:
        return f"B{(int(m_ap.group(1)) + 1) // 2}"
    m_dp = re.match(r"^D_?(\d+)\^\+$", s_ns)
    if m_dp and int(m_dp.group(1)) >= 2:
        rk_c = int(m_dp.group(1)) - 1
        return "A1" if rk_c == 1 else f"C{rk_c}"
    return s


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
    """Extract stratification slice labels from a `HasseDiagram` or orbit edge.

    Args:
        edata (dict[str, Any]): Edge attribute dictionary from `HasseDiagram`,
            `OrbitHasseDiagram`, or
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


def _filter_quotient_spec_by_families(
    q_spec: Any,
    families: set[str],
    is_os_quiver: bool,
) -> tuple[Any, list[str] | None]:
    """Resolve `quotients` / `quotient_templates` against allowed families.

    Args:
        q_spec (Any): User-supplied quotient specification (`None`, `True`,
            `str`, `Quiver`, or list of strings/`Quiver`s/`(name, Quiver)`
            tuples).
        families (set[str]): Active quotient transition families (`"unitary"`,
            `"classical"`, `"orthosymplectic"`).
        is_os_quiver (bool): Whether the current quiver is orthosymplectic.

    Returns:
        tuple[Any, list[str] | None]: Pair `(templates_arg, algebra_arg)` ready
        for `Quiver.available_quotients`.
    """
    if is_os_quiver:
        if "orthosymplectic" not in families:
            return [], None
        if q_spec is None or q_spec is True:
            return None, None
        return q_spec, None

    allowed_alg: list[str] = []
    if "unitary" in families:
        allowed_alg.append("SU")
    if "classical" in families:
        allowed_alg.extend(["USp", "SO"])
    if not allowed_alg:
        return [], None

    if q_spec is None or q_spec is True:
        return None, allowed_alg

    def token_ok(tok: str) -> bool:
        """Check whether a quotient label belongs to an active family.

        Args:
            tok (str): Quotient group or template name.

        Returns:
            bool: `True` if `tok` matches an active quotient family.
        """
        cls = Quiver._classify_quotient_token(tok)
        if cls == "SU":
            return "unitary" in families
        if cls in ("USp", "SO"):
            return "classical" in families
        if cls == "OS":
            return "orthosymplectic" in families
        return False

    if isinstance(q_spec, str):
        return (q_spec, None) if token_ok(q_spec) else ([], None)
    if isinstance(q_spec, Quiver):
        t_os = q_spec.graph_type == "OS" or any(
            n.algebra in ("SO", "USp") for n in q_spec.nodes
        )
        if t_os:
            return (
                (q_spec, None) if "orthosymplectic" in families else ([], None)
            )
        return q_spec, (allowed_alg[0] if len(allowed_alg) == 1 else None)
    if isinstance(q_spec, list):
        if not q_spec:
            return [], None
        if isinstance(q_spec[0], str):
            kept = [s for s in q_spec if token_ok(str(s))]
            return kept, None
        if isinstance(q_spec[0], tuple):
            kept_pairs = []
            for nm, tmpl in q_spec:
                t_os = tmpl.graph_type == "OS" or any(
                    n.algebra in ("SO", "USp") for n in tmpl.nodes
                )
                if t_os:
                    if "orthosymplectic" in families:
                        kept_pairs.append((nm, tmpl))
                elif token_ok(str(nm)):
                    kept_pairs.append((nm, tmpl))
            return kept_pairs, None
    return q_spec, None


def _perm_cycles_to_map(
    cycles: list[tuple[int, ...]],
    nodes: list[int],
) -> dict[int, int]:
    """Convert disjoint cycle notation into a full node permutation map.

    Args:
        cycles (list[tuple[int, ...]]): Disjoint permutation cycles.
        nodes (list[int]): Complete vertex index list.

    Returns:
        dict[int, int]: Bijection `u -> g(u)` over `nodes`.
    """
    mp = {u: u for u in nodes}
    for cyc in cycles:
        k = len(cyc)
        for idx, u in enumerate(cyc):
            mp[int(u)] = int(cyc[(idx + 1) % k])
    return mp


def _subgroup_node_orbits(
    subgroup: analysis.SymmetryGroup,
    nodes: list[int],
) -> list[tuple[int, ...]]:
    """Compute non-trivial disjoint vertex orbits (`len >= 2`) of `subgroup`.

    Args:
        subgroup (analysis.SymmetryGroup): Permutation subgroup acting on
            `nodes`.
        nodes (list[int]): Ordered vertex indices of the quiver.

    Returns:
        list[tuple[int, ...]]: Sorted list of disjoint orbits of size `>= 2`.
    """
    buckets: dict[int, set[int]] = {u: {u} for u in nodes}
    for elem in subgroup:
        for cyc in elem:
            c_ints = [int(x) for x in cyc]
            merged: set[int] = set()
            for x in c_ints:
                merged |= buckets.get(x, {x})
            for x in merged:
                buckets[x] = merged
    unique_orbs = {
        tuple(sorted(orb)) for orb in buckets.values() if len(orb) >= 2
    }
    return sorted(unique_orbs)


def _subgroup_elements_set(
    subgroup: analysis.SymmetryGroup,
    nodes: list[int],
) -> frozenset[tuple[tuple[int, int], ...]]:
    """Represent a permutation subgroup by its canonical element mappings.

    Args:
        subgroup (analysis.SymmetryGroup): Permutation subgroup.
        nodes (list[int]): Vertex indices acted upon.

    Returns:
        frozenset[tuple[tuple[int, int], ...]]: Set of full mappings.
    """
    elems: set[tuple[tuple[int, int], ...]] = set()
    elems.add(tuple((u, u) for u in sorted(nodes)))
    for cyc_list in subgroup:
        mp = _perm_cycles_to_map(cyc_list, nodes)
        elems.add(tuple(sorted(mp.items())))
    return frozenset(elems)


def _folding_transition_slice(
    ord_lo: int,
    ord_hi: int,
    delta_cb: int,
) -> str:
    """Determine the transverse slice label of a subgroup-folding step.

    Maps a minimal subgroup inclusion `H_lo < H_hi` of index
    `p = ord_hi // ord_lo` reducing the Coulomb dimension by `delta_cb >= 1`
    to its elementary slice (`A1` / `c_k` for involutions, `m` for `S_2 < S_3`
    sheet merging, and `A_{p-1}` / `a_{delta_cb}` for pure cyclic foldings).

    Args:
        ord_lo (int): Order of smaller stabilizer subgroup `H_lo`.
        ord_hi (int): Order of larger stabilizer subgroup `H_hi`.
        delta_cb (int): Quaternionic Coulomb codimension `> 0`.

    Returns:
        str: Canonical transverse slice label.
    """
    index_p = max(2, ord_hi // max(1, ord_lo))
    if index_p == 2:
        return "A1" if delta_cb == 1 else f"c{delta_cb}"
    if index_p == 3 and ord_lo >= 2:
        return "m" if delta_cb == 1 else f"c{delta_cb}"
    if ord_lo == 1 and delta_cb == 1:
        return f"A{index_p - 1}"
    return f"a{delta_cb}"


class HasseDiagram(BaseDiagram):
    """Constructs moduli-space Hasse diagrams across subtraction and branches.

    Supports Kraft--Procesi quiver subtraction (`mode="subtraction"` /
    `"auto"`), decorated quiver subtraction (`mode="decorated"`), rebalance-free
    decay and fission (`mode="decay_fission"`), direct Higgs-branch
    stratification (`branch="higgs"`), combined Coulomb x Higgs phase diagrams
    (`branch="full"`), discrete diagram wreathing (`wreathing`), and `ON^0`
    symmetry-mitosis diamond detection (`mitosis=True`).
    """

    def __init__(
        self,
        quiver: Quiver | QuiverUnion,
        auto_build: bool = False,
        **build_kwargs: Any,
    ) -> None:
        """Initialize the Hasse diagram engine for a parent quiver or union.

        Args:
            quiver (Quiver | QuiverUnion): Root `Quiver` or multi-cone
                `QuiverUnion`.
            auto_build (bool): If `True`, immediately call `self.build()` upon
                initialization. Defaults to `False`.
            **build_kwargs (Any): Default keyword arguments forwarded to
                `build` when built automatically or lazily.
        """
        kw = dict(build_kwargs)
        if isinstance(quiver, QuiverUnion):
            cones = list(quiver.cones)
            root_q = cones[0].copy() if cones else Quiver([], [])
            if len(cones) >= 2:
                kw.setdefault("_input_cones", cones)
        else:
            root_q = quiver
        super().__init__(root_q, auto_build=auto_build, **kw)

    def _get_node_dim(self, nid: int) -> int:
        """Return the active quaternionic leaf/stratum dimension of `nid`.

        Args:
            nid (int): Diagram vertex identifier.

        Returns:
            int: Quaternionic dimension of stratum `nid`.
        """
        ndata = self.graph.nodes[nid] if nid in self.graph else {}
        if bool(self.graph.graph.get("use_node_dim")) and "dim" in ndata:
            return int(ndata["dim"])
        if nid in self.theory_store:
            return int(self.theory_store[nid].dim_cb)
        return int(ndata.get("dim", 0))

    def _record_strat_edge(
        self,
        u_id: int,
        v_id: int,
        slice_name: str,
        *,
        multiplicity_hits: int = 1,
    ) -> None:
        """Insert or merge a solid stratification edge `u_id -> v_id`.

        Args:
            u_id (int): Source diagram vertex ID.
            v_id (int): Target diagram vertex ID.
            slice_name (str): Elementary transition slice label.
            multiplicity_hits (int, optional): Number of independent
                commuting matches realizing `slice_name` between `u_id` and
                `v_id`. Defaults to `1`.
        """
        if u_id == v_id:
            return
        if not self.graph.has_edge(u_id, v_id):
            self.graph.add_edge(
                u_id,
                v_id,
                types=[slice_name],
                kp_types=[slice_name],
                kp_multiplicity={slice_name: max(1, multiplicity_hits)},
                style="solid",
            )
        else:
            edge_data = self.graph.get_edge_data(u_id, v_id)
            kp_list = edge_data.setdefault("kp_types", [])
            if slice_name not in kp_list:
                kp_list.append(slice_name)
            if slice_name not in edge_data["types"]:
                edge_data["types"].append(slice_name)
            mult_map = edge_data.setdefault("kp_multiplicity", {})
            mult_map[slice_name] = max(
                int(mult_map.get(slice_name, 1)),
                max(1, multiplicity_hits),
            )
            if edge_data.get("style") == "dashed" and not (
                edge_data.get("kind") == "fission"
                or edge_data.get("fission_types")
            ):
                edge_data["style"] = "both"

    def _record_quotient_edge(
        self,
        u_id: int,
        v_id: int,
        sub_name: str,
    ) -> None:
        """Insert or merge a dashed quotient-subtraction edge `u_id -> v_id`.

        Args:
            u_id (int): Source diagram vertex ID.
            v_id (int): Target diagram vertex ID.
            sub_name (str): Quotient group label (e.g. `"SU(2)"`, `"G2"`).
        """
        if u_id == v_id:
            return
        if not self.graph.has_edge(u_id, v_id):
            self.graph.add_edge(
                u_id,
                v_id,
                types=[sub_name],
                quotient_types=[sub_name],
                style="dashed",
            )
        else:
            edge_data = self.graph.get_edge_data(u_id, v_id)
            q_list = edge_data.setdefault("quotient_types", [])
            if sub_name not in q_list:
                q_list.append(sub_name)
            if sub_name not in edge_data["types"]:
                edge_data["types"].append(sub_name)
            if edge_data.get("style", "solid") == "solid":
                edge_data["style"] = "both"

    def _step_coulomb_subtractions(
        self,
        current_quiver: Quiver,
        *,
        use_decorated: bool,
        root_has_flavors: bool,
        rank_limit: int | None,
        algebra: str | list[str] | None,
        include_kleinian: bool | None,
        include_submultiplicity: bool | None,
        include_exotic_slices: bool | None,
        include_node_merging: bool,
        allow_bad_quivers: bool,
    ) -> list[tuple[str, Quiver, tuple[int, ...]]]:
        """Enumerate single-step Coulomb subtractions on `current_quiver`.

        Args:
            current_quiver (Quiver): Prepared parent quiver at current node.
            use_decorated (bool): Whether to use `DecoratedQuiverSubtraction`.
            root_has_flavors (bool): Whether the UV root quiver was framed.
            rank_limit (int | None): Optional template Cartan rank bound.
            algebra (str | list[str] | None): Optional slice/algebra filter.
            include_kleinian (bool | None): Kleinian surface inclusion flag.
            include_submultiplicity (bool | None): Sub-multiplicity flag.
            include_exotic_slices (bool | None): Exotic slice inclusion flag.
            include_node_merging (bool): Decorated Rule 3 node-merge flag.
            allow_bad_quivers (bool): Whether `"Bad"` daughters are allowed.

        Returns:
            list[tuple[str, Quiver, tuple[int, ...]]]: Triples
            `(slice_name, daughter_quiver, matched_nodes_tuple)`.
        """
        if current_quiver.n == 0:
            return []

        curr_is_os = current_quiver.graph_type == "OS" or any(
            n.algebra in ("SO", "USp") for n in current_quiver.nodes
        )
        curr_has_nsl = any(
            u != v
            and any(
                abs(qu) != 1 or abs(qv) != 1
                for _, qu, qv in _unpack_edge_channels(
                    d.get("weight", 1),
                    u,
                    v,
                    current_quiver.graph.nodes[u]["data"].is_flavor,
                    current_quiver.graph.nodes[v]["data"].is_flavor,
                )
            )
            for u, v, d in current_quiver.graph.edges(data=True)
        )
        curr_has_int_multiedge = any(
            u != v
            and isinstance(d.get("weight", 1), int)
            and not isinstance(d.get("weight", 1), bool)
            and d.get("weight", 1) >= 3
            for u, v, d in current_quiver.graph.edges(data=True)
        )

        out: list[tuple[str, Quiver, tuple[int, ...]]] = []
        if use_decorated:
            eff_klein_d = (
                True if include_kleinian is None else bool(include_kleinian)
            )
            eff_subm_d = (
                True
                if include_submultiplicity is None
                else bool(include_submultiplicity)
            )
            eff_exotic_d = (
                True
                if include_exotic_slices is None
                else bool(include_exotic_slices)
            )
            dec_tool = DecoratedQuiverSubtraction(current_quiver, warn=False)
            dec_matches = dec_tool.find_subtractions(
                rank_limit=rank_limit,
                algebra=algebra,
                include_kleinian=eff_klein_d,
                include_submultiplicity=eff_subm_d,
                include_exotic_slices=eff_exotic_d,
                include_node_merging=include_node_merging,
                allow_bad_quivers=allow_bad_quivers,
            )
            for dm in dec_matches:
                m_nodes = tuple(sorted(int(x) for x in dm.nodes))
                for rq in _unpack_match_branches(
                    dm, allow_bad_quivers=allow_bad_quivers
                ):
                    out.append((dm.name, rq, m_nodes))
            return out

        if include_kleinian is None:
            curr_use_kleinian = not curr_is_os and (
                (current_quiver.graph_type == "A" and root_has_flavors)
                or curr_has_int_multiedge
            )
        else:
            curr_use_kleinian = bool(include_kleinian)

        if (
            algebra is None
            and curr_use_kleinian
            and not curr_is_os
            and not curr_has_nsl
            and not include_exotic_slices
        ):
            curr_kp_algebra: str | list[str] | None = ["A", "D", "E"]
        else:
            curr_kp_algebra = algebra

        eff_subm = bool(include_submultiplicity)
        eff_exotic = bool(include_exotic_slices)
        sub_tool = QuiverSubtraction(current_quiver, warn=False)
        matches = sub_tool.find_subtractions(
            rank_limit=rank_limit,
            algebra=curr_kp_algebra,
            include_kleinian=curr_use_kleinian,
            include_submultiplicity=eff_subm,
            include_exotic_slices=eff_exotic,
            allow_bad_quivers=allow_bad_quivers,
        )
        for m in matches:
            name, sub, template = m
            m_nodes = tuple(sorted(int(x) for x in m.nodes))
            result_quiver = sub_tool.apply_subtraction(
                sub,
                template,
                include_submultiplicity=eff_subm,
                include_exotic_slices=eff_exotic,
                allow_bad_quivers=allow_bad_quivers,
            )
            if isinstance(result_quiver, QuiverUnion):
                for cone_q in result_quiver.cones:
                    out.append((name, cone_q.copy(), m_nodes))
            else:
                out.append((name, result_quiver, m_nodes))
        return out

    def _apply_quotients_at_node(
        self,
        current_id: int,
        current_quiver: Quiver,
        *,
        q_spec: Any,
        quotient_families: set[str],
        default_q_rank: int,
        rank_limit: int | None,
    ) -> list[int]:
        """Apply available quotient subtractions from `current_id`.

        Args:
            current_id (int): Source diagram vertex ID.
            current_quiver (Quiver): Quiver theory at `current_id`.
            q_spec (Any): Quotient template specification.
            quotient_families (set[str]): Enabled quotient families.
            default_q_rank (int): Default rank bound when `tmpl_arg is None`.
            rank_limit (int | None): Explicit rank limit if supplied.

        Returns:
            list[int]: Newly reached or existing target vertex IDs.
        """
        curr_is_os = current_quiver.graph_type == "OS" or any(
            n.algebra in ("SO", "USp") for n in current_quiver.nodes
        )
        tmpl_arg, alg_arg = _filter_quotient_spec_by_families(
            q_spec, quotient_families, curr_is_os
        )
        if tmpl_arg == []:
            return []
        q_matches = current_quiver.available_quotients(
            templates=tmpl_arg,
            rank_limit=(
                default_q_rank if tmpl_arg is None else (rank_limit or 10)
            ),
            algebra=alg_arg,
        )
        reached: list[int] = []
        for m in q_matches:
            sub_name = m.name
            for result_quiver in _unpack_match_branches(m):
                result_id = self._add_quiver_node(result_quiver)
                self._record_quotient_edge(current_id, result_id, sub_name)
                reached.append(result_id)
        return reached

    def _detect_mitosis_diamonds(self) -> list[dict[str, Any]]:
        """Scan covering transitions for symmetry-mitosis bifurcation diamonds.

        Identifies 4-tuples `(top, left, right, bottom)` (`left < right`) in
        the covering Hasse DAG where `top` bifurcates into two equidimensional
        branches `left` and `right` via equivalent upper slices and
        reconverges at `bottom` via equivalent lower slices
        (`arXiv:2601.10826`).

        Returns:
            list[dict[str, Any]]: Structured mitosis diamond descriptors.
        """
        tr_hd = self.transitive_reduction()
        g = tr_hd.graph
        strat_edges = [
            (u, v)
            for u, v, d in g.edges(data=True)
            if _is_stratification_edge(d)
        ]
        sub_g = g.edge_subgraph(strat_edges)
        diamonds: list[dict[str, Any]] = []

        for top in sorted(sub_g.nodes()):
            succs = sorted(sub_g.successors(top))
            if len(succs) < 2:
                continue
            for idx_a, left in enumerate(succs):
                d_left = tr_hd._get_node_dim(left)
                up_left = _extract_edge_slice_labels(g.edges[top, left])
                if not up_left:
                    continue
                left_downs = set(sub_g.successors(left))
                if not left_downs:
                    continue
                for right in succs[idx_a + 1 :]:
                    if tr_hd._get_node_dim(right) != d_left:
                        continue
                    up_right = _extract_edge_slice_labels(g.edges[top, right])
                    if not _edge_slice_lists_equivalent(up_left, up_right):
                        continue
                    common_bottoms = sorted(
                        left_downs & set(sub_g.successors(right))
                    )
                    for bottom in common_bottoms:
                        lo_left = _extract_edge_slice_labels(
                            g.edges[left, bottom]
                        )
                        lo_right = _extract_edge_slice_labels(
                            g.edges[right, bottom]
                        )
                        if _edge_slice_lists_equivalent(lo_left, lo_right):
                            diamonds.append(
                                {
                                    "top": int(top),
                                    "branches": (int(left), int(right)),
                                    "bottom": int(bottom),
                                    "upper_slice": up_left[0],
                                    "lower_slice": lo_left[0],
                                }
                            )
        return diamonds

    def _build_wreathed_coulomb(
        self,
        root_quiver: Quiver,
        *,
        wreathing: Any,
        use_decorated: bool,
        use_decay_fission: bool,
        root_has_flavors: bool,
        rank_limit: int | None,
        algebra: str | list[str] | None,
        max_depth: int | None,
        include_kleinian: bool | None,
        include_submultiplicity: bool | None,
        include_exotic_slices: bool | None,
        include_node_merging: bool,
        allow_bad_quivers: bool,
        allow_ugly: bool,
    ) -> None:
        """Populate `self` with the wreathed Coulomb Hasse diagram `Q wr Gamma`.

        Combines subgroup fixed-point folding (`fold_quiver` across closed
        conjugacy classes of subgroups `H <= Gamma`) with `Gamma`-orbit-folded
        elementary transitions (`arXiv:2410.12906`, `arXiv:2504.03830`).

        Args:
            root_quiver (Quiver): Prepared UV root quiver `Q`.
            wreathing (Any): Wreathing group specification (`"S2"`, `"S3"`,
                `SymmetryGroup`, or cycle generators).
            use_decorated (bool): Whether decorated subtraction is active.
            use_decay_fission (bool): Whether decay & fission is active.
            root_has_flavors (bool): Whether `self.quiver` carried flavor boxes.
            rank_limit (int | None): Maximum template rank bound.
            algebra (str | list[str] | None): Optional slice/algebra filter.
            max_depth (int | None): Optional BFS depth bound.
            include_kleinian (bool | None): Kleinian surface inclusion flag.
            include_submultiplicity (bool | None): Sub-multiplicity flag.
            include_exotic_slices (bool | None): Exotic slice inclusion flag.
            include_node_merging (bool): Decorated node-merge flag.
            allow_bad_quivers (bool): Whether `"Bad"` quivers are allowed.
            allow_ugly (bool): Whether `"Ugly"` quivers are allowed in
                `DecayAndFission`.
        """
        nodes_list = sorted(root_quiver.graph.nodes())
        gamma_cycles = analysis._resolve_wreathing_group(
            root_quiver, group=wreathing
        )
        sg = analysis.SymmetryGroup(gamma_cycles, nodes=nodes_list)
        self.graph.graph["wreathing"] = sg.name
        self.graph.graph["wreathing_order"] = sg.order

        root_id = self._add_quiver_node(root_quiver)
        if sg.order <= 1 or root_quiver.n == 0:
            return

        # 1. Enumerate valid folded fixed-point quivers across closed subgroups
        subgroups = list(sg.subgroups(nodes_list))
        valid_sub_records: list[
            tuple[frozenset[tuple[tuple[int, int], ...]], int, int, Quiver]
        ] = []
        id_elems = frozenset({tuple((u, u) for u in nodes_list)})
        valid_sub_records.append((id_elems, 1, root_id, root_quiver))

        # Track distinct fixed-point loci even if graph-isomorphic to an
        # off-diagonal component (e.g. diagonal locus of (A1 x A1) wr S2).
        fixed_locus_ids: set[int] = {root_id}
        folded_by_orbits: dict[tuple[tuple[int, ...], ...], tuple[int, int]] = (
            {}
        )

        for sub in subgroups:
            if sub.order <= 1:
                continue
            orbs = tuple(_subgroup_node_orbits(sub, nodes_list))
            if not orbs:
                continue
            elems_set = _subgroup_elements_set(sub, nodes_list)
            if orbs in folded_by_orbits:
                prev_nid, prev_ord = folded_by_orbits[orbs]
                if sub.order > prev_ord:
                    folded_by_orbits[orbs] = (prev_nid, sub.order)
                valid_sub_records.append(
                    (
                        elems_set,
                        sub.order,
                        prev_nid,
                        self.theory_store[prev_nid],
                    )
                )
                continue
            try:
                fq = analysis.fold_quiver(root_quiver, orbs)
            except ValueError:
                # Subgroups identifying adjacent nodes have no smooth folding
                continue
            if not allow_bad_quivers and fq.classify_quiver() == "Bad":
                continue
            if int(fq.dim_cb) >= int(root_quiver.dim_cb):
                continue

            existing_id = self._find_existing_node(fq)
            if existing_id is not None and existing_id in fixed_locus_ids:
                f_nid = existing_id
            else:
                f_nid = self._node_counter
                self._node_counter += 1
                self.theory_store[f_nid] = fq
                fh = self._get_quiver_hash(fq)
                self.hash_map.setdefault(fh, []).append(f_nid)
                self.graph.add_node(f_nid, fixed_locus=True)
            fixed_locus_ids.add(f_nid)
            folded_by_orbits[orbs] = (f_nid, sub.order)
            valid_sub_records.append((elems_set, sub.order, f_nid, fq))

        # 2. Connect subgroup inclusion edges H_lo < H_hi (dim_lo > dim_hi)
        for elems_lo, ord_lo, nid_lo, q_lo in valid_sub_records:
            d_lo = int(q_lo.dim_cb)
            cands_hi: list[
                tuple[frozenset[tuple[tuple[int, int], ...]], int, int, int]
            ] = []
            for elems_hi, ord_hi, nid_hi, q_hi in valid_sub_records:
                d_hi = int(q_hi.dim_cb)
                if (
                    nid_hi != nid_lo
                    and ord_hi > ord_lo
                    and d_hi < d_lo
                    and elems_lo.issubset(elems_hi)
                ):
                    cands_hi.append((elems_hi, ord_hi, nid_hi, d_hi))
            for elems_hi, ord_hi, nid_hi, d_hi in cands_hi:
                is_minimal = not any(
                    nid_mid not in (nid_lo, nid_hi)
                    and ord_lo < ord_mid < ord_hi
                    and d_hi < d_mid < d_lo
                    and elems_lo.issubset(elems_mid)
                    and elems_mid.issubset(elems_hi)
                    for elems_mid, ord_mid, nid_mid, d_mid in cands_hi
                )
                if is_minimal:
                    sl_lbl = _folding_transition_slice(
                        ord_lo, ord_hi, d_lo - d_hi
                    )
                    self._record_strat_edge(nid_lo, nid_hi, sl_lbl)

        # 3. Expand subtractions from root and all folded fixed-point loci,
        # collapsing Gamma-conjugate matches at the root into single orbits.
        gamma_maps = [
            _perm_cycles_to_map(cyc_l, nodes_list) for cyc_l in gamma_cycles
        ]
        if not gamma_maps:
            gamma_maps = [{u: u for u in nodes_list}]

        bfs_q: deque[tuple[int, int]] = deque(
            (nid, 0 if nid == root_id else 1)
            for nid in sorted(fixed_locus_ids)
        )
        visited_strat: set[int] = set()

        while bfs_q:
            cur_id, depth = bfs_q.popleft()
            if cur_id in visited_strat:
                continue
            if max_depth is not None and depth >= max_depth:
                continue
            visited_strat.add(cur_id)
            cur_q = self.theory_store[cur_id]
            if cur_q.n == 0 or int(cur_q.dim_cb) <= 0:
                continue

            if use_decay_fission:
                df_eng = DecayAndFission(
                    cur_q,
                    allow_ugly=allow_ugly,
                    collapse_equivalences=True,
                    warn=False,
                )
                for tr in df_eng.available_transitions():
                    rq = tr.apply()
                    rid = self._add_quiver_node(rq)
                    if rid == cur_id:
                        continue
                    if (
                        cur_id in fixed_locus_ids
                        and cur_id != root_id
                        and rq.n == 0
                        and int(cur_q.dim_cb) == 1
                        and tr.slice in ("A1", "A1^(1)")
                    ):
                        eff_sl = "C2"
                    else:
                        eff_sl = tr.slice
                    self._record_strat_edge(cur_id, rid, eff_sl)
                    if rid not in visited_strat:
                        bfs_q.append((rid, depth + 1))
            else:
                step_list = self._step_coulomb_subtractions(
                    cur_q,
                    use_decorated=(
                        use_decorated
                        or (cur_id in fixed_locus_ids and cur_id != root_id)
                    ),
                    root_has_flavors=root_has_flavors,
                    rank_limit=rank_limit,
                    algebra=algebra,
                    include_kleinian=include_kleinian,
                    include_submultiplicity=include_submultiplicity,
                    include_exotic_slices=include_exotic_slices,
                    include_node_merging=include_node_merging,
                    allow_bad_quivers=allow_bad_quivers,
                )
                seen_orbits: set[tuple[str, tuple[tuple[int, ...], ...]]] = (
                    set()
                )
                for s_name, rq, m_nodes in step_list:
                    if cur_id == root_id and m_nodes:
                        orb_key = tuple(
                            sorted(
                                {
                                    tuple(sorted(gm[u] for u in m_nodes))
                                    for gm in gamma_maps
                                }
                            )
                        )
                        sig = (s_name, orb_key)
                        if sig in seen_orbits:
                            continue
                        seen_orbits.add(sig)

                    # Avoid re-merging an off-diagonal subtraction leaf into a
                    # diagonal fixed-point node of disconnected Sym^k quivers.
                    existing_id = self._find_existing_node(rq)
                    if (
                        existing_id is not None
                        and existing_id in fixed_locus_ids
                        and existing_id != root_id
                        and cur_id == root_id
                        and rq.n > 0
                    ):
                        rid = self._node_counter
                        self._node_counter += 1
                        self.theory_store[rid] = rq
                        rh = self._get_quiver_hash(rq)
                        self.hash_map.setdefault(rh, []).append(rid)
                        self.graph.add_node(rid)
                    else:
                        rid = self._add_quiver_node(rq)
                    if rid == cur_id:
                        continue
                    if (
                        cur_id in fixed_locus_ids
                        and cur_id != root_id
                        and rq.n == 0
                        and int(cur_q.dim_cb) == 1
                        and s_name in ("A1", "A1^(1)")
                    ):
                        eff_s = "C2"
                    else:
                        eff_s = s_name
                    self._record_strat_edge(cur_id, rid, eff_s)
                    if rid not in visited_strat:
                        bfs_q.append((rid, depth + 1))

        self._apply_transitive_reduction_in_place()

    def _build_higgs_branch(
        self,
        *,
        rank_limit: int | None,
        algebra: str | list[str] | None,
        max_depth: int | None,
    ) -> None:
        """Populate `self` with the top-down Higgs-branch Hasse diagram.

        Uses `HiggsBranchSubtraction` (`arXiv:2409.16356`) on unitary quivers
        (and `brane_lock_cones` on linear `U`/`SU` quivers), orienting the
        resulting symplectic leaf poset top-down from maximal Higgs leaf
        (`dim = dim_hb(Q)`) to the unbroken origin `{0}` (`dim = 0`).

        Args:
            rank_limit (int | None): Optional template rank bound.
            algebra (str | list[str] | None): Optional slice/algebra filter.
            max_depth (int | None): Optional maximum subtraction depth.
        """
        has_su = any(
            not nd.is_flavor and nd.algebra == "SU"
            for nd in self.quiver.nodes
        )
        if has_su:
            cone_union = brane_lock_cones(self.quiver)
            self._build_coulomb_cones(
                list(cone_union.cones),
                use_decorated=False,
                rank_limit=rank_limit,
                algebra=algebra,
                max_depth=max_depth,
                include_kleinian=True,
                include_submultiplicity=False,
                include_exotic_slices=False,
                include_node_merging=True,
                allow_bad_quivers=True,
                quotients_enabled=False,
                q_spec=None,
                quotient_families=set(),
                quotient_depth_limit=0,
                max_quotient_jumps=1,
                default_q_rank=4,
                mitosis=False,
            )
            self.graph.graph["diagram_branch"] = "higgs"
            self.graph.graph["use_node_dim"] = True
            for nid in self.graph.nodes():
                d_val = int(self.theory_store[nid].dim_cb)
                self.graph.nodes[nid]["dim"] = d_val
                self.graph.nodes[nid]["leaf_dim"] = d_val
            return

        root_q = self.quiver.copy()
        hb_raw = _dim_hb(root_q, warn=False)
        root_hb = 0 if hb_raw is None else max(0, int(hb_raw))

        self._reset_state()
        self.graph.graph["diagram_branch"] = "higgs"
        self.graph.graph["use_node_dim"] = True

        if root_q.n == 0 or root_hb == 0:
            nid0 = self._add_quiver_node(root_q)
            self.graph.nodes[nid0]["dim"] = 0
            self.graph.nodes[nid0]["leaf_dim"] = 0
            self.graph.nodes[nid0]["transverse_dim_hb"] = root_hb
            return

        up_quivers: list[Quiver] = [root_q]
        up_hashes: dict[str, list[int]] = {
            self._get_quiver_hash(root_q): [0]
        }
        up_edges: dict[tuple[int, int], dict[str, int]] = {}
        queue: deque[tuple[int, int]] = deque([(0, 0)])
        processed: set[int] = set()

        def _register_up_quiver(cand: Quiver) -> int:
            """Deduplicate or register an upward Higgs-subtraction quiver.

            Args:
                cand (Quiver): Residual electric quiver after Higgsing.

            Returns:
                int: Assigned or existing index in `up_quivers`.
            """
            ch = self._get_quiver_hash(cand)
            for idx_e in up_hashes.get(ch, []):
                if self._are_isomorphic(cand, up_quivers[idx_e]):
                    return idx_e
            new_i = len(up_quivers)
            up_quivers.append(cand)
            up_hashes.setdefault(ch, []).append(new_i)
            return new_i

        while queue:
            u_lo, depth = queue.popleft()
            if u_lo in processed:
                continue
            if max_depth is not None and depth >= max_depth:
                continue
            processed.add(u_lo)
            cur_q = up_quivers[u_lo]
            cur_hb = int(_dim_hb(cur_q, warn=False) or 0)
            if cur_q.n == 0 or cur_hb <= 0:
                continue

            hs_eng = HiggsBranchSubtraction(cur_q, warn=False)
            matches = hs_eng.find_subtractions(
                rank_limit=rank_limit,
                algebra=algebra,
            )
            step_counts: dict[tuple[int, str], int] = {}
            for m in matches:
                for rq in _unpack_match_branches(m):
                    v_hi = _register_up_quiver(rq)
                    if v_hi == u_lo:
                        continue
                    key_vs = (v_hi, m.name)
                    step_counts[key_vs] = step_counts.get(key_vs, 0) + 1
                    if v_hi not in processed:
                        queue.append((v_hi, depth + 1))

            for (v_hi, s_name), cnt in step_counts.items():
                slot = up_edges.setdefault((u_lo, v_hi), {})
                slot[s_name] = max(slot.get(s_name, 0), cnt)

        # Invert upward transitions u_lo -> v_hi into top-down v_hi -> u_lo
        rev_g = nx.DiGraph()
        for idx in range(len(up_quivers)):
            rev_g.add_node(idx)
        for (u_lo, v_hi), s_map in up_edges.items():
            rev_g.add_edge(v_hi, u_lo, s_map=dict(s_map))

        leaf_dims: dict[int, int] = {}
        trans_dims: dict[int, int] = {}
        for idx, q_item in enumerate(up_quivers):
            thb = max(0, int(_dim_hb(q_item, warn=False) or 0))
            trans_dims[idx] = thb
            leaf_dims[idx] = max(0, root_hb - thb)

        try:
            topo_order = list(nx.topological_sort(rev_g))
        except nx.NetworkXUnfeasible:
            # Non-DAG fallback: order vertices monotonically by descending
            # leaf_dims.
            topo_order = sorted(
                range(len(up_quivers)),
                key=lambda i: (-leaf_dims[i], i),
            )
        topo_rank = {old_i: pos for pos, old_i in enumerate(topo_order)}
        ordered_old = sorted(
            range(len(up_quivers)),
            key=lambda i: (
                0 if rev_g.in_degree(i) == 0 else 1,
                -leaf_dims[i],
                topo_rank[i],
            ),
        )

        old_to_new: dict[int, int] = {}
        for new_id, old_i in enumerate(ordered_old):
            old_to_new[old_i] = new_id
            q_obj = up_quivers[old_i]
            self.theory_store[new_id] = q_obj
            qh = self._get_quiver_hash(q_obj)
            self.hash_map.setdefault(qh, []).append(new_id)
            self.graph.add_node(
                new_id,
                dim=leaf_dims[old_i],
                leaf_dim=leaf_dims[old_i],
                transverse_dim_hb=trans_dims[old_i],
            )
        self._node_counter = len(ordered_old)

        for old_hi, old_lo, ed in rev_g.edges(data=True):
            n_hi = old_to_new[old_hi]
            n_lo = old_to_new[old_lo]
            s_map = ed["s_map"]
            lbls = sort_algebra_labels(list(s_map.keys()))
            self.graph.add_edge(
                n_hi,
                n_lo,
                types=list(lbls),
                kp_types=list(lbls),
                higgs_types=list(lbls),
                kp_multiplicity={k: int(v) for k, v in s_map.items()},
                style="solid",
            )

    def _build_full_phase_diagram(
        self,
        *,
        mode: str,
        decorated: bool | None,
        rank_limit: int | None,
        algebra: str | list[str] | None,
        max_depth: int | None,
        include_kleinian: bool | None,
        include_submultiplicity: bool | None,
        include_exotic_slices: bool | None,
        include_node_merging: bool,
        allow_bad_quivers: bool,
        allow_ugly: bool,
        collapse_equivalences: bool,
    ) -> None:
        """Build the combined Coulomb x Higgs mixed-branch phase diagram.

        Follows Grimminger--Hanany (`arXiv:2004.01675`): enumerates Higgs
        leaves and their unbroken residual gauge theories via
        `HiggsBranchSubtraction`, constructs the Coulomb-branch stratification
        of each residual gauge theory (solid edges), and connects matching
        Coulomb fibers across covering Higgs transitions (dotted crimson
        edges).

        Args:
            mode (str): Coulomb subtraction engine selector.
            decorated (bool | None): Explicit decorated-subtraction flag.
            rank_limit (int | None): Optional template rank bound.
            algebra (str | list[str] | None): Optional slice/algebra filter.
            max_depth (int | None): Optional BFS depth bound.
            include_kleinian (bool | None): Kleinian surface inclusion flag.
            include_submultiplicity (bool | None): Sub-multiplicity flag.
            include_exotic_slices (bool | None): Exotic slice inclusion flag.
            include_node_merging (bool): Decorated node-merge flag.
            allow_bad_quivers (bool): Whether `"Bad"` quivers are allowed.
            allow_ugly (bool): Whether `"Ugly"` quivers are allowed.
            collapse_equivalences (bool): OS equivalence collapse flag.
        """
        higgs_hd = HasseDiagram(self.quiver, auto_build=False)
        higgs_hd._build_higgs_branch(
            rank_limit=rank_limit,
            algebra=algebra,
            max_depth=max_depth,
        )
        higgs_tr = higgs_hd.transitive_reduction()

        sub_mode = "subtraction" if mode == "auto" else mode
        coulomb_fibers: dict[int, HasseDiagram] = {}
        for h_id in sorted(higgs_tr.graph.nodes()):
            q_elec = higgs_tr.theory_store[h_id]
            if q_elec.n == 0 or int(q_elec.dim_cb) <= 0:
                c_hd = HasseDiagram(Quiver([], []), auto_build=False)
                c_hd._reset_state()
                c0 = c_hd._add_quiver_node(Quiver([], []))
                c_hd.graph.nodes[c0]["dim"] = 0
                c_hd._built = True
            else:
                c_hd = HasseDiagram(q_elec, auto_build=False)
                c_hd.build(
                    mode=sub_mode,
                    branch="coulomb",
                    decorated=decorated,
                    transitive_reduction=True,
                    rank_limit=rank_limit,
                    algebra=algebra,
                    max_depth=max_depth,
                    include_kleinian=include_kleinian,
                    include_submultiplicity=include_submultiplicity,
                    include_exotic_slices=include_exotic_slices,
                    include_node_merging=include_node_merging,
                    allow_bad_quivers=(
                        allow_bad_quivers
                        if int(higgs_tr.graph.nodes[h_id].get("dim", 0)) == 0
                        else True
                    ),
                    allow_ugly=allow_ugly,
                    collapse_equivalences=collapse_equivalences,
                )
            coulomb_fibers[h_id] = c_hd

        raw_phases: list[dict[str, Any]] = []
        phase_lookup: dict[tuple[int, int], int] = {}
        for h_id in sorted(higgs_tr.graph.nodes()):
            d_hb = int(higgs_tr.graph.nodes[h_id].get("dim", 0))
            q_elec = higgs_tr.theory_store[h_id]
            c_hd = coulomb_fibers[h_id]
            for c_id in sorted(c_hd.graph.nodes()):
                q_mag = c_hd.theory_store[c_id]
                d_cb = int(q_mag.dim_cb)
                p_idx = len(raw_phases)
                phase_lookup[(h_id, c_id)] = p_idx
                rep_q = q_mag if d_cb > 0 else q_elec
                raw_phases.append(
                    {
                        "h_id": h_id,
                        "c_id": c_id,
                        "dim_cb": d_cb,
                        "dim_hb": d_hb,
                        "dim": d_cb + d_hb,
                        "coulomb_quiver": q_mag,
                        "higgs_quiver": q_elec,
                        "rep_quiver": rep_q,
                    }
                )

        raw_g = nx.DiGraph()
        for p_idx in range(len(raw_phases)):
            raw_g.add_node(p_idx)

        # Solid Coulomb transitions along each fixed Higgs leaf fiber
        for h_id, c_hd in coulomb_fibers.items():
            for cu, cv, ced in c_hd.graph.edges(data=True):
                if not _is_stratification_edge(ced):
                    continue
                lbls = _extract_edge_slice_labels(ced)
                pu = phase_lookup[(h_id, cu)]
                pv = phase_lookup[(h_id, cv)]
                raw_g.add_edge(
                    pu,
                    pv,
                    types=list(lbls),
                    kp_types=list(lbls),
                    coulomb_types=list(lbls),
                    branch="coulomb",
                    style="solid",
                )

        # Dotted crimson Higgs transitions across Coulomb fibers
        for h_hi, h_lo, hed in higgs_tr.graph.edges(data=True):
            h_lbls = _extract_edge_slice_labels(hed)
            c_hi_hd = coulomb_fibers[h_hi]
            c_lo_hd = coulomb_fibers[h_lo]
            lo_c_nodes = sorted(c_lo_hd.graph.nodes())

            for c_hi in sorted(c_hi_hd.graph.nodes()):
                q_mag_hi = c_hi_hd.theory_store[c_hi]
                d_cb_hi = int(q_mag_hi.dim_cb)
                matched_lo: list[int] = []
                if d_cb_hi == 0:
                    matched_lo = [
                        clo
                        for clo in lo_c_nodes
                        if int(c_lo_hd.theory_store[clo].dim_cb) == 0
                    ]
                else:
                    iso_lo = [
                        clo
                        for clo in lo_c_nodes
                        if int(c_lo_hd.theory_store[clo].dim_cb) == d_cb_hi
                        and q_mag_hi.is_isomorphic(
                            c_lo_hd.theory_store[clo],
                            include_rebalancing=False,
                        )
                    ]
                    if iso_lo:
                        matched_lo = iso_lo
                    else:
                        same_d = [
                            clo
                            for clo in lo_c_nodes
                            if int(c_lo_hd.theory_store[clo].dim_cb) == d_cb_hi
                        ]
                        if len(same_d) == 1:
                            matched_lo = same_d

                for c_lo in matched_lo:
                    pu = phase_lookup[(h_hi, c_hi)]
                    pv = phase_lookup[(h_lo, c_lo)]
                    if pu != pv and not raw_g.has_edge(pu, pv):
                        raw_g.add_edge(
                            pu,
                            pv,
                            types=list(h_lbls),
                            higgs_types=list(h_lbls),
                            branch="higgs",
                            style="dotted",
                            color="#be123c",
                            tikz_color="red!75!black",
                        )

        # Order phase vertices top-down by total dimension dim_cb + dim_hb
        ordered_p = sorted(
            range(len(raw_phases)),
            key=lambda i: (
                0 if raw_g.in_degree(i) == 0 else 1,
                -raw_phases[i]["dim"],
                -raw_phases[i]["dim_cb"],
                i,
            ),
        )
        p_to_new = {old_p: new_i for new_i, old_p in enumerate(ordered_p)}

        self._reset_state()
        self.graph.graph["diagram_branch"] = "full"
        self.graph.graph["use_node_dim"] = True

        for new_i, old_p in enumerate(ordered_p):
            info = raw_phases[old_p]
            rep_q = info["rep_quiver"]
            self.theory_store[new_i] = rep_q
            rh = self._get_quiver_hash(rep_q)
            self.hash_map.setdefault(rh, []).append(new_i)
            self.graph.add_node(
                new_i,
                dim=info["dim"],
                dim_cb=info["dim_cb"],
                dim_hb=info["dim_hb"],
                coulomb_quiver=info["coulomb_quiver"],
                higgs_quiver=info["higgs_quiver"],
            )
        self._node_counter = len(ordered_p)

        for old_u, old_v, ed in raw_g.edges(data=True):
            self.graph.add_edge(
                p_to_new[old_u],
                p_to_new[old_v],
                **copy.deepcopy(ed),
            )

    def _build_coulomb_cones(
        self,
        root_cones: list[Quiver],
        *,
        use_decorated: bool,
        rank_limit: int | None,
        algebra: str | list[str] | None,
        max_depth: int | None,
        include_kleinian: bool | None,
        include_submultiplicity: bool | None,
        include_exotic_slices: bool | None,
        include_node_merging: bool,
        allow_bad_quivers: bool,
        quotients_enabled: bool,
        q_spec: Any,
        quotient_families: set[str],
        quotient_depth_limit: int,
        max_quotient_jumps: int | None,
        default_q_rank: int,
        mitosis: bool,
        kp_enabled: bool = True,
    ) -> None:
        """Run Coulomb-branch subtraction & quotient BFS from `root_cones`.

        Args:
            root_cones (list[Quiver]): Prepared root cone quiver(s).
            use_decorated (bool): Whether to use `DecoratedQuiverSubtraction`.
            rank_limit (int | None): Maximum Cartan rank bound.
            algebra (str | list[str] | None): Optional slice/algebra filter.
            max_depth (int | None): Optional BFS depth bound.
            include_kleinian (bool | None): Kleinian surface inclusion flag.
            include_submultiplicity (bool | None): Sub-multiplicity flag.
            include_exotic_slices (bool | None): Exotic slice inclusion flag.
            include_node_merging (bool): Decorated node-merge flag.
            allow_bad_quivers (bool): Whether `"Bad"` quivers are allowed.
            quotients_enabled (bool): Whether quotient jumps are enabled.
            q_spec (Any): Quotient specification.
            quotient_families (set[str]): Enabled quotient families.
            quotient_depth_limit (int): Maximum depth for quotient jumps.
            max_quotient_jumps (int | None): Maximum quotient jumps per path.
            default_q_rank (int): Default quotient rank bound.
            mitosis (bool): Whether to split `ON^0` twin-leg mitosis branches.
            kp_enabled (bool, optional): Whether KP subtraction is enabled.
                Defaults to `True`.
        """
        root_has_flavors = bool(self.quiver.flavor_nodes) or any(
            bool(c.flavor_nodes) for c in root_cones
        )
        self._reset_state()
        queue: deque[tuple[int, int, int]] = deque()
        for rc in root_cones:
            rid = self._add_quiver_node(rc)
            queue.append((rid, 0, 0))

        kp_processed: set[int] = set()
        quot_processed: set[int] = set()
        mitosis_twins: set[int] = set()

        while queue:
            current_id, depth, q_jumps = queue.popleft()
            if max_depth is not None and depth >= max_depth:
                continue

            current_quiver = self.theory_store[current_id]
            if current_quiver.n == 0:
                continue

            # 1. Kraft--Procesi or Decorated Quiver Subtraction (solid edges)
            if kp_enabled and current_id not in kp_processed:
                kp_processed.add(current_id)
                steps = self._step_coulomb_subtractions(
                    current_quiver,
                    use_decorated=use_decorated,
                    root_has_flavors=root_has_flavors,
                    rank_limit=rank_limit,
                    algebra=algebra,
                    include_kleinian=include_kleinian,
                    include_submultiplicity=include_submultiplicity,
                    include_exotic_slices=include_exotic_slices,
                    include_node_merging=include_node_merging,
                    allow_bad_quivers=allow_bad_quivers,
                )

                # Group matches by (slice_name, equivalence class of result)
                grouped: list[
                    tuple[str, Quiver, list[tuple[int, ...]]]
                ] = []
                for s_name, rq, m_nodes in steps:
                    placed = False
                    for g_name, g_q, g_node_sets in grouped:
                        if g_name == s_name and self._are_isomorphic(rq, g_q):
                            if m_nodes not in g_node_sets:
                                g_node_sets.append(m_nodes)
                            placed = True
                            break
                    if not placed:
                        grouped.append((s_name, rq, [m_nodes]))

                aut_maps_mit: list[dict[int, int]] = []
                if (
                    mitosis
                    and current_quiver.ncc == 1
                    and current_id not in mitosis_twins
                ):
                    c_nodes = sorted(current_quiver.graph.nodes())
                    c_syms = analysis.get_symmetries(current_quiver)
                    aut_maps_mit = [
                        _perm_cycles_to_map(cyc_l, c_nodes) for cyc_l in c_syms
                    ]

                for s_name, rq, node_sets in grouped:
                    eff_sets = list(node_sets)
                    if aut_maps_mit and rq.n > 0 and eff_sets:
                        orb_s = {
                            tuple(sorted(pm[u] for u in ns))
                            for ns in eff_sets
                            for pm in aut_maps_mit
                            if ns
                        }
                        if len(orb_s) > len(eff_sets):
                            eff_sets = sorted(orb_s)

                    # Under mitosis=True, if >= 2 distinct twin leg node sets
                    # produce non-empty isomorphic daughters on a connected
                    # common-tail quiver, split them into twin mitosis nodes.
                    is_twin_split = (
                        mitosis
                        and len(eff_sets) >= 2
                        and rq.n > 0
                        and current_quiver.ncc == 1
                        and current_id not in mitosis_twins
                        and all(
                            len(set(eff_sets[0]) ^ set(ns)) > 0
                            for ns in eff_sets[1:]
                        )
                    )
                    if is_twin_split:
                        for branch_idx, _ns in enumerate(eff_sets):
                            if branch_idx == 0:
                                result_id = self._add_quiver_node(rq)
                            else:
                                rq_copy = rq.copy()
                                result_id = self._node_counter
                                self._node_counter += 1
                                self.theory_store[result_id] = rq_copy
                                self.graph.add_node(
                                    result_id,
                                    mitosis_twin_of=branch_idx,
                                )
                            mitosis_twins.add(result_id)
                            self._record_strat_edge(
                                current_id,
                                result_id,
                                s_name,
                                multiplicity_hits=1,
                            )
                            queue.append((result_id, depth + 1, q_jumps))
                    else:
                        result_id = self._add_quiver_node(rq)
                        if result_id == current_id:
                            continue
                        self._record_strat_edge(
                            current_id,
                            result_id,
                            s_name,
                            multiplicity_hits=len(node_sets),
                        )
                        queue.append((result_id, depth + 1, q_jumps))

            # 2. Quotient Quiver Subtraction (dashed edges)
            can_jump = (
                quotients_enabled
                and current_id not in quot_processed
                and depth <= quotient_depth_limit
                and (max_quotient_jumps is None or q_jumps < max_quotient_jumps)
            )
            if can_jump:
                quot_processed.add(current_id)
                q_targets = self._apply_quotients_at_node(
                    current_id,
                    current_quiver,
                    q_spec=q_spec,
                    quotient_families=quotient_families,
                    default_q_rank=default_q_rank,
                    rank_limit=rank_limit,
                )
                for result_id in q_targets:
                    queue.append((result_id, depth + 1, q_jumps + 1))

    def _apply_transitive_reduction_in_place(self) -> None:
        """Transitively reduce stratification edges while keeping quotients."""
        strat_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if _is_stratification_edge(d)
        ]
        if not strat_edges:
            return
        strat_dag = nx.DiGraph()
        strat_dag.add_nodes_from(self.graph.nodes())
        strat_dag.add_edges_from(strat_edges)
        if not nx.is_directed_acyclic_graph(strat_dag):
            return

        tr_edges = set(nx.transitive_reduction(strat_dag).edges())
        to_remove: list[tuple[int, int]] = []
        to_downgrade: list[tuple[int, int]] = []
        for u, v, d in self.graph.edges(data=True):
            if not _is_stratification_edge(d):
                continue
            if (u, v) not in tr_edges:
                if d.get("style") == "both":
                    to_downgrade.append((u, v))
                else:
                    to_remove.append((u, v))

        for u, v in to_remove:
            self.graph.remove_edge(u, v)
        for u, v in to_downgrade:
            d = self.graph.edges[u, v]
            q_lbls = list(d.get("quotient_types") or d.get("types") or [])
            d.pop("kp_types", None)
            d.pop("kp_multiplicity", None)
            d["types"] = q_lbls
            d["quotient_types"] = q_lbls
            d["style"] = "dashed"

    def transitive_reduction(self) -> HasseDiagram:
        """Return a copy with transitively reduced stratification cover edges.

        Preserves all dashed external quotient jumps while stripping redundant
        multi-step shortcut edges from the moduli-space stratification DAG.

        Returns:
            HasseDiagram: Cleaned covering-only Hasse diagram copy.
        """
        self._ensure_built()
        reduced = HasseDiagram(
            self.quiver,
            auto_build=False,
            **self._build_kwargs,
        )
        reduced.graph = copy.deepcopy(self.graph)
        for nid, q_obj in self.theory_store.items():
            reduced.theory_store[nid] = q_obj
        reduced.hash_map = {k: list(v) for k, v in self.hash_map.items()}
        reduced._node_counter = self._node_counter
        reduced._built = True
        reduced._apply_transitive_reduction_in_place()
        return reduced

    def dual_diagram(self) -> HasseDiagram:
        """Construct the 3d mirror dual (order-inverted) Hasse diagram.

        Inverts all covering stratification edges (`u -> v` becomes `v -> u`),
        swaps Kleinian surface slices with Langlands-dual minimal nilpotent
        orbits (`A_k <-> a_k`, `D_k <-> d_k`, `E_k <-> e_k`, `B_k <-> c_k`,
        `C_k <-> b_k`, `F_4 <-> f_4`, `G_2 <-> g_2`), and computes the dual
        top-down leaf dimension grading (`arXiv:2004.01675`).

        Returns:
            HasseDiagram: Order-inverted and slice-dualized Hasse diagram.
        """
        self._ensure_built()
        src = self.transitive_reduction()
        old_nodes = sorted(src.graph.nodes())
        if not old_nodes:
            empty_hd = HasseDiagram(self.quiver, auto_build=False)
            empty_hd._built = True
            return empty_hd

        old_dims = {nid: src._get_node_dim(nid) for nid in old_nodes}
        d_max = max(old_dims.values(), default=0)

        inv_g = nx.DiGraph()
        for nid in old_nodes:
            inv_g.add_node(nid, rel_dim_reversed=d_max - old_dims[nid])

        all_slice_dims_known = True
        for u, v, d in src.graph.edges(data=True):
            if not _is_stratification_edge(d):
                continue
            raw_lbls = _extract_edge_slice_labels(d)
            dual_lbls = [_dualize_slice_label(lbl) for lbl in raw_lbls]
            s_dims = [_slice_quaternionic_dim(dl) for dl in dual_lbls]
            if not s_dims or any(sd is None for sd in s_dims):
                all_slice_dims_known = False
                edge_dh = max(1, old_dims[u] - old_dims[v])
            else:
                edge_dh = int(s_dims[0] or 1)
            inv_g.add_edge(
                v,
                u,
                dual_labels=dual_lbls,
                delta_h=edge_dh,
            )

        # Compute dual leaf dimensions bottom-up from slice dimensions when
        # all dual slice dimensions are known, else fall back to d_max - d.
        dual_dims: dict[int, int] = {}
        if all_slice_dims_known and nx.is_directed_acyclic_graph(inv_g):
            rev_topo = list(reversed(list(nx.topological_sort(inv_g))))
            for nid in rev_topo:
                succs = list(inv_g.successors(nid))
                if not succs:
                    dual_dims[nid] = 0
                else:
                    dual_dims[nid] = max(
                        dual_dims[s] + int(inv_g.edges[nid, s]["delta_h"])
                        for s in succs
                    )
        else:
            for nid in old_nodes:
                dual_dims[nid] = d_max - old_dims[nid]

        try:
            topo_list = list(nx.topological_sort(inv_g))
        except nx.NetworkXUnfeasible:
            # Non-DAG fallback: order dual vertices monotonically by descending
            # dual_dims.
            topo_list = sorted(old_nodes, key=lambda i: (-dual_dims[i], i))
        topo_pos = {nid: idx for idx, nid in enumerate(topo_list)}
        ordered_old = sorted(
            old_nodes,
            key=lambda i: (
                0 if inv_g.in_degree(i) == 0 else 1,
                -dual_dims[i],
                topo_pos[i],
            ),
        )
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(ordered_old)}

        dual = HasseDiagram(self.quiver, auto_build=False)
        dual._reset_state()
        dual.graph.graph["diagram_branch"] = "dual"
        dual.graph.graph["use_node_dim"] = True

        for new_i, old_i in enumerate(ordered_old):
            q_obj = src.theory_store.get(old_i, Quiver([], []))
            dual.theory_store[new_i] = q_obj
            qh = dual._get_quiver_hash(q_obj)
            dual.hash_map.setdefault(qh, []).append(new_i)
            dual.graph.add_node(
                new_i,
                dim=dual_dims[old_i],
                rel_dim_reversed=d_max - old_dims[old_i],
            )
        dual._node_counter = len(ordered_old)

        for old_u, old_v, ed in inv_g.edges(data=True):
            dlbls = list(ed["dual_labels"])
            dual.graph.add_edge(
                old_to_new[old_u],
                old_to_new[old_v],
                types=dlbls,
                kp_types=list(dlbls),
                style="solid",
            )

        dual._built = True
        return dual

    def is_isomorphic(
        self,
        other: HasseDiagram | OrbitHasseDiagram | nx.DiGraph,
        *,
        match_slices: bool = True,
        use_transitive_reduction: bool = True,
    ) -> bool:
        """Test poset and slice-label isomorphism against another diagram.

        Args:
            other (HasseDiagram | OrbitHasseDiagram | nx.DiGraph): Target
                `HasseDiagram`, `OrbitHasseDiagram`, or NetworkX `DiGraph` to
                compare against.
            match_slices (bool, optional): If `True`, require covering edges
                to carry canonically equivalent elementary slice labels.
                Defaults to `True`.
            use_transitive_reduction (bool, optional): If `True`, transitively
                reduce both directed graphs to covering relations before
                testing isomorphism. Defaults to `True`.

        Returns:
            bool: `True` if the two Hasse diagrams are isomorphic.

        Raises:
            TypeError: If `other` is not a `HasseDiagram`, `OrbitHasseDiagram`,
                or `nx.DiGraph`.
        """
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
            elif hasattr(obj, "graph") and isinstance(obj.graph, nx.DiGraph):
                if hasattr(obj, "_ensure_built"):
                    obj._ensure_built()
                src_g = obj.graph
                is_hd = False
            elif isinstance(obj, nx.DiGraph):
                src_g = obj
                is_hd = False
            else:
                raise TypeError(
                    "Expected HasseDiagram, OrbitHasseDiagram, or nx.DiGraph "
                    f"for is_isomorphic, got {type(obj).__name__}."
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

    def namikawa_weyl_group(self) -> dict[str, Any]:
        """Compute the Namikawa--Weyl reflection group from top surface slices.

        Extracts all normal codimension-1 Kleinian surface slices immediately
        below the root vertex (or vertices) of the transitively reduced Hasse
        diagram and delegates to `mqtools.deformation.higgs_subtraction.
        namikawa_weyl_group`.

        Returns:
            dict[str, Any]: Dictionary with `"factors"`, `"slices"`, `"order"`,
            and `"label"` keys.
        """
        self._ensure_built()
        if (
            self.graph.graph.get("diagram_branch") == "higgs"
            and self.quiver.n > 0
            and all(nd.algebra == "U" for nd in self.quiver.nodes)
        ):
            return namikawa_weyl_group(self.quiver, branch="higgs")
        tr_hd = self.transitive_reduction()
        g = tr_hd.graph
        roots = [u for u in g.nodes() if g.in_degree(u) == 0]
        top_tokens: list[str] = []

        for r_u in roots:
            d_root = tr_hd._get_node_dim(r_u)
            for _u, v, edata in g.out_edges(r_u, data=True):
                if not _is_stratification_edge(edata):
                    continue
                delta_d = d_root - tr_hd._get_node_dim(v)
                lbls = _extract_edge_slice_labels(edata)
                mult_map = edata.get("kp_multiplicity", {})
                for tok in lbls:
                    s_dim = _slice_quaternionic_dim(tok)
                    if delta_d == 1 or s_dim == 1:
                        norm_tok = _normalize_kleinian_for_namikawa(tok)
                        repeats = max(1, int(mult_map.get(tok, 1)))
                        top_tokens.extend([norm_tok] * repeats)

        return namikawa_weyl_group(top_tokens)

    def build(
        self,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        max_depth: int | None = None,
        quotient_templates: Any = None,
        quotient_depth_limit: int = 0,
        allowed_transitions: list[str] | None = None,
        *,
        mode: str = "auto",
        branch: str = "coulomb",
        decorated: bool | None = None,
        transitive_reduction: bool = False,
        wreathing: Any = None,
        mitosis: bool = False,
        quotients: Any = None,
        max_quotient_jumps: int | None = 1,
        include_kleinian: bool | None = None,
        include_submultiplicity: bool | None = None,
        include_exotic_slices: bool | None = None,
        include_node_merging: bool = True,
        allow_bad_quivers: bool = False,
        allow_ugly: bool = True,
        collapse_equivalences: bool = True,
        _input_cones: list[Quiver] | None = None,
    ) -> HasseDiagram:
        """Build the moduli-space Hasse diagram.

        Args:
            rank_limit (int | None, optional): Maximum Cartan rank of slice
                templates to consider. If `None`, scales automatically with
                quiver size. Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional Cartan series
                or slice filter (e.g. `["A", "D", "E"]`). Defaults to `None`.
            max_depth (int | None, optional): Maximum BFS depth from the root
                theory. Defaults to `None`.
            quotient_templates (Any, optional): Quotient templates specified as
                group name(s) (`"SU(2)"`, `["SU(2)", "USp(4)"]`), template
                `Quiver`(s), or `(name, Quiver)` pairs. Defaults to `None`.
            quotient_depth_limit (int): Maximum BFS depth at which quotient
                jumps may originate (`0` restricts quotient jumps to `Q0`).
                Defaults to `0`.
            allowed_transitions (list[str] | None, optional): Active transition
                families chosen from `"kraft_procesi"`, `"unitary"`,
                `"classical"`, and `"orthosymplectic"`. Defaults to `None`.
            mode (str, optional): Stratification engine selector:
                `"auto"` (default; Kraft--Procesi subtraction, promoting to
                `DecoratedQuiverSubtraction` when `decorated=True` or when the
                root quiver carries decorations), `"subtraction"`,
                `"decorated"`, `"decay_fission"`, or `"addition"`. Defaults to
                `"auto"`.
            branch (str, optional): Moduli-space branch selector:
                `"coulomb"` (default), `"higgs"`, or `"full"`. Defaults to
                `"coulomb"`.
            decorated (bool | None, optional): Force decorated quiver
                subtraction on `"auto"` / `"subtraction"` when `True`.
                Defaults to `None`.
            transitive_reduction (bool, optional): If `True`, transitively
                reduce stratification edges to covering relations while
                preserving dashed quotient jumps. Defaults to `False`.
            wreathing (Any, optional): Discrete diagram automorphism subgroup
                specification (e.g. `"S2"`, `"S3"`, `SymmetryGroup`, or cycle
                list) for wreathed Hasse diagrams (`arXiv:2410.12906`,
                `arXiv:2504.03830`). Defaults to `None`.
            mitosis (bool, optional): If `True`, preserve twin `ON^0`
                common-tail bifurcation branches and annotate detected
                symmetry-mitosis diamonds on
                `self.graph.graph["mitosis_diamonds"]` (`arXiv:2601.10826`).
                Defaults to `False`.
            quotients (Any, optional): Ergonomic alias for `quotient_templates`
                accepting `"SU(2)"`, `["SU(2)", "SU(3)"]`, `True`, `Quiver`, or
                `(name, Quiver)` pairs. Defaults to `None`.
            max_quotient_jumps (int | None, optional): Maximum cumulative
                number of quotient jumps permitted along any root-to-leaf path
                (`None` removes the bound). Defaults to `1`.
            include_kleinian (bool | None, optional): Whether to include
                Kleinian surface singularity slices. Defaults to `None`.
            include_submultiplicity (bool | None, optional): Enable
                sub-multiplicity loop and NSL Kleinian matching. Defaults to
                `None`.
            include_exotic_slices (bool | None, optional): Include twisted
                affine and ICSS exotic slices. Defaults to `None`.
            include_node_merging (bool, optional): Enable Rule 3 decorated
                `U(1)` and `U(r)@` node merging in decorated mode. Defaults to
                `True`.
            allow_bad_quivers (bool, optional): If `False`, raises `ValueError`
                when the root quiver is `"Bad"` and filters out `"Bad"`
                daughter quivers. Defaults to `False`.
            allow_ugly (bool, optional): Allow `"Ugly"` quivers when
                `mode="decay_fission"`. Defaults to `True`.
            collapse_equivalences (bool, optional): Collapse orthosymplectic
                equivalence pairs when `mode="decay_fission"`. Defaults to
                `True`.
            _input_cones (list[Quiver] | None, optional): Internal multi-cone
                root list populated when initialized from a `QuiverUnion`.
                Defaults to `None`.

        Returns:
            HasseDiagram: The populated Hasse diagram instance (`self`).

        Raises:
            ValueError: If `mode` or `branch` is invalid, or if
                `allow_bad_quivers=False` on a `"Bad"` Coulomb root quiver.
        """
        if self._build_kwargs:
            kw = self._build_kwargs
            if rank_limit is None and "rank_limit" in kw:
                rank_limit = kw["rank_limit"]
            if algebra is None and "algebra" in kw:
                algebra = kw["algebra"]
            if max_depth is None and "max_depth" in kw:
                max_depth = kw["max_depth"]
            if quotient_templates is None and "quotient_templates" in kw:
                quotient_templates = kw["quotient_templates"]
            if quotient_depth_limit == 0 and "quotient_depth_limit" in kw:
                quotient_depth_limit = kw["quotient_depth_limit"]
            if allowed_transitions is None and "allowed_transitions" in kw:
                allowed_transitions = kw["allowed_transitions"]
            if mode == "auto" and "mode" in kw and kw["mode"] is not None:
                mode = kw["mode"]
            if (
                branch == "coulomb"
                and "branch" in kw
                and kw["branch"] is not None
            ):
                branch = kw["branch"]
            if decorated is None and "decorated" in kw:
                decorated = kw["decorated"]
            if (
                transitive_reduction is False
                and "transitive_reduction" in kw
                and kw["transitive_reduction"] is not None
            ):
                transitive_reduction = bool(kw["transitive_reduction"])
            if wreathing is None and "wreathing" in kw:
                wreathing = kw["wreathing"]
            if (
                mitosis is False
                and "mitosis" in kw
                and kw["mitosis"] is not None
            ):
                mitosis = bool(kw["mitosis"])
            if quotients is None and "quotients" in kw:
                quotients = kw["quotients"]
            if max_quotient_jumps == 1 and "max_quotient_jumps" in kw:
                max_quotient_jumps = kw["max_quotient_jumps"]
            if include_kleinian is None and "include_kleinian" in kw:
                include_kleinian = kw["include_kleinian"]
            if (
                include_submultiplicity is None
                and "include_submultiplicity" in kw
            ):
                include_submultiplicity = kw["include_submultiplicity"]
            if include_exotic_slices is None and "include_exotic_slices" in kw:
                include_exotic_slices = kw["include_exotic_slices"]
            if (
                include_node_merging is True
                and "include_node_merging" in kw
            ):
                include_node_merging = bool(kw["include_node_merging"])
            if allow_bad_quivers is False and "allow_bad_quivers" in kw:
                allow_bad_quivers = kw["allow_bad_quivers"]
            if allow_ugly is True and "allow_ugly" in kw:
                allow_ugly = bool(kw["allow_ugly"])
            if collapse_equivalences is True and "collapse_equivalences" in kw:
                collapse_equivalences = bool(kw["collapse_equivalences"])
            if _input_cones is None and "_input_cones" in kw:
                _input_cones = kw["_input_cones"]

        mode_norm = str(mode).strip().lower().replace("-", "_")
        if mode_norm not in (
            "auto",
            "subtraction",
            "decorated",
            "decay_fission",
            "addition",
        ):
            raise ValueError(
                f"Unsupported HasseDiagram mode {mode!r}; expected 'auto', "
                "'subtraction', 'decorated', 'decay_fission', or 'addition'."
            )

        branch_norm = str(branch).strip().lower()
        if branch_norm in ("cb", "coulomb"):
            branch_norm = "coulomb"
        elif branch_norm in ("hb", "higgs"):
            branch_norm = "higgs"
        elif branch_norm in ("full", "mixed", "phase"):
            branch_norm = "full"
        else:
            raise ValueError(
                f"Unsupported HasseDiagram branch {branch!r}; expected "
                "'coulomb', 'higgs', or 'full'."
            )

        # 1. Higgs-branch stratification
        if branch_norm == "higgs":
            self._build_higgs_branch(
                rank_limit=rank_limit,
                algebra=algebra,
                max_depth=max_depth,
            )
            if transitive_reduction:
                self._apply_transitive_reduction_in_place()
            if mitosis:
                self.graph.graph["mitosis_diamonds"] = (
                    self._detect_mitosis_diamonds()
                )
            self._built = True
            return self

        # 2. Combined Coulomb x Higgs full phase diagram
        if branch_norm == "full":
            self._build_full_phase_diagram(
                mode=mode_norm,
                decorated=decorated,
                rank_limit=rank_limit,
                algebra=algebra,
                max_depth=max_depth,
                include_kleinian=include_kleinian,
                include_submultiplicity=include_submultiplicity,
                include_exotic_slices=include_exotic_slices,
                include_node_merging=include_node_merging,
                allow_bad_quivers=allow_bad_quivers,
                allow_ugly=allow_ugly,
                collapse_equivalences=collapse_equivalences,
            )
            if transitive_reduction:
                self._apply_transitive_reduction_in_place()
            if mitosis:
                self.graph.graph["mitosis_diamonds"] = (
                    self._detect_mitosis_diamonds()
                )
            self._built = True
            return self

        # 3. Upward slice-addition mode (when explicitly requested)
        if mode_norm == "addition":
            from ..deformation.addition import available_additions

            root_prep = self.quiver._prepare_for_deformation()
            self._reset_state()
            rid0 = self._add_quiver_node(root_prep)
            eff_max = 1 if max_depth is None else max_depth
            q_add: deque[tuple[int, int]] = deque([(rid0, 0)])
            seen_add: set[int] = set()
            while q_add:
                cid, d_step = q_add.popleft()
                if cid in seen_add or d_step >= eff_max:
                    continue
                seen_add.add(cid)
                cq = self.theory_store[cid]
                for s_lbl, grown_q in available_additions(
                    cq,
                    slice_name=algebra,
                    rank_limit=rank_limit or 6,
                ):
                    gid = self._add_quiver_node(grown_q)
                    if gid != cid:
                        self._record_strat_edge(gid, cid, s_lbl)
                        if gid not in seen_add:
                            q_add.append((gid, d_step + 1))
            if transitive_reduction:
                self._apply_transitive_reduction_in_place()
            if mitosis:
                self.graph.graph["mitosis_diamonds"] = (
                    self._detect_mitosis_diamonds()
                )
            self._built = True
            return self

        # 4. Coulomb-branch modes: "auto", "subtraction", "decorated",
        #    "decay_fission"
        q_spec = quotients if quotients is not None else quotient_templates
        root_is_os = self.quiver.graph_type == "OS" or any(
            n.algebra in ("SO", "USp") for n in self.quiver.nodes
        )

        if allowed_transitions is None:
            transitions = ["kraft_procesi"]
            if q_spec is not None and q_spec is not False:
                if root_is_os:
                    transitions.append("orthosymplectic")
                else:
                    transitions.extend(["unitary", "classical"])
        else:
            transitions = [t.strip().lower() for t in allowed_transitions]

        quotient_families = {
            "unitary",
            "classical",
            "orthosymplectic",
        } & set(transitions)
        quotients_enabled = (
            bool(quotient_families)
            and q_spec is not False
            and (q_spec is not None or allowed_transitions is not None)
        )
        default_q_rank = min(rank_limit, 4) if rank_limit is not None else 4

        use_decorated = (
            mode_norm == "decorated"
            or decorated is True
            or (
                decorated is None
                and mode_norm in ("auto", "subtraction")
                and bool(
                    self.quiver.decorations or self.quiver.decoration_groups
                )
            )
        )

        # 4a. Decay & Fission engine (with optional quotient overlay)
        if mode_norm == "decay_fission" and wreathing is None:
            if (
                not allow_bad_quivers
                and self.quiver._prepare_for_deformation().classify_quiver()
                == "Bad"
            ):
                raise ValueError(
                    "Root quiver is classified as 'Bad'; pass "
                    "allow_bad_quivers=True to build a Hasse diagram from a "
                    "bad quiver."
                )
            df_engine = DecayAndFission(
                self.quiver,
                allow_ugly=allow_ugly if not allow_bad_quivers else True,
                collapse_equivalences=collapse_equivalences,
                warn=False,
            )
            df_hd = df_engine.build_hasse_diagram(max_depth=max_depth)
            self._reset_state()
            self.graph = df_hd.graph
            self.graph.graph["diagram_mode"] = "decay_fission"
            self.theory_store = df_hd.theory_store
            self.hash_map = df_hd.hash_map
            self._node_counter = df_hd._node_counter

            if quotients_enabled:
                levels = self._get_levels()
                q_queue: deque[tuple[int, int, int]] = deque(
                    (nid, lvl, 0)
                    for nid, lvl in sorted(levels.items())
                    if lvl <= quotient_depth_limit
                )
                q_visited: set[int] = set()
                df_expanded: set[int] = set(self.graph.nodes())
                while q_queue:
                    cid, depth, q_jumps = q_queue.popleft()
                    if max_depth is not None and depth >= max_depth:
                        continue
                    cq = self.theory_store[cid]
                    if cq.n == 0:
                        continue
                    if cid not in df_expanded:
                        df_expanded.add(cid)
                        sub_df = DecayAndFission(
                            cq,
                            allow_ugly=True,
                            collapse_equivalences=collapse_equivalences,
                            warn=False,
                        )
                        for tr in sub_df.available_transitions():
                            rq = tr.apply()
                            rid = self._add_quiver_node(rq)
                            if rid == cid:
                                continue
                            if tr.kind == "decay":
                                self._record_strat_edge(cid, rid, tr.slice)
                            else:
                                self.graph.add_edge(
                                    cid,
                                    rid,
                                    types=[tr.slice],
                                    quotient_types=[tr.slice],
                                    fission_types=[tr.slice],
                                    kind="fission",
                                    delta_cb=tr.delta_cb,
                                    style="dashed",
                                )
                            q_queue.append((rid, depth + 1, q_jumps))
                    if (
                        cid not in q_visited
                        and depth <= quotient_depth_limit
                        and (
                            max_quotient_jumps is None
                            or q_jumps < max_quotient_jumps
                        )
                    ):
                        q_visited.add(cid)
                        new_q_ids = self._apply_quotients_at_node(
                            cid,
                            cq,
                            q_spec=q_spec,
                            quotient_families=quotient_families,
                            default_q_rank=default_q_rank,
                            rank_limit=rank_limit,
                        )
                        for rid in new_q_ids:
                            q_queue.append((rid, depth + 1, q_jumps + 1))

            if transitive_reduction:
                self._apply_transitive_reduction_in_place()
            if mitosis:
                self.graph.graph["mitosis_diamonds"] = (
                    self._detect_mitosis_diamonds()
                )
            self._built = True
            return self

        # Prepare root cone(s)
        raw_cones = (
            list(_input_cones) if _input_cones is not None else [self.quiver]
        )
        prep_cones: list[Quiver] = []
        for rc in raw_cones:
            pc = rc._prepare_for_deformation()
            if not allow_bad_quivers and pc.classify_quiver() == "Bad":
                raise ValueError(
                    "Root quiver is classified as 'Bad'; pass "
                    "allow_bad_quivers=True to build a Hasse diagram from a "
                    "bad quiver."
                )
            prep_cones.append(pc)

        # 4b. Wreathed Coulomb Hasse diagram
        if wreathing is not None and wreathing is not False:
            self._reset_state()
            self._build_wreathed_coulomb(
                prep_cones[0],
                wreathing=wreathing,
                use_decorated=use_decorated,
                use_decay_fission=(mode_norm == "decay_fission"),
                root_has_flavors=bool(self.quiver.flavor_nodes),
                rank_limit=rank_limit,
                algebra=algebra,
                max_depth=max_depth,
                include_kleinian=include_kleinian,
                include_submultiplicity=include_submultiplicity,
                include_exotic_slices=include_exotic_slices,
                include_node_merging=include_node_merging,
                allow_bad_quivers=allow_bad_quivers,
                allow_ugly=allow_ugly,
            )
            if quotients_enabled and 0 in self.theory_store:
                self._apply_quotients_at_node(
                    0,
                    self.theory_store[0],
                    q_spec=q_spec,
                    quotient_families=quotient_families,
                    default_q_rank=default_q_rank,
                    rank_limit=rank_limit,
                )
            if transitive_reduction:
                self._apply_transitive_reduction_in_place()
            if mitosis:
                self.graph.graph["mitosis_diamonds"] = (
                    self._detect_mitosis_diamonds()
                )
            self._built = True
            return self

        # 4c. Standard / Decorated Coulomb subtraction (+ optional quotients)
        self._build_coulomb_cones(
            prep_cones,
            use_decorated=use_decorated,
            rank_limit=rank_limit,
            algebra=algebra,
            max_depth=max_depth,
            include_kleinian=include_kleinian,
            include_submultiplicity=include_submultiplicity,
            include_exotic_slices=include_exotic_slices,
            include_node_merging=include_node_merging,
            allow_bad_quivers=allow_bad_quivers,
            quotients_enabled=quotients_enabled,
            q_spec=q_spec,
            quotient_families=quotient_families,
            quotient_depth_limit=quotient_depth_limit,
            max_quotient_jumps=max_quotient_jumps,
            default_q_rank=default_q_rank,
            mitosis=mitosis,
            kp_enabled=("kraft_procesi" in transitions),
        )

        if transitive_reduction:
            self._apply_transitive_reduction_in_place()
        if mitosis:
            self.graph.graph["mitosis_diamonds"] = (
                self._detect_mitosis_diamonds()
            )

        self._built = True
        return self

    def plot(self, **kwargs: Any) -> Any:
        """Plot the topological structure of the computed Hasse diagram.

        Args:
            **kwargs (Any): Keyword arguments forwarded to `BaseDiagram.plot`
                (e.g. `layout="hierarchical" | "dimension" | "dim_cb" |
                "dim_hb"`, `draw_quivers=True`, `quiver_size`, `figsize`,
                `filename`, `show`, `return_fig`).

        Returns:
            Any: Result returned by `BaseDiagram.plot`.
        """
        self._ensure_built()
        if "title" not in kwargs:
            b_tag = self.graph.graph.get("diagram_branch", "coulomb")
            if b_tag == "higgs":
                kwargs["title"] = "Higgs-Branch Hasse Diagram"
            elif b_tag == "full":
                kwargs["title"] = "Full Moduli-Space Phase Diagram"
            else:
                kwargs["title"] = "Hasse Diagram of Quiver Subtractions"
        if "node_color" not in kwargs:
            kwargs["node_color"] = "lightblue"
        return super().plot(**kwargs)

    def plot_spines(
        self,
        filename: str | None = None,
        spine_choice: int | str | None = None,
        side_by_side: bool = False,
        save_to: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot one or more maximal spines extracted from this Hasse diagram.

        Fluent wrapper around `interactive_spine_plot`.

        Args:
            filename (str | None, optional): Output path for saving the plot.
                Defaults to `None`.
            spine_choice (int | str | None, optional): Spine selector (`0`,
                `1..N`, `"longest"`, `"main"`, `"all"`, or exact spine key).
                Defaults to `None`.
            side_by_side (bool): When `spine_choice="all"`, render all spines
                as side-by-side panels in one figure if `True`. Defaults to
                `False`.
            save_to (str | None, optional): Alias for `filename`. Defaults to
                `None`.
            **kwargs (Any): Additional rendering options forwarded to
                `HasseDiagram.plot` (e.g. `layout`, `draw_quivers`, `show`,
                `return_fig`).

        Returns:
            Any: Matplotlib `Figure` (or `list[Figure]`) when
            `return_fig=True`, else `None`.
        """
        from .cli import interactive_spine_plot

        return interactive_spine_plot(
            self,
            filename=filename,
            spine_choice=spine_choice,
            side_by_side=side_by_side,
            save_to=save_to,
            **kwargs,
        )

    def _kp_transitive_reduction(
        self, target_dim: int
    ) -> tuple[nx.DiGraph, int] | None:
        """Build the dimension-graded transitive reduction of the leaf sub-DAG.

        Args:
            target_dim (int): Complex moduli-space dimension `2 * dim_H` of
                the UV root stratum.

        Returns:
            tuple[nx.DiGraph, int] | None: Pair `(kp_tr, min_rel_dim)` where
            `kp_tr` has node attribute `rel_dim` and sorted `kp_sig` edge
            labels, or `None` if no root node exists.
        """
        roots = [n for n, d in self.graph.in_degree() if d == 0]
        if not roots:
            return None
        root_id = roots[0]
        kp_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if _is_stratification_edge(d)
        ]
        kp_sub = nx.DiGraph()
        kp_sub.add_node(root_id)
        kp_sub.add_edges_from(kp_edges)
        if root_id not in kp_sub:
            return None
        reachable = nx.descendants(kp_sub, root_id) | {root_id}
        kp_dag = kp_sub.subgraph(reachable).copy()
        if not nx.is_directed_acyclic_graph(kp_dag):
            return None

        tr_raw = nx.transitive_reduction(kp_dag)
        use_ndim = bool(self.graph.graph.get("use_node_dim"))
        is_df_mode = (
            self.graph.graph.get("diagram_mode") == "decay_fission"
            and not use_ndim
        )
        root_h = (
            float(self._get_node_dim(root_id))
            if use_ndim
            else float(self.theory_store[root_id].dim_cb)
        )
        kp_tr = nx.DiGraph()
        rel_dims: list[int] = []
        for nid in kp_dag.nodes():
            cur_h = (
                float(self._get_node_dim(nid))
                if use_ndim
                else float(self.theory_store[nid].dim_cb)
            )
            if is_df_mode:
                rel_d = round(target_dim - 2.0 * cur_h)
            else:
                rel_d = round(target_dim - 2.0 * (root_h - cur_h))
            kp_tr.add_node(nid, rel_dim=rel_d)
            rel_dims.append(rel_d)
        for u, v in tr_raw.edges():
            ed = self.graph.get_edge_data(u, v) or {}
            raw_lbls = _extract_edge_slice_labels(ed)
            sig = tuple(sort_algebra_labels([str(x) for x in raw_lbls]))
            if is_df_mode:
                kp_tr.add_edge(v, u, kp_sig=sig)
            else:
                kp_tr.add_edge(u, v, kp_sig=sig)
        return kp_tr, (min(rel_dims) if rel_dims else target_dim)

    def identify_nilpotent_orbit(
        self,
        algebra: str,
        *,
        check_poset: bool = True,
        match_slices: bool = True,
        strict_poset: bool = False,
        warn: bool = True,
    ) -> NilpotentOrbitList:
        """Identify nilpotent orbits matching the root moduli branch and poset.

        Evaluates the complex dimension `dim_C = 2 * dim_H` of the root
        stratum, queries `NilpotentOrbitCatalog` for orbits of `algebra` with
        matching complex dimension, and disambiguates candidates via two-stage
        poset isomorphism across all classical (`A, B, C, D`) and exceptional
        (`G2, F4, E6, E7, E8`) Lie algebras:
        Stage 1 tests exact slice-labeled covering-DAG isomorphism (normalizing
        all KP, decorated, decay, and FJLS slice synonyms) whenever
        `match_slices=True`, falling back to Stage 2 (dimension-graded
        unlabeled poset isomorphism) only if Stage 1 yields zero matches.

        Args:
            algebra (str): Target Lie algebra or group name (e.g. `"A5"`,
                `"SU(6)"`, `"SO(8)"`, `"USp(6)"`, `"G2"`, `"F4"`, `"E6"`,
                `"E7"`, `"E8"`).
            check_poset (bool, optional): Disambiguate candidate orbits using
                Hasse-poset and slice-label isomorphism. Defaults to `True`.
            match_slices (bool, optional): Run Stage 1 slice-labeled poset
                matching across `A..G` before unlabeled fallback. Defaults to
                `True`.
            strict_poset (bool, optional): If `True`, verify poset isomorphism
                even when `len(orbits) == 1` and filter out candidates whose
                closure poset does not match. Defaults to `False`.
            warn (bool, optional): Emit `MqtoolsWarning` when ambiguity remains
                or when the computed Hasse diagram does not match candidate
                closure posets. Defaults to `True`.

        Returns:
            NilpotentOrbitList: Matching `NilpotentOrbit` entries for
            `algebra`.
        """
        from ..liealgebras.nilpotent_orbits import (
            NilpotentOrbit,
            NilpotentOrbitCatalog,
            NilpotentOrbitList,
        )

        self._ensure_built()
        if bool(self.graph.graph.get("use_node_dim")):
            roots = [n for n, d in self.graph.in_degree() if d == 0]
            root_dim_h = (
                max((self._get_node_dim(r) for r in roots), default=0)
                if roots
                else 0
            )
            target_dim = round(2 * float(root_dim_h))
        else:
            target_dim = round(2 * float(self.quiver.dim_cb))

        orbits = NilpotentOrbitCatalog.identify_orbit(algebra, target_dim)
        if len(orbits) == 0:
            return orbits
        if len(orbits) == 1 and not strict_poset:
            return orbits

        if not check_poset:
            if len(orbits) > 1:
                labels = [o.label for o in orbits]
                _emit_user_warning(
                    f"HasseDiagram.identify_nilpotent_orbit({algebra!r}, "
                    f"check_poset=False) matched {len(orbits)} "
                    f"equidimensional nilpotent orbits at dim_C = "
                    f"{target_dim} ({labels}).",
                    warn=warn,
                    stacklevel=2,
                )
            return orbits

        if target_dim == 0 and self.graph.number_of_nodes() == 1:
            return orbits

        kp_info = self._kp_transitive_reduction(target_dim)
        if kp_info is None or kp_info[0].number_of_nodes() <= 1:
            labels = [o.label for o in orbits]
            _emit_user_warning(
                f"HasseDiagram.identify_nilpotent_orbit({algebra!r}) matched "
                f"{len(orbits)} nilpotent orbit candidate(s) at "
                f"dim_C = {target_dim} ({labels}); the computed Hasse "
                "diagram has no non-trivial transitions to verify the poset.",
                warn=warn,
                stacklevel=2,
            )
            if strict_poset:
                return NilpotentOrbitList([], algebra=orbits.algebra)
            return orbits

        kp_tr, min_rel_dim = kp_info
        candidates: list[NilpotentOrbit] = list(orbits)
        stage1_matched = False
        poset_mismatch = False

        def _orbit_edge_matches(
            e_kp: dict[str, Any],
            e_orb: dict[str, Any],
        ) -> bool:
            """Check if a Hasse edge matches a catalog orbit covering edge.

            Args:
                e_kp (dict[str, Any]): Computed Hasse edge attributes.
                e_orb (dict[str, Any]): Catalog closure Hasse edge attributes.

            Returns:
                bool: `True` if any slice label on `e_kp` is canonically
                equivalent to `e_orb['slice']` or `e_orb['fjls_slice']`.
            """
            orb_s = e_orb.get("slice")
            orb_fjls = e_orb.get("fjls_slice")
            if orb_s is None and orb_fjls is None:
                return False
            for kp_lbl in e_kp.get("kp_sig", ()):
                if orb_s is not None and _slices_equivalent(
                    kp_lbl, str(orb_s)
                ):
                    return True
                if orb_fjls is not None and _slices_equivalent(
                    kp_lbl, str(orb_fjls)
                ):
                    return True
            return False

        # Stage 1: Exact slice-labeled poset isomorphism across ALL A..G
        if match_slices:
            s1_matches: list[NilpotentOrbit] = []
            for cand in candidates:
                cand_tr = NilpotentOrbitCatalog.closure_hasse_diagram(
                    orbits.algebra,
                    root_orbit=cand,
                    min_dim=min_rel_dim,
                )
                matcher = nx.isomorphism.DiGraphMatcher(
                    kp_tr,
                    cand_tr,
                    node_match=lambda a, b: a["rel_dim"] == b["dim"],
                    edge_match=_orbit_edge_matches,
                )
                if matcher.is_isomorphic():
                    s1_matches.append(cand)
            if s1_matches:
                candidates = s1_matches
                stage1_matched = True

        # Stage 2: Dimension-graded unlabeled poset isomorphism fallback
        if not stage1_matched:
            s2_matches: list[NilpotentOrbit] = []
            for cand in candidates:
                cand_tr = NilpotentOrbitCatalog.closure_hasse_diagram(
                    orbits.algebra,
                    root_orbit=cand,
                    min_dim=min_rel_dim,
                )
                matcher = nx.isomorphism.DiGraphMatcher(
                    kp_tr,
                    cand_tr,
                    node_match=lambda a, b: a["rel_dim"] == b["dim"],
                )
                if matcher.is_isomorphic():
                    s2_matches.append(cand)
            if s2_matches:
                candidates = s2_matches
            else:
                poset_mismatch = True

        if poset_mismatch:
            labels = [o.label for o in orbits]
            _emit_user_warning(
                f"HasseDiagram.identify_nilpotent_orbit({algebra!r}) matched "
                f"{len(orbits)} equidimensional nilpotent orbit candidate(s) "
                f"at dim_C = {target_dim} ({labels}), and the computed Hasse "
                "diagram did not match a complete candidate closure poset.",
                warn=warn,
                stacklevel=2,
            )
            if strict_poset:
                return NilpotentOrbitList([], algebra=orbits.algebra)
            return orbits

        if len(candidates) == 1:
            return NilpotentOrbitList(candidates, algebra=orbits.algebra)

        if 1 < len(candidates) < len(orbits):
            narrowed = NilpotentOrbitList(candidates, algebra=orbits.algebra)
            labels = [o.label for o in narrowed]
            _emit_user_warning(
                f"HasseDiagram.identify_nilpotent_orbit({algebra!r}) "
                f"narrowed equidimensional candidates at dim_C = {target_dim} "
                f"to {len(narrowed)} orbits with isomorphic closure posets "
                f"({labels}).",
                warn=warn,
                stacklevel=2,
            )
            return narrowed

        labels = [o.label for o in orbits]
        _emit_user_warning(
            f"HasseDiagram.identify_nilpotent_orbit({algebra!r}) matched "
            f"{len(orbits)} equidimensional nilpotent orbits at "
            f"dim_C = {target_dim} ({labels}) sharing isomorphic closure "
            "posets.",
            warn=warn,
            stacklevel=2,
        )
        return orbits

    def _spine_summary_info(self) -> tuple[int, int]:
        """Return `(num_spines, max_spine_len)` for this Hasse diagram.

        Returns:
            tuple[int, int]: Number of extracted spines and maximum spine
            length.
        """
        spines = self.get_spines()
        max_len = max((len(v) for v in spines.values()), default=0)
        return len(spines), max_len

    def get_spines(self) -> dict[str, list[str]]:
        """Extract maximal totally ordered transition chains (spines).

        Isolates the primary stratification decay sequence from the UV root to
        the IR minimal leaf, together with maximal chains traversing each
        dashed quotient or fission jump.

        Returns:
            dict[str, list[str]]: Mapping from spine identifier (e.g.
            `"Main KP Branch"` or `"Quotient Jump: SU(2) (Q0 -> Q2)"`) to its
            ordered sequence of elementary transition labels.
        """
        self._ensure_built()

        roots = [n for n, d in self.graph.in_degree() if d == 0]
        if not roots:
            return {}
        main_root = roots[0]

        spines: dict[str, list[str]] = {}

        # 1. Main stratification branch (solid, dual-mode, or dotted edges)
        solid_edges = [
            (u, v)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style", "solid") in ("solid", "both", "dotted")
        ]
        trunk_dag = self.graph.edge_subgraph(solid_edges)

        if trunk_dag.number_of_nodes() > 0 and main_root in trunk_dag:
            try:
                reachable = nx.descendants(trunk_dag, main_root) | {main_root}
                sub_trunk = trunk_dag.subgraph(reachable)
                longest_trunk = nx.dag_longest_path(sub_trunk)
                path_labels = []
                for i in range(len(longest_trunk) - 1):
                    edge_data = self.graph.get_edge_data(
                        longest_trunk[i], longest_trunk[i + 1]
                    )
                    kp_lbls = (
                        edge_data.get("kp_types")
                        or edge_data.get("higgs_types")
                        or edge_data.get("types", [""])
                    )
                    path_labels.append(kp_lbls[0])
                if path_labels:
                    spines["Main KP Branch"] = path_labels
            except nx.NetworkXUnfeasible:
                # Guard against non-DAG subgraphs when extracting main spine
                longest_trunk = []

        # 2. Paths for each Quotient / Fission branch (dashed or dual-mode)
        dashed_edges = [
            (u, v, d)
            for u, v, d in self.graph.edges(data=True)
            if d.get("style") in ("dashed", "both")
        ]
        for u, v, d in dashed_edges:
            branch_types = (
                d.get("quotient_types")
                or d.get("types", ["Unknown"])
                or ["Unknown"]
            )

            try:
                try:
                    path_to_u = nx.shortest_path(trunk_dag, main_root, u)
                    root_to_u_labels = []
                    for i in range(len(path_to_u) - 1):
                        e_data = self.graph.get_edge_data(
                            path_to_u[i], path_to_u[i + 1]
                        )
                        kp_lbls = (
                            e_data.get("kp_types")
                            or e_data.get("higgs_types")
                            or e_data.get("types", [""])
                        )
                        root_to_u_labels.append(kp_lbls[0])
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    # Node u is reached via an earlier quotient jump, not KP
                    try:
                        path_to_u = nx.shortest_path(self.graph, main_root, u)
                        root_to_u_labels = []
                        for i in range(len(path_to_u) - 1):
                            e_data = self.graph.get_edge_data(
                                path_to_u[i], path_to_u[i + 1]
                            )
                            step_lbls = (
                                e_data.get("kp_types")
                                or e_data.get("quotient_types")
                                or e_data.get("types", [""])
                            )
                            root_to_u_labels.append(step_lbls[0])
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        # Disconnected node u has no path from main_root
                        root_to_u_labels = []

                if v in trunk_dag and trunk_dag.out_degree(v) > 0:
                    kp_reachable = nx.descendants(trunk_dag, v) | {v}
                    tail_dag = trunk_dag.subgraph(kp_reachable)
                    longest_path = nx.dag_longest_path(tail_dag)
                elif self.graph.out_degree(v) == 0:
                    longest_path = [v]
                else:
                    branch_reachable = nx.descendants(self.graph, v) | {v}
                    branch_dag = self.graph.subgraph(branch_reachable)
                    longest_path = nx.dag_longest_path(branch_dag)

                tail_labels = []
                for i in range(len(longest_path) - 1):
                    e_data = self.graph.get_edge_data(
                        longest_path[i], longest_path[i + 1]
                    )
                    t_lbls = (
                        e_data.get("kp_types")
                        or e_data.get("quotient_types")
                        or e_data.get("types", [""])
                    )
                    tail_labels.append(t_lbls[0])

                for branch_name in branch_types:
                    key = f"Quotient Jump: {branch_name} (Q{u} -> Q{v})"
                    spines[key] = root_to_u_labels + [branch_name] + tail_labels
            except nx.NetworkXUnfeasible:
                # Skip spine extraction if cyclic transitions violate DAG order
                continue

        return spines
