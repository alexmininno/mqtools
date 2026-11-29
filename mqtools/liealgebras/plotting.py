"""Matplotlib visualization suite for Lie algebras, representations, and roots.

Provides publication-grade rendering routines for finite and untwisted affine
Dynkin diagrams (in Bourbaki and Slansky root-numbering conventions), 2D root
systems and Steinberg bipartite Coxeter-plane projections, weight lattices with
Freudenthal multiplicity rings, and multi-step symmetry-breaking branching
trees.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, PathPatch, Polygon
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, ScaledTranslation

from ..plotting import (
    _DEFAULT_MPL_USU_RGBA,
    _OPAQUE_BLACK_RGBA,
    _apply_alpha_override,
    _safe_plt_show,
    _validate_node_alpha,
)
from ..utils import _is_numeric_color_seq, _parse_color_spec
from .properties import (
    canonicalize_algebra,
    coxeter_number,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    kac_marks,
    rank_of,
    valid_affine_twists,
)
from .representations import (
    HighestWeight,
    Representation,
    _flatten_weight_if_nested,
)
from .root_space import RootSpace
from .tensor_products import RepSum


if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "plot_branching",
    "plot_dynkin",
    "plot_dynkins",
    "plot_roots",
    "plot_weights",
]

_DEFAULT_AFFINE_RGBA: tuple[float, float, float, float] = (
    244.0 / 255.0,
    165.0 / 255.0,
    130.0 / 255.0,
    1.0,
)
_DEFAULT_U1_RGBA: tuple[float, float, float, float] = (
    217.0 / 255.0,
    240.0 / 255.0,
    211.0 / 255.0,
    1.0,
)
_REMOVED_FILL_RGBA: tuple[float, float, float, float] = (
    0.95,
    0.95,
    0.95,
    1.0,
)
_REMOVED_EDGE_RGBA: tuple[float, float, float, float] = (
    0.45,
    0.48,
    0.52,
    1.0,
)


def _point_offset_transform(ax: Any, x_data: float, y_data: float) -> Any:
    """Build a Matplotlib point-offset transform anchored at `(x_data, y_data)`.

    Args:
        ax (Any): Target Matplotlib `Axes`.
        x_data (float): Anchor x-coordinate in data units.
        y_data (float): Anchor y-coordinate in data units.

    Returns:
        Any: Composite Matplotlib transform taking coordinates in points.
    """
    fig = ax.figure
    return (
        Affine2D().scale(1.0 / 72.0)
        + fig.dpi_scale_trans
        + ScaledTranslation(x_data, y_data, ax.transData)
    )


def _format_irrep_mathtext(label_str: str) -> str:
    """Convert a Slansky representation name into Matplotlib mathtext.

    Args:
        label_str (str): Raw canonical representation string (e.g. `"16_s"`,
            `"27"`, or conjugated Slansky dimension labels).

    Returns:
        str: String safe for Matplotlib text rendering.
    """
    s = label_str.strip()
    if not s:
        return s
    s = re.sub(r"\\text\{([^}]*)\}", lambda m: f"\\mathrm{{{m.group(1)}}}", s)
    if any(tok in s for tok in ("\\overline", "_", "^", "\\prime")):
        return f"${s}$"
    return s


def _normalize_marks_mode(
    marks: bool | str,
    show_marks: bool,
    comarks: bool,
) -> str | None:
    """Resolve `marks`, `show_marks`, and `comarks` flags into a canonical mode.

    Args:
        marks (bool | str): Primary marks option (`False`, `True`, `"marks"`,
            `"kac"`, `"comarks"`, or `"dual"`).
        show_marks (bool): Boolean alias enabling Kac marks when True.
        comarks (bool): Boolean alias enabling dual Kac comarks when True.

    Returns:
        str | None: `"marks"`, `"comarks"`, or `None`.

    Raises:
        ValueError: If `marks` is an unrecognized string option.
    """
    if comarks:
        return "comarks"
    if isinstance(marks, bool):
        if marks or show_marks:
            return "marks"
        return None
    if marks is None or marks == "":
        return "marks" if show_marks else None
    if isinstance(marks, str):
        key = marks.strip().lower()
        if key in ("marks", "kac", "affine", "true"):
            return "marks"
        if key in ("comarks", "comark", "dual", "coxeter_dual"):
            return "comarks"
        if key in ("none", "false", "off"):
            return None
    raise ValueError(
        f"Unsupported marks mode {marks!r}. Expected False, True, 'marks', "
        "or 'comarks'."
    )


def _resolve_dynkin_input(
    algebra: Any,
    *,
    affine: bool,
    twist: int | None,
    slansky: bool | None,
    weights: Sequence[int] | None,
) -> tuple[str, bool, int, bool, tuple[int, ...] | None, str | None]:
    """Coerce an algebra, representation, orbit, or Kac automorphism input.

    Args:
        algebra (Any): Algebra string (including optional `"^(1)"`, `"^(2)"`,
            `"^(3)"` suffix), `RootSpace`, `Representation`, `HighestWeight`,
            `NilpotentOrbit`, or `KacAutomorphism`.
        affine (bool): Requested affine extension flag.
        twist (int | None): Requested affine twist `1`, `2`, or `3` (`None`
            defaults to `1` or inherits from suffix / `KacAutomorphism`).
        slansky (bool | None): Requested Slansky flag, or `None` to inherit.
        weights (Sequence[int] | None): Optional explicit per-node weights.

    Returns:
        tuple[str, bool, int, bool, tuple[int, ...] | None, str | None]:
        Canonical algebra string, resolved `is_affine`, resolved `eff_twist`,
        resolved `use_slansky`, resolved per-node weights tuple (or `None`),
        and optional default subtitle tag.

    Raises:
        ValueError: If an unbound `HighestWeight` is supplied or conflicting
            `twist` values are given.
    """
    from .automorphisms import KacAutomorphism
    from .nilpotent_orbits import NilpotentOrbit

    is_affine = bool(affine)
    eff_twist = int(twist) if twist is not None else 1
    if twist is not None and eff_twist > 1:
        is_affine = True
    default_tag: str | None = None

    if isinstance(algebra, KacAutomorphism):
        if twist is not None and int(twist) != algebra.twist:
            raise ValueError(
                f"Explicit twist={twist} conflicts with "
                f"KacAutomorphism.twist={algebra.twist}."
            )
        use_slansky = (
            False
            if algebra.twist > 1
            else (algebra.slansky if slansky is None else bool(slansky))
        )
        kac_w = algebra.kac_labels
        if use_slansky != algebra.slansky and algebra.twist == 1:
            fin_conv = (
                dynkin_bourbaki_to_slansky(algebra.algebra, kac_w[1:])
                if use_slansky
                else dynkin_slansky_to_bourbaki(algebra.algebra, kac_w[1:])
            )
            kac_w = (kac_w[0], *(int(v) for v in fin_conv))
        eff_w = tuple(int(v) for v in weights) if weights is not None else kac_w
        tag = f"N={algebra.order}, g^s={algebra.fixed_subalgebra}"
        return algebra.algebra, True, algebra.twist, use_slansky, eff_w, tag

    if isinstance(algebra, Representation):
        rs = algebra.root_space
        use_slansky = (
            False
            if (is_affine and eff_twist > 1)
            else (rs.slansky if slansky is None else bool(slansky))
        )
        hw = tuple(int(v) for v in algebra.highest_weight)
        if use_slansky != rs.slansky:
            hw = (
                tuple(
                    int(v) for v in dynkin_bourbaki_to_slansky(rs.algebra, hw)
                )
                if use_slansky
                else tuple(
                    int(v) for v in dynkin_slansky_to_bourbaki(rs.algebra, hw)
                )
            )
        eff_w = tuple(int(v) for v in weights) if weights is not None else hw
        return (
            rs.algebra,
            is_affine,
            eff_twist,
            use_slansky,
            eff_w,
            algebra.name,
        )

    if isinstance(algebra, HighestWeight):
        if not algebra.algebra:
            raise ValueError(
                "HighestWeight instance has no bound algebra; pass "
                "plot_dynkin(algebra, weights=...) instead."
            )
        hw_sl = bool(getattr(algebra, "_slansky", False))
        use_slansky = (
            False
            if (is_affine and eff_twist > 1)
            else (hw_sl if slansky is None else bool(slansky))
        )
        hw = _flatten_weight_if_nested(algebra)
        if use_slansky != hw_sl:
            hw = (
                tuple(
                    int(v)
                    for v in dynkin_bourbaki_to_slansky(algebra.algebra, hw)
                )
                if use_slansky
                else tuple(
                    int(v)
                    for v in dynkin_slansky_to_bourbaki(algebra.algebra, hw)
                )
            )
        eff_w = tuple(int(v) for v in weights) if weights is not None else hw
        return (
            algebra.algebra,
            is_affine,
            eff_twist,
            use_slansky,
            eff_w,
            algebra.name,
        )

    if isinstance(algebra, NilpotentOrbit):
        use_slansky = (
            False
            if (is_affine and eff_twist > 1)
            else (bool(slansky) if slansky is not None else False)
        )
        w_dyn = tuple(
            int(v) for v in algebra.weighted_dynkin_diagram(slansky=use_slansky)
        )
        eff_w = tuple(int(v) for v in weights) if weights is not None else w_dyn
        canon_alg = canonicalize_algebra(algebra.algebra)
        return (
            canon_alg,
            is_affine,
            eff_twist,
            use_slansky,
            eff_w,
            algebra.label,
        )

    if isinstance(algebra, RootSpace):
        use_slansky = (
            False
            if (is_affine and eff_twist > 1)
            else (algebra.slansky if slansky is None else bool(slansky))
        )
        eff_w = tuple(int(v) for v in weights) if weights is not None else None
        return (
            algebra.algebra,
            is_affine,
            eff_twist,
            use_slansky,
            eff_w,
            default_tag,
        )

    if isinstance(algebra, str):
        s = algebra.strip()
        tw_matches = [int(m) for m in re.findall(r"\^\(\s*(\d+)\s*\)", s)]
        if tw_matches:
            is_affine = True
            uniq_tw = set(tw_matches)
            if len(uniq_tw) > 1:
                raise ValueError(
                    f"Mixed affine twist suffixes in {algebra!r} are not "
                    "supported."
                )
            parsed_tw = tw_matches[0]
            if twist is not None and int(twist) != parsed_tw:
                raise ValueError(
                    f"Explicit twist={twist} conflicts with '^({parsed_tw})' "
                    f"in {algebra!r}."
                )
            eff_twist = parsed_tw
            s = re.sub(r"\^\(\s*\d+\s*\)", "", s)
        canon = canonicalize_algebra(s)
        use_slansky = (
            False
            if (is_affine and eff_twist > 1)
            else (bool(slansky) if slansky is not None else False)
        )
        eff_w = tuple(int(v) for v in weights) if weights is not None else None
        return canon, is_affine, eff_twist, use_slansky, eff_w, default_tag

    raise ValueError(
        f"Unsupported input {algebra!r} for plot_dynkin; expected algebra "
        "string, RootSpace, Representation, HighestWeight, NilpotentOrbit, "
        "or KacAutomorphism."
    )


def _simple_dynkin_coordinates(
    comp_alg: str,
    *,
    affine: bool,
    twist: int = 1,
    slansky: bool,
) -> dict[int, tuple[float, float]]:
    """Compute canonical 2D textbook node coordinates for one Dynkin component.

    Keys of the returned dictionary match the matrix indices of
    `RootSpace(comp_alg, slansky=slansky)` (`0..r-1` when `affine=False`) or
    `RootSpace(comp_alg, slansky=slansky).affine_cartan_matrix(twist=twist)`
    (`0` for the affine root `alpha_0` and `1..m` for `alpha_1..alpha_m` when
    `affine=True`).

    Args:
        comp_alg (str): Canonical simple (or `"U1"` / `"D2"`) component label.
        affine (bool): Whether to include the affine node at key `0`.
        twist (int, optional): Affine Kac--Moody twist `1`, `2`, or `3`.
            Defaults to 1.
        slansky (bool): Whether finite nodes use Slansky numbering.

    Returns:
        dict[int, tuple[float, float]]: Mapping `{matrix_idx: (x, y)}`.

    Raises:
        ValueError: If `affine=True` is requested for `"U1"` or `"D2"`, or if
            `twist` is invalid for `comp_alg`.
    """
    if comp_alg == "U1":
        if affine:
            raise ValueError(
                "Affine Dynkin diagrams are not defined for abelian u(1) "
                "factors."
            )
        return {0: (0.0, 0.0)}

    if comp_alg == "D2":
        if affine:
            raise ValueError(
                "D2 ~= A1 + A1 is semisimple rather than simple; plot "
                "'A1 + A1' with affine=True instead."
            )
        return {0: (0.0, 0.0), 1: (1.2, 0.0)}

    fam = comp_alg[0]
    r = rank_of(comp_alg)

    if affine and twist != 1:
        allowed = valid_affine_twists(comp_alg)
        if twist not in allowed:
            raise ValueError(
                f"Invalid affine twist {twist} for {comp_alg}; valid twists "
                f"are {allowed}."
            )
        if twist == 2 and fam == "A":
            if r % 2 == 0:
                k = r // 2
                return {i: (float(i), 0.0) for i in range(k + 1)}
            k = (r + 1) // 2
            if k == 2:
                # A_3^(2): 0 <== 2 ==> 1
                return {0: (0.0, 0.0), 2: (1.0, 0.0), 1: (2.0, 0.0)}
            # A_{2k-1}^(2) (k >= 3): left fork (0, 1) attached to node 2
            pos_tw: dict[int, tuple[float, float]] = {
                0: (1.0 - 0.78, 0.68),
                1: (1.0 - 0.78, -0.68),
            }
            for j in range(2, k + 1):
                pos_tw[j] = (float(j - 1), 0.0)
            return pos_tw
        if twist == 2 and fam == "D":
            k = r - 1
            return {i: (float(i), 0.0) for i in range(k + 1)}
        if twist == 2 and comp_alg == "E6":
            return {i: (float(i), 0.0) for i in range(5)}
        if twist == 3 and comp_alg == "D4":
            return {i: (float(i), 0.0) for i in range(3)}

    idx_shift = 1 if affine else 0
    pos: dict[int, tuple[float, float]] = {}

    if fam == "A":
        for i in range(r):
            pos[i + idx_shift] = (float(i), 0.0)
        if affine:
            if r == 1:
                pos[0] = (-1.0, 0.0)
            else:
                y_apex = max(0.95, min(1.55, 0.34 * (r - 1)))
                pos[0] = (0.5 * (r - 1), y_apex)
        return pos

    if fam == "B":
        if not affine:
            for i in range(r):
                pos[i] = (float(i), 0.0)
            return pos
        if r == 2:
            # B_2^(1): (1) ==> (2) <== (0)
            pos[1] = (0.0, 0.0)
            pos[2] = (1.0, 0.0)
            pos[0] = (2.0, 0.0)
            return pos
        # B_r^(1) (r >= 3): left fork (0, 1) attached to node 2 at x=1
        pos[0] = (1.0 - 0.78, 0.68)
        pos[1] = (1.0 - 0.78, -0.68)
        for i in range(1, r):
            pos[i + 1] = (float(i), 0.0)
        return pos

    if fam == "C":
        for i in range(r):
            pos[i + idx_shift] = (float(i), 0.0)
        if affine:
            pos[0] = (-1.0, 0.0)
        return pos

    if fam == "D":
        if r == 3:
            # RootSpace("D3") has node 1 central, bonded to nodes 2 and 3
            pos[0 + idx_shift] = (0.0, 0.0)
            pos[1 + idx_shift] = (0.78, 0.68)
            pos[2 + idx_shift] = (0.78, -0.68)
            if affine:
                pos[0] = (1.56, 0.0)
            return pos
        if not affine:
            for i in range(r - 2):
                pos[i] = (float(i), 0.0)
            x_fork = float(r - 3) + 0.78
            pos[r - 2] = (x_fork, 0.68)
            pos[r - 1] = (x_fork, -0.68)
            return pos
        # D_r^(1) (r >= 4): double-forked spine
        pos[0] = (1.0 - 0.78, 0.68)
        pos[1] = (1.0 - 0.78, -0.68)
        for i in range(1, r - 2):
            pos[i + 1] = (float(i), 0.0)
        x_rfork = float(r - 3) + 0.78
        pos[r - 1] = (x_rfork, 0.68)
        pos[r] = (x_rfork, -0.68)
        return pos

    if fam == "E":
        if not slansky:
            # Bourbaki: spine 1 - 3 - 4 - ... - r, node 2 above node 4 (x=2)
            spine_1based = [1, *range(3, r + 1)]
            for x_i, node_1b in enumerate(spine_1based):
                pos[(node_1b - 1) + idx_shift] = (float(x_i), 0.0)
            pos[1 + idx_shift] = (2.0, 1.0)
            if affine:
                if r == 6:
                    pos[0] = (2.0, 2.0)
                elif r == 7:
                    pos[0] = (-1.0, 0.0)
                else:
                    pos[0] = (float(len(spine_1based)), 0.0)
            return pos
        # Slansky: spine 1 - 2 - 3 - ... - (r-1), node r above node 3 (x=2)
        for i in range(r - 1):
            pos[i + idx_shift] = (float(i), 0.0)
        pos[(r - 1) + idx_shift] = (2.0, 1.0)
        if affine:
            if r == 6:
                pos[0] = (2.0, 2.0)
            elif r == 7:
                pos[0] = (-1.0, 0.0)
            else:
                pos[0] = (float(r - 1), 0.0)
        return pos

    if comp_alg == "F4":
        for i in range(4):
            pos[i + idx_shift] = (float(i), 0.0)
        if affine:
            pos[0] = (-1.0, 0.0)
        return pos

    if comp_alg == "G2":
        pos[0 + idx_shift] = (0.0, 0.0)
        pos[1 + idx_shift] = (1.0, 0.0)
        if affine:
            # Bourbaki attaches 0 to long node 2 (right); Slansky to node 1
            pos[0] = (-1.0, 0.0) if slansky else (2.0, 0.0)
        return pos

    raise ValueError(f"Unsupported simple algebra component: {comp_alg!r}.")


def _choose_external_label_angle(
    u: int,
    pos: Mapping[int, tuple[float, float]],
    neighbors: Sequence[int],
    *,
    prefer_below: bool = False,
) -> float:
    """Choose an unobstructed outward angle (in radians) for an external label.

    Args:
        u (int): Target node index.
        pos (Mapping[int, tuple[float, float]]): Node coordinate map.
        neighbors (Sequence[int]): Indices of nodes bonded to `u`.
        prefer_below (bool, optional): Prioritize `-90` degrees over `+90`
            degrees (used for lower fork prongs and `A_n^(1)` base spines).
            Defaults to False.

    Returns:
        float: Selected angle in radians measured from the positive x-axis.
    """
    xu, yu = pos[u]
    bond_angles = [
        math.atan2(pos[v][1] - yu, pos[v][0] - xu) for v in neighbors if v != u
    ]
    if yu < -0.15 or prefer_below:
        candidates_deg = [-90.0, 90.0, 0.0, 180.0, -45.0, 45.0, -135.0, 135.0]
    else:
        candidates_deg = [90.0, -90.0, 0.0, 180.0, 45.0, -45.0, 135.0, -135.0]

    if not bond_angles:
        return math.radians(candidates_deg[0])

    best_rad = math.radians(candidates_deg[0])
    best_clear = -1.0
    # 52-degree clearance cone rejects 45-degree diagonals adjacent to
    # cardinal 0/90/180-degree bonds while accepting >= 60-degree clearances.
    threshold = math.radians(52.0)

    for deg in candidates_deg:
        rad = math.radians(deg)
        min_diff = min(
            abs(math.atan2(math.sin(rad - b), math.cos(rad - b)))
            for b in bond_angles
        )
        if min_diff >= threshold:
            return rad
        if min_diff > best_clear:
            best_clear = min_diff
            best_rad = rad
    return best_rad


def _draw_dynkin_bond(
    ax: Any,
    p_u: tuple[float, float],
    p_v: tuple[float, float],
    c_uv: int,
    c_vu: int,
    *,
    r_node_pt: float,
    edge_color: Any,
    edge_width: float,
    is_removed: bool = False,
) -> None:
    """Render a single, double, triple, or quadruple laced Dynkin bond.

    Uses `c_uv = A[u, v] < 0` and `c_vu = A[v, u] < 0` under `RootSpace`'s
    Cartan convention `A[i, j] = 2 (alpha_i, alpha_j) / (alpha_j, alpha_j)`,
    so `|c_uv| > |c_vu|` implies root `u` is strictly longer than root `v` and
    the orientation arrow points `u -> v`. When `|c_uv| == |c_vu| >= 2` (as in
    `A_1^(1)`), opposing outward chevrons `<==>` are drawn.

    Args:
        ax (Any): Target Matplotlib `Axes`.
        p_u (tuple[float, float]): Data `(x, y)` coordinates of node `u`.
        p_v (tuple[float, float]): Data `(x, y)` coordinates of node `v`.
        c_uv (int): Off-diagonal Cartan entry `A[u, v]`.
        c_vu (int): Off-diagonal Cartan entry `A[v, u]`.
        r_node_pt (float): Node circle radius in points.
        edge_color (Any): Stroke color for active bonds.
        edge_width (float): Stroke width in points.
        is_removed (bool, optional): If True, render as a faded dashed bond
            incident to a deleted node. Defaults to False.
    """
    xu, yu = p_u
    xv, yv = p_v
    dx = xv - xu
    dy = yv - yu
    dist = math.hypot(dx, dy)
    if dist <= 1e-12:
        return

    tx = dx / dist
    ty = dy / dist
    nx = -ty
    ny = tx

    mult = max(abs(int(c_uv)), abs(int(c_vu)))
    scale = min(1.0, max(r_node_pt / 11.0, 0.45))
    if mult == 1:
        offsets_pt = [0.0]
    elif mult == 2:
        offsets_pt = [-2.2 * scale, 2.2 * scale]
    elif mult == 3:
        offsets_pt = [-3.3 * scale, 0.0, 3.3 * scale]
    else:
        offsets_pt = [
            -3.9 * scale,
            -1.3 * scale,
            1.3 * scale,
            3.9 * scale,
        ]

    stroke_col = _REMOVED_EDGE_RGBA if is_removed else edge_color
    lstyle = "--" if is_removed else "-"
    lw = (
        edge_width * 0.85
        if is_removed
        else (edge_width * 0.92 if mult >= 3 else edge_width)
    )
    fig = ax.figure

    for off_pt in offsets_pt:
        trans = ax.transData + ScaledTranslation(
            nx * off_pt / 72.0,
            ny * off_pt / 72.0,
            fig.dpi_scale_trans,
        )
        line = Line2D(
            [xu, xv],
            [yu, yv],
            color=stroke_col,
            linewidth=lw,
            linestyle=lstyle,
            solid_capstyle="butt",
            zorder=1.2 if is_removed else 1.5,
            transform=trans,
        )
        ax.add_line(line)

    if mult <= 1:
        return

    wing_len = (5.8 if mult == 2 else 6.4) * scale
    wing_hw = (4.6 if mult == 2 else 5.5) * scale

    def _add_chevron(frac: float, dir_sign: float) -> None:
        """Draw a chevron arrowhead centered at `frac` along `u -> v`.

        Args:
            frac (float): Fractional position in `(0, 1)` from `p_u` to `p_v`.
            dir_sign (float): `+1.0` to point `u -> v`, `-1.0` for `v -> u`.
        """
        px = xu + frac * dx
        py = yu + frac * dy
        dt_x = dir_sign * tx
        dt_y = dir_sign * ty
        tip = (0.48 * wing_len * dt_x, 0.48 * wing_len * dt_y)
        w1 = (
            -0.52 * wing_len * dt_x + wing_hw * nx,
            -0.52 * wing_len * dt_y + wing_hw * ny,
        )
        w2 = (
            -0.52 * wing_len * dt_x - wing_hw * nx,
            -0.52 * wing_len * dt_y - wing_hw * ny,
        )
        chev_path = Path(
            [w1, tip, w2],
            [Path.MOVETO, Path.LINETO, Path.LINETO],
        )
        patch = PathPatch(
            chev_path,
            facecolor="none",
            edgecolor=stroke_col,
            lw=edge_width * 1.05,
            capstyle="round",
            joinstyle="miter",
            zorder=2.1,
            transform=_point_offset_transform(ax, px, py),
        )
        ax.add_patch(patch)

    if abs(int(c_uv)) > abs(int(c_vu)):
        _add_chevron(0.5, 1.0)
    elif abs(int(c_vu)) > abs(int(c_uv)):
        _add_chevron(0.5, -1.0)
    else:
        _add_chevron(0.35, -1.0)
        _add_chevron(0.65, 1.0)


def _resolve_dynkin_node_colors(
    n_nodes: int,
    textbook_indices: Sequence[int],
    is_affine_flags: Sequence[bool],
    is_u1_flags: Sequence[bool],
    ext_values: Sequence[int | None],
    *,
    node_color: Any,
    affine_color: Any,
    nonzero_color: Any,
    highlight_nonzero: bool,
    alpha_val: float | None,
) -> list[tuple[float, float, float, float]]:
    """Resolve RGBA fill colors for every rendered Dynkin diagram node.

    Args:
        n_nodes (int): Total number of rendered nodes.
        textbook_indices (Sequence[int]): 1-based textbook indices (`0` for
            affine nodes) aligned with rendered node order.
        is_affine_flags (Sequence[bool]): Per-node boolean indicating affine
            extension roots.
        is_u1_flags (Sequence[bool]): Per-node boolean indicating `u(1)`
            abelian factors.
        ext_values (Sequence[int | None]): Optional integer weight value per
            node for `highlight_nonzero`.
        node_color (Any): User override (single color spec, per-node sequence,
            or `{textbook_index: color_spec}` dictionary).
        affine_color (Any): Fill color specification for affine extension
            nodes (`alpha_0`).
        nonzero_color (Any): Fill color specification for finite nodes with
            non-zero weight when `highlight_nonzero=True`.
        highlight_nonzero (bool): Whether to highlight non-zero weight nodes.
        alpha_val (float | None): Optional global alpha override.

    Returns:
        list[tuple[float, float, float, float]]: Per-node RGBA tuples.

    Raises:
        ValueError: If a sequence `node_color` length mismatches `n_nodes`.
    """
    aff_rgba = (
        _parse_color_spec(affine_color)[0]
        if affine_color is not None
        else _DEFAULT_AFFINE_RGBA
    )
    nz_rgba = (
        _parse_color_spec(nonzero_color)[0]
        if nonzero_color is not None
        else _DEFAULT_MPL_USU_RGBA
    )
    base_rgba = _DEFAULT_MPL_USU_RGBA

    single_override: tuple[float, float, float, float] | None = None
    seq_override: list[tuple[float, float, float, float]] | None = None
    dict_override: dict[Any, tuple[float, float, float, float]] = {}

    if node_color is not None:
        if isinstance(node_color, Mapping):
            for k, v in node_color.items():
                dict_override[k] = _parse_color_spec(v)[0]
        elif isinstance(node_color, str) or _is_numeric_color_seq(node_color):
            single_override = _parse_color_spec(node_color)[0]
        elif isinstance(node_color, Sequence):
            if len(node_color) != n_nodes:
                raise ValueError(
                    f"Sequence node_color length ({len(node_color)}) must "
                    f"match number of Dynkin nodes ({n_nodes})."
                )
            seq_override = [_parse_color_spec(c)[0] for c in node_color]
        else:
            single_override = _parse_color_spec(node_color)[0]

    colors: list[tuple[float, float, float, float]] = []
    for i in range(n_nodes):
        tb_idx = textbook_indices[i]
        if seq_override is not None:
            rgba = seq_override[i]
        elif tb_idx in dict_override:
            rgba = dict_override[tb_idx]
        elif is_affine_flags[i] and "affine" in dict_override:
            rgba = dict_override["affine"]
        elif is_affine_flags[i]:
            rgba = aff_rgba
        elif single_override is not None:
            rgba = single_override
        elif is_u1_flags[i]:
            rgba = _DEFAULT_U1_RGBA
        elif (
            highlight_nonzero
            and ext_values[i] is not None
            and ext_values[i] != 0
        ):
            rgba = nz_rgba
        else:
            rgba = base_rgba
        colors.append(_apply_alpha_override(rgba, alpha_val))
    return colors


def plot_dynkin(
    algebra: Any,
    ax: Any = None,
    *,
    affine: bool = False,
    twist: int | None = None,
    slansky: bool | None = None,
    show_indices: bool = False,
    marks: bool | str = False,
    show_marks: bool = False,
    comarks: bool = False,
    weights: Sequence[int] | None = None,
    removed_nodes: int | Sequence[int] | None = None,
    highlight_nonzero: bool = False,
    show_legend: bool | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    node_size: int | float = 620,
    font_size: int = 10,
    edge_color: Any = "black",
    edge_width: float = 1.6,
    node_color: Any = None,
    affine_color: Any = "#f4a582",
    nonzero_color: Any = "#b8e186",
    node_alpha: float | None = None,
) -> Figure | None:
    """Plot the finite, untwisted affine, or twisted affine Dynkin diagram.

    Renders classical (`A_n`, `B_n`, `C_n`, `D_n`), exceptional (`E_6`, `E_7`,
    `E_8`, `F_4`, `G_2`), and direct-sum (`"A2 + A1 + U1"`) Lie algebras as
    well as untwisted (`g^(1)`) and twisted (`A_{2k}^(2)`, `A_{2k-1}^(2)`,
    `D_{k+1}^(2)`, `E_6^(2)`, `D_4^(3)`) affine Kac--Moody extensions in
    Bourbaki (`slansky=False`) or Slansky (`slansky=True`) conventions.
    Bond multiplicities `m_{ij} = max(|A_{ij}|, |A_{ji}|)` (including quadruple
    bonds on `A_2^(2)`) and long-to-short root arrows (`i -> j` whenever
    `|A_{ij}| > |A_{ji}|`, plus `<==>` on `A_1^(1)`) are derived directly from
    the Cartan matrix. When enabled, 1-based textbook node indices (`0` for
    `alpha_0`, `1..m` for `alpha_1..alpha_m`) appear inside the node circles,
    while Kac marks `a_i`, dual comarks `a_i^v`, highest-weight Dynkin labels,
    `NilpotentOrbit` characteristics, or `KacAutomorphism` tuples appear
    outside the circles.

    Args:
        algebra (Any): Lie algebra identifier (`"A5"`, `"E6"`, `"G2^(1)"`,
            `"A4^(2)"`, `"D4^(3)"`, `"SO(10)"`, `"A2 + A1 + U1"`), `RootSpace`,
            `Representation`, `HighestWeight`, `NilpotentOrbit`, or
            `KacAutomorphism`.
        ax (Any, optional): Target Matplotlib `Axes`. When `None`, creates a
            new figure and axes. Defaults to None.
        affine (bool, optional): If True, render the affine extension `g^(k)`
            with the affine node `0` highlighted in `affine_color`.
            Automatically enabled when `algebra` carries a `"^(k)"` suffix, is
            a `KacAutomorphism`, or `twist > 1` is passed. Defaults to False.
        twist (int | None, optional): Affine Kac--Moody twist order `1`, `2`,
            or `3`. When `None`, defaults to `1` unless inferred from a
            `"^(k)"` suffix or `KacAutomorphism`. Defaults to None.
        slansky (bool | None, optional): If True, use the Slansky numbering
            convention (`E_6`, `E_7`, `E_8`, `G_2`); if False, use Bourbaki.
            When `None`, inherits the convention of `algebra` if it is a
            `RootSpace`, `Representation`, `HighestWeight`, or
            `KacAutomorphism`, else defaults to False. Defaults to None.
        show_indices (bool, optional): If True, draw 1-based textbook simple
            root indices (`0` for `alpha_0`, `1..m` for `alpha_1..alpha_m`)
            inside the node circles. Defaults to False.
        marks (bool | str, optional): External affine mark annotation mode:
            `True` or `"marks"` displays Kac marks `a_i` (`a_0 = 1`);
            `"comarks"` or `"dual"` displays dual Kac comarks `a_i^v`; `False`
            hides marks. Defaults to False.
        show_marks (bool, optional): Convenience alias setting `marks="marks"`
            when True. Defaults to False.
        comarks (bool, optional): Convenience alias setting `marks="comarks"`
            when True. Defaults to False.
        weights (Sequence[int] | None, optional): Explicit per-node integer
            labels (e.g. highest-weight Dynkin coordinates, orbit
            characteristics, or Kac labels) placed outside the node circles.
            Defaults to None.
        removed_nodes (int | Sequence[int] | None, optional): 1-based textbook
            node index or sequence of indices (`0` for the affine node) to
            cross out with dashed incident edges for Borel-de Siebenthal
            regular subalgebra diagrams. Defaults to None.
        highlight_nonzero (bool, optional): If True, fill finite nodes carrying
            non-zero `weights` with `nonzero_color`. Defaults to False.
        show_legend (bool | None, optional): Display a node-color legend when
            True. Defaults to None (hidden on single-panel diagrams unless
            explicitly set to True).
        title (str | None, optional): Optional axes title. Defaults to None.
        figsize (tuple[float, float] | None, optional): Figure `(width,
            height)` in inches when `ax` is None. Scales automatically with
            diagram span when `None`. Defaults to None.
        filename (str | None, optional): Output path (PNG, PDF, SVG) to save
            the rendered figure. Defaults to None.
        save_to (str | None, optional): Alias for `filename`. Defaults to None.
        dpi (int, optional): Resolution in dots per inch when saving. Defaults
            to 300.
        show (bool, optional): Call `plt.show()` when `ax` is None. Defaults to
            True.
        return_fig (bool, optional): Return the `Figure` instance if True, else
            `None`. Defaults to False.
        node_size (int | float, optional): Node circle marker area in `pt^2`.
            Defaults to 620.
        font_size (int, optional): Base font size in points for inside node
            indices and external annotations. Defaults to 10.
        edge_color (Any, optional): Stroke color for bonds and chevrons.
            Defaults to `"black"`.
        edge_width (float, optional): Stroke width in points for bonds.
            Defaults to 1.6.
        node_color (Any, optional): Custom fill color override for finite nodes
            (single color spec, per-node sequence, or `{1_based_idx: color}`
            dictionary). Defaults to None (`#a5dff3`).
        affine_color (Any, optional): Fill color specification for the affine
            extension node `0`. Defaults to `"#f4a582"`.
        nonzero_color (Any, optional): Fill color for non-zero weight nodes
            when `highlight_nonzero=True`. Defaults to `"#b8e186"`.
        node_alpha (float | None, optional): Optional fill opacity override in
            `[0.0, 1.0]`. Defaults to None.

    Returns:
        Figure | None: Matplotlib `Figure` when `return_fig=True`, else `None`.

    Raises:
        ValueError: If `weights` length does not match the diagram node count,
            if `removed_nodes` contains an out-of-range textbook node index, if
            `affine=True` is requested on an algebra with `u(1)` factors, or if
            `twist` is unsupported for the target algebra.
    """
    if filename is None and save_to is not None:
        filename = save_to

    alpha_val = _validate_node_alpha(node_alpha)
    marks_mode = _normalize_marks_mode(marks, show_marks, comarks)
    edge_hex = mcolors.to_hex(_parse_color_spec(edge_color)[0], keep_alpha=True)

    (
        canon_alg,
        is_affine,
        eff_twist,
        use_slansky,
        eff_weights,
        _,
    ) = _resolve_dynkin_input(
        algebra,
        affine=affine,
        twist=twist,
        slansky=slansky,
        weights=weights,
    )
    comps = [
        c.strip()
        for c in canon_alg.split("+")
        if c.strip() and c.strip() != "A0"
    ]
    if not comps:
        raise ValueError(
            "Trivial rank-0 algebra 'A0' has no Dynkin nodes to plot."
        )
    if is_affine and eff_twist != 1 and len(comps) != 1:
        raise ValueError(
            "Twisted affine Dynkin diagrams (twist > 1) are defined only for "
            "simple Lie algebras."
        )

    removed_set: set[int] = set()
    if removed_nodes is not None:
        if isinstance(removed_nodes, int):
            removed_set.add(int(removed_nodes))
        else:
            removed_set.update(int(x) for x in removed_nodes)

    global_pos: dict[int, tuple[float, float]] = {}
    bonds: list[tuple[int, int, int, int]] = []
    textbook_indices: list[int] = []
    is_affine_flags: list[bool] = []
    is_u1_flags: list[bool] = []
    prefer_below_flags: list[bool] = []
    mark_labels: list[str | None] = []

    x_cursor = 0.0
    g_offset = 0
    finite_counter = 0

    for comp in comps:
        comp_pos = _simple_dynkin_coordinates(
            comp,
            affine=is_affine,
            twist=eff_twist,
            slansky=use_slansky,
        )
        n_comp_nodes = len(comp_pos)
        xs_c = [xy[0] for xy in comp_pos.values()]
        min_xc = min(xs_c)
        max_xc = max(xs_c)
        shift_x = x_cursor - min_xc

        if comp == "U1":
            mat = np.zeros((1, 1), dtype=int)
        else:
            rs_c = RootSpace(comp, slansky=use_slansky)
            mat = (
                rs_c.affine_cartan_matrix(twist=eff_twist)
                if is_affine
                else rs_c.cartan_matrix
            )

        comp_marks: tuple[int, ...] | None = None
        if marks_mode is not None:
            if comp in ("U1", "D2"):
                raise ValueError(
                    f"Kac marks are not defined for non-simple component "
                    f"{comp!r}."
                )
            comp_marks = kac_marks(
                comp,
                twist=eff_twist,
                dual=(marks_mode == "comarks"),
                include_affine=is_affine,
                slansky=use_slansky,
            )

        is_an_cycle = (
            is_affine
            and eff_twist == 1
            and comp.startswith("A")
            and rank_of(comp) >= 2
        )

        for local_i in range(n_comp_nodes):
            lx, ly = comp_pos[local_i]
            gid = g_offset + local_i
            global_pos[gid] = (lx + shift_x, ly)

            if is_affine and local_i == 0:
                tb_idx = 0
                is_aff = True
            else:
                if len(comps) == 1 or is_affine:
                    tb_idx = local_i if is_affine else (local_i + 1)
                else:
                    finite_counter += 1
                    tb_idx = finite_counter
                is_aff = False

            textbook_indices.append(tb_idx)
            is_affine_flags.append(is_aff)
            is_u1_flags.append(comp == "U1")
            prefer_below_flags.append(is_an_cycle and local_i > 0)
            if comp_marks is not None:
                mark_labels.append(str(comp_marks[local_i]))
            else:
                mark_labels.append(None)

        for u_loc in range(n_comp_nodes):
            for v_loc in range(u_loc + 1, n_comp_nodes):
                c_uv = int(mat[u_loc, v_loc])
                c_vu = int(mat[v_loc, u_loc])
                if c_uv < 0 or c_vu < 0:
                    bonds.append(
                        (
                            g_offset + u_loc,
                            g_offset + v_loc,
                            c_uv,
                            c_vu,
                        )
                    )

        g_offset += n_comp_nodes
        x_cursor += (max_xc - min_xc) + 1.5

    total_nodes = g_offset
    total_finite = sum(1 for f in is_affine_flags if not f)

    if removed_set:
        unknown_removed = sorted(removed_set - set(textbook_indices))
        if unknown_removed:
            valid_indices = sorted(set(textbook_indices))
            raise ValueError(
                f"removed_nodes {unknown_removed} out of range for valid "
                f"textbook node indices {valid_indices}."
            )

    ext_texts: list[str | None] = [None] * total_nodes
    ext_numeric: list[int | None] = [None] * total_nodes

    if eff_weights is not None:
        if len(eff_weights) == total_nodes:
            for i, val in enumerate(eff_weights):
                ext_numeric[i] = int(val)
                ext_texts[i] = str(int(val))
        elif is_affine and len(eff_weights) == total_finite:
            w_iter = iter(eff_weights)
            for i in range(total_nodes):
                if not is_affine_flags[i]:
                    val = int(next(w_iter))
                    ext_numeric[i] = val
                    ext_texts[i] = str(val)
        else:
            raise ValueError(
                f"weights length ({len(eff_weights)}) must match node count "
                f"({total_nodes}) or finite rank ({total_finite})."
            )

    for i in range(total_nodes):
        m_lbl = mark_labels[i]
        w_lbl = ext_texts[i]
        if m_lbl is not None and w_lbl is not None:
            ext_texts[i] = f"{m_lbl} [{w_lbl}]"
        elif m_lbl is not None:
            ext_texts[i] = m_lbl
        elif w_lbl is None and is_u1_flags[i]:
            ext_texts[i] = "u(1)"

    colors = _resolve_dynkin_node_colors(
        total_nodes,
        textbook_indices,
        is_affine_flags,
        is_u1_flags,
        ext_numeric,
        node_color=node_color,
        affine_color=affine_color,
        nonzero_color=nonzero_color,
        highlight_nonzero=highlight_nonzero,
        alpha_val=alpha_val,
    )

    all_x = [global_pos[i][0] for i in range(total_nodes)]
    all_y = [global_pos[i][1] for i in range(total_nodes)]
    span_x = max(all_x) - min(all_x)
    span_y = max(all_y) - min(all_y)

    created_fig = ax is None
    if created_fig:
        if figsize is None:
            auto_w = max(3.4, min(11.5, 1.05 * span_x + 2.1))
            auto_h = max(2.2, min(6.5, 1.05 * span_y + 1.8))
            figsize = (auto_w, auto_h)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    try:
        _render_dynkin_axes(
            fig=fig,
            ax=ax,
            total_nodes=total_nodes,
            global_pos=global_pos,
            bonds=bonds,
            textbook_indices=textbook_indices,
            removed_set=removed_set,
            colors=colors,
            prefer_below_flags=prefer_below_flags,
            ext_texts=ext_texts,
            all_x=all_x,
            all_y=all_y,
            is_affine=is_affine,
            show_indices=show_indices,
            show_legend=show_legend,
            title=title,
            filename=filename,
            dpi=dpi,
            node_size=node_size,
            font_size=font_size,
            edge_hex=edge_hex,
            edge_width=edge_width,
            affine_color=affine_color,
        )
        if created_fig and show:
            _safe_plt_show(fig)
        elif created_fig:
            plt.close(fig)
    except BaseException:
        if created_fig:
            plt.close(fig)
        raise
    return fig if return_fig else None


def _render_dynkin_axes(
    *,
    fig: Figure,
    ax: Any,
    total_nodes: int,
    global_pos: dict[int, tuple[float, float]],
    bonds: list[tuple[int, int, int, int]],
    textbook_indices: list[int],
    removed_set: set[int],
    colors: list[Any],
    prefer_below_flags: list[bool],
    ext_texts: list[str | None],
    all_x: list[float],
    all_y: list[float],
    is_affine: bool,
    show_indices: bool,
    show_legend: bool | None,
    title: str | None,
    filename: str | None,
    dpi: int,
    node_size: int | float,
    font_size: int,
    edge_hex: str,
    edge_width: float,
    affine_color: Any,
) -> None:
    """Render prepared Dynkin diagram geometry onto `ax` and optionally save.

    Args:
        fig (Figure): Parent Matplotlib figure.
        ax (Any): Target Matplotlib axes.
        total_nodes (int): Total node count across components.
        global_pos (dict[int, tuple[float, float]]): Node coordinates.
        bonds (list[tuple[int, int, int, int]]): Directed Cartan bond entries.
        textbook_indices (list[int]): 1-based (or 0-based affine) node labels.
        removed_set (set[int]): Deleted textbook node indices.
        colors (list[Any]): Per-node RGBA fill colors.
        prefer_below_flags (list[bool]): Below-node label placement hints.
        ext_texts (list[str | None]): External node annotations.
        all_x (list[float]): X coordinates of all nodes.
        all_y (list[float]): Y coordinates of all nodes.
        is_affine (bool): Whether affine extension roots are rendered.
        show_indices (bool): Whether to draw node indices inside circles.
        show_legend (bool | None): Legend visibility flag.
        title (str | None): Optional axes title.
        filename (str | None): Optional output image path.
        dpi (int): Save resolution in dots per inch.
        node_size (int | float): Node scatter area in `pt^2`.
        font_size (int): Base font size in points.
        edge_hex (str): Hex bond stroke color.
        edge_width (float): Bond stroke width in points.
        affine_color (Any): Affine node fill color specification.
    """
    r_node_pt = max(0.5 * math.sqrt(max(float(node_size), 16.0)), 3.0)
    adj_map: dict[int, list[int]] = {i: [] for i in range(total_nodes)}
    for u, v, _, _ in bonds:
        adj_map[u].append(v)
        adj_map[v].append(u)

    for u, v, c_uv, c_vu in bonds:
        bond_removed = (
            textbook_indices[u] in removed_set
            or textbook_indices[v] in removed_set
        )
        _draw_dynkin_bond(
            ax,
            global_pos[u],
            global_pos[v],
            c_uv,
            c_vu,
            r_node_pt=r_node_pt,
            edge_color=edge_hex,
            edge_width=edge_width,
            is_removed=bond_removed,
        )

    active_ids = [
        i for i in range(total_nodes) if textbook_indices[i] not in removed_set
    ]
    deleted_ids = [
        i for i in range(total_nodes) if textbook_indices[i] in removed_set
    ]

    if active_ids:
        act_x = [global_pos[i][0] for i in active_ids]
        act_y = [global_pos[i][1] for i in active_ids]
        act_cols = [colors[i] for i in active_ids]
        if any(c[3] < 1.0 for c in act_cols):
            ax.scatter(
                act_x,
                act_y,
                s=node_size,
                c="white",
                marker="o",
                edgecolors="none",
                linewidths=0.0,
                zorder=2.8,
            )
        ax.scatter(
            act_x,
            act_y,
            s=node_size,
            c=act_cols,
            marker="o",
            edgecolors=[_OPAQUE_BLACK_RGBA] * len(active_ids),
            linewidths=0.85,
            zorder=3.0,
        )

    if deleted_ids:
        del_x = [global_pos[i][0] for i in deleted_ids]
        del_y = [global_pos[i][1] for i in deleted_ids]
        ax.scatter(
            del_x,
            del_y,
            s=node_size,
            c=[_REMOVED_FILL_RGBA] * len(deleted_ids),
            marker="o",
            edgecolors=[_REMOVED_EDGE_RGBA] * len(deleted_ids),
            linewidths=0.9,
            zorder=3.0,
        )
        cr = 0.72 * r_node_pt
        cross_path = Path(
            [(-cr, -cr), (cr, cr), (-cr, cr), (cr, -cr)],
            [Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO],
        )
        for i in deleted_ids:
            px, py = global_pos[i]
            ax.add_patch(
                PathPatch(
                    cross_path,
                    facecolor="none",
                    edgecolor="#b91c1c",
                    lw=1.35,
                    capstyle="round",
                    zorder=4.3,
                    transform=_point_offset_transform(ax, px, py),
                )
            )

    if show_indices:
        for i in range(total_nodes):
            px, py = global_pos[i]
            is_del = textbook_indices[i] in removed_set
            ax.text(
                px,
                py,
                str(textbook_indices[i]),
                ha="center",
                va="center",
                fontsize=font_size,
                color="#6b7280" if is_del else "black",
                zorder=4.0,
            )

    has_ext = any(t is not None for t in ext_texts)
    ext_fs = max(font_size - 1, 7)
    ext_pad_dirs = {
        "top": False,
        "bottom": False,
        "left": False,
        "right": False,
    }

    for i, txt in enumerate(ext_texts):
        if txt is None:
            continue
        ang = _choose_external_label_angle(
            i,
            global_pos,
            adj_map[i],
            prefer_below=prefer_below_flags[i],
        )
        dist_pt = r_node_pt + 0.58 * ext_fs + 4.5
        dx_pt = dist_pt * math.cos(ang)
        dy_pt = dist_pt * math.sin(ang)
        if dy_pt > 2.0:
            ext_pad_dirs["top"] = True
        if dy_pt < -2.0:
            ext_pad_dirs["bottom"] = True
        if dx_pt > 2.0:
            ext_pad_dirs["right"] = True
        if dx_pt < -2.0:
            ext_pad_dirs["left"] = True
        px, py = global_pos[i]
        ax.annotate(
            txt,
            xy=(px, py),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=ext_fs,
            fontweight="bold",
            color="#1f2937",
            zorder=4.2,
        )

    pad_base = 0.62
    pad_ext = 0.34 if has_ext else 0.0
    ax.set_xlim(
        min(all_x) - pad_base - (pad_ext if ext_pad_dirs["left"] else 0.0),
        max(all_x) + pad_base + (pad_ext if ext_pad_dirs["right"] else 0.0),
    )
    ax.set_ylim(
        min(all_y) - pad_base - (pad_ext if ext_pad_dirs["bottom"] else 0.0),
        max(all_y) + pad_base + (pad_ext if ext_pad_dirs["top"] else 0.0),
    )
    ax.set_aspect("equal")
    ax.axis("off")

    if show_legend is True:
        leg_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                label="Simple root (1..r)",
                markerfacecolor=_DEFAULT_MPL_USU_RGBA,
                markeredgecolor=_OPAQUE_BLACK_RGBA,
                markeredgewidth=0.85,
                markersize=8.0,
            )
        ]
        if is_affine:
            leg_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    label="Affine root (0)",
                    markerfacecolor=_parse_color_spec(affine_color)[0]
                    if affine_color is not None
                    else _DEFAULT_AFFINE_RGBA,
                    markeredgecolor=_OPAQUE_BLACK_RGBA,
                    markeredgewidth=0.85,
                    markersize=8.0,
                )
            )
        ax.legend(
            handles=leg_handles,
            loc="lower center",
            ncol=len(leg_handles),
            frameon=True,
            fontsize=max(font_size - 1, 8),
            bbox_to_anchor=(0.5, -0.06),
        )

    if title is not None:
        ax.set_title(title, fontsize=font_size + 1, pad=6)
    if filename is not None:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")


def plot_dynkins(
    algebras: Iterable[Any] | Mapping[str, Any],
    *,
    titles: Sequence[str | None] | None = None,
    cols: int | None = None,
    affine: bool | Sequence[bool] = False,
    twist: int | None | Sequence[int | None] = None,
    slansky: bool | None | Sequence[bool | None] = None,
    show_indices: bool | Sequence[bool] = False,
    marks: bool | str | Sequence[bool | str] = False,
    show_marks: bool = False,
    comarks: bool = False,
    weights: Sequence[Sequence[int] | None] | None = None,
    removed_nodes: Sequence[int | Sequence[int] | None] | None = None,
    highlight_nonzero: bool = False,
    show_legend: bool | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    node_size: int | float = 420,
    font_size: int = 9,
    edge_color: Any = "black",
    edge_width: float = 1.5,
    node_color: Any = None,
    affine_color: Any = "#f4a582",
    nonzero_color: Any = "#b8e186",
    node_alpha: float | None = None,
) -> Figure | None:
    """Plot a multi-panel subplot grid of finite or affine Dynkin diagrams.

    Arranges a sequence or `{panel_title: spec}` mapping of algebra strings
    (including `"^(1)"`, `"^(2)"`, `"^(3)"` affine suffixes), `RootSpace`
    instances, `Representation` or `HighestWeight` instances, `NilpotentOrbit`
    instances, or `KacAutomorphism` instances into a `rows x cols` grid.
    Supports uniform or per-panel `affine`, `twist`, `slansky`, `show_indices`,
    `marks`, `weights`, and `removed_nodes` settings.

    Args:
        algebras (Iterable[Any] | Mapping[str, Any]): Ordered collection of
            Dynkin diagram targets or `{panel_title: target}` mapping.
        titles (Sequence[str | None] | None, optional): Explicit per-panel
            subplot titles overriding mapping keys or automatic labels.
            Defaults to None.
        cols (int | None, optional): Number of grid columns. When `None`,
            chooses `len(algebras)` for `1..3` panels, `2` for `4` panels, and
            `3` for `5` or more panels. Defaults to None.
        affine (bool | Sequence[bool], optional): Uniform boolean or per-panel
            sequence controlling affine extensions `g^(k)`. Defaults to False.
        twist (int | None | Sequence[int | None], optional): Uniform twist
            (`1`, `2`, `3`, or `None`) or per-panel sequence selecting
            untwisted vs. twisted affine extensions. Defaults to None.
        slansky (bool | None | Sequence[bool | None], optional): Uniform flag
            or per-panel sequence selecting Slansky (`True`) vs. Bourbaki
            (`False`) root numbering. Defaults to None.
        show_indices (bool | Sequence[bool], optional): Uniform boolean or
            per-panel sequence toggling 1-based node indices inside circles.
            Defaults to False.
        marks (bool | str | Sequence[bool | str], optional): Uniform or
            per-panel Kac mark mode (`False`, `True` / `"marks"`, or
            `"comarks"`). Defaults to False.
        show_marks (bool, optional): Convenience alias setting `marks=True`
            when `marks` is False. Defaults to False.
        comarks (bool, optional): Convenience alias setting `marks="comarks"`
            when True. Defaults to False.
        weights (Sequence[Sequence[int] | None] | None, optional): Optional
            per-panel weight tuples placed outside the node circles. Defaults
            to None.
        removed_nodes (Sequence[int | Sequence[int] | None] | None, optional):
            Optional per-panel deleted node specification. Defaults to None.
        highlight_nonzero (bool, optional): Highlight finite nodes with
            non-zero weights. Defaults to False.
        show_legend (bool | None, optional): Attach a shared figure legend
            distinguishing finite simple roots from affine extension roots.
            When `None`, enables automatically whenever any panel is affine.
            Defaults to None.
        title (str | None, optional): Figure-level super-title. Defaults to
            None.
        figsize (tuple[float, float] | None, optional): Overall figure size
            `(width, height)` in inches. Scales automatically with grid shape
            when `None`. Defaults to None.
        filename (str | None, optional): Output path to save the grid figure.
            Defaults to None.
        save_to (str | None, optional): Alias for `filename`. Defaults to None.
        dpi (int, optional): Save resolution in dots per inch. Defaults to 300.
        show (bool, optional): Call `plt.show()` after rendering. Defaults to
            True.
        return_fig (bool, optional): Return the `Figure` if True, else `None`.
            Defaults to False.
        node_size (int | float, optional): Node marker area in `pt^2`.
            Defaults to 420.
        font_size (int, optional): Base font size in points. Defaults to 9.
        edge_color (Any, optional): Stroke color for bonds. Defaults to
            `"black"`.
        edge_width (float, optional): Stroke width in points. Defaults to 1.5.
        node_color (Any, optional): Custom fill color override for finite
            nodes. Defaults to None.
        affine_color (Any, optional): Fill color for affine nodes (`0`).
            Defaults to `"#f4a582"`.
        nonzero_color (Any, optional): Fill color for non-zero weight nodes.
            Defaults to `"#b8e186"`.
        node_alpha (float | None, optional): Optional fill opacity override in
            `[0.0, 1.0]`. Defaults to None.

    Returns:
        Figure | None: Matplotlib `Figure` when `return_fig=True`, else `None`.

    Raises:
        ValueError: If `cols <= 0` or any per-panel sequence length mismatches
            the number of panels.
    """
    if filename is None and save_to is not None:
        filename = save_to

    if isinstance(algebras, Mapping):
        raw_titles: list[str | None] = [str(k) for k in algebras]
        items = list(algebras.values())
    elif isinstance(algebras, str):
        raw_titles = [None]
        items = [algebras]
    else:
        items = list(algebras)
        raw_titles = [None] * len(items)

    n_panels = len(items)
    if titles is not None:
        if len(titles) != n_panels:
            raise ValueError(
                f"titles length ({len(titles)}) must match number of panels "
                f"({n_panels})."
            )
        panel_titles = list(titles)
    else:
        panel_titles = raw_titles

    def _broadcast(val: Any, name: str, allow_str: bool = False) -> list[Any]:
        """Broadcast a scalar or per-panel sequence across `n_panels`.

        Args:
            val (Any): Scalar or sequence argument.
            name (str): Parameter name for error diagnostics.
            allow_str (bool, optional): Treat `str` as a scalar value.
                Defaults to False.

        Returns:
            list[Any]: Per-panel list of length `n_panels`.

        Raises:
            ValueError: If `val` is a sequence whose length differs from
                `n_panels`.
        """
        if isinstance(val, Sequence) and not (
            allow_str and isinstance(val, str)
        ):
            if len(val) != n_panels:
                raise ValueError(
                    f"{name} length ({len(val)}) must match number of panels "
                    f"({n_panels})."
                )
            return list(val)
        return [val] * n_panels

    aff_list = _broadcast(affine, "affine")
    tw_list = _broadcast(twist, "twist")
    sl_list = _broadcast(slansky, "slansky")
    idx_list = _broadcast(show_indices, "show_indices")
    marks_list = _broadcast(marks, "marks", allow_str=True)
    w_list = list(weights) if weights is not None else [None] * n_panels
    if len(w_list) != n_panels:
        raise ValueError(
            f"weights length ({len(w_list)}) must match number of panels "
            f"({n_panels})."
        )
    rem_list = (
        list(removed_nodes) if removed_nodes is not None else [None] * n_panels
    )
    if len(rem_list) != n_panels:
        raise ValueError(
            f"removed_nodes length ({len(rem_list)}) must match number of "
            f"panels ({n_panels})."
        )

    if n_panels == 0:
        fig, ax = plt.subplots(figsize=figsize or (5.0, 3.0))
        try:
            ax.axis("off")
            if title is not None:
                fig.suptitle(title)
            if filename is not None:
                fig.savefig(filename, dpi=dpi, bbox_inches="tight")
            if show:
                _safe_plt_show(fig)
            else:
                plt.close(fig)
        except BaseException:
            plt.close(fig)
            raise
        return fig if return_fig else None

    if cols is None:
        n_cols = n_panels if n_panels <= 3 else (2 if n_panels == 4 else 3)
    else:
        if cols <= 0:
            raise ValueError(f"cols must be positive, got {cols}.")
        n_cols = min(cols, n_panels)
    n_rows = math.ceil(n_panels / n_cols)

    if figsize is None:
        figsize = (4.1 * n_cols, 2.55 * n_rows + (0.45 if title else 0.15))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    try:
        _render_dynkins_grid(
            fig=fig,
            axes=axes,
            n_rows=n_rows,
            n_cols=n_cols,
            n_panels=n_panels,
            items=items,
            panel_titles=panel_titles,
            aff_list=aff_list,
            tw_list=tw_list,
            sl_list=sl_list,
            idx_list=idx_list,
            marks_list=marks_list,
            show_marks=show_marks,
            comarks=comarks,
            w_list=w_list,
            rem_list=rem_list,
            highlight_nonzero=highlight_nonzero,
            show_legend=show_legend,
            title=title,
            filename=filename,
            dpi=dpi,
            node_size=node_size,
            font_size=font_size,
            edge_color=edge_color,
            edge_width=edge_width,
            node_color=node_color,
            affine_color=affine_color,
            nonzero_color=nonzero_color,
            node_alpha=node_alpha,
        )
        if show:
            _safe_plt_show(fig)
        else:
            plt.close(fig)
    except BaseException:
        plt.close(fig)
        raise
    return fig if return_fig else None


def _render_dynkins_grid(
    *,
    fig: Figure,
    axes: Any,
    n_rows: int,
    n_cols: int,
    n_panels: int,
    items: list[Any],
    panel_titles: list[str | None],
    aff_list: list[Any],
    tw_list: list[Any],
    sl_list: list[Any],
    idx_list: list[Any],
    marks_list: list[Any],
    show_marks: bool,
    comarks: bool,
    w_list: list[Any],
    rem_list: list[Any],
    highlight_nonzero: bool,
    show_legend: bool | None,
    title: str | None,
    filename: str | None,
    dpi: int,
    node_size: int | float,
    font_size: int,
    edge_color: Any,
    edge_width: float,
    node_color: Any,
    affine_color: Any,
    nonzero_color: Any,
    node_alpha: float | None,
) -> None:
    """Render all panels of `plot_dynkins` onto `axes` and optionally save.

    Args:
        fig (Figure): Grid Matplotlib figure.
        axes (Any): 2D array of subplot axes.
        n_rows (int): Grid row count.
        n_cols (int): Grid column count.
        n_panels (int): Active panel count.
        items (list[Any]): Per-panel Dynkin targets.
        panel_titles (list[str | None]): Per-panel title overrides.
        aff_list (list[Any]): Per-panel `affine` flags.
        tw_list (list[Any]): Per-panel `twist` values.
        sl_list (list[Any]): Per-panel `slansky` flags.
        idx_list (list[Any]): Per-panel `show_indices` flags.
        marks_list (list[Any]): Per-panel `marks` specifications.
        show_marks (bool): Global `show_marks` alias.
        comarks (bool): Global `comarks` alias.
        w_list (list[Any]): Per-panel `weights` sequences.
        rem_list (list[Any]): Per-panel `removed_nodes` specifications.
        highlight_nonzero (bool): Non-zero weight highlighting toggle.
        show_legend (bool | None): Shared legend visibility flag.
        title (str | None): Optional figure super-title.
        filename (str | None): Optional output image path.
        dpi (int): Save resolution in dots per inch.
        node_size (int | float): Node scatter area in `pt^2`.
        font_size (int): Base font size in points.
        edge_color (Any): Bond stroke color specification.
        edge_width (float): Bond stroke width in points.
        node_color (Any): Finite node fill color specification.
        affine_color (Any): Affine node fill color specification.
        nonzero_color (Any): Non-zero weight node fill color specification.
        node_alpha (float | None): Optional fill opacity override.
    """
    flat_axes = [axes[r, c] for r in range(n_rows) for c in range(n_cols)]

    any_affine_rendered = False
    for idx, item in enumerate(items):
        ax_i = flat_axes[idx]
        c_alg, c_aff, c_tw, c_sl, _, tag = _resolve_dynkin_input(
            item,
            affine=bool(aff_list[idx]),
            twist=tw_list[idx],
            slansky=sl_list[idx],
            weights=w_list[idx],
        )
        if c_aff:
            any_affine_rendered = True
        p_title = panel_titles[idx]
        if p_title is None:
            base_lbl = f"{c_alg}^({c_tw})" if c_aff else c_alg
            if tag:
                base_lbl = f"{base_lbl} ({tag})"
            if c_sl and not (c_aff and c_tw > 1):
                base_lbl = f"{base_lbl} [Slansky]"
            p_title = base_lbl

        plot_dynkin(
            item,
            ax=ax_i,
            affine=bool(aff_list[idx]),
            twist=tw_list[idx],
            slansky=sl_list[idx],
            show_indices=bool(idx_list[idx]),
            marks=marks_list[idx],
            show_marks=show_marks,
            comarks=comarks,
            weights=w_list[idx],
            removed_nodes=rem_list[idx],
            highlight_nonzero=highlight_nonzero,
            title=p_title,
            show=False,
            return_fig=False,
            node_size=node_size,
            font_size=font_size,
            edge_color=edge_color,
            edge_width=edge_width,
            node_color=node_color,
            affine_color=affine_color,
            nonzero_color=nonzero_color,
            node_alpha=node_alpha,
        )

    for extra_ax in flat_axes[n_panels:]:
        extra_ax.axis("off")

    want_legend = (
        show_legend if show_legend is not None else any_affine_rendered
    )
    if want_legend:
        alpha_v = _validate_node_alpha(node_alpha)
        fin_col = _apply_alpha_override(
            _parse_color_spec(node_color)[0]
            if isinstance(node_color, str) or _is_numeric_color_seq(node_color)
            else _DEFAULT_MPL_USU_RGBA,
            alpha_v,
        )
        aff_col = _apply_alpha_override(
            _parse_color_spec(affine_color)[0]
            if affine_color is not None
            else _DEFAULT_AFFINE_RGBA,
            alpha_v,
        )
        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                label="Simple root (1..r)",
                markerfacecolor=fin_col,
                markeredgecolor=_OPAQUE_BLACK_RGBA,
                markeredgewidth=0.85,
                markersize=8.5,
            )
        ]
        if any_affine_rendered or show_legend is True:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    label="Affine root (0)",
                    markerfacecolor=aff_col,
                    markeredgecolor=_OPAQUE_BLACK_RGBA,
                    markeredgewidth=0.85,
                    markersize=8.5,
                )
            )
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=len(handles),
            frameon=True,
            fontsize=max(font_size, 8),
            bbox_to_anchor=(0.5, -0.01),
        )

    if title is not None:
        fig.suptitle(title, fontsize=font_size + 3, y=1.01)

    fig.tight_layout()
    if filename is not None:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")


def _euclidean_root_basis(
    rs: RootSpace,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct Euclidean simple-root and fundamental-weight basis matrices.

    Normalizes each connected semisimple component so its long roots have
    squared Euclidean length `2` (`(alpha_long, alpha_long) = 2`), while
    assigning unit norm `1` to abelian `u(1)` axes.

    Args:
        rs (RootSpace): Target `RootSpace` instance of rank `r`.

    Returns:
        tuple[np.ndarray, np.ndarray]: Pair `(b_mat, w_mat)` of `r x r` float
        arrays whose `i`-th rows are the Euclidean vectors of simple root
        `alpha_{i+1}` and fundamental weight `omega_{i+1}`, respectively.
    """
    r = rs.rank
    if r == 0:
        empty = np.zeros((0, 0), dtype=float)
        return empty, empty

    a_mat = rs.cartan_matrix.astype(float)
    g_alpha = np.zeros((r, r), dtype=float)
    w_inv_a = np.zeros((r, r), dtype=float)

    visited: set[int] = set()
    for start in range(r):
        if start in visited:
            continue
        if rs.cartan_matrix[start, start] == 0:
            visited.add(start)
            g_alpha[start, start] = 1.0
            w_inv_a[start, start] = 1.0
            continue

        comp_idx: list[int] = []
        queue = [start]
        visited.add(start)
        while queue:
            curr = queue.pop(0)
            comp_idx.append(curr)
            for nb in range(r):
                if nb not in visited and rs.cartan_matrix[curr, nb] != 0:
                    visited.add(nb)
                    queue.append(nb)
        comp_idx.sort()

        d_sub = rs.D_int[comp_idx].astype(float)
        d_max = float(np.max(d_sub))
        d_norm = d_sub / d_max
        a_sub = a_mat[np.ix_(comp_idx, comp_idx)]
        g_sub = a_sub * d_norm[np.newaxis, :]
        g_sub = 0.5 * (g_sub + g_sub.T)
        g_alpha[np.ix_(comp_idx, comp_idx)] = g_sub
        w_inv_a[np.ix_(comp_idx, comp_idx)] = np.linalg.inv(a_sub)

    b_mat = np.linalg.cholesky(g_alpha)
    w_mat = w_inv_a @ b_mat
    return b_mat, w_mat


def _coxeter_plane_axes(
    rs: RootSpace,
    b_mat: np.ndarray,
) -> np.ndarray:
    """Compute an orthonormal `r x 2` Steinberg Coxeter-plane projection basis.

    Partitions the Dynkin forest into bipartite subsets `V_+` and `V_-`, forms
    the bipartite Coxeter element `W_c = prod_{i in V_+} S_i prod_{j in V_-}
    S_j`, extracts its `exp(2 pi i / h)` eigenplane, orthonormalizes the real
    and imaginary spanning vectors, and fixes the in-plane rotation phase
    deterministically.

    Args:
        rs (RootSpace): `RootSpace` of rank `r >= 2`.
        b_mat (np.ndarray): `r x r` Euclidean simple-root row matrix.

    Returns:
        np.ndarray: Orthonormal `r x 2` projection matrix `P_2d`.
    """
    r = rs.rank
    if r == 2:
        return np.eye(2, dtype=float)

    color_part: dict[int, int] = {}
    for start in range(r):
        if start in color_part or rs.cartan_matrix[start, start] == 0:
            continue
        color_part[start] = 0
        queue = [start]
        while queue:
            u = queue.pop(0)
            for v in range(r):
                if (
                    u != v
                    and rs.cartan_matrix[u, v] < 0
                    and v not in color_part
                ):
                    color_part[v] = 1 - color_part[u]
                    queue.append(v)

    w_plus = np.eye(r, dtype=float)
    w_minus = np.eye(r, dtype=float)
    for i, parity in sorted(color_part.items()):
        bi = b_mat[i]
        norm_sq = float(np.dot(bi, bi))
        if norm_sq <= 1e-12:
            continue
        s_i = np.eye(r, dtype=float) - 2.0 * np.outer(bi, bi) / norm_sq
        if parity == 0:
            w_plus = w_plus @ s_i
        else:
            w_minus = w_minus @ s_i

    w_cox = w_plus @ w_minus

    if " + " not in rs.algebra and rs.algebra not in ("U1", "D2", "A0"):
        h_num = coxeter_number(rs.algebra)
        target_eig = complex(
            math.cos(2.0 * math.pi / h_num),
            math.sin(2.0 * math.pi / h_num),
        )
    else:
        # On composite direct sums, w_cox is block-diagonal over simple
        # factors; target 2*pi / h_max from the largest Coxeter number,
        # falling back to h_max = 2 (-1 eigenvalue) on U1 / D2 / A0 blocks.
        comps = [c.strip() for c in rs.algebra.split("+") if c.strip()]
        h_max = max(
            (coxeter_number(c) for c in comps if c not in ("U1", "D2", "A0")),
            default=2,
        )
        target_eig = complex(
            math.cos(2.0 * math.pi / h_max),
            math.sin(2.0 * math.pi / h_max),
        )

    eigvals, eigvecs = np.linalg.eig(w_cox)
    pos_im_mask = [idx for idx, ev in enumerate(eigvals) if ev.imag > 1e-7]
    candidates = pos_im_mask if pos_im_mask else list(range(len(eigvals)))
    best_idx = min(candidates, key=lambda idx: abs(eigvals[idx] - target_eig))
    z_vec = eigvecs[:, best_idx]

    u1 = np.real(z_vec).astype(float)
    u2 = np.imag(z_vec).astype(float)
    if float(np.linalg.norm(u1)) < 1e-10:
        u1 = np.zeros(r, dtype=float)
        u1[0] = 1.0
    u1 = u1 / float(np.linalg.norm(u1))

    u2 = u2 - float(np.dot(u2, u1)) * u1
    if float(np.linalg.norm(u2)) < 1e-10:
        for k in range(r):
            cand = np.zeros(r, dtype=float)
            cand[k] = 1.0
            cand = cand - float(np.dot(cand, u1)) * u1
            if float(np.linalg.norm(cand)) > 1e-8:
                u2 = cand
                break
    u2 = u2 / float(np.linalg.norm(u2))
    proj = np.column_stack([u1, u2])

    # Fix deterministic rotation phase via highest root or simple-root sum
    pos_simple = rs.get_positive_roots_simple()
    anchor_simple = (
        np.array(max(pos_simple, key=lambda v: (sum(v), v)), dtype=float)
        if pos_simple
        else np.ones(r, dtype=float)
    )
    anchor_2d = (anchor_simple @ b_mat) @ proj
    if float(np.linalg.norm(anchor_2d)) > 1e-9:
        phi = math.atan2(float(anchor_2d[1]), float(anchor_2d[0]))
        rot = np.array(
            [
                [math.cos(-phi), -math.sin(-phi)],
                [math.sin(-phi), math.cos(-phi)],
            ],
            dtype=float,
        )
        proj = proj @ rot

    # Ensure deterministic reflection orientation via first simple root
    b0_2d = b_mat[0] @ proj
    if abs(float(b0_2d[1])) > 1e-9 and float(b0_2d[1]) < 0.0:
        proj[:, 1] = -proj[:, 1]
    return proj


def plot_roots(
    algebra: str | RootSpace,
    ax: Any = None,
    *,
    slansky: bool | None = None,
    show_simple: bool = True,
    show_highest: bool = True,
    show_fundamental_weights: bool = False,
    show_chamber: bool | None = None,
    show_shells: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    node_size: int | float = 95,
    font_size: int = 10,
) -> Figure | None:
    """Plot the root system of a Lie algebra in 2D Euclidean or Coxeter space.

    For rank-2 algebras (`A_2`, `B_2`, `C_2`, `D_2`, `G_2`), embeds the root
    system `Phi = Phi^+ union Phi^-` isometrically in `R^2` with exact
    Cartan-Killing root lengths and angles, drawing root vectors from the
    origin alongside optional simple-root highlights, the highest root `theta`,
    fundamental weights `omega_1, omega_2`, and the shaded dominant Weyl
    chamber. For rank `r >= 3` (`A_n`, `B_n`, `C_n`, `D_n`, `E_6`, `E_7`,
    `E_8`, `F_4`), projects all `|Phi|` roots onto Steinberg's 2D bipartite
    Coxeter eigenplane exhibiting `h`-fold rotational symmetry.

    Args:
        algebra (str | RootSpace): Lie algebra identifier (`"A2"`, `"G2"`,
            `"F4"`, `"E6"`, `"E8"`) or `RootSpace` instance.
        ax (Any, optional): Target Matplotlib `Axes`. Defaults to None.
        slansky (bool | None, optional): Numbering convention for simple roots
            `alpha_1..alpha_r`. Inherits `algebra.slansky` when `None`.
            Defaults to None.
        show_simple (bool, optional): Highlight and label the simple roots
            `alpha_i`. Defaults to True.
        show_highest (bool, optional): Highlight the highest root `theta` on
            simple Lie algebras. Defaults to True.
        show_fundamental_weights (bool, optional): Draw fundamental weight
            vectors `omega_1, omega_2` on rank-2 plots. Defaults to False.
        show_chamber (bool | None, optional): Shade the fundamental Weyl
            chamber on rank-2 plots. Defaults to `True` when `rank == 2`, else
            `False`.
        show_shells (bool, optional): Draw concentric dashed radius circles on
            rank `>= 3` Coxeter-plane projections. Defaults to True.
        title (str | None, optional): Optional axes title. Defaults to None.
        figsize (tuple[float, float] | None, optional): Figure dimensions in
            inches when `ax` is None. Defaults to `(5.8, 5.8)` (`(5.5, 2.2)`
            for rank 1).
        filename (str | None, optional): Output path to save the figure.
            Defaults to None.
        save_to (str | None, optional): Alias for `filename`. Defaults to None.
        dpi (int, optional): Resolution in dots per inch. Defaults to 300.
        show (bool, optional): Call `plt.show()` when `ax` is None. Defaults to
            True.
        return_fig (bool, optional): Return the `Figure` if True, else `None`.
            Defaults to False.
        node_size (int | float, optional): Root tip marker area in `pt^2`.
            Defaults to 95.
        font_size (int, optional): Font size in points for root and weight
            annotations. Defaults to 10.

    Returns:
        Figure | None: Matplotlib `Figure` when `return_fig=True`, else `None`.

    Raises:
        ValueError: If `algebra` is purely abelian (`"U1"`) with no roots.
    """
    if filename is None and save_to is not None:
        filename = save_to

    if isinstance(algebra, RootSpace):
        use_slansky = algebra.slansky if slansky is None else bool(slansky)
        rs = (
            algebra
            if algebra.slansky == use_slansky
            else RootSpace(algebra.algebra, slansky=use_slansky)
        )
    else:
        use_slansky = bool(slansky) if slansky is not None else False
        rs = RootSpace(algebra, slansky=use_slansky)

    pos_roots_s = rs.get_positive_roots_simple()
    if not pos_roots_s:
        raise ValueError(
            f"Algebra {rs.algebra!r} has no non-zero roots to plot."
        )

    b_mat, w_mat = _euclidean_root_basis(rs)
    r = rs.rank
    created_fig = ax is None
    if created_fig:
        default_fs = (5.6, 2.3) if r == 1 else (5.8, 5.8)
        fig, ax = plt.subplots(figsize=figsize or default_fs)
    else:
        fig = ax.figure

    try:
        _render_roots_axes(
            fig=fig,
            ax=ax,
            rs=rs,
            pos_roots_s=pos_roots_s,
            b_mat=b_mat,
            w_mat=w_mat,
            r=r,
            use_slansky=use_slansky,
            show_simple=show_simple,
            show_highest=show_highest,
            show_fundamental_weights=show_fundamental_weights,
            show_chamber=show_chamber,
            show_shells=show_shells,
            title=title,
            filename=filename,
            dpi=dpi,
            node_size=node_size,
            font_size=font_size,
        )
        if created_fig and show:
            _safe_plt_show(fig)
        elif created_fig:
            plt.close(fig)
    except BaseException:
        if created_fig:
            plt.close(fig)
        raise
    return fig if return_fig else None


def _render_roots_axes(
    *,
    fig: Figure,
    ax: Any,
    rs: RootSpace,
    pos_roots_s: list[tuple[int, ...]],
    b_mat: np.ndarray,
    w_mat: np.ndarray,
    r: int,
    use_slansky: bool,
    show_simple: bool,
    show_highest: bool,
    show_fundamental_weights: bool,
    show_chamber: bool | None,
    show_shells: bool,
    title: str | None,
    filename: str | None,
    dpi: int,
    node_size: int | float,
    font_size: int,
) -> None:
    """Render prepared root-system geometry onto `ax` and optionally save.

    Args:
        fig (Figure): Parent Matplotlib figure.
        ax (Any): Target Matplotlib axes.
        rs (RootSpace): Coerced Lie algebra root space.
        pos_roots_s (list[tuple[int, ...]]): Positive roots in alpha basis.
        b_mat (np.ndarray): Euclidean simple-root basis matrix.
        w_mat (np.ndarray): Euclidean fundamental-weight basis matrix.
        r (int): Rank of `rs`.
        use_slansky (bool): Whether Slansky ordering is active.
        show_simple (bool): Whether to highlight simple roots.
        show_highest (bool): Whether to highlight the highest root.
        show_fundamental_weights (bool): Whether to draw fundamental weights.
        show_chamber (bool | None): Weyl chamber shading option.
        show_shells (bool): Concentric Coxeter shell option.
        title (str | None): Optional axes title.
        filename (str | None): Optional output image path.
        dpi (int): Save resolution in dots per inch.
        node_size (int | float): Marker area in `pt^2`.
        font_size (int): Base font size in points.
    """
    is_simple_alg = " + " not in rs.algebra and rs.algebra not in ("U1", "D2")
    theta_s = rs.highest_root_simple if is_simple_alg else None

    if r == 1:
        b0 = float(b_mat[0, 0])
        ax.axhline(0.0, color="#cbd5e1", lw=1.0, zorder=0.5)
        ax.annotate(
            "",
            xy=(b0, 0.0),
            xytext=(0.0, 0.0),
            arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "#0f172a"},
        )
        ax.annotate(
            "",
            xy=(-b0, 0.0),
            xytext=(0.0, 0.0),
            arrowprops={
                "arrowstyle": "->",
                "lw": 1.4,
                "ls": "--",
                "color": "#64748b",
            },
        )
        ax.scatter(
            [-b0, 0.0, b0],
            [0.0, 0.0, 0.0],
            s=[node_size, node_size * 0.7, node_size * 1.25],
            c=["#cbd5e1", "white", "#f4a582"],
            edgecolors=[_OPAQUE_BLACK_RGBA] * 3,
            linewidths=0.85,
            zorder=3.0,
        )
        if show_simple:
            ax.annotate(
                r"$+\alpha_1$",
                xy=(b0, 0.0),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=font_size,
            )
            ax.annotate(
                r"$-\alpha_1$",
                xy=(-b0, 0.0),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=font_size,
                color="#475569",
            )
        ax.set_xlim(-1.45 * b0, 1.45 * b0)
        ax.set_ylim(-0.55, 0.65)
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
    elif r == 2:
        want_chamber = True if show_chamber is None else bool(show_chamber)
        pos_vecs = np.array(pos_roots_s, dtype=float) @ b_mat
        neg_vecs = -pos_vecs
        max_norm = float(np.max(np.linalg.norm(pos_vecs, axis=1)))

        if (
            want_chamber
            and rs.cartan_matrix[0, 0] > 0
            and rs.cartan_matrix[1, 1] > 0
        ):
            w1 = w_mat[0]
            w2 = w_mat[1]
            u_w1 = w1 / max(float(np.linalg.norm(w1)), 1e-12)
            u_w2 = w2 / max(float(np.linalg.norm(w2)), 1e-12)
            r_cone = 1.25 * max_norm
            ang1 = math.atan2(float(u_w1[1]), float(u_w1[0]))
            ang2 = math.atan2(float(u_w2[1]), float(u_w2[0]))
            diff = math.atan2(math.sin(ang2 - ang1), math.cos(ang2 - ang1))
            ts = np.linspace(0.0, 1.0, 32)
            wedge_pts = [(0.0, 0.0)] + [
                (
                    r_cone * math.cos(ang1 + t * diff),
                    r_cone * math.sin(ang1 + t * diff),
                )
                for t in ts
            ]
            ax.add_patch(
                Polygon(
                    wedge_pts,
                    closed=True,
                    facecolor="#fef3c7",
                    edgecolor="none",
                    alpha=0.5,
                    zorder=0.4,
                )
            )

        ax.axhline(0.0, color="#e2e8f0", lw=0.8, zorder=0.5)
        ax.axvline(0.0, color="#e2e8f0", lw=0.8, zorder=0.5)

        for vx, vy in neg_vecs:
            ax.add_patch(
                FancyArrowPatch(
                    (0.0, 0.0),
                    (float(vx), float(vy)),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    lw=1.15,
                    linestyle="--",
                    color="#94a3b8",
                    zorder=1.3,
                )
            )

        simple_tuples = {
            tuple(1 if j == i else 0 for j in range(2)): i + 1
            for i in range(2)
            if rs.cartan_matrix[i, i] > 0
        }

        for r_tup, (vx, vy) in zip(pos_roots_s, pos_vecs, strict=True):
            is_simp = show_simple and (r_tup in simple_tuples)
            is_high = show_highest and (
                theta_s is not None and r_tup == theta_s
            )
            col = (
                "#c2410c"
                if (is_high and not is_simp)
                else ("#0f172a" if is_simp else "#0284c7")
            )
            lw = 2.0 if (is_simp or is_high) else 1.45
            ax.add_patch(
                FancyArrowPatch(
                    (0.0, 0.0),
                    (float(vx), float(vy)),
                    arrowstyle="-|>",
                    mutation_scale=12 if (is_simp or is_high) else 10,
                    lw=lw,
                    color=col,
                    zorder=2.4 if (is_simp or is_high) else 1.8,
                )
            )

        ax.scatter(
            neg_vecs[:, 0],
            neg_vecs[:, 1],
            s=node_size * 0.85,
            c="#e2e8f0",
            edgecolors="#475569",
            linewidths=0.75,
            zorder=2.6,
        )
        pos_point_cols = [
            "#f4a582"
            if (show_highest and theta_s is not None and rt == theta_s)
            else _DEFAULT_MPL_USU_RGBA
            for rt in pos_roots_s
        ]
        ax.scatter(
            pos_vecs[:, 0],
            pos_vecs[:, 1],
            s=node_size * 1.15,
            c=pos_point_cols,
            edgecolors=[_OPAQUE_BLACK_RGBA] * len(pos_roots_s),
            linewidths=0.85,
            zorder=3.0,
        )
        ax.scatter(
            [0.0],
            [0.0],
            s=node_size * 0.7,
            c="white",
            edgecolors=_OPAQUE_BLACK_RGBA,
            linewidths=0.85,
            zorder=3.1,
        )

        labeled_root_pts: list[tuple[float, float]] = []
        for r_tup, (vx, vy) in zip(pos_roots_s, pos_vecs, strict=True):
            tags: list[str] = []
            if show_simple and r_tup in simple_tuples:
                tags.append(rf"\alpha_{{{simple_tuples[r_tup]}}}")
            if show_highest and theta_s is not None and r_tup == theta_s:
                tags.append(r"\theta")
            if tags:
                labeled_root_pts.append((float(vx), float(vy)))
                ang = math.atan2(float(vy), float(vx))
                ax.annotate(
                    "$" + " = ".join(tags) + "$",
                    xy=(float(vx), float(vy)),
                    xytext=(15.0 * math.cos(ang), 15.0 * math.sin(ang)),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=font_size,
                    fontweight="bold",
                    zorder=4.0,
                )

        if show_fundamental_weights:
            for idx_w in range(2):
                if rs.cartan_matrix[idx_w, idx_w] == 0:
                    continue
                wx, wy = float(w_mat[idx_w, 0]), float(w_mat[idx_w, 1])
                ax.add_patch(
                    FancyArrowPatch(
                        (0.0, 0.0),
                        (wx, wy),
                        arrowstyle="-|>",
                        mutation_scale=10,
                        lw=1.35,
                        linestyle=":",
                        color="#15803d",
                        zorder=2.2,
                    )
                )
                ang_w = math.atan2(wy, wx)
                overlaps_label = any(
                    math.hypot(wx - lx, wy - ly) < 1e-5
                    for lx, ly in labeled_root_pts
                )
                w_off = (
                    (
                        18.0 * math.cos(ang_w - 1.05),
                        18.0 * math.sin(ang_w - 1.05),
                    )
                    if overlaps_label
                    else (13.0 * math.cos(ang_w), 13.0 * math.sin(ang_w))
                )
                ax.annotate(
                    rf"$\omega_{{{idx_w + 1}}}$",
                    xy=(wx, wy),
                    xytext=w_off,
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=max(font_size - 1, 8),
                    color="#15803d",
                    zorder=4.0,
                )

        lim = 1.32 * max(
            max_norm,
            float(np.max(np.linalg.norm(w_mat, axis=1)))
            if show_fundamental_weights
            else 0.0,
        )
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.35)
    else:
        proj = _coxeter_plane_axes(rs, b_mat)
        pos_2d = (np.array(pos_roots_s, dtype=float) @ b_mat) @ proj
        neg_2d = -pos_2d
        all_2d = np.vstack([pos_2d, neg_2d])

        radii = np.linalg.norm(all_2d, axis=1)
        max_rad = float(np.max(radii))

        if show_shells:
            # 1e-4 shell-radius rounding merges Weyl-equivalent projected
            # roots differing by eigendecomposition noise while separating
            # distinct concentric Coxeter shells.
            unique_r = sorted(
                {round(float(rv), 4) for rv in radii if rv > 1e-5}
            )
            theta_grid = np.linspace(0.0, 2.0 * math.pi, 180)
            for rv in unique_r:
                ax.plot(
                    rv * np.cos(theta_grid),
                    rv * np.sin(theta_grid),
                    linestyle="--",
                    linewidth=0.75,
                    color="#cbd5e1",
                    zorder=0.8,
                )

        for vx, vy in all_2d:
            ax.plot(
                [0.0, float(vx)],
                [0.0, float(vy)],
                color="#cbd5e1",
                linewidth=0.55,
                alpha=0.55,
                zorder=1.0,
            )

        ax.scatter(
            neg_2d[:, 0],
            neg_2d[:, 1],
            s=node_size * 0.8,
            c="#e2e8f0",
            edgecolors="#475569",
            linewidths=0.65,
            zorder=2.5,
            label=r"$\Phi^-$",
        )
        pos_cols = [
            "#f4a582"
            if (show_highest and theta_s is not None and rt == theta_s)
            else _DEFAULT_MPL_USU_RGBA
            for rt in pos_roots_s
        ]
        ax.scatter(
            pos_2d[:, 0],
            pos_2d[:, 1],
            s=node_size,
            c=pos_cols,
            edgecolors=[_OPAQUE_BLACK_RGBA] * len(pos_roots_s),
            linewidths=0.75,
            zorder=3.0,
            label=r"$\Phi^+$",
        )

        if show_simple:
            for i in range(r):
                if rs.cartan_matrix[i, i] == 0:
                    continue
                sx, sy = (
                    float((b_mat[i] @ proj)[0]),
                    float((b_mat[i] @ proj)[1]),
                )
                ax.scatter(
                    [sx],
                    [sy],
                    s=node_size * 1.35,
                    c="#38bdf8",
                    edgecolors=_OPAQUE_BLACK_RGBA,
                    linewidths=1.1,
                    zorder=3.4,
                )
                ang = math.atan2(sy, sx)
                ax.annotate(
                    rf"$\alpha_{{{i + 1}}}$",
                    xy=(sx, sy),
                    xytext=(12.0 * math.cos(ang), 12.0 * math.sin(ang)),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=max(font_size - 1, 8),
                    zorder=4.1,
                )

        if show_highest and theta_s is not None:
            hx, hy = (
                float(((np.array(theta_s, dtype=float) @ b_mat) @ proj)[0]),
                float(((np.array(theta_s, dtype=float) @ b_mat) @ proj)[1]),
            )
            ang_h = math.atan2(hy, hx)
            ax.annotate(
                r"$\theta$",
                xy=(hx, hy),
                xytext=(13.0 * math.cos(ang_h), 13.0 * math.sin(ang_h)),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=font_size,
                fontweight="bold",
                color="#9a3412",
                zorder=4.2,
            )

        lim = 1.24 * max_rad
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.axis("off")

    if title is None:
        conv = " [Slansky]" if use_slansky else ""
        if r >= 3:
            title = (
                f"{rs.algebra} Root System ({2 * len(pos_roots_s)} roots, "
                f"Coxeter projection){conv}"
            )
        else:
            title = (
                f"{rs.algebra} Root System ({2 * len(pos_roots_s)} roots){conv}"
            )
    if title:
        ax.set_title(title, fontsize=font_size + 1, pad=8)

    if filename is not None:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")


def _coerce_weight_system_target(
    rep_or_algebra: Any,
    highest_weight: Any = None,
    *,
    slansky: bool | None = None,
) -> tuple[
    RootSpace,
    dict[tuple[int, ...], int],
    set[tuple[int, ...]],
    list[tuple[int, ...]],
    str,
]:
    """Extract root space, weight multiplicities, and dominant shells.

    Args:
        rep_or_algebra (Any): `Representation`, `HighestWeight`, `RepSum`, or
            algebra string / `RootSpace`.
        highest_weight (Any, optional): Representation specification when
            `rep_or_algebra` is an algebra string or `RootSpace`. Defaults to
            None.
        slansky (bool | None, optional): Optional numbering override. Defaults
            to None.

    Returns:
        tuple: `(rs, total_weights, hw_set, dominant_list, label_tag)`.

    Raises:
        ValueError: If `highest_weight` is missing for an algebra input or a
            `RepSum` has no bound `root_space`.
    """
    if isinstance(rep_or_algebra, Representation) and highest_weight is None:
        rep = rep_or_algebra
        use_sl = rep.root_space.slansky if slansky is None else bool(slansky)
        if use_sl != rep.root_space.slansky:
            hw_conv = (
                dynkin_bourbaki_to_slansky(
                    rep.root_space.algebra, rep.highest_weight
                )
                if use_sl
                else dynkin_slansky_to_bourbaki(
                    rep.root_space.algebra, rep.highest_weight
                )
            )
            rep = Representation(
                rep.root_space.algebra, hw_conv, slansky=use_sl
            )
        w_map = {
            tuple(int(x) for x in k): int(v) for k, v in rep.weights.items()
        }
        hw_t = tuple(int(x) for x in rep.highest_weight)
        doms = [tuple(int(x) for x in d) for d in rep.dominant_weights]
        return rep.root_space, w_map, {hw_t}, doms, rep.name

    if isinstance(rep_or_algebra, HighestWeight) and highest_weight is None:
        if not rep_or_algebra.algebra:
            raise ValueError(
                "HighestWeight has no bound algebra; pass "
                "plot_weights(algebra, highest_weight) instead."
            )
        rep = rep_or_algebra.to_representation()
        return _coerce_weight_system_target(rep, slansky=slansky)

    if isinstance(rep_or_algebra, RepSum) and highest_weight is None:
        if rep_or_algebra.root_space is None:
            raise ValueError(
                "RepSum has no associated root_space for plot_weights."
            )
        rs_base = rep_or_algebra.root_space
        use_sl = rs_base.slansky if slansky is None else bool(slansky)
        rs = (
            rs_base
            if rs_base.slansky == use_sl
            else RootSpace(rs_base.algebra, slansky=use_sl)
        )
        total_w: dict[tuple[int, ...], int] = {}
        hw_set: set[tuple[int, ...]] = set()
        dom_set: set[tuple[int, ...]] = set()
        for k_hw, mult_irrep in rep_or_algebra.items():
            if int(mult_irrep) == 0:
                continue
            flat_k = _flatten_weight_if_nested(k_hw)
            if use_sl != rs_base.slansky:
                flat_k = (
                    tuple(
                        int(v)
                        for v in dynkin_bourbaki_to_slansky(rs.algebra, flat_k)
                    )
                    if use_sl
                    else tuple(
                        int(v)
                        for v in dynkin_slansky_to_bourbaki(rs.algebra, flat_k)
                    )
                )
            sub_rep = Representation(rs, flat_k, slansky=use_sl)
            hw_set.add(tuple(int(v) for v in sub_rep.highest_weight))
            for d in sub_rep.dominant_weights:
                dom_set.add(tuple(int(v) for v in d))
            for wk, w_m in sub_rep.weights.items():
                wt = tuple(int(v) for v in wk)
                total_w[wt] = total_w.get(wt, 0) + int(mult_irrep) * int(w_m)
        tag = f"dim {rep_or_algebra.dimension}"
        return rs, total_w, hw_set, sorted(dom_set), tag

    if highest_weight is None:
        raise ValueError(
            "highest_weight must be supplied when rep_or_algebra is an "
            "algebra string or RootSpace."
        )
    use_sl = (
        rep_or_algebra.slansky
        if isinstance(rep_or_algebra, RootSpace) and slansky is None
        else bool(slansky)
    )
    rep = Representation(rep_or_algebra, highest_weight, slansky=use_sl)
    return _coerce_weight_system_target(rep, slansky=use_sl)


def plot_weights(
    rep_or_algebra: Any,
    highest_weight: Any = None,
    ax: Any = None,
    *,
    algebra: Any = None,
    slansky: bool | None = None,
    show_shells: bool = True,
    show_labels: bool | str = "auto",
    show_chamber: bool = False,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    node_size: int | float = 130,
    font_size: int = 9,
    node_color: Any = None,
    highest_color: Any = "#f4a582",
) -> Figure | None:
    """Plot the 2D weight diagram of a representation with multiplicity rings.

    Evaluates the weight system `Pi(Lambda)` and Freudenthal multiplicities
    `m_Lambda(mu)` of a `Representation`, `HighestWeight`, or `RepSum`. On
    rank-2 algebras (`A_2`, `B_2`, `C_2`, `D_2`, `G_2`, or `A_1 + U_1`), maps
    each Dynkin weight `mu` to exact 2D Euclidean weight space; on rank-1
    algebras (`A_1`), renders a 1D weight axis; on rank `>= 3`, projects onto
    the 2D Steinberg Coxeter plane. Degenerate weights with multiplicity
    `m > 1` are surrounded by `m - 1` concentric outer rings (capped at `5`
    rings plus an explicit `x m` badge for `m > 6`).

    Args:
        rep_or_algebra (Any): `Representation`, `HighestWeight`, `RepSum`, or
            Lie algebra identifier / `RootSpace` (paired with `highest_weight`).
        highest_weight (Any, optional): Highest-weight Dynkin tuple, Slansky
            dimension string (`"8"`, `"14"`, `"27"`), or integer dimension when
            `rep_or_algebra` is an algebra string or `RootSpace`. Defaults to
            None.
        ax (Any, optional): Target Matplotlib `Axes`. Defaults to None.
        algebra (Any, optional): Optional Lie algebra identifier or `RootSpace`
            when `rep_or_algebra` is passed directly as a weight tuple.
            Defaults to None.
        slansky (bool | None, optional): Numbering convention for displayed
            Dynkin coordinate tuples. Inherits from `rep_or_algebra` when
            `None`. Defaults to None.
        show_shells (bool, optional): Connect Weyl-orbit shells with dashed
            convex polygons on rank-2 plots (or concentric circles on Coxeter
            projections). Defaults to True.
        show_labels (bool | str, optional): Display Dynkin coordinate tuples
            beside weights (`True` / `"all"`, `"dominant"`, `False`, or
            `"auto"`, which enables labels when `rank <= 2` and distinct
            weights `<= 18`). Defaults to `"auto"`.
        show_chamber (bool, optional): Shade the fundamental dominant Weyl
            chamber on rank-2 plots. Defaults to False.
        title (str | None, optional): Optional axes title. Defaults to None.
        figsize (tuple[float, float] | None, optional): Figure dimensions in
            inches when `ax` is None. Defaults to `(5.8, 5.8)`.
        filename (str | None, optional): Output path to save the figure.
            Defaults to None.
        save_to (str | None, optional): Alias for `filename`. Defaults to None.
        dpi (int, optional): Save resolution in dots per inch. Defaults to 300.
        show (bool, optional): Call `plt.show()` when `ax` is None. Defaults to
            True.
        return_fig (bool, optional): Return the `Figure` if True, else `None`.
            Defaults to False.
        node_size (int | float, optional): Base weight marker area in `pt^2`.
            Defaults to 130.
        font_size (int, optional): Font size in points for annotations.
            Defaults to 9.
        node_color (Any, optional): Fill color override for ordinary weights.
            Defaults to None (`#a5dff3`).
        highest_color (Any, optional): Fill color for highest-weight nodes.
            Defaults to `"#f4a582"`.

    Returns:
        Figure | None: Matplotlib `Figure` when `return_fig=True`, else `None`.

    Raises:
        ValueError: If the target representation has rank `0` or an empty
            weight system.
    """
    if filename is None and save_to is not None:
        filename = save_to

    if algebra is not None and highest_weight is None:
        highest_weight = rep_or_algebra
        rep_or_algebra = algebra

    rs, weight_map, hw_set, dom_list, rep_tag = _coerce_weight_system_target(
        rep_or_algebra, highest_weight, slansky=slansky
    )
    if rs.rank == 0 or not weight_map:
        raise ValueError(
            "plot_weights requires a non-empty representation of rank >= 1."
        )
    b_mat, w_mat = _euclidean_root_basis(rs)
    r = rs.rank

    base_rgba = (
        _parse_color_spec(node_color)[0]
        if node_color is not None
        else _DEFAULT_MPL_USU_RGBA
    )
    hw_rgba = (
        _parse_color_spec(highest_color)[0]
        if highest_color is not None
        else _DEFAULT_AFFINE_RGBA
    )

    proj = (
        np.array([[1.0, 0.0]], dtype=float)
        if r == 1
        else (
            np.eye(2, dtype=float) if r == 2 else _coxeter_plane_axes(rs, b_mat)
        )
    )

    point_buckets: dict[tuple[float, float], dict[str, Any]] = {}
    for w_tup, mult in weight_map.items():
        if int(mult) == 0:
            continue
        vec_r = np.array(w_tup, dtype=float) @ w_mat
        xy = vec_r @ proj
        px, py = float(xy[0]), (0.0 if r == 1 else float(xy[1]))
        # 1e-7 coordinate rounding buckets weights that project onto the same
        # 2D Coxeter-plane site without merging distinct projected weights.
        key = (round(px, 7), round(py, 7))
        if key not in point_buckets:
            point_buckets[key] = {
                "xy": (px, py),
                "mult": 0,
                "weights": [],
                "is_hw": False,
            }
        point_buckets[key]["mult"] += int(mult)
        point_buckets[key]["weights"].append(w_tup)
        if w_tup in hw_set:
            point_buckets[key]["is_hw"] = True

    if not point_buckets:
        raise ValueError(
            "plot_weights requires a non-empty representation of rank >= 1."
        )

    created_fig = ax is None
    if created_fig:
        default_fs = (5.6, 2.3) if r == 1 else (5.8, 5.8)
        fig, ax = plt.subplots(figsize=figsize or default_fs)
    else:
        fig = ax.figure

    try:
        _render_weights_axes(
            fig=fig,
            ax=ax,
            rs=rs,
            r=r,
            w_mat=w_mat,
            proj=proj,
            point_buckets=point_buckets,
            weight_map=weight_map,
            dom_list=dom_list,
            rep_tag=rep_tag,
            base_rgba=base_rgba,
            hw_rgba=hw_rgba,
            show_shells=show_shells,
            show_labels=show_labels,
            show_chamber=show_chamber,
            title=title,
            filename=filename,
            dpi=dpi,
            node_size=node_size,
            font_size=font_size,
        )
        if created_fig and show:
            _safe_plt_show(fig)
        elif created_fig:
            plt.close(fig)
    except BaseException:
        if created_fig:
            plt.close(fig)
        raise
    return fig if return_fig else None


def _render_weights_axes(
    *,
    fig: Figure,
    ax: Any,
    rs: RootSpace,
    r: int,
    w_mat: np.ndarray,
    proj: np.ndarray,
    point_buckets: dict[tuple[float, float], dict[str, Any]],
    weight_map: dict[tuple[int, ...], int],
    dom_list: list[tuple[int, ...]],
    rep_tag: str,
    base_rgba: Any,
    hw_rgba: Any,
    show_shells: bool,
    show_labels: bool | str,
    show_chamber: bool,
    title: str | None,
    filename: str | None,
    dpi: int,
    node_size: int | float,
    font_size: int,
) -> None:
    """Render prepared weight-diagram geometry onto `ax` and optionally save.

    Args:
        fig (Figure): Parent Matplotlib figure.
        ax (Any): Target Matplotlib axes.
        rs (RootSpace): Coerced Lie algebra root space.
        r (int): Rank of `rs`.
        w_mat (np.ndarray): Euclidean fundamental-weight basis matrix.
        proj (np.ndarray): Projection matrix onto 1D/2D plotting plane.
        point_buckets (dict[tuple[float, float], dict[str, Any]]): Projected
            weight coordinates and multiplicities.
        weight_map (dict[tuple[int, ...], int]): Full Dynkin weight map.
        dom_list (list[tuple[int, ...]]): Dominant weight tuples.
        rep_tag (str): Representation display label.
        base_rgba (Any): RGBA fill for non-highest weights.
        hw_rgba (Any): RGBA fill for highest-weight nodes.
        show_shells (bool): Whether to draw Weyl-orbit shells.
        show_labels (bool | str): Weight coordinate label mode.
        show_chamber (bool): Whether to shade the dominant Weyl chamber.
        title (str | None): Optional axes title.
        filename (str | None): Optional output image path.
        dpi (int): Save resolution in dots per inch.
        node_size (int | float): Base marker area in `pt^2`.
        font_size (int): Font size in points.
    """
    all_pts = [b["xy"] for b in point_buckets.values()]
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    max_extent = max([math.hypot(x, y) for x, y in all_pts] + [0.5])

    if (
        r == 2
        and show_chamber
        and rs.cartan_matrix[0, 0] > 0
        and rs.cartan_matrix[1, 1] > 0
    ):
        w1 = w_mat[0]
        w2 = w_mat[1]
        ang1 = math.atan2(float(w1[1]), float(w1[0]))
        ang2 = math.atan2(float(w2[1]), float(w2[0]))
        diff = math.atan2(math.sin(ang2 - ang1), math.cos(ang2 - ang1))
        r_cone = 1.3 * max_extent
        wedge_pts = [(0.0, 0.0)] + [
            (
                r_cone * math.cos(ang1 + t * diff),
                r_cone * math.sin(ang1 + t * diff),
            )
            for t in np.linspace(0.0, 1.0, 30)
        ]
        ax.add_patch(
            Polygon(
                wedge_pts,
                closed=True,
                facecolor="#fef3c7",
                edgecolor="none",
                alpha=0.45,
                zorder=0.4,
            )
        )

    if r == 2 and show_shells:
        from .root_space import orbit as _weyl_orbit

        for dom_w in dom_list:
            orb = _weyl_orbit(rs, dom_w, slansky=rs.slansky)
            if len(orb) >= 2:
                orb_xy = (np.array(orb, dtype=float) @ w_mat) @ proj
                cx = float(np.mean(orb_xy[:, 0]))
                cy = float(np.mean(orb_xy[:, 1]))
                order_idx = sorted(
                    range(len(orb)),
                    key=lambda k: math.atan2(
                        float(orb_xy[k, 1]) - cy,
                        float(orb_xy[k, 0]) - cx,
                    ),
                )
                poly_pts = [
                    (float(orb_xy[k, 0]), float(orb_xy[k, 1]))
                    for k in order_idx
                ]
                closed_pts = [*poly_pts, poly_pts[0]]
                ax.plot(
                    [p[0] for p in closed_pts],
                    [p[1] for p in closed_pts],
                    linestyle="--",
                    linewidth=1.0,
                    color="#94a3b8",
                    alpha=0.75,
                    zorder=1.2,
                )
    elif r >= 3 and show_shells:
        # 1e-4 shell-radius rounding deduplicates Weyl-orbit shells up to
        # floating-point Coxeter-projection rounding.
        radii = sorted(
            {
                round(math.hypot(x, y), 4)
                for x, y in all_pts
                if math.hypot(x, y) > 1e-5
            }
        )
        t_grid = np.linspace(0.0, 2.0 * math.pi, 180)
        for rv in radii:
            ax.plot(
                rv * np.cos(t_grid),
                rv * np.sin(t_grid),
                linestyle="--",
                linewidth=0.75,
                color="#cbd5e1",
                zorder=0.9,
            )

    if r == 1:
        ax.axhline(0.0, color="#cbd5e1", lw=1.1, zorder=0.6)
    elif r == 2:
        ax.axhline(0.0, color="#e2e8f0", lw=0.8, zorder=0.5)
        ax.axvline(0.0, color="#e2e8f0", lw=0.8, zorder=0.5)

    p_cols = [
        hw_rgba if b["is_hw"] else base_rgba for b in point_buckets.values()
    ]
    ax.scatter(
        xs,
        ys,
        s=node_size,
        c=p_cols,
        edgecolors=[_OPAQUE_BLACK_RGBA] * len(point_buckets),
        linewidths=0.85,
        zorder=3.0,
    )

    r_base_pt = max(0.5 * math.sqrt(max(float(node_size), 16.0)), 3.0)
    unit_circle = Path.unit_circle()

    for bucket in point_buckets.values():
        m_val = int(bucket["mult"])
        if m_val <= 1:
            continue
        px, py = bucket["xy"]
        # Cap concentric multiplicity rings at 5 outer rings (m <= 6, still
        # countable visually) and switch to an explicit "x{m}" badge for m > 6
        # to avoid overlapping adjacent weight markers.
        n_rings = min(m_val - 1, 5)
        trans_pt = _point_offset_transform(ax, px, py)
        for ring_k in range(1, n_rings + 1):
            r_ring = r_base_pt + 2.8 * ring_k
            ring_path = Affine2D().scale(r_ring).transform_path(unit_circle)
            ax.add_patch(
                PathPatch(
                    ring_path,
                    facecolor="none",
                    edgecolor=_OPAQUE_BLACK_RGBA,
                    lw=0.85,
                    zorder=2.9,
                    transform=trans_pt,
                )
            )
        if m_val > 6:
            ax.annotate(
                f"x{m_val}",
                xy=(px, py),
                xytext=(r_base_pt + 16.0, 0.0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=max(font_size - 1, 7),
                fontweight="bold",
                zorder=4.2,
            )

    dom_lookup = set(dom_list)
    only_dom_labels = show_labels == "dominant"
    want_labels = (
        (r <= 2 and len(point_buckets) <= 18)
        if show_labels == "auto"
        else bool(show_labels)
    )
    if want_labels:
        for bucket in point_buckets.values():
            w0 = bucket["weights"][0]
            if only_dom_labels and not any(
                w_cand in dom_lookup for w_cand in bucket["weights"]
            ):
                continue
            px, py = bucket["xy"]
            m_val = int(bucket["mult"])
            extra_ring_pt = 2.8 * min(max(m_val - 1, 0), 5)
            lbl = (
                f"({w0[0]})"
                if len(w0) == 1
                else "(" + ",".join(str(v) for v in w0) + ")"
            )
            if r == 1:
                dx_pt, dy_pt = 0.0, r_base_pt + extra_ring_pt + 8.0
            elif math.hypot(px, py) < 1e-6:
                dx_pt, dy_pt = 0.0, -(r_base_pt + extra_ring_pt + 9.0)
            else:
                ang = math.atan2(py, px)
                dist_l = r_base_pt + extra_ring_pt + 11.0
                dx_pt = dist_l * math.cos(ang)
                dy_pt = dist_l * math.sin(ang)
            ax.annotate(
                lbl,
                xy=(px, py),
                xytext=(dx_pt, dy_pt),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=max(font_size - 1, 7),
                color="#1e293b",
                zorder=4.1,
            )

    if r == 1:
        span1 = max(abs(min(xs)), abs(max(xs)), 0.5)
        ax.set_xlim(-1.38 * span1, 1.38 * span1)
        ax.set_ylim(-0.55, 0.65)
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
    else:
        lim = 1.35 * max_extent
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        if r == 2:
            ax.grid(True, linestyle=":", alpha=0.35)
        else:
            ax.axis("off")

    if title is None:
        total_states = sum(weight_map.values())
        clean_tag = _format_irrep_mathtext(rep_tag)
        conv = " [Slansky]" if rs.slansky else ""
        title = (
            f"{rs.algebra} Weight Diagram: {clean_tag} "
            f"(dim={total_states}){conv}"
        )
    if title:
        ax.set_title(title, fontsize=font_size + 1, pad=8)

    if filename is not None:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")


def _coerce_branching_inputs(
    algebra_or_rep: Any,
    target_or_chain: Any,
    irrep: Any = None,
    *,
    slansky: bool | None = None,
) -> tuple[RepSum, list[str], bool]:
    """Normalize arguments for `plot_branching` into `(root_sum, chain, flag)`.

    Supports:
    - `plot_branching(rep_or_hw_or_repsum, "H1")`
    - `plot_branching(rep_or_hw_or_repsum, ["H1", "H2", ...])`
    - `plot_branching("G", "27", "H1")` or `("G", "27", ["H1", ...])`
    - `plot_branching("G", ["H1", ...], irrep="27")`

    Args:
        algebra_or_rep (Any): Source `Representation`, `HighestWeight`,
            `RepSum`, `RootSpace`, or algebra string.
        target_or_chain (Any): Target subalgebra, sequence of chain subalgebras,
            or source representation spec (when `irrep` holds the target chain).
        irrep (Any, optional): Source representation spec or target chain.
            Defaults to None.
        slansky (bool | None, optional): Numbering convention override.
            Defaults to None.

    Returns:
        tuple[RepSum, list[str], bool]: Initial `RepSum`, list of canonical
        target subalgebra strings `[H_1, ..., H_k]`, and resolved `use_slansky`.

    Raises:
        ValueError: If source representation or target subalgebra chain is
            empty or ambiguous.
    """

    def _to_chain(obj: Any) -> list[str]:
        """Coerce a target subalgebra or sequence into canonical labels.

        Args:
            obj (Any): Target subalgebra string, `RootSpace`, or sequence of
                subalgebra identifiers.

        Returns:
            list[str]: Non-empty list of canonical subalgebra strings.

        Raises:
            ValueError: If `obj` is empty or not a valid subalgebra target.
        """
        if isinstance(obj, (str, RootSpace)):
            return [canonicalize_algebra(obj)]
        if isinstance(obj, Sequence):
            out = [canonicalize_algebra(x) for x in obj]
            if not out:
                raise ValueError("Target subalgebra chain cannot be empty.")
            return out
        raise ValueError(
            f"Expected target subalgebra string, RootSpace, or sequence, "
            f"got {obj!r}."
        )

    if isinstance(algebra_or_rep, Representation):
        use_sl = (
            algebra_or_rep.root_space.slansky
            if slansky is None
            else bool(slansky)
        )
        rs0 = RootSpace(algebra_or_rep.root_space.algebra, slansky=use_sl)
        hw = tuple(int(v) for v in algebra_or_rep.highest_weight)
        if use_sl != algebra_or_rep.root_space.slansky:
            hw = (
                tuple(
                    int(v) for v in dynkin_bourbaki_to_slansky(rs0.algebra, hw)
                )
                if use_sl
                else tuple(
                    int(v) for v in dynkin_slansky_to_bourbaki(rs0.algebra, hw)
                )
            )
        rsum = RepSum(rs0)
        rsum[hw] = 1
        return rsum, _to_chain(target_or_chain), use_sl

    if isinstance(algebra_or_rep, HighestWeight):
        if not algebra_or_rep.algebra:
            raise ValueError("HighestWeight has no bound algebra.")
        return _coerce_branching_inputs(
            algebra_or_rep.to_representation(),
            target_or_chain,
            slansky=slansky,
        )

    if isinstance(algebra_or_rep, RepSum):
        if algebra_or_rep.root_space is None:
            raise ValueError("RepSum has no associated root_space.")
        use_sl = (
            algebra_or_rep.root_space.slansky
            if slansky is None
            else bool(slansky)
        )
        if use_sl == algebra_or_rep.root_space.slansky:
            return algebra_or_rep, _to_chain(target_or_chain), use_sl
        rs0 = RootSpace(algebra_or_rep.root_space.algebra, slansky=use_sl)
        conv_sum = RepSum(rs0)
        for k, m in algebra_or_rep.items():
            flat = _flatten_weight_if_nested(k)
            c_w = (
                dynkin_bourbaki_to_slansky(rs0.algebra, flat)
                if use_sl
                else dynkin_slansky_to_bourbaki(rs0.algebra, flat)
            )
            conv_sum[c_w] = int(m)
        return conv_sum, _to_chain(target_or_chain), use_sl

    if irrep is None:
        raise ValueError(
            "When algebra_or_rep is an algebra string or RootSpace, provide "
            "both a representation spec and target subalgebra(s)."
        )

    use_sl = (
        algebra_or_rep.slansky
        if isinstance(algebra_or_rep, RootSpace) and slansky is None
        else bool(slansky)
    )

    # Disambiguate plot_branching("E6", "27", ["D5+U1", ...]) vs
    # plot_branching("E6", ["D5+U1", ...], irrep="27")
    is_target_second = False
    if isinstance(target_or_chain, RootSpace):
        is_target_second = True
    elif (
        isinstance(target_or_chain, (list, tuple))
        and target_or_chain
        and all(isinstance(x, (str, RootSpace)) for x in target_or_chain)
    ):
        try:
            for x in target_or_chain:
                canonicalize_algebra(x)
            is_target_second = True
        except ValueError:
            is_target_second = False
    elif isinstance(target_or_chain, str):
        try:
            canonicalize_algebra(target_or_chain)
            is_target_second = True
        except ValueError:
            is_target_second = False

    if is_target_second:
        rep_spec = irrep
        chain_spec = target_or_chain
    else:
        rep_spec = target_or_chain
        chain_spec = irrep

    rep_obj = Representation(algebra_or_rep, rep_spec, slansky=use_sl)
    return _coerce_branching_inputs(rep_obj, chain_spec, slansky=use_sl)


def plot_branching(
    algebra_or_rep: Any,
    target_or_chain: Any,
    irrep: Any = None,
    ax: Any = None,
    *,
    embedding_type: str | Sequence[str | None] | None = None,
    embedding_index: int | Sequence[int] = 0,
    slansky: bool | None = None,
    orientation: str = "horizontal",
    show_dims: bool = False,
    show_weights: bool = False,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    font_size: int = 9,
    root_color: Any = "#f4a582",
    branch_color: Any = "#a5dff3",
    edge_color: Any = "#475569",
) -> Figure | None:
    """Plot a layered directed decomposition tree for a Lie branching chain.

    Evaluates single-step or multi-step symmetry breaking `g -> h_1 -> ... ->
    h_k` node-by-node so that every irreducible summand at level `l` connects
    by directed arrows to the irreducible summands it generates at level
    `l + 1`, preserving total representation dimension across all levels.

    Args:
        algebra_or_rep (Any): Source `Representation`, `HighestWeight`,
            `RepSum`, `RootSpace`, or Lie algebra string.
        target_or_chain (Any): Target subalgebra string / `RootSpace`, ordered
            sequence `[h_1, ..., h_k]` of chain subalgebras, or representation
            specification when `algebra_or_rep` is an algebra string and the
            third positional argument holds the target chain.
        irrep (Any, optional): Source representation specification (or target
            subalgebra chain in 3-argument `(algebra, rep_spec, chain)` calls).
            Defaults to None.
        ax (Any, optional): Target Matplotlib `Axes`. Defaults to None.
        embedding_type (str | Sequence[str | None] | None, optional): Embedding
            filter (`"R"`, `"S"`, `"D"`) applied uniformly or per chain step.
            Defaults to None.
        embedding_index (int | Sequence[int], optional): Zero-based embedding
            index applied uniformly or per chain step. Defaults to 0.
        slansky (bool | None, optional): Numbering convention for Dynkin
            weights. Inherits from `algebra_or_rep` when `None`. Defaults to
            None.
        orientation (str, optional): Tree flow direction: `"horizontal"`
            (left-to-right columns) or `"vertical"` (top-to-bottom rows).
            Defaults to `"horizontal"`.
        show_dims (bool, optional): Append `[dim=...]` to each node label.
            Defaults to False.
        show_weights (bool, optional): Append the Dynkin weight tuple to each
            node label. Defaults to False.
        title (str | None, optional): Optional figure/axes title. Defaults to
            None.
        figsize (tuple[float, float] | None, optional): Figure dimensions in
            inches when `ax` is None. Scales automatically with chain depth and
            width when `None`. Defaults to None.
        filename (str | None, optional): Output path to save the figure.
            Defaults to None.
        save_to (str | None, optional): Alias for `filename`. Defaults to None.
        dpi (int, optional): Save resolution in dots per inch. Defaults to 300.
        show (bool, optional): Call `plt.show()` when `ax` is None. Defaults to
            True.
        return_fig (bool, optional): Return the `Figure` if True, else `None`.
            Defaults to False.
        font_size (int, optional): Font size in points for irrep boxes and
            headers. Defaults to 9.
        root_color (Any, optional): Fill color for level-0 parent irrep boxes.
            Defaults to `"#f4a582"`.
        branch_color (Any, optional): Fill color for branched subalgebra boxes.
            Defaults to `"#a5dff3"`.
        edge_color (Any, optional): Stroke color for genealogy arrows. Defaults
            to `"#475569"`.

    Returns:
        Figure | None: Matplotlib `Figure` when `return_fig=True`, else `None`.

    Raises:
        ValueError: If `orientation` is invalid or per-step `embedding_type` /
            `embedding_index` length mismatches the chain length.
    """
    if filename is None and save_to is not None:
        filename = save_to

    orient = orientation.strip().lower()
    if orient not in ("horizontal", "vertical"):
        raise ValueError(
            f"Unsupported orientation {orientation!r}. Expected 'horizontal' "
            "or 'vertical'."
        )

    root_sum, chain_algs, use_sl = _coerce_branching_inputs(
        algebra_or_rep, target_or_chain, irrep=irrep, slansky=slansky
    )
    n_steps = len(chain_algs)

    if isinstance(embedding_type, Sequence) and not isinstance(
        embedding_type, str
    ):
        if len(embedding_type) != n_steps:
            raise ValueError(
                f"embedding_type sequence length ({len(embedding_type)}) must "
                f"match chain length ({n_steps})."
            )
        emb_types = list(embedding_type)
    else:
        emb_types = [embedding_type] * n_steps

    if isinstance(embedding_index, Sequence):
        if len(embedding_index) != n_steps:
            raise ValueError(
                f"embedding_index sequence length ({len(embedding_index)}) "
                f"must match chain length ({n_steps})."
            )
        emb_indices = [int(x) for x in embedding_index]
    else:
        emb_indices = [int(embedding_index)] * n_steps

    level_sums: list[RepSum] = [root_sum]
    level_keys: list[list[Any]] = [
        [k for k, m in sorted(root_sum.items(), key=root_sum._sort_key) if m]
    ]
    step_edges: list[list[tuple[int, int, int]]] = []

    for step_i, target_alg in enumerate(chain_algs):
        prev_sum = level_sums[-1]
        prev_keys = level_keys[-1]
        prev_rs = prev_sum.root_space
        next_rs = RootSpace(target_alg, slansky=use_sl)
        acc_next = RepSum(next_rs)
        raw_transitions: list[tuple[int, Any, int]] = []

        for p_idx, p_key in enumerate(prev_keys):
            p_mult = int(prev_sum[p_key])
            single = RepSum(prev_rs)
            single[p_key] = 1
            branched = single.branch_to(
                target_alg,
                slansky=use_sl,
                embedding_type=emb_types[step_i],
                embedding_index=emb_indices[step_i],
            )
            for c_key, b_mult in branched.items():
                if int(b_mult) == 0:
                    continue
                coerced_c = acc_next._coerce_key(c_key)
                acc_next[coerced_c] = acc_next.get(coerced_c, 0) + p_mult * int(
                    b_mult
                )
                raw_transitions.append((p_idx, coerced_c, int(b_mult)))

        next_ordered = [
            k for k, m in sorted(acc_next.items(), key=acc_next._sort_key) if m
        ]
        key_to_cidx = {k: idx for idx, k in enumerate(next_ordered)}
        edges_this_step = [
            (p_idx, key_to_cidx[c_key], b_m)
            for p_idx, c_key, b_m in raw_transitions
            if c_key in key_to_cidx
        ]
        level_sums.append(acc_next)
        level_keys.append(next_ordered)
        step_edges.append(edges_this_step)

    n_levels = len(level_sums)
    max_breadth = max(max(len(ks) for ks in level_keys), 1)

    root_hex = mcolors.to_hex(_parse_color_spec(root_color)[0], keep_alpha=True)
    br_hex = mcolors.to_hex(_parse_color_spec(branch_color)[0], keep_alpha=True)
    edge_hex = mcolors.to_hex(_parse_color_spec(edge_color)[0], keep_alpha=True)

    created_fig = ax is None
    if created_fig:
        if figsize is None:
            if orient == "horizontal":
                figsize = (
                    max(5.5, 2.75 * n_levels),
                    max(3.2, 0.72 * max_breadth + 1.3),
                )
            else:
                figsize = (
                    max(5.5, 1.85 * max_breadth + 1.2),
                    max(3.4, 1.8 * n_levels),
                )
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    try:
        _render_branching_axes(
            fig=fig,
            ax=ax,
            orient=orient,
            root_sum=root_sum,
            chain_algs=chain_algs,
            level_sums=level_sums,
            level_keys=level_keys,
            step_edges=step_edges,
            show_dims=show_dims,
            show_weights=show_weights,
            title=title,
            filename=filename,
            dpi=dpi,
            font_size=font_size,
            root_hex=root_hex,
            br_hex=br_hex,
            edge_hex=edge_hex,
        )
        if created_fig and show:
            _safe_plt_show(fig)
        elif created_fig:
            plt.close(fig)
    except BaseException:
        if created_fig:
            plt.close(fig)
        raise
    return fig if return_fig else None


def _render_branching_axes(
    *,
    fig: Figure,
    ax: Any,
    orient: str,
    root_sum: RepSum,
    chain_algs: list[str],
    level_sums: list[RepSum],
    level_keys: list[list[Any]],
    step_edges: list[list[tuple[int, int, int]]],
    show_dims: bool,
    show_weights: bool,
    title: str | None,
    filename: str | None,
    dpi: int,
    font_size: int,
    root_hex: str,
    br_hex: str,
    edge_hex: str,
) -> None:
    """Render prepared branching-tree geometry onto `ax` and optionally save.

    Args:
        fig (Figure): Parent Matplotlib figure.
        ax (Any): Target Matplotlib axes.
        orient (str): Tree layout direction (`"horizontal"` or `"vertical"`).
        root_sum (RepSum): Level-0 parent representation sum.
        chain_algs (list[str]): Target subalgebra chain labels.
        level_sums (list[RepSum]): Per-level `RepSum` instances.
        level_keys (list[list[Any]]): Ordered irrep keys at each level.
        step_edges (list[list[tuple[int, int, int]]]): Transition edges.
        show_dims (bool): Append `[d=...]` to node labels.
        show_weights (bool): Append Dynkin tuples to node labels.
        title (str | None): Optional figure/axes title.
        filename (str | None): Optional output image path.
        dpi (int): Save resolution in dots per inch.
        font_size (int): Font size in points.
        root_hex (str): Hex fill color for level-0 nodes.
        br_hex (str): Hex fill color for branched nodes.
        edge_hex (str): Hex stroke color for transition arrows.
    """
    node_coords: list[list[tuple[float, float]]] = []
    for lvl_i, keys_i in enumerate(level_keys):
        cnt = len(keys_i)
        coords_i: list[tuple[float, float]] = []
        offsets = (
            [0.0] if cnt <= 1 else [(0.5 * (cnt - 1) - j) for j in range(cnt)]
        )
        for off in offsets:
            if orient == "horizontal":
                coords_i.append((float(lvl_i) * 2.2, float(off)))
            else:
                coords_i.append((-float(off) * 1.6, -float(lvl_i) * 1.6))
        node_coords.append(coords_i)

    for step_i, edges_i in enumerate(step_edges):
        for p_idx, c_idx, b_mult in edges_i:
            x0, y0 = node_coords[step_i][p_idx]
            x1, y1 = node_coords[step_i + 1][c_idx]
            shrink = 22 if orient == "horizontal" else 16
            arr = FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=11,
                shrinkA=shrink,
                shrinkB=shrink,
                lw=1.35,
                color=edge_hex,
                alpha=0.88,
                zorder=1.5,
            )
            ax.add_patch(arr)
            if b_mult > 1:
                mx = 0.5 * (x0 + x1)
                my = 0.5 * (y0 + y1)
                ax.text(
                    mx,
                    my,
                    f"x{b_mult}",
                    ha="center",
                    va="center",
                    fontsize=max(font_size - 2, 7),
                    color="#0f172a",
                    bbox={
                        "boxstyle": "round,pad=0.16",
                        "facecolor": "white",
                        "edgecolor": "#cbd5e1",
                        "lw": 0.7,
                    },
                    zorder=2.4,
                )

    for lvl_i, (rsum_i, keys_i) in enumerate(
        zip(level_sums, level_keys, strict=True)
    ):
        fill_c = root_hex if lvl_i == 0 else br_hex
        for k_idx, key_w in enumerate(keys_i):
            px, py = node_coords[lvl_i][k_idx]
            tot_m = int(rsum_i[key_w])
            raw_nm = rsum_i._term_name(key_w)
            disp_nm = _format_irrep_mathtext(raw_nm)
            lbl = f"{tot_m} x {disp_nm}" if tot_m > 1 else disp_nm
            if show_dims:
                lbl = f"{lbl} [d={rsum_i._term_dim(key_w)}]"
            if show_weights:
                lbl = f"{lbl}\n{rsum_i._term_weight_str(key_w)}"
            ax.text(
                px,
                py,
                lbl,
                ha="center",
                va="center",
                fontsize=font_size,
                color="black",
                bbox={
                    "boxstyle": "round,pad=0.36",
                    "facecolor": fill_c,
                    "edgecolor": "black",
                    "linewidth": 0.85,
                },
                zorder=3.2,
            )

    # Algebra stage headers
    all_x = [pt[0] for lvl in node_coords for pt in lvl] or [0.0]
    all_y = [pt[1] for lvl in node_coords for pt in lvl] or [0.0]

    if orient == "horizontal":
        y_hdr = max(all_y) + 0.78
        for lvl_i, rsum_i in enumerate(level_sums):
            alg_lbl = (
                rsum_i.root_space.algebra
                if rsum_i.root_space is not None
                else ""
            )
            ax.text(
                float(lvl_i) * 2.2,
                y_hdr,
                alg_lbl,
                ha="center",
                va="bottom",
                fontsize=font_size + 1,
                fontweight="bold",
                color="#0f172a",
                zorder=4.0,
            )
        ax.set_xlim(min(all_x) - 1.15, max(all_x) + 1.15)
        ax.set_ylim(min(all_y) - 0.75, y_hdr + 0.45)
    else:
        x_hdr = min(all_x) - 1.35
        for lvl_i, rsum_i in enumerate(level_sums):
            alg_lbl = (
                rsum_i.root_space.algebra
                if rsum_i.root_space is not None
                else ""
            )
            ax.text(
                x_hdr,
                -float(lvl_i) * 1.6,
                alg_lbl,
                ha="right",
                va="center",
                fontsize=font_size + 1,
                fontweight="bold",
                color="#0f172a",
                zorder=4.0,
            )
        ax.set_xlim(x_hdr - 0.85, max(all_x) + 1.15)
        ax.set_ylim(min(all_y) - 0.75, max(all_y) + 0.75)

    ax.axis("off")
    if title is None:
        src_alg = (
            root_sum.root_space.algebra
            if root_sum.root_space is not None
            else ""
        )
        chain_str = " -> ".join([src_alg, *chain_algs])
        title = f"Branching Chain: {chain_str} (dim={root_sum.dimension})"
    if title:
        ax.set_title(title, fontsize=font_size + 1, pad=8)

    if filename is not None:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")
