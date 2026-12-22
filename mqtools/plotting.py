"""Matplotlib visualization routines for magnetic quivers.

Renders quiver diagrams with gauge and flavor node geometries, rank and algebra
labels, self-loops, legends, and edge multiplicity annotations.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, ScaledTranslation

from .utils import (
    _compute_tikz_positions,
    _extract_component_core_quiver,
    _is_numeric_color_seq,
    _normalize_color_dict_key,
    _pack_component_positions,
    _parse_color_spec,
    _refine_nontree_positions,
    _resolve_node_color_overrides,
)


if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .quiver import Quiver

_HEADLESS_BACKENDS = frozenset(
    {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
)

_DEFAULT_MPL_USU_RGBA: tuple[float, float, float, float] = (
    165.0 / 255.0,
    223.0 / 255.0,
    243.0 / 255.0,
    1.0,
)
_DEFAULT_MPL_SO_RGBA: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.35)
_DEFAULT_MPL_USP_RGBA: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.35)
_DEFAULT_MPL_EXC_RGBA: tuple[float, float, float, float] = (
    0.15,
    0.70,
    0.35,
    0.35,
)
_OPAQUE_BLACK_RGBA: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
_DECORATION_HALO_PALETTE: tuple[str, ...] = (
    "#d97706",
    "#7c3aed",
    "#059669",
    "#dc2626",
    "#2563eb",
)


def _validate_node_alpha(node_alpha: float | None) -> float | None:
    """Validate optional Matplotlib node fill opacity in `[0.0, 1.0]`.

    Args:
        node_alpha (float | None): Optional global node fill opacity.

    Returns:
        float | None: Validated float in `[0.0, 1.0]` or `None`.

    Raises:
        TypeError: If `node_alpha` is neither `None` nor a real number.
        ValueError: If `node_alpha` lies outside `[0.0, 1.0]`.
    """
    if node_alpha is None:
        return None
    if isinstance(node_alpha, bool) or not isinstance(node_alpha, (int, float)):
        raise TypeError(
            f"node_alpha must be a float in [0.0, 1.0] or None, got "
            f"{node_alpha!r}."
        )
    val = float(node_alpha)
    if not (0.0 <= val <= 1.0):
        raise ValueError(
            f"node_alpha must lie in [0.0, 1.0], got {node_alpha!r}."
        )
    return val


def _apply_alpha_override(
    rgba: tuple[float, float, float, float],
    alpha_override: float | None,
) -> tuple[float, float, float, float]:
    """Replace the alpha channel of `rgba` when `alpha_override` is not None.

    Args:
        rgba (tuple[float, float, float, float]): Base `(r, g, b, a)` tuple.
        alpha_override (float | None): Optional explicit alpha in `[0.0, 1.0]`.

    Returns:
        tuple[float, float, float, float]: Resulting `(r, g, b, a)` tuple.
    """
    if alpha_override is None:
        return rgba
    return (rgba[0], rgba[1], rgba[2], alpha_override)


def _rgba_round_key(
    rgba: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Round an RGBA tuple to 4 decimal places for uniformity checks.

    Args:
        rgba (tuple[float, float, float, float]): Normalized RGBA tuple.

    Returns:
        tuple[float, float, float, float]: Rounded RGBA tuple.
    """
    return (
        round(float(rgba[0]), 4),
        round(float(rgba[1]), 4),
        round(float(rgba[2]), 4),
        round(float(rgba[3]), 4),
    )


def _resolve_legend_family_specs(
    node_color: Any,
    alpha_override: float | None,
    quivers: Sequence[Any] | None = None,
    panel_node_colors: Sequence[Any] | None = None,
) -> tuple[
    list[tuple[str, tuple[float, float, float, float], str]],
    bool,
]:
    """Compute legend swatch `(key, rgba, label)` triples from `node_color`.

    When `quivers` is supplied, inspects the rendered RGBA of every node across
    all plotted quivers: if all nodes of a family resolve to one uniform RGBA
    (including via scalar/tuple index keys and `alpha_override`), that exact
    RGBA is used for the legend swatch; if nodes within the same family receive
    conflicting per-node colors, that ambiguous family swatch is omitted.

    Args:
        node_color (Any): User `node_color` argument passed to `plot_quiver` or
            `plot_quivers`.
        alpha_override (float | None): Validated `node_alpha` override.
        quivers (Sequence[Any] | None, optional): Plotted `Quiver` instances
            used to verify actual rendered family colors. Defaults to `None`.
        panel_node_colors (Sequence[Any] | None, optional): Per-panel
            `node_color` specifications aligned with `quivers`. Defaults to
            `None`.

    Returns:
        tuple[list[tuple[str, tuple[float, float, float, float], str]], bool]:
        Ordered `(family_key, rgba, display_label)` triples and a boolean
        flag indicating whether `"U"` and `"SU"` use distinct colors.
    """
    col_u = _apply_alpha_override(_DEFAULT_MPL_USU_RGBA, alpha_override)
    col_su = _apply_alpha_override(_DEFAULT_MPL_USU_RGBA, alpha_override)
    col_so = _apply_alpha_override(_DEFAULT_MPL_SO_RGBA, alpha_override)
    col_usp = _apply_alpha_override(_DEFAULT_MPL_USP_RGBA, alpha_override)
    col_exc = _apply_alpha_override(_DEFAULT_MPL_EXC_RGBA, alpha_override)
    exc_cols: dict[str, tuple[float, float, float, float]] = dict.fromkeys(
        ("G2", "F4", "E6", "E7", "E8"), col_exc
    )

    rebal_col: tuple[float, float, float, float] | None = None
    explicit_split_u_su = False
    if isinstance(node_color, Mapping):
        parsed_map: dict[
            int | tuple[int, ...] | str,
            tuple[float, float, float, float],
        ] = {}
        for raw_k, raw_v in node_color.items():
            if raw_v is None:
                continue
            norm_k = _normalize_color_dict_key(raw_k)
            parsed_map[norm_k] = _apply_alpha_override(
                _parse_color_spec(raw_v)[0],
                alpha_override,
            )
        if "default" in parsed_map:
            col_u = col_su = col_so = col_usp = parsed_map["default"]
            exc_cols = dict.fromkeys(exc_cols, parsed_map["default"])
        if "gauge" in parsed_map:
            col_u = col_su = col_so = col_usp = parsed_map["gauge"]
            exc_cols = dict.fromkeys(exc_cols, parsed_map["gauge"])
        if "U/SU" in parsed_map:
            col_u = col_su = parsed_map["U/SU"]
        if "U" in parsed_map:
            col_u = parsed_map["U"]
        if "SU" in parsed_map:
            col_su = parsed_map["SU"]
        if "SO" in parsed_map:
            col_so = parsed_map["SO"]
        if "USp" in parsed_map:
            col_usp = parsed_map["USp"]
        for ek in ("G2", "F4", "E6", "E7", "E8"):
            if ek in parsed_map:
                exc_cols[ek] = parsed_map[ek]
        if "rebalancing" in parsed_map:
            rebal_col = parsed_map["rebalancing"]
        explicit_split_u_su = _rgba_round_key(col_u) != _rgba_round_key(col_su)
    elif isinstance(node_color, str) or _is_numeric_color_seq(node_color):
        unif = _apply_alpha_override(
            _parse_color_spec(node_color)[0],
            alpha_override,
        )
        col_u = col_su = col_so = col_usp = unif
        exc_cols = dict.fromkeys(exc_cols, unif)

    if not quivers:
        split_u_su = _rgba_round_key(col_u) != _rgba_round_key(col_su)
        if split_u_su:
            specs = [
                ("U", col_u, "U"),
                ("SU", col_su, "SU"),
                ("SO", col_so, "SO"),
                ("USp", col_usp, "USp"),
            ]
        else:
            specs = [
                ("U/SU", col_u, "U / SU"),
                ("SO", col_so, "SO"),
                ("USp", col_usp, "USp"),
            ]
        for ek in ("G2", "F4", "E6", "E7", "E8"):
            specs.append((ek, exc_cols[ek], ek))
        if rebal_col is not None:
            specs.append(("rebalancing", rebal_col, "Rebalancing"))
        return specs, split_u_su

    nc_list = (
        list(panel_node_colors)
        if panel_node_colors is not None
        else [node_color] * len(quivers)
    )
    obs_alg: dict[
        str, dict[tuple[float, float, float, float], tuple[float, ...]]
    ] = {}
    obs_rebal: dict[
        tuple[float, float, float, float], tuple[float, float, float, float]
    ] = {}
    any_rebal_rule = rebal_col is not None

    for q_item, nc_item in zip(quivers, nc_list, strict=True):
        ov_item = _resolve_node_color_overrides(q_item, nc_item)
        has_rebal_key = False
        explicit_ids: set[int] = set()
        if isinstance(nc_item, Mapping):
            for rk, rv in nc_item.items():
                if rv is None:
                    continue
                nk = _normalize_color_dict_key(rk)
                if nk == "rebalancing":
                    has_rebal_key = True
                    any_rebal_rule = True
                elif isinstance(nk, int):
                    explicit_ids.add(nk)
                elif isinstance(nk, tuple):
                    explicit_ids.update(nk)
        for nid, data in q_item.graph.nodes(data=True):
            nd = data["data"]
            if nid in ov_item:
                base_c = ov_item[nid][0]
            elif nd.algebra == "SO":
                base_c = _DEFAULT_MPL_SO_RGBA
            elif nd.algebra == "USp":
                base_c = _DEFAULT_MPL_USP_RGBA
            elif nd.algebra in ("G2", "F4", "E6", "E7", "E8"):
                base_c = _DEFAULT_MPL_EXC_RGBA
            else:
                base_c = _DEFAULT_MPL_USU_RGBA
            eff_c = _apply_alpha_override(base_c, alpha_override)
            rkey = _rgba_round_key(eff_c)
            is_reb = bool(getattr(nd, "is_rebalancing", False))
            if is_reb and has_rebal_key:
                if nid not in explicit_ids:
                    obs_rebal[rkey] = eff_c
                continue
            obs_alg.setdefault(nd.algebra, {})[rkey] = eff_c

    fallback_map: dict[str, tuple[float, float, float, float]] = {
        "U": col_u,
        "SU": col_su,
        "SO": col_so,
        "USp": col_usp,
        **exc_cols,
    }
    resolved_alg: dict[str, tuple[float, float, float, float] | None] = {}
    for alg_k, fb_col in fallback_map.items():
        seen = obs_alg.get(alg_k)
        if not seen:
            resolved_alg[alg_k] = fb_col
        elif len(seen) == 1:
            resolved_alg[alg_k] = next(iter(seen.values()))
        else:
            resolved_alg[alg_k] = None

    u_col_r = resolved_alg["U"]
    su_col_r = resolved_alg["SU"]
    u_seen = bool(obs_alg.get("U"))
    su_seen = bool(obs_alg.get("SU"))
    specs_out: list[tuple[str, tuple[float, float, float, float], str]] = []

    if u_col_r is None and su_col_r is None:
        split_u_su = True
    elif u_col_r is None and su_col_r is not None:
        split_u_su = True
        specs_out.append(("SU", su_col_r, "SU"))
    elif u_col_r is not None and su_col_r is None:
        split_u_su = True
        specs_out.append(("U", u_col_r, "U"))
    elif u_col_r is not None and su_col_r is not None:
        if u_seen and not su_seen and not explicit_split_u_su:
            split_u_su = False
            specs_out.append(("U/SU", u_col_r, "U / SU"))
        elif su_seen and not u_seen and not explicit_split_u_su:
            split_u_su = False
            specs_out.append(("U/SU", su_col_r, "U / SU"))
        elif _rgba_round_key(u_col_r) != _rgba_round_key(su_col_r):
            split_u_su = True
            specs_out.append(("U", u_col_r, "U"))
            specs_out.append(("SU", su_col_r, "SU"))
        else:
            split_u_su = False
            specs_out.append(("U/SU", u_col_r, "U / SU"))
    else:
        split_u_su = False

    for fam_k in ("SO", "USp", "G2", "F4", "E6", "E7", "E8"):
        c_val = resolved_alg[fam_k]
        if c_val is not None:
            specs_out.append((fam_k, c_val, fam_k))

    if len(obs_rebal) == 1:
        specs_out.append(
            ("rebalancing", next(iter(obs_rebal.values())), "Rebalancing")
        )
    elif len(obs_rebal) == 0 and any_rebal_rule and rebal_col is not None:
        specs_out.append(("rebalancing", rebal_col, "Rebalancing"))

    return specs_out, split_u_su


def _safe_plt_show(fig: Figure | None = None) -> None:
    """Invoke `plt.show()` and release figure handles on headless backends.

    Args:
        fig (Figure | None, optional): Target Matplotlib `Figure` to close when
            running under a headless file backend (`Agg`, `PDF`, `SVG`, etc.).
            Defaults to `None`.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*non-interactive.*",
            category=UserWarning,
        )
        plt.show()
    if (
        fig is not None
        and matplotlib.get_backend().lower() in _HEADLESS_BACKENDS
    ):
        plt.close(fig)


def _angular_diff(angle_a: float, angle_b: float) -> float:
    """Compute shortest unsigned angular separation in `[0, pi]`.

    Args:
        angle_a (float): First angle in radians.
        angle_b (float): Second angle in radians.

    Returns:
        float: Unsigned angular separation in radians within `[0, pi]`.
    """
    return abs((angle_a - angle_b + math.pi) % (2.0 * math.pi) - math.pi)


def _largest_gap_midpoint(
    angles: list[float],
    nearby_obstacles: list[tuple[float, float]],
    r_px: float,
) -> tuple[float, float]:
    """Select the midpoint of the widest angular gap with crowd avoidance.

    Args:
        angles (list[float]): Obstacle angles in `[0, 2*pi)`.
        nearby_obstacles (list[tuple[float, float]]): Non-adjacent nearby node
            `(angle_rad, dist_px)` pairs.
        r_px (float): Target node radius in display pixels.

    Returns:
        tuple[float, float]: Selected `(theta_rad, gap_rad)` pair.
    """
    sorted_angs = sorted(angles)
    best_score = -1e9
    best_mid = 0.5 * math.pi
    best_gap = 2.0 * math.pi
    n_angs = len(sorted_angs)
    for idx, a1 in enumerate(sorted_angs):
        a2 = (
            sorted_angs[idx + 1]
            if idx + 1 < n_angs
            else sorted_angs[0] + 2.0 * math.pi
        )
        gap = a2 - a1
        mid = (a1 + 0.5 * gap) % (2.0 * math.pi)
        # Penalize gap midpoints within ~37 deg (0.65 rad) of a non-adjacent
        # node closer than 4.2 node radii, and add a +0.08 upward tie-breaker
        # (`cos(mid - pi/2)`) favoring +90 deg (top) on symmetric gaps.
        penalty = 0.0
        for ang_w, dist_px in nearby_obstacles:
            adiff = _angular_diff(mid, ang_w)
            if adiff < 0.65 and dist_px < 4.2 * r_px:
                penalty += 0.6 * (1.0 - adiff / 0.65)
        score = gap + 0.08 * math.cos(mid - 0.5 * math.pi) - penalty
        if score > best_score:
            best_score = score
            best_mid = mid
            best_gap = gap
    return best_mid, best_gap


def _choose_self_loop_angle(
    ax: Any,
    graph: Any,
    pos: Mapping[int, tuple[float, float]],
    node_id: int,
    node_radius_pt: float,
) -> tuple[float, float]:
    """Choose optimal screen-space outward angle and scale for a self-loop.

    Projects incident edges and nearby nodes into display coordinates so
    anisotropic `xlim`/`ylim` ranges are respected. Isolated nodes default to
    `+90 deg` (top), degree-1 leaf nodes point radially outward opposite their
    single incident edge, and degree `>= 2` nodes select the midpoint of the
    widest angular gap with an upward symmetry-breaking tie-breaker.

    Args:
        ax (Any): Target Matplotlib `Axes` with initialized data limits.
        graph (Any): Underlying NetworkX quiver graph.
        pos (Mapping[int, tuple[float, float]]): Node coordinate mapping.
        node_id (int): Target node carrying the self-loop.
        node_radius_pt (float): Physical marker radius of `node_id` in points.

    Returns:
        tuple[float, float]: Outward angle `theta` in radians and adaptive
        crowd scale factor `kappa` in `[0.75, 1.0]`.
    """
    fig = ax.figure
    dpi = float(fig.dpi) if fig is not None else 100.0
    r_px = max(node_radius_pt * dpi / 72.0, 1.0)
    p_u = ax.transData.transform(pos[node_id])

    inc_angles: list[float] = []
    inc_set: set[int] = set()
    for nbr in graph.neighbors(node_id):
        if nbr == node_id or nbr not in pos:
            continue
        inc_set.add(nbr)
        p_v = ax.transData.transform(pos[nbr])
        dx_px = float(p_v[0] - p_u[0])
        dy_px = float(p_v[1] - p_u[1])
        if math.hypot(dx_px, dy_px) > 1e-6:
            ang = math.atan2(dy_px, dx_px) % (2.0 * math.pi)
            if all(_angular_diff(ang, prev) > 1e-4 for prev in inc_angles):
                inc_angles.append(ang)

    nearby_obstacles: list[tuple[float, float]] = []
    all_other_nodes: list[tuple[float, float]] = []
    for other_id, xy in pos.items():
        if other_id == node_id:
            continue
        p_w = ax.transData.transform(xy)
        dx_px = float(p_w[0] - p_u[0])
        dy_px = float(p_w[1] - p_u[1])
        dist_px = math.hypot(dx_px, dy_px)
        if dist_px > 1e-6:
            ang_w = math.atan2(dy_px, dx_px) % (2.0 * math.pi)
            all_other_nodes.append((ang_w, dist_px))
            if other_id not in inc_set and dist_px < 4.5 * r_px:
                nearby_obstacles.append((ang_w, dist_px))

    if len(inc_angles) == 0:
        theta_star = 0.5 * math.pi
        max_gap = 2.0 * math.pi
        top_blocked = any(
            _angular_diff(ang_w, theta_star) < 0.75
            for ang_w, _ in nearby_obstacles
        )
        if top_blocked:
            obs_angs = [ang_w for ang_w, _ in nearby_obstacles]
            if len(obs_angs) == 1:
                theta_star = (obs_angs[0] + math.pi) % (2.0 * math.pi)
            else:
                theta_star, max_gap = _largest_gap_midpoint(obs_angs, [], r_px)
    elif len(inc_angles) == 1:
        opp = (inc_angles[0] + math.pi) % (2.0 * math.pi)
        opp_blocked = any(
            _angular_diff(ang_w, opp) < 0.65 and dist_px < 3.8 * r_px
            for ang_w, dist_px in nearby_obstacles
        )
        if not opp_blocked:
            theta_star = opp
            max_gap = 2.0 * math.pi
        else:
            combined = inc_angles + [ang_w for ang_w, _ in nearby_obstacles]
            theta_star, max_gap = _largest_gap_midpoint(combined, [], r_px)
    else:
        theta_star, max_gap = _largest_gap_midpoint(
            inc_angles, nearby_obstacles, r_px
        )

    kappa = 1.0
    if max_gap < 0.5 * math.pi:
        kappa = min(kappa, max(0.75, max_gap / (0.5 * math.pi)))
    for ang_w, dist_px in all_other_nodes:
        if _angular_diff(theta_star, ang_w) < 0.78 and dist_px < 3.6 * r_px:
            kappa = min(kappa, max(0.75, dist_px / (3.6 * r_px)))
    return theta_star, kappa


def _draw_self_loop(
    ax: Any,
    pos_xy: tuple[float, float] | list[float],
    node_area: float = 900.0,
    theta: float = 0.5 * math.pi,
    scale: float = 1.0,
    weight: Any = 1,
    edge_color: str = "black",
    edge_width: float = 1.5,
    font_size: int = 10,
    algebra: str | None = None,
) -> tuple[float, float]:
    """Draw a compact physical-point circular self-loop hugging a node rim.

    Uses a composite `dpi_scale_trans + ScaledTranslation` transform so the
    circular ring maintains exact physical proportions relative to `node_area`
    regardless of figure aspect ratio or `xlim`/`ylim` scaling.

    Args:
        ax (Any): Matplotlib Axes instance.
        pos_xy (tuple[float, float] | list[float]): Node `(x, y)` coordinates.
        node_area (float): Marker area of the host node in `pt^2`. Defaults to
            `900.0`.
        theta (float): Outward loop direction in radians. Defaults to `pi / 2`.
        scale (float): Crowd scaling factor in `[0.75, 1.0]`. Defaults to `1.0`.
        weight (Any): Loop multiplicity or charge tuple. Defaults to `1`.
        edge_color (str): Stroke color of the loop arc. Defaults to `"black"`.
        edge_width (float): Stroke width of the loop arc in points. Defaults to
            `1.5`.
        font_size (int): Font size for loop multiplicity text. Defaults to `10`.
        algebra (str | None, optional): Host node algebra used to unpack and
            format representation channels. Defaults to `None`.

    Returns:
        tuple[float, float]: Physical `(radial_reach_pt, half_width_pt)` from
        the node center for anti-clipping viewport padding.
    """
    from .physics import _unpack_self_loop_channels

    x_u, y_u = float(pos_xy[0]), float(pos_xy[1])
    # Physical-point ring geometry: `d_center - r_loop = 0.53 * r_node` keeps
    # the inner loop arc outside the marker center, while clipping at
    # `r_clip = 0.95 * r_node` terminates the stroke cleanly inside the rim.
    r_node = max(0.5 * math.sqrt(max(float(node_area), 16.0)), 2.0)
    r_loop = 0.62 * scale * r_node
    d_center = (0.53 + 0.62 * scale) * r_node
    r_clip = 0.95 * r_node

    cos_alpha = (d_center**2 + r_loop**2 - r_clip**2) / (
        2.0 * d_center * r_loop
    )
    cos_alpha = max(-0.999, min(0.999, cos_alpha))
    half_span_deg = math.degrees(math.pi - math.acos(cos_alpha))
    theta_deg = math.degrees(theta)

    base_arc = Path.arc(theta_deg - half_span_deg, theta_deg + half_span_deg)
    cx_pt = d_center * math.cos(theta)
    cy_pt = d_center * math.sin(theta)
    arc_pts = (
        Affine2D()
        .scale(r_loop)
        .translate(cx_pt, cy_pt)
        .transform_path(base_arc)
    )

    fig = ax.figure
    offset_trans = (
        Affine2D().scale(1.0 / 72.0)
        + fig.dpi_scale_trans
        + ScaledTranslation(x_u, y_u, ax.transData)
    )
    patch = PathPatch(
        arc_pts,
        facecolor="none",
        edgecolor=edge_color,
        lw=edge_width,
        capstyle="round",
        joinstyle="round",
        zorder=2,
        transform=offset_trans,
    )
    ax.add_patch(patch)

    label_extra_pt = 0.0
    channels = [
        ch for ch in _unpack_self_loop_channels(weight, algebra) if ch[0] > 0
    ]
    w_str = ""
    if channels:
        short_map = {
            "adjoint": "adj",
            "antisymmetric": "asym",
            "symmetric": "sym",
            "determinant": "det",
            "fundamental": "fund",
            "antifundamental": "antifund",
        }
        default_rep = "antisymmetric" if algebra == "USp" else "adjoint"
        if len(channels) == 1:
            m0, q0, r0, tr0 = channels[0]
            is_plain_default = (
                m0 == 1 and abs(q0) == 1 and not tr0 and r0 is None
            )
            if not is_plain_default:
                if r0 is None and abs(q0) == 1:
                    w_str = str(m0)
                elif r0 is None:
                    w_str = f"{m0}x({q0},{q0})" if m0 > 1 else f"{q0},{q0}"
                else:
                    sr0 = short_map.get(r0, r0)
                    if tr0:
                        sr0 += "(tr)"
                    if abs(q0) != 1:
                        sr0 += f"(q={q0})"
                    if m0 > 1:
                        w_str = f"{m0}x{sr0}"
                    elif r0 == default_rep and not tr0 and abs(q0) == 1:
                        w_str = sr0
                    else:
                        w_str = sr0
        else:
            parts: list[str] = []
            for mc, qc, rc, trc in channels:
                if rc is None and abs(qc) == 1:
                    sr_c = "asym" if algebra == "USp" else "adj"
                    if trc:
                        sr_c += "(tr)"
                    parts.append(f"{mc}x{sr_c}" if mc > 1 else sr_c)
                elif rc is None:
                    parts.append(
                        f"{mc}x({qc},{qc})" if mc > 1 else f"({qc},{qc})"
                    )
                else:
                    sr_c = short_map.get(rc, rc)
                    if trc:
                        sr_c += "(tr)"
                    if abs(qc) != 1:
                        sr_c += f"(q={qc})"
                    parts.append(f"{mc}x{sr_c}" if mc > 1 else sr_c)
            w_str = "+".join(parts)

    if w_str:
        eff_fs = max(font_size - 1, 6)
        lbl_dist = d_center + r_loop + 0.55 * eff_fs + 2.0
        ax.annotate(
            w_str,
            xy=(x_u, y_u),
            xytext=(
                lbl_dist * math.cos(theta),
                lbl_dist * math.sin(theta),
            ),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=eff_fs,
            color=edge_color,
            zorder=4,
        )
        label_extra_pt = 1.1 * eff_fs + 3.0

    return d_center + r_loop + label_extra_pt, r_loop


def _expand_axes_for_self_loops(
    ax: Any,
    loop_extents: list[tuple[tuple[float, float], float, float, float, float]],
) -> None:
    """Widen `xlim` and `ylim` if any self-loop tip approaches the axes frame.

    Args:
        ax (Any): Matplotlib Axes instance.
        loop_extents (list[tuple]): Entries `(pos_xy, theta, reach_pt,
            half_width_pt, r_node_pt)` for each rendered self-loop.
    """
    if not loop_extents:
        return
    fig = ax.figure
    dpi = float(fig.dpi) if fig is not None else 100.0
    bbox = ax.get_window_extent()
    w_px = float(bbox.width)
    h_px = float(bbox.height)
    if w_px <= 10.0 or h_px <= 10.0:
        return

    x0, x1 = (float(v) for v in ax.get_xlim())
    y0, y1 = (float(v) for v in ax.get_ylim())
    if x1 <= x0 or y1 <= y0:
        return

    x_reqs: list[tuple[float, float, float]] = []
    y_reqs: list[tuple[float, float, float]] = []
    for (xu, yu), theta, reach_pt, hw_pt, r_node_pt in loop_extents:
        pad_pt = max(0.75 * r_node_pt, 6.0)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        ext_left_pt = (
            max(
                r_node_pt,
                -cos_t * reach_pt + abs(sin_t) * hw_pt,
            )
            + pad_pt
        )
        ext_right_pt = (
            max(
                r_node_pt,
                cos_t * reach_pt + abs(sin_t) * hw_pt,
            )
            + pad_pt
        )
        ext_bot_pt = (
            max(
                r_node_pt,
                -sin_t * reach_pt + abs(cos_t) * hw_pt,
            )
            + pad_pt
        )
        ext_top_pt = (
            max(
                r_node_pt,
                sin_t * reach_pt + abs(cos_t) * hw_pt,
            )
            + pad_pt
        )

        # Cap fractional viewport reserve at 0.42 (< 0.5) so `1 - a_side` stays
        # bounded away from zero even on narrow subplots.
        a_l = min((ext_left_pt * dpi / 72.0) / w_px, 0.42)
        a_r = min((ext_right_pt * dpi / 72.0) / w_px, 0.42)
        a_b = min((ext_bot_pt * dpi / 72.0) / h_px, 0.42)
        a_t = min((ext_top_pt * dpi / 72.0) / h_px, 0.42)
        x_reqs.append((float(xu), a_l, a_r))
        y_reqs.append((float(yu), a_b, a_t))

    # Two fixed-point passes couple opposite-side expansions (`x0` <-> `x1`,
    # `y0` <-> `y1`) so widening one margin preserves the opposite reserve.
    for _ in range(2):
        for xu, a_l, a_r in x_reqs:
            if xu - x0 < a_l * (x1 - x0):
                x0 = (xu - a_l * x1) / (1.0 - a_l)
            if x1 - xu < a_r * (x1 - x0):
                x1 = (xu - a_r * x0) / (1.0 - a_r)
        for yu, a_b, a_t in y_reqs:
            if yu - y0 < a_b * (y1 - y0):
                y0 = (yu - a_b * y1) / (1.0 - a_b)
            if y1 - yu < a_t * (y1 - y0):
                y1 = (yu - a_t * y0) / (1.0 - a_t)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


def _try_star_quiver_layout(
    quiver: Any,
    simple_g: Any,
) -> dict[int, tuple[float, float]] | None:
    """Compute a radial/Dynkin star layout when the gauge graph is a 1-hub star.

    Places the unique degree-`k` (`k >= 3`) gauge hub at `(0.0, 0.0)` and steps
    outward along each linear gauge leg with unit spacing `1.0` (`180, 0, +90`
    degrees for `k == 3`, `180, 0, 90, 270` degrees for `k == 4`, and
    `2 * pi * j / k` for `k >= 5`). Degree-1 flavor framing boxes are placed at
    distance `1.0` without colliding with leg nodes.

    Args:
        quiver (Any): Target `Quiver` or `CoreQuiver` instance.
        simple_g (Any): Connected loop-free graph of `quiver`.

    Returns:
        dict[int, tuple[float, float]] | None: Deterministic star coordinates
        if `quiver` is a single-hub star tree, else `None`.
    """
    node_ids = sorted(quiver.graph.nodes())
    gauge_ids = [
        i for i in node_ids if not quiver.graph.nodes[i]["data"].is_flavor
    ]
    flavor_ids = [
        i for i in node_ids if quiver.graph.nodes[i]["data"].is_flavor
    ]
    if len(gauge_ids) < 4:
        return None

    gauge_set = set(gauge_ids)
    flavors_by_gauge: dict[int, list[int]] = {}
    for fid in flavor_ids:
        if simple_g.degree(fid) != 1:
            return None
        g_nbr = next(iter(simple_g.neighbors(fid)))
        if g_nbr not in gauge_set:
            return None
        flavors_by_gauge.setdefault(g_nbr, []).append(fid)

    g_sub = simple_g.subgraph(gauge_ids)
    if (
        g_sub.number_of_edges() != len(gauge_ids) - 1
        or not nx.is_connected(g_sub)
    ):
        return None

    hubs = [u for u, deg in g_sub.degree() if deg >= 3]
    if len(hubs) != 1:
        return None
    hub = hubs[0]
    k = int(g_sub.degree(hub))

    legs: list[list[int]] = []
    for start_u in sorted(g_sub.neighbors(hub)):
        leg = [start_u]
        prev = hub
        curr = start_u
        while True:
            nxt_list = [
                nb for nb in sorted(g_sub.neighbors(curr)) if nb != prev
            ]
            if not nxt_list:
                break
            prev, curr = curr, nxt_list[0]
            leg.append(curr)
        legs.append(leg)

    def _hub_edge_mult(u_leg: int) -> int:
        """Return integer multiplicity on edge `(hub, u_leg)` for leg sorting.

        Args:
            u_leg (int): First vertex of a star leg adjacent to `hub`.

        Returns:
            int: Edge multiplicity weight (default `1`).
        """
        if not quiver.graph.has_edge(hub, u_leg):
            return 1
        w_raw = quiver.graph.edges[hub, u_leg].get("weight", 1)
        if isinstance(w_raw, (int, float)) and not isinstance(w_raw, bool):
            return int(w_raw)
        if isinstance(w_raw, tuple) and w_raw:
            first = w_raw[0]
            if isinstance(first, int) and not isinstance(first, bool):
                return first
        return 1

    legs.sort(key=lambda lg: (-len(lg), -_hub_edge_mult(lg[0]), lg[0]))
    if k == 3:
        leg_angles = [math.pi, 0.0, 0.5 * math.pi]
    elif k == 4:
        leg_angles = [math.pi, 0.0, 0.5 * math.pi, 1.5 * math.pi]
    else:
        leg_angles = [2.0 * math.pi * j / k for j in range(k)]

    r_base = max(1.0, 0.5 / math.sin(math.pi / k))
    pos: dict[int, tuple[float, float]] = {hub: (0.0, 0.0)}
    node_leg_info: dict[int, tuple[float, int, int]] = {}
    for theta_j, leg in zip(leg_angles, legs, strict=True):
        cos_t = math.cos(theta_j)
        sin_t = math.sin(theta_j)
        leg_len = len(leg)
        for step_idx, nid in enumerate(leg, start=1):
            r_step = r_base + (step_idx - 1) * 1.0
            pos[nid] = (r_step * cos_t, r_step * sin_t)
            node_leg_info[nid] = (theta_j, step_idx, leg_len)

    def _min_dist_to_placed(cx: float, cy: float) -> float:
        """Return minimum Euclidean distance from `(cx, cy)` to `pos`.

        Args:
            cx (float): Candidate x-coordinate.
            cy (float): Candidate y-coordinate.

        Returns:
            float: Minimum distance to any already placed node.
        """
        return min(
            math.hypot(cx - px, cy - py) for px, py in pos.values()
        )

    for gid, fids in sorted(flavors_by_gauge.items()):
        gx, gy = pos[gid]
        if gid == hub:
            ang_hub, _ = _largest_gap_midpoint(
                [a % (2.0 * math.pi) for a in leg_angles], [], 1.0
            )
            r_fl = max(1.0, r_base)
            for idx_f, fid in enumerate(fids):
                off_ang = (idx_f - 0.5 * (len(fids) - 1)) * 0.46
                ang_f = ang_hub + off_ang
                cand_x = gx + r_fl * math.cos(ang_f)
                cand_y = gy + r_fl * math.sin(ang_f)
                if _min_dist_to_placed(cand_x, cand_y) < 0.75:
                    cand_x = gx + (r_fl + 0.65) * math.cos(ang_f)
                    cand_y = gy + (r_fl + 0.65) * math.sin(ang_f)
                pos[fid] = (cand_x, cand_y)
            continue

        theta_j, step_idx, leg_len = node_leg_info[gid]
        ux, uy = math.cos(theta_j), math.sin(theta_j)
        nx_a, ny_a = -uy, ux
        nx_b, ny_b = uy, -ux
        if step_idx == leg_len and len(fids) == 1:
            out_x, out_y = gx + ux, gy + uy
            if _min_dist_to_placed(out_x, out_y) >= 0.92:
                pos[fids[0]] = (out_x, out_y)
                continue

        d_a = _min_dist_to_placed(gx + nx_a, gy + ny_a)
        d_b = _min_dist_to_placed(gx + nx_b, gy + ny_b)
        perp_dirs = (
            [(nx_a, ny_a), (nx_b, ny_b)]
            if d_a >= d_b
            else [(nx_b, ny_b), (nx_a, ny_a)]
        )
        for idx_f, fid in enumerate(fids):
            px_d, py_d = perp_dirs[idx_f % 2]
            tang_shift = (idx_f // 2) * 0.55
            pos[fid] = (
                gx + px_d + tang_shift * ux,
                gy + py_d + tang_shift * uy,
            )

    return pos


def _normalize_component_edge_scale(
    sub_g: Any,
    sub_pos: dict[int, tuple[float, float]],
) -> dict[int, tuple[float, float]]:
    """Rescale a tree component layout when edge length drifts from unit scale.

    Preserves 2-node horizontal components (`dist == 1.8`) and non-tree
    components refined by `_refine_nontree_positions` (`min_dist >= 1.45`).

    Args:
        sub_g (Any): Induced NetworkX graph of the component.
        sub_pos (dict[int, tuple[float, float]]): Raw component node positions.

    Returns:
        dict[int, tuple[float, float]]: Rescaled component node positions.
    """
    non_loop_edges = [
        (u, v)
        for u, v in sub_g.edges()
        if u != v and u in sub_pos and v in sub_pos
    ]
    if not non_loop_edges:
        return sub_pos
    if len(sub_pos) >= 3 and len(non_loop_edges) >= len(sub_pos):
        return sub_pos
    edge_lengths = [
        math.hypot(
            sub_pos[u][0] - sub_pos[v][0],
            sub_pos[u][1] - sub_pos[v][1],
        )
        for u, v in non_loop_edges
    ]
    avg_len = sum(edge_lengths) / len(edge_lengths)
    if avg_len <= 1e-6 or 0.85 <= avg_len <= 1.95:
        return sub_pos
    factor = 1.0 / avg_len
    return {
        nid: (xy[0] * factor, xy[1] * factor) for nid, xy in sub_pos.items()
    }


def _resolve_quiver_layout(
    quiver: Quiver,
    layout: str | dict[int, tuple[float, float]] = "auto",
    layout_seed: int = 42,
) -> dict[int, tuple[float, float]]:
    """Compute 2D node positions for a quiver graph.

    Args:
        quiver (Quiver): The quiver graph to lay out.
        layout (str | dict[int, tuple[float, float]]): Layout algorithm name
            (`"auto"`, `"linear"`, `"kamada_kawai"`, `"spring"`, `"spectral"`,
            `"circular"`) or explicit coordinate dictionary. Defaults to
            `"auto"`.
        layout_seed (int): Random seed for spring layout. Defaults to 42.

    Returns:
        dict[int, tuple[float, float]]: Mapping `{node_id: (x, y)}`.

    Raises:
        ValueError: If `layout` is not a recognized layout mode or
            dictionary.
    """
    if isinstance(layout, dict):
        return {int(k): (float(v[0]), float(v[1])) for k, v in layout.items()}

    mode = layout.lower().strip()
    if mode not in (
        "auto",
        "linear",
        "kamada_kawai",
        "spring",
        "spectral",
        "circular",
    ):
        raise ValueError(
            f"Unsupported layout {layout!r}. Expected 'auto', 'linear', "
            "'kamada_kawai', 'spring', 'spectral', 'circular', or a dict."
        )

    if hasattr(quiver, "to_packed_quiver"):
        quiver = quiver.to_packed_quiver()

    if quiver.n == 0:
        return {}
    if quiver.n == 1:
        only_id = next(iter(quiver.graph.nodes()))
        return {only_id: (0.0, 0.0)}

    simple_g = quiver.graph.copy()
    for u in list(simple_g.nodes()):
        if simple_g.has_edge(u, u):
            simple_g.remove_edge(u, u)
    hyperedges = getattr(quiver, "hyperedges", [])
    for he in hyperedges:
        he_nodes = [u for u in he.get("nodes", ()) if u in simple_g]
        for i_a in range(len(he_nodes)):
            for i_b in range(i_a + 1, len(he_nodes)):
                simple_g.add_edge(he_nodes[i_a], he_nodes[i_b])

    if mode != "circular" and not nx.is_connected(simple_g):
        comp_layouts: list[dict[int, tuple[float, float]]] = []
        for comp in sorted(nx.connected_components(simple_g), key=min):
            c_nodes = sorted(comp)
            sub_q, inv_map = _extract_component_core_quiver(quiver, c_nodes)
            sub_pos = _resolve_quiver_layout(
                sub_q, layout=mode, layout_seed=layout_seed
            )
            sub_pos = _normalize_component_edge_scale(sub_q.graph, sub_pos)
            comp_layouts.append(
                {inv_map[loc_id]: xy for loc_id, xy in sub_pos.items()}
            )
        return _pack_component_positions(comp_layouts, gap=1.8)

    if len(simple_g) == 2 and mode != "circular":
        n_a, n_b = sorted(simple_g.nodes())
        return {int(n_a): (-0.9, 0.0), int(n_b): (0.9, 0.0)}

    if mode == "linear" and not hyperedges:
        pos = _compute_tikz_positions(quiver, scale=1.0)
        if pos:
            return pos

    if mode == "auto":
        gauge_ids = [
            i
            for i in sorted(quiver.graph.nodes())
            if not quiver.graph.nodes[i]["data"].is_flavor
        ]
        g_sub = simple_g.subgraph(gauge_ids)
        degs = dict(g_sub.degree())
        is_linear_gauge = not hyperedges and (
            len(gauge_ids) <= 1
            or (
                g_sub.number_of_edges() == len(gauge_ids) - 1
                and all(d <= 2 for d in degs.values())
                and sum(1 for d in degs.values() if d == 1) == 2
            )
        )
        if is_linear_gauge:
            return _compute_tikz_positions(quiver, scale=1.0)
        if not hyperedges:
            star_pos = _try_star_quiver_layout(quiver, simple_g)
            if star_pos is not None:
                return star_pos
        raw = nx.kamada_kawai_layout(simple_g, weight=None)
        pos_kk = {int(k): (float(v[0]), float(v[1])) for k, v in raw.items()}
        return _refine_nontree_positions(simple_g, pos_kk, unit_scale=1.0)

    if mode == "kamada_kawai":
        raw = nx.kamada_kawai_layout(simple_g, weight=None)
        pos_kk = {int(k): (float(v[0]), float(v[1])) for k, v in raw.items()}
        return _refine_nontree_positions(simple_g, pos_kk, unit_scale=1.0)
    if mode == "spring":
        raw = nx.spring_layout(simple_g, seed=layout_seed, weight=None)
        pos_sp = {int(k): (float(v[0]), float(v[1])) for k, v in raw.items()}
        return _refine_nontree_positions(simple_g, pos_sp, unit_scale=1.0)
    if mode == "spectral":
        raw = nx.spectral_layout(simple_g, weight=None)
        return {int(k): (float(v[0]), float(v[1])) for k, v in raw.items()}
    raw = nx.circular_layout(simple_g)
    return {int(k): (float(v[0]), float(v[1])) for k, v in raw.items()}


def _format_node_plot_label(node_id: int, node: Any, label: str) -> Any:
    """Format the text label for a quiver node according to `label` mode.

    Args:
        node_id (int): Integer node identifier in the quiver graph.
        node (Any): `QuiverNode` data instance.
        label (str): Label mode (`"N"`, `"rank"`, `"algebra"`, `"index"`,
            `"excess"`, `"excess_number"`, `"cluster"`, or `"count"`).

    Returns:
        Any: Formatted display value or string for the node.

    Raises:
        ValueError: If `label` is not a supported label mode.
    """
    mode = label.strip()
    core_lbl = node.label.strip("[]")
    if mode == "N":
        if node.algebra in ("G2", "F4", "E6", "E7", "E8"):
            return core_lbl
        return node.N
    if mode == "rank":
        return node.rank
    if mode == "algebra":
        return core_lbl
    if mode == "index":
        return f"#{node_id}: {core_lbl}"
    if mode == "excess":
        if node.is_flavor:
            return core_lbl
        return f"{core_lbl}\ne={node.excess_number}"
    if mode == "excess_number":
        return (
            node.excess_number
            if node.excess_number is not None
            else f"[{node.N}]"
        )
    if mode == "cluster":
        return node.cluster
    if mode == "count":
        return node_id
    raise ValueError(
        f"Unsupported label mode {label!r}. Expected 'N', 'algebra', "
        "'index', 'excess', 'rank', 'excess_number', 'cluster', or 'count'."
    )


def _resolve_node_sizes(
    graph_nodes: list[int],
    target_nodes: list[int],
    node_size: int | float | Sequence[int | float] | dict[int, int | float],
    override_size: int | float | None = None,
) -> int | float | list[int | float]:
    """Resolve uniform or per-node marker areas for a target subset of nodes.

    Args:
        graph_nodes (list[int]): Ordered list of all node indices in the quiver.
        target_nodes (list[int]): Subset of node indices to resolve sizes for.
        node_size (int | float | Sequence | dict): Uniform marker area in
            `pt^2`, sequence aligned with `graph_nodes`, or `{node_id: area}`
            mapping.
        override_size (int | float | None, optional): Explicit uniform override
            (used for `flavor_node_size`). Defaults to `None`.

    Returns:
        int | float | list[int | float]: Scalar or per-node list of marker
        areas.

    Raises:
        ValueError: If `node_size` is a sequence whose length does not match
            `len(graph_nodes)`.
    """
    if override_size is not None:
        return override_size
    if isinstance(node_size, (int, float)):
        return node_size
    if isinstance(node_size, dict):
        return [node_size.get(n, 900) for n in target_nodes]
    seq = list(node_size)
    if len(seq) != len(graph_nodes):
        raise ValueError(
            f"Sequence node_size length ({len(seq)}) must match the number of "
            f"quiver nodes ({len(graph_nodes)})."
        )
    size_map = dict(zip(graph_nodes, seq, strict=True))
    return [size_map[n] for n in target_nodes]


def _draw_nsl_quiver_bond(
    ax: Any,
    p_u: tuple[float, float],
    p_v: tuple[float, float],
    q_u: int,
    q_v: int,
    *,
    r_node_pt: float,
    edge_color: Any,
    edge_width: float,
) -> None:
    """Draw a double or triple non-simply-laced bond with long-to-short arrow.

    For an unpacked unit-multiplicity channel `(1, q_u, q_v)` with
    `sorted((q_u, q_v)) in ([1, 2], [1, 3])`, draws `k = max(q_u, q_v)`
    parallel offset segments and a midpoint chevron pointing from the long
    root (`q > 1`) toward the short root (`q == 1`).

    Args:
        ax (Any): Target Matplotlib `Axes`.
        p_u (tuple[float, float]): Data `(x, y)` coordinates of node `u`.
        p_v (tuple[float, float]): Data `(x, y)` coordinates of node `v`.
        q_u (int): Directed charge magnitude at node `u`.
        q_v (int): Directed charge magnitude at node `v`.
        r_node_pt (float): Representative endpoint marker radius in points.
        edge_color (Any): Stroke color for bond lines and chevron.
        edge_width (float): Stroke width in points.
    """
    xu, yu = float(p_u[0]), float(p_u[1])
    xv, yv = float(p_v[0]), float(p_v[1])
    dx = xv - xu
    dy = yv - yu
    dist = math.hypot(dx, dy)
    if dist <= 1e-12:
        return

    tx = dx / dist
    ty = dy / dist
    nx_v = -ty
    ny_v = tx

    k_bond = max(int(q_u), int(q_v))
    scale = min(1.0, max(r_node_pt / 11.0, 0.42))
    offsets_pt = (
        [-2.2 * scale, 2.2 * scale]
        if k_bond == 2
        else [-3.2 * scale, 0.0, 3.2 * scale]
    )
    lw = edge_width * 0.92 if k_bond >= 3 else edge_width
    fig = ax.figure

    for off_pt in offsets_pt:
        trans = ax.transData + ScaledTranslation(
            nx_v * off_pt / 72.0,
            ny_v * off_pt / 72.0,
            fig.dpi_scale_trans,
        )
        line = Line2D(
            [xu, xv],
            [yu, yv],
            color=edge_color,
            linewidth=lw,
            linestyle="-",
            solid_capstyle="butt",
            zorder=1.5,
            transform=trans,
        )
        ax.add_line(line)

    wing_len = (5.8 if k_bond == 2 else 6.4) * scale
    wing_hw = (4.6 if k_bond == 2 else 5.5) * scale
    dir_sign = 1.0 if q_u > q_v else -1.0
    mx = xu + 0.5 * dx
    my = yu + 0.5 * dy
    dt_x = dir_sign * tx
    dt_y = dir_sign * ty
    tip = (0.48 * wing_len * dt_x, 0.48 * wing_len * dt_y)
    w1 = (
        -0.52 * wing_len * dt_x + wing_hw * nx_v,
        -0.52 * wing_len * dt_y + wing_hw * ny_v,
    )
    w2 = (
        -0.52 * wing_len * dt_x - wing_hw * nx_v,
        -0.52 * wing_len * dt_y - wing_hw * ny_v,
    )
    chev_path = Path(
        [w1, tip, w2],
        [Path.MOVETO, Path.LINETO, Path.LINETO],
    )
    chev_trans = (
        Affine2D().scale(1.0 / 72.0)
        + fig.dpi_scale_trans
        + ScaledTranslation(mx, my, ax.transData)
    )
    chev_patch = PathPatch(
        chev_path,
        facecolor="none",
        edgecolor=edge_color,
        lw=edge_width * 1.05,
        capstyle="round",
        joinstyle="miter",
        zorder=2.2,
        transform=chev_trans,
    )
    ax.add_patch(chev_patch)


def plot_quiver(
    quiver: Quiver | str | Mapping[str, Any],
    ax: Any = None,
    layout: str | dict[int, tuple[float, float]] = "auto",
    label: str = "N",
    show_legend: bool | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    layout_seed: int = 42,
    node_size: int | float | Sequence[int | float] | dict[int, int | float] = (
        900
    ),
    flavor_node_size: int | float | None = None,
    font_size: int | float = 10,
    gauge_shape: str = "o",
    flavor_shape: str = "s",
    edge_color: Any = "black",
    edge_width: float = 1.5,
    node_color: Any = None,
    node_alpha: float | None = None,
) -> Figure | None:
    """Plot a magnetic quiver graph using NetworkX and Matplotlib.

    Gauge nodes default to circular markers (`gauge_shape="o"`) and flavor
    nodes to square markers (`flavor_shape="s"`), colored by algebra family:
    `U`/`SU` in `#a5dff3` (`alpha=1.0`), `SO` in translucent red
    `(1.0, 0.0, 0.0, 0.35)`, and `USp` in translucent blue
    `(0.0, 0.0, 1.0, 0.35)` over an opaque white node backing so centered black
    labels remain legible without edge bleed-through. Custom fills can be
    supplied via `node_color` using `xcolor` names/mixes, HTML hex codes, 8-bit
    integer RGB triples `(R, G, B)` in `[0, 255]`, or normalized float RGB
    triples `(r, g, b)` in `[0.0, 1.0]`. Multi-node `hyperedges` are drawn via
    a central hub dot connected to each incident vertex with solid lines
    (`"-"`) when `matter="full"` and dashed lines (`"--"`) when
    `matter="half"`. Standard root-length double and triple non-simply-laced
    bonds (`(1, 2)` / `(2, 1)` and `(1, 3)` / `(3, 1)`) render as parallel
    strokes with a long-to-short chevron, while general charge tuples display
    `(q_u, q_v)` in ascending vertex-index order `u < v`.

    Args:
        quiver (Quiver | str | Mapping[str, Any]): Quiver instance, linear
            quiver string, or serialized quiver dictionary to visualize.
        ax (Any, optional): Target Matplotlib `Axes`. If a string is passed
            positionally, it is interpreted as `label` for backward
            compatibility. Defaults to None.
        layout (str | dict): Graph layout mode (`"auto"`, `"linear"`,
            `"kamada_kawai"`, `"spring"`, `"spectral"`, `"circular"`) or an
            explicit `{node_id: (x, y)}` dictionary. Defaults to `"auto"`.
        label (str): Node label mode: `"N"` (defining dimension, e.g. `8` for
            `SO(8)`), `"rank"` (Cartan rank, e.g. `4` for `SO(8)`),
            `"algebra"` (e.g. `U(2)`), `"index"` (e.g. `#0: U(2)`), `"excess"`
            (two-line algebra and `e=...` balance), `"excess_number"` (bare
            excess value on gauge nodes and `[N]` on flavor nodes),
            `"cluster"` (connected-component ID), or `"count"` (integer vertex
            index `0..n-1`). Defaults to `"N"`.
        show_legend (bool | None, optional): Whether to display a legend for
            algebra colors and gauge/flavor shapes. When None, automatically
            enables the legend on standalone plots containing multiple algebra
            families. Defaults to None.
        title (str | None, optional): Optional figure/axes title. Defaults to
            None.
        figsize (tuple[float, float] | None, optional): Figure dimensions
            `(width, height)` in inches when `ax` is None. Defaults to
            `(8, 6)`.
        filename (str | None, optional): Output path to save the figure (PNG,
            PDF, SVG). Defaults to None.
        save_to (str | None, optional): Alias for `filename`. Defaults to
            None.
        dpi (int): Resolution in dots per inch when saving to `filename`.
            Defaults to 300.
        show (bool): Whether to call `plt.show()` when `ax` is None.
            Defaults to True.
        return_fig (bool): If True, return the `matplotlib.figure.Figure`
            instance; otherwise return None. Defaults to False.
        layout_seed (int): Random seed for spring layout. Defaults to 42.
        node_size (int | float | Sequence | dict): Marker area in `pt^2` for
            quiver nodes (uniform scalar, sequence aligned with node order, or
            `{node_id: area}` dictionary). Reduce (e.g. `250..400`) on dense
            quivers so edges remain visible. Defaults to `900`.
        flavor_node_size (int | float | None, optional): Optional separate
            marker area in `pt^2` for flavor framing nodes. When `None`, uses
            `node_size`. Defaults to `None`.
        font_size (int): Font size for node and edge labels. Defaults to 10.
        gauge_shape (str): Matplotlib marker style for gauge nodes (e.g. `"o"`,
            `"h"`, `"d"`). Defaults to `"o"`.
        flavor_shape (str): Matplotlib marker style for flavor nodes (e.g.
            `"s"`, `"D"`, `"^"`). Defaults to `"s"`.
        edge_color (Any): Stroke color of graph edges (`xcolor` name/mix, HTML
            hex, or RGB tuple). Defaults to `"black"`.
        edge_width (float): Line width of graph edges in points. Defaults to
            `1.5`.
        node_color (Any, optional): Custom node fill color specification
            (single color, per-node sequence, or dictionary keyed by node ID,
            non-empty tuple/frozenset of node IDs, `"rebalancing"`, algebra
            `"U"`, `"SU"`, `"U/SU"`, `"SO"`, `"USp"`, `"G2"`, `"F4"`, `"E6"`,
            `"E7"`, `"E8"`, role `"gauge"`, `"flavor"`, or `"default"` /
            `"all"`). Accepts `xcolor` base and `dvipsnames` names,
            `"color1!p[!color2]"` mixes, HTML hex strings (`"#RRGGBB"`), 8-bit
            integer RGB triples `(R, G, B)` in `[0, 255]`, or normalized float
            RGB triples `(r, g, b)` in `[0.0, 1.0]` (plus optional 4th RGBA
            alpha). Defaults to `None`.
        node_alpha (float | None, optional): Explicit node fill opacity in
            `[0.0, 1.0]` overriding both default and custom fill alphas while
            keeping node borders opaque black. Defaults to `None` (`0.35` on
            default `SO`/`USp` nodes, `1.0` on `U`/`SU` and custom RGB/named
            fills).

    Returns:
        Figure | None: The Matplotlib `Figure` if `return_fig=True`, else
        None.
    """
    from .union import QuiverUnion as _QuiverUnion

    if filename is None and save_to is not None:
        filename = save_to
    if isinstance(ax, str):
        label = ax
        ax = None

    if isinstance(quiver, _QuiverUnion):
        if ax is None:
            return plot_quivers(
                list(quiver.cones),
                titles=[f"Cone {idx}" for idx in range(len(quiver.cones))],
                layout=layout,
                label=label,
                show_legend=show_legend,
                title=title,
                figsize=figsize,
                filename=filename,
                dpi=dpi,
                show=show,
                return_fig=return_fig,
                layout_seed=layout_seed,
                node_size=380 if node_size == 900 else node_size,
                flavor_node_size=flavor_node_size,
                font_size=8 if font_size == 10 else font_size,
                gauge_shape=gauge_shape,
                flavor_shape=flavor_shape,
                edge_color=edge_color,
                edge_width=edge_width,
                node_color=node_color,
                node_alpha=node_alpha,
            )
        quiver = quiver.to_packed_quiver()
    elif isinstance(quiver, (str, Mapping)):
        from .quiver import Quiver as _Quiver

        quiver = _Quiver(quiver)

    alpha_val = _validate_node_alpha(node_alpha)
    overrides = _resolve_node_color_overrides(quiver, node_color)
    edge_hex = mcolors.to_hex(_parse_color_spec(edge_color)[0], keep_alpha=True)
    family_specs, split_u_su = _resolve_legend_family_specs(
        node_color,
        alpha_val,
        quivers=[quiver] if quiver.n > 0 else None,
        panel_node_colors=[node_color] if quiver.n > 0 else None,
    )

    created_fig = ax is None
    fh_count = int(getattr(quiver, "free_hypers", 0))
    if hasattr(quiver, "to_packed_quiver"):
        quiver = quiver.to_packed_quiver()

    if quiver.n == 0:
        if created_fig:
            fig, ax = plt.subplots(figsize=figsize or (8, 6))
        else:
            fig = ax.figure
        ax.set_xticks([])
        ax.set_yticks([])
        if fh_count > 0:
            noun = "free hyper" if fh_count == 1 else "free hypers"
            ax.text(
                0.5,
                0.5,
                rf"$\varnothing$ (+{fh_count} {noun})",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=max(font_size + 2, 11),
                color="#334155",
            )
        else:
            ax.text(
                0.5,
                0.5,
                r"$\varnothing$",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=max(font_size + 6, 14),
                color="#334155",
            )
        if title is not None:
            ax.set_title(title)
        if filename is not None:
            fig.savefig(filename, dpi=dpi, bbox_inches="tight")
        if created_fig and show:
            _safe_plt_show(fig)
        elif created_fig:
            plt.close(fig)
        return fig if return_fig else None

    lbl_mode = label.strip()
    if lbl_mode in ("excess", "excess_number"):
        from .physics import compute_excess

        compute_excess(quiver)
    elif lbl_mode == "cluster":
        from .analysis import compute_connection

        compute_connection(quiver)

    labels = {
        i: _format_node_plot_label(i, data["data"], label)
        for i, data in quiver.graph.nodes(data=True)
    }
    pos = _resolve_quiver_layout(quiver, layout=layout, layout_seed=layout_seed)

    gauge_nodes: list[int] = []
    flavor_nodes: list[int] = []
    gauge_colors: list[tuple[float, float, float, float]] = []
    flavor_colors: list[tuple[float, float, float, float]] = []
    present_algebras: set[str] = set()
    has_rebalancing = False

    for n, data in quiver.graph.nodes(data=True):
        node = data["data"]
        if n in overrides:
            base_rgba = overrides[n][0]
        elif node.algebra == "SO":
            base_rgba = _DEFAULT_MPL_SO_RGBA
        elif node.algebra == "USp":
            base_rgba = _DEFAULT_MPL_USP_RGBA
        elif node.algebra in ("G2", "F4", "E6", "E7", "E8"):
            base_rgba = _DEFAULT_MPL_EXC_RGBA
        else:
            base_rgba = _DEFAULT_MPL_USU_RGBA
        color_rgba = _apply_alpha_override(base_rgba, alpha_val)
        present_algebras.add(node.algebra)
        if bool(getattr(node, "is_rebalancing", False)):
            has_rebalancing = True
        if node.is_flavor:
            flavor_nodes.append(n)
            flavor_colors.append(color_rgba)
        else:
            gauge_nodes.append(n)
            gauge_colors.append(color_rgba)

    auto_legend_families = (
        set(present_algebras)
        if split_u_su
        else {
            ("U/SU" if alg in ("U", "SU") else alg) for alg in present_algebras
        }
    )
    present_families = set(auto_legend_families)
    if has_rebalancing and any(k == "rebalancing" for k, _, _ in family_specs):
        present_families.add("rebalancing")

    graph_nodes = list(quiver.graph.nodes())
    max_line_lens = {
        n_id: max(
            (len(part) for part in str(labels[n_id]).splitlines()),
            default=0,
        )
        for n_id in graph_nodes
    }
    max_lbl_len = max(max_line_lens.values(), default=0)
    eff_base_node_size = node_size
    if (
        created_fig
        and isinstance(node_size, (int, float))
        and node_size == 900
        and flavor_node_size is None
        and quiver.n <= 6
        and max_lbl_len >= 4
    ):
        req_r_pt = (0.58 * float(max_lbl_len) * float(font_size)) / 1.65
        eff_base_node_size = max(
            900.0, min(1900.0, round((2.0 * req_r_pt) ** 2, 1))
        )

    gauge_sizes = _resolve_node_sizes(
        graph_nodes, gauge_nodes, eff_base_node_size
    )
    flavor_sizes = _resolve_node_sizes(
        graph_nodes,
        flavor_nodes,
        eff_base_node_size,
        override_size=flavor_node_size,
    )

    node_area_map: dict[int, float] = {}
    for idx, n in enumerate(gauge_nodes):
        node_area_map[n] = (
            float(gauge_sizes)
            if isinstance(gauge_sizes, (int, float))
            else float(gauge_sizes[idx])
        )
    for idx, n in enumerate(flavor_nodes):
        node_area_map[n] = (
            float(flavor_sizes)
            if isinstance(flavor_sizes, (int, float))
            else float(flavor_sizes[idx])
        )

    eff_node_font_size = float(font_size)
    for n_id, line_len in max_line_lens.items():
        if line_len >= 4:
            r_pt_n = max(
                0.5 * math.sqrt(max(node_area_map.get(n_id, 900.0), 16.0)),
                2.0,
            )
            fit_fs = 1.65 * r_pt_n / (0.58 * float(line_len))
            eff_node_font_size = min(eff_node_font_size, max(fit_fs, 3.8))

    xs_all = [pt[0] for pt in pos.values()] if pos else [0.0]
    ys_all = [pt[1] for pt in pos.values()] if pos else [0.0]
    x_span_layout = max(xs_all) - min(xs_all)
    y_span_layout = max(ys_all) - min(ys_all)

    if created_fig:
        if figsize is not None:
            eff_figsize = figsize
        else:
            eff_figsize = (
                max(8.0, min(18.0, 0.85 * x_span_layout + 2.5)),
                max(6.0, min(14.0, 0.85 * y_span_layout + 2.5)),
            )
        fig, ax = plt.subplots(figsize=eff_figsize)
    else:
        fig = ax.figure

    if gauge_nodes:
        if any(c[3] < 1.0 for c in gauge_colors):
            g_bg = nx.draw_networkx_nodes(
                quiver.graph,
                pos,
                nodelist=gauge_nodes,
                node_color="white",
                node_shape=gauge_shape,
                node_size=gauge_sizes,
                edgecolors="none",
                linewidths=0.0,
                ax=ax,
            )
            g_bg.set_zorder(2.8)
        g_coll = nx.draw_networkx_nodes(
            quiver.graph,
            pos,
            nodelist=gauge_nodes,
            node_color=gauge_colors,
            node_shape=gauge_shape,
            node_size=gauge_sizes,
            edgecolors="black",
            linewidths=0.8,
            ax=ax,
        )
        g_coll.set_edgecolor(_OPAQUE_BLACK_RGBA)
        g_coll.set_zorder(3)
    if flavor_nodes:
        if any(c[3] < 1.0 for c in flavor_colors):
            f_bg = nx.draw_networkx_nodes(
                quiver.graph,
                pos,
                nodelist=flavor_nodes,
                node_color="white",
                node_shape=flavor_shape,
                node_size=flavor_sizes,
                edgecolors="none",
                linewidths=0.0,
                ax=ax,
            )
            f_bg.set_zorder(2.8)
        f_coll = nx.draw_networkx_nodes(
            quiver.graph,
            pos,
            nodelist=flavor_nodes,
            node_color=flavor_colors,
            node_shape=flavor_shape,
            node_size=flavor_sizes,
            edgecolors="black",
            linewidths=0.8,
            ax=ax,
        )
        f_coll.set_edgecolor(_OPAQUE_BLACK_RGBA)
        f_coll.set_zorder(3)

    decorated_map: dict[int, str] = getattr(quiver, "decorations", {})
    if decorated_map:
        dec_group_cols: dict[str, tuple[float, float, float, float]] = {}
        for grp in getattr(quiver, "decoration_groups", []):
            gid = grp.get("id")
            gcol = grp.get("color")
            if gid is not None and gcol:
                dec_group_cols[str(gid)] = _parse_color_spec(gcol)[0]
        distinct_tags = sorted(set(decorated_map.values()))
        tag_rgba_map: dict[str, tuple[float, float, float, float]] = {}
        for t_idx, tag in enumerate(distinct_tags):
            if tag in dec_group_cols:
                tag_rgba_map[tag] = dec_group_cols[tag]
            else:
                hex_pal = _DECORATION_HALO_PALETTE[
                    t_idx % len(_DECORATION_HALO_PALETTE)
                ]
                rgba_p = mcolors.to_rgba(hex_pal)
                tag_rgba_map[tag] = (
                    float(rgba_p[0]),
                    float(rgba_p[1]),
                    float(rgba_p[2]),
                    1.0,
                )
        for nid, dec_tag in sorted(decorated_map.items()):
            if nid not in pos:
                continue
            nd_dec = quiver.graph.nodes[nid]["data"]
            area_dec = node_area_map.get(nid, 900.0)
            shape_dec = flavor_shape if nd_dec.is_flavor else gauge_shape
            halo_rgba = tag_rgba_map[dec_tag]
            halo_coll = nx.draw_networkx_nodes(
                quiver.graph,
                pos,
                nodelist=[nid],
                node_color="none",
                node_shape=shape_dec,
                node_size=area_dec * 1.52,
                edgecolors=[halo_rgba],
                linewidths=1.6,
                ax=ax,
            )
            halo_coll.set_linestyle("--")
            halo_coll.set_zorder(2.9)
            r_pt_dec = max(0.5 * math.sqrt(max(area_dec, 16.0)), 2.0)
            badge_fs = max(min(float(font_size) * 0.72, 8.5), 5.5)
            ax.annotate(
                str(dec_tag),
                xy=pos[nid],
                xytext=(0.82 * r_pt_dec, 0.82 * r_pt_dec),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=badge_fs,
                fontweight="bold",
                color=mcolors.to_hex(halo_rgba, keep_alpha=False),
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "fc": (1.0, 1.0, 1.0, 0.92),
                    "ec": halo_rgba,
                    "lw": 0.8,
                },
                zorder=4.5,
            )

    from .physics import _unpack_edge_channels

    standard_non_loop_edges: list[tuple[int, int]] = []
    nsl_root_bonds: list[tuple[int, int, int, int]] = []
    edge_labels: dict[tuple[int, int], Any] = {}

    for u, v, d in quiver.graph.edges(data=True):
        if u == v:
            continue
        w = d.get("weight", 1)
        if isinstance(w, tuple):
            nu = quiver.graph.nodes[u]["data"]
            nv = quiver.graph.nodes[v]["data"]
            channels = _unpack_edge_channels(
                w, u, v, nu.is_flavor, nv.is_flavor
            )
            if len(channels) > 1:
                standard_non_loop_edges.append((u, v))
                edge_labels[(u, v)] = "+".join(
                    f"{m}x({qu},{qv})" if m > 1 else f"({qu},{qv})"
                    for m, qu, qv in channels
                )
            else:
                mult, q_u, q_v = channels[0] if channels else (0, 1, 1)
                if (
                    mult == 1
                    and q_u > 0
                    and q_v > 0
                    and sorted((q_u, q_v)) in ([1, 2], [1, 3])
                ):
                    nsl_root_bonds.append((u, v, q_u, q_v))
                else:
                    standard_non_loop_edges.append((u, v))
                    if (q_u, q_v) != (1, 1):
                        if len(w) == 2 and q_v == 1:
                            edge_labels[(u, v)] = str(q_u)
                        elif mult > 1:
                            edge_labels[(u, v)] = f"{mult}x({q_u},{q_v})"
                        else:
                            edge_labels[(u, v)] = f"({q_u},{q_v})"
                    elif mult > 1:
                        edge_labels[(u, v)] = mult
        else:
            standard_non_loop_edges.append((u, v))
            if isinstance(w, (int, float)) and w > 1:
                edge_labels[(u, v)] = w

    if standard_non_loop_edges:
        e_coll = nx.draw_networkx_edges(
            quiver.graph,
            pos,
            edgelist=standard_non_loop_edges,
            edge_color=edge_hex,
            width=edge_width,
            ax=ax,
        )
        if isinstance(e_coll, Iterable):
            for artist in e_coll:
                artist.set_zorder(1)
        elif e_coll is not None:
            e_coll.set_zorder(1)

    for u_b, v_b, qu_b, qv_b in nsl_root_bonds:
        if u_b in pos and v_b in pos:
            r_u = 0.5 * math.sqrt(max(node_area_map.get(u_b, 900.0), 16.0))
            r_v = 0.5 * math.sqrt(max(node_area_map.get(v_b, 900.0), 16.0))
            _draw_nsl_quiver_bond(
                ax,
                pos[u_b],
                pos[v_b],
                qu_b,
                qv_b,
                r_node_pt=max(min(r_u, r_v), 2.0),
                edge_color=edge_hex,
                edge_width=edge_width,
            )

    hyperedges_list = getattr(quiver, "hyperedges", [])
    if hyperedges_list and pos:
        raw_span = max(x_span_layout, y_span_layout)
        # Scale multi-hyperedge 3x3 hub jitter proportionally to the layout
        # bounding-box span (defaulting to 1.0 on single-point layouts).
        he_jitter = 0.015 * (raw_span if raw_span > 1e-6 else 1.0)
    else:
        he_jitter = 0.015
    for he_idx, he in enumerate(hyperedges_list):
        he_pts = [pos[u] for u in he.get("nodes", ()) if u in pos]
        if len(he_pts) < 2:
            continue
        cx = sum(pt[0] for pt in he_pts) / len(he_pts)
        cy = sum(pt[1] for pt in he_pts) / len(he_pts)
        if he_idx > 0:
            cx += he_jitter * ((he_idx % 3) - 1)
            cy += he_jitter * (((he_idx // 3) % 3) - 1)
        ls_he = "--" if he.get("matter") == "half" else "-"
        for px, py in he_pts:
            ax.plot(
                [cx, px],
                [cy, py],
                linestyle=ls_he,
                color=edge_hex,
                linewidth=edge_width,
                zorder=1.2,
            )
        ax.scatter(
            [cx],
            [cy],
            s=max(24.0, 12.0 * edge_width),
            color=edge_hex,
            zorder=2.2,
        )
        if int(he.get("multiplicity", 1)) > 1:
            ax.text(
                cx,
                cy,
                f" {he['multiplicity']}",
                fontsize=max(font_size - 1, 7),
                color=edge_hex,
                zorder=4,
            )

    ax.margins(0.12 if x_span_layout > 6.0 else 0.2, 0.2)

    loop_extents: list[
        tuple[tuple[float, float], float, float, float, float]
    ] = []
    for u, v, d in quiver.graph.edges(data=True):
        if u == v and u in pos:
            area_u = node_area_map.get(u, 900.0)
            r_node_pt = max(0.5 * math.sqrt(max(area_u, 16.0)), 2.0)
            theta_u, kappa_u = _choose_self_loop_angle(
                ax, quiver.graph, pos, u, r_node_pt
            )
            reach_pt, hw_pt = _draw_self_loop(
                ax,
                pos[u],
                node_area=area_u,
                theta=theta_u,
                scale=kappa_u,
                weight=d.get("weight", 1),
                edge_color=edge_hex,
                edge_width=edge_width,
                font_size=font_size,
                algebra=quiver.graph.nodes[u]["data"].algebra,
            )
            loop_extents.append((pos[u], theta_u, reach_pt, hw_pt, r_node_pt))

    _expand_axes_for_self_loops(ax, loop_extents)

    lbl_artists = nx.draw_networkx_labels(
        quiver.graph, pos, labels=labels, font_size=eff_node_font_size, ax=ax
    )
    for txt in lbl_artists.values():
        txt.set_zorder(4)

    if edge_labels:
        non_deg_labels: dict[tuple[int, int], Any] = {}
        for (u_e, v_e), lbl_val in edge_labels.items():
            pu, pv = pos[u_e], pos[v_e]
            if math.hypot(pu[0] - pv[0], pu[1] - pv[1]) < 1e-7:
                ax.text(
                    pu[0],
                    pu[1],
                    str(lbl_val),
                    fontsize=font_size,
                    ha="center",
                    va="center",
                    zorder=4,
                )
            else:
                non_deg_labels[(u_e, v_e)] = lbl_val
        if non_deg_labels:
            eff_elbl_fs = (
                max(4.2, round(float(font_size) * 0.84, 1))
                if font_size < 8
                else font_size
            )
            elbl_bbox: dict[str, Any] = (
                {
                    "boxstyle": "round,pad=0.02",
                    "ec": "none",
                    "fc": (1.0, 1.0, 1.0, 0.88),
                }
                if font_size < 8
                else {
                    "boxstyle": "round,pad=0.12",
                    "ec": "none",
                    "fc": (1.0, 1.0, 1.0, 0.90),
                }
            )
            elbl_artists = nx.draw_networkx_edge_labels(
                quiver.graph,
                pos,
                edge_labels=non_deg_labels,
                ax=ax,
                font_size=eff_elbl_fs,
                bbox=elbl_bbox,
            )
            for txt in elbl_artists.values():
                txt.set_zorder(4)

    should_show_legend = (
        show_legend
        if show_legend is not None
        else (created_fig and len(auto_legend_families) > 1)
    )
    if should_show_legend:
        handles = _build_legend_handles(
            present_families=present_families,
            has_gauge=bool(gauge_nodes),
            has_flavor=bool(flavor_nodes),
            gauge_shape=gauge_shape,
            flavor_shape=flavor_shape,
            force_all=(show_legend is True),
            family_specs=family_specs,
        )
        ax.legend(handles=handles, loc="best", fontsize=max(font_size - 1, 8))

    if fh_count > 0:
        noun = "free hyper" if fh_count == 1 else "free hypers"
        ax.text(
            0.98,
            0.02,
            f"+ {fh_count} {noun}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=max(font_size - 1, 8),
        )

    if title is not None:
        ax.set_title(title)
    if filename is not None:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    if created_fig and show:
        _safe_plt_show(fig)
    elif created_fig:
        plt.close(fig)
    if return_fig:
        return fig
    return None


def _build_legend_handles(
    present_families: set[str],
    has_gauge: bool,
    has_flavor: bool,
    gauge_shape: str = "o",
    flavor_shape: str = "s",
    force_all: bool = False,
    family_specs: Sequence[tuple[str, Any, str]] | None = None,
) -> list[Line2D]:
    """Construct legend marker handles for algebra colors and node shapes.

    Args:
        present_families (set[str]): Observed algebra keys (`"U/SU"`, `"U"`,
            `"SU"`, `"SO"`, `"USp"`).
        has_gauge (bool): Whether at least one gauge node is plotted.
        has_flavor (bool): Whether at least one flavor node is plotted.
        gauge_shape (str): Matplotlib marker style for gauge nodes. Defaults to
            `"o"`.
        flavor_shape (str): Matplotlib marker style for flavor nodes. Defaults
            to `"s"`.
        force_all (bool): If True, include all algebra color entries even when
            absent from `present_families`. Defaults to False.
        family_specs (Sequence[tuple[str, Any, str]] | None, optional):
            Explicit `(family_key, rgba, label)` triples reflecting active
            `node_color` and `node_alpha` settings. Defaults to None.

    Returns:
        list[Line2D]: Legend proxy artists.
    """
    handles: list[Line2D] = []
    specs = (
        list(family_specs)
        if family_specs is not None
        else [
            ("U/SU", _DEFAULT_MPL_USU_RGBA, "U / SU"),
            ("SO", _DEFAULT_MPL_SO_RGBA, "SO"),
            ("USp", _DEFAULT_MPL_USP_RGBA, "USp"),
        ]
    )
    for fam_key, col, fam_label in specs:
        if fam_key in present_families or force_all:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=gauge_shape,
                    linestyle="None",
                    label=fam_label,
                    markerfacecolor=col,
                    markeredgecolor=_OPAQUE_BLACK_RGBA,
                    markeredgewidth=0.8,
                    markersize=9,
                )
            )
    if has_gauge:
        g_lbl = "Gauge (circle)" if gauge_shape == "o" else "Gauge"
        handles.append(
            Line2D(
                [0],
                [0],
                marker=gauge_shape,
                linestyle="None",
                label=g_lbl,
                markerfacecolor="lightgray",
                markeredgecolor="black",
                markersize=8,
            )
        )
    if has_flavor:
        f_lbl = "Flavor (square)" if flavor_shape == "s" else "Flavor"
        handles.append(
            Line2D(
                [0],
                [0],
                marker=flavor_shape,
                linestyle="None",
                label=f_lbl,
                markerfacecolor="lightgray",
                markeredgecolor="black",
                markersize=8,
            )
        )
    return handles


def plot_quivers(
    quivers: (
        Iterable[Quiver | str | Mapping[str, Any]]
        | Mapping[str, Quiver | str | Mapping[str, Any]]
    ),
    titles: Sequence[str | None] | None = None,
    cols: int | None = None,
    layout: (
        str
        | dict[int, tuple[float, float]]
        | Sequence[str | dict[int, tuple[float, float]]]
    ) = "auto",
    label: str | Sequence[str] = "N",
    show_legend: bool | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    layout_seed: int = 42,
    node_size: int | float | Sequence[int | float] | dict[int, int | float] = (
        380
    ),
    flavor_node_size: int | float | None = None,
    font_size: int | float = 8,
    gauge_shape: str = "o",
    flavor_shape: str = "s",
    edge_color: Any = "black",
    edge_width: float = 1.5,
    node_color: Any = None,
    node_alpha: float | None = None,
) -> Figure | None:
    """Plot a multi-panel subplot grid of magnetic quiver graphs.

    Arranges a sequence or `{title: quiver}` mapping of `Quiver` instances (or
    linear quiver strings) into a `rows x cols` grid for side-by-side
    comparisons of framing operations, 3d mirror pairs, and subtraction
    cascades. Each panel delegates rendering to `plot_quiver` with per-panel
    legends suppressed. When multiple algebra families (`U(N)`/`SU(N)`,
    `SO(N)`, `USp(2N)`) appear across the panels, or when `show_legend=True`,
    one shared legend is placed below the grid.

    Args:
        quivers (Iterable | Mapping): Ordered collection of `Quiver` instances,
            linear quiver strings, or serialized quiver dictionaries, or a
            `{panel_title: quiver}` mapping whose keys populate subplot titles
            when `titles` is None.
        titles (Sequence[str | None] | None, optional): Explicit per-panel
            subplot titles aligned with `quivers`. Overrides mapping keys when
            provided. Defaults to None.
        cols (int | None, optional): Number of subplot columns. When None,
            selects `len(quivers)` for `1..3` panels, `2` for `4` panels, and
            `3` for `5` or more panels. Defaults to None.
        layout (str | dict | Sequence[str | dict]): Graph layout mode
            (`"auto"`, `"linear"`, `"kamada_kawai"`, `"spring"`, `"spectral"`,
            `"circular"`), coordinate dictionary, or per-panel sequence of
            layouts. Defaults to `"auto"`.
        label (str | Sequence[str]): Node label mode (`"N"`, `"rank"`,
            `"algebra"`, `"index"`, `"excess"`, `"excess_number"`,
            `"cluster"`, or `"count"`), or per-panel sequence of label modes.
            Defaults to `"N"`.
        show_legend (bool | None, optional): Whether to attach a shared
            figure-level legend for algebra colors and gauge/flavor shapes.
            When None, enables the legend automatically if more than one
            algebra family occurs across `quivers`. Defaults to None.
        title (str | None, optional): Figure-level super-title
            (`fig.suptitle`). Defaults to None.
        figsize (tuple[float, float] | None, optional): Overall figure
            dimensions `(width, height)` in inches. When None, scales
            automatically with `(cols, rows)`. Defaults to None.
        filename (str | None, optional): Output file path (PNG, PDF, SVG) for
            saving the grid figure. Defaults to None.
        save_to (str | None, optional): Alias for `filename`. Defaults to
            None.
        dpi (int): Resolution in dots per inch when saving to `filename`.
            Defaults to 300.
        show (bool): Whether to call `plt.show()` after rendering. Defaults to
            True.
        return_fig (bool): If True, return the `matplotlib.figure.Figure`
            instance; otherwise return None. Defaults to False.
        layout_seed (int): Random seed forwarded to spring layouts. Defaults
            to 42.
        node_size (int | float | Sequence | dict): Marker area in `pt^2` for
            quiver nodes. Defaults to `380` so multi-panel star and
            orthosymplectic graphs keep all incident edges unobstructed.
        flavor_node_size (int | float | None, optional): Optional separate
            marker area in `pt^2` for flavor framing nodes. Defaults to None.
        font_size (int): Font size for node labels, edge multiplicities, and
            panel titles. Defaults to `8`.
        gauge_shape (str): Matplotlib marker style for gauge nodes. Defaults
            to `"o"`.
        flavor_shape (str): Matplotlib marker style for flavor nodes. Defaults
            to `"s"`.
        edge_color (Any): Stroke color for graph edges and self-loops (`xcolor`
            name/mix, HTML hex, or RGB tuple). Defaults to `"black"`.
        edge_width (float): Stroke width of graph edges in points. Defaults to
            `1.5`.
        node_color (Any, optional): Custom node fill color specification
            forwarded to `plot_quiver`: a single color string or RGB tuple, a
            single dictionary keyed by node ID, tuple/frozenset of node IDs,
            `"rebalancing"`, algebra, or role (broadcast across all panels), a
            single-panel per-node color sequence, or a per-panel sequence
            `[c_0, c_1, ...]` of length `len(quivers)`. Defaults to `None`.
        node_alpha (float | None, optional): Explicit node fill opacity in
            `[0.0, 1.0]` forwarded to `plot_quiver`. Defaults to `None`.

    Returns:
        Figure | None: The Matplotlib `Figure` if `return_fig=True`, else
        None.

    Raises:
        ValueError: If `cols` is non-positive, or if `titles`, per-panel
            `layout`, per-panel `label`, or per-panel `node_color` sequences do
            not match the number of quivers.
    """
    from .quiver import Quiver as _Quiver

    if filename is None and save_to is not None:
        filename = save_to

    alpha_val = _validate_node_alpha(node_alpha)

    is_single_dict = (
        isinstance(quivers, Mapping)
        and "nodes" in quivers
        and isinstance(quivers.get("nodes"), Sequence)
        and not isinstance(quivers.get("nodes"), (str, bytes))
    )
    if isinstance(quivers, Mapping) and not is_single_dict:
        default_titles: list[str | None] = [str(k) for k in quivers]
        raw_items = list(quivers.values())
    elif isinstance(quivers, (str, Mapping)):
        default_titles = [None]
        raw_items = [quivers]
    else:
        raw_items = list(quivers)
        default_titles = [None] * len(raw_items)

    quiver_objs: list[Quiver] = [
        _Quiver(item) if isinstance(item, (str, Mapping)) else item
        for item in raw_items
    ]
    n_panels = len(quiver_objs)

    if (
        node_color is None
        or isinstance(node_color, (str, Mapping))
        or _is_numeric_color_seq(node_color)
    ):
        panel_node_colors: list[Any] = [node_color] * n_panels
        legend_node_color: Any = node_color
    elif isinstance(node_color, Sequence) and not isinstance(
        node_color, (str, bytes)
    ):
        seq_c = list(node_color)
        if n_panels == 1 and len(seq_c) != 1:
            panel_node_colors = [seq_c]
            legend_node_color = None
        elif len(seq_c) == n_panels:
            panel_node_colors = seq_c
            merged_map: dict[Any, Any] = {}
            for item_c in seq_c:
                if isinstance(item_c, Mapping):
                    merged_map.update(item_c)
            legend_node_color = merged_map if merged_map else None
        elif (
            n_panels > 1
            and all(q.n == len(seq_c) for q in quiver_objs)
            and all(
                c is None
                or isinstance(c, str)
                or _is_numeric_color_seq(c)
                for c in seq_c
            )
        ):
            panel_node_colors = [seq_c] * n_panels
            legend_node_color = None
        else:
            raise ValueError(
                f"node_color sequence length ({len(seq_c)}) must match the "
                f"number of quivers ({n_panels})."
            )
    else:
        panel_node_colors = [node_color] * n_panels
        legend_node_color = None

    family_specs, split_u_su = _resolve_legend_family_specs(
        legend_node_color,
        alpha_val,
        quivers=quiver_objs if n_panels > 0 else None,
        panel_node_colors=panel_node_colors if n_panels > 0 else None,
    )

    if titles is not None:
        title_list = list(titles)
        if len(title_list) != n_panels:
            raise ValueError(
                f"titles length ({len(title_list)}) must match the number of "
                f"quivers ({n_panels})."
            )
    else:
        title_list = default_titles

    if isinstance(layout, Sequence) and not isinstance(layout, str):
        panel_layouts = list(layout)
        if len(panel_layouts) != n_panels:
            raise ValueError(
                f"layout sequence length ({len(panel_layouts)}) must match "
                f"the number of quivers ({n_panels})."
            )
    else:
        panel_layouts = [layout] * n_panels

    if isinstance(label, Sequence) and not isinstance(label, str):
        panel_labels = list(label)
        if len(panel_labels) != n_panels:
            raise ValueError(
                f"label sequence length ({len(panel_labels)}) must match "
                f"the number of quivers ({n_panels})."
            )
    else:
        panel_labels = [label] * n_panels

    if cols is not None:
        if cols < 1:
            raise ValueError(f"cols must be >= 1, got {cols}.")
        n_cols = int(cols)
    elif n_panels <= 3:
        n_cols = max(n_panels, 1)
    elif n_panels == 4:
        n_cols = 2
    else:
        n_cols = 3

    n_rows = max((n_panels + n_cols - 1) // n_cols, 1)
    auto_figsize = (
        n_cols * 4.2,
        n_rows * 3.5 + (0.45 if title is not None else 0.0),
    )
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=figsize or auto_figsize,
        squeeze=False,
    )
    axes_flat = axes.flatten()

    if n_panels == 0:
        axes_flat[0].axis("off")

    present_algebras: set[str] = set()
    any_gauge = False
    any_flavor = False
    any_rebalancing = False

    for idx, q_obj in enumerate(quiver_objs):
        ax = axes_flat[idx]
        for _, data in q_obj.graph.nodes(data=True):
            nd = data["data"]
            present_algebras.add(nd.algebra)
            if bool(getattr(nd, "is_rebalancing", False)):
                any_rebalancing = True
            if nd.is_flavor:
                any_flavor = True
            else:
                any_gauge = True

        plot_quiver(
            q_obj,
            ax=ax,
            layout=panel_layouts[idx],
            label=panel_labels[idx],
            show_legend=False,
            title=None,
            show=False,
            layout_seed=layout_seed,
            node_size=node_size,
            flavor_node_size=flavor_node_size,
            font_size=font_size,
            gauge_shape=gauge_shape,
            flavor_shape=flavor_shape,
            edge_color=edge_color,
            edge_width=edge_width,
            node_color=panel_node_colors[idx],
            node_alpha=node_alpha,
        )
        if title_list[idx] is not None:
            ax.set_title(str(title_list[idx]), fontsize=max(font_size + 1, 9))

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    auto_legend_families = (
        set(present_algebras)
        if split_u_su
        else {
            ("U/SU" if alg in ("U", "SU") else alg) for alg in present_algebras
        }
    )
    present_families = set(auto_legend_families)
    if any_rebalancing and any(
        k == "rebalancing" for k, _, _ in family_specs
    ):
        present_families.add("rebalancing")

    should_show_legend = (
        show_legend
        if show_legend is not None
        else (len(auto_legend_families) > 1)
    )
    handles: list[Line2D] = []
    if should_show_legend and n_panels > 0:
        handles = _build_legend_handles(
            present_families=present_families,
            has_gauge=any_gauge,
            has_flavor=any_flavor,
            gauge_shape=gauge_shape,
            flavor_shape=flavor_shape,
            force_all=(show_legend is True),
            family_specs=family_specs,
        )
        if handles:
            fig.legend(
                handles=handles,
                loc="lower center",
                ncol=min(len(handles), 5),
                fontsize=max(font_size, 8),
                frameon=True,
                bbox_to_anchor=(0.5, 0.0),
            )

    top_rect = 0.92 if title is not None else 1.0
    if should_show_legend and handles:
        bot_rect = 0.13 if len(handles) > 5 else 0.095
    else:
        bot_rect = 0.0
    if title is not None:
        fig.suptitle(title, fontsize=max(font_size + 3, 11))
    fig.tight_layout(rect=(0.0, bot_rect, 1.0, top_rect))

    if filename is not None:
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")
    if show:
        _safe_plt_show(fig)
    else:
        plt.close(fig)
    if return_fig:
        return fig
    return None


__all__ = ["plot_quiver", "plot_quivers"]
