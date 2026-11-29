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
    _is_numeric_color_seq,
    _normalize_color_dict_key,
    _parse_color_spec,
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


def _resolve_legend_family_specs(
    node_color: Any,
    alpha_override: float | None,
) -> tuple[
    list[tuple[str, tuple[float, float, float, float], str]],
    bool,
]:
    """Compute legend swatch `(key, rgba, label)` triples from `node_color`.

    Splits `U` and `SU` into separate legend entries when `node_color` assigns
    distinct colors to `"U"` and `"SU"`.

    Args:
        node_color (Any): User `node_color` argument passed to `plot_quiver` or
            `plot_quivers`.
        alpha_override (float | None): Validated `node_alpha` override.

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

    if isinstance(node_color, Mapping):
        parsed_map: dict[int | str, tuple[float, float, float, float]] = {}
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
    elif isinstance(node_color, str) or _is_numeric_color_seq(node_color):
        unif = _apply_alpha_override(
            _parse_color_spec(node_color)[0],
            alpha_override,
        )
        col_u = col_su = col_so = col_usp = unif
        exc_cols = dict.fromkeys(exc_cols, unif)

    split_u_su = col_u != col_su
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
    return specs, split_u_su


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

    mode = layout.lower().strip()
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
        raw = nx.kamada_kawai_layout(simple_g, weight=None)
        return {int(k): (float(v[0]), float(v[1])) for k, v in raw.items()}

    if mode == "kamada_kawai":
        raw = nx.kamada_kawai_layout(simple_g, weight=None)
    elif mode == "spring":
        raw = nx.spring_layout(simple_g, seed=layout_seed, weight=None)
    elif mode == "spectral":
        if not nx.is_connected(simple_g):
            pos_out: dict[int, tuple[float, float]] = {}
            x_cursor = 0.0
            for comp in sorted(nx.connected_components(simple_g), key=min):
                c_nodes = sorted(comp)
                if len(c_nodes) == 1:
                    pos_out[c_nodes[0]] = (x_cursor, 0.0)
                    x_cursor += 1.5
                elif len(c_nodes) == 2:
                    pos_out[c_nodes[0]] = (x_cursor, 0.0)
                    pos_out[c_nodes[1]] = (x_cursor + 1.0, 0.0)
                    x_cursor += 2.5
                else:
                    sub_raw = nx.spectral_layout(
                        simple_g.subgraph(c_nodes), weight=None
                    )
                    xs = [float(sub_raw[n][0]) for n in c_nodes]
                    min_x, max_x = min(xs), max(xs)
                    span = max(max_x - min_x, 1.0)
                    for n in c_nodes:
                        nx_x = (float(sub_raw[n][0]) - min_x) + x_cursor
                        nx_y = float(sub_raw[n][1])
                        pos_out[int(n)] = (nx_x, nx_y)
                    x_cursor += span + 1.5
            return pos_out
        raw = nx.spectral_layout(simple_g, weight=None)
    elif mode == "circular":
        raw = nx.circular_layout(simple_g)
    else:
        raise ValueError(
            f"Unsupported layout {layout!r}. Expected 'auto', 'linear', "
            "'kamada_kawai', 'spring', 'spectral', 'circular', or a dict."
        )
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
    font_size: int = 10,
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
    `matter="half"`. Non-simply-laced 2-node edges are drawn as undirected
    segments labeled `(q_u, q_v)` in ascending vertex-index order `u < v`
    (combine with `label="index"` or `label="count"` to inspect endpoint IDs).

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
            algebra `"U"`, `"SU"`, `"U/SU"`, `"SO"`, `"USp"`, or role
            `"gauge"`, `"flavor"`). Accepts `xcolor` base and `dvipsnames`
            names, `"color1!p[!color2]"` mixes, HTML hex strings
            (`"#RRGGBB"`), 8-bit integer RGB triples `(R, G, B)` in `[0, 255]`,
            or normalized float RGB triples `(r, g, b)` in `[0.0, 1.0]` (plus
            optional 4th RGBA alpha). Defaults to `None`.
        node_alpha (float | None, optional): Explicit node fill opacity in
            `[0.0, 1.0]` overriding both default and custom fill alphas while
            keeping node borders opaque black. Defaults to `None` (`0.35` on
            default `SO`/`USp` nodes, `1.0` on `U`/`SU` and custom RGB/named
            fills).

    Returns:
        Figure | None: The Matplotlib `Figure` if `return_fig=True`, else
        None.
    """
    if isinstance(quiver, (str, Mapping)):
        from .quiver import Quiver as _Quiver

        quiver = _Quiver(quiver)
    if filename is None and save_to is not None:
        filename = save_to
    if isinstance(ax, str):
        label = ax
        ax = None

    alpha_val = _validate_node_alpha(node_alpha)
    overrides = _resolve_node_color_overrides(quiver, node_color)
    edge_hex = mcolors.to_hex(_parse_color_spec(edge_color)[0], keep_alpha=True)
    family_specs, split_u_su = _resolve_legend_family_specs(
        node_color, alpha_val
    )

    created_fig = ax is None
    fh_count = int(getattr(quiver, "free_hypers", 0))
    if quiver.n == 0:
        if created_fig:
            fig, ax = plt.subplots(figsize=figsize or (8, 6))
        else:
            fig = ax.figure
        ax.set_xticks([])
        ax.set_yticks([])
        if fh_count > 0:
            noun = (
                "free hypermultiplet"
                if fh_count == 1
                else "free hypermultiplets"
            )
            ax.text(
                0.5,
                0.5,
                f"{fh_count} {noun}",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=font_size + 1,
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
        if node.is_flavor:
            flavor_nodes.append(n)
            flavor_colors.append(color_rgba)
        else:
            gauge_nodes.append(n)
            gauge_colors.append(color_rgba)

    present_families = (
        present_algebras
        if split_u_su
        else {
            ("U/SU" if alg in ("U", "SU") else alg) for alg in present_algebras
        }
    )

    graph_nodes = list(quiver.graph.nodes())
    gauge_sizes = _resolve_node_sizes(graph_nodes, gauge_nodes, node_size)
    flavor_sizes = _resolve_node_sizes(
        graph_nodes,
        flavor_nodes,
        node_size,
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

    if created_fig:
        fig, ax = plt.subplots(figsize=figsize or (8, 6))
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

    non_loop_edges = [(u, v) for u, v in quiver.graph.edges() if u != v]
    if non_loop_edges:
        e_coll = nx.draw_networkx_edges(
            quiver.graph,
            pos,
            edgelist=non_loop_edges,
            edge_color=edge_hex,
            width=edge_width,
            ax=ax,
        )
        if isinstance(e_coll, Iterable):
            for artist in e_coll:
                artist.set_zorder(1)
        elif e_coll is not None:
            e_coll.set_zorder(1)

    hyperedges_list = getattr(quiver, "hyperedges", [])
    if hyperedges_list and pos:
        xs_pos = [pt[0] for pt in pos.values()]
        ys_pos = [pt[1] for pt in pos.values()]
        raw_span = max(max(xs_pos) - min(xs_pos), max(ys_pos) - min(ys_pos))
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

    ax.margins(0.2)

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
        quiver.graph, pos, labels=labels, font_size=font_size, ax=ax
    )
    for txt in lbl_artists.values():
        txt.set_zorder(4)

    from .physics import _unpack_edge_channels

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
                edge_labels[(u, v)] = "+".join(
                    f"{m}x({qu},{qv})" if m > 1 else f"({qu},{qv})"
                    for m, qu, qv in channels
                )
            else:
                mult, q_u, q_v = channels[0] if channels else (0, 1, 1)
                if (q_u, q_v) != (1, 1):
                    if len(w) == 2 and q_v == 1:
                        edge_labels[(u, v)] = str(q_u)
                    elif mult > 1:
                        edge_labels[(u, v)] = f"{mult}x({q_u},{q_v})"
                    else:
                        edge_labels[(u, v)] = f"({q_u},{q_v})"
                elif mult > 1:
                    edge_labels[(u, v)] = mult
        elif isinstance(w, (int, float)) and w > 1:
            edge_labels[(u, v)] = w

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
            elbl_bbox: dict[str, Any] = (
                {
                    "boxstyle": "round,pad=0.06",
                    "ec": "none",
                    "fc": (1.0, 1.0, 1.0, 0.88),
                }
                if font_size < 9
                else {
                    "boxstyle": "round,pad=0.2",
                    "ec": (1.0, 1.0, 1.0),
                    "fc": (1.0, 1.0, 1.0),
                }
            )
            elbl_artists = nx.draw_networkx_edge_labels(
                quiver.graph,
                pos,
                edge_labels=non_deg_labels,
                ax=ax,
                font_size=font_size,
                bbox=elbl_bbox,
            )
            for txt in elbl_artists.values():
                txt.set_zorder(4)

    should_show_legend = (
        show_legend
        if show_legend is not None
        else (created_fig and len(present_families) > 1)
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
    font_size: int = 8,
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
            forwarded to `plot_quiver` (single color, per-node sequence, or
            dictionary keyed by node ID, algebra, or role; accepts `xcolor`
            names/mixes, HTML hex codes, 8-bit integer RGB `(R, G, B)`, or
            normalized float RGB `(r, g, b)`). Defaults to `None`.
        node_alpha (float | None, optional): Explicit node fill opacity in
            `[0.0, 1.0]` forwarded to `plot_quiver`. Defaults to `None`.

    Returns:
        Figure | None: The Matplotlib `Figure` if `return_fig=True`, else
        None.

    Raises:
        ValueError: If `cols` is non-positive, or if `titles`, per-panel
            `layout`, or per-panel `label` sequences do not match the number
            of quivers.
    """
    from .quiver import Quiver as _Quiver

    if filename is None and save_to is not None:
        filename = save_to

    alpha_val = _validate_node_alpha(node_alpha)
    family_specs, split_u_su = _resolve_legend_family_specs(
        node_color, alpha_val
    )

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

    for idx, q_obj in enumerate(quiver_objs):
        ax = axes_flat[idx]
        for _, data in q_obj.graph.nodes(data=True):
            nd = data["data"]
            present_algebras.add(nd.algebra)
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
            node_color=node_color,
            node_alpha=node_alpha,
        )
        if title_list[idx] is not None:
            ax.set_title(str(title_list[idx]), fontsize=max(font_size + 1, 9))

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    present_families = (
        present_algebras
        if split_u_su
        else {
            ("U/SU" if alg in ("U", "SU") else alg) for alg in present_algebras
        }
    )

    should_show_legend = (
        show_legend if show_legend is not None else (len(present_families) > 1)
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
    bot_rect = 0.08 if (should_show_legend and handles) else 0.0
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
