"""Matplotlib visualization routines for magnetic quivers.

Renders quiver diagrams with gauge and flavor node geometries, rank and algebra
labels, self-loops, legends, and edge multiplicity annotations.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.patches import Arc

from .utils import _compute_tikz_positions


if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .quiver import Quiver

_HEADLESS_BACKENDS = frozenset(
    {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
)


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


def _draw_self_loop(
    ax: Any,
    pos_xy: tuple[float, float] | list[float],
    weight: Any = 1,
    edge_color: str = "black",
    edge_width: float = 1.3,
    font_size: int = 10,
    span: float = 1.0,
) -> None:
    """Draw a self-loop arc above a node position on a Matplotlib axis.

    Args:
        ax (Any): Matplotlib Axes instance.
        pos_xy (tuple[float, float] | list[float]): Node (x, y) coordinates.
        weight (Any): Loop multiplicity or charge tuple. Defaults to 1.
        edge_color (str): Stroke color of the loop arc. Defaults to `"black"`.
        edge_width (float): Stroke width of the loop arc in points. Defaults to
            `1.3`.
        font_size (int): Font size for loop multiplicity text. Defaults to 10.
        span (float): Coordinate span of the layout used to scale the loop.
            Defaults to 1.0.
    """
    x, y = float(pos_xy[0]), float(pos_xy[1])
    r = max(0.12 * span, 0.08)
    arc = Arc(
        (x, y + 0.65 * r),
        width=0.9 * r,
        height=1.1 * r,
        angle=0.0,
        theta1=200.0,
        theta2=340.0,
        edgecolor=edge_color,
        lw=edge_width,
    )
    # Draw full upper loop (theta1=-60 to 240) so top of loop is visible
    arc.theta1 = -55.0
    arc.theta2 = 235.0
    ax.add_patch(arc)
    if weight not in (1, (1, 1)):
        w_str = (
            f"{weight[0]},{weight[1]}"
            if isinstance(weight, tuple)
            else str(weight)
        )
        ax.text(
            x,
            y + 1.3 * r,
            w_str,
            ha="center",
            va="bottom",
            fontsize=max(font_size - 1, 6),
            color=edge_color,
        )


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

    mode = layout.lower().strip()
    if mode == "linear":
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
        is_linear_gauge = len(gauge_ids) <= 1 or (
            g_sub.number_of_edges() == len(gauge_ids) - 1
            and all(d <= 2 for d in degs.values())
            and sum(1 for d in degs.values() if d == 1) == 2
        )
        if is_linear_gauge:
            return _compute_tikz_positions(quiver, scale=1.0)
        raw = nx.kamada_kawai_layout(simple_g)
        return {int(k): (float(v[0]), float(v[1])) for k, v in raw.items()}

    if mode == "kamada_kawai":
        raw = nx.kamada_kawai_layout(simple_g)
    elif mode == "spring":
        raw = nx.spring_layout(simple_g, seed=layout_seed)
    elif mode == "spectral":
        raw = nx.spectral_layout(simple_g)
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
    if mode == "N":
        return node.N
    if mode == "rank":
        return node.rank
    if mode == "algebra":
        return f"{node.algebra}({node.N})"
    if mode == "index":
        return f"#{node_id}: {node.algebra}({node.N})"
    if mode == "excess":
        if node.is_flavor:
            return f"{node.algebra}({node.N})"
        return f"{node.algebra}({node.N})\ne={node.excess_number}"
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
    quiver: Quiver | str,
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
    edge_color: str = "black",
    edge_width: float = 1.5,
) -> Figure | None:
    """Plot a magnetic quiver graph using NetworkX and Matplotlib.

    Gauge nodes default to circular markers (`gauge_shape="o"`) and flavor
    nodes to square markers (`flavor_shape="s"`), colored by algebra family
    (`U`/`SU` in `#a5dff3`, `SO` in `red`, and `USp` in `blue`). Node marker
    areas can be tuned globally via `node_size` (and `flavor_node_size`) or
    per-node via a sequence or `{node_id: area}` dictionary so dense quivers
    keep all connecting edges unobstructed.

    Args:
        quiver (Quiver | str): Quiver instance or linear quiver string to
            visualize.
        ax (Any, optional): Target Matplotlib `Axes`. If a string is passed
            positionally, it is interpreted as `label` for backward
            compatibility. Defaults to None.
        layout (str | dict): Graph layout mode (`"auto"`, `"linear"`,
            `"kamada_kawai"`, `"spring"`, `"spectral"`, `"circular"`) or an
            explicit `{node_id: (x, y)}` dictionary. Defaults to `"auto"`.
        label (str): Node label mode: `"N"` (defining dimension, e.g. `8` for
            `SO(8)`), `"rank"` (Cartan rank, e.g. `4` for `SO(8)`),
            `"algebra"` (e.g. `U(2)`), `"index"` (e.g. `#0: U(2)`), `"excess"`
            (two-line algebra and `e=...` balance), `"excess_number"`,
            `"cluster"`, or `"count"`. Defaults to `"N"`.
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
        edge_color (str): Color of graph edges. Defaults to `"black"`.
        edge_width (float): Line width of graph edges in points. Defaults to
            `1.5`.

    Returns:
        Figure | None: The Matplotlib `Figure` if `return_fig=True`, else
        None.
    """
    if isinstance(quiver, str):
        from .quiver import Quiver as _Quiver

        quiver = _Quiver(quiver)
    if filename is None and save_to is not None:
        filename = save_to
    if isinstance(ax, str):
        label = ax
        ax = None

    created_fig = ax is None
    if quiver.n == 0:
        if created_fig:
            fig, ax = plt.subplots(figsize=figsize or (8, 6))
        else:
            fig = ax.figure
        if title is not None:
            ax.set_title(title)
        if filename is not None:
            fig.savefig(filename, dpi=dpi, bbox_inches="tight")
        if created_fig and show:
            _safe_plt_show(fig)
        elif created_fig:
            plt.close(fig)
        return fig if return_fig else None

    labels = {
        i: _format_node_plot_label(i, data["data"], label)
        for i, data in quiver.graph.nodes(data=True)
    }
    pos = _resolve_quiver_layout(quiver, layout=layout, layout_seed=layout_seed)

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    span = max(
        (max(xs) - min(xs)) if len(xs) > 1 else 1.0,
        (max(ys) - min(ys)) if len(ys) > 1 else 1.0,
        1.0,
    )

    def get_color(algebra: str) -> str:
        """Return the fill color corresponding to a gauge/flavor algebra.

        Args:
            algebra (str): Node algebra family (`"SO"`, `"USp"`, `"U"`, or
                `"SU"`).

        Returns:
            str: Matplotlib color name or hex code.
        """
        if algebra == "SO":
            return "red"
        if algebra == "USp":
            return "blue"
        return "#a5dff3"

    gauge_nodes: list[int] = []
    flavor_nodes: list[int] = []
    gauge_colors: list[str] = []
    flavor_colors: list[str] = []
    present_families: set[str] = set()

    for n, data in quiver.graph.nodes(data=True):
        node = data["data"]
        color = get_color(node.algebra)
        fam = "U/SU" if node.algebra in ("U", "SU") else node.algebra
        present_families.add(fam)
        if node.is_flavor:
            flavor_nodes.append(n)
            flavor_colors.append(color)
        else:
            gauge_nodes.append(n)
            gauge_colors.append(color)

    graph_nodes = list(quiver.graph.nodes())
    gauge_sizes = _resolve_node_sizes(graph_nodes, gauge_nodes, node_size)
    flavor_sizes = _resolve_node_sizes(
        graph_nodes,
        flavor_nodes,
        node_size,
        override_size=flavor_node_size,
    )

    if created_fig:
        fig, ax = plt.subplots(figsize=figsize or (8, 6))
    else:
        fig = ax.figure

    if gauge_nodes:
        nx.draw_networkx_nodes(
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
    if flavor_nodes:
        nx.draw_networkx_nodes(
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

    non_loop_edges = [(u, v) for u, v in quiver.graph.edges() if u != v]
    if non_loop_edges:
        nx.draw_networkx_edges(
            quiver.graph,
            pos,
            edgelist=non_loop_edges,
            edge_color=edge_color,
            width=edge_width,
            ax=ax,
        )

    for u, v, d in quiver.graph.edges(data=True):
        if u == v and u in pos:
            _draw_self_loop(
                ax,
                pos[u],
                weight=d.get("weight", 1),
                edge_color=edge_color,
                edge_width=edge_width,
                font_size=font_size,
                span=span,
            )

    nx.draw_networkx_labels(
        quiver.graph, pos, labels=labels, font_size=font_size, ax=ax
    )

    edge_labels: dict[tuple[int, int], Any] = {}
    for u, v, d in quiver.graph.edges(data=True):
        if u == v:
            continue
        w = d.get("weight", 1)
        if isinstance(w, tuple):
            if w != (1, 1):
                edge_labels[(u, v)] = (
                    f"({w[0]},{w[1]})" if w[1] != 1 else str(w[0])
                )
        elif isinstance(w, (int, float)) and w > 1:
            edge_labels[(u, v)] = w

    if edge_labels:
        nx.draw_networkx_edge_labels(
            quiver.graph,
            pos,
            edge_labels=edge_labels,
            ax=ax,
            font_size=font_size,
        )

    should_show_legend = (
        show_legend
        if show_legend is not None
        else (created_fig and len(present_families) > 1)
    )
    if should_show_legend:
        handles: list[Line2D] = []
        family_specs = [
            ("U/SU", "#a5dff3", "U / SU"),
            ("SO", "red", "SO"),
            ("USp", "blue", "USp"),
        ]
        for fam_key, col, fam_label in family_specs:
            if fam_key in present_families or show_legend is True:
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker=gauge_shape,
                        color="w",
                        label=fam_label,
                        markerfacecolor=col,
                        markersize=9,
                    )
                )
        if gauge_nodes:
            g_lbl = "Gauge (circle)" if gauge_shape == "o" else "Gauge"
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=gauge_shape,
                    color="w",
                    label=g_lbl,
                    markerfacecolor="lightgray",
                    markeredgecolor="black",
                    markersize=8,
                )
            )
        if flavor_nodes:
            f_lbl = "Flavor (square)" if flavor_shape == "s" else "Flavor"
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=flavor_shape,
                    color="w",
                    label=f_lbl,
                    markerfacecolor="lightgray",
                    markeredgecolor="black",
                    markersize=8,
                )
            )
        ax.legend(handles=handles, loc="best", fontsize=max(font_size - 1, 8))

    ax.margins(0.2)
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
