"""Base classes and plotting foundations for quiver transition diagrams.

Provides graph-building workflows, layout engines, and Matplotlib rendering
utilities for hierarchical moduli space directed graphs.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx

from ..physics import dim_hb as _dim_hb
from ..plotting import _safe_plt_show
from ..quiver import Quiver
from ..utils import (
    _is_numeric_color_seq,
    _parse_color_spec,
    sort_algebra_labels,
    tikz_preamble,
)


if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _format_diagram_edge_label_latex(label: str) -> str:
    """Format a diagram transition label for LaTeX math mode inside TikZ.

    Args:
        label (str): Raw transition slice or deformation label (e.g. `"A3"`,
            `"A1^(1)"`, `"SU(2)"`, `"a_1"`, `"h_{2,2}"`, `"A1_KP"`).

    Returns:
        str: LaTeX math-mode token with properly braced subscripts/superscripts.
    """
    m_mult = re.match(r"^(.*?)\s*\(x(\d+)\)$", label)
    if m_mult:
        base_tex = _format_diagram_edge_label_latex(m_mult.group(1))
        return f"{base_tex}\\; (\\times {m_mult.group(2)})"
    m_aff = re.match(r"^([A-Za-z]+)_?(\d+)\^\((\d+)\)$", label)
    if m_aff:
        return f"{m_aff.group(1)}_{{{m_aff.group(2)}}}^{{({m_aff.group(3)})}}"
    m_cartan = re.match(r"^([A-Za-z]+)(\d+)$", label)
    if m_cartan:
        return f"{m_cartan.group(1)}_{{{m_cartan.group(2)}}}"
    m_grp = re.match(r"^([A-Za-z]+)\((\d+)\)$", label)
    if m_grp:
        return f"\\mathrm{{{m_grp.group(1)}}}({m_grp.group(2)})"
    if "_" not in label or "_{" in label:
        return label
    base, sub = label.split("_", 1)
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
        """Compatibility property for legacy `parent_quiver` access.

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
        levels = {0: 0}
        try:
            for node in nx.topological_sort(self.graph):
                if node == 0:
                    continue
                preds = list(self.graph.predecessors(node))
                if preds:
                    levels[node] = max(levels[p] for p in preds) + 1
                else:
                    levels[node] = 0
        except nx.NetworkXUnfeasible:
            levels = dict(nx.single_source_shortest_path_length(self.graph, 0))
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
        dims: dict[int, int] = {}
        for i in active_nodes:
            if branch == "cb":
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

        for dim, nodes in dim_map.items():
            y = (dim - min_dim) / span if span > 0 else 0.5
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
        quiver_font_size: int | None = None,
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
            if figsize is None and draw_quivers and pos:
                y_levels = sorted({round(float(c[1]), 4) for c in pos.values()})
                row_counts = [
                    sum(
                        1
                        for c in pos.values()
                        if abs(float(c[1]) - yv) < 1e-3
                    )
                    for yv in y_levels
                ]
                auto_w = max(9.5, 3.4 * max(row_counts, default=1))
                auto_h = max(8.5, 2.05 * max(len(y_levels), 1))
                eff_figsize: tuple[float, float] = (
                    min(auto_w, 16.0),
                    min(auto_h, 16.0),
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
            nx.draw_networkx_nodes(
                self.graph,
                pos,
                node_size=node_size,
                node_color=diag_node_color,
                ax=ax,
            )
            nx.draw_networkx_labels(self.graph, pos, ax=ax)

            if solid_edges:
                nx.draw_networkx_edges(
                    self.graph,
                    pos,
                    edgelist=solid_edges,
                    arrowstyle="->",
                    arrowsize=20,
                    style="solid",
                    ax=ax,
                )
            if dashed_edges:
                nx.draw_networkx_edges(
                    self.graph,
                    pos,
                    edgelist=dashed_edges,
                    arrowstyle="->",
                    arrowsize=20,
                    style="dashed",
                    ax=ax,
                )
            if both_edges:
                nx.draw_networkx_edges(
                    self.graph,
                    pos,
                    edgelist=both_edges,
                    arrowstyle="->",
                    arrowsize=20,
                    style="solid",
                    connectionstyle="arc3,rad=0.14",
                    ax=ax,
                )
                nx.draw_networkx_edges(
                    self.graph,
                    pos,
                    edgelist=both_edges,
                    arrowstyle="->",
                    arrowsize=20,
                    style="dashed",
                    connectionstyle="arc3,rad=-0.14",
                    ax=ax,
                )
            edge_labels = {
                (u, v): ", ".join(sort_algebra_labels(d.get("types", [])))
                for u, v, d in self.graph.edges(data=True)
                if d.get("style", "solid") != "both"
            }
            if edge_labels:
                nx.draw_networkx_edge_labels(
                    self.graph, pos, edge_labels=edge_labels, ax=ax
                )
            for u, v in both_edges:
                d = self.graph.get_edge_data(u, v) or {}
                kp_raw = d.get("kp_types") or d.get("types", [])
                q_raw = d.get("quotient_types") or d.get("types", [])
                kp_lbl = ", ".join(sort_algebra_labels(kp_raw))
                q_lbl = ", ".join(sort_algebra_labels(q_raw))
                xu, yu = pos[u]
                xv, yv = pos[v]
                dx, dy = xv - xu, yv - yu
                mx, my = 0.5 * (xu + xv), 0.5 * (yu + yv)
                lbl_bbox = {
                    "boxstyle": "round,pad=0.15",
                    "fc": "white",
                    "ec": "none",
                    "alpha": 0.85,
                }
                if kp_lbl:
                    ax.text(
                        mx + 0.07 * dy,
                        my - 0.07 * dx,
                        kp_lbl,
                        ha="center",
                        va="center",
                        fontsize=10,
                        bbox=lbl_bbox,
                    )
                if q_lbl:
                    ax.text(
                        mx - 0.07 * dy,
                        my + 0.07 * dx,
                        q_lbl,
                        ha="center",
                        va="center",
                        fontsize=10,
                        bbox=lbl_bbox,
                    )
        else:
            ax.set_axis_off()
            if pos:
                xs = [float(coords[0]) for coords in pos.values()]
                ys = [float(coords[1]) for coords in pos.values()]
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                pad_frac = max(0.16, 0.72 * quiver_size)
                if x_max - x_min <= 1e-6:
                    ax.set_xlim(x_min - 0.5, x_max + 0.5)
                else:
                    x_span = x_max - x_min
                    ax.set_xlim(
                        x_min - pad_frac * x_span, x_max + pad_frac * x_span
                    )
                if y_max - y_min <= 1e-6:
                    ax.set_ylim(y_min - 0.5, y_max + 0.5)
                else:
                    y_span = y_max - y_min
                    ax.set_ylim(
                        y_min - pad_frac * y_span, y_max + pad_frac * y_span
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
            aspect_w = (
                min(1.45, max(0.85, float(ax_bbox.height / ax_bbox.width)))
                if ax_bbox.width > 1.0 and ax_bbox.height > 1.0
                else 1.0
            )
            eff_q_size = float(quiver_size)
            pad_box = 0.006
            center_ids = list(raw_centers.keys())
            min_scale = 1.0
            base_w_ref = max(eff_q_size * aspect_w, 1e-4)
            base_h_ref = max(eff_q_size * 1.06, 1e-4)
            for idx_a, nid_a in enumerate(center_ids):
                xa, ya = raw_centers[nid_a]
                for nid_b in center_ids[idx_a + 1 :]:
                    xb, yb = raw_centers[nid_b]
                    dx_ab = abs(xa - xb)
                    dy_ab = abs(ya - yb)
                    if dx_ab < 1e-5 and dy_ab < 1e-5:
                        continue
                    pair_scale = max(
                        dx_ab / (1.55 * base_w_ref),
                        dy_ab / (1.66 * base_h_ref),
                    )
                    if pair_scale < min_scale:
                        min_scale = pair_scale
            if min_scale < 1.0:
                eff_q_size = max(0.055, eff_q_size * min_scale)

            eff_q_size_w = min(float(quiver_size), eff_q_size * 1.85)
            eff_h_sep = 1.35 * eff_q_size * 1.06
            for idx_a, nid_a in enumerate(center_ids):
                xa, ya = raw_centers[nid_a]
                for nid_b in center_ids[idx_a + 1 :]:
                    xb, yb = raw_centers[nid_b]
                    dx_ab = abs(xa - xb)
                    dy_ab = abs(ya - yb)
                    if dy_ab < eff_h_sep and dx_ab > 1e-5:
                        max_w_size = dx_ab / (1.45 * max(aspect_w, 1e-4))
                        if max_w_size < eff_q_size_w:
                            eff_q_size_w = max(eff_q_size, max_w_size)

            eff_font_q = (
                quiver_font_size
                if quiver_font_size is not None
                else max(5, int(42 * eff_q_size))
            )

            card_geom: dict[int, tuple[float, float, float, float]] = {}
            for node_id, (cx, cy) in raw_centers.items():
                q = self.theory_store[node_id]
                if q.n == 0:
                    card_w = eff_q_size * aspect_w * 0.78
                    card_h = eff_q_size * 0.70
                else:
                    card_w = eff_q_size_w * aspect_w
                    card_h = eff_q_size * 1.06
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

            lbl_font = max(6, min(9, int(56 * eff_q_size)))
            callout_lbl_bbox = {
                "boxstyle": "round,pad=0.15",
                "fc": "white",
                "ec": "#cbd5e1",
                "lw": 0.5,
                "alpha": 0.92,
            }

            for edgelist, lstyle in (
                (solid_edges, "solid"),
                (dashed_edges, "dashed"),
            ):
                for u, v in edgelist:
                    if u not in card_geom or v not in card_geom:
                        continue
                    blocked = _edge_blocked_by_other_card(u, v)
                    if blocked:
                        ux, uy, uw, _ = card_geom[u]
                        vx, vy, vw, _ = card_geom[v]
                        sx = ux + 0.5 * uw + pad_box
                        sy = uy
                        tx = vx + 0.5 * vw + pad_box
                        ty = vy
                        conn_style = "arc3,rad=-0.26"
                    else:
                        (sx, sy), (tx, ty) = _ray_box_endpoints(u, v)
                        conn_style = "arc3,rad=0.0"
                    arrow = mpatches.FancyArrowPatch(
                        (sx, sy),
                        (tx, ty),
                        arrowstyle="-|>",
                        mutation_scale=12,
                        shrinkA=2.0,
                        shrinkB=2.0,
                        linewidth=1.15,
                        linestyle=lstyle,
                        connectionstyle=conn_style,
                        color="#1e293b",
                        transform=ax.transAxes,
                        zorder=2,
                        clip_on=False,
                    )
                    ax.add_patch(arrow)
                    e_data = self.graph.get_edge_data(u, v) or {}
                    e_lbl = ", ".join(
                        sort_algebra_labels(e_data.get("types", []))
                    )
                    if e_lbl:
                        if blocked:
                            dx_b, dy_b = tx - sx, ty - sy
                            lx = 0.5 * (sx + tx) - 0.13 * dy_b
                            ly = 0.5 * (sy + ty) + 0.13 * dx_b
                        else:
                            lx = 0.5 * (sx + tx)
                            ly = 0.5 * (sy + ty)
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
                for rad_val, lstyle in ((0.14, "solid"), (-0.14, "dashed")):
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
                dx, dy = tx - sx, ty - sy
                seg_len = math.hypot(dx, dy)
                nx_off = (dy / seg_len * 0.035) if seg_len > 1e-6 else 0.03
                ny_off = (-dx / seg_len * 0.035) if seg_len > 1e-6 else 0.0
                mx, my = 0.5 * (sx + tx), 0.5 * (sy + ty)
                if kp_lbl:
                    ax.text(
                        mx + nx_off,
                        my + ny_off,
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
                    ax.text(
                        mx - nx_off,
                        my - ny_off,
                        q_lbl,
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=lbl_font,
                        color="#0f172a",
                        bbox=callout_lbl_bbox,
                        zorder=5,
                    )

            hdr_font = max(6, min(9, int(52 * eff_q_size)))
            for node_id, (cx, cy, card_w, card_h) in card_geom.items():
                q = self.theory_store[node_id]
                card = mpatches.FancyBboxPatch(
                    (cx - 0.5 * card_w, cy - 0.5 * card_h),
                    card_w,
                    card_h,
                    boxstyle=f"round,pad={pad_box},rounding_size=0.016",
                    facecolor=card_fc,
                    edgecolor=card_ec,
                    linewidth=0.95,
                    transform=ax.transAxes,
                    zorder=3,
                    clip_on=False,
                )
                ax.add_patch(card)

                if not hide_nodes:
                    if layout == "dim_hb":
                        hb_v = _dim_hb(q, warn=False)
                        d_str = "N/A" if hb_v is None else str(hb_v)
                    else:
                        d_str = str(int(q.dim_cb))
                    ax.text(
                        cx,
                        cy + 0.5 * card_h - 0.002,
                        f"Q{node_id} (d={d_str})",
                        transform=ax.transAxes,
                        ha="center",
                        va="top",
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
                    body_y = cy if hide_nodes else (cy - 0.09 * card_h)
                    ax.text(
                        cx,
                        body_y,
                        empty_lbl,
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=max(9, int(80 * eff_q_size)),
                        color="#334155",
                        zorder=4,
                    )
                    continue

                inset_h = 0.88 * card_h if hide_nodes else 0.74 * card_h
                inset_y = (
                    cy - 0.44 * card_h if hide_nodes else cy - 0.46 * card_h
                )
                box_ax = ax.inset_axes(
                    [cx - 0.46 * card_w, inset_y, 0.92 * card_w, inset_h],
                    zorder=4,
                )
                box_ax.patch.set_alpha(0.0)
                eff_node_q = (
                    quiver_node_size
                    if quiver_node_size is not None
                    else max(
                        18,
                        int(
                            260
                            * eff_q_size
                            / max(1.0, (max(q.n, 1) / 4.0) ** 0.5)
                        ),
                    )
                )
                q.plot(
                    ax=box_ax,
                    label=quiver_label,
                    node_size=eff_node_q,
                    font_size=eff_font_q,
                    gauge_shape=gauge_shape,
                    flavor_shape=flavor_shape,
                    edge_width=0.9,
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

    def get_minimal_theories(self) -> list[int]:
        """Return the node IDs of the minimal theories in the diagram.

        A minimal theory is defined as a node with no outgoing edges
        (out-degree 0).

        Returns:
            list[int]: Node IDs corresponding to minimal theories.
        """
        self._ensure_built()
        return [n for n in self.graph.nodes() if self.graph.out_degree(n) == 0]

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
            dims: dict[int, int] = {}
            for nid in active_nodes:
                if branch == "cb":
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
                theory boxes (`xcolor` name/mix, HTML hex, or RGB tuple).
                Defaults to `None` (`"cyan!10"`).

        Returns:
            str: Complete TikZ `tikzpicture` source string.
        """
        self._ensure_built()
        pos = self._compute_tikz_layout(layout=layout, scale=scale)
        header = rf"\begin{{tikzpicture}}[baseline={baseline},font={font}]"
        definecolor_lines: list[str] = []
        fill_token = "cyan!10"
        if node_color is not None:
            rgba_ov, tikz_direct = _parse_color_spec(node_color)
            if tikz_direct is not None:
                fill_token = tikz_direct
            else:
                hex_code = (
                    f"{round(rgba_ov[0] * 255):02X}"
                    f"{round(rgba_ov[1] * 255):02X}"
                    f"{round(rgba_ov[2] * 255):02X}"
                )
                fill_token = "mqdiagcol"
                definecolor_lines.append(
                    f"    \\definecolor{{{fill_token}}}{{HTML}}{{{hex_code}}}"
                )

        lines: list[str] = [header, *definecolor_lines]
        for nid in sorted(self.theory_store.keys()):
            if nid not in pos:
                continue
            x, y = pos[nid]
            q = self.theory_store[nid]
            if show_dim:
                if layout == "dim_hb":
                    hb_v = _dim_hb(q, warn=False)
                    d_str = "N/A" if hb_v is None else str(hb_v)
                else:
                    d_str = str(int(q.dim_cb))
                lbl = f"$Q_{{{nid}}}\\; (d={d_str})$"
            else:
                lbl = f"$Q_{{{nid}}}$"
            lines.append(
                "    \\node[draw=black, thick, rounded corners=3pt, "
                f"fill={fill_token}, inner sep=3pt] "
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
            style_str = (
                "->, >=stealth, thick, dashed"
                if edge_style == "dashed"
                else "->, >=stealth, thick"
            )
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
                f"{cls_name} (unbuilt — call .build(), .plot(), or index "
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
