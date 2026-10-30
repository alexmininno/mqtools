"""Command-line and notebook visualization tools for extracting Hasse spines.

Implements depth-first search graph traversal to trace individual physical
transition chains through moduli space Hasse diagrams.
"""

from __future__ import annotations

import copy
import os
import sys
from typing import Any

import matplotlib.pyplot as plt

from ..plotting import _safe_plt_show
from .base import _TheoryStore
from .hasse import HasseDiagram


def interactive_spine_plot(
    hasse_diagram: HasseDiagram,
    filename: str | None = None,
    spine_choice: int | str | None = None,
    side_by_side: bool = False,
    save_to: str | None = None,
    **kwargs: Any,
) -> Any:
    """Render one or more maximal totally ordered spines from a Hasse diagram.

    Performs a depth-first traversal of the `HasseDiagram` DAG starting from
    the maximal (UV) state, filtering the multi-graph to isolate continuous
    physical transition sequences (spines) for sequential Kraft--Procesi and
    quotient transitions.

    Args:
        hasse_diagram (HasseDiagram): The moduli space diagram from which the
            topological sub-chain is extracted (built lazily if unbuilt).
        filename (str | None, optional): Output file path for saving the plot.
            When None, displays inline via `plt.show()`. Defaults to None.
        spine_choice (int | str | None, optional): Spine selector:
            `1..N` (1-indexed) or `0` (first spine), `"longest"` (or `"main"`),
            `"all"` (all spines), or an exact spine name key. When None,
            prompts interactively if `sys.stdin.isatty()` is True, and
            otherwise defaults to `"longest"`. Defaults to None.
        side_by_side (bool): When `spine_choice="all"`, if True renders all
            spines side-by-side as subplots in a single figure; if False,
            renders each spine as a separate plot. Defaults to False.
        save_to (str | None, optional): Alias for `filename`. Defaults to
            None.
        **kwargs (Any): Additional rendering options forwarded to
            `HasseDiagram.plot` (e.g. `layout`, `title`, `draw_quivers`,
            `quiver_size`, `figsize`, `dpi`, `show`, `return_fig`).

    Returns:
        Figure | list[Figure] | None: The Matplotlib `Figure` (or list of
        `Figure` objects when `spine_choice="all"` and `side_by_side=False`)
        if `return_fig=True`, else None.
    """
    out_fn = kwargs.pop("output_filename", None)
    if filename is None:
        filename = save_to if save_to is not None else out_fn
    hasse_diagram._ensure_built()
    spines = hasse_diagram.get_spines()
    if not spines:
        print("No spines found in the diagram.")
        return None

    keys = list(spines.keys())
    selected_names: list[str] = []

    if spine_choice is None:
        if sys.stdin is not None and sys.stdin.isatty():
            print("\n--- Available Spines ---")
            for idx, name in enumerate(keys):
                print(f"[{idx + 1}] {name}")
                print(f"    Transitions: {' -> '.join(spines[name])}")

            print("\nSelect spine (number, 'longest', 'all', or 'q'): ", end="")
            raw = input().strip()
            if raw.lower() in ("q", "quit"):
                return None
            spine_choice = raw
        else:
            spine_choice = "longest"

    if isinstance(spine_choice, int):
        if spine_choice == 0:
            selected_names = [keys[0]]
        elif 1 <= spine_choice <= len(keys):
            selected_names = [keys[spine_choice - 1]]
        else:
            print("Invalid choice.")
            return None
    elif isinstance(spine_choice, str):
        sc = spine_choice.strip()
        if sc.lower() == "all":
            selected_names = list(keys)
        elif sc.lower() in ("longest", "main"):
            longest_key = max(keys, key=lambda k: len(spines[k]))
            selected_names = [longest_key]
        elif sc in spines:
            selected_names = [sc]
        elif sc.isdigit():
            idx = int(sc)
            if idx == 0:
                selected_names = [keys[0]]
            elif 1 <= idx <= len(keys):
                selected_names = [keys[idx - 1]]
            else:
                print("Invalid choice.")
                return None
        else:
            print("Invalid choice.")
            return None
    else:
        print("Invalid choice.")
        return None

    roots = [n for n, d in hasse_diagram.graph.in_degree() if d == 0]
    if not roots:
        print("Error: No root found in the diagram.")
        return None
    root = roots[0]

    expected_sequence: list[str] = []

    def find_path(
        current_node: int,
        sequence_idx: int,
        current_path_nodes: list[int],
        current_path_edges: list[tuple[int, int]],
    ) -> tuple[list[int] | None, list[tuple[int, int]] | None]:
        """Trace a physical transition sequence through the Hasse diagram.

        Traverses the directed edges of the moduli-space DAG, matching edge
        transition labels against `expected_sequence` (preserving affine
        `"^(1)"` suffixes before falling back to stripped labels) to
        reconstruct the ordered spine.

        Args:
            current_node (int): Current diagram node ID in the DFS traversal.
            sequence_idx (int): Current index in `expected_sequence`.
            current_path_nodes (list[int]): Accumulated node IDs along the
                path.
            current_path_edges (list[tuple[int, int]]): Accumulated directed
                edges along the path.

        Returns:
            tuple[list[int] | None, list[tuple[int, int]] | None]: Matched
            `(path_nodes, path_edges)` or `(None, None)` if no path matches.
        """
        if sequence_idx == len(expected_sequence):
            return current_path_nodes, current_path_edges

        raw_expected = expected_sequence[sequence_idx].lower().replace("_", "")
        stripped_expected = raw_expected.replace("^(1)", "")

        # Pass 1: exact normalized match preserving ^(1) (e.g. A2 vs A2^(1))
        for neighbor in hasse_diagram.graph.successors(current_node):
            edge_data = hasse_diagram.graph.get_edge_data(
                current_node, neighbor
            )
            exact_types = [
                t.lower().replace("_", "") for t in edge_data.get("types", [])
            ]
            if raw_expected in exact_types:
                res_nodes, res_edges = find_path(
                    neighbor,
                    sequence_idx + 1,
                    current_path_nodes + [neighbor],
                    current_path_edges + [(current_node, neighbor)],
                )
                if res_nodes:
                    return res_nodes, res_edges

        # Pass 2: fallback stripping ^(1) when raw_expected had no ^(1)
        if "^(1)" not in raw_expected:
            for neighbor in hasse_diagram.graph.successors(current_node):
                edge_data = hasse_diagram.graph.get_edge_data(
                    current_node, neighbor
                )
                stripped_types = [
                    t.lower().replace("_", "").replace("^(1)", "")
                    for t in edge_data.get("types", [])
                ]
                if stripped_expected in stripped_types:
                    res_nodes, res_edges = find_path(
                        neighbor,
                        sequence_idx + 1,
                        current_path_nodes + [neighbor],
                        current_path_edges + [(current_node, neighbor)],
                    )
                    if res_nodes:
                        return res_nodes, res_edges
        return None, None

    pruned_diagrams: list[tuple[str, HasseDiagram]] = []
    for selected_name in selected_names:
        expected_sequence = spines[selected_name]
        print(f"\nExtracting spine: {selected_name}")
        path_nodes, path_edges = find_path(root, 0, [root], [])

        if not path_nodes:
            print(f"Debug: expected_sequence = {expected_sequence}")
            print(
                f"Debug: root = {root}, out_edges = "
                f"{list(hasse_diagram.graph.edges(root, data=True))}"
            )
            print("Error: Could not reconstruct the path in the diagram.")
            continue

        pruned_graph = hasse_diagram.graph.edge_subgraph(path_edges).copy()
        pruned_diagram = copy.copy(hasse_diagram)
        pruned_diagram.graph = pruned_graph
        pruned_diagram.theory_store = _TheoryStore(
            {
                n: hasse_diagram.theory_store[n]
                for n in pruned_graph.nodes()
                if n in hasse_diagram.theory_store
            }
        )
        pruned_diagrams.append((selected_name, pruned_diagram))

    if not pruned_diagrams:
        return None

    user_title = kwargs.pop("title", None)
    draw_quivers = kwargs.pop("draw_quivers", True)
    quiver_size = kwargs.pop("quiver_size", 0.15)
    layout = kwargs.pop("layout", "hierarchical")
    figsize = kwargs.pop("figsize", None)
    dpi = kwargs.pop("dpi", 300)
    show = kwargs.pop("show", True)
    return_fig = kwargs.pop("return_fig", False)

    if len(pruned_diagrams) > 1 and side_by_side:
        n_panels = len(pruned_diagrams)
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=figsize or (6 * n_panels, 8),
            squeeze=False,
        )
        for idx, (sname, p_diag) in enumerate(pruned_diagrams):
            p_diag.plot(
                ax=axes[0, idx],
                layout=layout,
                title=f"Spine: {sname}",
                draw_quivers=draw_quivers,
                quiver_size=quiver_size,
                show=False,
                return_fig=False,
                **kwargs,
            )
        if user_title:
            fig.suptitle(user_title)
        plt.tight_layout()
        if filename is not None:
            print(f"Spines extracted. Plotting to {filename}...")
            fig.savefig(filename, dpi=dpi, bbox_inches="tight")
            print("Done!")
            plt.close(fig)
        elif show:
            _safe_plt_show(fig)
        else:
            plt.close(fig)
        return fig if return_fig else None

    figs: list[Any] = []
    for idx, (sname, p_diag) in enumerate(pruned_diagrams):
        if filename is None:
            out_file = None
        elif len(pruned_diagrams) == 1:
            out_file = filename
        else:
            stem, ext = os.path.splitext(filename)
            out_file = f"{stem}_{idx + 1}{ext or '.png'}"

        if out_file is not None:
            print(f"Spine extracted. Plotting to {out_file}...")
        fig = p_diag.plot(
            filename=out_file,
            layout=layout,
            title=user_title or f"Spine: {sname}",
            draw_quivers=draw_quivers,
            quiver_size=quiver_size,
            figsize=figsize,
            dpi=dpi,
            show=show,
            return_fig=return_fig,
            **kwargs,
        )
        if out_file is not None:
            print("Done!")
        figs.append(fig)

    if return_fig:
        return figs[0] if len(figs) == 1 else figs
    return None
