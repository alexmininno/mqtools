"""Command-line and notebook visualization tools for extracting Hasse spines.

Implements depth-first search graph traversal to trace individual physical
transition chains through moduli space Hasse diagrams.
"""

from __future__ import annotations

import copy
import os
import re
import sys
from typing import Any

import matplotlib.pyplot as plt

from ..plotting import _safe_plt_show
from ..utils import _emit_user_warning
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
            `quiver_size`, `figsize`, `dpi`, `show`, `return_fig`, `verbose`).

    Returns:
        Figure | list[Figure] | None: The Matplotlib `Figure` (or list of
        `Figure` objects when `spine_choice="all"` and `side_by_side=False`)
        if `return_fig=True`, else None.

    Raises:
        ValueError: If `spine_choice` is out of range, has an invalid type, or
            does not match any spine in `hasse_diagram`.
    """
    out_fn = kwargs.pop("output_filename", None)
    verbose = bool(kwargs.pop("verbose", False))
    if filename is None:
        filename = save_to if save_to is not None else out_fn
    hasse_diagram._ensure_built()
    spines = hasse_diagram.get_spines()
    if not spines:
        _emit_user_warning("No spines found in the diagram.", stacklevel=2)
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

    if isinstance(spine_choice, bool):
        raise ValueError(
            f"Invalid spine_choice {spine_choice!r}; expected an integer "
            f"0..{len(keys)}, 'longest', 'all', or a spine key."
        )
    if isinstance(spine_choice, int):
        if spine_choice == 0:
            selected_names = [keys[0]]
        elif 1 <= spine_choice <= len(keys):
            selected_names = [keys[spine_choice - 1]]
        else:
            raise ValueError(
                f"Invalid spine_choice {spine_choice!r}; expected an integer "
                f"in 0..{len(keys)}."
            )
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
                raise ValueError(
                    f"Invalid spine_choice {spine_choice!r}; expected an "
                    f"integer in 0..{len(keys)}."
                )
        else:
            raise ValueError(
                f"Invalid spine_choice {spine_choice!r}; expected 'longest', "
                f"'all', an index in 0..{len(keys)}, or one of {keys}."
            )
    else:
        raise ValueError(
            f"Invalid spine_choice {spine_choice!r}; expected int, str, or "
            "None."
        )

    roots = [n for n, d in hasse_diagram.graph.in_degree() if d == 0]
    if not roots:
        _emit_user_warning(
            "No root node (in-degree 0) found in the diagram.",
            stacklevel=2,
        )
        return None
    root = roots[0]

    expected_sequence: list[str] = []
    target_jump_edge: tuple[int, int] | None = None
    is_main_kp_spine = False

    def _match_step_label(
        edge_data: dict[str, Any],
        raw_exp: str,
        stripped_exp: str,
        *,
        allow_stripped: bool,
        is_target_jump: bool,
    ) -> tuple[str, str] | None:
        """Resolve `(chosen_label, style)` for a candidate spine edge step.

        Args:
            edge_data (dict[str, Any]): Edge attribute dictionary on
                `hasse_diagram.graph`.
            raw_exp (str): Normalized expected label preserving `"^(1)"`.
            stripped_exp (str): Normalized expected label without `"^(1)"`.
            allow_stripped (bool): Whether `"^(1)"`-stripped fallback is
                active.
            is_target_jump (bool): Whether this edge matches the spine's
                designated quotient jump `(u_jump, v_jump)`.

        Returns:
            tuple[str, str] | None: `(canonical_label, "solid" | "dashed")` or
            `None` if the edge does not match.
        """
        kp_list = list(edge_data.get("kp_types") or [])
        q_list = list(edge_data.get("quotient_types") or [])
        all_list = list(edge_data.get("types") or [])

        def _norm(s: str) -> str:
            """Normalize a transition label token for comparison.

            Args:
                s (str): Raw transition label string.

            Returns:
                str: Lowercased, underscore-stripped label token.
            """
            return (
                s.lower().replace("_", "").replace("^(1)", "")
                if allow_stripped
                else s.lower().replace("_", "")
            )

        target_tok = stripped_exp if allow_stripped else raw_exp

        if is_main_kp_spine:
            pools: list[tuple[list[str], str]] = [
                (kp_list or all_list, "solid")
            ]
        elif is_target_jump:
            pools = [(q_list, "dashed"), (kp_list, "solid")]
        else:
            pools = [(kp_list, "solid"), (q_list, "dashed")]

        for cand_list, mode_style in pools:
            for lbl in cand_list:
                if _norm(lbl) == target_tok:
                    return lbl, mode_style

        fallback_style = (
            "dashed" if edge_data.get("style") == "dashed" else "solid"
        )
        for lbl in all_list:
            if _norm(lbl) == target_tok:
                return lbl, fallback_style
        return None

    def find_path(
        current_node: int,
        sequence_idx: int,
        current_path_nodes: list[int],
        current_path_steps: list[tuple[int, int, str, str]],
        *,
        require_jump: bool,
    ) -> tuple[list[int] | None, list[tuple[int, int, str, str]] | None]:
        """Trace a physical transition sequence through the Hasse diagram.

        Traverses the directed edges of the moduli-space DAG, matching edge
        transition labels against `expected_sequence` (preserving affine
        `"^(1)"` suffixes before falling back to stripped labels) to
        reconstruct the ordered spine together with per-edge transition labels
        and styles.

        Args:
            current_node (int): Current diagram node ID in the DFS traversal.
            sequence_idx (int): Current index in `expected_sequence`.
            current_path_nodes (list[int]): Accumulated node IDs along the
                path.
            current_path_steps (list[tuple[int, int, str, str]]): Accumulated
                `(u, v, label, style)` steps along the path.
            require_jump (bool): If `True` and `target_jump_edge` is set,
                require the completed path to traverse `target_jump_edge`.

        Returns:
            tuple[list[int] | None, list[tuple[int, int, str, str]] | None]:
            Matched `(path_nodes, path_steps)` or `(None, None)` if no path
            matches.
        """
        if sequence_idx == len(expected_sequence):
            if (
                require_jump
                and target_jump_edge is not None
                and not any(
                    (u_s, v_s) == target_jump_edge
                    for u_s, v_s, _, _ in current_path_steps
                )
            ):
                return None, None
            return current_path_nodes, current_path_steps

        raw_expected = expected_sequence[sequence_idx].lower().replace("_", "")
        stripped_expected = raw_expected.replace("^(1)", "")

        # Pass 1: exact normalized match preserving ^(1) (e.g. A2 vs A2^(1))
        for neighbor in hasse_diagram.graph.successors(current_node):
            edge_data = hasse_diagram.graph.get_edge_data(
                current_node, neighbor
            )
            hit = _match_step_label(
                edge_data,
                raw_expected,
                stripped_expected,
                allow_stripped=False,
                is_target_jump=(current_node, neighbor) == target_jump_edge,
            )
            if hit is not None:
                res_nodes, res_steps = find_path(
                    neighbor,
                    sequence_idx + 1,
                    current_path_nodes + [neighbor],
                    [
                        *current_path_steps,
                        (current_node, neighbor, hit[0], hit[1]),
                    ],
                    require_jump=require_jump,
                )
                if res_nodes:
                    return res_nodes, res_steps

        # Pass 2: fallback stripping ^(1) when raw_expected had no ^(1)
        if "^(1)" not in raw_expected:
            for neighbor in hasse_diagram.graph.successors(current_node):
                edge_data = hasse_diagram.graph.get_edge_data(
                    current_node, neighbor
                )
                hit = _match_step_label(
                    edge_data,
                    raw_expected,
                    stripped_expected,
                    allow_stripped=True,
                    is_target_jump=(current_node, neighbor) == target_jump_edge,
                )
                if hit is not None:
                    res_nodes, res_steps = find_path(
                        neighbor,
                        sequence_idx + 1,
                        current_path_nodes + [neighbor],
                        [
                            *current_path_steps,
                            (current_node, neighbor, hit[0], hit[1]),
                        ],
                        require_jump=require_jump,
                    )
                    if res_nodes:
                        return res_nodes, res_steps
        return None, None

    pruned_diagrams: list[tuple[str, HasseDiagram]] = []
    jump_re = re.compile(r"^Quotient Jump:\s*.+?\s*\(Q(\d+)\s*->\s*Q(\d+)\)$")
    for selected_name in selected_names:
        expected_sequence = spines[selected_name]
        is_main_kp_spine = selected_name == "Main KP Branch"
        m_jump = jump_re.match(selected_name)
        target_jump_edge = (
            (int(m_jump.group(1)), int(m_jump.group(2))) if m_jump else None
        )
        if verbose:
            print(f"\nExtracting spine: {selected_name}")
        path_nodes, path_steps = find_path(
            root, 0, [root], [], require_jump=target_jump_edge is not None
        )
        if not path_nodes and target_jump_edge is not None:
            path_nodes, path_steps = find_path(
                root, 0, [root], [], require_jump=False
            )

        if not path_nodes or path_steps is None:
            _emit_user_warning(
                f"Could not reconstruct spine {selected_name!r} "
                f"({expected_sequence}) from root Q{root}.",
                stacklevel=2,
            )
            continue

        path_edges = [(u_s, v_s) for u_s, v_s, _, _ in path_steps]
        pruned_graph = hasse_diagram.graph.edge_subgraph(path_edges).copy()
        for u_s, v_s, chosen_lbl, step_style in path_steps:
            e_attr = pruned_graph.edges[u_s, v_s]
            e_attr["types"] = [chosen_lbl]
            e_attr["style"] = step_style
            if step_style == "dashed":
                e_attr["quotient_types"] = [chosen_lbl]
                e_attr["kp_types"] = []
            else:
                e_attr["kp_types"] = [chosen_lbl]
                e_attr["quotient_types"] = []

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
            if verbose:
                print(f"Spines extracted. Plotting to {filename}...")
            fig.savefig(filename, dpi=dpi, bbox_inches="tight")
            if verbose:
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

        if out_file is not None and verbose:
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
        if out_file is not None and verbose:
            print("Done!")
        figs.append(fig)

    if return_fig:
        return figs[0] if len(figs) == 1 else figs
    return None
