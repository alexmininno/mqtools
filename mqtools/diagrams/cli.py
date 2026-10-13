r"""Command-line visualization tools for extracting and plotting spines.

Implements depth-first search graph traversal to trace individual physical
transition chains through complex moduli space Hasse diagrams.
"""

import copy

from .hasse import HasseDiagram


def interactive_spine_plot(
    hasse_diagram: HasseDiagram,
    output_filename: str = "spine_plot.png",
    spine_choice: int | None = None,
    **kwargs,
):
    r"""Renders a maximal totally ordered sub-chain from a Hasse diagram.

    This function performs a depth-first traversal of the `HasseDiagram` DAG
    starting from the maximal (UV) state, filtering the multi-graph to isolate
    a single, continuous physical transition sequence. This resolves
    overlapping topological branches, allowing for the linear visualization
    of sequential Kraft-Procesi and quotient transitions.

    Args:
        hasse_diagram (HasseDiagram): The populated moduli space graph from
            which the topological sub-chain is extracted.
        output_filename (str, optional): The file path for the resulting PNG
            rendering. Defaults to "spine_plot.png".
        spine_choice (int, optional): An integer (1-indexed) dictating the exact
            topological spine to extract, bypassing the interactive terminal
            prompt.
        **kwargs: Additional rendering configuration passed to
            `HasseDiagram.plot()`, such as `layout`, `title`, and
            `draw_quivers`.

    Notes:
        The DFS path reconstruction matches edge transition symmetry strings
        against the sequence arrays returned by `hasse_diagram.get_spines()`.
        Unmatched branches are pruned from the underlying `networkx` graph
        before invoking the plot renderer.
    """
    spines = hasse_diagram.get_spines()
    if not spines:
        print("No spines found in the diagram.")
        return

    keys = list(spines.keys())

    if spine_choice is None:
        print("\n--- Available Spines ---")
        for idx, name in enumerate(keys):
            print(f"[{idx + 1}] {name}")
            print(f"    Transitions: {' -> '.join(spines[name])}")

        print("\nSelect spine: ", end="")
        try:
            choice = int(input().strip())
        except ValueError:
            print("Invalid input.")
            return
    else:
        choice = spine_choice

    if choice < 1 or choice > len(keys):
        print("Invalid choice.")
        return

    selected_name = keys[choice - 1]
    expected_sequence = spines[selected_name]

    print(f"\nExtracting spine: {selected_name}")

    roots = [n for n, d in hasse_diagram.graph.in_degree() if d == 0]
    if not roots:
        print("Error: No root found in the diagram.")
        return
    root = roots[0]

    nodes_to_keep = {root}
    edges_to_keep = []

    def find_path(
        current_node, sequence_idx, current_path_nodes, current_path_edges
    ):
        r"""Traces a physical transition sequence through the Hasse diagram.

        Traverses the directed edges of the moduli space diagram, matching the
        topological transitions encoded in the edge metadata against the
        expected sequence array (e.g., $A_5^{(1)}$, $d_6$). Reconstructs the
        exact physical spine corresponding to the maximal totally ordered
        sub-chain of quiver transitions.

        Args:
            current_node (int): The current quiver node index in the DFS
                traversal.
            sequence_idx (int): The index mapping to the current expected
                transition string in the physical sequence array.
            current_path_nodes (List[int]): The accumulated sequence of
                visited node indices forming the topological trace.
            current_path_edges (List[Tuple[int, int]]): The accumulated sequence
                of traversed directed edges representing the transition
                sequence.

        Returns:
            Tuple[Optional[List[int]], Optional[List[Tuple[int, int]]]]: The
                completed sequence of nodes and directed edges forming the
                physical spine. Returns `(None, None)` if the topological trace
                terminates without satisfying the expected sequence.
        """
        if sequence_idx == len(expected_sequence):
            return current_path_nodes, current_path_edges

        expected_type = (
            expected_sequence[sequence_idx]
            .lower()
            .replace("_", "")
            .replace("^(1)", "")
        )

        for neighbor in hasse_diagram.graph.successors(current_node):
            edge_data = hasse_diagram.graph.get_edge_data(
                current_node, neighbor
            )
            edge_types = [
                t.lower().replace("_", "").replace("^(1)", "")
                for t in edge_data.get("types", [])
            ]

            if expected_type in edge_types or any(
                expected_type == et for et in edge_types
            ):
                res_nodes, res_edges = find_path(
                    neighbor,
                    sequence_idx + 1,
                    current_path_nodes + [neighbor],
                    current_path_edges + [(current_node, neighbor)],
                )
                if res_nodes:
                    return res_nodes, res_edges
        return None, None

    path_nodes, path_edges = find_path(root, 0, [], [])

    if not path_nodes:
        print(f"Debug: expected_sequence = {expected_sequence}")
        print(
            f"Debug: root = {root}, out_edges = "
            f"{list(hasse_diagram.graph.edges(root, data=True))}"
        )

    if path_nodes:
        nodes_to_keep.update(path_nodes)
        edges_to_keep.extend(path_edges)

        pruned_graph = hasse_diagram.graph.edge_subgraph(edges_to_keep).copy()

        pruned_diagram = copy.copy(hasse_diagram)
        pruned_diagram.graph = pruned_graph

        print(f"Spine extracted. Plotting to {output_filename}...")

        title = kwargs.pop("title", f"Spine: {selected_name}")
        draw_quivers = kwargs.pop("draw_quivers", True)
        quiver_size = kwargs.pop("quiver_size", 0.15)
        layout = kwargs.pop("layout", "hierarchical")

        pruned_diagram.plot(
            filename=output_filename,
            layout=layout,
            title=title,
            draw_quivers=draw_quivers,
            quiver_size=quiver_size,
            **kwargs,
        )
        print("Done!")
    else:
        print("Error: Could not reconstruct the path in the diagram.")
