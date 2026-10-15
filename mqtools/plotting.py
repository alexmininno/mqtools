r"""Matplotlib visualization routines for magnetic quivers.

Renders quiver diagrams with gauge and flavor node geometries, rank labels,
and directed edge multiplicity annotations.
"""

import matplotlib.pyplot as plt
import networkx as nx

from .quiver import Quiver


def plot_quiver(
    quiver: Quiver,
    label: str = "rank",
    ax=None,
    node_size: int = 1200,
    font_size: int = 12,
):
    """Plots the quiver graph using NetworkX and Matplotlib.

    Visualizes the quiver structure with nodes labeled by a given attribute
    and edge weights displayed if they are greater than 1.

    Args:
        quiver (Quiver): The quiver object to plot.
        label (str): The node attribute to display as label. Options:
            'rank', 'excess_number', 'cluster', 'count' (node index). Defaults
            to 'rank'.
        ax (matplotlib.axes.Axes, optional): The Matplotlib axes to plot on.
            If None, a new figure is created and displayed using `plt.show()`.
        node_size (int): The display size of the nodes. Defaults to 1200.
        font_size (int): Font size for labels and edge weights. Defaults to 12.
    """
    labels = {}
    for i, data in quiver.graph.nodes(data=True):
        node = data["data"]
        if label == "excess_number":
            labels[i] = node.excess_number
        elif label == "cluster":
            labels[i] = node.cluster
        elif label == "rank":
            labels[i] = node.N
        elif label == "count":
            labels[i] = i
        else:
            print("label unidentified, using ranks")
            labels[i] = node.N

    pos = nx.kamada_kawai_layout(quiver.graph)

    # Split nodes into gauge and flavor for shapes
    gauge_nodes = []
    flavor_nodes = []
    gauge_colors = []
    flavor_colors = []

    def get_color(algebra):
        if algebra == "SO":
            return "red"
        if algebra == "USp":
            return "blue"
        return "#a5dff3"  # U

    for n, data in quiver.graph.nodes(data=True):
        node = data["data"]
        color = get_color(node.algebra)
        if node.is_flavor:
            flavor_nodes.append(n)
            flavor_colors.append(color)
        else:
            gauge_nodes.append(n)
            gauge_colors.append(color)

    # Draw nodes
    nx.draw_networkx_nodes(
        quiver.graph,
        pos,
        nodelist=gauge_nodes,
        node_color=gauge_colors,
        node_shape="o",
        node_size=node_size,
        ax=ax,
    )
    if flavor_nodes:
        nx.draw_networkx_nodes(
            quiver.graph,
            pos,
            nodelist=flavor_nodes,
            node_color=flavor_colors,
            node_shape="s",
            node_size=node_size,
            ax=ax,
        )

    # Draw edges
    nx.draw_networkx_edges(quiver.graph, pos, ax=ax)

    # Draw labels
    nx.draw_networkx_labels(
        quiver.graph, pos, labels=labels, font_size=font_size, ax=ax
    )

    # Draw edge weights if > 1
    edge_labels = {
        (u, v): d["weight"]
        for u, v, d in quiver.graph.edges(data=True)
        if d.get("weight", 1) > 1
    }
    nx.draw_networkx_edge_labels(
        quiver.graph,
        pos,
        edge_labels=edge_labels,
        ax=ax,
        font_size=font_size,
    )

    if ax is None:
        plt.show()
