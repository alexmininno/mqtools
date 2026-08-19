import networkx as nx
import matplotlib.pyplot as plt
from .core import Quiver


def plot_quiver(
    quiver: Quiver,
    label: str = "rank",
    ax=None,
    node_size: int = 500,
    font_size: int = 12,
):
    """
    Plots the quiver graph using NetworkX and Matplotlib.

    Visualizes the quiver structure with nodes labeled by the specified attribute
    and edge weights displayed if they are greater than 1.

    Args:
        quiver (Quiver): The quiver object to plot.
        label (str): The node attribute to display as the label. Options include:
            'rank', 'excess_number', 'cluster', 'count' (node index). Defaults to 'rank'.
        ax (matplotlib.axes.Axes, optional): The Matplotlib axes to plot on. 
            If None, a new figure is created and displayed using `plt.show()`.
        node_size (int): The display size of the nodes. Defaults to 500.
        font_size (int): The font size for labels and edge weights. Defaults to 12.
    """
    labels = {}
    for i, data in quiver.graph.nodes(data=True):
        node = data["data"]
        if label == "excess_number":
            labels[i] = node.excess_number
        elif label == "cluster":
            labels[i] = node.cluster
        elif label == "rank":
            labels[i] = node.rank
        elif label == "count":
            labels[i] = i
        else:
            print("label unidentified, using ranks")
            labels[i] = node.rank

    pos = nx.spring_layout(quiver.graph)
    nx.draw(
        quiver.graph,
        pos,
        node_size=node_size,
        labels=labels,
        with_labels=True,
        node_color=["#a5dff3" for _ in range(quiver.n)],
        ax=ax,
        font_size=font_size,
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
