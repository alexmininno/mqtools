# Module: `mqtools.plotting`

## Function `plot_quiver`

**Signature:** `plot_quiver(quiver: mqtools.core.Quiver, label: str = 'rank', ax=None, node_size: int = 1200, font_size: int = 12)`


Plots the quiver graph using NetworkX and Matplotlib.

Visualizes the quiver structure with nodes labeled by the specified attribute
and edge weights displayed if they are greater than 1.

Args:
    quiver (Quiver): The quiver object to plot.
    label (str): The node attribute to display as the label. Options include:
        'rank', 'excess_number', 'cluster', 'count' (node index). Defaults to 'rank'.
    ax (matplotlib.axes.Axes, optional): The Matplotlib axes to plot on. 
        If None, a new figure is created and displayed using `plt.show()`.
    node_size (int): The display size of the nodes. Defaults to 1200.
    font_size (int): The font size for labels and edge weights. Defaults to 12.


#### Example
```python
from mqtools.plotting import plot_quiver
output = plot_quiver(quiver=Quiver(node_list=[1, QuiverNode(4, is_flavor=True)], edges_list=[(0, 1)]), label='rank', ax=None, node_size=1, font_size=1)
```
**Output:**
```
None
```

**Plot generated:**
![plot_quiver Output](images/mqtools_plotting_plot_quiver.png)
