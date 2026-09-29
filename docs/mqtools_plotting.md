# Module: `mqtools.plotting`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

## Functions

### `plot_quiver`

The `plot_quiver` function generates a graphical representation of the quiver $\mathcal{Q} = (\mathcal{V}, \mathcal{E})$ associated to a given gauge theory. The physical data—gauge groups, flavor groups, and matter content—are explicitly mapped onto a colored graph topology.

The vertices $v \in \mathcal{V}$ are partitioned into dynamical gauge nodes and rigid flavor nodes, $\mathcal{V} = \mathcal{V}_{\text{gauge}} \cup \mathcal{V}_{\text{flavor}}$. The function assigns node shapes accordingly:
- **Circles ($\circ$)** for gauge groups $G_v$, contributing propagating vector multiplets.
- **Squares ($\square$)** for flavor groups $F_v$, mapping to non-dynamical global symmetries.

The choice of the algebra $\mathfrak{g}_v$ dictates the node color:
- **Light Blue** for unitary or special unitary algebras, $\mathfrak{g}_v \in \{\mathfrak{u}(N_v), \mathfrak{su}(N_v)\}$.
- **Red** for orthogonal algebras, $\mathfrak{g}_v = \mathfrak{so}(N_v)$.
- **Blue** for symplectic algebras, $\mathfrak{g}_v = \mathfrak{usp}(N_v)$.

The edges $e = (v,w) \in \mathcal{E}$ encode the bifundamental hypermultiplets. The graph layout is computed via a Kamada-Kawai algorithm. The edge weight $A_{vw}$ specifies the multiplicity of hypermultiplets transforming in the bifundamental representation $(\mathbf{f}_v, \mathbf{f}_w)$. The multiplicity $A_{vw}$ is drawn on the edge if $A_{vw} > 1$.

Nodes are labeled by evaluating the property $\lambda(v)$ specified by the `label` argument. The supported mappings are:
- **Rank (`"rank"`)**: The fundamental rank $N_v$ of the algebra.
- **Excess Number (`"excess_number"`)**: The conformal imbalance $e_v = \sum_{w \in \mathcal{V}} A_{vw} N_w - 2N_v$.
- **Cluster (`"cluster"`)**: The partition index $c_v$.
- **Node Index (`"count"`)**: The integer identifier $v$.

**Arguments:**
- `quiver` (`Quiver`): The quiver object to plot.
- `label` (`str`, optional): The node attribute to display as the label (`"rank"`, `"excess_number"`, `"cluster"`, `"count"`). Defaults to `"rank"`.
- `ax` (`matplotlib.axes.Axes`, optional): The Matplotlib axes to plot on. If `None`, a new figure is created.
- `node_size` (`int`, optional): The display size of the nodes. Defaults to 1200.
- `font_size` (`int`, optional): The font size for labels and edge weights. Defaults to 12.

**Example Usage:**

```python
import matplotlib.pyplot as plt
from mqtools.core import Quiver, QuiverNode
from mqtools.plotting import plot_quiver

nodes = [
    QuiverNode(2, algebra="U", is_flavor=True),
    QuiverNode(3, algebra="SU"),
    QuiverNode(4, algebra="SO"),
    QuiverNode(5, algebra="USp")
]
edges = [(0, 1, 1), (1, 2, 2), (2, 3, 1)]
q = Quiver(nodes, edges)

fig, ax = plt.subplots(figsize=(6, 4))
plot_quiver(q, label="rank", ax=ax)
fig.savefig("scratch/test_plot.png")
```

**Output:**
```
Testing plot_quiver...
Plot saved to scratch/test_plot.png
```
The function outputs a graphical plot displaying the quiver with node ranks $2, 3, 4, 5$. The first node (flavor) is rendered as a square, while the remaining nodes (gauge) are rendered as circles. An edge multiplicity of $2$ is displayed between the $SU(3)$ and $SO(4)$ nodes.
