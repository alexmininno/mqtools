# Module: `mqtools.plotting`

**Required Modules:** `mqtools.plotting`, `mqtools.generation.dynkin`, `mqtools.core`, `matplotlib`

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
from mqtools.generation.dynkin import AffineDynkinQuivers

# Left Quiver: Affine E6 (unitary)
q_left = AffineDynkinQuivers(6).get_e6()

# Right Quiver: Orthosymplectic dual
nodes = [
    QuiverNode(4, algebra="USp"),  # 0: Center
    QuiverNode(4, algebra="SO"),  # 1: Branch 1
    QuiverNode(2, algebra="USp"),  # 2: Branch 1
    QuiverNode(2, algebra="SO"),  # 3: Branch 1
    QuiverNode(4, algebra="SO"),  # 4: Branch 2
    QuiverNode(2, algebra="USp"),  # 5: Branch 2
    QuiverNode(2, algebra="SO"),  # 6: Branch 2
    QuiverNode(2, algebra="SO"),  # 7: Branch 3
]
edges = [
    (0, 1, 1),
    (1, 2, 1),
    (2, 3, 1),
    (0, 4, 1),
    (4, 5, 1),
    (5, 6, 1),
    (0, 7, 1),
]
q_right = Quiver(nodes, edges)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
plot_quiver(q_left, label="rank", ax=axes[0])
plot_quiver(q_right, label="rank", ax=axes[1])
fig.savefig("docs/../images/mqtools_quiver_Quiver_plot_dual.png")
```

**Output:**

![Dual Quiver Plot](../images/mqtools_quiver_Quiver_plot_dual.png)

The function outputs a graphical plot displaying two quivers side-by-side. The left plot visualizes an Affine E6 unitary quiver (light blue circles), while the right plot visualizes its orthosymplectic counterpart mapping $SO$ (red circles) and $USp$ (dark blue circles) gauge groups.
