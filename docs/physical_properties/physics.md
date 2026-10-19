# `mqtools.physics`

**Required Modules:** `mqtools.physics`, `mqtools.core`

The `mqtools.physics` module computes physical properties of quiver gauge theories: node balance, Coulomb branch dimension, Higgs branch dimension, and global classification.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `compute_excess`

`compute_excess` evaluates the balance of flavors at each node of a quiver and assigns this value to the `excess_number` attribute of the node data.

The excess $e_v$ for a gauge node $v$ measures the number of flavors minus the fundamental dimension of the gauge group. The formulas read
\begin{equation}
    e_v = 
    \begin{cases}
        N_f - 2N & \text{for } \text{U}(N) \\
        \frac{N_f}{2} - N + 1 & \text{for } \text{SO}(N) \\
        \frac{N_f}{2} - 2N - 1 & \text{for } \text{USp}(2N)
    \end{cases}
\end{equation}
where $N_f$ is the sum of fundamental dimensions of all neighboring nodes, weighted by edge multiplicities.

**Arguments:**
- `quiver` (`Quiver`): The quiver object to update.

**Example Usage:**

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.physics import compute_excess

gauge_node = QuiverNode(rank=2, algebra="U", is_flavor=False)
flavor_node = QuiverNode(rank=4, algebra="U", is_flavor=True)
q = Quiver([gauge_node, flavor_node], [(0, 1, 1)])

compute_excess(q)

for i, data in q.graph.nodes(data=True):
    print(
        f"Node {i} (Flavor={data['data'].is_flavor}, rank={data['data'].rank}): excess = {data['data'].excess_number}"
    )
```

**Output:**
```text
Node 0 (Flavor=False, rank=2): excess = 0
Node 1 (Flavor=True, rank=4): excess = -6
```

### `dim_cb`

`dim_cb` computes the dimension of the Coulomb branch of a quiver gauge theory $\mathcal{T}$.

For purely unitary quivers with at least one flavor node, the dimension is given by
\begin{equation}
    \dim \mathcal{C}(\mathcal{T}) = \sum_{v \in \text{gauge}} \text{rank}(v)\,.
\end{equation}
If the theory contains no flavor nodes, an overall $\text{U}(1)$ decouples, yielding $\dim \mathcal{C}(\mathcal{T}) = \sum \text{rank}(v) - 1$. For orthosymplectic quivers, no such decoupling occurs.

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

**Example Usage:**

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.physics import dim_cb

gauge_node = QuiverNode(rank=2, algebra="U", is_flavor=False)
flavor_node = QuiverNode(rank=4, algebra="U", is_flavor=True)
q = Quiver([gauge_node, flavor_node], [(0, 1, 1)])

cb_dim = dim_cb(q)
print(f"Coulomb branch dimension: {cb_dim}")
```

**Output:**
```text
Coulomb branch dimension: 2
```

### `dim_hb`

`dim_hb` computes the quaternionic dimension of the Higgs branch of a quiver theory $\mathcal{T}$.

Fundamentally, the dimension is determined by the difference between the number of hypermultiplets $n_H$ and vector multiplets $n_V$:
\begin{equation}
    \dim \mathcal{H}(\mathcal{T}) = n_H - (n_V + \delta_{\text{U}(1)})\,,
\end{equation}
where $\delta_{\text{U}(1)} = -1$ if the theory is purely unitary without flavors (to account for the decoupling of the overall $\text{U}(1)$ center), and $0$ otherwise. 

**Unitary Theories:**
For purely $\text{U}(N)$ gauge groups, the multiplets evaluate to
\begin{equation}
    n_H = \sum_{\substack{e=(u,v) \\ u \neq v}} w_e N_u N_v + \sum_{v \in \text{gauge}} A_{vv} N_v^2\,, \qquad n_V = \sum_{v \in \text{gauge}} N_v^2\,,
\end{equation}
where $N_v$ is the rank of the node and $A_{vv}$ denotes the number of self-loops (adjoint hypermultiplets) at node $v$.

**Orthosymplectic Theories:**
For $\text{SO}/\text{USp}$ gauge groups, the multiplets are specified using the node rank $r_v$, orthogonal parity $\epsilon_v \in \{0,1\}$, and algebra signature $s_v$ ($s_v = 1$ for $\text{USp}$ and $s_v = -1$ for $\text{SO}$):
\begin{equation}
    n_H = \sum_{\substack{e=(u,v) \\ u \neq v}} \frac{1}{2} w_e (2r_u + \epsilon_u)(2r_v + \epsilon_v) + \sum_{v \in \text{gauge}} A_{vv} r_v(2r_v + s_v + 2\epsilon_v)\,,
\end{equation}
\begin{equation}
    n_V = \sum_{v \in \text{gauge}} r_v(2r_v + s_v + 2\epsilon_v)\,.
\end{equation}
The codebase evaluates the net combination $(n_H - n_V)$ directly to rigorously track half-hypermultiplets, raising an exception for anomalous theories that yield fractional dimensions.

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

**Example Usage:**

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.physics import dim_hb

gauge_node = QuiverNode(rank=2, algebra="U", is_flavor=False)
flavor_node = QuiverNode(rank=4, algebra="U", is_flavor=True)
q = Quiver([gauge_node, flavor_node], [(0, 1, 1)])

hb_dim = dim_hb(q)
print(f"Higgs branch dimension: {hb_dim}")
```

**Output:**
```text
Higgs branch dimension: 4
```

### `validate_excess`

`validate_excess` scans the quiver to ensure no gauge node is underbalanced (i.e., has an excess strictly less than $0$). If the argument `strict` is set to `True`, it raises a `ValueError` upon detecting an underbalanced node.

**Arguments:**
- `quiver` (`Quiver`): The quiver object.
- `strict` (`bool`, optional): If True, raises a ValueError when underbalanced nodes are found. Defaults to False.

**Example Usage:**

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.physics import validate_excess, compute_excess

bad_gauge = QuiverNode(rank=3, algebra="U", is_flavor=False)
bad_flavor = QuiverNode(rank=2, algebra="U", is_flavor=True)
q_bad = Quiver([bad_gauge, bad_flavor], [(0, 1, 1)])

compute_excess(q_bad)

try:
    validate_excess(q_bad, strict=True)
except Exception as e:
    print(f"Exception: {e}")
```

**Output:**
```text
Exception: This is an underbalanced quiver. See nodes: [0]
```

### `classify_quiver`

`classify_quiver` determines the classification of a quiver theory $\mathcal{T}$ based on the balance of its gauge nodes. The classifications are:
- `Good`: All gauge nodes have $e_v \ge 0$.
- `Ugly`: At least one gauge node has $e_v = -1$, and none have $e_v < -1$.
- `Bad`: At least one gauge node has $e_v < -1$.

**Arguments:**
- `quiver` (`Quiver`): The quiver object to classify.

**Example Usage:**

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.physics import classify_quiver, compute_excess

gauge_node = QuiverNode(rank=2, algebra="U", is_flavor=False)
flavor_node = QuiverNode(rank=4, algebra="U", is_flavor=True)
q = Quiver([gauge_node, flavor_node], [(0, 1, 1)])
compute_excess(q)

classification = classify_quiver(q)
print(f"Quiver classification: {classification}")
```

**Output:**
```text
Quiver classification: Good
```
