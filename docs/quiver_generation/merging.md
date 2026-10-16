# mqtools.generation.merging

## Required Modules
**Required Modules:** `mqtools.generation.merging`

- `mqtools.generation.t_rho_sigma`: Provides the functions (`t_su`, `t_so_even`, `t_usp`, `t_so_odd`) that generate the individual quiver tails.
- `mqtools.quiver`: Provides the fundamental `Quiver` and `QuiverNode` data structures required to instantiate and connect the nodes of the merged quiver.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### TRhoSigmaMerger.merge

The `merge` method constructs a star-shaped quiver by gauging the flavor symmetries of a collection of $T_{\rho^{(i)}}^\sigma[G]$ tails. It instantiates a central gauge node and connects it to the adjacent nodes of the individual tails, substituting the original flavor nodes of those tails. Physically, this procedure gauges the diagonal subgroup of the flavor symmetries of the component theories, coupling them into a single star-shaped theory. 

Let $\mathcal{T}^{(i)} = T_{\rho^{(i)}}^\sigma[G]$ denote the $i$-th subquiver tail, where $\rho^{(i)} = [\rho_1^{(i)}, \rho_2^{(i)}, \ldots]$ is an integer partition of $N$. Each subquiver $\mathcal{T}^{(i)}$ contains a flavor node $F^{(i)}$ corresponding to the global symmetry. The merged quiver $\mathcal{Q}$ is constructed by introducing a central gauge node $V_0$ of rank $r_0$, determined by the chosen gauge algebra ($r_0 = N$ for $\text{U}(N)$, $r_0 = N/2$ for $\text{SO}(N)$ and $\text{USp}(N)$). The node set $\mathcal{V}(\mathcal{Q})$ is given by:

$$
\mathcal{V}(\mathcal{Q}) = \{V_0\} \cup \bigcup_{i} \left( \mathcal{V}(\mathcal{T}^{(i)}) \setminus \{F^{(i)}\} \right)\,.
$$

The edge set $\mathcal{E}(\mathcal{Q})$ retains the internal edges of the individual tails, while edges previously incident on $F^{(i)}$ are rewired to the central node $V_0$:

$$
\mathcal{E}(\mathcal{Q}) = \bigcup_{i} \left\{ (u, v) \in \mathcal{E}(\mathcal{T}^{(i)}) \mid u, v \neq F^{(i)} \right\} \cup \bigcup_{i} \left\{ (V_0, u) \mid (F^{(i)}, u) \in \mathcal{E}(\mathcal{T}^{(i)}) \right\}\,.
$$

**Arguments:**
- `partitions` (`List[List[int]]`): List of integer partitions, where each partition corresponds to a $T[G]$ tail.
- `central_node_type` (`str`, default `"U"`): Type of the central node. Options: `"U"`, `"SO_even"`, `"USp"`, `"SO_odd"`.

**Example Usage:**

```python
from mqtools.generation.merging import TRhoSigmaMerger

print("Testing U central node")
q_u = TRhoSigmaMerger.merge([[2, 1], [1, 1, 1]], central_node_type="U")
for i, n in enumerate(q_u.nodes):
    print(f"Node {i}: rank={n.rank}, flavor={n.is_flavor}, alg={n.algebra}")
for u, v, data in q_u.graph.edges(data=True):
    print(f"Edge: {u} - {v}, weight={data.get('weight', 1)}")

print("\nTesting SO_even central node")
q_so_even = TRhoSigmaMerger.merge([[3, 1], [2, 2]], central_node_type="SO_even")
for i, n in enumerate(q_so_even.nodes):
    print(f"Node {i}: rank={n.rank}, flavor={n.is_flavor}, alg={n.algebra}")
for u, v, data in q_so_even.graph.edges(data=True):
    print(f"Edge: {u} - {v}, weight={data.get('weight', 1)}")
```

**Output:**
```text
Testing U central node
Node 0: rank=3, flavor=False, alg=U
Node 1: rank=1, flavor=False, alg=U
Node 2: rank=1, flavor=False, alg=U
Node 3: rank=2, flavor=False, alg=U
Edge: 0 - 1, weight=1
Edge: 0 - 3, weight=1
Edge: 2 - 3, weight=1

Testing SO_even central node
Node 0: rank=2, flavor=False, alg=SO
Node 1: rank=0, flavor=False, alg=USp
Node 2: rank=1, flavor=False, alg=USp
Edge: 0 - 1, weight=1
Edge: 0 - 2, weight=1
```
