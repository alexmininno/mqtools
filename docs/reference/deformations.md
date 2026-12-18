# Reference: Quiver Subtractions, Deformations & Quotients

In this reference, we document the classes and functions for quiver subtractions and Fayet--Iliopoulos (FI) deformations, together with hyperkähler quotients, in `mqtools`. Rank-decreasing operations on a 3d $\mathcal{N}=4$ quiver $Q$ split into two classes depending on whether the couplings remain fixed or vary. Suppose first that all mass and FI couplings vanish. Kraft--Procesi subtraction then isolates symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ by subtracting `Good` slices and restoring node excess with a $\mathrm{U}(1)$ or $\mathrm{USp}(2)$ rebalancing node without self-loops, whereas hyperkähler quotient subtraction gauges a flavor subgroup $G_F$ along external legs to form $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$. Neither operation preserves $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ in general. Turning on FI couplings on unitary gauge nodes instead shifts the complex moment-map equations on $\mathcal{M}_H(Q)$ and drives a renormalization-group (RG) flow $Q \to Q_{\mathrm{IR}}$. Along this RG flow, $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ remains unchanged at every step. We implement each step by subtracting a rescaled subquiver $m \cdot T$ and rebalancing with $\mathrm{U}(m)$, accompanied by adjoint loops or decoupled free hypermultiplets.

For derivations and worked examples, see the [Quiver Subtractions & FI Deformations guide](../guides/12_quiver_subtractions.md) together with [Quiver Class](quiver.md#mqtools.Quiver) and [Hasse & Deformation Diagrams](diagrams.md).

---

## 1. Induced Subquivers & Subtraction Matches

<a id="mqtools.SubQuiver"></a>
### 1.1 `SubQuiver`

```python
class mqtools.SubQuiver(
    quiver: Quiver,
    node_indices: list[int],
    graph: Graph | None = None,
    mapping: dict[int, int] | None = None,
) -> None
```

`SubQuiver` represents an induced subquiver $Q_{\text{sub}} \subseteq Q$ and inherits all node-excess and Hilbert-series methods from [`Quiver`](quiver.md#mqtools.Quiver), so that balance and dimensions are computed on $Q_{\text{sub}}$ alone. Vertices outside $Q_{\text{sub}}$ do not enter its excess vector.

The attributes `.quiver` and `.node_indices` record how $Q_{\text{sub}}$ embeds inside $Q$, with bidirectional maps between parent node indices and local indices starting at zero, while `.mapping` stores any bijection onto a matched slice quiver. We can obtain an independent copy through `.get_quiver(ranks=None)`, keeping the gauge ranks from $Q$ or replacing them with uniform integers.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent quiver $Q$.
- **`node_indices`** (`list[int]`): Parent node indices defining the induced subgraph.
- **`graph`** (`networkx.Graph | None`, default `None`): Induced NetworkX subgraph (`quiver.graph.subgraph(node_indices).copy()` when `None`).
- **`mapping`** (`dict[int, int] | None`, default `None`): Node bijection `{parent_node_idx: slice_node_idx}` recorded during slice matching, or `None`.

```python
import mqtools as mq

parent = mq.t_su(4).unframe()
sub = mq.SubQuiver(parent, [0, 1, 2])
unit_copy = sub.get_quiver(ranks=1)
print(
    sub.node_indices,
    "dim_CB:",
    sub.dim_cb,
    "rescaled:",
    [str(n) for n in unit_copy.nodes],
)
```

```text
[0, 1, 2] dim_CB: 5 rescaled: ['U(1)', 'U(1)', 'U(1)']
```

---

<a id="mqtools.SubQuiverIterator"></a>
### 1.2 `SubQuiverIterator`

```python
class mqtools.SubQuiverIterator(
    quiver: Quiver,
    min_nodes: int = 2,
    max_nodes: int | None = None,
)
```

`SubQuiverIterator` runs a breadth-first search over connected induced [`SubQuiver`](#mqtools.SubQuiver) subgraphs of `quiver` with vertex count $k \in [\text{min\_nodes}, \text{max\_nodes}]$, traversing both two-node bonds and hyperedges so that subquivers appear in non-decreasing order of size. Total counts are returned by `.count()`.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver.
- **`min_nodes`** (`int`, default `2`): Minimum vertex count of returned subquivers (clamped to $\ge 1$).
- **`max_nodes`** (`int | None`, default `None`): Maximum vertex count (`quiver.n` when `None`).

##### Raises

- **`ValueError`**: If `min_nodes > max_nodes`.

```python
import mqtools as mq

it = mq.SubQuiverIterator(mq.t_su(4).unframe(), min_nodes=2, max_nodes=3)
print("Count:", it.count(), "Indices:", [sq.node_indices for sq in it])
```

```text
Count: 5 Indices: [[0, 1], [1, 2], [2, 3], [0, 1, 2], [1, 2, 3]]
```

---

<a id="mqtools.subquivers"></a>
### 1.3 `subquivers`

```python
mqtools.subquivers(
    quiver: Quiver | str,
    k: int | None = None,
    connected: bool = True,
    *,
    min_nodes: int = 1,
    max_nodes: int | None = None,
) -> list[SubQuiver]
```

`subquivers` enumerates induced [`SubQuiver`](#mqtools.SubQuiver) subgraphs of `quiver` either at a fixed vertex count $k$ (including disconnected $k$-vertex subsets when `connected=False`) or over connected subgraphs with sizes in `[min_nodes, max_nodes]`.

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`k`** (`int | None`, default `None`): Fixed vertex count; when `None`, enumerates sizes in `[min_nodes, max_nodes]`.
- **`connected`** (`bool`, default `True`): If `True`, keeps only connected induced subgraphs; if `False` with integer `k`, includes disconnected $k$-vertex subsets.
- **`min_nodes`** (`int`, default `1`): Lower vertex bound when `k` is `None`.
- **`max_nodes`** (`int | None`, default `None`): Upper vertex bound when `k` is `None` (`quiver.n` by default).

##### Returns

- **`list[SubQuiver]`**: List of induced [`SubQuiver`](#mqtools.SubQuiver) objects.

```python
import mqtools as mq

q = mq.t_su(4).unframe()
conn = mq.subquivers(q, k=2, connected=True)
all_two = mq.subquivers(q, k=2, connected=False)
print("Connected k=2:", len(conn), "All k=2:", len(all_two))
```

```text
Connected k=2: 3 All k=2: 6
```

---

<a id="mqtools.SubtractionMatch"></a>
### 1.4 `SubtractionMatch`

```python
class mqtools.SubtractionMatch(
    items: tuple | list,
    *,
    mode: str = "subtract",
    deformer: BaseDeformer | None = None,
    multiplicity: int | None = None,
    result: Quiver | None = None,
) -> SubtractionMatch
```

`SubtractionMatch` records a single transition from a subtraction or deformation as a `tuple` subclass. Positional unpacking gives `(name, subquiver, slice_quiver)` for Kraft--Procesi subtractions and hyperkähler quotients, whereas [`QuiverDeformer`](#mqtools.QuiverDeformer) appends the integer multiplicity and IR quiver to form a five-tuple.

The parent embedding is stored in `.nodes` and `.mapping`. Once applied to construct the rebalanced quiver (or read a precomputed IR quiver), `.delta_cb` and `.delta_hb` give the dimension drops $\dim_{\mathbb{H}}\mathcal{M}_{C,H}(Q) - \dim_{\mathbb{H}}\mathcal{M}_{C,H}(Q')$. We can also export highlighted diagrams through `.to_tikz()`, coloring subtracted vertices red and rebalancing nodes orange (with positive-deficit neighbors in green).

##### Parameters

- **`items`** (`tuple | list`): Positional match entries `(name, subquiver, slice_quiver[, multiplier, result])`.
- **`mode`** (`str`, default `"subtract"`): Transition type (`"subtract"`, `"deform"`, or `"quotient"`).
- **`deformer`** (`BaseDeformer | None`, default `None`): Originating [`BaseDeformer`](#mqtools.BaseDeformer) object used by `.apply()`.
- **`multiplicity`** (`int | None`, default `None`): Rank multiplier $m \ge 1$ rescaling the subtracted subquiver.
- **`result`** (`Quiver | None`, default `None`): Rebalanced [`Quiver`](quiver.md#mqtools.Quiver), if already computed.

```python
import mqtools as mq

q = mq.Quiver([2, 2, 2], [(0, 1, 1), (1, 2, 1), (0, 2, 1)])
match = mq.available_subtractions(q)[0]
child = match.apply()
print(
    match.transition,
    "nodes:",
    match.nodes,
    "delta_CB:",
    match.delta_cb,
    "child_CB:",
    child.dim_cb,
)
```

```text
A2^(1) nodes: [0, 1, 2] delta_CB: 3 child_CB: 2
```

---

<a id="mqtools.SubtractionMatchList"></a>
### 1.5 `SubtractionMatchList`

```python
class mqtools.SubtractionMatchList(iterable=())
```

`SubtractionMatchList` collects [`SubtractionMatch`](#mqtools.SubtractionMatch) entries in an ordered list subclass supporting lookup by slice name or integer index, filtering via `.filter(name=None, mode=None)`, and tabular overview through `.summary()`.

##### Parameters

- **`iterable`** (`Iterable[SubtractionMatch]`, default `()`): Sequence of `SubtractionMatch` objects.

```python
import mqtools as mq

matches = mq.available_deformations(
    mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
)
d5_only = matches.filter(name="D5")
print(
    "Total:",
    len(matches),
    "D5 count:",
    len(d5_only),
    "child_CB:",
    d5_only[0].quiver.dim_cb,
)
```

```text
Total: 19 D5 count: 3 child_CB: 5
```

---

## 2. Subtraction, Deformation & Quotient Classes

<a id="mqtools.BaseDeformer"></a>
### 2.1 `BaseDeformer`

```python
class mqtools.BaseDeformer(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

`BaseDeformer` stores the parent quiver $Q$ and node-excess bookkeeping shared by [`QuiverSubtraction`](#mqtools.QuiverSubtraction) and [`QuiverDeformer`](#mqtools.QuiverDeformer), together with the quotient classes below, using `rebalancing_mode` to select the gauge algebra assigned to rebalancing vertices.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent quiver $Q$.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing node convention (`"unitary"` inserts $\mathrm{U}(m)$ gauge nodes on unitary quivers and switches to `"orthosymplectic"` with $\mathrm{USp}(2)$ nodes on alternating $\mathrm{SO}/\mathrm{USp}$ quivers).
- **`warn`** (`bool`, default `True`): If `True`, issues [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices during rebalancing.

```python
import mqtools as mq

base = mq.BaseDeformer(mq.t_su(3).unframe())
print("Nodes:", base.quiver.n, "mode:", base.rebalancing_mode)
```

```text
Nodes: 3 mode: unitary
```

---

<a id="mqtools.QuiverSubtraction"></a>
### 2.2 `QuiverSubtraction`

```python
class mqtools.QuiverSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

`QuiverSubtraction` implements Kraft--Procesi quiver subtraction on the Coulomb branch $\mathcal{M}_C(Q)$ by matching `Good` affine Dynkin slices $\mathfrak{g}^{(1)} \subseteq Q$ at unit comark scale ($N_i = a_i^\vee$ on the slice, with $N_i \ge a_i^\vee$ in $Q$ and $N_i - a_i^\vee \in 2\mathbb{Z}_{\ge 0}$ on orthosymplectic nodes). Subtracting $\mathfrak{g}^{(1)}$ lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ by the quaternionic dimension of the minimal nilpotent orbit $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ and attaches a rebalancing node $\mathfrak{g}_{\text{reb}}$ without self-loops according to

$$
N_i' = N_i - a_i^\vee\,, \qquad w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0\,, \qquad \dim_{\mathbb{H}}\mathcal{M}_C(Q) - \dim_{\mathbb{H}}\mathcal{M}_C(Q') = h^\vee(\mathfrak{g}) - 1\,,
$$

where $h^\vee(\mathfrak{g})$ denotes the dual Coxeter number. Here, $\mathfrak{g}_{\text{reb}} = \mathfrak{u}(1)$ on unitary quivers and $\mathfrak{g}_{\text{reb}} = \mathfrak{usp}(2)$ on alternating $\mathrm{SO}/\mathrm{USp}$ quivers. The rebalancing node restores the excess $e_i$ on every remaining gauge vertex, and isolated rebalancing vertices with $w_{i,\text{reb}} = 0$ are omitted. Kleinian slices $A_{k-1} = \mathrm{U}(1)\stackrel{k}{=}\mathrm{U}(1)$ ($k \ge 3$, $e_i = k - 2 > 0$) on two nodes also lower $\dim_{\mathbb{H}}\mathcal{M}_C$ by $1$ and are included when `include_kleinian=True`. We find admissible embeddings with `.find_subtractions()` and construct $Q'$ with `.apply_subtraction()`. Transitions starting from or producing `Bad` quivers are rejected by default unless `allow_bad_quivers=True`.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Unframed parent magnetic quiver.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing node convention.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during subtraction and rebalancing.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
eng = mq.QuiverSubtraction(q)
matches = eng.find_subtractions()
child = eng.apply_subtraction(matches[0])
print(matches.transitions, "parent_CB:", q.dim_cb, "child_CB:", child.dim_cb)
```

```text
['E6^(1)'] parent_CB: 11 child_CB: 0
```

---

<a id="mqtools.QuiverDeformer"></a>
### 2.3 `QuiverDeformer`

```python
class mqtools.QuiverDeformer(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

`QuiverDeformer` computes RG-flow subtractions on unitary 3d $\mathcal{N}=4$ quivers that conserve the Higgs-branch dimension ($\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$). Each step subtracts a connected subquiver $T$ of ranks $\boldsymbol{t} = (t_i)_{i \in V_T}$ rescaled by an integer multiplicity $m \ge 1$ (including finite Dynkin quivers whose endpoints have $e_i = -1$, so $T$ need not be `Good`) and rebalances the remaining vertices with $\mathrm{U}(m)$ according to

$$
N_i' = N_i - m\,t_i\,, \qquad w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m} \in \mathbb{Z}_{\ge 0}\,.
$$

Divisibility of the excess deficit by $m$ is checked at every remaining node. Whenever $T$ spans multi-edges of multiplicity $m_{ij}$ or vertices carrying $\ell_i$ adjoint hypermultiplets of unit charge, preserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ is governed by the Kac--Tits loop number

$$
\ell_c(\boldsymbol{t}) = 1 - \sum_{i \in V_T} (1 - \ell_i)\,t_i^2 + \sum_{\{i,j\} \subset V_T} m_{ij}\,t_i t_j\,,
$$

which attaches $\ell_c(\boldsymbol{t})$ adjoint loops (`@adj`) on the $\mathrm{U}(m)$ rebalancing node for $m \ge 2$ and decouples $\ell_c(\boldsymbol{t})$ gauge-singlet free hypermultiplets into `q.free_hypers` for $m = 1$.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing convention (`"unitary"` inserts $\mathrm{U}(m)$ gauge nodes).
- **`warn`** (`bool`, default `True`): If `True`, issues warnings when excess differences are not divisible by the rebalancing rank.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
deformer = mq.QuiverDeformer(q)
matches = deformer.find_subtractions(algebra="A3")
print([
    (m.name, m.multiplicity, m.result.dim_cb, m.result.dim_hb) for m in matches
])
```

```text
[('A3', 3, 11, 1)]
```

#### 2.3.1 Fayet--Iliopoulos Flows with `deform_fi` & `deform_fi_branches`

```python
QuiverDeformer.deform_fi(
    fi_nodes: Sequence[int] | Mapping[int, int],
    *,
    check_hb: bool = True,
    reset_flags: bool = True,
    freeze_rebalancing: bool = False,
    return_all: bool = False,
    allow_bad_quivers: bool = False,
    allow_bad_leaves: bool = False,
) -> Quiver | list[Quiver]

QuiverDeformer.deform_fi_branches(
    fi_nodes: Sequence[int] | Mapping[int, int],
    *,
    check_hb: bool = True,
    reset_flags: bool = True,
    freeze_rebalancing: bool = False,
    allow_bad_quivers: bool = False,
    allow_bad_leaves: bool = False,
) -> list[Quiver]
```

Let us consider turning on complex FI parameters $\zeta_i$ on a subset $\mathcal{A}$ of two or more unitary gauge nodes $\mathrm{U}(N_i)$ of an unframed quiver $Q$. Shifting the complex moment-map equations on $\mathcal{M}_H(Q)$ to $\mu_i = \zeta_i \mathbb{1}_{N_i}$ admits supersymmetric vacua only when

$$
\sum_{i \in \mathcal{A}} \zeta_i N_i = 0\,, \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0\,.
$$

At least two gauge nodes must therefore carry non-zero FI couplings. When $|\mathcal{A}| = 2$ nodes have ranks $(N_u, N_v)$, `deform_fi` subtracts a rescaled subquiver of multiplicity $m = \gcd(N_u, N_v)$, covering equal-rank $m \cdot A_\ell$ chains and multi-edge tail moves together with $(m, 2m)$ $D_\ell$ forks and coprime exceptional vectors. Let us check how multi-node flows factorize next. Whenever $|\mathcal{A}| \ge 3$, the RG flow decomposes into successive subtractions in which intermediate rebalancing vertices are held frozen (`freeze_rebalancing=True`) so that later steps do not attach spurious bonds to earlier $\mathrm{U}(m_k)$ nodes. Intermediate half-steps need not preserve $\dim_{\mathbb{H}}\mathcal{M}_H$ before the final step completes. On cyclic quivers, moreover, distinct chordless paths between the active nodes can reach inequivalent vacua at the same $\dim_{\mathbb{H}}\mathcal{M}_H$. By default, `deform_fi` returns one IR vacuum, whereas `deform_fi_branches` (or `return_all=True`) collects all non-isomorphic IR vacua satisfying $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$.

```python
import mqtools as mq

q = mq.Quiver([2, 2, 2], [(0, 1, 2), (1, 2, 2)])
branches = mq.QuiverDeformer(q).deform_fi_branches([0, 2])
print(
    "Branches:",
    len(branches),
    "nodes:",
    [str(n) for n in branches[0].nodes],
    "dim_HB:",
    branches[0].dim_hb,
)
```

```text
Branches: 1 nodes: ['U(2)'] dim_HB: 5
```

---

<a id="mqtools.BaseQuotientSubtraction"></a>
### 2.4 `BaseQuotientSubtraction`

```python
class mqtools.BaseQuotientSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

`BaseQuotientSubtraction` implements leg matching for hyperkähler quotients $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$ obtained by gauging a flavor subgroup $G_F$ on $\mathcal{M}_C(Q)$. Candidate leg quivers $T_{G_F}$ satisfy the External Leg and Junction rules (together with the Union rule), namely

$$
\deg_{\text{gauge}}(v_{\text{leaf}}) = 1\,, \qquad \deg_{\text{gauge}}(v) > 2 \implies r(t_v) \le 2\,, \qquad \mathcal{M}_C(Q) /\!\!/\!\!/ G_F = \bigcup_\alpha \mathcal{M}_C(Q_\alpha)\,,
$$

where $v_{\text{leaf}}$ is the degree-$1$ gauge leaf anchoring the leg and $r(t_v)$ is the Lie rank of the vertex of $T_{G_F}$ aligned with any multivalent junction $v$. Here, $\{Q_\alpha\}$ labels inequivalent continuations past $v$, each lowering $\dim_{\mathbb{H}}\mathcal{M}_C$ by $\dim G_F$. We enumerate leg embeddings with `.find_subtractions()`, while rebalancing is defined by the unitary and orthosymplectic subclasses below.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing convention.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during quotient subtraction.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
eng = mq.BaseQuotientSubtraction(q)
print(eng.find_subtractions(templates="SU(2)").transitions)
```

```text
['SU(2)', 'SU(2)', 'SU(2)']
```

---

<a id="mqtools.UnitaryQuotientSubtraction"></a>
### 2.5 `UnitaryQuotientSubtraction`

```python
class mqtools.UnitaryQuotientSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

`UnitaryQuotientSubtraction` subclasses [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) on unitary quivers to compute $\mathrm{SU}(n)$ hyperkähler quotients on $\mathcal{M}_C(Q)$. Subtracting the $(2n - 1)$-node chain $(1)-(2)-\dots-(n)-\dots-(2)-(1)$ along an external leg rebalances the remaining vertices with a $\mathrm{U}(1)$ node and lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ by $\dim\mathrm{SU}(n) = n^2 - 1$.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent unitary magnetic quiver.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing convention.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during quotient rebalancing.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
eng = mq.UnitaryQuotientSubtraction(q)
m = eng.find_subtractions(rank_limit=3)[0]
res = eng.apply_subtraction(m)
print(m.transition, "parent_CB:", q.dim_cb, "child_CB:", res.dim_cb)
```

```text
SU(2) parent_CB: 11 child_CB: 8
```

---

<a id="mqtools.ClassicalQuotientSubtraction"></a>
### 2.6 `ClassicalQuotientSubtraction`

```python
class mqtools.ClassicalQuotientSubtraction(
    quiver: Quiver,
    target_graph_type: str | None = None,
    subtraction_type: str = "SO",
)
```

`ClassicalQuotientSubtraction` subclasses [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) to compute $\mathrm{SO}(m)$ or $\mathrm{USp}(2n)$ hyperkähler quotients along external unitary legs $(1)-(2)-\dots-(k)$. Setting `subtraction_type="USp"` removes the $2n$-node leg $(1)-(2)-\dots-(2n)$ and splits the adjacent junction $\mathfrak{u}(j) \mapsto \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$ (graph type $D$) without adding a $\mathrm{U}(1)$ node, whereas `subtraction_type="SO"` folds the bonds incident to the junction by doubling their lace factors (graph type $C$).

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent unitary magnetic quiver.
- **`target_graph_type`** (`str | None`, default `None`): Output graph type (`None` chooses `"D"` when `subtraction_type == "USp"` and `"C"` when `subtraction_type == "SO"`).
- **`subtraction_type`** (`str`, default `"SO"`): Classical quotient family (`"SO"` or `"USp"`).

```python
import mqtools as mq

q = mq.t_su(4)
so_eng = mq.ClassicalQuotientSubtraction(q, subtraction_type="SO")
usp_eng = mq.ClassicalQuotientSubtraction(q, subtraction_type="USp")
print("SO:", so_eng.find_subtractions(rank_limit=4).transitions)
print("USp:", usp_eng.find_subtractions(rank_limit=4).transitions)
```

```text
SO: ['SO(2)', 'SO(3)', 'SO(4)']
USp: ['USp(2)']
```

---

<a id="mqtools.OrthosymplecticQuotientSubtraction"></a>
### 2.7 `OrthosymplecticQuotientSubtraction`

```python
class mqtools.OrthosymplecticQuotientSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

`OrthosymplecticQuotientSubtraction` subclasses [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) on orthosymplectic quivers (`graph_type == "OS"`) to compute $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$ for $G_F \in \{\mathrm{SU}(2), \mathrm{SU}(3), G_2, \mathrm{SO}(7)\}$. Subtracting the alternating $\mathfrak{so}$--$\mathfrak{usp}$ leg $T_{G_F}$ from the gauge subquiver preserves flavor boxes and matches algebra parity at each node while rebalancing the remaining vertices with a $\mathrm{USp}(2)$ gauge node.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent orthosymplectic magnetic quiver (`graph_type == "OS"`).
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing convention.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during quotient rebalancing.

```python
import mqtools as mq

q_os = mq.star_quiver(
    [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
    central_node_type="USp",
)
eng = mq.OrthosymplecticQuotientSubtraction(q_os)
matches = eng.find_subtractions(rank_limit=4)
res = eng.apply_subtraction(matches[0])
print(matches.transitions, "parent_CB:", q_os.dim_cb, "child_CB:", res.dim_cb)
```

```text
['SU(2)', 'SU(2)', 'SU(2)'] parent_CB: 14 child_CB: 11
```

---

## 3. Top-Level Subtraction, Deformation & Quotient Functions

<a id="mqtools.available_subtractions"></a>
### 3.1 `available_subtractions`

```python
mqtools.available_subtractions(
    quiver: Quiver | str,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    templates: Any = None,
    include_kleinian: bool = False,
    allow_bad_quivers: bool = False,
    warn: bool = True,
) -> SubtractionMatchList
```

`available_subtractions` returns all admissible Kraft--Procesi subtractions on the Coulomb branch of `quiver` as a [`SubtractionMatchList`](#mqtools.SubtractionMatchList).

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string. Unitary quivers with flavor framing are unframed first by Crawley--Boevey unframing, whereas `[SO(N)]` and `[USp(2r)]` flavor boxes remain unabsorbed.
- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank of affine Dynkin slices (`max(10, quiver.n)` when `None`).
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan family or slice name to match (such as `"A"`, `"E"`, or `"E6^(1)"`), or `None` for all families.
- **`keep_connected`** (`bool`, default `False`): If `True`, keeps only transitions whose rebalanced quiver is connected.
- **`templates`** (`Any`, default `None`): Custom slice `Quiver` or list of `(name, Quiver)` pairs, or `None`.
- **`include_kleinian`** (`bool`, default `False`): If `True`, includes Kleinian slices $A_{k-1} = \mathrm{U}(1)\stackrel{k}{=}\mathrm{U}(1)$ ($k \ge 3$) on two nodes.
- **`allow_bad_quivers`** (`bool`, default `False`): If `False`, rejects transitions starting from or producing `Bad` quivers.
- **`warn`** (`bool`, default `True`): If `True`, issues [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices.

##### Returns

- **[`SubtractionMatchList`](#mqtools.SubtractionMatchList)**: Admissible affine Kraft--Procesi transitions.

```python
import mqtools as mq

q = mq.Quiver.affine("D4", 2).unframe()
subs = mq.available_subtractions(q)
print(subs.transitions, "delta_CB:", [m.delta_cb for m in subs])
```

```text
['D4^(1)'] delta_CB: [6]
```

---

<a id="mqtools.subtract_quiver"></a>
### 3.2 `subtract_quiver`

```python
mqtools.subtract_quiver(
    quiver: Quiver | str,
    target: Any = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    template: Quiver | None = None,
    mapping: dict[int, int] | None = None,
    templates: Any = None,
    include_kleinian: bool = False,
    allow_bad_quivers: bool = False,
    warn: bool = True,
) -> Quiver | list[tuple[str, Quiver]]
```

`subtract_quiver` performs a single Kraft--Procesi subtraction on `quiver` and returns the rebalanced [`Quiver`](quiver.md#mqtools.Quiver), or lists all `(slice_name, child_quiver)` pairs when `target=None`.

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) (unitary framing is absorbed by Crawley--Boevey unframing) or linear quiver string.
- **`target`** (`str | int | Quiver | SubtractionMatch | dict | None`, default `None`): Slice name (such as `"A3^(1)"` or `"E6"`), match index, slice `Quiver`, mapping `dict`, or `SubtractionMatch`.
- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank of affine Dynkin slices.
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan family filter when `target` is `None`.
- **`keep_connected`** (`bool`, default `False`): If `True`, keeps only connected child quivers.
- **`template`** (`Quiver | None`, default `None`): Slice quiver used when `target` is a node mapping or `SubQuiver`.
- **`mapping`** (`dict[int, int] | None`, default `None`): Node bijection `{q_idx: t_idx}` used when `target` is a slice `Quiver`.
- **`templates`** (`Any`, default `None`): Custom list of slice quivers used when `target` is `None`.
- **`include_kleinian`** (`bool`, default `False`): If `True`, includes Kleinian slices $A_{k-1}$ on two nodes.
- **`allow_bad_quivers`** (`bool`, default `False`): If `True`, allows `Bad` parent or child quivers.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during subtraction.

##### Returns

- **`Quiver | list[tuple[str, Quiver]]`**: Rebalanced child `Quiver` when `target` is given, or list of `(slice_name, child_quiver)` pairs when `target` is `None`.

```python
import mqtools as mq

q = mq.Quiver([2, 2, 2], [(0, 1, 1), (1, 2, 1), (0, 2, 1)])
child = mq.subtract_quiver(q, "A2^(1)")
print([str(n) for n in child.nodes], "dim_CB:", child.dim_cb)
```

```text
['U(1)', 'U(1)', 'U(1)'] dim_CB: 2
```

---

<a id="mqtools.available_deformations"></a>
### 3.3 `available_deformations`

```python
mqtools.available_deformations(
    quiver: Quiver | str,
    multiplicity: int | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    include_affine: bool = True,
    check_hb: bool = True,
    *,
    templates: Any = None,
    fi_only: bool = False,
    freeze_rebalancing: bool = False,
    allow_bad_quivers: bool = False,
    allow_bad_leaves: bool = False,
    unit_ranks: bool | str = False,
    warn: bool = True,
) -> SubtractionMatchList
```

`available_deformations` finds all subtractions of rescaled finite or affine Dynkin quivers $m \cdot T$ on `quiver` with $\mathrm{U}(m)$ rebalancing that conserve the Higgs-branch dimension ($\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$ when `check_hb=True`).

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`multiplicity`** (`int | None`, default `None`): Fixed rank multiplier $m \ge 1$; when `None`, scans all admissible multipliers $m$.
- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank of Dynkin subquivers (`max(10, quiver.n)` when `None`).
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan family or slice label filter (`None` checks all families).
- **`keep_connected`** (`bool`, default `False`): Discards transitions whose rebalanced quiver is disconnected.
- **`include_affine`** (`bool`, default `True`): Includes rescaled affine Dynkin slices in addition to finite Dynkin quivers during the subgraph search.
- **`check_hb`** (`bool`, default `True`): Enforces $\dim_{\mathbb{H}}\mathcal{M}_H(Q') = \dim_{\mathbb{H}}\mathcal{M}_H(Q)$.
- **`templates`** (`Any`, default `None`): Custom subquiver `Quiver` or list of `(name, Quiver)` pairs overriding the built-in Dynkin families.
- **`fi_only`** (`bool`, default `False`): Restricts built-in candidates to finite Dynkin quivers that are not `Good`.
- **`freeze_rebalancing`** (`bool`, default `False`): Holds nodes marked with `is_rebalancing=True` frozen during further subtractions.
- **`allow_bad_quivers`** (`bool`, default `False`): Permits `Bad` parent quivers.
- **`allow_bad_leaves`** (`bool`, default `False`): Keeps IR quivers whose status becomes `Bad` after rebalancing, which are otherwise discarded when `check_hb=True`.
- **`unit_ranks`** (`bool | str`, default `False`): Finite non-$A$ Dynkin rank convention (`False` for Kac comarks, `True` for unit ranks, `"both"` for their union).
- **`warn`** (`bool`, default `True`): If `True`, issues [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices.

##### Returns

- **[`SubtractionMatchList`](#mqtools.SubtractionMatchList)**: Five-tuple deformation matches `(name, subquiver, slice_quiver, multiplicity, result)`.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
defs = mq.available_deformations(q, fi_only=True, keep_connected=True)
print([(m.name, m.multiplicity, m.quiver.dim_cb) for m in defs[:4]])
```

```text
[('A1', 4, 17), ('A1', 1, 17), ('A1', 2, 17), ('A1', 3, 17)]
```

---

<a id="mqtools.deform_quiver"></a>
### 3.4 `deform_quiver`

```python
mqtools.deform_quiver(
    quiver: Quiver | str,
    target: Any = None,
    multiplicity: int | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    include_affine: bool = True,
    check_hb: bool = True,
    *,
    template: Quiver | None = None,
    mapping: dict[int, int] | None = None,
    templates: Any = None,
    fi_nodes: Sequence[int] | Mapping[int, int] | None = None,
    fi_only: bool = False,
    freeze_rebalancing: bool = False,
    allow_bad_quivers: bool = False,
    allow_bad_leaves: bool = False,
    unit_ranks: bool | str = False,
    return_all: bool = False,
    warn: bool = True,
) -> Quiver | list[Quiver] | None | list[tuple[str, int, Quiver]]
```

`deform_quiver` applies an FI deformation—specified either by a rescaled Dynkin subquiver or by active FI vertices `fi_nodes`—to `quiver`; when both `target` and `fi_nodes` are `None`, it returns all `(algebra_name, multiplicity, deformed_quiver)` triples.

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`target`** (`str | int | Quiver | SubtractionMatch | dict | None`, default `None`): Deformation slice name (such as `"A3"` or `"D4^(1)"`), match index, subquiver `Quiver`, node mapping, or `SubtractionMatch`.
- **`multiplicity`** (`int | None`, default `None`): Fixed rank multiplier $m \ge 1$, or `None`.
- **`rank_limit`**, **`algebra`**, **`keep_connected`**, **`include_affine`**, **`check_hb`**, **`templates`**, **`fi_only`**, **`freeze_rebalancing`**, **`allow_bad_quivers`**, **`allow_bad_leaves`**, **`unit_ranks`**: Same search and filtering options as [`available_deformations`](#mqtools.available_deformations).
- **`template`** (`Quiver | None`, default `None`): Subquiver subtracted when `target` is a mapping `dict` or `SubQuiver`.
- **`mapping`** (`dict[int, int] | None`, default `None`): Node bijection `{q_idx: t_idx}` used when `target` is a slice `Quiver`.
- **`fi_nodes`** (`Sequence[int] | Mapping[int, int] | None`, default `None`): Two or more unitary gauge node indices carrying non-zero FI parameters, or a `{node_idx: zeta_i}` dictionary satisfying $\sum_i \zeta_i N_i = 0$.
- **`return_all`** (`bool`, default `False`): When `fi_nodes` is given, returns `list[Quiver]` containing all non-isomorphic IR vacua.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during deformation.

##### Returns

- **`Quiver | list[Quiver] | None | list[tuple[str, int, Quiver]]`**: Deformed `Quiver` (or `list[Quiver]` when `return_all=True`) for a single target or FI flow, or list of `(name, multiplicity, quiver)` triples when listing all deformations.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
q_ir = mq.deform_quiver(q, "A3", multiplicity=3)
print(
    [str(n) for n in q_ir.nodes],
    "dim_CB:",
    q_ir.dim_cb,
    "dim_HB:",
    q_ir.dim_hb,
)
```

```text
['U(1)', 'U(1)', 'U(2)', 'U(1)', 'U(2)', 'U(2)', 'U(3)'] dim_CB: 11 dim_HB: 1
```

---

<a id="mqtools.available_quotients"></a>
### 3.5 `available_quotients`

```python
mqtools.available_quotients(
    quiver: Quiver | str,
    templates: Any = None,
    rank_limit: int = 10,
    keep_connected: bool = False,
    *,
    algebra: str | list[str] | None = None,
    warn: bool = True,
) -> SubtractionMatchList
```

`available_quotients` finds all hyperkähler quotients $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$ on `quiver`, using [`OrthosymplecticQuotientSubtraction`](#mqtools.OrthosymplecticQuotientSubtraction) on orthosymplectic quivers and combining [`UnitaryQuotientSubtraction`](#mqtools.UnitaryQuotientSubtraction) with [`ClassicalQuotientSubtraction`](#mqtools.ClassicalQuotientSubtraction) on unitary quivers.

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`templates`** (`Any`, default `None`): Quotient group label (`"SU(2)"`, `"SO(3)"`, `"USp(2)"`), list of labels, leg `Quiver`, or `(name, Quiver)` pairs, or `None`.
- **`rank_limit`** (`int`, default `10`): Maximum Cartan rank of quotient legs when `templates` is `None`.
- **`keep_connected`** (`bool`, default `False`): If `True`, keeps only connected quotient results.
- **`algebra`** (`str | list[str] | None`, default `None`): Quotient family filter (`"SU"`, `"SO"`, `"USp"`, or a list thereof), or `None`.
- **`warn`** (`bool`, default `True`): If `True`, issues [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices.

##### Returns

- **[`SubtractionMatchList`](#mqtools.SubtractionMatchList)**: Hyperkähler quotient matches.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
quots = mq.available_quotients(q, algebra="SU")
print(quots.transitions, "delta_CB:", [m.delta_cb for m in quots])
```

```text
['SU(2)', 'SU(2)', 'SU(2)'] delta_CB: [3, 3, 3]
```

---

<a id="mqtools.quotient_subtract"></a>
### 3.6 `quotient_subtract`

```python
mqtools.quotient_subtract(
    quiver: Quiver | str,
    templates: Any = None,
    rank_limit: int = 10,
    keep_connected: bool = False,
    *,
    target: Any = None,
    algebra: str | list[str] | None = None,
    mapping: dict[int, int] | None = None,
    return_all: bool = False,
    warn: bool = True,
) -> Quiver | list[Quiver] | list[tuple[str, Quiver]]
```

`quotient_subtract` computes a hyperkähler quotient $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$ along an external leg of `quiver`, collecting multi-cone continuations past a junction into a disconnected [`Quiver`](quiver.md#mqtools.Quiver) unless `return_all=True` returns the list of component cones.

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`templates`** (`Any`, default `None`): Quotient group name (such as `"SU(2)"` or `"SO(3)"`), match index, `SubtractionMatch`, leg `Quiver`, or `(name, Quiver)` list.
- **`rank_limit`** (`int`, default `10`): Maximum Cartan rank of quotient legs when `templates` and `target` are `None`.
- **`keep_connected`** (`bool`, default `False`): If `True`, keeps only connected child quivers.
- **`target`** (`Any`, default `None`): Single-step selector when `templates` gives a custom list of leg quivers.
- **`algebra`** (`str | list[str] | None`, default `None`): Quotient family filter (`"SU"`, `"SO"`, `"USp"`), or `None`.
- **`mapping`** (`dict[int, int] | None`, default `None`): Node bijection used when subtracting a custom leg `Quiver`.
- **`return_all`** (`bool`, default `False`): For a single target, returns `list[Quiver]` of component cones instead of combining them into a disconnected quiver.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during quotient subtraction.

##### Returns

- **`Quiver | list[Quiver] | list[tuple[str, Quiver]]`**: Quotiented `Quiver` (or `list[Quiver]` when `return_all=True`) for a single target, or list of `(quotient_name, child_quiver)` pairs when listing all quotients.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
q_sub = mq.quotient_subtract(q, "SU(2)")
print([str(n) for n in q_sub.nodes], "dim_CB:", q_sub.dim_cb)
```

```text
['U(2)', 'U(1)', 'U(2)', 'U(1)', 'U(2)', 'U(1)'] dim_CB: 8
```
