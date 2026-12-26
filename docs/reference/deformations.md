# Reference: Quiver Subtractions, Deformations & Quotients

In this reference, we document the classes and functions for quiver subtractions, Fayet--Iliopoulos (FI) deformations, and hyperkähler quotients in `mqtools`, together with decay and fission and quiver polymerization. Rank-decreasing operations on a 3d $\mathcal{N}=4$ quiver $Q$ split into two classes depending on whether the couplings remain fixed or vary. Suppose first that all mass and FI couplings vanish. Kraft--Procesi subtraction (together with decorated and Higgs-branch subtraction) isolates symplectic leaves $\mathcal{L} \subset \mathcal{M}_{C,H}(Q)$, while unitary and orthosymplectic decay and fission stratify $\mathcal{M}_C(Q)$ without inserting rebalancing vertices. Hyperkähler quotients instead gauge a flavor subgroup $G_F$ along external legs—or polymerize two compatible legs by diagonal gauging—to form $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$. Neither operation preserves $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ in general. Turning on FI couplings on unitary gauge nodes shifts the moment-map equations on $\mathcal{M}_H(Q)$ and drives a renormalization-group (RG) flow $Q \to Q_{\mathrm{IR}}$ that conserves $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ at every step. Here, each RG step subtracts a rescaled subquiver $m \cdot T$ and rebalances with $\mathrm{U}(m)$ carrying adjoint loops or decoupled free hypermultiplets.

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
    parent: Quiver | None = None,
) -> SubtractionMatch
```

`SubtractionMatch` records a single transition from a subtraction or deformation as a `tuple` subclass. Positional unpacking gives `(name, subquiver, slice_quiver)` for Kraft--Procesi subtractions and hyperkähler quotients, whereas [`QuiverDeformer`](#mqtools.QuiverDeformer) appends the integer multiplicity and IR quiver to form a five-tuple.

Here, `match.nodes` and `match.mapping` specify how the slice sits inside the parent quiver. After rebalancing (or reading a cached IR quiver), `match.delta_cb` and `match.delta_hb` measure $\dim_{\mathbb{H}}\mathcal{M}_{C,H}(Q) - \dim_{\mathbb{H}}\mathcal{M}_{C,H}(Q')$, whereas `match.to_tikz()` colors subtracted nodes red, rebalancing nodes orange, and positive-deficit neighbors green.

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

where $h^\vee(\mathfrak{g})$ denotes the dual Coxeter number. Here, $\mathfrak{g}_{\text{reb}} = \mathfrak{u}(1)$ on unitary quivers and $\mathfrak{g}_{\text{reb}} = \mathfrak{usp}(2)$ on alternating $\mathrm{SO}/\mathrm{USp}$ quivers. The rebalancing node restores the excess $e_i$ on every remaining gauge vertex, and isolated rebalancing vertices with $w_{i,\text{reb}} = 0$ are omitted. Kleinian slices $A_{k-1} = \mathrm{U}(1)\stackrel{k}{=}\mathrm{U}(1)$ ($k \ge 3$, $e_i = k - 2 > 0$) on two nodes also lower $\dim_{\mathbb{H}}\mathcal{M}_C$ by $1$ and are included when `include_kleinian=True`, while sub-multiplicity and exotic non-simply-laced slices (`ag2`, `cg2`, `af4`, `cf4`, `ac_n`, `ae6`) enter when `include_submultiplicity=True` and `include_exotic_slices=True`. We find admissible embeddings with `.find_subtractions()` and construct $Q'$ with `.apply_subtraction()`. Transitions starting from or producing `Bad` quivers are rejected by default unless `allow_bad_quivers=True`.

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
    max_paths: int = 64,
    max_visits: int = 60000,
    max_states: int = 256,
) -> Quiver | list[Quiver]

QuiverDeformer.deform_fi_branches(
    fi_nodes: Sequence[int] | Mapping[int, int],
    *,
    check_hb: bool = True,
    reset_flags: bool = True,
    freeze_rebalancing: bool = False,
    allow_bad_quivers: bool = False,
    allow_bad_leaves: bool = False,
    max_paths: int = 64,
    max_visits: int = 60000,
    max_states: int = 256,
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
    allow_multi_junction: bool = True,
)
```

`BaseQuotientSubtraction` implements leg matching for hyperkähler quotients $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$ obtained by gauging a flavor subgroup $G_F$ on $\mathcal{M}_C(Q)$. Candidate leg quivers $T_{G_F}$ satisfy the External Leg and Junction rules (together with the multi-junction and Union rules when `allow_multi_junction=True`), namely

$$
\deg_{\text{gauge}}(v_{\text{leaf}}) = 1\,, \qquad \deg_{\text{gauge}}(v) > 2 \implies r(t_v) \le 2\,, \qquad \mathcal{M}_C(Q) /\!\!/\!\!/ G_F = \bigcup_\alpha \mathcal{M}_C(Q_\alpha)\,,
$$

where $v_{\text{leaf}}$ is the degree-$1$ gauge leaf anchoring the leg and $r(t_v)$ is the Lie rank of the vertex of $T_{G_F}$ aligned with any multivalent junction $v$. Here, $\{Q_\alpha\}$ labels inequivalent continuations past $v$, each lowering $\dim_{\mathbb{H}}\mathcal{M}_C$ by $\dim G_F$ and returned as a [`QuiverUnion`](core.md#mqtools.QuiverUnion) when more than one cone arises. We enumerate leg embeddings with `.find_subtractions()`, while rebalancing is defined by the unitary, classical, product-group, and orthosymplectic subclasses below.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing convention.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during quotient subtraction.
- **`allow_multi_junction`** (`bool`, default `True`): If `True`, admits leg embeddings traversing multiple junctions up to rank $2$.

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
    allow_multi_junction: bool = True,
)
```

`UnitaryQuotientSubtraction` subclasses [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) on unitary quivers to compute $\mathrm{SU}(n)$, $\mathrm{U}(1)$, and $\mathrm{U}(n)$ hyperkähler quotients on $\mathcal{M}_C(Q)$. Subtracting the $(2n - 1)$-node chain $(1)-(2)-\dots-(n)-\dots-(2)-(1)$ along an external leg rebalances the remaining vertices with a $\mathrm{U}(1)$ node and lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ by $\dim\mathrm{SU}(n) = n^2 - 1$.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent unitary magnetic quiver.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing convention.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during quotient rebalancing.
- **`allow_multi_junction`** (`bool`, default `True`): If `True`, allows embeddings crossing multiple junctions.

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
    *,
    allow_multi_junction: bool = True,
)
```

`ClassicalQuotientSubtraction` subclasses [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) to compute hyperkähler quotients by $\mathrm{SO}(m)$, $\mathrm{USp}(2n)$, or $\mathrm{USp}(2n)+\tfrac{1}{2}F$ along external unitary legs $(1)-(2)-\dots-(k)$. Setting `subtraction_type="USp"` removes the $2n$-node leg $(1)-(2)-\dots-(2n)$ and splits the adjacent junction $\mathfrak{u}(j) \mapsto \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$ (graph type $D$) without adding a $\mathrm{U}(1)$ node, whereas `subtraction_type="SO"` folds the bonds incident to the junction by doubling their lace factors (graph type $C$).

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent unitary magnetic quiver.
- **`target_graph_type`** (`str | None`, default `None`): Output graph type (`None` chooses `"D"` when `subtraction_type == "USp"` and `"C"` when `subtraction_type == "SO"`).
- **`subtraction_type`** (`str`, default `"SO"`): Classical quotient family (`"SO"`, `"USp"`, or `"USp_half"`).
- **`allow_multi_junction`** (`bool`, default `True`): If `True`, permits multi-junction leg embeddings.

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
    framed: bool = False,
    allow_multi_junction: bool = True,
)
```

`OrthosymplecticQuotientSubtraction` subclasses [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) on orthosymplectic quivers (`graph_type == "OS"`) to compute unframed quotients ($G_F \in \{\mathrm{SU}(2), \mathrm{SU}(3), G_2, \mathrm{SO}(7)\}$, `framed=False`) and framed quotients by classical groups (`framed=True`). Subtracting the alternating $\mathfrak{so}$--$\mathfrak{usp}$ leg $T_{G_F}$ from the gauge subquiver preserves flavor boxes and matches algebra parity at each node while rebalancing the remaining vertices with a $\mathrm{USp}(2)$ gauge node (or flavor boxes in the framed case).

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent orthosymplectic magnetic quiver (`graph_type == "OS"`).
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing convention.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during quotient rebalancing.
- **`framed`** (`bool`, default `False`): Select framed classical orthosymplectic quotients (`True`) or unframed exceptional quotients (`False`).
- **`allow_multi_junction`** (`bool`, default `True`): If `True`, allows multi-junction leg embeddings.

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

<a id="mqtools.DecoratedQuiverSubtraction"></a>
### 2.8 `DecoratedQuiverSubtraction`

```python
class mqtools.DecoratedQuiverSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

`DecoratedQuiverSubtraction` extends Kraft--Procesi subtraction to unitary magnetic quivers carrying repeated slices, adjoint loops, or non-simply-laced bonds. Whenever subtracting a repeatable slice (simply-laced or non-simply-laced) leaves residual vertices coupled to an inserted $\mathfrak{u}(1)$ rebalancing node, those vertices and the rebalancing node receive a shared decoration label (`.decorations`) so that further subtractions of the same slice produce cone-union transitions $(k+1)S$, whereas setting `include_node_merging=True` merges two $\mathfrak{u}(1)^{\{\alpha\}}$ vertices sharing a decoration into a single loop-free $\mathfrak{u}(1)$ vertex summing spectator flavor charges (or reduces an adjoint-looped $\mathfrak{u}(r)_{\text{adj}}^{\{\alpha\}}$ node) along $(k+1)A_1$ and $(k+1)m$.

Note that this node-merging step does not call [`fold_quiver`](core.md#mqtools.fold_quiver).

```python
import mqtools as mq

q_c2 = mq.dynkin_quiver("C2", affine=True, k=2)
dsub = mq.DecoratedQuiverSubtraction(q_c2)
matches = dsub.find_subtractions()
child = dsub.apply_subtraction(matches[0])
print(matches.transitions, "child ranks:", child.ranks)
```

```text
['c2'] child ranks: {0: 1, 1: 1, 2: 1}
```

---

<a id="mqtools.HiggsBranchSubtraction"></a>
### 2.9 `HiggsBranchSubtraction`

```python
class mqtools.HiggsBranchSubtraction(
    quiver: Quiver | str,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

`HiggsBranchSubtraction` stratifies the Higgs branch $\mathcal{M}_H(Q)$ of a unitary quiver without invoking 3d mirror symmetry. After unframing into the Crawley--Boevey graph, Local Rules 1--3 split adjoint-looped nodes or contract subtracted multi-edge and scaled affine ADE subquivers $m \cdot \Gamma^{(1)}$ into an adjoint-looped $\mathfrak{u}(m)$ gauge vertex coupled to the spectator neighbors, omitting a decoupled free $\mathfrak{u}(1)$ loop when `keep_free_loops=False` and reframing the Crawley--Boevey $\mathrm{U}(1)$ vertex when `reframe` applies.

```python
import mqtools as mq

hsub = mq.HiggsBranchSubtraction(mq.t_su(3))
matches = hsub.find_subtractions()
child = hsub.apply_subtraction(matches[0])
print(matches.transitions, "child dim_HB:", int(child.dim_hb))
```

```text
['a2'] child dim_HB: 1
```

---

<a id="mqtools.QuiverAddition"></a>
### 2.10 `QuiverAddition`

```python
class mqtools.QuiverAddition(
    quiver: Quiver | str,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

`QuiverAddition` inverts Kraft--Procesi subtraction on unitary quivers to grow moduli spaces bottom-up: selecting a $\mathrm{U}(1)$ vertex on `quiver` as the former rebalancing node, `.find_additions()` and `.add_slice()` enumerate all ways to add an elementary affine or Kleinian slice $S$ so that every resulting gauge node remains balanced or overbalanced ($e_v \ge 0$) and subtracting $S$ recovers `quiver`.

```python
import mqtools as mq

q_base = mq.affine_dynkin_quiver("A2")
q_add = mq.QuiverAddition(q_base)
candidates = q_add.find_additions("A1^(1)")
print("Additions found:", len(candidates), "new dim_CB:", int(candidates[0][1].dim_cb))
```

```text
Additions found: 2 new dim_CB: 3
```

---

<a id="mqtools.DecayTransition"></a>
### 2.11 `DecayTransition`

```python
class mqtools.DecayTransition(
    kind: str,
    slice: str,
    parent: Quiver,
    children: tuple[Quiver, ...],
    delta_cb: int,
    _packed_result: Quiver | None = None,
)
```

`DecayTransition` records an elementary decay (`kind == "decay"`, single connected daughter quiver) or fission (`kind == "fission"`, two or more daughter components in `children`) on $\mathcal{M}_C(Q)$, storing the transverse `slice` label together with the drop `delta_cb` in $\dim_{\mathbb{H}}\mathcal{M}_C$.

```python
import mqtools as mq

fissions = mq.available_fissions(mq.Quiver.affine("A1", scale=2))
dt = fissions[0]
print(dt.kind, "slice:", dt.slice, "components:", len(dt.children), "delta_CB:", dt.delta_cb)
```

```text
fission slice: A1 components: 2 delta_CB: 1
```

---

<a id="mqtools.DecayAndFission"></a>
### 2.12 `DecayAndFission`

```python
class mqtools.DecayAndFission(
    quiver: Quiver,
    *,
    allow_ugly: bool = True,
    collapse_equivalences: bool = True,
    warn: bool = True,
)
```

`DecayAndFission` computes the Coulomb-branch stratification of unitary and orthosymplectic quivers from convex sub-rank vectors $0 \le \boldsymbol{k} \le \boldsymbol{N}$ satisfying non-negative excess on each residual component, without introducing external rebalancing nodes. Single-component rank drops $Q \to Q'$ form decays (`.available_decays()`), whereas rank splits $Q \to Q_1 \otimes Q_2$ conserving total gauge rank $\boldsymbol{k}_1 + \boldsymbol{k}_2 = \boldsymbol{N}$ form fissions (`.available_fissions()`), and `.build_hasse_diagram()` assembles the full [`HasseDiagram`](diagrams.md#mqtools.HasseDiagram).

```python
import mqtools as mq

df = mq.DecayAndFission(mq.t_su(3))
print(
    "Decays:",
    [d.slice for d in df.available_decays()],
    "Hasse leaves:",
    len(df.build_hasse_diagram()),
)
```

```text
Decays: ['a2'] Hasse leaves: 3
```

---

<a id="mqtools.ProductGroupQuotientSubtraction"></a>
### 2.13 `ProductGroupQuotientSubtraction`

```python
class mqtools.ProductGroupQuotientSubtraction(
    quiver: Quiver,
    product_family: str | None = None,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
    allow_multi_junction: bool = True,
)
```

`ProductGroupQuotientSubtraction` subclasses [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) to compute hyperkähler quotients by product groups $\mathrm{U}(n)\times\mathrm{U}(n')$ and $\mathrm{SU}(n)\times\mathrm{SU}(n')$ ($n \ge n' \ge 1$) along a maximal balanced unitary leg reaching at least $\mathrm{U}(2n)$: subtracting the asymmetric profile $(1, 2, \dots, n + n' - 1, n - n', \dots, 1)$ leaves a residual $\mathrm{U}(2n')$ vertex that symplectizes into $\mathrm{USp}(2n')$, lowering $\dim_{\mathbb{H}}\mathcal{M}_C$ by $n^2 + (n')^2$ (for `"U"`) or $(n^2 - 1) + ((n')^2 - 1)$ (for `"SU"`).

```python
import mqtools as mq

q_e7 = mq.affine_dynkin_quiver("E7")
pquot = mq.ProductGroupQuotientSubtraction(q_e7)
m = pquot.find_subtractions(rank_limit=3)[0]
res = pquot.apply_subtraction(m)
print(m.transition, [str(nd) for nd in res.nodes], "child_CB:", int(res.dim_cb))
```

```text
SU(2)xSU(2) ['USp(4)', 'U(3)', 'U(2)', 'U(1)', 'U(2)', 'U(1)'] child_CB: 11
```

---

<a id="mqtools.PolymerizationLeg"></a>
### 2.14 `PolymerizationLeg`

```python
class mqtools.PolymerizationLeg(
    group: str,
    family: str,
    nodes: tuple[int, ...],
    ranks: tuple[int, ...],
    peak_node: int,
    lacing_ratio: Fraction = Fraction(1, 1),
)
```

Let us consider an external balanced tail $(1)-(2)-\dots-(k)$ ($T[\mathrm{SU}(k)]$) ending at `peak_node`. `PolymerizationLeg` stores its vertices, ranks, and Coulomb-branch symmetry `group`, allowing two matching legs to be glued along the diagonal subgroup of `group`.

```python
import mqtools as mq

leg = mq.find_maximal_legs(mq.affine_dynkin_quiver("E6"))[0]
print(leg.group, "family:", leg.family, "ranks:", leg.ranks, "peak:", leg.peak_node)
```

```text
SU(3) family: unitary ranks: (1, 2, 3) peak: 2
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
    include_submultiplicity: bool | None = None,
    include_exotic_slices: bool | None = None,
    allow_bad_quivers: bool = False,
    decorated: bool = False,
    branch: str = "coulomb",
    keep_free_loops: bool = False,
    reframe: bool | None = None,
    include_node_merging: bool = True,
    rebalancing_mode: str = "unitary",
    warn: bool = True,
) -> SubtractionMatchList
```

`available_subtractions` returns all admissible Kraft--Procesi (`decorated=False`, `branch="coulomb"`), decorated (`decorated=True`), or Higgs-branch (`branch="higgs"`) subtractions on `quiver` as a [`SubtractionMatchList`](#mqtools.SubtractionMatchList).

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string. Unitary quivers with flavor framing are unframed first by Crawley--Boevey unframing on the Coulomb branch, whereas `[SO(N)]` and `[USp(2r)]` flavor boxes remain unabsorbed.
- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank of affine Dynkin slices (`max(10, quiver.n)` when `None`).
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan family or slice name filter, or `None` for all families.
- **`keep_connected`** (`bool`, default `False`): If `True`, keeps only transitions whose child quiver is connected.
- **`templates`** (`Any`, default `None`): Custom slice `Quiver` or list of `(name, Quiver)` pairs, or `None`.
- **`include_kleinian`** (`bool`, default `False`): If `True`, includes Kleinian slices $A_{k-1} = \mathrm{U}(1)\stackrel{k}{=}\mathrm{U}(1)$ ($k \ge 3$) on two nodes.
- **`include_submultiplicity`**, **`include_exotic_slices`** (`bool | None`, default `None`): Include sub-multiplicity non-simply-laced embeddings and exotic slices (`ag2`, `cg2`, `af4`, `cf4`, `ac_n`, `ae6`); both default to `True` when `decorated=True` and `False` otherwise.
- **`allow_bad_quivers`** (`bool`, default `False`): If `False`, rejects transitions starting from or producing `Bad` quivers.
- **`decorated`** (`bool`, default `False`): Use [`DecoratedQuiverSubtraction`](#mqtools.DecoratedQuiverSubtraction) when `True`.
- **`branch`** (`str`, default `"coulomb"`): Select `"coulomb"` or `"higgs"` (using [`HiggsBranchSubtraction`](#mqtools.HiggsBranchSubtraction)).
- **`keep_free_loops`**, **`reframe`** (`bool`, `bool | None`): Keep decoupled adjoint loops or reframe back to flavor boxes on `branch="higgs"`.
- **`include_node_merging`** (`bool`, default `True`): Include decorated node-merging transitions when `decorated=True`.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing node convention.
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
    include_submultiplicity: bool | None = None,
    include_exotic_slices: bool | None = None,
    allow_bad_quivers: bool = False,
    decorated: bool = False,
    branch: str = "coulomb",
    keep_free_loops: bool = False,
    reframe: bool | None = None,
    include_node_merging: bool = True,
    rebalancing_mode: str = "unitary",
    warn: bool = True,
) -> Quiver | list[tuple[str, Quiver]]
```

`subtract_quiver` performs a single Kraft--Procesi, decorated (`decorated=True`), or Higgs-branch (`branch="higgs"`) subtraction on `quiver` and returns the child [`Quiver`](quiver.md#mqtools.Quiver), or lists all `(slice_name, child_quiver)` pairs when `target=None`.

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`target`** (`str | int | Quiver | SubtractionMatch | dict | None`, default `None`): Slice name (such as `"A3^(1)"`, `"c2"`, or `"E6"`), match index, slice `Quiver`, mapping `dict`, or `SubtractionMatch`.
- **`rank_limit`**, **`algebra`**, **`keep_connected`**, **`templates`**, **`include_kleinian`**, **`include_submultiplicity`**, **`include_exotic_slices`**, **`allow_bad_quivers`**, **`decorated`**, **`branch`**, **`keep_free_loops`**, **`reframe`**, **`include_node_merging`**, **`rebalancing_mode`**, **`warn`**: Same options as [`available_subtractions`](#mqtools.available_subtractions).
- **`template`** (`Quiver | None`, default `None`): Slice quiver used when `target` is a node mapping or `SubQuiver`.
- **`mapping`** (`dict[int, int] | None`, default `None`): Node bijection `{q_idx: t_idx}` used when `target` is a slice `Quiver`.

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
- **`fi_only`** (`bool`, default `False`): Restricts the scan over finite Dynkin templates to quivers outside the `Good` balance regime (`Ugly` or `Bad`).
- **`freeze_rebalancing`** (`bool`, default `False`): Leaves vertices tagged with `is_rebalancing=True` untouched in multi-step flows.
- **`allow_bad_quivers`** (`bool`, default `False`): Accepts `Bad` parent quivers.
- **`allow_bad_leaves`** (`bool`, default `False`): Keeps IR quivers whose balance drops to `Bad` after rebalancing, whereas `False` with `check_hb=True` discards them.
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
[('A3', 3, 11), ('A4', 2, 11), ('D4', 2, 9), ('A4', 2, 11)]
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

Let us pass either a Dynkin slice `target` or FI vertices `fi_nodes`. Then `deform_quiver` performs the FI flow on `quiver`, whereas leaving both `target` and `fi_nodes` as `None` returns all `(algebra_name, multiplicity, deformed_quiver)` triples.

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
    allow_bad_quivers: bool = False,
    framed: bool | None = None,
    warn: bool = True,
) -> SubtractionMatchList
```

`available_quotients` finds all hyperkähler quotients $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$ on `quiver`, using [`OrthosymplecticQuotientSubtraction`](#mqtools.OrthosymplecticQuotientSubtraction) on orthosymplectic quivers and combining [`UnitaryQuotientSubtraction`](#mqtools.UnitaryQuotientSubtraction), [`ClassicalQuotientSubtraction`](#mqtools.ClassicalQuotientSubtraction), and [`ProductGroupQuotientSubtraction`](#mqtools.ProductGroupQuotientSubtraction) on unitary quivers.

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`templates`** (`Any`, default `None`): Quotient group label (`"SU(2)"`, `"SO(3)"`, `"USp(2)"`, `"SU(2)xSU(2)"`), list of labels, leg `Quiver`, or `(name, Quiver)` pairs, or `None`.
- **`rank_limit`** (`int`, default `10`): Upper bound on the Cartan rank of built-in quotient legs whenever `templates` is left as `None`.
- **`keep_connected`** (`bool`, default `False`): Discards disconnected quotient quivers.
- **`algebra`** (`str | list[str] | None`, default `None`): Restricts the search to one or more quotient families (`"SU"`, `"U"`, `"SO"`, `"USp"`), or scans all families when `None`.
- **`allow_bad_quivers`** (`bool`, default `False`): Keeps child cones with balance `Bad`.
- **`framed`** (`bool | None`, default `None`): Select framed (`True`), unframed (`False`), or automatic (`None`) orthosymplectic quotient legs.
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
    return_union: bool = True,
    framed: bool | None = None,
    warn: bool = True,
) -> Any
```

`quotient_subtract` computes a hyperkähler quotient $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$ along an external leg of `quiver`, returning a single [`Quiver`](quiver.md#mqtools.Quiver) when the quotient is irreducible and a [`QuiverUnion`](core.md#mqtools.QuiverUnion) when multiple cones intersect past a junction (or `list[Quiver]` when `return_all=True`, and a packed disconnected `Quiver` when `return_union=False`).

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`templates`** (`Any`, default `None`): Quotient group name (such as `"SU(2)"`, `"SO(3)"`, or `"SU(2)xSU(2)"`), match index, `SubtractionMatch`, leg `Quiver`, or `(name, Quiver)` list.
- **`rank_limit`** (`int`, default `10`): Maximum Cartan rank of quotient legs when `templates` and `target` are `None`.
- **`keep_connected`** (`bool`, default `False`): If `True`, keeps only connected child quivers.
- **`target`** (`Any`, default `None`): Single-step selector when `templates` gives a custom list of leg quivers.
- **`algebra`** (`str | list[str] | None`, default `None`): Quotient family filter (`"SU"`, `"U"`, `"SO"`, `"USp"`), or `None`.
- **`mapping`** (`dict[int, int] | None`, default `None`): Node bijection used when subtracting a custom leg `Quiver`.
- **`return_all`** (`bool`, default `False`): For a single target, returns `list[Quiver]` of component cones.
- **`return_union`** (`bool`, default `True`): For a multi-cone single target, returns a [`QuiverUnion`](core.md#mqtools.QuiverUnion) (`True`) or a packed disconnected `Quiver` (`False`).
- **`framed`** (`bool | None`, default `None`): Select framed (`True`), unframed (`False`), or automatic (`None`) orthosymplectic quotient legs.
- **`warn`** (`bool`, default `True`): If `True`, issues warnings during quotient subtraction.

##### Returns

- **`Quiver | QuiverUnion | list[Quiver] | list[tuple[str, Quiver | QuiverUnion]]`**: Quotiented `Quiver` or `QuiverUnion` (or `list[Quiver]` when `return_all=True`) for a single target, or list of `(quotient_name, result)` pairs when listing all quotients.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
q_sub = mq.quotient_subtract(q, "SU(2)")
print([str(n) for n in q_sub.nodes], "dim_CB:", q_sub.dim_cb)
```

```text
['U(2)', 'U(1)', 'U(2)', 'U(1)', 'U(2)', 'U(1)'] dim_CB: 8
```

---

<a id="mqtools.available_decorated_subtractions"></a>
### 3.7 `available_decorated_subtractions`

```python
mqtools.available_decorated_subtractions(
    quiver: Quiver | str,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    templates: Any = None,
    include_kleinian: bool = True,
    include_submultiplicity: bool = True,
    include_exotic_slices: bool = True,
    include_node_merging: bool = True,
    allow_bad_quivers: bool = False,
    rebalancing_mode: str = "unitary",
    warn: bool = True,
) -> SubtractionMatchList
```

`available_decorated_subtractions` returns all decorated Coulomb-branch subtractions—including $(k+1)S$ cone-union steps, sub-multiplicity and exotic non-simply-laced slices, and decorated node merges—on `quiver` as a [`SubtractionMatchList`](#mqtools.SubtractionMatchList).

```python
import mqtools as mq

q_c2 = mq.dynkin_quiver("C2", affine=True, k=2)
print(mq.available_decorated_subtractions(q_c2).transitions)
```

```text
['c2']
```

---

<a id="mqtools.decorated_subtract"></a>
### 3.8 `decorated_subtract`

```python
mqtools.decorated_subtract(
    quiver: Quiver | str,
    target: Any = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    template: Quiver | None = None,
    mapping: dict[int, int] | None = None,
    templates: Any = None,
    include_kleinian: bool = True,
    include_submultiplicity: bool = True,
    include_exotic_slices: bool = True,
    include_node_merging: bool = True,
    allow_bad_quivers: bool = False,
    rebalancing_mode: str = "unitary",
    warn: bool = True,
) -> Quiver | list[tuple[str, Quiver]]
```

`decorated_subtract` applies a decorated subtraction or decorated node merge specified by `target` to `quiver` (returning all `(slice_name, child_quiver)` pairs when `target=None`).

```python
import mqtools as mq

q_c2 = mq.dynkin_quiver("C2", affine=True, k=2)
child = mq.decorated_subtract(q_c2, "c2")
print("ranks:", child.ranks, "decorations:", child.decorations)
```

```text
ranks: {0: 1, 1: 1, 2: 1} decorations: {}
```

---

<a id="mqtools.available_higgs_subtractions"></a>
### 3.9 `available_higgs_subtractions`

```python
mqtools.available_higgs_subtractions(
    quiver: Quiver | str,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    keep_free_loops: bool = False,
    reframe: bool | None = None,
    warn: bool = True,
) -> SubtractionMatchList
```

`available_higgs_subtractions` finds all minimal Higgs-branch degenerations on a unitary `quiver` using [`HiggsBranchSubtraction`](#mqtools.HiggsBranchSubtraction), returning a [`SubtractionMatchList`](#mqtools.SubtractionMatchList).

```python
import mqtools as mq

print(mq.available_higgs_subtractions(mq.t_su(3)).transitions)
```

```text
['a2']
```

---

<a id="mqtools.higgs_subtract"></a>
### 3.10 `higgs_subtract`

```python
mqtools.higgs_subtract(
    quiver: Quiver | str,
    target: SubtractionMatch | str | int | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    keep_free_loops: bool = False,
    reframe: bool | None = None,
    warn: bool = True,
) -> Quiver | list[tuple[str, Quiver]]
```

`higgs_subtract` executes a single Higgs-branch subtraction on a unitary `quiver` when `target` is given, or returns all `(slice_name, child_quiver)` pairs when `target=None`.

```python
import mqtools as mq

child = mq.higgs_subtract(mq.t_su(3), "a2")
print([str(nd) for nd in child.nodes], "dim_HB:", int(child.dim_hb))
```

```text
['U(1)', 'U(1)', '[U(1)]', '[U(1)]'] dim_HB: 1
```

---

<a id="mqtools.namikawa_weyl_group"></a>
### 3.11 `namikawa_weyl_group`

```python
mqtools.namikawa_weyl_group(
    quiver_or_top_slices: Any,
    *,
    branch: str = "higgs",
    rank_limit: int | None = None,
) -> dict[str, Any]
```

`namikawa_weyl_group` determines the Namikawa--Weyl reflection group $W_{\text{Nam}} = \prod_a W(\Gamma_a)$ governing $\mathbb{Q}$-factorial terminalizations and mass parameters of $\mathcal{M}_H(Q)$ (`branch="higgs"`) or $\mathcal{M}_C(Q)$ (`branch="coulomb"`) on unitary quivers from the codimension-$1$ Kleinian surface slices at the top of the Hasse diagram.

```python
import mqtools as mq

info = mq.namikawa_weyl_group(mq.t_su(3), branch="higgs")
print("Label:", info["label"], "Order:", info["order"], "Slices:", info["slices"])
```

```text
Label: S3 Order: 6 Slices: ['A2']
```

---

<a id="mqtools.hk_quotient"></a>
### 3.12 `hk_quotient`

```python
mqtools.hk_quotient(
    quiver: Quiver | str,
    group: str,
    other: Quiver | str | None = None,
    *,
    mode: str = "auto",
    **kwargs: Any,
) -> Any
```

On $\mathcal{M}_C$, `hk_quotient` takes the hyperkähler quotient by `group`, gauging `group` on `quiver` alone when `other=None` (by leg subtraction or cyclic gluing according to `mode`) and gauging the diagonal subgroup between `quiver` and `other` when `other` is given.

```python
import mqtools as mq

q_hk = mq.hk_quotient(mq.affine_dynkin_quiver("E6"), "SU(2)")
print("Result dim_CB:", int(q_hk.dim_cb))
```

```text
Result dim_CB: 8
```

---

## 4. Inverse Slice Addition, Decay & Fission & Quiver Polymerization

<a id="mqtools.available_additions"></a>
### 4.1 `available_additions`

```python
mqtools.available_additions(
    quiver: Quiver | str,
    slice_name: str | Sequence[str] | None = None,
    *,
    rebalancing_node: int | None = None,
    rank_limit: int = 8,
) -> list[tuple[str, Quiver]]
```

`available_additions` enumerates all bottom-up inverse Kraft--Procesi additions `(slice_label, parent_quiver)` on a unitary `quiver` up to Cartan rank `rank_limit`.

```python
import mqtools as mq

adds = mq.available_additions(mq.affine_dynkin_quiver("A2"), "A1^(1)")
print("Count:", len(adds), "Parent CB dims:", [int(q.dim_cb) for _, q in adds])
```

```text
Count: 2 Parent CB dims: [3, 3]
```

---

<a id="mqtools.add_slice"></a>
### 4.2 `add_slice`

```python
mqtools.add_slice(
    quiver: Quiver | str,
    slice_name: str | Quiver,
    *,
    rebalancing_node: int | None = None,
    return_all: bool = False,
) -> Quiver | list[Quiver]
```

`add_slice` grows a unitary `quiver` upward by adding the elementary slice `slice_name` onto a $\mathrm{U}(1)$ vertex (`rebalancing_node`), returning the grown [`Quiver`](quiver.md#mqtools.Quiver) (or `list[Quiver]` of all non-isomorphic grown quivers when `return_all=True`).

```python
import mqtools as mq

grown = mq.add_slice(mq.affine_dynkin_quiver("A2"), "A1^(1)")
print([str(nd) for nd in grown.nodes], "dim_CB:", int(grown.dim_cb))
```

```text
['U(1)', 'U(1)', 'U(1)', 'U(1)'] dim_CB: 3
```

---

<a id="mqtools.affine_grassmannian_quiver"></a>
### 4.3 `affine_grassmannian_quiver`

```python
mqtools.affine_grassmannian_quiver(
    algebra: str | RootSpace,
    coweight_top: Sequence[int] | str,
    coweight_bottom: Sequence[int] | str | None = None,
    *,
    unframed: bool = False,
    slansky: bool = False,
    allow_generalized: bool = False,
) -> Quiver
```

`affine_grassmannian_quiver` constructs the Braverman--Finkelberg--Nakajima (BFN) magnetic quiver whose Coulomb branch realizes the affine Grassmannian slice $\overline{\mathcal{W}}_{\mu}^{\lambda}$ in $G^\vee((t))$ between dominant coweights $\lambda = \texttt{coweight\_top}$ and $\mu = \texttt{coweight\_bottom}$ (allowing non-dominant $\mu$ when `allow_generalized=True`). For $\lambda - \mu = \sum_{i=1}^r k_i \alpha_i^\vee$ and $\lambda = \sum_{i=1}^r N_i \omega_i^\vee$, gauge node $i$ carries $\mathrm{U}(k_i)$ and flavor framing $[\mathrm{U}(N_i)]$.

```python
import mqtools as mq

q_ag = mq.affine_grassmannian_quiver("A2", [1, 1], [0, 0])
print([str(nd) for nd in q_ag.nodes], "dim_CB:", int(q_ag.dim_cb))
```

```text
['U(1)', 'U(1)', '[U(1)]', '[U(1)]'] dim_CB: 2
```

---

<a id="mqtools.decay_and_fission"></a>
### 4.4 `decay_and_fission`

```python
mqtools.decay_and_fission(
    quiver: Quiver,
    *,
    max_depth: int | None = None,
    **kwargs: Any,
) -> HasseDiagram
```

Without rebalancing vertices, `decay_and_fission` constructs the [`HasseDiagram`](diagrams.md#mqtools.HasseDiagram) on $\mathcal{M}_C$ for a unitary or orthosymplectic `quiver` from the decay and fission rules of [`DecayAndFission`](#mqtools.DecayAndFission).

```python
import mqtools as mq

hd = mq.decay_and_fission(mq.t_su(3))
print("Leaves:", len(hd), "Edges:", len(hd.edges))
```

```text
Leaves: 3 Edges: 2
```

---

<a id="mqtools.available_decays"></a>
### 4.5 `available_decays`

```python
mqtools.available_decays(
    quiver: Quiver,
    **kwargs: Any,
) -> list[DecayTransition]
```

Here, `available_decays` collects single-component transitions $Q \to Q'$ on `quiver` as [`DecayTransition`](#mqtools.DecayTransition) objects.

```python
import mqtools as mq

print([d.slice for d in mq.available_decays(mq.t_su(3))])
```

```text
['a2']
```

---

<a id="mqtools.available_fissions"></a>
### 4.6 `available_fissions`

```python
mqtools.available_fissions(
    quiver: Quiver,
    **kwargs: Any,
) -> list[DecayTransition]
```

By contrast, `available_fissions` lists rank-preserving splittings $Q \to Q_1 \otimes Q_2$ of `quiver` into two or more pieces, returning each step as a [`DecayTransition`](#mqtools.DecayTransition).

```python
import mqtools as mq

fissions = mq.available_fissions(mq.Quiver.affine("A1", scale=2))
print([(f.slice, len(f.children), f.delta_cb) for f in fissions])
```

```text
[('A1', 2, 1)]
```

---

<a id="mqtools.is_quiver_stable"></a>
### 4.7 `is_quiver_stable`

```python
mqtools.is_quiver_stable(
    quiver: Quiver,
) -> bool
```

`is_quiver_stable` tests whether a connected `Good` `quiver` admits no non-trivial decays or fissions, so that its Coulomb branch $\mathcal{M}_C(Q)$ is an isolated conical symplectic singularity (having only the origin and the open top leaf in its Hasse diagram).

```python
import mqtools as mq

print(
    "E6^(1):",
    mq.is_quiver_stable(mq.affine_dynkin_quiver("E6")),
    "T[SU(3)]:",
    mq.is_quiver_stable(mq.t_su(3)),
)
```

```text
E6^(1): True T[SU(3)]: False
```

---

<a id="mqtools.is_isolated_singularity"></a>
### 4.8 `is_isolated_singularity`

```python
mqtools.is_isolated_singularity(
    quiver: Quiver,
) -> bool
```

`is_isolated_singularity` tests whether $\mathcal{M}_C(\texttt{quiver})$ has an isolated singularity at the origin (equivalent to [`is_quiver_stable`](#mqtools.is_quiver_stable)).

```python
import mqtools as mq

print(mq.is_isolated_singularity(mq.elementary_slice_quiver("ag2")))
```

```text
True
```

---

<a id="mqtools.growth_and_fusion"></a>
### 4.9 `growth_and_fusion`

```python
mqtools.growth_and_fusion(
    quivers: Sequence[Quiver],
    target_slice: str = "A1",
    *,
    max_rank_sum: int = 12,
) -> list[Quiver]
```

`growth_and_fusion` inverts decay and fission by searching for connected `Good` parent quivers (with total gauge rank bounded by `max_rank_sum`) that decay into `quivers[0]` when `len(quivers) == 1` or fission into `quivers` with transverse slice `target_slice`.

```python
import mqtools as mq

a1 = mq.affine_dynkin_quiver("A1")
parents = mq.growth_and_fusion([a1, a1], target_slice="A1", max_rank_sum=6)
print("Fused parent count:", len(parents))
```

```text
Fused parent count: 2
```

---

<a id="mqtools.find_maximal_legs"></a>
### 4.10 `find_maximal_legs`

```python
mqtools.find_maximal_legs(
    quiver: Quiver | str,
    group: str | None = None,
) -> list[PolymerizationLeg]
```

`find_maximal_legs` identifies all external balanced legs on `quiver` compatible with quiver polymerization (optionally restricted to flavor symmetry `group`) and returns them as [`PolymerizationLeg`](#mqtools.PolymerizationLeg) instances.

```python
import mqtools as mq

legs = mq.find_maximal_legs(mq.affine_dynkin_quiver("E6"))
print(len(legs), [leg.group for leg in legs])
```

```text
3 ['SU(3)', 'SU(3)', 'SU(3)']
```

---

<a id="mqtools.available_polymerizations"></a>
### 4.11 `available_polymerizations`

```python
mqtools.available_polymerizations(
    q1: Quiver | str,
    q2: Quiver | str | None = None,
) -> list[dict[str, Any]]
```

`available_polymerizations` enumerates all compatible leg pairs for chain polymerization between `q1` and `q2` (`q2 is not None`) or cyclic polymerization on `q1` (`q2 is None`).

```python
import mqtools as mq

e6 = mq.affine_dynkin_quiver("E6")
opts = mq.available_polymerizations(e6, e6)
print("Chain options:", len(opts), "Groups:", sorted({o["group"] for o in opts}))
```

```text
Chain options: 18 Groups: ['SU(2)', 'SU(3)']
```

---

<a id="mqtools.polymerize_quivers"></a>
### 4.12 `polymerize_quivers`

```python
mqtools.polymerize_quivers(
    q1: Quiver | str,
    q2: Quiver | str | None = None,
    group: str | None = None,
    **kwargs: Any,
) -> Quiver
```

`polymerize_quivers` performs chain polymerization $(\mathcal{M}_C(Q_1) \times \mathcal{M}_C(Q_2)) /\!\!/\!\!/ G_{\text{diag}}$ when `q2` is supplied and cyclic polymerization $\mathcal{M}_C(Q_1) /\!\!/\!\!/ G_{\text{diag}}$ on two disjoint legs of `q1` when `q2` is `None`.

```python
import mqtools as mq

e6 = mq.affine_dynkin_quiver("E6")
q_p = mq.polymerize_quivers(e6, e6, "SU(3)")
print("Polymerized dim_CB:", int(q_p.dim_cb), "nodes:", q_p.n)
```

```text
Polymerized dim_CB: 14 nodes: 9
```

---

<a id="mqtools.chain_polymerize"></a>
### 4.13 `chain_polymerize`

```python
mqtools.chain_polymerize(
    q1: Quiver | str,
    q2: Quiver | str,
    group: str | None = None,
    *,
    leg1: Sequence[int] | int | PolymerizationLeg | None = None,
    leg2: Sequence[int] | int | PolymerizationLeg | None = None,
    mode: str = "SU",
) -> Quiver
```

`chain_polymerize` strips two matching balanced legs `leg1` and `leg2` of group $G$ (covering unitary $\mathrm{SU}(k)$ with `mode="SU"` or $\mathrm{U}(k)$ with `mode="U"`, non-simply-laced unitary legs of matching lacing ratio, orthosymplectic $\mathrm{SO}(N)$ or $\mathrm{USp}(2r)$, framed $\mathrm{ON}^0$, and spinor $\mathrm{Spin}(K)$ blocks) from `q1` and `q2` and identifies their peak vertices, lowering $\dim_{\mathbb{H}}\mathcal{M}_C(Q_1) + \dim_{\mathbb{H}}\mathcal{M}_C(Q_2)$ by $\dim G$. Polymerizing two copies of $E_6^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 11$) along $\mathrm{SU}(3)$ ($\dim = 8$) produces a quiver of Coulomb dimension $11 + 11 - 8 = 14$.

```python
import mqtools as mq

e6 = mq.affine_dynkin_quiver("E6")
q_cp = mq.chain_polymerize(e6, e6, "SU(3)")
print("dim_CB:", int(q_cp.dim_cb), "ranks:", q_cp.ranks)
```

```text
dim_CB: 14 ranks: {0: 3, 1: 2, 2: 1, 3: 2, 4: 1, 5: 2, 6: 1, 7: 2, 8: 1}
```

---

<a id="mqtools.cyclic_polymerize"></a>
### 4.14 `cyclic_polymerize`

```python
mqtools.cyclic_polymerize(
    quiver: Quiver | str,
    group: str | None = None,
    *,
    leg1: Sequence[int] | int | PolymerizationLeg | None = None,
    leg2: Sequence[int] | int | PolymerizationLeg | None = None,
    extend: bool = False,
) -> Quiver
```

`cyclic_polymerize` gauges the diagonal subgroup of `group` on two distinct balanced legs of the same `quiver` (supporting unitary, non-simply-laced unitary, orthosymplectic, $\mathrm{ON}^0$, and $\mathrm{Spin}(K)$ legs), attaching an adjoint loop on the identified $\mathrm{U}(k)$ vertex with $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -k^2$ for unframed unitary gluing, whereas passing `extend=True` when both legs share a central $\mathrm{U}(k)$ hub applies [`quiver_extend`](#mqtools.quiver_extend) ($+k$) first to give a net shift $+k - k^2 = -k(k-1)$ (`-6` at $k = 3$, taking $14 \to 8$ below).

```python
import mqtools as mq

q_s4 = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]])
q_cyc = mq.cyclic_polymerize(q_s4, "SU(3)", extend=True)
print("Parent CB:", int(q_s4.dim_cb), "Cyclic CB:", int(q_cyc.dim_cb))
```

```text
Parent CB: 14 Cyclic CB: 8
```

---

<a id="mqtools.quiver_extend"></a>
### 4.15 `quiver_extend`

```python
mqtools.quiver_extend(
    quiver: Quiver | str,
    peak_node: int | None = None,
    *,
    split_legs: Sequence[int] | None = None,
    split_loops: int = 0,
) -> Quiver
```

`quiver_extend` splits a central $\mathrm{U}(k)$ hub (`peak_node`) into a $\mathrm{U}(k) - \mathrm{U}(k)$ bifundamental bond ($\mathcal{M}_C(Q_{\text{ext}}) = \mathcal{M}_C(Q) \times \mathbb{H}^k$, shifting $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = +k$, as in $11 \to 14$ on $E_6^{(1)}$ at $k = 3$), separating legs that share a common hub prior to cyclic polymerization.

```python
import mqtools as mq

q_ext = mq.quiver_extend(mq.affine_dynkin_quiver("E6"))
print("Nodes:", q_ext.n, "Extended dim_CB:", int(q_ext.dim_cb))
```

```text
Nodes: 8 Extended dim_CB: 14
```

---

<a id="mqtools.fuse_quivers"></a>
### 4.16 `fuse_quivers`

```python
mqtools.fuse_quivers(
    q1: Quiver | str,
    q2: Quiver | str,
    flavor_node_1: int,
    flavor_node_2: int,
) -> Quiver
```

`fuse_quivers` identifies two compatible flavor vertices `flavor_node_1` on `q1` and `flavor_node_2` on `q2` and gauges their shared flavor group $[G] \to (G)$, forming the Higgs-branch hyperkähler quotient $(\mathcal{M}_H(Q_1) \times \mathcal{M}_H(Q_2)) /\!\!/\!\!/ G$.

```python
import mqtools as mq

q_f = mq.fuse_quivers("1-[2]", "1-[2]", 1, 1)
print([str(nd) for nd in q_f.nodes], "dim_CB:", int(q_f.dim_cb))
```

```text
['U(1)', 'U(2)', 'U(1)'] dim_CB: 3
```

---

<a id="mqtools.brane_lock_cones"></a>
### 4.17 `brane_lock_cones`

```python
mqtools.brane_lock_cones(
    quiver: Quiver | str,
    lock_sets: Sequence[Sequence[int]] | None = None,
) -> QuiverUnion
```

`brane_lock_cones` decomposes the Higgs branch of a linear $\mathrm{U}/\mathrm{SU}$ quiver into its irreducible cones by NS5-brane locking in the Type IIB Hanany--Witten setup ([arXiv:2111.04745](https://arxiv.org/abs/2111.04745)), returning a [`QuiverUnion`](core.md#mqtools.QuiverUnion) of magnetic quivers (together with their intersections) on which any decoupled hypermultiplets populate `free_twisted_hypers` and inherit `free_twisted_hypers_quotient` with `free_hypers = 0`.

```python
import mqtools as mq

q_lin = mq.Quiver.linear(["SU(2)", "SU(2)"], flavors={0: 2, 1: 2})
qu = mq.brane_lock_cones(q_lin)
print(type(qu).__name__, "cones:", qu.n_cones, "dim_CB:", qu.dim_cb)
```

```text
QuiverUnion cones: 1 dim_CB: 6
```

---

<a id="mqtools.coulomb_orbifold_quiver"></a>
### 4.18 `coulomb_orbifold_quiver`

```python
mqtools.coulomb_orbifold_quiver(
    quiver: Quiver | str,
    quotient_order: int,
    *,
    cycle_nodes: Sequence[int] | None = None,
) -> Quiver
```

For a cyclic group $\mathbb{Z}_q$ (`quotient_order = q`) acting on a subset `cycle_nodes` of $\mathrm{U}(1)$ gauge vertices, `coulomb_orbifold_quiver` multiplies internal and flavor bonds by $q$ while rescaling directed lace factors into adjacent gauge nodes as $q_u \mapsto q\,q_u$, even when the graph has no cycle or contains $\mathrm{SU}(N)$ nodes.

```python
import mqtools as mq

q_orb = mq.coulomb_orbifold_quiver(mq.affine_dynkin_quiver("A3"), 2)
print("Nodes:", q_orb.n, "dim_CB:", int(q_orb.dim_cb), "edges:", q_orb.edges)
```

```text
Nodes: 4 dim_CB: 3 edges: [(0, 1, 2), (0, 3, (1, 2, 1)), (1, 2, (1, 2, 1)), (2, 3, 1)]
```
