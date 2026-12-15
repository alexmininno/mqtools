# Reference: Quiver Subtractions, Deformations & Quotients

In this reference page, we document the classes and top-level routines that compute magnetic-quiver subtractions and deformations in `mqtools`. Let us distinguish the three physical operations first. Affine Kraft--Procesi subtractions isolate minimal nilpotent slices on the Coulomb branch $\mathcal{M}_C(\mathsf{Q})$ while restoring every local gauge-node excess through an extra rebalancing node, whereas hyperkähler quotient subtractions implement continuous flavor quotients $\mathcal{M}_C(\mathsf{Q}) /\!\!/\!\!/ G$ along balanced external tails of the graph. We also analyze Fayet--Iliopoulos (FI) flows on unitary magnetic quivers. Since generic FI parameters higgs bifundamental hypermultiplets along connecting chains without altering the quaternionic dimension of the Higgs branch $\mathcal{M}_H(\mathsf{Q})$, every admissible scaled Dynkin or multi-node FI transition satisfies the conservation law $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$. Here, connected induced subgraphs provide the combinatorial starting point. We pair the stateful deformer classes (which store the prepared parent graph and its rebalancing convention) with functional entry points that collect candidate slice matches and return the resulting infrared quivers. For physical derivations and worked examples, see the [Quiver Subtractions & FI Deformations guide](../guides/12_quiver_subtractions.md) together with [Quiver Class](quiver.md#mqtools.Quiver) and [Hasse & Deformation Diagrams](diagrams.md).

---

## 1. Subquiver Enumeration & Match Classes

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

`SubQuiver` represents an induced subquiver $\mathsf{Q}_{\text{sub}} \subset \mathsf{Q}$ that inherits all balance criteria and Hilbert-series routines from [`Quiver`](quiver.md#mqtools.Quiver) so that every local calculation acts on the sliced subgraph itself. In particular, detached parent vertices do not contribute to the induced balance status.

The class, however, still tracks how $\mathsf{Q}_{\text{sub}}$ sits inside the parent quiver $\mathsf{Q}$ through `.quiver` and `.node_indices`, while bidirectional vertex maps translate between parent node labels and zero-based local indices. Here, `.mapping` stores any template bijection. Using `.get_quiver(ranks=None)`, we obtain a standalone `Quiver` copy whose gauge ranks are either kept at their parent values or replaced by uniform integers.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver $\mathsf{Q}$.
- **`node_indices`** (`list[int]`): Parent node indices defining the induced subgraph.
- **`graph`** (`networkx.Graph | None`, default `None`): Pre-sliced induced NetworkX subgraph (`quiver.graph.subgraph(node_indices).copy()` when `None`).
- **`mapping`** (`dict[int, int] | None`, default `None`): Node bijection `{parent_node_idx: template_node_idx}` recorded during template matching, or `None`.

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

`SubQuiverIterator` runs a breadth-first search over connected induced [`SubQuiver`](#mqtools.SubQuiver) subgraphs of `quiver` with vertex count $k \in [\text{min\_nodes}, \text{max\_nodes}]$, following both ordinary two-node edges and multi-node hyperedges so that candidate slices appear in non-decreasing size order. We can query total counts through `.count()`.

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

In particular, `subquivers` enumerates induced [`SubQuiver`](#mqtools.SubQuiver) subgraphs of a parent magnetic quiver either at one fixed vertex count $k$ (including disconnected vertex subsets whenever `connected=False`) or over an interval of connected subgraph sizes bounded by `min_nodes` and `max_nodes`. Connected subsets are returned by default.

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

`SubtractionMatch` records an elementary slice transition as a `tuple` subclass. Positional unpacking returns `(name, subquiver, template)` in the case of Coulomb subtractions and flavor quotients, whereas [`QuiverDeformer`](#mqtools.QuiverDeformer) appends the integer rank multiplier and the deformed infrared quiver to form a five-element tuple.

Here, `.nodes` and `.mapping` record the parent embedding. Once `.apply()` constructs the rebalanced child quiver (or reads a precomputed deformation result from memory), the match reports the Coulomb- and Higgs-branch dimension drops through the properties `.delta_cb` and `.delta_hb`. We can also render highlighted parent-and-child quiver diagrams. Both the Matplotlib plotter and the LaTeX TikZ exporter color the subtracted slice separately from junction and rebalancing gauge nodes, so that multi-step Hasse chains remain clear at each branching point.

##### Parameters

- **`items`** (`tuple | list`): Positional match entries `(name, subquiver, template[, multiplier, result])`.
- **`mode`** (`str`, default `"subtract"`): Transition type (`"subtract"`, `"deform"`, or `"quotient"`).
- **`deformer`** (`BaseDeformer | None`, default `None`): Originating [`BaseDeformer`](#mqtools.BaseDeformer) object used by `.apply()`.
- **`multiplicity`** (`int | None`, default `None`): Rank multiplier $m \ge 1$ multiplying `template`.
- **`result`** (`Quiver | None`, default `None`): Child [`Quiver`](quiver.md#mqtools.Quiver), if already computed.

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

`SubtractionMatchList` collects [`SubtractionMatch`](#mqtools.SubtractionMatch) records in an ordered `list` subclass. It supports slice-name lookup and batch child generation (returning all infrared quivers in sequence) together with `.filter(name=None, mode=None)` and `.summary()` when one compares competing transitions on a parent quiver.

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

`BaseDeformer` stores the prepared parent graph and excess-restoration state shared by [`QuiverSubtraction`](#mqtools.QuiverSubtraction) and [`QuiverDeformer`](#mqtools.QuiverDeformer) as well as the hyperkähler quotient classes documented below. Here, `rebalancing_mode` fixes the gauge family assigned to inserted rebalancing nodes.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver $\mathsf{Q}$.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing node convention (`"unitary"` inserts $\mathrm{U}(m)$ gauge nodes on unitary quivers and switches to $\mathrm{USp}(2)$ on orthosymplectic quivers).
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

Let us recall how `QuiverSubtraction` implements elementary Kraft--Procesi transitions on the Coulomb branch by isolating minimal affine Dynkin subquivers $\tilde{\mathsf{Q}}_{\mathfrak{g}^{(1)}} \subset \mathsf{Q}$ inside an unframed parent graph. Under an affine $\mathfrak{g}^{(1)}$ subtraction, the quaternionic dimension of the Coulomb branch drops by that of the minimal nilpotent orbit of $\mathfrak{g}$, i.e.,

$$
\Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim_{\mathbb{H}}\overline{\mathcal{O}}_{\min}(\mathfrak{g}) = h^\vee(\mathfrak{g}) - 1\,.
$$

Here, $h^\vee(\mathfrak{g})$ denotes the dual Coxeter number. Subtracting the affine Kac marks from the matched parent vertices shifts local hypermultiplet counts, so we must attach an extra rebalancing gauge node to the residual graph in order to preserve every surviving node excess $e_i = N_{f,i} - 2N_{c,i}$. On unitary quivers this rebalancing node is $\mathrm{U}(1)$, whereas on orthosymplectic quivers it is $C_1 \cong \mathrm{USp}(2)$. Two-node Kleinian slices $A_{k-1}$ appear when `include_kleinian=True`. We find admissible embeddings with `.find_subtractions()` and construct the rebalanced child quiver through `.apply_subtraction()`, while transitions that start from or lead to negative-balance quivers are rejected by default before rebalancing completes. That safeguard can, however, be lifted for exploratory scans.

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

`QuiverDeformer` computes scaled finite and affine Dynkin deformations with $\mathrm{U}(m)$ rebalancing on unitary $3\text{d}\ \mathcal{N}=4$ magnetic quivers, and it integrates multi-node Fayet--Iliopoulos flows along connecting paths of the graph when mass-dual parameters are turned on. Every accepted move preserves the Higgs branch ($\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$). Unitary excess divisibility is checked at each step.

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

Let us consider turning on generic Fayet--Iliopoulos parameters $\zeta_i$ on a subset $I_{\mathrm{FI}}$ of two or more unitary gauge nodes subject to the overall $\mathrm{U}(1)$ decoupling constraint

$$
\sum_{i \in I_{\mathrm{FI}}} N_i\,\zeta_i = 0\,,
$$

where $N_i$ denotes the unitary rank at node $i$. Non-zero $\zeta_i$ shift the real $D$-term and complex $F$-term moment-map equations, forcing bifundamental hypermultiplets along connecting paths in the parent quiver to acquire vacuum expectation values that partially higgs the product gauge group. Subtracting a higgsed chain of uniform effective rank $m$ requires attaching a $\mathrm{U}(m)$ rebalancing node to absorb the residual flavor excess. Distinct pairings of $\zeta_i$ subsums can give different infrared fixed points. Specifically, `deform_fi` returns one representative infrared quiver by default, whereas `deform_fi_branches` (or setting `return_all=True`) enumerates every non-isomorphic extremal branch that satisfies the Higgs-branch dimension check $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$.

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

`BaseQuotientSubtraction` implements the combinatorial rules governing hyperkähler quotient subtractions $\mathcal{M}_C(\mathsf{Q}) /\!\!/\!\!/ G$ along balanced external tails of a magnetic quiver. Let us summarize the three quotient rules. Under the External Leg Rule, a quotient template must align with a balanced chain starting at a degree-one leaf vertex of `quiver` rather than an interior loop of the graph. Whenever the inner end of that matched chain meets a trivalent or higher-degree junction vertex, the Junction Rule tracks all inequivalent rebalancing attachments onto adjacent branches. In multi-cone intersections, moreover, the Union Rule combines the resulting cones into a disjoint-union quiver unless separate branch components are requested through `return_all=True`. We enumerate candidate leg embeddings with `.find_subtractions()`. Because `_rebalance` is left abstract on this base class, actual quotient subtractions run through one of the concrete unitary or orthosymplectic subclasses documented right below.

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

For unitary magnetic quivers, `UnitaryQuotientSubtraction` subclasses [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) to compute $\mathrm{SU}(n)$ hyperkähler quotients by subtracting the symmetric staircase chain $\mathrm{U}(1) - \mathrm{U}(2) - \dots - \mathrm{U}(n) - \dots - \mathrm{U}(1)$ along one or two external legs meeting at a junction. Notice that each quotient lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ by $\dim\mathfrak{su}(n) = n^2 - 1$.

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

`ClassicalQuotientSubtraction` subclasses [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) to compute $\mathrm{SO}(m)$ or $\mathrm{USp}(2n)$ hyperkähler quotients along balanced unitary external tails $\mathrm{U}(1) - \mathrm{U}(2) - \dots - \mathrm{U}(k)$, introducing non-simply-laced $C$- or $D$-type boundary edges near the junction according to `subtraction_type`. Both families preserve unitary balance away from the junction.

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

On orthosymplectic magnetic quivers, `OrthosymplecticQuotientSubtraction` subclasses [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) to gauge continuous flavor symmetries along balanced alternating $\mathrm{SO}/\mathrm{USp}$ external tails, where built-in leg templates cover $\mathrm{SU}(2)$ and $\mathrm{SU}(3)$ quotients together with $G_2$ and $\mathrm{SO}(7)$. Note that alternating orthosymplectic node types remain intact after rebalancing.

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

`available_subtractions` returns all admissible affine Kraft--Procesi Coulomb-branch subtractions on `quiver` as a [`SubtractionMatchList`](#mqtools.SubtractionMatchList).

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) (framed unitary quivers are unframed first by the Crawley--Boevey rule) or linear quiver string.
- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank of affine templates (`max(10, quiver.n)` when `None`).
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan family or slice name to match (such as `"A"`, `"E"`, or `"E6^(1)"`), or `None` for all families.
- **`keep_connected`** (`bool`, default `False`): If `True`, keeps only transitions whose residual quiver is connected.
- **`templates`** (`Any`, default `None`): User-provided template `Quiver` or list of `(name, Quiver)` pairs, or `None`.
- **`include_kleinian`** (`bool`, default `False`): If `True`, includes two-node multi-edge Kleinian slices $A_{k-1}$ ($\mathrm{U}(1) \stackrel{k}{=}\!=\!=\! \mathrm{U}(1)$ for $k \ge 3$).
- **`allow_bad_quivers`** (`bool`, default `False`): If `False`, rejects transitions starting from or producing `"Bad"` quivers.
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

`subtract_quiver` performs a single affine Kraft--Procesi subtraction on `quiver` and returns the rebalanced child [`Quiver`](quiver.md#mqtools.Quiver), or lists all `(slice_name, child_quiver)` pairs when `target=None`.

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) (framed unitary quivers are unframed by the Crawley--Boevey rule) or linear quiver string.
- **`target`** (`str | int | Quiver | SubtractionMatch | dict | None`, default `None`): Slice name (such as `"A3^(1)"` or `"E6"`), match index, template `Quiver`, mapping `dict`, or `SubtractionMatch`.
- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank of affine templates.
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan family restriction when `target` is `None`.
- **`keep_connected`** (`bool`, default `False`): If `True`, keeps only connected child quivers.
- **`template`** (`Quiver | None`, default `None`): Template quiver used when `target` is a node mapping or `SubQuiver`.
- **`mapping`** (`dict[int, int] | None`, default `None`): Node bijection `{q_idx: t_idx}` used when `target` is a template `Quiver`.
- **`templates`** (`Any`, default `None`): User-provided template list when `target` is `None`.
- **`include_kleinian`** (`bool`, default `False`): If `True`, includes two-node multi-edge Kleinian slices $A_{k-1}$.
- **`allow_bad_quivers`** (`bool`, default `False`): If `True`, allows `"Bad"` parent or child quivers.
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

`available_deformations` finds all scaled finite and affine Dynkin deformations of `quiver` that preserve the Higgs branch dimension ($\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$ when `check_hb=True`).

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`multiplicity`** (`int | None`, default `None`): Fixed rank multiplier $m \ge 1$; when `None`, scans all admissible multipliers $m$.
- **`rank_limit`** (`int | None`, default `None`): Maximum Dynkin template rank (`max(10, quiver.n)` when `None`).
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan family or slice label filter (`None` checks all families).
- **`keep_connected`** (`bool`, default `False`): Discards transitions that split the residual quiver into disconnected components after rebalancing.
- **`include_affine`** (`bool`, default `True`): Includes scaled affine Dynkin templates in addition to finite FI slices during the subgraph search.
- **`check_hb`** (`bool`, default `True`): Enforces $\dim_{\mathbb{H}}\mathcal{M}_H(\mathsf{Q}') = \dim_{\mathbb{H}}\mathcal{M}_H(\mathsf{Q})$.
- **`templates`** (`Any`, default `None`): Custom template `Quiver` or list of `(name, Quiver)` pairs overriding the built-in Dynkin catalog when supplied.
- **`fi_only`** (`bool`, default `False`): Restricts built-in candidates to finite non-good FI slices.
- **`freeze_rebalancing`** (`bool`, default `False`): Prevents nodes flagged with `is_rebalancing=True` from participating in further slice subtractions during iterated deformation chains.
- **`allow_bad_quivers`** (`bool`, default `False`): Permits `"Bad"` parent quivers.
- **`allow_bad_leaves`** (`bool`, default `False`): Keeps infrared child quivers whose balance status becomes `"Bad"` after rebalancing, which are otherwise discarded whenever `check_hb=True`.
- **`unit_ranks`** (`bool | str`, default `False`): Finite non-$A$ Dynkin rank convention (`False` for dual Kac comarks, `True` for unit ranks, `"both"` for their union).
- **`warn`** (`bool`, default `True`): If `True`, issues [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices.

##### Returns

- **[`SubtractionMatchList`](#mqtools.SubtractionMatchList)**: Five-tuple deformation matches `(name, subquiver, template, multiplicity, result)`.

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

`deform_quiver` applies a scaled Dynkin deformation or a multi-node Fayet--Iliopoulos flow (`fi_nodes`) to `quiver`; when both `target` and `fi_nodes` are `None`, it returns all `(algebra_name, multiplicity, deformed_quiver)` triples.

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`target`** (`str | int | Quiver | SubtractionMatch | dict | None`, default `None`): Deformation slice name (such as `"A3"` or `"D4^(1)"`), match index, template `Quiver`, node mapping, or `SubtractionMatch`.
- **`multiplicity`** (`int | None`, default `None`): Fixed rank multiplier $m \ge 1$, or `None`.
- **`rank_limit`**, **`algebra`**, **`keep_connected`**, **`include_affine`**, **`check_hb`**, **`templates`**, **`fi_only`**, **`freeze_rebalancing`**, **`allow_bad_quivers`**, **`allow_bad_leaves`**, **`unit_ranks`**: Same search and consistency options as [`available_deformations`](#mqtools.available_deformations).
- **`template`** (`Quiver | None`, default `None`): Template quiver used when `target` is a mapping `dict` or `SubQuiver`.
- **`mapping`** (`dict[int, int] | None`, default `None`): Node bijection `{q_idx: t_idx}` used when `target` is a template `Quiver`.
- **`fi_nodes`** (`Sequence[int] | Mapping[int, int] | None`, default `None`): Two or more active unitary gauge node indices, or a `{node_idx: zeta_i}` dictionary satisfying $\sum_i N_i \zeta_i = 0$.
- **`return_all`** (`bool`, default `False`): When `fi_nodes` is given, returns `list[Quiver]` containing all non-isomorphic extremal FI branches.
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

`available_quotients` finds all admissible hyperkähler quotient subtractions on `quiver`, routing orthosymplectic quivers to [`OrthosymplecticQuotientSubtraction`](#mqtools.OrthosymplecticQuotientSubtraction) and unitary quivers to [`UnitaryQuotientSubtraction`](#mqtools.UnitaryQuotientSubtraction) together with [`ClassicalQuotientSubtraction`](#mqtools.ClassicalQuotientSubtraction).

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`templates`** (`Any`, default `None`): Quotient group label (`"SU(2)"`, `"SO(3)"`, `"USp(2)"`), list of labels, template `Quiver`, or `(name, Quiver)` pairs, or `None`.
- **`rank_limit`** (`int`, default `10`): Maximum template rank when `templates` is `None`.
- **`keep_connected`** (`bool`, default `False`): If `True`, keeps only connected quotient results.
- **`algebra`** (`str | list[str] | None`, default `None`): Quotient family restriction (`"SU"`, `"SO"`, `"USp"`, or a list thereof), or `None`.
- **`warn`** (`bool`, default `True`): If `True`, issues [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices.

##### Returns

- **[`SubtractionMatchList`](#mqtools.SubtractionMatchList)**: Admissible hyperkähler quotient matches.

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

`quotient_subtract` computes a hyperkähler quotient subtraction $\mathcal{M}_C(\mathsf{Q}) /\!\!/\!\!/ G$ along an external leg of `quiver`, combining multi-cone junction intersections into a single disjoint-union [`Quiver`](quiver.md#mqtools.Quiver) unless `return_all=True` requests the list of individual branch cones. All built-in unitary and orthosymplectic templates are supported.

##### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`templates`** (`Any`, default `None`): Quotient group name (such as `"SU(2)"` or `"SO(3)"`), match index, `SubtractionMatch`, template `Quiver`, or `(name, Quiver)` list.
- **`rank_limit`** (`int`, default `10`): Maximum template rank when `templates` and `target` are `None`.
- **`keep_connected`** (`bool`, default `False`): If `True`, keeps only connected child quivers.
- **`target`** (`Any`, default `None`): Single-step target selector when `templates` gives a user-defined template list.
- **`algebra`** (`str | list[str] | None`, default `None`): Quotient family restriction (`"SU"`, `"SO"`, `"USp"`), or `None`.
- **`mapping`** (`dict[int, int] | None`, default `None`): Node bijection used when subtracting a standalone template `Quiver`.
- **`return_all`** (`bool`, default `False`): For a single target, returns `list[Quiver]` of individual branch cones instead of combining them into a disjoint union.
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
