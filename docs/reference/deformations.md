# API Reference: Quiver Subtractions, Deformations & Quotients

This reference documents connected induced subquiver enumeration, affine Kraft--Procesi quiver subtraction, Higgs-branch-preserving scaled Dynkin and Fayet--Iliopoulos (FI) deformations, and unitary, classical, and orthosymplectic hyperkähler quotient subtractions. For algorithmic derivations and step-by-step workflows, see [12. Quiver Subtractions, FI Deformations & Quotients](../guides/12_quiver_subtractions.md), [Quiver Facade](quiver.md#mqtools.Quiver), and [Hasse & Deformation Diagrams](diagrams.md).

---

## 1. Subquiver Enumeration & Match Containers

<a id="mqtools.SubQuiver"></a>
### `SubQuiver`

```python
class mqtools.SubQuiver(
    quiver: Quiver,
    node_indices: list[int],
    graph: Graph | None = None,
    mapping: dict[int, int] | None = None,
) -> None
```

Induced subquiver $\mathsf{Q}_{\text{sub}} \subset \mathsf{Q}$ subclassing [`Quiver`](quiver.md#mqtools.Quiver), so balance classification (`status`), branch dimensions (`dim_cb`, `dim_hb`), Hilbert series evaluation, and plotting operate on the subgraph while `.quiver` (alias `.parent_quiver`), `.node_indices`, `.subgraph`, `.parent_to_local`, `.local_to_parent`, and optional `.mapping` record the embedding into the parent quiver. Calling `.get_quiver(ranks=None)` extracts an independent `Quiver` with preserved or overridden node ranks.

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver $\mathsf{Q}$.
- **`node_indices`** (`list[int]`): Parent node indices spanning the induced subgraph.
- **`graph`** (`networkx.Graph | None`, default `None`): Optional pre-sliced induced NetworkX subgraph (`quiver.graph.subgraph(node_indices).copy()` when `None`).
- **`mapping`** (`dict[int, int] | None`, default `None`): Optional node bijection `{parent_node_idx: template_node_idx}` attached during template matching.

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
### `SubQuiverIterator`

```python
class mqtools.SubQuiverIterator(
    quiver: Quiver,
    min_nodes: int = 2,
    max_nodes: int | None = None,
)
```

Breadth-first iterator generating all connected induced [`SubQuiver`](#mqtools.SubQuiver) subgraphs of `quiver` with vertex count $k \in [\text{min\_nodes}, \text{max\_nodes}]$ in non-decreasing size order, respecting both standard 2-node edges and multi-node `hyperedges`.

Key methods include `len(it)` / `.count()`, `.to_list()`, `.get_all_connected_subquivers()`, `.get_subquivers_of_size(k, connected=True)`, and integer or slice indexing `it[i]`.

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver.
- **`min_nodes`** (`int`, default `2`): Minimum vertex count of yielded subquivers (clamped to $\ge 1$).
- **`max_nodes`** (`int | None`, default `None`): Maximum vertex count (`quiver.n` when `None`).

#### Raises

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
### `subquivers`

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

Enumerate induced [`SubQuiver`](#mqtools.SubQuiver) subgraphs of `quiver`, either at a fixed vertex cardinality `k` (connected or disconnected) or over a connected size interval `[min_nodes, max_nodes]`.

#### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or concise linear quiver string.
- **`k`** (`int | None`, default `None`): Exact vertex count filter; when `None`, enumerates sizes in `[min_nodes, max_nodes]`.
- **`connected`** (`bool`, default `True`): If `True`, retain connected induced subgraphs; if `False` with integer `k`, include disconnected $k$-vertex subsets.
- **`min_nodes`** (`int`, default `1`): Lower vertex bound when `k` is `None`.
- **`max_nodes`** (`int | None`, default `None`): Upper vertex bound when `k` is `None` (`quiver.n` by default).

#### Returns

- **`list[SubQuiver]`**: Materialized list of induced [`SubQuiver`](#mqtools.SubQuiver) instances.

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
### `SubtractionMatch`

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

Hybrid `tuple` subclass representing an elementary quiver subtraction, FI deformation, or hyperkähler quotient match. Unpacks positionally as `(name, subquiver, template)` on subtraction and quotient engines, and as `(name, subquiver, template, multiplier, result)` on [`QuiverDeformer`](#mqtools.QuiverDeformer).

Key properties and methods include `.name` (alias `.transition`), `.mode`, `.multiplicity` (alias `.multiplier`), `.nodes`, `.mapping`, `.mappings`, `.subquiver`, `.subquivers`, `.template`, `.result` (alias `.quiver`), `.delta_cb`, `.delta_hb`, `.apply(**kwargs)`, `.branches(**kwargs)`, `.color_maps(active_color="red!65", junction_color="green!50", rebalancing_color="orange!65")`, `.plot(active_color="red!65", junction_color="green!50", rebalancing_color="orange!65", **kwargs)`, `.to_tikz(which="both", active_color="red!65", junction_color="green!50", rebalancing_color="orange!65", **kwargs)`, and `.summary()`.

#### Parameters

- **`items`** (`tuple | list`): Positional match elements `(name, subquiver, template[, multiplier, result])`.
- **`mode`** (`str`, default `"subtract"`): Transition channel (`"subtract"`, `"deform"`, or `"quotient"`).
- **`deformer`** (`BaseDeformer | None`, default `None`): Originating deformation engine used by `.apply()`.
- **`multiplicity`** (`int | None`, default `None`): Rank multiplier $m \ge 1$ applied to `template`.
- **`result`** (`Quiver | None`, default `None`): Pre-evaluated daughter [`Quiver`](quiver.md#mqtools.Quiver), if already computed.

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
### `SubtractionMatchList`

```python
class mqtools.SubtractionMatchList(iterable=())
```

Ordered `list` subclass holding [`SubtractionMatch`](#mqtools.SubtractionMatch) instances returned by `find_subtractions`, [`available_subtractions`](#mqtools.available_subtractions), [`available_deformations`](#mqtools.available_deformations), and [`available_quotients`](#mqtools.available_quotients).

Key properties and methods include `.names` (alias `.transitions`), `.results` (alias `.quivers`), `.by_name` (alias `.by_transition`), `.filter(name=None, mode=None)`, `.apply_all(**kwargs)`, and `.summary()`.

#### Parameters

- **`iterable`** (`Iterable[SubtractionMatch]`, default `()`): Sequence of `SubtractionMatch` entries.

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

## 2. Deformer, Subtraction & Quotient Engine Classes

<a id="mqtools.BaseDeformer"></a>
### `BaseDeformer`

```python
class mqtools.BaseDeformer(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

Abstract base engine shared by [`QuiverSubtraction`](#mqtools.QuiverSubtraction), [`QuiverDeformer`](#mqtools.QuiverDeformer), and [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction), storing the prepared parent quiver, rebalancing group convention, external-leg topological walkers, and excess-restoration helpers.

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver $\mathsf{Q}$.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing node convention (`"unitary"` inserts $\mathrm{U}(m)$ gauge nodes on unitary quivers and auto-switches to $\mathrm{USp}(2)$ on orthosymplectic quivers).
- **`warn`** (`bool`, default `True`): Whether to emit [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) diagnostics during rebalancing.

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
### `QuiverSubtraction`

```python
class mqtools.QuiverSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

Kraft--Procesi Coulomb-branch quiver subtraction engine identifying minimal affine Dynkin subquivers $\tilde{\mathsf{Q}}_{\mathfrak{g}^{(1)}} \subset \mathsf{Q}$ (plus optional two-node multi-edge Kleinian slices $A_{k-1}$), subtracting node ranks rank-by-rank, and attaching a rebalancing gauge node ($\mathrm{U}(1)$ on unitary quivers, $C_1 \cong \mathrm{USp}(2)$ on orthosymplectic quivers) so gauge-node excesses $e_i = N_{f,i} - 2N_{c,i}$ are preserved. Under an affine $\mathfrak{g}^{(1)}$ subtraction, the Coulomb branch quaternionic dimension drops by the minimal nilpotent orbit dimension of $\mathfrak{g}$,

$$
\Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim_{\mathbb{H}}\overline{\mathcal{O}}_{\min}(\mathfrak{g}) = h^\vee(\mathfrak{g}) - 1\,.
$$

Exposes `.find_subtractions(rank_limit=None, algebra=None, keep_connected=False, templates=None, include_kleinian=False, allow_bad_quivers=False)` and `.apply_subtraction(subquiver, template=None, mapping=None, ...)`.

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Unframed parent magnetic quiver.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing node convention.
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic warnings.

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
### `QuiverDeformer`

```python
class mqtools.QuiverDeformer(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

Engine for Higgs-branch-preserving ($\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$) scaled finite/affine Dynkin quiver deformations with $\mathrm{U}(m)$ rebalancing and multi-node Fayet--Iliopoulos (FI) flows on unitary 3d $\mathcal{N}=4$ magnetic quivers.

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing convention (`"unitary"` inserts $\mathrm{U}(m)$ gauge nodes).
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic warnings on non-divisible excess differences.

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

#### Fayet--Iliopoulos Flows via `deform_fi` & `deform_fi_branches`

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

Turn on generic Fayet--Iliopoulos parameters $\zeta_i$ on two or more unitary gauge nodes satisfying the overall $\mathrm{U}(1)$ decoupling constraint

$$
\sum_{i \in I_{\mathrm{FI}}} N_i\,\zeta_i = 0\,,
$$

and compute either a canonical IR fixed-point quiver (`deform_fi` with `return_all=False`) or all non-isomorphic extremal IR branches (`deform_fi_branches` / `return_all=True`).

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
### `BaseQuotientSubtraction`

```python
class mqtools.BaseQuotientSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

Abstract base engine implementing the External Leg Rule, Junction Rule, and Union Rule for hyperkähler quotient subtractions $\mathcal{M}_C(\mathsf{Q}) /\!\!/\!\!/ G$ along external legs of `quiver`. Exposes `.find_subtractions(templates=None, keep_connected=False, rank_limit=10, algebra=None)`, `.apply_branches(...)`, and `.apply_subtraction(..., return_all=False)`; note that `_rebalance` is an abstract hook on `BaseQuotientSubtraction`, so `.apply()` / `.apply_subtraction()` must be invoked through concrete subclasses ([`UnitaryQuotientSubtraction`](#mqtools.UnitaryQuotientSubtraction), [`ClassicalQuotientSubtraction`](#mqtools.ClassicalQuotientSubtraction), or [`OrthosymplecticQuotientSubtraction`](#mqtools.OrthosymplecticQuotientSubtraction)).

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent magnetic quiver.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing mode.
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic warnings.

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
### `UnitaryQuotientSubtraction`

```python
class mqtools.UnitaryQuotientSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

Subclass of [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) implementing $\mathrm{SU}(n)$ hyperkähler quotient quiver subtraction on unitary magnetic quivers using the symmetric staircase template $\mathrm{U}(1) - \mathrm{U}(2) - \dots - \mathrm{U}(n) - \dots - \mathrm{U}(1)$, reducing $\dim_{\mathbb{H}}\mathcal{M}_C$ by $\dim\mathfrak{su}(n) = n^2 - 1$.

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent unitary magnetic quiver.
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing mode.
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic warnings.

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
### `ClassicalQuotientSubtraction`

```python
class mqtools.ClassicalQuotientSubtraction(
    quiver: Quiver,
    target_graph_type: str | None = None,
    subtraction_type: str = "SO",
)
```

Subclass of [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) implementing $\mathrm{SO}(m)$ and $\mathrm{USp}(2n)$ hyperkähler quotient subtractions along balanced unitary external tails $\mathrm{U}(1) - \mathrm{U}(2) - \dots - \mathrm{U}(k)$.

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent unitary magnetic quiver.
- **`target_graph_type`** (`str | None`, default `None`): Optional output graph type override (`None` defaults to `"D"` when `subtraction_type == "USp"` and `"C"` when `subtraction_type == "SO"`).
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
### `OrthosymplecticQuotientSubtraction`

```python
class mqtools.OrthosymplecticQuotientSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

Subclass of [`BaseQuotientSubtraction`](#mqtools.BaseQuotientSubtraction) implementing hyperkähler quotient quiver subtractions ($\mathrm{SU}(2)$, $\mathrm{SU}(3)$, $G_2$, $\mathrm{SO}(7)$) along balanced alternating $\mathrm{SO}/\mathrm{USp}$ external legs of orthosymplectic magnetic quivers.

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Parent orthosymplectic magnetic quiver (`graph_type == "OS"`).
- **`rebalancing_mode`** (`str`, default `"unitary"`): Rebalancing mode.
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic warnings.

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

## 3. Top-Level Functional Dispatchers

<a id="mqtools.available_subtractions"></a>
### `available_subtractions`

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

Return all valid affine Kraft--Procesi Coulomb-branch subtractions on `quiver` as a [`SubtractionMatchList`](#mqtools.SubtractionMatchList).

#### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) (framed unitary quivers are unframed automatically via Crawley--Boevey) or linear quiver string.
- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank of affine templates (`max(10, quiver.n)` when `None`).
- **`algebra`** (`str | list[str] | None`, default `None`): Optional Cartan family or slice filter (such as `"A"`, `"E"`, or `"E6^(1)"`).
- **`keep_connected`** (`bool`, default `False`): If `True`, retain only transitions whose residual quiver is connected.
- **`templates`** (`Any`, default `None`): Optional custom template `Quiver` or list of `(name, Quiver)` pairs.
- **`include_kleinian`** (`bool`, default `False`): If `True`, include two-node multi-edge Kleinian slices $A_{k-1}$ ($\mathrm{U}(1) \stackrel{k}{=}\!=\!=\! \mathrm{U}(1)$ for $k \ge 3$).
- **`allow_bad_quivers`** (`bool`, default `False`): If `False`, reject transitions on or into `"Bad"` quivers.
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices.

#### Returns

- **[`SubtractionMatchList`](#mqtools.SubtractionMatchList)**: Valid affine Kraft--Procesi transitions.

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
### `subtract_quiver`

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

Execute a single targeted affine Kraft--Procesi subtraction on `quiver` (returning the rebalanced daughter [`Quiver`](quiver.md#mqtools.Quiver)), or enumerate all `(slice_name, child_quiver)` pairs when `target=None`.

#### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) (framed unitary quivers are unframed via Crawley--Boevey) or linear quiver string.
- **`target`** (`str | int | Quiver | SubtractionMatch | dict | None`, default `None`): Slice name (such as `"A3^(1)"` or `"E6"`), match index, template `Quiver`, mapping `dict`, or `SubtractionMatch`.
- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank of affine templates.
- **`algebra`** (`str | list[str] | None`, default `None`): Optional Cartan family filter when `target` is `None`.
- **`keep_connected`** (`bool`, default `False`): If `True`, retain only connected daughter quivers.
- **`template`** (`Quiver | None`, default `None`): Explicit template quiver when `target` is a node mapping or `SubQuiver`.
- **`mapping`** (`dict[int, int] | None`, default `None`): Explicit node bijection `{q_idx: t_idx}` when `target` is a template `Quiver`.
- **`templates`** (`Any`, default `None`): Custom template catalog when `target` is `None`.
- **`include_kleinian`** (`bool`, default `False`): Whether to include two-node multi-edge Kleinian slices $A_{k-1}$.
- **`allow_bad_quivers`** (`bool`, default `False`): Whether to permit `"Bad"` parent or daughter quivers.
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic warnings.

#### Returns

- **`Quiver | list[tuple[str, Quiver]]`**: Rebalanced daughter `Quiver` when `target` is specified, or list of `(slice_name, child_quiver)` pairs when `target` is `None`.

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
### `available_deformations`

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

Enumerate all valid Higgs-branch-preserving ($\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$ when `check_hb=True`) scaled finite and affine Dynkin deformations on `quiver`.

#### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`multiplicity`** (`int | None`, default `None`): Fixed rank multiplier $m \ge 1$ (`None` sweeps all admissible $m$).
- **`rank_limit`** (`int | None`, default `None`): Maximum Dynkin template rank (`max(10, quiver.n)` when `None`).
- **`algebra`** (`str | list[str] | None`, default `None`): Optional Cartan family or slice filter.
- **`keep_connected`** (`bool`, default `False`): If `True`, retain only connected daughter quivers.
- **`include_affine`** (`bool`, default `True`): Whether to include affine Dynkin templates alongside finite FI templates.
- **`check_hb`** (`bool`, default `True`): Enforce $\dim_{\mathbb{H}}\mathcal{M}_H(\mathsf{Q}') = \dim_{\mathbb{H}}\mathcal{M}_H(\mathsf{Q})$.
- **`templates`** (`Any`, default `None`): Optional custom template `Quiver` or `(name, Quiver)` list.
- **`fi_only`** (`bool`, default `False`): If `True`, restrict built-in templates to finite (non-good) FI templates.
- **`freeze_rebalancing`** (`bool`, default `False`): If `True`, freeze nodes carrying `is_rebalancing=True`.
- **`allow_bad_quivers`** (`bool`, default `False`): When `check_hb=True`, whether to process `"Bad"` parent quivers.
- **`allow_bad_leaves`** (`bool`, default `False`): When `check_hb=True`, whether to retain `"Bad"` daughter quivers.
- **`unit_ranks`** (`bool | str`, default `False`): Finite non-$A$ Dynkin rank convention (`False` for dual Kac comarks, `True` for unit ranks, `"both"` for their union).
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices.

#### Returns

- **[`SubtractionMatchList`](#mqtools.SubtractionMatchList)**: 5-tuple deformation matches `(name, subquiver, template, multiplicity, result)`.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
defs = mq.available_deformations(q, fi_only=True, keep_connected=True)
print([(m.name, m.multiplicity, m.quiver.dim_cb) for m in defs[:4]])
```

```text
[('A1', 1, 17), ('A1', 1, 17), ('A1', 2, 17), ('D6', 1, 9)]
```

---

<a id="mqtools.deform_quiver"></a>
### `deform_quiver`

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

Apply a targeted scaled Dynkin deformation or multi-node Fayet--Iliopoulos flow (`fi_nodes`) to `quiver`, or list all `(algebra_name, multiplicity, deformed_quiver)` triples when both `target` and `fi_nodes` are `None`.

#### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`target`** (`str | int | Quiver | SubtractionMatch | dict | None`, default `None`): Target deformation slice name (such as `"A3"` or `"D4^(1)"`), match index, template `Quiver`, node mapping, or `SubtractionMatch`.
- **`multiplicity`** (`int | None`, default `None`): Optional fixed multiplier $m \ge 1$.
- **`rank_limit`**, **`algebra`**, **`keep_connected`**, **`include_affine`**, **`check_hb`**, **`templates`**, **`fi_only`**, **`freeze_rebalancing`**, **`allow_bad_quivers`**, **`allow_bad_leaves`**, **`unit_ranks`**: Same search and validation controls as [`available_deformations`](#mqtools.available_deformations).
- **`template`** (`Quiver | None`, default `None`): Explicit template quiver when `target` is a mapping `dict` or `SubQuiver`.
- **`mapping`** (`dict[int, int] | None`, default `None`): Explicit node bijection `{q_idx: t_idx}` when `target` is a template `Quiver`.
- **`fi_nodes`** (`Sequence[int] | Mapping[int, int] | None`, default `None`): Two or more active unitary gauge node indices, or a `{node_idx: zeta_i}` dictionary obeying $\sum_i N_i \zeta_i = 0$.
- **`return_all`** (`bool`, default `False`): When `fi_nodes` is supplied, return `list[Quiver]` of all non-isomorphic extremal FI branches.
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic warnings.

#### Returns

- **`Quiver | list[Quiver] | None | list[tuple[str, int, Quiver]]`**: Deformed `Quiver` (or `list[Quiver]` when `return_all=True`) for a single target/FI flow, or list of `(name, multiplicity, quiver)` triples when enumerating all deformations.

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
### `available_quotients`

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

Enumerate all valid hyperkähler quotient subtractions on `quiver`, dispatching to [`OrthosymplecticQuotientSubtraction`](#mqtools.OrthosymplecticQuotientSubtraction) on orthosymplectic quivers and to [`UnitaryQuotientSubtraction`](#mqtools.UnitaryQuotientSubtraction) plus [`ClassicalQuotientSubtraction`](#mqtools.ClassicalQuotientSubtraction) on unitary quivers.

#### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`templates`** (`Any`, default `None`): Optional quotient group label (`"SU(2)"`, `"SO(3)"`, `"USp(2)"`), list of labels, template `Quiver`, or `(name, Quiver)` pairs.
- **`rank_limit`** (`int`, default `10`): Maximum template rank when `templates` is `None`.
- **`keep_connected`** (`bool`, default `False`): If `True`, retain only connected quotient results.
- **`algebra`** (`str | list[str] | None`, default `None`): Optional family filter (`"SU"`, `"SO"`, `"USp"`, or a list thereof).
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices.

#### Returns

- **[`SubtractionMatchList`](#mqtools.SubtractionMatchList)**: Valid hyperkähler quotient matches.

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
### `quotient_subtract`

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

Execute a hyperkähler quotient quiver subtraction on `quiver`, enforcing the External Leg, Junction, and Union Rules (packing multi-cone junction intersections into a disjoint-union [`Quiver`](quiver.md#mqtools.Quiver) unless `return_all=True`).

#### Parameters

- **`quiver`** (`Quiver | str`): Parent [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`templates`** (`Any`, default `None`): Quotient group name (such as `"SU(2)"` or `"SO(3)"`), match index, `SubtractionMatch`, template `Quiver`, or `(name, Quiver)` list.
- **`rank_limit`** (`int`, default `10`): Maximum template rank when `templates` and `target` are `None`.
- **`keep_connected`** (`bool`, default `False`): If `True`, retain only connected daughter quivers.
- **`target`** (`Any`, default `None`): Explicit single-step target selector when `templates` provides a custom catalog.
- **`algebra`** (`str | list[str] | None`, default `None`): Optional quotient family filter (`"SU"`, `"SO"`, `"USp"`).
- **`mapping`** (`dict[int, int] | None`, default `None`): Explicit node bijection when subtracting a standalone template `Quiver`.
- **`return_all`** (`bool`, default `False`): For a single target, return `list[Quiver]` of individual branch cones instead of packing into a disjoint union.
- **`warn`** (`bool`, default `True`): Whether to emit diagnostic warnings.

#### Returns

- **`Quiver | list[Quiver] | list[tuple[str, Quiver]]`**: Quotiented `Quiver` (or `list[Quiver]` when `return_all=True`) for a single target, or list of `(quotient_name, child_quiver)` pairs when enumerating all quotients.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
q_sub = mq.quotient_subtract(q, "SU(2)")
print([str(n) for n in q_sub.nodes], "dim_CB:", q_sub.dim_cb)
```

```text
['U(2)', 'U(1)', 'U(2)', 'U(1)', 'U(2)', 'U(1)'] dim_CB: 8
```
