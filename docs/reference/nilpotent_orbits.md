# Reference: Nilpotent Orbits & $T_\rho^\sigma[G]$

In this reference, we document the classes and functions for nilpotent orbits $\mathcal{O} \subset \mathfrak{g}$ and linear magnetic quivers $T_\rho^\sigma[G]$ in 3d $\mathcal{N}=4$ gauge theory. Section 1 covers classical Jordan partitions and the Bala--Carter tables of all five exceptional Lie algebras, computing Jacobson--Morozov $\mathfrak{sl}_2$-triple branchings together with Hasse diagrams of orbit closures. On $\mathfrak{so}(4m)$ ($D_{2m}$), very-even partitions split into spinor orbits $\mathcal{O}^{\mathrm{I},\mathrm{II}}$. In Section 2, we enforce the part-multiplicity parity rules on orthogonal and symplectic partitions before computing partition collapse and Spaltenstein duality into the Langlands dual algebra $\mathfrak{g}^\vee$. This duality reverses dominance order on classical partitions. We turn in Section 3 to `t_rho_sigma` and the five classical $T_\rho^\sigma[G]$ families, whose Higgs and Coulomb branches realize intersections of nilpotent orbit closures with transverse Slodowy slices. For worked derivations and mirror-symmetry checks, see [11. Nilpotent Orbits & $T_\rho^\sigma[G]$ Theories](../guides/11_nilpotent_orbits.md) as well as [`Quiver`](quiver.md#mqtools.Quiver) and [Lie Algebras, Representations & Global Groups](lie_algebras.md).

---

## 1. Nilpotent Orbit Classes & Catalogs

<a id="mqtools.NilpotentOrbit"></a>
### 1.1 `NilpotentOrbit`

```python
class mqtools.NilpotentOrbit(
    algebra: str,
    label: str,
    dim: int,
    weighted_dynkin: list[int],
    centralizer: str = "-",
    partition: list[int] | None = None,
    spinor: str | None = None,
)
```

`NilpotentOrbit` represents a nilpotent orbit $\mathcal{O}_e \subset \mathfrak{g}$ in a classical or exceptional simple Lie algebra $\mathfrak{g}$, labeled by its Jordan partition or Bala--Carter symbol together with its Bourbaki weighted Dynkin diagram $d = [d_1, \dots, d_r]$ ($d_i \in \{0, 1, 2\}$). Its closure has quaternionic dimension $\dim_{\mathbb{H}}\overline{\mathcal{O}}_e = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{O}_e$. When $\mathfrak{g} = \mathfrak{so}(4m)$ ($D_{2m}$) and every part of $\lambda$ is even, `.spinor` distinguishes the two spinor orbits `"I"` and `"II"`.

| Property / Method | Description |
| :--- | :--- |
| `.algebra` / `.label` | Cartan label of $\mathfrak{g}$ and Bala--Carter or partition label |
| `.dim` / `.dimension` | Even complex dimension $\dim_{\mathbb{C}}\mathcal{O}_e$ |
| `.quaternionic_dim` | Quaternionic closure dimension $\dim_{\mathbb{H}}\overline{\mathcal{O}}_e = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{O}_e$ |
| `.weighted_dynkin` | Bourbaki weighted Dynkin labels $[d_1, \dots, d_r]$ with $d_i \in \{0, 1, 2\}$ |
| `.centralizer` / `.centralizer_dim` | Reductive centralizer subalgebra $\mathfrak{f} \subset \mathfrak{c}_{\mathfrak{g}}(e)$ and total dimension $\dim\mathfrak{g} - \dim_{\mathbb{C}}\mathcal{O}_e$ |
| `.partition` / `.spinor` | Classical Jordan partition $\lambda$ and very-even $D_{2m}$ spinor label (`"I"`, `"II"`, or `None`) |
| `.is_even` / `.is_special` / `.is_normal` | Test whether $d_i \in \{0, 2\}$ for all $i$ (`.is_even`), whether the orbit is special in Lusztig's sense (`.is_special`), and whether $\overline{\mathcal{O}}_e$ is a normal variety (`.is_normal`) |
| `.special_piece_parent` / `.lusztig_quotient` | Smallest special orbit $\mathcal{O}_{\text{sp}}$ containing $\mathcal{O}_e$ in its closure, and Lusztig's quotient group $\bar{A}(\mathcal{O}_{\text{sp}})$ |
| `.component_group` | Subgroup pair $(A(\mathcal{O}_e), C(\mathcal{O}_e))$ inside the special piece of $\mathcal{O}_e$ |
| `.plot_dynkin(...)` / `.save(path, format=None)` | Plot the weighted Dynkin diagram or save the orbit to disk |

##### Parameters

- **`algebra`** (`str`): Cartan--Killing label of $\mathfrak{g}$ (such as `"A3"`, `"D4"`, or `"E6"`).
- **`label`** (`str`): Bala--Carter label (for exceptional algebras) or partition string (with `^I` / `^II` suffix on very-even $D_{2m}$ orbits).
- **`dim`** (`int`): Complex dimension $\dim_{\mathbb{C}}\mathcal{O}_e$ (an even non-negative integer).
- **`weighted_dynkin`** (`list[int]`): Weighted Dynkin labels $[d_1, \dots, d_r]$ in Bourbaki node ordering.
- **`centralizer`** (`str`, default `"-"`): Cartan label of the reductive subalgebra $\mathfrak{f} \subset \mathfrak{c}_{\mathfrak{g}}(e)$, or `"-"` when trivial.
- **`partition`** (`list[int] | None`, default `None`): Jordan partition $\lambda$ for classical algebras, or `None` for exceptional algebras.
- **`spinor`** (`str | None`, default `None`): Spinor label `"I"` or `"II"` for very-even $D_{2m}$ partitions, or `None` otherwise.

```python
import mqtools as mq

orb = mq.NilpotentOrbit(
    "A3", "[3, 1]", 10, [2, 0, 2], centralizer="U1", partition=[3, 1]
)
print(
    orb.label,
    "dim_H:",
    orb.quaternionic_dim,
    "even:",
    orb.is_even,
    "c_dim:",
    orb.centralizer_dim,
)
```

```text
[3, 1] dim_H: 5 even: True c_dim: 5
```

#### 1.1.1 Jacobson--Morozov Branching & Closure Dominance

```python
NilpotentOrbit.weighted_dynkin_diagram(slansky: bool = False) -> list[int]

NilpotentOrbit.sl2_projection_matrix(slansky: bool = False) -> np.ndarray

NilpotentOrbit.branch_sl2_irrep(
    highest_weight: list | tuple | str | int,
    slansky: bool = False,
) -> RepSum

NilpotentOrbit.branch_sl2_adjoint(slansky: bool = False) -> RepSum

NilpotentOrbit.dim_from_branching(slansky: bool = False) -> int

NilpotentOrbit.spaltenstein_dual() -> NilpotentOrbit

NilpotentOrbit.dominates(other: NilpotentOrbit) -> bool
```

By the Jacobson--Morozov theorem, each nilpotent orbit corresponds up to conjugacy to an $\mathfrak{sl}_2$-triple $(e, h, f) \subset \mathfrak{g}$ that decomposes any representation of $\mathfrak{g}$ into [`RepSum`](lie_algebras.md#mqtools.RepSum) multiplets. Under the adjoint grading $\mathfrak{g} = \bigoplus_{k \in \mathbb{Z}} \mathfrak{g}_k$ by $\mathrm{ad}_h$-eigenvalues, the complex dimension of $\mathcal{O}_e$ is given by

$$
\dim_{\mathbb{C}}\mathcal{O}_e = \dim\mathfrak{g} - \dim\mathfrak{c}_{\mathfrak{g}}(e) = \dim\mathfrak{g} - \dim\mathfrak{g}_0 - \dim\mathfrak{g}_1\,,
$$

where $\dim\mathfrak{c}_{\mathfrak{g}}(e)$ equals the number of irreducible $\mathfrak{sl}_2$ summands in `branch_sl2_adjoint()`. Furthermore, `spaltenstein_dual()` computes the Spaltenstein dual orbit in the Langlands dual algebra $\mathfrak{g}^\vee$, while `dominates(other)` checks Zariski closure containment $\mathcal{O}_{\text{other}} \subset \overline{\mathcal{O}}_{\text{self}}$ (including spinor parity on very-even $D_{2m}$ partitions and the orbit-closure Hasse diagrams of $G_2$ through $E_8$).

```python
import mqtools as mq

orb = mq.get_nilpotent_orbit("A3", [3, 1])
sub = mq.get_nilpotent_orbit("A3", [2, 2])
print(
    "Fund -> sl(2):",
    orb.branch_sl2_irrep([1, 0, 0]).by_name,
    "dim:",
    orb.dim_from_branching(),
)
print(
    "Dominates [2,2]:",
    orb.dominates(sub),
    "Dual:",
    orb.spaltenstein_dual().partition,
)
```

```text
Fund -> sl(2): {'3': 1, '1': 1} dim: 10
Dominates [2,2]: True Dual: [2, 1, 1]
```

#### 1.1.2 Special Pieces, Lusztig Quotients & Slodowy Quivers

```python
NilpotentOrbit.special_piece() -> NilpotentOrbitList

NilpotentOrbit.special_dual(*, strict: bool = False) -> NilpotentOrbit | None

NilpotentOrbit.magnetic_quiver(**kwargs: Any) -> Quiver

NilpotentOrbit.slodowy_quiver(
    bottom: str | Sequence[int] | NilpotentOrbit | None = None,
    *,
    quiver_type: str = "magnetic",
    **kwargs: Any,
) -> Quiver

NilpotentOrbit.hasse_diagram(*, min_dim: int = 0) -> OrbitHasseDiagram

NilpotentOrbit.closure_hasse_diagram(
    *,
    min_dim: int = 0,
    as_diagram: bool = False,
) -> nx.DiGraph | OrbitHasseDiagram
```

The nilpotent cone decomposes into disjoint special pieces, each headed by a special orbit $\mathcal{O}_{\text{sp}}$ (stored in `.special_piece_parent`) and collected by `special_piece()`. Here, $\bar{A}(\mathcal{O}_{\text{sp}})$ denotes Lusztig's quotient group in `.lusztig_quotient`, taking values in $(S_2)^k$ ($k \ge 0$) for classical algebras and $\{1, S_2, S_3, S_4, S_5\}$ for exceptional algebras. Inside dual special pieces of matching cardinality $\lvert\mathcal{P}(\mathcal{O}_{\text{sp}})\rvert = \lvert\mathcal{P}(\mathcal{O}_{\text{sp}}^\vee)\rvert$, `special_dual()` computes the order-reversing special-duality involution $d_{\text{SD}}$ mapping subgroup pairs $(A(\mathcal{O}), C(\mathcal{O}))$ in `.component_group` to their duals, returning `None` when the dual special piece has a different size (unless `strict=True`). Let us also connect orbit closures to $3\text{d}\ \mathcal{N}=4$ quivers. Whenever a single-cone realization is available (all pairs in $A_r$; special $\mathcal{O}_{\text{top}}$, minimal orbits, and single-cone covering slices in $B_r, C_r, D_r$; and minimal, $G_2$, $F_4:\tilde{A}_1$, height-$2$ $2A_1$ or $E_7:(3A_1)''$, and single-cone covering slices in exceptional algebras, returning the normalization on non-normal closures), `magnetic_quiver()` constructs the magnetic quiver of $\overline{\mathcal{O}}_e$ and `slodowy_quiver(bottom)` builds the magnetic or electric quiver for $\overline{\mathcal{O}}_e \cap \mathcal{S}_{\text{bottom}}$. In addition, `hasse_diagram()` and `closure_hasse_diagram()` construct the closure poset below $\mathcal{O}_e$ under transitive reduction as an [`OrbitHasseDiagram`](#mqtools.OrbitHasseDiagram) or `networkx.DiGraph`.

```python
import mqtools as mq

orb_f4 = mq.get_nilpotent_orbit("F4", "~A1")
orb_sp = mq.get_nilpotent_orbit("F4", "F4(a3)")
mq_a3 = mq.get_nilpotent_orbit("A3", [3, 1]).magnetic_quiver()
ohd_g2 = mq.get_nilpotent_orbit("G2", "G2(a1)").hasse_diagram()
print(
    "Piece:",
    orb_f4.special_piece().labels,
    "d_SD:",
    orb_sp.special_dual().label,
    "CB:",
    int(mq_a3.dim_cb),
    "poset:",
    len(ohd_g2),
)
```

```text
Piece: ['~A1', 'A1'] d_SD: F4(a3) CB: 5 poset: 4
```

---

<a id="mqtools.NilpotentOrbitList"></a>
### 1.2 `NilpotentOrbitList`

```python
class mqtools.NilpotentOrbitList(
    orbits: list[NilpotentOrbit] | None = None,
    algebra: str = "",
)
```

`NilpotentOrbitList` holds ordered collections of [`NilpotentOrbit`](#mqtools.NilpotentOrbit) entries returned by [`mq.nilpotent_orbits`](#mqtools.nilpotent_orbits). In addition to integer and slice indexing, it supports lookup by Bala--Carter label or classical partition, raising `ValueError` whenever a very-even $D_{2m}$ partition is queried without specifying spinor branch $\mathrm{I}$ or $\mathrm{II}$.

- **Indexing and saving**: `.labels`, `.partitions`, `.by_label`, `.by_dim(target_dim)`, and `.save(path, format=None)`.
- **Extremal orbits**: `.zero` ($\dim_{\mathbb{C}} = 0$), `.minimal` (minimal non-zero orbit), `.subregular`, and `.principal` (alias `.regular`).

##### Parameters

- **`orbits`** (`list[NilpotentOrbit] | None`, default `None`): List of [`NilpotentOrbit`](#mqtools.NilpotentOrbit) entries.
- **`algebra`** (`str`, default `""`): Cartan--Killing label of $\mathfrak{g}$.

```python
import mqtools as mq

orbs = mq.NilpotentOrbitList(
    [
        mq.get_nilpotent_orbit("G2", "0"),
        mq.get_nilpotent_orbit("G2", "A1"),
        mq.get_nilpotent_orbit("G2", "G2"),
    ],
    algebra="G2",
)
print(orbs.labels, "minimal:", orbs.minimal.label, "lookup:", orbs["A1"].dim)
```

```text
['0', 'A1', 'G2'] minimal: A1 lookup: 6
```

---

<a id="mqtools.NilpotentOrbitCatalog"></a>
### 1.3 `NilpotentOrbitCatalog`

```python
class mqtools.NilpotentOrbitCatalog()
```

`NilpotentOrbitCatalog` groups class and static methods for classical partitions and exceptional Bala--Carter tables, together with $\mathfrak{sl}_2$-triple projection matrices and orbit-closure Hasse diagrams under transitive reduction:

| Method Group | Methods & Role |
| :--- | :--- |
| Orbit listing & dimensions | `.get_orbits(algebra)`, `.get_orbit(algebra, label_or_partition, spinor=None)`, `.get_classical_partitions(n)`, `.get_exceptional_orbits()`, `.dim_su(...)`, `.dim_so(...)`, `.dim_usp(...)` |
| Dimension matching & closure Hasse diagrams | `.identify_orbit(...)`, `.identify_classical(...)`, `.identify_exceptional(...)`, `.closure_hasse_diagram(algebra, root_orbit=None, min_dim=0)` (`networkx.DiGraph` annotated with Kraft--Procesi and FJLS transverse slice labels) |
| Jacobson--Morozov branching | `.weighted_dynkin_diagram(...)`, `.sl2_projection_matrix(...)`, `.branch_sl2_irrep(...)` |

```python
import mqtools as mq

dag = mq.NilpotentOrbitCatalog.closure_hasse_diagram("A3")
edges = sorted((u, v, d.get("slice")) for u, v, d in dag.edges(data=True))
print("Nodes:", dag.number_of_nodes(), "Top edge:", edges[-1])
```

```text
Nodes: 5 Top edge: ('[4]', '[3, 1]', 'A3')
```

---

<a id="mqtools.EXCEPTIONAL_ORBITS"></a>
### 1.4 `EXCEPTIONAL_ORBITS`

```python
mqtools.EXCEPTIONAL_ORBITS: dict[str, dict[str, dict[str, Any]]]
```

We tabulate in `EXCEPTIONAL_ORBITS` the Bala--Carter classification of nilpotent orbits for $G_2$ ($5$ orbits) and $F_4$ ($16$ orbits) together with $E_6$ ($21$), $E_7$ ($45$), and $E_8$ ($70$). Entries are ordered by ascending complex dimension. Each dictionary entry records the complex dimension `"dim"` and Bourbaki weighted Dynkin diagram `"d"` together with the reductive centralizer `"f"`.

```python
import mqtools as mq

print("E6 count:", len(mq.EXCEPTIONAL_ORBITS["E6"]))
print("G2 labels:", list(mq.EXCEPTIONAL_ORBITS["G2"].keys()))
print("G2(a1):", mq.EXCEPTIONAL_ORBITS["G2"]["G2(a1)"])
```

```text
E6 count: 21
G2 labels: ['0', 'A1', '~A1', 'G2(a1)', 'G2']
G2(a1): {'dim': 10, 'd': [0, 2], 'f': '-'}
```

---

<a id="mqtools.nilpotent_orbits"></a>
### 1.5 `nilpotent_orbits`

```python
mqtools.nilpotent_orbits(
    algebra: str | RootSpace,
) -> NilpotentOrbitList
```

`nilpotent_orbits` lists all nilpotent orbits of a simple Lie algebra $\mathfrak{g}$. Classical series ($A_r$--$D_r$) follow reverse-lexicographic partition order with separate `^I` and `^II` spinor orbits on very-even $\mathfrak{so}(4m)$ partitions, whereas exceptional algebras ($G_2$--$E_8$) are ordered by ascending complex dimension.

##### Parameters

- **`algebra`** (`str | RootSpace`): Cartan--Killing label (`"A3"`, `"B3"`, `"C3"`, `"D4"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"`), group name (`"SU(4)"`, `"SO(8)"`, `"USp(6)"`), or [`RootSpace`](lie_algebras.md#mqtools.RootSpace).

##### Returns

- **[`NilpotentOrbitList`](#mqtools.NilpotentOrbitList)**: Complete list of nilpotent orbits of `algebra`.

##### Raises

- **`ValueError`**: If `algebra` is not a recognized simple Lie algebra.

```python
import mqtools as mq

orbs = mq.nilpotent_orbits("G2")
print(
    [(o.label, o.quaternionic_dim) for o in orbs],
    "subregular:",
    orbs.subregular.label,
)
```

```text
[('0', 0), ('A1', 3), ('~A1', 4), ('G2(a1)', 5), ('G2', 6)] subregular: G2(a1)
```

---

<a id="mqtools.get_nilpotent_orbit"></a>
### 1.6 `get_nilpotent_orbit`

```python
mqtools.get_nilpotent_orbit(
    algebra: str | RootSpace,
    label_or_partition: str | list[int] | tuple[int, ...] | NilpotentOrbit,
    *,
    spinor: str | int | None = None,
) -> NilpotentOrbit
```

We retrieve a single [`NilpotentOrbit`](#mqtools.NilpotentOrbit) of `algebra` with `get_nilpotent_orbit`, specified by its Bala--Carter symbol (such as $2A_2$ or $G_2(a_1)$) or classical partition (such as $[3, 2, 2]$). Very-even $D_{2m}$ partitions default to spinor branch $\mathrm{I}$ when `spinor` is omitted.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple Lie algebra label or [`RootSpace`](lie_algebras.md#mqtools.RootSpace).
- **`label_or_partition`** (`str | list[int] | tuple[int, ...] | NilpotentOrbit`): Bala--Carter label, classical integer partition, or `NilpotentOrbit`.
- **`spinor`** (`str | int | None`, default `None`): Spinor label (`"I"`, `"II"`, `1`, or `2`) on very-even $D_{2m}$ partitions; defaults to `"I"` when omitted.

##### Returns

- **[`NilpotentOrbit`](#mqtools.NilpotentOrbit)**: Matching nilpotent orbit object.

##### Raises

- **`ValueError`**: If the label or partition parity (or `spinor` choice) is not admissible for `algebra`.

```python
import mqtools as mq

orb_ii = mq.get_nilpotent_orbit("D4", [2, 2, 2, 2], spinor="II")
print(orb_ii.label, "dim:", orb_ii.dim, "wdd:", orb_ii.weighted_dynkin)
```

```text
[2, 2, 2, 2]^II dim: 12 wdd: [0, 0, 0, 2]
```

---

<a id="mqtools.identify_nilpotent_orbit"></a>
### 1.7 `identify_nilpotent_orbit`

```python
mqtools.identify_nilpotent_orbit(
    algebra: str | RootSpace,
    target_dim: int,
    *,
    n: int | None = None,
) -> NilpotentOrbitList
```

`identify_nilpotent_orbit` finds all nilpotent orbits in $\mathfrak{g}$ of complex dimension `target_dim` ($\dim_{\mathbb{C}}\mathcal{O}_e = 2\dim_{\mathbb{H}}\overline{\mathcal{O}}_e$). Whenever equidimensional orbits appear (such as $[4, 2, 1, 1]$ and $[3, 3, 2]$ at $\dim_{\mathbb{C}} = 42$ in $\mathfrak{sl}_8$), [`HasseDiagram.identify_nilpotent_orbit`](diagrams.md#mqtools.HasseDiagram.identify_nilpotent_orbit) resolves the degeneracy by comparing their orbit-closure Hasse diagrams.

##### Parameters

- **`algebra`** (`str | RootSpace`): Ranked Lie algebra (`"E6"`, `"D4"`, `"SU(5)"`), unranked classical family (`"A"`, `"B"`, `"C"`, `"D"` when `n` is given), or [`RootSpace`](lie_algebras.md#mqtools.RootSpace).
- **`target_dim`** (`int`): Complex dimension $\dim_{\mathbb{C}}\mathcal{O}_e$.
- **`n`** (`int | None`, default `None`): Defining vector dimension $N$ when `algebra` is an unranked classical family.

##### Returns

- **[`NilpotentOrbitList`](#mqtools.NilpotentOrbitList)**: Matching orbits (empty when no orbit has complex dimension `target_dim`).

```python
import mqtools as mq

matches = mq.identify_nilpotent_orbit("F4", 30)
print([(o.label, o.weighted_dynkin, o.centralizer) for o in matches])
```

```text
[('A2', [2, 0, 0, 0], 'A2'), ('~A2', [0, 0, 0, 2], 'G2')]
```

---

<a id="mqtools.identify_classical"></a>
### 1.8 `identify_classical`

```python
mqtools.identify_classical(
    algebra: str,
    n_or_target_dim: int,
    target_dim: int | None = None,
) -> NilpotentOrbitList
```

`identify_classical` finds all classical nilpotent orbits with complex dimension `target_dim`, accepting either `(ranked_algebra, target_dim)` (such as `("D4", 10)`) or `(family, n, target_dim)` where `n` is the vector dimension $N$ (such as `("D", 8, 10)`).

##### Parameters

- **`algebra`** (`str`): Ranked classical algebra (`"A3"`, `"B3"`, `"C3"`, `"D4"`, `"SO(8)"`) or bare classical family (`"A"`, `"B"`, `"C"`, `"D"`, `"SU"`, `"SO"`, `"USp"`).
- **`n_or_target_dim`** (`int`): Defining vector dimension $N$ when `target_dim` is provided, or target complex dimension when `algebra` already carries a rank.
- **`target_dim`** (`int | None`, default `None`): Target complex dimension when `n_or_target_dim` specifies $N$.

##### Returns

- **[`NilpotentOrbitList`](#mqtools.NilpotentOrbitList)**: Classical nilpotent orbits of complex dimension `target_dim`.

```python
import mqtools as mq

orbs = mq.identify_classical("D", 8, 12)
print(orbs.labels)
```

```text
['[3, 1, 1, 1, 1, 1]', '[2, 2, 2, 2]^I', '[2, 2, 2, 2]^II']
```

---

<a id="mqtools.classical_partition_to_weighted_dynkin"></a>
### 1.9 `classical_partition_to_weighted_dynkin`

```python
mqtools.classical_partition_to_weighted_dynkin(
    algebra: str,
    partition: list[int] | tuple[int, ...],
    slansky: bool = False,
    spinor: str | int = "I",
) -> list[int]
```

`classical_partition_to_weighted_dynkin` computes the weighted Dynkin diagram $[d_1, \dots, d_r]$ with $d_i \in \{0, 1, 2\}$ of a classical nilpotent orbit from the $\mathfrak{sl}(2)$ Cartan weights $\{p - 1, p - 3, \dots, -(p - 1)\}$ contributed by each Jordan block $p \in \lambda$.

##### Parameters

- **`algebra`** (`str`): Classical Cartan label or family (`"A"`, `"B"`, `"C"`, `"D"`, `"B3"`, `"D4"`, `"SU(4)"`, `"SO(7)"`, `"USp(6)"`).
- **`partition`** (`list[int] | tuple[int, ...]`): Admissible classical partition $\lambda$.
- **`slansky`** (`bool`, default `False`): If `True`, permute the returned labels from Bourbaki to Slansky node ordering.
- **`spinor`** (`str | int`, default `"I"`): Spinor branch (`"I"` or `"II"`) selecting which spinor root receives weight $2$ on very-even $D_{2m}$ partitions.

##### Returns

- **`list[int]`**: Weighted Dynkin diagram labels of length $\operatorname{rank}(\mathfrak{g})$.

```python
import mqtools as mq

print(
    "B3 [3, 2, 2]:", mq.classical_partition_to_weighted_dynkin("B3", [3, 2, 2])
)
print(
    "D4 [2^4] I/II:",
    mq.classical_partition_to_weighted_dynkin("D4", [2, 2, 2, 2], spinor="I"),
    mq.classical_partition_to_weighted_dynkin("D4", [2, 2, 2, 2], spinor="II"),
)
```

```text
B3 [3, 2, 2]: [1, 0, 1]
D4 [2^4] I/II: [0, 0, 2, 0] [0, 0, 0, 2]
```

---

<a id="mqtools.dim_su"></a>
### 1.10 `dim_su`

```python
mqtools.dim_su(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int
```

`dim_su` computes the complex dimension of the type-$A$ nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{su}(N)$ associated with a partition $\lambda \vdash N$, which is given in terms of the transpose partition $\lambda^T = (s_1, s_2, \dots)$ by

$$
\dim_{\mathbb{C}}\mathcal{O}_\lambda^{\mathfrak{su}(N)} = N^2 - \sum_i s_i^2\,.
$$

##### Parameters

- **`n_or_partition`** (`int | list[int] | tuple[int, ...]`): Partition $\lambda \vdash N$, or integer $N$ when `partition` is passed as the second argument.
- **`partition`** (`list[int] | tuple[int, ...] | None`, default `None`): Partition $\lambda \vdash N$ when the first argument is $N$.

##### Returns

- **`int`**: Even complex dimension $\dim_{\mathbb{C}}\mathcal{O}_\lambda$.

```python
import mqtools as mq

print(mq.dim_su([3, 1]), mq.dim_su(4, [2, 2]))
```

```text
10 8
```

---

<a id="mqtools.dim_so"></a>
### 1.11 `dim_so`

```python
mqtools.dim_so(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int
```

`dim_so` computes the complex dimension of the orthogonal nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{so}(N)$ ($B_r$ for $N = 2r + 1$ and $D_r$ for $N = 2r$) in terms of $\lambda^T = (s_1, s_2, \dots)$ and the number $c_{\text{odd}}(\lambda)$ of odd parts of $\lambda$, namely

$$
\dim_{\mathbb{C}}\mathcal{O}_\lambda^{\mathfrak{so}(N)} = \frac{1}{2}\left(N^2 - N - \sum_i s_i^2 + c_{\text{odd}}(\lambda)\right)\,.
$$

##### Parameters

- **`n_or_partition`** (`int | list[int] | tuple[int, ...]`): Admissible $B$- or $D$-partition $\lambda \vdash N$, or integer $N$ when `partition` is passed second.
- **`partition`** (`list[int] | tuple[int, ...] | None`, default `None`): Admissible orthogonal partition $\lambda \vdash N$ when the first argument is $N$.

##### Returns

- **`int`**: Even complex dimension $\dim_{\mathbb{C}}\mathcal{O}_\lambda$.

```python
import mqtools as mq

print(
    "so(7) [3,2,2]:",
    mq.dim_so([3, 2, 2]),
    "so(8) [3,3,1,1]:",
    mq.dim_so(8, [3, 3, 1, 1]),
)
```

```text
so(7) [3,2,2]: 12 so(8) [3,3,1,1]: 18
```

---

<a id="mqtools.dim_usp"></a>
### 1.12 `dim_usp`

```python
mqtools.dim_usp(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int
```

`dim_usp` computes the complex dimension of the symplectic nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{usp}(2r)$ ($N = 2r$) in terms of $\lambda^T = (s_1, s_2, \dots)$ and the number $c_{\text{odd}}(\lambda)$ of odd parts of $\lambda$, which reads

$$
\dim_{\mathbb{C}}\mathcal{O}_\lambda^{\mathfrak{usp}(2r)} = \frac{1}{2}\left((2r)^2 + 2r - \sum_i s_i^2 - c_{\text{odd}}(\lambda)\right)\,.
$$

##### Parameters

- **`n_or_partition`** (`int | list[int] | tuple[int, ...]`): Admissible $C$-partition $\lambda \vdash 2r$, or even integer $2r$ when `partition` is passed second.
- **`partition`** (`list[int] | tuple[int, ...] | None`, default `None`): Admissible $C$-partition $\lambda \vdash 2r$ when the first argument is $2r$.

##### Returns

- **`int`**: Even complex dimension $\dim_{\mathbb{C}}\mathcal{O}_\lambda$.

```python
import mqtools as mq

print(
    "usp(6) [4,2]:",
    mq.dim_usp([4, 2]),
    "usp(6) [2,2,2]:",
    mq.dim_usp(6, [2, 2, 2]),
)
```

```text
usp(6) [4,2]: 16 usp(6) [2,2,2]: 12
```

---

<a id="mqtools.OrbitHasseDiagram"></a>
### 1.13 `OrbitHasseDiagram`

```python
class mqtools.OrbitHasseDiagram(
    algebra: str | RootSpace,
    *,
    root_orbit: str | Sequence[int] | NilpotentOrbit | None = None,
    min_dim: int = 0,
    auto_build: bool = True,
)
```

`OrbitHasseDiagram` constructs the closure Hasse diagram of the nilpotent cone $\mathcal{N}(\mathfrak{g})$ (or of $\overline{\mathcal{O}}_{\text{root}}$ when `root_orbit` is specified) for any classical or exceptional simple Lie algebra $\mathfrak{g}$. Cover edges $\mathcal{O}_1 \to \mathcal{O}_2$ are annotated in `.edges` and `.edge_data` with Kraft--Procesi and FJLS minimal degenerations—including Kleinian singularities $A_m, D_m$, minimal nilpotent orbit closures $a_n, b_n, c_n, d_n, e_n, f_4, g_2$, non-normal varieties $m$ and $\mu$, and exotic slices such as $ag_2, cg_2, af_4, cf_4, ac_n, ae_6$—and can be compared against magnetic-quiver stratifications via [`HasseDiagram.is_isomorphic`](diagrams.md#mqtools.HasseDiagram.is_isomorphic) or exported through `.plot()` and `.to_tikz()`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple Lie algebra label or [`RootSpace`](lie_algebras.md#mqtools.RootSpace).
- **`root_orbit`** (`str | Sequence[int] | NilpotentOrbit | None`, default `None`): Optional top orbit restricting the diagram to $\overline{\mathcal{O}}_{\text{root}}$ (defaults to the principal orbit when `None`).
- **`min_dim`** (`int`, default `0`): Lower bound on complex orbit dimension $\dim_{\mathbb{C}}\mathcal{O} \ge \texttt{min\_dim}$.
- **`auto_build`** (`bool`, default `True`): If `True`, populates the closure poset upon initialization.

```python
import mqtools as mq

ohd = mq.OrbitHasseDiagram("G2")
print("Orbits:", len(ohd), "Slices:", ohd.edges)
```

```text
Orbits: 5 Slices: [('G2', 'G2(a1)', 'G2'), ('G2(a1)', '~A1', 'A1'), ('~A1', 'A1', 'm'), ('A1', '0', 'g2')]
```

---

<a id="mqtools.nilpotent_orbit_hasse_diagram"></a>
### 1.14 `nilpotent_orbit_hasse_diagram`

```python
mqtools.nilpotent_orbit_hasse_diagram(
    algebra: str | RootSpace,
    *,
    root_orbit: str | Sequence[int] | NilpotentOrbit | None = None,
    min_dim: int = 0,
) -> OrbitHasseDiagram
```

`nilpotent_orbit_hasse_diagram` builds and returns the [`OrbitHasseDiagram`](#mqtools.OrbitHasseDiagram) of nilpotent orbit closures in `algebra`, optionally rooted at `root_orbit` and truncated below complex dimension `min_dim`.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simple Lie algebra label or [`RootSpace`](lie_algebras.md#mqtools.RootSpace).
- **`root_orbit`** (`str | Sequence[int] | NilpotentOrbit | None`, default `None`): Optional top orbit $\mathcal{O}_{\text{root}}$.
- **`min_dim`** (`int`, default `0`): Minimum complex orbit dimension retained.

##### Returns

- **[`OrbitHasseDiagram`](#mqtools.OrbitHasseDiagram)**: Closure Hasse diagram with FJLS and Kraft--Procesi transverse slice labels.

```python
import mqtools as mq

ohd = mq.nilpotent_orbit_hasse_diagram("B2")
print("Count:", len(ohd), "Labels:", ohd.orbits.labels)
```

```text
Count: 4 Labels: ['[5]', '[3, 1, 1]', '[2, 2, 1]', '[1, 1, 1, 1, 1]']
```

---

## 2. Classical Partitions, Collapse & Spaltenstein Duality

<a id="mqtools.get_partitions"></a>
### 2.1 `get_partitions`

```python
mqtools.get_partitions(
    n: int | str,
    algebra: str = "A",
) -> list[list[int]]
```

`get_partitions` lists all partitions of `n` satisfying the part-multiplicity parity rules of `algebra`. No parity restriction applies in type $A$, whereas even parts must have even multiplicity in types $B$ and $D$ and odd parts must have even multiplicity in type $C$.

##### Parameters

- **`n`** (`int | str`): Positive integer $N$, or a classical group or Cartan label such as `"U(4)"`, `"SU(4)"`, `"SO(6)"`, `"USp(4)"`, `"B3"` ($N = 7$), `"C3"` ($N = 6$), or `"D4"` ($N = 8$).
- **`algebra`** (`str`, default `"A"`): Classical family (`"A"`, `"B"`, `"C"`, `"D"`, `"U"`, `"SU"`, `"SO"`, `"SO_odd"`, `"USp"`, `"SO_even"`, `"USp_prime"`). Raises `ValueError` on parity mismatches (such as `get_partitions(5, "SO_even")` or `"USp(5)"`) or on abelian and trivial ranks (`"SO(2)"`, `"D1"`, `"B0"`).

##### Returns

- **`list[list[int]]`**: Admissible non-increasing integer partitions ordered from trivial `[1, ..., 1]` to principal.

```python
import mqtools as mq

print("C of 4:", mq.get_partitions(4, "C"))
print("B2:", mq.get_partitions("B2"))
```

```text
C of 4: [[1, 1, 1, 1], [2, 1, 1], [2, 2], [4]]
B2: [[1, 1, 1, 1, 1], [3, 1, 1], [2, 2, 1], [5]]
```

---

<a id="mqtools.is_partition"></a>
### 2.2 `is_partition`

```python
mqtools.is_partition(
    partition: list[int],
    algebra: str = "A",
    n: int | None = None,
    dual: bool = False,
) -> bool
```

`is_partition` checks whether `partition` is a non-increasing sequence of positive integers satisfying the sum and parity conditions of `algebra` on part multiplicities (or whether its Young transpose $\lambda^T$ satisfies those conditions when `dual=True`).

##### Parameters

- **`partition`** (`list[int]`): Integer partition $\lambda = [\lambda_1, \dots, \lambda_\ell]$.
- **`algebra`** (`str`, default `"A"`): Classical family or group label (`"A"`, `"B"`, `"C"`, `"D"`, `"SU"`, `"SO_odd"`, `"USp"`, `"SO_even"`).
- **`n`** (`int | None`, default `None`): Optional required sum $\sum_i \lambda_i = n$.
- **`dual`** (`bool`, default `False`): If `True`, check [`dual_partition(partition)`](#mqtools.dual_partition) rather than `partition` itself.

##### Returns

- **`bool`**: `True` if admissible, `False` otherwise.

```python
import mqtools as mq

print(
    mq.is_partition([3, 2, 2], "B", n=7),
    mq.is_partition([2, 2, 1], "C"),
    mq.is_partition([3, 1, 1, 1], "C", dual=True),
)
```

```text
True False True
```

---

<a id="mqtools.dual_partition"></a>
### 2.3 `dual_partition`

```python
mqtools.dual_partition(
    partition: list[int],
) -> list[int]
```

`dual_partition` computes the Young transpose (conjugate) partition $\lambda^T$ of a partition $\lambda$ of a positive integer, with parts $(\lambda^T)_j = \lvert\{i : \lambda_i \ge j\}\rvert$ for $1 \le j \le \lambda_1$.

##### Parameters

- **`partition`** (`list[int]`): Non-increasing list of positive integers (empty list returns `[]`).

##### Returns

- **`list[int]`**: Transpose partition $\lambda^T$ satisfying $\sum_j (\lambda^T)_j = \sum_i \lambda_i$.

```python
import mqtools as mq

print(mq.dual_partition([4, 2, 1]), mq.dual_partition([2, 2, 2]))
```

```text
[3, 2, 1, 1] [3, 3]
```

---

<a id="mqtools.dominates_partition"></a>
### 2.4 `dominates_partition`

```python
mqtools.dominates_partition(
    partition_a: list[int] | tuple[int, ...],
    partition_b: list[int] | tuple[int, ...],
    *,
    strict: bool = False,
) -> bool
```

`dominates_partition` tests whether `partition_a` ($\lambda$) dominates `partition_b` ($\mu$) in the partial order of dominance on partitions of the same integer, i.e.,

$$
\lambda \unrhd \mu \iff \sum_{i=1}^k \lambda_i \ge \sum_{i=1}^k \mu_i \quad \forall\, k \ge 1\,, \qquad \sum_i \lambda_i = \sum_i \mu_i\,.
$$

##### Parameters

- **`partition_a`** (`list[int] | tuple[int, ...]`): First partition $\lambda$.
- **`partition_b`** (`list[int] | tuple[int, ...]`): Second partition $\mu$.
- **`strict`** (`bool`, default `False`): If `True`, require $\lambda \unrhd \mu$ and $\lambda \ne \mu$.

##### Returns

- **`bool`**: `True` if the dominance relation holds, `False` if partial sums fail or total sums differ.

```python
import mqtools as mq

print(
    "[3,2,1] >= [2,2,2]:",
    mq.dominates_partition([3, 2, 1], [2, 2, 2]),
    "[3,1,1,1] >= [2,2,2]:",
    mq.dominates_partition([3, 1, 1, 1], [2, 2, 2]),
)
```

```text
[3,2,1] >= [2,2,2]: True [3,1,1,1] >= [2,2,2]: False
```

---

<a id="mqtools.collapse_partition"></a>
### 2.5 `collapse_partition`

```python
mqtools.collapse_partition(
    partition: list[int],
    algebra: str = "A",
) -> list[int]
```

`collapse_partition` projects any partition onto the largest admissible $B$-, $C$-, or $D$-partition $(\lambda)_{B,C,D}$ that it dominates, returning a sorted copy for type $A$.

##### Parameters

- **`partition`** (`list[int]`): Arbitrary partition $\lambda$ of $2N + 1$ (for type $B$) or $2N$ (for types $C$ and $D$).
- **`algebra`** (`str`, default `"A"`): Target classical family (`"A"`, `"B"`, `"C"`, `"D"`, or group aliases).

##### Returns

- **`list[int]`**: Collapsed partition $\lambda_{\mathcal{X}} \unlhd \lambda$ admissible for `algebra`.

##### Raises

- **`ValueError`**: If the sum of `partition` violates the parity required by `algebra` (such as an even sum for type $B$ or odd sum for types $C, D$).

```python
import mqtools as mq

print(
    "C-collapse [3,2,1]:",
    mq.collapse_partition([3, 2, 1], "C"),
    "D-collapse [4,2]:",
    mq.collapse_partition([4, 2], "D"),
)
```

```text
C-collapse [3,2,1]: [2, 2, 2] D-collapse [4,2]: [3, 3]
```

---

<a id="mqtools.spaltenstein_dual"></a>
### 2.6 `spaltenstein_dual`

```python
mqtools.spaltenstein_dual(
    partition: list[int] | tuple[int, ...],
    algebra: str = "A",
) -> list[int]
```

`spaltenstein_dual` computes the order-reversing Spaltenstein (Barbasch--Vogan) dual partition $\sigma^\vee$ inside the Langlands dual algebra $\mathfrak{g}^\vee$ ($A_{N-1} \leftrightarrow A_{N-1}$, $B_N \leftrightarrow C_N$, $D_N \leftrightarrow D_N$) via

$$
A_n:\; \sigma^\vee = \sigma^T\,, \qquad D_n:\; \sigma^\vee = (\sigma^T)_D\,, \qquad B_n:\; \sigma^\vee = \bigl((\sigma^T)^-\bigr)_C\,, \qquad C_n:\; \sigma^\vee = \bigl((\sigma \sqcup \{1\})^T\bigr)_B\,,
$$

where $\nu^-$ decreases the smallest positive part of $\nu$ by $1$ and $(\cdot)_{B,C,D}$ denotes [`collapse_partition`](#mqtools.collapse_partition). For `algebra="USp_prime"`, it computes the shifted map $\sigma \mapsto d_{B \to C}\bigl((\sigma \sqcup \{1\})_B\bigr)$ associated with $\mathrm{USp}'(2N)$.

##### Parameters

- **`partition`** (`list[int] | tuple[int, ...]`): Admissible partition of `algebra`.
- **`algebra`** (`str`, default `"A"`): Source classical algebra (`"A"`, `"B"`, `"C"`, `"D"`, `"USp_prime"`, or ranked/group aliases).

##### Returns

- **`list[int]`**: Special partition in the Langlands dual classical family.

```python
import mqtools as mq

print(
    "B -> C:",
    mq.spaltenstein_dual([3, 2, 2], "B"),
    "C -> B:",
    mq.spaltenstein_dual([4, 2], "C"),
)
```

```text
B -> C: [3, 3] C -> B: [3, 1, 1, 1, 1]
```

---

<a id="mqtools.r_o_even"></a>
### 2.7 `r_o_even`

```python
mqtools.r_o_even(
    a: int,
) -> int
```

`r_o_even` rounds `a` up to the smallest even integer $[a]_+ = 2\lceil a / 2 \rceil \ge a$, fixing the $\mathrm{SO}(2k)$ vector dimensions at alternating orthogonal nodes along $T_\rho^\sigma[G]$ chains.

##### Parameters

- **`a`** (`int`): Integer argument $a$.

##### Returns

- **`int`**: Smallest even integer $\ge a$ (`a + 1` if `a` is odd, else `a`).

```python
import mqtools as mq

print([mq.r_o_even(a) for a in (1, 2, 3, 4, 5)])
```

```text
[2, 2, 4, 4, 6]
```

---

<a id="mqtools.r_o_odd"></a>
### 2.8 `r_o_odd`

```python
mqtools.r_o_odd(
    a: int,
) -> int
```

`r_o_odd` rounds `a` up to the smallest odd integer $[a]_{\tilde{+}} = 2\lfloor a / 2 \rfloor + 1 \ge a$, setting the $\mathrm{SO}(2k+1)$ node dimensions in $B$- and $C$-type $T_\rho^\sigma[G]$ quivers.

##### Parameters

- **`a`** (`int`): Integer argument $a$.

##### Returns

- **`int`**: Smallest odd integer $\ge a$ (`a + 1` if `a` is even, else `a`).

```python
import mqtools as mq

print([mq.r_o_odd(a) for a in (0, 1, 2, 3, 4)])
```

```text
[1, 1, 3, 3, 5]
```

---

<a id="mqtools.r_usp"></a>
### 2.9 `r_usp`

```python
mqtools.r_usp(
    a: int,
) -> int
```

`r_usp` rounds `a` down to the largest even integer $[a]_- = 2\lfloor a / 2 \rfloor \le a$, fixing the $\mathrm{USp}(2k)$ gauge dimensions that alternate with orthogonal nodes along orthosymplectic $T_\rho^\sigma[G]$ chains.

##### Parameters

- **`a`** (`int`): Integer argument $a$.

##### Returns

- **`int`**: Largest even integer $\le a$ (`a - 1` if `a` is odd, else `a`).

```python
import mqtools as mq

print([mq.r_usp(a) for a in (1, 2, 3, 4, 5)])
```

```text
[0, 2, 2, 4, 4]
```

---

## 3. $T_\rho^\sigma[G]$ Linear Quivers

<a id="mqtools.t_rho_sigma"></a>
### 3.1 `t_rho_sigma`

```python
mqtools.t_rho_sigma(
    rho: list[int] | tuple[int, ...] | int | None = None,
    sigma: list[int] | tuple[int, ...] | None = None,
    algebra: str = "SU",
    n: int | None = None,
    framed: bool = True,
    *,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver
```

`t_rho_sigma` builds the 3d $\mathcal{N}=4$ Gaiotto--Witten linear quiver $T_\rho^\sigma[G]$ for any classical group $G \in \{\mathrm{SU}(N), \mathrm{SO}(2N), \mathrm{SO}(2N+1), \mathrm{USp}(2N), \mathrm{USp}'(2N)\}$ from partitions $\rho$ of $G^\vee$ and $\sigma$ of $G$ satisfying $\sigma^T > \rho$. Pairs violating the Hanany--Witten $s$-rule return an empty quiver. When every gauge node has non-negative excess (`Good`), the Higgs and Coulomb branches are intersections of nilpotent orbit closures with Slodowy slices $\mathcal{S}$, i.e.,

$$
\mathcal{M}_H\bigl(T_\rho^\sigma[G]\bigr) = \overline{\mathcal{O}}_{\rho^\vee}(G) \cap \mathcal{S}_\sigma(G)\,, \qquad \mathcal{M}_C\bigl(T_\rho^\sigma[G]\bigr) = \overline{\mathcal{O}}_{\sigma^\vee}(G^\vee) \cap \mathcal{S}_\rho(G^\vee)\,,
$$

so that 3d mirror symmetry exchanges $T_\rho^\sigma[G] \leftrightarrow T_\sigma^\rho[G^\vee]$ together with $(\dim_{\mathbb{H}}\mathcal{M}_C, \dim_{\mathbb{H}}\mathcal{M}_H)$. Every orthogonal gauge node carries the connected group $\mathrm{SO}(k)$ by default. We use `ortho_global_form` to switch orthogonal nodes (on all orthogonal vertices or per node) to $\mathrm{O}^\pm(k)$ or to the double covers $\mathrm{Spin}(k)$ and $\mathrm{Pin}^\pm(k)$. Setting `ortho_global_form="O+"` imposes the full $\mathrm{O}(k)$ projection on $\mathcal{M}_H$, whereas `framed=False` unframes unitary $\mathrm{SU}(N)$ chains.

##### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int | None`, default `None`): Partition $\rho$ in $G^\vee$ ($A$-partition of $N$ for $\mathrm{SU}(N)$, $D$-partition of $2N$ for $\mathrm{SO}(2N)$, $C$-partition of $2N$ for $\mathrm{SO}(2N+1)$ and $\mathrm{USp}'(2N)$, $B$-partition of $2N+1$ for $\mathrm{USp}(2N)$), or integer $N$ for $T[G]$ with trivial partitions.
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Partition $\sigma$ in $G$ (`[1, ..., 1]` when `None`).
- **`algebra`** (`str`, default `"SU"`): Classical family or ranked group string (`"SU"`, `"SU(4)"`, `"A3"`, `"SO_even"`, `"SO(6)"`, `"D3"`, `"SO_odd"`, `"SO(7)"`, `"B3"`, `"USp"`, `"USp(4)"`, `"C2"`, `"USp_prime"`).
- **`n`** (`int | None`, default `None`): Defining vector dimension to check against the partition sums, or `None`.
- **`framed`** (`bool`, default `True`): If `False`, unframes unitary `"SU"` quivers using `Quiver.unframe()` (raises `ValueError` on orthosymplectic families, whose flavor framing cannot be absorbed into an overall $\mathrm{U}(1)$).
- **`ortho_global_form`** (`str | Sequence[str | None] | Mapping[int, str | None] | None`, default `None`): Global group form for orthogonal gauge nodes on orthosymplectic families (`None` / `"SO"` default, `"O+"`, `"O-"`, `"Spin"`, `"Pin+"`, `"Pin-"`, `"odd_O+"`, `"even_O+"`, or per-node sequence/mapping).
- **`flavor_global_form`** (`str | Sequence[str | None] | Mapping[int, str | None] | None`, default `None`): Global group form for orthogonal flavor nodes on orthosymplectic families.

##### Returns

- **[`Quiver`](quiver.md#mqtools.Quiver)**: Linear magnetic quiver of $T_\rho^\sigma[G]$.

##### Raises

- **`ValueError`**: If `algebra`, `rho`, `sigma`, or global-form options violate family parity or rank constraints.

```python
import mqtools as mq

q = mq.t_rho_sigma([1, 1, 1, 1], [2, 1, 1], algebra="SU")
print(
    [str(nd) for nd in q.nodes],
    "dim_CB:",
    q.dim_cb,
    "dim_HB:",
    q.dim_hb,
    "status:",
    q.status,
)
```

```text
['U(1)', 'U(2)', '[U(1)]', 'U(2)', '[U(2)]'] dim_CB: 5 dim_HB: 3 status: Good
```

---

<a id="mqtools.t_su"></a>
### 3.2 `t_su`

```python
mqtools.t_su(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> Quiver
```

`t_su` builds the framed linear quiver of unitary nodes for $T_\rho^\sigma[\mathrm{SU}(N)]$. For $\rho = (\rho_1, \dots, \rho_\ell)$ and $\sigma^T = (\sigma_1^T, \dots, \sigma_{\ell''}^T)$, the gauge ranks $\mathrm{U}(N_j)$ and flavor multiplicities $[\mathrm{U}(M_j)]$ along the $\ell - 1$ slots are

$$
N_j = \sum_{k=j+1}^{\ell} \rho_k - \sum_{k=j+1}^{\ell''} \sigma_k^T\,, \qquad M_j = \sigma_j^T - \sigma_{j+1}^T \qquad (j = 1, \dots, \ell - 1)\,,
$$

with boundary slots of rank $N_j = 0$ omitted. Passing an integer `t_su(N)` sets $\rho = \sigma = [1^N]$ and constructs the self-mirror tail $T[\mathrm{SU}(N)] = \mathrm{U}(1) - \mathrm{U}(2) - \dots - \mathrm{U}(N-1) - [\mathrm{U}(N)]$, where $\dim_{\mathbb{H}}\mathcal{M}_C = \dim_{\mathbb{H}}\mathcal{M}_H = \frac{1}{2}N(N-1)$.

##### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int`): Partition $\rho \vdash N$, or positive integer $N$.
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Partition $\sigma \vdash N$ (`[1, ..., 1]` when `None`, or $\rho$ in the three-argument call `t_su(N, rho, sigma)`).
- **`_sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Optional partition $\sigma$ in `t_su(N, rho, sigma)`.
- **`n`** (`int | None`, default `None`): Expected integer $N$ checked against the partition sum, or `None`.

##### Returns

- **[`Quiver`](quiver.md#mqtools.Quiver)**: Framed unitary linear quiver with `graph_type == "A"`.

```python
import mqtools as mq

q = mq.t_su(4)
print([str(nd) for nd in q.nodes], "dim_CB:", q.dim_cb, "dim_HB:", q.dim_hb)
```

```text
['U(1)', 'U(2)', 'U(3)', '[U(4)]'] dim_CB: 6 dim_HB: 6
```

---

<a id="mqtools.t_so_even"></a>
### 3.3 `t_so_even`

```python
mqtools.t_so_even(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver
```

`t_so_even` constructs the linear quiver of alternating orthosymplectic nodes for $T_\rho^\sigma[\mathrm{SO}(2N)]$, where both $\rho$ and $\sigma$ are admissible $D$-partitions of $2N$ (every even part occurs with even multiplicity).

##### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int`): $D$-partition $\rho \vdash 2N$, or even integer $2N$.
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): $D$-partition $\sigma \vdash 2N$ (`[1, ..., 1]` when `None`).
- **`_sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Optional partition $\sigma$ in `t_so_even(2N, rho, sigma)`.
- **`n`** (`int | None`, default `None`): Expected value of $2N$ checked against the partition sums, or `None`.
- **`ortho_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal gauge nodes (`None` / `"SO"` or `"O+"`, `"Spin"`, etc.).
- **`flavor_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal flavor nodes.

##### Returns

- **[`Quiver`](quiver.md#mqtools.Quiver)**: Framed orthosymplectic linear quiver with `graph_type == "OS"`.

```python
import mqtools as mq

q = mq.t_so_even([1, 1, 1, 1, 1, 1], [2, 2, 1, 1], ortho_global_form="O+")
print([str(nd) for nd in q.nodes], "dim_CB:", q.dim_cb, "dim_HB:", q.dim_hb)
```

```text
['O+(2)', 'USp(2)', 'O+(4)', '[USp(2)]', 'USp(2)', '[SO(2)]'] dim_CB: 5 dim_HB: 3
```

---

<a id="mqtools.t_so_odd"></a>
### 3.4 `t_so_odd`

```python
mqtools.t_so_odd(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver
```

`t_so_odd` constructs the linear quiver of alternating orthosymplectic nodes for $T_\rho^\sigma[\mathrm{SO}(2N+1)]$, parametrized by a $C$-partition $\rho \vdash 2N$ in $\mathfrak{g}^\vee = \mathfrak{usp}(2N)$ and a $B$-partition $\sigma \vdash 2N + 1$ in $\mathfrak{g} = \mathfrak{so}(2N+1)$.

##### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int`): $C$-partition $\rho \vdash 2N$ (odd parts have even multiplicity), or integer $2N + 1$ (or $2N$).
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): $B$-partition $\sigma \vdash 2N + 1$ (even parts have even multiplicity; `[1, ..., 1]` when `None`).
- **`_sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Optional partition $\sigma$ in `t_so_odd(2N + 1, rho, sigma)`.
- **`n`** (`int | None`, default `None`): Expected rank parameter checked against the input partitions, or `None`.
- **`ortho_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form on orthogonal gauge nodes (`None` or `"SO"` selects Variant II, whereas `"O+"` selects Variant I of `arXiv:1410.1548`; 3d mirror symmetry with $T_\sigma^\rho[\mathrm{USp}(2N)]$ exchanges Variant I and Variant II rather than setting `"O+"` on both sides).
- **`flavor_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal flavor nodes.

##### Returns

- **[`Quiver`](quiver.md#mqtools.Quiver)**: Framed orthosymplectic linear quiver with `graph_type == "OS"`.

```python
import mqtools as mq

q = mq.t_so_odd([2, 2, 2], [1, 1, 1, 1, 1, 1, 1], ortho_global_form="O+")
print(
    [str(nd) for nd in q.nodes],
    "status:",
    q.status,
    "dim_CB:",
    q.dim_cb,
    "dim_HB:",
    q.dim_hb,
)
```

```text
['O+(3)', 'USp(4)', '[SO(7)]'] status: Good dim_CB: 3 dim_HB: 7
```

---

<a id="mqtools.t_usp"></a>
### 3.5 `t_usp`

```python
mqtools.t_usp(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver
```

`t_usp` constructs the linear quiver of alternating orthosymplectic nodes for $T_\rho^\sigma[\mathrm{USp}(2N)]$, parametrized by a $B$-partition $\rho \vdash 2N + 1$ in $\mathfrak{g}^\vee = \mathfrak{so}(2N+1)$ and a $C$-partition $\sigma \vdash 2N$ in $\mathfrak{g} = \mathfrak{usp}(2N)$.

##### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int`): $B$-partition $\rho \vdash 2N + 1$ (even parts have even multiplicity), or integer $2N$ (or $2N + 1$).
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): $C$-partition $\sigma \vdash 2N$ (odd parts have even multiplicity; `[1, ..., 1]` when `None`).
- **`_sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Optional partition $\sigma$ in `t_usp(2N, rho, sigma)`.
- **`n`** (`int | None`, default `None`): Expected rank parameter checked against the input partitions, or `None`.
- **`ortho_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal gauge nodes.
- **`flavor_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal flavor nodes.

##### Returns

- **[`Quiver`](quiver.md#mqtools.Quiver)**: Framed orthosymplectic linear quiver with `graph_type == "OS"`.

```python
import mqtools as mq

q = mq.t_usp([1, 1, 1, 1, 1], [2, 1, 1], ortho_global_form="O+")
print(
    [str(nd) for nd in q.nodes],
    "status:",
    q.status,
    "dim_CB:",
    q.dim_cb,
    "dim_HB:",
    q.dim_hb,
)
```

```text
['O+(2)', 'USp(2)', '[SO(1)]', 'O+(3)', '[USp(2)]'] status: Good dim_CB: 3 dim_HB: 2
```

---

<a id="mqtools.t_usp_prime"></a>
### 3.6 `t_usp_prime`

```python
mqtools.t_usp_prime(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver
```

`t_usp_prime` constructs the shifted orthosymplectic linear quiver $T_\rho^\sigma[\mathrm{USp}'(2N)]$, parametrized by two $C$-partitions $\rho, \sigma \vdash 2N$ whose odd parts have even multiplicity. Under 3d mirror symmetry within the $\mathrm{USp}'(2N)$ family, exchanging $(\rho, \sigma) \leftrightarrow (\sigma, \rho)$ swaps electric $\mathrm{O}/\mathrm{SO}$ projections with magnetic $\mathbb{Z}_2$ topological gaugings (Variant I $\leftrightarrow$ Variant II of `arXiv:1410.1548`). For small partitions such as $\rho = \sigma = [1^{2N}]$, the quiver is `"Bad"` ($e = -1$) and undergoes incomplete Higgsing.

##### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int`): $C$-partition $\rho \vdash 2N$, or even integer $2N$.
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): $C$-partition $\sigma \vdash 2N$ (`[1, ..., 1]` when `None`).
- **`_sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Optional partition $\sigma$ in `t_usp_prime(2N, rho, sigma)`.
- **`n`** (`int | None`, default `None`): Expected value of $2N$ checked against the partition sums, or `None`.
- **`ortho_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal gauge nodes.
- **`flavor_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal flavor nodes.

##### Returns

- **[`Quiver`](quiver.md#mqtools.Quiver)**: Framed orthosymplectic linear quiver with `graph_type == "OS"`.

```python
import mqtools as mq

q = mq.t_usp_prime([2, 2, 2], [2, 2, 1, 1], ortho_global_form="O+")
print(
    [str(nd) for nd in q.nodes],
    "status:",
    q.status,
    "dim_CB:",
    q.dim_cb,
    "dim_HB:",
    q.dim_hb,
)
```

```text
['O+(1)', 'USp(2)', '[SO(2)]', 'O+(3)', '[USp(2)]'] status: Good dim_CB: 2 dim_HB: 3
```

---

<a id="mqtools.slodowy_quiver"></a>
### 3.7 `slodowy_quiver`

```python
mqtools.slodowy_quiver(
    algebra: Any,
    orbit_top: Any = None,
    orbit_bottom: Any = None,
    *,
    quiver_type: str = "magnetic",
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver
```

`slodowy_quiver` constructs a $3\text{d}\ \mathcal{N}=4$ quiver whose Coulomb branch (`quiver_type="magnetic"`) or Higgs branch (`quiver_type="electric"`) realizes the Slodowy slice intersection $\mathcal{S}_{\text{top},\text{bottom}} = \overline{\mathcal{O}}_{\text{top}} \cap \mathcal{S}_{\text{bottom}}$ inside `algebra` (defaulting `orbit_top` to the principal orbit and `orbit_bottom` to the zero orbit when omitted, and returning the normalization on non-normal closures). For `quiver_type="magnetic"`, single-cone realizations cover all dominating pairs in $A_r$ through $T_\rho^\sigma[\mathrm{SU}(r+1)]$; special $\mathcal{O}_{\text{top}}$ pairs (mapped to $T_\rho^\sigma[G^\vee]$ by Spaltenstein duality), minimal orbits, and single-cone covering slices in $B_r, C_r, D_r$; and minimal orbits, all $G_2$ orbits, $F_4:\tilde{A}_1$, height-$2$ orbits ($2A_1$ in $E_{6,7,8}$ and $(3A_1)''$ in $E_7$), and single-cone covering slices in exceptional algebras. For `quiver_type="electric"`, single-quiver Higgs-branch realizations cover all pairs in $A_r$, special $\mathcal{O}_{\text{top}}$ pairs in $B_r, C_r, D_r$, and principal-to-subregular slices in $E_{6,7,8}$.

##### Parameters

- **`algebra`** (`str | RootSpace`): Lie algebra or classical group label (`"SU(4)"`, `"A3"`, `"SO(7)"`, `"E6"`, etc.).
- **`orbit_top`** (`str | Sequence[int] | NilpotentOrbit | None`, default `None`): Ambient orbit closure $\overline{\mathcal{O}}_{\text{top}}$ (`None` selects the principal orbit).
- **`orbit_bottom`** (`str | Sequence[int] | NilpotentOrbit | None`, default `None`): Base orbit $\mathcal{O}_{\text{bottom}}$ defining the transverse Slodowy slice (`None` selects the zero orbit).
- **`quiver_type`** (`str`, default `"magnetic"`): Select `"magnetic"` (realizing $\mathcal{S}_{\text{top},\text{bottom}}$ on $\mathcal{M}_C$) or `"electric"` (realizing $\mathcal{S}_{\text{top},\text{bottom}}$ on $\mathcal{M}_H$).
- **`ortho_global_form`**, **`flavor_global_form`** (`OrthoGlobalFormSpec`, default `None`): Orthogonal global group forms forwarded to orthosymplectic $T_\rho^\sigma[G]$ chains.

##### Returns

- **[`Quiver`](quiver.md#mqtools.Quiver)**: Magnetic or electric quiver for $\overline{\mathcal{O}}_{\text{top}} \cap \mathcal{S}_{\text{bottom}}$.

```python
import mqtools as mq

sq = mq.slodowy_quiver("SU(4)", [3, 1], [2, 1, 1])
print([str(n) for n in sq.nodes], "dim_CB:", int(sq.dim_cb), "dim_HB:", int(sq.dim_hb))
```

```text
['U(1)', '[U(1)]', 'U(1)', '[U(2)]'] dim_CB: 2 dim_HB: 2
```

!!! note "Deprecated `t_*_ranks` Functions"
    The rank-tuple functions `t_*_ranks` in `mqtools.generation` are deprecated and issue a `DeprecationWarning`; use [`t_rho_sigma`](#mqtools.t_rho_sigma) or the group-specific functions in Section 3 to build [`Quiver`](quiver.md#mqtools.Quiver) objects.
