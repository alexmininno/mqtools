# API Reference: Nilpotent Orbits & $T_\rho^\sigma[G]$

This reference documents classical and Bala--Carter exceptional nilpotent orbit classifications, Jacobson--Morozov $\mathfrak{sl}(2)$-triple branching, partition combinatorics, Barbasch--Vogan--Spaltenstein duality, and $T_\rho^\sigma[G]$ linear magnetic quiver constructors. For worked derivations and mirror-symmetry checks, see [11. Nilpotent Orbits & $T_\rho^\sigma[G]$ Theories](../guides/11_nilpotent_orbits.md), [Quiver Facade](quiver.md#mqtools.Quiver), and [Lie Algebras, Representations & Global Groups](lie_algebras.md).

---

## 1. Nilpotent Orbit Classes & Catalogs

<a id="mqtools.NilpotentOrbit"></a>
### `NilpotentOrbit`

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

Algebraic descriptor of a nilpotent coadjoint orbit $\mathcal{O}_e \subset \mathfrak{g}$ in a classical or exceptional simple Lie algebra $\mathfrak{g}$, storing its Bala--Carter or partition label, complex dimension $\dim_{\mathbb{C}}\mathcal{O}_e$, Bourbaki weighted Dynkin diagram $d = [d_1, \dots, d_r]$ with $d_i \in \{0, 1, 2\}$, reductive centralizer $\mathfrak{f} \subset \mathfrak{c}_{\mathfrak{g}}(e)$, classical Jordan block partition $\lambda$, and optional $D_{2m}$ very-even spinor tag (`"I"` or `"II"`).

Key read-only properties on `NilpotentOrbit` include `.algebra`, `.label`, `.dim` (alias `.dimension`), `.quaternionic_dim` equal to $\dim_{\mathbb{H}}\overline{\mathcal{O}}_e = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{O}_e$, `.weighted_dynkin`, `.centralizer`, `.centralizer_dim` equal to $\dim\mathfrak{c}_{\mathfrak{g}}(e) = \dim\mathfrak{g} - \dim_{\mathbb{C}}\mathcal{O}_e$, `.partition`, `.spinor`, `.is_even` (`True` when $d_i \in \{0, 2\}$ for all $i$), and `.is_special` (Lusztig specialness). Instances also expose `.plot_dynkin(...)` and `.save(path, format=None)`.

#### Parameters

- **`algebra`** (`str`): Canonical Cartan--Killing label of $\mathfrak{g}$ (such as `"A3"`, `"D4"`, or `"E6"`).
- **`label`** (`str`): Bala--Carter label (for exceptional algebras) or formatted partition string (with `^I` / `^II` suffix on very-even $D_{2m}$ orbits).
- **`dim`** (`int`): Complex dimension $\dim_{\mathbb{C}}\mathcal{O}_e$ (an even non-negative integer).
- **`weighted_dynkin`** (`list[int]`): Weighted Dynkin labels $[d_1, \dots, d_r]$ in Bourbaki node ordering.
- **`centralizer`** (`str`, default `"-"`): Canonical Cartan label of the reductive part $\mathfrak{f}$ of the centralizer $\mathfrak{c}_{\mathfrak{g}}(e)$, or `"-"` when trivial.
- **`partition`** (`list[int] | None`, default `None`): Jordan block partition $\lambda$ for classical algebras, or `None` for exceptional algebras.
- **`spinor`** (`str | None`, default `None`): Spinor branch `"I"` or `"II"` for very-even $D_{2m}$ partitions, or `None` otherwise.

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

#### Jacobson--Morozov Branching & Closure Dominance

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

Evaluate the Jacobson--Morozov $\mathfrak{sl}(2)$-triple embedding $\varphi_e : \mathfrak{sl}(2) \hookrightarrow \mathfrak{g}$, representation branching into [`RepSum`](lie_algebras.md#mqtools.RepSum) summands, Barbasch--Vogan--Spaltenstein duality into $\mathfrak{g}^\vee$ (for both classical partitions and exceptional Bala--Carter tables on $G_2, F_4, E_6, E_7, E_8$), and Zariski closure containment $\mathcal{O}_{\text{other}} \subset \overline{\mathcal{O}}_{\text{self}}$ (including $D_{2m}$ very-even spinor parity and Lawther--Spaltenstein closure posets over $G_2, F_4, E_6, E_7, E_8$). Under $\mathfrak{g} \downarrow \mathfrak{sl}(2)_e = \bigoplus_k V_{j_k}$, the complex orbit dimension satisfies

$$
\dim_{\mathbb{C}}\mathcal{O}_e = \dim\mathfrak{g} - \dim\mathfrak{c}_{\mathfrak{g}}(e)\,,
$$

where $\dim\mathfrak{c}_{\mathfrak{g}}(e)$ equals the number of $\mathfrak{sl}(2)_e$ irreducible summands in `branch_sl2_adjoint()`.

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

---

<a id="mqtools.NilpotentOrbitList"></a>
### `NilpotentOrbitList`

```python
class mqtools.NilpotentOrbitList(
    orbits: list[NilpotentOrbit] | None = None,
    algebra: str = "",
)
```

Ordered `list` subclass holding [`NilpotentOrbit`](#mqtools.NilpotentOrbit) instances in caller insertion order (reverse-lexicographic partition order on classical catalogs and ascending complex dimension on exceptional catalogs returned by [`mq.nilpotent_orbits`](#mqtools.nilpotent_orbits)), supporting integer indexing, slice lookup, Bala--Carter string lookup (`orbs["G2(a1)"]`), and partition lookup (`orbs[[3, 1]]`, raising `ValueError` on ambiguous bare very-even $D_{2k}$ partitions so `^I` or `^II` must be specified).

Key properties and methods on `NilpotentOrbitList` include `.labels`, `.partitions`, `.by_label`, `.zero` ($\dim_{\mathbb{C}} = 0$), `.minimal` (unique or lowest-index minimal non-zero orbit), `.subregular`, `.principal` (alias `.regular`), `.by_dim(target_dim)`, and `.save(path, format=None)`.

#### Parameters

- **`orbits`** (`list[NilpotentOrbit] | None`, default `None`): Initial sequence of [`NilpotentOrbit`](#mqtools.NilpotentOrbit) instances.
- **`algebra`** (`str`, default `""`): Parent Cartan--Killing Lie algebra identifier.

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
### `NilpotentOrbitCatalog`

```python
class mqtools.NilpotentOrbitCatalog()
```

Stateless catalog class aggregating classical partition-based nilpotent orbit constructors, exceptional Bala--Carter lookup tables, $\mathfrak{sl}(2)$-triple projection matrices, and transitive-reduced closure Hasse diagram builders.

Key class and static methods on `NilpotentOrbitCatalog` include `.get_orbits(algebra)`, `.get_orbit(algebra, label_or_partition, spinor=None)`, `.get_classical_partitions(n)`, `.get_exceptional_orbits()` (mapping each exceptional algebra to non-trivial `{label: dim}` pairs, excluding the trivial `'0'` orbit), `.dim_su(...)`, `.dim_so(...)`, `.dim_usp(...)`, `.identify_orbit(algebra, target_dim)`, `.identify_classical(algebra, n_or_target_dim, target_dim=None)`, `.identify_exceptional(algebra, target_dim)`, `.closure_hasse_diagram(algebra, root_orbit=None, min_dim=0)` (returning a `networkx.DiGraph` whose covering edges carry Kraft--Procesi `slice` annotations on type-$A$ posets), `.weighted_dynkin_diagram(...)`, `.sl2_projection_matrix(...)`, and `.branch_sl2_irrep(...)`.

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
### `EXCEPTIONAL_ORBITS`

```python
mqtools.EXCEPTIONAL_ORBITS: dict[str, dict[str, dict[str, Any]]]
```

Read-only dictionary mapping each exceptional simple Lie algebra (`"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"`) to an ordered Bala--Carter table `{label: {"dim": complex_dim, "d": weighted_dynkin_bourbaki, "f": centralizer}}`. The orbit counts for the five exceptional algebras are $5$ ($G_2$), $16$ ($F_4$), $21$ ($E_6$), $45$ ($E_7$), and $70$ ($E_8$).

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
### `nilpotent_orbits`

```python
mqtools.nilpotent_orbits(
    algebra: str | RootSpace,
) -> NilpotentOrbitList
```

Enumerate all nilpotent orbits of a simple classical or exceptional Lie algebra $\mathfrak{g}$, ordered by reverse-lexicographic partition order on classical families ($A_r, B_r, C_r, D_r$) and by ascending complex dimension on exceptional families ($G_2, F_4, E_6, E_7, E_8$), including distinct `^I` and `^II` spinor orbits for very-even partitions of $\mathfrak{so}(4m)$.

#### Parameters

- **`algebra`** (`str | RootSpace`): Cartan--Killing string (`"A3"`, `"B3"`, `"C3"`, `"D4"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"`), physics group name (`"SU(4)"`, `"SO(8)"`, `"USp(6)"`), or [`RootSpace`](lie_algebras.md#mqtools.RootSpace) instance.

#### Returns

- **[`NilpotentOrbitList`](#mqtools.NilpotentOrbitList)**: Complete list of nilpotent orbits of `algebra`.

#### Raises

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
### `get_nilpotent_orbit`

```python
mqtools.get_nilpotent_orbit(
    algebra: str | RootSpace,
    label_or_partition: str | list[int] | tuple[int, ...] | NilpotentOrbit,
    *,
    spinor: str | int | None = None,
) -> NilpotentOrbit
```

Retrieve a single [`NilpotentOrbit`](#mqtools.NilpotentOrbit) of `algebra` by Bala--Carter string label (such as `"2A2"` or `"G2(a1)"`) or classical Jordan block partition (such as `[3, 2, 2]` or `[2, 2, 2, 2]`).

#### Parameters

- **`algebra`** (`str | RootSpace`): Simple Lie algebra identifier or [`RootSpace`](lie_algebras.md#mqtools.RootSpace).
- **`label_or_partition`** (`str | list[int] | tuple[int, ...] | NilpotentOrbit`): Bala--Carter label, classical integer partition, or existing `NilpotentOrbit`.
- **`spinor`** (`str | int | None`, default `None`): Spinor branch selector (`"I"`, `"II"`, `1`, or `2`) disambiguating very-even $D_{2m}$ partitions whose parts are all even; defaults to `"I"` when omitted.

#### Returns

- **[`NilpotentOrbit`](#mqtools.NilpotentOrbit)**: Resolved nilpotent orbit descriptor.

#### Raises

- **`ValueError`**: If the label, partition parity, or `spinor` tag is invalid for `algebra`.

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
### `identify_nilpotent_orbit`

```python
mqtools.identify_nilpotent_orbit(
    algebra: str | RootSpace,
    target_dim: int,
    *,
    n: int | None = None,
) -> NilpotentOrbitList
```

Return all nilpotent orbits in a classical or exceptional Lie algebra $\mathfrak{g}$ whose complex dimension equals `target_dim` ($\dim_{\mathbb{C}}\mathcal{O}_e = 2\dim_{\mathbb{H}}\overline{\mathcal{O}}_e$).

#### Parameters

- **`algebra`** (`str | RootSpace`): Ranked Lie algebra (`"E6"`, `"D4"`, `"SU(5)"`), bare classical family (`"A"`, `"B"`, `"C"`, `"D"` when `n` is supplied), or [`RootSpace`](lie_algebras.md#mqtools.RootSpace).
- **`target_dim`** (`int`): Target complex dimension $\dim_{\mathbb{C}}\mathcal{O}_e$.
- **`n`** (`int | None`, default `None`): Defining vector representation dimension $N$ when `algebra` is a bare classical family code.

#### Returns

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
### `identify_classical`

```python
mqtools.identify_classical(
    algebra: str,
    n_or_target_dim: int,
    target_dim: int | None = None,
) -> NilpotentOrbitList
```

Identify classical nilpotent orbits matching a target complex dimension, accepting either `(ranked_algebra, target_dim)` (such as `("D4", 10)`) or `(family, n, target_dim)` where `n` is the defining vector dimension $N$ (such as `("D", 8, 10)`).

#### Parameters

- **`algebra`** (`str`): Ranked classical algebra (`"A3"`, `"B3"`, `"C3"`, `"D4"`, `"SO(8)"`) or bare classical family (`"A"`, `"B"`, `"C"`, `"D"`, `"SU"`, `"SO"`, `"USp"`).
- **`n_or_target_dim`** (`int`): Defining vector dimension $N$ when `target_dim` is provided, or target complex dimension when `algebra` already carries a rank.
- **`target_dim`** (`int | None`, default `None`): Target complex dimension when `n_or_target_dim` specifies $N$.

#### Returns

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
### `classical_partition_to_weighted_dynkin`

```python
mqtools.classical_partition_to_weighted_dynkin(
    algebra: str,
    partition: list[int] | tuple[int, ...],
    slansky: bool = False,
    spinor: str | int = "I",
) -> list[int]
```

Compute the weighted Dynkin diagram $[d_1, \dots, d_r]$ with $d_i \in \{0, 1, 2\}$ of a classical nilpotent orbit from the $\mathfrak{sl}(2)$ Cartan weights $\{p - 1, p - 3, \dots, -(p - 1)\}$ of each Jordan block $p \in \lambda$.

#### Parameters

- **`algebra`** (`str`): Classical Cartan label or family (`"A"`, `"B"`, `"C"`, `"D"`, `"B3"`, `"D4"`, `"SU(4)"`, `"SO(7)"`, `"USp(6)"`).
- **`partition`** (`list[int] | tuple[int, ...]`): Admissible classical partition $\lambda$.
- **`slansky`** (`bool`, default `False`): If `True`, permute the returned labels from Bourbaki to Slansky node ordering.
- **`spinor`** (`str | int`, default `"I"`): Spinor branch (`"I"` or `"II"`) selecting which spinor root receives weight $2$ on very-even $D_{2m}$ partitions.

#### Returns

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
### `dim_su`

```python
mqtools.dim_su(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int
```

Evaluate the complex dimension of the type-$A$ nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{su}(N)$ associated with a partition $\lambda \vdash N$, given in terms of the transpose partition $\lambda^T = (s_1, s_2, \dots)$ by

$$
\dim_{\mathbb{C}}\mathcal{O}_\lambda^{\mathfrak{su}(N)} = N^2 - \sum_i s_i^2\,.
$$

#### Parameters

- **`n_or_partition`** (`int | list[int] | tuple[int, ...]`): Partition $\lambda \vdash N$, or integer $N$ when `partition` is passed as the second argument.
- **`partition`** (`list[int] | tuple[int, ...] | None`, default `None`): Partition $\lambda \vdash N$ when the first argument is $N$.

#### Returns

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
### `dim_so`

```python
mqtools.dim_so(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int
```

Evaluate the complex dimension of the orthogonal nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{so}(N)$ ($B_r$ for $N = 2r + 1$, $D_r$ for $N = 2r$) from $\lambda^T = (s_1, s_2, \dots)$ and the number $c_{\text{odd}}(\lambda)$ of odd parts of $\lambda$,

$$
\dim_{\mathbb{C}}\mathcal{O}_\lambda^{\mathfrak{so}(N)} = \frac{1}{2}\left(N^2 - N - \sum_i s_i^2 + c_{\text{odd}}(\lambda)\right)\,.
$$

#### Parameters

- **`n_or_partition`** (`int | list[int] | tuple[int, ...]`): Admissible $B$- or $D$-partition $\lambda \vdash N$, or integer $N$ when `partition` is passed second.
- **`partition`** (`list[int] | tuple[int, ...] | None`, default `None`): Admissible orthogonal partition $\lambda \vdash N$ when the first argument is $N$.

#### Returns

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
### `dim_usp`

```python
mqtools.dim_usp(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int
```

Evaluate the complex dimension of the symplectic nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{usp}(2r)$ ($N = 2r$) from $\lambda^T = (s_1, s_2, \dots)$ and the number $c_{\text{odd}}(\lambda)$ of odd parts of $\lambda$,

$$
\dim_{\mathbb{C}}\mathcal{O}_\lambda^{\mathfrak{usp}(2r)} = \frac{1}{2}\left((2r)^2 + 2r - \sum_i s_i^2 - c_{\text{odd}}(\lambda)\right)\,.
$$

#### Parameters

- **`n_or_partition`** (`int | list[int] | tuple[int, ...]`): Admissible $C$-partition $\lambda \vdash 2r$, or even integer $2r$ when `partition` is passed second.
- **`partition`** (`list[int] | tuple[int, ...] | None`, default `None`): Admissible $C$-partition $\lambda \vdash 2r$ when the first argument is $2r$.

#### Returns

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

## 2. Classical Partitions, Collapse & Spaltenstein Duality

<a id="mqtools.get_partitions"></a>
### `get_partitions`

```python
mqtools.get_partitions(
    n: int | str,
    algebra: str = "A",
) -> list[list[int]]
```

Enumerate all admissible classical partitions of `n` obeying the Cartan parity multiplicity constraints of `algebra`: unrestricted for type $A$, even parts of even multiplicity for types $B$ and $D$, and odd parts of even multiplicity for type $C$.

#### Parameters

- **`n`** (`int | str`): Positive integer total $N$, or a ranked classical group/Cartan string such as `"U(4)"` ($N = 4$), `"SU(4)"` ($N = 4$), `"SO(6)"` ($N = 6$), `"USp(4)"` ($N = 4$), `"B3"` ($N = 7$), `"C3"` ($N = 6$), or `"D4"` ($N = 8$).
- **`algebra`** (`str`, default `"A"`): Classical family (`"A"`, `"B"`, `"C"`, `"D"`, `"U"`, `"SU"`, `"SO"`, `"SO_odd"`, `"USp"`, `"SO_even"`, `"USp_prime"`), validated for parity and semisimplicity (raising `ValueError` on parity mismatches such as `get_partitions(5, "SO_even")` or `"USp(5)"`, and on abelian/trivial specs such as `"SO(2)"`, `"D1"`, or `"B0"`).

#### Returns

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
### `is_partition`

```python
mqtools.is_partition(
    partition: list[int],
    algebra: str = "A",
    n: int | None = None,
    dual: bool = False,
) -> bool
```

Check whether `partition` is a non-increasing positive integer sequence satisfying the sum and parity multiplicity constraints of `algebra` (or whether its Young transpose $\lambda^T$ satisfies those constraints when `dual=True`).

#### Parameters

- **`partition`** (`list[int]`): Candidate integer partition $\lambda = [\lambda_1, \dots, \lambda_\ell]$.
- **`algebra`** (`str`, default `"A"`): Classical family or group identifier (`"A"`, `"B"`, `"C"`, `"D"`, `"SU"`, `"SO_odd"`, `"USp"`, `"SO_even"`).
- **`n`** (`int | None`, default `None`): Optional required partition sum $\sum_i \lambda_i = n$.
- **`dual`** (`bool`, default `False`): If `True`, test admissibility of [`dual_partition(partition)`](#mqtools.dual_partition) rather than `partition` itself.

#### Returns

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
### `dual_partition`

```python
mqtools.dual_partition(
    partition: list[int],
) -> list[int]
```

Compute the Young transpose (conjugate) partition $\lambda^T$ of a positive integer partition $\lambda$, with parts $(\lambda^T)_j = \lvert\{i : \lambda_i \ge j\}\rvert$ for $1 \le j \le \lambda_1$.

#### Parameters

- **`partition`** (`list[int]`): Non-increasing list of positive integers (empty list returns `[]`).

#### Returns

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
### `dominates_partition`

```python
mqtools.dominates_partition(
    partition_a: list[int] | tuple[int, ...],
    partition_b: list[int] | tuple[int, ...],
    *,
    strict: bool = False,
) -> bool
```

Test whether `partition_a` ($\lambda$) dominates `partition_b` ($\mu$) in the partial dominance order on partitions of the same integer,

$$
\lambda \unrhd \mu \iff \sum_{i=1}^k \lambda_i \ge \sum_{i=1}^k \mu_i \quad \forall\, k \ge 1\,, \qquad \sum_i \lambda_i = \sum_i \mu_i\,.
$$

#### Parameters

- **`partition_a`** (`list[int] | tuple[int, ...]`): Candidate dominating partition $\lambda$.
- **`partition_b`** (`list[int] | tuple[int, ...]`): Candidate dominated partition $\mu$.
- **`strict`** (`bool`, default `False`): If `True`, require $\lambda \unrhd \mu$ and $\lambda \ne \mu$.

#### Returns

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
### `collapse_partition`

```python
mqtools.collapse_partition(
    partition: list[int],
    algebra: str = "A",
) -> list[int]
```

Compute the unique maximal admissible $B$-, $C$-, or $D$-partition dominated by `partition` under Collingwood--McGovern Lemma 6.3.3 (returning a sorted copy for type $A$).

#### Parameters

- **`partition`** (`list[int]`): Arbitrary partition $\lambda$ of $2N + 1$ (for type $B$) or $2N$ (for types $C$ and $D$).
- **`algebra`** (`str`, default `"A"`): Target classical family (`"A"`, `"B"`, `"C"`, `"D"`, or group aliases).

#### Returns

- **`list[int]`**: Collapsed partition $\lambda_{\mathcal{X}} \unlhd \lambda$ admissible for `algebra`.

#### Raises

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
### `spaltenstein_dual`

```python
mqtools.spaltenstein_dual(
    partition: list[int] | tuple[int, ...],
    algebra: str = "A",
) -> list[int]
```

Evaluate the Barbasch--Vogan--Spaltenstein order-reversing map $d_{\mathrm{BV}} : \mathcal{P}_{\mathcal{X}}(N) \to \mathcal{P}_{\mathcal{X}^\vee}(N^\vee)$ from admissible partitions of $\mathfrak{g}$ to special partitions of the Langlands dual algebra $\mathfrak{g}^\vee$ ($A_{N-1} \leftrightarrow A_{N-1}$, $B_N \to C_N$, $C_N \to B_N$, $D_N \leftrightarrow D_N$), together with the orientifold-shifted map $\mathrm{USp}'(2N) \to \mathrm{USp}(2N)$ sending $\sigma \mapsto d_{B \to C}((\sigma \sqcup \{1\})_B)$ when `algebra="USp_prime"`.

#### Parameters

- **`partition`** (`list[int] | tuple[int, ...]`): Admissible partition of `algebra`.
- **`algebra`** (`str`, default `"A"`): Source classical algebra (`"A"`, `"B"`, `"C"`, `"D"`, `"USp_prime"`, or ranked/group aliases).

#### Returns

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
### `r_o_even`

```python
mqtools.r_o_even(
    a: int,
) -> int
```

Compute the even-orthogonal rank-rounding map $r_{\mathrm{O,even}}(a) = 2\lceil a / 2 \rceil$, returning the smallest even integer greater than or equal to `a` used when assigning $\mathrm{SO}(2k)$ / $\mathrm{O}(2k)$ gauge node dimensions along orthosymplectic $T_\rho^\sigma[G]$ chains.

#### Parameters

- **`a`** (`int`): Raw integer dimension parameter.

#### Returns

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
### `r_o_odd`

```python
mqtools.r_o_odd(
    a: int,
) -> int
```

Compute the odd-orthogonal rank-rounding map $r_{\mathrm{O,odd}}(a) = 2\lfloor a / 2 \rfloor + 1$, returning the smallest odd integer greater than or equal to `a` used for $\mathrm{SO}(2k+1)$ / $\mathrm{O}(2k+1)$ gauge slots along $T_\rho^\sigma[\mathrm{SO}(2N+1)]$, $T_\rho^\sigma[\mathrm{USp}(2N)]$, and $T_\rho^\sigma[\mathrm{USp}'(2N)]$ chains.

#### Parameters

- **`a`** (`int`): Raw integer dimension parameter.

#### Returns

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
### `r_usp`

```python
mqtools.r_usp(
    a: int,
) -> int
```

Compute the symplectic rank-rounding map $r_{\mathrm{USp}}(a) = 2\lfloor a / 2 \rfloor$, returning the largest even integer less than or equal to `a` used when assigning $\mathrm{USp}(2k)$ gauge node dimensions along orthosymplectic $T_\rho^\sigma[G]$ chains.

#### Parameters

- **`a`** (`int`): Raw integer dimension parameter.

#### Returns

- **`int`**: Largest even integer $\le a$ (`a - 1` if `a` is odd, else `a`).

```python
import mqtools as mq

print([mq.r_usp(a) for a in (1, 2, 3, 4, 5)])
```

```text
[0, 2, 2, 4, 4]
```

---

## 3. $T_\rho^\sigma[G]$ Linear Quiver Builders

<a id="mqtools.t_rho_sigma"></a>
### `t_rho_sigma`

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

Unified Gaiotto--Witten linear quiver builder constructing the 3d $\mathcal{N}=4$ theory $T_\rho^\sigma[G]$ for all five classical families (`"SU"`, `"SO_even"`, `"SO_odd"`, `"USp"`, and `"USp_prime"`), dispatching to [`t_su`](#mqtools.t_su), [`t_so_even`](#mqtools.t_so_even), [`t_so_odd`](#mqtools.t_so_odd), [`t_usp`](#mqtools.t_usp), or [`t_usp_prime`](#mqtools.t_usp_prime) (also available as [`Quiver.t_rho_sigma`](quiver.md#mqtools.Quiver.t_rho_sigma)). For a `"Good"` theory, its Higgs and Coulomb branches realize Slodowy slice intersections inside nilpotent orbit closures of $\mathfrak{g}$ and $\mathfrak{g}^\vee$,

$$
\mathcal{M}_H\bigl(T_\rho^\sigma[G]\bigr) = \overline{\mathcal{O}}_{d_{\mathrm{BV}}(\rho)} \cap \mathcal{S}_\sigma \subset \mathfrak{g}\,, \qquad \mathcal{M}_C\bigl(T_\rho^\sigma[G]\bigr) = \overline{\mathcal{O}}_{d_{\mathrm{BV}}(\sigma)} \cap \mathcal{S}_\rho \subset \mathfrak{g}^\vee\,,
$$

provided that orthogonal gauge nodes carry `ortho_global_form="O+"` (Variant I) on orthosymplectic families when full $\mathrm{O}(k)$ discrete projections are required on $\mathcal{M}_H$.

#### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int | None`, default `None`): Partition $\rho$ in $G^\vee$ ($A$-partition of $N$ for $\mathrm{SU}(N)$, $D$-partition of $2N$ for $\mathrm{SO}(2N)$, $C$-partition of $2N$ for $\mathrm{SO}(2N+1)$ and $\mathrm{USp}'(2N)$, $B$-partition of $2N+1$ for $\mathrm{USp}(2N)$), or integer $N$ for $T[G]$ with trivial partitions.
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Partition $\sigma$ in $G$ (defaults to $[1, \dots, 1]$ when `None`).
- **`algebra`** (`str`, default `"SU"`): Classical family or ranked group string (`"SU"`, `"SU(4)"`, `"A3"`, `"SO_even"`, `"SO(6)"`, `"D3"`, `"SO_odd"`, `"SO(7)"`, `"B3"`, `"USp"`, `"USp(4)"`, `"C2"`, `"USp_prime"`).
- **`n`** (`int | None`, default `None`): Optional defining vector dimension override.
- **`framed`** (`bool`, default `True`): If `False`, unframe unitary `"SU"` quivers via `Quiver.unframe()` (raises `ValueError` on orthosymplectic families, whose flavor framing cannot be absorbed into an overall $\mathrm{U}(1)$).
- **`ortho_global_form`** (`str | Sequence[str | None] | Mapping[int, str | None] | None`, default `None`): Global group form for orthogonal gauge nodes on orthosymplectic families (`None` / `"SO"` default, `"O+"`, `"O-"`, `"Spin"`, `"Pin+"`, `"Pin-"`, `"odd_O+"`, `"even_O+"`, or per-node sequence/mapping).
- **`flavor_global_form`** (`str | Sequence[str | None] | Mapping[int, str | None] | None`, default `None`): Global group form for orthogonal flavor nodes on orthosymplectic families.

#### Returns

- **[`Quiver`](quiver.md#mqtools.Quiver)**: Linear magnetic quiver of $T_\rho^\sigma[G]$.

#### Raises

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
### `t_su`

```python
mqtools.t_su(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> Quiver
```

Construct the framed unitary linear quiver for $T_\rho^\sigma[\mathrm{SU}(N)]$. Passing an integer `t_su(N)` builds the self-mirror $T[\mathrm{SU}(N)]$ tail $\mathrm{U}(1) - \mathrm{U}(2) - \dots - \mathrm{U}(N-1) - [\mathrm{U}(N)]$ of Coulomb and Higgs quaternionic dimension $\frac{1}{2}N(N-1)$.

#### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int`): Partition $\rho \vdash N$, or positive integer $N$.
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Partition $\sigma \vdash N$ (defaults to $[1^N]$; or $\rho$ in the legacy 3-argument call `t_su(N, rho, sigma)`).
- **`_sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Optional third positional slot for $\sigma$ when the first argument is $N$.
- **`n`** (`int | None`, default `None`): Optional validation value for $N$.

#### Returns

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
### `t_so_even`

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

Construct the alternating orthosymplectic linear quiver for $T_\rho^\sigma[\mathrm{SO}(2N)]$, where both $\rho$ and $\sigma$ are admissible $D$-partitions of $2N$ (every even part occurs with even multiplicity).

#### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int`): $D$-partition $\rho \vdash 2N$, or even integer $2N$.
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): $D$-partition $\sigma \vdash 2N$ (defaults to $[1^{2N}]$).
- **`_sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Legacy third positional slot for $\sigma$ when the first argument is $2N$.
- **`n`** (`int | None`, default `None`): Optional validation value for $2N$.
- **`ortho_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal gauge nodes (`None` / `"SO"` or `"O+"`, `"Spin"`, etc.).
- **`flavor_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal flavor nodes.

#### Returns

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
### `t_so_odd`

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

Construct the alternating orthosymplectic linear quiver for $T_\rho^\sigma[\mathrm{SO}(2N+1)]$, parameterized by a $C$-partition $\rho \vdash 2N$ in $\mathfrak{g}^\vee = \mathfrak{usp}(2N)$ and a $B$-partition $\sigma \vdash 2N + 1$ in $\mathfrak{g} = \mathfrak{so}(2N+1)$.

#### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int`): $C$-partition $\rho \vdash 2N$ (odd parts have even multiplicity), or integer $2N + 1$ (or $2N$).
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): $B$-partition $\sigma \vdash 2N + 1$ (even parts have even multiplicity; defaults to $[1^{2N+1}]$).
- **`_sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Legacy third positional slot for $\sigma$.
- **`n`** (`int | None`, default `None`): Optional rank validation parameter.
- **`ortho_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal gauge nodes (`None` / `"SO"` selects Variant II, whereas `"O+"` selects Variant I of `arXiv:1410.1548`; 3d mirror symmetry with $T_\sigma^\rho[\mathrm{USp}(2N)]$ exchanges discrete electric $\mathrm{O}/\mathrm{SO}$ projections with dual magnetic $\mathbb{Z}_2$ topological gaugings between Variant I and Variant II rather than setting `"O+"` on both quivers at once).
- **`flavor_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal flavor nodes.

#### Returns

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
### `t_usp`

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

Construct the alternating orthosymplectic linear quiver for $T_\rho^\sigma[\mathrm{USp}(2N)]$, parameterized by a $B$-partition $\rho \vdash 2N + 1$ in $\mathfrak{g}^\vee = \mathfrak{so}(2N+1)$ and a $C$-partition $\sigma \vdash 2N$ in $\mathfrak{g} = \mathfrak{usp}(2N)$.

#### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int`): $B$-partition $\rho \vdash 2N + 1$ (even parts have even multiplicity), or integer $2N$ (or $2N + 1$).
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): $C$-partition $\sigma \vdash 2N$ (odd parts have even multiplicity; defaults to $[1^{2N}]$).
- **`_sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Legacy third positional slot for $\sigma$.
- **`n`** (`int | None`, default `None`): Optional rank validation parameter.
- **`ortho_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal gauge nodes.
- **`flavor_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal flavor nodes.

#### Returns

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
### `t_usp_prime`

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

Construct the Gaiotto--Witten shifted boundary theory $T_\rho^\sigma[\mathrm{USp}'(2N)]$, where both $\rho$ and $\sigma$ are admissible $C$-partitions of $2N$ (odd parts have even multiplicity). Under 3d $S$-duality, exchanging $(\rho, \sigma) \leftrightarrow (\sigma, \rho)$ exchanges discrete electric $\mathrm{O}/\mathrm{SO}$ projections with dual magnetic $\mathbb{Z}_2$ topological gaugings (Variant I $\leftrightarrow$ Variant II of `arXiv:1410.1548`) rather than setting `"O+"` on both quivers at once; for small or trivial partitions such as $\rho = \sigma = [1^{2N}]$, the Gaiotto--Witten quiver is `"Bad"` ($e = -1$) and shows incomplete Higgsing (`higgs_hs` returns `None`).

#### Parameters

- **`rho`** (`list[int] | tuple[int, ...] | int`): $C$-partition $\rho \vdash 2N$, or even integer $2N$.
- **`sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): $C$-partition $\sigma \vdash 2N$ (defaults to $[1^{2N}]$).
- **`_sigma`** (`list[int] | tuple[int, ...] | None`, default `None`): Legacy third positional slot for $\sigma$.
- **`n`** (`int | None`, default `None`): Optional validation value for $2N$.
- **`ortho_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal gauge nodes.
- **`flavor_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global form applied to orthogonal flavor nodes.

#### Returns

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

> [!NOTE]
> **Deprecated `t_*_ranks` Helpers**: The low-level tuple-returning helpers `mqtools.generation.t_su_ranks`, `t_so_even_ranks`, `t_so_odd_ranks`, `t_usp_ranks`, and `t_usp_prime_ranks` are deprecated for external use and emit a `DeprecationWarning`; construct [`Quiver`](quiver.md#mqtools.Quiver) instances via [`t_su`](#mqtools.t_su), [`t_so_even`](#mqtools.t_so_even), [`t_so_odd`](#mqtools.t_so_odd), [`t_usp`](#mqtools.t_usp), [`t_usp_prime`](#mqtools.t_usp_prime), or [`t_rho_sigma`](#mqtools.t_rho_sigma) instead.
