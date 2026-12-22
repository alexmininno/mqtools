# Reference: Catalogs, Star Mergers & Parallel Searches

In this reference, we document the quiver families and star-shaped $T_\rho[G]$ mergers, together with breadth-first FI-deformation scans, in `mqtools.generation`. Scans and machine-learning studies on 3d $\mathcal{N}=4$ moduli spaces require ensembles of non-isomorphic quivers filtered by node excess and by bounds on $\dim_{\mathbb{H}}\mathcal{M}_C$ or $\dim_{\mathbb{H}}\mathcal{M}_H$. Section 1 collects the Dynkin quivers (finite or untwisted) weighted by Kac comarks $a_i^\vee$, together with the unframed unitary and orthosymplectic leg quivers subtracted in hyperkähler quotients. Section 2 turns to star-shaped quivers and connected multigraphs. Gauging a common flavor group over $k$ puncture tails $T_{\rho^{(a)}}[G]$ constructs Class $\mathcal{S}$ fixtures at genus zero as well as 6d $E_7$ and $E_8$ orbi-instanton magnetic quivers, while McKay augmentation enumerates connected loop-free multigraphs and `Good` unitary rank assignments up to isomorphism. Section 3 covers multi-step FI-deformation scans at fixed $\dim_{\mathbb{H}}\mathcal{M}_H$. Intermediate rebalancing vertices can bridge two legs of a star quiver before a later subtraction restores star topology, so [`run_bfs_pipeline`](#mqtools.run_bfs_pipeline) traverses bounded non-star tunnels and records the composite flows up to isomorphism inside a [`DatabaseGraph`](#mqtools.DatabaseGraph). Intermediate generations of quivers are saved on disk through [`DiskQueue`](#mqtools.DiskQueue).

For worked examples, see [17. Catalogs, Star Mergers & Parallel Searches](../guides/17_catalogs_and_star_mergers.md) and [`Quiver`](quiver.md#mqtools.Quiver) together with [Quiver Subtractions, Deformations & Quotients](deformations.md).

---

## 1. Dynkin and Quotient Quiver Families

<a id="mqtools.DynkinDiagram"></a>
### 1.1 `DynkinDiagram`

```python
class mqtools.DynkinDiagram(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    unit_ranks: bool = False,
    k: int = 1,
)
```

`DynkinDiagram` collects finite Dynkin quivers $Q_{\mathfrak{g}}$ for $A_n$ through $G_2$. Unless `unit_ranks=True` assigns uniform rank $k$ on non-$A$ diagrams, each gauge node carries the Kac comark $a_i^\vee$ multiplied by `k`, and entries can be filtered by Cartan rank or branch dimensions. We can retrieve a single quiver through `.get(...)` or string indexing, and write the family to disk with `.save(path)`.

##### Parameters

- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank $r$ included in iteration (`8` when `None`).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Higgs or Coulomb branch quaternionic dimension bounds (`min_hb` also accepts an algebra string or list as positional shorthand).
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan series or ranked label selection (such as `"A"` or `["D", "E"]`).
- **`unique`** (`bool`, default `True`): If `True`, removes low-rank Cartan coincidences up to isomorphism (such as $B_1 \cong C_1 \cong A_1$ and $D_3 \cong A_3$).
- **`rank_algebra`** (`int | None`, default `None`): Compatibility synonym for `rank_limit`.
- **`unit_ranks`** (`bool`, default `False`): If `True`, assigns rank $1$ (multiplied by `k`) to all gauge nodes on non-$A$ Dynkin quivers.
- **`k`** (`int`, default `1`): Positive integer multiplier applied to all node ranks.

```python
import mqtools as mq

cat = mq.DynkinDiagram(rank_limit=3, algebra=["A", "G"])
q_g2 = mq.DynkinDiagram.get("G2")
print(cat.names, "G2 nodes:", [str(n) for n in q_g2.nodes])
```

```text
['A1', 'A2', 'A3', 'G2'] G2 nodes: ['U(2)', 'U(1)']
```

---

<a id="mqtools.dynkin_quivers"></a>
### 1.2 `dynkin_quivers`

```python
mqtools.dynkin_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    unit_ranks: bool = False,
    k: int = 1,
) -> DynkinDiagram
```

`dynkin_quivers` constructs a [`DynkinDiagram`](#mqtools.DynkinDiagram) family of finite Dynkin quivers subject to the specified rank and branch-dimension bounds.

##### Parameters

- **`rank_limit`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`algebra`**, **`unique`**, **`rank_algebra`**, **`unit_ranks`**, **`k`**: Forwarded to [`DynkinDiagram`](#mqtools.DynkinDiagram).

##### Returns

- **[`DynkinDiagram`](#mqtools.DynkinDiagram)**: Finite Dynkin quiver family.

```python
import mqtools as mq

cat = mq.dynkin_quivers(rank_limit=4, algebra="D")
print(cat.names, "D4 ranks:", [n.rank for n in cat["D4"].nodes])
```

```text
['D4'] D4 ranks: [1, 2, 1, 1]
```

---

<a id="mqtools.AffineDynkinQuivers"></a>
### 1.3 `AffineDynkinQuivers`

```python
class mqtools.AffineDynkinQuivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    include_twisted: bool = False,
)
```

`AffineDynkinQuivers` constructs untwisted affine Dynkin quivers $Q_{\mathfrak{g}^{(1)}}$ (and twisted Kac--Moody quivers $Q_{\mathfrak{g}^{(\ell)}}$ with $\ell \in \{2, 3\}$ when `include_twisted=True`) with gauge ranks $k\, a_i^\vee$; individual quivers can also be constructed through [`dynkin_quiver`](core.md#mqtools.dynkin_quiver) and [`affine_dynkin_quiver`](core.md#mqtools.affine_dynkin_quiver). At $k = 1$ and $\ell = 1$, every vertex is balanced ($e_i = 0$) and the unframed Coulomb branch realizes the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ of quaternionic dimension $h^\vee(\mathfrak{g}) - 1$. Each quiver is accessed by string key or through `.get(...)` and `.summary()`.

##### Parameters

- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank $r$ (`8` when `None`).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Moduli-space branch dimension bounds (`min_hb` also accepts an algebra string or list as positional shorthand).
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan series or ranked algebra selection.
- **`unique`** (`bool`, default `True`): If `True`, removes low-rank Cartan coincidences up to isomorphism.
- **`rank_algebra`** (`int | None`, default `None`): Compatibility synonym for `rank_limit`.
- **`k`** (`int`, default `1`): Positive integer multiplier applied to all Kac comarks.
- **`include_twisted`** (`bool`, default `False`): If `True`, includes twisted affine quivers ($A_{2n}^{(2)}$, $A_{2n-1}^{(2)}$, $D_{n+1}^{(2)}$, $E_6^{(2)}$, and $D_4^{(3)}$).

```python
import mqtools as mq

aff = mq.AffineDynkinQuivers(rank_limit=6, algebra="E")
q_e6 = aff["E6^(1)"]
print(aff.names, "E6^(1) unframed dim_CB:", q_e6.dim_cb)
```

```text
['E6^(1)'] E6^(1) unframed dim_CB: 11
```

---

<a id="mqtools.affine_dynkin_quivers"></a>
### 1.4 `affine_dynkin_quivers`

```python
mqtools.affine_dynkin_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    include_twisted: bool = False,
) -> AffineDynkinQuivers
```

`affine_dynkin_quivers` returns an [`AffineDynkinQuivers`](#mqtools.AffineDynkinQuivers) family of untwisted (and, when `include_twisted=True`, twisted) affine quivers $Q_{\mathfrak{g}^{(\ell)}}$; together with [`dynkin_quivers`](#mqtools.dynkin_quivers), this collects the Dynkin quivers used in subtractions and FI deformations.

##### Parameters

- **`rank_limit`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`algebra`**, **`unique`**, **`rank_algebra`**, **`k`**, **`include_twisted`**: Forwarded to [`AffineDynkinQuivers`](#mqtools.AffineDynkinQuivers).

##### Returns

- **[`AffineDynkinQuivers`](#mqtools.AffineDynkinQuivers)**: Untwisted affine Dynkin quiver family.

```python
import mqtools as mq

cat = mq.affine_dynkin_quivers(rank_limit=4, min_cb=5, algebra=["D", "F"])
print(cat.names)
```

```text
['D4^(1)', 'F4^(1)']
```

---

<a id="mqtools.QuotientQuivers"></a>
### 1.5 `QuotientQuivers`

```python
class mqtools.QuotientQuivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    orthosymplectic: bool = False,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    framed: bool = False,
)
```

`QuotientQuivers` collects the leg quivers $T_{G_F}$ subtracted in hyperkähler quotients $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$. By default it builds unitary chains for $\mathrm{U}(n)$, $\mathrm{SU}(n)$, and product groups $\mathrm{U}(n)\times\mathrm{U}(n')$ or $\mathrm{SU}(n)\times\mathrm{SU}(n')$, together with classical $\mathrm{SO}(N)$, $\mathrm{USp}(2n)$, and $\mathrm{USp}(2n)+\tfrac{1}{2}F$ legs, whereas `orthosymplectic=True` selects unframed (`framed=False`) or framed (`framed=True`) alternating $\mathrm{SO}/\mathrm{USp}$ quotient legs.

##### Parameters

- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank of leg quivers (`10` when `None`).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Moduli-space branch dimension bounds (`min_hb` also accepts an algebra string or list as positional shorthand).
- **`algebra`** (`str | list[str] | None`, default `None`): Quotient family selection (`"SU"`, `"U"`, `"SO"`, `"USp"`, etc.).
- **`orthosymplectic`** (`bool`, default `False`): If `True`, builds alternating $\mathrm{SO}/\mathrm{USp}$ quotient legs.
- **`unique`** (`bool`, default `True`): If `True`, removes isomorphic duplicates within each quotient family (`(family, wl_hash)`), keeping `USp(2n)` and `SO(2n+1)` distinct even though both share the linear chain `U(1)-...-U(2n)`.
- **`rank_algebra`** (`int | None`, default `None`): Compatibility synonym for `rank_limit`.
- **`k`** (`int`, default `1`): Positive integer multiplier applied to all node ranks.
- **`framed`** (`bool`, default `False`): When `orthosymplectic=True`, selects framed classical orthosymplectic quotient legs rather than unframed exceptional legs.

```python
import mqtools as mq

qcat = mq.QuotientQuivers(rank_limit=3, algebra="SU")
os_cat = mq.QuotientQuivers(orthosymplectic=True)
print("Unitary:", qcat.names, "OS:", os_cat.names)
```

```text
Unitary: ['SU(2)', 'SU(3)', 'SU(4)'] OS: ['SU(2)', 'SU(3)', 'G2', 'SO(7)']
```

---

<a id="mqtools.quotient_quivers"></a>
### 1.6 `quotient_quivers`

```python
mqtools.quotient_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    orthosymplectic: bool = False,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    framed: bool = False,
) -> QuotientQuivers
```

`quotient_quivers` constructs a [`QuotientQuivers`](#mqtools.QuotientQuivers) family of leg quivers for hyperkähler quotients.

##### Parameters

- **`rank_limit`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`algebra`**, **`orthosymplectic`**, **`unique`**, **`rank_algebra`**, **`k`**, **`framed`**: Forwarded to [`QuotientQuivers`](#mqtools.QuotientQuivers).

##### Returns

- **[`QuotientQuivers`](#mqtools.QuotientQuivers)**: Quotient leg quiver family.

```python
import mqtools as mq

cat = mq.quotient_quivers(rank_limit=2, algebra=["SU", "USp"])
print(cat.names)
```

```text
['SU(2)', 'SU(3)', 'USp(2)', 'USp(4)']
```

---

<a id="mqtools.quotient_quiver"></a>
### 1.7 `quotient_quiver`

```python
mqtools.quotient_quiver(
    algebra: str | tuple[str, int],
    n: int | tuple[int, int] | None = None,
    *,
    orthosymplectic: bool = False,
    framed: bool = False,
    k: int = 1,
) -> Quiver
```

`quotient_quiver` constructs a single leg [`Quiver`](quiver.md#mqtools.Quiver) $T_{G_F}$ for hyperkähler quotients from a Lie group, product-group, or Cartan label, multiplying all node ranks by `k`.

##### Parameters

- **`algebra`** (`str | tuple[str, int]`): Group or Cartan label (`"SU(3)"`, `"U(2)xU(2)"`, `"SO(4)"`, `"USp(4)+1/2F"`, `"G2"`, or `("SU", 3)`).
- **`n`** (`int | tuple[int, int] | None`, default `None`): Group parameter (or `(n, n_prime)` pair for product groups) when `algebra` is a bare family name.
- **`orthosymplectic`** (`bool`, default `False`): If `True`, builds the alternating $\mathrm{SO}/\mathrm{USp}$ quotient leg.
- **`framed`** (`bool`, default `False`): When `orthosymplectic=True`, selects the framed classical orthosymplectic quotient leg.
- **`k`** (`int`, default `1`): Positive integer multiplier applied to all node ranks.

##### Returns

- **[`Quiver`](quiver.md#mqtools.Quiver)**: Unframed quotient leg quiver.

```python
import mqtools as mq

q_su3 = mq.quotient_quiver("SU(3)")
q_g2_os = mq.quotient_quiver("G2", orthosymplectic=True)
print(
    "SU(3):",
    [str(n) for n in q_su3.nodes],
    "G2_OS:",
    [str(n) for n in q_g2_os.nodes],
)
```

```text
SU(3): ['U(1)', 'U(2)', 'U(3)', 'U(2)', 'U(1)'] G2_OS: ['SO(2)', 'USp(2)', 'SO(4)', 'USp(4)', 'SO(6)', 'USp(6)', 'SO(4)', 'USp(2)']
```

---

<a id="mqtools.sort_algebra_labels"></a>
### 1.8 `sort_algebra_labels`

```python
mqtools.sort_algebra_labels(
    labels: list[str],
) -> list[str]
```

`sort_algebra_labels` orders Lie algebra and Kraft--Procesi slice strings by standard Cartan--Killing series ($A$ through $G$) and ascending integer rank rather than lexicographic order, placing `"A2"` before `"A10"`.

##### Parameters

- **`labels`** (`list[str]`): Sequence of algebra or slice strings.

##### Returns

- **`list[str]`**: Sorted copy of `labels` in Cartan--Killing order.

```python
import mqtools as mq

print(mq.sort_algebra_labels(["E6^(1)", "A10", "A2", "G2", "D4"]))
```

```text
['A2', 'A10', 'D4', 'E6^(1)', 'G2']
```

---

<a id="mqtools.ElementarySliceQuivers"></a>
### 1.9 `ElementarySliceQuivers`

```python
class mqtools.ElementarySliceQuivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    include_non_normal: bool = True,
)
```

`ElementarySliceQuivers` collects the unitary and non-simply-laced magnetic quivers of elementary symplectic singularities—covering Kleinian surfaces $A_m$ and $D_m$, minimal nilpotent orbit closures $a_n$ through $e_8$, $(p, q)$-laced families $h_{n,\ell}$ and $\bar{h}_{n,\ell}$, non-normal varieties $m$, $y(d)$, and $j_{k_1,k_2}$ (excluded when `include_non_normal=False`), and isolated exotic slices $ag_2, cg_2, af_4, cf_4, ac_n, ae_6$, $gb_n, gc_n, gd_n$.

```python
import mqtools as mq

es_cat = mq.ElementarySliceQuivers(rank_limit=2, algebra=["A", "c"])
print("Names:", es_cat.names, "Count:", es_cat.count())
```

```text
Names: ['A1', 'A2', 'c2'] Count: 3
```

---

<a id="mqtools.elementary_slice_quivers"></a>
### 1.10 `elementary_slice_quivers`

```python
mqtools.elementary_slice_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    include_non_normal: bool = True,
) -> ElementarySliceQuivers
```

`elementary_slice_quivers` constructs an [`ElementarySliceQuivers`](#mqtools.ElementarySliceQuivers) catalog of elementary slice quivers filtered by Cartan rank and branch dimensions.

```python
import mqtools as mq

cat = mq.elementary_slice_quivers(rank_limit=2, include_non_normal=False)
print("Normal slices up to rank 2:", cat.count())
```

```text
Normal slices up to rank 2: 12
```

---

<a id="mqtools.elementary_slice_quiver"></a>
### 1.11 `elementary_slice_quiver`

```python
mqtools.elementary_slice_quiver(
    name: str | tuple[Any, ...],
    n: int | None = None,
    m: int | None = None,
    *,
    k: int = 1,
) -> Quiver
```

`elementary_slice_quiver` constructs a single unitary, non-simply-laced, or $(p, q)$-laced elementary slice [`Quiver`](quiver.md#mqtools.Quiver) by FJLS or ICSS label (such as `"A3"`, `"c2"`, `"ag2"`, `"h_{2,3}"`, `"m"`, or `"gb2"`), scaling all gauge ranks by `k`.

```python
import mqtools as mq

q_ag2 = mq.elementary_slice_quiver("ag2")
print([str(nd) for nd in q_ag2.nodes], "dim_CB:", int(q_ag2.dim_cb))
```

```text
['U(1)', 'U(1)', 'U(1)'] dim_CB: 2
```

---

<a id="mqtools.identify_elementary_slice"></a>
### 1.12 `identify_elementary_slice`

```python
mqtools.identify_elementary_slice(
    quiver: Quiver,
) -> str | None
```

`identify_elementary_slice` compares an interacting `quiver` up to graph isomorphism (and overall $\mathrm{U}(1)$ unframing) against the elementary slice families, returning its slice symbol (or `"(k+1)S"` cone-union label) when matched and `None` otherwise.

```python
import mqtools as mq

q = mq.elementary_slice_quiver("ag2")
print("Identified slice:", mq.identify_elementary_slice(q))
```

```text
Identified slice: ag2
```

---

<a id="mqtools.OrthosymplecticSliceQuivers"></a>
### 1.13 `OrthosymplecticSliceQuivers`

```python
class mqtools.OrthosymplecticSliceQuivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    framed: bool | str = "both",
    subtraction_chains: bool = False,
)
```

`OrthosymplecticSliceQuivers` collects unframed and framed alternating $\mathrm{SO}/\mathrm{USp}$ magnetic quivers realizing minimal nilpotent orbit closures and Kleinian singularities on $\mathcal{M}_C$ (together with subtraction chains used in orthosymplectic quiver subtraction when `subtraction_chains=True`).

```python
import mqtools as mq

os_cat = mq.OrthosymplecticSliceQuivers(rank_limit=3, algebra="D", framed=False)
print("Unframed D slices:", os_cat.names)
```

```text
Unframed D slices: ['D3']
```

---

<a id="mqtools.os_slice_quivers"></a>
### 1.14 `os_slice_quivers`

```python
mqtools.os_slice_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    framed: bool | str = "both",
    subtraction_chains: bool = False,
) -> OrthosymplecticSliceQuivers
```

`os_slice_quivers` builds and returns an [`OrthosymplecticSliceQuivers`](#mqtools.OrthosymplecticSliceQuivers) catalog of orthosymplectic elementary slices.

```python
import mqtools as mq

os_cat = mq.os_slice_quivers(rank_limit=4, framed=True)
print("First 5:", os_cat.names[:5], "Total:", os_cat.count())
```

```text
First 5: ['A1', 'A2', 'A3', 'A4', 'D3'] Total: 13
```

---

<a id="mqtools.os_slice_quiver"></a>
### 1.15 `os_slice_quiver`

```python
mqtools.os_slice_quiver(
    name: str | tuple[str, int],
    n: int | None = None,
    *,
    framed: bool = False,
    subtraction_chain: bool = False,
    k: int = 1,
) -> Quiver
```

`os_slice_quiver` constructs a single orthosymplectic elementary slice [`Quiver`](quiver.md#mqtools.Quiver) by algebra or slice name (such as `"D4"`, `"B3"`, `"E6"`, or `"E8"`), choosing between unframed and framed realizations via `framed`.

```python
import mqtools as mq

q_os = mq.os_slice_quiver("D4", framed=False)
print([str(nd) for nd in q_os.nodes], "dim_CB:", int(q_os.dim_cb))
```

```text
['USp(2)'] dim_CB: 1
```

---

<a id="mqtools.spinor_free_quiver"></a>
### 1.16 `spinor_free_quiver`

```python
mqtools.spinor_free_quiver(
    n_s: int,
) -> Quiver
```

`spinor_free_quiver` constructs the orthosymplectic magnetic quiver $Q_{n_s}$ of $n_s$ free hypermultiplets ($\mathrm{Spin}(0)$ with $n_s$ spinors, $\mathcal{M}_C(Q_{n_s}) \cong \mathbb{H}^{n_s}$), which serves as the spinor building block attached to $\mathrm{Spin}(N)$ magnetic quivers.

```python
import mqtools as mq

q_sf = mq.spinor_free_quiver(4)
print([str(nd) for nd in q_sf.nodes], "dim_CB:", int(q_sf.dim_cb))
```

```text
['SO(2)', 'USp(2)', 'SO(2)', 'SO(2)'] dim_CB: 4
```

---

<a id="mqtools.spin_magnetic_quiver"></a>
### 1.17 `spin_magnetic_quiver`

```python
mqtools.spin_magnetic_quiver(
    N: int,
    n_s: int | tuple[int, int] = 0,
    n_v: int = 0,
    *,
    infinite_coupling: bool = False,
    return_union: bool = True,
) -> Quiver | QuiverUnion | list[Quiver]
```

For $N \in \{0, 2, 3, 4, 5, 6, 7\}$ and pure-spinor matter (`n_v == 0`), `spin_magnetic_quiver` constructs the magnetic quiver (or multi-cone [`QuiverUnion`](core.md#mqtools.QuiverUnion) when `return_union=True` on multi-branch cases) of $4\text{d}\ \mathcal{N}=2$ or $5\text{d}\ \mathcal{N}=1$ $\mathrm{Spin}(N)$ gauge theory for the tabulated $n_s > 0$ spinor counts of `arXiv:2608.11482`, accepting chiral pairs `(n_s+, n_s-)` only on $\mathrm{Spin}(4)$ and $5\text{d}$ `infinite_coupling=True` enhancements on $\mathrm{Spin}(5)$ ($n_s \in \{4, 5, 6\}$) and $\mathrm{Spin}(7)$ ($n_s \in \{3, 4\}$).

```python
import mqtools as mq

q_sp = mq.spin_magnetic_quiver(4, n_s=(4, 4))
print(type(q_sp).__name__, "dim_CB:", int(q_sp.dim_cb))
```

```text
Quiver dim_CB: 10
```

---

<a id="mqtools.implosion_quiver"></a>
### 1.18 `implosion_quiver`

```python
mqtools.implosion_quiver(
    target: str | Quiver,
    *,
    leg_nodes: Sequence[int] | None = None,
) -> Quiver
```

`implosion_quiver` constructs the magnetic quiver for the universal hyperkähler implosion $(T^*G_{\mathbb{C}})_{\text{impl}}$ when `target` is a group or Cartan string (`"SU(n)"`/`"A_{n-1}"`, `"Spin(3)"`, or `"SO(2n)"`/`"D_n"`), whereas for a [`Quiver`](quiver.md#mqtools.Quiver) target it removes an external unitary leg $\mathrm{U}(1)-\dots-\mathrm{U}(n)$ of $n$ nodes (given by `leg_nodes` or found from the longest balanced leg) and attaches $n$ abelian $\mathrm{U}(1)$ bouquet nodes to the remaining external neighbors of $\mathrm{U}(n)$ with $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -n(n-1)/2$ (or replaces $[n]$ on standalone $T[\mathrm{SU}(n)]$, falling back to universal $\mathrm{SO}(2n)$ implosion on standalone $T[\mathrm{SO}(2n)]$).

```python
import mqtools as mq

q_imp = mq.implosion_quiver("SU(3)")
print([str(nd) for nd in q_imp.nodes], "dim_CB:", int(q_imp.dim_cb))
```

```text
['U(1)', 'U(2)', 'U(1)', 'U(1)', 'U(1)'] dim_CB: 5
```

---

## 2. Star-Shaped Quiver Mergers, Connected Multigraphs & Class $\mathcal{S}$ Databases

<a id="mqtools.TRhoSigmaMerger"></a>
### 2.1 `TRhoSigmaMerger`

```python
class mqtools.TRhoSigmaMerger()
```

`TRhoSigmaMerger` merges multiple $T_\rho[G]$ boundary tails (or framed [`Quiver`](quiver.md#mqtools.Quiver) legs sharing a common flavor group) into a star-shaped magnetic quiver in 3d $\mathcal{N}=4$ by gauging the diagonal flavor symmetry at central node `0`; it is also available through [`mqtools.star_quiver`](core.md#mqtools.star_quiver).

```python
import mqtools as mq

q_e6 = mq.TRhoSigmaMerger().merge([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
print(
    [str(n) for n in q_e6.nodes], "dim_CB:", q_e6.dim_cb, "dim_HB:", q_e6.dim_hb
)
```

```text
['U(3)', 'U(1)', 'U(2)', 'U(1)', 'U(2)', 'U(1)', 'U(2)'] dim_CB: 11 dim_HB: 1
```

#### 2.1.1 Star Gauging with `TRhoSigmaMerger.merge`

```python
TRhoSigmaMerger.merge(
    partitions: Sequence[Sequence[int] | Quiver] | Quiver,
    central_node_type: str = "U",
    *,
    algebra: str | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> Quiver
```

We use `TRhoSigmaMerger.merge` to gauge the common flavor node over a sequence of partitions $\rho^{(1)}, \dots, \rho^{(k)}$ or framed [`Quiver`](quiver.md#mqtools.Quiver) legs into a central vertex of unitary or orthosymplectic type. Trivial $[N]$ punctures carry zero gauge nodes and are skipped. On `Quiver` legs passed as objects, the merger preserves per-node global forms and discrete theta angles together with self-loops, hyperedges, and free hypermultiplets. Whenever `central_node_type` specifies a ranked group string such as $\mathrm{Spin}(8)$, its defining dimension is checked against the flavor rank of each leg.

```python
import mqtools as mq

q_os = mq.TRhoSigmaMerger.merge(
    [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [3, 1, 1]],
    central_node_type="USp",
    ortho_global_form="O+",
)
print(
    [str(n) for n in q_os.nodes],
    "status:",
    q_os.status,
    "dim_CB:",
    q_os.dim_cb,
)
```

```text
['USp(4)', 'O+(2)', 'USp(2)', 'O+(4)', 'O+(2)', 'USp(2)', 'O+(4)', 'O+(2)'] status: Good dim_CB: 11
```

---

<a id="mqtools.generate_connected_multigraphs"></a>
### 2.2 `generate_connected_multigraphs`

```python
mqtools.generate_connected_multigraphs(
    n_nodes: int,
    max_edges: int = 1,
    *,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
    as_networkx: bool = False,
    as_iterator: bool = False,
) -> list[np.ndarray] | list[nx.Graph] | Iterator[np.ndarray | nx.Graph]
```

`generate_connected_multigraphs` enumerates all connected multigraphs without self-loops on `n_nodes` unlabeled vertices up to isomorphism, with bond multiplicities $A_{vw} \in \{0, 1, \dots, \text{max\_edges}\}$, by McKay augmentation under optional bounds on cycle rank and total bond count.

##### Parameters

- **`n_nodes`** (`int`): Number of vertices ($n \ge 1$).
- **`max_edges`** (`int`, default `1`): Maximum edge multiplicity between any distinct vertex pair $(u, v)$.
- **`max_loops`** (`int | None`, default `None`): Maximum cycle rank (first Betti number) $b_1 = |E_{\text{simple}}| - \texttt{n\_nodes} + 1$ on loop-free multigraphs (`0` restricts to trees; `None` imposes no cycle-rank bound).
- **`max_total_edges`** (`int | None`, default `None`): Upper bound on total edge multiplicity $\sum_{u < v} A_{uv}$.
- **`as_networkx`** (`bool`, default `False`): If `True`, returns `networkx.Graph` objects; if `False`, returns symmetric `int32` adjacency matrices (`np.ndarray`).
- **`as_iterator`** (`bool`, default `False`): If `True`, returns a depth-first iterator over graphs in $O(n)$ memory; if `False`, returns the full list.

##### Returns

- **`list[np.ndarray] | list[nx.Graph] | Iterator[np.ndarray | nx.Graph]`**: Non-isomorphic connected multigraphs as a list or depth-first iterator.

```python
import mqtools as mq

graphs = mq.generate_connected_multigraphs(3, max_edges=2)
print("Non-isomorphic 3-node multigraphs (max_edges=2):", len(graphs))
```

```text
Non-isomorphic 3-node multigraphs (max_edges=2): 7
```

---

<a id="mqtools.ConnectedQuiverDatabase"></a>
### 2.3 `ConnectedQuiverDatabase`

```python
class mqtools.ConnectedQuiverDatabase(
    n_nodes: int,
    max_rank: int,
    max_edges: int = 1,
    *,
    with_flavors: bool = False,
    canonical_flavors: bool = True,
    include_ugly: bool = False,
    exclude_scaled_affine: bool = True,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    as_quivers: bool = True,
    sort: bool = True,
) -> None
```

`ConnectedQuiverDatabase` enumerates connected 3d $\mathcal{N}=4$ quivers of unitary nodes without self-loops on $n$ vertices up to isomorphism with gauge and flavor ranks $1 \le N_v \le r_{\max}$ (`max_rank`). All vertices are unframed gauge nodes when `with_flavors=False`. Setting `with_flavors=True` instead enumerates connected gauge subgraphs with non-adjacent flavor vertices, attaching at most one degree-$1$ flavor leaf $[\mathrm{U}(F_v)]$ per gauge node when `canonical_flavors=True`. Before scanning over the rank assignments on a graph with bond multiplicities $A_{vw}$, requiring node excess $N_{f,v} - 2N_v \ge e_{\min}$ at every vertex $v$ constrained to be a gauge node (all vertices when flavor nodes are disabled, and vertices ineligible to be flavor leaves otherwise) tightens its upper bound $U_v$ through

$$
U_v \leftarrow \min\!\left(U_v,\, \left\lfloor \frac{1}{2}\!\left(\sum_{w \neq v} A_{vw} U_w - e_{\min}\right) \right\rfloor\right)\,,
$$

where $U_v$ is initialized to $r_{\max}$ and $e_{\min} = 0$ by default ($e_{\min} = -1$ when `include_ugly=True`). Graphs where any $U_v$ drops below $1$ are discarded. Remaining candidates are checked for collective monopoles with $\Delta = 1/2$, keeping all `Good` quivers ($e_v \ge 0$, not only balanced diagrams with $e_v = 0$) while excluding multiples of affine Dynkin quivers ($\gcd_v N_v > 1$) when `exclude_scaled_affine=True`. Bounds on cycle rank $b_1$ and branch dimensions $\dim_{\mathbb{H}}\mathcal{M}_{C,H}$ apply before sorting, whereas `.stream_quivers()` (or `sort=False`) produces theories on demand in $O(n)$ memory.

##### Parameters

- **`n_nodes`** (`int`): Total number of vertices in each connected quiver (all gauge vertices when `with_flavors=False`, or gauge plus flavor vertices when `with_flavors=True`).
- **`max_rank`** (`int`): Maximum rank $\max_i N_i$ assigned to any gauge or flavor vertex.
- **`max_edges`** (`int`, default `1`): Maximum bifundamental edge multiplicity between distinct vertices.
- **`with_flavors`** (`bool`, default `False`): Enumerate mixed gauge and flavor node assignments with no adjacent flavor nodes and connected gauge subgraphs.
- **`canonical_flavors`** (`bool`, default `True`): When `with_flavors=True`, restrict every flavor vertex to a degree-$1$, unit-weight leaf of rank $\le \text{max\_rank}$ with at most one $\mathrm{U}(F_i)$ flavor leaf attached to each gauge node (`False` also admits bridging flavor vertices of degree $\ge 2$ while merging degree-$1$ flavor leaves and twin flavor vertices).
- **`include_ugly`** (`bool`, default `False`): Keep `"Ugly"` quivers together with `"Good"` quivers.
- **`exclude_scaled_affine`** (`bool`, default `True`): Exclude rank-scaled affine Dynkin quivers ($k \ge 2$).
- **`max_loops`** (`int | None`, default `None`): Maximum cycle rank (first Betti number) $b_1 = |E_{\text{simple}}| - \texttt{n\_nodes} + 1$ on the loop-free multigraph (`0` for trees; `None` for arbitrary cycle rank).
- **`max_total_edges`** (`int | None`, default `None`): Upper bound on total edge multiplicity $\sum_{u < v} A_{uv}$.
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Moduli-space branch dimension bounds.
- **`as_quivers`** (`bool`, default `True`): Default output mode for iteration and `.to_list()`.
- **`sort`** (`bool`, default `True`): If `True`, sort and cache entries by `(dim_cb, dim_hb, ...)`; if `False`, stream entries on demand in $O(n)$ memory without caching.

```python
import mqtools as mq

db = mq.ConnectedQuiverDatabase(3, max_rank=2, max_edges=2)
qs = db.to_quivers()
print("Count:", len(qs), "CB dims:", sorted(q.dim_cb for q in qs))
```

```text
Count: 17 CB dims: [2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5]
```

---

<a id="mqtools.connected_quiver_database"></a>
### 2.4 `connected_quiver_database`

```python
mqtools.connected_quiver_database(
    n_nodes: int,
    max_rank: int,
    max_edges: int = 1,
    *,
    with_flavors: bool = False,
    canonical_flavors: bool = True,
    include_ugly: bool = False,
    exclude_scaled_affine: bool = True,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    as_quivers: bool = True,
    sort: bool = True,
) -> ConnectedQuiverDatabase
```

`connected_quiver_database` constructs and returns a [`ConnectedQuiverDatabase`](#mqtools.ConnectedQuiverDatabase) over connected magnetic quivers of unitary nodes on `n_nodes` vertices.

##### Parameters

- **`n_nodes`**, **`max_rank`**, **`max_edges`**, **`with_flavors`**, **`canonical_flavors`**, **`include_ugly`**, **`exclude_scaled_affine`**, **`max_loops`**, **`max_total_edges`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`as_quivers`**, **`sort`**: Forwarded to [`ConnectedQuiverDatabase`](#mqtools.ConnectedQuiverDatabase).

##### Returns

- **[`ConnectedQuiverDatabase`](#mqtools.ConnectedQuiverDatabase)**: Configured connected quiver generator.

```python
import mqtools as mq

db = mq.connected_quiver_database(
    2, max_rank=2, max_edges=2, with_flavors=True, canonical_flavors=True
)
print("2-node framed Good quivers:", db.count())
```

```text
2-node framed Good quivers: 2
```

---

<a id="mqtools.StarQuiverDatabase"></a>
### 2.5 `StarQuiverDatabase`

```python
class mqtools.StarQuiverDatabase(
    N: int,
    k: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
)
```

`StarQuiverDatabase` enumerates Class $\mathcal{S}$ star-shaped magnetic quivers at genus zero. Along an unframed `Good` unitary leg $\mathrm{U}(N_0) - \mathrm{U}(N_1) - \cdots - \mathrm{U}(N_m)$, non-negative excess $2N_j \le N_{j-1} + N_{j+1}$ enforces rank convexity $N_0 - N_1 \ge N_1 - N_2 \ge \cdots \ge N_m \ge 1$ (with equality $e_j = 0$ on balanced full-puncture $[1^{N_0}]$ tails). Given a central gauge node of defining dimension $N$ in a unitary or orthosymplectic family, we glue $k$ non-trivial $T_{\rho^{(a)}}[G]$ puncture legs modulo leg permutations.

Setting `good_only=True` keeps only `Good` stars, excluding ugly or bad nodes as well as scaled-affine diagrams. Entries can be inspected as merged [`Quiver`](quiver.md#mqtools.Quiver) objects or tuples of partitions and written to `.mqdb`, JSON, or CSV files.

##### Parameters

- **`N`** (`int`): Defining dimension of the central gauge node ($N$ for `"U"`, $2n$ for `"SO_even"` / `"USp"` / `"USp_prime"`, $2n + 1$ for `"SO_odd"`).
- **`k`** (`int`): Number of non-trivial $T_\rho[G]$ tails ($k \ge 1$).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Higgs and Coulomb branch dimension bounds.
- **`central_node_type`** (`str`, default `"U"`): Central gauge family (`"U"`, `"SO_even"`, `"SO_odd"`, `"USp"`, `"USp_prime"`, or group strings such as `"Spin(8)"` or `"O+(5)"`, checked against `N`).
- **`as_quivers`** (`bool`, default `True`): Return merged [`Quiver`](quiver.md#mqtools.Quiver) objects (`True`) or partition tuples `list[list[int]]` (`False`).
- **`good_only`** (`bool`, default `True`): Keep only `Good` star quivers (excluding scaled-affine diagrams).
- **`unique`** (`bool`, default `True`): If `True`, keeps one representative per leg-permutation orbit.
- **`ortho_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global group form forwarded to orthogonal gauge nodes of generated tails.
- **`central_global_form`** (`str | None`, default `None`): Global group form for the central gauge node (overrides any form inferred from `central_node_type`).
- **`central_discrete_theta`** (`str | int | bool | None`, default `None`): Discrete theta angle (`"+"`, `"-"`, or `None`) for the central gauge node.

```python
import mqtools as mq

sdb = mq.StarQuiverDatabase(4, 3)
print("Count:", sdb.count(), "Partitions:", sdb.to_partitions())
```

```text
Count: 3 Partitions: [[[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], [[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]], [[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]]]
```

---

<a id="mqtools.star_quiver_database"></a>
### 2.6 `star_quiver_database`

```python
mqtools.star_quiver_database(
    N: int,
    k: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> StarQuiverDatabase
```

`star_quiver_database` constructs and returns a [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase) for $k$-punctured Class $\mathcal{S}$ star quivers at central dimension `N`.

##### Parameters

- **`N`**, **`k`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Forwarded to [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

##### Returns

- **[`StarQuiverDatabase`](#mqtools.StarQuiverDatabase)**: Configured $k$-tail star quiver database.

```python
import mqtools as mq

sdb = mq.star_quiver_database(3, 4, min_hb=4)
print("Count:", sdb.count(), "HB dims:", [q.dim_hb for q in sdb.to_quivers()])
```

```text
Count: 1 HB dims: [4]
```

---

<a id="mqtools.E7QuiverDatabase"></a>
### 2.7 `E7QuiverDatabase`

```python
class mqtools.E7QuiverDatabase(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
)
```

`E7QuiverDatabase` subclasses [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase) to generate three-tailed extensions of $E_7^{(1)}$ describing 6d $E_7$ orbi-instanton compactifications and their mass deformations to 4d, imposing $T_\rho[G]$ leg lengths $(1, \ge 3, \ge 3)$ on unitary centers and $(2, \ge 4, \ge 4)$ on orthosymplectic centers.

##### Parameters

- **`N`** (`int`): Defining central dimension parameter.
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Same dimension bounds and global-form controls as [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

```python
import mqtools as mq

e7db = mq.E7QuiverDatabase(4)
print("Count:", e7db.count(), "Partitions:", e7db.to_partitions())
```

```text
Count: 1 Partitions: [[[2, 2], [1, 1, 1, 1], [1, 1, 1, 1]]]
```

---

<a id="mqtools.e7_quiver_database"></a>
### 2.8 `e7_quiver_database`

```python
mqtools.e7_quiver_database(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> E7QuiverDatabase
```

`e7_quiver_database` constructs and returns an [`E7QuiverDatabase`](#mqtools.E7QuiverDatabase) at central dimension `N`.

##### Parameters

- **`N`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Forwarded to [`E7QuiverDatabase`](#mqtools.E7QuiverDatabase).

##### Returns

- **[`E7QuiverDatabase`](#mqtools.E7QuiverDatabase)**: Configured $E_7$-family star quiver database.

```python
import mqtools as mq

qs = mq.e7_quiver_database(5).to_quivers()
print("N=5 count:", len(qs), "CB dims:", [q.dim_cb for q in qs])
```

```text
N=5 count: 1 CB dims: [26]
```

---

<a id="mqtools.E8QuiverDatabase"></a>
### 2.9 `E8QuiverDatabase`

```python
class mqtools.E8QuiverDatabase(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
)
```

`E8QuiverDatabase` subclasses [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase) to generate three-tailed extensions of $E_8^{(1)}$ describing 6d $E_8$ orbi-instanton magnetic quivers, imposing $T_\rho[G]$ leg lengths $(1, 2, \ge 5)$ on unitary centers and $(1, \ge 6, \ge 6)$ on orthosymplectic centers.

##### Parameters

- **`N`** (`int`): Defining central dimension parameter.
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Same dimension bounds and global-form controls as [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

```python
import mqtools as mq

e8db = mq.E8QuiverDatabase(6)
print("Count:", e8db.count(), "Partitions:", e8db.to_partitions())
```

```text
Count: 1 Partitions: [[[3, 3], [2, 2, 2], [1, 1, 1, 1, 1, 1]]]
```

---

<a id="mqtools.e8_quiver_database"></a>
### 2.10 `e8_quiver_database`

```python
mqtools.e8_quiver_database(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> E8QuiverDatabase
```

`e8_quiver_database` constructs and returns an [`E8QuiverDatabase`](#mqtools.E8QuiverDatabase) at central dimension `N`.

##### Parameters

- **`N`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Forwarded to [`E8QuiverDatabase`](#mqtools.E8QuiverDatabase).

##### Returns

- **[`E8QuiverDatabase`](#mqtools.E8QuiverDatabase)**: Configured $E_8$-family star quiver database.

```python
import mqtools as mq

qs = mq.e8_quiver_database(10).to_quivers()
print("N=10 count:", len(qs), "CB dims:", [q.dim_cb for q in qs])
```

```text
N=10 count: 2 CB dims: [67, 68]
```

---

## 3. Disk Queue & Parallel BFS Deformation Search

<a id="mqtools.DiskQueue"></a>
### 3.1 `DiskQueue`

```python
class mqtools.DiskQueue(
    directory: str | None = None,
    N: int | None = None,
    hb: int = 0,
    *,
    n_val: int | None = None,
) -> None
```

`DiskQueue` saves intermediate generations of quivers on disk in two rotating files (`queue_current_n{N}_hb{hb}.pkl` for the current layer and an append file for newly reached states) so that breadth-first deformation scans keep memory bounded. Entering a `with` block closes open files and removes temporary directories on exit.

##### Parameters

- **`directory`** (`str | None`, default `None`): Directory for queue files (`None` allocates a temporary directory removed on `cleanup()` or `with`-block exit).
- **`N`** (`int | None`, default `None`): Rank label in queue filenames (`0` when omitted).
- **`hb`** (`int`, default `0`): Higgs branch dimension label in queue filenames.
- **`n_val`** (`int | None`, default `None`): Compatibility keyword synonym for `N`.

```python
import tempfile
import mqtools as mq

with tempfile.TemporaryDirectory() as tmpdir:
    with mq.DiskQueue(tmpdir, N=4, hb=1) as dq:
        dq.enqueue(("seed_A", 0))
        dq.enqueue(("seed_B", 0))
        ready = dq.swap_layers()
        print("Ready:", ready, "Batch:", dq.fetch_batch(2))
```

```text
Ready: True Batch: [('seed_A', 0), ('seed_B', 0)]
```

---

<a id="mqtools.disk_queue"></a>
### 3.2 `disk_queue`

```python
mqtools.disk_queue(
    directory: str | None = None,
    N: int | None = None,
    hb: int = 0,
    *,
    n_val: int | None = None,
) -> DiskQueue
```

`disk_queue` constructs and returns a [`DiskQueue`](#mqtools.DiskQueue) on disk for breadth-first quiver scans.

##### Parameters

- **`directory`**, **`N`**, **`hb`**, **`n_val`**: Forwarded to [`DiskQueue`](#mqtools.DiskQueue).

##### Returns

- **[`DiskQueue`](#mqtools.DiskQueue)**: Configured two-file disk queue.

```python
import os
import mqtools as mq

with mq.disk_queue(N=3, hb=2) as dq:
    artifact = dq.path_for("checkpoint.json")
    print("Basename:", os.path.basename(artifact), "Pending:", len(dq))
```

```text
Basename: checkpoint.json Pending: 0
```

---

<a id="mqtools.DatabaseGraph"></a>
### 3.3 `DatabaseGraph`

```python
class mqtools.DatabaseGraph(
    *args,
    backend=None,
    **kwargs,
)
```

`DatabaseGraph` subclasses `networkx.DiGraph` to store Hasse and FI-deformation transition graphs. Since distinct subtraction sequences can reach the same quiver up to vertex relabeling, vertices are identified up to isomorphism by combining Weisfeiler--Lehman invariants with isomorphism checks, while directed edges store `"deformation"` and `"multiplier"` attributes. Each node stores the algebraic data of its quiver and reconstructs a [`Quiver`](quiver.md#mqtools.Quiver) object on demand.

```python
import mqtools as mq

g = mq.DatabaseGraph()
q1 = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
q2 = mq.deform_quiver(q1, "A3", multiplicity=3)
g.add_transition(q1, q2, "A3", multiplier=3)
print(g)
```

```text
DatabaseGraph(quivers=2, transitions=1)
```

#### 3.3.1 Quiver Insertion, Reconstruction & Transition Queries

```python
DatabaseGraph.add_quiver(
    quiver: Quiver,
    dim_hb: int | None = None,
    *,
    quiver_id: str | None = None,
) -> str

DatabaseGraph.add_transition(
    parent: str | Quiver,
    child: str | Quiver,
    deformation: str,
    multiplier: int = 1,
) -> None

DatabaseGraph.to_quiver(node_id: str) -> Quiver

DatabaseGraph.quivers() -> dict[str, Quiver]

DatabaseGraph.quiver_list() -> list[Quiver]

DatabaseGraph.transitions() -> list[tuple[str, str, str, int]]

DatabaseGraph.save(
    filename: str | os.PathLike[str],
    format: str | None = None,
    **kwargs: Any,
) -> str

DatabaseGraph.summary() -> str
```

These methods insert [`Quiver`](quiver.md#mqtools.Quiver) vertices after clearing transient `is_rebalancing` markers prior to Weisfeiler--Lehman hashing, while recording directed transitions between parent and child identifiers. We order reconstructed quiver lists by descending Coulomb-branch dimension. The method `.save(...)` writes the transition graph to JSON, `.mqdb`, or pickle files.

```python
import mqtools as mq

g = mq.DatabaseGraph()
q1 = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
q2 = mq.deform_quiver(q1, "A3", multiplicity=3)
g.add_transition(q1, q2, "A3", multiplier=3)
print(
    "CB dims:",
    [q.dim_cb for q in g.quiver_list()],
    "Edges:",
    [(d, m) for _, _, d, m in g.transitions()],
)
```

```text
CB dims: [17, 11] Edges: [('A3', 3)]
```

---

<a id="mqtools.database_graph"></a>
### 3.4 `database_graph`

```python
mqtools.database_graph(
    filename: str | None = None,
) -> DatabaseGraph
```

`database_graph` returns an empty [`DatabaseGraph`](#mqtools.DatabaseGraph) when `filename` is `None` (or absent on disk), and otherwise loads the transition graph from `filename`.

##### Parameters

- **`filename`** (`str | None`, default `None`): Path to an existing `.json`, `.mqdb`, or `.pkl` transition graph file.

##### Returns

- **[`DatabaseGraph`](#mqtools.DatabaseGraph)**: Empty or loaded transition graph.

```python
import mqtools as mq

g = mq.database_graph()
qid = g.add_quiver(mq.t_su(3))
print(g, "Reconstructed dim_CB:", g.to_quiver(qid).dim_cb)
```

```text
DatabaseGraph(quivers=1, transitions=0) Reconstructed dim_CB: 3
```

---

<a id="mqtools.process_hb_seeds"></a>
### 3.5 `process_hb_seeds`

```python
mqtools.process_hb_seeds(
    hb: int,
    seeds: list[Quiver],
    current_max_depth: int,
    output_dir: str | DiskQueue,
    *,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    include_affine: bool = True,
    fi_only: bool = False,
) -> str
```

`process_hb_seeds` expands star-shaped `seeds` at fixed Higgs-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H = \text{hb}$ by breadth-first search in memory, traversing up to `current_max_depth` consecutive non-star `Good` quivers before landing back on star-shaped quivers, and writes the transition graph to `dataquiver_hb{hb}.json` inside `output_dir`.

##### Parameters

- **`hb`** (`int`): Target quaternionic Higgs branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H$.
- **`seeds`** (`list[Quiver]`): Seed star-shaped quivers with $\dim_{\mathbb{H}}\mathcal{M}_H = \text{hb}$.
- **`current_max_depth`** (`int`): Maximum consecutive non-star tunnel depth (`0` restricts to direct star-to-star moves).
- **`output_dir`** (`str | DiskQueue`): Destination directory (or active [`DiskQueue`](#mqtools.DiskQueue)) for `dataquiver_hb{hb}.json`.
- **`rank_limit`**, **`algebra`**, **`include_affine`**, **`fi_only`**: Deformation slice filters forwarded to [`QuiverDeformer`](deformations.md#mqtools.QuiverDeformer).

##### Returns

- **`str`**: Status summary reporting the processed state count and output JSON path.

```python
from pathlib import Path
import tempfile
import mqtools as mq

seed = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
with tempfile.TemporaryDirectory() as tmpdir:
    status = mq.process_hb_seeds(1, [seed], 0, tmpdir)
    loaded = mq.load_database_graph(Path(tmpdir) / "dataquiver_hb1.json")
print(status.split("Saved to")[0].strip(), "|", loaded)
```

```text
HB=1: Processed 2 items. | DatabaseGraph(quivers=2, transitions=3)
```

---

<a id="mqtools.expand_batch"></a>
### 3.6 `expand_batch`

```python
mqtools.expand_batch(
    batch_data: tuple[list[tuple[Quiver, int, str | None, str]], int, int, int]
    | tuple[
        list[tuple[Quiver, int, str | None, str]],
        int,
        int,
        int,
        dict[str, Any],
    ],
) -> list[dict[str, Any]]
```

`expand_batch` expands one batch of `(quiver, tunnel_depth, ancestor_id, path_str)` states at fixed $\dim_{\mathbb{H}}\mathcal{M}_H$ and returns non-isomorphic `"star"` and `"tunnel"` transition records for [`run_bfs_pipeline`](#mqtools.run_bfs_pipeline).

##### Parameters

- **`batch_data`** (`tuple`): 4-tuple `(quiver_list, n_val, hb_val, max_depth)` or 5-tuple `(quiver_list, n_val, hb_val, max_depth, deform_opts)`, where `deform_opts` provides keyword options for `QuiverDeformer.find_subtractions`.

##### Returns

- **`list[dict[str, Any]]`**: Non-isomorphic `"star"` and `"tunnel"` transition records.

```python
import mqtools as mq

seed = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
qid = mq.get_quiver_id(seed)
records = mq.expand_batch(([(seed, 0, qid, "")], 4, 1, 0))
print([(r["type"], r["edge_info"], r["res_q"].dim_cb) for r in records])
```

```text
[('star', ('A3', 3), 11), ('star', ('A4', 2), 11), ('star', ('A7', 1), 11)]
```

---

<a id="mqtools.run_bfs_pipeline"></a>
### 3.7 `run_bfs_pipeline`

```python
mqtools.run_bfs_pipeline(
    seeds: list[Quiver],
    *,
    hb: int | None = None,
    max_tunnel_depth: int = 1,
    batch_size: int = 32,
    workers: int = 1,
    executor: str = "auto",
    directory: str | None = None,
    output_file: str | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    include_affine: bool = True,
    fi_only: bool = False,
) -> DatabaseGraph
```

We encounter non-star intermediates whenever an FI subtraction crosses the central hub of a star quiver $Q_0 \in \mathcal{S}$, since the $\mathrm{U}(m)$ rebalancing node can bridge two or more legs into a two-hub or cyclic quiver $Q_1 \notin \mathcal{S}$ before a later subtraction lands back in $\mathcal{S}$. Starting from `seeds` at fixed $h = \dim_{\mathbb{H}}\mathcal{M}_H$ and depth bound $d_{\max} \ge 0$ (`max_tunnel_depth`), `run_bfs_pipeline` scans multi-step chains ($1 \le k \le d_{\max} + 1$) of the form

$$
Q_0 \xrightarrow{\; m_1 T_1 \;} Q_1 \xrightarrow{\; m_2 T_2 \;} \cdots \xrightarrow{\; m_k T_k \;} Q_k\,, \qquad Q_0, Q_k \in \mathcal{S}\,, \qquad Q_1, \dots, Q_{k-1} \notin \mathcal{S}\,,
$$

where $\mathcal{S}$ denotes the set of star-shaped quivers and every `Good` quiver $Q_j$ remains connected with $\dim_{\mathbb{H}}\mathcal{M}_H(Q_j) = h$. For $d_{\max} = 0$, only single steps ($k = 1$) inside $\mathcal{S}$ are kept. Choosing $d_{\max} \ge 1$ instead traverses up to $d_{\max}$ non-star intermediates and records the composite flows $Q_0 \to Q_k$ (such as `"D5->D4"`) in a [`DatabaseGraph`](#mqtools.DatabaseGraph), saving intermediate generations on disk through [`DiskQueue`](#mqtools.DiskQueue) while running in a single process or in parallel over `workers`.

##### Parameters

- **`seeds`** (`list[Quiver]`): Non-empty list of seed quivers sharing a common Higgs branch dimension.
- **`hb`** (`int | None`, default `None`): Target Higgs branch dimension (`seeds[0].dim_hb` when `None`).
- **`max_tunnel_depth`** (`int`, default `1`): Maximum consecutive non-star intermediate steps (`0` for star-to-star moves only).
- **`batch_size`** (`int`, default `32`): Number of states processed per `expand_batch` call.
- **`workers`** (`int`, default `1`): Number of parallel workers (`1` runs sequentially in the current process).
- **`executor`** (`str`, default `"auto"`): Parallel execution mode when `workers > 1` (`"auto"`, `"process"`, or `"thread"`).
- **`directory`** (`str | None`, default `None`): Directory for `DiskQueue` files.
- **`output_file`** (`str | None`, default `None`): Destination path where the `DatabaseGraph` is saved.
- **`rank_limit`**, **`algebra`**, **`include_affine`**, **`fi_only`**: Deformation slice filters forwarded to [`QuiverDeformer`](deformations.md#mqtools.QuiverDeformer).

##### Returns

- **[`DatabaseGraph`](#mqtools.DatabaseGraph)**: Transition graph of `Good` star quivers and FI-deformation edges.

```python
from pathlib import Path
import tempfile
import mqtools as mq

seed = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
with tempfile.TemporaryDirectory() as tmpdir:
    out_json = Path(tmpdir) / "bfs_out.json"
    g = mq.run_bfs_pipeline(
        [seed], max_tunnel_depth=0, workers=1, output_file=str(out_json)
    )
print(g, "CB dims:", [q.dim_cb for q in g.quiver_list()])
```

```text
DatabaseGraph(quivers=2, transitions=3) CB dims: [17, 11]
```

---

<a id="mqtools.save_database_graph"></a>
### 3.8 `save_database_graph`

```python
mqtools.save_database_graph(
    graph: nx.DiGraph,
    filename: str,
) -> str
```

`save_database_graph` writes a `networkx.DiGraph` or [`DatabaseGraph`](#mqtools.DatabaseGraph) to `filename` in node-link JSON format through a temporary file in the same directory so that interrupted writes do not corrupt an existing file.

##### Parameters

- **`graph`** (`nx.DiGraph`): Directed transition graph to save.
- **`filename`** (`str`): Target JSON path on disk.

##### Returns

- **`str`**: Written filesystem path `filename`.

```python
from pathlib import Path
import tempfile
import mqtools as mq

g = mq.DatabaseGraph()
g.add_quiver(mq.t_su(3))
with tempfile.TemporaryDirectory() as tmpdir:
    out_json = Path(tmpdir) / "db_graph.json"
    saved = mq.save_database_graph(g, str(out_json))
    print("Saved:", Path(saved).name, "Exists:", Path(saved).is_file())
```

```text
Saved: db_graph.json Exists: True
```

---

<a id="mqtools.load_database_graph"></a>
### 3.9 `load_database_graph`

```python
mqtools.load_database_graph(
    filename: str | os.PathLike[str] | None = None,
) -> DatabaseGraph
```

`load_database_graph` loads a [`DatabaseGraph`](#mqtools.DatabaseGraph) from a `.json` or `.mqdb` file (or `.pkl` archive) on disk, returning an empty `DatabaseGraph` whenever `filename` is `None` or not yet present.

##### Parameters

- **`filename`** (`str | os.PathLike[str] | None`, default `None`): Source file path on disk.

##### Returns

- **[`DatabaseGraph`](#mqtools.DatabaseGraph)**: Loaded directed transition graph.

```python
from pathlib import Path
import tempfile
import mqtools as mq

g = mq.DatabaseGraph()
g.add_quiver(mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]]))
with tempfile.TemporaryDirectory() as tmpdir:
    out_json = Path(tmpdir) / "e6_graph.json"
    mq.save_database_graph(g, str(out_json))
    restored = mq.load_database_graph(out_json)
print(restored, "Restored dim_CB:", restored.quiver_list()[0].dim_cb)
```

```text
DatabaseGraph(quivers=1, transitions=0) Restored dim_CB: 11
```

---

<a id="mqtools.load_visited_ids"></a>
### 3.10 `load_visited_ids`

```python
mqtools.load_visited_ids(
    filename: str,
) -> set[str]
```

`load_visited_ids` reads only the node `"id"` strings from a JSON graph file without constructing `networkx.DiGraph` or [`Quiver`](quiver.md#mqtools.Quiver) objects, returning `set()` if `filename` is missing or unreadable.

##### Parameters

- **`filename`** (`str`): Path to a JSON graph file on disk.

##### Returns

- **`set[str]`**: Set of visited Weisfeiler--Lehman quiver node identifiers.

```python
from pathlib import Path
import tempfile
import mqtools as mq

q = mq.t_su(3)
g = mq.DatabaseGraph()
qid = g.add_quiver(q)
with tempfile.TemporaryDirectory() as tmpdir:
    out_json = Path(tmpdir) / "visited.json"
    mq.save_database_graph(g, str(out_json))
    ids = mq.load_visited_ids(str(out_json))
print("Count:", len(ids), "Contains qid:", qid in ids)
```

```text
Count: 1 Contains qid: True
```
