# Reference: Hasse & Deformation Diagrams

In this reference, we document the classes and functions that construct Coulomb-branch Hasse diagrams and Higgs-branch-preserving RG-flow diagrams for 3d $\mathcal{N}=4$ magnetic quivers. Starting from a top quiver $Q_0$, `HasseDiagram` iterates Kraft--Procesi subtraction along solid arrows and hyperkähler quotients along dashed arrows, merging isomorphic leaf quivers at each dimension $d = \dim_{\mathbb{H}}\mathcal{M}_C$ into a single stratum. Maximal chains from $Q_0$ to minimal leaves form the spines. On the other hand, `DeformerDiagram` scans Fayet--Iliopoulos and Dynkin deformations $m \cdot T$ so that only connected `Good` daughter quivers satisfying $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$ enter the RG-flow diagram. Both classes share the directed-graph indexing of `BaseDiagram`. We also match Coulomb-branch Hasse diagrams against classical and exceptional nilpotent orbit closures and export figures to Matplotlib or LaTeX TikZ. For worked derivations, see [Hasse Diagrams, Spines & Visualization](../guides/13_hasse_diagrams.md) together with [Quiver Class](quiver.md#mqtools.Quiver) and [Quiver Subtractions, Deformations & Quotients](deformations.md).

---

## 1. Stratification & Deformation Diagram Classes

<a id="mqtools.BaseDiagram"></a>
### 1.1 `BaseDiagram`

```python
class mqtools.BaseDiagram(
    quiver: Quiver,
    auto_build: bool = False,
    **build_kwargs: Any,
) -> None
```

`BaseDiagram` provides the directed graph shared by [`HasseDiagram`](#mqtools.HasseDiagram) and [`DeformerDiagram`](#mqtools.DeformerDiagram). Isomorphic quivers are merged by Weisfeiler--Lehman hashing during graph construction so that each isomorphism class receives a single integer ID ($0, 1, \dots$).

| Operation / Attribute | Description |
| :--- | :--- |
| `len(diag)` | Runs `.build()` if `diag` is not yet populated and returns the number of non-isomorphic quivers in `.theories` |
| `diag[i]` / `diag["Qi"]` | Retrieves the leaf or daughter [`Quiver`](quiver.md#mqtools.Quiver) $Q_i$ by integer index or `"Qi"` label |
| `.nodes` / `.theories` | Contiguous integer IDs `[0, 1, ...]` and dictionary `{id: Quiver}` up to graph isomorphism |
| `.edges` / `.diagram` | Directed transitions `(u, v, data)` stored in the `networkx.DiGraph` attribute `.diagram` |
| `.parent_quiver` | Top UV [`Quiver`](quiver.md#mqtools.Quiver) $Q_0$ |

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Top UV magnetic quiver $Q_0$.
- **`auto_build`** (`bool`, default `False`): If `True`, runs `.build(**build_kwargs)` upon construction.
- **`**build_kwargs`** (`Any`): Keyword arguments forwarded to `.build(...)`.

```python
import mqtools as mq

diag = mq.BaseDiagram(mq.t_su(3))
print("Root dim_CB:", diag.parent_quiver.dim_cb, "Initial nodes:", diag.nodes)
```

```text
Root dim_CB: 3 Initial nodes: []
```

---

<a id="mqtools.HasseDiagram"></a>
### 1.2 `HasseDiagram`

```python
class mqtools.HasseDiagram(
    quiver: Quiver | QuiverUnion,
    auto_build: bool = False,
    **build_kwargs: Any,
) -> None
```

`HasseDiagram` constructs the moduli-space Hasse diagram of a 3d $\mathcal{N}=4$ quiver $Q_0$ (or multi-cone [`QuiverUnion`](core.md#mqtools.QuiverUnion)), mapping out the symplectic stratification of $\mathcal{M}_C(Q_0)$ or $\mathcal{M}_H(Q_0)$ under Kraft--Procesi subtraction, decorated subtraction, unitary or orthosymplectic decay and fission, or direct Higgs-branch subtraction. Framed unitary root quivers are unframed by Crawley--Boevey addition on the Coulomb branch. Each affine Dynkin or Kleinian Kraft--Procesi step removes a minimal transverse slice of quaternionic dimension

$$
\Delta\dim_{\mathbb{H}}\mathcal{M}_C\bigl(\mathfrak{g}^{(1)}\bigr) = h^\vee(\mathfrak{g}) - 1\,, \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_C(A_{k-1}) = 1\,,
$$

and records a solid arrow (`style="solid"`). Hyperkähler quotients by unitary or orthosymplectic flavor groups add dashed arrows (`style="dashed"`), whereas any pair $(Q_u, Q_v)$ admitting both a Kraft--Procesi slice and a quotient jump (such as $\mathrm{U}(1)-[\mathrm{U}(2)]$, where $Q_0 \to Q_1$ carries both $A_1^{(1)}$ and $\mathrm{SO}(2)$) takes `style="both"`. Isomorphic quivers at the same Coulomb-branch dimension merge under Weisfeiler--Lehman hashing.

##### Parameters

- **`quiver`** (`Quiver | QuiverUnion`): Top UV [`Quiver`](quiver.md#mqtools.Quiver) or multi-cone [`QuiverUnion`](core.md#mqtools.QuiverUnion).
- **`auto_build`** (`bool`, default `False`): If `True`, builds the Hasse diagram upon construction.
- **`**build_kwargs`** (`Any`): Keyword arguments passed to `HasseDiagram.build(...)`.

```python
import mqtools as mq

hd = mq.HasseDiagram(mq.t_su(4), auto_build=True)
print(
    "Theories:", len(hd), "Edges:", [(u, v, d["types"]) for u, v, d in hd.edges]
)
```

```text
Theories: 5 Edges: [(0, 1, ['A3']), (1, 2, ['A1^(1)']), (2, 3, ['A1^(1)']), (3, 4, ['A3^(1)'])]
```

<a id="mqtools.HasseDiagram.build"></a>
<a id="mqtools.HasseDiagram.get_spines"></a>
<a id="mqtools.HasseDiagram.get_minimal_theories"></a>
<a id="mqtools.HasseDiagram.identify_nilpotent_orbit"></a>
<a id="mqtools.HasseDiagram.summary"></a>

#### 1.2.1 Stratification Build, Spines & Nilpotent Orbit Identification

```python
HasseDiagram.build(
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    max_depth: int | None = None,
    quotient_templates: Any = None,
    quotient_depth_limit: int = 0,
    allowed_transitions: list[str] | None = None,
    *,
    mode: str = "auto",
    branch: str = "coulomb",
    decorated: bool | None = None,
    transitive_reduction: bool = False,
    wreathing: Any = None,
    mitosis: bool = False,
    quotients: Any = None,
    max_quotient_jumps: int | None = 1,
    include_kleinian: bool | None = None,
    include_submultiplicity: bool | None = None,
    include_exotic_slices: bool | None = None,
    include_node_merging: bool = True,
    allow_bad_quivers: bool = False,
    allow_ugly: bool = True,
    collapse_equivalences: bool = True,
    _input_cones: list[Quiver] | None = None,
) -> HasseDiagram

HasseDiagram.get_spines() -> dict[str, list[str]]

HasseDiagram.get_minimal_theories() -> list[int]

HasseDiagram.identify_nilpotent_orbit(
    algebra: str,
    *,
    check_poset: bool = True,
    match_slices: bool = True,
    strict_poset: bool = False,
    warn: bool = True,
) -> NilpotentOrbitList

HasseDiagram.summary() -> str
```

We build and query the stratification of symplectic leaves on $\mathcal{M}_C(Q_0)$ or $\mathcal{M}_H(Q_0)$ with the methods below:

- **`build(...)`**: Stratifies the chosen `branch` (`"coulomb"`, `"higgs"`, or `"full"` for the mixed Coulomb--Higgs phase diagram) according to `mode` (`"auto"`, `"subtraction"`, `"decorated"`, `"decay_fission"`, or `"addition"`), together with any requested `quotients` (such as `"SU(2)"` or `True`), diagram-automorphism `wreathing`, or cone `mitosis`. On non-simply-laced quivers, `mode="auto"` (or `decorated=True`) enables decorated subtraction and node merging so that sub-multiplicity and exotic slices (`ag2`, `cg2`, `af4`, `cf4`, `ac_n`, `ae6`) are tracked, while `transitive_reduction=True` prunes composite jumps. A `"Bad"` root quiver raises `ValueError` unless `allow_bad_quivers=True`.
- **`get_spines()`**: Returns maximal root-to-sink chains, keyed by `"Main KP Branch"` and any quotient branch labels.
- **`get_minimal_theories()`**: Returns the integer IDs of minimal leaves with out-degree $0$.
- **`identify_nilpotent_orbit(algebra, check_poset=True, match_slices=True, strict_poset=False, warn=True)`**: Matches $2\dim_{\mathbb{H}}\mathcal{M}(Q_0)$ against [`NilpotentOrbitCatalog`](nilpotent_orbits.md#mqtools.NilpotentOrbitCatalog) and resolves equidimensional candidates by comparing their dimension-graded closure posets and FJLS/Kraft--Procesi slice labels when `check_poset=True` and `match_slices=True`.

```python
import mqtools as mq

hd = mq.HasseDiagram(mq.t_su([2, 1, 1])).build()
orbs = hd.identify_nilpotent_orbit("A3")
print(
    "Spines:",
    hd.get_spines(),
    "Minimal:",
    hd.get_minimal_theories(),
    "Orbit:",
    orbs.labels,
)
```

```text
Spines: {'Main KP Branch': ['A3', 'A1^(1)', 'A1^(1)']} Minimal: [3] Orbit: ['[2, 1, 1]']
```

<a id="mqtools.HasseDiagram.transitive_reduction"></a>
<a id="mqtools.HasseDiagram.dual_diagram"></a>
<a id="mqtools.HasseDiagram.is_isomorphic"></a>
<a id="mqtools.HasseDiagram.namikawa_weyl_group"></a>

#### 1.2.2 Transitive Reduction, 3d Mirror Inversion, Poset Isomorphism & Namikawa--Weyl Groups

```python
HasseDiagram.transitive_reduction() -> HasseDiagram

HasseDiagram.dual_diagram() -> HasseDiagram

HasseDiagram.is_isomorphic(
    other: HasseDiagram | OrbitHasseDiagram | nx.DiGraph,
    *,
    match_slices: bool = True,
    use_transitive_reduction: bool = True,
) -> bool

HasseDiagram.namikawa_weyl_group() -> dict[str, Any]
```

These operations relate the stratification poset to symplectic duality and $\mathbb{Q}$-factorial terminalization:

- **`transitive_reduction()`**: Returns a copy keeping only minimal cover degenerations (removing edges spanned by multi-step paths).
- **`dual_diagram()`**: Reverses the partial order and interchanges Kleinian singularities with minimal nilpotent orbit closures ($A_n \leftrightarrow a_n$, $D_n \leftrightarrow d_n$, $E_n \leftrightarrow e_n$) under 3d mirror symmetry.
- **`is_isomorphic(other, match_slices=True, use_transitive_reduction=True)`**: Tests directed-poset isomorphism (and slice-label agreement when `match_slices=True`) against another `HasseDiagram`, [`OrbitHasseDiagram`](nilpotent_orbits.md#mqtools.OrbitHasseDiagram), or `networkx.DiGraph`.
- **`namikawa_weyl_group()`**: Reads off the codimension-$1$ Kleinian surface slices at the top of the diagram and returns the direct product $W_{\text{Nam}} = \prod_a W(\Gamma_a)$ of their Weyl reflection groups on unitary quivers.

```python
import mqtools as mq

hd = mq.hasse_diagram(mq.t_su(3), transitive_reduction=True)
ohd = mq.nilpotent_orbit_hasse_diagram("A2")
print(
    "Reduced edges:",
    len(hd.transitive_reduction().edges),
    "Dual edges:",
    len(hd.dual_diagram().edges),
    "Iso to N(sl3):",
    hd.is_isomorphic(ohd),
    "W_Nam:",
    hd.namikawa_weyl_group()["label"],
)
```

```text
Reduced edges: 2 Dual edges: 2 Iso to N(sl3): True W_Nam: S3
```

#### 1.2.3 Visualization & LaTeX TikZ Export

```python
HasseDiagram.plot(**kwargs: Any) -> Any

HasseDiagram.plot_spines(
    filename: str | None = None,
    spine_choice: int | str | None = None,
    side_by_side: bool = False,
    save_to: str | None = None,
    **kwargs: Any,
) -> Any

HasseDiagram.plot_theory_gallery(
    cols: int = 3,
    filename: str | None = None,
    save_to: str | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    label: str = "N",
    node_size: int | float = 350,
    flavor_node_size: int | float | None = None,
    font_size: int = 8,
    layout: str | dict[int, tuple[float, float]] = "auto",
    gauge_shape: str = "o",
    flavor_shape: str = "s",
    edge_width: float = 1.5,
    node_color: Any = None,
    node_alpha: float | None = None,
) -> Figure | None

HasseDiagram.to_tikz(
    layout: str = "dimension",
    include_preamble: bool = False,
    baseline: str = "0",
    font: str = "\\footnotesize",
    scale: float = 1.5,
    show_dim: bool = True,
    filename: str | None = None,
    node_color: Any = None,
) -> str

HasseDiagram.save(
    path: Any,
    format: str | None = None,
    **kwargs: Any,
) -> Any
```

We draw the Coulomb-branch Hasse diagram with `plot`, grading vertex heights by quaternionic dimension $\dim_{\mathbb{H}}\mathcal{M}_C$ or $\dim_{\mathbb{H}}\mathcal{M}_H$ (or using hierarchical and spring layouts) and embedding leaf quivers whenever `draw_quivers=True`. All distinct leaves can be arranged in a grid with `plot_theory_gallery`, while `to_tikz` produces a dimension-graded TikZ diagram in which Kraft--Procesi slices appear as solid arrows and quotients as dashed arrows.

We can also save Hasse diagrams on disk. In particular, `.save()` writes the diagram to a `.mqdb` archive or JSON file, while `mq.load()` restores all leaf quivers and transition labels.

```python
from pathlib import Path
import tempfile
import mqtools as mq

hd = mq.hasse_diagram(mq.t_su(3))
tikz = hd.to_tikz(layout="dim_hb")
fig = hd.plot_theory_gallery(cols=2, show=False, return_fig=True)
with tempfile.TemporaryDirectory() as tmpdir:
    saved_path = hd.save(Path(tmpdir) / "tsu3_hasse.mqdb")
    reloaded = mq.load(saved_path)
print(
    tikz.splitlines()[0],
    "Gallery axes:",
    len(fig.axes),
    "Reloaded:",
    len(reloaded),
)
```

```text
\begin{tikzpicture}[baseline=0,font=\footnotesize] Gallery axes: 4 Reloaded: 3
```

---

<a id="mqtools.DeformerDiagram"></a>
### 1.3 `DeformerDiagram`

```python
class mqtools.DeformerDiagram(
    quiver: Quiver,
    auto_build: bool = False,
    **build_kwargs: Any,
) -> None
```

`DeformerDiagram` constructs the RG-flow diagram of connected `Good` (non-scaled-affine) 3d $\mathcal{N}=4$ magnetic quivers reached from $Q_0$ by subtracting rescaled finite and affine Dynkin subquivers $m \cdot T$. Along Fayet--Iliopoulos flows on unframed quivers of unitary nodes, supersymmetric vacua satisfy

$$
\sum_{i \in \mathcal{A}} \zeta_i N_i = 0\,, \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0\,,
$$

which `check_hb=True` enforces at every step (accounting for Kac--Tits adjoint loops on $\mathrm{U}(m)$ rebalancing vertices for $m \ge 2$ and decoupled free hypermultiplets for $m = 1$). Isomorphic quivers are merged up to vertex relabeling by Weisfeiler--Lehman hashing, ignoring rebalancing markers.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Top UV magnetic quiver $Q_0$.
- **`auto_build`** (`bool`, default `False`): If `True`, runs `.build(**build_kwargs)` upon construction.
- **`**build_kwargs`** (`Any`): Keyword arguments passed to `DeformerDiagram.build(...)`.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
dd = mq.DeformerDiagram(q, auto_build=True, fi_only=True, max_depth=1)
print("Theories:", len(dd), "IR sinks:", dd.get_minimal_theories())
```

```text
Theories: 5 IR sinks: [1, 2, 3, 4]
```

#### 1.3.1 Deformation Graph Traversal

```python
DeformerDiagram.build(
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    max_depth: int | None = None,
    *,
    include_affine: bool = True,
    fi_only: bool = False,
    check_hb: bool = True,
    unit_ranks: bool | str = False,
) -> DeformerDiagram

DeformerDiagram.get_minimal_theories() -> list[int]

DeformerDiagram.summary() -> str
```

Using [`QuiverDeformer`](deformations.md#mqtools.QuiverDeformer), `build` scans admissible Dynkin subquivers starting from $Q_0$ and labels each edge $(u, v)$ by its Dynkin type and multiplicity. Setting `unit_ranks=True` also includes unit-rank $D_\ell$ and $E_\ell$ subquivers (such as $D_4^{(1)} \to A_2^{(1)}$), while `get_minimal_theories` returns the IR fixed points of out-degree $0$.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
dd = mq.DeformerDiagram(q).build(algebra="A3", max_depth=1)
print(
    "Edges:",
    [(u, v, d["types"]) for u, v, d in dd.edges],
    "Leaf CB:",
    dd[1].dim_cb,
)
```

```text
Edges: [(0, 1, ['A3 (x3)'])] Leaf CB: 11
```

---

## 2. Diagram Functions & Spine Plotting

<a id="mqtools.hasse_diagram"></a>
### 2.1 `hasse_diagram`

```python
mqtools.hasse_diagram(
    quiver: Quiver | QuiverUnion | str,
    build: bool = True,
    **kwargs: Any,
) -> HasseDiagram
```

`hasse_diagram` constructs a [`HasseDiagram`](#mqtools.HasseDiagram) from a top [`Quiver`](quiver.md#mqtools.Quiver), [`QuiverUnion`](core.md#mqtools.QuiverUnion), or quiver string and computes its symplectic-leaf transitions whenever `build=True`. Passing `build=False` returns the unbuilt diagram.

##### Parameters

- **`quiver`** (`Quiver | QuiverUnion | str`): Root UV [`Quiver`](quiver.md#mqtools.Quiver), multi-cone [`QuiverUnion`](core.md#mqtools.QuiverUnion), or linear quiver string.
- **`build`** (`bool`, default `True`): If `True`, runs `HasseDiagram.build(**kwargs)` before returning.
- **`**kwargs`** (`Any`): Keyword arguments passed to `HasseDiagram.build` (`mode`, `branch`, `decorated`, `transitive_reduction`, `wreathing`, `mitosis`, `rank_limit`, `algebra`, `max_depth`, `quotients`, `max_quotient_jumps`, `include_kleinian`, `allow_bad_quivers`).

##### Returns

- **[`HasseDiagram`](#mqtools.HasseDiagram)**: Populated (or not yet built) moduli-space Hasse diagram.

```python
import mqtools as mq

hd = mq.hasse_diagram("1-2-[3]")
print("Count:", len(hd), "Spines:", hd.get_spines())
```

```text
Count: 3 Spines: {'Main KP Branch': ['A2', 'A2^(1)']}
```

---

<a id="mqtools.deformation_diagram"></a>
### 2.2 `deformation_diagram`

```python
mqtools.deformation_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> DeformerDiagram
```

`deformation_diagram` scans rescaled finite and affine Dynkin subquivers $m \cdot T$ to construct the [`DeformerDiagram`](#mqtools.DeformerDiagram) of connected `Good` daughter quivers preserving $\dim_{\mathbb{H}}\mathcal{M}_H$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$). It serves as the primary function for RG-flow diagrams and is aliased by [`deformer_diagram`](#mqtools.deformer_diagram).

##### Parameters

- **`quiver`** (`Quiver | str`): Root UV [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`build`** (`bool`, default `True`): If `True`, builds the diagram before returning.
- **`**kwargs`** (`Any`): Keyword arguments passed to `DeformerDiagram.build` (`rank_limit`, `algebra`, `max_depth`, `include_affine`, `fi_only`, `check_hb`, `unit_ranks`).

##### Returns

- **[`DeformerDiagram`](#mqtools.DeformerDiagram)**: Populated (or not yet built) deformation diagram.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
dd = mq.deformation_diagram(q, max_depth=1)
print("Theories:", len(dd), "Edges:", len(dd.edges))
```

```text
Theories: 4 Edges: 3
```

---

<a id="mqtools.deformer_diagram"></a>
### 2.3 `deformer_diagram`

```python
mqtools.deformer_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> DeformerDiagram
```

`deformer_diagram` builds a [`DeformerDiagram`](#mqtools.DeformerDiagram) of connected good quivers in the IR from a [`Quiver`](quiver.md#mqtools.Quiver) or quiver string, equivalent to [`deformation_diagram`](#mqtools.deformation_diagram). Setting `build=False` defers the search until the diagram is built.

##### Parameters

- **`quiver`** (`Quiver | str`): Root UV [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`build`** (`bool`, default `True`): If `True`, runs `DeformerDiagram.build(**kwargs)` before returning.
- **`**kwargs`** (`Any`): Keyword arguments passed to `DeformerDiagram.build` (`rank_limit`, `algebra`, `max_depth`, `include_affine`, `fi_only`, `check_hb`, `unit_ranks`).

##### Returns

- **[`DeformerDiagram`](#mqtools.DeformerDiagram)**: Populated (or not yet built) deformation diagram.

```python
import mqtools as mq

q = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
dd = mq.deformer_diagram(q, max_depth=2)
print("Theories:", len(dd), "Minimal IDs:", dd.get_minimal_theories())
```

```text
Theories: 8 Minimal IDs: [3, 4, 5, 6, 7]
```

---

<a id="mqtools.interactive_spine_plot"></a>
### 2.4 `interactive_spine_plot`

```python
mqtools.interactive_spine_plot(
    hasse_diagram: HasseDiagram,
    filename: str | None = None,
    spine_choice: int | str | None = None,
    side_by_side: bool = False,
    save_to: str | None = None,
    **kwargs: Any,
) -> Any
```

We use `interactive_spine_plot` to extract maximal chains of symplectic degenerations from $Q_0$ to minimal leaves in `hasse_diagram` and plot those sub-diagrams with Matplotlib. Passing an integer index or branch label to `spine_choice` selects a single spine without prompting on standard input.

##### Parameters

- **`hasse_diagram`** ([`HasseDiagram`](#mqtools.HasseDiagram)): Coulomb-branch Hasse diagram, built on demand if not yet populated.
- **`filename`** (`str | None`, default `None`): Output image path (`".png"`, `".pdf"`, or `".svg"`), or `None`.
- **`spine_choice`** (`int | str | None`, default `None`): Spine index or key (`0` or `1..N`, `"longest"` / `"main"`, `"all"`, or a key of `get_spines()`); prompts only when `None` in an interactive terminal.
- **`side_by_side`** (`bool`, default `False`): For `spine_choice="all"`, draws all spines in a horizontal multi-panel figure rather than separate figures.
- **`save_to`** (`str | None`, default `None`): Alternative output path equivalent to `filename`.
- **`**kwargs`** (`Any`): Forwarded to `HasseDiagram.plot` (`layout`, `draw_quivers`, `quiver_size`, figure dimensions, and `show`).

##### Returns

- **`Figure | list[Figure] | None`**: Matplotlib figure (or list of figures) if `return_fig=True`, else `None`.

##### Raises

- **`ValueError`**: If `spine_choice` lies outside $0 \le k \le N_{\text{spines}}$ or fails to match any branch label in `hasse_diagram.get_spines()`.

```python
from pathlib import Path
import tempfile
import mqtools as mq

hd = mq.hasse_diagram(mq.t_su(4))
with tempfile.TemporaryDirectory() as tmpdir:
    spine_png = Path(tmpdir) / "spine.png"
    hd_file = Path(tmpdir) / "tsu4_hd.mqdb"
    mq.interactive_spine_plot(
        hd, spine_choice=0, layout="dim_hb", save_to=str(spine_png), show=False
    )
    hd.save(hd_file)
    restored = mq.load(hd_file)
    print("Saved:", spine_png.is_file(), "Restored theories:", len(restored))
```

```text
Saved: True Restored theories: 5
```
