# Reference: Hasse & Deformation Diagrams

In this reference, we document the diagram classes and plotting routines that map Coulomb-branch symplectic stratifications and Higgs-branch-preserving deformation graphs of $3\text{d}\ \mathcal{N}=4$ magnetic quivers. Here, each vertex represents an isomorphism class of quivers. The Coulomb branch $\mathcal{M}_C(\mathsf{Q}_0)$ decomposes into a partially ordered set of symplectic leaves linked by Kraft--Procesi affine Dynkin slices or hyperkähler quotients, which `HasseDiagram` constructs starting from a UV root theory $\mathsf{Q}_0$. Mass and Fayet--Iliopoulos flows are tracked by `DeformerDiagram` instead. Since both constructions produce directed graphs of magnetic quivers (up to vertex relabeling), they inherit integer node indexing and Weisfeiler--Lehman isomorphism deduplication from the shared base class `BaseDiagram`. Note that `interactive_spine_plot` isolates maximal root-to-sink chains. We also provide dimension-graded closure-poset matching against classical and exceptional nilpotent orbits, together with standalone Matplotlib gallery figures and LaTeX TikZ code. Worked physical applications appear in [Hasse Diagrams, Spines & Visualization](../guides/13_hasse_diagrams.md) together with [Quiver Class](quiver.md#mqtools.Quiver) and [Quiver Subtractions, Deformations & Quotients](deformations.md).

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

`BaseDiagram` defines the directed graph structure shared by [`HasseDiagram`](#mqtools.HasseDiagram) and [`DeformerDiagram`](#mqtools.DeformerDiagram). Each distinct theory, in particular, receives a contiguous integer ID ($0, 1, \dots$) during traversal after Weisfeiler--Lehman hashing merges isomorphic daughter quivers, while hierarchical or dimension-graded coordinate modes organize Matplotlib figures and TikZ output. The main indexing operations and attributes are summarized below:

- **`len(diag)`**: When a diagram `diag` has not yet been populated, evaluating `len(diag)` runs `.build()` on demand before returning the total count of non-isomorphic quivers in `.theories`.
- **`diag[i]` / `diag["Qi"]`**: Here, integer or `"Qi"` indexing selects $\mathsf{Q}_i$.
- **`.nodes` / `.theories`**: Since Weisfeiler--Lehman deduplication merges relabeled graphs during traversal, `.nodes` stores contiguous integer IDs while `.theories` maps each ID to its representative [`Quiver`](quiver.md#mqtools.Quiver).
- **`.edges` / `.diagram`**: Directed `(u, v, data)` transitions reside in the underlying `networkx.DiGraph` attribute `.diagram`.
- **`.parent_quiver`**: We store the UV root [`Quiver`](quiver.md#mqtools.Quiver) $\mathsf{Q}_0$ here.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Root UV magnetic quiver $\mathsf{Q}_0$.
- **`auto_build`** (`bool`, default `False`): If `True`, runs `.build(**build_kwargs)` when the object is created.
- **`**build_kwargs`** (`Any`): Keyword arguments saved for a later or immediate call to `.build(...)`.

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
    quiver: Quiver,
    auto_build: bool = False,
    **build_kwargs: Any,
) -> None
```

`HasseDiagram` constructs the Coulomb-branch Hasse diagram of a $3\text{d}\ \mathcal{N}=4$ magnetic quiver $\mathsf{Q}_0$, mapping out the partially ordered set of symplectic leaves $\mathcal{L}_i \subset \mathcal{M}_C(\mathsf{Q}_0)$ obtained through quiver subtraction. Here, directed edges track elementary degenerations between adjacent leaves. Under affine Dynkin and Kleinian Kraft--Procesi transitions, each step removes a minimal transverse slice of quaternionic dimension $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g}) - 1$ (or $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$ for $A_{k-1}$) and records a solid transition arrow. Framed root quivers are unframed under Crawley--Boevey addition before matching. When hyperkähler quotient subtractions are enabled as well, unitary or orthosymplectic gauge quotients appear as dashed arrows in `.edges`, changing to `"both"` whenever a Kraft--Procesi slice connects the same leaf pair. We deduplicate intermediate quivers by Weisfeiler--Lehman hashing. Therefore, convergent subtraction paths merge into a single vertex $(u, v)$ of the diagram.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Root UV magnetic quiver; framed quivers are unframed before running Kraft--Procesi subtractions.
- **`auto_build`** (`bool`, default `False`): If `True`, builds the Hasse diagram when the object is created.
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
    quotients: Any = None,
    max_quotient_jumps: int | None = 1,
    include_kleinian: bool | None = None,
    allow_bad_quivers: bool = False,
) -> HasseDiagram

HasseDiagram.get_spines() -> dict[str, list[str]]

HasseDiagram.get_minimal_theories() -> list[int]

HasseDiagram.identify_nilpotent_orbit(
    algebra: str,
    *,
    check_poset: bool = True,
    warn: bool = True,
) -> NilpotentOrbitList

HasseDiagram.summary() -> str
```

We build and query the Coulomb-branch leaf poset with five methods. From a populated diagram, one can extract maximal transition spines or match $\mathcal{M}_C(\mathsf{Q}_0)$ against nilpotent orbit closures of a Lie algebra:

- **`build(...)`**: Finds all Kraft--Procesi transitions and any requested `quotients` (such as `"SU(2)"` or `True`). When `quotients=True` is given without a template list, the quotient search is bounded by rank `min(rank_limit, 4)` (or `4` when `rank_limit=None`), whereas `include_kleinian=None` enables two-node multi-edge $A_{k-1}$ slices on framed unitary quivers or quivers carrying integer edge multiplicities $w \ge 3$. A `"Bad"` root quiver raises `ValueError` unless `allow_bad_quivers=True`.
- **`get_spines()`**: Extracts the maximal root-to-sink transition chains, indexed by `"Main KP Branch"` and any quotient branch labels.
- **`get_minimal_theories()`**: Returns the integer node IDs of IR sink theories with out-degree $0$.
- **`identify_nilpotent_orbit(algebra, check_poset=True, warn=True)`**: Selects the nilpotent orbits of `algebra` satisfying $\dim_{\mathbb{C}}\mathcal{O} = 2\dim_{\mathbb{H}}\mathcal{M}_C(\mathsf{Q}_0)$, and resolves equidimensional candidates by testing dimension-graded closure-poset isomorphism when `check_poset=True`.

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

#### 1.2.2 Visualization & LaTeX TikZ Export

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

We plot the symplectic leaf poset $\mathcal{M}_C(\mathsf{Q}_0)$ with `plot`, grading vertex heights by quaternionic dimension $\dim_{\mathbb{H}}\mathcal{M}_C$ or $\dim_{\mathbb{H}}\mathcal{M}_H$ (or using hierarchical and spring coordinates) and drawing miniature quivers whenever `draw_quivers=True`. Here, `plot_theory_gallery` arranges every non-isomorphic leaf theory into a multi-panel grid. When LaTeX figure code is needed, [`mqtools.to_tikz`](core.md#mqtools.to_tikz) writes a TikZ block graded by branch dimension so that Kraft--Procesi slices appear as solid arrows and hyperkähler quotients as dashed arrows. Diagram instances can also be saved to disk in `.mqdb` or JSON format.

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

`DeformerDiagram` constructs the directed transition graph of connected, `"Good"`, non-scaled-affine $3\text{d}\ \mathcal{N}=4$ magnetic quivers obtained from a root quiver through scaled finite and affine Dynkin deformations while preserving $\dim_{\mathbb{H}}\mathcal{M}_H$ whenever `check_hb=True`. Weisfeiler--Lehman deduplication ignores temporary rebalancing node markers.

##### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Root UV magnetic quiver.
- **`auto_build`** (`bool`, default `False`): If `True`, runs `.build(**build_kwargs)` when the object is created.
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

Using [`QuiverDeformer`](deformations.md#mqtools.QuiverDeformer), `build` populates the directed transition graph from the UV root quiver and labels every edge $(u, v)$ by its subtracted Dynkin slice and integer multiplicity. IR sink indices are returned by `get_minimal_theories`.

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

## 2. Functional Diagram Constructors & Spine Plotting

<a id="mqtools.hasse_diagram"></a>
### 2.1 `hasse_diagram`

```python
mqtools.hasse_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> HasseDiagram
```

`hasse_diagram` initializes a [`HasseDiagram`](#mqtools.HasseDiagram) from a root [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string and populates its leaf transitions whenever `build=True`. Passing `build=False` returns the unbuilt diagram instead.

##### Parameters

- **`quiver`** (`Quiver | str`): Root UV [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`build`** (`bool`, default `True`): If `True`, runs `HasseDiagram.build(**kwargs)` before returning.
- **`**kwargs`** (`Any`): Keyword arguments passed to `HasseDiagram.build` (`rank_limit`, `algebra`, `max_depth`, `quotients`, `max_quotient_jumps`, `include_kleinian`, `allow_bad_quivers`).

##### Returns

- **[`HasseDiagram`](#mqtools.HasseDiagram)**: Populated (or not yet built) Coulomb-branch Hasse diagram.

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

As a functional alias for [`deformer_diagram`](#mqtools.deformer_diagram), `deformation_diagram` constructs the Higgs-branch-preserving [`DeformerDiagram`](#mqtools.DeformerDiagram) of `quiver`.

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

`deformer_diagram` constructs a [`DeformerDiagram`](#mqtools.DeformerDiagram) from either a [`Quiver`](quiver.md#mqtools.Quiver) object or an ASCII chain specification, recording all scaled finite and affine Dynkin deformations obtained from the UV theory. Passing `build=False` defers traversal until `.build` runs.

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

From a Coulomb-branch `hasse_diagram`, `interactive_spine_plot` reconstructs maximal root-to-sink symplectic degeneration chains by depth-first search and plots the resulting sub-diagrams with Matplotlib. Each spine defines a totally ordered degeneration path. Passing an integer index or key string to `spine_choice` selects the spine without reading from standard input.

##### Parameters

- **`hasse_diagram`** ([`HasseDiagram`](#mqtools.HasseDiagram)): Coulomb-branch Hasse diagram, built on demand if not yet populated.
- **`filename`** (`str | None`, default `None`): Output image path (`".png"`, `".pdf"`, or `".svg"`), or `None`.
- **`spine_choice`** (`int | str | None`, default `None`): Spine selector (`0` or `1..N`, `"longest"` / `"main"`, `"all"`, or a matching spine key); prompts only when `None` and `sys.stdin.isatty()` is `True`.
- **`side_by_side`** (`bool`, default `False`): For `spine_choice="all"`, places every extracted spine into a horizontal multi-panel figure rather than separate windows.
- **`save_to`** (`str | None`, default `None`): Alternative path keyword equivalent to `filename`.
- **`**kwargs`** (`Any`): Forwarded to `HasseDiagram.plot` to control vertex coordinates (`layout`), embedded quiver thumbnails (`draw_quivers` and `quiver_size`), figure geometry, and interactive display.

##### Returns

- **`Figure | list[Figure] | None`**: Active Matplotlib figure (or figure list) if `return_fig=True`, else `None`.

##### Raises

- **`ValueError`**: When `spine_choice` lies outside the valid spine index range $0 \le k \le N_{\text{spines}}$ or fails to match any branch label in `hasse_diagram.get_spines()`, an exception is raised.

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
