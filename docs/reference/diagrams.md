# API Reference: Hasse & Deformation Diagrams

In this reference, we document the classes and functions for Coulomb-branch Hasse diagrams (`HasseDiagram`), Higgs-branch-preserving mass and Fayet--Iliopoulos deformation graphs (`DeformerDiagram`), maximal spine plots (`interactive_spine_plot`), nilpotent orbit poset matching, and LaTeX TikZ output. For worked examples and visual illustrations, see [13. Hasse Diagrams, Spines & Visualization](../guides/13_hasse_diagrams.md), [Quiver Class](quiver.md#mqtools.Quiver), and [Quiver Subtractions, Deformations & Quotients](deformations.md).

---

## 1. Stratification & Deformation Diagram Classes

<a id="mqtools.BaseDiagram"></a>
### `BaseDiagram`

```python
class mqtools.BaseDiagram(
    quiver: Quiver,
    auto_build: bool = False,
    **build_kwargs: Any,
) -> None
```

`BaseDiagram` is the base directed acyclic graph (DAG) class shared by [`HasseDiagram`](#mqtools.HasseDiagram) and [`DeformerDiagram`](#mqtools.DeformerDiagram). It assigns integer node IDs (`0`, `1`, ...), deduplicates theories up to isomorphism using Weisfeiler--Lehman hashing, and supports six Matplotlib and TikZ layout modes (`"hierarchical"`, `"dimension"`, `"dim_cb"`, `"dim_hb"`, `"circular"`, and `"spring"`), together with theory galleries, `.mqdb`/`.json`/`.pkl` file storage, and LaTeX TikZ output.

The main attributes and indexing operations on `BaseDiagram` subclasses are the following:

- **`len(diag)`**: Returns the number of non-isomorphic theories in the diagram; if the diagram has not been built yet, `.build()` runs first.
- **`diag[i]` / `diag["Qi"]`**: Returns the $i$-th [`Quiver`](quiver.md#mqtools.Quiver) stored in `.theories`.
- **`.nodes` / `.theories`**: Ordered list of integer node IDs and `{node_id: Quiver}` dictionary.
- **`.edges` / `.diagram`**: Directed `(u, v, data)` transition list and underlying `networkx.DiGraph`.
- **`.parent_quiver`**: Root UV [`Quiver`](quiver.md#mqtools.Quiver) from which the diagram starts.

#### Parameters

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
### `HasseDiagram`

```python
class mqtools.HasseDiagram(
    quiver: Quiver,
    auto_build: bool = False,
    **build_kwargs: Any,
) -> None
```

`HasseDiagram` constructs the Coulomb-branch Hasse diagram, which maps the partially ordered set of symplectic leaves obtained from `quiver` by affine Dynkin and Kleinian Kraft--Procesi quiver subtractions (`edge_data["style"] == "solid"`). When requested, it also includes unitary, classical, or orthosymplectic hyperkähler quotient subtractions (`"dashed"`, or `"both"` whenever parallel Kraft--Procesi and quotient transitions connect the same `(u, v)` pair).

#### Parameters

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

#### Stratification Build, Spines & Nilpotent Orbit Identification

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

These methods build and analyze the Coulomb-branch poset of symplectic leaves:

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

#### Visualization & LaTeX TikZ Export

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

These methods draw Matplotlib Hasse figures (`layout` in `"hierarchical"`, `"dimension"`, `"dim_cb"`, `"dim_hb"`, `"circular"`, or `"spring"`, with `draw_quivers=True` if miniature quivers are desired) and subplot galleries of distinct leaf theories. One can also export standalone `\begin{tikzpicture} ... \end{tikzpicture}` code (available through `.to_latex(...)` and [`mqtools.to_tikz`](core.md#mqtools.to_tikz) as well) or save the diagram to `.mqdb`, `.json`, or `.pkl` files.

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
### `DeformerDiagram`

```python
class mqtools.DeformerDiagram(
    quiver: Quiver,
    auto_build: bool = False,
    **build_kwargs: Any,
) -> None
```

`DeformerDiagram` builds a directed transition graph of all connected, `"Good"`, non-scaled-affine 3d $\mathcal{N}=4$ magnetic quivers obtained from `quiver` through scaled finite and affine Dynkin deformations. When `check_hb=True`, every transition preserves $\dim_{\mathbb{H}}\mathcal{M}_H$, and daughter quivers are deduplicated up to graph isomorphism while ignoring temporary `is_rebalancing` markers.

#### Parameters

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

#### Deformation Graph Traversal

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

Using [`QuiverDeformer`](deformations.md#mqtools.QuiverDeformer), `build(...)` constructs the deformation graph and labels each directed edge `(u, v)` with `f"{slice_name} (x{multiplicity})"`, while `get_minimal_theories()` and `summary()` return the IR sink IDs and a readable text summary.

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
### `hasse_diagram`

```python
mqtools.hasse_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> HasseDiagram
```

`hasse_diagram` constructs, and when `build=True` populates, a [`HasseDiagram`](#mqtools.HasseDiagram) starting from a [`Quiver`](quiver.md#mqtools.Quiver) object or a linear quiver string.

#### Parameters

- **`quiver`** (`Quiver | str`): Root UV [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`build`** (`bool`, default `True`): If `True`, runs `HasseDiagram.build(**kwargs)` before returning.
- **`**kwargs`** (`Any`): Keyword arguments passed to `HasseDiagram.build` (`rank_limit`, `algebra`, `max_depth`, `quotients`, `max_quotient_jumps`, `include_kleinian`, `allow_bad_quivers`).

#### Returns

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
### `deformation_diagram`

```python
mqtools.deformation_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> DeformerDiagram
```

`deformation_diagram` is an alias for [`deformer_diagram`](#mqtools.deformer_diagram) that constructs, and when `build=True` populates, the Higgs-branch-preserving [`DeformerDiagram`](#mqtools.DeformerDiagram) of `quiver`.

#### Parameters

- **`quiver`** (`Quiver | str`): Root UV [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`build`** (`bool`, default `True`): If `True`, builds the diagram before returning.
- **`**kwargs`** (`Any`): Keyword arguments passed to `DeformerDiagram.build` (`rank_limit`, `algebra`, `max_depth`, `include_affine`, `fi_only`, `check_hb`, `unit_ranks`).

#### Returns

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
### `deformer_diagram`

```python
mqtools.deformer_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> DeformerDiagram
```

`deformer_diagram` constructs, and when `build=True` populates, a [`DeformerDiagram`](#mqtools.DeformerDiagram) recording all scaled finite and affine Dynkin deformations reachable from `quiver`.

#### Parameters

- **`quiver`** (`Quiver | str`): Root UV [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`build`** (`bool`, default `True`): If `True`, runs `DeformerDiagram.build(**kwargs)` before returning.
- **`**kwargs`** (`Any`): Keyword arguments passed to `DeformerDiagram.build` (`rank_limit`, `algebra`, `max_depth`, `include_affine`, `fi_only`, `check_hb`, `unit_ranks`).

#### Returns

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
### `interactive_spine_plot`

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

`interactive_spine_plot` extracts one or more maximal totally ordered transition chains (spines) from `hasse_diagram` by depth-first path reconstruction and plots the resulting sub-diagrams with Matplotlib. Passing an integer or string `spine_choice` runs without reading from `sys.stdin`.

#### Parameters

- **`hasse_diagram`** ([`HasseDiagram`](#mqtools.HasseDiagram)): Coulomb-branch Hasse diagram, built on demand if not yet populated.
- **`filename`** (`str | None`, default `None`): Output image path (`".png"`, `".pdf"`, or `".svg"`), or `None`.
- **`spine_choice`** (`int | str | None`, default `None`): Spine selector (`0` or `1..N`, `"longest"` / `"main"`, `"all"`, or a matching spine key); prompts only when `None` and `sys.stdin.isatty()` is `True`.
- **`side_by_side`** (`bool`, default `False`): When `spine_choice="all"`, draws all spines as side-by-side panels inside a single figure.
- **`save_to`** (`str | None`, default `None`): Alias for `filename`.
- **`**kwargs`** (`Any`): Plotting options passed to `HasseDiagram.plot` (`layout`, `draw_quivers`, `quiver_size`, `figsize`, `dpi`, `show`, `return_fig`).

#### Returns

- **`Figure | list[Figure] | None`**: Matplotlib `Figure` (or list of `Figure` objects) when `return_fig=True`, and `None` otherwise.

#### Raises

- **`ValueError`**: If `spine_choice` lies out of range, has an unsupported type, or fails to match any spine in `hasse_diagram`.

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
