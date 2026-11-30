# API Reference: Hasse & Deformation Diagrams

This reference documents symplectic stratification Hasse diagrams (`HasseDiagram`), Higgs-branch-preserving mass and Fayet--Iliopoulos deformation DAGs (`DeformerDiagram`), maximal spine extraction (`interactive_spine_plot`), nilpotent orbit poset matching, and LaTeX TikZ export. For step-by-step visualization workflows, see [13. Hasse Diagrams, Spines & Visualization](../guides/13_hasse_diagrams.md), [Quiver Facade](quiver.md#mqtools.Quiver), and [Quiver Subtractions, Deformations & Quotients](deformations.md).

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

Base directed acyclic graph (DAG) container shared by [`HasseDiagram`](#mqtools.HasseDiagram) and [`DeformerDiagram`](#mqtools.DeformerDiagram), managing integer node IDs (`0`, `1`, ...), Weisfeiler--Lehman deduplicated theory storage, six Matplotlib and TikZ layout modes (`"hierarchical"`, `"dimension"`, `"dim_cb"`, `"dim_hb"`, `"circular"`, and `"spring"`), theory galleries, `.mqdb`/`.json`/`.pkl` persistence, and LaTeX TikZ export.

Key attributes and indexing operations on `BaseDiagram` subclasses:

- **`len(diag)`**: Total number of non-isomorphic theories in the diagram (triggers lazy `.build()` if unbuilt).
- **`diag[i]` / `diag["Qi"]`**: Retrieve the $i$-th [`Quiver`](quiver.md#mqtools.Quiver) stored in `.theories`.
- **`.nodes` / `.theories`**: Ordered node ID list and `{node_id: Quiver}` mapping.
- **`.edges` / `.diagram`**: Directed `(u, v, data)` transition list and underlying `networkx.DiGraph`.
- **`.parent_quiver`**: Root UV [`Quiver`](quiver.md#mqtools.Quiver).

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Root UV magnetic quiver $\mathsf{Q}_0$.
- **`auto_build`** (`bool`, default `False`): If `True`, invoke `.build(**build_kwargs)` during initialization.
- **`**build_kwargs`** (`Any`): Default keyword arguments stored for lazy or immediate `.build(...)` execution.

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

Coulomb-branch stratification diagram mapping the partially ordered set of symplectic leaves reachable from `quiver` via affine Dynkin and Kleinian Kraft--Procesi quiver subtractions (recorded with `edge_data["style"] == "solid"`) together with optional unitary, classical, or orthosymplectic hyperkähler quotient subtractions (`"dashed"`, or `"both"` when parallel KP and quotient transitions connect the same `(u, v)` pair).

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Root UV magnetic quiver (framed quivers are unframed automatically prior to Kraft--Procesi traversal).
- **`auto_build`** (`bool`, default `False`): If `True`, build the stratification DAG on instantiation.
- **`**build_kwargs`** (`Any`): Keyword options forwarded to `HasseDiagram.build(...)`.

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

Populate and analyze the Coulomb-branch stratification poset:

- **`build(...)`**: Enumerate Kraft--Procesi transitions and optional `quotients` (such as `"SU(2)"` or `True`; when `quotients=True` is passed without an explicit template list, automatic quotient template search is capped at rank `min(rank_limit, 4)`, or `4` when `rank_limit=None`, and `include_kleinian=None` auto-enables two-node multi-edge $A_{k-1}$ slices on framed unitary quivers or quivers with integer multi-edges $w \ge 3$), raising `ValueError` on `"Bad"` root quivers unless `allow_bad_quivers=True`.
- **`get_spines()`**: Extract maximal root-to-sink transition chains keyed by `"Main KP Branch"` and any quotient branch labels.
- **`get_minimal_theories()`**: Return node IDs of IR sink theories with out-degree $0$.
- **`identify_nilpotent_orbit(algebra, check_poset=True, warn=True)`**: Match $\dim_{\mathbb{C}}\mathcal{O} = 2\dim_{\mathbb{H}}\mathcal{M}_C(\mathsf{Q}_0)$ in `algebra` and disambiguate equidimensional orbits via dimension-graded closure-poset isomorphism when `check_poset=True`.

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

Generate Matplotlib stratification figures (`layout` in `"hierarchical"`, `"dimension"`, `"dim_cb"`, `"dim_hb"`, `"circular"`, or `"spring"`, optional `draw_quivers=True`), subplot galleries of distinct leaf theories, standalone `\begin{tikzpicture} ... \end{tikzpicture}` code (also accessible via `.to_latex(...)` and [`mqtools.to_tikz`](core.md#mqtools.to_tikz)), or `.mqdb`/`.json`/`.pkl` archives.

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

Directed transition graph mapping all connected, `"Good"`, non-scaled-affine 3d $\mathcal{N}=4$ magnetic quivers reachable from `quiver` via scaled finite and affine Dynkin deformations that conserve $\dim_{\mathbb{H}}\mathcal{M}_H$ (when `check_hb=True`), deduplicated up to graph isomorphism ignoring transient `is_rebalancing` markers.

#### Parameters

- **`quiver`** ([`Quiver`](quiver.md#mqtools.Quiver)): Root UV magnetic quiver.
- **`auto_build`** (`bool`, default `False`): If `True`, invoke `.build(**build_kwargs)` on construction.
- **`**build_kwargs`** (`Any`): Default keyword arguments forwarded to `DeformerDiagram.build(...)`.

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

Construct and summarize the deformation DAG via [`QuiverDeformer`](deformations.md#mqtools.QuiverDeformer), labeling each directed edge `(u, v)` with `f"{slice_name} (x{multiplicity})"`.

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

Construct (and build when `build=True`) a [`HasseDiagram`](#mqtools.HasseDiagram) from a [`Quiver`](quiver.md#mqtools.Quiver) instance or concise linear quiver string.

#### Parameters

- **`quiver`** (`Quiver | str`): Root UV [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`build`** (`bool`, default `True`): If `True`, call `HasseDiagram.build(**kwargs)` before returning.
- **`**kwargs`** (`Any`): Keyword options forwarded to `HasseDiagram.build` (`rank_limit`, `algebra`, `max_depth`, `quotients`, `max_quotient_jumps`, `include_kleinian`, `allow_bad_quivers`).

#### Returns

- **[`HasseDiagram`](#mqtools.HasseDiagram)**: Populated (or lazy unbuilt) Coulomb-branch Hasse diagram.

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

Functional alias for [`deformer_diagram`](#mqtools.deformer_diagram) constructing (and building when `build=True`) the Higgs-branch-preserving [`DeformerDiagram`](#mqtools.DeformerDiagram) of `quiver`.

#### Parameters

- **`quiver`** (`Quiver | str`): Root UV [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`build`** (`bool`, default `True`): If `True`, populate the diagram before returning.
- **`**kwargs`** (`Any`): Keyword options forwarded to `DeformerDiagram.build` (`rank_limit`, `algebra`, `max_depth`, `include_affine`, `fi_only`, `check_hb`, `unit_ranks`).

#### Returns

- **[`DeformerDiagram`](#mqtools.DeformerDiagram)**: Populated (or lazy unbuilt) deformation diagram.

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

Construct (and build when `build=True`) a [`DeformerDiagram`](#mqtools.DeformerDiagram) mapping scaled finite and affine Dynkin transitions from `quiver`.

#### Parameters

- **`quiver`** (`Quiver | str`): Root UV [`Quiver`](quiver.md#mqtools.Quiver) or linear quiver string.
- **`build`** (`bool`, default `True`): If `True`, call `DeformerDiagram.build(**kwargs)` before returning.
- **`**kwargs`** (`Any`): Keyword options forwarded to `DeformerDiagram.build` (`rank_limit`, `algebra`, `max_depth`, `include_affine`, `fi_only`, `check_hb`, `unit_ranks`).

#### Returns

- **[`DeformerDiagram`](#mqtools.DeformerDiagram)**: Populated (or lazy unbuilt) deformation diagram.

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

Extract one or more maximal totally ordered transition chains (spines) from `hasse_diagram` via depth-first path reconstruction and plot the pruned sub-diagram(s) with Matplotlib. Passing an integer or string `spine_choice` runs non-interactively without prompting `sys.stdin`.

#### Parameters

- **`hasse_diagram`** ([`HasseDiagram`](#mqtools.HasseDiagram)): Stratification diagram (built on demand if unbuilt).
- **`filename`** (`str | None`, default `None`): Optional output image path (`".png"`, `".pdf"`, `".svg"`).
- **`spine_choice`** (`int | str | None`, default `None`): Non-interactive spine selector (`0` or `1..N`, `"longest"` / `"main"`, `"all"`, or exact spine key; prompts only when `None` and `sys.stdin.isatty()` is `True`).
- **`side_by_side`** (`bool`, default `False`): When `spine_choice="all"`, draw all spines as side-by-side panels in a single figure.
- **`save_to`** (`str | None`, default `None`): Alias for `filename`.
- **`**kwargs`** (`Any`): Plotting options forwarded to `HasseDiagram.plot` (`layout`, `draw_quivers`, `quiver_size`, `figsize`, `dpi`, `show`, `return_fig`).

#### Returns

- **`Figure | list[Figure] | None`**: Matplotlib `Figure` (or list of `Figure` instances) when `return_fig=True`, else `None`.

#### Raises

- **`ValueError`**: If `spine_choice` is out of range, has an invalid type, or does not match any spine in `hasse_diagram`.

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
