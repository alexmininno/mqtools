# API Reference: Hasse & Deformation Diagrams

Exact API signatures and specifications for Coulomb branch Hasse diagrams, mass/FI deformation DAGs, maximal spine extraction, and diagram visualization. See [Guide 13: Hasse Diagrams, Spines & Visualization](../guides/13_hasse_diagrams.md) for examples.

---

## 1. Diagram Classes & Constructors

<a id="mqtools.BaseDiagram"></a>
<a id="mqtools.HasseDiagram"></a>
<a id="mqtools.DeformerDiagram"></a>
<a id="mqtools.hasse_diagram"></a>
<a id="mqtools.deformation_diagram"></a>
<a id="mqtools.deformer_diagram"></a>
<a id="mqtools.interactive_spine_plot"></a>

```python
class mqtools.BaseDiagram(
    quiver: Quiver,
    auto_build: bool = False,
    **build_kwargs: Any,
) -> None

class mqtools.HasseDiagram(
    quiver: Quiver,
    auto_build: bool = False,
    **build_kwargs: Any,
) -> None

class mqtools.DeformerDiagram(
    quiver: Quiver,
    auto_build: bool = False,
    **build_kwargs: Any,
) -> None

mqtools.hasse_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> HasseDiagram

mqtools.deformation_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> DeformerDiagram

mqtools.deformer_diagram(
    quiver: Quiver | str,
    build: bool = True,
    **kwargs: Any,
) -> DeformerDiagram

mqtools.interactive_spine_plot(
    hasse_diagram: HasseDiagram,
    filename: str | None = None,
    spine_choice: int | str | None = None,
    side_by_side: bool = False,
    save_to: str | None = None,
    **kwargs: Any,
) -> Any
```

---

## 2. Key Attributes & Methods on `HasseDiagram` and `DeformerDiagram`

- **Graph Structure & Indexing**:
  - `len(hd)`: Number of distinct theories in the stratification DAG.
  - `hd[i]` / `hd["Qi"]`: Retrieves the $i$-th [`Quiver`](core.md#mqtools.Quiver) node.
  - `.theories`: Dictionary `{node_id: Quiver}` mapping integer node IDs to `Quiver` objects.
  - `.edges`: List of `(u, v, edge_data)` tuples where `edge_data["types"]` lists slice/deformation labels, `edge_data["style"]` is `"solid"` (KP/deformation), `"dashed"` (hyper-Kähler quotient), or `"both"` (parallel KP and quotient transitions between the same `(u, v)` pair), with `edge_data["kp_types"]` and `edge_data["quotient_types"]` tracking each channel separately.
  - `.get_minimal_theories()`: Returns sink theories with no outgoing transitions.
- **Spines & Nilpotent Orbit Identification**:
  - `.build(...)`: Populates the DAG (`HasseDiagram.build` accepts `allow_bad_quivers=False` by default, raising `ValueError` on `"Bad"` root quivers; `DeformerDiagram.build` accepts `unit_ranks=False | True | "both"`).
  - `.get_spines()`: Returns a dictionary mapping branch names (`"Main KP Branch"`, quotient branches) to maximal transition label sequences.
  - `.identify_nilpotent_orbit(algebra, *, check_poset=True, warn=True)`: Matches the root Coulomb branch dimension against nilpotent orbits of `algebra` and disambiguates equidimensional orbits across all ranks via dimension-graded KP closure poset (and analytic $A_r$ slice-label) isomorphism when `check_poset=True`.
  - `.summary()`: Prints a formatted summary of nodes, transitions, and spines.
- **Visualization & LaTeX TikZ Export**:
  - `.plot(layout="dimension" | "hierarchical", draw_quivers=False, quiver_size=0.22, quiver_node_size=280, quiver_font_size=7, figsize=..., save_to=..., show=...)`
  - `.plot_theory_gallery(cols=3, label="id", node_size=400, save_to=..., show=...)`
  - `.plot_spines(spine_choice="all", side_by_side=True, save_to=..., show=...)`
  - `.to_tikz(layout="dimension" | "hierarchical", include_preamble=False, baseline="0", font=r"\footnotesize", scale=1.5, show_dim=True, filename=None, node_color=None)` (also accessible via `.to_latex(...)` and `mq.to_tikz(diagram)`)
