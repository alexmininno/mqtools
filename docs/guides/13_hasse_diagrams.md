# 13. Hasse Diagrams, Spines & Visualization

`mqtools` constructs two physically distinct directed acyclic graphs (DAGs) from a root magnetic quiver $Q_0$:

1. **Moduli-Space Stratification of a Fixed Theory — [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram)** (constructed via [`mqtools.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) or `q.hasse_diagram()`): Stratifies the symplectic leaves $\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))$ of a *single* Coulomb branch at fixed Lagrangian couplings by recursively subtracting minimal untwisted affine Dynkin and Kleinian slices (`QuiverSubtraction`, solid edges) and optional hyperkähler quotient leg templates (`quotients=...`, dashed edges). Moving down a `HasseDiagram` reduces $\dim_{\mathbb{H}}\mathcal{M}_C$ while generally changing $\dim_{\mathbb{H}}\mathcal{M}_H$.
2. **Relevant Mass / FI RG Flow DAG Between Distinct Theories — [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram)** (constructed via [`mqtools.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) or [`mqtools.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram)): Recursively applies single-step scaled finite and affine Dynkin template subtractions $m \cdot T$ rebalanced with $\mathrm{U}(m)$ (`QuiverDeformer`) over connected, `"Good"`, non-scaled-affine daughter quivers while enforcing $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$ (`check_hb=True`), mapping out renormalization-group flows between *distinct* SCFTs.

---

## 1. Building Coulomb Branch Hasse Diagrams (`HasseDiagram`)

Calling [`mqtools.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) on $T[\mathrm{SU}(4)]$ stratifies its 6-quaternionic-dimensional Coulomb branch $\mathcal{N}_{\mathfrak{sl}_4}$ into five symplectic leaves `Q0` through `Q4` connected by elementary Kraft–Procesi slice transitions, deduplicating daughter quivers via Weisfeiler–Lehman hashes and VF2 graph isomorphism:

```python
import mqtools

hd = mqtools.hasse_diagram(mqtools.t_su(4))
print(f"Hasse diagram theories: {len(hd)}, transitions: {len(hd.edges)}")
for tid, q_th in hd.theories.items():
    q_str = str(q_th).splitlines()[0]
    print(f"  Q{tid}: dim_CB={q_th.dim_cb}, quiver={q_str}")
for u, v, edata in hd.edges:
    slices = ", ".join(edata["types"])
    st = edata["style"]
    print(f"  Q{u} -> Q{v}: slice={slices} ({st})")
```

```text
Hasse diagram theories: 5, transitions: 4
  Q0: dim_CB=6, quiver=(1) - (2) - (3) =4= (1)
  Q1: dim_CB=5, quiver=0:U(1) - 1:U(2), 1:U(2) - 2:U(2), 1:U(2) - 3:U(1), 2:U(2) = 3:U(1)
  Q2: dim_CB=4, quiver=0:U(1) - 1:U(2), 1:U(2) - 2:U(1), 1:U(2) = 3:U(1)
  Q3: dim_CB=3, quiver=0:U(1) - 1:U(1), 0:U(1) - 3:U(1), 1:U(1) - 2:U(1), 2:U(1) - 3:U(1)
  Q4: dim_CB=0, quiver=Empty Quiver
  Q0 -> Q1: slice=A3 (solid)
  Q1 -> Q2: slice=A1^(1) (solid)
  Q2 -> Q3: slice=A1^(1) (solid)
  Q3 -> Q4: slice=A3^(1) (solid)
```

![Coulomb Branch Hasse Diagram of T[SU(3)]](../assets/images/hasse_and_deformation_diagrams.png)

> **Scope & Heuristics (`HasseDiagram`)**:
>
> - **Auto-detection of two-node Kleinian slices (`include_kleinian`)**: In `HasseDiagram.build(..., include_kleinian=None)`, two-node multi-edge Kleinian surface slices $A_{k-1} = \mathrm{U}(1) \stackrel{k}{=} \mathrm{U}(1)$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$) are enabled automatically whenever the input unitary quiver is framed or contains integer multi-edges ($w \ge 2$), while retaining non-simply-laced affine slices whenever non-simply-laced bonds are present.
> - **Missing features**: `HasseDiagram` relies on undecorated single-node rebalancing (`QuiverSubtraction`); it does not yet implement decorated quiver subtraction (`arXiv:2202.01218`, `arXiv:2209.15016`) or the convex-polytope decay and fission algorithm (`arXiv:2312.05304`, `arXiv:2401.08757`).

---

## 2. Maximal Spines, Orbit Identification & RG Flow Deformation Diagrams

[`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) provides `.get_spines()` to extract maximal chains of slice transitions from the root quiver `Q0` to minimal sinks, and `.identify_nilpotent_orbit(algebra)` to match the complex Coulomb branch dimension $2\dim_{\mathbb{H}}\mathcal{M}_C(Q_0)$ against nilpotent orbits of a target Lie algebra.

Conversely, for mass and FI RG flows between distinct theories, [`mqtools.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) builds the [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) DAG:

```python
e6_k2 = mqtools.affine_dynkin_quiver("E6", k=2)
spines = hd.get_spines()
for name, seq in spines.items():
    print(f"  {name}: {seq}")
orbs = hd.identify_nilpotent_orbit("A3")
print(f"Matched A3 nilpotent orbits: {[o.label for o in orbs]}")

dd_e6 = mqtools.deformation_diagram(e6_k2)
print(f"E6^(1) k=2 DeformationDiagram: theories={len(dd_e6)}, transitions={len(dd_e6.edges)}")
```

```text
  Main KP Branch: ['A3', 'A1^(1)', 'A1^(1)', 'A3^(1)']
Matched A3 nilpotent orbits: ['[4]']
E6^(1) k=2 DeformationDiagram: theories=16, transitions=40
```

> **Heuristics & Diagnostic Warnings (`identify_nilpotent_orbit` and `DeformerDiagram`)**:
>
> - **Poset-aware nilpotent orbit matching (`check_poset=True` & `MqtoolsWarning`)**: `hd.identify_nilpotent_orbit(algebra, check_poset=True)` first matches the root complex dimension $2\dim_{\mathbb{H}}\mathcal{M}_C(Q_0)$ against `NilpotentOrbitCatalog` and, whenever multiple equidimensional orbits exist in `algebra` at any rank (e.g. `[4, 2, 1, 1]` vs `[3, 3, 2]` in $\mathfrak{sl}_8$, `[5, 2, 2, 1, 1]` vs `[4, 3, 3, 1]` in $\mathfrak{sl}_{11}$, or `D5(a1)` vs `A5` in $E_6$), disambiguates them via dimension-graded KP closure poset (and analytic $A_r$ slice-label) isomorphism against `NilpotentOrbitCatalog.closure_hasse_diagram`. An [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) is emitted only if `check_poset=False`, if the computed diagram is trivial, or if multiple equidimensional orbits genuinely share isomorphic closure posets (such as `[4, 1, 1]` and `[3, 3]` in $\mathfrak{sl}_6$, or $D_{2m}$ spinor pairs).
> - **Parallel KP & quotient transitions (`style="both"`)**: When both a Kraft–Procesi slice and a hyper-Kähler quotient transition connect the same parent and daughter theory `(u, v)`, `HasseDiagram` records `style="both"` with separate `kp_types` and `quotient_types` lists, includes the edge in both KP and quotient spines, and renders parallel curved solid and dashed arrows in `.plot()` and `.to_tikz()`.
> - **Single-step template search in `DeformerDiagram`**: `DeformerDiagram` (and the parallel out-of-core worker [`mqtools.run_bfs_pipeline`](../reference/diagrams.md#mqtools.run_bfs_pipeline)) explores *single-step* scaled finite and affine template subtractions $m \cdot T$ rebalanced with $\mathrm{U}(m)$ that preserve the naive Higgs branch dimension `dim_hb` (`check_hb=True`) and yield connected, `"Good"`, non-scaled-affine infrared quivers. It does not automatically execute the multi-step frozen-rebalancing cascades of `deform_fi(..., fi_nodes=[...])` (whose intermediate steps temporarily shift `dim_hb`). During automated diagram construction, internal `MqtoolsWarning` diagnostics from non-divisible candidate excesses or negative `dim_hb` on intermediate subquivers are muted via `mute_warnings()`.

---

## 3. Quotient-Enriched Hasse Diagrams, Spine Visualization & TikZ Export

Passing `quotients=...` to [`mqtools.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) augments Kraft–Procesi stratifications of a fixed theory with dashed hyperkähler quotient branches (`style="dashed"`). Both [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) and [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) expose `.plot(...)`, `.plot_theory_gallery(...)`, `.plot_spines(...)` ([`mqtools.interactive_spine_plot`](../reference/diagrams.md#mqtools.interactive_spine_plot)), and `.to_tikz(...)` ([`mqtools.to_tikz`](../reference/core.md#mqtools.to_tikz)) for side-by-side comparison of KP trunks, quotient cascades, and LaTeX TikZ export:

```python
hd_e6_q = mqtools.hasse_diagram(
    mqtools.affine_dynkin_quiver("E6"),
    quotients="SU(2)",
)
print(f"E6^(1) + SU(2) quotient HasseDiagram: theories={len(hd_e6_q)}, edges={len(hd_e6_q.edges)}")
for u, v, edata in hd_e6_q.edges:
    slices = ", ".join(edata["types"])
    st = edata["style"]
    print(f"  Q{u} -> Q{v}: slices={slices} ({st})")

# Plot DAG, spine comparison, and theory gallery (suppressing GUI window with show=False)
hd_e6_q.plot(layout="dimension", draw_quivers=True, show=False)
hd_e6_q.plot_spines(spine_choice="all", side_by_side=True, show=False)
hd_e6_q.plot_theory_gallery(cols=2, show=False)

# Export standalone TikZ code for the Hasse diagram
tikz_lines = hd_e6_q.to_tikz(layout="dimension").splitlines()
print(tikz_lines[0])
print(tikz_lines[1])
print(tikz_lines[5])
```

```text
E6^(1) + SU(2) quotient HasseDiagram: theories=4, edges=4
  Q0 -> Q1: slices=E6^(1) (solid)
  Q0 -> Q2: slices=SU(2) (dashed)
  Q2 -> Q3: slices=A3^(1) (solid)
  Q3 -> Q1: slices=A5^(1) (solid)

Extracting spine: Main KP Branch

Extracting spine: Quotient Jump: SU(2) (Q0 -> Q2)
\begin{tikzpicture}[baseline=0,font=\footnotesize]
    \node[draw=black, thick, rounded corners=3pt, fill=cyan!10, inner sep=3pt] (Q0) at (0.0, 4.5) {$Q_{0}\; (d=11)$};
    \draw[->, >=stealth, thick, bend right=35] (Q0) to node[midway, left] {$\scriptstyle E_{6}^{(1)}$} (Q1);
```
