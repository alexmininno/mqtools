# 13. Hasse Diagrams, Spines & Visualization

`mqtools` constructs two distinct directed acyclic graphs (DAGs) from a root magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q_0$:

1. **Moduli-Space Stratification of a Fixed Theory --- [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram)** (constructed via [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) or `q.hasse_diagram()`): Stratifies the smooth symplectic leaves $\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))$ of a *single* conical Coulomb branch at fixed Lagrangian couplings according to the Beauville--Kaledin decomposition

$$
\mathcal{M}_C(Q_0) = \bigsqcup_{\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))} \mathcal{L} \, , \qquad \mathcal{L}_1 \le \mathcal{L}_2 \iff \mathcal{L}_1 \subset \overline{\mathcal{L}}_2 \, , \tag{1}
$$

by subtracting `"Good"` elementary symplectic slices (`QuiverSubtraction`, solid edges: either untwisted affine Dynkin quivers $\mathfrak{g}^{(1)}$ with $e_i = 0$ or two-node multi-edge Kleinian surface quivers $\mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ with $k \ge 3$ and $e = k - 2 \ge 1 > 0$, labeled $A_{k-1}$ after $\mathbb{C}^2 / \mathbb{Z}_k$ rather than the finite $A_{k-1}$ Dynkin quiver) together with optional hyperkähler quotient leg templates (`quotients=...`, dashed edges). Moving down a `HasseDiagram` reduces $\dim_{\mathbb{H}}\mathcal{M}_C$ while changing $\dim_{\mathbb{H}}\mathcal{M}_H$ in general.
2. **Relevant Mass / FI RG Flow DAG Between Distinct Theories --- [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram)** (constructed via [`mq.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) or [`mq.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram), including optional `unit_ranks` finite template selection): Turning on $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ permits subtracting non-good finite quiver templates $m \cdot T$ (such as finite $A_2 = (1)-(1)$, $A_3$, or $D_4$, together with optional affine templates) rebalanced with $\mathfrak{u}(m)$ (`QuiverDeformer`) over connected, `"Good"`, non-scaled-affine daughter quivers while enforcing $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$ (`check_hb=True`), mapping out renormalization-group flows between *distinct* SCFTs.

---

## 1. Building Coulomb Branch Hasse Diagrams (`HasseDiagram`)

### 1.1 Symplectic Leaf Stratification of $T[\mathrm{SU}(4)]$

Calling [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) on $T[\mathrm{SU}(4)]$ stratifies its 6-quaternionic-dimensional Coulomb branch $\mathcal{N}_{\mathfrak{sl}_4}$ into five symplectic leaves `Q0` through `Q4` connected by elementary Kraft--Procesi slice transitions (`A3` from the `"Good"` multi-edge Kleinian subquiver $\mathfrak{u}(1) \stackrel{4}{=} \mathfrak{u}(1)$ on unframed $T[\mathrm{SU}(4)]$, followed by `A1^(1)`, `A1^(1)`, and `A3^(1)`), deduplicating daughter quivers via Weisfeiler--Lehman hashes and VF2 graph isomorphism.

```python
import mqtools as mq

hd = mq.hasse_diagram(mq.t_su(4))
print(f"Hasse diagram theories: {len(hd)}, transitions: {len(hd.edges)}")
print("Leaf dimensions:", {f"Q{k}": q.dim_cb for k, q in hd.theories.items()})
for u, v, edata in hd.edges:
    print(f"  Q{u} -> Q{v}: slice={edata['types'][0]} ({edata['style']})")
```

```text
Hasse diagram theories: 5, transitions: 4
Leaf dimensions: {'Q0': 6, 'Q1': 5, 'Q2': 4, 'Q3': 3, 'Q4': 0}
  Q0 -> Q1: slice=A3 (solid)
  Q1 -> Q2: slice=A1^(1) (solid)
  Q2 -> Q3: slice=A1^(1) (solid)
  Q3 -> Q4: slice=A3^(1) (solid)
```

![Coulomb Branch Hasse Diagram of T[SU(4)] and FI Deformation Diagram](../assets/images/hasse_and_deformation_diagrams.png)

### 1.2 Non-Simply-Laced & Depth-Truncated Stratifications

[`HasseDiagram.build`](../reference/diagrams.md#mqtools.HasseDiagram.build) accepts `max_depth`, `rank_limit`, `algebra`, `allowed_transitions`, and `include_kleinian` to bound large stratifications, while handling non-simply-laced minimal nilpotent orbit closures such as $F_4^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{f}_4) - 1 = 8$).

```python
import mqtools as mq

hd_f4 = mq.hasse_diagram(mq.affine_dynkin_quiver("F4"))
hd_cap = mq.hasse_diagram(mq.t_su(4), max_depth=2)
print(
    "F4^(1) minimal orbit slices:",
    [e[2]["types"][0] for e in hd_f4.edges],
    "| root dim_CB:",
    hd_f4.theories[0].dim_cb,
)
print(
    f"Depth-2 T[SU(4)] truncation: theories={len(hd_cap)}, "
    f"minimal_ids={hd_cap.get_minimal_theories()}"
)
```

```text
F4^(1) minimal orbit slices: ['F4^(1)'] | root dim_CB: 8
Depth-2 T[SU(4)] truncation: theories=3, minimal_ids=[2]
```

> **Scope & Heuristics (`HasseDiagram`)**:
>
> - **Auto-detection of two-node Kleinian slices (`include_kleinian`)**: In `HasseDiagram.build(..., include_kleinian=None)`, two-node multi-edge Kleinian surface slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$) are enabled whenever the input unitary quiver is framed or contains integer multi-edges ($w \ge 3$, since $w = 2$ is already covered by $A_1^{(1)}$), while retaining non-simply-laced affine slices whenever non-simply-laced bonds are present.
> - **Default rank cap for `quotients=True`**: When `quotients=True` is passed without an explicit template list, `HasseDiagram.build` caps automatic quotient template enumeration at Cartan rank `min(rank_limit, 4)` (`4` when `rank_limit=None`); pass an explicit `quotients` template list or `quotient_quivers(...)` catalog to probe higher-rank leg quotients.
> - **Missing features**: `HasseDiagram` relies on undecorated single-node rebalancing (`QuiverSubtraction`); it does not yet implement decorated quiver subtraction (`arXiv:2202.01218`, `arXiv:2209.15016`) or the convex-polytope decay and fission algorithm (`arXiv:2312.05304`, `arXiv:2401.08757`).

---

## 2. Maximal Spines, Orbit Identification & RG Flow Deformation Diagrams

### 2.1 Maximal Spines & Poset-Aware Nilpotent Orbit Identification

[`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) provides `.get_spines()` to extract maximal chains of slice transitions from the root quiver `Q0` to minimal sinks, and `.identify_nilpotent_orbit(algebra, check_poset=True)` to match $2\dim_{\mathbb{H}}\mathcal{M}_C(Q_0)$ against nilpotent orbits of `algebra` while disambiguating equidimensional orbits (such as `[4, 2, 1, 1]` and `[3, 3, 2]` in $\mathfrak{sl}_8$, both with $\dim_{\mathbb{C}} = 42$) via closure-poset isomorphism.

```python
import mqtools as mq

hd_a3 = mq.hasse_diagram(mq.t_su(4))
print(
    "T[SU(4)] spines:",
    hd_a3.get_spines(),
    "| A3 orbit:",
    [o.label for o in hd_a3.identify_nilpotent_orbit("A3")],
)
hd_4211 = mq.hasse_diagram(mq.t_su([1] * 8, [4, 2, 1, 1]))
hd_332 = mq.hasse_diagram(mq.t_su([1] * 8, [3, 3, 2]))
print(
    "Equidimensional A7 (dim_C=42):",
    [o.label for o in hd_4211.identify_nilpotent_orbit("A7")],
    "vs",
    [o.label for o in hd_332.identify_nilpotent_orbit("A7")],
)
```

```text
T[SU(4)] spines: {'Main KP Branch': ['A3', 'A1^(1)', 'A1^(1)', 'A3^(1)']} | A3 orbit: ['[4]']
Equidimensional A7 (dim_C=42): ['[4, 2, 1, 1]'] vs ['[3, 3, 2]']
```

### 2.2 Mass & FI RG Flow DAGs (`DeformerDiagram`)

For mass and Fayet--Iliopoulos RG flows between distinct theories, [`mq.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) (alias [`mq.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram), accepting `unit_ranks=False | True | "both"`) builds the [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) DAG of connected, `"Good"`, non-scaled-affine daughter quivers conserving $\dim_{\mathbb{H}}\mathcal{M}_H$ on every node.

```python
import mqtools as mq

e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
dd_e6 = mq.deformation_diagram(e6_k2)
hb_vals = sorted({q.dim_hb for q in dd_e6.theories.values()})
print(
    f"E6^(1) k=2 DeformerDiagram: theories={len(dd_e6)}, "
    f"transitions={len(dd_e6.edges)}"
)
print(
    f"Minimal IR sinks: {dd_e6.get_minimal_theories()} | "
    f"conserved dim_HB={hb_vals}"
)
```

```text
E6^(1) k=2 DeformerDiagram: theories=9, transitions=20
Minimal IR sinks: [4] | conserved dim_HB=[1]
```

> **Heuristics & Diagnostic Warnings (`identify_nilpotent_orbit` and `DeformerDiagram`)**:
>
> - **Poset-aware nilpotent orbit matching (`check_poset=True` & `MqtoolsWarning`)**: `hd.identify_nilpotent_orbit(algebra, check_poset=True)` first matches the root complex dimension $2\dim_{\mathbb{H}}\mathcal{M}_C(Q_0)$ against `NilpotentOrbitCatalog` and, whenever multiple equidimensional orbits exist in `algebra` (e.g., `[4, 2, 1, 1]` vs. `[3, 3, 2]` in $\mathfrak{sl}_8$, `[5, 2, 2, 1, 1]` vs. `[4, 3, 3, 1]` in $\mathfrak{sl}_{11}$, or `D5(a1)` vs. `A5` in $E_6$), disambiguates them via dimension-graded KP closure poset (and closed-form $A_r$ slice-label) isomorphism against `NilpotentOrbitCatalog.closure_hasse_diagram`. An [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) is emitted only if `check_poset=False`, if the computed diagram is trivial, or if multiple equidimensional orbits share isomorphic closure posets (such as `[4, 1, 1]` and `[3, 3]` in $\mathfrak{sl}_6$, or $D_{2m}$ spinor pairs).
> - **Parallel KP & quotient transitions (`style="both"`)**: When both a Kraft--Procesi slice and a hyperkähler quotient transition connect the same parent and daughter theory `(u, v)`, `HasseDiagram` records `style="both"` with separate `kp_types` and `quotient_types` lists, includes the edge in both KP and quotient spines, and draws parallel curved solid and dashed arrows in `.plot()` and `.to_tikz()`.
> - **Single-step template search in `DeformerDiagram`**: `DeformerDiagram` (and the parallel out-of-core worker [`mq.run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline)) explores *single-step* scaled finite and affine template subtractions $m \cdot T$ rebalanced with $\mathfrak{u}(m)$ that preserve `dim_hb` (`check_hb=True`) and produce connected, `"Good"`, non-scaled-affine infrared quivers. It does not execute the multi-step frozen-rebalancing cascades of `deform_fi(..., fi_nodes=[...])` (whose intermediate steps shift `dim_hb` before the final step). During automated diagram construction, internal `MqtoolsWarning` diagnostics from non-divisible candidate excesses or negative `dim_hb` on intermediate subquivers are muted via `mute_warnings()`.

---

## 3. Quotient-Enriched Hasse Diagrams, Spine Visualization & TikZ Export

### 3.1 Quotient-Enriched Hasse Diagrams (`quotients=...`)

Passing `quotients=...` to [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) augments Kraft--Procesi stratifications of a fixed theory with dashed hyperkähler quotient jumps (`style="dashed"`), linking $\overline{\mathcal{O}}_{\min}(\mathfrak{e}_6)$ (`Q0`, $\dim_{\mathbb{H}} = 11$) via an $\mathrm{SU}(2)$ quotient to `Q2` ($\dim_{\mathbb{H}} = 8$) followed by $A_3^{(1)}$ and $A_5^{(1)}$ KP slices.

```python
import mqtools as mq

hd_e6_q = mq.hasse_diagram(mq.affine_dynkin_quiver("E6"), quotients="SU(2)")
print(
    f"E6^(1) + SU(2) HasseDiagram: theories={len(hd_e6_q)}, "
    f"edges={len(hd_e6_q.edges)}"
)
for u, v, edata in hd_e6_q.edges:
    slices = ", ".join(edata["types"])
    print(f"  Q{u} -> Q{v}: slices={slices} ({edata['style']})")
```

```text
E6^(1) + SU(2) HasseDiagram: theories=4, edges=4
  Q0 -> Q1: slices=E6^(1) (solid)
  Q0 -> Q2: slices=SU(2) (dashed)
  Q2 -> Q3: slices=A3^(1) (solid)
  Q3 -> Q1: slices=A5^(1) (solid)
```

### 3.2 Headless Matplotlib Plotting, Layout Modes & Standalone TikZ Export

Both [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) and [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) inherit six `layout` modes from [`BaseDiagram`](../reference/diagrams.md#mqtools.BaseDiagram) (`"hierarchical"`, `"dimension"` / `"dim_cb"`, `"dim_hb"`, `"circular"`, and `"spring"`) and expose `.plot(...)`, `.plot_theory_gallery(...)`, `.plot_spines(...)` ([`mq.interactive_spine_plot`](../reference/diagrams.md#mqtools.interactive_spine_plot)), and `.to_tikz(...)` ([`mq.to_tikz`](../reference/core.md#mqtools.to_tikz)) for Matplotlib figure inspection and publication-ready LaTeX TikZ export.

```python
import matplotlib.pyplot as plt
import mqtools as mq

hd_e6_q = mq.hasse_diagram(mq.affine_dynkin_quiver("E6"), quotients="SU(2)")
fig_dag = hd_e6_q.plot(
    layout="dimension", draw_quivers=True, show=False, return_fig=True
)
fig_gal = hd_e6_q.plot_theory_gallery(cols=2, show=False, return_fig=True)
plt.close("all")
tikz_lines = hd_e6_q.to_tikz(layout="dimension").splitlines()
print(
    f"Rendered figures: DAG axes={len(fig_dag.axes)}, "
    f"Gallery axes={len(fig_gal.axes)}"
)
print(tikz_lines[0])
print(tikz_lines[1])
print(tikz_lines[5])
```

```text
Rendered figures: DAG axes=1, Gallery axes=4
\begin{tikzpicture}[baseline=0,font=\footnotesize]
    \node[draw=black, thick, rounded corners=3pt, fill=cyan!10, inner sep=3pt] (Q0) at (0.0, 4.5) {$Q_{0}\; (d=11)$};
    \draw[->, >=stealth, thick, bend right=35] (Q0) to node[midway, left] {$\scriptstyle E_{6}^{(1)}$} (Q1);
```
