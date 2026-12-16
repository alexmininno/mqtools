# 13. Hasse Diagrams, Spines & Visualization

A root magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q_0$ gives rise to two directed acyclic graphs (DAGs) in `mqtools`, matching the fixed-theory and RG-flow operations of Guide 12.

When all couplings are held fixed, [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) (built with [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram)) stratifies the smooth symplectic leaves $\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))$ of a *single* conical Coulomb branch according to the Beauville--Kaledin decomposition (`arXiv:math/9903070`, `arXiv:math/0310186`)

$$
\mathcal{M}_C(Q_0) = \bigsqcup_{\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))} \mathcal{L} \, , \qquad \mathcal{L}_1 \le \mathcal{L}_2 \iff \mathcal{L}_1 \subset \overline{\mathcal{L}}_2 \, . \tag{1}
$$

In `(1)`, solid edges subtract elementary slices (either an affine quiver $\mathfrak{g}^{(1)}$ of untwisted type with $e_i = 0$ or a Kleinian quiver $\mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ with $k \ge 3$ edges and $e = k - 2 \ge 1$, labeled $A_{k-1}$ after $\mathbb{C}^2 / \mathbb{Z}_k$, both good in the Gaiotto--Witten sense) (`arXiv:1908.04245`, `arXiv:2004.01675`), whereas dashed edges represent leg subtractions by hyperkähler quotients. Moving down this poset lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ and shifts $\dim_{\mathbb{H}}\mathcal{M}_H$ in general.

Relevant mass or magnetic Fayet--Iliopoulos parameters satisfying $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ instead trigger renormalization-group flows *between* distinct SCFTs. The class [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) maps these RG flows. We build it with [`mq.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) or [`mq.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram) (the latter also accepting unit-rank $D_\ell/E_\ell$ options). Each vertex expands by single-step subtractions $m \cdot T$ of finite templates such as $A_2 = (1)-(1)$ or $D_4$ (together with affine templates) rebalanced by $\mathfrak{u}(m)$, keeping only connected, good quivers in the infrared (excluding multiples $k\,\mathfrak{g}^{(1)}$ with $k \ge 2$) that conserve $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$.

---

## 1. Coulomb Branch Hasse Diagrams (`HasseDiagram`)

### 1.1 Symplectic Leaf Stratification of $T[\mathrm{SU}(4)]$

Let us stratify the Coulomb branch of $T[\mathrm{SU}(4)]$ with [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram). Its nilpotent cone $\mathcal{N}_{\mathfrak{sl}_4}$, of quaternionic dimension six, splits into five symplectic leaves matching the five partitions of $4$. Unframing the $\mathrm{SU}(4)$ flavor node into a $\mathrm{U}(1)$ node with four hypermultiplets isolates the Kleinian slice $A_3 = \mathfrak{u}(1) \stackrel{4}{=} \mathfrak{u}(1)$ at the top of the Kraft--Procesi chain, followed by two $A_1^{(1)}$ slices and an $A_3^{(1)}$ slice at the bottom reaching the origin. Isomorphic quivers at intermediate steps are merged during the breadth-first search by combining Weisfeiler--Lehman hashes with VF2 isomorphism checks.

Let us inspect the five leaves now. We print their dimensions and elementary slices.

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

On high-rank quivers, [`HasseDiagram.build`](../reference/diagrams.md#mqtools.HasseDiagram.build) bounds breadth-first searches through `max_depth` and `rank_limit` (or restricts slice families through `algebra` and `allowed_transitions`). It also stratifies minimal orbit closures for non-simply-laced algebras, such as $F_4^{(1)}$ of quaternionic dimension $h^\vee(\mathfrak{f}_4) - 1 = 8$.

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

### 1.3 Poset-Aware Disambiguation of Equidimensional Nilpotent Orbits

Dimension matching alone does not identify a nilpotent orbit closure once $\mathrm{rk}(\mathfrak{g})$ grows. For $\mathfrak{a}_7 = \mathfrak{sl}_8$, in particular, the partitions $[4, 2, 1, 1]$ and $[3, 3, 2]$ both define nilpotent orbits of complex dimension $42$ ($\dim_{\mathbb{H}} = 21$). The method [`HasseDiagram.identify_nilpotent_orbit`](../reference/diagrams.md#mqtools.HasseDiagram.identify_nilpotent_orbit) first filters [`NilpotentOrbitCatalog`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbitCatalog) to orbits matching $2\dim_{\mathbb{H}}\mathcal{M}_C(Q_0)$. Here, same-dimension candidates must be separated by their singular stratification. Whenever `check_poset=True` is active (the default), `mqtools` compares the dimensions of the leaves and the $A_r$ labels on elementary slices against the closure Hasse diagram of each orbit. Since $\overline{\mathcal{O}}_{[4, 2, 1, 1]}$ and $\overline{\mathcal{O}}_{[3, 3, 2]}$ have non-isomorphic posets and distinct Kleinian transitions at the top, each magnetic quiver matches its partition without ambiguity.

Let us verify this poset check now. The snippet below compares $T[\mathrm{SU}(4)]$ with the $\mathfrak{a}_7$ pair.

```python
import mqtools as mq

hd_a3 = mq.hasse_diagram(mq.t_su(4))
print("T[SU(4)] A3 orbit:", [o.label for o in hd_a3.identify_nilpotent_orbit("A3")])
hd_4211 = mq.hasse_diagram(mq.t_su([1] * 8, mq.dual_partition([4, 2, 1, 1])))
hd_332 = mq.hasse_diagram(mq.t_su([1] * 8, mq.dual_partition([3, 3, 2])))
print(
    "Equidimensional A7 (dim_C=42):",
    [o.label for o in hd_4211.identify_nilpotent_orbit("A7")],
    "vs",
    [o.label for o in hd_332.identify_nilpotent_orbit("A7")],
)
```

```text
T[SU(4)] A3 orbit: ['[4]']
Equidimensional A7 (dim_C=42): ['[4, 2, 1, 1]'] vs ['[3, 3, 2]']
```

> **Scope & Heuristics (`HasseDiagram` & Orbit Matching)**:
>
> - **Auto-detection of Kleinian slices (`include_kleinian`)**: In `HasseDiagram.build(..., include_kleinian=None)`, Kleinian slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ on two nodes ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$) are enabled whenever a unitary quiver is framed or contains multi-edges of weight $w \ge 3$ (since $w = 2$ is already $A_1^{(1)}$). Affine slices with non-simply-laced bonds are kept whenever bonds of unequal root length appear.
> - **Closure-poset orbit matching (`check_poset=True` & `MqtoolsWarning`)**: Whenever distinct orbits share the same dimension in `algebra` (such as $[4, 2, 1, 1]$ versus $[3, 3, 2]$ in $\mathfrak{sl}_8$ or `D5(a1)` versus `A5` in $E_6$), `identify_nilpotent_orbit` compares the computed diagram against `NilpotentOrbitCatalog.closure_hasse_diagram`. An [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) is issued only when `check_poset=False`, or when the computed diagram is trivial or matches same-dimension orbits with isomorphic posets of closures (such as $[4, 1, 1]$ and $[3, 3]$ in $\mathfrak{sl}_6$, or $D_{2m}$ spinor pairs).
> - **Missing features**: `HasseDiagram` uses undecorated rebalancing with a single node (`QuiverSubtraction`); neither decorated quiver subtraction (`arXiv:2010.05889`, `arXiv:2202.01218`, `arXiv:2209.15016`) nor the convex-polytope decay and fission algorithm (`arXiv:2312.05304`, `arXiv:2401.08757`, `arXiv:2412.15202`) is implemented yet.

---

## 2. Quotient-Enriched Hasse Diagrams & Spine Extraction

### 2.1 Hyperkähler Quotient Jumps (`quotients=...`)

The keyword `quotients` in [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) overlays dashed quotient edges onto the Kraft--Procesi diagram of a fixed theory. Consider the closure $\overline{\mathcal{O}}_{\min}(\mathfrak{e}_6)$ of the minimal nilpotent orbit, of quaternionic dimension $11$, realized by $E_6^{(1)}$. That root quiver admits only a single $E_6^{(1)}$ slice transition to the origin on its own; adding `quotients="SU(2)"` introduces a dashed $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 3$ jump to an eight-dimensional cone, from which sequential $A_3^{(1)}$ and $A_5^{(1)}$ Kraft--Procesi slices return to the origin.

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

![Quotient-Enriched E6^(1) Hasse Diagram and Sicilian T4 Reconverging Poset](../assets/images/quotient_and_reconverging_hasse_diagrams.png)

### 2.2 Maximal Spines & Side-by-Side Spine Plots

Maximal directed paths from the root theory down to minimal sinks are extracted with `.get_spines()`, while `.plot_spines(...)` and [`mq.interactive_spine_plot`](../reference/diagrams.md#mqtools.interactive_spine_plot) plot either a chosen branch or side-by-side panels comparing the main Kraft--Procesi trunk against quotient chains.

```python
import matplotlib.pyplot as plt
import mqtools as mq

hd_e6_q = mq.hasse_diagram(mq.affine_dynkin_quiver("E6"), quotients="SU(2)")
print("Spines:", hd_e6_q.get_spines())
fig_all = hd_e6_q.plot_spines(
    spine_choice="all",
    side_by_side=True,
    layout="dimension",
    draw_quivers=True,
    quiver_node_color={"rebalancing": "orange!65"},
    show=False,
    return_fig=True,
)
fig_long = mq.interactive_spine_plot(
    hd_e6_q,
    spine_choice="longest",
    layout="hierarchical",
    show=False,
    return_fig=True,
)
print(
    f"Side-by-side panels: {len(fig_all.axes)} | "
    f"Longest spine axes: {len(fig_long.axes)}"
)
plt.close("all")
```

```text
Spines: {'Main KP Branch': ['E6^(1)'], 'Quotient Jump: SU(2) (Q0 -> Q2)': ['SU(2)', 'A3^(1)', 'A5^(1)']}
Side-by-side panels: 2 | Longest spine axes: 1
```

> **Quotient Caps & Parallel Edges**:
>
> - **Rank cap for `quotients=True`**: When `quotients=True` is passed without a template list, `HasseDiagram.build` caps quotient enumeration at Cartan rank `min(rank_limit, 4)` (`4` when `rank_limit=None`). Leg quotients of higher rank can be included by passing an explicit `quotients` list or a `quotient_quivers(...)` catalog.
> - **Parallel KP & quotient transitions (`style="both"`)**: Whenever both a Kraft--Procesi slice and a hyperkähler quotient connect the same ordered pair `(u, v)`, `HasseDiagram` sets `style="both"` with separate `kp_types` and `quotient_types` lists, includes the edge in both KP and quotient spines, and draws parallel curved solid and dashed arrows in `.plot()` and `.to_tikz()`.

---

## 3. Mass & FI RG Flow Diagrams (`DeformerDiagram`), Layouts & TikZ Export

### 3.1 Higgs-Branch-Preserving Deformation Posets (`DeformerDiagram`)

We now build an RG-flow poset of mass and FI deformations with [`mq.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) (or [`mq.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram) when controlling `unit_ranks`). This constructs a [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) of connected, good quivers in the infrared (not of the form $k\,\mathfrak{g}^{(1)}$ with $k \ge 2$) preserving $\dim_{\mathbb{H}}\mathcal{M}_H$ on all nine vertices of rank-$2$ $E_6^{(1)}$.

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

> **Single-Step Template Search in `DeformerDiagram`**:
>
> Both `DeformerDiagram` and the parallel worker [`mq.run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline) search *single-step* subtractions $m \cdot T$ of finite or affine templates rebalanced with $\mathfrak{u}(m)$ that conserve `dim_hb` (`check_hb=True`) and produce connected, good quivers in the infrared (excluding $k\,\mathfrak{g}^{(1)}$ with $k \ge 2$). Multi-step cascades with frozen rebalancing from `deform_fi(..., fi_nodes=[...])`, whose intermediate steps alter `dim_hb` before the final fixed point, are excluded from this single-step search. During diagram construction, internal `MqtoolsWarning` messages from non-divisible excesses or negative `dim_hb` on intermediate subquivers are muted through `mute_warnings()`.

### 3.2 Inset Callout Cards, Theory Galleries & Standalone TikZ Export

Both [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) and [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) inherit six layout modes from [`BaseDiagram`](../reference/diagrams.md#mqtools.BaseDiagram), spanning hierarchical layering and vertical axes graded by dimension (by either $\dim_{\mathbb{H}}\mathcal{M}_C$ or $\dim_{\mathbb{H}}\mathcal{M}_H$) together with circular and spring layouts. Note that the quivers themselves can be drawn inside the diagram. Each vertex appears inside a rounded card when quiver drawing is enabled (showing $\varnothing$ on empty sinks), with newly attached $\mathrm{U}(m)$ rebalancing nodes shaded according to the node-color dictionary. For larger diagrams, the theory-gallery plot arranges all distinct quivers in a standalone subplot grid instead, and [`mq.to_tikz`](../reference/core.md#mqtools.to_tikz) writes self-contained LaTeX `tikzpicture` code with matching coordinates and edge styles.

Let us generate both Matplotlib figures next. We also inspect the TikZ output for the $\mathrm{SU}(2)$-enriched $E_6^{(1)}$ diagram.

```python
import matplotlib.pyplot as plt
import mqtools as mq

hd_e6_q = mq.hasse_diagram(mq.affine_dynkin_quiver("E6"), quotients="SU(2)")
fig_dag = hd_e6_q.plot(
    layout="dimension",
    draw_quivers=True,
    quiver_node_color={"rebalancing": "orange!65"},
    show=False,
    return_fig=True,
)
fig_gal = hd_e6_q.plot_theory_gallery(
    cols=2,
    node_color={"rebalancing": "orange!65"},
    show=False,
    return_fig=True,
)
plt.close("all")
tikz_lines = hd_e6_q.to_tikz(layout="dimension").splitlines()
print(
    f"DAG axes={len(fig_dag.axes)}, Gallery axes={len(fig_gal.axes)}"
)
print(tikz_lines[0])
print(tikz_lines[1])
print(tikz_lines[5])
```

```text
DAG axes=1, Gallery axes=4
\begin{tikzpicture}[baseline=0,font=\footnotesize]
    \node[draw=black, thick, rounded corners=3pt, fill=cyan!10, inner sep=3pt] (Q0) at (0.0, 4.5) {$Q_{0}\; (d=11)$};
    \draw[->, >=stealth, thick, bend right=35] (Q0) to node[midway, left] {$\scriptstyle E_{6}^{(1)}$} (Q1);
```
