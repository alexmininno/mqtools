# 13. Hasse Diagrams, Spines & Visualization

Starting from a root magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q_0$, `mqtools` constructs two distinct directed acyclic graphs (DAGs):

1. **Moduli-Space Stratification of a Fixed Theory ([`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram))**: Built with [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) or `q.hasse_diagram()`, this graph stratifies the smooth symplectic leaves $\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))$ of a *single* conical Coulomb branch at fixed couplings according to the Beauville--Kaledin decomposition

$$
\mathcal{M}_C(Q_0) = \bigsqcup_{\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))} \mathcal{L} \, , \qquad \mathcal{L}_1 \le \mathcal{L}_2 \iff \mathcal{L}_1 \subset \overline{\mathcal{L}}_2 \, , \tag{1}
$$

where solid edges subtract good elementary symplectic slices (`QuiverSubtraction`). Each slice is either an untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$ ($e_i = 0$) or a multi-edge Kleinian quiver $\mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ with $k \ge 3$ and $e = k - 2 \ge 1$ (labeled $A_{k-1}$ after $\mathbb{C}^2 / \mathbb{Z}_k$), while dashed edges (`quotients=...`) represent hyperkähler quotient leg subtractions. Moving down a `HasseDiagram` lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ and changes $\dim_{\mathbb{H}}\mathcal{M}_H$ in general.
2. **Relevant Mass and FI RG Flow DAG Between Distinct Theories ([`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram))**: Built with [`mq.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) or [`mq.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram), this graph maps renormalization-group flows between *distinct* SCFTs triggered by $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$. Using `QuiverDeformer` (including `unit_ranks` when requested), it subtracts scaled finite quiver templates $m \cdot T$ such as $A_2 = (1)-(1)$, $A_3$, or $D_4$ (as well as affine templates) rebalanced with $\mathfrak{u}(m)$ over connected, good, non-scaled-affine quivers while preserving $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$ (`check_hb=True`).

---

## 1. Coulomb Branch Hasse Diagrams (`HasseDiagram`)

### 1.1 Symplectic Leaf Stratification of $T[\mathrm{SU}(4)]$

Let us first stratify the Coulomb branch of $T[\mathrm{SU}(4)]$ using [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram). Its $6$-quaternionic-dimensional Coulomb branch $\mathcal{N}_{\mathfrak{sl}_4}$ decomposes into five symplectic leaves `Q0` through `Q4`. The elementary Kraft--Procesi transitions start with `A3` (from the multi-edge Kleinian subquiver $\mathfrak{u}(1) \stackrel{4}{=} \mathfrak{u}(1)$ on unframed $T[\mathrm{SU}(4)]$), followed by two `A1^(1)` steps and `A3^(1)`, while isomorphic quivers are identified using Weisfeiler--Lehman hashes and VF2 graph matching.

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

To bound large stratifications, [`HasseDiagram.build`](../reference/diagrams.md#mqtools.HasseDiagram.build) accepts `max_depth`, `rank_limit`, `algebra`, and `allowed_transitions`. It also supports non-simply-laced minimal nilpotent orbit closures such as $F_4^{(1)}$, whose Coulomb branch has quaternionic dimension $\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{f}_4) - 1 = 8$.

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

Given a Lie algebra label, [`HasseDiagram.identify_nilpotent_orbit`](../reference/diagrams.md#mqtools.HasseDiagram.identify_nilpotent_orbit) first filters nilpotent orbits matching $2\dim_{\mathbb{H}}\mathcal{M}_C(Q_0)$. When `check_poset=True`, it further distinguishes orbits of equal dimension, such as $[4, 2, 1, 1]$ and $[3, 3, 2]$ in $\mathfrak{sl}_8$ (both of complex dimension $42$), by comparing the dimension-graded closure poset and $A_r$ slice labels against [`NilpotentOrbitCatalog`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbitCatalog).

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
> - **Auto-detection of two-node Kleinian slices (`include_kleinian`)**: In `HasseDiagram.build(..., include_kleinian=None)`, two-node Kleinian surface slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$) are enabled whenever the unitary quiver is framed or contains multi-edges of weight $w \ge 3$ (since $w = 2$ is covered by $A_1^{(1)}$). Non-simply-laced affine slices are kept whenever non-simply-laced bonds appear.
> - **Closure-poset orbit matching (`check_poset=True` & `MqtoolsWarning`)**: Whenever several orbits share the same dimension in `algebra` (for example, $[4, 2, 1, 1]$ and $[3, 3, 2]$ in $\mathfrak{sl}_8$, $[5, 2, 2, 1, 1]$ and $[4, 3, 3, 1]$ in $\mathfrak{sl}_{11}$, or `D5(a1)` and `A5` in $E_6$), `identify_nilpotent_orbit` compares the computed diagram with `NilpotentOrbitCatalog.closure_hasse_diagram`. An [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) is issued only when `check_poset=False`, when the computed diagram is trivial, or when distinct orbits of the same dimension have isomorphic closure posets (such as $[4, 1, 1]$ and $[3, 3]$ in $\mathfrak{sl}_6$, or $D_{2m}$ spinor pairs).
> - **Missing features**: `HasseDiagram` uses undecorated single-node rebalancing (`QuiverSubtraction`); neither decorated quiver subtraction (arXiv:2202.01218, arXiv:2209.15016) nor the convex-polytope decay and fission algorithm (arXiv:2312.05304, arXiv:2401.08757) is implemented yet.

---

## 2. Quotient-Enriched Hasse Diagrams & Spine Extraction

### 2.1 Hyperkähler Quotient Jumps (`quotients=...`)

Passing `quotients=...` to [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) adds dashed hyperkähler quotient transitions (`style="dashed"`) to the Kraft--Procesi stratification of a fixed theory. On $\overline{\mathcal{O}}_{\min}(\mathfrak{e}_6)$ (`Q0`, $\dim_{\mathbb{H}} = 11$), an $\mathrm{SU}(2)$ quotient connects `Q0` to `Q2` ($\dim_{\mathbb{H}} = 8$), from which $A_3^{(1)}$ and $A_5^{(1)}$ Kraft--Procesi slices reach the origin.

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

We can extract maximal chains of transitions from the root quiver `Q0` down to minimal sinks using `.get_spines()`. For visual comparison, `.plot_spines(...)` and [`mq.interactive_spine_plot`](../reference/diagrams.md#mqtools.interactive_spine_plot) either isolate individual branches or place Kraft--Procesi trunks next to quotient chains in side-by-side panels.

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
> - **Default rank cap for `quotients=True`**: When `quotients=True` is passed without an explicit template list, `HasseDiagram.build` caps automatic quotient enumeration at Cartan rank `min(rank_limit, 4)` (`4` when `rank_limit=None`). Higher-rank leg quotients can be tested by passing an explicit `quotients` list or a `quotient_quivers(...)` catalog.
> - **Parallel KP & quotient transitions (`style="both"`)**: When both a Kraft--Procesi slice and a hyperkähler quotient connect the same pair of theories `(u, v)`, `HasseDiagram` sets `style="both"` with separate `kp_types` and `quotient_types` lists. It then includes the edge in both KP and quotient spines and draws parallel curved solid and dashed arrows in `.plot()` and `.to_tikz()`.

---

## 3. Mass & FI RG Flow Diagrams (`DeformerDiagram`), Layouts & TikZ Export

### 3.1 Higgs-Branch-Preserving Deformation Posets (`DeformerDiagram`)

We now turn to mass and Fayet--Iliopoulos RG flows between distinct theories. Given a unitary quiver, [`mq.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) (or [`mq.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram), which accepts `unit_ranks`) constructs the [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) DAG of connected, good, non-scaled-affine infrared quivers preserving $\dim_{\mathbb{H}}\mathcal{M}_H$ on every vertex.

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
> Both `DeformerDiagram` and the parallel worker [`mq.run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline) search *single-step* scaled finite and affine template subtractions $m \cdot T$ rebalanced with $\mathfrak{u}(m)$ that preserve `dim_hb` (`check_hb=True`) and produce connected, good, non-scaled-affine infrared quivers. Multi-step frozen-rebalancing cascades from `deform_fi(..., fi_nodes=[...])`, whose intermediate steps shift `dim_hb` before the final step, are not included in this single-step search. During automated diagram construction, internal `MqtoolsWarning` messages from non-divisible candidate excesses or negative `dim_hb` on intermediate subquivers are silenced through `mute_warnings()`.

### 3.2 Inset Callout Cards, Theory Galleries & Standalone TikZ Export

Both [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) and [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) inherit six `layout` modes from [`BaseDiagram`](../reference/diagrams.md#mqtools.BaseDiagram), covering hierarchical, Coulomb- and Higgs-dimension, circular, and spring layouts. Setting `draw_quivers=True` places each quiver inside a rounded callout card (showing $\varnothing$ on empty sinks) and colors newly inserted $\mathrm{U}(m)$ rebalancing nodes according to `quiver_node_color`.

In addition, `.plot_theory_gallery(...)` arranges all distinct quivers of the diagram in a subplot grid, while `.to_tikz(...)` (or [`mq.to_tikz`](../reference/core.md#mqtools.to_tikz)) generates standalone LaTeX `tikzpicture` code.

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
