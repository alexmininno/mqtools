# 13. Hasse Diagrams, Spines & Visualization

Starting from a magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q_0$, `mqtools` builds two diagram classes corresponding to the fixed-coupling and RG-flow operations of Guide 12.

When all couplings remain fixed, [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) (constructed with [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram)) stratifies the symplectic leaves $\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))$ of $\mathcal{M}_C(Q_0)$ according to the Beauville--Kaledin decomposition (`arXiv:math/9903070`, `arXiv:math/0310186`), namely

$$
\mathcal{M}_C(Q_0) = \bigsqcup_{\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))} \mathcal{L} \, , \qquad \mathcal{L}_1 \le \mathcal{L}_2 \iff \mathcal{L}_1 \subset \overline{\mathcal{L}}_2 \, . \tag{1}
$$

Solid arrows in (1) subtract good slices (either an affine quiver $\mathfrak{g}^{(1)}$ of untwisted type with $e_i = 0$ or a Kleinian slice $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ with $k \ge 3$ and $e_i = k - 2 \ge 1$) (`arXiv:1908.04245`, `arXiv:2004.01675`), whereas dashed arrows represent leg subtractions from hyperkähler quotients. Moving down this stratification lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ and shifts $\dim_{\mathbb{H}}\mathcal{M}_H$ in general.

Activating Fayet--Iliopoulos (FI) parameters satisfying $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ instead drives RG flows between distinct SCFTs. We map these flows into a [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) with [`mq.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) (or [`mq.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram) when controlling unit-rank $D_\ell$ and $E_\ell$ options). Each vertex expands by single-step subtractions $m \cdot T$ of finite Dynkin quivers such as $A_2 = (1)-(1)$ or $D_4$ (together with affine quivers) rebalanced with $\mathfrak{u}(m)$, keeping only connected good quivers in the infrared (excluding $k\,\mathfrak{g}^{(1)}$ with $k \ge 2$) and preserve $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$.

---

## 1. Coulomb-Branch Hasse Diagrams (`HasseDiagram`)

### 1.1 Symplectic Leaf Stratification of $T[\mathrm{SU}(4)]$

Let us stratify the Coulomb branch of $T[\mathrm{SU}(4)]$ with [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram). Its nilpotent cone $\mathcal{N}_{\mathfrak{sl}_4} = \overline{\mathcal{O}}_{[4]}$ has quaternionic dimension six. It splits into five symplectic leaves matching the five partitions of $4$. Unframing the $\mathrm{SU}(4)$ flavor node into a $\mathrm{U}(1)$ node with four hypermultiplets isolates the Kleinian slice $A_3 = \mathfrak{u}(1) \stackrel{4}{=} \mathfrak{u}(1)$ at the top (`Q0 -> Q1`, $d: 6 \to 5$). Two successive $A_1^{(1)}$ subtractions then descend through $d = 4$ and $d = 3$, before a bottom $A_3^{(1)}$ slice reaches the origin at $d = 0$. Isomorphic quivers at each dimension $d$ are merged during the breadth-first search by combining Weisfeiler--Lehman hashes with VF2 isomorphism checks.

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

![Coulomb Branch Hasse Diagram of T(SU(4)) and FI Deformation Diagram](../assets/images/hasse_and_deformation_diagrams.png)

### 1.2 Non-Simply-Laced & Depth-Truncated Stratifications

On high-rank quivers, [`HasseDiagram.build`](../reference/diagrams.md#mqtools.HasseDiagram.build) bounds breadth-first searches with `max_depth` and `rank_limit` (or restricts slice families through `algebra` and `allowed_transitions`). Non-simply-laced minimal orbit closures stratify in the same way, as in $F_4^{(1)}$ of quaternionic dimension $h^\vee(\mathfrak{f}_4) - 1 = 8$.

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

### 1.3 Hasse-Diagram Disambiguation of Equidimensional Nilpotent Orbits

Dimension matching alone cannot identify a nilpotent orbit closure once $\mathrm{rk}(\mathfrak{g})$ grows. In $\mathfrak{a}_7 = \mathfrak{sl}_8$, the partitions $[4, 2, 1, 1]$ and $[3, 3, 2]$ both define orbits of complex dimension $42$ ($d = 21$). [`HasseDiagram.identify_nilpotent_orbit`](../reference/diagrams.md#mqtools.HasseDiagram.identify_nilpotent_orbit) first narrows [`NilpotentOrbitCatalog`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbitCatalog) to orbits matching $2\dim_{\mathbb{H}}\mathcal{M}_C(Q_0)$. Same-dimension candidates must then be separated by their singular stratification. When `check_poset=True` is set (the default), `mqtools` compares the leaf dimensions and $A_r$ slice labels against the orbit-closure Hasse diagram of each candidate: $\overline{\mathcal{O}}_{[4, 2, 1, 1]}$ has $11$ leaves and branches at $d = 21$ into $d = 20$ and $d = 18$ with a Kleinian $A_2$ slice, whereas $\overline{\mathcal{O}}_{[3, 3, 2]}$ has $10$ leaves with no $d = 18$ stratum and descends through $d = 21 \to 20 \to 19$ before branching. Each magnetic quiver therefore identifies its partition without ambiguity.

Let us verify this check on $T[\mathrm{SU}(4)]$ and on the $\mathfrak{sl}_8$ pair. Each diagram returns a single label.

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

> **Scope & Limitations (`HasseDiagram` & Orbit Matching)**:
>
> - **Auto-detection of Kleinian slices (`include_kleinian`)**: In `HasseDiagram.build(..., include_kleinian=None)`, Kleinian slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ on two nodes ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$) are enabled whenever a quiver of unitary nodes is framed or contains multi-edges of weight $w \ge 3$ (since $w = 2$ is $A_1^{(1)}$). Affine slices with oriented bonds are kept whenever unequal root lengths appear.
> - **Orbit-closure Hasse matching (`check_poset=True` & `MqtoolsWarning`)**: Whenever distinct orbits share the same dimension in `algebra` (such as $[4, 2, 1, 1]$ versus $[3, 3, 2]$ in $\mathfrak{sl}_8$ or `D5(a1)` versus `A5` in $E_6$), `identify_nilpotent_orbit` compares the computed diagram against `NilpotentOrbitCatalog.closure_hasse_diagram`. An [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) is issued only when `check_poset=False`, or when the computed diagram is trivial or matches equidimensional orbits whose orbit-closure Hasse diagrams are isomorphic (such as $[4, 1, 1]$ and $[3, 3]$ in $\mathfrak{sl}_6$, or $D_{2m}$ spinor pairs).
> - **Unimplemented extensions**: `HasseDiagram` uses single-node rebalancing without decorations (`QuiverSubtraction`); decorated quiver subtraction (`arXiv:2010.05889`, `arXiv:2202.01218`, `arXiv:2209.15016`) and the decay and fission algorithm (`arXiv:2312.05304`, `arXiv:2401.08757`, `arXiv:2412.15202`) are left for future releases.

---

## 2. Quotient-Enriched Hasse Diagrams & Spine Extraction

### 2.1 Hyperkähler Quotient Jumps (`quotients=...`)

Passing `quotients` to [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) overlays dashed quotient arrows onto the Kraft--Procesi diagram of a fixed theory. For $E_6^{(1)}$, whose Coulomb branch $\overline{\mathcal{O}}_{\min}(\mathfrak{e}_6)$ has quaternionic dimension $11$, Kraft--Procesi subtraction alone gives a single $E_6^{(1)}$ arrow to the origin; setting `quotients="SU(2)"` adds a dashed $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 3$ jump to an eight-dimensional cone, from which $A_3^{(1)}$ and $A_5^{(1)}$ slices return to $d = 0$.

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

![Quotient-Enriched E6^(1) Hasse Diagram and Sicilian T4 Reconverging Hasse Diagram](../assets/images/quotient_and_reconverging_hasse_diagrams.png)

### 2.2 Maximal Spines & Side-by-Side Spine Plots

Maximal directed paths from $Q_0$ down to minimal leaves are returned by `.get_spines()`, while `.plot_spines(...)` and [`mq.interactive_spine_plot`](../reference/diagrams.md#mqtools.interactive_spine_plot) draw either a chosen branch or side-by-side panels comparing the main Kraft--Procesi trunk with quotient chains.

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
> - **Rank cap for `quotients=True`**: When `quotients=True` is passed without a list of target groups, `HasseDiagram.build` caps quotient enumeration at Cartan rank `min(rank_limit, 4)` (`4` when `rank_limit=None`). Higher-rank leg quotients can be included by passing a `quotients` list or a `quotient_quivers(...)` catalog.
> - **Parallel KP & quotient transitions (`style="both"`)**: Whenever both a Kraft--Procesi slice and a hyperkähler quotient connect the same ordered pair `(u, v)`, `HasseDiagram` sets `style="both"` with separate `kp_types` and `quotient_types` lists, includes the edge in both KP and quotient spines, and draws parallel curved solid and dashed arrows in `.plot()` and `.to_tikz()`.

---

## 3. FI RG-Flow Diagrams (`DeformerDiagram`), Layouts & TikZ Export

### 3.1 Higgs-Branch-Preserving RG-Flow Diagrams (`DeformerDiagram`)

We now construct an RG-flow diagram of FI deformations with [`mq.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) (or [`mq.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram) when setting `unit_ranks`). For $2 \cdot E_6^{(1)}$, this builds a [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) of nine connected good quivers in the infrared (excluding $k\,\mathfrak{g}^{(1)}$ with $k \ge 2$) and preserve $\dim_{\mathbb{H}}\mathcal{M}_H = 1$ over all $20$ transitions, converging onto the unique sink $Q_4 = A_1^{(1)}$.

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

> **Single-Step Subquiver Search in `DeformerDiagram`**:
>
> Both `DeformerDiagram` and [`mq.run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline) search single-step subtractions $m \cdot T$ of finite or affine Dynkin quivers rebalanced with $\mathfrak{u}(m)$ that preserve `dim_hb` (`check_hb=True`) and produce connected good quivers in the infrared (excluding $k\,\mathfrak{g}^{(1)}$ with $k \ge 2$). Multi-step cascades with frozen rebalancing from `deform_fi(..., fi_nodes=[...])`, whose intermediate steps shift `dim_hb` before the infrared fixed point, lie outside this single-step search. During diagram construction, `MqtoolsWarning` messages from non-divisible excesses or negative `dim_hb` on intermediate subquivers are muted through `mute_warnings()`.

### 3.2 Quiver Cards, Theory Galleries & TikZ Export

Both [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) and [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) inherit six layout modes from [`BaseDiagram`](../reference/diagrams.md#mqtools.BaseDiagram), spanning hierarchical layering and vertical axes graded by $\dim_{\mathbb{H}}\mathcal{M}_C$ or $\dim_{\mathbb{H}}\mathcal{M}_H$ together with circular and spring layouts. Setting `draw_quivers=True` draws each leaf quiver inside a rounded card (or $\varnothing$ on empty sinks) and shades $\mathrm{U}(m)$ rebalancing nodes according to `quiver_node_color`.

For larger diagrams, `.plot_theory_gallery(...)` arranges all distinct quivers in a subplot grid instead, while `.to_tikz(...)` (or [`mq.to_tikz`](../reference/core.md#mqtools.to_tikz)) writes standalone LaTeX TikZ code with matching coordinates and solid or dashed edge styles.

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
