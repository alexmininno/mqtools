# 13. Hasse Diagrams, Spines & Visualization

Starting from a magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q_0$, `mqtools` builds two diagram classes corresponding to the fixed-coupling and RG-flow operations of Guide 12.

When all couplings remain fixed, [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) (constructed with [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram)) stratifies the symplectic leaves $\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))$ of $\mathcal{M}_C(Q_0)$ according to the Beauville--Kaledin decomposition (`arXiv:math/9903070`, `arXiv:math/0310186`), namely

$$
\mathcal{M}_C(Q_0) = \bigsqcup_{\mathcal{L} \in \mathcal{P}(\mathcal{M}_C(Q_0))} \mathcal{L} \, , \qquad \mathcal{L}_1 \le \mathcal{L}_2 \iff \mathcal{L}_1 \subset \overline{\mathcal{L}}_2 \, . \tag{1}
$$

Solid arrows in (1) subtract good slices (either an affine quiver $\mathfrak{g}^{(1)}$ of untwisted type with $e_i = 0$ or a Kleinian slice $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ with $k \ge 3$ and $e_i = k - 2 \ge 1$) (`arXiv:1908.04245`, `arXiv:2004.01675`), whereas dashed arrows represent leg subtractions from hyperkähler quotients. Moving down this stratification lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ and shifts $\dim_{\mathbb{H}}\mathcal{M}_H$ in general.

Activating Fayet--Iliopoulos (FI) parameters satisfying $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ instead drives RG flows between distinct SCFTs. We map these flows into a [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) with [`mq.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) (or [`mq.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram) when controlling unit-rank $D_\ell$ and $E_\ell$ options). Each vertex expands by single-step subtractions $m \cdot T$ of finite Dynkin quivers such as $A_2 = (1)-(1)$ or $D_4$ (together with affine quivers) rebalanced with $\mathfrak{u}(m)$, keeping only connected good quivers in the infrared (excluding $k\,\mathfrak{g}^{(1)}$ with $k \ge 2$) while preserving $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$.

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

### 1.3 Slice-Aware Disambiguation of Equidimensional Nilpotent Orbits

Dimension matching alone cannot identify a nilpotent orbit closure once $\mathrm{rk}(\mathfrak{g})$ grows. In $\mathfrak{a}_7 = \mathfrak{sl}_8$, the partitions $[4, 2, 1, 1]$ and $[3, 3, 2]$ both define orbits of complex dimension $42$ ($d = 21$). [`HasseDiagram.identify_nilpotent_orbit`](../reference/diagrams.md#mqtools.HasseDiagram.identify_nilpotent_orbit) first narrows [`NilpotentOrbitCatalog`](../reference/nilpotent_orbits.md#mqtools.NilpotentOrbitCatalog) to orbits matching $2\dim_{\mathbb{H}}\mathcal{M}_C(Q_0)$ and then runs a two-stage isomorphism test for all classical ($A, B, C, D$) and exceptional ($G_2, F_4, E_{6,7,8}$) Lie algebras ([arXiv:1502.05770](https://arxiv.org/abs/1502.05770); [arXiv:1711.02378](https://arxiv.org/abs/1711.02378)). Stage 1 compares the covering graphs together with the labels of their transverse slices, falling back to Stage 2 dimension-graded isomorphism without slice labels only when Stage 1 finds no match. Even equidimensional pairs whose closure chains coincide as bare graphs (such as $[4, 1, 1, 1]$ versus $[3, 2, 2]$ in $A_6$ with $A_2$ vs. $A_1^{(1)}$ at the top, $A_4$ versus $D_4$ in $E_6$ with $3C_2$ vs. $G_2$ into $D_4(a_1)$, or $B_3$ versus $C_3$ in $F_4$ with $G_2$ vs. $4G_2$ into $F_4(a_3)$; see [Guide 11](11_nilpotent_orbits.md) for the slice labels of non-simply-laced and multi-branch Kleinian covers) are separated once covering slices are matched.

When `NilpotentOrbitCatalog` contains only a single orbit of dimension $2\dim_{\mathbb{H}}\mathcal{M}_C(Q_0)$, passing `strict_poset=True` forces the slice-labeled covering-graph check instead of accepting the candidate by dimension alone. We verify this below on $A_7$ and $A_6$, together with the subregular orbit $G_2(a_1)$ (built using `mode="decorated"`, introduced in Section 1.4).

```python
import mqtools as mq

hd_4211 = mq.hasse_diagram(mq.t_su([1] * 8, mq.dual_partition([4, 2, 1, 1])))
hd_332 = mq.hasse_diagram(mq.t_su([1] * 8, mq.dual_partition([3, 3, 2])))
hd_4111 = mq.hasse_diagram(
    mq.get_nilpotent_orbit("A6", [4, 1, 1, 1]).magnetic_quiver()
)
hd_322 = mq.hasse_diagram(
    mq.get_nilpotent_orbit("A6", [3, 2, 2]).magnetic_quiver()
)
hd_g2 = mq.hasse_diagram(
    mq.get_nilpotent_orbit("G2", "G2(a1)").magnetic_quiver(), mode="decorated"
)
print(
    "A7 dim_C=42:",
    hd_4211.identify_nilpotent_orbit("A7").labels,
    "vs",
    hd_332.identify_nilpotent_orbit("A7").labels,
)
print(
    "A6 slice-aware:",
    hd_4111.identify_nilpotent_orbit("A6").labels,
    "vs",
    hd_322.identify_nilpotent_orbit("A6").labels,
    "| unlabeled:",
    hd_4111.identify_nilpotent_orbit(
        "A6", match_slices=False, warn=False
    ).labels,
)
print(
    "G2(a1) decorated match:",
    hd_g2.identify_nilpotent_orbit("G2", strict_poset=True).labels,
)
```

```text
A7 dim_C=42: ['[4, 2, 1, 1]'] vs ['[3, 3, 2]']
A6 slice-aware: ['[4, 1, 1, 1]'] vs ['[3, 2, 2]'] | unlabeled: ['[4, 1, 1, 1]', '[3, 2, 2]']
G2(a1) decorated match: ['G2(a1)']
```

### 1.4 Decorated, Decay-and-Fission, Mixed-Branch & Symplectic-Dual Stratifications

When a quiver contains adjoint matter or repeated affine slices, undecorated rebalancing misses the discrete identifications acting on residual vertices. In [`mq.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram), `mode="decorated"` tracks decorated subtractions and node mergings ([arXiv:2010.05889](https://arxiv.org/abs/2010.05889); [arXiv:2202.01218](https://arxiv.org/abs/2202.01218)), whereas `mode="decay_fission"` decomposes $\mathcal{M}_C(Q_0)$ without rebalancing nodes through rank decay and multi-cone fission ([arXiv:2312.05304](https://arxiv.org/abs/2312.05304); [arXiv:2401.08757](https://arxiv.org/abs/2401.08757); see [Guide 20](20_polymerization_and_decay_fission.md)). Multi-step shortcut edges are then removed by `.transitive_reduction()` to leave covering relations $\mathcal{L}_1 \lessdot \mathcal{L}_2$.

```python
import mqtools as mq

hd_sym4 = mq.hasse_diagram("U(4)@-(1)", mode="decorated")
sym4_slices = sorted({d["types"][0] for _, _, d in hd_sym4.edges})
q_2d4 = mq.Quiver.star(4, [[2], [2], [2], [2]])
hd_2d4 = mq.hasse_diagram(q_2d4, mode="decay_fission")
print(f"Sym^4(C^2) decorated: {len(hd_sym4)} leaves, slices={sym4_slices}")
print(
    "2*D4^(1) decay_fission chain:",
    [d["types"][0] for _, _, d in hd_2d4.edges],
)
```

```text
Sym^4(C^2) decorated: 5 leaves, slices=['2A1', 'A1', 'm']
2*D4^(1) decay_fission chain: ['A1', '2d4', 'd4']
```

On simply-laced quivers of unitary nodes, `branch="higgs"` stratifies $\mathcal{M}_H(Q_0)$ without passing to a 3d mirror ([arXiv:2409.16356](https://arxiv.org/abs/2409.16356)), whereas `branch="full"` fibers the Coulomb stratification of each unbroken gauge theory over the Higgs leaves to build the phase diagram $\mathcal{M}_{\text{tot}}(Q_0) = \bigcup_\alpha \mathcal{M}_C^{(\alpha)} \times \mathcal{M}_H^{(\alpha)}$ ([arXiv:2004.01675](https://arxiv.org/abs/2004.01675)), grading every mixed stratum by $d_C^{(\alpha)} + d_H^{(\alpha)}$. Care is needed to separate 3d mirror symmetry from symplectic duality: 3d mirror symmetry gives an isomorphism $\mathcal{M}_C(Q) \cong \mathcal{M}_H(Q^\vee)$ with the **same** unreversed Hasse diagram, whereas symplectic duality between $\mathcal{M}_C(Q)$ and $\mathcal{M}_C(Q^\vee) \cong \mathcal{M}_H(Q)$ reverses the partial order and swaps Kleinian slices with Langlands-dual minimal-orbit slices ($A_k \leftrightarrow a_k$, $B_k \leftrightarrow c_k$, $C_k \leftrightarrow b_k$), as implemented by `.dual_diagram()`. Testing on the non-self-mirror quiver $Q = T_{[2, 1, 1]}^{[1^4]}[\mathrm{SU}(4)]$ and its mirror $Q^\vee = T_{[1^4]}^{[2, 1, 1]}[\mathrm{SU}(4)]$ separates both relations.

```python
import mqtools as mq

q_sub = mq.t_su([2, 1, 1], [1, 1, 1, 1])
q_mir = mq.t_su([1, 1, 1, 1], [2, 1, 1])
hd_cb = mq.hasse_diagram(q_sub).transitive_reduction()
hd_mir_hb = q_mir.hasse_diagram(branch="higgs").transitive_reduction()
hd_sub_hb = q_sub.hasse_diagram(branch="higgs").transitive_reduction()
hd_full = mq.hasse_diagram("(2)-[4]", branch="full")
print(
    "3d mirror CB(Q) ~= HB(Q^v)   :",
    hd_cb.is_isomorphic(hd_mir_hb),
    [d["types"][0] for _, _, d in hd_cb.edges],
)
print(
    "Symplectic dual CB(Q)^v~=HB(Q):",
    hd_cb.dual_diagram().is_isomorphic(hd_sub_hb),
    [d["types"][0] for _, _, d in hd_sub_hb.edges],
)
print(
    f"SQCD (2)-[4] full phase diagram: {len(hd_full)} strata, "
    f"{len(hd_full.edges)} edges"
)
```

```text
3d mirror CB(Q) ~= HB(Q^v)   : True ['A3', 'A1^(1)', 'A1^(1)']
Symplectic dual CB(Q)^v~=HB(Q): True ['A1', 'A1', 'a3']
SQCD (2)-[4] full phase diagram: 6 strata, 6 edges
```

![Unified Hasse Diagram Modes and Symplectic Duality](../assets/images/unified_hasse_modes_and_duality.png)

### 1.5 Discrete Wreathing & Twin-Leg Symmetry Mitosis

Let us now turn to discrete symmetries acting on the legs of $Q_0$. Gauging an automorphism subgroup $\Gamma \subseteq \mathrm{Aut}(Q_0)$ folds the leaf diagram onto $\mathcal{M}_C(Q_0 \rtimes \Gamma)$ ([arXiv:2410.12906](https://arxiv.org/abs/2410.12906); [arXiv:2504.03830](https://arxiv.org/abs/2504.03830)), so `wreathing="S2"` and `"S3"` on $D_4^{(1)}$ fold two or three legs of $\overline{\mathcal{O}}_{\min}(\mathfrak{so}_8)$ and give the chains $A_1 \to b_3$ and $A_1 \to m \to g_2$. By contrast, magnetic quivers engineered on an $\mathrm{ON}^0$-plane such as `[4]-(2)-(2)-[4]` carry twin symmetric tails meeting a shared spine ([arXiv:2601.10826](https://arxiv.org/abs/2601.10826)): isomorphism merging (`mitosis=False`) identifies subtractions on either twin tail (`6` leaves, `6` edges), whereas `mitosis=True` keeps the two leg degenerations distinct so each bifurcated step opens a reconverging diamond (`8` leaves, `11` edges).

```python
import mqtools as mq

d4 = mq.affine_dynkin_quiver("D4")
hd_s2 = mq.hasse_diagram(d4, wreathing="S2")
hd_s3 = mq.hasse_diagram(d4, wreathing="S3")
q_on0 = mq.Quiver("[4]-(2)-(2)-[4]")
hd_nomit = mq.hasse_diagram(q_on0, mitosis=False)
hd_mit = mq.hasse_diagram(q_on0, mitosis=True)
print("D4^(1) S2 slices:", [d["types"][0] for _, _, d in hd_s2.edges])
print("D4^(1) S3 slices:", [d["types"][0] for _, _, d in hd_s3.edges])
print(
    f"[4]-(2)-(2)-[4] mitosis=False: {len(hd_nomit)} leaves, "
    f"{len(hd_nomit.edges)} edges"
)
print(
    f"[4]-(2)-(2)-[4] mitosis=True : {len(hd_mit)} leaves, "
    f"{len(hd_mit.edges)} edges"
)
```

```text
D4^(1) S2 slices: ['A1', 'b3']
D4^(1) S3 slices: ['A1', 'm', 'g2']
[4]-(2)-(2)-[4] mitosis=False: 6 leaves, 6 edges
[4]-(2)-(2)-[4] mitosis=True : 8 leaves, 11 edges
```

> **Scope & Options (`HasseDiagram` & Orbit Matching)**:
>
> - **Auto-detection of Kleinian slices (`include_kleinian`)**: In `HasseDiagram.build(..., include_kleinian=None)`, Kleinian slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ on two nodes ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$) are enabled whenever a quiver of unitary nodes is framed or contains multi-edges of weight $w \ge 3$ (since $w = 2$ is $A_1^{(1)}$). Affine slices with oriented edges are kept whenever unequal root lengths appear.
> - **Slice-labeled orbit matching (`check_poset=True` & `match_slices=True`)**: Whenever distinct orbits share the same dimension in `algebra`, `identify_nilpotent_orbit` tests covering-graph isomorphism with slice labels (`match_slices=True`) against `NilpotentOrbitCatalog.closure_hasse_diagram` in all Cartan types $A$--$G$ before falling back to graph matching without slice labels. An [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) is issued only when `check_poset=False`, when the computed diagram is truncated above $\{0\}$, or when distinct candidates share isomorphic diagrams of closures with the same slice labels (such as $[4, 1, 1]$ and $[3, 3]$ in $\mathfrak{sl}_6$, or $D_{2m}$ spinor pairs).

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

We now construct an RG-flow diagram of FI deformations with [`mq.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) (or [`mq.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram) when setting `unit_ranks`). For $2 \cdot E_6^{(1)}$, this builds a [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) of nine connected good quivers in the infrared (excluding $k\,\mathfrak{g}^{(1)}$ with $k \ge 2$) that preserve $\dim_{\mathbb{H}}\mathcal{M}_H = 1$ over all $20$ transitions, converging onto the unique sink $Q_4 = A_1^{(1)}$.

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
