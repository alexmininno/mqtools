# 12. Quiver Subtractions, Quotients & FI Deformations

In this guide, we study rank-subtraction operations on a magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$. Graph-theoretic subtractions correspond to two distinct physical and geometric mechanisms that should be kept separate:

- **Class I: Moduli-Space Stratification and Hyperkähler Quotients of a Fixed Theory** (Sections 2 and 3):
    1. **Kraft--Procesi (KP) Affine Quiver Subtraction** ([`QuiverSubtraction`](../reference/deformations.md#mqtools.QuiverSubtraction), [`mq.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver), [`mq.available_subtractions`](../reference/deformations.md#mqtools.available_subtractions)): Every subtracted subquiver $S$ is a good magnetic quiver whose Coulomb branch $\mathcal{M}_C(S)$ is an elementary conical symplectic slice. More precisely, $S$ is either an untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$ ($e_i = 0$) or a multi-edge Kleinian quiver $\mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ with $k \ge 3$ and $e = k - 2 \ge 1$, labeled $A_{k-1}$ after $\mathbb{C}^2 / \mathbb{Z}_k$. Rebalancing the remainder with a single $\mathfrak{u}(1)$ or $\mathfrak{usp}(2)$ node (arXiv:1803.11205, arXiv:1908.04245) stratifies the symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ of a *fixed* theory. This lowers $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ while changing $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ in general.
    2. **Hyperkähler Quotient Subtractions** ([`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract), [`mq.available_quotients`](../reference/deformations.md#mqtools.available_quotients), [`UnitaryQuotientSubtraction`](../reference/deformations.md#mqtools.UnitaryQuotientSubtraction), [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), [`OrthosymplecticQuotientSubtraction`](../reference/deformations.md#mqtools.OrthosymplecticQuotientSubtraction)): These routines subtract external leg templates (arXiv:2308.05853, arXiv:2409.15419, arXiv:2503.19954, arXiv:2603.08774) subject to the External Leg, Junction, and Union Rules. They realize the hyperkähler quotient $\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F$ and reduce the Coulomb branch dimension by $\Delta \dim_{\mathbb{H}} \mathcal{M}_C = \dim G_F$.
- **Class II: Relevant Mass and FI Deformations Between Distinct SCFTs** (Section 4):
    3. **Mass and Fayet--Iliopoulos (FI) Deformations** ([`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer), [`mq.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver), [`mq.available_deformations`](../reference/deformations.md#mqtools.available_deformations)): Turning on magnetic FI parameters $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ is dual under 3d mirror symmetry to electric mass or Coulomb-branch deformations. It partially Higgses $\mathcal{M}_H(Q)$ and triggers an RG flow $Q \to Q_{\text{IR}}$ between *distinct* SCFTs with $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$. Both node-targeted unitary FI rules (arXiv:2110.02872, arXiv:2302.03698, arXiv:2411.03425) and single-step scaled template subtractions $m \cdot T$ rebalanced with $\mathfrak{u}(m)$ are supported.

---

## 1. Connected Subquiver Enumeration

### 1.1 Materializing Connected Induced Subquivers

Let us start by enumerating connected induced subquivers of a quiver with [`mq.subquivers`](../reference/deformations.md#mqtools.subquivers). Each returned [`SubQuiver`](../reference/deformations.md#mqtools.SubQuiver) records its parent `.node_indices` and builds an independent [`Quiver`](../reference/quiver.md#mqtools.Quiver) template from `.get_quiver(ranks=...)`.

```python
import mqtools as mq

q = mq.Quiver("U(1)-U(2)-U(3)-[U(4)]")
sqs = mq.subquivers(q, min_nodes=2, max_nodes=3)
print("Connected subquivers (2..3 nodes):", len(sqs))
for sq in sqs[:3]:
    t_str = str(sq.get_quiver(ranks=1)).splitlines()[0]
    print(f"  nodes={sq.node_indices} -> template={t_str}")
```

```text
Connected subquivers (2..3 nodes): 5
  nodes=[0, 1] -> template=(1) - (1)
  nodes=[1, 2] -> template=(1) - (1)
  nodes=[2, 3] -> template=(1) - [U(1)]
```

### 1.2 Lazy Streaming & Fixed-Size Subgraphs (`SubQuiverIterator`)

On larger quivers, [`SubQuiverIterator`](../reference/deformations.md#mqtools.SubQuiverIterator) generates connected induced subquivers one at a time without storing the entire list in memory. It also provides `.count()` and `.get_subquivers_of_size(k)` to inspect subquivers of fixed order.

```python
import mqtools as mq

q_d4 = mq.affine_dynkin_quiver("D4")
it = mq.SubQuiverIterator(q_d4, min_nodes=2, max_nodes=4)
sq_4 = it.get_subquivers_of_size(4)
print(f"D4^(1) connected subquivers (2..4 nodes): {it.count()}")
print("4-node subquiver node sets:", [s.node_indices for s in sq_4])
```

```text
D4^(1) connected subquivers (2..4 nodes): 14
4-node subquiver node sets: [[0, 1, 2, 3], [0, 1, 2, 4], [0, 2, 3, 4], [1, 2, 3, 4]]
```

---

## 2. Kraft--Procesi Affine Quiver Subtraction (Fixed Theory Stratification)

Let us consider a parent quiver $Q$ containing an untwisted affine Dynkin subquiver $\mathfrak{g}^{(1)}$ whose dual Kac comarks $a_i^\vee$ satisfy $N_i \ge a_i^\vee$ (together with $(N_i - a_i^\vee) \equiv 0 \pmod 2$ on orthosymplectic nodes). Subtracting $\mathfrak{g}^{(1)}$ reduces the gauge ranks and attaches a single rebalancing node $\mathfrak{g}_{\text{reb}} = \mathfrak{u}(1)$ (or $C_1 \cong \mathfrak{usp}(2)$ on orthosymplectic quivers) according to

$$
N_i' = N_i - a_i^\vee \, , \qquad w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0 \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g}) - 1 \, , \tag{1}
$$

which restores the pre-subtraction balance excess $e_i$ on every surviving node. When $e_i(Q) = e_i(Q \setminus \mathfrak{g}^{(1)})$ on all surviving nodes of a non-empty remainder, the isolated rebalancing node has zero incident edges and is omitted, giving $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g})$.

### 2.1 Framed & Unframed Unitary Affine Slices

Before matching slices on a framed unitary quiver, `mqtools` unframes the flavor nodes using Crawley--Boevey's $\mathrm{U}(1)$ rule. The function [`mq.available_subtractions`](../reference/deformations.md#mqtools.available_subtractions) returns a [`SubtractionMatchList`](../reference/deformations.md#mqtools.SubtractionMatchList) of [`SubtractionMatch`](../reference/deformations.md#mqtools.SubtractionMatch) objects, each of which applies the subtraction through `.apply()` (matching [`mq.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver)).

For visualization and LaTeX output, `.color_maps()`, `.plot()`, and `.to_tikz()` highlight the subtracted slice nodes, the surviving junction neighbors, and the `"rebalancing"` node in distinct colors.

```python
import mqtools as mq

framed_a2 = mq.Quiver("(1)-(2)([1])-(2)([1])-(1)")
subs = mq.available_subtractions(framed_a2)
m = subs[0]
q_after = m.apply()
p_col, r_col = m.color_maps()
p_tikz, r_tikz = m.to_tikz(which="both")
print(
    f"Framed parent (status={framed_a2.status}, CB={framed_a2.dim_cb}) "
    f"slices: {subs.transitions}"
)
print(
    f"  slice={m.transition}, delta_cb={m.delta_cb}, "
    f"daughter_cb={q_after.dim_cb}, colors={(p_col, r_col)}"
)
e6_aff = mq.affine_dynkin_quiver("E6")
e6_subs = e6_aff.available_subtractions()
print(
    f"Unframed E6^(1) -> {e6_subs.transitions}, delta_cb={e6_subs[0].delta_cb}, "
    f"tikz_pair={('tikzpicture' in p_tikz and 'orange!65' in r_tikz)}"
)
```

```text
Framed parent (status=Good, CB=6) slices: ['A2^(1)']
  slice=A2^(1), delta_cb=2, daughter_cb=4, colors=({(1, 2, 4): 'red!65', (0, 3): 'green!50'}, {'rebalancing': 'orange!65'})
Unframed E6^(1) -> ['E6^(1)'], delta_cb=11, tikz_pair=True
```

![Kraft--Procesi A2^(1) Quiver Subtraction and E6^(1) Quotient](../assets/images/quiver_subtraction_and_quotients.png)

### 2.2 Non-Simply-Laced & Kleinian $A_{k-1}$ Slices

The class [`QuiverSubtraction`](../reference/deformations.md#mqtools.QuiverSubtraction) matches non-simply-laced untwisted affine slices ($B_n^{(1)}, C_n^{(1)}, F_4^{(1)}, G_2^{(1)}$) without extra options. By contrast, two-node multi-edge Kleinian surface slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($k \ge 3$, $e = k - 2 \ge 1$, realizing $\mathbb{C}^2 / \mathbb{Z}_k$ with $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$) are enabled when needed by setting `include_kleinian=True`.

```python
import mqtools as mq

f4_aff = mq.affine_dynkin_quiver("F4")
g2_aff = mq.affine_dynkin_quiver("G2")
tsu3 = mq.t_su(3)
print(
    f"Non-simply-laced KP: F4 -> {f4_aff.available_subtractions().transitions}, "
    f"G2 -> {g2_aff.available_subtractions().transitions}"
)
print(
    "T[SU(3)] include_kleinian=False:",
    mq.available_subtractions(tsu3, include_kleinian=False).transitions,
)
print(
    "T[SU(3)] include_kleinian=True :",
    mq.available_subtractions(tsu3, include_kleinian=True).transitions,
)
```

```text
Non-simply-laced KP: F4 -> ['F4^(1)'], G2 -> ['G2^(1)']
T[SU(3)] include_kleinian=False: []
T[SU(3)] include_kleinian=True : ['A2']
```

> **Scope, Heuristics & Missing Features (`QuiverSubtraction`)**:
>
> - **Undecorated single-node rebalancing & zero-excess pruning**: `QuiverSubtraction` implements Cabrera--Hanany single-node rebalancing (arXiv:1803.11205, arXiv:1908.04245) and rejects bad parent and daughter quivers unless `allow_bad_quivers=True` is set. Whenever all surviving excess differences vanish, it omits the isolated rebalancing node; complete subtraction therefore gives `Quiver([])` (drawn as $\varnothing$, as in $2 D_4^{(1)} \to D_4^{(1)} \to \varnothing$). Neither *decorated quiver subtraction* (arXiv:2202.01218, arXiv:2209.15016), required when repeated subtractions at a common junction generate discrete orbifolds or non-normal slices, nor the *decay and fission* algorithm (arXiv:2312.05304, arXiv:2401.08757) is implemented yet.
> - **Two-node Kleinian $A_{k-1}$ slices (`include_kleinian`)**: In `QuiverSubtraction` and `available_subtractions`, `include_kleinian` is `False` unless requested, so affine Dynkin queries match only untwisted affine templates. In `HasseDiagram.build`, leaving `include_kleinian=None` enables $A_{k-1}$ slices whenever the unitary quiver is framed or contains multi-edges of weight $w \ge 3$ (since $w = 2$ is already $A_1^{(1)}$). Non-simply-laced affine slices are likewise kept whenever non-simply-laced bonds appear.

---

## 3. Unitary, Classical & Orthosymplectic Quotient Subtractions (Fixed Theory Quotients)

Within a fixed parent theory, gauging a flavor subgroup $G_F \subset G_{\text{global}}$ on the Coulomb branch performs a hyperkähler quotient (arXiv:2308.05853, arXiv:2409.15419, arXiv:2503.19954, arXiv:2603.08774) given by

$$
\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim G_F \, . \tag{2}
$$

### 3.1 Unitary $\mathrm{SU}(n)$ & Classical $\mathrm{SO}/\mathrm{USp}$ Leg Quotients

The entry points [`mq.available_quotients`](../reference/deformations.md#mqtools.available_quotients) and [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) select the quotient routine matching the quiver and target group. For $\mathrm{SU}(n)$ leg chains, [`UnitaryQuotientSubtraction`](../reference/deformations.md#mqtools.UnitaryQuotientSubtraction) subtracts external legs; multi-cone unions (`ncc > 1`) are drawn as separated components, and setting `return_all=True` returns the list of individual cone quivers.

For classical groups on unitary quivers, [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction) implements both $\mathrm{USp}(2n)$ junction splitting $\mathfrak{u}(j) \mapsto \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$ (`graph_type == "D"`) and $\mathrm{SO}(m)$ oriented double-bond folding (`graph_type == "C"`).

```python
import mqtools as mq

d4_aff = mq.affine_dynkin_quiver("D4")
d4_quots = mq.available_quotients(d4_aff, rank_limit=3)
cones = mq.quotient_subtract(d4_aff, "SU(2)", return_all=True)
e8_aff = mq.affine_dynkin_quiver("E8")
e8_su4_m = e8_aff.available_quotients(rank_limit=5)["SU(4)"]
e8_usp4 = mq.quotient_subtract(e8_aff, "USp(4)")
e6_so3 = mq.quotient_subtract(mq.affine_dynkin_quiver("E6"), "SO(3)")
print(
    f"D4^(1) quotients: {d4_quots.transitions} -> {len(cones)} cones on SU(2) union"
)
print(f"E8^(1) /// SU(4) color_maps: {e8_su4_m.color_maps()}")
print(
    f"E8^(1) /// USp(4): CB {e8_aff.dim_cb} -> {e8_usp4.dim_cb} "
    f"(type={e8_usp4.graph_type}) | E6^(1) /// SO(3): CB -> {e6_so3.dim_cb} "
    f"(type={e6_so3.graph_type})"
)
```

```text
D4^(1) quotients: ['SU(2)', 'SU(2)', 'SU(2)', 'SU(2)'] -> 3 cones on SU(2) union
E8^(1) /// SU(4) color_maps: ({(0, 1, 2, 3, 4, 5, 6, 8): 'red!65', 7: 'green!50'}, {'rebalancing': 'orange!65'})
E8^(1) /// USp(4): CB 29 -> 19 (type=D) | E6^(1) /// SO(3): CB -> 8 (type=C)
```

### 3.2 Orthosymplectic Quotient Templates

On orthosymplectic quivers, [`OrthosymplecticQuotientSubtraction`](../reference/deformations.md#mqtools.OrthosymplecticQuotientSubtraction) (invoked through [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) or `q.quotient(...)`) subtracts orthosymplectic leg templates for $\mathrm{SU}(2)$, $\mathrm{SU}(3)$, $G_2$, and $\mathrm{SO}(7)$. Any drop in balance excess on the surviving gauge nodes is rebalanced with a $C_1 \cong \mathfrak{usp}(2)$ gauge node, while unabsorbed orthogonal and symplectic flavor nodes are preserved.

```python
import mqtools as mq

t_so8 = mq.t_so_even(8)
os_quots = mq.available_quotients(t_so8, rank_limit=3)
t_so8_su2 = mq.quotient_subtract(t_so8, "SU(2)")
print("Framed T[SO(8)] quotients:", os_quots.transitions)
print(
    f"T[SO(8)] /// SU(2): dim_CB {t_so8.dim_cb} -> {t_so8_su2.dim_cb} "
    f"(delta={t_so8.dim_cb - t_so8_su2.dim_cb})"
)
```

```text
Framed T[SO(8)] quotients: ['SU(2)']
T[SO(8)] /// SU(2): dim_CB 12 -> 9 (delta=3)
```

![Unitary Multi-Cone, Classical USp/SO, and Orthosymplectic Quotient Subtractions](../assets/images/classical_and_os_quotients.png)

> **Diagrammatic Rules & Heuristics (`BaseQuotientSubtraction`)**:
>
> - **External Leg, Junction, and Union Rules**: Every quotient class requires $\deg_{\text{gauge}}(v_{\text{leaf}}) = 1$ at the boundary leaf (*External Leg Rule*) and $\deg_{\text{gauge}}(v) > 2 \implies \mathrm{rank}(t_v) \le 2$ at any multivalent gauge junction (*Junction Rule*). When multiple leg alignments share a junction, they are combined into a disjoint-union [`Quiver`](../reference/quiver.md#mqtools.Quiver) representing $\mathcal{M}_C(Q) \sslash G_F = \bigcup_\alpha \mathcal{M}_C(Q_\alpha)$ (*Union Rule*), or returned as individual cones with `return_all=True` or `match.branches()`.
> - **Heuristic scope**: These diagrammatic conditions are tailored to linear-leg and star-shaped quivers in order to avoid incomplete Higgsing; `mqtools` does not check by commutative algebra that the F-term moment map defines a complete intersection. Moreover, in [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), both $\mathrm{USp}(2n)$ node splitting ($\mathfrak{u}(j) \to \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$) and $\mathrm{SO}(m)$ bond doubling act on a single surviving junction node whose excess decreases after leg subtraction.

---

## 4. Mass & Fayet--Iliopoulos (FI) Deformations (RG Flows Between Theories)

Unlike Class I operations on a fixed Coulomb branch, turning on magnetic Fayet--Iliopoulos parameters on a subset $\mathcal{A}$ of unitary gauge nodes (dual to electric mass or Coulomb-branch deformations) deforms the Lagrangian and partially Higgses $\mathcal{M}_H(Q)$. This triggers an RG flow to a *distinct* infrared theory $Q_{\text{IR}}$ satisfying

$$
\sum_{i \in \mathcal{A}} \zeta_i N_i = 0 \, , \qquad N_i' = N_i - m\,t_i \, , \qquad w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m} \in \mathbb{Z}_{\ge 0} \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0 \, . \tag{3}
$$

Whereas Kraft--Procesi slices must be good affine $\mathfrak{g}^{(1)}$ or multi-edge Kleinian $\mathfrak{u}(1)\stackrel{k}{=}\mathfrak{u}(1)$ quivers, the condition $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ allows us to subtract non-good finite quiver templates $m \cdot T$ (such as finite $A_2 = (1)-(1)$, $A_3$, $D_\ell$, or $E_{6,7,8}$) with multiplicity $m \ge 1$. Rebalancing with a $\mathfrak{u}(m)$ gauge node preserves $\dim_{\mathbb{H}}\mathcal{M}_H$ along the flow (arXiv:2110.02872, arXiv:2302.03698, arXiv:2411.03425). The class [`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer) supports two modes:

1. **Mode 1: Node-Targeted Unitary FI Rules (`deform_fi` and `deform_quiver`)**: Given $\lvert \mathcal{A} \rvert \ge 2$ active unitary node indices (or `{node: zeta}` weights) in `fi_nodes`, `QuiverDeformer.deform_fi` applies the unitary magnetic quiver FI rules:
    - *Two-node rules for $(m, m)$, $(m, 2m)$, and general $(N_u, N_v)$*: Subtracts $m \cdot A_\ell$ along a chordless chain of rank $\ge m$, follows a spine of rank $\ge 2m$ to a fork with two neighbors of rank $\ge m$ to subtract $m \cdot D_\ell$, or solves the Kac--Tits relation $\ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s})$ for general $(N_u, N_v)$ and multi-edges.
    - *Three-node balanced ($2N_b = N_u + N_w$) and additive ($N_u + N_v = N_w$) rules*: Splits the flow into two sequential $A_3 + D_\ell$ or $A_{\ell_1} + A_{\ell_2}$ subtractions. Here the first rebalancing node $\mathfrak{u}(m_1)$ is frozen (`freeze_rebalancing=True`) so that the second node $\mathfrak{u}(m_2)$ does not attach to it.
    - *Four-node trivalent junction ($2N_b = N_a + N_c + N_d$)*: Performs three sequential $A_3$ subtractions through the central junction $b$ with multiplicities $m_1 = N_a + N_c - N_b$, $m_2 = N_b - N_a$, and $m_3 = N_b - N_c$, freezing both $\mathfrak{u}(m_1)$ and $\mathfrak{u}(m_2)$.
2. **Mode 2: Combinatorial Scaled-Template Search (`available_deformations` and `DeformerDiagram`)**: Without `fi_nodes`, `mqtools` scans connected induced subquivers for single-step subtractions $m \cdot T$ ($m \ge 1$) of finite Dynkin templates ($A_n \dots G_2$), and also untwisted affine templates ($A_n^{(1)} \dots G_2^{(1)}$) when `include_affine=True` and `fi_only=False`. Each candidate is rebalanced with $\mathfrak{u}(m)$, keeping only transitions that preserve $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$ (`check_hb=True`).

### 4.1 Two-Node, Multi-Node Frozen-Rebalancing & Affine Chain FI Flows

Passing `fi_nodes` to [`mq.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver) or `QuiverDeformer.deform_fi(..., reset_flags=False)` separates abelian decoupled singlets on `(1)=3=(1)` from non-abelian Kac--Tits adjoint loops on `(2)=3=(2)`. Using frozen rebalancing nodes, we can also chain three-node flows along $E_8^{(1)} \to E_7^{(1)} \to E_6^{(1)}$ at fixed $\dim_{\mathbb{H}}\mathcal{M}_H = 1$, run four-node junction deformations, and color-code the resulting TikZ diagrams through `node_color`.

```python
import mqtools as mq

klein_ab = mq.Quiver("(1)=3=(1)").deform(fi_nodes=[0, 1])
klein_nab = mq.Quiver("(2)=3=(2)").deform(fi_nodes=[0, 1])
e8_aff = mq.affine_dynkin_quiver("E8")
e6_aff = mq.affine_dynkin_quiver("E6")
e7_step = mq.QuiverDeformer(e8_aff).deform_fi([0, 7, 2], reset_flags=False)
e6_step = mq.QuiverDeformer(e7_step.reset_rebalancing()).deform_fi(
    [0, 1, 7], reset_flags=False
)
tikz_fi = e7_step.to_tikz(
    node_color={(0, 1, 7): "red!65", "rebalancing": "orange!65"}
)
q_fig4 = mq.star_quiver([[1] * 8, [4, 4], [3, 3, 2]])
q_ir4 = q_fig4.deform(fi_nodes=[0, 7, 8, 10])
print(
    f"2-node (1)=3=(1) -> free_hypers={klein_ab.free_hypers} | "
    f"(2)=3=(2) -> {str(klein_nab).splitlines()[0]}"
)
print(
    f"3-node chain E8^(1) -> E7^(1) -> E6^(1): CB {e8_aff.dim_cb} -> "
    f"{e7_step.dim_cb} -> {e6_step.dim_cb} (HB={e6_step.dim_hb}, "
    f"iso_E6={e6_step.is_isomorphic(e6_aff, include_rebalancing=False)})"
)
print(
    f"4-node junction CB: {q_fig4.dim_cb} -> {q_ir4.dim_cb} (HB={q_ir4.dim_hb}) "
    f"| colored TikZ={('red!65' in tikz_fi and 'orange!65' in tikz_fi)}"
)
```

```text
2-node (1)=3=(1) -> free_hypers=2 | (2)=3=(2) -> (2)@2
3-node chain E8^(1) -> E7^(1) -> E6^(1): CB 29 -> 17 -> 11 (HB=1, iso_E6=True)
4-node junction CB: 46 -> 30 (HB=2) | colored TikZ=True
```

![Multi-Node Frozen-Rebalancing Affine FI Cascade and Non-Abelian Multi-Edge FI Flow](../assets/images/fi_deformations_and_cascade.png)

### 4.2 Combinatorial Scaled-Template Search (`available_deformations`)

On the rank-$2$ affine $E_6^{(1)}$ quiver (`k=2`), [`mq.available_deformations`](../reference/deformations.md#mqtools.available_deformations) finds all $20$ single-step scaled finite Dynkin subtractions ($A_1, A_3, A_5, D_4, D_5, E_6$) that preserve $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$, each providing `.color_maps()`, `.plot()`, and `.to_tikz()`. Setting `unit_ranks=True` includes unit-rank finite $D_\ell$ and $E_\ell$ templates, while `return_all=True` lists non-isomorphic cyclic FI vacua.

```python
import mqtools as mq

e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
defs = mq.available_deformations(e6_k2)
d5_m = defs["D5"]
d4_unit = mq.affine_dynkin_quiver("D4").deform("D4", unit_ranks=True)
a4_vacua = mq.affine_dynkin_quiver("A4", k=2).deform(
    fi_nodes=[0, 2], return_all=True
)
print(
    f"Rank-2 E6^(1) matches: {len(defs)} over templates "
    f"{sorted(set(defs.transitions))}"
)
print(f"  D5 match: {d5_m.summary()} | color_maps={d5_m.color_maps()}")
print(
    f"  D4^(1) unit_ranks=True CB={d4_unit.dim_cb} | "
    f"2*A4^(1) [0, 2] vacua CB={[v.dim_cb for v in a4_vacua]}"
)
```

```text
Rank-2 E6^(1) matches: 20 over templates ['A1', 'A3', 'A5', 'D4', 'D5', 'E6']
  D5 match: D5 (x2) [deform] on nodes [0, 1, 2, 3, 5]: dim_cb 23 -> 11, dim_hb 1 -> 1 | color_maps=({(0, 1, 2, 3, 5): 'red!65', (4, 6): 'green!50'}, {'rebalancing': 'orange!65'})
  D4^(1) unit_ranks=True CB=2 | 2*A4^(1) [0, 2] vacua CB=[5, 3]
```

> **Heuristics & Consistency Warnings (`QuiverDeformer` & `MqtoolsWarning`)**:
>
> - **Single-step search vs. multi-step FI cascades (`unit_ranks`)**: Both `available_deformations` and `DeformerDiagram` test *single-step* scaled template subtractions $m \cdot T$, rejecting bad parents and leaves unless `allow_bad_quivers=True` or `allow_bad_leaves=True` is passed. They accept `unit_ranks` (`False`, `True`, or `"both"`) for unit-rank finite $D_\ell/E_\ell$ templates and require $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$. Multi-step flows (three- and four-node rules, $\lvert \mathcal{A} \rvert \ge 5$ partition flows, and `{node: zeta}` assignments) are instead run with `deform_quiver` or `QuiverDeformer.deform_fi`.
> - **General two-node solver, multi-edge `free_hypers` & full Higgsing**: For a two-node unitary FI deformation `(u, v)` of arbitrary ranks $(N_u, N_v)$ or a finite multi-edge match, `QuiverDeformer` computes $\ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s})$. When $m \ge 2$, $\ell_c$ gives adjoint self-loops on $\mathfrak{u}(m)$. For $m = 1$ (or when a parent $\mathfrak{u}(N \ge 2)$ node with adjoint loops reduces to $\mathfrak{u}(1)$), neutral singlets are stored in `q.free_hypers` and stripped by `q.interacting_quiver()`, while full abelian Higgsing gives `Quiver([], free_hypers=h)`. Passing `return_all=True` returns a list of individual cone quivers; orthosymplectic FI deformations are not yet implemented.
> - **Non-divisible rebalancing excess warning**: Automated searches and `deform_fi` cascades enforce $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$, including the $N \ge 2 \to N = 1$ adjoint-loop shift and non-simply-laced charges $(w, 1, k_i)$. If `QuiverDeformer.apply_subtraction` is run with an explicit node map and `strict_divisibility=False`, it issues an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) on non-divisible remainders. Passing a classical quotient group such as `"SU(2)"` to `deform()` likewise issues a warning pointing to `quotient()`.
> - **Search-complexity bounds & truncation warnings**: On cycle-rich or high-rank quivers, `QuiverDeformer` caps chordless spine enumeration at `max_paths = 64`, two-node branch-and-bound searches at `max_visits = 60_000`, and memoized cascade states at `max_states = 256`. Whenever a bound truncates the search, it issues an `MqtoolsWarning`. Subset-partition searches on sequence `fi_nodes` inputs are restricted to $\lvert \mathcal{A} \rvert \le 10$ ($2^{\lvert \mathcal{A} \rvert - 1} \le 512$ subsets) and raise `ValueError` for $\lvert \mathcal{A} \rvert > 10$ unless a `{node: zeta}` dictionary is given.
> - **Combinatorial Higgs branch dimension filter (`check_hb=True`)**: Conservation of $\dim_{\mathbb{H}}\mathcal{M}_H$ is tested with the complete-Higgsing formula `dim_hb` ($n_H - n_V + \delta_{\text{decouple}} + h_{\text{free}}$). This acts as a combinatorial filter rather than a commutative-algebra check of complete Higgsing. On an unframed subquiver with $n_H - n_V < 0$, `dim_hb` returns `None` and issues an `MqtoolsWarning`, which can be silenced with `warn=False` or [`mq.mute_warnings()`](../reference/core.md#mqtools.mute_warnings).
