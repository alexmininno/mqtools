# 12. Quiver Subtractions, Quotients & FI Deformations

Graph-theoretic rank subtractions on a magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$ implement two distinct physical and geometric families of operations that must not be conflated:

- **Class I --- Moduli-Space Stratification & Hyperkähler Quotients of a Fixed Theory** (Sections 2 and 3):
    1. **Kraft--Procesi (KP) Affine Quiver Subtraction** ([`QuiverSubtraction`](../reference/deformations.md#mqtools.QuiverSubtraction), [`mq.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver), [`mq.available_subtractions`](../reference/deformations.md#mqtools.available_subtractions)): Every subtracted subquiver $S$ must be a `"Good"` magnetic quiver whose Coulomb branch $\mathcal{M}_C(S)$ is an elementary conical symplectic slice, namely either an untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$ ($e_i = 0$) or a two-node multi-edge Kleinian surface quiver $\mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($k \ge 3$, $e = k - 2 \ge 1 > 0$, labeled $A_{k-1}$ after $\mathbb{C}^2 / \mathbb{Z}_k$ rather than the finite $A_{k-1}$ Dynkin quiver). Rebalancing the surviving subquiver with a single $\mathfrak{u}(1)$ (or $\mathfrak{usp}(2)$) node (`arXiv:1803.11205`, `arXiv:1908.04245`) stratifies the symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ of a *fixed* theory at fixed Lagrangian parameters, reducing $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ while altering $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ in general.
    2. **Hyperkähler Quotient Subtractions** ([`UnitaryQuotientSubtraction`](../reference/deformations.md#mqtools.UnitaryQuotientSubtraction), [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), [`OrthosymplecticQuotientSubtraction`](../reference/deformations.md#mqtools.OrthosymplecticQuotientSubtraction), [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract), [`mq.available_quotients`](../reference/deformations.md#mqtools.available_quotients)): Subtracts external leg templates (`arXiv:2308.05853`, `arXiv:2409.15419`, `arXiv:2503.19954`, `arXiv:2603.08774`) subject to the diagrammatic External Leg, Junction, and Union Rules to realize the hyperkähler quotient $\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F$ with $\Delta \dim_{\mathbb{H}} \mathcal{M}_C = \dim G_F$.
- **Class II --- Relevant Operator (Mass / FI) Deformations Between Distinct SCFTs** (Section 4):
    3. **Mass / Fayet--Iliopoulos (FI) Deformations** ([`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer), [`mq.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver), [`mq.available_deformations`](../reference/deformations.md#mqtools.available_deformations)): Turns on relevant magnetic FI parameters $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ (dual under 3d mirror symmetry to electric mass or Coulomb-branch deformations) to Higgs part of $\mathcal{M}_H(Q)$ and trigger an RG flow $Q \to Q_{\text{IR}}$ between *distinct* SCFTs while conserving $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$. Supports unitary node-targeted FI rules (`fi_nodes=...`, `arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`) together with combinatorial single-step searches subtracting multiplicity-$m$ finite or affine templates $m \cdot T$ rebalanced with $\mathfrak{u}(m)$.

---

## 1. Connected Subquiver Enumeration

### 1.1 Materializing Connected Induced Subquivers

Every subtraction or deformation starts by locating connected induced subgraphs via [`mq.subquivers`](../reference/deformations.md#mqtools.subquivers). Each [`SubQuiver`](../reference/deformations.md#mqtools.SubQuiver) stores its parent `.node_indices` and exports a standalone [`Quiver`](../reference/quiver.md#mqtools.Quiver) template via `.get_quiver(ranks=...)`.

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

On higher-rank quivers, [`SubQuiverIterator`](../reference/deformations.md#mqtools.SubQuiverIterator) streams connected induced subgraphs without materializing the full subgraph lattice up front, exposing `.count()` and `.get_subquivers_of_size(k)`.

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

Given a parent quiver $Q$ and an embedded untwisted affine Dynkin slice $\mathfrak{g}^{(1)}$ with dual Kac comarks $a_i^\vee$ satisfying $N_i \ge a_i^\vee$ (plus $(N_i - a_i^\vee) \equiv 0 \pmod 2$ on orthosymplectic nodes), Kraft--Procesi subtraction reduces gauge ranks and attaches a single rebalancing node $\mathfrak{g}_{\text{reb}} = \mathfrak{u}(1)$ (or $C_1 \cong \mathfrak{usp}(2)$ on orthosymplectic quivers) according to

$$
N_i' = N_i - a_i^\vee \, , \qquad w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0 \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g}) - 1 \, , \tag{1}
$$

restoring every surviving node's pre-subtraction excess $e_i$ (when all surviving gauge deficits vanish on a non-empty remainder, the isolated zero-deficit rebalancing node is omitted so $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g})$).

### 2.1 Framed & Unframed Unitary Affine Slices

Framed unitary quivers are unframed via Crawley--Boevey's $\mathrm{U}(1)$ rule prior to matching. [`mq.available_subtractions`](../reference/deformations.md#mqtools.available_subtractions) returns a [`SubtractionMatchList`](../reference/deformations.md#mqtools.SubtractionMatchList) of [`SubtractionMatch`](../reference/deformations.md#mqtools.SubtractionMatch) objects whose `.apply()` method executes the subtraction (matching [`mq.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver)), while `.color_maps()`, `.plot()`, and `.to_tikz()` highlight active slice nodes (`"red!65"`), surviving junction neighbors (`"green!50"`), and `"rebalancing"` nodes (`"orange!65"`).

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

[`QuiverSubtraction`](../reference/deformations.md#mqtools.QuiverSubtraction) matches non-simply-laced untwisted affine templates ($B_n^{(1)}, C_n^{(1)}, F_4^{(1)}, G_2^{(1)}$) out of the box, whereas two-node multi-edge Kleinian surface slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($k \ge 3$, $e = k - 2 \ge 1 > 0$, `"Good"` quiver realizing $\mathbb{C}^2 / \mathbb{Z}_k$ with $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$, distinct from the finite $A_{k-1}$ Dynkin quiver) are enabled on demand by passing `include_kleinian=True`.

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
> - **Undecorated single-node rebalancing & zero-deficit pruning**: `QuiverSubtraction` implements standard Cabrera--Hanany single-node rebalancing (`arXiv:1803.11205`, `arXiv:1908.04245`), rejecting `"Bad"` parents and leaves by default (`allow_bad_quivers=False`) and omitting isolated `"Bad"` rebalancing nodes whenever all surviving gauge deficits vanish (`Quiver([])` on complete subtraction, drawn as $\varnothing$ in plots, or e.g., $2 D_4^{(1)} \to D_4^{(1)} \to \varnothing$). It does not yet implement *decorated quiver subtraction* (`arXiv:2202.01218`, `arXiv:2209.15016`, required when identical slices subtracted in sequence from a common junction generate discrete orbifold quotients or non-normal slices) or the convex-polytope *decay and fission* algorithm (`arXiv:2312.05304`, `arXiv:2401.08757`).
> - **Two-node Kleinian $A_{k-1}$ slices (`include_kleinian`)**: In `QuiverSubtraction` and `available_subtractions`, `include_kleinian=False` by default so affine Dynkin queries match only untwisted affine templates unless `include_kleinian=True` is passed. In `HasseDiagram.build`, leaving `include_kleinian=None` enables $A_{k-1}$ slices whenever the input unitary quiver is framed or contains integer multi-edges ($w \ge 3$, since $w = 2$ is already covered by $A_1^{(1)}$), while retaining non-simply-laced slices whenever non-simply-laced bonds are present.

---

## 3. Unitary, Classical & Orthosymplectic Quotient Subtractions (Fixed Theory Quotients)

Still within a fixed parent theory, gauging a flavor subgroup $G_F \subset G_{\text{global}}$ on the Coulomb branch implements a hyperkähler quotient (`arXiv:2308.05853`, `arXiv:2409.15419`, `arXiv:2503.19954`, `arXiv:2603.08774`) satisfying

$$
\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim G_F \, . \tag{2}
$$

### 3.1 Unitary $\mathrm{SU}(n)$ & Classical $\mathrm{SO}/\mathrm{USp}$ Leg Quotients

[`mq.available_quotients`](../reference/deformations.md#mqtools.available_quotients) and [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) dispatch over [`UnitaryQuotientSubtraction`](../reference/deformations.md#mqtools.UnitaryQuotientSubtraction) ($\mathrm{SU}(n)$ external leg chains, where multi-cone unions `ncc > 1` plot as separated non-overlapping components and `return_all=True` unpacks `list[Quiver]`) and [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction) ($\mathrm{USp}(2n)$ junction splitting $\mathfrak{u}(j) \mapsto \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$ with `graph_type == "D"` and $\mathrm{SO}(m)$ oriented double-bond folding with `graph_type == "C"`).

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

On orthosymplectic quivers, [`OrthosymplecticQuotientSubtraction`](../reference/deformations.md#mqtools.OrthosymplecticQuotientSubtraction) (dispatched via [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) or `q.quotient(...)`) subtracts orthosymplectic leg templates (`"SU(2)"`, `"SU(3)"`, `"G2"`, `"SO(7)"`) and rebalances surviving gauge deficits with a $C_1 \cong \mathfrak{usp}(2)$ gauge node while preserving unabsorbed `[SO(...)]` and `[USp(...)]` framing.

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
> - **External Leg, Junction, and Union Rules**: Every quotient engine enforces $\deg_{\text{gauge}}(v_{\text{leaf}}) = 1$ at the boundary anchor (*External Leg Rule*) and $\deg_{\text{gauge}}(v) > 2 \implies \mathrm{rank}(t_v) \le 2$ at any multivalent gauge junction (*Junction Rule*), bundling multiple branch alignments at a shared junction into a disjoint-union [`Quiver`](../reference/quiver.md#mqtools.Quiver) (or returning `list[Quiver]` of individual cones via `return_all=True` or `match.branches()`) representing $\mathcal{M}_C(Q) \sslash G_F = \bigcup_\alpha \mathcal{M}_C(Q_\alpha)$ (*Union Rule*).
> - **Heuristic scope**: These diagrammatic rules are selection criteria tailored to linear-leg and star-shaped quivers to prevent incomplete Higgsing; `mqtools` does not verify by commutative algebra that the F-term moment map forms a complete intersection. Furthermore, in [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), node splitting ($\mathrm{USp}(2n): \mathfrak{u}(j) \to \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$) and incident non-simply-laced lace folding ($\mathrm{SO}(m)$, doubling the junction's root-length bond toward its live neighbors) act on the surviving junction gauge node whose excess drops after leg subtraction, assuming a single junction attachment.

---

## 4. Mass & Fayet--Iliopoulos (FI) Deformations (RG Flows Between Theories)

In contrast to Class I operations on a fixed Coulomb branch, turning on magnetic Fayet--Iliopoulos parameters on an active subset of unitary gauge nodes $\mathcal{A}$ (dual to electric mass or Coulomb-branch deformations) deforms the Lagrangian, Higgses part of the magnetic Higgs branch $\mathcal{M}_H(Q)$, and triggers an RG flow to a *distinct* infrared theory $Q_{\text{IR}}$ satisfying

$$
\sum_{i \in \mathcal{A}} \zeta_i N_i = 0 \, , \qquad N_i' = N_i - m\,t_i \, , \qquad w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m} \in \mathbb{Z}_{\ge 0} \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0 \, . \tag{3}
$$

Unlike Kraft--Procesi slices (which must be `"Good"` affine $\mathfrak{g}^{(1)}$ or multi-edge Kleinian $\mathfrak{u}(1)\stackrel{k}{=}\mathfrak{u}(1)$ quivers), turning on $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ permits subtracting non-good finite quiver templates $m \cdot T$ (such as finite $A_2 = (1)-(1)$, $A_3$, $D_\ell$, or $E_{6,7,8}$) scaled by an integer multiplicity $m \ge 1$ and rebalanced with a $\mathfrak{u}(m)$ gauge node while conserving $\dim_{\mathbb{H}}\mathcal{M}_H$ (`arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`). [`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer) provides two complementary modes:

1. **Mode 1 --- Node-Targeted Unitary FI Rules (`deform_fi`, `deform_quiver(..., fi_nodes=[...])`)**: When passed $\lvert \mathcal{A} \rvert \ge 2$ active unitary node indices (or `{node: zeta}` weights) in `fi_nodes`, `QuiverDeformer.deform_fi` executes the unitary magnetic quiver FI rules:
    - *2-node equal ranks $(m, m)$, adjacent ranks $(m, 2m)$, and general $(N_u, N_v)$*: Subtracts $m \cdot A_\ell$ along a chordless chain of rank $\ge m$, walks along a spine of rank $\ge 2m$ to a fork with two neighbors of rank $\ge m$ to subtract $m \cdot D_\ell$, or invokes the Kac--Tits extremal solver $\ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s})$ for arbitrary $(N_u, N_v)$ and multi-edges.
    - *3-node balanced ($2N_b = N_u + N_w$) and additive ($N_u + N_v = N_w$) rules*: Decomposes the deformation into two sequential $A_3 + D_\ell$ or $A_{\ell_1} + A_{\ell_2}$ subtractions in which the first rebalancing node $\mathfrak{u}(m_1)$ is frozen (`freeze_rebalancing=True`) so the second rebalancing node $\mathfrak{u}(m_2)$ does not attach to it.
    - *4-node trivalent junction ($2N_b = N_a + N_c + N_d$)*: Executes three sequential $A_3$ subtractions through the central junction $b$ with multipliers $m_1 = N_a + N_c - N_b$, $m_2 = N_b - N_a$, and $m_3 = N_b - N_c$, freezing intermediate rebalancing nodes $\mathfrak{u}(m_1)$ and $\mathfrak{u}(m_2)$.
2. **Mode 2 --- Combinatorial Scaled-Template Search (`available_deformations`, `DeformerDiagram`)**: When called without `fi_nodes`, enumerates connected induced subquivers and tests single-step scaled subtractions $m \cdot T$ ($m \ge 1$) of finite Dynkin templates ($A_n \dots G_2$) and---when `include_affine=True` and `fi_only=False`---untwisted affine Dynkin templates ($A_n^{(1)} \dots G_2^{(1)}$), rebalancing with $\mathfrak{u}(m)$ and retaining transitions that conserve $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$ (`check_hb=True`).

### 4.1 Two-Node, Multi-Node Frozen-Rebalancing & Affine Chain FI Flows

Passing `fi_nodes` to [`mq.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver) or `QuiverDeformer.deform_fi(..., reset_flags=False)` distinguishes abelian decoupled singlets (`(1)=3=(1) -> 2 free hypers`) from non-abelian Kac--Tits adjoint loops (`(2)=3=(2) -> (2)@2`), chains frozen-rebalancing 3-node flows along $E_8^{(1)} \to E_7^{(1)} \to E_6^{(1)}$ at conserved $\dim_{\mathbb{H}}\mathcal{M}_H = 1$, executes 4-node junction flows, and exports color-coded TikZ diagrams via tuple keys and `"rebalancing"` role selectors in `node_color`.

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

Calling [`mq.available_deformations`](../reference/deformations.md#mqtools.available_deformations) on the rank-$2$ affine $E_6^{(1)}$ quiver (`k=2`) identifies all `20` admissible single-step scaled finite Dynkin subtractions (`A1`, `A3`, `A5`, `D4`, `D5`, `E6`), each preserving $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$ and exposing `.color_maps()`, `.plot()`, and `.to_tikz()`. Passing `unit_ranks=True` enables unit-rank finite $D_\ell/E_\ell$ templates, while `return_all=True` lists non-isomorphic cyclic FI vacua.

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

> **Heuristics & Diagnostic Warnings (`QuiverDeformer` & `MqtoolsWarning`)**:
>
> - **Single-step search vs. multi-step FI cascades (`unit_ranks`)**: `available_deformations` and `DeformerDiagram` search *single-step* scaled template subtractions $m \cdot T$ (requiring non-`"Bad"` parents and leaves by default unless `allow_bad_quivers=True` / `allow_bad_leaves=True`, supporting `unit_ranks=False | True | "both"` for unit-rank finite $D_\ell/E_\ell$ templates, and enforcing divisibility $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$). Multi-step cascades (adjacent and non-adjacent 3-node and 4-node rules, $\lvert \mathcal{A} \rvert \ge 5$ partition flows, and weighted `{node: zeta}` flows) are executed via `deform_quiver(..., fi_nodes=..., return_all=...)` / `QuiverDeformer.deform_fi`.
> - **General 2-node extremal solver, multi-edge `free_hypers` & full Higgsing**: For any 2-node unitary FI deformation `(u, v)` of arbitrary ranks $(N_u, N_v)$ or finite multi-edge template match, `QuiverDeformer` evaluates $\ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s})$. For $m \ge 2$, $\ell_c$ attaches as adjoint self-loops on $\mathfrak{u}(m)$; for abelian $m = 1$ (or when a parent $\mathfrak{u}(N \ge 2)$ node with adjoint loops shrinks to $\mathfrak{u}(1)$), neutral singlet hypermultiplets are recorded in `q.free_hypers` (`q.interacting_quiver()` strips them, and full abelian Higgsing returns `Quiver([], free_hypers=h)` with `status == "Good"`, drawn as `$\varnothing$ (+h free hypers)` in plots). Both `deform_quiver(..., fi_nodes=..., return_all=True)` and `quotient_subtract(..., return_all=True)` return `list[Quiver]` of individual cones instead of disjoint-union packing. Orthosymplectic FI deformations are not yet supported.
> - **Non-divisible rebalancing excess warning**: Every automated search (`available_deformations`) and `deform_fi` cascade requires $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$ (including the $N \ge 2 \to N = 1$ adjoint self-loop excess shift and non-simply-laced long-root charges $(w, 1, k_i)$). Calling `QuiverDeformer.apply_subtraction` with an explicit mapping and `strict_divisibility=False` emits an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) on non-divisible remainders (and passing a classical quotient group string such as `"SU(2)"` to `deform()` emits an `MqtoolsWarning` pointing to `quotient()`).
> - **Search-complexity cutoffs & truncation warnings**: To keep interactive explorations responsive on cycle-rich or high-rank quivers, `QuiverDeformer` bounds chordless spine enumeration at `max_paths = 64`, 2-node extremal branch-and-bound expansions at `max_visits = 60_000`, and memoized `(WL_hash, active_zeta)` cascade states at `max_states = 256`, emitting an `MqtoolsWarning` whenever any limit truncates the search space; automatic $\pm 1$ subset-partition searches on sequence `fi_nodes` inputs are capped at $\lvert \mathcal{A} \rvert \le 10$ ($2^{\lvert \mathcal{A} \rvert - 1} \le 512$ subsets), raising `ValueError` for $\lvert \mathcal{A} \rvert > 10$ unless an explicit `{node: zeta}` dictionary is provided.
> - **Combinatorial Higgs branch dimension filter (`check_hb=True`, `dim_hb`)**: Conservation of $\dim_{\mathbb{H}}\mathcal{M}_H$ is checked via the full-Higgsing formula `dim_hb` ($n_H - n_V + \delta_{\text{decouple}} + h_{\text{free}}$), which is a fast combinatorial filter rather than an algebraic verification of complete Higgsing. When `dim_hb` is evaluated on an unframed subquiver with $n_H - n_V < 0$, it returns `None` and emits an `MqtoolsWarning` (muted during automated diagram builds, or via `warn=False` and [`mq.mute_warnings()`](../reference/core.md#mqtools.mute_warnings)).
