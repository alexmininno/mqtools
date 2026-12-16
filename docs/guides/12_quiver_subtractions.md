# 12. Quiver Subtractions, Quotients & FI Deformations

We study rank-subtraction operations on a magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$ in `mqtools`. Although all three algorithms reduce gauge ranks on induced subgraphs and reattach a rebalancing node, they describe two physical operations that must not be conflated:

- **Class I: Moduli-Space Stratification and Hyperkähler Quotients of a Fixed Theory** (Sections 2 and 3):
    1. **Kraft--Procesi (KP) Affine Quiver Subtraction** ([`QuiverSubtraction`](../reference/deformations.md#mqtools.QuiverSubtraction), [`mq.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver), [`mq.available_subtractions`](../reference/deformations.md#mqtools.available_subtractions)): Every subtracted subquiver $S$ is a good magnetic quiver whose Coulomb branch $\mathcal{M}_C(S)$ is an elementary conical symplectic slice, namely an untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$ ($e_i = 0$) or a two-node Kleinian quiver $\mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ with $k \ge 3$ ($e = k - 2 \ge 1$, labeled $A_{k-1}$ after $\mathbb{C}^2 / \mathbb{Z}_k$). Rebalancing the remainder with a single $\mathfrak{u}(1)$ (`arXiv:1803.11205`, `arXiv:1908.04245`) or $\mathfrak{usp}(2)$ node (`arXiv:2409.15419`) stratifies the symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ of one *fixed* theory, lowering $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ while shifting $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ in general.
    2. **Hyperkähler Quotient Subtractions** ([`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract), [`mq.available_quotients`](../reference/deformations.md#mqtools.available_quotients), [`UnitaryQuotientSubtraction`](../reference/deformations.md#mqtools.UnitaryQuotientSubtraction), [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), [`OrthosymplecticQuotientSubtraction`](../reference/deformations.md#mqtools.OrthosymplecticQuotientSubtraction)): Subtracting external leg templates (`arXiv:2308.05853`, `arXiv:2409.15419`, `arXiv:2503.19954`, `arXiv:2603.08774`) subject to the External Leg and Junction Rules (together with the multi-cone Union Rule) gauges a flavor subgroup $G_F$ on the Coulomb branch, realizing $\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F$ with $\Delta \dim_{\mathbb{H}} \mathcal{M}_C = \dim G_F$.
- **Class II: Relevant Mass and FI Deformations Between Distinct SCFTs** (Section 4):
    3. **Mass and Fayet--Iliopoulos (FI) Deformations** ([`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer), [`mq.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver), [`mq.available_deformations`](../reference/deformations.md#mqtools.available_deformations)): Activating magnetic FI parameters satisfying $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ is 3d-mirror to turning on electric mass or Coulomb-branch operators. Because this deformation partially Higgses $\mathcal{M}_H(Q)$, it drives an RG flow $Q \to Q_{\text{IR}}$ between *distinct* SCFTs while preserving $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$, either through node-targeted unitary FI rules (`arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`) or through single-step scaled template subtractions $m \cdot T$ rebalanced with $\mathfrak{u}(m)$.

---

## 1. Connected Subquiver Enumeration

### 1.1 Materializing Connected Induced Subquivers

Let us begin by listing connected subquivers induced on vertex subsets with [`mq.subquivers`](../reference/deformations.md#mqtools.subquivers). Each returned [`SubQuiver`](../reference/deformations.md#mqtools.SubQuiver) stores its parent `.node_indices` and constructs a standalone [`Quiver`](../reference/quiver.md#mqtools.Quiver) template from `.get_quiver(...)`.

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

Materializing all connected subquivers at once grows fast on high-rank quivers. The iterator [`SubQuiverIterator`](../reference/deformations.md#mqtools.SubQuiverIterator) generates induced subquivers lazily one by one without storing the full list in memory, while `.count()` and `.get_subquivers_of_size(k)` count or extract subquivers of a chosen order $k$. Let us inspect the four-node subquivers of $D_4^{(1)}$.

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

Suppose a good parent quiver $Q$ contains an affine subquiver $\mathfrak{g}^{(1)}$ of untwisted type whose Kac comarks $a_i^\vee$ satisfy $N_i \ge a_i^\vee$ (together with $(N_i - a_i^\vee) \equiv 0 \pmod 2$ on orthosymplectic slots). Subtracting $\mathfrak{g}^{(1)}$ lowers the node ranks and attaches a single rebalancing node $\mathfrak{g}_{\text{reb}} = \mathfrak{u}(1)$ (or $C_1 \cong \mathfrak{usp}(2)$ in the orthosymplectic case) with edge weights

$$
N_i' = N_i - a_i^\vee \, , \qquad w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0 \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g}) - 1 \, , \tag{1}
$$

so that every surviving gauge node recovers its pre-subtraction balance excess $e_i$. Notice what happens when $e_i(Q) = e_i(Q \setminus \mathfrak{g}^{(1)})$ on every surviving node of a non-empty remainder. In that case, the rebalancing node has zero incident edges and is omitted, increasing the drop in $\dim_{\mathbb{H}}\mathcal{M}_C$ to $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g})$.

### 2.1 Framed & Unframed Unitary Affine Slices

Unitary quivers with framing are first unframed into a single overall $\mathrm{U}(1)$ node by Crawley--Boevey's rule before slice matching begins. We call [`mq.available_subtractions`](../reference/deformations.md#mqtools.available_subtractions) to obtain a [`SubtractionMatchList`](../reference/deformations.md#mqtools.SubtractionMatchList) of [`SubtractionMatch`](../reference/deformations.md#mqtools.SubtractionMatch) records, each of which executes its rank update when applied (agreeing with [`mq.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver)). Every match also separates parent vertices inside the subtracted slice from surviving junction neighbors. That vertex partition lets the plotting and TikZ exporters shade the removed slice in red and junction neighbors in green while coloring the inserted rebalancing node in orange.

Let us test a framed $A_2^{(1)}$ slice first. We also check minimal-orbit subtraction on $E_6^{(1)}$ without framing.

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

The class [`QuiverSubtraction`](../reference/deformations.md#mqtools.QuiverSubtraction) handles untwisted templates with non-simply-laced bonds ($B_n^{(1)}$ and $C_n^{(1)}$ together with $F_4^{(1)}$ and $G_2^{(1)}$) by default. Kleinian slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ on two nodes with $k \ge 3$ edges ($e = k - 2 \ge 1$) have $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$. Since unframing a flavor node of rank $k \ge 3$ creates such a multi-edge subquiver, we enable `include_kleinian=True` to capture $A_{k-1}$ surface transitions on quivers such as $T[\mathrm{SU}(3)]$.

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
> - **Undecorated rebalancing with a single node & zero-excess pruning**: `QuiverSubtraction` implements Cabrera--Hanany single-node rebalancing (`arXiv:1803.11205`, `arXiv:1908.04245`) and rejects bad parent or daughter quivers unless `allow_bad_quivers=True` is set. When all excess differences on remaining nodes vanish, it omits the isolated rebalancing node, so complete subtraction reaches `Quiver([])` (drawn as $\varnothing$, as in $2 D_4^{(1)} \to D_4^{(1)} \to \varnothing$). Neither *decorated quiver subtraction* (`arXiv:2010.05889`, `arXiv:2202.01218`, `arXiv:2209.15016`) for repeated subtractions at a common junction nor the *decay and fission* algorithm (`arXiv:2312.05304`, `arXiv:2401.08757`, `arXiv:2412.15202`) is implemented yet.
> - **Two-node Kleinian $A_{k-1}$ slices (`include_kleinian`)**: In `QuiverSubtraction` and `available_subtractions`, `include_kleinian` defaults to `False` so Dynkin queries match only untwisted templates $\mathfrak{g}^{(1)}$. In `HasseDiagram.build`, leaving `include_kleinian=None` enables $A_{k-1}$ slices whenever a unitary quiver is framed or contains multi-edges of weight $w \ge 3$ (since $w = 2$ is already $A_1^{(1)}$). Affine slices with non-simply-laced bonds are kept whenever bonds of unequal root length appear.

---

## 3. Unitary, Classical & Orthosymplectic Quotient Subtractions (Fixed Theory Quotients)

Gauging a continuous subgroup $G_F \subset G_{\text{global}}$ of the flavor symmetry on the Coulomb branch of a fixed theory performs a hyperkähler quotient (`arXiv:2308.05853`, `arXiv:2409.15419`, `arXiv:2503.19954`, `arXiv:2603.08774`) satisfying

$$
\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim G_F \, . \tag{2}
$$

### 3.1 Unitary $\mathrm{SU}(n)$ & Classical $\mathrm{SO}/\mathrm{USp}$ Leg Quotients

The entry points [`mq.available_quotients`](../reference/deformations.md#mqtools.available_quotients) and [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) select the quotient routine matching the parent quiver and $G_F$. For $\mathrm{SU}(n)$ leg chains on unitary quivers, [`UnitaryQuotientSubtraction`](../reference/deformations.md#mqtools.UnitaryQuotientSubtraction) subtracts balanced tails at external legs, and whenever inequivalent alignments of legs share a junction the quotient splits into multiple irreducible cones that we either inspect together as a disconnected quiver or separate into one quiver per cone with `return_all=True`. Classical quotients on unitary quivers modify the junction topology itself. In [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), a $\mathrm{USp}(2n)$ quotient splits the junction node as $\mathfrak{u}(j) \mapsto \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$ (producing a $D$-type fork), whereas an $\mathrm{SO}(m)$ quotient folds the junction into a double bond of type $C$ with non-simply-laced orientation. The dimension drop on $E_8^{(1)} \sslash \mathrm{USp}(4)$ gives $29 - 10 = 19$ quaternionic dimensions, matching $\dim \mathrm{USp}(4) = 10$.

Let us run these unitary and classical quotients now. We test affine $D_4^{(1)}$ together with $E_{6,8}^{(1)}$.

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

On alternating $\mathrm{SO}/\mathrm{USp}$ quivers, [`OrthosymplecticQuotientSubtraction`](../reference/deformations.md#mqtools.OrthosymplecticQuotientSubtraction) (accessed via [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) or `q.quotient(...)`) subtracts leg templates of orthosymplectic type for $\mathrm{SU}(2)$ and $\mathrm{SU}(3)$ as well as $G_2$ and $\mathrm{SO}(7)$, rebalancing excess drops with a $C_1 \cong \mathfrak{usp}(2)$ gauge node while preserving unabsorbed flavor nodes.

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
> - **External Leg, Junction & Union Rules**: Every quotient class enforces $\deg_{\text{gauge}}(v_{\text{leaf}}) = 1$ at the boundary leaf (*External Leg Rule*) and $\deg_{\text{gauge}}(v) > 2 \implies \mathrm{rank}(t_v) \le 2$ at any multivalent junction (*Junction Rule*). When distinct alignments of legs share a junction, they combine into a disjoint-union [`Quiver`](../reference/quiver.md#mqtools.Quiver) representing $\mathcal{M}_C(Q) \sslash G_F = \bigcup_\alpha \mathcal{M}_C(Q_\alpha)$ (*Union Rule*), or split into separate cones under `return_all=True` or `match.branches()`.
> - **Heuristic scope**: These diagrammatic criteria are designed for linear-leg and star-shaped quivers so that incomplete Higgsing is avoided; `mqtools` does not check by commutative algebra that the F-term moment map forms a complete intersection. Furthermore, in [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), both $\mathrm{USp}(2n)$ node splitting ($\mathfrak{u}(j) \to \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$) and $\mathrm{SO}(m)$ bond doubling act on a single surviving junction node whose excess drops after leg subtraction.

---

## 4. Mass & Fayet--Iliopoulos (FI) Deformations (RG Flows Between Theories)

Let us now turn to Fayet--Iliopoulos deformations on unitary quivers. When nonzero FI parameters $\zeta_i$ are switched on over a subset $\mathcal{A}$ of unitary gauge nodes (the 3d mirror of electric mass or Coulomb-branch parameters), they Higgs part of $\mathcal{M}_H(Q)$ and drive an RG flow $Q \to Q_{\text{IR}}$ to a *distinct* SCFT. Along this flow, the gauge ranks and rebalancing multiplicities satisfy

$$
\sum_{i \in \mathcal{A}} \zeta_i N_i = 0 \, , \qquad N_i' = N_i - m\,t_i \, , \qquad w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m} \in \mathbb{Z}_{\ge 0} \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0 \, . \tag{3}
$$

Here, the Higgs branch dimension remains constant along the flow. Unlike Kraft--Procesi slices, which must be good affine $\mathfrak{g}^{(1)}$ or Kleinian quivers with multiple edges, the linear relation $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ allows us to subtract finite templates $m \cdot T$ outside the good regime (such as finite $A_2 = (1)-(1)$ or $D_\ell$ and $E_{6,7,8}$) at multiplicity $m \ge 1$ while rebalancing with a $\mathfrak{u}(m)$ gauge node (`arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`). [`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer) implements both node-targeted flows and template scans:

1. **Mode 1: Node-Targeted Unitary FI Rules (`deform_fi` and `deform_quiver`)**: Given $\lvert \mathcal{A} \rvert \ge 2$ active unitary node indices (or `{node: zeta}` weights) in `fi_nodes`, `QuiverDeformer.deform_fi` executes the unitary magnetic quiver FI rules:
    - *Two-node rules for $(m, m)$, $(m, 2m)$ & general $(N_u, N_v)$*: Subtracts $m \cdot A_\ell$ along a chordless chain of rank $\ge m$ or follows a spine of rank $\ge 2m$ into a fork with two neighbors of rank $\ge m$ to subtract $m \cdot D_\ell$; for general ranks $(N_u, N_v)$ and multi-edges, it computes the Kac--Tits self-loop count $\ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s})$.
    - *Three-node balanced ($2N_b = N_u + N_w$) & additive ($N_u + N_v = N_w$) rules*: Decomposes the flow into two sequential $A_3 + D_\ell$ or $A_{\ell_1} + A_{\ell_2}$ subtractions, freezing the first rebalancing node $\mathfrak{u}(m_1)$ (`freeze_rebalancing=True`) so that the second rebalancing node $\mathfrak{u}(m_2)$ does not connect to it.
    - *Four-node trivalent junction ($2N_b = N_a + N_c + N_d$)*: Runs three sequential $A_3$ subtractions through the central junction $b$ with multiplicities $m_1 = N_a + N_c - N_b$ and $(m_2, m_3) = (N_b - N_a, N_b - N_c)$, keeping both $\mathfrak{u}(m_1)$ and $\mathfrak{u}(m_2)$ frozen.
2. **Mode 2: Combinatorial Scaled-Template Search (`available_deformations` and `DeformerDiagram`)**: When `fi_nodes` is omitted, `mqtools` scans connected induced subquivers for single-step subtractions $m \cdot T$ ($m \ge 1$) of finite Dynkin templates ($A_n \dots G_2$), including untwisted affine templates ($A_n^{(1)} \dots G_2^{(1)}$) whenever `include_affine=True` and `fi_only=False`, and keeps only $\mathfrak{u}(m)$-rebalanced transitions with $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$ (`check_hb=True`).

### 4.1 Two-Node, Multi-Node Frozen-Rebalancing & Affine Chain FI Flows

Let us first compare abelian and non-abelian FI deformations on two-node quivers with a triple edge. When we deform `(1)=3=(1)` on both nodes through [`mq.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver), the Kac--Tits index $\ell_c = 1 - (2 - 3) = 2$ acts at multiplicity $m = 1$ and produces two gauge-neutral free hypermultiplets (`arXiv:2507.13434`), whereas on `(2)=3=(2)` at multiplicity $m = 2$ those two degrees of freedom survive as adjoint hypermultiplet loops on a single $\mathfrak{u}(2)$ node. Multi-node flows require freezing intermediate rebalancing nodes. Starting from $E_8^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 29$), a balanced FI deformation on three nodes with `reset_flags=False` reaches $E_7^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 17$) in two frozen steps, and clearing the rebalancing flag before a second three-node flow lands on $E_6^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 11$) while keeping $\dim_{\mathbb{H}}\mathcal{M}_H = 1$ at both infrared fixed points. We can also deform a star quiver satisfying $2N_b = N_a + N_c + N_d$ at four junction nodes, which runs the three-step $A_3$ cascade in one step and drops $\dim_{\mathbb{H}}\mathcal{M}_C$ from $46$ to $30$ at fixed $\dim_{\mathbb{H}}\mathcal{M}_H = 2$.

The listing below runs each of these FI flows. Notice that TikZ export highlights the active and rebalancing nodes.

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

The function [`mq.available_deformations`](../reference/deformations.md#mqtools.available_deformations) scans a quiver (without specifying active FI nodes) for all single-step subtractions $m \cdot T$ of Dynkin templates that conserve $\dim_{\mathbb{H}}\mathcal{M}_H$. For the rank-$2$ affine $E_6^{(1)}$ quiver ($\dim_{\mathbb{H}}\mathcal{M}_C = 23$), this search finds $20$ transitions spanning six finite templates from $A_1$ up to $E_6$, and every match provides summary and color-map helpers. Two extra flags cover degenerate cases: `unit_ranks=True` permits unit-rank $(1, \dots, 1)$ templates of type $D_\ell$ or $E_\ell$ (such as subtracting unit-rank $D_4$ from $D_4^{(1)}$), while `return_all=True` collects all non-isomorphic vacua in the infrared when an FI deformation on a cyclic quiver admits inequivalent paths without chords.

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
> - **Single-step search vs. cascades of FI steps (`unit_ranks`)**: Both `available_deformations` and `DeformerDiagram` test *single-step* subtractions $m \cdot T$ of scaled templates, rejecting bad parents and leaves unless `allow_bad_quivers=True` or `allow_bad_leaves=True` is passed. They accept `unit_ranks` (`False`, `True`, or `"both"`) for finite $D_\ell/E_\ell$ templates of unit rank and enforce $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$. Multi-step flows (three- and four-node rules together with $\lvert \mathcal{A} \rvert \ge 5$ partition flows and `{node: zeta}` weights) are run instead through `deform_quiver` or `QuiverDeformer.deform_fi`.
> - **Two-node solver, multi-edge `free_hypers` & complete Higgsing**: For an FI deformation on two unitary nodes `(u, v)` of arbitrary ranks $(N_u, N_v)$ or a finite multi-edge match, `QuiverDeformer` computes $\ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s})$. When $m \ge 2$, $\ell_c$ gives adjoint self-loops on $\mathfrak{u}(m)$. For $m = 1$ (or when a parent $\mathfrak{u}(N \ge 2)$ node with adjoint loops drops to $\mathfrak{u}(1)$), neutral singlets are recorded in `q.free_hypers` and stripped by `q.interacting_quiver()`, while complete Higgsing in the abelian case gives `Quiver([], free_hypers=h)`. Passing `return_all=True` returns one quiver per cone; orthosymplectic FI deformations are not yet implemented.
> - **Non-divisible rebalancing excess warning**: Automated searches and `deform_fi` cascades enforce $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$, accounting for the $N \ge 2 \to N = 1$ adjoint-loop shift and non-simply-laced charges $(w, 1, k_i)$. If `QuiverDeformer.apply_subtraction` is invoked with an explicit node map and `strict_divisibility=False`, it issues an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) on non-divisible remainders. Passing a quotient group such as `"SU(2)"` to `deform()` likewise issues a warning pointing to `quotient()`.
> - **Search-complexity bounds & truncation warnings**: On cycle-rich or high-rank quivers, `QuiverDeformer` caps enumeration of chordless spines at `max_paths = 64`, while branch-and-bound searches on two nodes stop at `max_visits = 60_000` and memoized states in a cascade stop at `max_states = 256`. Whenever a bound truncates the search, it issues an `MqtoolsWarning`. Subset-partition searches on sequence `fi_nodes` inputs are restricted to $\lvert \mathcal{A} \rvert \le 10$ ($2^{\lvert \mathcal{A} \rvert - 1} \le 512$ subsets) and raise `ValueError` for $\lvert \mathcal{A} \rvert > 10$ unless a `{node: zeta}` dictionary is provided.
> - **Combinatorial filter on Higgs branch dimension (`check_hb=True`)**: Conservation of $\dim_{\mathbb{H}}\mathcal{M}_H$ is checked with the complete-Higgsing formula `dim_hb` ($n_H - n_V + \delta_{\text{decouple}} + h_{\text{free}}$), acting as a combinatorial filter rather than a commutative-algebra proof of complete Higgsing. On an unframed subquiver with $n_H - n_V < 0$, `dim_hb` returns `None` and issues an `MqtoolsWarning`, which can be muted with `warn=False` or [`mq.mute_warnings()`](../reference/core.md#mqtools.mute_warnings).
