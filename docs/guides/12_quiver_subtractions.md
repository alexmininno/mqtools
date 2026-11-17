# 12. Quiver Subtractions, FI Deformations & Quotients

Graph-theoretic rank subtractions on a magnetic quiver $Q$ implement two distinct physical and geometric families of operations that should not be conflated:

- **Class I --- Moduli-Space Stratification & Hyperkähler Quotients of a Fixed Theory** (Sections 2 and 4):
    1. **Kraft--Procesi (KP) Affine Quiver Subtraction** ([`QuiverSubtraction`](../reference/deformations.md#mqtools.QuiverSubtraction), [`mqtools.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver), [`mqtools.available_subtractions`](../reference/deformations.md#mqtools.available_subtractions)): Subtracts minimal untwisted affine Dynkin slices ($A_n^{(1)} \dots G_2^{(1)}$) and two-node Kleinian slices $A_{k-1}$, rebalancing the surviving subquiver with a single $\mathfrak{u}(1)$ (or $\mathfrak{usp}(2)$) node (`arXiv:1803.11205`, `arXiv:1908.04245`) to stratify the symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ of a *fixed* theory at fixed Lagrangian parameters. Moving to a lower leaf reduces $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ by $h^\vee(\mathfrak{g}) - 1$ while altering $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ in general.
    2. **Hyperkähler Quotient Subtractions** ([`UnitaryQuotientSubtraction`](../reference/deformations.md#mqtools.UnitaryQuotientSubtraction), [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), [`OrthosymplecticQuotientSubtraction`](../reference/deformations.md#mqtools.OrthosymplecticQuotientSubtraction), [`mqtools.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract), [`mqtools.available_quotients`](../reference/deformations.md#mqtools.available_quotients)): Subtracts external leg templates (`arXiv:2308.05853`, `arXiv:2409.15419`, `arXiv:2503.19954`, `arXiv:2603.08774`) subject to the diagrammatic External Leg, Junction, and Union Rules to realize the hyperkähler quotient $\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F$ with $\Delta \dim_{\mathbb{H}} \mathcal{M}_C = \dim G_F$.
- **Class II --- Relevant Operator (Mass / FI) Deformations Between Distinct SCFTs** (Section 3):
    3. **Mass / Fayet--Iliopoulos (FI) Deformations** ([`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer), [`mqtools.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver), [`mqtools.available_deformations`](../reference/deformations.md#mqtools.available_deformations)): Turns on relevant magnetic FI parameters $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ (dual under 3d mirror symmetry to electric mass or Coulomb-branch deformations) to Higgs part of $\mathcal{M}_H(Q)$ and trigger an RG flow $Q \to Q_{\text{IR}}$ between *distinct* SCFTs while conserving $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$. Supports explicit unitary FI rules (`fi_nodes=...`, `arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`) as well as combinatorial single-step searches subtracting multiplicity-$m$ finite or affine templates $m \cdot T$ rebalanced with $\mathfrak{u}(m)$.

---

## 1. Connected Subquiver Enumeration

Every subtraction or deformation starts by locating connected induced subgraphs via [`mqtools.subquivers`](../reference/deformations.md#mqtools.subquivers) (or lazy iteration via [`SubQuiverIterator`](../reference/deformations.md#mqtools.SubQuiverIterator)). Each [`SubQuiver`](../reference/deformations.md#mqtools.SubQuiver) stores its parent `.node_indices` and exports a standalone [`Quiver`](../reference/core.md#mqtools.Quiver) via `.get_quiver(ranks=...)`:

```python
import mqtools

q = mqtools.Quiver("U(1)-U(2)-U(3)-[U(4)]")
sqs = mqtools.subquivers(q, min_nodes=2, max_nodes=3)
print(f"Total connected subquivers (2..3 nodes): {len(sqs)}")
for sq in sqs[:3]:
    t_str = str(sq.get_quiver(ranks=1)).splitlines()[0]
    print(f"  nodes={sq.node_indices} -> template={t_str}")
```

```text
Total connected subquivers (2..3 nodes): 5
  nodes=[0, 1] -> template=(1) - (1)
  nodes=[1, 2] -> template=(1) - (1)
  nodes=[2, 3] -> template=(1) - [U(1)]
```

---

## 2. Kraft--Procesi Affine Quiver Subtraction (Fixed Theory Stratification)

Given a parent quiver $Q$ and an embedded untwisted affine Dynkin slice $\mathfrak{g}^{(1)}$ with dual Coxeter comarks $a_i^\vee$ (satisfying $N_i \ge a_i^\vee$, plus $(N_i - a_i^\vee) \equiv 0 \pmod 2$ on orthosymplectic nodes), Kraft--Procesi subtraction reduces gauge ranks by $N_i \mapsto N_i - a_i^\vee$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = \sum_{i=0}^r a_i^\vee - 1 = h^\vee(\mathfrak{g}) - 1$) and attaches a single rebalancing node $\mathfrak{g}_{\text{reb}} = \mathfrak{u}(1)$ (or $C_1 \cong \mathfrak{usp}(2)$ on orthosymplectic quivers) with edge weights $w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0$ to restore every surviving node's pre-subtraction excess $e_i$. Framed unitary quivers are unframed via Crawley--Boevey's $\mathrm{U}(1)$ rule prior to matching. [`mqtools.available_subtractions`](../reference/deformations.md#mqtools.available_subtractions) returns a [`SubtractionMatchList`](../reference/deformations.md#mqtools.SubtractionMatchList) of [`SubtractionMatch`](../reference/deformations.md#mqtools.SubtractionMatch) objects supporting framed, unframed, and non-simply-laced slices:

```python
framed_a2 = mqtools.Quiver("[1]-(2)-(2)-[1]")
subs = mqtools.available_subtractions(framed_a2)
print(f"Available subtractions on [1]-(2)-(2)-[1]: {subs.transitions}")
for m in subs:
    r_str = str(m.apply()).splitlines()[0]
    print(f"  transition={m.transition}, delta_cb={m.delta_cb}, result={r_str}")

f4_aff = mqtools.affine_dynkin_quiver("F4")
g2_aff = mqtools.affine_dynkin_quiver("G2")
print(f"Non-simply-laced KP: F4 -> {f4_aff.available_subtractions().transitions}, G2 -> {g2_aff.available_subtractions().transitions}")
```

```text
Available subtractions on [1]-(2)-(2)-[1]: ['A2^(1)']
  transition=A2^(1), delta_cb=3, result=(1) - (1)
Non-simply-laced KP: F4 -> ['F4^(1)'], G2 -> ['G2^(1)']
```

![Kraft-Procesi A2^(1) Quiver Subtraction](../assets/images/quiver_subtraction_and_quotients.png)

> **Scope, Heuristics & Missing Features (`QuiverSubtraction`)**:
>
> - **Undecorated single-node rebalancing & zero-deficit pruning**: `QuiverSubtraction` implements standard Cabrera--Hanany single-node rebalancing (`arXiv:1803.11205`, `arXiv:1908.04245`), rejecting `"Bad"` parents/leaves by default (`allow_bad_quivers=False`) and omitting isolated `"Bad"` rebalancing nodes whenever all surviving gauge deficits vanish (`Quiver([])` on complete subtraction, or e.g., $2 D_4^{(1)} \to D_4^{(1)} \to \varnothing$). It does not yet implement *decorated quiver subtraction* (`arXiv:2202.01218`, `arXiv:2209.15016`, required when identical slices subtracted in sequence from a common junction generate discrete orbifold quotients or non-normal slices) or the convex-polytope *decay and fission* algorithm (`arXiv:2312.05304`, `arXiv:2401.08757`).
> - **Two-node Kleinian $A_{k-1}$ slices (`include_kleinian`)**: In `QuiverSubtraction` and `available_subtractions`, `include_kleinian=False` by default so affine Dynkin queries only match untwisted affine templates unless `include_kleinian=True` is passed to match two-node multi-edge slices $\mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$). In `HasseDiagram.build`, leaving `include_kleinian=None` auto-enables $A_{k-1}$ slices whenever the input unitary quiver is framed or contains integer multi-edges ($w \ge 2$), while retaining non-simply-laced slices whenever non-simply-laced bonds are present.

---

## 3. Mass & Fayet--Iliopoulos (FI) Deformations (RG Flows Between Theories)

In contrast to Kraft--Procesi subtractions on a fixed Coulomb branch, turning on magnetic Fayet--Iliopoulos parameters $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ on an active subset of unitary gauge nodes $\mathcal{A}$ (dual to electric mass or Coulomb-branch deformations) deforms the Lagrangian, Higgses part of the magnetic Higgs branch $\mathcal{M}_H(Q)$, and triggers an RG flow to a *distinct* infrared theory $Q_{\text{IR}}$ conserving the magnetic Higgs branch dimension ($\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$). Unlike KP affine slices, the subtracted template $T$ encoding the hypermultiplet VEVs is in general a non-good finite Dynkin quiver ($A_\ell, D_\ell, E_{6,7,8}$) scaled by an integer multiplicity $m \ge 1$ and rebalanced with a $\mathfrak{u}(m)$ gauge node (`arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`).

[`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer) (exposed via [`mqtools.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver) and [`mqtools.available_deformations`](../reference/deformations.md#mqtools.available_deformations)) provides two distinct deformation modes:

1. **Mode 1 --- Explicit Node-Targeted Unitary FI Rules (`deform_fi`, `deform_quiver(..., fi_nodes=[...])`)**: When passed $|\mathcal{A}| \ge 2$ active unitary node indices (or `{node: zeta}` weights) in `fi_nodes`, `QuiverDeformer.deform_fi` executes the unitary magnetic quiver FI rules:
    - *2-node equal ranks $(m, m)$*: Subtracts $m \cdot A_\ell$ along a chordless chain of gauge nodes of rank $\ge m$ connecting the two active nodes, rebalancing with $\mathfrak{u}(m)$.
    - *2-node adjacent ranks $(m, 2m)$*: Walks along a spine of rank $\ge 2m$ to a fork with two neighbors of rank $\ge m$ and subtracts $m \cdot D_\ell$, rebalancing with $\mathfrak{u}(m)$ (alongside the branch-and-bound solver for arbitrary 2-node ranks $(N_u, N_v)$).
    - *3-node balanced ($2N_b = N_u + N_w$) and additive ($N_u + N_v = N_w$) rules*: Decomposes the deformation into two sequential $A_3 + D_\ell$ or $A_{\ell_1} + A_{\ell_2}$ subtractions in which the first rebalancing node $\mathfrak{u}(m_1)$ is frozen (`freeze_rebalancing=True`) so the second rebalancing node $\mathfrak{u}(m_2)$ does not attach to it.
    - *4-node trivalent junction ($2N_b = N_a + N_c + N_d$)*: Executes three sequential $A_3$ subtractions across the central junction $b$ with multipliers $m_1 = N_a + N_c - N_b$, $m_2 = N_b - N_a$, and $m_3 = N_b - N_c$, freezing intermediate rebalancing nodes $\mathfrak{u}(m_1)$ and $\mathfrak{u}(m_2)$.
2. **Mode 2 --- Combinatorial Scaled-Template Search (`available_deformations`, `DeformerDiagram`)**: When called without `fi_nodes`, enumerates connected induced subquivers and tests single-step scaled subtractions $m \cdot T$ ($m \ge 1$) of finite Dynkin templates ($A_n \dots G_2$) and---when `include_affine=True` and `fi_only=False`---untwisted affine Dynkin templates ($A_n^{(1)} \dots G_2^{(1)}$), rebalancing with $\mathfrak{u}(m)$ and retaining transitions that satisfy $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$ (`check_hb=True`):

```python
e6_k2 = mqtools.affine_dynkin_quiver("E6", k=2)
defs = mqtools.available_deformations(e6_k2)
print(f"Rank-2 E6^(1) admissible deformations: {defs.transitions}")
for d in defs:
    print(f"  transition={d.transition}, mult={d.multiplicity}, delta_hb={d.delta_hb}, delta_cb={d.delta_cb}")

e8_aff = mqtools.affine_dynkin_quiver("E8")
e7_from_fi = mqtools.deform_quiver(e8_aff, fi_nodes=[0, 7, 2])
print(f"3-node FI flow on E8^(1) -> dim_CB={e7_from_fi.dim_cb}, dim_HB={e7_from_fi.dim_hb}")
```

```text
Rank-2 E6^(1) admissible deformations: ['A1', 'A1', 'A1', 'A1', 'A1', 'A1', 'A1', 'A3', 'A3', 'A3', 'D4', 'A5', 'D5', 'A5', 'D5', 'D5', 'A5', 'E6', 'E6', 'E6']
  transition=A1, mult=2, delta_hb=0, delta_cb=0
  transition=A1, mult=4, delta_hb=0, delta_cb=0
  transition=A1, mult=6, delta_hb=0, delta_cb=0
  transition=A1, mult=4, delta_hb=0, delta_cb=0
  transition=A1, mult=2, delta_hb=0, delta_cb=0
  transition=A1, mult=4, delta_hb=0, delta_cb=0
  transition=A1, mult=2, delta_hb=0, delta_cb=0
  transition=A3, mult=4, delta_hb=0, delta_cb=8
  transition=A3, mult=4, delta_hb=0, delta_cb=8
  transition=A3, mult=4, delta_hb=0, delta_cb=8
  transition=D4, mult=3, delta_hb=0, delta_cb=12
  transition=A5, mult=2, delta_hb=0, delta_cb=8
  transition=D5, mult=2, delta_hb=0, delta_cb=12
  transition=A5, mult=2, delta_hb=0, delta_cb=8
  transition=D5, mult=2, delta_hb=0, delta_cb=12
  transition=D5, mult=2, delta_hb=0, delta_cb=12
  transition=A5, mult=2, delta_hb=0, delta_cb=8
  transition=E6, mult=2, delta_hb=0, delta_cb=20
  transition=E6, mult=2, delta_hb=0, delta_cb=20
  transition=E6, mult=2, delta_hb=0, delta_cb=20
3-node FI flow on E8^(1) -> dim_CB=17, dim_HB=1
```

> **Heuristics & Diagnostic Warnings (`QuiverDeformer` & `MqtoolsWarning`)**:
>
> - **Single-step search vs. multi-step FI cascades (`unit_ranks`)**: `available_deformations` and `DeformerDiagram` search *single-step* scaled template subtractions $m \cdot T$ (requiring non-`"Bad"` parents and leaves by default unless `allow_bad_quivers=True` / `allow_bad_leaves=True`, supporting `unit_ranks=False | True | "both"` for unit-rank finite $D_\ell/E_\ell$ templates, and enforcing exact divisibility $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$). Multi-step cascades (adjacent and non-adjacent 3-node and 4-node rules, $|\mathcal{A}| \ge 5$ partition flows, and explicit `{node: zeta}` flows) are executed via `deform_quiver(..., fi_nodes=..., return_all=...)` / `QuiverDeformer.deform_fi`.
> - **General 2-node extremal solver, multi-edge `free_hypers` & full Higgsing**: For any 2-node unitary FI deformation `(u, v)` of arbitrary ranks $(N_u, N_v)$ (such as $(2, 3)$ on $E_8^{(1)} \to A_7^{(1)}$) or finite multi-edge template match, `QuiverDeformer` evaluates $\ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s})$. For $m \ge 2$, $\ell_c$ attaches as adjoint self-loops on $\mathfrak{u}(m)$; for abelian $m = 1$ (or when a parent $\mathfrak{u}(N \ge 2)$ node with adjoint loops shrinks to $\mathfrak{u}(1)$), neutral singlet hypermultiplets are recorded in `q.free_hypers` (`q.interacting_quiver()` strips them, and full abelian Higgsing returns `Quiver([], free_hypers=h)` with `status == "Good"`). Both `deform_quiver(..., fi_nodes=..., return_all=True)` and `quotient_subtract(..., return_all=True)` return `list[Quiver]` of individual branches/cones instead of disjoint-union packing. Orthosymplectic FI deformations are not yet supported.
> - **Non-divisible rebalancing excess warning**: Every automated search (`available_deformations`) and `deform_fi` cascade requires $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$ (including the $N \ge 2 \to N = 1$ adjoint self-loop excess shift and non-simply-laced long-root charges $(w, 1, k_i)$). When calling `QuiverDeformer.apply_subtraction` with an explicit mapping and `strict_divisibility=False`, non-divisible remainders emit an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) (and passing a classical quotient group string such as `"SU(2)"` to `deform()` emits an `MqtoolsWarning` pointing to `quotient()`).
> - **Combinatorial Higgs branch dimension filter (`check_hb=True`, `dim_hb`)**: Conservation of $\dim_{\mathbb{H}}\mathcal{M}_H$ is checked via the full-Higgsing formula `dim_hb` ($n_H - n_V + \delta_{\text{decouple}} + h_{\text{free}}$), which is a fast combinatorial filter rather than an algebraic verification of complete Higgsing. When `dim_hb` is evaluated on an unframed subquiver with $n_H - n_V < 0$, it returns `None` and emits an `MqtoolsWarning` (muted during automated diagram builds, or by hand via `warn=False` and [`mqtools.mute_warnings()`](../reference/core.md#mqtools.mute_warnings)).

---

## 4. Unitary, Classical & Orthosymplectic Quotient Subtractions (Fixed Theory Quotients)

Gauging a global symmetry subgroup $G_F \subset G_{\text{global}}$ on the Coulomb branch of a fixed theory implements a hyperkähler quotient $\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F$, reducing $\dim_{\mathbb{H}} \mathcal{M}_C$ by $\dim G_F$ (`arXiv:2308.05853`, `arXiv:2409.15419`, `arXiv:2503.19954`, `arXiv:2603.08774`). [`mqtools.available_quotients`](../reference/deformations.md#mqtools.available_quotients) and [`mqtools.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) dispatch across unitary $\mathrm{SU}(n)$ leg chains, classical $\mathrm{SO}(m)/\mathrm{USp}(2n)$ chain-to-fork quotients, and orthosymplectic quotient templates (`"SU(2)"`, `"SU(3)"`, `"G2"`, `"SO(7)"`):

```python
d4_aff = mqtools.affine_dynkin_quiver("D4")
d4_quots = mqtools.available_quotients(d4_aff, rank_limit=3)
print(f"D4^(1) available quotients: {d4_quots.transitions}")
e8_usp4 = mqtools.quotient_subtract(e8_aff, "USp(4)")
print(f"E8^(1) /// USp(4): dim_CB {e8_aff.dim_cb} -> {e8_usp4.dim_cb} (delta={e8_aff.dim_cb - e8_usp4.dim_cb})")
t_so8 = mqtools.t_so_even(8)
t_so8_su2 = mqtools.quotient_subtract(t_so8, "SU(2)")
print(f"Framed T[SO(8)] /// SU(2): dim_CB {t_so8.dim_cb} -> {t_so8_su2.dim_cb} (delta={t_so8.dim_cb - t_so8_su2.dim_cb})")
```

```text
D4^(1) available quotients: ['SU(2)', 'SU(2)', 'SU(2)', 'SU(2)']
E8^(1) /// USp(4): dim_CB 29 -> 19 (delta=10)
Framed T[SO(8)] /// SU(2): dim_CB 12 -> 9 (delta=3)
```

> **Diagrammatic Rules & Heuristics (`BaseQuotientSubtraction`)**:
>
> - **External Leg, Junction, and Union Rules**: Every quotient engine enforces $\deg_{\text{gauge}}(v_{\text{leaf}}) = 1$ at the boundary anchor (*External Leg Rule*) and $\deg_{\text{gauge}}(v) > 2 \implies \mathrm{rank}(t_v) \le 2$ at any multivalent gauge junction (*Junction Rule*), bundling multiple branch alignments across a shared junction into a single [`QuiverCollection`](../reference/core.md#mqtools.QuiverCollection) representing $\mathcal{M}_C(Q) \sslash G_F = \bigcup_\alpha \mathcal{M}_C(Q_\alpha)$ (*Union Rule*).
> - **Heuristic scope**: These diagrammatic rules are selection criteria tailored to linear-leg and star-shaped quivers to prevent incomplete Higgsing; `mqtools` does not verify by commutative algebra that the F-term moment map forms a complete intersection. Furthermore, in [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), node splitting ($\mathrm{USp}(2n): \mathfrak{u}(j) \to \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$) and incident non-simply-laced lace folding ($\mathrm{SO}(m)$, folding the junction's root-length bond toward its live neighbors) act on the surviving junction gauge node whose excess drops after leg subtraction, assuming a single junction attachment.
