# 12. Quiver Subtractions, FI Deformations & Quotients

Combinatorial quiver subtraction translates geometric operations on $3\text{d}\ \mathcal{N}=4$ moduli spaces into exact rank arithmetic on magnetic quivers:

1. **Kraft–Procesi (KP) Quiver Subtraction** ([`QuiverSubtraction`](../reference/deformations.md#mqtools.QuiverSubtraction), [`mqtools.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver)): Subtracts minimal affine Dynkin slices ($A_n^{(1)} \dots G_2^{(1)}$) and rebalances the surviving subquiver with a single $\mathrm{U}(1)$ (or $\mathrm{USp}(2)$) node (`arXiv:1803.11205`) to stratify symplectic leaves of $\mathcal{M}_C(Q)$. *(Note: implements single-node rebalancing without node decorations; decorated quiver subtraction `arXiv:1909.00667` and decay/fission `arXiv:2312.05304`, `arXiv:2401.08757` are not yet included).*
2. **Mass / Fayet–Iliopoulos (FI) Deformations** ([`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer), [`mqtools.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver)): Executes explicit 2-, 3-, and 4-node unitary FI alignments (`fi_nodes=...`, `arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`) or combinatorial subgraph searches subtracting multiplicity-$m$ finite/affine templates $m \cdot T$ rebalanced with $\mathrm{U}(m)$ and filtered by $\Delta \dim_{\mathbb{H}} \mathcal{M}_H = 0$.
3. **Hyper-Kähler Quotient Subtractions** ([`UnitaryQuotientSubtraction`](../reference/deformations.md#mqtools.UnitaryQuotientSubtraction), [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), [`OrthosymplecticQuotientSubtraction`](../reference/deformations.md#mqtools.OrthosymplecticQuotientSubtraction), [`mqtools.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract)): Subtracts external leg templates (`arXiv:2308.05853`, `arXiv:2409.15419`, `arXiv:2503.19954`, `arXiv:2603.08774`) subject to the diagrammatic External Leg Rule and Junction Rule ($\mathrm{rank}(u) \le 2$ at gauge junctions of degree $>2$, avoiding incomplete Higgsing) to realize $\mathcal{M}_C(Q \mathbin{///} G)$ with $\Delta \dim_{\mathbb{H}} \mathcal{M}_C = \dim G$.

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

## 2. Kraft–Procesi Affine Quiver Subtraction

Given a parent quiver $Q$ and an embedded affine Dynkin slice $S$ with dual Coxeter labels $a_i^\vee$, Kraft–Procesi subtraction reduces gauge ranks by $N_i \mapsto N_i - a_i^\vee$ and attaches a rebalancing node to restore every pre-subtraction excess $e_i = N_{f,i} - 2N_i$. [`mqtools.available_subtractions`](../reference/deformations.md#mqtools.available_subtractions) returns a [`SubtractionMatchList`](../reference/deformations.md#mqtools.SubtractionMatchList) of [`SubtractionMatch`](../reference/deformations.md#mqtools.SubtractionMatch) objects supporting framed, unframed, and non-simply-laced slices:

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
  transition=A2^(1), delta_cb=2, result=0:U(1) - 1:U(1)
Non-simply-laced KP: F4 -> ['F4^(1)'], G2 -> ['G2^(1)']
```

![Kraft-Procesi A2^(1) Quiver Subtraction](../assets/images/quiver_subtraction_and_quotients.png)

---

## 3. Mass & Fayet–Iliopoulos (FI) Deformations

Turning on generic mass or Fayet–Iliopoulos parameters in the electric theory triggers partial Higgsing while preserving the Higgs branch dimension ($\Delta \dim_{\mathbb{H}} \mathcal{M}_H = 0$). [`mqtools.available_deformations`](../reference/deformations.md#mqtools.available_deformations) discovers all multiplicity-$m$ finite and affine deformations, while [`mqtools.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver) executes either named template deformations or multi-node FI flows (`fi_nodes=[...]`) where $\sum_{i \in \mathcal{A}} N_i \xi_i = 0$:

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

---

## 4. Unitary, Classical & Orthosymplectic Quotient Subtractions

Gauging a global symmetry subgroup $G \subset G_{\text{global}}$ on the Coulomb branch implements a hyper-Kähler quotient $\mathcal{M}_C(Q \mathbin{///} G) = \mathcal{M}_C(Q) \mathbin{///} G$, reducing $\dim_{\mathbb{H}} \mathcal{M}_C$ by $\dim G$. [`mqtools.available_quotients`](../reference/deformations.md#mqtools.available_quotients) and [`mqtools.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) dispatch automatically across unitary $\mathrm{SU}(n)$ leg chains, classical $\mathrm{SO}(m)/\mathrm{USp}(2n)$ chain-to-fork quotients, and orthosymplectic quotient templates (`"SU(2)"`, `"SU(3)"`, `"G2"`, `"SO(7)"`):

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
D4^(1) available quotients: ['SU(2)', 'SU(2)', 'SU(2)']
E8^(1) /// USp(4): dim_CB 29 -> 19 (delta=10)
Framed T[SO(8)] /// SU(2): dim_CB 12 -> 9 (delta=3)
```
