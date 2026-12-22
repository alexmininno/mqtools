# 12. Quiver Subtractions, Quotients & FI Deformations

We study rank-decreasing operations on a $3\text{d}\ \mathcal{N}=4$ [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$, which fall into two classes depending on whether the couplings remain fixed or vary. Suppose first that all mass and Fayet--Iliopoulos (FI) couplings vanish. In this regime, $Q$ sits at a conformal point whose Coulomb and Higgs branches $\mathcal{M}_C(Q)$ and $\mathcal{M}_H(Q)$ we probe at fixed couplings. Kraft--Procesi and decorated subtractions (Sections 2.1--2.4, [`mq.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver) and [`mq.decorated_subtract`](../reference/deformations.md#mqtools.decorated_subtract)) stratify the symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ by subtracting good slices (such as an affine quiver $\mathfrak{g}^{(1)}$ of untwisted type with $e_i = 0$ or a Kleinian slice $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ with $k \ge 3$) and rebalancing with a loop-free $\mathfrak{u}(1)$ or $\mathfrak{usp}(2)$ node. Direct Higgs-branch subtraction (Section 2.5, [`mq.higgs_subtract`](../reference/deformations.md#mqtools.higgs_subtract)) likewise stratifies $\mathcal{M}_H(Q)$ on quivers of unitary nodes. Quotient subtraction (Section 3, [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract)) instead gauges a flavor subgroup $G_F$ on $\mathcal{M}_C(Q)$ by subtracting leg quivers subject to the External Leg and Multi-Junction rules (together with the Union rule), forming $\mathcal{M}_C(Q) \sslash G_F$ of dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q) - \dim G_F$. Coulomb-branch subtractions and quotients need not preserve $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$.

On the other hand, activating FI parameters satisfying $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ on unitary gauge nodes of $Q$ shifts the moment-map equations on $\mathcal{M}_H(Q)$ (the 3d mirror of electric mass or Coulomb-branch deformations) and drives an RG flow $Q \to Q_{\text{IR}}$ between distinct SCFTs (Section 4, [`mq.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver)). Along every step of this flow, $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ is conserved, while [`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer) subtracts a rescaled subquiver $m \cdot T$ (often a finite Dynkin quiver whose endpoints are not good) and rebalances the remaining nodes with $\mathfrak{u}(m)$ carrying adjoint loops or decoupled free hypermultiplets.

We begin by listing connected subquivers of $Q$ before turning to each operation.

---

## 1. Induced Subquivers (`subquivers`)

Let us start by listing connected subquivers induced on vertex subsets with [`mq.subquivers`](../reference/deformations.md#mqtools.subquivers) (or `q.subquivers(...)`). Each [`SubQuiver`](../reference/deformations.md#mqtools.SubQuiver) records its parent node indices and builds an induced [`Quiver`](../reference/quiver.md#mqtools.Quiver) through `.get_quiver(...)`.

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

---

## 2. Kraft--Procesi Quiver Subtraction

Suppose a good quiver $Q$ contains an affine subquiver $\mathfrak{g}^{(1)}$ of untwisted type whose Kac comarks $a_i^\vee$ satisfy $N_i \ge a_i^\vee$ (with $N_i - a_i^\vee \in 2\mathbb{Z}_{\ge 0}$ on orthosymplectic nodes). Subtracting $\mathfrak{g}^{(1)}$ lowers the node dimensions and attaches a rebalancing node $\mathfrak{g}_{\text{reb}} = \mathfrak{u}(1)$ (or $\mathfrak{usp}(2)$ on alternating orthosymplectic quivers) without self-loops according to

$$
N_i' = N_i - a_i^\vee \, , \qquad w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0 \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g}) - 1 \, , \tag{1}
$$

where $\Delta\dim_{\mathbb{H}}\mathcal{M}_C$ is the drop in Coulomb-branch dimension, restoring the excess $e_i$ on every remaining gauge node. If $e_i(Q) = e_i(Q \setminus \mathfrak{g}^{(1)})$ on every remaining vertex of a non-empty quiver, the rebalancing node carries no edges and is omitted, raising the dimension drop to $h^\vee(\mathfrak{g})$.

### 2.1 Framed & Unframed Unitary Affine Slices

Unitary quivers with flavor framing are converted to unframed form by Crawley--Boevey's rule before subquivers are matched. We obtain a [`SubtractionMatchList`](../reference/deformations.md#mqtools.SubtractionMatchList) of [`SubtractionMatch`](../reference/deformations.md#mqtools.SubtractionMatch) objects from [`mq.available_subtractions`](../reference/deformations.md#mqtools.available_subtractions) (`arXiv:1803.11205`, `arXiv:1908.04245`).

Applying a match reproduces [`mq.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver). Each match also separates subtracted vertices from neighbors with deficit $w_{i,\text{reb}} > 0$, so `.color_maps()` and `.to_tikz()` shade subtracted vertices red and deficit neighbors green while coloring the rebalancing node orange, as we verify on a framed $A_2^{(1)}$ quiver and on $E_6^{(1)}$ without framing.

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

[`QuiverSubtraction`](../reference/deformations.md#mqtools.QuiverSubtraction) handles affine slices with non-simply-laced bonds ($B_n^{(1)}$ and $C_n^{(1)}$ together with $F_4^{(1)}$ and $G_2^{(1)}$) by default. Unframing a flavor node of rank $k \ge 3$ also produces Kleinian slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ on two nodes ($e_i = k - 2 \ge 1$, representing $\mathbb{C}^2 / \mathbb{Z}_k$ with $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$), which we enable on $T[\mathrm{SU}(3)]$ with `include_kleinian=True`.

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

> **Scope & Options (`QuiverSubtraction`)**:
>
> - **Rebalancing without decorations**: `QuiverSubtraction` attaches a single rebalancing node without decorations (`arXiv:1803.11205`, `arXiv:1908.04245`) and rejects bad parent or daughter quivers unless `allow_bad_quivers=True` is set. When all excess differences on remaining nodes vanish, it omits the isolated rebalancing node, so complete subtraction reaches `Quiver([])` (drawn as $\varnothing$, as in $2 D_4^{(1)} \to D_4^{(1)} \to \varnothing$). Identical slices meeting at a junction require decorated subtraction (Section 2.3) or the decay and fission rules of [Guide 20](20_polymerization_and_decay_fission.md).
> - **Kleinian $A_{k-1}$ slices (`include_kleinian`)**: In `QuiverSubtraction` and `available_subtractions`, `include_kleinian` is `False` unless requested so queries match only affine slices $\mathfrak{g}^{(1)}$ of untwisted type. In `HasseDiagram.build`, leaving `include_kleinian=None` enables $A_{k-1}$ slices whenever a unitary quiver is framed or contains multi-edges of weight $w \ge 3$ (since $w = 2$ is $A_1^{(1)}$). Affine slices with oriented edges are included whenever unequal root lengths appear.

### 2.3 Node Decorations, Diagrammatic Folding & Decorated Subtraction

We now consider quivers carrying discrete permutation or monodromy symmetries on subsets of gauge vertices ([arXiv:2010.05889](https://arxiv.org/abs/2010.05889); [arXiv:2202.01218](https://arxiv.org/abs/2202.01218); [arXiv:2209.15016](https://arxiv.org/abs/2209.15016); [arXiv:2411.02491](https://arxiv.org/abs/2411.02491)). In quiver strings, `{dec=a}` attaches a decoration tag to vertices in the same symmetry orbit, whereas `=(p,q)=` denotes a non-simply-laced bond carrying root-length charges $(p, q)$ on its left and right endpoints. Passing disjoint orbits of vertices to [`mq.fold_quiver`](../reference/core.md#mqtools.fold_quiver) folds them into short-root legs joined by oriented bonds. Unlike discrete wreathing on a fixed graph ([Guide 07](07_wreathing.md)), folding two or three outer $\mathrm{U}(1)$ legs of $D_4^{(1)}$ merges gauge nodes and lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ along $5 \to 4 \to 3$, reproducing $B_3^{(1)}$ and $G_2^{(1)}$ together with their Hilbert series on $\mathcal{M}_C$.

```python
import mqtools as mq

a3_dec = mq.Quiver("(1){dec=a} - (2)([2]) - (1){dec=a}")
c2_fold = a3_dec.fold([[0, 2]])
d4_aff = mq.Quiver.affine("D4")
b3_fold = mq.fold_quiver(d4_aff, [[3, 4]])
g2_fold = mq.fold_quiver(d4_aff, [[1, 3, 4]])
print(
    "Folded {dec=a} A3:",
    str(c2_fold).splitlines()[0],
    "decorations:",
    c2_fold.decorations,
)
print(
    f"D4^(1) -> B3^(1) -> G2^(1) dim_CB: "
    f"{d4_aff.dim_cb} -> {b3_fold.dim_cb} -> {g2_fold.dim_cb}"
)
print(
    "Matches B3^(1) & G2^(1) HS:",
    (
        b3_fold.coulomb_hs(order=2) == mq.Quiver.affine("B3").coulomb_hs(order=2),
        g2_fold.coulomb_hs(order=2) == mq.Quiver.affine("G2").coulomb_hs(order=2),
    ),
)
```

```text
Folded {dec=a} A3: (1){dec=a} =(1,2)= (2) - [U(2)] decorations: {0: 'a'}
D4^(1) -> B3^(1) -> G2^(1) dim_CB: 5 -> 4 -> 3
Matches B3^(1) & G2^(1) HS: (True, True)
```

On theories with adjoint matter (written `@` for an adjoint self-loop) or multiple instantons, [`mq.decorated_subtract`](../reference/deformations.md#mqtools.decorated_subtract) and [`DecoratedQuiverSubtraction`](../reference/deformations.md#mqtools.DecoratedQuiverSubtraction) tag the surviving slice remnant and its co-created rebalancing node with a shared decoration. Consider `U(4)@-(1)` for $\mathrm{Sym}^4(\mathbb{C}^2)$ at $\dim_{\mathbb{H}}\mathcal{M}_C = 4$. Subtracting $A_1$ lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ to $3$ and pairs `(2){dec=1}@` with `(1){dec=1}` through a bond `=(2,1)=` into the central `(1)` node. Subtracting either the two-branch cover $2A_1$ or the non-normal surface $m$ (whose normalization is $\mathbb{C}^2$) from this child quiver leaves two $\mathfrak{u}(1)^{\{1\}}$ vertices sharing the same decoration at $\dim_{\mathbb{H}}\mathcal{M}_C = 2$, which then merge along $A_1$ into a single loop-free $\mathfrak{u}(1)$ vertex at $\dim_{\mathbb{H}}\mathcal{M}_C = 1$.

```python
import mqtools as mq

sym4 = mq.Quiver("U(4)@-(1)")
step1 = mq.decorated_subtract(sym4, "A1")
next_slices = mq.DecoratedQuiverSubtraction(step1).find_subtractions().names
step2 = mq.decorated_subtract(step1, "2A1")
step3 = mq.decorated_subtract(step2, "A1")
print(
    f"Sym^4(C^2) - A1 (CB={step1.dim_cb}): "
    f"{str(step1).splitlines()[0]} -> next: {next_slices}"
)
print(f"After - 2A1     (CB={step2.dim_cb}): {str(step2).splitlines()[0]}")
print(f"Decorated merge (CB={step3.dim_cb}): {str(step3).splitlines()[0]}")
```

```text
Sym^4(C^2) - A1 (CB=3): (2){dec=1}@ - (1) =(2,1)= (1){dec=1} -> next: ['2A1', 'm']
After - 2A1     (CB=2): (1){dec=1} =(1,2)= (1) =(2,1)= (1){dec=1}
Decorated merge (CB=1): (1) =(4,1)= (1)
```

### 2.4 Orthosymplectic Subtraction, Inverse Addition & Affine Grassmannian Slices

Alternating $\mathrm{SO}$--$\mathrm{USp}$ quivers stratify under the orthosymplectic Kraft--Procesi rules ([arXiv:1711.02378](https://arxiv.org/abs/1711.02378); [arXiv:2107.00754](https://arxiv.org/abs/2107.00754)) in [`mq.subtract_quiver`](../reference/deformations.md#mqtools.subtract_quiver), rebalancing any excess difference with $\mathfrak{usp}(2)$ (or with $[\mathrm{SO}]$ and $[\mathrm{USp}]$ flavor boxes under flavor rebalancing). Here, `"b3_sub"` denotes the four-node chain `(SO(2)) - (USp(2)) - (SO(2)) - (USp(2))` without framing, of slice dimension $2n - 2 = 4$.

Subtracting `"b3_sub"` from $T[\mathrm{SO}(6)]$ lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ from $6$ to $2$. Both surviving gauge nodes have zero deficit.

```python
import mqtools as mq

t_so6 = mq.t_so_even(6)
os_after = mq.subtract_quiver(t_so6, "b3_sub")
print(
    f"OS T[SO(6)] - b3_sub: CB {t_so6.dim_cb} -> {os_after.dim_cb}, "
    f"status={os_after.status}"
)
print("Daughter quiver     :", str(os_after).splitlines()[0])
```

```text
OS T[SO(6)] - b3_sub: CB 6 -> 2, status=Good
Daughter quiver     : (SO(2)) - (USp(2)) - [SO(6)]
```

On quivers of unitary nodes, [`mq.add_slice`](../reference/deformations.md#mqtools.add_slice) ([arXiv:2109.07237](https://arxiv.org/abs/2109.07237)) inverts subtraction bottom-up by absorbing a $\mathrm{U}(1)$ rebalancing node into an elementary slice and checking that forward subtraction recovers the seed quiver. In turn, [`mq.affine_grassmannian_quiver`](../reference/deformations.md#mqtools.affine_grassmannian_quiver) builds the Braverman--Finkelberg--Nakajima (BFN) magnetic quiver ([arXiv:1604.03625](https://arxiv.org/abs/1604.03625); [arXiv:2102.06190](https://arxiv.org/abs/2102.06190)) for an affine Grassmannian slice $\overline{\mathcal{W}}_\mu^\lambda \subset \mathrm{Gr}_G$ from fundamental-coweight Dynkin labels $\lambda$ and $\mu$ (defaulting to $\mu = 0$ when `coweight_bottom` is omitted), solving $\mathbf{v} = C_{\mathfrak{g}}^{-1}(\lambda - \mu)$ with framing $N_i = \lambda_i$ so that $\dim_{\mathbb{H}}\mathcal{M}_C = \sum_i v_i = \langle \rho, \lambda - \mu \rangle$ equals five for $\lambda = [2, 0, 0]$ in $\mathrm{Gr}_{B_3}$.

```python
import mqtools as mq

seed = mq.t_su(3).subtract("A2", include_kleinian=True)
rebuilt = mq.add_slice(seed, "A2")
gr_b3 = mq.affine_grassmannian_quiver("B3", [2, 0, 0])
print(
    "add_slice A2 recovers T[SU(3)]:",
    rebuilt.is_isomorphic(mq.t_su(3).unframe(), include_rebalancing=False),
)
print("Gr_{B3} [2,0,0]:", str(gr_b3).splitlines()[0], f"(dim_CB={gr_b3.dim_cb})")
```

```text
add_slice A2 recovers T[SU(3)]: True
Gr_{B3} [2,0,0]: (1) =(1,2)= (2) - (2) - [U(2)] (dim_CB=5)
```

### 2.5 Direct Higgs-Branch Subtraction & Namikawa--Weyl Groups

We need not construct a 3d mirror in order to stratify $\mathcal{M}_H(Q)$ on a simply-laced quiver of unitary nodes. Direct Higgs-branch subtraction ([arXiv:2409.16356](https://arxiv.org/abs/2409.16356)) in [`mq.higgs_subtract`](../reference/deformations.md#mqtools.higgs_subtract) absorbs flavor boxes into a Crawley--Boevey $\mathrm{U}(1)$ vertex and applies Local Rules 1--3. Rule 1 splits an adjoint-looped gauge node into lower-rank looped pieces. Rules 2 and 3 instead subtract a multi-edge $A_{k-1}$ pair or a rescaled affine subquiver $m \cdot \Gamma^{(1)}$ of ADE type and contract the subtracted subquiver into a $\mathfrak{u}(m)$ vertex carrying an adjoint loop, before reframing residual edges to the Crawley--Boevey node. From the codimension-one Kleinian slices $\mathbb{C}^2 / \Gamma_{\mathfrak{g}_a}$ at the top of $\mathcal{M}_H(Q)$, [`mq.namikawa_weyl_group`](../reference/deformations.md#mqtools.namikawa_weyl_group) forms the Namikawa--Weyl reflection group $\mathcal{W}_{\text{NW}} = \prod_a \mathcal{W}(\mathfrak{g}_a)$, giving $\mathcal{W}(A_2) \cong S_3$ on $T[\mathrm{SU}(3)]$ and folding $D_4$ to $G_2$ ($\mathcal{W}(G_2) \cong D_6$ of order $12$) once three outer $\mathrm{U}(1)$ legs of $D_4^{(1)}$ carry a shared monodromy decoration.

On $T[\mathrm{SU}(3)]$, the top slice $A_2$ gives $\mathcal{W}(A_2) \cong S_3$. Decorating three outer legs of $D_4^{(1)}$ instead folds the slice to $G_2$ with $\mathcal{W}(G_2) \cong D_6$.

```python
import mqtools as mq

q_tsu3 = mq.t_su(3)
q_hb1 = mq.higgs_subtract(q_tsu3, "a2")
nw_tsu3 = mq.namikawa_weyl_group(q_tsu3, branch="higgs")
nw_g2 = mq.namikawa_weyl_group(
    mq.Quiver.affine("D4").set_decoration([1, 3, 4], label="a")
)
print(
    f"T[SU(3)] Higgs - a2: HB {q_tsu3.dim_hb} -> {q_hb1.dim_hb} "
    f"({str(q_hb1).splitlines()[0]})"
)
print("T[SU(3)] Namikawa--Weyl:", nw_tsu3)
print("Decorated G2 Namikawa--Weyl:", nw_g2)
```

```text
T[SU(3)] Higgs - a2: HB 3 -> 1 ([U(1)] - (1) - (1) - [U(1)])
T[SU(3)] Namikawa--Weyl: {'factors': ['S3'], 'slices': ['A2'], 'order': 6, 'label': 'S3'}
Decorated G2 Namikawa--Weyl: {'factors': ['D6'], 'slices': ['G2'], 'order': 12, 'label': 'D6'}
```

---

## 3. Hyperkähler Quotient Subtraction

Gauging a subgroup $G_F$ of the flavor symmetry acting on $\mathcal{M}_C(Q)$ forms the hyperkähler quotient (`arXiv:2308.05853`, `arXiv:2409.15419`, `arXiv:2503.19954`, `arXiv:2603.08774`) satisfying

$$
\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim G_F \, . \tag{2}
$$

### 3.1 Unitary $\mathrm{SU}(n)$ & Classical $\mathrm{SO}/\mathrm{USp}$ Leg Quotients

[`mq.available_quotients`](../reference/deformations.md#mqtools.available_quotients) and [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) select the quotient family matching $Q$ and $G_F$. For $\mathrm{SU}(n)$ leg chains on unitary quivers, [`UnitaryQuotientSubtraction`](../reference/deformations.md#mqtools.UnitaryQuotientSubtraction) subtracts $(2n - 1)$-node chains $(1)-(2)-\dots-(n)-\dots-(2)-(1)$ along external legs and rebalances with $\mathfrak{u}(1)$. Whenever inequivalent continuations cross a junction, the quotient splits into multiple intersecting cones returned as a [`QuiverUnion`](../reference/core.md#mqtools.QuiverUnion) (or as a list of cones when requested). Classical quotients on unitary quivers alter the junction itself. In [`ClassicalQuotientSubtraction`](../reference/deformations.md#mqtools.ClassicalQuotientSubtraction), a $\mathrm{USp}(2n)$ quotient splits the adjacent junction as $\mathfrak{u}(j) \mapsto \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$ into a $D$-type fork, lowering $\dim_{\mathbb{H}}\mathcal{M}_C$ on $E_8^{(1)} \sslash \mathrm{USp}(4)$ from $29$ to $19$ ($\dim \mathrm{USp}(4) = 10$). An $\mathrm{SO}(m)$ quotient instead doubles the lace factors incident to the junction into a $C$-type bond, as in $E_6^{(1)} \sslash \mathrm{SO}(3)$ at $\dim_{\mathbb{H}}\mathcal{M}_C = 8$.

Let us compute these quotients on $D_4^{(1)}$ and $E_{6,8}^{(1)}$ below.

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

### 3.2 Orthosymplectic Leg Quotients

On alternating $\mathrm{SO}/\mathrm{USp}$ quivers, [`OrthosymplecticQuotientSubtraction`](../reference/deformations.md#mqtools.OrthosymplecticQuotientSubtraction) (called through [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) or `q.quotient(...)`) subtracts alternating $\mathrm{SO}$--$\mathrm{USp}$ leg quivers for $G_F \in \{\mathrm{SU}(2), \mathrm{SU}(3), G_2, \mathrm{SO}(7)\}$, rebalancing the remaining nodes with a $\mathfrak{usp}(2)$ gauge node while preserving flavor boxes.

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

### 3.3 Multi-Cone Unions, Multi-Junction & Product-Group Quotients

A quotient chain that branches past one or more junctions (such as $D_4^{(1)} \sslash \mathrm{SU}(2)$, which splits into three $A_2^{(1)}$ cones in [arXiv:2308.05853](https://arxiv.org/abs/2308.05853), or the two-junction quotient $D_5^{(1)} \sslash \mathrm{SU}(2)$) decomposes the hyperkähler quotient into a union $\bigcup_{\alpha=1}^r \mathcal{C}_\alpha$ stored in [`QuiverUnion`](../reference/core.md#mqtools.QuiverUnion). Its Hilbert series follows by inclusion--exclusion over all intersections $\mathcal{C}_I = \bigcap_{\alpha \in I} \mathcal{C}_\alpha$, namely

$$
\mathrm{HS}_{\bigcup_{\alpha=1}^r \mathcal{C}_\alpha}(t) = \sum_{\emptyset \neq I \subseteq \{1,\dots,r\}} (-1)^{\lvert I \rvert - 1}\,\mathrm{HS}_{\mathcal{C}_I}(t) \, , \tag{3}
$$

where each intersection $\mathcal{C}_I$ is itself represented by a magnetic quiver so that shared singular strata are never overcounted.

```python
import mqtools as mq

qu_d4 = mq.quotient_subtract(mq.affine_dynkin_quiver("D4"), "SU(2)")
qu_d5 = mq.quotient_subtract(mq.affine_dynkin_quiver("D5"), "SU(2)")
print(
    f"D4^(1) /// SU(2): {qu_d4.n_cones} cones, dim_CB={qu_d4.dim_cb}, "
    f"HS={qu_d4.coulomb_hs(order=2)}"
)
print(
    f"Multi-junction D5^(1) /// SU(2): {qu_d5.n_cones} cones, "
    f"dim_CB={qu_d5.dim_cb}"
)
```

```text
D4^(1) /// SU(2): 3 cones, dim_CB=2, HS=1 + 9*t + 42*t**2
Multi-junction D5^(1) /// SU(2): 2 cones, dim_CB=4
```

We also gauge broader flavor families on $\mathcal{M}_C(Q)$ with [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract). Unitary $\mathrm{U}(n)$ quotients lower $\dim_{\mathbb{H}}\mathcal{M}_C$ by $n^2$. Anomalous half-flavor $\mathrm{USp}(2n) + \tfrac{1}{2}F$ quotients ([arXiv:2603.08774](https://arxiv.org/abs/2603.08774)), on the other hand, couple $\mathrm{USp}(2n)$ to one fundamental half-hypermultiplet of quaternionic dimension $n$. As a result, $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim\mathrm{USp}(2n) - n = 2n^2$, lowering $E_6^{(1)}$ from $11$ to $9$ at $n = 1$. Leg quotients by $\mathrm{SO}(m)$ on framed $\mathrm{SO}$--$\mathrm{USp}$ chains (`framed=True`, [arXiv:2503.19954](https://arxiv.org/abs/2503.19954)) extend leg subtraction to framed orthosymplectic theories. Product subgroups $\mathrm{SU}(n) \times \mathrm{SU}(n')$ and $\mathrm{U}(n) \times \mathrm{U}(n')$ ($n \ge n' \ge 1$) are handled in turn by [`ProductGroupQuotientSubtraction`](../reference/deformations.md#mqtools.ProductGroupQuotientSubtraction) ([arXiv:2610.38052](https://arxiv.org/abs/2610.38052)). Subtracting $[1, 2, \dots, n+n'-1, n-n', \dots, 1]$ from a leg of height $\ge 2n$ leaves a $\mathrm{U}(2n')$ node that symplectizes into $\mathrm{USp}(2n')$ while keeping the remaining fork balanced. On $E_8^{(1)}$, gauging $\mathrm{SU}(3) \times \mathrm{SU}(2)$ lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ from $29$ to $18$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 8 + 3 = 11$).

```python
import mqtools as mq

e6 = mq.affine_dynkin_quiver("E6")
q_u2 = mq.quotient_subtract(e6, "U(2)")
q_usp_hf = mq.quotient_subtract(e6, "USp(2)+1/2F")
q_fos = mq.quotient_subtract(mq.t_so_even(8), "SO(4)", framed=True)
pg_e8 = mq.ProductGroupQuotientSubtraction(mq.affine_dynkin_quiver("E8"))
q_prod = pg_e8.apply_subtraction("SU(3)xSU(2)")
print(
    f"E6^(1) /// U(2): CB={q_u2.dim_cb} | "
    f"E6^(1) /// USp(2)+1/2F: CB={q_usp_hf.dim_cb}"
)
print(
    f"Framed T[SO(8)] /// SO(4): CB={q_fos.dim_cb} | "
    f"E8^(1) /// SU(3)xSU(2): CB={q_prod.dim_cb}"
)
```

```text
E6^(1) /// U(2): CB=7 | E6^(1) /// USp(2)+1/2F: CB=9
Framed T[SO(8)] /// SO(4): CB=6 | E8^(1) /// SU(3)xSU(2): CB=18
```

![Decorated Subtraction and Product-Group Symplectization Quotients](../assets/images/decorated_and_product_quotients.png)

> **Diagrammatic Rules & Scope (`BaseQuotientSubtraction`)**:
>
> - **External Leg, Multi-Junction & Union Rules**: Every quotient family enforces $\deg_{\text{gauge}}(v_{\text{leaf}}) = 1$ at the boundary leaf (*External Leg Rule*) and follows continuations past one or more multivalent junctions (`allow_multi_junction=True`). When distinct continuations branch past a junction, [`mq.quotient_subtract`](../reference/deformations.md#mqtools.quotient_subtract) returns a [`QuiverUnion`](../reference/core.md#mqtools.QuiverUnion) with intersection quivers (*Union Rule*), a list of cone quivers under `return_all=True`, or a disconnected [`Quiver`](../reference/quiver.md#mqtools.Quiver) under `return_union=False`.
> - **Diagrammatic scope**: These rules target linear-leg and star-shaped quivers so that incomplete Higgsing is avoided; `mqtools` does not verify by Gröbner-basis elimination that the moment map defines a complete intersection.

---

## 4. Fayet--Iliopoulos Deformations & RG Flows

Let us now turn to complex FI parameters $\zeta_i$ switched on over a subset $\mathcal{A}$ of unitary gauge nodes $\mathrm{U}(N_i)$. Non-zero FI couplings shift the complex moment-map equations on $\mathcal{M}_H(Q)$ and drive an RG flow $Q \to Q_{\text{IR}}$ between $3\text{d}\ \mathcal{N}=4$ SCFTs satisfying

$$
\sum_{i \in \mathcal{A}} \zeta_i N_i = 0 \, , \qquad N_i' = N_i - m\,t_i \, , \qquad w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m} \in \mathbb{Z}_{\ge 0} \, , \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0 \, . \tag{4}
$$

Here, $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ remains unchanged at every step. Unlike Kraft--Procesi subtraction (1), the condition $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ allows us to subtract rescaled connected subquivers $m \cdot T$ that need not be good (such as finite Dynkin quivers $A_\ell$, $D_\ell$, or $E_{6,7,8}$ whose endpoints have excess $e_i = -1$) at multiplicity $m \ge 1$ while rebalancing with $\mathfrak{u}(m)$ (`arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`). [`QuiverDeformer`](../reference/deformations.md#mqtools.QuiverDeformer) provides two modes:

1. **Mode 1: Node-Targeted Unitary FI Rules (`deform_fi` and `deform_quiver`)**: Given $\lvert \mathcal{A} \rvert \ge 2$ unitary node indices (or `{node: zeta}` weights) in `fi_nodes`, `QuiverDeformer.deform_fi` applies the unitary FI subtraction rules:
    - *Two-node flows for $(m, m)$, $(m, 2m)$ & general $(N_u, N_v)$*: Subtracts $m \cdot A_\ell$ along a chordless chain of rank $\ge m$ or follows a spine of rank $\ge 2m$ into a $D_\ell$ fork; for general $(N_u, N_v)$ and multi-edges $m_{ij}$, it tracks the Kac--Tits loop number $\ell_c(\mathbf{t}) = 1 - \sum_{i \in V_T} (1 - \ell_i)\,t_i^2 + \sum_{\{i,j\} \subset V_T} m_{ij}\,t_i t_j$.
    - *Three-node balanced ($2N_b = N_u + N_w$) & additive ($N_u + N_v = N_w$) flows*: Factors the RG flow into two sequential $A_3 + D_\ell$ or $A_{\ell_1} + A_{\ell_2}$ subtractions, holding the first rebalancing node $\mathfrak{u}(m_1)$ frozen (`freeze_rebalancing=True`) so that the second rebalancing node $\mathfrak{u}(m_2)$ attaches no spurious edges to it.
    - *Four-node trivalent junction ($2N_b = N_a + N_c + N_d$)*: Runs three sequential $A_3$ subtractions through the central junction $b$ with multiplicities $m_1 = N_a + N_c - N_b$ and $(m_2, m_3) = (N_b - N_a, N_b - N_c)$, keeping both $\mathfrak{u}(m_1)$ and $\mathfrak{u}(m_2)$ frozen.
2. **Mode 2: Scaled-Dynkin Subquiver Search (`available_deformations` and `DeformerDiagram`)**: When `fi_nodes` is omitted, `mqtools` scans connected subquivers for single-step subtractions $m \cdot T$ ($m \ge 1$) of finite Dynkin quivers ($A_n \dots G_2$), including affine quivers ($A_n^{(1)} \dots G_2^{(1)}$) whenever `include_affine=True` and `fi_only=False`, and keeps only $\mathfrak{u}(m)$-rebalanced transitions conserving $\Delta \dim_{\mathbb{H}} \mathcal{M}_H(Q) = 0$ (`check_hb=True`).

### 4.1 Two-Node, Multi-Node Frozen-Rebalancing & Affine Chain FI Flows

Let us compare abelian and non-abelian FI deformations on two-node quivers with a triple bond. Deforming `(1)=3=(1)` on both nodes with [`mq.deform_quiver`](../reference/deformations.md#mqtools.deform_quiver) gives Kac--Tits loop number $\ell_c(1, 1) = 1 - 2 + 3 = 2$ at $m = 1$, decoupling two free hypermultiplets (`arXiv:2507.13434`), whereas `(2)=3=(2)` at $m = 2$ keeps those two multiplets as adjoint loops on a $\mathfrak{u}(2)$ rebalancing node.

Multi-node flows require freezing intermediate rebalancing vertices. Starting from $E_8^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 29$), a three-node FI flow with `reset_flags=False` reaches $E_7^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 17$) in two frozen steps, and clearing the rebalancing flag before a second three-node step reaches $E_6^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 11$) at constant $\dim_{\mathbb{H}}\mathcal{M}_H = 1$. We can also deform a star quiver satisfying $2N_b = N_a + N_c + N_d$ at four junction nodes, which runs the three-step $A_3$ cascade in one call and lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ from $46$ to $30$ at $\dim_{\mathbb{H}}\mathcal{M}_H = 2$, while `.to_tikz(node_color=...)` shades the FI and rebalancing nodes.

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

### 4.2 Scaled-Dynkin Subquiver Search (`available_deformations`)

When the FI nodes are not fixed in advance, [`mq.available_deformations`](../reference/deformations.md#mqtools.available_deformations) scans $Q$ for all single-step subtractions $m \cdot T$ of Dynkin quivers conserving $\dim_{\mathbb{H}}\mathcal{M}_H$. On $2 \cdot E_6^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 23$), this scan finds $20$ transitions over six finite Dynkin types from $A_1$ to $E_6$. Setting `unit_ranks=True` includes unit-rank $(1, \dots, 1)$ quivers of type $D_\ell$ or $E_\ell$ (such as $D_4^{(1)} \to A_2^{(1)}$), while `return_all=True` collects all inequivalent vacua when an FI deformation on a cyclic quiver admits distinct chordless paths.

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

> **Scope & Consistency Warnings (`QuiverDeformer` & `MqtoolsWarning`)**:
>
> - **Single-step scans vs. multi-step FI cascades (`unit_ranks`)**: Both `available_deformations` and `DeformerDiagram` test single-step subtractions $m \cdot T$ of rescaled subquivers, rejecting bad parent and daughter quivers unless `allow_bad_quivers=True` or `allow_bad_leaves=True` is passed. They accept `unit_ranks` (`False`, `True`, or `"both"`) for finite $D_\ell$ and $E_\ell$ quivers of unit rank and require $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$. Multi-step flows (three- and four-node rules together with $\lvert \mathcal{A} \rvert \ge 5$ partition flows and `{node: zeta}` weights) are run through `deform_quiver` or `QuiverDeformer.deform_fi`.
> - **Kac--Tits loops, `free_hypers` & complete Higgsing**: For a two-node FI deformation on `(u, v)` of ranks $(N_u, N_v)$ or a multi-edge subquiver, `QuiverDeformer` computes $\ell_c(\mathbf{t})$. When $m \ge 2$, $\ell_c(\mathbf{t})$ attaches adjoint self-loops on $\mathfrak{u}(m)$. For $m = 1$ (or when a $\mathfrak{u}(N \ge 2)$ node with adjoint loops drops to $\mathfrak{u}(1)$), neutral singlets accumulate in `q.free_hypers` and can be stripped with `q.interacting_quiver()`, while complete Higgsing in the abelian case gives `Quiver([], free_hypers=h)`. Orthosymplectic FI deformations are not implemented yet.
> - **Non-divisible rebalancing excess warning**: Automated scans and `deform_fi` cascades require $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$, accounting for the $N \ge 2 \to N = 1$ adjoint-loop shift and non-simply-laced charges $(w, 1, k_i)$. Using `QuiverDeformer.apply_subtraction` with a node map and `strict_divisibility=False` issues an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) on non-divisible remainders; passing a quotient group such as `"SU(2)"` to `deform()` likewise issues a warning pointing to `quotient()`.
> - **Search bounds & truncation warnings**: On cycle-rich or high-rank quivers, `QuiverDeformer` caps chordless-path enumeration at `max_paths = 64`, branch-and-bound visits at `max_visits = 60_000`, and memoized cascade states at `max_states = 256`, issuing an `MqtoolsWarning` whenever a bound truncates the search. Subset-partition searches on list `fi_nodes` inputs are restricted to $\lvert \mathcal{A} \rvert \le 10$ ($2^{\lvert \mathcal{A} \rvert - 1} \le 512$ subsets) and raise `ValueError` for $\lvert \mathcal{A} \rvert > 10$ unless `{node: zeta}` weights are given.
> - **Higgs-branch dimension check (`check_hb=True`)**: Conservation of $\dim_{\mathbb{H}}\mathcal{M}_H$ uses the complete-Higgsing formula `dim_hb` ($n_H - n_V + \delta_{\text{decouple}} + h_{\text{free}}$) as a combinatorial check rather than a proof in commutative algebra. On an unframed subquiver with $n_H - n_V < 0$, `dim_hb` returns `None` and issues an `MqtoolsWarning`, which can be muted with `warn=False` or [`mq.mute_warnings()`](../reference/core.md#mqtools.mute_warnings).
