# 2. Quiver Topology, Balance, and Automorphisms

From the combinatorics of a 3d $\mathcal{N}=4$ [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$, one can determine its Gaiotto--Witten balance class, moduli-space dimensions, and diagram automorphisms before computing a Hilbert series. At each gauge vertex $v$, the effective hypermultiplet count fixes the node excess $e_v$ and tests whether monopole operators satisfy the unitarity bound $\Delta(\vec{m}) > 1/2$. Cartan ranks and representation dimensions likewise fix $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ and $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ once decoupled $\mathrm{U}(1)$ factors are accounted for. On star-shaped quivers, linear tails encode the partitions $\rho^{(a)}$ of $T_{\rho^{(a)}}[G]$ legs, whereas vertex permutations preserving all group labels and edge multiplicities form the automorphism group $\mathrm{Aut}(Q)$. We also compare labeled quivers up to vertex relabeling using Weisfeiler--Lehman color refinement and VF2 isomorphism checks.

---

## 1. Node Excess for Classical and Exceptional Algebras

We compute the excess of each gauge node $v \in V_{\text{gauge}}(Q)$ with Lie algebra $\mathfrak{g}_v$ coupled to $N_{f,v}^{\text{eff}}$ fundamental hypermultiplets (or $2N_{f,v}^{\text{eff}}$ half-hypermultiplets) using `compute_excess(q)` (`q.excess`), which gives

$$
e_v = \begin{cases}
N_{f,v}^{\text{eff}} - 2N_v & \text{if } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
N_{f,v}^{\text{eff}} - 2N_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{su}(N_v), \\
N_{f,v}^{\text{eff}} - N_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
N_{f,v}^{\text{eff}} - 2r_v - 1 & \text{if } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
N_{f,v}^{\text{eff}} - s(\mathfrak{g}_v) & \text{if } \mathfrak{g}_v \in \{\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8\} \, ,
\end{cases} \tag{1}
$$

where $(s(\mathfrak{g}_2), s(\mathfrak{f}_4), s(\mathfrak{e}_6), s(\mathfrak{e}_7), s(\mathfrak{e}_8)) = (4, 3, 4, 3, 2)$. A node with $e_v = 0$ is called balanced. Nodes with $e_v > 0$ are overbalanced, whereas nodes with $e_v < 0$ are underbalanced. Whenever the defining representation is self-conjugate (for $\mathfrak{so}$ and $\mathfrak{usp}$ as well as $\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_7, \mathfrak{e}_8$), bifundamentals enter as half-hypermultiplets so that $N_{f,v}^{\text{eff}} = \frac{1}{2}N_{\text{half},v}^{\text{eff}}$. Self-loops shift this count further: on $\mathfrak{u}(N)$ with $N \ge 2$, an adjoint hypermultiplet adds $2N$, while antisymmetric $\Lambda^2$ and symmetric $\mathrm{Sym}^2$ loops add $N - 1$ and $N + 1$ (determinant matter adds $1$, whereas an adjoint loop on $\mathfrak{u}(1)$ carries zero charge and adds $0$).

![Node Excess and Balance](../assets/images/node_excess_balance.png)

### 1.1 Unitary and Special Unitary Nodes

Balance ($e_v = 0$) requires $N_{f,v}^{\text{eff}} = 2N_v$ on $\mathfrak{u}(N_v)$ and $N_{f,v}^{\text{eff}} = 2N_v - 1$ on $\mathfrak{su}(N_v)$; coupling $\mathrm{U}(2)$ to an adjoint loop and two fundamentals gives $e_0 = 2$.

```python
import mqtools as mq

for label, spec in [
    ("T[SU(4)]", "(1)-(2)-(3)-[4]"),
    ("SU(3) N_f=5", "(SU(3))-[5]"),
    ("U(2)@ - [2]", "(2)@-[2]"),
]:
    q = mq.Quiver(spec)
    print(f"{label:<12} -> excess = {q.excess}, status = {q.status!r}")
```

```text
T[SU(4)]     -> excess = {0: 0, 1: 0, 2: 0}, status = 'Good'
SU(3) N_f=5  -> excess = {0: 0}, status = 'Good'
U(2)@ - [2]  -> excess = {0: 2}, status = 'Good'
```

### 1.2 Orthosymplectic and Exceptional Nodes

Since each half-hypermultiplet contributes $\frac{1}{2}$ per flavor index, $\mathrm{SO}(4) - [\mathrm{USp}(6)]$ is balanced with $e_0 = 3 - 4 + 1 = 0$, just as $G_2$ coupled to four fundamentals satisfies $e_0 = 4 - s(\mathfrak{g}_2) = 0$. Replacing $[\mathrm{USp}(6)]$ by a $\mathrm{USp}(4)$ gauge node lowers the $\mathrm{SO}(4)$ excess to $e_0 = -1$.

```python
import mqtools as mq

for label, spec in [
    ("SO(4)-USp(4)-[SO(6)]", "(SO(4))-(USp(4))-[SO(6)]"),
    ("SO(4)-[USp(6)]", "(SO(4))-[USp(6)]"),
    ("G2-[4]", "(G2)-[4]"),
]:
    q = mq.Quiver(spec)
    print(f"{label:<22} -> excess = {q.excess}, status = {q.status!r}")
```

```text
SO(4)-USp(4)-[SO(6)]   -> excess = {0: -1, 1: 0}, status = 'Bad'
SO(4)-[USp(6)]         -> excess = {0: 0}, status = 'Good'
G2-[4]                 -> excess = {0: 0}, status = 'Good'
```

---

## 2. Good, Ugly, and Bad Quivers (`classify_quiver`)

From (1), `classify_quiver(q)` (`q.status`) checks whether monopole operators satisfy the unitarity bound $\Delta(\vec{m}) > 1/2$ ([arXiv:0807.3720](https://arxiv.org/abs/0807.3720)). A quiver is good (`Good`) when every gauge node satisfies $e_v \ge 0$ (shifted to $e_v \ge -1/2$ on $\mathrm{Spin}(2)$ and $\mathrm{Pin}^{\pm}(2)$) and every non-zero flux has $\Delta(\vec{m}) > 1/2$. It is ugly (`Ugly`) when $\Delta(\vec{m}) \ge 1/2$ everywhere with at least one flux saturating $\Delta = 1/2$, where a twisted hypermultiplet decouples; this occurs either at a single node ($e_v = -1$ on $\mathfrak{u}(N_v)$, or $-1 < e_v < 0$ on $\mathfrak{su}$, $\mathfrak{so}$, and $\mathfrak{usp}$) or on a collective flux supported on a balanced subquiver ([arXiv:1309.2657](https://arxiv.org/abs/1309.2657), [arXiv:1408.6835](https://arxiv.org/abs/1408.6835)). Any flux with $\Delta(\vec{m}) \le 0$ makes the theory bad (`Bad`). Examples include nodes with $e_v < -1$ on $\mathfrak{u}(N_v)$ ($e_v \le -1$ on $\mathfrak{su}, \mathfrak{so}, \mathfrak{usp}$, or $e_v < 0$ on $\mathfrak{g}_2$--$\mathfrak{e}_8$) as well as uncharged $\mathrm{U}(1)$ factors outside $\mathrm{U}(1)_{\text{diag}}$ and subgraphs where adjacent $\mathrm{SO}(N \ge 3)$ or $\mathrm{USp}(2r)$ nodes do not alternate and carry $\Delta \le 0$ diagonal fluxes.

![Good, Ugly, and Bad Transitions](../assets/images/good_ugly_bad_transition.png)

### 2.1 Balance Transitions in $\mathrm{U}(2)$ SQCD

Let us check `q.status` on $\mathrm{U}(2) - [\mathrm{U}(N_f)]$ for $N_f \in \{4, 3, 2\}$, where $e_0 = N_f - 4$ steps from $0$ down to $-2$.

```python
import mqtools as mq

for spec in ["(2)-[4]", "(2)-[3]", "(2)-[2]"]:
    q = mq.Quiver(spec)
    with mq.mute_warnings():
        print(
            f"{spec:<8} -> excess={q.excess}, status={q.status!r}, "
            f"(good, ugly, bad)={(q.is_good, q.is_ugly, q.is_bad)}"
        )
```

```text
(2)-[4]  -> excess={0: 0}, status='Good', (good, ugly, bad)=(True, False, False)
(2)-[3]  -> excess={0: -1}, status='Ugly', (good, ugly, bad)=(False, True, False)
(2)-[2]  -> excess={0: -2}, status='Bad', (good, ugly, bad)=(False, False, True)
```

### 2.2 Collective $\Delta = 1/2$ Monopoles on Instanton Quivers

On the unframed quiver for two $E_6$ instantons ([arXiv:1408.6835](https://arxiv.org/abs/1408.6835)), every node has non-negative excess ($e_1 = 1$ and $e_v = 0$ elsewhere), so `mq.validate_excess(q_inst)` gives `True`, yet a collective monopole supported on the $k = 2$ $E_6^{(1)}$ subquiver saturates $\Delta = 1/2$ and leads `classify_quiver` to return `'Ugly'`.

```python
import mqtools as mq

q_inst = mq.Quiver(
    [1, 2, 4, 6, 4, 2, 4, 2],
    [
        (0, 1, 1),
        (1, 2, 1),
        (2, 3, 1),
        (3, 4, 1),
        (4, 5, 1),
        (3, 6, 1),
        (6, 7, 1),
    ],
)
print("Local excesses:", q_inst.excess)
print(
    "Classification:",
    q_inst.status,
    "| validate_excess =",
    mq.validate_excess(q_inst),
    "| dims =",
    (q_inst.coulomb_dim, q_inst.higgs_dim),
)
```

```text
Local excesses: {0: 0, 1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}
Classification: Ugly | validate_excess = True | dims = (24, 2)
```

### 2.3 Diagonal Monopoles on Non-Alternating Orthosymplectic Chains

When two $\mathrm{SO}(N \ge 3)$ or $\mathrm{USp}(2r)$ gauge nodes are adjacent without alternation, $e_v \ge 0$ alone does not rule out $\Delta \le 0$ fluxes ([arXiv:0807.3720](https://arxiv.org/abs/0807.3720), Section 5.2). In $[\mathrm{SO}(2)] - \mathrm{USp}(2) \stackrel{2}{=} \mathrm{USp}(2) - [\mathrm{SO}(2)]$, both symplectic nodes have $e_v = 0$. The diagonal flux $\vec{m} = (1, 1)$ cancels the root contribution of the vector multiplets against one bifundamental hypermultiplet ($2$ half-hypermultiplets) and gives $\Delta(1, 1) = 0$, so `classify_quiver` marks the quiver `'Bad'`. Increasing the middle multiplicity to $4$ restores $\Delta(\vec{m}) > 1/2$, while $\mathrm{SO}(2) - \mathrm{SO}(2)$ has no positive roots and remains `'Good'`.

```python
import mqtools as mq

for label, spec in [
    ("Balanced USp(2)=2=USp(2)", "[SO(2)]-(USp(2))=2=(USp(2))-[SO(2)]"),
    ("Overbalanced =4= chain", "(SO(2))-(USp(2))=4=(USp(2))-(SO(2))"),
    ("Abelian SO(2)-SO(2)", "(SO(2))-(SO(2))"),
]:
    q = mq.Quiver(spec)
    print(f"{label:<24} -> excess = {q.excess}, status = {q.status!r}")
```

```text
Balanced USp(2)=2=USp(2) -> excess = {1: 0, 2: 0}, status = 'Bad'
Overbalanced =4= chain   -> excess = {0: 0, 1: 2, 2: 2, 3: 0}, status = 'Good'
Abelian SO(2)-SO(2)      -> excess = {0: 0, 1: 0}, status = 'Good'
```

---

## 3. Moduli-Space Dimensions (`dim_cb` and `dim_hb`)

### 3.1 Coulomb-Branch Dimension and $\mathrm{U}(1)$ Decoupling (`dim_cb`)

`mq.dim_cb(q)` (`q.coulomb_dim`) computes the quaternionic dimension of the Coulomb branch from

$$
\dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} \mathrm{rk}(\mathfrak{g}_v) - n_{\text{decouple}} \, , \tag{2}
$$

where $n_{\text{decouple}}$ counts unframed components of unitary gauge nodes carrying no charged self-loops (and satisfying $r_v / r_u = q_u / q_v$ around any non-simply-laced cycle). Each such component has one decoupled $\mathrm{U}(1)_{\text{diag}}$ factor.

```python
import mqtools as mq

q_framed = mq.Quiver("(1)-(2)-[3]")
q_aff = mq.affine_dynkin_quiver("A2", k=2)
print("Framed T[SU(3)] dim_cb :", mq.dim_cb(q_framed))
print(
    "Unframed 2*A_2^(1)     : sum(ranks) =",
    sum(q_aff.ranks.values()),
    "-> dim_cb =",
    mq.dim_cb(q_aff),
)
```

```text
Framed T[SU(3)] dim_cb : 3
Unframed 2*A_2^(1)     : sum(ranks) = 6 -> dim_cb = 5
```

### 3.2 Higgs-Branch Dimension and Complete Higgsing (`dim_hb`)

Assuming complete Higgsing at generic vacua, `mq.dim_hb(q)` (`q.higgs_dim`) computes the quaternionic dimension of the Higgs branch as

$$
\dim_{\mathbb{H}}\mathcal{M}_H(Q) = \sum_{e \in E} n_{H}(e) + \sum_{h \in H} n_{H}(h) + \sum_{v \in V_{\text{gauge}}} \left(n_{H,\text{self}}(v) - \dim \mathfrak{g}_v\right) + n_{\text{decouple}} + h_{\text{free}} \, . \tag{3}
$$

Here, $n_H(e)$ and $n_H(h)$ count full hypermultiplets on edges and hyperedges, while $h_{\text{free}}$ counts free hypermultiplets (`q.free_hypers`). Two obstructions can invalidate (3). When the net matter count falls below $\sum_v \dim \mathfrak{g}_v - n_{\text{decouple}}$, an unbroken subgroup of $G$ survives at generic points, whereas directed edges with $\lvert q_v \rvert > 1$ on non-abelian nodes represent folded quivers without a Lagrangian Higgs branch in 3d ([arXiv:1408.6835](https://arxiv.org/abs/1408.6835), [arXiv:2005.05273](https://arxiv.org/abs/2005.05273), [arXiv:2107.00754](https://arxiv.org/abs/2107.00754)). In both cases, `dim_hb` issues an `MqtoolsWarning` (unless `warn=False` is passed) and returns `None`.

```python
import mqtools as mq

q_tsu4 = mq.Quiver("(1)-(2)-(3)-[4]")
q_free = mq.Quiver("(1)-[2]", free_hypers=2)
q_unhiggsed = mq.Quiver("(3)-[2]")
print("T[SU(4)] dim_hb         :", mq.dim_hb(q_tsu4))
print("SQED(2) + 2 free hypers :", mq.dim_hb(q_free))
print("Incomplete Higgsing     :", mq.dim_hb(q_unhiggsed, warn=False))
```

```text
T[SU(4)] dim_hb         : 6
SQED(2) + 2 free hypers : 3
Incomplete Higgsing     : None
```

---

## 4. Star-Shaped Quivers and $T_\rho[G]$ Partitions

Many 3d mirrors of 4d $\mathcal{N}=2$ Class $\mathcal{S}$ theories and 5d SCFTs take the form of star-shaped quivers made of linear $T_{\rho^{(a)}}[G]$ tails glued at a central node.

![Star and Cyclic Topologies](../assets/images/star_and_cyclic_topologies.png)

### 4.1 Star Quivers, Central Nodes, and $E_n$ Leg Lengths

We test whether $Q$ is a connected tree with at most one vertex of degree three or higher using `is_star_shaped(q)`, whose hub index is returned by `find_center_node(q)`. Sorting branch lengths with `get_legs_lengths(q)` allows `is_e_shaped(q, algebra)` to check whether the leg lengths match those of a finite $E_6$--$E_8$ diagram.

```python
import mqtools as mq

q_e6_fin = mq.dynkin_quiver("E6")
q_e6_aff = mq.affine_dynkin_quiver("E6")
print(
    "Finite E_6 : star =",
    q_e6_fin.is_star_shaped(),
    "| legs =",
    q_e6_fin.get_legs_lengths(),
    "| E6 =",
    q_e6_fin.is_e_shaped("E6"),
)
print(
    "Affine E_6 : center =",
    q_e6_aff.find_center_node(),
    "| legs =",
    q_e6_aff.get_legs_lengths(),
)
```

```text
Finite E_6 : star = True | legs = [1, 2, 2] | E6 = True
Affine E_6 : center = 2 | legs = [2, 2, 2]
```

### 4.2 Extracting Leg Partitions and Scaled Affine Quivers

We reconstruct the partition $\rho^{(a)}$ along each $T_{\rho^{(a)}}[G]$ leg of a star quiver with `get_generating_partitions(q)`, while `is_scaled_affine(q)` checks whether $Q$ is an integer multiple $k\,\mathfrak{g}^{(1)}$ ($k > 1$) of an affine Dynkin quiver.

```python
import mqtools as mq

q_e6_aff = mq.affine_dynkin_quiver("E6")
q_scaled = mq.affine_dynkin_quiver("E6", k=3)
print("Affine E_6^(1) partitions:", q_e6_aff.get_generating_partitions())
print("3 * E_6^(1) scaled affine:", q_scaled.is_scaled_affine())
```

```text
Affine E_6^(1) partitions: [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
3 * E_6^(1) scaled affine: True
```

---

## 5. Graph Isomorphism and Weisfeiler--Lehman Hashes

`get_wl_hash(q)` computes a Weisfeiler--Lehman color-refinement hash from the group data $(G_v, r_v, N_v)$ and flavor indicator of each vertex together with all directed edge charges. Equal hashes give a fast necessary check before `are_isomorphic` (`q1.is_isomorphic(q2)`) verifies graph isomorphism by VF2 matching (with `include_rebalancing=False` ignoring rebalancing markers from quiver subtraction), whereas `q1.equals(q2, up_to_isomorphism=False)` compares vertices in their given numbering.

```python
import mqtools as mq

q1 = mq.Quiver("(1)-(2)-(3)-[4]")
q2 = mq.Quiver(["[4]", 3, 2, 1], [(0, 1, 1), (1, 2, 1), (2, 3, 1)])
print("WL hash match :", mq.get_wl_hash(q1) == mq.get_wl_hash(q2))
print("VF2 isomorphic:", q1.is_isomorphic(q2, include_rebalancing=False))
print("Exact equality:", q1.equals(q2, up_to_isomorphism=False))
```

```text
WL hash match : True
VF2 isomorphic: True
Exact equality: False
```

---

## 6. Diagram Automorphisms and Subgroup Enumeration

A quiver $Q$ can admit a finite group of diagram automorphisms $\mathrm{Aut}(Q)$ permuting vertices that share the same group label and rank together with all edge multiplicities. Each subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ defines a wreathed quiver $Q \rtimes \Gamma$ whose Hilbert series is computed by `q.wreathed_hs` ([Guide 07](07_wreathing.md)).

![Automorphism Benchmarks](../assets/images/automorphism_benchmarks.png)

### 6.1 Diagram Automorphism Groups (`get_symmetries`)

With `get_symmetries(q)` (`q.symmetries`), we obtain $\mathrm{Aut}(Q)$ as a `SymmetryGroup` recording its group name and order while separating fixed vertices from permuted leg orbits. On $D_4^{(1)}$, $\mathrm{Aut}(D_4^{(1)}) \cong S_4$ of order $24$ fixes the central $\mathrm{U}(2)$ node and permutes the four outer $\mathrm{U}(1)$ legs.

```python
import mqtools as mq

q_d4_aff = mq.affine_dynkin_quiver("D4")
sym = q_d4_aff.get_symmetries()
print("Group :", sym.name, "| order =", sym.order)
print("Fixed :", sym.fixed_nodes, "| permuted legs =", sym.legs)
```

```text
Group : S4 | order = 24
Fixed : [2] | permuted legs = [(0, 1, 3, 4)]
```

### 6.2 Subgroups of $\mathrm{Aut}(Q)$ (`find_all_subgroups` and `SubgroupList`)

`find_all_subgroups(q)` enumerates all subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$ in a [`SubgroupList`](../reference/core.md#mqtools.SubgroupList) ordered by $\lvert \Gamma \rvert$, where `.representatives()` picks one [`SymmetryGroup`](../reference/core.md#mqtools.SymmetryGroup) per isomorphism class. On $D_4^{(1)}$, $S_4$ has $30$ subgroups in total.

```python
import mqtools as mq

q_d4_aff = mq.affine_dynkin_quiver("D4")
subgroups = q_d4_aff.find_all_subgroups()
print("Total closed subgroups:", len(subgroups))
for rep_sg in subgroups.representatives():
    print(
        f"  {rep_sg.name:<7} (order {rep_sg.order:>2}): {rep_sg.cycle_strings()[:3]}"
    )
```

```text
Total closed subgroups: 30
  1       (order  1): ['id']
  Z2      (order  2): ['id', '(0 1)']
  Z3      (order  3): ['id', '(0 1 3)', '(0 3 1)']
  Z4      (order  4): ['id', '(0 1 3 4)', '(0 4 3 1)']
  Z2 x Z2 (order  4): ['id', '(0 1)', '(3 4)']
  S3      (order  6): ['id', '(0 1)', '(0 1 3)']
  D4      (order  8): ['id', '(0 1 3 4)', '(0 3)']
  A4      (order 12): ['id', '(0 1 3)', '(0 1 4)']
  S4      (order 24): ['id', '(0 1)', '(0 1 3)']
```

### 6.3 Conjugacy Classes, Normal Subgroups, and Custom Generators

Isomorphic subgroups $\Gamma_1 \cong \Gamma_2 \subseteq \mathrm{Aut}(Q)$ in distinct conjugacy classes act with different cycle structures on $Q$ and therefore define inequivalent wreathed theories ([arXiv:2005.05273](https://arxiv.org/abs/2005.05273)). On $D_4^{(1)}$, the four $\mathbb{Z}_2 \times \mathbb{Z}_2$ subgroups of $S_4$ split into the normal Klein four-group (`"normal_klein"`, generated by double transpositions of all four legs) and three non-normal copies (`"non_normal_klein"`). Normality $g \Gamma g^{-1} = \Gamma$ is checked with `is_normal_in`, while `generate_subgroup` constructs a `SymmetryGroup` from cycle generators.

```python
import mqtools as mq

q_d4_aff = mq.affine_dynkin_quiver("D4")
sym = q_d4_aff.symmetries
subs = q_d4_aff.subgroups
klein_normal = subs["normal_klein"]
klein_non_normal = subs["non_normal_klein"]
custom_z2 = mq.generate_subgroup([[(0, 1), (3, 4)]], nodes=q_d4_aff)
print(
    "Normal V_4   :",
    klein_normal,
    "| normal =",
    klein_normal.is_normal_in(sym),
)
print(
    "Non-normal V_4:",
    klein_non_normal.is_normal_in(sym),
    "| Generated Z_2:",
    custom_z2,
)
```

```text
Normal V_4   : SymmetryGroup(Z2 x Z2, order=4: [id, (0 1)(3 4), (0 3)(1 4), (0 4)(1 3)]) | normal = True
Non-normal V_4: False | Generated Z_2: SymmetryGroup(Z2, order=2: [id, (0 1)(3 4)])
```
