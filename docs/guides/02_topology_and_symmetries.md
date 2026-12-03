# 2. Quiver Topology, Balance & Automorphisms

In this guide, we study the graph-theoretic and physical invariants that characterize a magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$ prior to computing its Hilbert series or Hasse diagram. For any quiver, `mqtools` determines the excess vector $\vec{e}$, the Gaiotto--Witten balance class (`'Good'`, `'Ugly'`, or `'Bad'`), and the quaternionic dimensions $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ and $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ of the Coulomb and Higgs branches. We also show how to extract star-leg partitions, compute Weisfeiler--Lehman isomorphism hashes, and enumerate the discrete automorphism group $\mathrm{Aut}(Q)$.

---

## 1. Node Excess & Balance for Classical and Exceptional Algebras

Let us first consider the excess number $e_v$ of each gauge node $v \in V_{\text{gauge}}(Q)$, computed by `compute_excess(q)` and stored in `q.excess` and `q.balances`. Summing the effective fundamental hypermultiplet index contributed by all incident bifundamental edges, `@` self-loops, and multi-node hyperedges, $e_v$ is given by

$$
e_v = \begin{cases}
N_{f,v}^{\text{eff}} - 2N_v & \text{if } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
N_{f,v}^{\text{eff}} - 2N_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{su}(N_v), \\
N_{f,v}^{\text{eff}} - N_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
N_{f,v}^{\text{eff}} - 2r_v - 1 & \text{if } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
N_{f,v}^{\text{eff}} - s(\mathfrak{g}_v) & \text{if } \mathfrak{g}_v \in \{\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8\} \, ,
\end{cases} \tag{1}
$$

where $s(\mathfrak{g}_2) = 4$, $s(\mathfrak{f}_4) = 3$, $s(\mathfrak{e}_6) = 4$, $s(\mathfrak{e}_7) = 3$, and $s(\mathfrak{e}_8) = 2$, while $N_{f,v}^{\text{eff}} = \frac{1}{2}N_{\text{half},v}^{\text{eff}}$ for self-conjugate fundamentals ($\mathfrak{so}, \mathfrak{usp}, \mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_7, \mathfrak{e}_8$). On a unitary node $\mathfrak{u}(N)$, rank-2 and determinant self-loops contribute $2N$ (adjoint), $N - 1$ ($\Lambda^2$), $N + 1$ ($\mathrm{Sym}^2$), or $1$ ($\det$) to $N_{f,v}^{\text{eff}}$, except for a neutral adjoint loop on $\mathfrak{u}(1)$, which contributes $0$.

![Node Excess and Balance](../assets/images/node_excess_balance.png)

### 1.1 Unitary and Special Unitary Node Excess

On unitary and special unitary vertices, $e_v = 0$ defines a balanced node, corresponding to $N_f = 2N$ for $\mathfrak{u}(N)$ and $N_f = 2N - 1$ for $\mathfrak{su}(N)$. Attaching an adjoint hypermultiplet to $\mathfrak{u}(2)$ together with two fundamentals instead gives $e_0 = 2(2) + 2 - 4 = 2$.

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

### 1.2 Orthosymplectic and Exceptional Node Excess

For orthosymplectic and exceptional nodes, bifundamental half-hypermultiplets contribute $\frac{1}{2}$ per flavor index. For instance, $\mathfrak{so}(4)$ coupled to $[\mathfrak{usp}(6)]$ has $e_0 = 3 - 4 + 1 = 0$, while $\mathfrak{g}_2$ coupled to four full fundamentals satisfies $e_0 = 4 - s(\mathfrak{g}_2) = 0$.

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

## 2. Good, Ugly & Bad Classification (`classify_quiver`)

`classify_quiver(q)` determines the Gaiotto--Witten balance class of $Q$, which is also available on [`Quiver`](../reference/quiver.md#mqtools.Quiver) through `q.status` and the boolean properties `q.is_good`, `q.is_ugly`, and `q.is_bad`. It combines the local node excess criteria in `(1)` with checks on collective unitary block monopoles and non-alternating orthosymplectic diagonal monopoles:

- **`'Good'`**: Every gauge node satisfies $e_v \ge 0$ (or $e_v \ge -1/2$ on $\mathrm{Spin}(2)$ and $\mathrm{Pin}^{\pm}(2)$), and no collective unitary block monopole or non-alternating orthosymplectic diagonal monopole has $2\Delta(\vec{m}) \le 1$.
- **`'Ugly'`**: No gauge node or diagonal monopole is bad, and either (i) at least one $\mathfrak{u}(N)$ node has $e_v = -1$ (or an $\mathfrak{su}(N)$, $\mathfrak{so}(N)$, or $\mathfrak{usp}(2r)$ node has $-1 < e_v < 0$, such as $e_v = -1/2$), or (ii) all local excesses satisfy $e_v \ge 0$ while a collective unitary block monopole or non-alternating orthosymplectic diagonal monopole sits at $2\Delta(\vec{m}) = 1$ ($\Delta = 1/2$).
- **`'Bad'`**: At least one $\mathfrak{u}(N)$ node has $e_v < -1$, at least one $\mathfrak{su}(N)$, $\mathfrak{so}(N)$, or $\mathfrak{usp}(2r)$ node has $e_v \le -1$, at least one exceptional node ($\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8$) has $e_v < 0$, a non-decoupled abelian gauge subgroup is uncharged, or a non-alternating orthosymplectic diagonal monopole has $2\Delta(\vec{m}) \le 0$.

![Good, Ugly, and Bad Transitions](../assets/images/good_ugly_bad_transition.png)

### 2.1 Local Node-Balance Transitions

Let us consider the framed unitary quiver $\mathrm{U}(2) - [N_f]$ as $N_f$ decreases from $4$ to $2$. Stepping $N_f$ through $4$, $3$, and $2$ shifts the excess $e_0$ through $0$, $-1$, and $-2$, taking the theory from `'Good'` to `'Ugly'` (with decoupled free twisted hypermultiplets) and finally to `'Bad'`.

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

### 2.2 Collective $\Delta = 1/2$ Block Monopoles on Instanton Quivers

On the unframed $k = 2$ $E_6$ ADHM instanton quiver, every individual gauge node satisfies $e_v \ge 0$. However, the collective two-instanton center-of-mass monopole has conformal dimension $\Delta = 1/2$ ($2\Delta = 1$), so `classify_quiver` classifies the theory as `'Ugly'`.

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
    "| dim_cb =",
    q_inst.coulomb_dim,
    "| dim_hb =",
    q_inst.higgs_dim,
)
```

```text
Local excesses: {0: 0, 1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}
Classification: Ugly | dim_cb = 24 | dim_hb = 2
```

### 2.3 Non-Alternating Orthosymplectic Diagonal Monopoles

When non-abelian $\mathrm{USp}(2r)$ or $\mathrm{SO}(N \ge 3)$ gauge nodes are adjacent without orthosymplectic alternation, having $e_v \ge 0$ at each vertex does not rule out unitarity-violating diagonal monopoles (`arXiv:0807.3720`, Section 5.2). In particular, on the balanced chain `[SO(2)]-(USp(2))=2=(USp(2))-[SO(2)]`, both $\mathrm{USp}(2)$ nodes have $e_v = 0$, yet the diagonal flux $\vec{m} = (1, 1)$ gives $\Delta(1, 1) = 0$, making the quiver `'Bad'`. On the other hand, increasing the central multiplicity as in `(SO(2))-(USp(2))=4=(USp(2))-(SO(2))` or taking abelian `(SO(2))-(SO(2))` keeps $\Delta(\vec{m}) > 1/2$, so both theories are `'Good'`.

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

### 2.4 Enforcing Non-Negative Excess (`validate_excess` and `strict=True`)

Using `mq.validate_excess(q, strict=True)` or constructing a quiver with `Quiver(..., strict=True)` requires $e_v \ge 0$ on every gauge node. If any node has negative excess, `mqtools` raises a `ValueError`.

```python
import mqtools as mq

q_good = mq.Quiver("(2)-[4]")
q_bad = mq.Quiver("(2)-[2]")
print("Balanced valid:", mq.validate_excess(q_good, strict=True))
try:
    mq.validate_excess(q_bad, strict=True)
except ValueError as err:
    print("Caught strict check:", type(err).__name__)
```

```text
Balanced valid: True
Caught strict check: ValueError
```

---

## 3. Quaternionic Moduli Space Dimensions (`dim_cb` and `dim_hb`)

### 3.1 Coulomb Branch Dimension and $\mathrm{U}(1)$ Decoupling (`dim_cb`)

`mq.dim_cb(q)` (also available as `q.coulomb_dim`) computes the quaternionic dimension of the Coulomb branch as

$$
\dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} \mathrm{rk}(\mathfrak{g}_v) - n_{\text{decouple}} \, , \tag{2}
$$

where $n_{\text{decouple}}$ counts the connected unframed gauge components of $Q$ in which every node is unitary $\mathfrak{u}(N_v)$, no charged self-loop is present, and the gauge--gauge charges satisfy $r_v / r_u = q_u / q_v$ around every cycle. Each such component has one decoupled diagonal subgroup $\mathrm{U}(1)_{\text{diag}}$.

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

### 3.2 Higgs Branch Dimension and Incomplete-Higgsing Checks (`dim_hb`)

Under complete Higgsing, `mq.dim_hb(q, warn=True)` (and `q.higgs_dim`) computes the quaternionic dimension of the Higgs branch from

$$
\dim_{\mathbb{H}}\mathcal{M}_H(Q) = \sum_{e \in E} n_{H}(e) + \sum_{h \in H} n_{H}(h) + \sum_{v \in V_{\text{gauge}}} \left(n_{H,\text{self}}(v) - \dim \mathfrak{g}_v\right) + n_{\text{decouple}} + h_{\text{free}} \, . \tag{3}
$$

Whenever $Q$ has a non-Lagrangian edge with charge $\lvert q \rvert \neq 1$ on a non-abelian node or violates the complete-Higgsing bound $n_H - n_V + n_{\text{decouple}} \ge 0$, `dim_hb` issues an `MqtoolsWarning` (unless `warn=False` or `mute_warnings()` is active) and returns `None`.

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

## 4. Star Topologies & Generating Partitions

Many 3d mirror duals of $4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$ theories and 5d SCFTs take the form of star-shaped quivers made of linear $T_\rho[G]$ legs glued at a central node $v_c$.

![Star and Cyclic Topologies](../assets/images/star_and_cyclic_topologies.png)

### 4.1 Star Detection, Hub Identification, and $E$-Series Leg Lengths

`is_star_shaped(q)` checks whether $Q$ is a connected tree with at most one vertex of degree at least $3$, while `find_center_node(q)` locates that central hub. In addition, `get_legs_lengths(q)` returns the sorted leg lengths, and `is_e_shaped(q, algebra)` checks whether they match the finite $E_6$ ($[1, 2, 2]$), $E_7$ ($[1, 2, 3]$), or $E_8$ ($[1, 2, 4]$) leg profiles.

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

### 4.2 Recovering Generating Partitions and Scaled Affine Detection

`get_generating_partitions(q)` (or `q.generating_partitions`) reads each leg outward from the central node in order to reconstruct the partitions $\rho^{(a)}$ of $T_{\rho^{(a)}}[G]$. Similarly, `is_scaled_affine(q)` checks whether $Q$ is a $k$-fold rank-scaled affine Dynkin quiver $k\,\mathfrak{g}^{(1)}$ with $k = \gcd(N_v) > 1$.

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

## 5. Isomorphism Testing & Weisfeiler--Lehman Hashing

Physical observables of a quiver $Q$ depend only on its unlabeled graph isomorphism class.

### 5.1 Vertex-Relabeling Invariance (`get_wl_hash` and `are_isomorphic`)

`get_wl_hash(q)` computes a hexadecimal Weisfeiler--Lehman hash from the node algebras, global forms, dimensions $N_v$, ranks $r_v$, flavor flags, and directed edge charges. To test graph isomorphism under vertex relabeling, `are_isomorphic(q1, q2)` (and `q1.is_isomorphic(q2)`) performs a full VF2 isomorphism check.

```python
import mqtools as mq

q1 = mq.Quiver("(1)-(2)-(3)-[4]")
q2 = mq.Quiver(["[4]", 3, 2, 1], [(0, 1, 1), (1, 2, 1), (2, 3, 1)])
print("WL hash match :", mq.get_wl_hash(q1) == mq.get_wl_hash(q2))
print("VF2 isomorphic:", mq.are_isomorphic(q1, q2))
print("Exact equality:", q1.equals(q2, up_to_isomorphism=False))
```

```text
WL hash match : True
VF2 isomorphic: True
Exact equality: False
```

### 5.2 Database Identifiers Ignoring Rebalancing Flags (`get_quiver_id`)

During Fayet--Iliopoulos or Kraft--Procesi quiver subtractions, newly inserted $\mathfrak{u}(m)$ nodes carry `is_rebalancing=True`. While `get_wl_hash(q, include_rebalancing=True)` distinguishes these rebalancing markers, `get_quiver_id(q)` ignores them by default in order to produce a unique catalog identifier.

```python
import mqtools as mq

q_plain = mq.Quiver(
    [mq.QuiverNode(1, is_rebalancing=False), "[2]"], [(0, 1, 1)]
)
q_rebal = mq.Quiver([mq.QuiverNode(1, is_rebalancing=True), "[2]"], [(0, 1, 1)])
print(
    "WL hash (include_rebalancing=True):",
    mq.get_wl_hash(q_plain) == mq.get_wl_hash(q_rebal),
)
print(
    "Database ID (get_quiver_id)       :",
    mq.get_quiver_id(q_plain) == mq.get_quiver_id(q_rebal),
)
```

```text
WL hash (include_rebalancing=True): False
Database ID (get_quiver_id)       : True
```

---

## 6. Graph Automorphisms & Subgroup Lattices

We now turn to the diagram automorphism group $\mathrm{Aut}(Q)$, formed by all vertex permutations $\sigma$ of $V(Q)$ that preserve the node data $(G_v, N_v, r_v, \text{is\_flavor})$ and edge weights $w_{uv}$. Any `SymmetryGroup` returned by `get_symmetries`, `find_all_subgroups`, or `generate_subgroup` can be passed to `q.wreathed_hs` in order to compute wreathed Hilbert series on either branch (see [Guide 7](07_wreathing.md)).

![Automorphism Benchmarks](../assets/images/automorphism_benchmarks.png)

### 6.1 Full Diagram Automorphism Group (`get_symmetries`)

`get_symmetries(q)` (also available as `q.symmetries`) returns the full automorphism group of $Q$ as a `SymmetryGroup` object. It identifies the finite group label (such as `"Z2"`, `"S3"`, `"D4"`, or `"S4"`), the fixed vertices, and the permuted leg orbits.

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

### 6.2 Enumerating Closed Subgroup Lattices (`find_all_subgroups` and `SubgroupList`)

`find_all_subgroups(q)` (and `q.subgroups`) enumerates all closed subgroups $H \subseteq \mathrm{Aut}(Q)$ inside a [`SubgroupList`](../reference/core.md#mqtools.SubgroupList) ordered by $\lvert H \rvert$. A `SubgroupList` behaves as a Python list of [`SymmetryGroup`](../reference/core.md#mqtools.SymmetryGroup) objects, while providing lookup helpers such as `.by_order`, `.by_name`, and `.representatives()` for selecting one subgroup per isomorphism class.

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

### 6.3 Subgroup Normality (`is_normal_in`), Wreathing Aliases, and Generator Closure

`SubgroupList` supports string indexing by standard wreathing aliases such as `"S2"`, `"normal_klein"`, `"non_normal_klein"`, or `"full"`. To distinguish conjugate and non-conjugate subgroups, `SymmetryGroup.is_normal_in` checks whether $g H g^{-1} = H$ inside an ambient group, separating the unique normal Klein four-group $V_4 \trianglelefteq S_4$ of double transpositions on $D_4^{(1)}$ from the three non-normal $V_4$ subgroups generated by single leg swaps. Finally, `generate_subgroup` builds a `SymmetryGroup` from an explicit list of disjoint cycle generators.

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
