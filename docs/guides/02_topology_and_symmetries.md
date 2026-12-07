# 2. Quiver Topology, Balance & Automorphisms

Before evaluating a monopole sum or constructing a Hasse diagram, one can read off basic physical properties of a $3\text{d}\ \mathcal{N}=4$ gauge theory from the combinatorics of its magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$. Local hypermultiplet counts around each vertex fix the excess vector $\vec{e}$ and decide whether monopole operators hit or violate the unitarity bound. Those conformal dimensions separate theories into the Gaiotto--Witten balance classes (good, ugly, or bad). At the same time, Cartan ranks and gauge--matter dimensions determine the quaternionic dimensions $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ and $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ once decoupled $\mathrm{U}(1)$ factors are accounted for. Graph topology tells us more. When $Q$ forms a tree glued around a central hub, its linear legs encode partitions $\rho^{(a)}$ of $T_{\rho^{(a)}}[G]$ duality walls, while vertex permutations preserving all ranks and bond charges form the discrete diagram automorphism group $\mathrm{Aut}(Q)$. Let us examine each invariant in turn.

In this guide, we compute balance classes and graph symmetries in `mqtools`. We also test graph isomorphism via Weisfeiler--Lehman hashes.

---

## 1. Node Excess & Balance for Classical and Exceptional Algebras

Let us start with the local excess number $e_v$ of each gauge vertex $v \in V_{\text{gauge}}(Q)$. We compute this dictionary with `compute_excess(q)` (which is also cached on the quiver in `q.excess` and `q.balances`). Every incident bifundamental bond adds to the effective fundamental hypermultiplet count $N_{f,v}^{\text{eff}}$, as do rank-2 self-loops and multi-node hyperedges attached to $v$. In terms of $N_{f,v}^{\text{eff}}$ and the vertex rank, the local excess reads

$$
e_v = \begin{cases}
N_{f,v}^{\text{eff}} - 2N_v & \text{if } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
N_{f,v}^{\text{eff}} - 2N_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{su}(N_v), \\
N_{f,v}^{\text{eff}} - N_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
N_{f,v}^{\text{eff}} - 2r_v - 1 & \text{if } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
N_{f,v}^{\text{eff}} - s(\mathfrak{g}_v) & \text{if } \mathfrak{g}_v \in \{\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8\} \, ,
\end{cases} \tag{1}
$$

where the exceptional thresholds satisfy $s(\mathfrak{g}_2) = s(\mathfrak{e}_6) = 4$ and $s(\mathfrak{f}_4) = s(\mathfrak{e}_7) = 3$, while $s(\mathfrak{e}_8) = 2$. Whenever the defining representation is self-conjugate (as occurs for $\mathfrak{so}$ and $\mathfrak{usp}$ algebras as well as $\mathfrak{g}_2$, $\mathfrak{f}_4$, $\mathfrak{e}_7$, and $\mathfrak{e}_8$), bifundamental matter enters through half-hypermultiplets so that $N_{f,v}^{\text{eff}} = \frac{1}{2}N_{\text{half},v}^{\text{eff}}$. Self-loops shift this count further. On a unitary vertex $\mathfrak{u}(N)$ with $N \ge 2$, an adjoint hypermultiplet adds $2N$ to $N_{f,v}^{\text{eff}}$, whereas an antisymmetric $\Lambda^2$ loop adds $N - 1$ and a symmetric $\mathrm{Sym}^2$ loop adds $N + 1$. Determinant matter contributes $1$ instead. The sole exception is a neutral adjoint loop on an abelian $\mathfrak{u}(1)$ node, which carries zero gauge charge and therefore contributes $0$ to $N_{f,v}^{\text{eff}}$.

![Node Excess and Balance](../assets/images/node_excess_balance.png)

### 1.1 Unitary and Special Unitary Node Excess

Vanishing excess ($e_v = 0$) defines a balanced vertex, i.e., $N_f = 2N$ on $\mathfrak{u}(N)$ or $N_f = 2N - 1$ on $\mathfrak{su}(N)$. Adding an adjoint loop and two fundamentals to $\mathfrak{u}(2)$ gives $e_0 = 2$.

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

On orthosymplectic and self-conjugate exceptional vertices, each bifundamental half-hypermultiplet contributes $\frac{1}{2}$ per flavor index. Thus $\mathfrak{so}(4)$ coupled to $[\mathfrak{usp}(6)]$ is balanced with $e_0 = 3 - 4 + 1 = 0$. Similarly, $\mathfrak{g}_2$ coupled to four full fundamentals satisfies $e_0 = 4 - s(\mathfrak{g}_2) = 0$, whereas replacing $[\mathfrak{usp}(6)]$ by a dynamical $\mathfrak{usp}(4)$ gauge node drops the $\mathfrak{so}(4)$ excess to $-1$.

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

We determine the Gaiotto--Witten balance class of $Q$ with `classify_quiver(q)`, which also populates `q.status` and boolean properties such as `q.is_good` on [`Quiver`](../reference/quiver.md#mqtools.Quiver). Local excesses from `(1)` do not tell the whole story by themselves. Indeed, the classifier pairs vertex bounds with conformal-dimension checks on collective unitary block monopoles and non-alternating orthosymplectic diagonal monopoles. A quiver is good whenever every gauge vertex satisfies $e_v \ge 0$ (relaxing to $e_v \ge -1/2$ for $\mathrm{Spin}(2)$ or $\mathrm{Pin}^{\pm}(2)$) and every non-trivial monopole operator has $2\Delta(\vec{m}) > 1$. The theory is ugly instead when no monopole violates unitarity ($2\Delta \le 0$) yet at least one operator saturates the free-field bound $2\Delta(\vec{m}) = 1$. That saturation arises either at a single vertex, when a $\mathfrak{u}(N)$ node sits at $e_v = -1$ (or a classical non-unitary node lies in $-1 < e_v < 0$), or on a balanced block whose center-of-mass flux has $\Delta = 1/2$. By contrast, a quiver becomes bad whenever a $\mathfrak{u}(N)$ vertex has $e_v < -1$, another classical vertex has $e_v \le -1$, or an exceptional vertex has $e_v < 0$. Uncharged non-decoupled abelian factors and diagonal orthosymplectic fluxes with $2\Delta(\vec{m}) \le 0$ also place the theory in the bad regime.

![Good, Ugly, and Bad Transitions](../assets/images/good_ugly_bad_transition.png)

### 2.1 Local Node-Balance Transitions

Let us track $\mathrm{U}(2) - [N_f]$ as $N_f$ drops from $4$ to $2$. Its excess $e_0$ steps from $0$ down to $-2$, crossing all three classes.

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

Adjacent non-abelian $\mathrm{USp}(2r)$ or $\mathrm{SO}(N \ge 3)$ gauge vertices without orthosymplectic alternation are not protected from unitarity-violating monopoles by $e_v \ge 0$ alone (`arXiv:0807.3720`, Section 5.2). Consider the balanced chain with two adjacent $\mathrm{USp}(2)$ nodes linked by a double bond between $\mathrm{SO}(2)$ endpoints. Both symplectic nodes satisfy $e_v = 0$ at the vertex level. Nevertheless, turning on the diagonal magnetic flux $\vec{m} = (1, 1)$ cancels the vector-multiplet root contribution against only two bifundamental half-hypermultiplets and gives $\Delta(1, 1) = 0$, so `classify_quiver` marks the quiver bad. Raising the central bond multiplicity to four restores $\Delta(\vec{m}) > 1/2$ along the diagonal direction. Likewise, an adjacent abelian pair such as `(SO(2))-(SO(2))` lacks non-abelian positive roots and remains good.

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

Passing `strict=True` to `mq.validate_excess` enforces $e_v \ge 0$ everywhere. Any negative excess raises a `ValueError`.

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

where $n_{\text{decouple}}$ counts the connected gauge components without flavor framing in which every vertex is unitary $\mathfrak{u}(N_v)$ and no charged self-loop appears. On non-simply-laced cycles, decoupling also requires the directed charges to satisfy the consistency condition $r_v / r_u = q_u / q_v$ around each loop. Each component meeting these conditions carries one decoupled diagonal factor $\mathrm{U}(1)_{\text{diag}}$ that reduces $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ by one.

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

We compute the quaternionic dimension of the Higgs branch under complete Higgsing with `mq.dim_hb(q)` (or `q.higgs_dim`), which is given by

$$
\dim_{\mathbb{H}}\mathcal{M}_H(Q) = \sum_{e \in E} n_{H}(e) + \sum_{h \in H} n_{H}(h) + \sum_{v \in V_{\text{gauge}}} \left(n_{H,\text{self}}(v) - \dim \mathfrak{g}_v\right) + n_{\text{decouple}} + h_{\text{free}} \, . \tag{3}
$$

Here, $n_H(e)$ and $n_H(h)$ count the full hypermultiplets carried by edges and multi-node hyperedges, while $h_{\text{free}}$ adds any decoupled free hypermultiplets attached to $Q$. Notice that subtracting $\sum_v \dim \mathfrak{g}_v - n_{\text{decouple}}$ assumes that generic vacuum expectation values break the dynamical gauge group in full. That assumption fails in under-flavored quivers. Whenever the net hypermultiplet count drops below $\sum_v \dim \mathfrak{g}_v - n_{\text{decouple}}$, an unbroken gauge subgroup survives at generic points of the Higgs branch, so `(3)` would become negative. Non-simply-laced bonds with charge $\lvert q \rvert \neq 1$ on a non-abelian vertex also lack a Lagrangian hypermultiplet realization. In either situation, `dim_hb` issues an `MqtoolsWarning` (unless silenced with `warn=False`) and returns `None`.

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

We test whether $Q$ is a connected tree with at most one vertex of degree three or higher using `is_star_shaped(q)`. When a hub exists, `find_center_node(q)` returns its vertex index. Branch lengths are sorted in ascending order by `get_legs_lengths(q)`. Comparing that tuple against $[1, 2, 2]$, $[1, 2, 3]$, or $[1, 2, 4]$ through `is_e_shaped(q, algebra)` tells us right away whether a star graph has the leg profile of a finite $E_6$, $E_7$, or $E_8$ diagram.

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

Walking outward from the hub, `get_generating_partitions(q)` recovers the partitions $\rho^{(a)}$ of each $T_{\rho^{(a)}}[G]$ leg. Meanwhile, `is_scaled_affine(q)` tests for $k\,\mathfrak{g}^{(1)}$ with $k > 1$.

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

Physical observables of $Q$ cannot depend on node numbering. Two relabeled graphs define the same theory.

### 5.1 Vertex-Relabeling Invariance (`get_wl_hash` and `are_isomorphic`)

`get_wl_hash(q)` hashes each vertex's Lie algebra, global group form, defining dimension $N_v$, Cartan rank $r_v$, and flavor flag together with incident directed edge charges under Weisfeiler--Lehman color refinement. Equal hashes provide a fast necessary filter. We then confirm graph equivalence under arbitrary vertex permutations with `are_isomorphic(q1, q2)` (or `q1.is_isomorphic(q2)`), which runs a full VF2 matching check. Notice below that index-by-index equality fails when the chain is reversed, whereas both the hash and VF2 check agree.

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

During Fayet--Iliopoulos or Kraft--Procesi quiver subtractions, newly attached $\mathfrak{u}(m)$ rebalancing nodes carry `is_rebalancing=True` for plotting. By default, `get_wl_hash` includes this marker so provenance-distinct subtraction steps stay distinguishable. When deduplicating physical theories in a database, however, `get_quiver_id(q)` strips the rebalancing flag before hashing.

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

We now turn to the diagram automorphism group $\mathrm{Aut}(Q)$ of vertex permutations preserving all node attributes and edge charges. Every subgroup returned below feeds into `q.wreathed_hs` for discrete gauging (see [Guide 7](07_wreathing.md)).

![Automorphism Benchmarks](../assets/images/automorphism_benchmarks.png)

### 6.1 Full Diagram Automorphism Group (`get_symmetries`)

Let us inspect the full symmetry group first. Using `get_symmetries(q)` (or `q.symmetries`) returns $\mathrm{Aut}(Q)$ as a `SymmetryGroup` instance that identifies the finite isomorphism type (such as $S_4$ of order $24$ on $D_4^{(1)}$) while separating fixed hub vertices from permuted leg orbits. We print those orbits on affine $D_4^{(1)}$ below.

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

To survey discrete wreathings, `find_all_subgroups(q)` lists all closed subgroups $H \subseteq \mathrm{Aut}(Q)$ in a [`SubgroupList`](../reference/core.md#mqtools.SubgroupList) sorted by $\lvert H \rvert$. Its `.representatives()` method picks one [`SymmetryGroup`](../reference/core.md#mqtools.SymmetryGroup) per isomorphism class.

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

Isomorphic subgroups of $\mathrm{Aut}(Q)$ can act on the quiver legs in physically inequivalent ways and produce distinct wreathed Coulomb branches. On affine $D_4^{(1)}$, for instance, $\mathrm{Aut}(Q) \cong S_4$ contains four subgroups isomorphic to the Klein four-group $\mathbb{Z}_2 \times \mathbb{Z}_2$. Only one of them is normal. That normal subgroup $V_4 \trianglelefteq S_4$ consists of the identity together with the three double transpositions pairing all four outer legs at once, whereas the three non-normal copies are generated by independent single-leg swaps. We can select either embedding by string alias (such as `"normal_klein"`) on `q.subgroups`, and we check $g H g^{-1} = H$ inside the ambient group with `is_normal_in`. When a specific permutation action is required by hand, `generate_subgroup` closes any list of disjoint cycle tuples into a symmetry group object. Let us compare these order-four and order-two actions on $D_4^{(1)}$.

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
