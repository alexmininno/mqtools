# 5. Monopole Building Blocks & Cut-Vertex Decomposition

In this guide, we decompose the Coulomb-branch monopole formula ([arXiv:1309.2657](https://arxiv.org/abs/1309.2657)) on a [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$ into its Weyl-chamber flux lattice $\Lambda_w^\vee / \mathcal{W}_G$ and its per-flux rational summands. We inspect each term in `mqtools` below. [`generate_fluxes`](../reference/hilbert_series.md#mqtools.generate_fluxes) enumerates ordered integer or half-integer magnetic tuples, while [`delta_contribution`](../reference/hilbert_series.md#mqtools.delta_contribution) and [`prefactor`](../reference/hilbert_series.md#mqtools.prefactor) compute the integer doubled dimension $2\Delta(\mathbf{m}) \in \mathbb{Z}$ together with the stabilizer Casimir factors $P_{G_u}(t; \mathbf{m}_u)$. Tree-like quivers then factorize at cut-vertices into independent branch partition functions.

---

## 1. Weyl-Ordered GNO Flux Chambers (`generate_fluxes`)

![Monopole Benchmark Quivers](../assets/images/monopole_benchmark_quivers.png)

For any unitary or orthosymplectic quiver, including gauge nodes carrying adjoint matter loops, the Coulomb-branch Hilbert series sums over GNO magnetic fluxes $\mathbf{m} = (\mathbf{m}_1, \dots, \mathbf{m}_V)$ inside a single Weyl chamber $\Lambda_w^{\vee}(G) / \mathcal{W}_G$ and reads

$$
\mathrm{HS}_{\mathcal{C}}(t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_w^\vee / \mathcal{W}_G} P_G(t; \mathbf{m})\, t^{\Delta(\mathbf{m})} \prod_{i} z_i^{\sum_a m_{i,a}} \, . \tag{1}
$$

Each gauge node contributes one ordered flux tuple $\mathbf{m}_i$. Here, [`generate_fluxes(rank, max_flux)`](../reference/hilbert_series.md#mqtools.generate_fluxes) enumerates all non-increasing integer tuples $M \ge m_1 \ge m_2 \ge \dots \ge m_r \ge -M$ bounded in magnitude by $M = \text{max\_flux}$, replacing the full $(2M+1)^r$ hypercube with $\binom{2M+r}{r}$ Weyl-ordered lattice points.

### 1.1 Unitary and Special Unitary Weyl Chambers

We obtain the unitary $\mathrm{U}(N)$ chamber from all non-increasing integer tuples $M \ge m_1 \ge \dots \ge m_N \ge -M$ within the cutoff box, whereas the tracelessness constraint $\sum_{a=1}^N m_a = 0$ restricts special unitary $\mathrm{SU}(N)$ gauge nodes to zero-sum tuples.

```python
import mqtools as mq

fluxes_u2 = list(mq.generate_fluxes(rank=2, max_flux=1))
fluxes_su2 = [m for m in mq.generate_fluxes(rank=2, max_flux=2) if sum(m) == 0]
print("U(2) fluxes (max_flux=1)    :", fluxes_u2)
print("SU(2) traceless (max_flux=2):", fluxes_su2)
```

```text
U(2) fluxes (max_flux=1)    : [(1, 1), (1, 0), (1, -1), (0, 0), (0, -1), (-1, -1)]
SU(2) traceless (max_flux=2): [(2, -2), (1, -1), (0, 0)]
```

### 1.2 Symplectic and Orthogonal Weyl Chambers

Non-unitary Weyl groups constrain the signs of magnetic fluxes. In the case of symplectic $\mathrm{USp}(2r)$ and odd orthogonal $\mathrm{SO}(2r+1)$ gauge nodes, Weyl reflections flip individual coordinate signs independently (acting by $(\mathbb{Z}_2)^r$ on the cocharacter lattice), which restricts the fundamental domain to non-negative ordered tuples $m_1 \ge \dots \ge m_r \ge 0$. Even orthogonal gauge groups behave differently at the last coordinate. Since the Weyl group $\mathcal{W}_{\mathrm{SO}(2r)}$ contains only even numbers of sign reversals, the smallest entry $m_r$ can take either sign inside the chamber $m_1 \ge \dots \ge m_{r-1} \ge \lvert m_r \rvert \ge 0$. We select these non-unitary domains through [`generate_fluxes`](../reference/hilbert_series.md#mqtools.generate_fluxes) keyword options. The `algebra` and `global_form` parameters, in particular, enforce the chamber inequalities and cocharacter lattice cosets without extra post-filtering. Passing `half_integer=True` includes the half-odd-integer cocharacter coset required whenever spinor matter or quotient groups enter.

```python
import mqtools as mq

fluxes_usp4 = list(mq.generate_fluxes(rank=2, max_flux=1, algebra="USp", N=4))
fluxes_so4 = list(mq.generate_fluxes(rank=2, max_flux=1, algebra="SO", N=4))
print("USp(4) / SO(5) chamber (M=1):", fluxes_usp4)
print("SO(4) chamber (M=1)         :", fluxes_so4)
```

```text
USp(4) / SO(5) chamber (M=1): [(1, 1), (1, 0), (0, 0)]
SO(4) chamber (M=1)         : [(1, 1), (1, 0), (1, -1), (0, 0)]
```

---

## 2. Additive Decomposition of $2\Delta(\mathbf{m})$

In order to avoid floating-point rounding during lattice summation, `mqtools` computes the integer doubled conformal dimension $2\Delta(\mathbf{m}) \in \mathbb{Z}$ at every magnetic flux vector as an additive sum of node-local and gauge--gauge edge contributions,

$$
2\Delta(\mathbf{m}) = \sum_{u \in V_{\text{gauge}}} 2\Delta_{\text{local}}(u, \mathbf{m}_u) + \sum_{(u, v, w) \in E_{\text{gauge--gauge}}} 2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w) \, . \tag{2}
$$

### 2.1 Node-Local and Bifundamental Mixing Dimensions (`local_monopole_dim_2x`, `mixing_dim_2x`)

Let us inspect the two pieces in (2). [`local_monopole_dim_2x(quiver, node_idx, m_vec)`](../reference/hilbert_series.md#mqtools.local_monopole_dim_2x) combines attached flavor hypermultiplets and self-loop matter with the negative vector-multiplet root contribution $-2 \sum_{\alpha \in \Phi^+_u} \lvert \alpha(\mathbf{m}_u) \rvert$, whereas [`mixing_dim_2x`](../reference/hilbert_series.md#mqtools.mixing_dim_2x) computes the unitary bifundamental term

$$
2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w) = w \sum_{a, b} \lvert q_u m_{u,a} - q_v m_{v,b} \rvert \, , \tag{3}
$$

where the five-argument form `mixing_dim_2x(quiver, u, v, m_u, m_v)` extends (3) to orthosymplectic half-hypermultiplets and exceptional two-node edges. Multi-node hyperedges joining three or more gauge vertices are instead included through [`delta_contribution`](../reference/hilbert_series.md#mqtools.delta_contribution).

```python
import mqtools as mq

q_tsu3 = mq.Quiver("1-2-[3]")
d2_loc_0 = mq.local_monopole_dim_2x(q_tsu3, 0, (1,))
d2_loc_1 = mq.local_monopole_dim_2x(q_tsu3, 1, (2, -1))
d2_mix_01 = mq.mixing_dim_2x((1,), (2, -1), edge_weight=1)
q_osp = mq.Quiver("(SO(4))-(USp(2))-[SO(6)]")
d2_mix_osp = mq.mixing_dim_2x(q_osp, 0, 1, (1, 0), (1,))
print(
    f"2*Delta_loc(0) = {d2_loc_0}, 2*Delta_loc(1) = {d2_loc_1}, "
    f"2*Delta_mix(0,1) = {d2_mix_01}, OSP mix = {d2_mix_osp}"
)
```

```text
2*Delta_loc(0) = 0, 2*Delta_loc(1) = 3, 2*Delta_mix(0,1) = 3, OSP mix = 4
```

### 2.2 Total Conformal Dimension Over the Quiver (`delta_contribution`)

[`delta_contribution(quiver, m_map, grading_var=None)`](../reference/hilbert_series.md#mqtools.delta_contribution) sums the local and mixing pieces in (2) over the entire quiver graph for a flux dictionary `{node_id: flux_tuple}`, returning either the rational conformal dimension $\Delta(\mathbf{m})$ by default or the graded [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) monomial $t^{\Delta(\mathbf{m})}$.

```python
import mqtools as mq

q_tsu3 = mq.Quiver("1-2-[3]")
m_map = {0: (1,), 1: (2, -1)}
print("Numeric Delta(m) :", mq.delta_contribution(q_tsu3, m_map))
print(
    "Graded t^Delta(m):", mq.delta_contribution(q_tsu3, m_map, grading_var="t")
)
```

```text
Numeric Delta(m) : 3
Graded t^Delta(m): t**3
```

---

## 3. Residual Gauge Dressing Factors (`prefactor` & `prefactor_series_2x`)

Each magnetic flux $\mathbf{m}_u$ breaks the gauge group $G_u$ to its centralizer $G_u(\mathbf{m}_u) \subseteq G_u$, so that dressed monopole operators carry Casimir invariants of $G_u(\mathbf{m}_u)$ with classical dressing factor

$$
P_{G_u}(t; \mathbf{m}_u) = \prod_{k=1}^{\mathrm{rk}(G_u)} \frac{1}{1 - t^{d_k(\mathbf{m}_u)}} \, , \tag{4}
$$

where $d_k(\mathbf{m}_u)$ are the degrees of the fundamental Casimir invariants of $G_u(\mathbf{m}_u)$.

### 3.1 Stabilizer Casimir Factors (`prefactor` and `prefactor_series_2x`)

[`prefactor(m_vec, grading_var=None, algebra="U")`](../reference/hilbert_series.md#mqtools.prefactor) constructs the rational `SeriesResult` dressing factor in (4), whereas [`prefactor_series_2x(m_vec, order_2x, algebra="U")`](../reference/hilbert_series.md#mqtools.prefactor_series_2x) returns its truncated Taylor dictionary `{2*k: c_k}` in powers of $t^{1/2}$. Coincident entries in the flux tuple enlarge the unbroken gauge stabilizer. On a $\mathrm{U}(3)$ gauge node, for instance, the zero flux $(0, 0, 0)$ preserves the full group $\mathrm{U}(3)$ with Casimir degrees $(1, 2, 3)$, while $(1, 1, 0)$ leaves $\mathrm{U}(2) \times \mathrm{U}(1)$ and distinct entries $(2, 1, 0)$ break the stabilizer down to $\mathrm{U}(1)^3$.

```python
import mqtools as mq

for m in [(0, 0, 0), (1, 1, 0), (2, 1, 0)]:
    p_sym = mq.prefactor(m, algebra="U")
    p_dict = dict(
        sorted(mq.prefactor_series_2x(m, order_2x=6, algebra="U").items())
    )
    print(f"m = {m}: P_U(3) = {str(p_sym):<34} | 2x = {p_dict}")
```

```text
m = (0, 0, 0): P_U(3) = 1/((1 - t)*(1 - t**2)*(1 - t**3))  | 2x = {0: 1, 2: 1, 4: 2, 6: 3}
m = (1, 1, 0): P_U(3) = 1/((1 - t)**2*(1 - t**2))          | 2x = {0: 1, 2: 2, 4: 4, 6: 6}
m = (2, 1, 0): P_U(3) = 1/(1 - t)**3                       | 2x = {0: 1, 2: 3, 4: 6, 6: 10}
```

### 3.2 Manual Term-by-Term Assembly of the Monopole Sum

We can now combine the Weyl-chamber flux generator with `delta_contribution` and `prefactor` to assemble the monopole series in (1) term by term and verify that the truncated sum reproduces `q.coulomb_hs(refined=True)`.

```python
import mqtools as mq

q_tsu3 = mq.Quiver("1-2-[3]")
t, z0, z1 = mq.symbols("t z0 z1")
manual = 0
for m0 in mq.generate_fluxes(rank=1, max_flux=2):
    p0 = mq.prefactor(m0, grading_var=t, algebra="U").expand(order=2)
    for m1 in mq.generate_fluxes(rank=2, max_flux=2):
        d = mq.delta_contribution(q_tsu3, {0: m0, 1: m1})
        if d <= 2:
            p1 = mq.prefactor(m1, grading_var=t, algebra="U").expand(
                order=2 - int(d)
            )
            top = (t**d) * (z0 ** sum(m0)) * (z1 ** sum(m1))
            manual += (top * p0 * p1).expand(order=2)
hs_kernel = q_tsu3.coulomb_hs(order=2, refined=True)
print("Manual unrefined:", manual.expand(order=2).unrefine())
print("Exact refined ==:", manual.expand(order=2) == hs_kernel)
```

```text
Manual unrefined: 1 + 8*t + 35*t**2
Exact refined ==: True
```

---

## 4. Cut-Vertex Decomposition & Branch Factorization

On a general quiver, the Cartesian product of all gauge-node Weyl chambers scales as $\prod_v \binom{2M + r_v}{r_v}$. When a cut-vertex gauge node $c \in V_{\text{gauge}}$ splits the gauge subgraph into $B \ge 2$ disconnected branches $\mathcal{B}_1, \dots, \mathcal{B}_B$, however, fixing $\mathbf{m}_c$ at the hub factorizes the monopole sum as follows:

$$
\mathrm{HS}_{\mathcal{C}}(Q; t, \mathbf{z}) = \sum_{\mathbf{m}_c} P_{G_c}(t; \mathbf{m}_c)\, t^{\Delta_{\text{local}}(c, \mathbf{m}_c)} z_c^{\sum m_c} \prod_{\ell=1}^{B} Z_{\mathcal{B}_\ell}\big(t, \mathbf{z}_{\mathcal{B}_\ell} \mid \mathbf{m}_c\big) \, . \tag{5}
$$

![Cut-Vertex Branch Topologies](../assets/images/cut_vertex_branch_topologies.png)

### 4.1 Solver Selection & Cut-Vertex Checks (`estimate_hs_complexity` and `find_cut_vertices`)

[`estimate_hs_complexity(quiver, max_flux=10)`](../reference/hilbert_series.md#mqtools.estimate_hs_complexity) estimates the total number of lattice points and chooses tree Dynamic Programming (returning `False` on tree-like quivers) whenever gauge cut-vertices make branch factorization faster than a global Depth-First Search. Cyclic quivers without cut-vertices return `True` and use recursive search. We can run both algorithms in parallel over multiple worker threads; see [Guide 18](18_parallel_hilbert_series.md) for multi-core scaling benchmarks. Let us inspect the cut-vertex structure on affine $\hat{E}_7$. [`find_cut_vertices(quiver)`](../reference/hilbert_series.md#mqtools.find_cut_vertices) identifies every gauge node whose removal disconnects the quiver graph, whereas [`get_best_cut_vertex(quiver)`](../reference/hilbert_series.md#mqtools.get_best_cut_vertex) picks the central hub that detaches the largest number of independent legs. On $\hat{E}_7$, five interior gauge nodes split the tree. Here, the hub selector chooses the balanced trivalent $\mathrm{U}(4)$ junction at node $3$.

```python
import mqtools as mq

q_e7 = mq.affine_dynkin_quiver("E7", k=1)
uses_dfs = mq.estimate_hs_complexity(q_e7, max_flux=4)
cut_v = mq.get_best_cut_vertex(q_e7)
print("Uses DFS (False -> DP):", uses_dfs)
print("All cut vertices      :", sorted(mq.find_cut_vertices(q_e7)))
print("Best cut vertex       :", cut_v, "with node", q_e7[cut_v].label)
```

```text
Uses DFS (False -> DP): False
All cut vertices      : [1, 2, 3, 4, 5]
Best cut vertex       : 3 with node U(4)
```

### 4.2 Branch Decomposition and Leg-Isomorphism Grouping (`decompose_branches`, `group_isomorphic_branches`)

We compute symmetric legs attached to a hub only once. [`decompose_branches(quiver, cut_vertex)`](../reference/hilbert_series.md#mqtools.decompose_branches) extracts the detached subgraphs, and [`group_isomorphic_branches(quiver, branches)`](../reference/hilbert_series.md#mqtools.group_isomorphic_branches) groups isomorphic legs into a single representative evaluation.

```python
import mqtools as mq

q_e7 = mq.affine_dynkin_quiver("E7", k=1)
branches = mq.decompose_branches(q_e7, cut_vertex=3)
grouped = mq.group_isomorphic_branches(q_e7, branches)
print("Branches at hub:", [sorted(b) for b in branches])
for idx, (rep_b, maps) in enumerate(grouped):
    print(f"Class {idx}: rep={sorted(rep_b)}, multiplicity={len(maps)}")
```

```text
Branches at hub: [[0, 1, 2, 3], [3, 4, 5, 6], [3, 7]]
Class 0: rep=[0, 1, 2, 3], multiplicity=2
Class 1: rep=[3, 7], multiplicity=1
```
