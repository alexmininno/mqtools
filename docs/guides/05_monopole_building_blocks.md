# 5. Monopole Building Blocks & Cut-Vertex Decomposition

Rather than treating the Cremonesi--Hanany--Zaffaroni monopole formula as a black box, `mqtools` exposes every low-level building block of the Coulomb-branch evaluation on a [`Quiver`](../reference/quiver.md#mqtools.Quiver): Weyl-ordered GNO flux chambers, node-local and bifundamental monopole conformal dimensions, classical residual gauge dressing factors, and cut-vertex branch factorization.

---

## 1. Weyl-Ordered GNO Flux Chambers (`generate_fluxes`)

![Monopole Benchmark Quivers](../assets/images/monopole_benchmark_quivers.png)

Across unitary, adjoint-loop, and orthosymplectic quivers, the Coulomb-branch Hilbert series sums over GNO magnetic fluxes $\mathbf{m} = (\mathbf{m}_1, \dots, \mathbf{m}_V)$ in the dominant Weyl chamber $\Lambda_w^{\vee}(G) / \mathcal{W}_G$ according to

$$
\mathrm{HS}_{\mathcal{C}}(t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_w^\vee / \mathcal{W}_G} P_G(t; \mathbf{m})\, t^{\Delta(\mathbf{m})} \prod_{i} z_i^{\sum_a m_{i,a}} \, . \tag{1}
$$

The function [`generate_fluxes(rank, max_flux)`](../reference/hilbert_series.md#mqtools.generate_fluxes) enumerates all non-increasing integer tuples $M \ge m_1 \ge m_2 \ge \dots \ge m_r \ge -M$ up to a cutoff $M = \text{max\_flux}$, reducing the $(2M+1)^r$ hypercube to $\binom{2M+r}{r}$ dominant lattice points.

### 1.1 Unitary and Special Unitary Weyl Chambers

For unitary $\mathrm{U}(N)$, the dominant chamber consists of all ordered tuples $M \ge m_1 \ge \dots \ge m_N \ge -M$, whereas for special unitary $\mathrm{SU}(N)$ the tracelessness condition $\sum_{a=1}^N m_a = 0$ restricts the chamber to zero-sum tuples.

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

For symplectic $\mathrm{USp}(2r)$ and odd orthogonal $\mathrm{SO}(2r+1)$, Weyl reflections flip individual signs so the chamber satisfies $m_1 \ge \dots \ge m_r \ge 0$, whereas for even orthogonal $\mathrm{SO}(2r)$ only even-number sign flips belong to $\mathcal{W}_{\mathrm{SO}(2r)}$, leaving $m_1 \ge \dots \ge m_{r-1} \ge \lvert m_r \rvert \ge 0$. Passing keyword arguments `algebra`, `N`, `global_form`, or `half_integer=True` to [`generate_fluxes`](../reference/hilbert_series.md#mqtools.generate_fluxes) enumerates these non-unitary and shifted half-integer Weyl chambers without post-filtering.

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

In order to avoid floating-point arithmetic during lattice enumeration, `mqtools` evaluates the doubled conformal dimension $2\Delta(\mathbf{m}) \in \mathbb{Z}$ as a sum of node-local terms and gauge--gauge edge mixing terms:

$$
2\Delta(\mathbf{m}) = \sum_{u \in V_{\text{gauge}}} 2\Delta_{\text{local}}(u, \mathbf{m}_u) + \sum_{(u, v, w) \in E_{\text{gauge--gauge}}} 2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w) \, . \tag{2}
$$

### 2.1 Node-Local and Bifundamental Mixing Dimensions (`local_monopole_dim_2x`, `mixing_dim_2x`)

[`local_monopole_dim_2x(quiver, node_idx, m_vec)`](../reference/hilbert_series.md#mqtools.local_monopole_dim_2x) combines attached flavor hypermultiplets, self-loop matter, and the vector-multiplet root contribution $-2 \sum_{\alpha \in \Phi^+_u} \lvert \alpha(\mathbf{m}_u) \rvert$, while [`mixing_dim_2x`](../reference/hilbert_series.md#mqtools.mixing_dim_2x) evaluates the unitary bifundamental term

$$
2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w) = w \sum_{a, b} \lvert q_u m_{u,a} - q_v m_{v,b} \rvert \, , \tag{3}
$$

and also accepts `mixing_dim_2x(quiver, u, v, m_u, m_v)` (or `u_algebra`, `v_algebra`, `u_N`, `v_N` keywords) so `(2)` holds on orthosymplectic half-hypermultiplet and exceptional 2-node edges as well, whereas multi-node hyperedges connecting three or more gauge nodes enter $2\Delta(\mathbf{m})$ through [`delta_contribution`](../reference/hilbert_series.md#mqtools.delta_contribution) rather than pairwise `mixing_dim_2x` terms.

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

[`delta_contribution(quiver, m_map, grading_var=None)`](../reference/hilbert_series.md#mqtools.delta_contribution) sums `(2)` over the entire quiver for a flux dictionary `{node_id: flux_tuple}`, returning either the exact conformal dimension $\Delta(\mathbf{m}) = (0 + 3 + 3)/2 = 3$ or a [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) monomial $t^{\Delta(\mathbf{m})}$ when `grading_var="t"`.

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

A magnetic flux $\mathbf{m}_u$ breaks the gauge group $G_u$ to its stabilizer subgroup $G_u(\mathbf{m}_u) \subseteq G_u$. Dressed monopole operators carry Casimir invariants of $G_u(\mathbf{m}_u)$, contributing the classical dressing factor

$$
P_{G_u}(t; \mathbf{m}_u) = \prod_{k=1}^{\mathrm{rk}(G_u)} \frac{1}{1 - t^{d_k(\mathbf{m}_u)}} \, , \tag{4}
$$

where $d_k(\mathbf{m}_u)$ are the degrees of the fundamental Casimir invariants of $G_u(\mathbf{m}_u)$.

### 3.1 Stabilizer Casimir Factors (`prefactor` and `prefactor_series_2x`)

[`prefactor(m_vec, grading_var=None, algebra="U")`](../reference/hilbert_series.md#mqtools.prefactor) returns the closed-form rational `SeriesResult` for `(4)`, while [`prefactor_series_2x(m_vec, order_2x, algebra="U")`](../reference/hilbert_series.md#mqtools.prefactor_series_2x) returns the truncated Taylor dictionary `{2*k: c_k}` in exponents of $t^{1/2}$ up to `order_2x`: on $\mathrm{U}(3)$, fluxes `(0, 0, 0)`, `(1, 1, 0)`, and `(2, 1, 0)` break $\mathrm{U}(3)$ to $\mathrm{U}(3)$, $\mathrm{U}(2) \times \mathrm{U}(1)$, and $\mathrm{U}(1)^3$.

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

Combining `generate_fluxes`, `delta_contribution`, and `prefactor` reproduces `q.coulomb_hs(refined=True)` term by term according to `(1)`.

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

For a tree or star-shaped quiver, the Cartesian product of all gauge-node flux chambers grows as $\prod_v \binom{2M + r_v}{r_v}$. However, if a gauge node $c \in V_{\text{gauge}}$ is a cut-vertex (removing $c$ splits the gauge subgraph into $B \ge 2$ disconnected branches $\mathcal{B}_1, \dots, \mathcal{B}_B$), then for each fixed flux $\mathbf{m}_c$ on the hub node $c$, the monopole sum factors into a product of independent branch partition functions:

$$
\mathrm{HS}_{\mathcal{C}}(Q; t, \mathbf{z}) = \sum_{\mathbf{m}_c} P_{G_c}(t; \mathbf{m}_c)\, t^{\Delta_{\text{local}}(c, \mathbf{m}_c)} z_c^{\sum m_c} \prod_{\ell=1}^{B} Z_{\mathcal{B}_\ell}\big(t, \mathbf{z}_{\mathcal{B}_\ell} \mid \mathbf{m}_c\big) \, . \tag{5}
$$

![Cut-Vertex Branch Topologies](../assets/images/cut_vertex_branch_topologies.png)

### 4.1 Solver Routing Diagnostics (`estimate_hs_complexity` and `find_cut_vertices`)

[`estimate_hs_complexity(quiver, max_flux=10)`](../reference/hilbert_series.md#mqtools.estimate_hs_complexity) returns `False` when the solver selects leaf-peeling Dynamic Programming (DP) and `True` when it selects Depth-First Search (DFS); both engines execute in parallel over `num_cpus` worker threads when `num_cpus > 1` (see [Guide 18](18_parallel_hilbert_series.md)). [`find_cut_vertices(quiver)`](../reference/hilbert_series.md#mqtools.find_cut_vertices) lists all articulation gauge vertices, and [`get_best_cut_vertex(quiver)`](../reference/hilbert_series.md#mqtools.get_best_cut_vertex) selects the hub maximizing branch multiplicity.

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

[`decompose_branches(quiver, cut_vertex)`](../reference/hilbert_series.md#mqtools.decompose_branches) returns the node-ID sets of each branch attached to `cut_vertex`, and [`group_isomorphic_branches(quiver, branches)`](../reference/hilbert_series.md#mqtools.group_isomorphic_branches) groups graph-isomorphic legs so `mqtools` evaluates one representative leg per class and maps its fugacities onto the remaining copies.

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
