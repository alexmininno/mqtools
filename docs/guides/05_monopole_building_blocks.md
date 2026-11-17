# 05. Monopole Building Blocks & Cut-Vertex Decomposition

Rather than treating the Cremonesi--Hanany--Zaffaroni monopole formula as an opaque black box, `mqtools` exposes all low-level building blocks of the Coulomb branch evaluation: **Weyl-ordered GNO flux chambers**, **local and bifundamental monopole conformal dimensions**, **classical residual gauge dressing factors**, and **cut-vertex branch factorization**.

---

## 1. Benchmark Quivers for Monopole Mechanics

![Monopole Benchmark Quivers](../assets/images/monopole_benchmark_quivers.png)

Across unitary, adjoint-loop, and orthosymplectic quivers, the Coulomb branch Hilbert series sums over GNO magnetic fluxes $\mathbf{m} = (\mathbf{m}_1, \dots, \mathbf{m}_V)$ in the dominant Weyl chamber $\Lambda_w^{\vee}(G) / \mathcal{W}_G$ according to

$$
\mathrm{HS}_{\mathcal{C}}(t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_w^\vee / \mathcal{W}_G} P_G(t; \mathbf{m})\, t^{\Delta(\mathbf{m})} \prod_{i} z_i^{\sum_a m_{i,a}}.
$$

---

## 2. Generating Weyl-Ordered GNO Flux Lattices (`generate_fluxes`)

The function [`generate_fluxes(rank, max_flux)`](../reference/hilbert_series.md#mqtools.generate_fluxes) enumerates all Weyl-ordered integer tuples $M \ge m_1 \ge m_2 \ge \dots \ge m_r \ge -M$ for a rank-$r$ gauge node up to a cutoff $M = \text{max\_flux}$, reducing the $(2M+1)^r$ hypercube to $\binom{2M+r}{r}$ dominant lattice points. Additional Weyl chamber constraints filter this sequence for non-unitary gauge groups:

- **Unitary $\mathrm{U}(N)$**: All tuples $M \ge m_1 \ge m_2 \ge \dots \ge m_N \ge -M$.
- **Special Unitary $\mathrm{SU}(N)$**: Traceless dominant tuples with $\sum_{a=1}^N m_a = 0$.
- **Symplectic $\mathrm{USp}(2r)$ & Odd Orthogonal $\mathrm{SO}(2r+1)$**: Non-negative tuples $M \ge m_1 \ge \dots \ge m_r \ge 0$.
- **Even Orthogonal $\mathrm{SO}(2r)$**: Dominant tuples $M \ge m_1 \ge \dots \ge m_{r-1} \ge |m_r| \ge 0$.

```python
import mqtools as mq

fluxes_u2 = list(mq.generate_fluxes(rank=2, max_flux=1))
fluxes_su2 = [m for m in mq.generate_fluxes(rank=2, max_flux=2) if sum(m) == 0]
fluxes_usp4 = [m for m in mq.generate_fluxes(rank=2, max_flux=1) if m[-1] >= 0]
fluxes_so4 = [m for m in mq.generate_fluxes(rank=2, max_flux=1) if m[-2] >= abs(m[-1])]

print("U(2) fluxes (max_flux=1):        ", fluxes_u2)
print("SU(2) traceless (max_flux=2):    ", fluxes_su2)
print("USp(4) / SO(5) chamber (M=1):    ", fluxes_usp4)
print("SO(4) chamber (m_1 >= |m_2|, M=1):", fluxes_so4)
```

```text
U(2) fluxes (max_flux=1):         [(1, 1), (1, 0), (1, -1), (0, 0), (0, -1), (-1, -1)]
SU(2) traceless (max_flux=2):     [(2, -2), (1, -1), (0, 0)]
USp(4) / SO(5) chamber (M=1):     [(1, 1), (1, 0), (0, 0)]
SO(4) chamber (m_1 >= |m_2|, M=1): [(1, 1), (1, 0), (1, -1), (0, 0)]
```

---

## 3. Additive Decomposition of $2\Delta(\mathbf{m})$

To avoid floating-point arithmetic during lattice enumeration, `mqtools` computes the **doubled conformal dimension** $2\Delta(\mathbf{m}) \in \mathbb{Z}$ as a sum of local node contributions and edge mixing contributions,

$$
2\Delta(\mathbf{m}) = \sum_{u \in V_{\text{gauge}}} 2\Delta_{\text{local}}(u, \mathbf{m}_u) + \sum_{(u, v, w) \in E_{\text{gauge--gauge}}} 2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w) = 2\,\mathrm{delta\_contribution}(Q, \mathbf{m}).
$$

- [`local_monopole_dim_2x(quiver, node_idx, m_vec, flavor_map=None)`](../reference/hilbert_series.md#mqtools.local_monopole_dim_2x): Evaluates the node-local contribution at gauge node $u \in V_{\text{gauge}}$, combining attached flavor hypermultiplets, self-loop matter, and the negative vector multiplet root sum $-2 \sum_{\alpha \in \Phi^+_u} |\alpha(\mathbf{m}_u)|$.
- [`mixing_dim_2x(m_u, m_v, edge_weight=1)`](../reference/hilbert_series.md#mqtools.mixing_dim_2x): Evaluates the bifundamental hypermultiplet interaction along an edge with multiplicity $w$ or directed charge tuple $(q_u, q_v)$ via

$$
2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w) = w \sum_{a, b} |q_u m_{u,a} - q_v m_{v,b}|.
$$

- [`delta_contribution(quiver, m_map, grading_var=None, as_exponent=False)`](../reference/hilbert_series.md#mqtools.delta_contribution): Evaluates the total conformal dimension $\Delta(\mathbf{m})$ across the entire quiver for a dictionary `{node_id: flux_tuple}` (or returns `SeriesResult(t**Delta(m))` when `grading_var="t"`).

```python
q_tsu3 = mq.Quiver("1 - 2 - [3]")
m0 = (1,)
m1 = (2, -1)

# 1. Local dimension at node 0 (U(1), no flavor) -> 0
d2_loc_0 = mq.local_monopole_dim_2x(q_tsu3, 0, m0)

# 2. Local dimension at node 1 (U(2) coupled to [3] with weight 1)
#    Vector: -2*|2 - (-1)| = -6; Flavor [3]: 3*(|2| + |-1|) = +9 -> Total = +3
d2_loc_1 = mq.local_monopole_dim_2x(q_tsu3, 1, m1)

# 3. Bifundamental mixing between node 0 and node 1: |1 - 2| + |1 - (-1)| = 1 + 2 = 3
d2_mix_01 = mq.mixing_dim_2x(m0, m1, edge_weight=1)

# 4. Total Delta(m) via delta_contribution: (0 + 3 + 3) // 2 = 3
delta_tot = mq.delta_contribution(q_tsu3, {0: m0, 1: m1})

print(f"2*Delta_loc(0) = {d2_loc_0}, 2*Delta_loc(1) = {d2_loc_1}, 2*Delta_mix(0,1) = {d2_mix_01}")
print(f"Total Delta(m) = {delta_tot} == {(d2_loc_0 + d2_loc_1 + d2_mix_01) // 2}")
```

```text
2*Delta_loc(0) = 0, 2*Delta_loc(1) = 3, 2*Delta_mix(0,1) = 3
Total Delta(m) = 3 == 3
```

---

## 4. Residual Gauge Dressing Factors (`prefactor` & `prefactor_series_2x`)

A magnetic flux $\mathbf{m}_u$ breaks the gauge group $G_u$ to its stabilizer subgroup $G_u(\mathbf{m}_u) \subseteq G_u$. Dressed monopole operators carry Casimir invariants of $G_u(\mathbf{m}_u)$, contributing the classical dressing factor

$$
P_{G_u}(t; \mathbf{m}_u) = \prod_{k=1}^{\mathrm{rank}(G_u)} \frac{1}{1 - t^{d_k(\mathbf{m}_u)}},
$$

where $d_k(\mathbf{m}_u)$ are the degrees of the fundamental Casimir invariants of $G_u(\mathbf{m}_u)$.

- [`prefactor(m_vec, grading_var=None, algebra='U', N=None, global_form=None, parity_eta=0)`](../reference/hilbert_series.md#mqtools.prefactor): Returns the closed-form rational `SeriesResult` for $P_{G_u}(t; \mathbf{m}_u)$.
- [`prefactor_series_2x(m_vec, order_2x, algebra='U', N=None, global_form=None, parity_eta=0)`](../reference/hilbert_series.md#mqtools.prefactor_series_2x): Returns the truncated Taylor dictionary `{2*k: c_k}` in exponents of $t^{1/2}$ up to `order_2x`.

```python
for m in [(0, 0, 0), (1, 1, 0), (2, 1, 0)]:
    p_sym = mq.prefactor(m, algebra="U")
    p_dict = dict(sorted(mq.prefactor_series_2x(m, order_2x=6, algebra="U").items()))
    print(f"m = {m}: P_U(3)(t; m) = {str(p_sym):<28} | series_2x = {p_dict}")
```

```text
m = (0, 0, 0): P_U(3)(t; m) = 1/((1 - t)*(1 - t**2)*(1 - t**3)) | series_2x = {0: 1, 2: 1, 4: 2, 6: 3}
m = (1, 1, 0): P_U(3)(t; m) = 1/((1 - t)**2*(1 - t**2))    | series_2x = {0: 1, 2: 2, 4: 4, 6: 6}
m = (2, 1, 0): P_U(3)(t; m) = 1/(1 - t)**3                 | series_2x = {0: 1, 2: 3, 4: 6, 6: 10}
```

### Manual Assembly of the Monopole Formula

Combining `generate_fluxes`, `delta_contribution`, and `prefactor` reproduces `q.coulomb_hs()` term by term:

```python
t, z0, z1 = mq.symbols("t z0 z1")
order = 2
manual_series = 0

for m0 in mq.generate_fluxes(rank=1, max_flux=order):
    p0_t = mq.prefactor(m0, grading_var=t, algebra="U").expand(order=order)
    for m1 in mq.generate_fluxes(rank=2, max_flux=order):
        d = mq.delta_contribution(q_tsu3, {0: m0, 1: m1})
        if d <= order:
            p1_t = mq.prefactor(m1, grading_var=t, algebra="U").expand(order=order - int(d))
            t_delta = mq.delta_contribution(q_tsu3, {0: m0, 1: m1}, grading_var=t)
            top_monomial = (z0 ** sum(m0)) * (z1 ** sum(m1))
            manual_series += (t_delta * top_monomial * p0_t * p1_t).expand(order=order)

hs_manual = manual_series.expand(order=order)
hs_kernel = q_tsu3.coulomb_hs(order=order, refined=True)

print("Manual unrefined sum:", hs_manual.unrefine())
print("Built-in evaluator:  ", hs_kernel.unrefine())
print("Exact refined match: ", hs_manual == hs_kernel)
```

```text
Manual unrefined sum: 1 + 8*t + 35*t**2
Built-in evaluator:   1 + 8*t + 35*t**2
Exact refined match:  True
```

---

## 5. Cut-Vertex Decomposition & Branch Factorization

For a tree or star-shaped quiver, the naive Cartesian product of all gauge-node flux lattices scales exponentially with the number of nodes. However, if a gauge node $c \in V_{\text{gauge}}$ is a **cut-vertex** (removing $c$ splits the gauge subgraph into $B \ge 2$ disconnected branches $\mathcal{B}_1, \dots, \mathcal{B}_B$), then for each fixed flux $\mathbf{m}_c$ on the hub node $c$, the monopole sum **factors into a product of independent branch partition functions**,

$$
\mathrm{HS}_{\mathcal{C}}(Q; t, \mathbf{z}) = \sum_{\mathbf{m}_c} P_{G_c}(t; \mathbf{m}_c)\, t^{\Delta_{\text{local}}(c, \mathbf{m}_c)} z_c^{\sum m_c} \prod_{\ell=1}^{B} Z_{\mathcal{B}_\ell}\big(t, \mathbf{z}_{\mathcal{B}_\ell} \mid \mathbf{m}_c\big).
$$

Furthermore, if several branches are graph-isomorphic (such as the symmetric legs of a star quiver), `mqtools` evaluates a single representative branch once and maps its variables onto the isomorphic copies.

![Cut-Vertex Branch Topologies](../assets/images/cut_vertex_branch_topologies.png)

### Complexity Routing & Cut-Vertex Inspection

`mqtools` provides five functions to inspect solver routing and cut-vertex factorization:

- [`estimate_hs_complexity(quiver, max_flux=10, force_dfs=False, ...)`](../reference/hilbert_series.md#mqtools.estimate_hs_complexity): Returns `False` when the solver routes to **Dynamic Programming (DP)** (leaf-peeling transfer matrices and active-frontier state tables) and `True` when it routes to **Depth-First Search (DFS)**. Both the DP engine (`_dp_core_engine_parallel_numba`) and the DFS engine (`compute_dfs_parallel_*`) execute in parallel across `num_cpus` worker threads when `num_cpus > 1` (for both full quivers and cut-vertex branches; see [Guide 18](18_parallel_hilbert_series.md)).
- [`find_cut_vertices(quiver)`](../reference/hilbert_series.md#mqtools.find_cut_vertices): Returns the `set[int]` of all articulation gauge node indices in the quiver.
- [`get_best_cut_vertex(quiver)`](../reference/hilbert_series.md#mqtools.get_best_cut_vertex): Returns the gauge node index $c$ whose removal maximizes the number of disconnected branches.
- [`decompose_branches(quiver, cut_vertex)`](../reference/hilbert_series.md#mqtools.decompose_branches): Returns `list[set[int]]` of node-ID sets for each branch attached to `cut_vertex` (each containing its gauge nodes, attached flavor nodes, and `cut_vertex`).
- [`group_isomorphic_branches(quiver, branches)`](../reference/hilbert_series.md#mqtools.group_isomorphic_branches): Groups structurally identical branches into `(rep_branch, [map_1, map_2, ...])` equivalence classes.

```python
q_e7 = mq.affine_dynkin_quiver("E7", k=1)

uses_dfs = mq.estimate_hs_complexity(q_e7, max_flux=4)
cut_v = mq.get_best_cut_vertex(q_e7)
branches = mq.decompose_branches(q_e7, cut_v)
grouped = mq.group_isomorphic_branches(q_e7, branches)

print("Uses DFS (False -> DP):", uses_dfs)
print("All cut vertices:      ", sorted(mq.find_cut_vertices(q_e7)))
print("Best cut vertex:       ", cut_v, "with node", q_e7[cut_v].label)
print("Branches at hub:       ", [sorted(b) for b in branches])
for idx, (rep_b, maps) in enumerate(grouped):
    print(f"Isomorphism class {idx}: rep={sorted(rep_b)}, multiplicity={len(maps)}")
```

```text
Uses DFS (False -> DP): False
All cut vertices:       [1, 2, 3, 4, 5]
Best cut vertex:        3 with node U(4)
Branches at hub:        [[0, 1, 2, 3], [3, 4, 5, 6], [3, 7]]
Isomorphism class 0: rep=[0, 1, 2, 3], multiplicity=2
Isomorphism class 1: rep=[3, 7], multiplicity=1
```

On $E_7^{(1)}$, cut-vertex decomposition at the central $\mathfrak{u}(4)$ node `3` splits the quiver into three branches (`[0, 1, 2, 3]`, `[3, 4, 5, 6]`, `[3, 7]`), detects that the two long legs are isomorphic (`multiplicity=2`), and routes the calculation through leaf-peeling DP (`uses_dfs = False`).
