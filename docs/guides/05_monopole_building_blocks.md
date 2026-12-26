# 5. Monopole Building Blocks & Cut-Vertex Decomposition

For a good or ugly [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$ with gauge group $G = \prod_{u \in V_{\text{gauge}}} G_u$, the Coulomb-branch Hilbert series is given by the monopole formula ([arXiv:1309.2657](https://arxiv.org/abs/1309.2657)) summed over the Goddard--Nuyts--Olive (GNO) magnetic lattice $\Lambda_w^\vee / \mathcal{W}_G$. We compute each summand from [`generate_fluxes`](../reference/hilbert_series.md#mqtools.generate_fluxes) (ordered flux tuples in the Weyl chamber) and [`delta_contribution`](../reference/hilbert_series.md#mqtools.delta_contribution) (the conformal dimension $\Delta(\mathbf{m})$), together with [`prefactor`](../reference/hilbert_series.md#mqtools.prefactor) for the residual Casimir factors $P_{G_u}(t; \mathbf{m}_u)$. Tree-like and star-shaped quivers factorize along gauge cut-vertices into partition functions on the attached branches.

---

## 1. Weyl-Ordered GNO Flux Chambers (`generate_fluxes`)

![Monopole Benchmark Quivers](../assets/images/monopole_benchmark_quivers.png)

Let us start from a quiver with unitary or orthosymplectic nodes (including adjoint loops). Summing over GNO fluxes $\mathbf{m} = (\mathbf{m}_1, \dots, \mathbf{m}_V)$ in a single chamber $\Lambda_w^{\vee}(G) / \mathcal{W}_G$, the series on $\mathcal{M}_C$ is given by

$$
\mathrm{HS}_{\mathcal{C}}(t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_w^\vee / \mathcal{W}_G} P_G(t; \mathbf{m})\, t^{\Delta(\mathbf{m})} \prod_{i} z_i^{\sum_a m_{i,a}} \, . \tag{1}
$$

Here, [`generate_fluxes`](../reference/hilbert_series.md#mqtools.generate_fluxes) enumerates non-increasing tuples $M \ge m_1 \ge m_2 \ge \dots \ge m_r \ge -M$ at rank $r$ bounded by $M = \text{max\_flux}$, reducing the $(2M+1)^r$ hypercube to $\binom{2M+r}{r}$ points.

### 1.1 Unitary and Special Unitary Weyl Chambers

We obtain the $\mathrm{U}(N)$ chamber from all non-increasing tuples in $\mathbb{Z}^N$ with $M \ge m_1 \ge \dots \ge m_N \ge -M$, whereas tracelessness $\sum_{a=1}^N m_a = 0$ restricts $\mathrm{SU}(N)$ nodes to zero-sum tuples.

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

Weyl reflections for $\mathrm{USp}(2r)$ and $\mathrm{SO}(2r+1)$ act by $(\mathbb{Z}_2)^r \rtimes S_r$ and flip individual signs on the cocharacter lattice, restricting the chamber to $m_1 \ge \dots \ge m_r \ge 0$. Since $\mathcal{W}_{\mathrm{SO}(2r)}$ instead contains only an even number of sign reversals, the smallest entry $m_r$ can take either sign inside $m_1 \ge \dots \ge m_{r-1} \ge \lvert m_r \rvert \ge 0$. Passing `algebra` and `global_form` to [`generate_fluxes`](../reference/hilbert_series.md#mqtools.generate_fluxes) imposes these chamber inequalities on the generated tuples, while `half_integer=True` adds the shifted coset $(\mathbb{Z} + \tfrac{1}{2})^r$ required for diagonal $\mathbb{Z}_2$ quotients ([arXiv:2007.04667](https://arxiv.org/abs/2007.04667)).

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

### 1.3 Fractional $\mathbb{Z}_k$ Flux Cosets and Background Trace Targets

For cyclic center quotients such as $\mathrm{PSU}(N)$ or $\mathrm{SU}(N)/\mathbb{Z}_d$, magnetic fluxes take fractional values $m_a = M_a / k$ on shifted cosets $M_a \equiv r \pmod{k}$. Setting `flux_scale=k` and `flux_residue=r` ($0 \le r < k$) in [`generate_fluxes`](../reference/hilbert_series.md#mqtools.generate_fluxes) enumerates these rational tuples in the Weyl chamber, whereas `trace_target` fixes the scaled sum $\sum_{a=1}^N M_a$ on `"SU"` nodes when a background baryonic flux is turned on. Here, `flux_residue=1` at `flux_scale=3` selects the $\mathbb{Z}_3$-shifted $\mathrm{PSU}(3)$ chamber.

```python
import mqtools as mq

fluxes_psu3 = list(
    mq.generate_fluxes(
        rank=2,
        max_flux=1,
        algebra="SU",
        N=3,
        global_form="PSU",
        flux_scale=3,
        flux_residue=1,
        trace_target=0,
    )
)
fluxes_baryon = list(
    mq.generate_fluxes(
        rank=2,
        max_flux=2,
        algebra="SU",
        N=3,
        flux_scale=1,
        flux_residue=0,
        trace_target=2,
    )
)
print("PSU(3) Z_3 coset (r=1, M=1):", fluxes_psu3)
print("SU(3) trace_target=2 (M=2) :", fluxes_baryon)
```

```text
PSU(3) Z_3 coset (r=1, M=1): [(1/3, 1/3, -2/3)]
SU(3) trace_target=2 (M=2) : [(2, 2, -2), (2, 1, -1), (2, 0, 0), (1, 1, 0)]
```

---

## 2. Conformal Dimension $\Delta(\mathbf{m})$ (`delta_contribution`)

The R-charge $\Delta(\mathbf{m})$ of a bare monopole operator of flux $\mathbf{m}$ combines the negative root contribution of the vector multiplets with all half-hypermultiplet weights $\mathcal{R}_{\text{half}}$ ([arXiv:hep-th/0206054](https://arxiv.org/abs/hep-th/0206054); [arXiv:0807.3720](https://arxiv.org/abs/0807.3720)) and is given by

$$
\Delta(\mathbf{m}) = -\sum_{\alpha \in \Phi^+(G)} \lvert \alpha(\mathbf{m}) \rvert + \frac{1}{2}\sum_{\rho \in \mathcal{R}_{\text{half}}} \lvert \rho(\mathbf{m}) \rvert \, , \tag{2}
$$

where $\Phi^+(G)$ denotes the positive roots of $G$. [`delta_contribution`](../reference/hilbert_series.md#mqtools.delta_contribution) sums all vector and matter terms in (2) for a flux dictionary `{node_id: flux_tuple}`, returning either the rational conformal dimension $\Delta(\mathbf{m})$ or, when `grading_var` is set, the [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) monomial $t^{\Delta(\mathbf{m})}$.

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

## 3. Residual Casimir Factors (`prefactor`)

Each magnetic flux $\mathbf{m}_u$ breaks $G_u$ to its centralizer $G_u(\mathbf{m}_u) \subseteq G_u$, dressing bare monopoles by Casimir invariants of $G_u(\mathbf{m}_u)$ through the factor

$$
P_{G_u}(t; \mathbf{m}_u) = \prod_{k=1}^{\mathrm{rk}(G_u)} \frac{1}{1 - t^{d_k(\mathbf{m}_u)}} \, , \tag{3}
$$

where $d_k(\mathbf{m}_u)$ are the Casimir degrees of $G_u(\mathbf{m}_u)$.

### 3.1 Stabilizer Casimir Factors for Unitary and Orthosymplectic Nodes

[`prefactor`](../reference/hilbert_series.md#mqtools.prefactor) returns (3) as a rational `SeriesResult`. Coincident or vanishing entries in $\mathbf{m}_u$ enlarge the residual stabilizer. On $\mathrm{U}(3)$, $(0, 0, 0)$ preserves the full group with Casimir degrees $(1, 2, 3)$, whereas $(1, 1, 0)$ leaves $\mathrm{U}(2) \times \mathrm{U}(1)$. At zero flux $(0, 0)$, $\mathrm{USp}(4)$ and $\mathrm{SO}(4)$ carry degrees $(2, 4)$ and $(2, 2)$, respectively. Turning on $(1, 0)$ on $\mathrm{USp}(4)$ breaks the group to $\mathrm{U}(1) \times \mathrm{USp}(2)$, while $(1, 1)$ on $\mathrm{SO}(4)$ leaves $\mathrm{U}(2)$ with degrees $(1, 2)$.

```python
import mqtools as mq

cases = [
    ("U(3)  ", "U", 3, (0, 0, 0)),
    ("U(3)  ", "U", 3, (1, 1, 0)),
    ("USp(4)", "USp", 4, (0, 0)),
    ("USp(4)", "USp", 4, (1, 0)),
    ("SO(4) ", "SO", 4, (0, 0)),
    ("SO(4) ", "SO", 4, (1, 1)),
]
for label, alg, n, m in cases:
    print(f"{label} m = {str(m):<9}: P = {mq.prefactor(m, algebra=alg, N=n)}")
```

```text
U(3)   m = (0, 0, 0): P = 1/((1 - t)*(1 - t**2)*(1 - t**3))
U(3)   m = (1, 1, 0): P = 1/((1 - t)**2*(1 - t**2))
USp(4) m = (0, 0)   : P = 1/((1 - t**2)*(1 - t**4))
USp(4) m = (1, 0)   : P = 1/((1 - t)*(1 - t**2))
SO(4)  m = (0, 0)   : P = 1/(1 - t**2)**2
SO(4)  m = (1, 1)   : P = 1/((1 - t)*(1 - t**2))
```

### 3.2 Term-by-Term Assembly of the Monopole Sum

We can now combine `generate_fluxes` with `delta_contribution` and `prefactor` on $T[\mathrm{SU}(3)]$ to assemble (1) term by term and verify that the result matches `q.coulomb_hs(refined=True)`.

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

The Cartesian product of Weyl chambers over all gauge nodes scales on a general quiver as $\prod_v \binom{2M + r_v}{r_v}$. Whenever a cut-vertex gauge node $c \in V_{\text{gauge}}$ splits the gauge subgraph into $B \ge 2$ disconnected branches $\mathcal{B}_1, \dots, \mathcal{B}_B$, fixing $\mathbf{m}_c$ at the junction factorizes the monopole sum into

$$
\mathrm{HS}_{\mathcal{C}}(Q; t, \mathbf{z}) = \sum_{\mathbf{m}_c} P_{G_c}(t; \mathbf{m}_c)\, t^{\Delta_{\text{local}}(c, \mathbf{m}_c)} z_c^{\sum m_c} \prod_{\ell=1}^{B} Z_{\mathcal{B}_\ell}\big(t, \mathbf{z}_{\mathcal{B}_\ell} \mid \mathbf{m}_c\big) \, . \tag{4}
$$

![Cut-Vertex Branch Topologies](../assets/images/cut_vertex_branch_topologies.png)

`q.coulomb_hs` detects gauge cut-vertices on tree-like and star-shaped quivers and applies (4) recursively whenever branch factorization reduces the lattice count relative to a joint flux search. Identical legs attached to the same junction are grouped up to isomorphism so that only one representative branch is summed and raised to its multiplicity, as on $E_7^{(1)}$, where the two $\mathrm{U}(1) - \mathrm{U}(2) - \mathrm{U}(3)$ tails meeting at the central $\mathrm{U}(4)$ node are computed once. Both cut-vertex and cyclic sums also run in parallel on multiple CPU cores when `num_cpus > 1` (see [Guide 18](18_parallel_hilbert_series.md)).
