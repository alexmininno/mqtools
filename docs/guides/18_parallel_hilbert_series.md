# 18. Parallel Hilbert Series & Cut-Vertex Factorization

In this guide, we show how [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series) and the Coulomb-branch methods on [`Quiver`](../reference/quiver.md#mqtools.Quiver) sum the monopole formula in parallel over multiple CPU cores when `num_cpus > 1` (see [Tutorial 18](https://github.com/alexmininno/mqtools/blob/main/tutorials/18_parallel_hilbert_series_verification.py)). Passing `num_cpus > 1` distributes both dynamic programming along tree branches and depth-first traversal of the magnetic lattice, including refined and wreathed series.

---

## 1. Parallel Monopole Summation & Cut-Vertex Factorization (`num_cpus > 1`)

Let us first recall the monopole formula on the Coulomb branch. For a `Good` or `Ugly` 3d $\mathcal{N}=4$ [`Quiver`](../reference/quiver.md#mqtools.Quiver) $Q$ with gauge group $G = \prod_{v} G_v$, summing over dominant fluxes $\mathbf{m}$ in the GNO magnetic lattice $\Lambda_m(G) / \mathcal{W}_G$ gives

$$
\mathrm{HS}_C(Q; t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_m(G) / \mathcal{W}_G} t^{\Delta(\mathbf{m})}\, P_G(t; \mathbf{m})\, \mathbf{z}^{\mathbf{J}(\mathbf{m})} \, , \tag{1}
$$

where $P_G(t; \mathbf{m}) = \prod_v P_{G_v}(t; \mathbf{m}_v)$ collects the Casimir factors of the residual gauge group and $z_v$ refines the topological charge $J_v(\mathbf{m}_v)$ on each unitary node. Two routines distribute (1) over multiple cores when `num_cpus > 1`. Dynamic programming (DP) strips leaves of degree $1$ and sums the flux transitions at each parent node in parallel, combining the partial series in integer arithmetic of arbitrary precision. Depth-first summation (DFS), on the other hand, partitions the recursion tree by flux prefixes on the leading gauge nodes (extending the prefix depth whenever a decoupled node fixes its flux to zero). `mqtools` selects DFS whenever $Q$ carries refinement fugacities or dense cycles, as well as hypermultiplets charged under three or more gauge nodes. Note that `num_cpus` applies only to monopole sums on the Coulomb branch; Molien--Weyl integration on the Higgs branch runs on a single core.

Suppose next that the gauge subgraph of $Q$ has a cut vertex $v_0$ whose removal separates $B$ disconnected branches. Fixing $\mathbf{m}_{v_0}$ factorizes the unrefined monopole sum (1) into independent partition functions $\mathcal{Z}_b(t; \mathbf{m}_{v_0})$ on the branches according to

$$
\mathrm{HS}_C(Q; t) = \sum_{\mathbf{m}_{v_0} \in \Lambda_m(G_{v_0}) / \mathcal{W}_{G_{v_0}}} t^{\Delta_{\text{loc}}(v_0; \mathbf{m}_{v_0})}\, P_{G_{v_0}}(t; \mathbf{m}_{v_0}) \prod_{b=1}^{B} \mathcal{Z}_b(t; \mathbf{m}_{v_0}) \, , \tag{2}
$$

where $\Delta_{\text{loc}}(v_0; \mathbf{m}_{v_0})$ collects the vector-multiplet contribution at $v_0$ together with any fundamental flavors or self-loop matter on that node. Identical branches attached to $v_0$ are computed only once.

On an unframed component of unitary nodes, decoupling the overall $\mathrm{U}(1)$ eliminates the topological fugacity $z_{\text{dec}}$ of the chosen `decoupling_node` through

$$
z_{\text{dec}} \longmapsto \prod_{u \neq \text{dec}} z_u^{-r_u / r_{\text{dec}}} \, , \tag{3}
$$

where $r_u = N_u \ell_u$ weights each unitary rank $N_u$ by its integer lacing factor $\ell_u$ ($r_u = N_u$ for simply-laced quivers). Whenever $Q$ factorizes at cut vertices, `mqtools` multiplies all branch factors before applying (3) once at the root, keeping intermediate exponents integral on every branch. Parallel summation likewise supports ratios of root lengths on non-simply-laced quivers and `half_integer=True` orthosymplectic fluxes, together with $\mathrm{Spin}(N)$ covers and exceptional gauge nodes.

We compute the refined series on the Coulomb branch of $T[\mathrm{SU}(3)]$ together with the unrefined series of the two-junction quiver $D_6^{(1)}$ at `num_cpus=4` below, recovering the $\dim\mathfrak{so}(12) = 66$ global symmetry currents at order $t$.

```python
import mqtools as mq

q_tsu3 = mq.t_su(3)
q_d6 = mq.affine_dynkin_quiver("D6")
hs_tsu3 = q_tsu3.coulomb_hs(order=4, refined=True, num_cpus=4)
hs_d6 = q_d6.coulomb_hs(order=4, num_cpus=4)
print("T[SU(3)] unrefined:", hs_tsu3.unrefine())
print("T[SU(3)] PL       :", hs_tsu3.unrefine().pl())
print("D6^(1) unrefined  :", hs_d6)
```

```text
T[SU(3)] unrefined: 1 + 8*t + 35*t**2 + 111*t**3 + 286*t**4
T[SU(3)] PL       : 8*t - t**2 - t**3
D6^(1) unrefined  : 1 + 66*t + 1638*t**2 + 23100*t**3 + 222156*t**4
```

---

## 2. Parallel Wreathing Over Automorphism Subgroups

Given a finite subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ of diagram automorphisms, [`hilbert_series_coulomb_branch_wreathed`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed) and [`Quiver.wreathed_hs`](../reference/quiver.md#mqtools.Quiver.wreathed_hs) average over magnetic fluxes fixed by $\Gamma$ through

$$
\mathrm{HS}_C(Q \rtimes \Gamma; t, \mathbf{z}) = \frac{1}{\lvert \Gamma \rvert} \sum_{\gamma \in \Gamma} \mathrm{HS}_C^{(\gamma)}(Q; t, \mathbf{z}) \, , \tag{4}
$$

where $\mathrm{HS}_C^{(\gamma)}(Q; t, \mathbf{z})$ restricts the monopole sum to fluxes fixed by $\gamma \in \Gamma$, and each fixed-point sector is summed in parallel when `num_cpus > 1`. Folding the four outer $\mathrm{U}(1)$ legs of $D_4^{(1)}$ under $\Gamma \in \{1, \mathbb{Z}_2, S_3, S_4\}$ projects the $\mathfrak{so}(8)$ adjoint representation ($28$) at order $t$ onto $\mathfrak{so}(7)$ ($21$) and $\mathfrak{g}_2$ ($14$), down to $8$ invariants under $S_4$. Each $\gamma$-fixed lattice has smaller rank than the parent quiver.

```python
import mqtools as mq

q_d4 = mq.affine_dynkin_quiver("D4")
for grp in ("1", "Z2", "S3", "S4"):
    hs_w = q_d4.wreathed_hs(
        grp, branch="coulomb", order=2, refined=True, num_cpus=4
    )
    print(f"D4^(1) / {grp:<2s}: {hs_w.unrefine()}")
```

```text
D4^(1) / 1 : 1 + 28*t + 300*t**2
D4^(1) / Z2: 1 + 21*t + 195*t**2
D4^(1) / S3: 1 + 14*t + 104*t**2
D4^(1) / S4: 1 + 8*t + 48*t**2
```
