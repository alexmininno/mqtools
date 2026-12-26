# 17. Quiver Catalogs, Star Mergers & FI-Deformation Scans

We construct non-isomorphic 3d $\mathcal{N}=4$ magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) catalogs and trace their FI-deformation networks using `mqtools.generation` (see [Reference: Generation & Catalogs](../reference/generation.md)). Let us start with the Dynkin and quotient families subtracted along Hasse diagrams.

---

## 1. Dynkin and Quotient Quiver Families

Each built-in family accepts indexing by Cartan label together with bounds on the rank or on the quaternionic dimension of the Coulomb branch, which for a quiver $Q$ of unitary nodes reads

$$
\dim_{\mathbb{H}} \mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} r_v - \delta_{\text{unframed}} \, , \tag{1}
$$

where $r_v$ denotes the rank of gauge node $v$, with $\delta_{\text{unframed}} = 1$ in the absence of flavor framing and $\delta_{\text{unframed}} = 0$ otherwise.

### 1.1 Finite Dynkin Quivers & Unit-Rank Subquivers (`DynkinDiagram` & `dynkin_quivers`)

[`DynkinDiagram`](../reference/generation.md#mqtools.DynkinDiagram) and [`dynkin_quivers`](../reference/generation.md#mqtools.dynkin_quivers) collect the finite Dynkin quivers from $A_n$ to $G_2$ whose gauge ranks equal the Kac comarks $a_i^\vee$ left after deleting the affine root $\alpha_0$ of $\mathfrak{g}^{(1)}$. Low-rank coincidences (such as $A_3 \cong D_3$) appear only once up to isomorphism. For a single subtraction step, [`dynkin_quiver`](../reference/core.md#mqtools.dynkin_quiver) builds either the comark-weighted diagram or, when `unit_ranks=True` as in FI moves, its unit-rank counterpart.

```python
import mqtools as mq

fin_a = mq.dynkin_quivers(algebra="A", rank_limit=4, min_cb=2, max_cb=6)
fin_unit = mq.dynkin_quiver("D4", unit_ranks=True)
print(
    "Comark-weighted A-type (2<=CB<=6):",
    fin_a.names,
    "-> dim_CB =",
    [q.dim_cb for q in fin_a],
)
print(
    "Unit-rank D4 template            :",
    fin_unit.ranks,
    "| dim_CB =",
    fin_unit.dim_cb,
)
```

```text
Comark-weighted A-type (2<=CB<=6): ['A3', 'A4'] -> dim_CB = [2, 3]
Unit-rank D4 template            : {0: 1, 1: 1, 2: 1, 3: 1} | dim_CB = 3
```

### 1.2 Affine Dynkin & Quotient Quiver Families (`affine_dynkin_quivers` & `quotient_quivers`)

[`affine_dynkin_quivers`](../reference/generation.md#mqtools.affine_dynkin_quivers) generates untwisted affine Dynkin quivers $\mathfrak{g}^{(1)}$ from $A_n^{(1)}$ to $G_2^{(1)}$ at minimal ($k = 1$) or integer-scaled ($k \ge 2$) ranks, while [`quotient_quivers`](../reference/generation.md#mqtools.quotient_quivers) collects the quotient chains (unitary or orthosymplectic). Non-simply-laced diagrams such as $F_4^{(1)}$ and $G_2^{(1)}$, however, have no Lagrangian Higgs branch. Their `dim_hb` property therefore returns `None`.

For a single leg, [`quotient_quiver`](../reference/generation.md#mqtools.quotient_quiver) builds one chain on demand, while [`mute_warnings`](../reference/core.md#mqtools.mute_warnings) suppresses non-Lagrangian warnings.

```python
import mqtools as mq

aff_ef = mq.affine_dynkin_quivers(rank_limit=6, algebra=["E", "F"])
q_c3 = mq.quotient_quiver("C3", k=1)
os_quots = mq.quotient_quivers(orthosymplectic=True, rank_limit=4)
with mq.mute_warnings():
    ef_dims = [(nm, int(q.dim_cb), q.dim_hb) for nm, q in aff_ef.items()]
print("Affine E/F (r<=6) :", ef_dims)
print(f"Quotient C3 (k=1) : nodes={q_c3.n}, dim_CB={q_c3.dim_cb}")
print("OS quotients      :", os_quots.names)
```

```text
Affine E/F (r<=6) : [('E6^(1)', 11, 1), ('F4^(1)', 8, None)]
Quotient C3 (k=1) : nodes=6, dim_CB=20
OS quotients      : ['SU(2)', 'SU(3)', 'G2', 'SO(7)']
```

### 1.3 Twisted Affine Quivers & Elementary Transverse Slices

We also include twisted Kac--Moody algebras and non-nilpotent transverse slices in our quiver catalogs. Passing `include_twisted=True` to [`AffineDynkinQuivers`](../reference/generation.md#mqtools.AffineDynkinQuivers) (or setting the twist order $\ell \in \{2, 3\}$ on [`Quiver.affine`](../reference/quiver.md#mqtools.Quiver.affine)) adds the twisted diagrams from $A_{2n}^{(2)}$ to $D_4^{(3)}$, where weighting each vertex by its dual comark $a_i^\vee$ keeps every node balanced and gives Coulomb dimension $\sum_{i=0}^r a_i^\vee - 1$ (five for $D_4^{(3)}$).

```python
import mqtools as mq

tw_cat = mq.AffineDynkinQuivers(rank_limit=4, include_twisted=True)
tw_only = [nm for nm in tw_cat.names if not nm.endswith("^(1)")]
q_d4_3 = mq.Quiver.affine("D4", twist=3)
print("Twisted affine (r<=4):", tw_only)
print("D4^(3):", str(q_d4_3).splitlines()[0], f"(dim_CB={q_d4_3.dim_cb})")
```

```text
Twisted affine (r<=4): ['A2^(2)', 'A3^(2)', 'A4^(2)', 'D4^(2)', 'D4^(3)']
D4^(3): (1) - (2) =(1,3)= (3) (dim_CB=5)
```

An **isolated conical symplectic singularity (ICSS)** is a normal affine cone carrying a $\mathbb{C}^\times$-graded holomorphic symplectic form whose singular locus consists only of the cone apex $\{0\}$, so its Hasse diagram reduces to a single step. Beyond Kleinian surfaces ($A_m$, $D_m$) and minimal-orbit closures ($a_n, \dots, g_2$), [`ElementarySliceQuivers`](../reference/generation.md#mqtools.ElementarySliceQuivers) and [`elementary_slice_quivers`](../reference/generation.md#mqtools.elementary_slice_quivers) collect the slice families with unitary, non-simply-laced, and $(p, q)$-charged edges tabulated below:

| Slice Family | Representative Keys | Slice $\dim_{\mathbb{H}}$ | Realization & References |
| :--- | :--- | :---: | :--- |
| Non-normal & loop slices ($m$, $h_{k,\ell}$) | `"m"`, `"h_{2,3}"` | $1$, $k$ | Jordan loop `(1)@` normalizing to $\mathbb{C}^2$ and looped NSL slices ([arXiv:2010.05889](https://arxiv.org/abs/2010.05889)) |
| Quasi-minimal & twisted ICSS ($a\mathfrak{g}_2$, $c\mathfrak{g}_2$, $a\mathfrak{c}_n$, $c\mathfrak{f}_4$, $a\mathfrak{e}_6$, $a\mathfrak{f}_4$) | `"ag2"`, `"ac_3"`, `"ae6"`, `"af4"` | $2$, $n$, $5$, $11$ | Abelian cyclic/chain slices and twisted $A_4^{(2)}$, $D_4^{(3)}$, $E_6^{(2)}$ ([arXiv:2312.05304](https://arxiv.org/abs/2312.05304); [arXiv:2504.05373](https://arxiv.org/abs/2504.05373)) |
| Non-abelian ICSS ($gb_n \equiv \mathfrak{g}\mathrm{SO}(2n+1)$, $gc_n$, $gd_n \equiv \mathfrak{g}\mathrm{SO}(2n)$) | `"gb_2"`, `"gc_1"`, `"gd_3"` | $2n$, $2n+1$, $2n-1$ | Non-simply-laced and $(3,2)$-edge non-abelian ICSS quivers ([arXiv:2504.05373](https://arxiv.org/abs/2504.05373); [arXiv:2608.06451](https://arxiv.org/abs/2608.06451)) |
| Four-dimensional $\mathbb{C}^4/\Gamma$ & tri-node ICSS ($\mathcal{Y}(d)$, $\mathcal{J}_{k_1,k_2}$) | `"Y(4)"`, `"J_{2,3}"` | $2$, $3$ | Cyclic $\mathbb{C}^4/\mathbb{Z}_d$ ($d \ge 4$) and $(1)\Leftarrow(2)\Rightarrow(1)$ slices ([arXiv:2312.05304](https://arxiv.org/abs/2312.05304); [arXiv:2504.05373](https://arxiv.org/abs/2504.05373)) |

[`identify_elementary_slice`](../reference/generation.md#mqtools.identify_elementary_slice) recovers the slice label of any quiver up to isomorphism and $(k + 1)S$ unions. Alternating $\mathrm{SO}$--$\mathrm{USp}$ slices live in [`OrthosymplecticSliceQuivers`](../reference/generation.md#mqtools.OrthosymplecticSliceQuivers), where `subtraction_chains=True` appends gauge-difference chains without framing (`b2_sub`, `b3_sub`, `c1_sub`, `c2_sub`, `c3_sub`) for linear orthosymplectic `QuiverSubtraction`.

```python
import mqtools as mq

esq = mq.elementary_slice_quivers(rank_limit=3)
icss_sample = [
    (
        lbl,
        mq.elementary_slice_quiver(lbl).dim_cb,
        mq.identify_elementary_slice(mq.elementary_slice_quiver(lbl)),
    )
    for lbl in ("gc_1", "gb_2", "gd_3", "Y(4)", "J_{2,3}")
]
os_base = mq.OrthosymplecticSliceQuivers(rank_limit=3, subtraction_chains=False)
os_cat = mq.OrthosymplecticSliceQuivers(rank_limit=3, subtraction_chains=True)
print("ICSS slices:", icss_sample)
print(
    f"Elementary catalog (r<=3): {len(esq)} slices | "
    f"OS templates: {len(os_base)} -> {len(os_cat)} with subtraction_chains=True"
)
```

```text
ICSS slices: [('gc_1', 3, 'gc_1'), ('gb_2', 4, 'gb_2'), ('gd_3', 5, 'gd_3'), ('Y(4)', 2, 'Y(4)'), ('J_{2,3}', 3, 'J_{2,3}')]
Elementary catalog (r<=3): 28 slices | OS templates: 16 -> 21 with subtraction_chains=True
```

---

## 2. Class $\mathcal{S}$ Star Mergers, Framed Stars & Multigraph Catalogs

For a Class $\mathcal{S}$ fixture of type $A_{N-1}$ at genus zero with $k$ punctures $\{\rho^{(1)}, \dots, \rho^{(k)}\}$ ($\rho^{(a)} \vdash N$), gluing $k$ linear tails $T_{\rho^{(a)}}[\mathrm{SU}(N)]$ onto a central $\mathrm{U}(N)$ node gives a star-shaped quiver with balance excess

$$
e_{\text{center}} = \sum_{a=1}^{k} \bigl(N - \rho_1^{(a)}\bigr) - 2N \, . \tag{2}
$$

![Unitary Class-S, Orthosymplectic Class-S, and Non-Class-S Framed Star Quivers](../assets/images/star_catalogs_and_bfs_pipeline.png)

### 2.1 Gluing $T_\rho[G]$ Tails with `star_quiver` & `TRhoSigmaMerger`

We glue unitary or orthosymplectic tails $T_\rho[G]$ along their common flavor node with [`star_quiver`](../reference/core.md#mqtools.star_quiver) or [`TRhoSigmaMerger`](../reference/generation.md#mqtools.TRhoSigmaMerger), both of which store the puncture partitions on the quiver. When $N = 3$ with three maximal punctures $[1^3]$, or $N = 4$ with $([1^4], [1^4], [2^2])$, the excess in (2) vanishes and reproduces $E_6^{(1)}$ and $E_7^{(1)}$. Orthosymplectic hubs also admit global forms and discrete theta angles.

```python
import mqtools as mq

q_e6_star = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
q_e7_star = mq.TRhoSigmaMerger.merge([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
q_os_star = mq.star_quiver(
    [[1] * 6, [1] * 6, [3, 1, 1, 1]],
    central_node_type="SO_even",
    ortho_global_form="O+",
    central_global_form="O",
    central_discrete_theta="+",
)
print(
    f"SU(3) star: nodes={q_e6_star.n}, dim_CB={q_e6_star.dim_cb}, dim_HB={q_e6_star.dim_hb}, legs={q_e6_star.generating_partitions}"
)
print(
    f"SU(4) star: nodes={q_e7_star.n}, dim_CB={q_e7_star.dim_cb}, status={q_e7_star.classification}"
)
print(
    f"O+(6) star: nodes={q_os_star.n}, dim_CB={q_os_star.dim_cb}, hub={q_os_star.nodes[0].label}, theta={q_os_star.nodes[0].discrete_theta}"
)
```

```text
SU(3) star: nodes=7, dim_CB=11, dim_HB=1, legs=[[1, 1, 1], [1, 1, 1], [1, 1, 1]]
SU(4) star: nodes=8, dim_CB=17, status=Good
O+(6) star: nodes=11, dim_CB=17, hub=O+(6), theta=+
```

### 2.2 Class $\mathcal{S}$ Stars Without Framing Versus Framed Stars (`Quiver.star`)

[`is_star_shaped`](../reference/core.md#mqtools.is_star_shaped) tests whether a quiver is a simply-laced tree with at most one vertex of degree $\ge 3$, while [`get_legs_lengths`](../reference/core.md#mqtools.get_legs_lengths) counts the nodes on each arm. Along a good unitary leg $\mathrm{U}(N_0) - \mathrm{U}(N_1) - \cdots - \mathrm{U}(N_m)$ without flavor nodes, non-negative excess $e_j \ge 0$ ($2 N_j \le N_{j-1} + N_{j+1}$) imposes rank convexity, i.e., $N_0 - N_1 \ge N_1 - N_2 \ge \cdots \ge N_m \ge 1$. Every good star of unitary nodes without framing therefore belongs to Class $\mathcal{S}$ at genus zero. From the rank drops between neighboring nodes, [`get_generating_partitions`](../reference/core.md#mqtools.get_generating_partitions) recovers its partitions $\rho^{(a)} \vdash N_0$ even when the star was constructed from raw integer lists. Flavor framing, on the other hand, relaxes rank monotonicity along the arms. Using [`Quiver.star`](../reference/quiver.md#mqtools.Quiver.star), we also construct framed stars outside Class $\mathcal{S}$, arising either from $T_\rho^\sigma$ tails with non-trivial $\sigma$ or from non-monotonic ranks (unitary or orthosymplectic) stabilized by fundamental hypermultiplets.

```python
import mqtools as mq

q_cls = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]], "U")
q_raw_cls = mq.Quiver.star(4, [[3, 2, 1], [3, 2, 1], [2, 1]])
q_gen_u = mq.Quiver.star(3, [[4, "[5]"], [2, 1], [2, "[2]"], [1]])
q_gen_os = mq.Quiver.star(
    "SO(6)",
    [["USp(6)", "[SO(10)]"], ["USp(2)", "SO(2)"], ["USp(2)", "SO(2)"]],
    graph_type="OS",
)
print(
    f"Unframed rho (isomorphic={q_cls.is_isomorphic(q_raw_cls)}): "
    f"{q_raw_cls.get_generating_partitions()}"
)
for lbl, q in [
    ("Class-S SU(4)", q_cls),
    ("Framed U(3)", q_gen_u),
    ("Framed SO(6)", q_gen_os),
]:
    print(
        f"{lbl:<14}: {q.classify_quiver()} | star={q.is_star_shaped()} | "
        f"legs={q.get_legs_lengths()} | dims=({q.dim_cb}, {q.dim_hb})"
    )
```

```text
Unframed rho (isomorphic=True): [[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]]
Class-S SU(4) : Good | star=True | legs=[2, 3, 3] | dims=(18, 2)
Framed U(3)   : Good | star=True | legs=[1, 2, 2, 2] | dims=(13, 18)
Framed SO(6)  : Good | star=True | legs=[2, 2, 2] | dims=(10, 20)
```

### 2.3 Star and Orbi-Instanton Catalogs (`star_quiver_database`, `e7_quiver_database`, `e8_quiver_database`)

[`star_quiver_database`](../reference/generation.md#mqtools.star_quiver_database) (and [`StarQuiverDatabase`](../reference/generation.md#mqtools.StarQuiverDatabase)) enumerates good Class $\mathcal{S}$ stars at central rank $N$ with $k$ tails under bounds on $\dim_{\mathbb{H}}\mathcal{M}_C$ and $\dim_{\mathbb{H}}\mathcal{M}_H$, excluding scaled-affine multiples $m\,\mathfrak{g}^{(1)}$ ($m \ge 2$). Its specializations [`e7_quiver_database`](../reference/generation.md#mqtools.e7_quiver_database) and [`e8_quiver_database`](../reference/generation.md#mqtools.e8_quiver_database) with three tails select leg lengths $(1, \ge 3, \ge 3)$ and $(1, 2, \ge 5)$, which describe 3d mirrors for compactifications of 6d orbi-instantons and their mass deformations to 4d. Passing `as_quivers=False` returns the tuples of partitions rather than merged quivers.

```python
import mqtools as mq

star_db = mq.star_quiver_database(N=3, k=3, min_hb=1, max_hb=4)
so8_parts = mq.StarQuiverDatabase(
    N=8, k=3, min_hb=1, max_hb=2, central_node_type="SO_even", as_quivers=False
)
e7_db = mq.e7_quiver_database(N=4, max_cb=20)
e8_os = mq.e8_quiver_database(N=8, central_node_type="SO_even")
print(f"StarQuiverDatabase(N=3, k=3, 1<=HB<=4): {len(star_db)} quivers")
print(
    f"SO(8) partition tuples (1<=HB<=2)     : {len(so8_parts)} tuples, first={so8_parts[0]}"
)
print(
    f"E7(U(4), CB<=20)={len(e7_db)} (CB={e7_db[0].dim_cb}) | E8(SO(8))={len(e8_os)}"
)
```

```text
StarQuiverDatabase(N=3, k=3, 1<=HB<=4): 1 quivers
SO(8) partition tuples (1<=HB<=2)     : 3 tuples, first=[[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1], [5, 1, 1, 1]]
E7(U(4), CB<=20)=1 (CB=17) | E8(SO(8))=1
```

### 2.4 Connected Multigraphs & Unitary Quiver Catalogs (`connected_quiver_database`)

[`generate_connected_multigraphs`](../reference/generation.md#mqtools.generate_connected_multigraphs) enumerates all connected multigraphs without self-loops on $n \ge 1$ vertices up to isomorphism by McKay augmentation, subject to bounds on the bond multiplicity $w_{\max}$ and cycle rank $b_1$. On each graph, [`connected_quiver_database`](../reference/generation.md#mqtools.connected_quiver_database) tightens upper bounds on the ranks from non-negative node excess ($e_v \ge 0$) and assigns unitary gauge ranks up to $r_{\max}$ modulo automorphisms. Setting `canonical_flavors=True` keeps one flavor framing per automorphism orbit.

```python
import mqtools as mq

trees_n8 = mq.generate_connected_multigraphs(8, max_edges=1, max_loops=0)
conn_n8 = mq.connected_quiver_database(8, max_rank=3, max_edges=1, max_loops=0)
conn_framed = mq.connected_quiver_database(
    4, max_rank=2, max_edges=2, with_flavors=True, canonical_flavors=True
)
print(
    f"n=8 unlabeled trees: {len(trees_n8)} topologies -> {len(conn_n8)} good unitary quivers"
)
print(
    f"n=4 canonical framed (r<=2, w<=2): {len(conn_framed)} good unitary quivers"
)
```

```text
n=8 unlabeled trees: 23 topologies -> 16 good unitary quivers
n=4 canonical framed (r<=2, w<=2): 406 good unitary quivers
```

### 2.5 Spinor Magnetic Quivers & Hyperkähler Implosion

Free-spinor blocks $Q_{n_s}$ ($n_s \in \{2, 4, 8, 16\}$) built by [`spinor_free_quiver`](../reference/generation.md#mqtools.spinor_free_quiver) realize flat space $\mathbb{H}^{n_s}$ on $\mathcal{M}_C(Q_{n_s})$ while embedding the spinor symmetry into $\mathrm{USp}(2n_s)$ ([arXiv:2608.11482](https://arxiv.org/abs/2608.11482)). We build pure-spinor SQCD quivers ($n_v = 0$) for $\mathrm{Spin}(N)$ with $N \in \{0, 2, 3, 4, 5, 6, 7\}$ ($N \neq 1$, accepting a chiral pair $(n_S, n_C)$ on $\mathrm{Spin}(4)$) through [`spin_magnetic_quiver`](../reference/generation.md#mqtools.spin_magnetic_quiver), which returns a [`Quiver`](../reference/quiver.md#mqtools.Quiver) or multi-cone [`QuiverUnion`](../reference/core.md#mqtools.QuiverUnion) at finite coupling. It also implements 5d UV fixed points (`infinite_coupling=True`) for $\mathrm{Spin}(5)$ ($n_s \in \{4, 5, 6\}$) and $\mathrm{Spin}(7)$ ($n_s \in \{3, 4\}$). In particular, $\mathrm{Spin}(7)$ with $n_s = 4$ splits into two cones of dimension $11$ at finite coupling (lifted to $12$ at infinite coupling) meeting along a ten-dimensional intersection.

```python
import mqtools as mq

q_free4 = mq.spinor_free_quiver(4)
q_spin6 = mq.spin_magnetic_quiver(6, 8)
u_spin7_fc = mq.spin_magnetic_quiver(7, 4, infinite_coupling=False)
u_spin7_ic = mq.spin_magnetic_quiver(7, 4, infinite_coupling=True)
print(
    f"Free spinor Q_4: CB={q_free4.dim_cb}, HS={q_free4.coulomb_hs(order=1)} | "
    f"Spin(6) n_s=8: CB={q_spin6.dim_cb}"
)
print(
    f"Spin(7) n_s=4: FC={u_spin7_fc.n_cones} cones (CB={u_spin7_fc.dim_cb}), "
    f"IC={u_spin7_ic.n_cones} cones (CB={u_spin7_ic.dim_cb})"
)
```

```text
Free spinor Q_4: CB=4, HS=1 + 8*t**(1/2) + 36*t | Spin(6) n_s=8: CB=17
Spin(7) n_s=4: FC=2 cones (CB=11), IC=2 cones (CB=12)
```

[`implosion_quiver`](../reference/generation.md#mqtools.implosion_quiver) constructs magnetic quivers in two regimes: `"SU(n)"` or `"SO(2n)"` ($n \ge 2$) builds the universal imploded cotangent bundle $T^*G_{\mathbb{C}} \sslash_{\text{imp}} U_{\max}$ by a maximal unipotent subgroup $U_{\max} \subset G_{\mathbb{C}}$ ([arXiv:2004.09620](https://arxiv.org/abs/2004.09620); [arXiv:2103.05458](https://arxiv.org/abs/2103.05458)) of Coulomb dimension $(n^2 + n - 2)/2$ or $n^2$, whereas an input [`Quiver`](../reference/quiver.md#mqtools.Quiver) replaces a full unitary leg $(1) - (2) - \dots - (n)$ by a bouquet of $n$ gauge nodes $\mathrm{U}(1)$ ([arXiv:2112.10825](https://arxiv.org/abs/2112.10825)) with $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -n(n - 1)/2$ ($11 \to 8$ on $E_6^{(1)}$).

```python
import mqtools as mq

q_imp_su3 = mq.implosion_quiver("SU(3)")
q_imp_so6 = mq.implosion_quiver("SO(6)")
q_imp_e6 = mq.implosion_quiver(mq.affine_dynkin_quiver("E6"))
print(
    f"Universal SU(3): CB={q_imp_su3.dim_cb} | "
    f"Universal SO(6): CB={q_imp_so6.dim_cb}"
)
print(
    f"E6^(1) leg implosion: CB 11 -> {q_imp_e6.dim_cb} "
    f"(nodes={q_imp_e6.n}, status={q_imp_e6.status})"
)
```

```text
Universal SU(3): CB=5 | Universal SO(6): CB=9
E6^(1) leg implosion: CB 11 -> 8 (nodes=7, status=Good)
```

### 2.6 Star-Quiver Hall--Littlewood Series, Class $\mathcal{S}$ Indices & $O(L)$ Partition Inversion

Beyond unitary trees, [`get_generating_partitions`](../reference/core.md#mqtools.get_generating_partitions) recovers the leg partitions of orthosymplectic stars with central `"SO"`, `"SO_odd"`, `"USp"`, or `"USp_prime"` nodes by inverting rank drops along each arm of length $L$. Each leg is inverted in $O(L)$ time without enumerating partitions. Because the local rank differences fix the boundary conditions at the hub, `get_generating_partitions` also separates `"USp"` legs from `"USp_prime"` legs attached to the same symplectic node.

Given leg partitions or twisted `(algebra, orbit)` pairs, [`hilbert_series_star_quiver`](../reference/hilbert_series.md#mqtools.hilbert_series_star_quiver) collapses all $n$ tails and sums over the central Weyl chamber alone ([arXiv:1403.0585](https://arxiv.org/abs/1403.0585)), giving

$$
\mathrm{HS}_C(Q_{\text{star}}; t, \mathbf{y}) = \sum_{\mathbf{m} \in \Lambda_m(G_{\text{cent}}) / \mathcal{W}} t^{\Delta_{\text{cent}}(\mathbf{m})}\, P_{G_{\text{cent}}}(t; \mathbf{m}) \prod_{a=1}^n \mathcal{H}_{\rho^{(a)}}^{G_a^\vee}\!\left(\mathbf{m}\rvert_{G_a};\, \mathbf{y}_a, t\right) \, ,
$$

where $\Delta_{\text{cent}}(\mathbf{m})$ combines the central vector multiplet with $g$ adjoint loops and any central fundamental or antisymmetric matter (see [Hall--Littlewood Gluing and Slodowy Slices](21_hall_littlewood_and_slodowy_slices.md)). At genus zero, 3d mirror symmetry equates this sum to the 4d Higgs branch. For any simply-laced parent $J \in \{A_r, D_r, E_6, E_7, E_8\}$, [`class_s_hl_index`](../reference/hilbert_series.md#mqtools.class_s_hl_index) computes the 2d TQFT Hall--Littlewood index $\mathcal{I}_{\mathrm{HL}}(\mathcal{T}_J[\mathcal{C}_{g, n}])$, matching `hilbert_series_star_quiver` on twisted mirrors ([arXiv:1403.2384](https://arxiv.org/abs/1403.2384)) while covering exceptional fixtures without Lagrangian quivers.

```python
import mqtools as mq

parts_e8 = sorted(mq.get_generating_partitions(mq.affine_dynkin_quiver("E8")))
q_so8 = mq.star_quiver([[3, 3, 1, 1], [3, 3, 1, 1], [2, 2, 2, 2]], algebra="SO")
parts_so8 = sorted(mq.get_generating_partitions(q_so8))
hs_e8 = mq.hilbert_series_star_quiver("SU(6)", parts_e8, order=1, refined=False)

p_tw = [("B2", [1] * 5), ("B2", [1] * 5), ("A3", [2, 2])]
hs_3d = mq.hilbert_series_star_quiver("USp(4)", p_tw, order=2, refined=False)
idx_4d = mq.class_s_hl_index("A3", p_tw, order=2, refined=False)
print("E8 partitions / O(t^1):", parts_e8, "|", hs_e8)
print("SO(8) O(L) partitions :", parts_so8)
print("Twisted A3 3d == 4d   :", hs_3d.expr == idx_4d.expr, "|", idx_4d)
```

```text
E8 partitions / O(t^1): [[1, 1, 1, 1, 1, 1], [2, 2, 2], [3, 3]] | 1 + 248*t
SO(8) O(L) partitions : [[2, 2, 2, 2], [3, 3, 1, 1], [3, 3, 1, 1]]
Twisted A3 3d == 4d   : True | 1 + 39*t + 878*t**2
```

---

## 3. Exhaustive FI-Deformation Scans & Non-Star Tunneling

Mass deformations of 6d orbi-instantons and 4d Class $\mathcal{S}$ theories act on their magnetic quivers through FI subtractions with $\mathrm{U}(m)$ rebalancing. Star topology, however, need not hold at intermediate steps. Whenever a subtraction crosses the central hub of a star quiver $Q_0 \in \mathcal{S}$, the rebalancing node can bridge two or more legs and produce a multi-hub or cyclic quiver before a later step lands back in $\mathcal{S}$ along

$$
Q_0 \xrightarrow{\; m_1 T_1 \;} Q_1 \xrightarrow{\; m_2 T_2 \;} \cdots \xrightarrow{\; m_k T_k \;} Q_k \, , \qquad Q_0, Q_k \in \mathcal{S} \, , \quad Q_1, \dots, Q_{k-1} \notin \mathcal{S} \, . \tag{3}
$$

Here, $1 \le k \le d_{\max} + 1$, $\mathcal{S}$ denotes the set of star-shaped quivers, and each $Q_j$ remains connected and `Good` at fixed $\dim_{\mathbb{H}}\mathcal{M}_H(Q_j) = h$. Since different subtraction sequences can reach the same quiver up to vertex relabeling or rebalancing markers, [`get_quiver_id`](../reference/core.md#mqtools.get_quiver_id) identifies isomorphic theories from their Weisfeiler--Lehman invariants while intermediate generations are saved on disk through [`DiskQueue`](../reference/generation.md#mqtools.DiskQueue), keeping only visited identifiers in memory.

### 3.1 Non-Star Tunneling in `run_bfs_pipeline` (`max_tunnel_depth`)

In [`run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline), setting `max_tunnel_depth=0` ($d_{\max} = 0$) keeps only single steps ($k = 1$) inside $\mathcal{S}$. Any flow through a multi-hub intermediate is therefore missed. Choosing $d_{\max} \ge 1$, by contrast, traverses up to $d_{\max}$ non-star intermediates without adding them as vertices of the [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph), and records composite labels such as `"A3->A2"` whenever a deeper subtraction returns to $\mathcal{S}$. Unresolved non-star branches stop at depth $d_{\max}$. We compare $d_{\max} = 0$ and $d_{\max} = 1$ on $2 E_6^{(1)}$ below, where traversing the two-hub $-A_3$ intermediate uncovers a third star endpoint.

```python
import tempfile
import mqtools as mq

seeds = [mq.affine_dynkin_quiver("E6", k=2)]
with tempfile.TemporaryDirectory() as tmpdir:
    db_0 = mq.run_bfs_pipeline(
        seeds, directory=tmpdir, rank_limit=4, max_tunnel_depth=0
    )
    db_1 = mq.run_bfs_pipeline(
        seeds, directory=tmpdir, rank_limit=4, max_tunnel_depth=1
    )
q_mid = mq.deform_quiver(db_1.quiver_list()[1], "A3")
print(f"max_tunnel_depth=0 -> stars={len(db_0.nodes)}, edges={len(db_0.edges)}")
print(f"max_tunnel_depth=1 -> stars={len(db_1.nodes)}, edges={len(db_1.edges)}")
print(
    f"Intermediate (-A3): star={q_mid.is_star_shaped()} | "
    f"Recorded edges: {[(d, m) for _, _, d, m in db_1.transitions()]}"
)
```

```text
max_tunnel_depth=0 -> stars=2, edges=1
max_tunnel_depth=1 -> stars=3, edges=2
Intermediate (-A3): star=False | Recorded edges: [('D4', 3), ('A3->A2', 1), ('A3->A3', 1)]
```

![Non-Star Two-Hub Deformation Tunnel Between Star-Shaped Quivers](../assets/images/non_star_bfs_tunnel.png)

### 3.2 Fixed-$h$ Scans with `process_hb_seeds` & Saving `DatabaseGraph` Networks

At fixed Higgs-branch dimension $h = \dim_{\mathbb{H}}\mathcal{M}_H$, [`process_hb_seeds`](../reference/generation.md#mqtools.process_hb_seeds) runs the breadth-first scan from a seed list and writes all star endpoints and transitions to `dataquiver_hb<h>.json`. We restore the network with [`load_database_graph`](../reference/generation.md#mqtools.load_database_graph), whereas [`load_visited_ids`](../reference/generation.md#mqtools.load_visited_ids) reads only the Weisfeiler--Lehman hashes so higher-rank scans can skip visited stars without reconstructing the quivers.

Passing the restored quivers into [`QuiverDatabase`](../reference/core.md#mqtools.QuiverDatabase) indexes them by hash.

```python
from pathlib import Path
import tempfile
import mqtools as mq

seeds = [mq.affine_dynkin_quiver("E6", k=2)]
with tempfile.TemporaryDirectory() as tmpdir:
    mq.process_hb_seeds(
        hb=1,
        seeds=seeds,
        current_max_depth=1,
        rank_limit=4,
        output_dir=tmpdir,
    )
    bfs_json = str(Path(tmpdir) / "dataquiver_hb1.json")
    reloaded = mq.load_database_graph(bfs_json)
    visited = mq.load_visited_ids(bfs_json)
qdb = mq.QuiverDatabase([
    mq.QuiverRecord(id=qid, quiver=q, category="E6_tunnel")
    for qid, q in reloaded.quivers().items()
])
print(reloaded.summary())
print(f"Visited star IDs: {len(visited)} | QuiverDatabase records: {len(qdb)}")
```

```text
DatabaseGraph(quivers=3, transitions=3)
ID           Nodes dim_CB dim_HB  Out  Gauge Nodes
----------------------------------------------------------------------
107f544e89       7     23      1    1  [U(2), U(4), U(6), U(4), U(2), U(4), U(2)]
8e92ad898d       7     11      1    1  [U(2), U(1), U(1), U(2), U(1), U(2), U(3)]
3fffeb9fd6       5      5      1    0  [U(1), U(1), U(1), U(1), U(2)]
----------------------------------------------------------------------
  107f544e89 -> 8e92ad898d : D4 (x3)
  8e92ad898d -> 3fffeb9fd6 : A3->A2
  8e92ad898d -> 3fffeb9fd6 : A3->A3
Visited star IDs: 3 | QuiverDatabase records: 3
```
