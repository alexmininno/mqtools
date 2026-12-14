# 3d $\mathcal{N}=4$ Moduli Spaces & Magnetic Quivers

Let us consider a three-dimensional $\mathcal{N}=4$ gauge theory with eight real supercharges and R-symmetry group $\mathrm{SO}(4)_R \cong \mathrm{SU}(2)_H \times \mathrm{SU}(2)_C$. At a generic vacuum where the gauge group $G$ breaks either in full or to its maximal torus $\mathrm{U}(1)^{\mathrm{rk}(G)}$, the moduli space $\mathcal{M}$ factorizes locally into two hyperkähler cones. We denote these two factors by $\mathcal{M}_H$ and $\mathcal{M}_C$. The Higgs branch $\mathcal{M}_H$ is spanned by hypermultiplet scalar expectation values transforming as $\mathrm{SU}(2)_H$ doublets; since the gauge coupling $g_{\text{YM}}$ belongs to a background vector multiplet, $\mathcal{M}_H$ is protected against quantum corrections and coincides with the classical hyperkähler quotient $\mu_{\mathbb{C}}^{-1}(0) \sslash G_{\mathbb{C}}$. The Coulomb branch $\mathcal{M}_C$, on the other hand, receives one-loop and non-perturbative corrections. At low energies, $\mathcal{M}_C$ is parametrized by the Cartan vector-multiplet scalar triplets $\vec{\Phi}$ and dual photons $\gamma$, dressed by 't Hooft monopole operators $V_{\vec{m}}$ carrying GNO magnetic fluxes $\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G$.

Analyzing $\mathcal{M}_H$ in electric variables is difficult at strong coupling. For $4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$ theories as well as $5\text{d}\ \mathcal{N}=1$ brane webs and $6\text{d}\ \mathcal{N}=(1,0)$ SCFTs, we can instead realize each irreducible cone of $\mathcal{M}_H$ as the $3\text{d}\ \mathcal{N}=4$ Coulomb branch $\mathcal{M}_C(Q)$ of an auxiliary magnetic quiver $Q$.

---

## 1. Gaiotto--Witten Node Excess and Balance Classification

For a gauge node $v \in V_{\text{gauge}}(Q)$ with Lie algebra $\mathfrak{g}_v$ coupled to $N_{f,v}$ full fundamental hypermultiplets (or $N_{\text{half},v} = 2N_{f,v}$ fundamental half-hypermultiplets in self-dual representations), the excess number $e_v$ is defined as

$$
e_v = \begin{cases}
N_{f,v} - 2N_v & \text{for } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
N_{f,v} - 2N_v + 1 & \text{for } \mathfrak{g}_v = \mathfrak{su}(N_v), \\
N_{f,v} - N_v + 1 & \text{for } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
N_{f,v} - 2r_v - 1 & \text{for } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
N_{f,v} - s(\mathfrak{g}_v) & \text{for exceptional } \mathfrak{g}_v \in \{\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8\},
\end{cases} \tag{1}
$$

where the exceptional shift constants satisfy $s(\mathfrak{g}_2) = s(\mathfrak{e}_6) = 4$ and $s(\mathfrak{f}_4) = s(\mathfrak{e}_7) = 3$, while $s(\mathfrak{e}_8) = 2$. We call a node balanced if $e_v = 0$. Whenever a connected subgraph of balanced unitary gauge nodes forms the finite Dynkin diagram of a simple Lie algebra $\mathfrak{g}_{\text{bal}}$, monopole operators of conformal dimension $\Delta = 1$ supported on that subgraph dress the Cartan currents and enhance the UV topological symmetry $\mathfrak{u}(1)_J^{\oplus\,\mathrm{rk}(\mathfrak{g}_{\text{bal}})}$ to $\mathfrak{g}_{\text{bal}}$ in the infrared.

Following the Gaiotto--Witten classification (*Adv. Theor. Math. Phys.* **13**, 2009; arXiv:0807.3720), we divide $3\text{d}\ \mathcal{N}=4$ quivers into three regimes according to $\min_{\vec{m} \neq \vec{0}} \Delta(\vec{m})$. A quiver is *good* if $\Delta(\vec{m}) > 1/2$ for all $\vec{m} \neq \vec{0}$, flowing to an interacting SCFT whose Coulomb branch is a conical symplectic singularity with $\mathrm{HS}_{\mathcal{M}_C}(t) = 1 + \mathcal{O}(t)$. Locally this requires $e_v \ge 0$ (or $e_v \ge -1/2$ on abelian $\mathrm{Spin}(2)$ and $\mathrm{Pin}^{\pm}(2)$ nodes with minimal coweight $m = 2$) and no collective monopole at $\Delta \le 1/2$. When $\min_{\vec{m} \neq \vec{0}} \Delta(\vec{m}) = 1/2$, the quiver is *ugly*. Monopoles at $\Delta = 1/2$ then decouple as free twisted hypermultiplets, for instance at $e_v = -1$ on $\mathfrak{u}(N)$ or $e_v \in (-1, 0)$ on $\mathfrak{su}(N)$ and orthosymplectic nodes. Finally, a quiver is *bad* whenever $\min_{\vec{m} \neq \vec{0}} \Delta(\vec{m}) \le 0$. Such unitarity violations occur for $e_v \le -2$ on $\mathfrak{u}(N)$ or $e_v \le -1$ on special-unitary and orthosymplectic nodes (and $e_v \le -1$ on exceptional nodes), making the naive monopole series diverge.

Let us clarify how `classify_quiver` tests these criteria. Beyond computing the node excesses $(1)$ and collective block-monopole probes, the routine runs submodular minimum-cut checks on non-alternating $\mathrm{USp}(2r)$ and $\mathrm{SO}(N \ge 3)$ subgraphs (arXiv:0807.3720, Section 5.2). Unframed scaled affine Dynkin quivers $k \cdot \mathfrak{g}^{(1)}$ ($k \ge 2$) keep the `'Good'` label when `q.is_scaled_affine()` holds so that subtraction and deformation routines accept them. The constant term $c_0$ provides an extra check. Whenever non-trivial $\Delta = 0$ monopoles produce $c_0 > 1$ during series expansion, `coulomb_hs` issues an `MqtoolsWarning`. Note that $e_v \ge 0$ is only a necessary condition once higher-rank tensor matter or non-simply-laced and exceptional gauge nodes enter, so confirming $\Delta(\vec{m}) > 1/2$ for all non-zero fluxes requires computing $(2)$ and $(3)$.

### 1.1 Matter Representations, the 3d $\mathbb{Z}_2$ Parity Anomaly, and Contrast with 4d $\mathcal{N}=2$

Let us consider how hypermultiplet matter enters an eight-supercharge Lagrangian with gauge group $G = \prod_v G_v$. Chiral half-hypermultiplets must form a complex symplectic representation $\mathcal{R}_{\text{half}}$ of $G$, so the allowed multiplicity of each irreducible summand $R$ depends on its Frobenius--Schur indicator $\mathrm{FS}(R) \in \{0, +1, -1\}$ (arXiv:1309.5160, Section 2). Whenever $\mathrm{FS}(R) = 0$ or $+1$, one has to pair $R$ with $R^*$ (tensoring orthogonal summands with $\mathbb{C}^{2k}$) to obtain a cotangent full hypermultiplet $\mathcal{R} \oplus \mathcal{R}^*$ (arXiv:1601.03586). For $\mathrm{FS}(R) = -1$, no doubling is needed. In particular, the fundamental $\mathbf{2r}$ of $\mathrm{USp}(2r)$ and the $\mathbf{56}$ of $E_7$ already carry an invariant antisymmetric bilinear form and give standalone half-hypermultiplets. Note that non-simply-laced edges with $|q_v| > 1$ on a non-abelian node have no Lagrangian bifundamental realization and enter only through root-length folding in the monopole formula (arXiv:1408.6835), which is why `dim_hb` returns `None` in that case.

Although $3\text{d}\ \mathcal{N}=4$ Lagrangians use the same $\mathcal{R}_{\text{half}}$ building blocks classified for UV-complete $4\text{d}\ \mathcal{N}=2$ theories (arXiv:1309.5160), renormalization-group bounds act in opposite directions in four and three dimensions. In $4\text{d}$, the dimensionless coupling ($[g_{4\text{d}}^2] = 0$) imposes the one-loop upper bound $\sum_{\text{full}} T_v(R_i) + \frac{1}{2}\sum_{\text{half}} T_v(\tilde{R}_j) \le h^\vee(G_v)$ on each simple factor (with quadratic index normalized to $T_v(\mathrm{adj}) = h^\vee(G_v)$) and forbids charged $\mathrm{U}(1)$ nodes due to their UV Landau pole. In $3\text{d}$, the dimensionful coupling $[g_{3\text{d}}^2] = +1$ gives UV asymptotic freedom. Adding matter in $3\text{d}$ therefore lifts $\Delta(\vec{m})$ above the infrared unitarity bound $\Delta(\vec{m}) > 1/2$ instead of spoiling UV completeness.

A separate consistency check arises from the $3\text{d}$ $\mathbb{Z}_2$ parity anomaly (Redlich, *Phys. Rev. D* **29**, 1984; arXiv:0807.3720, Section 5.1). Because $3\text{d}\ \mathcal{N}=4$ supersymmetry fixes the bare Chern--Simons level to $k_{\text{CS}} = 0$, integrating out massive Dirac fermions shifts $k_{\text{CS}}$ and can induce a $\mathbb{Z}_2$ anomaly on non-abelian gauge factors with $\pi_3(G_v) = \mathbb{Z}$. Full hypermultiplets shift $k_{\text{CS}}$ by integers, whereas half-hypermultiplets cancel the anomaly at $k_{\text{CS}} = 0$ if and only if the integer long-root Dynkin index sum $I_{\text{half}}(v) = \sum_{j \in \text{half}} I_{\text{long}}(G_v, \mathcal{R}_j|_{G_v})$ (with $I_{\text{long}} = 2T_v$, so $I_{\text{long}}(G_v, \mathrm{adj}) = 2h^\vee(G_v)$) is even on every continuous factor $G_v$. For instance, $I_{\text{long}} = 1$ for the fundamentals of $\mathrm{USp}(2r)$ and $\mathrm{SU}(2)$ makes $\mathrm{USp}(2r)$ coupled to $[\mathrm{SO}(2k+1)]$ anomalous ($I_{\text{half}} = 2k + 1$), while the $\mathbf{56}$ of $E_7$ satisfies $I_{\text{long}}(E_7, \mathbf{56}) = 12 \in 2\mathbb{Z}$ for any multiplicity. Whenever $I_{\text{half}}(v)$ is odd, `coulomb_hs` and `higgs_hs` issue a non-blocking `MqtoolsWarning` before returning the formal moduli-space series.

---

## 2. The Coulomb Branch Monopole Formula

For a good or ugly quiver $Q$ with gauge group $G = \prod_{v} G_v$, the monopole formula (*JHEP* **01** (2014) 005; arXiv:1309.2657) gives the Coulomb branch Hilbert series as a sum over dominant magnetic fluxes $\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G$,

$$
\mathrm{HS}_{\mathcal{M}_C(Q)}(t, \vec{z}) = \sum_{\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G} \vec{z}^{\,\vec{J}(\vec{m})}\, t^{\Delta(\vec{m})} \prod_{v} P_{G_v}(t; \vec{m}_v), \tag{2}
$$

where $\vec{J}(\vec{m})$ collects the topological charges under the abelian factors of $G$. The conformal dimension $\Delta(\vec{m})$ combines the one-loop contribution of the $n$ hypermultiplets $H_i$ in representations $\mathcal{R}_i$ (entering with prefactor $1/4$ for a pseudoreal half-hypermultiplet) and the vector-multiplet root sum, namely

$$
\Delta(\vec{m}) = \frac{1}{2} \sum_{i=1}^n \sum_{\rho_i \in \mathcal{R}_i} |\rho_i(\vec{m})| - \sum_{v} \sum_{\alpha \in \Phi^+(G_v)} |\alpha(\vec{m}_v)|. \tag{3}
$$

Each classical prefactor $P_{G_v}(t; \vec{m}_v)$ counts the Casimir invariants of the residual gauge subgroup $H_{\vec{m}_v} \subset G_v$ left unbroken by the GNO flux $\vec{m}_v$ and takes the form

$$
P_{G_v}(t; \vec{m}_v) = \prod_{k=1}^{\mathrm{rk}(H_{\vec{m}_v})} \frac{1}{1 - t^{d_k(H_{\vec{m}_v})}}, \tag{4}
$$

where $d_k(H_{\vec{m}_v})$ are the degrees of the fundamental Casimir invariants of $H_{\vec{m}_v}$. In particular, each $\mathrm{U}(n_i)$ block in the stabilizer $\prod_i \mathrm{U}(n_i) \subset \mathrm{U}(N_v)$ of a flux partition $\vec{m}_v$ contributes degrees $d_k = 1, 2, \dots, n_i$.

---

## 3. The Higgs Branch Molien--Weyl Formula

Let us now consider a Lagrangian quiver $Q$, whose hypermultiplet scalars $(Q_e, \tilde{Q}_e)$ obey the complex moment-map equations $\mu_{\mathbb{C}}(\vec{Q}, \vec{\tilde{Q}}) = 0$ valued in $\mathfrak{g}_{\mathbb{C}}^*$. We obtain the Higgs branch Hilbert series from the Molien--Weyl contour integral over the maximal torus $T_G \subset G$ (arXiv:0803.4257, Section 4; arXiv:1005.3026, Sections 3 and 4):

$$
\mathrm{HS}_{\mathcal{M}_H(Q)}(t, \vec{x}) = \oint_{|w_a|=1} d\mu_{\text{Haar}}(\vec{w})\; \mathrm{PE}\!\left[ t^{1/2}\,\chi_{\mathcal{R}_{\text{half}}}(\vec{w}, \vec{x}) - t\,\chi_{\text{adj}(G)}(\vec{w}) \right], \tag{5}
$$

where $d\mu_{\text{Haar}}(\vec{w})$ is the Weyl-reduced Haar measure on $T_G$, given by

$$
\oint_{|w_a|=1} d\mu_{\text{Haar}}(\vec{w}) = \frac{1}{|\mathcal{W}_G|} \prod_{a=1}^{\mathrm{rk}(G)} \oint_{|w_a|=1} \frac{dw_a}{2\pi i w_a} \prod_{\alpha \in \Phi(G)} \left(1 - \vec{w}^{\,\alpha}\right), \tag{6}
$$

and $\mathrm{PE}[f(t, \vec{w}, \vec{x})] = \exp\!\left(\sum_{k=1}^\infty \frac{1}{k} f(t^k, \vec{w}^k, \vec{x}^k)\right)$ denotes the plethystic exponential (arXiv:hep-th/0608050, arXiv:hep-th/0701063). Whenever the gauge group is broken in full at a generic point of $\mathcal{M}_H(Q)$, the quaternionic dimension reads

$$
\dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V + n_{\text{decouple}} + h_{\text{free}} = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{R}_{\text{half}} - \dim(G) + n_{\text{decouple}} + h_{\text{free}}, \tag{7}
$$

where $\mathcal{R}_{\text{half}}$ is the total pseudoreal half-hypermultiplet representation and $n_V = \dim(G) = \sum_{v \in V_{\text{gauge}}} \dim(\mathfrak{g}_v)$ sums the gauge-algebra dimensions. Let us write out the matter contributions to $n_H = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{R}_{\text{half}}$. Each bifundamental edge $(u, v)$ adds $w_{uv} N_u N_v$ if at least one endpoint is unitary or complex, and $\frac{1}{2} w_{uv} N_u N_v$ when both endpoints belong to $\{\mathfrak{so}, \mathfrak{usp}, \mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_7, \mathfrak{e}_8\}$. Single-node tensor loops add $m(\dim_{\mathbb{C}}(\rho_v) - \delta_{\text{traceless}})$, while each multi-node hyperedge $e$ contributes $m_e \prod_a \dim_{\mathbb{C}}(\rho_{v_a})$ (halved for half-hypermultiplet hyperedges). In turn, $n_{\text{decouple}} \in \mathbb{Z}_{\ge 0}$ counts unframed connected unitary components with a neutral diagonal $\mathrm{U}(1)$, and $h_{\text{free}}$ (`q.free_hypers`) counts free hypermultiplets. An odd $\dim_{\mathbb{C}}\mathcal{R}_{\text{half}}$ causes `dim_hb` to raise `ValueError`. It instead issues an `MqtoolsWarning` and returns `None` whenever $n_H - n_V + n_{\text{decouple}} \le -1$ signals incomplete Higgsing or a non-decoupled rank-$1$ abelian node couples to no charged matter.

---

## 4. Discrete Gauging and Quiver Wreathing on the Coulomb and Higgs Branches

Gauging a finite symmetry group $\Gamma$ of a $3\text{d}\ \mathcal{N}=4$ quiver theory $Q$ modifies the global form of the gauge group without changing its Lie algebra $\mathfrak{g} = \bigoplus_{v \in V_{\text{gauge}}} \mathfrak{g}_v$. Both $\mathcal{M}_C(Q)$ and $\mathcal{M}_H(Q)$ are then quotiented by the induced action of $\Gamma$ (arXiv:1706.03781, arXiv:1804.01108, arXiv:1807.03221, arXiv:1903.06662, arXiv:2005.05273, arXiv:2410.12906, arXiv:2504.03830). We implement outer diagram wreathings and internal gaugings in `mqtools`.

### 4.1 Charge-Oriented Quiver Automorphisms and Closed Subgroup Lattices

We determine the diagram automorphism group $\mathrm{Aut}(Q)$ with `get_symmetries` (`q.symmetries`), which maps $Q$ to an auxiliary charge-oriented directed graph. Each vertex records $(\mathfrak{g}_v, N_v, \mathrm{rk}(\mathfrak{g}_v), \text{global\_form}_v, \text{is\_flavor}_v)$ together with any single-node tensor or determinant matter, while edges store $(w_{uv}, q_u, q_v)$ and each $p$-node hyperedge ($p \ge 3$) connects to its legs through a hub vertex. VF2 graph isomorphism on this directed graph collects all node permutations $\gamma \in \mathrm{Aut}(Q)$ into a `SymmetryGroup` instance that decomposes permutations into disjoint cycles and assigns standard group labels such as $\mathbb{Z}_2$ or $S_n$ and $D_n$. Fixed vertices are recorded as well.

The routine `find_all_subgroups` (`q.subgroups`) then constructs the lattice of closed subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$ inside a `SubgroupList`. Isomorphic subgroups $\Gamma_1 \cong \Gamma_2$ in distinct conjugacy classes of $\mathrm{Aut}(Q)$ permute the quiver legs with different cycle structures and produce inequivalent wreathed moduli spaces (arXiv:2005.05273). We therefore label conjugacy classes by their cycle action. Order-$2$ subgroups distinguish `"S2"` (a single transposition swapping two legs) from a double transposition of two disjoint leg pairs and from a stem reflection made of three disjoint $2$-cycles. Cyclic $4$-cycles at order $4$ likewise differ from both normal Klein four-groups ($\mathbb{Z}_2 \times \mathbb{Z}_2 \triangleleft S_4$ generated by double transpositions) and non-normal Klein subgroups generated by two disjoint transpositions.

One can also build custom subgroups from cycle tuples or permutation maps with `generate_subgroup`.

### 4.2 Wreathed Coulomb Branch Monopole Formula

Gauging $\Gamma \subseteq \mathrm{Aut}(Q)$ promotes $G = \prod_{v \in V_{\text{gauge}}} G_v$ to $G_\Gamma = G \rtimes \Gamma$. Let $\widetilde{P}_{G_u}(t; \vec{m}_u)$ denote the undecoupled Casimir factor `(4)` of node $u$. On an unframed connected unitary quiver with $G = (\prod_{u \in V_{\text{gauge}}} \mathrm{U}(r_u))/\mathrm{U}(1)_{\text{diag}}$, the physical magnetic lattice is $\Lambda_m = (\bigoplus_{u} \mathbb{Z}^{r_u})/\mathbb{Z}\mathbf{1}$ modulo uniform shifts $m_{u,a} \mapsto m_{u,a} + 1$. Whenever the chiral-ring obstruction class below vanishes, `hilbert_series_coulomb_branch_wreathed` (`q.wreathed_hs`) averages the $\gamma$-twined monopole sums (arXiv:2311.02773, arXiv:2410.12906, arXiv:2504.03830) as

$$
\mathrm{HS}_{\mathcal{M}_C(Q \rtimes \Gamma)}(t, \vec{z}_\Gamma) = \frac{(1 - t)^{\delta_{\text{dec}}}}{|\Gamma|} \sum_{\gamma \in \Gamma} \sum_{[\vec{m}] \in \Lambda_m^\gamma / \mathcal{W}_G^\gamma} \epsilon_\gamma(\vec{m})\, \vec{z}_\Gamma^{\,\vec{J}(\vec{m})}\, t^{\Delta(\vec{m})} \prod_{c \in \mathcal{C}_{\text{gauge}}(\gamma)} \widetilde{P}_{G_{u_c}}\!\bigl(t^{|c|}; \vec{m}_c\bigr), \tag{8a}
$$

where $\mathcal{C}_{\text{gauge}}(\gamma)$ partitions $V_{\text{gauge}}$ into disjoint cycles $c$ of length $|c|$ with representative $u_c = \min(c)$ and cycle-constant flux $\vec{m}_u = \vec{m}_c$, and the Pólya trace substitutes $t \mapsto t^{|c|}$ in each cycle Casimir factor. Here, $\delta_{\text{dec}} = 1$ on an unframed unitary quiver—so the $\gamma$-invariant $\mathrm{U}(1)_{\text{diag}}$ Casimir supplies $(1 - t)$ outside the cycle product (or $(1 - t^2)$ under `double_charge=True`) even when $\Gamma$ fixes no central node—and $\delta_{\text{dec}} = 0$ on framed or non-unitary quivers. Setting `refined=True` identifies $z_u \mapsto z_{\mathcal{O}}$ on each orbit $\mathcal{O} \in V_{\text{gauge}}/\Gamma$ to fold $\mathfrak{g}_F \to \mathfrak{g}_F^\Gamma$, subject to $\prod_{\mathcal{O}} z_{\mathcal{O}}^{|\mathcal{O}| r_{\mathcal{O}}} = 1$ when $\delta_{\text{dec}} = 1$ (if a chosen `decoupling_node` belongs to a cycle with $|c| > 1$, the solver issues an `MqtoolsWarning` and moves decoupling to a $\Gamma$-fixed cut-vertex when available, or to a primitive $\gamma$-cycle per sector).

On unitary quivers whose automorphisms invert odd-multiplicity edges, `mqtools` computes the cycle-summed monopole parity $\epsilon_\gamma(\vec{m}) = \prod_{c} (-1)^{w_{\text{eff}}(\gamma, c)\sum_{a=1}^{r_c} m_{c,a}}$ from the abelianized Bullimore--Dimofte--Gaiotto chiral ring (arXiv:1503.04817, arXiv:2609.20917; see [Guide 07](../guides/07_wreathing.md) and the forthcoming study of Class $\mathcal{S}$ permutation orbifolds). Orienting non-self-reversing odd-multiplicity edge orbits equivariantly leaves the reference-oriented self-reversing odd edges $E_{\text{sr}}$ ($a < b$), whose baseline phase $S_0(\gamma, \vec{m}) = \sum_{(a,b) \in E_{\text{sr}},\, \gamma(a) > \gamma(b)} \sum_{p,q} [m_{b,q} - m_{a,p}]_+ \pmod{2}$ has a linear topological-charge coboundary defining $[\delta s_0] \in H^2(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{F}_2))$. When $[\delta s_0] \neq 0$, `wreathed_hs` raises a `ValueError` (for instance on $K_{2m}^{(2\ell+1)}/\mathrm{U}(1)$ whenever $\Gamma \hookrightarrow S_{2m}$ fails to lift to $(\{\pm 1\}^{2m}\rtimes S_{2m})\cap\mathrm{SO}(2m)$). When $[\delta s_0] = 0$, solving $\chi_a(\gamma_1\gamma_2) + \chi_{\gamma_2(a)}(\gamma_1) + \chi_a(\gamma_2) \equiv (\delta s_0)_a(\gamma_1, \gamma_2) \pmod{2}$ with $\sum_a r_a \chi_a(\gamma) \equiv 0 \pmod{2}$ over $\mathbb{F}_2$ (an $H^1$ torsor, gauge-fixed on $2$-primary elements and symmetric fixed $1$-cycles) telescopes on $\gamma$-invariant fluxes to

$$
w_{\text{eff}}(\gamma, c) \equiv \sum_{u \in c} \chi_u(\gamma) + N_{\text{intra}}(\gamma, c)\,(r_c + 1) + \sum_{c' \neq c} K_{cc'}(\gamma)\, r_{c'} \pmod{2}, \tag{8b}
$$

where $N_{\text{intra}}(\gamma, c)$ and $K_{cc'}(\gamma)$ count inverted edges in $E_{\text{sr}}$ within $c$ and between $c \neq c'$, respectively. Summing $r_c w_{\text{eff}}(\gamma, c)$ over $c$ vanishes modulo $2$, ensuring shift invariance and reducing to the bisected-edge count $\delta_{|c|, 2}\, w_{\text{cut}}(c) \pmod{2}$ for $\mathbb{Z}_2$ involutions decoupled at a fixed vertex (arXiv:2609.20917). We group $\Gamma$ into stabilizer-checked conjugacy classes on the quotient cycle graph before running the Numba dynamic-programming and depth-first summation routines.

### 4.3 Wreathed Higgs Branch Molien--Weyl Formula

The Weyl integration formula for disconnected compact Lie groups reduces `hilbert_series_higgs_branch_wreathed` (`q.wreathed_hs`) on the Higgs branch of $(Q, \Gamma)$ to an average of $\gamma$-twisted Molien--Weyl integrals, namely

$$
\mathrm{HS}_{\mathcal{M}_H(Q \rtimes \Gamma)}(t, \vec{x}_\Gamma) = \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma} \oint_{T_{G^\gamma}} d\mu_{\text{Haar}}^{G^\gamma}(\vec{w}) \prod_{c \in \mathcal{C}_{\text{gauge}}(\gamma)} \Delta_{\mathrm{U}(1)}^{(c)}(t)\,\mathrm{PE}\!\left[-t^{|c|}\,\chi_{\text{adj}(G_{u_0})}(\vec{w}_c)\right] \prod_{\mathcal{O} \in E_{\text{matter}}/\langle\gamma\rangle} \mathrm{PE}\!\left[t^{\ell_{\mathcal{O}}/2}\,\chi_{\mathcal{O}}^{(\gamma)}(\vec{w}, \vec{x}_\Gamma)\right]. \tag{8c}
$$

Here, each gauge cycle $c \in \mathcal{C}_{\text{gauge}}(\gamma)$ of length $k_c = |c|$ restricts $\prod_{u \in c} T_{G_u}$ to the diagonal torus $T_{G_{u_0}}(\vec{w}_c)$ with Pólya-scaled F-term factor $\mathrm{PE}[-t^{k_c}\chi_{\text{adj}(G_{u_0})}(\vec{w}_c)]$. Whenever the decoupled overall $\mathrm{U}(1)$ sits on a cycle with $k_c > 1$, $\Delta_{\mathrm{U}(1)}^{(c)}(t) = (1 - t^{k_c})/(1 - t)$ restores the $(k_c - 1)$ relative $\mathfrak{u}(1)$ F-terms. Let us check the three matter-orbit cases in $(8\text{c})$ next.

Consider first an undirected edge orbit $\mathcal{O}$ of length $\ell_{\text{undir}}$ generated from $e_0 = \{u_0, v_0\}$. When $\gamma^{\ell_{\text{undir}}}$ fixes both endpoints $(u_0, v_0) \mapsto (u_0, v_0)$, the two chiral half-hypermultiplets stay in separate directed orbits of length $\ell_{\mathcal{O}} = \ell_{\text{undir}}$ and give $\mathrm{PE}[t^{\ell_{\text{undir}}/2}(\chi_{R_u}(\vec{w}_{c_u}^{d_u})\chi_{\bar{R}_v}(\vec{w}_{c_v}^{d_v}) + \text{c.c.})]$ with $d_u = \ell_{\text{undir}}/|c_u|$ and $d_v = \ell_{\text{undir}}/|c_v|$. An endpoint flip doubles the directed orbit length. More precisely, if $\gamma^{\ell_{\text{undir}}}$ maps $(u_0, v_0) \mapsto (v_0, u_0)$ within the same vertex cycle $c_u = c_v$, the two half-hypermultiplets merge into one orbit of length $\ell_{\mathcal{O}} = 2\ell_{\text{undir}}$ contributing $\mathrm{PE}[t^{\ell_{\text{undir}}}\chi_{R_u}(\vec{w}_{c_u}^{d_u})\chi_{\bar{R}_v}(\vec{w}_{c_u}^{d_u})]$ with $d_u = 2\ell_{\text{undir}}/|c_u|$. For a multi-node hyperedge orbit of length $\ell_h$, $\gamma^{\ell_h}$ can also induce an internal leg permutation $\tau_h$, whose Pólya leg-cycle trace we compute at every plethystic power $m \ge 1$. Since $(8\text{c})$ is a class function on $\Gamma$ once flavor fugacities are identified along $\Gamma$-orbits, `mqtools` computes one residue integral per conjugacy class in greedy order of minimal coupling degree and flags negative incomplete-Higgsing coefficients with `MqtoolsWarning`.

### 4.4 Charge-Conjugation Gauging ($\mathbb{Z}_2^{\mathcal{C}}$), Orthogonal/Pin Global Forms ($\mathrm{O}^\pm, \mathrm{Pin}^\pm$), Lattice Constraints, and Discrete Molien Integration

We also support internal discrete gaugings that act within individual gauge nodes without permuting vertices (arXiv:1706.03781, arXiv:1903.06662, arXiv:2007.04667). Passing a $\mathbb{Z}_2^{\mathcal{C}}$ charge-conjugation action through `discrete_gauging` in `coulomb_hs` averages the untwisted monopole sum with a twisted sector where unitary fluxes satisfy $m_{v,a} = -m_{v,N_v+1-a}$ with folded Casimir prefactor $\prod_{j=1}^{f_0}(1 - (-1)^j t^j)^{-1} \prod_c \prod_{j=1}^c (1 - t^{2j})^{-1}$. Global orthogonal and Spin/Pin forms modify the summation lattice as well. On the Coulomb branch, $\mathrm{Spin}(N)$ and $\mathrm{Pin}^\pm(N)$ restrict fluxes to the even-sum coroot sublattice $\sum_{a=1}^r m_a \in 2\mathbb{Z}$, while $\mathrm{O}^\pm(N) = \mathrm{SO}(N) \rtimes \mathbb{Z}_2^{\mathcal{C}}$ and $\mathrm{Pin}^\pm(N)$ project zero-flux Casimirs onto even degrees (arXiv:1707.06941) and weight odd-flux sectors by the discrete theta sign $\eta = \pm 1$ ($\theta \in \{0, \pi\}$; arXiv:2505.03875).

The routine `higgs_hs` averages over all $2^{|V_{\mathrm{O/Pin}}|}$ connected ($\mathrm{O}_+$) and disconnected ($\mathrm{O}_-$) components on the Higgs branch, folding $\mathrm{O}_-(2r)$ characters to $C_{r-1} = \mathrm{USp}(2r-2)$ and treating $\mathrm{O}_-(2r+1)$ by parity-graded plethystic splitting. One can further impose linear determinant relations. Passing `lattice_constraints` enforces row-reduced conditions $\sum_u c_u J_u(\vec{m}_u) = 0$ on Coulomb topological charges, or the dual $\mathrm{U}(1)$ determinant fugacity substitutions on the Higgs branch. Finally, `hs.integrate` (`integrate_series`) projects any refined series onto an isotypic component $\rho$ (`irrep_chi`) of a finite group $\Gamma$ through $\mathrm{HS}^{(\Gamma,\rho)}(t) = \frac{1}{|\Gamma|}\sum_{C \subset \Gamma} |C|\,\overline{\chi_\rho(g_C)}\,\mathrm{HS}(t; g_C \cdot \vec{z})$, using built-in character tables for finite abelian products $\mathbb{Z}_{n_1} \times \dots \times \mathbb{Z}_{n_k}$ and McKay binary polyhedral subgroups $\Gamma \subset \mathrm{SU}(2)$ as well as symmetric or alternating groups. Custom actions accept explicit conjugacy-class tables.

---

## 5. Symplectic Singularities, Quiver Subtractions, and Hasse Diagrams

Let us distinguish the two quiver-subtraction operations studied in Sections 5 and 6. Here we keep all Lagrangian couplings of $Q$ fixed and trace either symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ or flavor hyperkähler quotients $\mathcal{M}_C(Q) \sslash G_F$. In Section 6, on the other hand, turning on Fayet--Iliopoulos parameters $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ deforms the theory itself and triggers an RG flow $Q \to Q_{\text{IR}}$ conserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$.

Every conical symplectic singularity $X$ decomposes into a finite poset of smooth symplectic leaves (arXiv:math/9903070, arXiv:math/0310186) satisfying

$$
X = \bigsqcup_{\mathcal{L} \in \mathcal{P}(X)} \mathcal{L}, \qquad \mathcal{L}_1 \le \mathcal{L}_2 \iff \mathcal{L}_1 \subset \overline{\mathcal{L}}_2. \tag{9}
$$

When $X = \mathcal{M}_C(Q)$ models the Higgs branch $\mathcal{M}_H(\mathcal{T}_{\text{el}})$ of an electric SCFT, moving down $\mathcal{P}(X)$ corresponds to partial Higgsing along $\mathcal{M}_H(\mathcal{T}_{\text{el}})$ at fixed couplings. We represent $\mathcal{P}(X)$ through `HasseDiagram` and `hasse_diagram` (arXiv:1908.04245). Each covering relation $\mathcal{L}_1 \lessdot \mathcal{L}_2$ carries an elementary transverse slice $S(\mathcal{L}_1, \mathcal{L}_2)$, given either by a Kleinian surface singularity $\mathbb{C}^2 / \Gamma_{\mathfrak{g}}$ ($A_n, D_n, E_{6,7,8}$) or by a minimal nilpotent orbit closure $a_n, \dots, g_2$. Moving to a lower leaf reduces $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$, whereas $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ is not conserved in general.

Let us first review Kraft--Procesi affine quiver subtraction on unitary (arXiv:1803.11205, arXiv:1908.04245) and orthosymplectic (arXiv:1711.02378, arXiv:2107.00754, arXiv:2409.15419) magnetic quivers, implemented in `QuiverSubtraction` and `subtract_quiver`. Given an embedded untwisted affine Dynkin subquiver $\mathfrak{g}^{(1)} \subseteq Q$ whose dual Kac comarks satisfy $N_i \ge a_i^\vee$ (with $N_i - a_i^\vee$ even on orthosymplectic nodes), subtracting $\mathfrak{g}^{(1)}$ shifts $N_i \mapsto N_i - a_i^\vee$. Each such subtraction lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ by $h^\vee(\mathfrak{g}) - 1$. In order to preserve the pre-subtraction excess $e_i$ on every surviving node, we attach a single rebalancing node $\mathfrak{g}_{\text{reb}} = \mathfrak{u}(1)$ (or $C_1 \cong \mathfrak{usp}(2)$ on orthosymplectic quivers) with edge multiplicities $w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0$, omitting $\mathfrak{g}_{\text{reb}}$ when all deficits vanish. Framed unitary quivers are unframed first by the Crawley--Boevey rule. Two-node multi-edge Kleinian slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$) are included as well whenever `include_kleinian=True`. Iterating `available_subtractions` along solid directed edges and deduplicating daughters by Weisfeiler--Lehman hashes and VF2 isomorphism produces the full diagram.

Note that `QuiverSubtraction` performs undecorated rebalancing and does not implement decorated quiver subtraction for overlapping identical slices at a junction (arXiv:2010.05889, arXiv:2202.01218, arXiv:2209.15016) or the decay-and-fission algorithm (arXiv:2312.05304, arXiv:2401.08757, arXiv:2412.15202). Leaving the Kleinian option at its default in `HasseDiagram.build` enables multi-edge $A_{k-1}$ slices whenever the input unitary quiver is framed or carries multiplicity $w \ge 3$ ($w = 2$ being covered by $A_1^{(1)}$), and assigns combined edge styling if both a solid Kraft--Procesi step and a dashed quotient step link the same pair. Nilpotent-orbit closures can be matched too. We use `hd.identify_nilpotent_orbit` to compare dimension-graded closure posets and $A_r$ slice labels against `NilpotentOrbitCatalog.closure_hasse_diagram`, issuing a warning only when poset matching is disabled or when distinct equidimensional orbits share isomorphic closure posets.

We can also reduce $\mathcal{M}_C(Q)$ by gauging an external flavor subgroup $G_F$.

Gauging $G_F$ on the Coulomb branch produces the hyperkähler quotient $\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F$ of dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q) - \dim G_F$ (arXiv:2308.05853, arXiv:2409.15419, arXiv:2503.19954, arXiv:2603.08774). We compute these dashed Hasse transitions with `quotient_subtract` and `available_quotients`, which subtract unitary $\mathrm{SU}(n)$ legs as well as classical ($\mathrm{USp}(2n), \mathrm{SO}(m)$) or orthosymplectic ($\mathrm{SU}(2), \mathrm{SU}(3), G_2, \mathrm{SO}(7)$) external leg templates $T_{G_F}$. Three diagrammatic criteria from (arXiv:2308.05853) constrain valid alignments. The boundary anchor must be a degree-$1$ gauge leaf ($\deg_{\text{gauge}}(v_{\text{leaf}}) = 1$) while any multivalent junction ($\deg_{\text{gauge}}(v) > 2$) satisfies $\mathrm{rank}(t_v) \le 2$, so that inequivalent branch matches at a junction combine into a `QuiverCollection` for $\bigcup_\alpha \mathcal{M}_C(Q_\alpha)$. Unitary and orthosymplectic quotients rebalance with $\mathfrak{u}(1)$ and $\mathfrak{usp}(2)$, respectively. Classical $\mathrm{USp}(2n)$ quotients in `ClassicalQuotientSubtraction` instead split the surviving junction $\mathfrak{u}(j) \to \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$, whereas classical $\mathrm{SO}(m)$ quotients fold the root-length bond from the junction to its active neighbors.

These external-leg and junction criteria act as diagrammatic filters on linear-leg and star-shaped quivers to avoid incomplete Higgsing, without proving by commutative algebra that the F-term equations form a complete intersection. Both junction splitting ($\mathrm{USp}$) and bond folding ($\mathrm{SO}$) assume that the subtracted leg meets the surviving subgraph at a single junction vertex.

---

## 6. Mass and Fayet--Iliopoulos Deformations and RG Flows

Unlike moduli-space subtractions within a fixed theory, Fayet--Iliopoulos (FI) deformations modify the Lagrangian of a magnetic quiver $Q$ by turning on relevant parameters $\zeta_i$ on an active subset of unitary gauge nodes $\mathcal{A} \subset V_{\text{gauge}}(Q)$ (arXiv:2110.02872, arXiv:2302.03698, arXiv:2411.03425, arXiv:2507.13434). Under $3\text{d}$ mirror symmetry, or in higher-dimensional SCFTs whose Higgs branches coincide with $\mathcal{M}_C(Q)$, magnetic FI parameters map to electric mass or Coulomb-branch deformations. The deformed moment-map equations $\mu_i = \zeta_i \mathbf{1}_{N_i}$ admit supersymmetric vacua on $\mathcal{M}_H(Q)$ whenever the FI parameters satisfy

$$
\sum_{i \in \mathcal{A}} \zeta_i N_i = 0, \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0. \tag{10}
$$

The induced hypermultiplet expectation values break part of the magnetic gauge group and trigger an RG flow to a distinct infrared SCFT $Q_{\text{IR}}$ with $\dim_{\mathbb{H}}\mathcal{M}_C(Q_{\text{IR}}) \le \dim_{\mathbb{H}}\mathcal{M}_C(Q)$, while conserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ (the electric Coulomb branch rank).

An elementary step in `QuiverDeformer` (`deform_quiver` and `available_deformations`) subtracts $m \cdot T$ ($m \ge 1$) and rebalances surviving nodes with $\mathfrak{u}(m)$ according to

$$
N_i' = N_i - m\,t_i, \qquad w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m} \in \mathbb{Z}_{\ge 0}, \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0. \tag{11}
$$

In contrast to Kraft--Procesi slices, the subtracted template $T$ encoding the hypermultiplet expectation values need not be a balanced affine quiver. In general, $T$ is a non-good finite Dynkin quiver ($A_\ell, D_\ell, E_{6,7,8}$) whose endpoints carry excess $e_i = -1$. When active nodes or weights `{node_idx: zeta_i}` with $\sum_{i \in \mathcal{A}} N_i \zeta_i = 0$ are passed to `deform_fi` or `deform_fi_branches` (arXiv:2110.02872, arXiv:2302.03698, arXiv:2411.03425, arXiv:2507.13434), the algorithm branches on $|\mathcal{A}|$. Let us start with two active nodes of arbitrary ranks $(N_u, N_v)$. Setting $m = \gcd(N_u, N_v)$ and $(s_u, s_v) = (N_u/m, N_v/m)$, we minimize the quadratic form $\mathcal{S}(\mathbf{s}) = \sum_i s_i^2 - \sum_{i<j} w_{ij} s_i s_j - \sum_i \ell_i s_i^2$ over connected support vectors. This variational rule unifies equal-rank $(m, m)$ $A_\ell$ chains with $(m, 2m)$ $D_\ell$ forks and $(a_u, a_v)$ $E$-type embeddings such as $(2, 3)$ on $E_8^{(1)} \to A_7^{(1)}$. Rebalancing then attaches $\mathfrak{u}(m)$ carrying $\ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s})$ adjoint loops for $m \ge 2$, or adds $\ell_c(\mathbf{s})$ to `q.free_hypers` when $m = 1$.

Multi-node FI deformations with $|\mathcal{A}| \ge 3$ decompose into sequential cascades that freeze intermediate rebalancing nodes (`freeze_rebalancing=True`). For three active nodes satisfying $2N_b = N_u + N_w$ ($N_u < N_b < N_w$), we first subtract $N_u A_3$ with a frozen $\mathfrak{u}(N_u)$ node and then subtract $(N_b - N_u) D_\ell$ rebalanced by $\mathfrak{u}(N_b - N_u)$, whereas the additive case $N_u + N_v = N_w$ chains $-N_v A_{\ell_1}$ and $-N_u A_{\ell_2}$. A four-node trivalent junction with $2N_b = N_a + N_c + N_d$ instead runs three $A_3$ steps through node $b$ using multipliers $(m_1, m_2, m_3) = (N_a + N_c - N_b,\, N_b - N_a,\, N_b - N_c)$. Let us next consider general active sets with $|\mathcal{A}| \ge 4$. In that regime, the algorithm pairs opposite-sign flux nodes through frozen-rebalancing $A_\ell$ and extremal two-node steps, keeping all non-isomorphic branches with $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$ (returned together when `return_all=True`, or split into connected theories with `q.connected_components()`). Every elementary subtraction enforces $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$ together with long-root non-simply-laced rebalancing charges $(w, 1, k_i)$ and the $N \ge 2 \to N = 1$ adjoint-loop excess shift.

When no active `fi_nodes` are passed, `QuiverDeformer` scans connected induced subquivers for single-step scaled subtractions $m \cdot T$ ($m \ge 1$) over all finite Dynkin templates $A_n, \dots, G_2$ (and untwisted affine templates when affine search is enabled), rebalancing each candidate with $\mathfrak{u}(m)$ and keeping non-bad transitions that satisfy divisibility and $\Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0$. Unit-rank templates come from `dynkin_quiver`. Iterating this search over connected good daughters in `DeformerDiagram` (or out of core with `run_bfs_pipeline`) constructs the directed acyclic graph of mass and FI RG flows between distinct theories.

Let us conclude with four scope remarks on automated deformation scans. Because `DeformerDiagram` tests single-step templates $m \cdot T$, it does not run multi-step frozen-rebalancing cascades whose intermediate quivers alter $\dim_{\mathbb{H}}\mathcal{M}_H$ before the final step. Non-divisible excess deficits are discarded during automated scans, whereas an explicit single-step subtraction with `strict_divisibility=False` issues an `MqtoolsWarning` (as does passing a flavor group such as $\mathrm{SU}(2)$ to `deform()`). Checking $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$ relies on the combinatorial complete-Higgsing count $(7)$ rather than an algebraic proof that the deformed F-term equations admit a full-Higgsing vacuum. Unframed subquivers with $n_H - n_V \le -1$ trigger a warning from `dim_hb` that is muted during diagram construction.

Orthosymplectic FI deformations are not yet supported, since all rebalancing nodes are unitary $\mathfrak{u}(m)$.
