# 3d $\mathcal{N}=4$ Moduli Spaces & Magnetic Quivers

In a three-dimensional $\mathcal{N}=4$ gauge theory with eight real supercharges and R-symmetry $\mathrm{SO}(4)_R \cong \mathrm{SU}(2)_H \times \mathrm{SU}(2)_C$, the moduli space of vacua contains two hyperkähler cones, the Higgs branch $\mathcal{M}_H$ and the Coulomb branch $\mathcal{M}_C$. Here, $\mathcal{M}_H$ is spanned by hypermultiplet scalars transforming as $\mathrm{SU}(2)_H$ doublets. Since the gauge coupling $g_{\text{YM}}$ sits in a background vector multiplet, $\mathcal{M}_H$ receives no quantum corrections and coincides with the classical hyperkähler quotient $\mu_{\mathbb{C}}^{-1}(0) \sslash G_{\mathbb{C}}$. On the other hand, $\mathcal{M}_C$ receives both one-loop and non-perturbative corrections. At low energies, where $G$ breaks to its maximal torus $\mathrm{U}(1)^{\mathrm{rk}(G)}$, $\mathcal{M}_C$ is parametrized by the Cartan scalar triplets $\vec{\Phi}$ and dual photons $\gamma$, dressed by 't Hooft monopole operators $V_{\vec{m}}$ carrying GNO fluxes $\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G$.

Most higher-dimensional SCFTs lack a conventional Lagrangian at strong coupling. For $4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$ theories as well as $5\text{d}\ \mathcal{N}=1$ brane webs and $6\text{d}\ \mathcal{N}=(1,0)$ SCFTs, we instead realize each hyperkähler cone of $\mathcal{M}_H$ as the $3\text{d}\ \mathcal{N}=4$ Coulomb branch $\mathcal{M}_C(Q)$ of a magnetic quiver $Q$.

---

## 1. Gaiotto--Witten Node Excess and Balance Classification

For a gauge node $v \in V_{\text{gauge}}(Q)$ with Lie algebra $\mathfrak{g}_v$ coupled to $N_{f,v}$ full fundamental hypermultiplets (or $N_{\text{half},v} = 2N_{f,v}$ fundamental half-hypermultiplets), the node excess $e_v$ is defined as

$$
e_v = \begin{cases}
N_{f,v} - 2N_v & \text{for } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
N_{f,v} - 2N_v + 1 & \text{for } \mathfrak{g}_v = \mathfrak{su}(N_v), \\
N_{f,v} - N_v + 1 & \text{for } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
N_{f,v} - 2r_v - 1 & \text{for } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
N_{f,v} - s(\mathfrak{g}_v) & \text{for exceptional } \mathfrak{g}_v \in \{\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8\},
\end{cases} \tag{1}
$$

where the exceptional thresholds satisfy $s(\mathfrak{g}_2) = s(\mathfrak{e}_6) = 4$ and $s(\mathfrak{f}_4) = s(\mathfrak{e}_7) = 3$, while $s(\mathfrak{e}_8) = 2$. A node with $e_v = 0$ is called balanced. Whenever a connected subquiver of balanced $\mathfrak{u}(N_v)$ gauge nodes forms the finite Dynkin diagram of a simple Lie algebra $\mathfrak{g}_{\text{bal}}$, monopole operators of conformal dimension $\Delta = 1$ supported on that subquiver dress the Cartan currents and enhance the UV topological symmetry $\mathfrak{u}(1)_J^{\oplus\,\mathrm{rk}(\mathfrak{g}_{\text{bal}})}$ to $\mathfrak{g}_{\text{bal}}$ in the infrared.

Following the Gaiotto--Witten classification (*Adv. Theor. Math. Phys.* **13**, 2009; arXiv:0807.3720), we divide $3\text{d}\ \mathcal{N}=4$ quivers into three classes according to $\min_{\vec{m} \neq \vec{0}} \Delta(\vec{m})$. A quiver is *good* when $\Delta(\vec{m}) > 1/2$ for all $\vec{m} \neq \vec{0}$, flowing to an interacting SCFT whose Coulomb branch is a conical symplectic singularity with $\mathrm{HS}_{\mathcal{M}_C}(t) = 1 + \mathcal{O}(t)$. This requires $e_v \ge 0$ on each node (or $e_v \ge -1/2$ on $\mathrm{Spin}(2)$ and $\mathrm{Pin}^{\pm}(2)$ nodes with minimal coweight $m = 2$) and no collective monopole at $\Delta \le 1/2$. When $\min_{\vec{m} \neq \vec{0}} \Delta(\vec{m}) = 1/2$, the quiver is *ugly*. Monopoles saturating $\Delta = 1/2$ then decouple as free twisted hypermultiplets, for instance at $e_v = -1$ on $\mathfrak{u}(N)$ or $e_v \in (-1, 0)$ on $\mathfrak{su}(N)$ and orthosymplectic nodes. Conversely, any flux with $\Delta(\vec{m}) \le 0$ makes the quiver *bad*. Such unitarity violations occur for $e_v \le -2$ on $\mathfrak{u}(N)$ or $e_v \le -1$ on $\mathfrak{su}$, orthosymplectic, and exceptional nodes, causing the monopole series to diverge.

We test both single-node excesses $(1)$ and collective subquiver fluxes in `classify_quiver`, minimizing $2\Delta(\vec{m})$ over rank-$1$ diagonal fluxes on non-alternating $\mathrm{USp}(2r)$ and $\mathrm{SO}(N \ge 3)$ subgraphs (arXiv:0807.3720, Section 5.2). Unframed quivers $k \cdot \mathfrak{g}^{(1)}$ ($k \ge 2$) keep the `'Good'` label when `q.is_scaled_affine()` holds so that subtraction and deformation routines accept them, while `coulomb_hs` issues an `MqtoolsWarning` whenever $\Delta = 0$ monopoles produce a constant term $c_0 > 1$. Note that $e_v \ge 0$ is only necessary once tensor or hyperedge matter enters together with non-simply-laced or exceptional gauge nodes, where $\Delta(\vec{m}) > 1/2$ must be confirmed from $(2)$ and $(3)$.

### 1.1 Matter Representations, the 3d $\mathbb{Z}_2$ Parity Anomaly, and Contrast with 4d $\mathcal{N}=2$

Hypermultiplet matter in an eight-supercharge Lagrangian with gauge group $G = \prod_v G_v$ transforms in a complex symplectic representation $\mathcal{R}_{\text{half}}$ of chiral half-hypermultiplets. The allowed multiplicity of each irreducible summand $R$ depends on its Frobenius--Schur indicator $\mathrm{FS}(R) \in \{0, +1, -1\}$ (arXiv:1309.5160, Section 2). Whenever $\mathrm{FS}(R) \in \{0, +1\}$, one pairs $R$ with $R^*$ (tensoring real orthogonal summands with $\mathbb{C}^{2k}$) to form a cotangent full hypermultiplet $\mathcal{R} \oplus \mathcal{R}^*$ (arXiv:1601.03586). Pseudoreal representations with $\mathrm{FS}(R) = -1$ need no doubling. In particular, the fundamental $\mathbf{2r}$ of $\mathrm{USp}(2r)$ and the $\mathbf{56}$ of $E_7$ carry an invariant antisymmetric bilinear form and define half-hypermultiplets on their own. Directed non-simply-laced bonds with $|q_v| > 1$ on non-abelian nodes instead lack a 3d Lagrangian Higgs branch and enter only through root folding in the monopole formula (arXiv:1408.6835), leaving `dim_hb` equal to `None`.

Although $3\text{d}\ \mathcal{N}=4$ Lagrangians share the $\mathcal{R}_{\text{half}}$ building blocks of UV-complete $4\text{d}\ \mathcal{N}=2$ theories (arXiv:1309.5160), renormalization-group bounds act in opposite directions in four and three dimensions. Marginality of the dimensionless coupling ($[g_{4\text{d}}^2] = 0$) in $4\text{d}$ imposes the one-loop upper bound $\sum_{\text{full}} T_v(R_i) + \frac{1}{2}\sum_{\text{half}} T_v(\tilde{R}_j) \le h^\vee(G_v)$ on each simple factor (with $T_v(\mathrm{adj}) = h^\vee(G_v)$) and excludes charged $\mathrm{U}(1)$ nodes due to their UV Landau pole. Three-dimensional gauge couplings carry mass dimension $[g_{3\text{d}}^2] = 1$ and are asymptotically free in the UV. Adding matter in $3\text{d}$ therefore lifts monopole dimensions above $\Delta(\vec{m}) > 1/2$ rather than spoiling UV completeness.

We also check cancellation of the $3\text{d}$ $\mathbb{Z}_2$ parity anomaly (Redlich, *Phys. Rev. D* **29**, 1984; arXiv:0807.3720, Section 5.1). Since $3\text{d}\ \mathcal{N}=4$ supersymmetry fixes the bare Chern--Simons level to $k_{\text{CS}} = 0$, integrating out massive fermions can induce a $\mathbb{Z}_2$ anomaly on non-abelian factors with $\pi_3(G_v) = \mathbb{Z}$. Full hypermultiplets shift $k_{\text{CS}}$ by integers. Half-hypermultiplets instead cancel the anomaly at $k_{\text{CS}} = 0$ if and only if the integer Dynkin index sum $I_{\text{half}}(v) = \sum_{j \in \text{half}} I_{\text{long}}(G_v, \mathcal{R}_j|_{G_v})$ (normalized to $I_{\text{long}} = 2T_v$, so $I_{\text{long}}(G_v, \mathrm{adj}) = 2h^\vee(G_v)$) is even on every simple factor $G_v$. Because $I_{\text{long}} = 1$ on the fundamentals of $\mathrm{USp}(2r)$ and $\mathrm{SU}(2)$, coupling $\mathrm{USp}(2r)$ to $[\mathrm{SO}(2k+1)]$ is anomalous ($I_{\text{half}} = 2k + 1$), whereas $I_{\text{long}}(E_7, \mathbf{56}) = 12 \in 2\mathbb{Z}$ is anomaly-free for any multiplicity. Both `coulomb_hs` and `higgs_hs` issue an `MqtoolsWarning` whenever $I_{\text{half}}(v)$ is odd.

---

## 2. The Coulomb Branch Monopole Formula

For a good or ugly quiver $Q$ with gauge group $G = \prod_{v} G_v$, the monopole formula (*JHEP* **01** (2014) 005; arXiv:1309.2657) expresses the Coulomb branch Hilbert series as a sum over GNO magnetic fluxes $\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G$ in the dominant Weyl chamber,

$$
\mathrm{HS}_{\mathcal{M}_C(Q)}(t, \vec{z}) = \sum_{\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G} \vec{z}^{\,\vec{J}(\vec{m})}\, t^{\Delta(\vec{m})} \prod_{v} P_{G_v}(t; \vec{m}_v), \tag{2}
$$

where $\vec{J}(\vec{m})$ collects the topological charges of unitary gauge factors. The conformal dimension $\Delta(\vec{m})$ combines the one-loop contribution of the $n$ hypermultiplets in representations $\mathcal{R}_i$ (with prefactor $1/4$ for a pseudoreal half-hypermultiplet) and the vector-multiplet root sum, namely

$$
\Delta(\vec{m}) = \frac{1}{2} \sum_{i=1}^n \sum_{\rho_i \in \mathcal{R}_i} |\rho_i(\vec{m})| - \sum_{v} \sum_{\alpha \in \Phi^+(G_v)} |\alpha(\vec{m}_v)|. \tag{3}
$$

Each Casimir factor $P_{G_v}(t; \vec{m}_v)$ counts symmetric invariants of the residual subgroup $H_{\vec{m}_v} \subset G_v$ preserved by $\vec{m}_v$ and reads

$$
P_{G_v}(t; \vec{m}_v) = \prod_{k=1}^{\mathrm{rk}(H_{\vec{m}_v})} \frac{1}{1 - t^{d_k(H_{\vec{m}_v})}}, \tag{4}
$$

where $d_k(H_{\vec{m}_v})$ are the Casimir degrees of $H_{\vec{m}_v}$. In particular, each $\mathrm{U}(n_i)$ block in the stabilizer $\prod_i \mathrm{U}(n_i) \subset \mathrm{U}(N_v)$ of a unitary flux $\vec{m}_v$ contributes degrees $d_k = 1, 2, \dots, n_i$.

---

## 3. The Higgs Branch Molien--Weyl Formula

Let us now consider a Lagrangian quiver $Q$ whose hypermultiplet scalars $(Q_e, \tilde{Q}_e)$ satisfy the complex moment-map equations $\mu_{\mathbb{C}}(\vec{Q}, \vec{\tilde{Q}}) = 0$ in $\mathfrak{g}_{\mathbb{C}}^*$. Its Higgs branch Hilbert series is given by the Molien--Weyl contour integral over the maximal torus $T_G \subset G$ (arXiv:0803.4257, Section 4; arXiv:1005.3026, Sections 3 and 4)

$$
\mathrm{HS}_{\mathcal{M}_H(Q)}(t, \vec{x}) = \oint_{|w_a|=1} d\mu_{\text{Haar}}(\vec{w})\; \mathrm{PE}\!\left[ t^{1/2}\,\chi_{\mathcal{R}_{\text{half}}}(\vec{w}, \vec{x}) - t\,\chi_{\text{adj}(G)}(\vec{w}) \right], \tag{5}
$$

where $d\mu_{\text{Haar}}(\vec{w})$ is the Weyl-reduced Haar measure on $T_G$, defined by

$$
\oint_{|w_a|=1} d\mu_{\text{Haar}}(\vec{w}) = \frac{1}{|\mathcal{W}_G|} \prod_{a=1}^{\mathrm{rk}(G)} \oint_{|w_a|=1} \frac{dw_a}{2\pi i w_a} \prod_{\alpha \in \Phi(G)} \left(1 - \vec{w}^{\,\alpha}\right), \tag{6}
$$

and $\mathrm{PE}[f(t, \vec{w}, \vec{x})] = \exp\!\left(\sum_{k=1}^\infty \frac{1}{k} f(t^k, \vec{w}^k, \vec{x}^k)\right)$ denotes the plethystic exponential (arXiv:hep-th/0608050, arXiv:hep-th/0701063). Assuming complete Higgsing at a generic point of $\mathcal{M}_H(Q)$, the quaternionic dimension takes the form

$$
\dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V + n_{\text{decouple}} + h_{\text{free}} = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{R}_{\text{half}} - \dim(G) + n_{\text{decouple}} + h_{\text{free}}, \tag{7}
$$

where $n_V = \dim(G) = \sum_{v \in V_{\text{gauge}}} \dim(\mathfrak{g}_v)$ counts the vector multiplets. Let us unpack the matter and decoupling terms in $(7)$. Each bifundamental edge $(u, v)$ adds $w_{uv} N_u N_v$ to $n_H = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{R}_{\text{half}}$ if at least one endpoint is unitary or complex, and $\frac{1}{2} w_{uv} N_u N_v$ when both endpoints lie in $\{\mathfrak{so}, \mathfrak{usp}, \mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_7, \mathfrak{e}_8\}$. Single-node tensor loops contribute $m(\dim_{\mathbb{C}}(\rho_v) - \delta_{\text{traceless}})$, while a multi-node hyperedge $e$ adds $m_e \prod_a \dim_{\mathbb{C}}(\rho_{v_a})$ (halved for half-hypermultiplets). Here, $n_{\text{decouple}} = \dim K \in \mathbb{Z}_{\ge 0}$ is the dimension of the central kernel $K \cong \mathrm{U}(1)^k$ acting as the identity on all matter charged under unitary gauge nodes, and $h_{\text{free}}$ (`q.free_hypers`) counts free hypermultiplets. An odd $\dim_{\mathbb{C}}\mathcal{R}_{\text{half}}$ causes `dim_hb` to raise a `ValueError`, whereas it issues an `MqtoolsWarning` and returns `None` whenever $n_H - n_V + n_{\text{decouple}} \le -1$ signals incomplete Higgsing or a non-decoupled abelian node of rank $1$ carries no charged matter.

---

## 4. Discrete Gauging and Quiver Wreathing on the Coulomb and Higgs Branches

Gauging a finite symmetry $\Gamma$ of a $3\text{d}\ \mathcal{N}=4$ quiver $Q$ changes the global form of the gauge group without altering its Lie algebra $\mathfrak{g} = \bigoplus_{v \in V_{\text{gauge}}} \mathfrak{g}_v$, quotienting both $\mathcal{M}_C(Q)$ and $\mathcal{M}_H(Q)$ by the action of $\Gamma$ (arXiv:1706.03781, arXiv:1804.01108, arXiv:1807.03221, arXiv:1903.06662, arXiv:2005.05273, arXiv:2410.12906, arXiv:2504.03830).

### 4.1 Quiver Automorphisms and Subgroups

We compute the diagram automorphism group $\mathrm{Aut}(Q)$ with `get_symmetries` (`q.symmetries`), which maps $Q$ to a directed graph labeled by $(\mathfrak{g}_v, N_v, \mathrm{rk}(\mathfrak{g}_v))$ together with the global form and single-node matter on each gauge or flavor vertex, while edges record $(w_{uv}, q_u, q_v)$ and $p$-node hyperedges ($p \ge 3$) attach through hub vertices. VF2 graph isomorphism collects all symmetry permutations $\gamma \in \mathrm{Aut}(Q)$ into a `SymmetryGroup` recording their disjoint cycles and fixed vertices together with the group label ($\mathbb{Z}_2$, $S_n$, $D_n$).

All subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$ are enumerated in a `SubgroupList` by `find_all_subgroups` (`q.subgroups`), while custom subgroups can be constructed from cycle tuples with `generate_subgroup`. Distinct embeddings inside $\mathrm{Aut}(Q)$ need not define equivalent gauge theories. Isomorphic subgroups $\Gamma_1 \cong \Gamma_2 \subseteq \mathrm{Aut}(Q)$ in distinct conjugacy classes permute the quiver legs with different cycle structures and produce inequivalent wreathed moduli spaces (arXiv:2005.05273). We therefore label conjugacy classes by their cycle action: at order $2$, `"S2"` (a single leg transposition) is distinguished from double transpositions and stem reflections, while at order $4$ cyclic $4$-cycles are separated from normal and non-normal $\mathbb{Z}_2 \times \mathbb{Z}_2$ subgroups.

### 4.2 Wreathed Coulomb Branch Monopole Formula

Wreathing $Q$ by $\Gamma \subseteq \mathrm{Aut}(Q)$ extends $G = \prod_{v \in V_{\text{gauge}}} G_v$ to $G_\Gamma = G \rtimes \Gamma$. Let $\widetilde{P}_{G_u}(t; \vec{m}_u)$ denote the Casimir factor $(4)$ of node $u$ prior to $\mathrm{U}(1)$ decoupling. On a connected unframed quiver of unitary nodes with $G = (\prod_{u \in V_{\text{gauge}}} \mathrm{U}(r_u))/\mathrm{U}(1)_{\text{diag}}$, the magnetic lattice is $\Lambda_m = (\bigoplus_{u} \mathbb{Z}^{r_u})/\mathbb{Z}\mathbf{1}$ modulo uniform shifts $m_{u,a} \mapsto m_{u,a} + 1$. Whenever the chiral-ring obstruction class vanishes, `hilbert_series_coulomb_branch_wreathed` (`q.wreathed_hs`) computes (arXiv:2311.02773, arXiv:2410.12906, arXiv:2504.03830)

$$
\mathrm{HS}_{\mathcal{M}_C(Q \rtimes \Gamma)}(t, \vec{z}_\Gamma) = \frac{(1 - t)^{\delta_{\text{dec}}}}{|\Gamma|} \sum_{\gamma \in \Gamma} \sum_{[\vec{m}] \in \Lambda_m^\gamma / \mathcal{W}_G^\gamma} \epsilon_\gamma(\vec{m})\, \vec{z}_\Gamma^{\,\vec{J}(\vec{m})}\, t^{\Delta(\vec{m})} \prod_{c \in \mathcal{C}_{\text{gauge}}(\gamma)} \widetilde{P}_{G_{u_c}}\!\bigl(t^{|c|}; \vec{m}_c\bigr), \tag{8a}
$$

where $\mathcal{C}_{\text{gauge}}(\gamma)$ partitions $V_{\text{gauge}}$ into disjoint $\gamma$-cycles $c$ of length $|c|$ with representative $u_c = \min(c)$ and cycle-constant flux $\vec{m}_u = \vec{m}_c$, substituting $t \mapsto t^{|c|}$ in each cycle Casimir factor. We set $\delta_{\text{dec}} = 1$ on connected unframed quivers of unitary nodes, so that the $\gamma$-invariant $\mathrm{U}(1)_{\text{diag}}$ Casimir contributes $(1 - t)$ outside the cycle product (or $(1 - t^2)$ when `double_charge=True`) even if $\Gamma$ fixes no node, and $\delta_{\text{dec}} = 0$ on framed or non-unitary quivers. Under `refined=True`, topological fugacities are identified as $z_u \mapsto z_{\mathcal{O}}$ on each orbit $\mathcal{O} \in V_{\text{gauge}}/\Gamma$ subject to $\prod_{\mathcal{O}} z_{\mathcal{O}}^{|\mathcal{O}| r_{\mathcal{O}}} = 1$ for $\delta_{\text{dec}} = 1$; if a requested `decoupling_node` sits on a cycle of length $|c| > 1$, an `MqtoolsWarning` is issued and decoupling shifts to a $\Gamma$-fixed vertex when available (or to a primitive $\gamma$-cycle per twisted sector).

Whenever an element of $\Gamma$ reverses an edge of odd multiplicity on a unitary quiver, `mqtools` determines the monopole parity $\epsilon_\gamma(\vec{m}) = \prod_{c} (-1)^{w_{\text{eff}}(\gamma, c)\sum_{a=1}^{r_c} m_{c,a}}$ from the abelianized Bullimore--Dimofte--Gaiotto chiral ring (arXiv:1503.04817, arXiv:2609.20917; see [Guide 07](../guides/07_wreathing.md)). Adopting a $\Gamma$-equivariant orientation on non-self-reversing odd-edge orbits leaves the set $E_{\text{sr}}$ of odd-multiplicity edges in self-reversing orbits (oriented by $a < b$). Their phase $S_0(\gamma, \vec{m}) = \sum_{(a,b) \in E_{\text{sr}},\, \gamma(a) > \gamma(b)} \sum_{p,q} [m_{b,q} - m_{a,p}]_+ \pmod{2}$ produces a linear coboundary on the topological charges, defining a cohomology class $[\delta s_0] \in H^2(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{F}_2))$. If $[\delta s_0] \neq 0$, `wreathed_hs` raises a `ValueError` signaling a discrete anomaly, as occurs on $K_{2m}^{(2\ell+1)}/\mathrm{U}(1)$ whenever $\Gamma \hookrightarrow S_{2m}$ fails to lift to $(\{\pm 1\}^{2m}\rtimes S_{2m})\cap\mathrm{SO}(2m)$.

When $[\delta s_0] = 0$, solving $\chi_a(\gamma_1\gamma_2) + \chi_{\gamma_2(a)}(\gamma_1) + \chi_a(\gamma_2) \equiv (\delta s_0)_a(\gamma_1, \gamma_2) \pmod{2}$ with $\sum_a r_a \chi_a(\gamma) \equiv 0 \pmod{2}$ over $\mathbb{F}_2$ (an $H^1$ torsor fixed on $2$-primary elements and symmetric $1$-cycles) telescopes on $\gamma$-invariant fluxes to

$$
w_{\text{eff}}(\gamma, c) \equiv \sum_{u \in c} \chi_u(\gamma) + N_{\text{intra}}(\gamma, c)\,(r_c + 1) + \sum_{c' \neq c} K_{cc'}(\gamma)\, r_{c'} \pmod{2}, \tag{8b}
$$

where $N_{\text{intra}}(\gamma, c)$ and $K_{cc'}(\gamma)$ count inverted edges of $E_{\text{sr}}$ within $c$ and between distinct cycles $c \neq c'$. Since $\sum_c r_c w_{\text{eff}}(\gamma, c) \equiv 0 \pmod 2$, the parity $\epsilon_\gamma(\vec{m})$ is shift-invariant and reproduces the bisected-edge sign $\delta_{|c|, 2}\, w_{\text{cut}}(c) \pmod{2}$ for $\mathbb{Z}_2$ involutions decoupled at a fixed vertex (arXiv:2609.20917). We group equivalent twisted sectors on the quotient cycle graph by conjugacy class so each class is summed once.

### 4.3 Wreathed Higgs Branch Molien--Weyl Formula

On the Higgs branch of $Q \rtimes \Gamma$, Weyl integration for disconnected Lie groups expresses `hilbert_series_higgs_branch_wreathed` (`q.wreathed_hs`) as an average of $\gamma$-twisted Molien--Weyl contour integrals,

$$
\mathrm{HS}_{\mathcal{M}_H(Q \rtimes \Gamma)}(t, \vec{x}_\Gamma) = \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma} \oint_{T_{G^\gamma}} d\mu_{\text{Haar}}^{G^\gamma}(\vec{w}) \prod_{c \in \mathcal{C}_{\text{gauge}}(\gamma)} \Delta_{\mathrm{U}(1)}^{(c)}(t)\,\mathrm{PE}\!\left[-t^{|c|}\,\chi_{\text{adj}(G_{u_0})}(\vec{w}_c)\right] \prod_{\mathcal{O} \in E_{\text{matter}}/\langle\gamma\rangle} \mathrm{PE}\!\left[t^{\ell_{\mathcal{O}}/2}\,\chi_{\mathcal{O}}^{(\gamma)}(\vec{w}, \vec{x}_\Gamma)\right]. \tag{8c}
$$

Here, each gauge cycle $c \in \mathcal{C}_{\text{gauge}}(\gamma)$ of length $k_c = |c|$ restricts $\prod_{u \in c} T_{G_u}$ to the diagonal torus $T_{G_{u_0}}(\vec{w}_c)$ with $F$-term factor $\mathrm{PE}[-t^{k_c}\chi_{\text{adj}(G_{u_0})}(\vec{w}_c)]$, while $\Delta_{\mathrm{U}(1)}^{(c)}(t) = (1 - t^{k_c})/(1 - t)$ restores the $(k_c - 1)$ relative $\mathfrak{u}(1)$ $F$-terms whenever the decoupled $\mathrm{U}(1)$ sits on a cycle with $k_c > 1$.

Matter orbits enter $(8\text{c})$ according to whether $\gamma$ preserves edge orientation. Consider an undirected edge orbit $\mathcal{O}$ of length $\ell_{\text{undir}}$ generated from $e_0 = \{u_0, v_0\}$. When $\gamma^{\ell_{\text{undir}}}$ fixes both endpoints $(u_0, v_0) \mapsto (u_0, v_0)$, the two chiral half-hypermultiplets remain in separate directed orbits of length $\ell_{\mathcal{O}} = \ell_{\text{undir}}$ and contribute $\mathrm{PE}[t^{\ell_{\text{undir}}/2}(\chi_{R_u}(\vec{w}_{c_u}^{d_u})\chi_{\bar{R}_v}(\vec{w}_{c_v}^{d_v}) + \text{c.c.})]$ with $d_u = \ell_{\text{undir}}/|c_u|$ and $d_v = \ell_{\text{undir}}/|c_v|$. Endpoint reversal doubles the directed orbit length. If $\gamma^{\ell_{\text{undir}}}$ maps $(u_0, v_0) \mapsto (v_0, u_0)$ inside a common vertex cycle $c_u = c_v$, both half-hypermultiplets merge into one orbit of length $\ell_{\mathcal{O}} = 2\ell_{\text{undir}}$ contributing $\mathrm{PE}[t^{\ell_{\text{undir}}}\chi_{R_u}(\vec{w}_{c_u}^{d_u})\chi_{\bar{R}_v}(\vec{w}_{c_u}^{d_u})]$ with $d_u = 2\ell_{\text{undir}}/|c_u|$. Multi-node hyperedge orbits of length $\ell_h$ can also undergo an internal leg permutation $\tau_h$ under $\gamma^{\ell_h}$, whose cycle trace is computed at each plethystic power $m \ge 1$. Once flavor fugacities are identified along $\Gamma$-orbits, $(8\text{c})$ becomes a class function on $\Gamma$, and `mqtools` computes one residue integral per conjugacy class while flagging negative coefficients from incomplete Higgsing with `MqtoolsWarning`.

### 4.4 Internal Discrete Gauging, Orthogonal/Pin Forms, and Finite Molien Projections

Discrete symmetries can also act within gauge nodes without permuting vertices (arXiv:1706.03781, arXiv:1903.06662, arXiv:2007.04667). Passing `discrete_gauging` to `coulomb_hs` gauges $\mathbb{Z}_2^{\mathcal{C}}$ charge conjugation by averaging the untwisted monopole sum with a twisted sector in which unitary fluxes obey $m_{v,a} = -m_{v,N_v+1-a}$ with folded Casimir factor $\prod_{j=1}^{f_0}(1 - (-1)^j t^j)^{-1} \prod_c \prod_{j=1}^c (1 - t^{2j})^{-1}$. Orthogonal and Spin/Pin global forms modify the magnetic sum as well. On $\mathcal{M}_C$, $\mathrm{Spin}(N)$ and $\mathrm{Pin}^\pm(N)$ restrict integer fluxes to the coroot sublattice $\sum_{a=1}^r m_a \in 2\mathbb{Z}$, whereas $\mathrm{O}^\pm(N) = \mathrm{SO}(N) \rtimes \mathbb{Z}_2^{\mathcal{C}}$ and $\mathrm{Pin}^\pm(N)$ project residual Casimir invariants onto parity $(-1)^{\eta(\vec{m})}$ (arXiv:1707.06941, arXiv:2505.03875).

On the Higgs branch, `higgs_hs` averages over all $2^{|V_{\mathrm{O/Pin}}|}$ connected ($\mathrm{O}_+$) and disconnected ($\mathrm{O}_-$) components, folding $\mathrm{O}_-(2r)$ characters to $C_{r-1} = \mathrm{USp}(2r-2)$ and grading $\mathrm{O}_-(2r+1)$ by parity. Linear determinant relations $\sum_u c_u J_u(\vec{m}_u) = 0$ on topological charges (or the dual $\mathrm{U}(1)$ fugacity substitutions on $\mathcal{M}_H$) can be imposed through `lattice_constraints`. Finally, `hs.integrate` (`integrate_series`) projects any refined series onto an isotypic component $\rho$ (`irrep_chi`) of a finite group $\Gamma$ via $\mathrm{HS}^{(\Gamma,\rho)}(t) = \frac{1}{|\Gamma|}\sum_{C \subset \Gamma} |C|\,\overline{\chi_\rho(g_C)}\,\mathrm{HS}(t; g_C \cdot \vec{z})$, supporting abelian products $\mathbb{Z}_{n_1} \times \dots \times \mathbb{Z}_{n_k}$ and McKay binary polyhedral subgroups of $\mathrm{SU}(2)$ together with symmetric or alternating groups and custom conjugacy-class tables.

---

## 5. Symplectic Singularities, Quiver Subtractions, and Hasse Diagrams

Rank-decreasing operations on a magnetic quiver $Q$ split into two physical regimes. In this section, all mass and Fayet--Iliopoulos couplings vanish, and we probe $\mathcal{M}_C(Q)$ either through its symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ or through hyperkähler quotients $\mathcal{M}_C(Q) \sslash G_F$. In Section 6, activating FI couplings $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ instead deforms the theory along an RG flow $Q \to Q_{\text{IR}}$ conserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$.

Every conical symplectic singularity $X$ decomposes into a finite partially ordered set of smooth symplectic leaves ordered by Zariski closure (arXiv:math/9903070, arXiv:math/0310186),

$$
X = \bigsqcup_{\mathcal{L} \in \mathcal{P}(X)} \mathcal{L}, \qquad \mathcal{L}_1 \le \mathcal{L}_2 \iff \mathcal{L}_1 \subset \overline{\mathcal{L}}_2. \tag{9}
$$

When $X = \mathcal{M}_C(Q)$ realizes the Higgs branch $\mathcal{M}_H(\mathcal{T}_{\text{el}})$ of an electric SCFT, descending along $\mathcal{P}(X)$ describes partial Higgsing at fixed couplings, which `HasseDiagram` and `hasse_diagram` represent as a directed graph (arXiv:1908.04245). Each covering relation $\mathcal{L}_1 \lessdot \mathcal{L}_2$ carries an elementary transverse slice $S(\mathcal{L}_1, \mathcal{L}_2)$, given in most cases by a Kleinian singularity $\mathbb{C}^2 / \Gamma_{\mathfrak{g}}$ ($A_n, D_n, E_{6,7,8}$) or a minimal nilpotent orbit closure $a_n, \dots, g_2$. Moving to a lower leaf reduces $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$, whereas $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ is not conserved in general.

We implement Kraft--Procesi quiver subtraction on unitary (arXiv:1803.11205, arXiv:1908.04245) and orthosymplectic (arXiv:1711.02378, arXiv:2107.00754, arXiv:2409.15419) quivers in `QuiverSubtraction` and `subtract_quiver`. Given an untwisted affine subquiver $\mathfrak{g}^{(1)} \subseteq Q$ whose dual comarks satisfy $N_i \ge a_i^\vee$ (with $N_i - a_i^\vee$ even on orthosymplectic nodes), subtracting $\mathfrak{g}^{(1)}$ updates $N_i \mapsto N_i - a_i^\vee$. Each step lowers $\dim_{\mathbb{H}}\mathcal{M}_C$ by $h^\vee(\mathfrak{g}) - 1$. In order to restore the excess $e_i$ on every remaining gauge node, we attach a single rebalancing node $\mathfrak{g}_{\text{reb}} = \mathfrak{u}(1)$ (or $\mathfrak{usp}(2)$ on alternating orthosymplectic quivers) without self-loops, connected with multiplicities $w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0$ and omitted when all deficits vanish. Framed quivers of unitary nodes are unframed first by the Crawley--Boevey rule. Two-node Kleinian slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($k \ge 3$, $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$) are included as well when `include_kleinian=True`. Iterating `available_subtractions` along solid arrows and merging isomorphic quivers at each dimension through Weisfeiler--Lehman hashes and VF2 checks builds the full Hasse diagram.

Note that `QuiverSubtraction` performs single-node rebalancing without decorations; decorated quiver subtraction for identical slices meeting at a junction (arXiv:2010.05889, arXiv:2202.01218, arXiv:2209.15016) and the decay-and-fission algorithm (arXiv:2312.05304, arXiv:2401.08757, arXiv:2412.15202) are not yet included. By default, `HasseDiagram.build` enables multi-edge $A_{k-1}$ slices whenever a quiver of unitary nodes is framed or carries bond multiplicity $w \ge 3$ ($w = 2$ being covered by $A_1^{(1)}$), and marks an edge with combined solid-and-dashed styling when both a Kraft--Procesi slice and a quotient transition connect the same pair of leaves. We match nilpotent-orbit closures with `hd.identify_nilpotent_orbit`, which compares the dimension-graded Hasse diagram and $A_r$ slice labels against `NilpotentOrbitCatalog.closure_hasse_diagram` and warns only if diagram matching is disabled or equidimensional orbits share isomorphic Hasse diagrams.

Gauging a flavor subgroup $G_F$ on $\mathcal{M}_C(Q)$ instead forms the hyperkähler quotient $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$ of dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q) - \dim G_F$ (arXiv:2308.05853, arXiv:2409.15419, arXiv:2503.19954, arXiv:2603.08774). We compute these dashed transitions with `quotient_subtract` and `available_quotients` by subtracting unitary $\mathrm{SU}(n)$ chains together with classical ($\mathrm{USp}(2n), \mathrm{SO}(m)$) or orthosymplectic ($\mathrm{SU}(2), \mathrm{SU}(3), G_2, \mathrm{SO}(7)$) leg quivers $T_{G_F}$ subject to the External Leg and Junction rules (together with the Union rule) of (arXiv:2308.05853). In particular, the boundary anchor must be a degree-$1$ gauge leaf ($\deg_{\text{gauge}}(v_{\text{leaf}}) = 1$), while any multivalent junction ($\deg_{\text{gauge}}(v) > 2$) satisfies $\mathrm{rank}(t_v) \le 2$ so inequivalent continuations past a junction combine into a disconnected `Quiver` representing $\bigcup_\alpha \mathcal{M}_C(Q_\alpha)$. Unitary and orthosymplectic quotients rebalance with $\mathfrak{u}(1)$ and $\mathfrak{usp}(2)$, whereas `ClassicalQuotientSubtraction` splits the adjacent junction $\mathfrak{u}(j) \to \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$ for $\mathrm{USp}(2n)$ quotients and folds the incident bond multiplicities for $\mathrm{SO}(m)$ quotients.

These External Leg and Junction rules act as graph-level criteria on star-shaped and linear-leg quivers to avoid incomplete Higgsing, rather than an algebraic proof that the $F$-term equations define a complete intersection.

Both junction splitting ($\mathrm{USp}$) and bond folding ($\mathrm{SO}$) assume that the subtracted leg meets the remaining subquiver at a single junction vertex.

---

## 6. Mass and Fayet--Iliopoulos Deformations and RG Flows

Turning on complex Fayet--Iliopoulos (FI) parameters $\zeta_i$ on a subset $\mathcal{A} \subset V_{\text{gauge}}(Q)$ of unitary gauge nodes deforms the Lagrangian of $Q$ itself (arXiv:2110.02872, arXiv:2302.03698, arXiv:2411.03425, arXiv:2507.13434). Under $3\text{d}$ mirror symmetry, or in higher-dimensional SCFTs whose Higgs branch is realized by $\mathcal{M}_C(Q)$, magnetic FI couplings correspond to mass or Coulomb-branch deformations of the electric theory. The shifted moment-map equations $\mu_i = \zeta_i \mathbf{1}_{N_i}$ admit supersymmetric vacua on $\mathcal{M}_H(Q)$ when

$$
\sum_{i \in \mathcal{A}} \zeta_i N_i = 0, \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0, \tag{10}
$$

driving an RG flow $Q \to Q_{\text{IR}}$ with $\dim_{\mathbb{H}}\mathcal{M}_C(Q_{\text{IR}}) \le \dim_{\mathbb{H}}\mathcal{M}_C(Q)$ while conserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$.

Each step in `QuiverDeformer` (`deform_quiver` and `available_deformations`) subtracts a rescaled subquiver $m \cdot T$ ($m \ge 1$) and rebalances the remaining nodes with $\mathfrak{u}(m)$ according to

$$
N_i' = N_i - m\,t_i, \qquad w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m} \in \mathbb{Z}_{\ge 0}, \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0. \tag{11}
$$

Unlike Kraft--Procesi slices, the subtracted subquiver $T$ encoding the hypermultiplet VEVs need not be balanced or good, and is often a finite Dynkin quiver ($A_\ell, D_\ell, E_{6,7,8}$) whose endpoints carry $e_i = -1$. When active nodes or weights `{node_idx: zeta_i}` satisfying $(10)$ are passed to `deform_fi` or `deform_fi_branches` (arXiv:2110.02872, arXiv:2302.03698, arXiv:2411.03425, arXiv:2507.13434), the procedure depends on $|\mathcal{A}|$. For two active nodes of ranks $(N_u, N_v)$, we set $m = \gcd(N_u, N_v)$ and $(s_u, s_v) = (N_u/m, N_v/m)$ and minimize the quadratic form $\mathcal{S}(\mathbf{s}) = \sum_i s_i^2 - \sum_{i<j} w_{ij} s_i s_j - \sum_i \ell_i s_i^2$ over connected support vectors. This rule covers equal-rank $(m, m)$ $A_\ell$ chains and $(m, 2m)$ $D_\ell$ forks as well as coprime $E$-type vectors such as $(2, 3)$ in $E_8^{(1)} \to A_7^{(1)}$, attaching a $\mathfrak{u}(m)$ node with $\ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s})$ adjoint loops for $m \ge 2$ or adding $\ell_c(\mathbf{s})$ to `q.free_hypers` when $m = 1$.

Multi-node FI alignments with $|\mathcal{A}| \ge 3$ decompose into sequential subtractions that freeze intermediate rebalancing nodes (`freeze_rebalancing=True`). Three active nodes satisfying $2N_b = N_u + N_w$ ($N_u < N_b < N_w$) subtract $N_u A_3$ with a frozen $\mathfrak{u}(N_u)$ node followed by $(N_b - N_u) D_\ell$ rebalanced with $\mathfrak{u}(N_b - N_u)$, whereas $N_u + N_v = N_w$ chains $-N_v A_{\ell_1}$ and $-N_u A_{\ell_2}$. At a four-node trivalent junction with $2N_b = N_a + N_c + N_d$, three $A_3$ subtractions pass through node $b$ with multipliers $(N_a + N_c - N_b,\, N_b - N_a,\, N_b - N_c)$. General sets with $|\mathcal{A}| \ge 4$ pair nodes of opposite FI sign through frozen-rebalancing $A_\ell$ and two-node steps, keeping all non-isomorphic branches that satisfy $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$ (returned together under `return_all=True`, or split via `q.connected_components()`). Every step enforces $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$ together with long-root charges $(w, 1, k_i)$ on non-simply-laced bonds and the free-hypermultiplet shift when an adjoint node drops from $N_i \ge 2$ to $N_i' = 1$.

When `fi_nodes` is omitted, `QuiverDeformer` scans connected subquivers for single-step subtractions $m \cdot T$ ($m \ge 1$) over finite Dynkin quivers $A_n, \dots, G_2$ built with `dynkin_quiver` (plus untwisted affine diagrams when enabled), keeping non-bad transitions that conserve $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$. Iterating this scan inside `DeformerDiagram`, or on disk through `run_bfs_pipeline`, maps out the directed acyclic graph of mass and FI RG flows.

Four scope remarks apply to automated deformation scans. First, `DeformerDiagram` searches single-step subquivers $m \cdot T$ and does not run multi-step cascades with frozen intermediate rebalancing nodes whose intermediate steps alter $\dim_{\mathbb{H}}\mathcal{M}_H$. Second, deficits not divisible by $m$ are discarded in automated scans, whereas calling a single-step subtraction with `strict_divisibility=False` issues an `MqtoolsWarning` (as does passing a flavor group label such as $\mathrm{SU}(2)$ to `deform()`). Third, $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$ is checked from the complete-Higgsing formula $(7)$ rather than a Gröbner-basis proof of full Higgsing at $\zeta_i \neq 0$, and warnings from `dim_hb` on intermediate unframed subquivers with $n_H - n_V \le -1$ are muted during diagram construction.

Fourth, orthosymplectic FI deformations are not yet implemented, since rebalancing always attaches unitary $\mathfrak{u}(m)$ nodes.
