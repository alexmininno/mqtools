# 3d $\mathcal{N}=4$ Moduli Spaces & Magnetic Quivers

A three-dimensional $\mathcal{N}=4$ gauge theory with eight real supercharges has a vacuum moduli space $\mathcal{M}$ whose R-symmetry group is $\mathrm{SO}(4)_R \cong \mathrm{SU}(2)_H \times \mathrm{SU}(2)_C$. At a generic point where the gauge group $G$ breaks either in full or to its maximal torus $\mathrm{U}(1)^{\mathrm{rk}(G)}$, the moduli space factorizes locally into two hyperkähler cones:

- The **Higgs branch** $\mathcal{M}_H$, parameterized by the vacuum expectation values of hypermultiplet scalars transforming as doublets under $\mathrm{SU}(2)_H$ and singlets under $\mathrm{SU}(2)_C$. Because the gauge coupling $g_{\text{YM}}$ resides in a background vector multiplet, $\mathcal{M}_H$ receives no quantum corrections and is given by the classical hyperkähler quotient $\mathcal{M}_H = \mu_{\mathbb{C}}^{-1}(0) \sslash G_{\mathbb{C}}$.
- The **Coulomb branch** $\mathcal{M}_C$, parameterized at low energies by the triplet of vector-multiplet scalars $\vec{\Phi}$ and the dual photons $\gamma$ living on the Cartan torus, dressed by non-perturbative 't Hooft monopole operators $V_{\vec{m}}$ labeled by cocharacter fluxes $\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G$.

In the **magnetic quiver** program, complicated classical or quantum Higgs branches of higher-dimensional theories ($4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$, $5\text{d}\ \mathcal{N}=1$ brane webs, $6\text{d}\ \mathcal{N}=(1,0)$ SCFTs) are represented as the $3\text{d}\ \mathcal{N}=4$ Coulomb branch $\mathcal{M}_C(Q)$ of an auxiliary quiver $Q$, or decomposed into a union of such Coulomb branches.

---

## 1. Gaiotto--Witten Node Excess and Balance Classification

For a gauge node $v \in V_{\text{gauge}}(Q)$ with Lie algebra $\mathfrak{g}_v$ coupled to $N_{f,v}$ fundamental full hypermultiplets (or $N_{\text{half},v} = 2N_{f,v}$ fundamental half-hypermultiplets for self-dual representations), the **node excess** $e_v$ is defined by

$$
e_v = \begin{cases}
N_{f,v} - 2N_v & \text{for } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
N_{f,v} - 2N_v + 1 & \text{for } \mathfrak{g}_v = \mathfrak{su}(N_v), \\
N_{f,v} - N_v + 1 & \text{for } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
N_{f,v} - 2r_v - 1 & \text{for } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
N_{f,v} - s(\mathfrak{g}_v) & \text{for exceptional } \mathfrak{g}_v \in \{\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8\},
\end{cases} \tag{1}
$$

where the exceptional shift constants are $s(\mathfrak{g}_2) = 4$, $s(\mathfrak{f}_4) = 3$, $s(\mathfrak{e}_6) = 4$, $s(\mathfrak{e}_7) = 3$, and $s(\mathfrak{e}_8) = 2$. A gauge node with $e_v = 0$ is called **balanced**. When a connected subgraph of unitary gauge nodes is balanced and forms a Dynkin diagram of a simple Lie algebra $\mathfrak{g}_{\text{bal}}$, monopole operators of $\Delta = 1$ with flux supported on those nodes enhance the UV topological symmetry $\mathfrak{u}(1)_J^{\oplus\,\mathrm{rk}(\mathfrak{g}_{\text{bal}})}$ to the non-abelian global symmetry $\mathfrak{g}_{\text{bal}}$ in the infrared.

Following Gaiotto and Witten (*Adv. Theor. Math. Phys.* **13**, 2009), a $3\text{d}\ \mathcal{N}=4$ quiver $Q$ is classified by the conformal dimensions $\Delta(\vec{m})$ of its gauge-invariant monopole operators:

1. **Good** ($\Delta(\vec{m}) > 1/2$ for all $\vec{m} \neq \vec{0}$): Every gauge node satisfies $e_v \ge 0$ (or $e_v \ge -1/2$ on abelian $\mathrm{Spin}(2) / \mathrm{Pin}^{\pm}(2)$ nodes, whose minimal magnetic coweight sits at $m = 2$) and no collective center-of-mass monopole hits $\Delta = 1/2$. The infrared theory flows to an interacting SCFT whose Coulomb branch is a conical symplectic singularity with $\mathrm{HS}_{\mathcal{M}_C}(t) = 1 + \mathcal{O}(t)$.
2. **Ugly** ($\min_{\vec{m} \neq \vec{0}} \Delta(\vec{m}) = 1/2$): At least one monopole sits at the unitarity bound $\Delta = 1/2$ and decouples in the infrared as a free twisted hypermultiplet. This occurs either on an individual vertex (a $\mathfrak{u}(N)$ node with $e_v = -1$, an $\mathfrak{su}(N)$, $\mathfrak{so}(N)$, or $\mathfrak{usp}(2r)$ node with $-1 < e_v < 0$, or a $\mathrm{Spin}(2) / \mathrm{Pin}^{\pm}(2)$ node with $-1 < e_v < -1/2$) or over a collective block.
3. **Bad** ($\min_{\vec{m} \neq \vec{0}} \Delta(\vec{m}) \le 0$): Monopole operators violate the unitarity bound ($e_v < -1$ on a $\mathfrak{u}(N)$ node, $e_v \le -1$ on an $\mathfrak{su}(N)$, $\mathfrak{so}(N) / \mathrm{Spin}(N) / \mathrm{Pin}^{\pm}(N)$, or $\mathfrak{usp}(2r)$ node, or $e_v < 0$ on an exceptional $\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8$ node). Naive monopole sums diverge due to non-positive powers of $t$.

> **Algorithmic Note (`classify_quiver`)**: In `mqtools`, `classify_quiver(q)` evaluates the local node excesses $(1)$ together with collective center-of-mass block-monopole probes and exact diagonal-monopole checks via submodular minimum-cut optimization on non-alternating same-algebra $\mathrm{USp}(2r)$ and $\mathrm{SO}(N \ge 3)$ gauge subgraphs (`arXiv:0807.3720`, Section 5.2). Unframed scaled affine Dynkin quivers $k \cdot \mathfrak{g}^{(1)}$ ($k \ge 2$) retain `'Good'` template status (`q.is_scaled_affine() == True`) for subtraction and deformation workflows, while `coulomb_hs` checks $c_0 > 1$ after series evaluation for all gauge algebras and emits an `MqtoolsWarning` whenever gauge-nontrivial $\Delta = 0$ monopoles appear. For general quivers with higher-rank tensor matter, multi-loops, or non-simply-laced/exceptional gauge nodes (where $s(\mathfrak{g}_v)$ in $(1)$ is an index convention), $e_v \ge 0$ is a fast necessary heuristic rather than a sufficiency proof that $\Delta(\vec{m}) > 1/2$ for all $\vec{m} \neq \vec{0}$, which requires evaluation of the monopole formula $(2)$.

### 1.1 Matter Representations, the 3d $\mathbb{Z}_2$ Parity Anomaly, and Contrast with 4d $\mathcal{N}=2$

Eight-supercharge Lagrangian matter fields transform in a complex symplectic representation $\mathcal{R}_{\text{half}}$ of $G = \prod_v G_v$, classified on each irreducible summand $R$ by the Frobenius--Schur indicator $\mathrm{FS}(R) \in \{0, +1, -1\}$. Complex representations ($\mathrm{FS}(R) = 0$) enter as cotangent pairs $R \oplus R^*$ and orthogonal representations ($\mathrm{FS}(R) = +1$) tensor with an even-dimensional symplectic flavor space $R \otimes \mathbb{C}^{2k}$, forming cotangent-type full hypermultiplets $\mathcal{R}_{\text{half}} = \mathcal{R} \oplus \mathcal{R}^*$ (`arXiv:1601.03586`), whereas pseudoreal representations ($\mathrm{FS}(R) = -1$, such as $\mathbf{2r}$ of $\mathrm{USp}(2r)$, $\mathbf{56}$ of $E_7$, or tensor products of one pseudoreal and one orthogonal factor) admit standalone non-cotangent half-hypermultiplets without doubling. By contrast, non-simply-laced magnetic-quiver bonds with charge $|q_v| > 1$ on a non-abelian node implement root-length folding inside the Cremonesi--Hanany--Zaffaroni monopole formula (`arXiv:1408.6835`) rather than Lagrangian hypermultiplet representations, so `dim_hb` returns `None` whenever such bonds appear.

Although Lagrangian $3\text{d}\ \mathcal{N}=4$ gauge theories share the same $\mathcal{R}_{\text{half}}$ representation grammar classified for $4\text{d}\ \mathcal{N}=2$ UV-complete theories by Bhardwaj--Tachikawa (`arXiv:1309.5160`), renormalization-group constraints reverse direction between four and three dimensions. In $4\text{d}$, the dimensionless gauge coupling ($[g_{4\text{d}}^2] = 0$) imposes the one-loop $\beta$-function upper bound $\sum_{\text{full}} T_v(R_i) + \frac{1}{2}\sum_{\text{half}} T_v(\tilde{R}_j) \le 2h^\vee(G_v)$ on every simple factor (with equality for $4\text{d}$ SCFTs and excluding charged $\mathrm{U}(1)$ gauge groups, which hit a UV Landau pole). In $3\text{d}$, the dimensionful coupling ($[g_{3\text{d}}^2] = +1$) makes every Lagrangian gauge theory asymptotically free in the ultraviolet, replacing the $4\text{d}$ matter upper bound with the infrared monopole unitarity lower bound $\Delta(\vec{m}) > 1/2$ (`'Good'`), where adding matter increases $\Delta(\vec{m})$ and stabilizes the infrared SCFT.

At zero bare Chern--Simons level ($k_{\text{CS}} = 0$, required by $3\text{d}\ \mathcal{N}=4$ supersymmetry), integrating out massive $3\text{d}$ Dirac fermions shifts $k_{\text{CS}}$ and exposes a potential $\mathbb{Z}_2$ parity (Redlich) anomaly on non-abelian gauge factors with $\pi_3(G_v) = \mathbb{Z}$. Full hypermultiplets shift $k_{\text{CS}}$ by integers and remain anomaly-free for any representation, whereas half-hypermultiplets cancel the $\mathbb{Z}_2$ parity anomaly at $k_{\text{CS}} = 0$ if and only if the long-root Dynkin index sum satisfies $I_{\text{half}}(v) = \sum_{j \in \text{half}} I_{\text{long}}(G_v, \mathcal{R}_j|_{G_v}) \in 2\mathbb{Z}$ on every continuous gauge factor $G_v$. Because $I_{\text{long}} = 1$ for the fundamentals of $\mathrm{USp}(2r)$ and $\mathrm{SU}(2)$, an odd number of fundamental half-hypermultiplets (such as $\mathrm{USp}(2r)$ coupled to $[\mathrm{SO}(2k+1)]$) produces an odd sum $I_{\text{half}}(v) = 2k + 1$, whereas $E_7$ half-hypermultiplets in the pseudoreal $\mathbf{56}$ satisfy $I_{\text{long}}(E_7, \mathbf{56}) = 12 \in 2\mathbb{Z}$ for any multiplicity; when $I_{\text{half}}(v)$ is odd, `coulomb_hs` and `higgs_hs` emit a non-blocking `MqtoolsWarning` before evaluating the formal moduli-space series.

---

## 2. The Coulomb Branch Monopole Formula

For a good (or ugly) quiver $Q$ with gauge group $G = \prod_{v} G_v$, the Cremonesi--Hanany--Zaffaroni monopole formula (*JHEP* **01** (2014) 005) expresses the Coulomb branch Hilbert series as a sum over dominant magnetic fluxes $\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G$:

$$
\mathrm{HS}_{\mathcal{M}_C(Q)}(t, \vec{z}) = \sum_{\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G} \vec{z}^{\,\vec{J}(\vec{m})}\, t^{\Delta(\vec{m})} \prod_{v} P_{G_v}(t; \vec{m}_v), \tag{2}
$$

where $\vec{J}(\vec{m})$ denotes the topological charges under the abelian factors of $G$. The conformal dimension $\Delta(\vec{m})$ is the difference between the one-loop contribution of the full $\mathcal{N}=4$ hypermultiplets $H_i$ ($i = 1, \dots, n$) in gauge representations $\mathcal{R}_i$ (with prefactor $1/4$ for a half-hypermultiplet in a pseudo-real representation) and the vector-multiplet root contribution, namely

$$
\Delta(\vec{m}) = \frac{1}{2} \sum_{i=1}^n \sum_{\rho_i \in \mathcal{R}_i} |\rho_i(\vec{m})| - \sum_{v} \sum_{\alpha \in \Phi^+(G_v)} |\alpha(\vec{m}_v)|. \tag{3}
$$

Each classical dressing factor $P_{G_v}(t; \vec{m}_v)$ counts the Casimir invariants of the residual gauge subgroup $H_{\vec{m}_v} \subset G_v$ left unbroken by the semi-simple GNO flux $\vec{m}_v$ and takes the form

$$
P_{G_v}(t; \vec{m}_v) = \prod_{k=1}^{\mathrm{rk}(H_{\vec{m}_v})} \frac{1}{1 - t^{d_k(H_{\vec{m}_v})}}, \tag{4}
$$

where $d_k(H_{\vec{m}_v})$ are the degrees of the fundamental Casimir invariants of $H_{\vec{m}_v}$ (for example, $d_k = 1, 2, \dots, n_i$ for each block $\mathrm{U}(n_i)$ in the stabilizer $\prod_i \mathrm{U}(n_i) \subset \mathrm{U}(N_v)$ of a partition of $\vec{m}_v$).

---

## 3. The Higgs Branch Molien--Weyl Formula

On a Lagrangian quiver $Q$, the hypermultiplet scalars $(Q_e, \tilde{Q}_e)$ satisfy the complex moment-map (F-term) equations $\mu_{\mathbb{C}}(\vec{Q}, \vec{\tilde{Q}}) = 0$ taking values in the complexified dual algebra $\mathfrak{g}_{\mathbb{C}}^*$. The Higgs branch Hilbert series is given by the Molien--Weyl contour integral over the maximal torus $T_G \subset G$:

$$
\mathrm{HS}_{\mathcal{M}_H(Q)}(t, \vec{x}) = \oint_{|w_a|=1} d\mu_{\text{Haar}}(\vec{w})\; \mathrm{PE}\!\left[ t^{1/2}\,\chi_{\mathcal{R}_{\text{half}}}(\vec{w}, \vec{x}) - t\,\chi_{\text{adj}(G)}(\vec{w}) \right], \tag{5}
$$

where $d\mu_{\text{Haar}}(\vec{w})$ is the Weyl-reduced Haar measure on $T_G$ given by

$$
\oint_{|w_a|=1} d\mu_{\text{Haar}}(\vec{w}) = \frac{1}{|\mathcal{W}_G|} \prod_{a=1}^{\mathrm{rk}(G)} \oint_{|w_a|=1} \frac{dw_a}{2\pi i w_a} \prod_{\alpha \in \Phi(G)} \left(1 - \vec{w}^{\,\alpha}\right), \tag{6}
$$

and $\mathrm{PE}[f(t, \vec{w}, \vec{x})] = \exp\!\left(\sum_{k=1}^\infty \frac{1}{k} f(t^k, \vec{w}^k, \vec{x}^k)\right)$ is the plethystic exponential. When the gauge group is Higgsed in full at a generic point of $\mathcal{M}_H(Q)$, the quaternionic dimension is given by

$$
\dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V + n_{\text{decouple}} + h_{\text{free}} = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{R}_{\text{half}} - \dim(G) + n_{\text{decouple}} + h_{\text{free}}, \tag{7}
$$

where:

- $\mathcal{R}_{\text{half}}$ is the total pseudo-real representation of all chiral half-hypermultiplets, so $n_H = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{R}_{\text{half}}$ sums: (i) $w_{uv} N_u N_v$ for each bifundamental edge $(u, v)$ with at least one unitary/complex endpoint (where $\mathcal{R}_{\text{half}} \supset \mathbb{C}^{w_{uv}} \otimes (\mathbf{N}_u \otimes \overline{\mathbf{N}}_v \oplus \overline{\mathbf{N}}_u \otimes \mathbf{N}_v)$) and $\frac{1}{2} w_{uv} N_u N_v$ when both endpoints belong to real or pseudo-real algebras $\{\mathfrak{so}, \mathfrak{usp}, \mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_7, \mathfrak{e}_8\}$; (ii) $m(\dim_{\mathbb{C}}(\rho_v) - \delta_{\text{traceless}})$ for each single-node tensor self-loop on node $v$; and (iii) $m_e \prod_a \dim_{\mathbb{C}}(\rho_{v_a})$ (or $\frac{1}{2}$ thereof for `matter="half"`) for each multi-node hyperedge $e$.
- $n_V = \dim(G) = \sum_{v \in V_{\text{gauge}}} \dim(\mathfrak{g}_v)$ is the total gauge dimension ($N_v^2$ for $\mathfrak{u}(N_v)$, $N_v^2 - 1$ for $\mathfrak{su}(N_v)$, $N_v(N_v - 1)/2$ for $\mathfrak{so}(N_v)$, $r_v(2r_v + 1)$ for $\mathfrak{usp}(2r_v)$, and $14, 52, 78, 133, 248$ for $\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8$).
- $n_{\text{decouple}} \in \mathbb{Z}_{\ge 0}$ counts the connected gauge components of $Q$ that are unframed, have unitary algebra $\mathfrak{u}(N_v)$ on every gauge node, and admit a cycle-consistent diagonal subgroup $\mathrm{U}(1)$ acting with zero charge on all incident matter fields, while $h_{\text{free}} = \text{\texttt{q.free\_hypers}} \ge 0$ counts decoupled gauge-neutral free hypermultiplets. If $\dim_{\mathbb{C}}\mathcal{R}_{\text{half}}$ is odd ($n_H \notin \mathbb{Z}$), `dim_hb` raises a `ValueError`; if $n_H - n_V + n_{\text{decouple}} < 0$ (incomplete Higgsing), if a non-decoupled rank-$1$ abelian gauge node ($\mathrm{U}(1), \mathrm{SO}(2), \mathrm{O}(2)$) couples to zero charged hypermultiplets, or if a non-simply-laced edge attaches charge $|q| \neq 1$ to a non-abelian node, `dim_hb` emits an `MqtoolsWarning` and returns `None`.

---

## 4. Discrete Gauging and Quiver Wreathing on the Coulomb and Higgs Branches

Gauging a finite symmetry group $\Gamma$ of a $3\text{d}\ \mathcal{N}=4$ quiver gauge theory $Q$ modifies the global structure of its gauge group without altering the local Lie algebra $\mathfrak{g} = \bigoplus_{v \in V_{\text{gauge}}} \mathfrak{g}_v$, so that both the Coulomb and Higgs branches are quotiented by the induced $\Gamma$-action (`arXiv:1706.03781`, `arXiv:1804.01108`, `arXiv:1807.03221`, `arXiv:1903.06662`, `arXiv:2005.05273`, `arXiv:2507.13434`). `mqtools` implements five interoperable discrete gauging mechanisms:

### 4.1 Charge-Oriented Quiver Automorphisms and Closed Subgroup Lattices

To discover the diagram automorphism group $\mathrm{Aut}(Q)$, `get_symmetries` (exposed as `q.symmetries`) converts $Q$ into an auxiliary charge-oriented directed graph via `_to_directed_charge_graph`. Each vertex $v$ carries the attribute tuple $(\mathfrak{g}_v, N_v, \mathrm{rk}(\mathfrak{g}_v), \text{global\_form}_v, \text{is\_flavor}_v)$ together with any single-node tensor or determinant self-loop matter (`@adj`, `@asym`, `@sym`, `@det`), while each edge encodes the sorted multi-channel charge data $(w_{uv}, q_u, q_v)$ and each $p$-node hyperedge ($p \ge 3$) is represented by a dedicated hub vertex `("__hyperedge__", i)` linked to its incident legs by charge-labeled directed arcs. Running the VF2 `DiGraphMatcher` over this auxiliary graph returns all valid node permutations $\gamma \in \mathrm{Aut}(Q)$ in disjoint cycle notation inside a `SymmetryGroup` container (classifying `.name` into `"1"`, `"Z2"`, `"Z3"`, `"Z4"`, `"Z2 x Z2"`, `"S3"`, `"D4"`, `"A4"`, `"S4"`, etc., along with `.fixed_nodes` and `.legs`).

From $\mathrm{Aut}(Q)$, `find_all_subgroups` (`q.subgroups` / `q.get_subgroups()`) enumerates the complete lattice of closed subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$ as a `SubgroupList`. Because isomorphic subgroups $\Gamma_1 \cong \Gamma_2$ in distinct conjugacy classes of $\mathrm{Aut}(Q)$ act with different cycle structures on the quiver legs and produce inequivalent wreathed moduli spaces (`arXiv:2005.05273`), `_resolve_wreathing_group` distinguishes them via semantic identifiers:

- **Order 2**: `"S2"` (or `"single_transposition"`, a single $2$-cycle swapping two legs) vs. `"double_transposition"` (product of two disjoint $2$-cycles) vs. `"stem_reflection"` / `"triple_transposition"`.
- **Order 4**: `"Z4"` ($4$-cycle) vs. `"normal_klein"` ($\mathbb{Z}_2 \times \mathbb{Z}_2 \triangleleft S_4$ generated by double transpositions) vs. `"non_normal_klein"` ($\mathbb{Z}_2 \times \mathbb{Z}_2$ generated by two disjoint single transpositions).

User-defined subgroups can also be constructed from cycle tuples or permutation dictionaries via `generate_subgroup(generators, nodes=q)`.

### 4.2 Wreathed Coulomb Branch Monopole Formula

Gauging a diagram automorphism subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ promotes the continuous gauge group $G = \prod_{v \in V_{\text{gauge}}} G_v$ to the wreath product $G_\Gamma = G \rtimes \Gamma$. In `hilbert_series_coulomb_branch_wreathed` (`q.wreathed_hs(subgroup, branch="coulomb")`), `_average_twisted_hs` and `_evaluate_hs_twisted_element` average the $\gamma$-twisted monopole sums over every $\gamma \in \Gamma$ via

$$
\mathrm{HS}_{\mathcal{M}_C(Q \rtimes \Gamma)}(t, \vec{z}_\Gamma) = \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma} \sum_{\vec{m} \in (\Lambda_w^\vee)^\gamma / \mathcal{W}_G^\gamma} \vec{z}_\Gamma^{\,\vec{J}(\vec{m})}\, t^{\Delta(\vec{m})} \prod_{c \in \mathcal{C}_{\text{gauge}}(\gamma)} P_{G_c}^{(\gamma)}(t; \vec{m}_c), \tag{8a}
$$

where $\mathcal{C}_{\text{gauge}}(\gamma)$ partitions $V_{\text{gauge}}$ into disjoint cycles $c = (u_0\,\gamma(u_0)\,\dots\,\gamma^{|c|-1}(u_0))$ of length $|c|$. In the $\gamma$-twisted sector, magnetic fluxes are restricted to the fixed-point sublattice $(\Lambda_w^\vee)^\gamma / \mathcal{W}_G^\gamma$, enforcing $\vec{m}_u = \vec{m}_c \in \Lambda_w^\vee(G_{u_0})/\mathcal{W}_{G_{u_0}}$ for all $u \in c$ and collapsing the summation graph to a quotient `cycle_graph`. Under cyclic permutation of the $|c|$ copies of the stabilizer $H_{\vec{m}_c} \subset G_{u_0}$, the Pólya trace substitutes $t \mapsto t^{|c|}$ in the classical Casimir factor of cycle $c$ according to

$$
P_{G_c}^{(\gamma)}(t; \vec{m}_c) = (-1)^{w_{\text{cut}}(c)\sum_{a=1}^{\mathrm{rk}(G_{u_0})} m_{c,a}}\, P_{G_{u_0}}\!\bigl(t^{|c|}; \vec{m}_c\bigr), \qquad w_{\text{cut}}(c) = \sum_{\substack{\{u,v\} \subset c \\ \gamma(u)=v,\,\gamma(v)=u}} w_{uv}\,|q_u|, \tag{8b}
$$

where $(-1)^{w_{\text{cut}}(c)\sum_a m_{c,a}}$ accounts for the odd parity of hypermultiplet modes swapped when a $2$-cycle transposition relates two adjacent gauge nodes $\{u, v\} \subset c$. On the quotient `cycle_graph`, `_average_twisted_hs` groups $\Gamma$ into stabilizer-verified $\Gamma$-conjugacy classes before `_evaluate_hs_twisted_element` decomposes radiating branch $\gamma$-orbits at articulation cycles and invokes the Numba DP and DFS kernels. When `refined=True`, topological fugacities are folded along global $\Gamma$-orbits $O \in V_{\text{gauge}}/\Gamma$ ($z_u \mapsto z_{\min(O)}$), folding the emergent Coulomb global symmetry algebra $\mathfrak{g}_F \to \mathfrak{g}_F^\Gamma$. If a user-specified `decoupling_node` on an unframed unitary quiver lies in a non-trivial cycle ($|c| > 1$) under any $\gamma \in \Gamma$, `mqtools` emits an `MqtoolsWarning` and shifts the overall $\mathfrak{u}(1)$ decoupling constraint to a $\Gamma$-fixed reference cut-vertex $v_{\text{ref}}$ via $z_{O_{\text{ref}}} = \prod_{O \neq O_{\text{ref}}} z_O^{-R_O / R_{O_{\text{ref}}}}$ with $R_O = \sum_{u \in O} N_u$.

### 4.3 Wreathed Higgs Branch Molien--Weyl Formula

On the Higgs branch of a wreathed quiver $(Q, \Gamma)$, Wendt's Weyl integration formula for disconnected compact Lie groups reduces the invariant projection in `hilbert_series_higgs_branch_wreathed` (`q.wreathed_hs(subgroup, branch="higgs")`) to an average of $\gamma$-twisted Molien--Weyl contour integrals (`_average_twisted_hs_higgs` and `_evaluate_hs_higgs_twisted_element`), namely

$$
\mathrm{HS}_{\mathcal{M}_H(Q \rtimes \Gamma)}(t, \vec{x}_\Gamma) = \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma} \oint_{T_{G^\gamma}} d\mu_{\text{Haar}}^{G^\gamma}(\vec{w}) \prod_{c \in \mathcal{C}_{\text{gauge}}(\gamma)} \Delta_{\mathrm{U}(1)}^{(c)}(t)\,\mathrm{PE}\!\left[-t^{|c|}\,\chi_{\text{adj}(G_{u_0})}(\vec{w}_c)\right] \prod_{\mathcal{O} \in E_{\text{matter}}/\langle\gamma\rangle} \mathrm{PE}\!\left[t^{\ell_{\mathcal{O}}/2}\,\chi_{\mathcal{O}}^{(\gamma)}(\vec{w}, \vec{x}_\Gamma)\right]. \tag{8c}
$$

Each gauge vertex cycle $c \in \mathcal{C}_{\text{gauge}}(\gamma)$ of length $k_c = |c|$ collapses $\prod_{u \in c} T_{G_u}$ to the diagonal cycle torus $T_{G_{u_0}}(\vec{w}_c)$ with Pólya-scaled F-term numerator $\mathrm{PE}[-t^{k_c}\chi_{\text{adj}(G_{u_0})}(\vec{w}_c)]$, where $\Delta_{\mathrm{U}(1)}^{(c)}(t) = (1 - t^{k_c})/(1 - t)$ restores the $(k_c - 1)$ relative $\mathfrak{u}(1)$ F-terms whenever the decoupled overall $\mathrm{U}(1)$ sits on a cycle with $k_c > 1$. For each undirected edge orbit $\mathcal{O}$ of length $\ell_{\text{undir}}$ starting from $e_0 = \{u_0, v_0\}$:

1. **Orientation-preserving edge orbits** ($\gamma^{\ell_{\text{undir}}}: (u_0, v_0) \mapsto (u_0, v_0)$): The two half-hypermultiplets form two separate directed orbits of length $\ell_{\mathcal{O}} = \ell_{\text{undir}}$, contributing $\mathrm{PE}[t^{\ell_{\text{undir}}/2}(\chi_{R_u}(\vec{w}_{c_u}^{d_u})\chi_{\bar{R}_v}(\vec{w}_{c_v}^{d_v}) + \text{c.c.})]$ with cycle-holonomy exponents $d_u = \ell_{\text{undir}}/|c_u|$ and $d_v = \ell_{\text{undir}}/|c_v|$.
2. **Endpoint-flipped edge orbits** ($\gamma^{\ell_{\text{undir}}}: (u_0, v_0) \mapsto (v_0, u_0)$ with $c_u = c_v$): The two half-hypermultiplets merge into a single directed orbit of doubled length $\ell_{\mathcal{O}} = 2\ell_{\text{undir}}$, contributing $\mathrm{PE}[t^{\ell_{\text{undir}}}\chi_{R_u}(\vec{w}_{c_u}^{d_u})\chi_{\bar{R}_v}(\vec{w}_{c_u}^{d_u})]$ with $d_u = 2\ell_{\text{undir}}/|c_u|$.
3. **Multi-node hyperedge orbits**: Tracks both the hyperedge orbit length $\ell_h$ and the induced internal leg permutation $\tau_h$ after $\ell_h$ steps, evaluating the Pólya leg-cycle trace over all plethystic powers $m \ge 1$.

Because $(8\text{c})$ is a class function on $\Gamma$ under $\Gamma$-orbit-identified flavor fugacities, `_map_conjugacy_representatives` evaluates only one contour integral per conjugacy class $C \subset \Gamma$. Within each class, `_eliminate_gauge_vars` integrates out $\vec{w}_c$ in greedy order of minimal coupling degree and checks for negative series coefficients from incomplete-Higgsing F-term syzygy over-subtraction (`MqtoolsWarning`).

### 4.4 Charge-Conjugation Gauging ($\mathbb{Z}_2^{\mathcal{C}}$), Orthogonal/Pin Global Forms ($\mathrm{O}^\pm, \mathrm{Pin}^\pm$), Lattice Constraints, and Discrete Molien Integration

Beyond diagram permutations, `mqtools` supports internal discrete gauging and post-evaluation Molien projections (`arXiv:1706.03781`, `arXiv:1903.06662`, `arXiv:2007.04667`):

- **Simultaneous $\mathbb{Z}_2^{\mathcal{C}}$ charge-conjugation gauging (`discrete_gauging`)**: Passing `discrete_gauging={"group": "Z2", "action": "charge_conjugation", "nodes": [...]}` (or a list of $\mathbb{Z}_2$ generators expanded via `_expand_z2_generators`) to `coulomb_hs` averages over untwisted and charge-conjugation-twisted sectors (`_average_over_cc_subsets`), restricting twisted unitary/special-unitary fluxes to self-conjugate configurations $m_{v,a} = -m_{v,N_v+1-a}$ with folded Casimir prefactor $\prod_{j=1}^{f_0}(1 - (-1)^j t^j)^{-1} \prod_c \prod_{j=1}^c (1 - t^{2j})^{-1}$ (`_cc_prefactor_series_2x`).
- **Orthogonal, Spin, and Pin global gauge forms ($\mathrm{SO}(N), \mathrm{Spin}(N), \mathrm{O}^\pm(N), \mathrm{Pin}^\pm(N)$)**: On the Coulomb branch, $\mathrm{Spin}(N)$ and $\mathrm{Pin}^\pm(N)$ restrict magnetic fluxes to the even-sum coroot sublattice $\sum_{a=1}^r m_a \in 2\mathbb{Z}$, while $\mathrm{O}^\pm(N) = \mathrm{SO}(N) \rtimes \mathbb{Z}_2^{\mathcal{C}}$ and $\mathrm{Pin}^\pm(N)$ project residual zero-flux orthogonal Casimirs onto even degrees $2, 4, \dots, 2f_0$ and weight odd magnetic flux sectors ($\sum_a m_a \equiv 1 \pmod 2$) by the discrete theta angle sign $\eta = \pm 1$ ($\theta \in \{0, \pi\}$), including cross-node magnetic parity couplings (`_resolve_ortho_parity_coupling`). On the Higgs branch, `_evaluate_hs_higgs` averages over all $2^{|V_{\mathrm{O/Pin}}|}$ connected ($\mathrm{O}_+$) and disconnected ($\mathrm{O}_-$) component sectors, folding $\mathrm{O}_-(2r)$ Haar measures and characters to $C_{r-1} = \mathrm{USp}(2r-2)$ and evaluating $\mathrm{O}_-(2r+1)$ via parity-graded plethystic splitting (`_pe_with_ortho_sign`).
- **Linear determinant lattice constraints (`lattice_constraints`)**: RREF-reduced linear constraints $\sum_u c_u J_u(\vec{m}_u) = 0$ on Coulomb topological charges (or $\mathrm{U}(1)$ determinant fugacity substitutions on the Higgs branch).
- **Post-evaluation discrete Molien series gauging (`hs.integrate` / `integrate_series`)**: Projects any refined `SeriesResult` onto an isotypic component $\rho$ (`irrep_chi`) of a finite group $\Gamma$ via $\mathrm{HS}^{(\Gamma,\rho)}(t) = \frac{1}{|\Gamma|}\sum_{C \subset \Gamma} |C|\,\overline{\chi_\rho(g_C)}\,\mathrm{HS}(t; g_C \cdot \vec{z})$, with built-in tables for abelian groups $\mathbb{Z}_{n_1} \times \dots \times \mathbb{Z}_{n_k}$, all McKay ADE binary polyhedral subgroups $\Gamma \subset \mathrm{SU}(2)$ (`"Zn"`, `"BDn"`, `"BT"`, `"BO"`, `"BI"` in `"fundamental"` and `"torus"` modes), symmetric and alternating groups (`"Sn"`, `"Altn"`), and custom `conjugacy_classes`.

---

## 5. Symplectic Singularities, Quiver Subtractions, and Hasse Diagrams

Graph-theoretic rank subtractions on a magnetic quiver $Q$ encode two distinct physical and geometric operations that must not be conflated:

1. **Moduli-space stratification and hyperkähler quotients of a fixed theory** (Section 5): moving along symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ or gauging a flavor subgroup $\mathcal{M}_C(Q) \sslash G_F$ at fixed Lagrangian couplings.
2. **Relevant mass and Fayet--Iliopoulos (FI) deformations between distinct SCFTs** (Section 6): deforming the Lagrangian by $\sum_{i \in \mathcal{A}} \zeta_i N_i = 0$ on the magnetic quiver to trigger an RG flow $Q \to Q_{\text{IR}}$ conserving $\Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0$.

By a theorem of Beauville (*Invent. Math.* **139**, 2000, `arXiv:math/9903070`) and Kaledin (*J. Reine Angew. Math.* **600**, 2006, `arXiv:math/0310186`), every conical symplectic singularity $X$---such as $\mathcal{M}_C(Q)$ or $\mathcal{M}_H(Q)$ for a fixed quiver $Q$---decomposes into a finite partially ordered set of smooth symplectic leaves satisfying

$$
X = \bigsqcup_{\mathcal{L} \in \mathcal{P}(X)} \mathcal{L}, \qquad \mathcal{L}_1 \le \mathcal{L}_2 \iff \mathcal{L}_1 \subset \overline{\mathcal{L}}_2. \tag{9}
$$

When $X = \mathcal{M}_C(Q)$ is the magnetic realization of an electric Higgs branch $\mathcal{M}_H(\mathcal{T}_{\text{el}})$, moving down the poset $\mathcal{P}(X)$ corresponds to unforced partial Higgsing along $\mathcal{M}_H(\mathcal{T}_{\text{el}})$ via hypermultiplet scalar vacuum expectation values (VEVs) at fixed couplings. The partial order $\mathcal{P}(X)$ is encoded in a **Hasse diagram** (`arXiv:1908.04245`, `HasseDiagram`, `hasse_diagram`), where each covering relation $\mathcal{L}_1 \lessdot \mathcal{L}_2$ carries an elementary transverse slice $S(\mathcal{L}_1, \mathcal{L}_2)$---either a Kleinian surface singularity $\mathbb{C}^2 / \Gamma_{\mathfrak{g}}$ ($A_n, D_n, E_{6,7,8}$) or a minimal nilpotent orbit closure $a_n, b_n, c_n, d_n, e_{6,7,8}, f_4, g_2$. Moving to a lower leaf reduces $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ while altering $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ in general.

In `mqtools`, moduli-space operations on $\mathcal{M}_C(Q)$ are implemented by two complementary engines:

- **Kraft--Procesi Affine Quiver Subtraction (`QuiverSubtraction`, `subtract_quiver`, `available_subtractions`, `HasseDiagram`)**: Implements the Cabrera--Hanany algorithm (`arXiv:1803.11205`, `arXiv:1908.04245`) on unitary and orthosymplectic magnetic quivers. Given an embedded untwisted affine Dynkin subquiver $\mathfrak{g}^{(1)} \subseteq Q$ whose dual Kac comarks $a_i^\vee$ satisfy $N_i \ge a_i^\vee$ (and $(N_i - a_i^\vee) \equiv 0 \pmod 2$ on orthosymplectic nodes), rank subtraction reduces $N_i \mapsto N_i - a_i^\vee$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = \sum_{i=0}^r a_i^\vee - 1 = h^\vee(\mathfrak{g}) - 1$) and attaches a single rebalancing node $\mathfrak{g}_{\text{reb}} = \mathfrak{u}(1)$ (or $C_1 \cong \mathfrak{usp}(2)$ on orthosymplectic quivers) with edge multiplicities $w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0$ so that every surviving node preserves its pre-subtraction excess $e_i$ (omitting an isolated unframed $\mathfrak{u}(1)$ node when all deficits vanish). Framed unitary quivers are unframed via Crawley--Boevey's $\mathrm{U}(1)$ rule prior to matching, and two-node multi-edge Kleinian slices $A_{k-1} = \mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$) are included when `include_kleinian=True`. Calling `hasse_diagram(q)` iterates this subtraction along solid directed edges, deduplicating daughter quivers via Weisfeiler--Lehman hashes and VF2 graph isomorphism.
    - *Missing features, heuristics, and warnings*: `QuiverSubtraction` implements undecorated rebalancing without node decorations; it does not yet include decorated quiver subtraction (`arXiv:2202.01218`, `arXiv:2209.15016`, needed when identical slices overlap at a junction and generate discrete orbifold quotients or non-normal slices) or the convex-polytope decay and fission algorithm (`arXiv:2312.05304`, `arXiv:2401.08757`). In `HasseDiagram.build`, leaving `include_kleinian=None` auto-enables two-node multi-edge $A_{k-1}$ slices whenever the input unitary quiver is framed or contains integer multi-edges ($w \ge 3$, since $w = 2$ is already covered by $A_1^{(1)}$), while retaining non-simply-laced affine slices whenever non-simply-laced bonds are present, and records `style="both"` whenever a solid KP transition and a dashed quotient jump connect the same `(u, v)` pair. Lastly, `hd.identify_nilpotent_orbit(algebra, check_poset=True)` disambiguates equidimensional orbits via dimension-graded KP closure poset (and $A_r$ slice-label) isomorphism against `NilpotentOrbitCatalog.closure_hasse_diagram`, emitting an `MqtoolsWarning` only when `check_poset=False` or when multiple equidimensional orbits share isomorphic closure posets.
- **Hyperkähler Quotient Quiver Subtractions (`UnitaryQuotientSubtraction`, `ClassicalQuotientSubtraction`, `OrthosymplecticQuotientSubtraction`, `quotient_subtract`, `available_quotients`)**: Gauging a flavor subgroup $G_F$ of the Coulomb branch global symmetry realizes the hyperkähler quotient $\mathcal{M}_C(Q \sslash G_F) = \mathcal{M}_C(Q) \sslash G_F$ of quaternionic dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q) - \dim G_F$ (`arXiv:2308.05853`, `arXiv:2409.15419`, `arXiv:2503.19954`, `arXiv:2603.08774`; drawn as dashed directed edges in `HasseDiagram` when `quotients=...` is passed). Subtracts unitary ($\mathrm{SU}(n)$), classical ($\mathrm{USp}(2n), \mathrm{SO}(m)$), or orthosymplectic ($\mathrm{SU}(2), \mathrm{SU}(3), G_2, \mathrm{SO}(7)$) external leg templates $T_{G_F}$ subject to three diagrammatic rules (`arXiv:2308.05853`):
    1. *External Leg Rule*: $\deg_{\text{gauge}}(v_{\text{leaf}}) = 1$ at the boundary anchor.
    2. *Junction Rule*: $\deg_{\text{gauge}}(v) > 2 \implies \mathrm{rank}(t_v) \le 2$ at any multivalent junction vertex.
    3. *Union Rule*: Multiple valid branch alignments across a junction are bundled into a single `QuiverCollection` representing $\mathcal{M}_C(Q) \sslash G_F = \bigcup_\alpha \mathcal{M}_C(Q_\alpha)$.
    Rebalancing attaches $\mathfrak{u}(1)$ for unitary quotients, attaches $\mathfrak{usp}(2)$ for orthosymplectic quotients, splits the surviving junction $\mathfrak{u}(j) \to \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor)$ for classical $\mathrm{USp}(2n)$ quotients, and folds the non-simply-laced root-length bond from the surviving junction to its live neighbors (reduced by greatest common divisor) for classical $\mathrm{SO}(m)$ quotients.
    - *Heuristics to watch for*: The External Leg and Junction Rules are diagrammatic selection criteria tailored to linear-leg and star-shaped quivers to avoid incomplete Higgsing; `mqtools` does not verify by commutative algebra that the F-term moment map forms a complete intersection. In `ClassicalQuotientSubtraction`, node splitting ($\mathrm{USp}$) and incident non-simply-laced lace folding ($\mathrm{SO}$) act on the surviving junction gauge node whose excess drops after leg subtraction, which assumes that the subtracted leg attaches to the surviving subgraph at a single junction vertex.

---

## 6. Mass and Fayet--Iliopoulos Deformations and RG Flows

In contrast to moduli-space subtractions on a fixed theory, Fayet--Iliopoulos (FI) deformations of a magnetic quiver $Q$ deform the Lagrangian by turning on relevant parameters $\zeta_i$ on an active subset of unitary gauge nodes $\mathcal{A} \subset V_{\text{gauge}}(Q)$ (`arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`). Under 3d mirror symmetry (or in 4d, 5d, and 6d SCFTs whose Higgs branches are modeled by $\mathcal{M}_C(Q)$), magnetic FI parameters are dual to electric mass or Coulomb-branch deformations. The shifted moment-map equations $\mu_i = \zeta_i \mathbf{1}_{N_i}$ admit supersymmetric vacua on the magnetic Higgs branch $\mathcal{M}_H(Q)$ when the FI parameters satisfy the tracelessness condition

$$
\sum_{i \in \mathcal{A}} \zeta_i N_i = 0, \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0. \tag{10}
$$

The resulting hypermultiplet VEVs Higgs part of the magnetic gauge group and trigger an RG flow from $Q$ to a *distinct* infrared SCFT $Q_{\text{IR}}$ with $\dim_{\mathbb{H}}\mathcal{M}_C(Q_{\text{IR}}) \le \dim_{\mathbb{H}}\mathcal{M}_C(Q)$, while conserving the magnetic Higgs branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ (i.e., the electric Coulomb branch rank). An elementary step in `QuiverDeformer` (`deform_quiver`, `available_deformations`) subtracts a template $T$ scaled by an integer multiplicity $m \ge 1$ and rebalances surviving gauge nodes with a $\mathfrak{u}(m)$ gauge node via

$$
N_i' = N_i - m\,t_i, \qquad w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m} \in \mathbb{Z}_{\ge 0}, \qquad \Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0. \tag{11}
$$

Unlike Kraft--Procesi slices, the subtracted template $T$ encoding the hypermultiplet VEVs need not be a balanced affine quiver: in general it is a non-good finite Dynkin quiver ($A_\ell, D_\ell, E_{6,7,8}$) whose endpoint nodes carry negative excess $e_i = -1$. `QuiverDeformer` implements two distinct deformation modes:

- **Explicit Node-Targeted Unitary FI Rules (`deform_fi`, `deform_fi_branches`, `deform_quiver(..., fi_nodes=..., return_all=...)`)**: Accepts either a sequence of $|\mathcal{A}| \ge 2$ unitary gauge node indices or an explicit weighted mapping `{node_idx: zeta_i}` satisfying $\sum_{i \in \mathcal{A}} N_i \zeta_i = 0$ (`arXiv:2008.05577`, `arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`):
    1. *Arbitrary 2-node ranks $(N_u, N_v)$*: Solves the extremal FI-meson problem $\min_{\mathbf{s}} \mathcal{S}(\mathbf{s}) = \sum_i s_i^2 - \sum_{i<j} w_{ij} s_i s_j - \sum_i \ell_i s_i^2$ with $m = \gcd(N_u, N_v)$ and $(s_u, s_v) = (N_u/m, N_v/m)$ (covering equal-rank $(m, m)$ $A_\ell$ chains along all chordless cycle paths, $(m, 2m)$ $D_\ell$ forks, and general $(a_u, a_v)$ $E$-type embeddings such as $(2, 3)$ on $E_8^{(1)} \to A_7^{(1)}$), rebalancing with $\mathfrak{u}(m)$ carrying $\ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s})$ adjoint hypermultiplet loops for $m \ge 2$ or incrementing `q.free_hypers` by $\ell_c(\mathbf{s})$ for $m = 1$.
    2. *3-node balanced $2N_b = N_u + N_w$ ($N_u < N_b < N_w$)*: Two-step subtraction $-N_u A_3$ (freezing the intermediate $\mathfrak{u}(N_u)$ rebalancing node via `freeze_rebalancing=True`) followed by $-(N_b - N_u) D_\ell$ rebalanced with $\mathfrak{u}(N_b - N_u)$.
    3. *3-node additive $N_u + N_v = N_w$*: Two-step sequential chain subtraction $-N_v A_{\ell_1}$ (freezing $\mathfrak{u}(N_v)$) followed by $-N_u A_{\ell_2}$ rebalanced with $\mathfrak{u}(N_u)$.
    4. *4-node trivalent junction $2N_b = N_a + N_c + N_d$*: Three-step $A_3$ cascade through the central junction $b$ with multipliers $m_1 = N_a + N_c - N_b$, $m_2 = N_b - N_a$, and $m_3 = N_b - N_c$, freezing intermediate rebalancing nodes $\mathfrak{u}(m_1)$ and $\mathfrak{u}(m_2)$.
    5. *General $|\mathcal{A}| \ge 4$ partition cascades & weighted `{node: zeta}` flows*: Pairs opposite-sign flux nodes via frozen-rebalancing $A_\ell$ and extremal 2-node steps, retaining all non-isomorphic branches with $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$ (returned as a list when `return_all=True`, or packed into a disjoint union decomposable via `q.connected_components()`).
    Every step enforces $(e_i(Q) - e_i(Q \setminus m T)) \bmod m = 0$, long-root non-simply-laced rebalancing charges $(w, 1, k_i)$, and the $N \ge 2 \to N = 1$ adjoint self-loop excess shift.
- **Combinatorial Scaled-Template Search and RG Flow DAGs (`available_deformations`, `DeformerDiagram`, `deformation_diagram`, `run_bfs_pipeline`)**: When called without `fi_nodes`, `QuiverDeformer` enumerates connected induced subquivers and tests single-step scaled subtractions $m \cdot T$ ($m \ge 1$) over finite Dynkin templates ($A_n, B_n, C_n, D_n, E_{6,7,8}, F_4, G_2$; unit-rank finite templates are also available via `dynkin_quiver(..., unit_ranks=True)` or `unit_ranks="both"`) and---when `include_affine=True` and `fi_only=False`---untwisted affine Dynkin templates ($A_n^{(1)}, \dots, G_2^{(1)}$), rebalancing with $\mathfrak{u}(m)$ and retaining non-`"Bad"` transitions (`allow_bad_quivers=False`, `allow_bad_leaves=False`) that satisfy divisibility and $\Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0$ (`check_hb=True`). `DeformerDiagram` (and the parallel out-of-core worker `run_bfs_pipeline`) iterates this search recursively over connected, `"Good"`, non-scaled-affine daughter quivers to construct the directed acyclic graph of mass and FI RG flows between distinct theories.
    - *Heuristics and diagnostic warnings*:
        1. `available_deformations` and `DeformerDiagram` search only *single-step* scaled template subtractions $m \cdot T$; they do not execute multi-step frozen-rebalancing cascades whose intermediate quivers alter $\dim_{\mathbb{H}}\mathcal{M}_H$ before the final step.
        2. Automated template search (`available_deformations`) rejects non-divisible excess deficits; when calling single-step `apply_subtraction` with an explicit mapping and `strict_divisibility=False`, any non-divisible deficit emits an `MqtoolsWarning` (`"Rebalancing edge weight discrepancy: diff ... is not divisible by multiplier ..."`). Passing a classical group string such as `"SU(2)"` to `deform()` also emits an `MqtoolsWarning` pointing to `quotient()`.
        3. `check_hb=True` evaluates the complete-Higgsing formula `dim_hb` ($n_H - n_V + \delta_{\text{decouple}} + h_{\text{free}}$), which is a fast combinatorial filter rather than an algebraic proof that the deformed moment-map equations admit a full-Higgsing vacuum; when `dim_hb` is evaluated on unframed subquivers with $n_H - n_V < 0$, it returns `None` and emits an `MqtoolsWarning` (muted during automated diagram builds, or by hand via `warn=False` and `mute_warnings()`).
        4. `QuiverDeformer` rebalances only with unitary $\mathfrak{u}(m)$ nodes and does not yet support orthosymplectic FI deformations.
