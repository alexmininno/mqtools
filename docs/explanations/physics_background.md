# 3d $\mathcal{N}=4$ Moduli Spaces & Magnetic Quivers

A three-dimensional $\mathcal{N}=4$ gauge theory with eight real supercharges possesses a vacuum moduli space $\mathcal{M}$ whose R-symmetry group is $\mathrm{SO}(4)_R \cong \mathrm{SU}(2)_H \times \mathrm{SU}(2)_C$. At a generic point where the gauge group $G$ is either completely broken or broken to its maximal torus $U(1)^{\mathrm{rk}(G)}$, the moduli space locally factorizes into two hyperkähler cones:

- The **Higgs branch** $\mathcal{M}_H$, parameterized by the vacuum expectation values of hypermultiplet scalars transforming as doublets under $\mathrm{SU}(2)_H$ and singlets under $\mathrm{SU}(2)_C$. Because the gauge coupling $g_{\text{YM}}$ resides in a background vector multiplet, $\mathcal{M}_H$ receives no quantum corrections and is given exactly by the classical hyperkähler quotient $\mathcal{M}_H = \mu_{\mathbb{C}}^{-1}(0) \sslash G_{\mathbb{C}}$.
- The **Coulomb branch** $\mathcal{M}_C$, parameterized at low energies by the triplet of vector-multiplet scalars $\vec{\Phi}$ and the dual photons $\gamma$ living on the Cartan torus, dressed by non-perturbative 't Hooft monopole operators $V_{\vec{m}}$ labeled by cocharacter fluxes $\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G$.

In the **magnetic quiver** program, complicated classical or quantum Higgs branches of higher-dimensional theories ($4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$, $5\text{d}\ \mathcal{N}=1$ brane webs, $6\text{d}\ \mathcal{N}=(1,0)$ SCFTs) are represented as the $3\text{d}\ \mathcal{N}=4$ Coulomb branch $\mathcal{M}_C(Q)$ of an auxiliary quiver $Q$, or decomposed into a union of such Coulomb branches.

---

## 1. Gaiotto--Witten Node Excess and Balance Classification

For a gauge node $v \in V_{\text{gauge}}(Q)$ with gauge group $G_v$ coupled to $N_{f,v}$ fundamental full hypermultiplets (or $N_{\text{half},v} = 2N_{f,v}$ fundamental half-hypermultiplets for self-dual representations), the **node excess** $e_v$ is defined by

$$
e_v = \begin{cases}
N_{f,v} - 2N_v & \text{for } G_v = \mathrm{U}(N_v), \\
N_{f,v} - 2N_v + 1 & \text{for } G_v = \mathrm{SU}(N_v), \\
N_{f,v} - N_v + 1 & \text{for } G_v = \mathrm{SO}(N_v), \\
N_{f,v} - 2r_v - 1 & \text{for } G_v = \mathrm{USp}(2r_v), \\
N_{f,v} - s(\mathfrak{g}_v) & \text{for exceptional } \mathfrak{g}_v \in \{G_2, F_4, E_6, E_7, E_8\},
\end{cases} \tag{1}
$$

where the exceptional shift constants are $s(G_2) = 4$, $s(F_4) = 3$, $s(E_6) = 4$, $s(E_7) = 3$, and $s(E_8) = 2$. A gauge node with $e_v = 0$ is called **balanced**. When a connected subgraph of unitary gauge nodes is balanced and forms a Dynkin diagram of a simple Lie algebra $\mathfrak{g}_{\text{bal}}$, monopole operators of $\Delta = 1$ with flux supported on those nodes enhance the UV topological symmetry $\mathrm{U}(1)_J^{\mathrm{rk}(\mathfrak{g}_{\text{bal}})}$ to the non-abelian global symmetry $\mathfrak{g}_{\text{bal}}$ in the infrared.

Following Gaiotto and Witten (*Adv. Theor. Math. Phys.* **13**, 2009), a $3\text{d}\ \mathcal{N}=4$ quiver $Q$ is classified by the conformal dimensions $\Delta(\vec{m})$ of its gauge-invariant monopole operators:

1. **Good** ($\Delta(\vec{m}) > 1/2$ for all $\vec{m} \neq \vec{0}$): Every gauge node satisfies $e_v \ge 0$ and no collective center-of-mass monopole hits $\Delta = 1/2$. The infrared theory flows to an interacting SCFT whose Coulomb branch is a conical symplectic singularity with $\mathrm{HS}_{\mathcal{M}_C}(t) = 1 + \mathcal{O}(t)$.
2. **Ugly** ($\min_{\vec{m} \neq \vec{0}} \Delta(\vec{m}) = 1/2$): At least one monopole sits at the unitarity bound $\Delta = 1/2$ and decouples in the infrared as a free twisted hypermultiplet. This occurs either locally (a unitary node with $e_v = -1$ or an orthosymplectic node with $e_v = -1/2$) or collectively (e.g., the center-of-mass translational mode of an unframed affine Dynkin instanton quiver).
3. **Bad** ($\min_{\vec{m} \neq \vec{0}} \Delta(\vec{m}) \le 0$): Monopole operators violate the unitarity bound ($e_v < -1$ on a unitary node or $e_v \le -1$ on an orthosymplectic node). Naive monopole sums diverge due to non-positive powers of $t$.

> **Algorithmic Note (`classify_quiver`)**: In `mqtools`, `classify_quiver(q)` evaluates the local node excesses Eq. (1) together with collective center-of-mass block-monopole probes. For general quivers with higher-rank tensor matter, multi-loops, or non-simply-laced/exceptional gauge nodes (where $s(\mathfrak{g}_v)$ in Eq. (1) is an index convention), $e_v \ge 0$ is a fast necessary heuristic rather than a sufficiency proof that $\Delta(\vec{m}) > 1/2$ for all $\vec{m} \neq \vec{0}$, which requires direct evaluation of the monopole formula Eq. (2).

---

## 2. The Coulomb Branch Monopole Formula

For a good (or ugly) quiver $Q$ with gauge group $G = \prod_{v} G_v$, the Cremonesi--Hanany--Zaffaroni monopole formula (*JHEP* **01** (2014) 005) expresses the Coulomb branch Hilbert series as a sum over dominant magnetic fluxes $\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G$:

$$
\mathrm{HS}_{\mathcal{M}_C(Q)}(t, \vec{z}) = \sum_{\vec{m} \in \Lambda_w^\vee(G) / \mathcal{W}_G} \vec{z}^{\,\vec{J}(\vec{m})}\, t^{\Delta(\vec{m})} \prod_{v} P_{G_v}(t; \vec{m}_v), \tag{2}
$$

where $\vec{J}(\vec{m})$ denotes the topological charges under the abelian factors of $G$. The conformal dimension $\Delta(\vec{m})$ is the difference between the one-loop contribution of the full $\mathcal{N}=4$ hypermultiplets $H_i$ ($i = 1, \dots, n$) in gauge representations $\mathcal{R}_i$ (with prefactor $1/4$ for a half-hypermultiplet in a pseudo-real representation) and the vector-multiplet root contribution:

$$
\Delta(\vec{m}) = \frac{1}{2} \sum_{i=1}^n \sum_{\rho_i \in \mathcal{R}_i} |\rho_i(\vec{m})| - \sum_{v} \sum_{\alpha \in \Phi^+(G_v)} |\alpha(\vec{m}_v)|. \tag{3}
$$

Each classical dressing factor $P_{G_v}(t; \vec{m}_v)$ counts the Casimir invariants of the residual gauge subgroup $H_{\vec{m}_v} \subset G_v$ left unbroken by the semi-simple GNO flux $\vec{m}_v$:

$$
P_{G_v}(t; \vec{m}_v) = \prod_{k=1}^{\mathrm{rk}(H_{\vec{m}_v})} \frac{1}{1 - t^{d_k(H_{\vec{m}_v})}}, \tag{4}
$$

where $d_k(H_{\vec{m}_v})$ are the degrees of the fundamental Casimir invariants of $H_{\vec{m}_v}$ (for example, $d_k = 1, 2, \dots, n_i$ for each block $\mathrm{U}(n_i)$ in the stabilizer $\prod_i \mathrm{U}(n_i) \subset \mathrm{U}(N_v)$ of a partition of $\vec{m}_v$).

---

## 3. The Higgs Branch Molien--Weyl Formula

On a Lagrangian quiver $Q$, the hypermultiplet scalars $(Q_e, \tilde{Q}_e)$ are subject to the complex moment-map (F-term) equations $\mu_{\mathbb{C}}(\vec{Q}, \vec{\tilde{Q}}) = 0$ taking values in the complexified adjoint representation $\mathfrak{g}_{\mathbb{C}}^*$. The Higgs branch Hilbert series is given by the Molien--Weyl contour integral over the maximal torus $T_G \subset G$:

$$
\mathrm{HS}_{\mathcal{M}_H(Q)}(t, \vec{x}) = \oint_{|w_a|=1} d\mu_{\text{Haar}}(\vec{w})\; \mathrm{PE}\!\left[ t^{1/2}\,\chi_{\mathcal{R}_{\text{half}}}(\vec{w}, \vec{x}) - t\,\chi_{\text{adj}(G)}(\vec{w}) \right], \tag{5}
$$

where $d\mu_{\text{Haar}}(\vec{w})$ is the Weyl-reduced Haar measure on $T_G$:

$$
\oint_{|w_a|=1} d\mu_{\text{Haar}}(\vec{w}) = \frac{1}{|\mathcal{W}_G|} \prod_{a=1}^{\mathrm{rk}(G)} \oint_{|w_a|=1} \frac{dw_a}{2\pi i w_a} \prod_{\alpha \in \Phi(G)} \left(1 - \vec{w}^{\,\alpha}\right), \tag{6}
$$

and $\mathrm{PE}[f(t, \vec{w}, \vec{x})] = \exp\!\left(\sum_{k=1}^\infty \frac{1}{k} f(t^k, \vec{w}^k, \vec{x}^k)\right)$ is the plethystic exponential. When the gauge group is completely Higgsed at a generic point of $\mathcal{M}_H(Q)$, the quaternionic dimension coincides with naive vector subtraction:

$$
\dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{R}_{\text{half}} - \dim(G) + \delta_{\text{decouple}}, \tag{7}
$$

where $\delta_{\text{decouple}} = 1$ if an overall decoupled $\mathrm{U}(1)$ gauge factor acts trivially on all matter fields.

---

## 4. Discrete Wreathing by Quiver Automorphisms

When a quiver $Q$ admits a non-trivial graph automorphism group $\mathrm{Aut}(Q)$ that permutes isomorphic gauge nodes while preserving edge multiplicities, one can gauge a discrete subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ to form a **wreathed quiver** $(Q, \Gamma)$ (Bourget, Grimminger, Hanany, Sperling, Zajac, *JHEP* **11** (2020) 092).

Under discrete wreathing, the continuous gauge group $G = \prod_{v} G_v$ is extended to the semidirect product $G_\Gamma = G \rtimes \Gamma$. On both the Coulomb and Higgs branches, the Hilbert series of the wreathed theory is obtained by averaging over the conjugacy classes (or elements) $\sigma \in \Gamma$:

$$
\mathrm{HS}\!\left(\mathcal{M}(Q, \Gamma); t\right) = \frac{1}{|\Gamma|} \sum_{\sigma \in \Gamma} \mathrm{HS}^{(\sigma)}\!\left(\mathcal{M}(Q); t\right), \tag{8}
$$

where the twisted sector contribution $\mathrm{HS}^{(\sigma)}$ restricts the magnetic flux lattice $\Lambda_w^\vee(G)^\sigma$ (on the Coulomb branch) or folds the Weyl integration contour and plethystic trace $\mathrm{Tr}_{\mathcal{R}}(\sigma \cdot g)$ along the cycle orbits of $\sigma$ (on the Higgs branch).

---

## 5. Symplectic Singularities, Quiver Subtractions, and Hasse Diagrams

By a theorem of Beauville (*Invent. Math.* **139**, 2000) and Kaledin (*Geom. Funct. Anal.* **16**, 2006), every conical symplectic singularity $X$ (such as $\mathcal{M}_C(Q)$ or $\mathcal{M}_H(Q)$) decomposes into a finite partially ordered set of smooth symplectic leaves:

$$
X = \bigsqcup_{\mathcal{L} \in \mathcal{P}(X)} \mathcal{L}, \qquad \mathcal{L}_1 \le \mathcal{L}_2 \iff \mathcal{L}_1 \subset \overline{\mathcal{L}}_2. \tag{9}
$$

The partial order $\mathcal{P}(X)$ is encoded in a **Hasse diagram**, where each cover relation $\mathcal{L}_1 \lessdot \mathcal{L}_2$ carries a transverse slice $S(\mathcal{L}_1, \mathcal{L}_2)$ that is an elementary symplectic singularity — typically a Kleinian surface singularity $\mathbb{C}^2 / \Gamma_{\mathfrak{g}}$ ($A_n, D_n, E_{6,7,8}$) or a minimal nilpotent orbit closure $a_n, b_n, c_n, d_n, e_{6,7,8}, f_4, g_2$.

In `mqtools`, this stratification is constructed directly on the quiver graph via three complementary engines:

- **Affine Quiver Subtraction (`QuiverSubtraction` / `HasseDiagram`)**: Implements the Cabrera--Hanany Kraft--Procesi algorithm (`arXiv:1803.11205`) by subtracting minimal affine Dynkin templates $\mathfrak{g}^{(1)}$ from $Q$ and rebalancing the residual junction via a single attached $\mathrm{U}(1)$ (or $\mathrm{USp}(2)$) node. Does not yet include decorated quiver subtraction (`arXiv:1909.00667`) or decay and fission (`arXiv:2312.05304`, `arXiv:2401.08757`).
- **FI Quiver Deformations (`QuiverDeformer` / `DeformerDiagram`)**: Turns on generic Fayet--Iliopoulos parameters $\sum_{i} \zeta_i k_i = 0$ across 2-, 3-, and 4-node unitary alignments (`deform_fi`, `arXiv:2110.02872`, `arXiv:2302.03698`, `arXiv:2411.03425`) or performs a combinatorial subgraph search subtracting scaled finite or affine templates $m \cdot T$ rebalanced with $\mathrm{U}(m)$ and filtered by $\Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0$.
- **Quotient Subtractions (`UnitaryQuotientSubtraction`, `ClassicalQuotientSubtraction`, `OrthosymplecticQuotientSubtraction`)**: Subtracts unitary, classical ($\mathrm{SO}/\mathrm{USp}$), or orthosymplectic external leg templates (`arXiv:2308.05853`, `arXiv:2409.15419`, `arXiv:2503.19954`, `arXiv:2603.08774`) subject to the diagrammatic External Leg Rule and Junction Rule ($\mathrm{rank}(u) \le 2$ at gauge junctions of degree $>2$) to avoid incomplete Higgsing.
