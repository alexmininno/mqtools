# mqtools: Magnetic Quiver Tools

[![Interactive Documentation](https://img.shields.io/badge/docs-amininno.com%2Fmqtools-indigo?style=flat&logo=materialformkdocs)](https://amininno.com/mqtools/)

> 💡 **Interactive Documentation**: For full-text search, persistent sidebar navigation, and interactive dark/light display, visit the live documentation portal at **[amininno.com/mqtools](https://amininno.com/mqtools/)**.

`mqtools` is a Python library for constructing, deforming, and computing algebraic invariants of $3\text{d}\ \mathcal{N}=4$ quiver gauge theories and magnetic quivers. Given a framed or unframed quiver graph $Q$, the package evaluates its Coulomb branch $\mathcal{M}_C(Q)$ and Higgs branch $\mathcal{M}_H(Q)$ as hyperkähler cones, computes their unrefined, refined, and discrete-wreathed Hilbert series, decomposes chiral ring generators into irreducible representations of the infrared global symmetry algebra $\mathfrak{g}_F$, and constructs the symplectic leaf stratification via quiver subtraction, Fayet--Iliopoulos deformations, and Hasse diagram algorithms.

Every public class, function, warning, and constant is hoisted to the top-level `mqtools` namespace (`240` public Python symbols spanning `51` classes, comprising `50` domain classes plus `MqtoolsWarning`, `185` functions, and `4` constants: `EXCEPTIONAL_ORBITS`, `MQDB_FORMAT_VERSION`, `MQDB_MAGIC`, and `MQDB_SCHEMA` in `v0.8.0`), allowing interactive notebooks and batch scripts to operate from a single `import mqtools as mq` entry point.

---

## Quick-Start Examples

### 1. $T[\mathrm{SU}(3)]$ Mirror Symmetry & Plethystic Generators

The linear quiver $T[\mathrm{SU}(3)] = [3] - (2) - (1)$ with gauge group $G = \mathrm{U}(1) \times \mathrm{U}(2)$ and flavor framing $G_F = \mathrm{SU}(3)$ is self-mirror in three dimensions: its Coulomb branch $\mathcal{M}_C$ and Higgs branch $\mathcal{M}_H$ are both isomorphic to the closure of the maximal nilpotent orbit $\overline{\mathcal{O}}_{[3]} \subset \mathfrak{sl}_3^*$, of quaternionic dimension $\dim_{\mathbb{H}}\mathcal{M}_C = \dim_{\mathbb{H}}\mathcal{M}_H = 3$.

![T[SU(3)] Quiver](assets/images/tsu3_quiver.png)

```python
import mqtools as mq


q = mq.t_su(3)
hs_cb = mq.hilbert_series_coulomb_branch(q, order=4)
hs_hb = mq.hilbert_series_higgs_branch(q, order=4)
print(q)
print("Coulomb HS:", hs_cb.expr)
print("PL(CB):    ", mq.pl(hs_cb, order=4).expr)
print("Mirror match:", hs_cb == hs_hb)
```

```text
(1) - (2) - [U(3)]
dim_CB = 3 | dim_HB = 3 | balance = Good (excess: {0:0, 1:0})
Coulomb HS: 286*t**4 + 111*t**3 + 35*t**2 + 8*t + 1
PL(CB):     -t**3 - t**2 + 8*t
Mirror match: True
```

The plethystic logarithm $\mathrm{PL}[\mathrm{HS}(t)] = 8t - t^2 - t^3 + \mathcal{O}(t^5)$ identifies the $8$ generators at $\Delta = 1$ transforming in the adjoint representation $\mathbf{8}$ of $\mathfrak{su}_3$, together with the quadratic and cubic Casimir relations $\mathrm{Tr}(M^2) = 0$ and $\mathrm{Tr}(M^3) = 0$ that cut out the nilpotent cone $\mathcal{N}(\mathfrak{sl}_3)$.

### 2. Global Symmetry Identification & Highest Weight Generating Functions

Refining the Coulomb branch Hilbert series of $T[\mathrm{SU}(3)]$ by its topological $\mathrm{U}(1)_J^2$ fugacities $(z_0, z_1)$ allows `identify_algebra` and `to_hwg` to reconstruct the enhanced $\mathfrak{su}_3 = A_2$ symmetry and condense the character expansion into the Highest Weight Generating Function $\mathrm{HWG}(t, m_1, m_2) = \mathrm{PE}[m_1 m_2 t] = (1 - m_1 m_2 t)^{-1}$ up to $\mathcal{O}(t^2)$ (note that on $\overline{\mathcal{O}}_{[3]}$, the exact HWG equals $(1 - m_1 m_2 t)^{-1}$ because symmetric powers $\mathrm{Sym}^k(\mathbf{8})$ project onto $[k, k]$):

```python
import mqtools as mq


q = mq.t_su(3)
hs_ref = q.coulomb_hs(order=2, refined=True)
match = hs_ref.identify_algebra(nodes=q)
print("Global algebra:", match.algebra, "| HWG:", match.to_hwg())
```

```text
Global algebra: A2 | HWG: 1 + m1_1*m1_2*t + (m1_1**2*m1_2**2 + m1_1*m1_2)*t**2
```

### 3. Exceptional Nilpotent Orbit Stratification & Hasse Diagrams

For the untwisted affine $E_6^{(1)}$ quiver, Kraft--Procesi quiver subtraction constructs the two-leaf Hasse diagram of the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{e}_6)$ (Bala--Carter label $A_1$, quaternionic dimension $h^\vee(\mathfrak{e}_6) - 1 = 11$):

```python
import mqtools as mq


q_e6 = mq.affine_dynkin_quiver("E6")
hd = q_e6.hasse_diagram()
orb = hd.identify_nilpotent_orbit("E6")[0]
print(
    "Hasse leaves:",
    len(hd),
    "| Orbit:",
    orb.label,
    "| dim_H:",
    orb.quaternionic_dim,
)
```

```text
Hasse leaves: 2 | Orbit: A1 | dim_H: 11
```

---

## Package Architecture

`mqtools` organizes its computational engines into seven domain layers:

| Domain | Core Abstractions | Mathematical & Physical Scope |
| :--- | :--- | :--- |
| **Core Quivers & Topology** | `Quiver`, `QuiverNode`, `EdgeList`, `SymmetryGroup`, `SubgroupList` | Multigraph representation of unitary, special unitary, orthosymplectic, and exceptional gauge/flavor nodes; Gaiotto--Witten node excess $e_i$; Weisfeiler--Lehman isomorphism hashing; VF2 graph automorphisms and subgroup lattices; Matplotlib and TikZ export. |
| **Hilbert Series & Plethystics** | `SeriesResult`, `hilbert_series`, `pe`, `pl`, `resum_hilbert_series` | Numba-accelerated monopole formula evaluation on $\mathcal{M}_C(Q)$ with cut-vertex tree factorization and flat-slab dynamic programming; Molien--Weyl residue integration on $\mathcal{M}_H(Q)$; plethystic exponential $\mathrm{PE}$, plethystic logarithm $\mathrm{PL}$, and Padé rational resummation. |
| **Gauging & Discrete Wreathing** | `integrate_series`, `haar_measure`, `hilbert_series_coulomb_branch_wreathed`, `hilbert_series_higgs_branch_wreathed` | Weyl character integration with Haar measure factors over classical and exceptional groups; wreathing of $Q$ by arbitrary permutation subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$ on both Coulomb and Higgs branches. |
| **Lie Algebras & Branching** | `RootSpace`, `Representation`, `RepSum`, `BranchingEngine`, `AlgebraMatch`, `KacAutomorphism`, `AffineDiagramHomomorphism` | Cartan matrices, root and weight lattices in Bourbaki and Slansky bases, Freudenthal weight multiplicities, Brauer--Klimyk tensor decompositions, regular and special maximal subalgebra branching rules, twisted affine Kac coordinates, and Carter's Chevalley lift. |
| **Global Forms & Anomalies** | `LieGroupCenter`, `GlobalLieGroup`, `LiftingObstruction`, `center_of`, `lie_group`, `global_forms`, `lifting_obstruction` | Center groups $Z(\widetilde{G})$ via Smith normal form, representation selection rules on $G = \widetilde{G}/Z_{\text{quot}}$, and Stiefel--Whitney discrete 't Hooft anomaly lifting obstructions. |
| **Nilpotent Orbits & $T_\rho^\sigma[G]$** | `NilpotentOrbit`, `nilpotent_orbits`, `t_rho_sigma`, `spaltenstein_dual` | Bala--Carter and partition classifications of nilpotent orbits $\mathcal{O}_\lambda \subset \mathfrak{g}$, Lusztig--Spaltenstein duality, and Hanany--Witten linear and star-shaped $T_\rho^\sigma[G]$ magnetic quivers for Variant (I) (`O+`) and Variant (II) (`SO`) global forms. |
| **Quiver Subtractions & Diagrams** | `QuiverSubtraction`, `QuiverDeformer`, `ClassicalQuotientSubtraction`, `OrthosymplecticQuotientSubtraction`, `HasseDiagram`, `DeformerDiagram`, `DatabaseGraph`, `QuiverDatabase` | Kraft--Procesi affine slice subtractions, Fayet--Iliopoulos (FI) deformations, unitary and orthosymplectic quotient subtractions, Hasse diagram stratification, spine extraction, parallel BFS database generation, and universal `.mqdb` serialization. |

---

## Documentation Roadmap

The documentation follows the Diátaxis structure, separating step-by-step domain guides from formal mathematical explanations and searchable per-symbol API specifications:

1. **Getting Started**
   - [Installation](getting_started/installation.md): Environment setup with `uv` or `pip`, dependency groups, Jupyter kernel registration, and local MkDocs builds.
   - [Configuration & Display](getting_started/configuration.md): Top-level namespace hoisting, positive symbolic variables (`symbols`, `var`), rich Jupyter HTML/LaTeX display, headless Matplotlib controls, and diagnostic warning controls (`MqtoolsWarning`, `mute_warnings`, `set_warnings`).
2. **Explanations**
   - [Lie Algebra & Grading Conventions](explanations/conventions.md): Bourbaki vs. Slansky Dynkin ordering, Cartan matrix conventions, Kac marks vs. dual comarks, and conformal dimension grading (`double_charge=False` vs. `True`).
   - [3d $\mathcal{N}=4$ Moduli Spaces & Magnetic Quivers](explanations/physics_background.md): Hyperkähler cones, Gaiotto--Witten balance classification, the Cremonesi--Hanany--Zaffaroni monopole formula, Molien--Weyl Higgs branch integrals, discrete wreathing, and symplectic singularity stratification.
3. **Guides**
   - [1. Quiver Construction & Manipulation](guides/01_quiver_construction.md): Instantiating `QuiverNode` and `Quiver` objects from the string DSL, node/edge lists, adjacency matrices, and $T_\rho^\sigma[G]$ / Dynkin factories; attaching higher-rank matter and hyperedges; framing, unframing, and TikZ export.
   - [2. Topology, Balance & Automorphisms](guides/02_topology_and_symmetries.md): Evaluating node excesses $e_i$, Good/Ugly/Bad balance classes, quaternionic dimensions $\dim_{\mathbb{H}}\mathcal{M}_C$ and $\dim_{\mathbb{H}}\mathcal{M}_H$, star topology inversion, Weisfeiler--Lehman graph hashes, and automorphism subgroup lattices.
   - [3. Hilbert Series & `SeriesResult` Workflows](guides/03_hilbert_series.md): Evaluating Coulomb and Higgs branch Hilbert series, managing fugacity refinement, `decoupling_node` selection, half-integer charges, and `SeriesResult` algebra and export.
   - [4. Plethystic Calculus & Rational Resummation](guides/04_plethystics.md): Computing bosonic and fermionic Plethystic Exponentials (`pe`, `pef`) and Logarithms (`pl`, `plf`), diagnosing complete vs. non-complete intersections, and reconstructing palindromic rational functions (`resum_hilbert_series`).
   - [5. Monopole Building Blocks & Cut-Vertex Decomposition](guides/05_monopole_building_blocks.md): Inspecting Weyl-ordered GNO flux chambers, local and bifundamental monopole conformal dimensions, residual gauge Casimir prefactors, and cut-vertex branch factorization.
   - [6. Gauging, Haar Measures & Weyl Integration](guides/06_gauging_and_integration.md): Evaluating reduced Weyl Haar measures, continuous flavor node gauging, McKay ADE Kleinian singularities $\mathbb{C}^2/\Gamma$, and symmetric/alternating isotypic projections.
   - [7. Wreathing & Discrete Quotients](guides/07_wreathing.md): Computing discrete-wreathed Coulomb and Higgs branch Hilbert series over automorphism subgroup lattices, outer-automorphism global symmetry folding ($D_4 \to B_3 \to G_2$), and Kleinian quotient singularities.
   - [8. Lie Algebras, Root Systems & Representations](guides/08_lie_algebras_and_reps.md): Constructing `RootSpace` and `Representation` objects, Bourbaki vs. Slansky conventions, Freudenthal weight systems, and Brauer--Klimyk tensor products (`RepSum`).
   - [9. Subalgebras, Branching Rules & Characters](guides/09_branching_rules.md): Borel--de Siebenthal regular and Dynkin special subalgebras, weight projection matrices, $\mathfrak{d}_4$ triality, and multi-stage branching chains.
   - [10. Global Symmetries, Characters & HWGs](guides/10_global_symmetries_and_hwg.md): Automated four-depth global symmetry discovery (`identify_algebra`), `AlgebraMatch` fugacity rewriting, character decompositions, and Highest Weight Generating Functions.
   - [11. Nilpotent Orbits & $T_\rho^\sigma[G]$ Theories](guides/11_nilpotent_orbits.md): Classical and Bala--Carter exceptional nilpotent orbit catalogs, very-even spinor splitting, partition collapse, Spaltenstein duality, and $T_\rho^\sigma[G]$ linear quivers.
   - [12. Quiver Subtractions, FI Deformations & Quotients](guides/12_quiver_subtractions.md): Connected subquiver enumeration, Kraft--Procesi affine slice subtractions, mass/Fayet--Iliopoulos (FI) deformations, and unitary, classical, and orthosymplectic hyperkähler quotient subtractions.
   - [13. Hasse Diagrams, Spines & Visualization](guides/13_hasse_diagrams.md): Coulomb branch Hasse diagram stratification (`HasseDiagram`), mass/FI deformation DAGs (`DeformerDiagram`), maximal spine extraction, and quotient-enriched diagram visualization.
   - [14. Twisted Affine Algebras & Kac Automorphisms](guides/14_twisted_affine_algebras.md): Twisted affine Kac--Moody algebras $\mathfrak{g}^{(\ell)}$, Kac classification of finite-order automorphisms, and Carter's canonical Chevalley lift.
   - [15. Global Lie Groups, Centers & Discrete Anomalies](guides/15_global_lie_groups.md): Universal-cover centers via Smith normal form, global compact forms $G = \widetilde{G}/Z_{\text{quot}}$, representation selection rules, and Stiefel--Whitney lifting obstructions.
   - [16. Exotic Gauge Groups & Generalized Matter](guides/16_exotic_gauge_groups.md): Orthogonal/Pin global gauge forms ($\mathrm{Spin}, \mathrm{O}^\pm, \mathrm{Pin}^\pm$), exceptional gauge groups ($G_2, F_4, E_{6,7,8}$), `@adj/@asym/@sym/@det` matter, signed edges, and hyperedges.
   - [17. Catalogs, Star Mergers & Parallel Pipelines](guides/17_catalogs_and_star_mergers.md): Finite, affine, and quotient template catalogs, star-shaped $T_\rho[\mathrm{SU}(N)]$ mergers, connected multigraph enumeration, Class $\mathcal{S}$ databases, out-of-core disk queues, and parallel BFS deformation pipelines.
   - [18. Parallel Hilbert Series Evaluation & Verification](guides/18_parallel_hilbert_series.md): Multi-threaded (`num_cpus > 1`) Dynamic Programming and Depth-First Search monopole evaluation on full quivers, cut-vertex branches, topological refinement, and discrete wreathing.
   - [19. Universal `.mqdb` Serialization & `QuiverDatabase` Workflows](guides/19_database_io_and_serialization.md): Exporting and importing all `mqtools` object classes in the compressed binary `.mqdb` container, inheriting universal `hs_kwargs` on Coulomb, Higgs, and wreathed branches, and querying/converting `QuiverDatabase` catalogs between `.mqdb`, `.json`, `.csv`, `.pkl`, and `pandas.DataFrame`.
4. **API Reference**
   - [Quiver Facade](reference/quiver.md): Searchable per-method reference and standalone examples for `Quiver` constructors, structural properties, factory classmethods, physical/topological analyzers, Hilbert series evaluators, subtractions/deformations, Hasse diagrams, plotting, and exporters.
   - [SeriesResult Facade](reference/series_result.md): Searchable per-method reference and standalone examples for `SeriesResult` indexing, unrefinement, plethystic calculus, rational resummation, global symmetry discovery, character decomposition, HWG conversion, integration, and export.
   - [Core Quivers, Topology & Export](reference/core.md): Per-symbol signatures and standalone examples for `QuiverNode`, `EdgeList`, `CoreQuiver`, balance/dimension evaluators, topological/automorphism analyzers, Matplotlib/TikZ figures, warning controls, and `.mqdb` / `QuiverDatabase` I/O.
   - [Hilbert Series, Plethystics & Integration](reference/hilbert_series.md): Per-symbol reference and standalone examples for `PolySeries`, `ResPoly`, Coulomb/Higgs/wreathed Hilbert series evaluators, plethystic operators, monopole building blocks, cut-vertex factorization, and Weyl/Molien integration.
   - [Lie Algebras, Representations & Global Groups](reference/lie_algebras.md): Per-symbol reference and standalone examples for `RootSpace`, `Representation`, `RepSum`, `BranchingEngine`, `AlgebraMatch`, `KacAutomorphism`, `AffineDiagramHomomorphism`, `LieGroupCenter`, `GlobalLieGroup`, `LiftingObstruction`, and Lie algebra plotting tools.
   - [Nilpotent Orbits & $T_\rho^\sigma[G]$](reference/nilpotent_orbits.md): Per-symbol reference and standalone examples for `NilpotentOrbit`, `NilpotentOrbitList`, `NilpotentOrbitCatalog`, `EXCEPTIONAL_ORBITS`, partition combinatorics, Spaltenstein duality, and $T_\rho^\sigma[G]$ builders.
   - [Quiver Subtractions, Deformations & Quotients](reference/deformations.md): Per-symbol reference and standalone examples for `SubQuiver`, `SubtractionMatch`, `SubtractionMatchList`, `QuiverSubtraction`, `QuiverDeformer`, `UnitaryQuotientSubtraction`, `ClassicalQuotientSubtraction`, `OrthosymplecticQuotientSubtraction`, and top-level dispatchers.
   - [Hasse & Deformation Diagrams](reference/diagrams.md): Per-symbol reference and standalone examples for `BaseDiagram`, `HasseDiagram`, `DeformerDiagram`, `hasse_diagram`, `deformation_diagram`, `deformer_diagram`, and `interactive_spine_plot`.
   - [Catalogs, Star Mergers & Parallel Pipelines](reference/generation.md): Per-symbol reference and standalone examples for `DynkinDiagram`, `AffineDynkinQuivers`, `QuotientQuivers`, `TRhoSigmaMerger`, `ConnectedQuiverDatabase`, `StarQuiverDatabase`, `E7QuiverDatabase`, `E8QuiverDatabase`, `DiskQueue`, `DatabaseGraph`, and `run_bfs_pipeline`.
   - [LLM API Cheatsheet](llms.txt): Machine-readable listing of all `240` public top-level `mqtools` symbols (`51` classes, comprising `50` domain classes plus `MqtoolsWarning`, `185` functions, and `4` constants: `EXCEPTIONAL_ORBITS`, `MQDB_FORMAT_VERSION`, `MQDB_MAGIC`, and `MQDB_SCHEMA`) together with all public methods and properties of the `50` core domain classes.
