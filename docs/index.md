# mqtools Documentation Index


## Module: `mqtools.core`

**Required Modules:** None

- **Class** `QuiverNode`:
  - `N`:
- **Class** `Quiver`:
  - `__init__`:
  - `n`:
  - `nodes`:
  - `get_adj_matrix`:
  - `drop_zeros`:


## Module: `mqtools.queue`

**Required Modules:** None

- **Class** `DiskQueue`:
  - `__init__`:
  - `enqueue`:
  - `fetch_batch`:
  - `swap_layers`:
  - `cleanup`:


## Module: `mqtools.utils`

**Required Modules:** None

- **Function** `sort_algebra_labels`:


## Module: `mqtools.nilpotent_orbits.catalog`

**Required Modules:** None

- **Function** `dual_partition`:
- **Class** `NilpotentOrbitCatalog`:
  - `dim_su`:
  - `dim_so`:
  - `dim_usp`:
  - `get_classical_partitions`:
  - `identify_classical`:
  - `get_exceptional_orbits`:
  - `identify_exceptional`:
  - `identify_orbit`:


## Module: `mqtools.hilbert_series.utils.plethystics`

**Required Modules:** None

- **Function** `PE`:
- **Function** `PL`:
- **Function** `PEF`:
- **Function** `PLF`:
- **Function** `plethystic_logarithm_list`:

- **Class** `PolySeries`:
  - `__init__`:
  - `zero`:
  - `from_scalar`:
  - `check_memory`:
  - `prune_eps`:
  - `integrate_vars`:
  - `get_constant_term_series`:
  - `from_sympy`:
- **Function** `fermionic_exponential_list`:
- **Function** `fermionic_logarithm_list`:
- **Function** `plethystic_exponential_list`:


## Module: `mqtools.hilbert_series.algebra.lieart`

**Required Modules:** None

- **Class** `RootSpace`:
  - `__init__`:
  - `get_positive_roots_simple`:
  - `get_positive_roots_dynkin`:
  - `weyl_reflect`:
  - `dominant_weight_system`:
  - `get_orthogonal_simple_roots`:
  - `get_omega_matrix`:
  - `get_orthogonal_positive_roots`:
- **Class** `Representation`:
  - `__init__`:
  - `inner_product`:
  - `reflect_to_dominant`:
  - `weight_multiplicity_dominant`:
  - `generate_full_weight_system`:
  - `generate_orthogonal_weight_system`:
- **Function** `parse_algebra`:
- **Function** `StarProduct`:
- **Function** `FugRoots`:
- **Function** `FugRep`:
- **Function** `TFRep`:
- **Function** `GetAdjointChar`:
- **Function** `MakeItCharacter`:
- **Function** `dim_of`:
- **Function** `rank_of`:
- **Function** `find_lie_algebras_by_dimension`:
- **Function** `FindWeylMapping`:
- **Function** `IdentifyAndMap`:


## Module: `mqtools.physics`

**Required Modules:** `mqtools.core`

- **Function** `compute_excess`:
- **Function** `dim_cb`:
- **Function** `dim_hb`:
- **Function** `validate_excess`:
- **Function** `classify_quiver`:


## Module: `mqtools.plotting`

**Required Modules:** `mqtools.core`

- **Function** `plot_quiver`:


## Module: `mqtools.hilbert_series.utils.utils`

**Required Modules:** `mqtools.hilbert_series.utils.plethystics`

- **Function** `collect_expansion`:
- **Function** `omega_Z2_replace`:
- **Function** `to_latex`:
- **Function** `to_mathematica`:
- **Function** `resume_it`:


## Module: `mqtools.hilbert_series.algebra.characters`

**Required Modules:** `mqtools.hilbert_series.algebra.lieart`

- **Function** `monomial_coefficient`:
- **Function** `char`:
- **Function** `highest_weights_from`:
- **Function** `character_decomposition`:
- **Function** `higgs_bifundamental_character`:
- **Function** `FindWeylMapping`:


## Module: `mqtools.hilbert_series.algebra.general`

**Required Modules:** `mqtools.hilbert_series.algebra.lieart`

- **Function** `positive_roots_un`:
- **Function** `get_weights_un`:
- **Function** `get_weights`:
- **Function** `vector_dim`:
- **Function** `hyper_dim_single`:
- **Function** `hyper_dim_product`:
- **Function** `prefactor_U`:
- **Function** `casimir_degrees`:
- **Function** `recognize_component`:
- **Function** `build_general_casimir_rule`:
- **Function** `prefactor_general`:
- **Function** `prefactor`:


## Module: `mqtools.hilbert_series.algebra.group_theory`

**Required Modules:** `mqtools.hilbert_series.algebra.lieart`

- **Function** `haar_measure`:


## Module: `mqtools.hall_littlewood_series.nilpotent_orbits`

**Required Modules:** `mqtools.hilbert_series.utils.plethystics`, `mqtools.hilbert_series.algebra.lieart`

- **Function** `algebraic_hs_nilpotent_orbit`:


## Module: `mqtools.quiver`

**Required Modules:** `mqtools.core`, `mqtools.physics`, `mqtools.plotting`, `mqtools.analysis`

- **Class** `Quiver`:
  - `__init__`:
  - `validate_excess`:
  - `classify_quiver`:
  - `dimHB`:
  - `dimCB`:
  - `compute_excess`:
  - `compute_connection`:
  - `drop_zeros`:
  - `is_star_shaped`:
  - `get_legs_lengths`:
  - `is_scaled_affine`:
  - `is_E_shaped`:
  - `get_generating_partitions`:
  - `plot`:
  - `get_subgroups`:


## Module: `mqtools.hilbert_series.branches.higgs`

**Required Modules:** `mqtools.hilbert_series.utils.plethystics`, `mqtools.hilbert_series.algebra.lieart`, `mqtools.hilbert_series.algebra.group_theory`

- **Function** `get_su_dynkin`:
- **Class** `ResPoly`:
  - `__init__`:
  - `get_constant_term`:
  - `to_sympy`:
- **Function** `hilbert_series_higgs`:


## Module: `mqtools.deformation.subquiver`

**Required Modules:** `mqtools.quiver`

- **Class** `SubQuiver`:
  - `n`:
  - `get_quiver`:
- **Class** `SubQuiverIterator`:
  - `__init__`:
  - `count`:
  - `to_list`:


## Module: `mqtools.diagrams.base`

**Required Modules:** `mqtools.utils`, `mqtools.quiver`

- **Class** `BaseDiagram`:
  - `__init__`:
  - `build`:
  - `plot`:
  - `get_minimal_theories`:
  - `plot_theory_gallery`:


## Module: `mqtools.hilbert_series.utils.factorization`

**Required Modules:** `mqtools.quiver`

- **Function** `find_cut_vertices`:
- **Function** `decompose_branches`:
- **Function** `group_isomorphic_branches`:


## Module: `mqtools.generation.dynkin`

**Required Modules:** `mqtools.quiver`

- **Class** `AffineDynkinQuivers`:
  - `__init__`:
  - `get_an`:
  - `get_bn`:
  - `get_cn`:
  - `get_dn`:
  - `get_e6`:
  - `get_e7`:
  - `get_e8`:
  - `get_f4`:
  - `get_g2`:
  - `get_templates`:
  - `count`:
  - `to_list`:
- **Class** `DynkinDiagram`:
  - `get_an`:
  - `get_bn`:
  - `get_cn`:
  - `get_dn`:
  - `get_e6`:
  - `get_e7`:
  - `get_e8`:
  - `get_f4`:
  - `get_g2`:
  - `get_templates`:


## Module: `mqtools.generation.t_rho_sigma`

**Required Modules:** `mqtools.quiver`

- **Function** `dual_partition`:
- **Function** `r_o_even`:
- **Function** `r_o_odd`:
- **Function** `r_usp`:
- **Function** `t_su_ranks`:
- **Function** `t_so_even_ranks`:
- **Function** `t_usp_ranks`:
- **Function** `t_so_odd_ranks`:
- **Function** `TSU`:
- **Function** `TSO_even`:
- **Function** `TUSp`:
- **Function** `TSO_odd`:
- **Function** `t_usp_prime_ranks`:
- **Function** `TUSp_prime`:


## Module: `mqtools.hilbert_series.branches.coulomb.utils`

**Required Modules:** `mqtools.core`, `mqtools.quiver`, `mqtools.hilbert_series.utils.factorization`

- **Function** `prefactor`:
- **Function** `delta_contribution`:
- **Function** `generate_fluxes`:
- **Function** `mixing_dim_2x`:
- **Function** `prefactor_series_2x`:
- **Function** `local_monopole_dim_2x`:
- **Function** `estimate_hs_complexity`:
- **Function** `get_best_cut_vertex`:


## Module: `mqtools.analysis`

**Required Modules:** `mqtools.core`, `mqtools.generation.dynkin`

- **Function** `compute_connection`:
- **Function** `find_center_node`:
- **Function** `is_star_shaped`:
- **Function** `get_legs_lengths`:
- **Function** `is_scaled_affine`:
- **Function** `is_e_shaped`:
- **Function** `get_generating_partitions`:
- **Function** `get_symmetries`:
- **Function** `generate_subgroup`:
- **Function** `find_all_subgroups`:


## Module: `mqtools.deformation.base`

**Required Modules:** `mqtools.deformation.subquiver`, `mqtools.utils`, `mqtools.quiver`, `mqtools.generation.dynkin`

- **Class** `BaseDeformer`:
  - `__init__`:


## Module: `mqtools.generation.merging`

**Required Modules:** `mqtools.generation.t_rho_sigma`, `mqtools.quiver`

- **Class** `TRhoSigmaMerger`:
  - `merge`:


## Module: `mqtools.hilbert_series.branches.coulomb.numba_compute`

**Required Modules:** `mqtools.core`, `mqtools.hilbert_series.branches.coulomb.utils`, `mqtools.quiver`

- **Function** `mixing_dim_2x_numba`:
- **Function** `compute_dp_numba_branch`:
- **Function** `compute_dp_numba`:
- **Function** `compute_dfs_numba_branch`:
- **Function** `compute_dfs_numba`:
- **Function** `compute_dfs_parallel_numba`:
- **Function** `compute_dfs_refined_numba`:
- **Function** `compute_dfs_parallel_refined_numba`:
- **Function** `compute_dfs_refined_numba_branch`:
- **Function** `compute_dfs_parallel_refined_numba_branch`:


## Module: `mqtools.deformation.deformer`

**Required Modules:** `mqtools.deformation.subquiver`, `mqtools.quiver`, `mqtools.deformation.base`

- **Class** `QuiverDeformer`:
  - `find_subtractions`:
  - `apply_subtraction`:


## Module: `mqtools.deformation.subtraction`

**Required Modules:** `mqtools.deformation.subquiver`, `mqtools.quiver`, `mqtools.deformation.base`

- **Class** `QuiverSubtraction`:
  - `find_subtractions`:
  - `apply_subtraction`:


## Module: `mqtools.generation.search`

**Required Modules:** `mqtools.generation.merging`, `mqtools.generation.t_rho_sigma`, `mqtools.quiver`

- **Function** `get_partitions`:
- **Class** `StarQuiverDatabase`:
  - `__init__`:
  - `count`:
  - `to_list`:
- **Class** `E8QuiverDatabase`:
  - `__init__`:
- **Class** `E7QuiverDatabase`:
  - `__init__`:


## Module: `mqtools.hilbert_series.branches.coulomb.core`

**Required Modules:** `mqtools.core`, `mqtools.hilbert_series.branches.coulomb.utils`, `mqtools.hilbert_series.branches.coulomb.numba_compute`, `mqtools.quiver`, `mqtools.analysis`

- **Function** `hilbert_series_coulomb`:
- **Function** `hilbert_series_wreathed_coulomb`:


## Module: `mqtools.generation_worker`

**Required Modules:** `mqtools.deformation.deformer`, `mqtools.quiver`

- **Function** `get_quiver_id`:
- **Function** `save_database_graph`:
- **Function** `load_database_graph`:
- **Function** `load_visited_ids`:
- **Function** `process_hb_seeds`:
- **Function** `expand_batch`:


## Module: `mqtools.diagrams.deformer`

**Required Modules:** `mqtools.deformation.deformer`, `mqtools.diagrams.base`

- **Class** `DeformerDiagram`:
  - `build`:
  - `plot`:


## Module: `mqtools.diagrams.hasse`

**Required Modules:** `mqtools.deformation.subtraction`, `mqtools.nilpotent_orbits.catalog`, `mqtools.diagrams.base`

- **Class** `HasseDiagram`:
  - `build`:
  - `plot`:
  - `identify_nilpotent_orbit`:

