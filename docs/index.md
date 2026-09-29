# mqtools Documentation Index


## Module: `mqtools.core`

**Required Modules:** `mqtools.core`

- **Class** `QuiverNode`:
  - `N`:
- **Class** `Quiver`:
  - `__init__`:
  - `n`:
  - `nodes`:
  - `get_adj_matrix`:
  - `drop_zeros`:


## Module: `mqtools.queue`

**Required Modules:** `mqtools.queue`, `os`, `tempfile`

- **Class** `DiskQueue`:
  - `__init__`:
  - `enqueue`:
  - `fetch_batch`:
  - `swap_layers`:
  - `cleanup`:


## Module: `mqtools.utils`

**Required Modules:** `mqtools.utils`

- **Function** `sort_algebra_labels`:


## Module: `mqtools.nilpotent_orbits.catalog`

**Required Modules:** `mqtools.nilpotent_orbits.catalog`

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

**Required Modules:** `mqtools.hilbert_series.utils.plethystics`, `sympy`

- **Function** `PE`:
- **Function** `PL`:
- **Function** `PEF`:
- **Function** `PLF`:

- **Class** `PolySeries`:
  - `__init__`:
  - `zero`:
  - `from_scalar`:
  - `check_memory`:
  - `prune_eps`:
  - `integrate_vars`:
  - `get_constant_term_series`:
  - `from_sympy`:


## Module: `mqtools.hilbert_series.algebra.lieart`

**Required Modules:** `mqtools.hilbert_series.algebra.lieart`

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
- **Function** `dim_of`:
- **Function** `rank_of`:
- **Function** `find_lie_algebras_by_dimension`:


## Module: `mqtools.hilbert_series.branches.higgs.utils`

**Required Modules:** `mqtools.hilbert_series.branches.higgs.utils`, `sympy`

- **Function** `get_dynkin`:
- **Class** `ResPoly`:
  - `__init__`:
  - `get_constant_term`:
  - `to_sympy`:
  
## Module: `mqtools.physics`

**Required Modules:** `mqtools.physics`, `mqtools.core`

- **Function** `compute_excess`:
- **Function** `dim_cb`:
- **Function** `dim_hb`:
- **Function** `validate_excess`:
- **Function** `classify_quiver`:


## Module: `mqtools.plotting`

**Required Modules:** `mqtools.plotting`, `mqtools.generation.dynkin`, `mqtools.core`, `matplotlib`

- **Function** `plot_quiver`:


## Module: `mqtools.hilbert_series.utils.utils`

**Required Modules:** `mqtools.hilbert_series.utils.utils`, `mqtools.hilbert_series.utils.plethystics`, `sympy`

- **Function** `collect_expansion`:
- **Function** `omega_Z2_replace`:
- **Function** `to_latex`:
- **Function** `to_mathematica`:
- **Function** `resume_it`:


## Module: `mqtools.hilbert_series.algebra.characters`

**Required Modules:** `mqtools.hilbert_series.algebra.characters`, `sympy`

- **Function** `StarProduct`:
- **Function** `FugRoots`:
- **Function** `FugRep`:
- **Function** `TFRep`:
- **Function** `GetAdjointChar`:
- **Function** `MakeItCharacter`:
- **Function** `IdentifyAndMap`:
- **Function** `monomial_coefficient`:
- **Function** `highest_weights_from`:
- **Function** `character_decomposition`:
- **Function** `higgs_bifundamental_character`:
- **Function** `FindWeylMapping`:
- **Function** `haar_measure`:


## Module: `mqtools.quiver`

**Required Modules:** `mqtools.quiver`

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


## Module: `mqtools.hilbert_series.branches.higgs.core`

**Required Modules:** `mqtools.hilbert_series.branches.higgs.core`, `mqtools.core`, `mqtools.quiver`

- **Function** `hilbert_series_higgs`:


## Module: `mqtools.hilbert_series.branches.higgs.evaluation`

**Required Modules:** `mqtools.hilbert_series.utils.plethystics`, `mqtools.hilbert_series.algebra.characters`, `mqtools.hilbert_series.branches.higgs.utils`

- **Function** `_evaluate_hs_higgs`:


## Module: `mqtools.deformation.subquiver`

**Required Modules:** `mqtools.deformation.subquiver`, `mqtools.quiver`, `networkx`

- **Class** `SubQuiver`:
  - `n`:
  - `get_quiver`:
- **Class** `SubQuiverIterator`:
  - `__init__`:
  - `count`:
  - `to_list`:


## Module: `mqtools.diagrams.base`

**Required Modules:** `mqtools.diagrams.base`, `mqtools.quiver`, `mqtools.generation.dynkin`

- **Class** `BaseDiagram`:
  - `__init__`:
  - `build`:
  - `plot`:
  - `get_minimal_theories`:
  - `plot_theory_gallery`:


## Module: `mqtools.hilbert_series.utils.factorization`

**Required Modules:** `mqtools.hilbert_series.utils.factorization`, `mqtools.core`, `mqtools.quiver`

- **Function** `find_cut_vertices`:
- **Function** `decompose_branches`:
- **Function** `group_isomorphic_branches`:


## Module: `mqtools.generation.dynkin`

**Required Modules:** `mqtools.generation.dynkin`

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

**Required Modules:** `mqtools.hilbert_series.branches.coulomb.utils`, `mqtools.core`, `mqtools.quiver`, `sympy`

- **Function** `prefactor`:
- **Function** `delta_contribution`:
- **Function** `generate_fluxes`:
- **Function** `mixing_dim_2x`:
- **Function** `prefactor_series_2x`:
- **Function** `local_monopole_dim_2x`:
- **Function** `estimate_hs_complexity`:
- **Function** `get_best_cut_vertex`:


## Module: `mqtools.analysis`

**Required Modules:** `mqtools.analysis`, `mqtools.core`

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

**Required Modules:** `mqtools.deformation.base`, `mqtools.quiver`

- **Class** `BaseDeformer`:
  - `__init__`:


## Module: `mqtools.generation.merging`

**Required Modules:** `mqtools.generation.merging`

- **Class** `TRhoSigmaMerger`:
  - `merge`:


## Module: `mqtools.hilbert_series.branches.coulomb.numba_compute`

**Required Modules:** `mqtools.hilbert_series.branches.coulomb.numba_compute`, `numpy`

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

**Required Modules:** `mqtools.deformation.deformer`, `mqtools.quiver`, `mqtools.core`

- **Class** `QuiverDeformer`:
  - `find_subtractions`:
  - `apply_subtraction`:


## Module: `mqtools.deformation.subtraction`

**Required Modules:** `mqtools.deformation.subtraction`, `mqtools.quiver`, `mqtools.generation.dynkin`

- **Class** `QuiverSubtraction`:
  - `find_subtractions`:
  - `apply_subtraction`:


## Module: `mqtools.generation.search`

**Required Modules:** `mqtools.generation.search`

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

**Required Modules:** `mqtools.hilbert_series.branches.coulomb.core`, `mqtools.core`, `mqtools.quiver`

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

**Required Modules:** `mqtools.diagrams.deformer`, `mqtools.generation.dynkin`

- **Class** `DeformerDiagram`:
  - `build`:
  - `plot`:


## Module: `mqtools.diagrams.hasse`

**Required Modules:** `mqtools.diagrams.hasse`, `mqtools.generation.dynkin`, `mqtools.generation.t_rho_sigma`

- **Class** `HasseDiagram`:
  - `build`:
  - `plot`:
  - `identify_nilpotent_orbit`:

