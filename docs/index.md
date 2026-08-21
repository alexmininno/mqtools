# mqtools Documentation Index

## Module: `mqtools.analysis`

- **Function** `compute_connection`: 
- **Function** `find_all_subgroups`: 
- **Function** `find_center_node`: 
- **Function** `generate_subgroup`: 
- **Function** `get_generating_partitions`: 
- **Function** `get_legs_lengths`: 
- **Function** `get_symmetries`: 
- **Function** `is_e_shaped`: 
- **Function** `is_scaled_affine`: 
- **Function** `is_star_shaped`: 
## Module: `mqtools.core`

- **Class** `Quiver`: 
  - `__init__`: 
  - `drop_zeros`: 
  - `get_adj_matrix`: 
- **Class** `QuiverNode`: 
  - `__init__`: 
## Module: `mqtools.deformation`

## Module: `mqtools.deformation.base`

- **Class** `BaseDeformer`: 
  - `__init__`: 
## Module: `mqtools.deformation.deformer`

- **Class** `QuiverDeformer`: 
  - `__init__`: 
  - `apply_subtraction`: 
  - `find_subtractions`: 
## Module: `mqtools.deformation.subquiver`

- **Class** `SubQuiver`: 
  - `__init__`: 
  - `get_quiver`: 
- **Class** `SubQuiverIterator`: 
  - `__init__`: Initialize the iterator.
  - `count`: 
  - `to_list`: 
## Module: `mqtools.deformation.subtraction`

- **Class** `QuiverSubtraction`: 
  - `__init__`: 
  - `apply_subtraction`: 
  - `find_subtractions`: 
## Module: `mqtools.diagrams`

## Module: `mqtools.diagrams.base`

- **Class** `BaseDiagram`: 
  - `__init__`: 
  - `build`: 
  - `get_minimal_theories`: 
  - `plot`: 
  - `plot_theory_gallery`: 
## Module: `mqtools.diagrams.deformer`

- **Class** `DeformerDiagram`: 
  - `__init__`: 
  - `build`: 
  - `get_minimal_theories`: 
  - `plot`: 
  - `plot_theory_gallery`: 
## Module: `mqtools.diagrams.hasse`

- **Class** `HasseDiagram`: 
  - `__init__`: 
  - `build`: 
  - `get_minimal_theories`: 
  - `identify_nilpotent_orbit`: 
  - `plot`: 
  - `plot_theory_gallery`: 
## Module: `mqtools.generation`

## Module: `mqtools.generation.dynkin`

- **Class** `AffineDynkinQuivers`: 
  - `__init__`: 
  - `count`: 
  - `get_an`: 
  - `get_bn`: 
  - `get_cn`: 
  - `get_dn`: 
  - `get_e6`: 
  - `get_e7`: 
  - `get_e8`: 
  - `get_f4`: 
  - `get_g2`: 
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
## Module: `mqtools.generation.merging`

- **Class** `TSUMerger`: 
  - `merge`: 
## Module: `mqtools.generation.search`

- **Class** `E7QuiverDatabase`: 
  - `__init__`: 
  - `count`: Returns the total number of Good quivers in this database.
  - `to_list`: Materializes the database into a list of configurations.
- **Class** `E8QuiverDatabase`: 
  - `__init__`: 
  - `count`: Returns the total number of Good quivers in this database.
  - `to_list`: Materializes the database into a list of configurations.
- **Class** `StarQuiverDatabase`: 
  - `__init__`: 
  - `count`: Returns the total number of Good quivers in this database.
  - `to_list`: Materializes the database into a list of configurations.
- **Function** `get_partitions`: 
## Module: `mqtools.generation.t_rho_sigma`

- **Function** `TSO_even`: 
- **Function** `TSO_odd`: 
- **Function** `TSU`: 
- **Function** `TUSp`: 
- **Function** `TUSp_prime`: 
- **Function** `dual_partition`: 
- **Function** `r_o_even`: 
- **Function** `r_o_odd`: 
- **Function** `r_usp`: 
- **Function** `t_so_even_ranks`: 
- **Function** `t_so_odd_ranks`: 
- **Function** `t_su_ranks`: 
- **Function** `t_usp_prime_ranks`: 
- **Function** `t_usp_ranks`: 
## Module: `mqtools.generation_worker`

- **Function** `expand_batch`: 
- **Function** `get_quiver_id`: Generate a unique ID based on graph structure, ranks, and edge weights.
- **Function** `load_database_graph`: 
- **Function** `load_visited_ids`: 
- **Function** `process_hb_seeds`: 
- **Function** `save_database_graph`: 
## Module: `mqtools.hall_littlewood_series`

## Module: `mqtools.hall_littlewood_series.nilpotent_orbits`

- **Function** `algebraic_hs_nilpotent_orbit`: 
## Module: `mqtools.hilbert_series`

## Module: `mqtools.hilbert_series.algebra`

## Module: `mqtools.hilbert_series.algebra.characters`

- **Function** `FindWeylMapping`: 
- **Function** `char`: 
- **Function** `character_decomposition`: 
- **Function** `higgs_bifundamental_character`: 
- **Function** `highest_weights_from`: 
- **Function** `monomial_coefficient`: 
## Module: `mqtools.hilbert_series.algebra.general`

- **Function** `casimir_degrees`: 
- **Function** `get_weights`: 
- **Function** `get_weights_un`: 
- **Function** `hyper_dim_product`: 
- **Function** `hyper_dim_single`: 
- **Function** `positive_roots_un`: 
- **Function** `prefactor`: 
- **Function** `prefactor_U`: 
- **Function** `prefactor_general`: 
- **Function** `recognize_component`: 
- **Function** `vector_dim`: 
## Module: `mqtools.hilbert_series.algebra.group_theory`

- **Function** `haar_measure`: 
## Module: `mqtools.hilbert_series.algebra.lieart`

- **Class** `Representation`: 
  - `__init__`: 
  - `generate_full_weight_system`: 
  - `generate_orthogonal_weight_system`: 
  - `inner_product`: 
  - `reflect_to_dominant`: 
  - `weight_multiplicity_dominant`: 
- **Class** `RootSpace`: 
  - `__init__`: 
  - `dominant_weight_system`: 
  - `get_omega_matrix`: 
  - `get_orthogonal_positive_roots`: 
  - `get_orthogonal_simple_roots`: 
  - `get_positive_roots_dynkin`: 
  - `get_positive_roots_simple`: 
  - `weyl_reflect`: 
- **Function** `FindWeylMapping`: 
- **Function** `FugRep`: 
- **Function** `FugRoots`: 
- **Function** `GetAdjointChar`: 
- **Function** `IdentifyAndMap`: 
- **Function** `MakeItCharacter`: 
- **Function** `StarProduct`: 
- **Function** `TFRep`: 
- **Function** `dim_of`: 
- **Function** `find_lie_algebras_by_dimension`: 
- **Function** `parse_algebra`: E.g. A2 -> RootSpace("A2")
- **Function** `rank_of`: 
## Module: `mqtools.hilbert_series.branches`

## Module: `mqtools.hilbert_series.branches.coulomb`

- **Function** `delta_contribution`: 
- **Function** `estimate_hs_complexity`: 
- **Function** `generate_fluxes`: 
- **Function** `hilbert_series_coulomb`: 
- **Function** `hilbert_series_wreathed_coulomb`: 
- **Function** `local_monopole_dim_2x`: Legacy local monopole dimension computation.
- **Function** `mixing_dim_2x`: 
- **Function** `prefactor_series_2x`: 
## Module: `mqtools.hilbert_series.branches.higgs`

- **Class** `ResPoly`: 
  - `__init__`: 
  - `get_constant_term`: 
  - `to_sympy`: 
- **Function** `get_su_dynkin`: 
- **Function** `hilbert_series_higgs`: 
## Module: `mqtools.hilbert_series.utils`

## Module: `mqtools.hilbert_series.utils.plethystics`

- **Class** `PolySeries`: 
  - `__init__`: 
  - `check_memory`: Raise MemoryError if actual free RAM is below min_free_gb,
  - `get_constant_term_series`: List of scalar constants (one per ``t^n``) at zero exponent.
  - `integrate_vars`: 
  - `prune_eps`: Drop near-zero coefficients.
- **Function** `PE`: 
- **Function** `PEF`: 
- **Function** `PL`: 
- **Function** `PLF`: 
- **Function** `fermionic_exponential_list`: 
- **Function** `fermionic_logarithm_list`: 
- **Function** `plethystic_exponential_list`: 
- **Function** `plethystic_logarithm_list`: 
## Module: `mqtools.nilpotent_orbits`

## Module: `mqtools.nilpotent_orbits.catalog`

- **Class** `NilpotentOrbitCatalog`: 
  - `dim_so`: Complex dimension of nilpotent orbit for so(N).
  - `dim_su`: Complex dimension of nilpotent orbit for su(N) given partition.
  - `dim_usp`: Complex dimension of nilpotent orbit for usp(2N). n_2 is 2N.
  - `get_classical_partitions`: Generates all integer partitions of n.
  - `get_exceptional_orbits`: 
  - `identify_classical`: 
  - `identify_exceptional`: 
  - `identify_orbit`: 
- **Function** `dual_partition`: 
## Module: `mqtools.node`

## Module: `mqtools.physics`

- **Function** `classify_quiver`: 
- **Function** `compute_excess`: 
- **Function** `dim_cb`: 
- **Function** `dim_hb`: 
- **Function** `validate_excess`: 
## Module: `mqtools.plotting`

- **Function** `plot_quiver`: 
## Module: `mqtools.queue`

- **Class** `DiskQueue`: 
  - `__init__`: 
  - `cleanup`: Remove all temporary queue files.
  - `enqueue`: Add an item to the 'next' layer queue.
  - `fetch_batch`: 
  - `swap_layers`: 
## Module: `mqtools.quiver`

- **Class** `Quiver`: 
  - `__init__`: 
  - `classify_quiver`: 
  - `compute_connection`: 
  - `compute_excess`: 
  - `dimCB`: 
  - `dimHB`: 
  - `drop_zeros`: 
  - `get_adj_matrix`: 
  - `get_generating_partitions`: Recovers the partitions rho that generate the tails (legs).
  - `get_legs_lengths`: Returns a sorted list of the lengths of the legs connected to the central node.
  - `get_subgroups`: 
  - `is_E_shaped`: Checks if the quiver matches the specified E-series leg structure (e.g., 'E6', 'E7', 'E8').
  - `is_scaled_affine`: Checks if the quiver is a non-trivially scaled affine Dynkin diagram.
  - `is_star_shaped`: Checks if the quiver is star-shaped.
  - `plot`: 
  - `validate_excess`: 
## Module: `mqtools.utils`

- **Function** `sort_algebra_labels`: 