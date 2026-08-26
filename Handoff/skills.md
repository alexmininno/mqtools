# Skills & Procedures

**Date:** 2026-08-26

## New Procedural Logic: Wreathed Hilbert Series Debugging
* **Fractional Coefficients & U(1) Gauge Fixing:** When evaluating a Hilbert series under Burnside's Lemma over a permutation group action, the U(1) gauge decoupling node **must** be chosen symmetrically across all group evaluations. Independent dynamic fallback selection per group element (e.g. defaulting to `[0]` vs `[0,4,6]`) will result in evaluating the integrals in differing fugacity bases, causing the final averaged result to fail recombination and leave fractional coefficients. Always compute the optimal cut vertex globally before taking the twisted subgroup average.

## Scripts & Tools
* **Parity Check Script:** We developed a standard script (`wreathed_parity_checks.md`) for verifying topological symmetry preservation. The script iterates through all generated subgroups of `get_symmetries` (tested on `D5` and `E6`), computes the unrefined and refined series, and cross-checks that the evaluated refined series exactly equals the unrefined series baseline.
