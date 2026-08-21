# Skills Document

**Date:** 2026-08-19

## New Tools, Scripts, and Logic Developed
- **Docstring Standards:** Established a comprehensive Google-style docstring format for `mqtools`. All new functions added to `mqtools` should now include clear descriptions, `Args:` sections detailing parameter types and purposes, and `Returns:` sections defining outputs.
- **Module Exports:** Established a pattern of using `__all__` lists in `__init__.py` files to control module-level visibility, which provides a clean API surface for end users trying to use `import mqtools` in Jupyter environments.
- **Package Refactoring:** Abstracted the Hall-Littlewood functionality out of `hilbert_series/` into its own top-level module `hall_littlewood_series/` to isolate logic specific to those polynomials and prevent overloading the standard Coulomb/Higgs branch implementations.
- **Orthosymplectic Quiver Support (2026-08-21):** Established conventions for differentiating internal computational `rank` from physical dimension `N` in gauge algebras (`U`, `SO`, `USp`). Added validation protocols to explicitly catch and throw errors for Witten anomalies (half-integer Higgs branch dimensions) natively at the dimension computation level.
- **Plotting Standardization:** Implemented standardized NetworkX node colorization and shaping based on algebraic structure and node type (gauge vs flavor).
