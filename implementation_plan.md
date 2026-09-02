# Generate Quiver Tables

This plan details the updates to `scripts/generate_tables.py` to process databases recursively and format the LaTeX tables according to the requested modifications.

## User Review Required

- **Group Output Format:** The user asked for "the representative identity cycle (123), (34) etc.". I assume this means the non-trivial group elements translated to act on the partitions (1 to T) rather than the nodes. Should I list ALL elements of the group, or just the generators? For now, I will list the group name (e.g. $S_3$) and the distinct cycles of the group elements acting on the partitions.
- **Table Columns:** The target table will have columns: `Partitions`, `Wr. Group`, `Wr. Order`, `PL`. The previous `CB`, `HB` and `HS` columns will be removed to save space and match the prompt's instructions.
- **Group Naming:** I will map groups by order and properties to names like $\mathbb{Z}_2$, $S_3$, $D_4$, etc. Let me know if you prefer a different notation (e.g., $Z_2$ vs $\mathbb{Z}_2$).

## Open Questions

1. **Columns:** The instruction states: "Column 4 is not necessary but instead we will only report the Plethystic Logarithm". The original table has 7 columns (Partitions, CB, HB, Wr. Group, Wr. Order, HS, PL). Do you want exactly 4 columns: `Partitions`, `Wr. Group`, `Wr. Order`, `PL`? What about `CB` and `HB`?
2. **Representative cycles:** Do you want *all* elements' cycles listed below the group name, or just a set of *generators*? For instance, for $S_3$, listing all 6 elements might take a lot of space.
3. **Table Width:** You requested the PL to be split to fit `textwidth`. I will use LaTeX `p{...}` column types and the `breqn` package, or manually split the sympy expression string. Do you have a preferred method to wrap the PL column in LaTeX?

## Proposed Changes

### mqtools/scripts/generate_tables.py

#### [MODIFY] `generate_tables.py`
- Modify the script to recursively search `databases_unrefined/` for JSON files of A, C, and D types.
- Add logic to translate node cycles into partition cycles. The script will look at the `partitions` array, determine the number of nodes per tail (partition), and map the given permutation of nodes to a permutation of tails.
- Add a group identification function based on the order, abelian nature, and elements of the permutation group on the tails to assign names like $Z_2, S_3, D_4, D_5, S_4$.
- Update the LaTeX table generation to output sections (`\subsection{A-type}`, etc.) and update the column structure.
- Wrap the PL polynomial to fit `textwidth`. This can be done by parsing the PL string and inserting line breaks, or by using a `p{...}` column type with `\seqsplit` or allowing math breaks. We will likely use the `breqn` package or format the polynomial string with `\newline` after a certain number of terms.

## Verification Plan

### Automated Tests
- Run `python scripts/generate_tables.py databases_unrefined/` and ensure it creates a valid LaTeX document.
- Check that the generated latex compiles or that the columns and group names match expectations.
