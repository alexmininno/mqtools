"""Quotient quiver template generators for hyper-Kahler subtractions.

Generates unitary, classical, and orthosymplectic quotient quiver templates
encoding isolated singularity transitions along the Coulomb branch.
"""

import re
from collections.abc import Generator
from pathlib import Path
from typing import Any

from ..core import QuiverNode
from ..physics import dim_hb as _dim_hb
from ..quiver import Quiver
from .dynkin import (
    _format_catalog_html,
    _format_catalog_summary,
    _scale_quiver_ranks,
    _validate_catalog_init_args,
    _validate_positive_k,
)


class QuotientQuivers:
    """Catalog and factory of quotient quiver templates for subtractions.

    These structures encode localized moduli space singularities associated
    with exceptional transitions. They act as subtraction templates against
    physical quivers to enforce Kraft--Procesi rebalancing rules and derive
    degenerate phases.
    """

    def __init__(
        self,
        rank_limit: int | None = None,
        min_hb: int | str | list[str] | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        algebra: str | list[str] | None = None,
        orthosymplectic: bool = False,
        unique: bool = True,
        *,
        rank_algebra: int | None = None,
        k: int = 1,
    ):
        """Initialize a filterable catalog of quotient quiver templates.

        Args:
            rank_limit (int | None, optional): Maximum Cartan rank of classical
                templates when `orthosymplectic=False`. Defaults to `10`.
            min_hb (int | str | list[str] | None, optional): Minimum
                quaternionic Higgs branch dimension filter (or positional
                shorthand for `algebra`). Defaults to `None`.
            max_hb (int | None, optional): Maximum quaternionic Higgs branch
                dimension filter. Defaults to `None`.
            min_cb (int | None, optional): Minimum quaternionic Coulomb branch
                dimension filter. Defaults to `None`.
            max_cb (int | None, optional): Maximum quaternionic Coulomb branch
                dimension filter. Defaults to `None`.
            algebra (str | list[str] | None, optional): Specific families or
                group names to include (e.g. `"A"`, `"USp"`, `"SO"`,
                `["SU(3)", "SO(7)"]`). When `None` and `orthosymplectic=False`,
                includes all four classical families `["A", "C", "D", "B"]`.
                Defaults to `None`.
            orthosymplectic (bool, optional): If `True`, enumerates
                orthosymplectic quotient templates (`SU(2)`, `SU(3)`, `G2`,
                `SO(7)`). Defaults to `False`.
            unique (bool, optional): If `True`, deduplicates isomorphic
                templates within each quotient engine family (`(family,
                wl_hash)`), keeping distinct classical families such as
                `USp(2n)` and `SO(2n+1)` separate even though both use the
                linear chain `U(1)-...-U(2n)`. Defaults to `True`.
            rank_algebra (int | None, optional): Legacy alias for `rank_limit`.
            k (int, optional): Positive integer rank scaling multiplier applied
                to all template nodes. Defaults to `1`.
        """
        (
            self.rank_limit,
            self.min_hb,
            self.max_hb,
            self.min_cb,
            self.max_cb,
            self.algebra,
            self.k,
        ) = _validate_catalog_init_args(
            rank_limit,
            rank_algebra,
            min_hb,
            max_hb,
            min_cb,
            max_cb,
            algebra,
            default_rank=10,
            k=k,
        )
        self.orthosymplectic = bool(orthosymplectic)
        self.unique = bool(unique)

    @property
    def rank_algebra(self) -> int:
        """Compatibility property returning `self.rank_limit`.

        Returns:
            int: Configured maximum Cartan rank (`rank_limit`).
        """
        return self.rank_limit

    @staticmethod
    def get_su_n(n: int) -> Quiver:
        """Constructs the unframed `SU(n)` quotient quiver.

        The quiver forms a one-dimensional chain of `2n-1` nodes with ranks
        `[1, 2, ..., n, ..., 2, 1]`. The connecting edges represent
        bifundamental hypermultiplets carrying unit weight.

        Args:
            n (int): The rank `n` determining the `SU(n)` algebra (`n >= 2`).

        Returns:
            Quiver: The `SU(n)` quotient quiver template.

        Raises:
            TypeError: If `n` is not an integer.
            ValueError: If `n < 2`.
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(
                f"n must be an integer >= 2, got {type(n).__name__}: {n!r}."
            )
        if n < 2:
            raise ValueError("n must be >= 2 for SU(n) quotient quiver")

        # Ranks: 1, 2, ..., n-1, n, n-1, ..., 2, 1
        ranks = list(range(1, n + 1)) + list(range(n - 1, 0, -1))
        nodes = [QuiverNode(rank=r) for r in ranks]

        # Edges form a single line
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_usp_2n(n: int) -> Quiver:
        """Constructs the unframed `USp(2n)` quotient quiver.

        This linear chain comprises `2n` unitary nodes. The node ranks follow
        the sequence `[1, 2, ..., 2n]`. It serves as the subtraction template
        associated with `C_n` singularities in the moduli space.

        Args:
            n (int): The Cartan rank `n` of the `USp(2n)` algebra (`n >= 1`).

        Returns:
            Quiver: The `USp(2n)` quotient quiver template.

        Raises:
            TypeError: If `n` is not an integer.
            ValueError: If `n < 1`.
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(
                f"n must be an integer >= 1, got {type(n).__name__}: {n!r}."
            )
        if n < 1:
            raise ValueError(
                f"n must be >= 1 for USp(2n) quotient quiver, got {n}."
            )
        ranks = list(range(1, 2 * n + 1))
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_so_2n(n: int) -> Quiver:
        """Constructs the unframed `SO(2n)` quotient quiver.

        The topology is a linear chain of `2n-1` unitary nodes. The ranks
        monotonically increase as `[1, 2, ..., 2n-1]`. This template dictates
        the localized subtraction mechanics for `D_n` singularities.

        Args:
            n (int): The Cartan rank `n` of the `SO(2n)` algebra (`n >= 1`).

        Returns:
            Quiver: The `SO(2n)` quotient quiver template.

        Raises:
            TypeError: If `n` is not an integer.
            ValueError: If `n < 1`.
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(
                f"n must be an integer >= 1, got {type(n).__name__}: {n!r}."
            )
        if n < 1:
            raise ValueError(
                f"n must be >= 1 for SO(2n) quotient quiver, got {n}."
            )
        ranks = list(range(1, 2 * n))
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_so_2n_plus_1(n: int) -> Quiver:
        """Constructs the unframed `SO(2n+1)` quotient quiver.

        The structure forms a linear array of `2n` unitary nodes. The rank
        distribution follows `[1, 2, ..., 2n]`. It governs the subtraction
        rules for `B_n` type singularities.

        Args:
            n (int): Integer parameter `n` defining the `SO(2n+1)` algebra
                (`n >= 1`).

        Returns:
            Quiver: The `SO(2n+1)` quotient quiver template.

        Raises:
            TypeError: If `n` is not an integer.
            ValueError: If `n < 1`.
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(
                f"n must be an integer >= 1, got {type(n).__name__}: {n!r}."
            )
        if n < 1:
            raise ValueError(
                f"n must be >= 1 for SO(2n+1) quotient quiver, got {n}."
            )
        ranks = list(range(1, 2 * n + 1))
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_orthosymplectic(group: str) -> Quiver:
        """Constructs orthosymplectic quivers for exceptional subgroups.

        Unlike standard classical quotients, orthosymplectic quivers mandate an
        alternating sequence of `SO` and `USp` gauge nodes. The
        generated structures instantiate the `graph_type="OS"` property,
        enforcing orthosymplectic rebalancing mechanisms during Kraft--Procesi
        transitions. Supported configurations are restricted to `SU(2)`,
        `SU(3)`, `G_2`, and `SO(7)`.

        Args:
            group (str): The identifier string specifying the exceptional
                subgroup (e.g., 'SU(2)', 'G2').

        Returns:
            Quiver: The corresponding orthosymplectic quotient quiver template.

        Raises:
            ValueError: If `group` is not a supported orthosymplectic
                quotient group.
        """
        if group == "SU(2)":
            sequence = [("SO", 1), ("USp", 1), ("SO", 1), ("USp", 1)]
        elif group == "SU(3)":
            sequence = [
                ("SO", 1),
                ("USp", 1),
                ("SO", 2),
                ("USp", 2),
                ("SO", 2),
                ("USp", 1),
            ]
        elif group == "G2":
            sequence = [
                ("SO", 1),
                ("USp", 1),
                ("SO", 2),
                ("USp", 2),
                ("SO", 3),
                ("USp", 3),
                ("SO", 2),
                ("USp", 1),
            ]
        elif group == "SO(7)":
            sequence = [
                ("SO", 1),
                ("USp", 1),
                ("SO", 2),
                ("USp", 2),
                ("SO", 3),
                ("USp", 3),
                ("SO", 4),
                ("USp", 3),
                ("SO", 2),
                ("USp", 1),
            ]
        else:
            raise ValueError(
                f"Orthosymplectic quotient quiver for {group} not supported."
            )

        nodes = [QuiverNode(rank=r, algebra=alg) for alg, r in sequence]
        edges = [(i, i + 1, 1) for i in range(len(nodes) - 1)]
        return Quiver(nodes, edges, graph_type="OS")

    @classmethod
    def get(
        cls,
        algebra: str | tuple[str, int],
        n: int | None = None,
        *,
        orthosymplectic: bool = False,
        k: int = 1,
    ) -> Quiver:
        """Construct a quotient quiver template by Lie algebra or group name.

        Supports both physics group strings (`"SU(3)"`, `"USp(4)"`,
        `"SO(8)"`, `"SO(7)"`, `"SO(2)"`, `"G2"`) and Cartan labels
        (`"A2"`, `"C2"`, `"D4"`, `"B3"`, `"D1"`, or two-argument
        forms like `("A", 2)` and `("C", 2)`). When
        `orthosymplectic=True` (or when `algebra` ends with `"_OS"`),
        returns the alternating orthosymplectic quotient quiver for
        `SU(2)`, `SU(3)`, `G_2`, or `SO(7)`.

        Args:
            algebra (str | tuple[str, int]): Group or Cartan algebra
                identifier, family prefix when `n` is supplied, or
                `(series, rank)` tuple.
            n (int | None, optional): Cartan rank (for `"A"`, `"B"`,
                `"C"`, `"D"`) or group parameter when `algebra` is a family
                prefix. Defaults to `None`.
            orthosymplectic (bool, optional): If `True`, constructs the
                orthosymplectic quotient template (`graph_type="OS"`). Defaults
                to `False`.
            k (int, optional): Multiplicative rank scaling factor applied to all
                template nodes. Defaults to `1`.

        Returns:
            Quiver: The corresponding quotient quiver template.

        Raises:
            ValueError: If the algebra or rank specification is unsupported.
        """
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError(f"Rank scaling factor k must be >= 1, got {k!r}.")
        if isinstance(algebra, tuple):
            if n is not None or len(algebra) != 2:
                raise ValueError(
                    f"Invalid quotient tuple specification: {algebra!r} "
                    f"(n={n!r})."
                )
            algebra, n = algebra[0], algebra[1]
        if not isinstance(algebra, str) or not algebra.strip():
            raise ValueError(
                f"Invalid quotient algebra specification: {algebra!r}."
            )

        clean = algebra.strip()
        if clean.upper().endswith("_OS"):
            clean = clean[:-3].strip()
            orthosymplectic = True

        upper = clean.upper()
        q: Quiver | None = None

        if orthosymplectic:
            if n is not None:
                if upper in ("A", "B", "C", "D", "G"):
                    upper = f"{upper}{n}"
                elif upper in ("SU", "SL"):
                    upper = f"SU({n})"
                elif upper == "SO":
                    upper = f"SO({n})"
                elif upper in ("USP", "SP"):
                    upper = f"USP({2 * n})"
            os_clean = re.sub(r"\s+", "", upper)
            os_map = {
                "SU(2)": "SU(2)",
                "SL(2)": "SU(2)",
                "A1": "SU(2)",
                "A_1": "SU(2)",
                "B1": "SU(2)",
                "B_1": "SU(2)",
                "C1": "SU(2)",
                "C_1": "SU(2)",
                "SO(3)": "SU(2)",
                "USP(2)": "SU(2)",
                "SP(2)": "SU(2)",
                "SU(3)": "SU(3)",
                "SL(3)": "SU(3)",
                "A2": "SU(3)",
                "A_2": "SU(3)",
                "G2": "G2",
                "G_2": "G2",
                "SO(7)": "SO(7)",
                "B3": "SO(7)",
                "B_3": "SO(7)",
            }
            if os_clean not in os_map:
                raise ValueError(
                    f"Orthosymplectic quotient quiver for {algebra!r} is not "
                    "supported. Supported groups: 'SU(2)', 'SU(3)', 'G2', "
                    "'SO(7)'."
                )
            q = cls.get_orthosymplectic(os_map[os_clean])
        else:
            if n is not None:
                if not isinstance(n, int) or isinstance(n, bool) or n < 1:
                    raise ValueError(
                        f"Rank parameter n must be >= 1, got {n!r}."
                    )
                if upper == "A":
                    q = cls.get_su_n(n + 1)
                elif upper in ("SU", "SL", "SU_N"):
                    q = cls.get_su_n(n)
                elif upper in ("C", "USP", "SP", "USP_2N"):
                    q = cls.get_usp_2n(n)
                elif upper in ("D", "SO_EVEN", "SO_2N"):
                    q = cls.get_so_2n(n)
                elif upper in ("B", "SO_ODD", "SO_2N_PLUS_1"):
                    q = cls.get_so_2n_plus_1(n)
                elif upper == "SO":
                    if n < 2:
                        raise ValueError(
                            f"SO(m) quotient requires m >= 2, got m={n}."
                        )
                    q = (
                        cls.get_so_2n(n // 2)
                        if n % 2 == 0
                        else cls.get_so_2n_plus_1((n - 1) // 2)
                    )
                elif upper == "G" and n == 2:
                    q = cls.get_orthosymplectic("G2")
                else:
                    raise ValueError(
                        f"Unsupported quotient algebra family {algebra!r} "
                        f"with n={n}."
                    )
            else:
                compact = re.sub(r"\s+", "", clean)
                m_su = re.match(r"^(?:SU|SL)\((\d+)\)$", compact, re.IGNORECASE)
                m_usp = re.match(
                    r"^(?:USp|Sp)\((\d+)\)$", compact, re.IGNORECASE
                )
                m_so = re.match(r"^SO\((\d+)\)$", compact, re.IGNORECASE)
                m_cartan = re.match(r"^([A-Za-z])_?(\d+)$", compact)

                if m_su:
                    q = cls.get_su_n(int(m_su.group(1)))
                elif m_usp:
                    dim_val = int(m_usp.group(1))
                    if dim_val < 2 or dim_val % 2 != 0:
                        raise ValueError(
                            f"USp(2n) quotient requires positive even 2n, "
                            f"got {algebra!r}."
                        )
                    q = cls.get_usp_2n(dim_val // 2)
                elif m_so:
                    dim_val = int(m_so.group(1))
                    if dim_val < 2:
                        raise ValueError(
                            f"SO(m) quotient requires m >= 2, got {algebra!r}."
                        )
                    q = (
                        cls.get_so_2n(dim_val // 2)
                        if dim_val % 2 == 0
                        else cls.get_so_2n_plus_1((dim_val - 1) // 2)
                    )
                elif m_cartan:
                    fam = m_cartan.group(1).upper()
                    rk = int(m_cartan.group(2))
                    if rk < 1:
                        raise ValueError(
                            f"Cartan rank must be >= 1 in {algebra!r}."
                        )
                    if fam == "A":
                        q = cls.get_su_n(rk + 1)
                    elif fam == "B":
                        q = cls.get_so_2n_plus_1(rk)
                    elif fam == "C":
                        q = cls.get_usp_2n(rk)
                    elif fam == "D":
                        q = cls.get_so_2n(rk)
                    elif fam == "G" and rk == 2:
                        q = cls.get_orthosymplectic("G2")
                    else:
                        raise ValueError(
                            f"Unsupported quotient quiver algebra {algebra!r}."
                        )
                else:
                    raise ValueError(
                        f"Unsupported quotient quiver algebra {algebra!r}."
                    )

        if k > 1:
            for node in q.nodes:
                node.rank *= k
            q.compute_excess()
        return q

    @classmethod
    def get_templates(
        cls,
        rank_limit: int = 10,
        algebra: str | list[str] | None = None,
        orthosymplectic: bool = False,
        *,
        k: int = 1,
    ) -> list[tuple[str, Quiver]]:
        """Return `(name, template_quiver)` pairs up to `rank_limit`.

        Args:
            rank_limit (int, optional): Maximum Cartan rank of classical
                templates when `orthosymplectic=False`. Defaults to `10`.
            algebra (str | list[str] | None, optional): Optional filter for
                specific families or group names. When `None` and
                `orthosymplectic=False`, defaults to unitary `SU(n)`
                quotient templates (`2 <= n <= rank_limit + 1`).
            orthosymplectic (bool, optional): If `True`, returns the
                orthosymplectic quotient templates (`SU(2)`, `SU(3)`, `G2`,
                `SO(7)`). Defaults to `False`.
            k (int, optional): Positive integer rank scaling multiplier applied
                to all template nodes. Defaults to `1`.

        Returns:
            list[tuple[str, Quiver]]: List of `(name, quiver)` pairs.
        """
        eff_k = _validate_positive_k(k)
        if orthosymplectic:
            os_groups = ["SU(2)", "SU(3)", "G2", "SO(7)"]
            if algebra is not None:
                algs = [algebra] if isinstance(algebra, str) else list(algebra)
                allowed = {
                    cls.get(a, orthosymplectic=True).get_wl_hash() for a in algs
                }
                return [
                    (g, _scale_quiver_ranks(cls.get_orthosymplectic(g), eff_k))
                    for g in os_groups
                    if cls.get_orthosymplectic(g).get_wl_hash() in allowed
                ]
            return [
                (g, _scale_quiver_ranks(cls.get_orthosymplectic(g), eff_k))
                for g in os_groups
            ]

        if algebra is None:
            return [
                (
                    f"SU({r + 1})",
                    _scale_quiver_ranks(cls.get_su_n(r + 1), eff_k),
                )
                for r in range(1, rank_limit + 1)
            ]

        algs = [algebra] if isinstance(algebra, str) else list(algebra)
        templates: list[tuple[str, Quiver]] = []
        for a in algs:
            upper = a.strip().upper()
            if upper in ("A", "SU", "SL"):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"SU({r + 1})",
                        _scale_quiver_ranks(cls.get_su_n(r + 1), eff_k),
                    ))
            elif upper in ("C", "USP", "SP"):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"USp({2 * r})",
                        _scale_quiver_ranks(cls.get_usp_2n(r), eff_k),
                    ))
            elif upper in ("D", "SO_EVEN", "SO_2N", "SO(2N)"):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"SO({2 * r})",
                        _scale_quiver_ranks(cls.get_so_2n(r), eff_k),
                    ))
            elif upper in ("B", "SO_ODD", "SO_2N_PLUS_1", "SO(2N+1)"):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"SO({2 * r + 1})",
                        _scale_quiver_ranks(cls.get_so_2n_plus_1(r), eff_k),
                    ))
            elif upper in ("SO", "O"):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"SO({2 * r})",
                        _scale_quiver_ranks(cls.get_so_2n(r), eff_k),
                    ))
                    templates.append((
                        f"SO({2 * r + 1})",
                        _scale_quiver_ranks(cls.get_so_2n_plus_1(r), eff_k),
                    ))
            elif upper in ("G", "G2", "G_2"):
                if rank_limit >= 2 or upper != "G":
                    templates.append((
                        "G2",
                        _scale_quiver_ranks(
                            cls.get_orthosymplectic("G2"), eff_k
                        ),
                    ))
            else:
                templates.append((a.strip(), cls.get(a, k=eff_k)))
        return templates

    def _iter_named(self) -> Generator[tuple[str, Quiver]]:
        """Yield `(name, quiver)` pairs matching all configured filters.

        Yields:
            tuple[str, Quiver]: Quotient template name and `Quiver`.
        """
        eff_alg: str | list[str] | None = self.algebra
        if eff_alg is None and not self.orthosymplectic:
            eff_alg = ["A", "C", "D", "B"]

        raw_items = self.get_templates(
            rank_limit=self.rank_limit,
            algebra=eff_alg,
            orthosymplectic=self.orthosymplectic,
            k=self.k,
        )
        seen_hashes: set[tuple[str, str]] | None = (
            set() if self.unique else None
        )
        need_hb = self.min_hb is not None or self.max_hb is not None
        need_cb = self.min_cb is not None or self.max_cb is not None
        for name, q in raw_items:
            if need_hb:
                hb = _dim_hb(q, warn=False)
                if hb is None:
                    continue
                if self.min_hb is not None and hb < self.min_hb:
                    continue
                if self.max_hb is not None and hb > self.max_hb:
                    continue
            if need_cb:
                cb = int(q.dim_cb)
                if self.min_cb is not None and cb < self.min_cb:
                    continue
                if self.max_cb is not None and cb > self.max_cb:
                    continue
            if seen_hashes is not None:
                fam_key = (
                    "OS"
                    if self.orthosymplectic
                    else Quiver._classify_quotient_token(name)
                )
                h = (fam_key, q.get_wl_hash(include_rebalancing=True))
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
            yield name, q

    def __iter__(self) -> Generator[Quiver]:
        """Yield quotient quiver templates matching all configured filters.

        Yields:
            Quiver: Quotient template `Quiver`.
        """
        for _, q in self._iter_named():
            yield q

    def items(self) -> list[tuple[str, Quiver]]:
        """Materialize `(name, quiver)` pairs matching all configured filters.

        Returns:
            list[tuple[str, Quiver]]: List of `(template_name, quiver)` pairs.
        """
        return list(self._iter_named())

    @property
    def names(self) -> list[str]:
        """Return template names of all matching quotient quivers.

        Returns:
            list[str]: Ordered list of template names (e.g. `"SU(3)"`).
        """
        return [name for name, _ in self._iter_named()]

    def count(self) -> int:
        """Count the number of quotient quivers matching all filters.

        Returns:
            int: Number of matching quotient quiver templates.
        """
        return sum(1 for _ in self)

    def to_list(self) -> list[Quiver]:
        """Materialize the quotient quiver catalog into a list.

        Returns:
            list[Quiver]: List of matching quotient `Quiver` templates.
        """
        return list(self)

    def __len__(self) -> int:
        """Return the number of quotient quivers in the catalog.

        Returns:
            int: Number of matching quotient quiver templates.
        """
        return self.count()

    def __getitem__(self, index: int | slice | str) -> Quiver | list[Quiver]:
        """Index, slice, or look up by algebra name in the quotient catalog.

        Args:
            index (int | slice | str): Integer position, slice object, or
                group/Cartan identifier (e.g. `"SU(4)"`, `"A3"`, `"USp(4)"`).

        Returns:
            Quiver | list[Quiver]: Indexed `Quiver` or sliced list of `Quiver`
                instances.

        Raises:
            KeyError: If a string key does not match any quiver in the catalog.
        """
        if isinstance(index, str):
            entries = self.items()
            by_name = dict(entries)
            key = index.strip()
            if key in by_name:
                return by_name[key]
            try:
                target_h = self.get(
                    key, orthosymplectic=self.orthosymplectic, k=self.k
                ).get_wl_hash(include_rebalancing=True)
                for _, q in entries:
                    if q.get_wl_hash(include_rebalancing=True) == target_h:
                        return q
            except ValueError:
                # Unparseable quotient token falls through to KeyError below
                target_h = None
            raise KeyError(
                f"Template {index!r} not found in filtered "
                f"QuotientQuivers catalog."
            )
        return self.to_list()[index]

    def summary(self, max_rows: int | None = None) -> str:
        """Return a tabular plain-text summary of matching quotient quivers.

        Args:
            max_rows (int | None, optional): Maximum rows displayed before
                truncation (`None` displays all rows). Defaults to `None`.

        Returns:
            str: Formatted ASCII table of catalog entries.
        """
        return _format_catalog_summary(repr(self), self.items(), max_rows)

    def save(
        self, path: str | Path, format: str | None = None, **kwargs: Any
    ) -> Path:
        """Save this `QuotientQuivers` descriptor to disk.

        Args:
            path (str | Path): Destination filesystem path (`.mqdb`, `.json`,
                or `.pkl`).
            format (str | None, optional): Explicit serialization format
                override. Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from ..io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)

    def _repr_html_(self) -> str:
        """Return an HTML table summary for Jupyter notebook display.

        Returns:
            str: HTML table string.
        """
        return _format_catalog_html(repr(self), self.items())

    def __repr__(self) -> str:
        """Return a concise summary string of the catalog configuration.

        Returns:
            str: String representation of `QuotientQuivers`.
        """
        k_str = f", k={self.k}" if self.k != 1 else ""
        return (
            f"QuotientQuivers(rank_limit={self.rank_limit}, "
            f"algebra={self.algebra!r}, "
            f"orthosymplectic={self.orthosymplectic}, "
            f"unique={self.unique}{k_str})"
        )


def quotient_quiver(
    algebra: str | tuple[str, int],
    n: int | None = None,
    *,
    orthosymplectic: bool = False,
    k: int = 1,
) -> Quiver:
    """Construct a quotient quiver template by Lie algebra or group name.

    Convenience wrapper around `QuotientQuivers.get`.

    Args:
        algebra (str | tuple[str, int]): Group or Cartan algebra identifier
            (e.g. `"SU(3)"`, `"USp(4)"`, `"SO(7)"`, `"A2"`, `"C2"`), family
            prefix when `n` is supplied, or `(series, rank)` tuple.
        n (int | None, optional): Cartan rank or group parameter when `algebra`
            is a family prefix. Defaults to `None`.
        orthosymplectic (bool, optional): If `True`, constructs the
            orthosymplectic quotient template (`graph_type="OS"`). Defaults to
            `False`.
        k (int, optional): Multiplicative rank scaling factor applied to all
            template nodes. Defaults to `1`.

    Returns:
        Quiver: The constructed quotient quiver template.
    """
    return QuotientQuivers.get(
        algebra, n=n, orthosymplectic=orthosymplectic, k=k
    )


def quotient_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    orthosymplectic: bool = False,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
) -> QuotientQuivers:
    """Create a filterable, sliceable catalog of quotient quiver templates.

    Args:
        rank_limit (int | None, optional): Maximum Cartan rank of classical
            templates when `orthosymplectic=False`. Defaults to `10`.
        min_hb (int | str | list[str] | None, optional): Minimum quaternionic
            Higgs branch dimension filter (or positional shorthand for
            `algebra`). Defaults to `None`.
        max_hb (int | None, optional): Maximum quaternionic Higgs branch
            dimension filter. Defaults to `None`.
        min_cb (int | None, optional): Minimum quaternionic Coulomb branch
            dimension filter. Defaults to `None`.
        max_cb (int | None, optional): Maximum quaternionic Coulomb branch
            dimension filter. Defaults to `None`.
        algebra (str | list[str] | None, optional): Specific families or group
            names to include. Defaults to `None`.
        orthosymplectic (bool, optional): If `True`, enumerates
            orthosymplectic quotient templates (`SU(2)`, `SU(3)`, `G2`,
            `SO(7)`). Defaults to `False`.
        unique (bool, optional): If `True`, deduplicates isomorphic templates
            within each quotient engine family (`(family, wl_hash)`), keeping
            distinct classical families such as `USp(2n)` and `SO(2n+1)`
            separate. Defaults to `True`.
        rank_algebra (int | None, optional): Legacy alias for `rank_limit`.
        k (int, optional): Positive integer rank scaling multiplier applied to
            all template nodes. Defaults to `1`.

    Returns:
        QuotientQuivers: Iterable and sliceable catalog of quotient quivers.
    """
    return QuotientQuivers(
        rank_limit=rank_limit,
        min_hb=min_hb,
        max_hb=max_hb,
        min_cb=min_cb,
        max_cb=max_cb,
        algebra=algebra,
        orthosymplectic=orthosymplectic,
        unique=unique,
        rank_algebra=rank_algebra,
        k=k,
    )
