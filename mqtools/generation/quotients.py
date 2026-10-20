r"""Quotient quiver template generators for hyper-K\"ahler subtractions.

Generates unitary, classical, and orthosymplectic quotient quiver templates
encoding isolated singularity transitions along the Coulomb branch.
"""

import re

from ..core import QuiverNode
from ..quiver import Quiver


class QuotientQuivers:
    """Constructs quotient quiver templates for Coulomb branch subtractions.

    These structures encode localized moduli space singularities associated
    with exceptional transitions. They act as subtraction templates against
    physical quivers to enforce Kraft--Procesi rebalancing rules and derive
    degenerate phases.
    """

    @staticmethod
    def get_su_n(n: int) -> Quiver:
        r"""Constructs the unframed $\text{SU}(n)$ quotient quiver.

        The quiver forms a one-dimensional chain of $2n-1$ nodes with ranks
        $[1, 2, \ldots, n, \ldots, 2, 1]$. The connecting edges represent
        bifundamental hypermultiplets carrying unit weight.

        Args:
            n (int): The rank $n$ determining the $\text{SU}(n)$ algebra.

        Returns:
            Quiver: The $\text{SU}(n)$ quotient quiver template.

        Raises:
            ValueError: If ``n < 2``.
        """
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
        r"""Constructs the unframed $\text{USp}(2n)$ quotient quiver.

        This linear chain comprises $2n$ unitary nodes. The node ranks follow
        the sequence $[1, 2, \ldots, 2n]$. It serves as the subtraction template
        associated with $C_n$ singularities in the moduli space.

        Args:
            n (int): The Cartan rank $n$ of the $\text{USp}(2n)$ algebra.

        Returns:
            Quiver: The $\text{USp}(2n)$ quotient quiver template.
        """
        ranks = list(range(1, 2 * n + 1))
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_so_2n(n: int) -> Quiver:
        r"""Constructs the unframed $\text{SO}(2n)$ quotient quiver.

        The topology is a linear chain of $2n-1$ unitary nodes. The ranks
        monotonically increase as $[1, 2, \ldots, 2n-1]$. This template dictates
        the localized subtraction mechanics for $D_n$ singularities.

        Args:
            n (int): The Cartan rank $n$ of the $\text{SO}(2n)$ algebra.

        Returns:
            Quiver: The $\text{SO}(2n)$ quotient quiver template.
        """
        ranks = list(range(1, 2 * n))
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_so_2n_plus_1(n: int) -> Quiver:
        r"""Constructs the unframed $\text{SO}(2n+1)$ quotient quiver.

        The structure forms a linear array of $2n$ unitary nodes. The rank
        distribution follows $[1, 2, \ldots, 2n]$. It governs the subtraction
        rules for $B_n$ type singularities.

        Args:
            n (int): Integer parameter $n$ defining the $\text{SO}(2n+1)$
                algebra.

        Returns:
            Quiver: The $\text{SO}(2n+1)$ quotient quiver template.
        """
        ranks = list(range(1, 2 * n + 1))
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_orthosymplectic(group: str) -> Quiver:
        r"""Constructs orthosymplectic quivers for exceptional subgroups.

        Unlike standard classical quotients, orthosymplectic quivers mandate an
        alternating sequence of $\text{SO}$ and $\text{USp}$ gauge nodes. The
        generated structures instantiate the `graph_type="OS"` property,
        enforcing orthosymplectic rebalancing mechanisms during Kraft--Procesi
        transitions. Supported configurations are restricted to $\text{SU}(2)$,
        $\text{SU}(3)$, $G_2$, and $\text{SO}(7)$.

        Args:
            group (str): The identifier string specifying the exceptional
                subgroup (e.g., 'SU(2)', 'G2').

        Returns:
            Quiver: The corresponding orthosymplectic quotient quiver template.

        Raises:
            ValueError: If ``group`` is not a supported orthosymplectic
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
        algebra: str,
        n: int | None = None,
        *,
        orthosymplectic: bool = False,
        k: int = 1,
    ) -> Quiver:
        r"""Construct a quotient quiver template by Lie algebra or group name.

        Supports both physics group strings (``"SU(3)"``, ``"USp(4)"``,
        ``"SO(8)"``, ``"SO(7)"``, ``"SO(2)"``, ``"G2"``) and Cartan labels
        (``"A2"``, ``"C2"``, ``"D4"``, ``"B3"``, ``"D1"``, or two-argument
        forms like ``("A", 2)`` and ``("C", 2)``). When
        `orthosymplectic=True` (or when `algebra` ends with ``"_OS"``),
        returns the alternating orthosymplectic quotient quiver for
        $\mathrm{SU}(2)$, $\mathrm{SU}(3)$, $G_2$, or $\mathrm{SO}(7)$.

        Args:
            algebra (str): Group or Cartan algebra identifier, or family prefix
                when `n` is supplied.
            n (int | None, optional): Cartan rank (for ``"A"``, ``"B"``,
                ``"C"``, ``"D"``) or group parameter when `algebra` is a family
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
    ) -> list[tuple[str, Quiver]]:
        r"""Return `(name, template_quiver)` pairs up to `rank_limit`.

        Args:
            rank_limit (int, optional): Maximum Cartan rank of classical
                templates when `orthosymplectic=False`. Defaults to `10`.
            algebra (str | list[str] | None, optional): Optional filter for
                specific families or group names. When `None` and
                `orthosymplectic=False`, defaults to unitary $\mathrm{SU}(n)$
                quotient templates ($2 \le n \le \text{rank\_limit} + 1$).
            orthosymplectic (bool, optional): If `True`, returns the
                orthosymplectic quotient templates (`SU(2)`, `SU(3)`, `G2`,
                `SO(7)`). Defaults to `False`.

        Returns:
            list[tuple[str, Quiver]]: List of `(name, quiver)` pairs.
        """
        if orthosymplectic:
            os_groups = ["SU(2)", "SU(3)", "G2", "SO(7)"]
            if algebra is not None:
                algs = [algebra] if isinstance(algebra, str) else list(algebra)
                allowed = {
                    cls.get(a, orthosymplectic=True).get_wl_hash()
                    for a in algs
                }
                return [
                    (g, cls.get_orthosymplectic(g))
                    for g in os_groups
                    if cls.get_orthosymplectic(g).get_wl_hash() in allowed
                ]
            return [(g, cls.get_orthosymplectic(g)) for g in os_groups]

        if algebra is None:
            return [
                (f"SU({r + 1})", cls.get_su_n(r + 1))
                for r in range(1, rank_limit + 1)
            ]

        algs = [algebra] if isinstance(algebra, str) else list(algebra)
        templates: list[tuple[str, Quiver]] = []
        for a in algs:
            upper = a.strip().upper()
            if upper in ("A", "SU", "SL"):
                for r in range(1, rank_limit + 1):
                    templates.append((f"SU({r + 1})", cls.get_su_n(r + 1)))
            elif upper in ("C", "USP", "SP"):
                for r in range(1, rank_limit + 1):
                    templates.append((f"USp({2 * r})", cls.get_usp_2n(r)))
            elif upper in ("D", "SO_EVEN", "SO_2N", "SO(2N)"):
                for r in range(1, rank_limit + 1):
                    templates.append((f"SO({2 * r})", cls.get_so_2n(r)))
            elif upper in ("B", "SO_ODD", "SO_2N_PLUS_1", "SO(2N+1)"):
                for r in range(1, rank_limit + 1):
                    templates.append(
                        (f"SO({2 * r + 1})", cls.get_so_2n_plus_1(r))
                    )
            elif upper == "SO":
                for r in range(1, rank_limit + 1):
                    templates.append((f"SO({2 * r})", cls.get_so_2n(r)))
                    templates.append(
                        (f"SO({2 * r + 1})", cls.get_so_2n_plus_1(r))
                    )
            else:
                templates.append((a.strip(), cls.get(a)))
        return templates


def quotient_quiver(
    algebra: str,
    n: int | None = None,
    *,
    orthosymplectic: bool = False,
    k: int = 1,
) -> Quiver:
    r"""Construct a quotient quiver template by Lie algebra or group name.

    Convenience wrapper around :meth:`QuotientQuivers.get`.

    Args:
        algebra (str): Group or Cartan algebra identifier (e.g. ``"SU(3)"``,
            ``"USp(4)"``, ``"SO(7)"``, ``"A2"``, ``"C2"``), or family prefix
            when `n` is supplied.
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

