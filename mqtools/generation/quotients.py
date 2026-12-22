"""Quotient quiver template generators for hyper-Kahler subtractions.

Generates unitary, classical, product-group, and orthosymplectic quotient
quiver templates encoding isolated singularity transitions and Coulomb branch
gaugings.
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
    _validate_catalog_init_args,
    _validate_positive_k,
)


def _scale_quotient_template(quiver: Quiver, k: int) -> Quiver:
    """Multiply all node defining dimensions or ranks of `quiver` by `k`.

    Args:
        quiver (Quiver): Quotient template quiver to scale in place.
        k (int): Positive integer scaling factor (`k >= 1`).

    Returns:
        Quiver: The scaled `Quiver` instance.
    """
    if k > 1:
        for node in quiver.nodes:
            if node.algebra in ("SO", "USp"):
                node.N *= k
            else:
                node.rank *= k
        quiver.compute_excess()
    return quiver


def _require_int_ge(value: Any, name: str, minimum: int) -> int:
    """Validate that `value` is a non-boolean integer `>= minimum`.

    Args:
        value (Any): Candidate integer value.
        name (str): Parameter label for error messages.
        minimum (int): Inclusive lower bound.

    Returns:
        int: Validated Python `int`.

    Raises:
        TypeError: If `value` is a `bool` or not an `int`.
        ValueError: If `value < minimum`.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer >= {minimum}, "
            f"got {type(value).__name__}: {value!r}."
        )
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _parse_half_flavor_usp_rank(compact: str) -> int | None:
    """Parse `USp(2n)+1/2F`, `Sp(n)+1/2F`, or `C_n+1/2F` into Cartan rank `n`.

    Args:
        compact (str): Whitespace-stripped quotient group token.

    Returns:
        int | None: Cartan rank `n >= 1` if `compact` matches a half-flavor
        symplectic quotient specification, or `None` otherwise.

    Raises:
        ValueError: If a matched token has an invalid rank or odd `USp(2n)`.
    """
    m_usp = re.match(
        r"^USp\((\d+)\)\+(?:1/2|0\.5)F?$",
        compact,
        re.IGNORECASE,
    )
    if m_usp:
        dim_val = int(m_usp.group(1))
        if dim_val < 2 or dim_val % 2 != 0:
            raise ValueError(
                "USp(2n)+1/2F quotient requires positive even 2n, "
                f"got {compact!r}."
            )
        return dim_val // 2

    m_sp = re.match(
        r"^Sp\((\d+)\)\+(?:1/2|0\.5)F?$",
        compact,
        re.IGNORECASE,
    )
    if m_sp:
        rk = int(m_sp.group(1))
        if rk < 1:
            raise ValueError(
                f"Sp(n)+1/2F quotient requires n >= 1, got {compact!r}."
            )
        return rk

    m_c = re.match(
        r"^C_?(\d+)\+(?:1/2|0\.5)F?$",
        compact,
        re.IGNORECASE,
    )
    if m_c:
        rk = int(m_c.group(1))
        if rk < 1:
            raise ValueError(
                f"C_n+1/2F quotient requires n >= 1, got {compact!r}."
            )
        return rk

    return None


def _parse_product_quotient_spec(
    compact: str,
) -> tuple[str, int, int] | None:
    """Parse `U(n)xU(n')` or `SU(n)xSU(n')` product-group tokens.

    Supports `'x'`, `'X'`, or `'*'` separators.

    Args:
        compact (str): Whitespace-stripped quotient specification string.

    Returns:
        tuple[str, int, int] | None: `("U", n, n_prime)` or
        `("SU", n, n_prime)` when matched, otherwise `None`.

    Raises:
        ValueError: If factor ranks are `< 1`.
    """
    norm = re.sub(r"\\times", "x", compact, flags=re.IGNORECASE)
    m_u = re.match(
        r"^U\((\d+)\)(?:x|\*)U\((\d+)\)$",
        norm,
        re.IGNORECASE,
    )
    if m_u:
        n1, n2 = int(m_u.group(1)), int(m_u.group(2))
        if n1 < 1 or n2 < 1:
            raise ValueError(
                f"Product U(n)xU(n') quotient requires n, n' >= 1, "
                f"got {compact!r}."
            )
        return ("U", n1, n2)

    m_su = re.match(
        r"^(?:SU|SL)\((\d+)\)(?:x|\*)(?:SU|SL)\((\d+)\)$",
        norm,
        re.IGNORECASE,
    )
    if m_su:
        n1, n2 = int(m_su.group(1)), int(m_su.group(2))
        if n1 < 1 or n2 < 1:
            raise ValueError(
                f"Product SU(n)xSU(n') quotient requires n, n' >= 1, "
                f"got {compact!r}."
            )
        return ("SU", n1, n2)

    m_a = re.match(
        r"^A_?(\d+)(?:x|\*)A_?(\d+)$",
        norm,
        re.IGNORECASE,
    )
    if m_a:
        r1, r2 = int(m_a.group(1)), int(m_a.group(2))
        if r1 < 1 or r2 < 1:
            raise ValueError(
                f"Product A_r x A_r' quotient requires r, r' >= 1, "
                f"got {compact!r}."
            )
        return ("SU", r1 + 1, r2 + 1)

    return None


class QuotientQuivers:
    """Catalog and factory of quotient quiver templates for subtractions.

    These structures encode localized moduli space singularities and Coulomb
    branch symmetry gaugings. They act as subtraction templates against
    physical quivers to enforce rebalancing rules and derive child phases.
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
        framed: bool = False,
    ) -> None:
        """Initialize a filterable catalog of quotient quiver templates.

        Args:
            rank_limit (int | None, optional): Maximum Cartan rank of classical
                templates when `orthosymplectic=False` (or when
                `orthosymplectic=True, framed=True`). Defaults to `10`.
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
                `SO(7)` when `framed=False`, or framed `USp(2n)`, `SO(2n)`,
                `SO(2n+1)` templates when `framed=True`). Defaults to `False`.
            unique (bool, optional): If `True`, deduplicates isomorphic
                templates within each quotient engine family (`(family,
                wl_hash)`), keeping distinct classical families such as
                `USp(2n)` and `SO(2n+1)` separate even though both use the
                linear chain `U(1)-...-U(2n)`. Defaults to `True`.
            rank_algebra (int | None, optional): Legacy alias for `rank_limit`.
            k (int, optional): Positive integer rank scaling multiplier applied
                to all template nodes. Defaults to `1`.
            framed (bool, optional): When `orthosymplectic=True`, selects the
                framed classical orthosymplectic quotient templates
                (`SO(2n)`, `SO(2n+1)`, `USp(2n)`). Defaults to `False`.

        Raises:
            ValueError: If `framed=True` while `orthosymplectic=False`.
        """
        if framed and not orthosymplectic:
            raise ValueError(
                "framed=True quotient templates require orthosymplectic=True."
            )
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
        self.framed = bool(framed)

    @property
    def rank_algebra(self) -> int:
        """Compatibility property returning `self.rank_limit`.

        Returns:
            int: Configured maximum Cartan rank (`rank_limit`).
        """
        return self.rank_limit

    @staticmethod
    def get_u_1() -> Quiver:
        """Construct the abelian `U(1)` quotient quiver template.

        Returns a single `U(1)` gauge node tagged with
        `quotient_kind="U(1)"` and `quotient_group="U(1)"` (`dim_group = 1`).

        Returns:
            Quiver: The single-node `U(1)` quotient quiver template.
        """
        q = Quiver([QuiverNode(rank=1)], [])
        q.graph.graph["quotient_kind"] = "U(1)"
        q.graph.graph["quotient_group"] = "U(1)"
        return q

    @staticmethod
    def get_u_n(n: int) -> Quiver:
        """Construct the unitary `U(n)` quotient quiver template.

        For `n == 1`, returns `QuotientQuivers.get_u_1()`. For `n >= 2`,
        constructs the linear chain `[1, 2, ..., n, ..., 2, 1]` tagged with
        `quotient_kind="U"` and `quotient_group=f"U({n})"` so quotient
        subtraction gauges the full `U(n)` symmetry (`dim_group = n^2`) without
        absorbing the `U(1)` center.

        Args:
            n (int): Unitary group rank `n >= 1`.

        Returns:
            Quiver: The `U(n)` quotient quiver template.

        Raises:
            TypeError: If `n` is not an integer.
            ValueError: If `n < 1`.
        """
        n_val = _require_int_ge(n, "n", 1)
        if n_val == 1:
            return QuotientQuivers.get_u_1()
        ranks = list(range(1, n_val + 1)) + list(range(n_val - 1, 0, -1))
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        q = Quiver(nodes, edges)
        q.graph.graph["quotient_kind"] = "U"
        q.graph.graph["quotient_group"] = f"U({n_val})"
        return q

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

        ranks = list(range(1, n + 1)) + list(range(n - 1, 0, -1))
        nodes = [QuiverNode(rank=r) for r in ranks]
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
    def get_usp_2n_half_flavor(n: int) -> Quiver:
        """Construct the anomalous half-flavor `USp(2n)+1/2F` quotient quiver.

        Builds the linear unitary chain `[1, 2, ..., 2n]` tagged with
        `quotient_kind="USp_half"` and `quotient_group=f"USp({2*n})+1/2F"`,
        representing gauging `USp(2n)` (`Sp(n)`) coupled to a single
        fundamental half-hypermultiplet.

        Args:
            n (int): Cartan rank `n` of `USp(2n)` (`n >= 1`).

        Returns:
            Quiver: The `USp(2n)+1/2F` quotient quiver template.

        Raises:
            TypeError: If `n` is not an integer.
            ValueError: If `n < 1`.
        """
        n_val = _require_int_ge(n, "n", 1)
        ranks = list(range(1, 2 * n_val + 1))
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        q = Quiver(nodes, edges)
        q.graph.graph["quotient_kind"] = "USp_half"
        q.graph.graph["quotient_group"] = f"USp({2 * n_val})+1/2F"
        return q

    @staticmethod
    def get_product_u(n: int, n_prime: int) -> Quiver:
        """Construct the `U(n) x U(n')` product-group quotient quiver.

        Normalizes `(n, n_prime)` to `n_hi >= n_lo >= 1` and builds the linear
        unitary chain `[1, 2, ..., n_hi + n_lo - 1, n_hi - n_lo, ..., 1]`,
        tagged with `quotient_kind="U_product"`,
        `quotient_params=(n_hi, n_lo)`, and
        `quotient_group=f"U({n_hi})xU({n_lo})"`.

        Args:
            n (int): First unitary factor rank (`n >= 1`).
            n_prime (int): Second unitary factor rank (`n_prime >= 1`).

        Returns:
            Quiver: The `U(n) x U(n')` quotient quiver template.

        Raises:
            TypeError: If `n` or `n_prime` is not an integer.
            ValueError: If `n < 1` or `n_prime < 1`.
        """
        n1 = _require_int_ge(n, "n", 1)
        n2 = _require_int_ge(n_prime, "n_prime", 1)
        n_hi, n_lo = (n1, n2) if n1 >= n2 else (n2, n1)
        ranks = list(range(1, n_hi + n_lo)) + list(range(n_hi - n_lo, 0, -1))
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        q = Quiver(nodes, edges)
        q.graph.graph["quotient_kind"] = "U_product"
        q.graph.graph["quotient_params"] = (n_hi, n_lo)
        q.graph.graph["quotient_group"] = f"U({n_hi})xU({n_lo})"
        return q

    @staticmethod
    def get_product_su(n: int, n_prime: int) -> Quiver:
        """Construct the `SU(n) x SU(n')` product-group quotient quiver.

        Normalizes `(n, n_prime)` to `n_hi >= n_lo >= 1` and builds the linear
        unitary chain `[1, 2, ..., n_hi + n_lo - 1, n_hi - n_lo, ..., 1]`,
        tagged with `quotient_kind="SU_product"`,
        `quotient_params=(n_hi, n_lo)`, and
        `quotient_group=f"SU({n_hi})xSU({n_lo})"`.

        Args:
            n (int): First special unitary factor parameter (`n >= 1`).
            n_prime (int): Second special unitary factor parameter
                (`n_prime >= 1`).

        Returns:
            Quiver: The `SU(n) x SU(n')` quotient quiver template.

        Raises:
            TypeError: If `n` or `n_prime` is not an integer.
            ValueError: If `n < 1` or `n_prime < 1`.
        """
        n1 = _require_int_ge(n, "n", 1)
        n2 = _require_int_ge(n_prime, "n_prime", 1)
        n_hi, n_lo = (n1, n2) if n1 >= n2 else (n2, n1)
        ranks = list(range(1, n_hi + n_lo)) + list(range(n_hi - n_lo, 0, -1))
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(i, i + 1, 1) for i in range(len(ranks) - 1)]
        q = Quiver(nodes, edges)
        q.graph.graph["quotient_kind"] = "SU_product"
        q.graph.graph["quotient_params"] = (n_hi, n_lo)
        q.graph.graph["quotient_group"] = f"SU({n_hi})xSU({n_lo})"
        return q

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

    @staticmethod
    def get_framed_orthosymplectic(group: str) -> Quiver:
        """Construct a framed classical orthosymplectic quotient quiver.

        Builds the symmetric alternating `SO`/`USp` cylinder magnetic quivers
        used for framed orthosymplectic quotient quiver subtraction of
        `SO(2n)` (`D_n`), `SO(2n+1)` (`B_n`), and `USp(2n)` (`C_n`):

        * `SO(2n)`: `SO(2)-USp(2)-...-USp(2n-2)-SO(2n)-USp(2n-2)-...-SO(2)`
          (total Cartan rank `n(2n-1)`).
        * `SO(2n+1)`: `SO(2)-USp(2)-...-SO(2n)-USp(2n)-SO(2n)-...-SO(2)`
          (total Cartan rank `n(2n+1)`).
        * `USp(2n)`:
          `SO(1)-USp(2)-SO(3)-...-USp(2n)-SO(2n+1)-USp(2n)-...-SO(1)`
          (total Cartan rank `n(2n+1)`).

        Args:
            group (str): Classical group or Cartan label (`"SO(2n)"`,
                `"SO(2n+1)"`, `"USp(2n)"`, `"D_n"`, `"B_n"`, or `"C_n"`).

        Returns:
            Quiver: Framed orthosymplectic quotient quiver (`graph_type="OS"`)
            tagged with `quotient_kind="OS_framed"` and `quotient_group`.

        Raises:
            TypeError: If `group` is not a string.
            ValueError: If `group` is not a valid classical `SO` or `USp`
                specification.
        """
        if not isinstance(group, str) or not group.strip():
            raise TypeError(
                f"group must be a non-empty string, got {group!r}."
            )
        compact = re.sub(r"\s+", "", group.strip())
        if compact.upper().endswith("_OS"):
            compact = compact[:-3]

        family: str | None = None
        rk: int = 0
        m_so = re.match(r"^SO\((\d+)\)$", compact, re.IGNORECASE)
        m_usp = re.match(r"^(?:USp|Sp)\((\d+)\)$", compact, re.IGNORECASE)
        m_cartan = re.match(r"^([BCD])_?(\d+)$", compact, re.IGNORECASE)

        if m_so:
            dim_val = int(m_so.group(1))
            if dim_val < 2:
                raise ValueError(
                    f"Framed OS SO(m) quotient requires m >= 2, got {group!r}."
                )
            if dim_val % 2 == 0:
                family = "D"
                rk = dim_val // 2
            else:
                family = "B"
                rk = (dim_val - 1) // 2
        elif m_usp:
            dim_val = int(m_usp.group(1))
            if dim_val < 2 or dim_val % 2 != 0:
                raise ValueError(
                    "Framed OS USp(2n) quotient requires positive even 2n, "
                    f"got {group!r}."
                )
            family = "C"
            rk = dim_val // 2
        elif m_cartan:
            family = m_cartan.group(1).upper()
            rk = int(m_cartan.group(2))
            if rk < 1:
                raise ValueError(
                    f"Cartan rank must be >= 1 in framed OS group {group!r}."
                )
        else:
            raise ValueError(
                f"Framed orthosymplectic quotient quiver for {group!r} is not "
                "supported. Expected 'SO(2n)', 'SO(2n+1)', or 'USp(2n)'."
            )

        seq: list[tuple[str, int]] = []
        if family == "D":
            canonical_group = f"SO({2 * rk})"
            for i in range(1, rk):
                seq.append(("SO", 2 * i))
                seq.append(("USp", 2 * i))
            seq.append(("SO", 2 * rk))
            for i in range(rk - 1, 0, -1):
                seq.append(("USp", 2 * i))
                seq.append(("SO", 2 * i))
        elif family == "B":
            canonical_group = f"SO({2 * rk + 1})"
            for i in range(1, rk):
                seq.append(("SO", 2 * i))
                seq.append(("USp", 2 * i))
            seq.append(("SO", 2 * rk))
            seq.append(("USp", 2 * rk))
            seq.append(("SO", 2 * rk))
            for i in range(rk - 1, 0, -1):
                seq.append(("USp", 2 * i))
                seq.append(("SO", 2 * i))
        else:
            canonical_group = f"USp({2 * rk})"
            for i in range(0, rk):
                seq.append(("SO", 2 * i + 1))
                seq.append(("USp", 2 * (i + 1)))
            seq.append(("SO", 2 * rk + 1))
            for i in range(rk - 1, -1, -1):
                seq.append(("USp", 2 * (i + 1)))
                seq.append(("SO", 2 * i + 1))

        nodes = [QuiverNode(N=dim_n, algebra=alg) for alg, dim_n in seq]
        edges = [(i, i + 1, 1) for i in range(len(nodes) - 1)]
        q = Quiver(nodes, edges, graph_type="OS")
        q.graph.graph["quotient_kind"] = "OS_framed"
        q.graph.graph["quotient_group"] = canonical_group
        return q

    @classmethod
    def get(
        cls,
        algebra: str | tuple[str, int],
        n: int | tuple[int, int] | None = None,
        *,
        orthosymplectic: bool = False,
        framed: bool = False,
        k: int = 1,
    ) -> Quiver:
        """Construct a quotient quiver template by Lie algebra or group name.

        Supports physics group strings (`"U(1)"`, `"U(3)"`, `"SU(3)"`,
        `"USp(4)"`, `"USp(4)+1/2F"`, `"Sp(2)+1/2F"`, `"U(3)xU(2)"`,
        `"SU(3)xSU(2)"`, `"SO(8)"`, `"SO(7)"`, `"G2"`), Cartan labels
        (`"A2"`, `"C2"`, `"C2+1/2F"`, `"D4"`, `"B3"`), and two-argument forms
        like `("A", 2)`. When `orthosymplectic=True` and `framed=False`,
        returns the unframed alternating orthosymplectic quotient quiver for
        `SU(2)`, `SU(3)`, `G2`, or `SO(7)`. When `orthosymplectic=True` and
        `framed=True`, returns the framed classical orthosymplectic quotient
        quiver for `SO(2n)`, `SO(2n+1)`, or `USp(2n)`.

        Args:
            algebra (str | tuple[str, int]): Group or Cartan algebra
                identifier, family prefix when `n` is supplied, or
                `(series, rank)` tuple.
            n (int | tuple[int, int] | None, optional): Cartan rank, group
                parameter, or `(n, n_prime)` product-group pair when `algebra`
                is a family prefix. Defaults to `None`.
            orthosymplectic (bool, optional): If `True`, constructs the
                orthosymplectic quotient template (`graph_type="OS"`). Defaults
                to `False`.
            framed (bool, optional): When `orthosymplectic=True`, constructs
                the framed classical orthosymplectic template instead of the
                unframed exceptional-subgroup template. Defaults to `False`.
            k (int, optional): Multiplicative rank scaling factor applied to all
                template nodes. Defaults to `1`.

        Returns:
            Quiver: The corresponding quotient quiver template.

        Raises:
            ValueError: If the algebra, rank, or `framed` specification is
                unsupported.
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

        if framed and not orthosymplectic:
            raise ValueError(
                "framed=True quotient templates require orthosymplectic=True."
            )

        upper = clean.upper()
        q: Quiver | None = None

        if orthosymplectic and framed:
            if n is not None:
                if (
                    isinstance(n, tuple)
                    or not isinstance(n, int)
                    or isinstance(n, bool)
                    or n < 1
                ):
                    raise ValueError(
                        f"Rank parameter n must be an integer >= 1, got {n!r}."
                    )
                if upper in ("B", "C", "D"):
                    target_str = f"{upper}{n}"
                elif upper in ("SO_EVEN", "SO_2N"):
                    target_str = f"SO({2 * n})"
                elif upper in ("SO_ODD", "SO_2N_PLUS_1"):
                    target_str = f"SO({2 * n + 1})"
                elif upper == "SO":
                    target_str = f"SO({n})"
                elif upper in ("USP", "SP", "USP_2N"):
                    target_str = f"USp({2 * n})"
                else:
                    raise ValueError(
                        f"Framed orthosymplectic quotient quiver for "
                        f"{algebra!r} with n={n} is not supported."
                    )
                q = cls.get_framed_orthosymplectic(target_str)
            else:
                q = cls.get_framed_orthosymplectic(clean)
        elif orthosymplectic:
            if n is not None:
                if isinstance(n, tuple):
                    raise ValueError(
                        f"Invalid rank parameter n={n!r} for {algebra!r}."
                    )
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
                if isinstance(n, tuple):
                    if len(n) != 2:
                        raise ValueError(
                            f"Product rank tuple must have length 2, got {n!r}."
                        )
                    u_comp = re.sub(r"\s+", "", upper)
                    if u_comp in ("U_PRODUCT", "UXU", "U*U"):
                        q = cls.get_product_u(n[0], n[1])
                    elif u_comp in ("SU_PRODUCT", "SUXSU", "SU*SU"):
                        q = cls.get_product_su(n[0], n[1])
                    else:
                        raise ValueError(
                            f"Unsupported product quotient family {algebra!r} "
                            f"with n={n!r}."
                        )
                else:
                    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
                        raise ValueError(
                            f"Rank parameter n must be >= 1, got {n!r}."
                        )
                    u_comp = re.sub(r"\s+", "", upper)
                    if upper == "A":
                        q = cls.get_su_n(n + 1)
                    elif upper in ("U", "U_N"):
                        q = cls.get_u_n(n)
                    elif upper in ("SU", "SL", "SU_N"):
                        q = cls.get_su_n(n)
                    elif u_comp in (
                        "USP_HALF",
                        "USP+1/2F",
                        "SP+1/2F",
                        "C+1/2F",
                        "USP+1/2",
                        "SP+1/2",
                        "C+1/2",
                    ):
                        q = cls.get_usp_2n_half_flavor(n)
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
                half_rk = _parse_half_flavor_usp_rank(compact)
                prod_spec = (
                    None
                    if half_rk is not None
                    else _parse_product_quotient_spec(compact)
                )
                m_u = re.match(r"^U\((\d+)\)$", compact, re.IGNORECASE)
                m_su = re.match(r"^(?:SU|SL)\((\d+)\)$", compact, re.IGNORECASE)
                m_usp = re.match(
                    r"^(?:USp|Sp)\((\d+)\)$", compact, re.IGNORECASE
                )
                m_so = re.match(r"^SO\((\d+)\)$", compact, re.IGNORECASE)
                m_cartan = re.match(r"^([A-Za-z])_?(\d+)$", compact)

                if half_rk is not None:
                    q = cls.get_usp_2n_half_flavor(half_rk)
                elif prod_spec is not None:
                    pfam, pn1, pn2 = prod_spec
                    q = (
                        cls.get_product_u(pn1, pn2)
                        if pfam == "U"
                        else cls.get_product_su(pn1, pn2)
                    )
                elif m_u:
                    u_val = int(m_u.group(1))
                    if u_val < 1:
                        raise ValueError(
                            f"U(n) quotient requires n >= 1, got {algebra!r}."
                        )
                    q = cls.get_u_n(u_val)
                elif m_su:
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

        return _scale_quotient_template(q, k)

    @classmethod
    def get_templates(
        cls,
        rank_limit: int = 10,
        algebra: str | list[str] | None = None,
        orthosymplectic: bool = False,
        *,
        k: int = 1,
        framed: bool = False,
    ) -> list[tuple[str, Quiver]]:
        """Return `(name, template_quiver)` pairs up to `rank_limit`.

        Args:
            rank_limit (int, optional): Maximum Cartan rank of classical
                templates when `orthosymplectic=False` (or when
                `orthosymplectic=True, framed=True`). Defaults to `10`.
            algebra (str | list[str] | None, optional): Optional filter for
                specific families or group names. When `None` and
                `orthosymplectic=False`, defaults to unitary `SU(n)`
                quotient templates (`2 <= n <= rank_limit + 1`).
            orthosymplectic (bool, optional): If `True`, returns the
                orthosymplectic quotient templates (`SU(2)`, `SU(3)`, `G2`,
                `SO(7)` when `framed=False`, or framed `USp(2r)`, `SO(2r)`,
                `SO(2r+1)` templates when `framed=True`). Defaults to `False`.
            k (int, optional): Positive integer rank scaling multiplier applied
                to all template nodes. Defaults to `1`.
            framed (bool, optional): When `orthosymplectic=True`, selects
                framed classical orthosymplectic templates. Defaults to
                `False`.

        Returns:
            list[tuple[str, Quiver]]: List of `(name, quiver)` pairs.

        Raises:
            ValueError: If `framed=True` while `orthosymplectic=False`.
        """
        if framed and not orthosymplectic:
            raise ValueError(
                "framed=True quotient templates require orthosymplectic=True."
            )
        eff_k = _validate_positive_k(k)
        if orthosymplectic and framed:
            algs_os = (
                ["C", "D", "B"]
                if algebra is None
                else ([algebra] if isinstance(algebra, str) else list(algebra))
            )
            os_framed_list: list[tuple[str, Quiver]] = []
            for a in algs_os:
                upper = re.sub(r"\s+", "", a.strip().upper())
                if upper in ("C", "USP", "SP"):
                    for r in range(1, rank_limit + 1):
                        g_lbl = f"USp({2 * r})"
                        os_framed_list.append((
                            g_lbl,
                            _scale_quotient_template(
                                cls.get_framed_orthosymplectic(g_lbl), eff_k
                            ),
                        ))
                elif upper in ("D", "SO_EVEN", "SO_2N", "SO(2N)"):
                    for r in range(1, rank_limit + 1):
                        g_lbl = f"SO({2 * r})"
                        os_framed_list.append((
                            g_lbl,
                            _scale_quotient_template(
                                cls.get_framed_orthosymplectic(g_lbl), eff_k
                            ),
                        ))
                elif upper in ("B", "SO_ODD", "SO_2N_PLUS_1", "SO(2N+1)"):
                    for r in range(1, rank_limit + 1):
                        g_lbl = f"SO({2 * r + 1})"
                        os_framed_list.append((
                            g_lbl,
                            _scale_quotient_template(
                                cls.get_framed_orthosymplectic(g_lbl), eff_k
                            ),
                        ))
                elif upper in ("SO", "O"):
                    for r in range(1, rank_limit + 1):
                        for g_lbl in (f"SO({2 * r})", f"SO({2 * r + 1})"):
                            os_framed_list.append((
                                g_lbl,
                                _scale_quotient_template(
                                    cls.get_framed_orthosymplectic(g_lbl), eff_k
                                ),
                            ))
                else:
                    q_fr = cls.get(
                        a, orthosymplectic=True, framed=True, k=eff_k
                    )
                    lbl_fr = str(
                        q_fr.graph.graph.get("quotient_group", a.strip())
                    )
                    os_framed_list.append((lbl_fr, q_fr))
            return os_framed_list

        if orthosymplectic:
            os_groups = ["SU(2)", "SU(3)", "G2", "SO(7)"]
            if algebra is not None:
                algs = [algebra] if isinstance(algebra, str) else list(algebra)
                allowed = {
                    cls.get(a, orthosymplectic=True).get_wl_hash() for a in algs
                }
                return [
                    (
                        g,
                        _scale_quotient_template(
                            cls.get_orthosymplectic(g), eff_k
                        ),
                    )
                    for g in os_groups
                    if cls.get_orthosymplectic(g).get_wl_hash() in allowed
                ]
            return [
                (
                    g,
                    _scale_quotient_template(
                        cls.get_orthosymplectic(g), eff_k
                    ),
                )
                for g in os_groups
            ]

        if algebra is None:
            return [
                (
                    f"SU({r + 1})",
                    _scale_quotient_template(cls.get_su_n(r + 1), eff_k),
                )
                for r in range(1, rank_limit + 1)
            ]

        algs = [algebra] if isinstance(algebra, str) else list(algebra)
        templates: list[tuple[str, Quiver]] = []
        for a in algs:
            upper = a.strip().upper()
            u_comp = re.sub(r"\s+", "", upper)
            if upper in ("A", "SU", "SL"):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"SU({r + 1})",
                        _scale_quotient_template(cls.get_su_n(r + 1), eff_k),
                    ))
            elif upper == "U":
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"U({r})",
                        _scale_quotient_template(cls.get_u_n(r), eff_k),
                    ))
            elif u_comp in (
                "USP_HALF",
                "USP+1/2F",
                "SP+1/2F",
                "C+1/2F",
                "USP(2N)+1/2F",
                "SP(N)+1/2F",
                "C_N+1/2F",
            ):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"USp({2 * r})+1/2F",
                        _scale_quotient_template(
                            cls.get_usp_2n_half_flavor(r), eff_k
                        ),
                    ))
            elif upper in ("C", "USP", "SP"):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"USp({2 * r})",
                        _scale_quotient_template(cls.get_usp_2n(r), eff_k),
                    ))
            elif upper in ("D", "SO_EVEN", "SO_2N", "SO(2N)"):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"SO({2 * r})",
                        _scale_quotient_template(cls.get_so_2n(r), eff_k),
                    ))
            elif upper in ("B", "SO_ODD", "SO_2N_PLUS_1", "SO(2N+1)"):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"SO({2 * r + 1})",
                        _scale_quotient_template(
                            cls.get_so_2n_plus_1(r), eff_k
                        ),
                    ))
            elif upper in ("SO", "O"):
                for r in range(1, rank_limit + 1):
                    templates.append((
                        f"SO({2 * r})",
                        _scale_quotient_template(cls.get_so_2n(r), eff_k),
                    ))
                    templates.append((
                        f"SO({2 * r + 1})",
                        _scale_quotient_template(
                            cls.get_so_2n_plus_1(r), eff_k
                        ),
                    ))
            elif upper in ("G", "G2", "G_2"):
                if rank_limit >= 2 or upper != "G":
                    templates.append((
                        "G2",
                        _scale_quotient_template(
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
            framed=self.framed,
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
                    ("OS_framed" if self.framed else "OS")
                    if self.orthosymplectic
                    else str(
                        q.graph.graph.get("quotient_kind")
                        or Quiver._classify_quotient_token(name)
                    )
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
                    key,
                    orthosymplectic=self.orthosymplectic,
                    framed=self.framed,
                    k=self.k,
                ).get_wl_hash(include_rebalancing=True)
                for _, q in entries:
                    if q.get_wl_hash(include_rebalancing=True) == target_h:
                        return q
            except ValueError:
                # Key is not a valid quotient algebra token; raise KeyError
                # below.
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
        framed_str = ", framed=True" if self.framed else ""
        k_str = f", k={self.k}" if self.k != 1 else ""
        return (
            f"QuotientQuivers(rank_limit={self.rank_limit}, "
            f"algebra={self.algebra!r}, "
            f"orthosymplectic={self.orthosymplectic}, "
            f"unique={self.unique}{framed_str}{k_str})"
        )


def quotient_quiver(
    algebra: str | tuple[str, int],
    n: int | tuple[int, int] | None = None,
    *,
    orthosymplectic: bool = False,
    framed: bool = False,
    k: int = 1,
) -> Quiver:
    """Construct a quotient quiver template by Lie algebra or group name.

    Convenience wrapper around `QuotientQuivers.get`.

    Args:
        algebra (str | tuple[str, int]): Group or Cartan algebra identifier
            (e.g. `"U(1)"`, `"U(3)"`, `"SU(3)"`, `"USp(4)"`, `"USp(4)+1/2F"`,
            `"U(3)xU(2)"`, `"SU(3)xSU(2)"`, `"SO(7)"`, `"A2"`, `"C2"`), family
            prefix when `n` is supplied, or `(series, rank)` tuple.
        n (int | tuple[int, int] | None, optional): Cartan rank, group
            parameter, or `(n, n_prime)` pair when `algebra` is a family
            prefix. Defaults to `None`.
        orthosymplectic (bool, optional): If `True`, constructs the
            orthosymplectic quotient template (`graph_type="OS"`). Defaults to
            `False`.
        framed (bool, optional): When `orthosymplectic=True`, selects the
            framed classical orthosymplectic quotient template. Defaults to
            `False`.
        k (int, optional): Multiplicative rank scaling factor applied to all
            template nodes. Defaults to `1`.

    Returns:
        Quiver: The constructed quotient quiver template.
    """
    return QuotientQuivers.get(
        algebra, n=n, orthosymplectic=orthosymplectic, framed=framed, k=k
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
    framed: bool = False,
) -> QuotientQuivers:
    """Create a filterable, sliceable catalog of quotient quiver templates.

    Args:
        rank_limit (int | None, optional): Maximum Cartan rank of classical
            templates when `orthosymplectic=False` (or when
            `orthosymplectic=True, framed=True`). Defaults to `10`.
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
            orthosymplectic quotient templates. Defaults to `False`.
        unique (bool, optional): If `True`, deduplicates isomorphic templates
            within each quotient engine family (`(family, wl_hash)`), keeping
            distinct classical families such as `USp(2n)` and `SO(2n+1)`
            separate. Defaults to `True`.
        rank_algebra (int | None, optional): Legacy alias for `rank_limit`.
        k (int, optional): Positive integer rank scaling multiplier applied to
            all template nodes. Defaults to `1`.
        framed (bool, optional): When `orthosymplectic=True`, selects framed
            classical orthosymplectic templates (`SO(2n)`, `SO(2n+1)`,
            `USp(2n)`). Defaults to `False`.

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
        framed=framed,
    )
