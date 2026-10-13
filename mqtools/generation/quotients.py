r"""Quotient quiver template generators for hyper-K\"ahler subtractions.

Generates unitary, classical, and orthosymplectic quotient quiver templates
encoding isolated singularity transitions along the Coulomb branch.
"""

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
