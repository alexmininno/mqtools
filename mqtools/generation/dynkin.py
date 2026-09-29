from typing import List, Union, Tuple, Generator
import networkx as nx
import numpy as np

from ..quiver import Quiver, QuiverNode


class AffineDynkinQuivers:
    """
    Database of Affine Dynkin Quivers up to a given algebra rank.
    
    This class generates `Quiver` objects representing affine Dynkin diagrams 
    for families A, B, C, D, E, F, and G.
    """

    def __init__(
        self,
        rank_algebra: int,
        min_hb: int = None,
        max_hb: int = None,
        min_cb: int = None,
        max_cb: int = None,
        algebra: Union[str, List[str]] = None,
        unique: bool = True,
    ):
        """
        Initialize the affine Dynkin quiver generator.

        Args:
            rank_algebra (int): Maximum rank of the algebras to generate.
            min_hb (int, optional): Minimum Higgs Branch dimension.
            max_hb (int, optional): Maximum Higgs Branch dimension.
            min_cb (int, optional): Minimum Coulomb Branch dimension.
            max_cb (int, optional): Maximum Coulomb Branch dimension.
            algebra (Union[str, List[str]], optional): Specific algebra families to include.
            unique (bool): If True, filters out isomorphic quivers using Weisfeiler-Lehman hashes.
        """
        self.rank_algebra = rank_algebra
        self.min_hb = min_hb
        self.max_hb = max_hb
        self.min_cb = min_cb
        self.max_cb = max_cb
        self.algebra = algebra
        self.unique = unique

    @staticmethod
    def get_an(n: int) -> Quiver:
        """
        Generate the affine Dynkin quiver of type A.
        
        Args:
            n (int): The rank of the algebra.
            
        Returns:
            Quiver: The quiver object corresponding to A_n^(1).
        """
        if n == 1:
            nodes = [QuiverNode(rank=1), QuiverNode(rank=1)]
            edges = [(0, 1, 2)]
            return Quiver(nodes, edges)
        # A_n^(1) has n+1 nodes, all marks 1, cycle structure
        nodes = [QuiverNode(rank=1) for _ in range(n + 1)]
        edges = [(i, (i + 1) % (n + 1), 1) for i in range(n + 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_bn(n: int) -> Quiver:
        """
        Generate the affine Dynkin quiver of type B.
        
        Args:
            n (int): The rank of the algebra.
            
        Returns:
            Quiver: The quiver object corresponding to B_n^(1).
        """
        if n < 3:
            return None
        # B_n^(1) has n+1 nodes. Marks: 1, 1, 2, ..., 2, 1
        # Following convention n >= 3 to avoid B2 = C2 redundancy.
        # Following user description: fork {0, 1} -> 2 (U(2))
        ranks = [1, 1] + [2] * (n - 2) + [1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 2, 1), (1, 2, 1)]
        for i in range(2, n - 1):
            edges.append((i, i + 1, 1))
        edges.append((n - 1, n, 2))
        return Quiver(nodes, edges)

    @staticmethod
    def get_cn(n: int) -> Quiver:
        """
        Generate the affine Dynkin quiver of type C.
        
        Args:
            n (int): The rank of the algebra.
            
        Returns:
            Quiver: The quiver object corresponding to C_n^(1).
        """
        if n < 2:
            return None
        # C_n^(1) has n+1 nodes.
        # User: Affine is U(1) weight 2 to U(2) hub
        ranks = [1] + [2] * (n - 1) + [1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 1, 2)]
        for i in range(1, n - 1):
            edges.append((i, i + 1, 1))
        edges.append((n - 1, n, 2))
        return Quiver(nodes, edges)

    @staticmethod
    def get_dn(n: int) -> Quiver:
        """
        Generate the affine Dynkin quiver of type D.
        
        Args:
            n (int): The rank of the algebra.
            
        Returns:
            Quiver: The quiver object corresponding to D_n^(1).
        """
        if n < 4:
            return None
        # D_n^(1) marks: 1, 1 at ends, 2 in middle.
        ranks = [1, 1] + [2] * (n - 3) + [1, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 2, 1), (1, 2, 1)]
        for i in range(2, n - 2):
            edges.append((i, i + 1, 1))
        edges.append((n - 2, n - 1, 1))
        edges.append((n - 2, n, 1))
        return Quiver(nodes, edges)

    @staticmethod
    def get_e6() -> Quiver:
        """
        Generate the affine Dynkin quiver of type E6.
        
        Returns:
            Quiver: The quiver object corresponding to E_6^(1).
        """
        ranks = [1, 2, 3, 2, 1, 2, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (2, 5, 1), (5, 6, 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_e7() -> Quiver:
        """
        Generate the affine Dynkin quiver of type E7.
        
        Returns:
            Quiver: The quiver object corresponding to E_7^(1).
        """
        ranks = [1, 2, 3, 4, 3, 2, 1, 2]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (3, 7, 1),
        ]
        return Quiver(nodes, edges)

    @staticmethod
    def get_e8() -> Quiver:
        """
        Generate the affine Dynkin quiver of type E8.
        
        Returns:
            Quiver: The quiver object corresponding to E_8^(1).
        """
        # User requested numbering:
        # (0,1), (1,2), (2,3), (3,4), (4,5), (5,6), (6,4), (7,2)
        # and (8,3) attached to (5,6)
        ranks = [1, 2, 3, 4, 5, 6, 4, 2, 3]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (6, 7, 1),
            (5, 8, 1),
        ]
        return Quiver(nodes, edges)

    @staticmethod
    def get_f4() -> Quiver:
        """
        Generate the affine Dynkin quiver of type F4.
        
        Returns:
            Quiver: The quiver object corresponding to F_4^(1).
        """
        ranks = [1, 2, 3, 2, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 1, 1), (1, 2, 1), (2, 3, 2), (3, 4, 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_g2() -> Quiver:
        """
        Generate the affine Dynkin quiver of type G2.
        
        Returns:
            Quiver: The quiver object corresponding to G_2^(1).
        """
        ranks = [1, 2, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 1, 1), (1, 2, 3)]
        return Quiver(nodes, edges)

    def _get_quiver_hash(self, q: Quiver) -> str:
        # Create a copy of the graph with the rank as a node attribute
        # and weight as an edge attribute for hashing
        g = q.graph.copy()
        for i, data in g.nodes(data=True):
            g.nodes[i]["rank_label"] = str(data["data"].rank)

        # WL hash can take node_attr. We use weight as edge_attr.
        return nx.weisfeiler_lehman_graph_hash(
            g, node_attr="rank_label", edge_attr="weight"
        )

    def _filter(
        self, q: Quiver, seen_hashes: set = None
    ) -> Generator[Quiver, None, None]:
        if q is None:
            return
        hb = q.dimHB()
        cb = q.dimCB()
        if self.min_hb is not None and hb < self.min_hb:
            return
        if self.max_hb is not None and hb > self.max_hb:
            return
        if self.min_cb is not None and cb < self.min_cb:
            return
        if self.max_cb is not None and cb > self.max_cb:
            return

        if self.unique and seen_hashes is not None:
            h = self._get_quiver_hash(q)
            if h in seen_hashes:
                return
            seen_hashes.add(h)

        yield q

    def _matches_algebra(self, alg_type: str) -> bool:
        if self.algebra is None:
            return True
        algs = [self.algebra] if isinstance(self.algebra, str) else self.algebra
        for a in algs:
            if alg_type.startswith(a):
                return True
        return False

    def __iter__(self) -> Generator[Quiver, None, None]:
        seen_hashes = set() if self.unique else None

        # Priority order: A, D, E, C, B, F, G
        # 1. A
        for r in range(1, self.rank_algebra + 1):
            if self._matches_algebra("A"):
                yield from self._filter(self.get_an(r), seen_hashes)

        # 2. D
        for r in range(4, self.rank_algebra + 1):
            if self._matches_algebra("D"):
                yield from self._filter(self.get_dn(r), seen_hashes)

        # 3. E
        if self.rank_algebra >= 6 and self._matches_algebra("E6"):
            yield from self._filter(self.get_e6(), seen_hashes)
        if self.rank_algebra >= 7 and self._matches_algebra("E7"):
            yield from self._filter(self.get_e7(), seen_hashes)
        if self.rank_algebra >= 8 and self._matches_algebra("E8"):
            yield from self._filter(self.get_e8(), seen_hashes)

        # 4. C
        for r in range(2, self.rank_algebra + 1):
            if self._matches_algebra("C"):
                yield from self._filter(self.get_cn(r), seen_hashes)

        # 5. B
        for r in range(3, self.rank_algebra + 1):
            if self._matches_algebra("B"):
                yield from self._filter(self.get_bn(r), seen_hashes)

        # 6. F
        if self.rank_algebra >= 4 and self._matches_algebra("F4"):
            yield from self._filter(self.get_f4(), seen_hashes)

        # 7. G
        if self.rank_algebra >= 2 and self._matches_algebra("G2"):
            yield from self._filter(self.get_g2(), seen_hashes)

    @classmethod
    def get_templates(
        cls, rank_limit: int, algebra: Union[str, List[str]] = None
    ) -> Generator[Tuple[str, Quiver], None, None]:
        """
        Yields (name, quiver) for all minimal affine quivers up to limit.
        """
        temp_db = cls(rank_algebra=rank_limit, algebra=algebra, unique=True)

        # Priority order: A, D, E, C, B, F, G
        # 1. A
        for r in range(1, rank_limit + 1):
            if temp_db._matches_algebra("A"):
                yield f"A{r}^(1)", cls.get_an(r)

        # 2. D
        for r in range(4, rank_limit + 1):
            if temp_db._matches_algebra("D"):
                yield f"D{r}^(1)", cls.get_dn(r)

        # 3. E
        if rank_limit >= 6 and temp_db._matches_algebra("E6"):
            yield "E6^(1)", cls.get_e6()
        if rank_limit >= 7 and temp_db._matches_algebra("E7"):
            yield "E7^(1)", cls.get_e7()
        if rank_limit >= 8 and temp_db._matches_algebra("E8"):
            yield "E8^(1)", cls.get_e8()

        # 4. C
        for r in range(2, rank_limit + 1):
            if temp_db._matches_algebra("C"):
                yield f"C{r}^(1)", cls.get_cn(r)

        # 5. B
        for r in range(3, rank_limit + 1):
            if temp_db._matches_algebra("B"):
                yield f"B{r}^(1)", cls.get_bn(r)

        # 6. F
        if rank_limit >= 4 and temp_db._matches_algebra("F4"):
            yield "F4^(1)", cls.get_f4()

        # 7. G
        if rank_limit >= 2 and temp_db._matches_algebra("G2"):
            yield "G2^(1)", cls.get_g2()

    def count(self) -> int:
        """
        Count the total number of quivers in the database.
        
        Returns:
            int: Number of generated quivers.
        """
        return sum(1 for _ in self)

    def to_list(self) -> List[Quiver]:
        """
        Convert the database generator into a list.
        
        Returns:
            List[Quiver]: A list of all generated quivers.
        """
        return list(self)


class DynkinDiagram:
    """
    Database of Finite Dynkin Diagrams.
    
    Finite Dynkin diagrams are derived from Affine Dynkin diagrams by 
    removing the affine extension node.
    """

    @staticmethod
    def _remove_affine_node(q: Quiver, node_idx: int = 0) -> Quiver:
        """Helper to remove a node and return a new Quiver."""
        g = q.graph.copy()
        g.remove_node(node_idx)
        # Relabel nodes to be continuous 0...n-1
        mapping = {old: i for i, old in enumerate(sorted(g.nodes()))}
        new_g = nx.relabel_nodes(g, mapping)

        nodes = []
        for i in range(len(new_g)):
            nodes.append(new_g.nodes[i]["data"])

        edges = []
        for u, v, data in new_g.edges(data=True):
            edges.append((u, v, data.get("weight", 1)))

        return Quiver(nodes, edges)

    @staticmethod
    def get_an(n: int) -> Quiver:
        """
        Generate the finite Dynkin quiver of type A.
        
        Args:
            n (int): The rank of the algebra.
            
        Returns:
            Quiver: The quiver object corresponding to A_n.
        """
        # Finite A_n is a line of n nodes, ranks all 1
        nodes = [QuiverNode(rank=1) for _ in range(n)]
        edges = [(i, i + 1, 1) for i in range(n - 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_bn(n: int) -> Quiver:
        """
        Generate the finite Dynkin quiver of type B.
        
        Args:
            n (int): The rank of the algebra.
            
        Returns:
            Quiver: The quiver object corresponding to B_n.
        """
        # B_n finite. Affine B_n has n+1 nodes.
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_bn(n), node_idx=0
        )

    @staticmethod
    def get_cn(n: int) -> Quiver:
        """
        Generate the finite Dynkin quiver of type C.
        
        Args:
            n (int): The rank of the algebra.
            
        Returns:
            Quiver: The quiver object corresponding to C_n.
        """
        # C_n finite.
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_cn(n), node_idx=0
        )

    @staticmethod
    def get_dn(n: int) -> Quiver:
        """
        Generate the finite Dynkin quiver of type D.
        
        Args:
            n (int): The rank of the algebra.
            
        Returns:
            Quiver: The quiver object corresponding to D_n.
        """
        # D_n finite.
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_dn(n), node_idx=0
        )

    @staticmethod
    def get_e6() -> Quiver:
        """
        Generate the finite Dynkin quiver of type E6.
        
        Returns:
            Quiver: The quiver object corresponding to E_6.
        """
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_e6(), node_idx=0
        )

    @staticmethod
    def get_e7() -> Quiver:
        """
        Generate the finite Dynkin quiver of type E7.
        
        Returns:
            Quiver: The quiver object corresponding to E_7.
        """
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_e7(), node_idx=0
        )

    @staticmethod
    def get_e8() -> Quiver:
        """
        Generate the finite Dynkin quiver of type E8.
        
        Returns:
            Quiver: The quiver object corresponding to E_8.
        """
        # Affine node is index 0 (rank 1)
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_e8(), node_idx=0
        )

    @staticmethod
    def get_f4() -> Quiver:
        """
        Generate the finite Dynkin quiver of type F4.
        
        Returns:
            Quiver: The quiver object corresponding to F_4.
        """
        # Affine Node in F4^(1) is the first U(1) (index 0)
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_f4(), node_idx=0
        )

    @staticmethod
    def get_g2() -> Quiver:
        """
        Generate the finite Dynkin quiver of type G2.
        
        Returns:
            Quiver: The quiver object corresponding to G_2.
        """
        # Affine Node in G2^(1) is the U(1) with single weight (index 0)
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_g2(), node_idx=0
        )

    @classmethod
    def get_templates(
        cls, rank_limit: int, algebra: Union[str, List[str]] = None
    ) -> Generator[Tuple[str, Quiver], None, None]:
        """Yields (name, quiver) for finite Dynkin templates."""

        # Implementation similar to AffineDynkinQuivers.get_templates
        def matches(alg_type, search):
            if search is None:
                return True
            searches = [search] if isinstance(search, str) else search
            return any(alg_type.startswith(s) for s in searches)

        # Priority order: A, D, E, C, B, F, G
        # 1. A
        for r in range(1, rank_limit + 1):
            if matches(f"A{r}", algebra):
                yield f"A{r}", cls.get_an(r)

        # 2. D
        for r in range(4, rank_limit + 1):
            if matches(f"D{r}", algebra):
                yield f"D{r}", cls.get_dn(r)

        # 3. E
        if rank_limit >= 6 and matches("E6", algebra):
            yield "E6", cls.get_e6()
        if rank_limit >= 7 and matches("E7", algebra):
            yield "E7", cls.get_e7()
        if rank_limit >= 8 and matches("E8", algebra):
            yield "E8", cls.get_e8()

        # 4. C
        for r in range(2, rank_limit + 1):
            if matches(f"C{r}", algebra):
                yield f"C{r}", cls.get_cn(r)

        # 5. B
        for r in range(3, rank_limit + 1):
            if matches(f"B{r}", algebra):
                yield f"B{r}", cls.get_bn(r)

        # 6. F
        if rank_limit >= 4 and matches("F4", algebra):
            yield "F4", cls.get_f4()

        # 7. G
        if rank_limit >= 2 and matches("G2", algebra):
            yield "G2", cls.get_g2()
