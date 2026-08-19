import math
from typing import List, Dict, Union, Tuple

def dual_partition(partition: List[int]) -> List[int]:
    if not partition:
        return []
    dual = []
    max_val = partition[0]
    for i in range(1, max_val + 1):
        count = sum(1 for x in partition if x >= i)
        dual.append(count)
    return dual

class NilpotentOrbitCatalog:
    """
    Catalog of nilpotent orbits and their properties.
    
    Provides methods to calculate dimensions of nilpotent orbits for classical 
    and exceptional algebras, and to identify orbits from their Higgs Branch dimensions.
    """

    @staticmethod
    def dim_su(n: int, partition: List[int]) -> int:
        """Complex dimension of nilpotent orbit for su(N) given partition."""
        if sum(partition) != n:
            return -1
        dual = dual_partition(partition)
        return n**2 - sum(x**2 for x in dual)

    @staticmethod
    def dim_so(n: int, partition: List[int]) -> int:
        """Complex dimension of nilpotent orbit for so(N)."""
        if sum(partition) != n:
            return -1
        # Parity constraint for so(N): even parts must appear with even multiplicity
        from collections import Counter
        counts = Counter(partition)
        for part, count in counts.items():
            if part % 2 == 0 and count % 2 != 0:
                return -1
        dual = dual_partition(partition)
        odd_parts_count = sum(1 for x in partition if x % 2 != 0)
        return (n**2 - n - sum(x**2 for x in dual) + odd_parts_count) // 2

    @staticmethod
    def dim_usp(n_2: int, partition: List[int]) -> int:
        """Complex dimension of nilpotent orbit for usp(2N). n_2 is 2N."""
        if sum(partition) != n_2:
            return -1
        # Parity constraint for usp(2N): odd parts must appear with even multiplicity
        from collections import Counter
        counts = Counter(partition)
        for part, count in counts.items():
            if part % 2 != 0 and count % 2 != 0:
                return -1
        dual = dual_partition(partition)
        odd_parts_count = sum(1 for x in partition if x % 2 != 0)
        return (n_2**2 + n_2 - sum(x**2 for x in dual) - odd_parts_count) // 2

    @staticmethod
    def get_classical_partitions(n: int) -> List[List[int]]:
        """Generates all integer partitions of n."""
        def generate_partitions(n, max_val):
            if n == 0:
                yield []
                return
            for i in range(min(n, max_val), 0, -1):
                for p in generate_partitions(n - i, i):
                    yield [i] + p
        return list(generate_partitions(n, n))

    @staticmethod
    def identify_classical(algebra_type: str, n: int, target_dim: int) -> List[List[int]]:
        """
        Identifies classical nilpotent orbits by their dimension.

        Args:
            algebra_type (str): The classical algebra family ('A', 'B', 'C', 'D').
            n (int): The parameter characterizing the rank/size.
                - For A: size is N+1 for su(N+1).
                - For B: size is 2N+1 for so(2N+1).
                - For C: size is 2N for usp(2N).
                - For D: size is 2N for so(2N).
            target_dim (int): The target complex dimension of the orbit.

        Returns:
            List[List[int]]: A list of partitions corresponding to the matching orbits.
        """
        candidates = []
        partitions = NilpotentOrbitCatalog.get_classical_partitions(n)
        for p in partitions:
            if algebra_type == 'A':
                d = NilpotentOrbitCatalog.dim_su(n, p)
            elif algebra_type in ['B', 'D']:
                d = NilpotentOrbitCatalog.dim_so(n, p)
            elif algebra_type == 'C':
                d = NilpotentOrbitCatalog.dim_usp(n, p)
            else:
                continue
            
            if d == target_dim:
                candidates.append(p)
        return candidates

    @staticmethod
    def get_exceptional_orbits() -> Dict[str, Dict[str, int]]:
        """
        Returns a dictionary mapping exceptional algebra -> {Bala-Carter label: dimension}
        Dimensions are complex dimensions.
        (Only a partial list for F4, E6, E7, E8 based on common literature)
        """
        return {
            "G2": {
                "A1": 6,
                "~A1": 8,
                "G2(a1)": 10,
                "G2": 12
            },
            "F4": {
                "A1": 16,
                "~A1": 22,
                "A1+~A1": 28,
                "A2": 30,
                "~A2": 30,
                "A2+~A1": 34,
                "B2": 36,
                "~A2+A1": 36,
                "C3(a1)": 38,
                "F4(a3)": 40,
                "B3": 42,
                "C3": 42,
                "F4(a2)": 44,
                "F4(a1)": 46,
                "F4": 48
            },
            "E6": {
                "A1": 22,
                "2A1": 32,
                "3A1": 40,
                "A2": 42,
                "A2+A1": 46,
                "2A2": 48,
                "A2+2A1": 50,
                "A3": 52,
                "2A2+A1": 54,
                "A3+A1": 56,
                "D4(a1)": 58,
                "A4": 60,
                "D4": 60,
                "A4+A1": 62,
                "D5(a1)": 64,
                "A5": 64,
                "E6(a3)": 66,
                "D5": 68,
                "E6(a1)": 70,
                "E6": 72
            }
            # E7 and E8 can be added as needed
        }

    @staticmethod
    def identify_exceptional(algebra: str, target_dim: int) -> List[str]:
        candidates = []
        orbits = NilpotentOrbitCatalog.get_exceptional_orbits().get(algebra, {})
        for label, dim in orbits.items():
            if dim == target_dim:
                candidates.append(label)
        return candidates

    @staticmethod
    def identify_orbit(algebra_str: str, target_dim: int) -> List[str]:
        """
        Main entry point for identifying nilpotent orbits.
        
        Args:
            algebra_str (str): The algebra name (e.g., 'A2', 'B3', 'C4', 'D5', 'E6', 'F4').
            target_dim (int): The complex dimension of the orbit closure (often the Coulomb Branch dimension).

        Returns:
            List[str]: A list of strings representing the candidate partitions or Bala-Carter labels.
        """
        fam = algebra_str[0].upper()
        if fam in ['G', 'F', 'E']:
            labels = NilpotentOrbitCatalog.identify_exceptional(algebra_str.upper(), target_dim)
            return labels
        
        try:
            rank = int(algebra_str[1:])
        except ValueError:
            return []

        if fam == 'A':
            n = rank + 1
            parts = NilpotentOrbitCatalog.identify_classical('A', n, target_dim)
            return [str(p) for p in parts]
        elif fam == 'B':
            n = 2 * rank + 1
            parts = NilpotentOrbitCatalog.identify_classical('B', n, target_dim)
            return [str(p) for p in parts]
        elif fam == 'C':
            n = 2 * rank
            parts = NilpotentOrbitCatalog.identify_classical('C', n, target_dim)
            return [str(p) for p in parts]
        elif fam == 'D':
            n = 2 * rank
            parts = NilpotentOrbitCatalog.identify_classical('D', n, target_dim)
            return [str(p) for p in parts]
        
        return []
