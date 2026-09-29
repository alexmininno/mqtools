from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

def main():
    catalog = NilpotentOrbitCatalog.get_classical_partitions("A3")
    for part in catalog:
        dim = NilpotentOrbitCatalog.dim_su(part)
        print(f"Partition {part} -> Dimension {dim}")
        
    print("Test identify_orbit for dim 6 (which is A3 max orbit perhaps?)")
    print(NilpotentOrbitCatalog.identify_orbit("A3", 6))
    print(NilpotentOrbitCatalog.identify_orbit("A3", 4))
    print(NilpotentOrbitCatalog.identify_orbit("A3", 2))
    print(NilpotentOrbitCatalog.identify_orbit("A3", 0))

if __name__ == "__main__":
    main()
