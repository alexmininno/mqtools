from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs


def test_u1_n_flavors():
    print("\n--- Testing U(1) with 2 flavors ---")
    an1 = AffineDynkinQuivers.get_an(1)
    order = 2

    print("Computing Higgs HS...")
    start = time.time()
    res = hilbert_series_higgs(an1, order=order, as_list=True)
    end = time.time()
    print(f"Result: {res} | Time: {end-start:.4f}s")

    expected = [1, 3, 5]
    assert res[:3] == expected, f"U(1) test failed! Got {res}, expected {expected}"


def test_a2_affine():
    print("\n--- Testing A2 Affine ---")
    quiver = AffineDynkinQuivers.get_an(2)
    order = 2

    print("Computing Higgs HS...")
    start = time.time()
    res = hilbert_series_higgs(quiver, order=order, as_list=True)
    end = time.time()
    print(f"Result: {res} | Time: {end-start:.4f}s")

    expected = [1, 1, 1]
    assert res[:3] == expected, f"A2 test failed! Got {res}, expected {expected}"


def test_e6_affine():
    print("\n--- Testing E6 Affine ---")
    quiver = AffineDynkinQuivers.get_e6()
    order = 1

    print("Computing Higgs HS...")
    start = time.time()
    res = hilbert_series_higgs(quiver, order=order, as_list=True)
    end = time.time()
    print(f"Result: {res} | Time: {end-start:.4f}s")

    expected = [1, 0]
    assert res[:2] == expected, f"E6 test failed! Got {res}, expected {expected}"


if __name__ == "__main__":
    try:
        test_u1_n_flavors()
        test_a2_affine()
        test_e6_affine()
        print("\nAll tests passed successfully!")
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
