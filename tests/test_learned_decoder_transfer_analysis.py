import numpy as np


def load_functions():
    import runpy
    from pathlib import Path
    return runpy.run_path(str(
        Path(__file__).resolve().parents[1]
        / "scripts" / "analyze_learned_decoder_geometry_transfer.py"))


def test_spearman_signs_are_correct():
    namespace = load_functions()
    spearman = namespace["spearman"]
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [40, 30, 20, 10]) + 1.0) < 1e-12


def test_performance_percentile_always_uses_higher_as_better():
    namespace = load_functions()
    percentile = namespace["performance_percentile"]
    reference = np.asarray([1.0, 2.0, 3.0, 4.0])
    assert percentile(4.5, reference, True) == 100.0
    assert percentile(0.5, reference, False) == 100.0
    assert percentile(0.5, reference, True) == 0.0
    assert percentile(4.5, reference, False) == 0.0

