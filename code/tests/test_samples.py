from audit.samples import run


def test_worked_examples():
    stats, misses = run()
    assert not misses
    assert stats["cases"] == 37
    for key in [
        "allocation",
        "arithmetic",
        "balance",
        "feasible_match",
        "metric_coverage",
        "release_review",
    ]:
        assert stats[key] == stats["cases"]
    for key in ["primary", "secondary", "guard"]:
        assert stats[key] == stats["pairs"]
    assert stats["counts"] == stats["count_pairs"]
