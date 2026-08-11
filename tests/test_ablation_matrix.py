from murac.training.ablation import deep_merge


def test_deep_merge_preserves_undeclared_nested_values() -> None:
    base = {
        "controller": {"use_gru": True, "dropout": 0.1},
        "loss": {"damage": 1.0},
    }
    result = deep_merge(base, {"controller": {"use_gru": False}})
    assert result == {
        "controller": {"use_gru": False, "dropout": 0.1},
        "loss": {"damage": 1.0},
    }
    assert base["controller"]["use_gru"] is True
