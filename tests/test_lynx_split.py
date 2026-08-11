from murac.training.lynx import lynx_role


def test_lynx_role_is_item_stable() -> None:
    assert lynx_role("item", validation_ratio=0.2) == lynx_role(
        "item", validation_ratio=0.2
    )
