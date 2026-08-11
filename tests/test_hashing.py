from murac.hashing import canonical_json, sha256_json, sha256_text
from murac.reproducibility import shard_values


def test_canonical_json_is_order_independent() -> None:
    assert canonical_json({"b": 2, "a": 1}) == '{"a":1,"b":2}'
    assert sha256_json({"b": 2, "a": 1}) == sha256_json({"a": 1, "b": 2})


def test_sha256_text_known_value() -> None:
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_shard_values_is_disjoint_and_complete() -> None:
    values = list(range(11))
    shards = [shard_values(values, shard_index=index, shard_count=3) for index in range(3)]
    assert sorted(value for shard in shards for value in shard) == values
    assert set(shards[0]).isdisjoint(shards[1])
