from murac.inference.accounting import aggregate_costs
from murac.schemas import CostLedger


def test_complete_cost_accounting() -> None:
    row = CostLedger(
        reasoning_tokens=100,
        answer_tokens=5,
        llm_ms=20,
        feature_ms=1,
        controller_ms=0.5,
        synchronization_ms=0.5,
        queue_ms=3,
        peak_memory_bytes=1024,
        energy_joules=4,
    )
    assert row.total_tokens == 105
    assert row.service_ms == 22
    assert row.end_to_end_ms == 25
    assert aggregate_costs([row])["p99_end_to_end_ms"] == 25
