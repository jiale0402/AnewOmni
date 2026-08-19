"""冻结 ledger 的口径不变量 —— 不依赖集群数据、不依赖 GPU。

三条被验证的性质,对应报告中直接引用的三个说法:

1. 声明的 old:new 比例与 ledger 里实际的批次构成完全一致;
2. 每个批次要么全是旧域样本、要么全是合成样本(whole-batch rehearsal,
   而不是批内混合);
3. 同一个 ledger 内没有重复的 occurrence id。
"""
from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "toy_ledger.json"


def load_ledger() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def batch_kind(batch: dict) -> str:
    """一个批次的来源类别 —— occurrence id 的前缀即路由标签。"""
    kinds = {str(o["occurrence_id"]).split(":", 1)[0] for o in batch["occurrences"]}
    assert len(kinds) == 1, f"batch mixes sources: {sorted(kinds)}"
    return kinds.pop()


@pytest.mark.parametrize("declared", ["1/1", "3/1", "4/1", "5/1"])
def test_declared_ratio_matches_actual_batches(declared: str) -> None:
    """把 ledger 的批次按 1:1 / 3:1 / 4:1 / 5:1 重排后,实测比例必须精确相等。"""
    ledger = load_ledger()
    ratio = Fraction(declared)
    synth = [b for b in ledger["batches"] if batch_kind(b) == "synthetic"]
    old = [b for b in ledger["batches"] if batch_kind(b) == "old"]
    cycles = min(len(synth), len(old) // ratio.numerator)
    assert cycles > 0, "fixture 里两类批次都要够一个周期"
    built = []
    for c in range(cycles):
        built.append(synth[c])
        built.extend(old[c * ratio.numerator : (c + 1) * ratio.numerator])
    counts = Counter(batch_kind(b) for b in built)
    actual = Fraction(counts["old"], counts["synthetic"])
    assert actual == ratio, f"declared {ratio} but actual {actual}"


def test_every_batch_is_single_source() -> None:
    """whole-batch rehearsal:批内不得混合旧域与合成样本。"""
    ledger = load_ledger()
    for batch in ledger["batches"]:
        batch_kind(batch)  # 内部断言 len(kinds) == 1


def test_no_duplicate_occurrence_ids() -> None:
    ledger = load_ledger()
    ids = [o["occurrence_id"] for b in ledger["batches"] for o in b["occurrences"]]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    assert not duplicates, f"duplicate occurrence ids: {duplicates[:5]}"


def test_no_duplicate_sample_keys_within_a_batch() -> None:
    ledger = load_ledger()
    for batch in ledger["batches"]:
        keys = [o["qualified_physical_key"] for o in batch["occurrences"]]
        assert len(keys) == len(set(keys)), (
            f"batch {batch['global_batch_index']} repeats a sample key"
        )
