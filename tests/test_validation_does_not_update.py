"""validation 不得改变模型或 optimizer —— toy 复现训练循环里的那段不变量。

对应 `trainer/abs_trainer.py` 中的做法:验证前固定 validation seed、
全程 `torch.no_grad()`、验证前后保存并恢复 RNG 状态。这里用一个玩具模型
把同一套不变量单独测出来,不需要 GPU、数据集或集群。
"""
from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")


def _toy():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return model, opt


def _capture_rng():
    return {"python_cpu": torch.random.get_rng_state()}


def _restore_rng(state):
    torch.random.set_rng_state(state["python_cpu"])


def _validation_pass(model, batches, seed=20260805):
    """训练循环里那段验证的等价物。"""
    saved = _capture_rng()
    torch.manual_seed(seed)
    total = weight_total = 0.0
    model.eval()
    with torch.no_grad():
        for x, w in batches:
            metric = model(x).mean()
            assert torch.isfinite(metric).item(), "non-finite validation metric"
            total += metric.item() * w
            weight_total += w
    model.train()
    _restore_rng(saved)
    return total / weight_total


def test_validation_leaves_parameters_and_optimizer_untouched():
    torch.manual_seed(0)
    model, opt = _toy()
    # 先走一步真实更新,让 optimizer 里有非空状态
    loss = model(torch.randn(8, 4)).mean()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    before_params = copy.deepcopy(model.state_dict())
    before_opt = copy.deepcopy(opt.state_dict())

    batches = [(torch.randn(3, 4), 3), (torch.randn(5, 4), 5)]
    _validation_pass(model, batches)

    after_params = model.state_dict()
    assert set(before_params) == set(after_params)
    for k in before_params:
        assert torch.equal(before_params[k], after_params[k]), f"validation changed {k}"
    after_opt = opt.state_dict()
    assert set(after_opt["state"]) == set(before_opt["state"])
    for pid, st in before_opt["state"].items():
        for key, val in st.items():
            now = after_opt["state"][pid][key]
            if torch.is_tensor(val):
                assert torch.equal(val, now), f"validation changed optimizer {key}"
            else:
                assert val == now, f"validation changed optimizer {key}"
    assert before_opt["param_groups"] == after_opt["param_groups"]
    assert all(p.grad is None for p in model.parameters()), "validation left gradients"


def test_validation_restores_rng_stream():
    torch.manual_seed(0)
    model, _ = _toy()
    batches = [(torch.randn(2, 4), 2)]  # 先造好,避免构造本身消耗 RNG

    torch.manual_seed(1234)
    expected = torch.randn(3)

    torch.manual_seed(1234)
    _validation_pass(model, batches)
    after = torch.randn(3)

    assert torch.equal(expected, after), "validation perturbed the training RNG stream"


def test_validation_metric_is_complex_weighted_not_batch_mean():
    """本项目的 validation 指标按 complex 数加权,不是等权 batch 均值。"""
    torch.manual_seed(0)
    model, _ = _toy()
    b1, b2 = (torch.randn(1, 4), 1), (torch.randn(9, 4), 9)
    with torch.no_grad():
        v1 = model(b1[0]).mean().item()
        v2 = model(b2[0]).mean().item()
    weighted = (v1 * 1 + v2 * 9) / 10
    equal = (v1 + v2) / 2
    got = _validation_pass(model, [b1, b2])
    assert abs(got - weighted) < 1e-6
    if abs(weighted - equal) > 1e-9:
        assert abs(got - equal) > 1e-9, "两种口径应可区分"
