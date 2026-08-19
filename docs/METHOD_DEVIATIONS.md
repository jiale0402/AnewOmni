# 相对上游 AnewOmni 的方法改动(分子胶混合训练)

基线:`bytedance/AnewOmni@926e998`(MIT)。本工作是 **AnewOmni-based
molecular-glue mix-training protocol**,不是对原始训练流程的精确复现。

代码改动:对上游 13 个文件的修改 + 2 个新增文件(`source_aware_ledger.py`、
`data/source_aware_frozen.py`)。另有文档 4 份与实际运行配置 4 份。
`git diff <base>..HEAD` 可完整查看。
每条按:原版行为 / 我们的改动 / 改动原因 / 是否影响训练验证 / 如何测试。
Owner: Jiajia。

---

## MG-FINETUNE-001 — 整批复习(whole-batch rehearsal)

- **原版行为**:按原始 dynamic batch packing 组批。
- **我们的改动**:旧域样本以整批为单位插入,每个批次要么全部为合成
  样本,要么全部为旧域样本;比例按 optimizer update 计。
- **原因**:需要可核对的 old:new 曝光比例;批内混合会让实际比例隐式漂移。
- **是否影响验证**:不影响验证集构成;影响训练顺序与梯度组成。
- **测试**:冻结 ledger 逐批统计,实测比例为 **3.0000 / 4.0000 / 5.0000**
  (synthetic 批 2,240 条,old 批 6,720 / 8,960 / 11,200),与声明完全一致。
  比例计算使用精确 `Fraction`,不使用浮点。

## MG-DATA-002 — 合成集 1,781 / 188 切分

- **原版行为**:上游无此数据集。
- **我们的改动**:1,969 条合成分子胶切为 1,781 训练 + 188 留出。
- **时间与复用**:该切分于 2026-08-12 冻结,**先用于 VAE 阶段的实验**,
  其后被整批复习的 LDM 实验(V7)原样复用 —— 它不是为某一次训练临时构造的,
  两个阶段用的是同一份冻结索引。
- **原因**:需要一个可用于选 checkpoint 的留出集。
- **是否影响验证**:是。该留出集**与训练共享全部蛋白对**
  (188/188)与 98% 骨架,只能称 target-seen,不能称未见靶点泛化。
- **测试**:切分收据声明 `every_dev_pair_in_train: true`;独立重算复现。

## MG-DATA-003 — 真实分子胶 233 条按连通分量切分

- **原版行为**:上游无此数据集。
- **我们的改动**:233 条实验结构用 union-find 按四把身份钥匙(蛋白无序对、
  配体 InChIKey、规范异构 SMILES、compound_id)分组,组不拆开,切为
  real_dev 120 / real_confirmation 113。
- **原因**:防止同一复合物家族横跨两侧。
- **是否影响验证**:两侧在四个口径上交集均为 0;但两侧与**训练数据**
  的重合另见 `DATA_PROCESSING_REVIEW.md` 第 3 节。
- **测试**:收据内 `all_intersections_zero: true`,并经独立重算复现。

## MG-TRAIN-004 — V7 run 的同步验证与 RNG 隔离

**适用范围**:该机制用于 **V7 的 3:1 / 8e-7 run**
(`configs/actual_runs/v7_r3_lr8e7.train_config.json`,schema 为
`…_sync_producer.v1`)。**FRESH_V4 的 1:1 / 1e-6 run 保留异步 evaluator**
(schema 为 `…_async_producer.v3`,`producer_waits_for_evaluator = false`)。
因此不能把同步验证描述为所有运行的共同设置 —— 候选 A 与 C 出自异步那条 arm,
候选 E 出自同步这条。

V7 配置中声明同步的字段是 `validation_execution:
synchronous_same_process_same_gpu` 与 schema 名;同一份配置里
`producer_waits_for_evaluator` 记为 `null`,因为同步路径下没有独立的
evaluator 进程可等,该字段不适用。配置为运行时落盘的原始记录,未作改写。

- **原版行为**:异步 evaluator。
- **我们的改动**(仅 V7):训练进程内同步验证;验证前固定 `validation_seed`,
  全程 `torch.no_grad()`,验证前后保存/恢复 RNG 状态,结束时断言冻结
  参数未变、模型参数有限。
- **原因**:异步 evaluator 与 checkpoint 的对应关系不可审计。
- **是否影响验证**:使验证可复现;验证不触碰 optimizer/scheduler/梯度。
- **测试**:见 `trainer/abs_trainer.py` 中 `_seed_validation_rng`、
  `_assert_frozen_state_unchanged`。

## MG-TRAIN-005 — ledger 与 launch receipt 绑定

- **原版行为**:无。
- **我们的改动**:训练启动时校验 train ledger 的 SHA-256 与配置中
  `expected_train_ledger_sha256`、formal launch receipt 一致,不一致即拒跑。
- **原因**:保证"报告的批次顺序"就是"实际训练的批次顺序"。
- **是否影响验证**:否。
- **测试**:运行时断言 —— ledger SHA 与 launch receipt 不一致即拒绝启动。

## MG-TRAIN-007 — validation 的聚合口径

- **原版行为**:验证指标按 batch 等权取均值。
- **我们的改动**:按每个 batch 的 complex 数(`len(batch['lengths'])`)加权:
  `valid_metric = Σ(value × weight) / Σweight`。
- **原因**:各 batch 的 complex 数不同,等权 batch 均值会让小 batch 获得
  与大 batch 相同的权重。
- **是否影响验证**:**是,这改变了 validation 指标的定义**。本包与报告中所有
  validation loss 均为**按 complex 加权的均值**,不是等权 batch 均值,
  因此不能与上游原始 validation 数值直接逐点对比。
- **测试**:`trainer/abs_trainer.py` 中该聚合与 `total_weight` 的计算在同一处,
  非有限值会 fail-closed。

## 交付协议

本包交付的是 **old:new 混合训练**这一套协议,比例覆盖 1:1 / 2:1 / 3:1 / 4:1 / 5:1,
`source_aware_ledger.py` 的 curve points 定义到 p20。

## 测试

`tests/` 下是训练侧改动的 **toy / 不变量测试**,**不依赖集群数据、不依赖 GPU**,
`pytest tests` 可直接跑(10 项)。它们验证的是不变量的设计是否成立,
用等价的玩具实现表达,**不调用生产版 `source_aware_ledger.py` 或
`trainer/abs_trainer.py`**,因此不能替代完整的训练集成测试:

- `test_ledger_invariants.py` —— 冻结 ledger 的三条口径不变量:
  声明的 old:new 比例(1:1 / 3:1 / 4:1 / 5:1)与实际批次构成精确相等、
  每个批次单一来源(whole-batch rehearsal,批内不混合)、
  occurrence id 与批内 sample key 均无重复。
- `test_validation_does_not_update.py` —— validation 的三条不变量:
  前后模型参数与 optimizer state 完全不变、不留梯度;
  RNG 流被保存并还原,验证不扰动训练随机性;
  指标确为**按 complex 数加权**的均值而非等权 batch 均值(见 MG-TRAIN-007)。

benchmark 打分层另有 13 项测试,在交付包的 `benchmark/tests/`。

## 实际运行的配置

`configs/actual_runs/` 放了两份真实使用过的配置(路径已用
`<DATA_ROOT>` / `<OUTPUT_ROOT>` 占位):

- `v7_r3_lr8e7.*` —— 1,781 训练 + 188 留出协议(候选 E 出自这条 arm)
- `v4_r1_lr1e6.*` —— 1,969 全合成协议(候选 A / C 出自这条 arm)

每份含 `train_config.json`(比例、学习率、seed、base LDM 与 VAE 的绑定)与
`validation_plan.json`(各验证源的规模与 seed;逐样本索引已省略)。
上游默认的 `configs/train_ldm.yaml` 未被这些 run 使用。

## MG-EVAL-006 — 独立打分层(不在本包内)

生成质量的评测由一套独立打分层完成,**不属于对上游代码的修改**,因此不
包含在本仓库里。要点如下,便于对照结果:

- 上游 `evaluation/`(clash / posebuster / rmsd 等)**未作任何修改**。
- 指标全部使用标准实现:RDKit 的 QED / SA(Ertl–Schuffenhauer)/ LogP /
  Lipinski;PoseBusters 官方包,dock 配置去掉 `energy_ratio`,与上游
  `evaluation/posebuster.py::denovo_validity` 的约定一致(生成分子同时作为
  prediction 与 reference,pocket 作条件)。
- 因此 PoseBusters 结果表示"生成结构自身几何/化学是否自洽",**不是**
  "是否复现真实结合姿势"。
- 分母为冻结靶点数 × n_samples,生成失败保留在分母内;缺失值保留并记录
  错误,不静默丢弃。
- 与上游 helper 的一处差异:上游 `denovo_validity` 用裸 `except` 把异常
  静默记为 invalid,本打分层记为显式 error,故数值不等同于直接运行上游
  helper。
