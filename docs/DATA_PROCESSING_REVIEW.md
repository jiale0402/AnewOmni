# 数据处理审查报告

本文件报告本次混合训练实验的数据切分与泄漏审计结果。**精确行级重合与
cluster 级重合分开报告,不以行级干净代替 cluster 级干净。**

## 1. 数据构成

| 角色 | 来源 | 规模 |
|---|---|---|
| 新域训练 | MG-PDB / MGBench(Zenodo 17130781)复合物的 AF3 预测结构 | 1,969 条,训练用 1,781 |
| 新域留出 | 同上 | 188 条(SyntheticDev) |
| 真实分子胶验证 | MGBench 实验结构 | real_dev 120 / real_confirmation 113 |
| 旧域复习 + 旧域验证 | biolip / siu / crossdocked / pdbbind_refined / pdbbind_other / protfrag / pepbench / sabdab | 训练视图共 5 个池;验证每源 100–400 条 |

## 2. 精确行级:干净

所有索引两两交集为 0;四条 arm 的冻结 ledger 逐条流式核对,实际消费
**恰好 1,781 个合成训练 id、0 个 SyntheticDev id、0 个真实分子胶 id**。
旧域训练池与旧域验证索引的样本 id 交集同样为 0。

## 3. Cluster 级:存在重合,分三处如实报告

### 3.1 SyntheticDev 是 target-seen,不是 unseen

188 条留出样本中,**188/188 的蛋白对**、**185/188 的 Bemis–Murcko 骨架**
在 1,781 条训练样本里出现过;化学身份(compound_id、配体分子图、
InChIKey)则是真正留出的。切分收据自身声明
`every_dev_pair_in_train: true`,目录名即 `synth_target_seen_v1`。
**因此 SyntheticDev 只能解释为 target-seen validation,不能作为未见靶点
泛化的证据。**

### 3.2 真实分子胶验证集与合成训练存在靶点重合

合成训练集仅覆盖 **68 个蛋白 / 50 个蛋白对**(靶点空间很窄)。按 UniProt
无序对口径:

| | n | 蛋白对已在训练 | 单蛋白重合 | 完全未见 |
|---|---:|---:|---:|---:|
| real_dev | 120 | 27 | 39 | 54 |
| real_confirmation | 113 | 40 | 23 | 50 |

### 3.3 旧域训练数据包含真实分子胶验证集的同一 PDB 结构(最重要)

旧域训练视图合计覆盖 51,416 个 PDB 条目。真实分子胶验证集中:

| | n | PDB 出现在旧训练视图 | 两项都干净(未见靶点 且 PDB 未出现) |
|---|---:|---:|---:|
| real_dev | 120 | 36 | **37** |
| real_confirmation | 113 | 36 | **26** |

合计 233 条中 76 条的 PDB 号出现在旧域训练视图内,其中 67 条经 ledger
确认被实际消费。典型例子:`6SJ7`、`6UD7`(DCAF15/RBM39)同时存在于
real_confirmation 与 biolip 视图。**因此真实分子胶验证指标不得整体宣称
为未见结构泛化;所有结论按上表分层报告。**

### 3.4 旧域验证与旧域训练的序列重合(按源分层)

行级交集为 0,但验证样本中蛋白序列曾在训练池出现过的条数:
siu **100/100**、pdbbind_refined 16、crossdocked 13、pdbbind_other 6、
pepbench 5;biolip、protfrag、sabdab 为 **0**。siu 本身是同蛋白多配体
数据集,该结果符合其性质,应描述为 same-protein / held-out complex。

## 4. 无法确定的事项(不作排除声明)

1,969 条合成结构由上游 MGTbind 服务用 AlphaFold3 生成,**只保留了模型
输出,未保留模板 / MSA / seed 等作业输入**。因此"233 条实验结构是否
曾作为 AF3 模板"无法从现有数据判定。本报告不声称已排除该可能。
