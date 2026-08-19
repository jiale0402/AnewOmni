# 推荐的三个 checkpoint

## 包里放了什么

`checkpoints/` 里是**我们训练得到的 LDM 权重增量**,每个约 283 MB:

```
checkpoints/
  v4_r1_p5_published.ldm_only.state_dict.pt   ← A,默认交付
  v4_r1_p1.ldm_only.state_dict.pt             ← C,备选
  r3lr8e7_p5.ldm_only.state_dict.pt           ← E,方法学对照
  ldm_only_manifest.json                      ← 三者的张量数、字节数与 SHA-256
```

**不含 VAE**。三个 checkpoint 训练时 VAE 全程冻结,内嵌的 327 个 VAE 张量与
上游官方 VAE 逐一相等(已逐个 `torch.equal` 核对,记录在 manifest 里),
因此重复分发三份相同的 VAE(每份 293 MB)没有意义,已剥离。

## 底座从上游公开发布获取

上游在 GitHub 公开发布了完整权重,其中**已经包含我们所用的 base LDM 与官方 VAE**:

```bash
wget https://github.com/bytedance/AnewOmni/releases/download/init/model.ckpt
```

我们核对过:该发布文件是一个 `Confidence` 包装,把它的键去掉 `base_model.`
前缀后,得到 **629 个键,与我们的 base LDM 逐一完全相同**,其中含 327 个
`autoencoder.*` 张量(即官方 VAE)。所以不需要我们另行提供底座。

## 组装成可运行的模型

```python
import torch

release = torch.load("model.ckpt", map_location="cpu", weights_only=False)
base = {k[len("base_model."):]: v
        for k, v in release.state_dict().items()
        if k.startswith("base_model.")}          # 629 键 = base LDM(含官方 VAE)

ours = torch.load("checkpoints/v4_r1_p5_published.ldm_only.state_dict.pt",
                  map_location="cpu")             # 302 键 = 我们训练过的部分
base.update(ours)                                 # VAE 部分保持官方原样
```

把 `base` 加载进 `LDMMolDesignClean` 实例(`strict=True`,零缺失零多余)即可,
`generate.py` 需要的是完整模型对象。

## 三个候选

| | 标识 | old:new | 学习率 | checkpoint | 定位 |
|---|---|---|---|---|---|
| A | `v4_r1_p5_published` | 1:1 | 1e-6 | p5 / step 1240 | **默认交付**。QED 与干净子集双第一;已是对外发布的那个 |
| C | `v4_r1_p1` | 1:1 | 1e-6 | p1 / step 248 | 备选。五项里四项区间不跨 0,标准学习率、跑满一遍合成数据 |
| E | `r3lr8e7_p5` | 3:1 | 8e-7 | p5 / step 2240 | 方法学对照。唯一出自 1,781+188 协议,带独立留出集 |

A 与次优候选头对头比较:8 项里 7 项无差异,唯一有差异的一项 A 更好,
因此换 checkpoint 没有统计依据。
