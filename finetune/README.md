# 微调训练代码

结构：**公共训练循环 + 模型适配器 + 可组合的训练成分**，每个方法由一份配置文件描述（「训练代码重构」#86）。
优先级：可追溯 > 可读 > 好扩展。

## 接入方式

- **不用 Lightning 训练框架**。AnyMatch 与 MINIMA 的训练代码是上游模型 + 依赖深度 / 位姿 GT 的损失和数据加载器，我们用不上；直接复用 baseline 的适配器构造网络，自己写训练循环（#25、#64）。
- **训练的网络就是评测的网络**：模型适配器复用 `baselines/adapters/`，ckpt 存成适配器能直接读的格式，评测走原链路：
  `baselines.match <推理配置> --weights <ckpt> --name <名字>` → `baselines.fit` → `workbench eval`。
- 原始影像到网络输入的映射和统一的仿射 RANSAC 在 `moonlib/`，baseline 推理与训练共用。

## 模块

| 模块 | 作用 |
|---|---|
| `train.py` | 公共训练循环：读配置 → 建模型、数据、各成分 → 每步按登记顺序求各成分损失、求和、反向 → 写 `log.jsonl`、ckpt、`args.json` |
| `dist.py` | 单机多卡数据并行（`[run] ddp = N`，#226）：torchrun 起 N 个进程，每卡每步 1 个 batch，全部反向之后各卡梯度取平均再做同一次更新；日志、存档、`halt.json` 只由 0 号进程写，各卡参数与 0 号卡的差记进 `ddp_sync.jsonl` |
| `config.py` | 读 `runs/<id>/configs/<方法>.toml`、同实验内 `base` 继承、展开默认值、校验（未知的表或键直接报错） |
| `optim.py` | 优化配方：AdamW、warmup + const / cosine、梯度累积、裁剪；RoMa 用 GradScaler |
| `models/loftr.py` | AnyMatch-LoFTR：模块保持 `eval()`、只开梯度（原因见 docstring） |
| `models/roma.py` | AnyMatch-RoMa（minmax 输入）：只训 decoder（可解冻 VGG），BN 保持 eval |
| `parts/pseudo.py` | `[pseudo]` 离线伪标签监督：LoFTR 按上游监督形式（粗级 focal + 细级 l2_with_std），RoMa 按 RoMa 原损失，GT 换成伪仿射 |
| `parts/cexp.py` | `[cexp]` 粗级 ±1 期望：当前模型 RANSAC 内点 +1、外点 `r_out`；`placebo` 为随机分数对照 |
| `parts/neg.py` | `[neg]` 负样本对：SAR 换成其他 ROI 的，并入同一次前向，由 `[cexp]` 给分 |
| `parts/rloo.py` | `[rloo]` 粗级锚点采样 + 策略梯度（RoMa）：每格按 `gm_cls` 抽锚点、细化照推理跑，每对 G 份，reward 为 r1 逐格分级残差 / ncc 整对灰度 NCC / rand 随机对照 / ref 以正常推理的仿射为参照、逐格按距离给粗匹配位置打分（`shape` 选奖励形式：`ripe` RIPE++ 分级原式 / `clip` 截平 / `gauss` 高斯核 / `cauchy` 1/(1 + ½(d/δ)²)，单精度下不下溢，长度参数 `delta`、`tau`）；权重为 RLOO 留一优势（`baseline = "loo"`）或直接用 reward（`"none"`，RIPE++ 式）；`levels` 列出细化中加高斯噪声的级（16、8、4、2、1 的子集，σ = `k` × 尺度，每级逐像素打分、各自 RLOO，#192、#197；形式取 `fine_shape`，空则同 `shape`），空则细化照推理跑；`fine_mode` 选细化训练方式：`chain` 整链抽签（默认）/ `grad` 沿正常推理轨迹对各级奖励求精确梯度（诊断）/ `local` 每级从正常推理的输入抽 `fine_group` 次、各级独立 RLOO（#201），`cos_every` > 0 时每隔几步记 local 与 grad 梯度的余弦相似度；`frozen_ref = true` 时参照取训练开始时模型的冻结副本（#202），当前模型的仿射只记录（`d_cur`、`ref_gap`）；`frame_mask = true` 时自估仿射把格子中心映射到 SAR 画面外或补零区的格子优势置零，`cert_bce` > 0 时粗级 certainty 对这张画面内掩码加 BCE（照 RoMa 原损失，权重 0.01 同 `[pseudo]`，#212）；不让参照跑偏（#216）：`ref_ema` = τ > 0 时参照取可训练参数的滑动平均（EMA 参照，可与 `frame_mask`、`cert_bce` 同用，掩码由EMA 参照给出），`gate = true` 时参照仿射的面积倍数不在 [`gate_det_lo`, `gate_det_hi`]、奇异值比 < `gate_sv` 或画面内格子比例 < `gate_in` 的对这一步不学，`spread` = λ > 0 时加格子分散约束 λ·max(0, `spread_h0` − H(p̄))；`mp_n` > 0 时做多扰动互相核对（#217）：在已扰动的 SAR 上再施加 `mp_n` 个已知随机仿射（`mp_shift`、`mp_rot`、`mp_scale`、`mp_disk`），各自正常推理、拟合仿射后换算回原 SAR 坐标，连同原图共 `mp_n` + 1 个估计，逐格中位数再拟合成仿射作参照，两两格心平均距离的最大值超过 `mp_thr` px（或有拟合失败）时这对图优势置零，不与 `ref_ema` 同用；`screen` = 门槛 > 0 时做样本筛选（#245）：每取到一对图先由参照模型（`ref_ema` 或 `frozen_ref`）推理、拟合参照仿射，内点数 ÷ `num` 低于门槛的对不学、不抽签，接着取下一对，直到每张卡都有一对过门槛的才更新（`finetune/train.py` 的 `screened`），每对的内点比例写进 `ckpt/<方法>/screen_r<卡>.jsonl`；`occ = true` 时加遮挡约束奖励（#249）：每对另生成 1 个遮挡版本（光学图上边长 `occ_side` 原网格 px 的正方形、位置每步随机，SAR 上遮住它经参照仿射的像，填本图均值、标准差的高斯噪声），当前模型在它上面照原图抽签（粗级与细化各级），对原图的参照仿射打分，光学被遮处不打分；总损失 = 现有项 + `occ_w` × 新项，成分内部分开反向、日志记两项的梯度范数（`main_gn`、`occ_gn`，`occ_coef` 为让两者 1:1 的系数），`occ_w = 0` 时只量不学；只配 `fine_mode = "grad"` / `"local"`、`[optim] batch = 1`、`accum = 1`；`cyc = true` 时加正反向互逆约束奖励（#255，`parts/rloo_cyc.py`）：另加反向一遍（SAR 第一、光学第二），参照模型在反向上拟合反向参照仿射；正向样本的落点经反向参照映回光学、反向样本的落点经正向参照映回 SAR，离出发位置的距离按现有奖励形状打分；总损失 = 现有项 + `cyc_w` × 新项，同 `occ` 在成分内部分开反向、记 `main_gn`、`cyc_gn`、`cyc_coef`，`cyc_w = 0` 时只量不学；只配 `ref_ema` 或 `frozen_ref`、`fine_mode = "local"`、`[optim] batch = 1`、`accum = 1`；`erase_cert = true` 时加被擦除区域可信度约束（#256，`finetune/parts/rloo_erase.py`）：参照仿射把光学格子 / 像素映到 SAR 被擦处（`[aug] erase` 的掩码）的，从画面内掩码里去掉，即可信度目标为 0（`cert_bce`、`fine_cert_bce`）、优势置零（`frame_mask`、`fine_mask`），不新增损失项；日志记被擦处 / 未擦处的可信度损失与平均可信度（`l_cert_e`、`l_cert_u`、`cert_e`、`cert_u`，细化级加 `_<尺度>`）与被擦处占画面内的比例 `era_frac`；`selfpair = true` 时加同模态自配对约束奖励（#254，实现在 `parts/rloo_self.py`）：每对另造 1 对（各一半概率取光学图或扰动前的 SAR，记为 X；与它经已知随机仿射 T3 变换后的版本配对，T3 的平移圆盘半径 `selfpair_shift`、旋转 `selfpair_rot`、缩放 `selfpair_scale`，默认同难版扰动），当前模型在这一对上照原图抽签，粗级与细化各级按 T3 打分，画面外照现有项处理；总损失 = 现有项 + `selfpair_w` × 新项，日志记 `main_gn`、`sp_gn`、`sp_coef`，`selfpair_w = 0` 时只量不学；限制同 `occ`，不与 `occ`、`cyc` 同用；`eqv = true` 时加已知扰动等变约束奖励（#253，`parts/rloo_eqv.py`）：每对在已扰动的 SAR 上再施加一个已知随机仿射 T2（`eqv_rot`、`eqv_scale`、`eqv_shift`，平移在圆盘内），当前模型在变换后的一版上照原图抽签，对 T2∘参照仿射打分；系数 `eqv_w`、梯度测量与配置限制同 `occ`（日志 `main_gn`、`eqv_gn`、`eqv_coef`），不与 `occ`、`sim`、`cyc`、`selfpair` 同用 |
| `parts/aug.py` | `[aug]` 已知随机扰动：SAR 已知仿射（标签随之变换）、光度扰动；实现在 `augment.py` |
| `data.py` | `PairSet`：一个 split 的全部 patch 对，可带负样本对与扰动 |
| `geom.py` | 坐标约定与仿射小工具 |
| `label.py`、`label_from_raw.py`、`refine_labels.py` | 打离线伪标签（模型推理 / 已有点对）、标签的整体平移修正 |
| `negpairs.py` | 负样本对上的恒等匹配诊断，驱动用它逐 ckpt 监控 |

没有搬过来的训练信号（需要时从 git 历史找回，最后一版在本重构之前的 main，commit `8de0e03`）：在线伪标签（含细级以 RANSAC 仿射为目标的 l2）、细级逐匹配 RL、细级共同平移 RL、L2-SP、人为注入偏移、只训细级模块。

## 配置

每个方法一份 `runs/<id>/configs/<方法>.toml`。**出现哪个成分的表就用哪个成分**，表里只写与默认不同的参数；读配置就知道这个方法由哪些成分组成。

```toml
# runs/E7/configs/Q4a.toml
[model]
name = "loftr"          # loftr | roma

[optim]
steps = 4000

[run]
save_every = 500

[cexp]
r_out = -0.25

[neg]
```

```toml
# runs/E7/configs/Q4a_photo.toml：同一实验内继承，只写差别
base = "Q4a"

[aug]
geo = false
```

- 全部键与默认值：`[model]` 见 `models/*.py` 的 `PARAMS`，`[optim]`、`[run]` 见 `config.py` 的 `OPTIM`、`RUN`（模型可覆盖，如 RoMa 的 `wd = 0.01`），各成分见 `parts/*.py` 的 `PARAMS`、`MODELS`。
- `base` 只能写同一实验 `configs/` 下另一个配置的名字；文件名以 `_` 开头的只给别人当 base，驱动不单独跑它。
- 新行为只能通过新增参数开启，默认值保持旧行为。修 bug 例外，但在 commit 和受影响实验的 notes 里写明。
- `configs/finetune/` 里是旧方法（S1、Q4、P8、M4、M7）按新格式的改写，用于核对和当模板，不是实验记录。
- 展开配置看效果：`python -c "from finetune import config; import json; print(json.dumps(config.load('runs/E7/configs/Q4a.toml'), indent=1))"`。

加一个新的训练成分：在 `parts/` 下新建一个文件（`PARAMS`、`MODELS`、`fill`、`check`、`data_kw`、`Term`，见 `parts/__init__.py`），登记进 `PARTS`。加一个新底座：在 `models/` 下新建适配器并登记进 `MODELS`。

## 训练（154 / 126 / 150 / A6000，loftr 环境）

在本票的 worktree 里用驱动跑：`GPU=<空卡> /opt/envs/loftr/bin/python scripts/finetune/run.py runs/<id>`。它逐个领取 `configs/` 里的方法：训练 → 逐 ckpt 在 Val 上评测 → 按 Val 峰值补评 Test → 写成正式记录。流程见 `.claude/skills/server/SKILL.md`，产物布局见 `.claude/skills/records/formats.md`「训练产物」。

多卡时给 `GPU` 传入逗号分隔的卡号，数量须与 `[run] ddp` 一致。用 `--method <方法>` 指定一个方法；追加 `--train-only` 可单独训练，之后用一张卡和 `--eval-only` 评测。

实验下所有方法采用 `exp.toml` 的 `data_version`。Moon-v1 继续默认按有标注 Val 的 AUC@5 选存档。Moon-v2 的方法配置设 `[run] select = "val_inlier_mean"`，使用 Train 训练，并保留 `sweep = "all"`。驱动扫完整的无标注 Val，记录各候选的内点率均值和中位数，只用选中的 checkpoint 评正式 Test。Moon-v2 的 Test 含历史开发阶段使用过的原 Val。

单独训练（调试）：`python -m finetune.train runs/<id>/configs/<方法>.toml --out <目录> [--stop-at N]`；`--stop-at` 提前停下，lr 调度仍按配置的总步数。

只训一段、从中间续训（#209）：`[run] stop_at` 与 `--stop-at` 相同；`save_optim = true` 时 ckpt 另存续训状态（AdamW、GradScaler、随机数、数据顺序），`resume = "<ckpt 路径>"` 从这样的 ckpt 接着训（只支持第一个 epoch 内的存档）。`sweep = "last"` 只评最后一个存档的 Val，`sweep = "last_test"` 评最后一个存档的 Val 和 Test。

提前停（#221）：`halt_above = {d_ref = 100.0}`、`halt_below = {in_frame = 0.5}` 让某个日志量最近 `halt_window`（默认 50）个记录的中位数越线时停训，写 `ckpt/<方法>/halt.json`。`save_on_halt = true` 时额外保存停训步的权重。成分的逐步记录写在 `ckpt/<方法>/trace/`（`finetune/trace.py`，RLOO 的见 `parts/rloo_trace.py`）。

末次评测可启用 `rolling_checkpoint = true`。训练中的周期存档原子替换 `latest.pt`，文件内记录 `snapshot_step`。指定步和末次存档继续写入各自的 `ckpt_<步>.pt`。

`[rloo] fine_policy_levels` 可在 `fine_mode = "local"` 或 `"grad"` 且启用细化置信度 BCE 时单独指定位置奖励的层级。位置奖励默认覆盖 `levels`，填 `[]` 可关闭细化位置奖励。细化置信度 BCE 继续覆盖 `levels`，正常推理继续跑完整细化链。

`[rloo] rft = true`（#326）在 `reward = "ref"`、`fine_mode = "local"` 下对每个位置用原奖励从本组样本中选一个监督目标。最高分并列时取最先采样的，全同分时跳过。粗级用采样温度下的交叉熵，细级用固定胜出坐标的平方误差除以两倍采样方差。画面外与跳过位置的损失为零，平均仍除以全空间网格大小。训练日志逐尺度记录组数、全同分数、总跳过数及有效胜出的原始奖励直方图。直方图在 [0, 1] 上等宽分成十档，另记恰为 0、低于 0 和高于 1 的计数。

## 单独评测一个 ckpt（loftr 环境）

`run.py` 之外手工评测时，原始点对也放进实验目录（不进 git）：

```bash
export MOON_DATA=/remote-home/xufang/YGC/dataset/Moon MOON_DATA_V2=/remote-home/xufang/YGC/dataset/Moon-v2
export MOON_WEIGHTS=/remote-home/xufang/YGC/weights
CUDA_VISIBLE_DEVICES=<空卡> nice -n 10 /opt/envs/loftr/bin/python -m baselines.match configs/baselines/anymatch_loftr.json \
    --run runs/<id> --split val --weights runs/<id>/ckpt/<m>/ckpt_<step>.pt --name <m> --out runs/<id>/sweep/<m>/match
/opt/envs/wb/bin/python -m baselines.fit runs/<id>/sweep/<m>/match/<m> --split val --run runs/<id>
```
