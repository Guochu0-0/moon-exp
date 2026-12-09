"""粗级锚点采样 + RLOO 策略梯度（「【RoMa·RL】首批实验」#169；策略形式、算法与 reward 见 #165，开跑前检查 #168）。

策略：RoMa 粗级（尺度 16，560 输入时 40×40 格）每格对 64×64 = 4096 个锚点的分类 logits（gm_cls）就是一个类别分布。
推理取 mode，再用 mode 与上下左右 4 个邻居锚点的概率加权平均出粗 warp（romatch cls_to_flow_refine）。训练时每格按
softmax(gm_cls / temp) 独立抽一个锚点 k，把 mode 换成 k、其余照旧算出粗 warp，再按推理同款跑尺度 16…1 的细化
（细化不加噪声、不求梯度），得到一份尺度 1 的 warp 与 certainty。每对抽 group 份。
log π = Σ_格 log softmax(gm_cls / temp)[k]。梯度只经 gm_cls 回到粗级（embedding decoder、GP、proj16、DINOv2 的 LoRA）；
romatch 各级之间本来就 detach，细化层与 VGG 收不到梯度。推理结构不变。

reward（每份样本单独算，只用训练对的两张影像和这份输出）：先按推理同款阈值化 certainty 抽 num 个点，RANSAC（3 px，
与评测同口径）拟合仿射 A，然后
- r1：逐点分级残差 max(0, 1 − (r/3)²)，r 为每个像素的 warp 到 A 的距离（原网格 px）；取每个粗格内像素的均值，逐格给分；
- ncc：用 A 把 SAR 拉到光学网格，在重叠区上比两图灰度的 NCC，整对一个数；SAR 的补零区（像素值 < 1/255，再外扩 4 px）不计；
- rand：每格独立 U(0, 1)（随机对照，与 r1 一样逐格给分）。
- ref（第二批，#183）：不细化各份样本。先用当前模型对这对图正常推理一次（每格取 mode，细化到尺度 1），同样抽 num
  个点、RANSAC 拟合参照仿射 A_ref；每份样本每格的粗匹配位置（anchor_flow 的输出，即抽到的锚点经邻居加权）与 A_ref
  把格子中心映射到的位置相距 d（原网格 px），按 shape 由 d 逐格给分（distance_reward）。不筛图对，参照拟合得差也照用。
  shape（#191）：ripe（默认，照 RIPE++ 分级奖励）d ≤ tau 时 1 − ½(d/delta)²，d > tau 时 r_out；
  clip：max(1 − ½(d/delta)², r_out)，去掉 ripe 在 d = tau 处的跳变，不用 tau；
  gauss：exp(−½(d/delta)²)，处处光滑单调，不用 tau、r_out。长度参数只有 delta、tau，按级复用时同比缩放即可。
  cauchy（#197）：1 / (1 + ½(d/delta)²)，在 d = 0 附近与 gauss 同为 1 − ½(d/delta)²，远处按 2(delta/d)² 衰减：
  单精度下 gauss 在 d 超过约 14·delta 时为 0（这样的像素没有梯度），cauchy 在任何有限距离上都不为 0。
RANSAC 失败的样本：r1 记 0，ncc 记 −1；ref 的参照拟合失败时整对记 0（这一步没有梯度）。

权重（baseline）：
- loo：RLOO（Ahmadian 等 2402.14740 的留一基线），优势 = 本份 reward − 同一对其余 group − 1 份的均值（逐格 reward
  逐格算），不除标准差；
- none：RIPE++ 式，直接用 reward 当权重，不减平均。
loss = −mean_{份, 格} 权重 · log π。不训 certainty、不加 KL。

细化加噪（#192，只配 reward = ref）：levels 列出加噪的细化级（16、8、4、2、1 的子集，16 自 #197 起；空 = 细化照推理跑、不加噪，即上面的做法）。
此时每对 group 条完整的抽签链：粗级按上面抽锚点 → 各级细化照推理跑，但 levels 里那一级的输出 a 从以细化层输出 μ
（这一级的输入 warp + 细化层算出的位移）为中心、σ = k·s 原网格 px 的二维各向同性高斯里抽，再送进下一级。
这一级的 log π = −‖a − μ‖² / 2σ²（略去常数），μ 带梯度（经本级细化层与本级特征的 proj 回到 VGG；尺度 8–1 的特征只来自 VGG，DINOv2 的 LoRA 只受粗级训练）；各级之间照 romatch 本来就
detach，所以各级的 log π 只经本级的细化层回到特征。尺度 16 的细化层读 DINOv2 特征（proj16），它的梯度经 proj16 回到
DINOv2 的 LoRA。每级的抽签结果逐像素与参照仿射映射的位置相距 d，按与粗级相同的
shape 打分（fine_shape 非空时细化各级改用它，#197），长度参数按级缩放：delta_s = delta·s/8、tau_s = tau·s/8（粗级尺度记为 8，即 E15 / #191 的 delta、tau）；
各级（含粗级）的优势各自 RLOO（减同一位置其余链的均值）。loss = 粗级项 + 各加噪级的 −mean(优势 · log π) 之和。
实现照 E18 的开销测试（runs/E18/code/cost.py）：第一遍不求梯度跑完全部链，记下各加噪级的输入、certainty 与抽到的输出；
第二遍逐级、每 chunk 条链带梯度重算 μ 并立刻反向，细化层参数直接得到梯度，特征上的梯度先累积在叶子上，最后经一个
替身项随粗级损失一起反向穿过编码器（替身项的值换成细化各级损失之和，日志里的 loss 即粗级 + 细化）。

冻结参照（#202，只配 reward = ref）：frozen_ref 打开时，训练开始时深拷贝一份初始模型（frozen_copy：不训练、不求梯度、
eval 模式），每步用它对同一对已扰动的图正常推理、拟合参照仿射 A_ref，粗级与细化各级都对它打分；当前模型照旧正常推理
一次、拟合 A_cur，只用来记录：d_cur 为粗匹配位置离 A_cur 的距离（同 d_ref 的口径），ref_gap 为 A_ref 与 A_cur
把各格中心映射到的位置之间的平均距离（px）。
细化训练方式（#201，fine_mode；默认 chain 即上面的整链抽签）：grad、local 不跑抽签链，levels 里的每一级都从正常推理
（即拟合参照仿射的那一次）这一级的输入出发，带梯度重算细化层的输出 μ_s（梯度去向同 chain）。
- grad（精确梯度，诊断用）：loss_s = −mean_像素 r(μ_s)，r 为 level_reward，参照仿射当常数，直接对 μ_s 求导；
- local（逐级局部抽签）：从同一个 μ_s 抽 fine_group 次 x = μ_s + σε（σ 同 chain），按 r(x) 打分、RLOO，
  loss_s = −mean(优势 · log π_s)；抽签只在这一级之内，不往下一级传。奖励只当数值用。
levels 非空时另记正常推理轨迹上尺度 16…1 各级 μ 离参照的距离（dmu_s）；cos_every > 0 时每 cos_every 次调用在第一对图上
算一次 local 与 grad 两种损失对各级细化层参数的梯度的余弦相似度（grad_cos，只读、不影响训练）。

逐步记录（#209，只配 reward = ref，只读、不影响训练）：trace 打开时每步记训练批次的逐格量、参数更新后同一对图上的粗匹配；
obs_every > 0 时每 obs_every 步在固定观察集（Val 均匀取 obs_n 对，原图与一组固定扰动各一份）上做一次正常推理。
记什么、存在哪里见 finetune/parts/rloo_trace.py。

画面外的格子（只配 reward = ref）：自估仿射把格子中心映射到 SAR 画面外、或 SAR 的补零区（sar_valid）时，这一格在 SAR 上
没有对应位置（in_frame）。frame_mask 打开时这些格子的优势置零，不参与策略梯度；cert_bce > 0 时另加粗级 certainty 对
这张掩码（画面内 1、画面外 0）的 BCE，权重 cert_bce（照 RoMa 原损失：certainty 的目标是这个像素在另一张图里是否可见，
romatch robust_loss 的 ce_weight = 0.01，同 [pseudo] 的 CE_WEIGHT）。自估仿射拟合失败的对两者都不做。
置零的格子仍计入 −mean(权重 · log π) 的分母，所以画面内格子的梯度按画面内比例缩小（"置零"而不是"重新归一化"）。
不与 frozen_ref 同用：那时 A_ref 来自冻结的初始模型，不再是自估仿射。可与 ref_ema 同用：掩码由EMA 参照的仿射给出（#216）。

不让参照跑偏（#216，只配 reward = ref；对策与出处见 #214 调研）：
- EMA 参照（ref_ema = τ > 0）：训练开始时同 frozen_ref 拷一份模型（frozen_copy），此后每次参数更新后
  θ_slow ← τ·θ_slow + (1−τ)·θ，只平均可训练参数（含 DINOv2 的 LoRA；BN 统计在训练中本就不变）；每步 after_update 时都走一步，
  GradScaler 因溢出跳过的那一步也走（这时 θ 未变，只是向它多靠近一步）。参照仿射、画面内掩码
  都由这份EMA 模型正常推理得到；当前模型照旧推理一次，记 cur_ok、d_cur、ref_gap（同 frozen_ref）。不与 frozen_ref 同用。
- 参照合理性检查（gate）：拟合出参照仿射后先看它像不像扰动范围内的仿射，三项任一不过，这对图这一步优势全部置零、
  也不做 cert_bce（不学）：面积倍数（线性部分的行列式）在 [gate_det_lo, gate_det_hi] 内；两个奇异值之比
  ≥ gate_sv（相似变换为 1）；画面内格子比例（in_frame）≥ gate_in。日志记 gated（被拦的对的比例）与
  gate_det、gate_sv、gate_in（各项不过的比例）、ref_det、ref_sv。参照拟合失败的对本来就没有梯度，不计入被拦。
- 格子分散约束（spread = λ > 0）：画面内格子（无掩码或画面内一格也没有时取全部格子）的抽签概率
  softmax(gm_cls / temp) 平均成 p̄（4096 维），加损失 λ·max(0, spread_h0 − H(p̄))，梯度经 p̄ 回到粗级。日志记 H_bar、l_spread。

多扰动互相核对（#217，只配 reward = ref；mp_n > 0 时打开）：每对图在已扰动的 SAR 上再施加 mp_n 个随机的已知仿射 T_i
（sample_T，平移半径 mp_shift、旋转 ±mp_rot 度、缩放 ±mp_scale，mp_disk 时平移在圆盘内均匀；用训练扰动同一函数
finetune.augment.warp、图外补 0），各用当前模型正常推理、拟合仿射 A_i'（光学 → 再扰动后的 SAR），再换算回原 SAR
的坐标：A_i' = T_i∘A_i，所以 A_i = T_i⁻¹∘A_i'。连同原图的自估仿射共 mp_n + 1 个对同一件事的估计。
参照：各估计把格子中心映射到的位置逐格取中位数（x、y 各自），再最小二乘拟合成仿射，代替自估仿射（打分、frame_mask、
cert_bce 都用它）。核对：两两估计之间格心的平均距离（affine_gap）取最大的一对，记为 mp_gap；超过 mp_thr px、或有任一
份拟合失败时这对图这一步的优势全部置零（cert_bce 照常）。多出来的几份只推理、不求梯度。
T_i 与这几份抽点的随机数取自以 (torch 初始种子, 调用次数, 批内序号) 起的独立发生器，不动训练的随机数流，续训可复现。
与图像无关、固定在一处的解在 T_i 下不跟着动，换算回来后彼此差一个 T_i，因而被拦；跟着图像内容一起走的一致偏差看不见。
可与 levels 同用（#221）：细化各级同样对核对得到的参照打分。

细化与防坍缩办法同用（#221，levels 非空时）：
- fine_w：细化各级策略梯度项之和乘 w_f（与 weight 相乘）。AdamW 逐参数归一化，它实际改变的是细化与粗级信号在共用参数
  （DINOv2 的 LoRA、尺度 16 的 proj）里的比例。
- 参照合理性检查没过（gate）或多扰动核对没过（mp_n）时，细化各级的优势也置零（整链 chain 与 grad / local 都是）。
- fine_mask（只配 grad / local）：参照仿射把这一级像素中心映射到 SAR 画面外或补零区（in_frame，按这一级的网格）的像素，
  优势置零（grad 方式乘在奖励上），分母不变，同粗级 frame_mask。
- fine_cert_bce > 0（只配 grad / local）：每个训练级输出的 certainty（这一级的输入 certainty + 细化层算出的增量，带梯度）
  对这张掩码加 BCE，权重 fine_cert_bce，不乘 fine_w；同粗级 cert_bce，参照合理性检查没过时不做，多扰动核对没过时照常。

样本筛选（#245，screen = 门槛 > 0；只配 reward = ref；[optim] batch = 1）：
训练循环每取到一对图，先调用 screen(batch)：参照模型（无副本时用当前模型）对这对（已扰动的）图正常推理、拟合参照仿射（同训练时的参照，
num 个点、RANSAC ransac px），内点比例 = 内点数 ÷ num，拟合失败记 0。比例 ≥ 门槛时这对照常抽签、打分、参与更新，
参照仿射直接沿用这次拟合的结果，不再推理一次；< 门槛时丢掉，不抽签，训练循环接着取下一对（finetune/train.py
「样本筛选」），每张卡各自取到一对过门槛的才做这一步。日志记 scr_ratio（这一步所学的对的内点比例）、scr_drawn（这一步
本卡共取了几对，含所学的一对）、scr_disc（被丢掉的对的内点比例均值，没有丢掉的步不记）、t_scr（这一步参照推理的总耗时）。

遮挡约束奖励（#249，occ = true；只配 reward = ref、fine_mode = grad / local、[optim] batch = 1、accum = 1，不与 mp_n、gate、
spread、trace、cos_every 同用）：每对图照常算完上面的全部损失（现有项）后，另生成 1 个遮挡版本：光学图上边长 occ_side
原网格 px 的正方形、左上角每步重新随机抽，SAR 上遮住它经参照仿射映射过去的四边形，被遮处填这张图自己均值、标准差的
高斯噪声（遮挡的生成见 finetune/parts/rloo_occ.py）。当前模型在遮挡版本上照原图同样做一遍：粗级抽 group 份、细化各级
（levels）从遮挡版本正常推理的轨迹抽签，打分方式与现有项相同，参照仍是原图上那个参照仿射；光学图上落在被遮处的粗格、
细化像素优势置零（分母不变，同 frame_mask），画面外的照现有项置零。不做 certainty 的 BCE。参照拟合失败的对不做这一项。
总损失 = 现有项 + occ_w × 新项（新项的粗级与细化部分都乘 occ_w；细化部分另照现有项乘 fine_w）。
为了分开量两项的梯度，occ 打开时本成分在内部反向：先对现有项 backward，记下各参数的梯度，再对新项 backward；返回的损失
只是数值（不再参与训练循环的统一反向，返回 active = False，训练循环照常做参数更新）。日志：main_gn、occ_gn 为现有项与
（系数为 1 的）新项在两项共用的参数（新项梯度不全为 0 的参数）上的梯度范数（反缩放后、多卡平均之前、裁剪之前），
main_gn_all 为现有项在全部可训练参数上的范数，occ_coef = main_gn / occ_gn（让两者 1:1 的系数），occ_ratio = occ_w · occ_gn / main_gn（实际施加的比例）。occ_w = 0 时只量不学：新项照算、
反向量完梯度后撤掉，这一步只按现有项更新。另记 occ_fo / occ_fs（光学 / SAR 被遮的面积比例）、t_occ（新项耗时），
以及只在光学图未被遮、且参照映射到画面内的格子 / 像素上的：occ_rew 与 occ_rew0（遮挡版本 / 原图的粗级奖励均值）、
occ_d 与 occ_d0（粗级抽到的位置离参照的平均距离），occ_rew_s（细化尺度 s 抽签奖励均值）、occ_dmu_s 与 occ_dmu0_s
（遮挡版本 / 原图正常推理轨迹上尺度 s 的 μ 离参照的平均距离）。新项的随机数（遮挡位置、噪声、粗级与细化的抽签）都取自以
(torch 初始种子, 调用次数, 批内序号) 起的独立发生器，不动训练的随机数流（只量不学时与不加这一项的训练同一条随机数流）。
SAR 上只遮四边形里的非补零区像素。

已知扰动等变约束奖励（#253，eqv = true；配置限制同 occ，且不与 occ 同用）：每对图另在已扰动的 SAR 上再施加一个已知随机
仿射 T2，当前模型在（光学，T2 变换后的 SAR）上照原图抽签，对 T2∘A_ref 打分；两项分开反向、量梯度的做法同 occ。
全部细节与日志见 finetune/parts/rloo_eqv.py。
图像相似度约束奖励（#252，sim = true；只配 reward = ref、[optim] batch = 1、accum = 1，不与 mp_n、occ、cyc、selfpair 同用）：同组每份粗级样本
用全部格子拟合一个仿射，按 SAR 经它拉到光学网格后的灰度 NCC 打分、组内留一，乘在这份样本粗级的 log π 上；总损失 = 现有项
+ sim_w × 新项。本成分在内部反向（返回 active = False），做法、日志与验证集诊断见 finetune/parts/rloo_sim.py。
被擦除区域可信度约束（#256，erase_cert = true；只配 reward = ref、frame_mask 或 cert_bce 打开、[aug] erase = true，不与
spread、occ 同用）：训练数据在 SAR 上随机擦除了几块（[aug] erase，掩码 batch["occ"]）。参照仿射把光学格子 / 像素中心映到
SAR 上落在被擦处的（finetune/parts/rloo_erase.py），从画面内掩码里去掉：粗级 frame_mask 的优势置零、cert_bce 的目标
改为 0；细化各级同样从掩码里去掉（fine_mask 的优势置零、fine_cert_bce 的目标改为 0）。不新增损失项、不改权重。
日志 in_frame、in_s 仍是去掉之前的画面内比例；另记（只记录）粗级与细化各级在被擦处 / 未擦处（画面内、没被擦）的 BCE
l_cert_e、l_cert_u 与平均可信度 cert_e、cert_u，以及被擦处占画面内格子的比例 era_frac（细化级加后缀 _s）。
正反向互逆约束奖励（#255，cyc = true；只配 reward = ref、ref_ema 或 frozen_ref、fine_mode = local、[optim] batch = 1、
accum = 1，不与 occ、mp_n、gate、spread、trace、cos_every 同用）：另加反向一遍（SAR 第一、光学第二），两个方向的落点经
另一方向的参照仿射映回后要回到出发的位置。总损失 = 现有项 + cyc_w × 新项，本成分在内部反向并量两项的梯度范数。
做法与日志见 finetune/parts/rloo_cyc.py。
同模态自配对约束奖励（#254，selfpair = true）：每对另加 1 对（光学或扰动前的 SAR，它经已知仿射 T3 变换后的版本），粗级与
细化各级按 T3 打分；全部实现与日志见 finetune/parts/rloo_self.py，这里只在 check、data_kw 与 __call__ 末尾各挂一处。
"""
from __future__ import annotations

import math
import time
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from moonlib.ransac import fit_affine

from .. import augment
from ..config import ConfigError
from ..geom import HW, compose, inv_affine
from ..trace import stack_rows
from . import rloo_eqv as EQ
from . import rloo_erase as ER
from . import rloo_cyc as CY
from . import rloo_occ as OC
from . import rloo_sim as SIM
from . import rloo_self as SP
from . import rloo_trace as RT
from .cexp import sample_matches
from .pseudo import affine_norm, grid

PARAMS = {"reward": "r1",   # r1 | ncc | rand | ref
          "group": 16,      # 每对的样本份数 G
          "temp": 1.0,      # 采样温度
          "num": 5000,      # 每份样本抽来拟合仿射的点数（同 [cexp] RoMa）
          "ransac": 3.0,    # RANSAC 阈值与 r1 的残差尺度（原网格 px）
          "chunk": 8,       # 细化一次并行跑几份样本（只影响显存）
          "baseline": "loo",  # loo（减同一对其余份的均值）| none（RIPE++ 式，reward 直接当权重）
          "rft": False,      # 用各位置奖励最高的采样动作做监督（#326）
          "delta": 8.0,     # ref：分级奖励的尺度（原网格 px）
          "tau": 16.0,      # ref：内点阈值（原网格 px）
          "r_out": -0.1,    # ref：d > tau 的格子得分（ripe）/ 下限（clip）
          "shape": "ripe",  # ref：奖励随距离的形式 ripe | clip | gauss（#191）| cauchy（#197）
          "fine_shape": "", # 细化各级的奖励形式（#197）；空 = 同 shape
          "levels": [],     # 细化中加高斯噪声的级（16、8、4、2、1 的子集，#192、#197）；空 = 细化不加噪
          "fine_policy_levels": None,  # #284：grad/local 的位置奖励子集；若启用置信度 BCE，仍覆盖 levels
          "k": 0.5,         # 加噪级的 σ = k × 这一级的尺度（原网格 px，#192）
          "frozen_ref": False,  # ref：参照取训练开始时的模型、全程冻结（#202）；False = 当前模型
          "fine_mode": "chain",  # 细化训练方式（#201）：chain（整链抽签）| grad（精确梯度）| local（逐级局部抽签）
          "fine_group": 8,  # local：每级每像素的抽签次数
          "cos_every": 0,   # 每几次调用算一次 local 与 grad 梯度的余弦相似度（0 = 不算，#201）
          "trace": False,   # 每步记训练批次的逐格量（#209，finetune/parts/rloo_trace.py）
          "obs_every": 0,   # 每几步在固定观察集上做一次正常推理并记录（#209）；0 = 不做
          "obs_n": 16,      # 观察集的图对数（每对原图与扰动各一份）
          "obs_seed": 0,    # 观察集扰动与抽点的种子
          "frame_mask": False,  # ref：自估仿射映射到 SAR 画面外 / 补零区的格子优势置零
          "cert_bce": 0.0,  # ref：粗级 certainty 对画面内掩码的 BCE 权重（0 = 不训 certainty）
          "ref_ema": 0.0,   # ref：EMA 参照的 τ（#216）；0 = 不用（参照取当前模型或 frozen_ref）
          "gate": False,    # ref：参照合理性检查（#216）
          "gate_det_lo": 0.5,   # gate：面积倍数下限
          "gate_det_hi": 2.0,   # gate：面积倍数上限
          "gate_sv": 0.7,   # gate：奇异值之比下限
          "gate_in": 0.0,   # gate：画面内格子比例下限
          "spread": 0.0,    # ref：格子分散约束的权重 λ（#216）；0 = 不加
          "spread_h0": 4.0, # spread：H(p̄) 的下限 h₀（nats）
          "mp_n": 0,        # ref：多扰动互相核对（#217）的额外扰动份数；0 = 不做
          "mp_shift": 64.0,  # 额外扰动的平移半径（原网格 px）
          "mp_rot": 10.0,   # 额外扰动的旋转范围（± 度）
          "mp_scale": 0.1,  # 额外扰动的缩放范围（±）
          "mp_disk": True,  # 平移在半径 mp_shift 的圆盘内均匀（同 [aug] shift_disk）
          "mp_thr": 16.0,   # 估计之间最大两两格心平均距离超过它（px）时这对图优势置零
          "fine_w": 1.0,    # 细化损失（各级策略梯度项之和）的系数 w_f（#221）
          "fine_mask": False,   # 细化各级：参照仿射映射到 SAR 画面外 / 补零区的像素优势置零（#221，只配 grad / local）
          "fine_cert_bce": 0.0,  # 细化各级 certainty 对画面内掩码的 BCE 权重（#221，只配 grad / local）；0 = 不训
          "screen": 0.0,    # 样本筛选（#245）：参照内点比例低于它的对不学、换下一对；0 = 不筛（每对都学）
          "occ": False,     # 遮挡约束奖励（#249）：每对另加 1 个遮挡版本，没遮住处对原图参照仿射打分
          "occ_side": 229.0,  # occ：光学图上遮挡正方形的边长（原网格 px；229 ≈ √0.2 × 512，面积约 20%，同 E40）
          "occ_w": 0.0,     # occ：新项的系数；0 = 只量梯度、不学
          **EQ.PARAMS,      # 已知扰动等变约束奖励（#253），见 rloo_eqv.py
          **SIM.PARAMS,     # 图像相似度约束奖励（#252）：sim、sim_w、sim_diag、sim_gn_reduce（#261）
          "erase_cert": False,  # 被擦除区域可信度约束（#256）：SAR 被擦处（[aug] erase）可信度目标为 0、不参与奖励打分
          "cyc": False,     # 正反向互逆约束奖励（#255，finetune/parts/rloo_cyc.py）
          "cyc_w": 0.0,     # cyc：新项的系数；0 = 只量梯度、不学
          **SP.PARAMS,      # 同模态自配对约束奖励（#254）
          "weight": 1.0}
MODELS = {"roma": {}}
REWARDS = ("r1", "ncc", "rand", "ref")
SHAPES = ("ripe", "clip", "gauss", "cauchy")
BASELINES = ("loo", "none")
FINE_MODES = ("chain", "grad", "local")
SCALES = ("16", "8", "4", "2", "1")
LEVELS = (16, 8, 4, 2, 1)
FROZEN_OFF = ("dino_unfreeze", "dino_ckpt", "drop_path", "lora_dropout", "vgg_dropout", "unc_head")


def fill(p):
    return p


def check(cfg):
    p = cfg["rloo"]
    if p["reward"] not in REWARDS:
        raise ConfigError(f"[rloo] reward 可选 {REWARDS}，得到 {p['reward']!r}")
    if p["baseline"] not in BASELINES:
        raise ConfigError(f"[rloo] baseline 可选 {BASELINES}，得到 {p['baseline']!r}")
    for key in ("shape", "fine_shape"):
        if p[key] not in SHAPES and not (key == "fine_shape" and p[key] == ""):
            raise ConfigError(f"[rloo] {key} 可选 {SHAPES}，得到 {p[key]!r}")
    if p["group"] < (2 if p["baseline"] == "loo" else 1):
        raise ConfigError("[rloo] group 至少为 2（留一基线；baseline = 'none' 时至少为 1）")
    if p["delta"] <= 0 or p["tau"] <= 0:
        raise ConfigError("[rloo] delta、tau 应 > 0")
    if p["temp"] <= 0:
        raise ConfigError("[rloo] temp 应 > 0")
    for other in ("pseudo", "cexp", "neg", "warpc"):
        if other in cfg:
            raise ConfigError(f"[rloo] 不与 [{other}] 同用")
    lv = p["levels"]
    if any(not isinstance(s, int) or s not in LEVELS for s in lv) or len(set(lv)) != len(lv):
        raise ConfigError(f"[rloo] levels 只能是 {LEVELS} 中不重复的整数，得到 {lv!r}")
    if lv and p["reward"] != "ref":
        raise ConfigError("[rloo] levels 只配 reward = 'ref'")
    policy_levels = p["fine_policy_levels"]
    if policy_levels is not None:
        if (not isinstance(policy_levels, list)
                or any(type(s) is not int or s not in lv for s in policy_levels)
                or len(set(policy_levels)) != len(policy_levels)):
            raise ConfigError("[rloo] fine_policy_levels 应是 levels 的无重复子集")
        if (p["fine_mode"] == "chain"
                or any(p[k] for k in ("occ", "eqv", "cyc", "selfpair", "cos_every"))):
            raise ConfigError("[rloo] fine_policy_levels 只配 grad / local，"
                              "不与额外细化奖励或 cos_every 同用")
    if p["frozen_ref"] and p["reward"] != "ref":
        raise ConfigError("[rloo] frozen_ref 只配 reward = 'ref'")
    if p["frozen_ref"] and any(cfg["model"].get(x) for x in FROZEN_OFF):     # 副本里会带随机性或引用原模型
        raise ConfigError(f"[rloo] frozen_ref 要求 [model] {', '.join(FROZEN_OFF)} 都关闭")
    if p["k"] <= 0:
        raise ConfigError("[rloo] k 应 > 0")
    if p["fine_mode"] not in FINE_MODES:
        raise ConfigError(f"[rloo] fine_mode 可选 {FINE_MODES}，得到 {p['fine_mode']!r}")
    if (p["fine_mode"] != "chain" or p["cos_every"]) and not lv:
        raise ConfigError("[rloo] fine_mode = 'grad' / 'local' 与 cos_every 要配非空的 levels")
    if p["fine_group"] < (2 if p["baseline"] == "loo" else 1) or p["cos_every"] < 0:
        raise ConfigError("[rloo] fine_group 至少为 2（baseline = 'none' 时至少为 1），cos_every 应 ≥ 0")
    if p["rft"]:
        if p["reward"] != "ref" or p["fine_mode"] != "local" or min(p["group"], p["fine_group"]) < 2:
            raise ConfigError("[rloo] rft 只配 reward = 'ref'、fine_mode = 'local'，粗细两级均至少采样两次")
        if any(p[k] for k in ("cos_every", "trace", "occ", "eqv", "sim", "cyc", "selfpair")):
            raise ConfigError("[rloo] rft 不与优势诊断或额外的策略梯度奖励同用")
    if cfg["model"]["train_res"] != "560":
        raise ConfigError("[rloo] 只支持 [model] train_res = '560'")
    if (p["trace"] or p["obs_every"]) and p["reward"] != "ref":
        raise ConfigError("[rloo] trace、obs_every 只配 reward = 'ref'")
    if p["obs_every"] < 0 or p["obs_n"] < 1:
        raise ConfigError("[rloo] obs_every 应 ≥ 0，obs_n 应 ≥ 1")
    if (p["frame_mask"] or p["cert_bce"]) and p["reward"] != "ref":
        raise ConfigError("[rloo] frame_mask、cert_bce 只配 reward = 'ref'")
    if p["cert_bce"] < 0:
        raise ConfigError("[rloo] cert_bce 应 ≥ 0")
    if (p["frame_mask"] or p["cert_bce"]) and p["frozen_ref"]:
        raise ConfigError("[rloo] frame_mask、cert_bce 不与 frozen_ref 同用（掩码要来自自估仿射或EMA 参照）")
    if (p["ref_ema"] or p["gate"] or p["spread"]) and p["reward"] != "ref":
        raise ConfigError("[rloo] ref_ema、gate、spread 只配 reward = 'ref'")
    if not 0 <= p["ref_ema"] < 1:
        raise ConfigError("[rloo] ref_ema 应在 [0, 1)")
    if p["ref_ema"] and p["frozen_ref"]:
        raise ConfigError("[rloo] ref_ema 不与 frozen_ref 同用")
    if p["ref_ema"] and any(cfg["model"].get(x) for x in FROZEN_OFF):
        raise ConfigError(f"[rloo] ref_ema 要求 [model] {', '.join(FROZEN_OFF)} 都关闭")
    if (p["trace"] or p["obs_every"]) and cfg["run"]["ddp"]:
        raise ConfigError("[rloo] trace、obs_every 不支持多卡（[run] ddp）")
    if p["ref_ema"] and cfg["optim"]["accum"] != 1:
        raise ConfigError("[rloo] ref_ema 要求 [optim] accum = 1（每步一次参数更新）")
    if not 0 < p["gate_det_lo"] <= p["gate_det_hi"] or not 0 <= p["gate_sv"] <= 1 or not 0 <= p["gate_in"] <= 1:
        raise ConfigError("[rloo] 应有 0 < gate_det_lo ≤ gate_det_hi，gate_sv、gate_in 在 [0, 1]")
    if p["spread"] < 0:
        raise ConfigError("[rloo] spread 应 ≥ 0")
    if not isinstance(p["mp_n"], int) or p["mp_n"] < 0:
        raise ConfigError(f"[rloo] mp_n 应为 ≥ 0 的整数，得到 {p['mp_n']!r}")
    if p["mp_n"] and (p["reward"] != "ref" or p["frozen_ref"] or p["ref_ema"]):
        raise ConfigError("[rloo] mp_n 只配 reward = 'ref'，不与 frozen_ref、ref_ema 同用")
    if p["mp_shift"] < 0 or p["mp_rot"] < 0 or not 0 <= p["mp_scale"] < 1 or p["mp_thr"] <= 0:
        raise ConfigError("[rloo] mp_shift、mp_rot 应 ≥ 0，mp_scale 在 [0, 1)，mp_thr 应 > 0")
    if p["fine_w"] < 0 or p["fine_cert_bce"] < 0:
        raise ConfigError("[rloo] fine_w、fine_cert_bce 应 ≥ 0")
    if (p["fine_mask"] or p["fine_cert_bce"]) and (not lv or p["fine_mode"] == "chain" or p["frozen_ref"]):
        raise ConfigError("[rloo] fine_mask、fine_cert_bce 要配非空的 levels 与 fine_mode = 'grad' / 'local'，"
                          "不与 frozen_ref 同用（掩码要来自自估仿射、EMA 参照或多扰动核对的参照）")
    if not 0 <= p["screen"] < 1:
        raise ConfigError(f"[rloo] screen 应在 [0, 1)，得到 {p['screen']!r}")
    if p["screen"] and (p["reward"] != "ref" or p["mp_n"]
                        or cfg["optim"]["batch"] != 1):
        raise ConfigError("[rloo] screen 只配 reward = 'ref'、mp_n = 0、[optim] batch = 1")
    if p["occ"] and (p["reward"] != "ref" or not lv or p["fine_mode"] == "chain" or p["mp_n"] or p["gate"]
                     or p["spread"] or p["trace"] or p["cos_every"] or cfg["optim"]["batch"] != 1
                     or cfg["optim"]["accum"] != 1):
        raise ConfigError("[rloo] occ 只配 reward = 'ref'、非空的 levels 与 fine_mode = 'grad' / 'local'、[optim] batch = 1、"
                          "accum = 1，不与 mp_n、gate、spread、trace、cos_every 同用")
    if p["occ_w"] < 0 or not 0 < p["occ_side"] < HW:
        raise ConfigError(f"[rloo] occ_w 应 ≥ 0，occ_side 应在 (0, {HW})")
    EQ.check(cfg)
    SIM.check(p, cfg)
    if p["erase_cert"] and (p["reward"] != "ref" or not (p["frame_mask"] or p["cert_bce"]) or not cfg.get("aug", {}).get("erase")
                            or p["spread"] or p["occ"]):
        raise ConfigError("[rloo] erase_cert 只配 reward = 'ref'、frame_mask 或 cert_bce 打开、[aug] erase = true，"
                          "不与 spread、occ 同用")
    if p["cyc"] and (p["reward"] != "ref" or not (p["ref_ema"] or p["frozen_ref"]) or not lv
                     or p["fine_mode"] != "local" or p["occ"] or p["mp_n"] or p["gate"] or p["spread"] or p["trace"]
                     or p["cos_every"] or cfg["optim"]["batch"] != 1 or cfg["optim"]["accum"] != 1):
        raise ConfigError("[rloo] cyc 只配 reward = 'ref'、ref_ema 或 frozen_ref、非空的 levels 与 fine_mode = 'local'、"
                          "[optim] batch = 1、accum = 1，不与 occ、mp_n、gate、spread、trace、cos_every 同用")
    if p["cyc_w"] < 0:
        raise ConfigError("[rloo] cyc_w 应 ≥ 0")
    SP.check(p, cfg)


def data_kw(p):
    return SP.data_kw(p)


# ---------- 前向：粗级（带梯度）与细化（照抄 romatch Decoder.forward 的非 upsample 分支） ----------

def _autocast(dec, x):
    """同 romatch Decoder.forward 的 autocast 设置：get_autocast_params 只看设备，cuda 上恒为打开（fp16），enabled 参数
    不起作用。romatch 原写法在 enabled 处传 str(f1_s) == 'cuda'，这里原先照抄；它要把整张特征图转成字符串，每步约
    1900 次 GPU 同步（#226 实测）。现在不传，返回值不变。"""
    from romatch.utils.utils import get_autocast_params
    dev, on, dt = get_autocast_params(x.device, dtype=dec.amp_dtype)
    return torch.autocast(dev, enabled=on, dtype=dt), on


def features(model, im0, im1):
    """编码器 + 各尺度 proj。返回 (f1, f2)：尺度 → proj 之后的特征（与 Decoder.forward 里的 f1_s、f2_s 相同）。"""
    from finetune.models.roma import _norm
    m = model.model
    fp = m.extract_backbone_features({"im_A": _norm(im0), "im_B": _norm(im1)}, batched=True)
    dec = m.decoder
    f1, f2 = {}, {}
    for s in SCALES:
        a, b = fp[int(s)].chunk(2)
        ac, on = _autocast(dec, a)
        with ac:
            if not on:
                a, b = a.float(), b.float()
            f1[int(s)], f2[int(s)] = dec.proj[s](a), dec.proj[s](b)
    return f1, f2


def coarse(model, f1, f2):
    """尺度 16：GP + embedding decoder。返回 gm_cls (B,4096,h,w) 与粗级 certainty (B,1,h,w)。"""
    dec = model.model.decoder
    a, b = f1[16], f2[16]
    old = torch.zeros(a.shape[0], dec.embedding_decoder.hidden_dim, *a.shape[-2:], device=a.device)
    gp = dec.gps["16"](a, b)
    cls, cert, _ = dec.embedding_decoder(gp, a, old, "16")
    return cls, cert


def anchors(C, device):
    res = round(math.sqrt(C))
    g = torch.meshgrid(*[torch.linspace(-1 + 1 / res, 1 - 1 / res, res, device=device) for _ in range(2)],
                       indexing="ij")
    return torch.stack([g[1], g[0]], -1).reshape(C, 2), res


def anchor_flow(P, k):
    """P：softmax(gm_cls) (B,C,h,w)；k：(B,h,w) 每格选中的锚点 → 粗 warp (B,2,h,w)。
    同 romatch cls_to_flow_refine，只是 mode 换成 k；k = argmax 时与之相同。"""
    G, res = anchors(P.shape[1], P.device)
    idx = torch.stack((k - 1, k, k + 1, k - res, k + res), 1).clamp(0, P.shape[1] - 1).long()   # (B,5,h,w)
    nb = torch.gather(P, 1, idx)[..., None]                                                    # (B,5,h,w,1)
    flow = (nb * G[idx]).sum(1) / nb.sum(1)                                                    # (B,h,w,2)
    return flow.permute(0, 3, 1, 2)


@torch.no_grad()
def refine(model, f1, f2, flow, certainty, traj=None):
    """从粗 warp 与粗级 certainty 起，跑尺度 16…1 的细化（同 Decoder.forward：每级加位移与 certainty 增量，
    上采样到下一级）。f1、f2 的 batch 可以是 1（自动扩到 flow 的 batch）。返回尺度 1 的 (flow, certainty)。
    traj：可选的 dict，填入 尺度 → (这一级的输入 warp, 输入 certainty, 输出 μ)（#201）。"""
    dec = model.model.decoder
    n = flow.shape[0]
    h, w = f1[1].shape[-2:]
    for s in SCALES:
        ins = int(s)
        a, b = f1[ins], f2[ins]
        if a.shape[0] != n:
            a, b = a.expand(n, -1, -1, -1), b.expand(n, -1, -1, -1)
        d_flow, d_cert = dec.conv_refiner[s](a, b, flow, scale_factor=1, logits=certainty)
        disp = ins * torch.stack((d_flow[:, 0].float() / (dec.refine_init * w),
                                  d_flow[:, 1].float() / (dec.refine_init * h)), dim=1)
        if traj is not None:
            traj[ins] = (flow, certainty, flow + disp)
        flow, certainty = flow + disp, certainty + d_cert
        if s != "1":
            size = f1[ins // 2].shape[-2:]
            flow = F.interpolate(flow, size=size, mode=dec.flow_upsample_mode)
            certainty = F.interpolate(certainty, size=size, mode=dec.flow_upsample_mode)
    return flow, certainty


def rollout(model, f1, f2, P, cert, k, chunk=8):
    """一对：P (1,C,h,w)、cert (1,1,h,w)、k (G,h,w) → G 份尺度 1 的 (flow (G,2,H,W), certainty (G,1,H,W))。"""
    fl, ce = [], []
    for i in range(0, len(k), chunk):
        kk = k[i:i + chunk]
        fc = anchor_flow(P.expand(len(kk), -1, -1, -1), kk)
        a, b = refine(model, f1, f2, fc, cert.expand(len(kk), -1, -1, -1))
        fl.append(a)
        ce.append(b)
    return torch.cat(fl), torch.cat(ce)


# ---------- 细化加噪（#192） ----------

def _disp(dec, s, d_flow, h, w):
    """细化层输出的位移 → 归一化坐标下的 warp 增量（同 refine）。"""
    return int(s) * torch.stack((d_flow[:, 0].float() / (dec.refine_init * w),
                                 d_flow[:, 1].float() / (dec.refine_init * h)), dim=1)


@torch.no_grad()
def rollout_noisy(model, f1, f2, P, cert, k, sig, chunk=8):
    """一对、len(k) 条链：粗 warp（锚点 k）→ 尺度 16…1 的细化（同 refine），sig 里的级（尺度 → σ，归一化坐标）在输出上
    加高斯后再送进下一级。返回 ({尺度: (输入 warp, 输入 certainty, 抽到的输出)}，每项 (N,…)；尺度 1 的 (flow, certainty))。
    sig 为空时尺度 1 的输出与 rollout 相同。"""
    dec = model.model.decoder
    H, W = f1[1].shape[-2:]
    rec = {s: ([], [], []) for s in sig}
    out = ([], [])
    for i in range(0, len(k), chunk):
        kk = k[i:i + chunk]
        n = len(kk)
        flow = anchor_flow(P.expand(n, -1, -1, -1), kk)
        ce = cert.expand(n, -1, -1, -1)
        for s in SCALES:
            a, b = f1[int(s)], f2[int(s)]
            if a.shape[0] != n:
                a, b = a.expand(n, -1, -1, -1), b.expand(n, -1, -1, -1)
            d_flow, d_cert = dec.conv_refiner[s](a, b, flow, scale_factor=1, logits=ce)
            mu = flow + _disp(dec, s, d_flow, H, W)
            if int(s) in sig:
                x = mu + sig[int(s)] * torch.randn_like(mu)
                for lst, v in zip(rec[int(s)], (flow, ce, x)):
                    lst.append(v)
                mu = x
            flow, ce = mu, ce + d_cert
            if s != "1":
                size = f1[int(s) // 2].shape[-2:]
                flow = F.interpolate(flow, size=size, mode=dec.flow_upsample_mode)
                ce = F.interpolate(ce, size=size, mode=dec.flow_upsample_mode)
        out[0].append(flow)
        out[1].append(ce)
    return {s: tuple(torch.cat(v) for v in r) for s, r in rec.items()}, tuple(torch.cat(v) for v in out)


def level_reward(x, A, s, p):
    """一级的抽签输出 x (N,2,h,w) 与参照仿射 A → (逐像素奖励 (N,h,w), 距离 d (N,h,w) px)。长度参数按级缩放：
    delta·s/8、tau·s/8；形式取 fine_shape，空时同粗级的 shape。"""
    return ref_cells(x, A, p["delta"] * s / 8, p["tau"] * s / 8, p["r_out"], p["fine_shape"] or p["shape"])


def fine_surrogate(dec, f1, f2, rec, adv, sig, chunk, backward, factor, w=1.0):
    """第二遍：逐级、每 chunk 条链带梯度重算 μ，loss_s = −w · mean(优势 · log π_s)，立刻 backward(loss 的一部分)。
    f1、f2：尺度 → 这一对的特征（带梯度，batch 1）；rec、sig 见 rollout_noisy；adv：尺度 → 优势 (N,h,w)。
    backward(l) 反向的是 l × factor（训练时为 optim.backward 与 optim.factor()）。细化层参数的梯度在这里就累积好；
    特征上的梯度先存在叶子上，返回一个替身项：随其余损失一起 backward 时，它把这些梯度传回编码器，值为各级损失之和。"""
    H, W = f1[1].shape[-2:]
    leaf1 = {s: f1[s].detach().requires_grad_() for s in rec}
    leaf2 = {s: f2[s].detach().requires_grad_() for s in rec}
    val = 0.0
    for s, (fin, cin, x) in rec.items():
        N = len(x)
        for i in range(0, N, chunk):
            n = min(chunk, N - i)
            d_flow, _ = dec.conv_refiner[str(s)](leaf1[s].expand(n, -1, -1, -1), leaf2[s].expand(n, -1, -1, -1),
                                                 fin[i:i + n], scale_factor=1, logits=cin[i:i + n])
            mu = fin[i:i + n] + _disp(dec, s, d_flow, H, W)
            lp = -(x[i:i + n] - mu).square().sum(1) / (2 * sig[s] ** 2)               # (n,h,w)
            loss = -w * (adv[s][i:i + n] * lp).mean() * n / N
            backward(loss)
            val += float(loss)
    return _surrogate(f1, f2, leaf1, leaf2, factor, val)


def _surrogate(f1, f2, leaf1, leaf2, factor, val):
    """特征叶子上已累积的梯度 → 替身项：随其余损失一起 backward 时把这些梯度传回编码器，值为 val。"""
    sur = sum((f1[s].float() * leaf1[s].grad.float()).sum() + (f2[s].float() * leaf2[s].grad.float()).sum()
              for s in leaf1 if leaf1[s].grad is not None)
    if not torch.is_tensor(sur):
        return torch.zeros((), device=f1[1].device) + val
    sur = sur / factor
    return sur - sur.detach() + val


def frozen_copy(model):
    """训练开始时的模型的冻结副本（#202）：深拷贝 model.model，不求梯度、eval 模式，返回与 model 同样可传给 features、
    coarse、refine 的包装。finetune.models.roma 在 lora_r > 0 时给 encoder 实例挂了闭包 forward（引用原模型的 encoder
    与 DINOv2），拷贝里删掉它，退回 romatch 原实现（同样的计算，DINOv2 在 no_grad 里算）。DINOv2 放在 encoder 的列表里、
    不是子模块，单独冻结。其余实例级 forward 与 forward 钩子（会引用原模型或带随机性）不支持。"""
    import copy
    import types
    m = copy.deepcopy(model.model)
    enc = getattr(m, "encoder", None)
    if enc is not None and "forward" in vars(enc):
        del enc.forward
    mods = [m] + [x for x in getattr(enc, "dinov2_vitl14", []) if isinstance(x, torch.nn.Module)]
    bad = [n for x in mods for n, mod in x.named_modules()
           if "forward" in vars(mod) or mod._forward_hooks or mod._forward_pre_hooks]
    if bad:
        raise ValueError(f"frozen_copy 不支持实例级 forward 与 forward 钩子：{bad[:3]}")
    for x in mods:
        x.requires_grad_(False)
        x.eval()
    return types.SimpleNamespace(model=m)


def affine_gap(A, B, h, w):
    """两个仿射（原网格）把 h×w 格子中心映射到的位置之间的平均距离（px）；任一为 None 时 None。"""
    if A is None or B is None:
        return None
    g = grid(h, w, "cpu")
    pa, pb = (torch.einsum("ij,hwj->hwi", M[:, :2], g) + M[:, 2]
              for M in (torch.from_numpy(affine_norm(X)).float() for X in (A, B)))
    return float((pa - pb).norm(dim=-1).mean() * (HW / 2))

class SlowRef:
    """EMA 参照（#216）：slow 为 frozen_copy(model)；每次 update() 令 θ_slow ← τ·θ_slow + (1−τ)·θ，只对 model 里
    requires_grad 的参数（含 DINOv2 列表里 LoRA 的 A、B），在 fp32 影子里累积再写回 slow。"""

    def __init__(self, model, slow, tau):
        src, dst = _modules(model.model), _modules(slow.model)
        self.pairs, seen = [], set()
        for a, b in zip(src, dst):
            for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
                if na != nb:
                    raise ValueError(f"EMA 参照与原模型的参数对不上：{na} / {nb}")
                if pa.requires_grad and id(pa) not in seen:
                    seen.add(id(pa))
                    self.pairs.append((pa, pb))
        n_train = len({id(q) for x in src for q in x.parameters() if q.requires_grad})
        if not self.pairs or len(self.pairs) != n_train:
            raise ValueError("EMA 参照没有对上全部可训练参数")
        self.tau = tau
        self.shadow = [b.detach().clone().float() for _, b in self.pairs]

    @torch.no_grad()
    def update(self):
        for (a, b), e in zip(self.pairs, self.shadow):
            e.mul_(self.tau).add_(a.detach().float(), alpha=1 - self.tau)
            b.copy_(e.to(b.dtype))

    def state_dict(self):
        return [e.cpu() for e in self.shadow]

    @torch.no_grad()
    def load_state_dict(self, sd):
        for (_, b), e, x in zip(self.pairs, self.shadow, sd):
            e.copy_(x)
            b.copy_(e.to(b.dtype))


def _modules(m):
    """模型本体 + encoder 列表里的 DINOv2（romatch 把它放在列表里，不是子模块）。"""
    enc = getattr(m, "encoder", None)
    return [m] + [x for x in getattr(enc, "dinov2_vitl14", []) if isinstance(x, torch.nn.Module)]


def affine_shape(A):
    """仿射 A（2×3，原网格）线性部分的 (行列式, 小奇异值 / 大奇异值)。两图同尺寸，归一化不改变这两个量。"""
    L = np.asarray(A, np.float64)[:, :2]
    sv = np.linalg.svd(L, compute_uv=False)
    return float(np.linalg.det(L)), float(sv[1] / sv[0]) if sv[0] > 0 else 0.0


def gate_check(A, frac_in, p):
    """参照合理性检查（#216）：{'det', 'sv', 'in'} → 这一项是否不过（True = 不过）。"""
    det, sv = affine_shape(A)
    return {"det": not p["gate_det_lo"] <= det <= p["gate_det_hi"], "sv": not sv >= p["gate_sv"],
            "in": not frac_in >= p["gate_in"]}


def spread_loss(logp, m, h0):
    """格子分散约束（#216）：logp (C,h,w) 为 log softmax(gm_cls / temp)，m (h,w) bool 画面内掩码或 None →
    (max(0, h0 − H(p̄)), H(p̄))，p̄ 为所取格子的抽签概率的平均（m 为 None 或全 False 时取全部格子）。"""
    q = logp.exp().flatten(1)                                                   # (C, h·w)
    if m is not None and bool(m.any()):
        q = q[:, m.flatten()]
    pbar = q.mean(1)
    H = -(pbar * pbar.clamp(min=1e-30).log()).sum()
    return (h0 - H).clamp(min=0), H


# ---------- 多扰动互相核对（#217） ----------

def perturb_sar(img, T):
    """网络输入网格上的 SAR (1,H,W) → 施加已知仿射 T（原网格角点约定，原 → 新）、图外补 0 后的同形张量。
    角点约定下输入网格只是原网格整体缩放 s = H / HW：L 不变、平移乘 s；warp 用训练扰动同一函数 finetune.augment.warp。"""
    H, W = img.shape[-2:]
    if H != W:
        raise ValueError(f"perturb_sar 只支持方形输入，得到 {H}×{W}")
    T = np.asarray(T, np.float64)
    out = augment.warp(img[0].float().cpu().numpy(), np.c_[T[:, :2], T[:, 2] * (H / HW)])
    return torch.from_numpy(out)[None].to(img.device, img.dtype)


def affine_denorm(An):
    """affine_norm 的逆：归一化坐标下的 2×3 → 原网格角点约定的 2×3。"""
    An = np.asarray(An, np.float64).reshape(2, 3)
    L = An[:, :2]
    return np.c_[L, (An[:, 2] - (L - np.eye(2)) @ np.ones(2)) * (HW / 2)]


def consensus(As, h, w):
    """同一对图的几个仿射估计（原网格，已换算到同一 SAR 坐标）→ (参照仿射, 最大两两格心平均距离 px)。
    参照：各估计把 h×w 格中心映射到的位置逐格取中位数（x、y 各自），再最小二乘拟合成仿射。任一估计为 None 时 (None, inf)。"""
    if any(A is None for A in As):
        return None, math.inf
    g = grid(h, w, "cpu").double().reshape(-1, 2)
    pts = torch.stack([g @ torch.from_numpy(An[:, :2]).T + torch.from_numpy(An[:, 2])
                       for An in (affine_norm(A) for A in As)])            # (n, hw, 2)，归一化坐标
    med = pts.median(0).values if len(As) > 2 else pts.mean(0)            # 两个估计时中位数取均值
    X = torch.cat([g, torch.ones(len(g), 1, dtype=g.dtype)], 1)
    sol = torch.linalg.lstsq(X, med).solution                              # (3, 2)
    gap = max((affine_gap(a, b, h, w) for i, a in enumerate(As) for b in As[i + 1:]), default=0.0)
    return affine_denorm(sol.T.numpy()), gap


@torch.no_grad()
def infer_affine(model, opt, sar, num, thr, gen=None):
    """一对图（(1,H,W) 输入）正常推理（粗级每格取最高分位置、细化到尺度 1），按可信度抽 num 个点、RANSAC thr px 拟合仿射
    （同参照的拟合）。返回仿射（原网格）或 None。"""
    f1, f2 = features(model, opt[None], sar[None])
    cls, cert = coarse(model, f1, f2)
    P = cls.float().softmax(1)
    flow, ce = refine(model, f1, f2, anchor_flow(P, P.argmax(1)), cert.float())
    return fit_many(flow, ce, num, thr, gen)[0][0]


def multi_ref(estimate, sar, A0, Ts, h, w):
    """多扰动互相核对（#217）。estimate(SAR 输入 (1,H,W)) → 仿射（光学 → 这张 SAR，原网格）或 None；sar：已扰动的
    SAR 输入；A0：它自己的估计；Ts：额外的已知扰动（原网格角点约定 2×3）。每个 T 施加到 sar 上再估计 A'，换算回 sar 的
    坐标 T⁻¹∘A'。返回 (参照仿射或 None, 最大两两距离 px, [各估计])，见 consensus。"""
    As = [A0]
    for T in Ts:
        Ap = estimate(perturb_sar(sar, T))
        As.append(None if Ap is None else compose(inv_affine(T), Ap))
    A, gap = consensus(As, h, w)
    return A, gap, As


# ---------- 细化：精确梯度与逐级局部抽签（#201） ----------

def _mu(dec, s, a, b, fin, cin, H, W):
    """尺度 s 的细化层从输入 warp fin、certainty cin 算出的输出 μ（带梯度）。"""
    return _mu_cert(dec, s, a, b, fin, cin, H, W)[0]


def _mu_cert(dec, s, a, b, fin, cin, H, W):
    """同 _mu，另返回这一级输出的 certainty logits cin + Δcert（带梯度；即 refine 里这一级之后的 certainty，#221）。"""
    d_flow, d_cert = dec.conv_refiner[str(s)](a, b, fin, scale_factor=1, logits=cin)
    return fin + _disp(dec, s, d_flow, H, W), cin + d_cert


@torch.no_grad()
def rft_target(reward, keep, stats=None, level="coarse"):
    """沿采样维取第一个最高分，整组同分或画面掩码为零时跳过，并按需记录各组计数。"""
    best, index = reward.max(dim=0)
    tied = best == reward.amin(dim=0)
    active = ~tied & torch.isfinite(best)
    if keep is not None:
        active = active & keep.bool()
    if stats is not None:
        # 直方图记未变换的奖励。用范围外的值排除跳过的位置。
        wins = best.masked_fill(~active, float("nan"))
        bins = torch.histc(wins, bins=10, min=0, max=1)
        counts = torch.stack((tied.sum(), (~active).sum(), (wins == 0).sum(), (wins < 0).sum(), (wins > 1).sum()))
        names = ("tied", "skipped", "win_zero", "win_below0", "win_above1", *(f"win_bin{i}" for i in range(10)))
        for name, value in zip(names, torch.cat((counts, bins)).tolist()):
            stats.setdefault(f"rft_{level}_{name}", []).append(value)
        stats.setdefault(f"rft_{level}_groups", []).append(best.numel())
    return index, active


def level_loss(mu, A, s, sig, p, mode, gen=None, keep=None, rft_stats=None):
    """一级：带梯度的 μ (1,2,h,w) → (loss, (奖励, 距离))。mode = grad：−mean_像素 r(μ)，对 μ 求导；local：从 μ 抽
    fine_group 次 x = μ + σε（随机数取自 gen，不给时用全局发生器），按 r(x) 打分、advantage，
    loss = −mean(优势 · log π)，log π = −‖x − μ‖² / 2σ²；rft 开启时只对胜出坐标计算正的平方误差项。
    keep 是可选的 (h,w) 逐像素掩码（#221），分母始终为全网格大小。"""
    if mode == "grad":
        r, d = level_reward(mu, A, s, p)
        return -(r if keep is None else r * keep).mean(), (r.detach(), d.detach())
    with torch.no_grad():
        x = mu.detach() + sig * torch.randn((p["fine_group"],) + tuple(mu.shape[1:]), device=mu.device, generator=gen)
        r, d = level_reward(x, A, s, p)
    if p.get("rft", False):
        index, active = rft_target(r, keep, rft_stats, s)
        target = x.gather(0, index[None, None].expand(1, x.shape[1], -1, -1))
        residual = torch.where(active, target - mu, 0.0)
        return residual.square().sum(1).mean() / (2 * sig ** 2), (r, d)
    with torch.no_grad():
        adv = advantage(r, p["baseline"])
        if keep is not None:
            adv = adv * keep
    lp = -(x - mu).square().sum(1) / (2 * sig ** 2)
    return -(adv * lp).mean(), (r, d)


def fine_direct(dec, f1, f2, traj, A, sig, p, backward, factor, w=1.0, keep=None, masks=None, bce=0.0, gen=None,
                ces=None, rft_stats=None):
    """fine_mode = grad / local 的细化损失：sig 里的每一级从正常推理轨迹 traj（refine 记下的）这一级的输入起，带梯度
    重算 μ，逐级对损失做 backward；特征上的梯度与替身项同 fine_surrogate。fine_policy_levels 限制 w · level_loss
    的适用级，默认覆盖 sig 中的所有级。
    keep：可选，尺度 → (h,w) 逐像素权重（见 level_loss）。bce > 0 时（#221）loss_s 另加 bce · BCE(这一级输出的
    certainty logits, masks[s])，masks：尺度 → (h,w) 画面内掩码；这一项不乘 w。
    ces：可选的空 dict，填入各级输出的 certainty logits (h,w)（detach，只记录用，#256）。
    返回 (替身项, {尺度: (奖励, 距离)}, {尺度: BCE 值}（bce = 0 时为空）)。"""
    H, W = f1[1].shape[-2:]
    policy_levels = p.get("fine_policy_levels")
    if policy_levels is None:
        policy_levels = sig
    levels = [s for s in sig if s in policy_levels or bce]
    leaf1 = {s: f1[s].detach().requires_grad_() for s in levels}
    leaf2 = {s: f2[s].detach().requires_grad_() for s in levels}
    val, out, lc = 0.0, {}, {}
    for s in levels:
        fin, cin, _ = traj[s]
        mu, ce = _mu_cert(dec, s, leaf1[s], leaf2[s], fin, cin, H, W)
        if ces is not None:
            ces[s] = ce[0, 0].detach()
        loss = 0.0
        if s in policy_levels:
            loss, out[s] = level_loss(mu, A, s, sig[s], p, p["fine_mode"], gen, keep=None if keep is None else keep[s],
                                      rft_stats=rft_stats)
            loss = w * loss
        if bce:
            l_c = F.binary_cross_entropy_with_logits(ce[0, 0].float(), masks[s].float())
            lc[s] = float(l_c)
            loss = loss + bce * l_c
        backward(loss)
        val += float(loss)
    return _surrogate(f1, f2, leaf1, leaf2, factor, val), out, lc


def grad_cos(dec, f1, f2, traj, A, sig, p, seed=0):
    """同一对图、同一轨迹上 local 与 grad 两种细化损失的梯度的余弦相似度（诊断，用 autograd.grad，不碰 .grad；
    local 的抽签用以 seed 起的独立发生器，不动训练的随机数流）。返回 cos_s（尺度 s 细化层的参数）、cosf_s（尺度 s 的
    两图特征）、cos（各级细化层参数拼成一个向量）。求导前损失乘 1024（余弦与它无关），免得半精度的细化层里梯度下溢。"""
    H, W = f1[1].shape[-2:]
    gen = torch.Generator(device=f1[1].device).manual_seed(seed)
    cos = lambda u, v: float((u * v).sum() / (u.norm() * v.norm()).clamp(min=1e-30))
    out, tot = {}, {"grad": [], "local": []}
    for s in sig:
        a, b = f1[s].detach().requires_grad_(), f2[s].detach().requires_grad_()
        ps = [q for q in dec.conv_refiner[str(s)].parameters() if q.requires_grad]
        fin, cin, _ = traj[s]
        mu = _mu(dec, s, a, b, fin, cin, H, W)
        g = {}
        for mode in ("grad", "local"):
            loss, _ = level_loss(mu, A, s, sig[s], p, mode, gen)
            gr = torch.autograd.grad(loss * 1024.0, ps + [a, b], retain_graph=True, allow_unused=True)
            g[mode] = [torch.zeros_like(q).flatten().float() if x is None else x.flatten().float()
                       for x, q in zip(gr, ps + [a, b])]
            tot[mode] += g[mode][:len(ps)]
        out[f"cos_{s}"] = cos(torch.cat(g["grad"][:len(ps)]), torch.cat(g["local"][:len(ps)]))
        out[f"cosf_{s}"] = cos(torch.cat(g["grad"][len(ps):]), torch.cat(g["local"][len(ps):]))
    out["cos"] = cos(torch.cat(tot["grad"]), torch.cat(tot["local"]))
    return out


# ---------- reward ----------

def fit(flow, cert, num, thr):
    """一份样本：尺度 1 的 warp (2,H,W) 与 certainty (1,H,W) → (仿射 A 或 None, 内点数)。"""
    return fit_many(flow[None], cert[None], num, thr)[0]


_POOL = None


def fit_many(flows, certs, num, thr, gen=None):
    """G 份样本各自抽点、RANSAC。抽点在 GPU 上依次做（随机数取自 gen，不给时用全局发生器），RANSAC 用线程并行（cv2 放开 GIL；fit_affine 每次调用前重置
    本线程的随机种子，结果与串行相同）。返回 [(A 或 None, 内点数)]。
    warp 含非有限值、或 certainty 经 sigmoid 后全为 0 / 非有限（模型发散时出现）的样本抽不出点，记为拟合失败 (None, 0)。"""
    global _POOL
    from concurrent.futures import ThreadPoolExecutor
    if _POOL is None:
        _POOL = ThreadPoolExecutor(8)
    Ms = []
    for f, c in zip(flows, certs):
        pc = c.float().sigmoid()
        if not (bool(torch.isfinite(f).all()) and bool(torch.isfinite(pc).all()) and float(pc.sum()) > 0):
            Ms.append(None)
            continue
        p0, p1, _ = sample_matches(f, c, num, gen=gen)
        Ms.append(np.c_[p0, p1, np.ones(len(p0))].astype(np.float32))
    out = list(_POOL.map(lambda M: (None, None, None) if M is None else fit_affine(M, thr), Ms))
    return [(A, 0 if inl is None else int(inl.sum())) for A, inl, _ in out]


def r1_cells(flow, A, thr, hw_c):
    """逐像素分级残差，按粗格取均值 → (h_c, w_c)。A 为 None 时全 0。"""
    if A is None:
        return torch.zeros(hw_c, device=flow.device)
    h, w = flow.shape[-2:]
    An = torch.from_numpy(affine_norm(A)).to(flow.device).float()
    g = grid(h, w, flow.device)
    pred = torch.einsum("ij,hwj->hwi", An[:, :2], g) + An[:, 2]
    res = (flow.permute(1, 2, 0).float() - pred).norm(dim=-1) * (HW / 2)
    r = (1 - (res / thr) ** 2).clamp(min=0)
    return F.adaptive_avg_pool2d(r[None, None], hw_c)[0, 0]


def sar_valid(sar):
    """SAR 输入 (1,H,W) 上非补零区的掩码：像素值 < 1/255 的视为补零，再外扩 4 px。"""
    bad = (sar < 1 / 255).float()[None]
    return F.max_pool2d(bad, 9, 1, 4)[0, 0] < 0.5


def in_frame(A, sar, h, w):
    """仿射 A（原网格）把 h×w 格中心映射到的位置是否落在 SAR 画面内、且不在补零区（sar_valid）→ (h,w) bool。
    sar：SAR 输入 (1,H,W)。与 ncc 的重叠区判定是同一个概念，但这里按格心最近邻取一个点（> 0.5），ncc 按像素双线性
    取、要求完全不沾补零区（> 0.999）。"""
    An = torch.from_numpy(affine_norm(A)).to(sar.device).float()
    x2 = torch.einsum("ij,hwj->hwi", An[:, :2], grid(h, w, sar.device)) + An[:, 2]
    v = F.grid_sample(sar_valid(sar)[None, None].float(), x2[None], mode="nearest", align_corners=False)[0, 0]
    return (x2.abs() < 1).all(-1) & (v > 0.5)


def ncc(opt, sar, valid, A, min_px=1000):
    """用 A 把 SAR 拉到光学网格，在重叠区（落在 SAR 画面内且不在补零区）上算灰度 NCC。A 为 None 或重叠太少时为 −1。"""
    if A is None:
        return -1.0
    h, w = opt.shape[-2:]
    An = torch.from_numpy(affine_norm(A)).to(opt.device).float()
    x2 = torch.einsum("ij,hwj->hwi", An[:, :2], grid(h, w, opt.device)) + An[:, 2]
    s = F.grid_sample(sar[None].float(), x2[None], align_corners=False, mode="bilinear")[0, 0]
    v = F.grid_sample(valid[None, None].float(), x2[None], align_corners=False, mode="bilinear")[0, 0]
    m = (x2.abs() < 1).all(-1) & (v > 0.999)
    if int(m.sum()) < min_px:
        return -1.0
    a, b = opt[0][m].float(), s[m]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / ((a * a).sum() * (b * b).sum()).sqrt().clamp(min=1e-12))


def distance_reward(d, shape="ripe", delta=8.0, tau=16.0, r_out=-0.1):
    """离参照的距离 d（张量，px）→ 同形状的奖励。ripe：d ≤ tau 时 1 − ½(d/delta)²，否则 r_out（RIPE++ 分级奖励）；
    clip：max(1 − ½(d/delta)², r_out)；gauss：exp(−½(d/delta)²)；cauchy：1 / (1 + ½(d/delta)²)。
    clip、gauss、cauchy 不用 tau，gauss、cauchy 不用 r_out。"""
    q = 0.5 * (d / delta) ** 2
    if shape == "ripe":
        return torch.where(d <= tau, 1 - q, torch.full_like(d, r_out))
    if shape == "clip":
        return (1 - q).clamp(min=r_out)
    if shape == "gauss":
        return torch.exp(-q)
    if shape == "cauchy":
        return 1 / (1 + q)
    raise ValueError(f"shape 可选 {SHAPES}，得到 {shape!r}")


def ref_cells(fc, A, delta, tau, r_out, shape="ripe"):
    """fc：G 份粗 warp (G,2,h,w)；A：参照仿射（原网格）或 None → (逐格奖励 (G,h,w), 距离 d (G,h,w) 或 None)。
    d 为 fc 与 A 把格子中心映射到的位置之间的距离（原网格 px），按 shape 换成奖励（distance_reward）。"""
    G, _, h, w = fc.shape
    if A is None:
        return torch.zeros(G, h, w, device=fc.device), None
    An = torch.from_numpy(affine_norm(A)).to(fc.device).float()
    pred = torch.einsum("ij,hwj->hwi", An[:, :2], grid(h, w, fc.device)) + An[:, 2]
    d = (fc.permute(0, 2, 3, 1).float() - pred).norm(dim=-1) * (HW / 2)
    return distance_reward(d, shape, delta, tau, r_out), d


def advantage(r, baseline):
    """r (G, ...) → 策略梯度的权重：loo 减留一均值，none 原样。"""
    return loo(r) if baseline == "loo" else r


def loo(r):
    """留一优势：r (G, ...) → r − 其余 G−1 份的均值。"""
    G = r.shape[0]
    return r - (r.sum(0, keepdim=True) - r) / (G - 1)


# ---------- 训练成分 ----------

class OccCtx(NamedTuple):
    """遮挡约束奖励（#249）：一对图做新项要用的现有项中间量。"""
    b: int          # 批内序号
    A: object       # 参照仿射（原网格）
    m: object       # 粗级画面内掩码 (h,w) 或 None
    masks: object   # 细化各级画面内掩码 {尺度: (h,w)} 或 None
    r0: object      # 原图粗级各份的奖励 (G,h,w)
    d0: object      # 原图粗级各份离参照的距离 (G,h,w)
    traj0: dict     # 原图正常推理轨迹


class Kept(NamedTuple):
    """样本筛选（#245）选中的一对：pair 标识、参照仿射（或 None）、内点数、内点比例。"""
    pair: str
    A: object
    n: int
    ratio: float


def _scr_fresh():
    """样本筛选的逐步计数：这一步本卡取了几对、被丢对的内点比例、参照推理耗时、选中的一对。"""
    return {"drawn": 0, "disc": [], "t": 0.0, "kept": None}


class Term:
    def __init__(self, p, model, ds):
        self.p, self.model = p, model
        # 参照模型（#202、#216）：frozen_ref 时全程冻结；ref_ema 时同一份拷贝由 self.slow 每步做滑动平均（名字沿用 frozen）
        self.frozen = frozen_copy(model) if p.get("frozen_ref") or p.get("ref_ema") else None
        self.slow = SlowRef(model, self.frozen, p["ref_ema"]) if p.get("ref_ema") else None    # EMA 参照（#216）
        self.calls = 0
        self.obs = RT.Observer(p, model, ds) if p.get("obs_every") else None   # 固定观察集（#209）
        self.screening = bool(p.get("screen"))      # 样本筛选（#245）：训练循环取到每对图先调 screen
        self._scr = _scr_fresh()
        self.sim_diag = SIM.Diag(p, model, ds) if p.get("sim") else None     # 图像相似度约束奖励的验证集诊断（#252）

    @torch.no_grad()
    def ref_fit(self, i0, i1):
        """参照模型（无副本时用当前模型）对一对图（(1,1,H,W) 输入）正常推理、拟合参照仿射，同 __call__ 里的参照：
        粗级每格取最高分位置、细化到尺度 1，按可信度抽 num 个点、RANSAC ransac px。返回 (A_ref 或 None, 内点数)。"""
        ref = self.model if self.frozen is None else self.frozen
        z1, z2 = features(ref, i0, i1)
        zcls, zcert = coarse(ref, z1, z2)
        Pz = zcls.float().softmax(1)
        zf, zc = refine(ref, z1, z2, anchor_flow(Pz, Pz.argmax(1)), zcert.float())
        return fit_many(zf, zc, self.p["num"], self.p["ransac"])[0]

    def screen(self, batch, device):
        """样本筛选（#245）：一对图（batch 只有一对）→ (是否学这对, 记录 {pair, ratio, keep})。内点比例 = 参照拟合的
        内点数 ÷ num（拟合失败为 0），≥ screen 时学；学的对的参照仿射留给紧接着的 __call__ 沿用。"""
        t0 = time.time()
        pair = batch["pair"][0]
        A, n = self.ref_fit(batch["image0"].to(device), batch["image1"].to(device))
        ratio = n / self.p["num"]
        keep = ratio >= self.p["screen"]
        s = self._scr
        s["drawn"] += 1
        s["t"] += time.time() - t0
        if keep:
            s["kept"] = Kept(pair, A, n, ratio)
        else:
            s["disc"].append(ratio)
        return keep, {"pair": pair, "ratio": round(ratio, 5), "keep": keep}

    def state_dict(self):
        sd = {"calls": self.calls}
        if self.slow is not None:
            sd["slow"] = self.slow.state_dict()
        return sd

    def load_state_dict(self, sd):
        self.calls = sd["calls"]
        if self.slow is not None:
            self.slow.load_state_dict(sd["slow"])

    def ddp_tensors(self):
        """多卡时要检查各卡一致的张量（#226）：EMA 参照的 fp32 影子权重。"""
        return self.slow.shadow if self.slow is not None else []

    def observe(self, step):
        """每 obs_every 步（含第 0 步）在观察集上记一次（#209）；其余步返回 None。"""
        if self.obs is None or step % self.p["obs_every"]:
            return None
        return self.obs(step)

    @torch.no_grad()
    def after_update(self, st):
        """EMA 参照往当前参数走一步（#216）；trace：参数更新后在同一批图上再做一次粗匹配，记进 st.trace 的 *_post（#209）。"""
        if self.slow is not None:
            self.slow.update()
        if not self.p["trace"]:
            return
        i0, i1 = st.images()
        f1, f2 = features(self.model, i0, i1)
        cls, cert = coarse(self.model, f1, f2)
        cls = cls.float()
        rows = [{f"{x}_post": v.cpu().numpy() for x, v in RT.coarse_state(
            cls[b].softmax(0), (cls[b] / self.p["temp"]).softmax(0), cert[b], anchor_flow).items()}
            for b in range(len(cls))]
        st.trace.update(stack_rows(rows))

    @torch.no_grad()
    def cross_check(self, opt, sar, A0, b, h, w):
        """一对图（opt、sar：(1,H,W) 输入）的多扰动核对（#217）：抽 mp_n 个 T，当前模型正常推理、拟合（同参照），见 multi_ref。
        T 与抽点的随机数都取自以 (torch 初始种子, 调用次数, 批内序号) 起的独立发生器，不动训练的随机数流。"""
        p, model = self.p, self.model
        key = [torch.initial_seed() % 2 ** 32, self.calls, b]
        rng = np.random.default_rng(key)
        gen = torch.Generator(device=sar.device).manual_seed(int(np.random.default_rng(key + [1]).integers(2 ** 62)))
        Ts = [augment.sample_T(rng, p["mp_shift"], p["mp_rot"], p["mp_scale"], disk=p["mp_disk"])
              for _ in range(p["mp_n"])]
        return multi_ref(lambda x: infer_affine(model, opt, x, p["num"], p["ransac"], gen), sar, A0, Ts, h, w)

    def __call__(self, st):
        p, model = self.p, self.model
        rft = p.get("rft", False)
        self.calls += 1
        i0, i1 = st.images()
        f1, f2 = features(model, i0, i1)
        cls, cert = coarse(model, f1, f2)
        cls = cls.float()
        B, C, h, w = cls.shape
        logp_all = F.log_softmax(cls / p["temp"], 1)
        loss = torch.zeros((), device=cls.device)
        stats = {k: [] for k in ("rew", "rew_sd", "n_inl", "H", "pmode", "nonmode", "d_anchor", "t_roll", "t_fit")}
        if p["reward"] == "ref":
            stats.update(ref_ok=[], d_ref=[], in_tau=[])
        need_mask = p["frame_mask"] or p["cert_bce"] or p["gate"] or p["spread"]
        if need_mask:
            stats.update(in_frame=[], l_cert=[])
        if p["gate"]:
            stats.update(gated=[], gate_det=[], gate_sv=[], gate_in=[], ref_det=[], ref_sv=[])
        if p["spread"]:
            stats.update(H_bar=[], l_spread=[])
        kept = None     # 样本筛选（#245）：screen 已对这对图拟合好的参照
        if self.screening:
            sc = self._scr
            kept = sc["kept"]
            if B != 1 or kept is None or kept.pair != st.batch["pair"][0]:
                raise RuntimeError("[rloo] screen 打开时每对图要先经 screen 选中（训练循环 finetune/train.py 的 screened）")
            stats.update(scr_ratio=[kept.ratio], scr_drawn=[sc["drawn"]], t_scr=[sc["t"]])
            if sc["disc"]:
                stats["scr_disc"] = [float(np.mean(sc["disc"]))]
            self._scr = _scr_fresh()
        if self.frozen is not None:
            stats.update(cur_ok=[], d_cur=[], ref_gap=[])
        if p["mp_n"]:
            stats.update(mp_gap=[], mp_block=[], mp_fail=[])
        lv = p["levels"]
        sig = {s_: p["k"] * s_ / (HW / 2) for s_ in lv}       # σ（归一化坐标）
        fine = torch.zeros((), device=cls.device)
        if lv:
            stats.update({f"{n}_{s_}": [] for s_ in lv for n in ("rew", "rew_sd", "d", "d90", "zero")},
                         t_roll_fine=[], t_fine=[], l_coarse=[], l_fine=[])
        rows = []
        occ_ctx = []    # 遮挡约束奖励（#249）：各对做新项要用的现有项中间量
        sim_ctx = []    # 图像相似度约束奖励（#252）：各对的样本与优势
        cyc_ctx = []    # 正反向互逆约束奖励（#255）
        for b in range(B):
            m = None    # 画面内掩码（frame_mask / cert_bce / gate / spread）
            blocked = False     # 参照合理性检查没过（#216）
            block = False   # 多扰动核对没通过（#217）：这对图优势置零
            with torch.no_grad():
                q = logp_all[b].exp()                                            # (C,h,w)
                k = torch.multinomial(q.reshape(C, -1).T, p["group"], replacement=True).T.reshape(-1, h, w)
                P = cls[b:b + 1].softmax(1)
                fb = {s: x[b:b + 1] for s, x in f1.items()}
                gb = {s: x[b:b + 1] for s, x in f2.items()}
                t0 = time.time()
                if p["reward"] == "ref":    # 只细化不抽签的一份（正常推理）；各份样本只用粗 warp
                    traj = {} if lv else None
                    flow, ce = refine(model, fb, gb, anchor_flow(P, P.argmax(1)), cert[b:b + 1].float(), traj)
                else:
                    flow, ce = rollout(model, fb, gb, P, cert[b:b + 1].float(), k, p["chunk"])
                torch.cuda.synchronize()
                t1 = time.time()
                if kept is not None and self.frozen is None:
                    fits = [(kept.A, kept.n)]
                else:
                    fits = fit_many(flow, ce, p["num"], p["ransac"])
                stats["t_roll"].append(t1 - t0)
                stats["t_fit"].append(time.time() - t1)
                if p["reward"] == "ref":
                    A_ref, n_ref = fits[0]
                    fc = anchor_flow(P.expand(p["group"], -1, -1, -1), k)
                    if self.frozen is not None:     # 参照换成冻结的初始模型；当前模型的仿射只用来记录
                        A_cur = A_ref
                        A_ref, n_ref = (kept.A, kept.n) if kept is not None else                             self.ref_fit(i0[b:b + 1], i1[b:b + 1])     # 样本筛选时已拟合过（#245）
                        _, dc = ref_cells(fc, A_cur, p["delta"], p["tau"], p["r_out"], p["shape"])
                        stats["cur_ok"].append(float(A_cur is not None))
                        if dc is not None:
                            stats["d_cur"].append(float(dc.mean()))
                        gap = affine_gap(A_ref, A_cur, h, w)
                        if gap is not None:
                            stats["ref_gap"].append(gap)
                    if p["mp_n"] and A_ref is not None:     # 多扰动互相核对（#217）
                        A_mp, gap, As = self.cross_check(i0[b], i1[b], A_ref, b, h, w)
                        block = not gap <= p["mp_thr"]
                        stats["mp_block"].append(float(block))
                        stats["mp_fail"].append(float(any(A is None for A in As)))
                        if A_mp is not None:
                            A_ref = A_mp
                            stats["mp_gap"].append(gap)
                    r, d = ref_cells(fc, A_ref, p["delta"], p["tau"], p["r_out"], p["shape"])
                    stats["ref_ok"].append(float(A_ref is not None))
                    if d is not None:
                        stats["d_ref"].append(float(d.mean()))
                        stats["in_tau"].append(float((d <= p["tau"]).float().mean()))
                    if need_mask and A_ref is not None:
                        m = in_frame(A_ref, i1[b], h, w)
                        stats["in_frame"].append(float(m.float().mean()))
                        if p["erase_cert"]:     # 被擦除区域可信度约束（#256）：被擦处移出掩码（目标 0、优势置零）
                            e = ER.erased(A_ref, st.batch["occ"][b].to(m.device), h, w)
                            ER.split_stats(cert[b, 0], m, e, stats)
                            m = ER.target(m, e)
                    if p["gate"] and A_ref is not None:
                        bad = gate_check(A_ref, stats["in_frame"][-1], p)
                        blocked = any(bad.values())
                        stats["gated"].append(float(blocked))
                        for key, v in bad.items():
                            stats[f"gate_{key}"].append(float(v))
                        det, svr = affine_shape(A_ref)       # 只记录；gate_check 里同样算过一遍，开销可忽略
                        stats["ref_det"].append(det)
                        stats["ref_sv"].append(svr)
                elif p["reward"] == "r1":
                    r = torch.stack([r1_cells(flow[g], A, p["ransac"], (h, w)) for g, (A, _) in enumerate(fits)])
                elif p["reward"] == "ncc":
                    valid = sar_valid(i1[b])
                    r = torch.tensor([ncc(i0[b], i1[b], valid, A) for A, _ in fits], device=cls.device)[:, None, None]
                else:
                    r = torch.rand(p["group"], h, w, device=cls.device)
                if rft:
                    keep_coarse = m if p["frame_mask"] else None
                    if blocked or block:
                        keep_coarse = torch.zeros_like(r[0], dtype=torch.bool)
                    winner, active = rft_target(r, keep_coarse, stats)
                    target = k.gather(0, winner[None])
                else:
                    adv = advantage(r, p["baseline"]).expand(p["group"], h, w)
                    if p["frame_mask"] and m is not None:
                        adv = adv * m
                    if blocked or block:
                        adv = adv * 0
                if lv and A_ref is not None:     # 正常推理轨迹上各级 μ 离参照的距离（#201）
                    for s_, (_, _, mu_) in traj.items():
                        stats.setdefault(f"dmu_{s_}", []).append(float(level_reward(mu_, A_ref, s_, p)[1].mean()))
                if lv and A_ref is not None and p["fine_mode"] == "chain":   # 细化加噪（#192）：全部链再跑一遍，各加噪级逐像素打分、各自 RLOO
                    t2 = time.time()
                    rec, _ = rollout_noisy(model, fb, gb, P, cert[b:b + 1].float(), k, sig, p["chunk"])
                    adv_f = {}
                    for s_ in lv:
                        r_s, d_s = level_reward(rec[s_][2], A_ref, s_, p)
                        adv_f[s_] = advantage(r_s, p["baseline"])
                        _level_stats(stats, s_, r_s, d_s)
                    torch.cuda.synchronize()
                    stats["t_roll_fine"].append(time.time() - t2)
                mode = q.argmax(0)
                G_, res = anchors(C, cls.device)
                stats["rew"].append(float(r.mean()))
                stats["rew_sd"].append(float(r.std(0).mean()))
                stats["n_inl"].append(float(np.mean([n for _, n in fits])))
                stats["H"].append(float(-(q * logp_all[b]).sum(0).mean()))
                stats["pmode"].append(float(q.max(0).values.mean()))
                stats["nonmode"].append(float((k != mode).float().mean()))
                stats["d_anchor"].append(float(((G_[k] - G_[mode]).norm(dim=-1) * (HW / 2)).mean()))
                if p["trace"]:     # 逐步记录（#209）
                    tr = RT.step_trace(q, P[0], k, r, d, adv, cert[b], ce[0], A_ref, n_ref, p["temp"], anchor_flow)
                    occ = st.batch.get("occ")
                    tr.update({x: v.cpu().numpy() for x, v in
                               RT.sar_masks(i1[b], None if occ is None else occ[b]).items()})
                    if "T" in st.batch:
                        tr["T"] = st.batch["T"][b].double().numpy()
                    if lv and A_ref is not None:
                        tr.update(RT.traj_trace(traj, A_ref))
                        if p["fine_mode"] == "chain":
                            for s_ in lv:
                                tr.update(RT.level_trace(s_, *level_reward(rec[s_][2], A_ref, s_, p), adv_f[s_]))
            if rft:
                coarse_nll = -_logp(logp_all[b], target)[0]
                loss = loss + torch.where(active, coarse_nll, 0.0).mean() / B
            else:
                loss = loss - (adv * _logp(logp_all[b], k)).mean() / B
            if p["spread"]:     # 格子分散约束（#216）
                l_sp, H_bar = spread_loss(logp_all[b], m, p["spread_h0"])
                loss = loss + p["spread"] * l_sp / B
                stats["H_bar"].append(float(H_bar))
                stats["l_spread"].append(float(l_sp))
            if p["cert_bce"] and m is not None and not blocked:
                l_cert = F.binary_cross_entropy_with_logits(cert[b, 0].float(), m.float())
                loss = loss + p["cert_bce"] * l_cert / B
                stats["l_cert"].append(float(l_cert))
            if lv and A_ref is not None:
                t3 = time.time()
                fb, gb = {s_: x[b:b + 1] for s_, x in f1.items()}, {s_: x[b:b + 1] for s_, x in f2.items()}
                dec = model.model.decoder
                stop = blocked or block     # 检查或多扰动核对没过：细化的策略梯度项也置零（#221）
                if p["fine_mode"] == "chain":
                    if stop:
                        adv_f = {s_: a_ * 0 for s_, a_ in adv_f.items()}
                    fine = fine + fine_surrogate(dec, fb, gb, rec, adv_f, sig, p["chunk"], st.optim.backward,
                                                 st.optim.factor(), p["weight"] * p["fine_w"] / B)
                else:
                    masks = keep = None     # 细化各级的画面内掩码（#221）：参照仿射把这一级的像素中心映射到画面内
                    if p["fine_mask"] or p["fine_cert_bce"]:
                        masks = {s_: in_frame(A_ref, i1[b], *traj[s_][0].shape[-2:]) for s_ in lv}
                        for s_, m_ in masks.items():
                            stats.setdefault(f"in_{s_}", []).append(float(m_.float().mean()))
                    ces = era = None
                    if p["erase_cert"] and masks is not None:   # #256：同粗级，被擦处移出各级掩码
                        ces, era = {}, {s_: ER.erased(A_ref, st.batch["occ"][b].to(cls.device), *m_.shape)
                                        for s_, m_ in masks.items()}
                        masks0, masks = masks, {s_: ER.target(m_, era[s_]) for s_, m_ in masks.items()}
                    if p["fine_mask"] or stop:
                        keep = {s_: (masks[s_].float() if p["fine_mask"]
                                     else torch.ones(traj[s_][0].shape[-2:], device=cls.device)) * (0.0 if stop else 1.0)
                                for s_ in lv}
                    # 细化 certainty 的 BCE 同粗级 cert_bce：只有参照合理性检查没过时不做，多扰动核对没过时照常
                    bce = 0.0 if blocked or masks is None else p["weight"] * p["fine_cert_bce"] / B
                    sur, rd, lc = fine_direct(dec, fb, gb, traj, A_ref, sig, p, st.optim.backward, st.optim.factor(),
                                              p["weight"] * p["fine_w"] / B, keep, masks, bce, ces=ces, rft_stats=stats)
                    fine = fine + sur
                    for s_, c_ in (ces or {}).items():
                        ER.split_stats(c_, masks0[s_], era[s_], stats, f"_{s_}")
                    for s_, v in lc.items():
                        stats.setdefault(f"l_cert_{s_}", []).append(v)
                    for s_, (r_s, d_s) in rd.items():
                        _level_stats(stats, s_, r_s, d_s)
                        if p["trace"]:
                            tr.update(RT.level_trace(s_, r_s, d_s))
                if p["cos_every"] and b == 0 and (self.calls - 1) % p["cos_every"] == 0:
                    for key, v in grad_cos(dec, fb, gb, traj, A_ref, sig, p, self.calls).items():
                        stats.setdefault(key, []).append(v)
                torch.cuda.synchronize()
                stats["t_fine"].append(time.time() - t3)
            if p["occ"] and A_ref is not None:
                occ_ctx.append(OccCtx(b, A_ref, m, masks, r, d, traj))
            if p["eqv"] and A_ref is not None:     # 已知扰动等变约束奖励（#253）：同样的中间量
                occ_ctx.append(OccCtx(b, A_ref, m, masks, r, d, traj))
            if p["sim"]:
                sim_ctx.append(SIM.pair_ctx(p, i0[b], i1[b], fc, k, d, m, b, stats))
            if p["cyc"] and A_ref is not None:
                cyc_ctx.append(CY.Ctx(b, A_ref, k, fc, m, masks, traj))
            if p["trace"]:
                rows.append(tr)
        if rows:
            st.trace.update(stack_rows(rows))
        if lv:
            stats["l_coarse"].append(float(p["weight"] * loss))
            stats["l_fine"].append(float(fine))
        total = p["weight"] * loss + fine
        if p["occ"]:
            val = self._occ(st, i0, i1, total, occ_ctx, B, sig, stats)
            return torch.zeros((), device=i0.device) + val, _mean_stats(stats), False
        if p["eqv"]:
            val = EQ.apply(self, st, i0, i1, total, occ_ctx, B, sig, stats)
            return torch.zeros((), device=i0.device) + val, _mean_stats(stats), False
        if p["sim"]:
            val = SIM.apply(self, st, total, logp_all, sim_ctx, B, stats)
            return torch.zeros((), device=i0.device) + val, _mean_stats(stats), False
        if p["cyc"]:
            val = CY.step(self, st, i0, i1, total, cyc_ctx, logp_all, f1, f2, B, sig, stats)
            return torch.zeros((), device=i0.device) + val, _mean_stats(stats), False
        if p["selfpair"]:   # 同模态自配对约束奖励（#254）
            val = SP.step(self, st, total, B, sig, stats)
            return torch.zeros((), device=i0.device) + val, _mean_stats(stats), False
        return total, _mean_stats(stats), True

    def _occ(self, st, i0, i1, total, ctx, B, sig, stats):
        """遮挡约束奖励（#249）：现有项 total 先反向，再逐对算新项并反向，量两项的梯度范数（见模块说明「遮挡约束奖励」）。
        ctx：[OccCtx]。
        返回这一步的损失数值（现有项 + occ_w × 新项；只量不学时只有现有项）。"""
        p, optim = self.p, st.optim
        params = [q for q in self.model.params if q.requires_grad]
        fac = optim.factor()
        if total.requires_grad:
            optim.backward(total)
        val = float(total)
        if not ctx:
            return val
        g0 = OC.grads(params)
        w = p["occ_w"] if p["occ_w"] > 0 else 1.0
        t0 = time.time()
        occ_val = 0.0
        for c in ctx:
            l_o = self._occ_pair(st, i0[c.b:c.b + 1], i1[c.b:c.b + 1], c, w / B, sig, stats)
            optim.backward(l_o)
            occ_val += float(l_o)
        main_gn, occ_gn, main_all = (x / fac for x in OC.split_norms(params, g0))
        occ_gn /= w
        if all(map(math.isfinite, (main_gn, occ_gn, main_all))):     # GradScaler 溢出的步不记
            stats["main_gn"], stats["occ_gn"], stats["main_gn_all"] = [main_gn], [occ_gn], [main_all]
            if occ_gn > 0:
                stats["occ_coef"] = [main_gn / occ_gn]
            if main_gn > 0:
                stats["occ_ratio"] = [p["occ_w"] * occ_gn / main_gn]
        if p["occ_w"] == 0:      # 只量不学：撤掉新项的梯度
            OC.restore(params, g0)
        else:
            val += occ_val
        torch.cuda.synchronize()
        stats["t_occ"] = [time.time() - t0]
        return val

    def _occ_pair(self, st, i0, i1, c, w, sig, stats):
        """一对图的新项（#249）：生成遮挡版本，当前模型在它上面照现有项抽签、对原图的参照仿射 A 打分，光学被遮处与画面外
        优势置零。细化各级在 fine_direct 里已经反向；返回粗级项 + 细化替身项（都已乘 w · weight，细化另乘 fine_w），
        由调用者反向。i0、i1：(1,1,H,W)；c：OccCtx。"""
        p, model = self.p, self.model
        b, A, m, masks, r0, d0, traj0 = c
        dev = i0.device
        rng = np.random.default_rng([torch.initial_seed() % 2 ** 32, self.calls, b, 249])
        gen = torch.Generator(device=dev).manual_seed(int(rng.integers(2 ** 62)))
        side = p["occ_side"]
        box = OC.draw_box(rng, side)
        mo = OC.opt_mask(box, side, *i0.shape[-2:], dev)
        valid = sar_valid(i1[0])
        ms = OC.sar_mask(box, side, A, *i1.shape[-2:], dev) & valid      # 补零区保持 0
        o0 = OC.fill_noise(i0[0], mo, gen)
        o1 = OC.fill_noise(i1[0], ms, gen, valid)
        stats.setdefault("occ_fo", []).append(float(mo.float().mean()))
        stats.setdefault("occ_fs", []).append(float(ms.float().mean()))
        f1, f2 = features(model, o0[None], o1[None])
        cls, cert = coarse(model, f1, f2)
        cls = cls.float()
        _, C, h, wd = cls.shape
        logp = F.log_softmax(cls / p["temp"], 1)[0]
        with torch.no_grad():
            q = logp.exp()
            k = torch.multinomial(q.reshape(C, -1).T, p["group"], replacement=True, generator=gen).T.reshape(-1, h, wd)
            P = cls.softmax(1)
            traj = {}
            refine(model, f1, f2, anchor_flow(P, P.argmax(1)), cert.float(), traj)
            fc = anchor_flow(P.expand(p["group"], -1, -1, -1), k)
            r, d = ref_cells(fc, A, p["delta"], p["tau"], p["r_out"], p["shape"])
            vis = ~OC.opt_mask(box, side, h, wd, dev)
            if m is None:
                m = in_frame(A, i1[0], h, wd)
            adv = advantage(r, p["baseline"]) * (vis & m if p["frame_mask"] else vis)
            sel = vis & m
            if bool(sel.any()):
                for key, x in (("occ_rew", r), ("occ_rew0", r0), ("occ_d", d), ("occ_d0", d0)):
                    stats.setdefault(key, []).append(float(x[:, sel].mean()))
            if masks is None:
                masks = {s_: in_frame(A, i1[0], *traj[s_][0].shape[-2:]) for s_ in sig}
            vis_f = {s_: ~OC.opt_mask(box, side, *traj[s_][0].shape[-2:], dev) for s_ in sig}
            keep = {s_: (vis_f[s_] & masks[s_] if p["fine_mask"] else vis_f[s_]).float() for s_ in sig}
        l_c = -(adv * _logp(logp, k)).mean()
        sur, rd, _ = fine_direct(model.model.decoder, f1, f2, traj, A, sig, p, st.optim.backward, st.optim.factor(),
                                 w * p["weight"] * p["fine_w"], keep, gen=gen)
        with torch.no_grad():
            for s_, (r_s, _) in rd.items():
                sel_s = vis_f[s_] & masks[s_]
                if not bool(sel_s.any()):
                    continue
                stats.setdefault(f"occ_rew_{s_}", []).append(float(r_s[:, sel_s].mean()))
                for key, tr_ in ((f"occ_dmu_{s_}", traj), (f"occ_dmu0_{s_}", traj0)):
                    stats.setdefault(key, []).append(float(level_reward(tr_[s_][2], A, s_, p)[1][:, sel_s].mean()))
        return w * p["weight"] * l_c + sur


def _mean_stats(stats):
    return {k: round(float(np.mean(v)), 5) for k, v in stats.items() if v}


def _level_stats(stats, s, r, d):
    """一级的奖励 r 与距离 d（(N,h,w)，N 为链数 / 抽签次数）记进日志：均值、链间标准差（N > 1 时）、距离 90% 分位、
    奖励下溢为 0 的比例（#197）。"""
    stats[f"rew_{s}"].append(float(r.mean()))
    if r.shape[0] > 1:
        stats[f"rew_sd_{s}"].append(float(r.std(0).mean()))
    stats[f"d_{s}"].append(float(d.mean()))
    stats[f"d90_{s}"].append(float(torch.quantile(d.flatten()[::4].float(), 0.9)))
    stats[f"zero_{s}"].append(float((r == 0).float().mean()))


def _logp(logp, k):
    """logp (C,h,w)、k (G,h,w) → 每份每格所选锚点的 log π，(G,h,w)。"""
    G, h, w = k.shape
    return torch.gather(logp[None].expand(G, -1, -1, -1), 1, k[:, None])[:, 0]
