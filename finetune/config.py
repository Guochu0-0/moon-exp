"""每个方法的训练配置：`runs/<id>/configs/<方法>.toml`（「训练代码重构」#86）。

    base = "Q4"                 # 可选：先读同一实验里的 configs/Q4.toml，再用本文件覆盖（只能在同一实验内继承）

    [model]                     # 必填 name：loftr | roma（finetune/models/）
    name = "loftr"

    [optim]                     # 优化配方，见 OPTIM
    [run]                       # 种子、存 ckpt 等，见 RUN

    [cexp]                      # 训练成分：出现哪个表就用哪个成分（finetune/parts/），表里只写与默认不同的参数
    r_out = -0.25
    [neg]

展开（expand）= 合并 base → 填上全局默认、模型默认、各成分默认 → 校验。展开后的完整配置写进启动记录和 args.json，
读它就能知道这次训练的全部设置。未知的表或键直接报错，不静默忽略。
"""
from __future__ import annotations

import copy
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:            # 训练环境是 py3.10
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        from pip._vendor import tomli as tomllib

OPTIM = {
    "steps": 8000,          # 前向步数（每步一个 batch）
    "batch": 1,
    "lr": 1e-5,
    "wd": 0.0,              # AdamW 的 weight decay
    "warmup": 500,          # 线性 warmup 的步数；0 = 不用
    "warmup_start": 0.1,    # warmup 起点 lr 占 lr 的比例（上游 LoFTR 为 0.1）
    "sched": "cosine",      # warmup 之后：const 恒定 / cosine 降到 lr_min·lr
    "lr_min": 0.0,
    "lr_milestones": [],    # multistep：已完成的更新次数；之后的更新乘 lr_gamma（#267）
    "lr_gamma": 0.1,
    "amp_growth_interval": 2000,  # GradScaler 默认；上游 RoMa 用 1000000（#267）
    "clip": 0.0,            # 梯度范数裁剪阈值；0 = 不裁
    "accum": 1,             # 梯度累积：每 accum 步更新一次；步数、存 ckpt 仍按前向步计
    "ema": 0.0,             # 权重 EMA 的 decay；>0 时 ckpt 存 EMA 权重（#120）；0 = 不用
}
RUN = {
    "seed": 0,
    "workers": 4,           # DataLoader 进程数（A6000 的 /dev/shm 小，不超过 2）
    "save_every": 1000,     # 每多少步存一次 ckpt；0 = 不存
    "rolling_checkpoint": False,  # 普通周期存档覆盖最新快照；显式和末次存档保留独立文件
    "save_at": [],          # 额外存 ckpt 的步数
    "save_zero": True,      # 训练前存 ckpt_0
    "limit": 0,             # 只用 Train 的 N 对（均匀取样，调试用）；0 = 全部
    "split": "train",       # 训练用的 split，可用 + 连接；val / test 只用于有标注的上限参考（#96）
    "select": "val_peak",   # 驱动怎么选正式结果的 ckpt：val_peak 按 Val AUC@5 峰值 / last 最后一个（在 Test 上训练时用，#98）
    "log_update": False,    # 每次更新后把各部分参数的相对改变量记进日志（upd_<部分>，#197）；模型要提供 update_parts
    "stop_at": 0,           # 训到第几步停下（lr 调度仍按 [optim] steps，#209）；0 = 训满
    "save_optim": False,    # ckpt 另存续训状态（AdamW、GradScaler、随机数、数据顺序，#209），供 resume 用
    "resume": "",           # 从 save_optim 存下的 ckpt 接着训（相对仓库根或绝对路径，#209）；空 = 从头训
    "resume_epochs": False, # 允许后续 epoch 续训；只用于 workers=0 且数据加载无随机增强（#267）
    "segment_steps": 0,    # 驱动每段训练的更新步数；段间释放CUDA进程并重新等空卡（#267）
    "count_updates": False, # AMP溢出时不计入总更新预算；仅支持 accum=1（#267）
    "eval_gpus": [],       # 非空时用这些卡并行评独立Val存档，全部完成后才选模/评Test（#267）
    "record_hashes": False, # 启动时记录权重、固定标签、续训存档的SHA256（#267）
    "sweep": "all",         # all：逐个评 Val 再按 select 评 Test；last：末次 Val；last_test：末次 Val 和 Test
    "require_complete_sweep": False,  # Moon-v2：只在计划存档均有完整 Val 结果时做正式 Test
    "halt_above": {},       # 提前停（#221）：日志量 → 阈值；最近 halt_window 个记录的中位数超过阈值就停训
    "halt_below": {},       # 同上，中位数低于阈值就停
    "save_on_halt": False,  # 提前停时保存触发停训的权重
    "halt_window": 50,      # 提前停的滑动窗口（日志里有这个量的步数）
    "ddp": 0,               # 单机多卡数据并行的卡数（#226，由 torchrun 起这么多个进程，见 finetune/train.py）；0 = 单卡
}
SELECT = ("val_peak", "last", "val_inlier_mean")
SWEEP = ("all", "last", "last_test")
SPLITS = ("train", "val", "test")
TOP = ("base", "model", "optim", "run")


class ConfigError(ValueError):
    pass


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def read(path) -> dict:
    """读一个方法的配置并解开 base 链（未展开默认值）。base 写同目录下另一个配置的文件名（不带 .toml）。"""
    path = Path(path)
    seen, chain = set(), []
    while True:
        if path.name in seen:
            raise ConfigError(f"base 循环引用：{path}")
        seen.add(path.name)
        if not path.exists():
            raise ConfigError(f"找不到配置 {path}")
        d = tomllib.loads(path.read_text(encoding="utf-8"))
        chain.append(d)
        base = d.get("base")
        if not base:
            break
        if not isinstance(base, str) or "/" in base or "\\" in base or base.endswith(".toml"):
            raise ConfigError(f"{path.name}：base 只能写同一实验里另一个配置的名字（不带 .toml）：{base!r}")
        path = path.with_name(base + ".toml")
    out = {}
    for d in reversed(chain):
        out = _merge(out, {k: v for k, v in d.items() if k != "base"})
    return out


def _fill(name: str, given: dict, defaults: dict) -> dict:
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise ConfigError(f"[{name}] 不认识的键 {unknown}，可用 {sorted(defaults)}")
    out = copy.deepcopy(defaults)
    for k, v in given.items():
        d = defaults[k]
        if d is not None and not isinstance(v, type(d)) and not (isinstance(d, float) and isinstance(v, int)):
            raise ConfigError(f"[{name}] {k} 应为 {type(d).__name__}，得到 {v!r}")
        out[k] = float(v) if isinstance(d, float) else v
    return out


def expand(raw: dict) -> dict:
    """未展开的配置 → 完整配置：每个表都带上全部键。"""
    from .models import MODELS
    from .parts import PARTS

    raw = copy.deepcopy(raw)
    raw.pop("base", None)
    m = raw.get("model", {}).get("name")
    if m not in MODELS:
        raise ConfigError(f"[model] name 必填，可选 {sorted(MODELS)}，得到 {m!r}")
    model = MODELS[m]
    unknown = sorted(set(raw) - set(TOP) - set(PARTS))
    if unknown:
        raise ConfigError(f"不认识的表 {unknown}；训练成分可选 {sorted(PARTS)}")
    out = {"model": _fill("model", raw.pop("model"), {"name": m, **model.PARAMS}),
           "optim": _fill("optim", raw.pop("optim", {}), {**OPTIM, **model.OPTIM}),
           "run": _fill("run", raw.pop("run", {}), {**RUN, **model.RUN})}
    bad = [x for x in out["run"]["split"].split("+") if x not in SPLITS]
    o = out["optim"]
    if o["sched"] not in ("const", "cosine", "multistep"):
        raise ConfigError("[optim] sched 可选 const / cosine / multistep")
    if (any(type(x) is not int or x < 0 for x in o["lr_milestones"])
            or o["lr_milestones"] != sorted(set(o["lr_milestones"])) or not 0 < o["lr_gamma"] <= 1
            or o["amp_growth_interval"] < 1):
        raise ConfigError("[optim] milestones 必须是递增非负整数，gamma 在 (0,1]，amp_growth_interval ≥ 1")
    if o["sched"] == "multistep" and (o["warmup"] or not o["lr_milestones"]):
        raise ConfigError("[optim] multistep 要求 warmup=0 且指定 lr_milestones")
    if bad:
        raise ConfigError(f"[run] split 只能由 {SPLITS} 用 + 连接，得到 {out['run']['split']!r}")
    if out["run"]["select"] not in SELECT:
        raise ConfigError(f"[run] select 可选 {SELECT}，得到 {out['run']['select']!r}")
    if out["run"]["sweep"] not in SWEEP:
        raise ConfigError(f"[run] sweep 可选 {SWEEP}，得到 {out['run']['sweep']!r}")
    if out["run"]["require_complete_sweep"] and (
            out["run"]["select"] != "val_inlier_mean" or out["run"]["save_every"] <= 0):
        raise ConfigError("[run] require_complete_sweep 要求 Moon-v2 选权重和周期存档")
    if out["run"]["rolling_checkpoint"] and out["run"]["sweep"] == "all":
        raise ConfigError("[run] rolling_checkpoint 要求末次评测（last / last_test）")
    if out["run"]["stop_at"] < 0 or out["run"]["stop_at"] > out["optim"]["steps"]:
        raise ConfigError(f"[run] stop_at 应在 0…[optim] steps，得到 {out['run']['stop_at']}")
    for k in ("halt_above", "halt_below"):
        bad = {n: v for n, v in out["run"][k].items() if isinstance(v, bool) or not isinstance(v, (int, float))}
        if bad:
            raise ConfigError(f"[run] {k} 的阈值应为数，得到 {bad}")
    if out["run"]["halt_window"] < 1:
        raise ConfigError(f"[run] halt_window 应 ≥ 1，得到 {out['run']['halt_window']}")
    if (out["run"]["resume"] or out["run"]["save_optim"]) and out["optim"]["ema"] > 0:
        raise ConfigError("[run] save_optim、resume 不支持 [optim] ema（ckpt 存的是 EMA 权重，不是训练中的权重）")
    if out["run"]["ddp"] < 0 or (out["run"]["ddp"] and (out["run"]["save_optim"] or out["run"]["resume"]
                                                          or out["run"]["log_update"])):
        raise ConfigError("[run] ddp 应 ≥ 0；多卡时不支持 save_optim、resume、log_update")
    if out["run"]["resume"] and not hasattr(model, "load_weights"):
        raise ConfigError(f"[run] resume 只支持装得回全部权重的模型（有 load_weights 的），{m} 不支持")
    if out["run"]["resume_epochs"] and (out["run"]["workers"] or "aug" in raw):
        raise ConfigError("[run] resume_epochs 要求 workers=0 且不使用 [aug]（共同增强使用独立可恢复 RNG）")
    if out["run"]["count_updates"] and (o["accum"] != 1 or out["run"]["ddp"] or out["run"]["log_update"]):
        raise ConfigError("[run] count_updates 要求 accum=1、单卡、不启用 log_update")
    if out["run"]["segment_steps"] < 0 or (out["run"]["segment_steps"] and
            (not out["run"]["save_optim"] or not out["run"]["resume_epochs"] or out["run"]["stop_at"])):
        raise ConfigError("[run] segment_steps 非负；分段要求 save_optim、resume_epochs 且 stop_at=0")
    gpus = out["run"]["eval_gpus"]
    if any(type(g) is not int or g < 0 for g in gpus) or len(set(gpus)) != len(gpus):
        raise ConfigError("[run] eval_gpus 必须是互不重复的非负GPU编号")
    if gpus and m == "loftr" and ("cexp" in raw or "neg" in raw):
        raise ConfigError("[run] eval_gpus 不支持 LoFTR 在线信号的共享负样本诊断，请用默认串行评测")
    for name, part in PARTS.items():      # 按登记顺序：每步也按这个顺序算损失
        if name not in raw:
            continue
        if m not in part.MODELS:
            raise ConfigError(f"训练成分 [{name}] 不支持模型 {m}（支持 {sorted(part.MODELS)}）")
        out[name] = part.fill(_fill(name, raw[name], {**part.PARAMS, **part.MODELS[m]}))
    for name, part in PARTS.items():
        if name in out:
            part.check(out)
    return out


def load(path) -> dict:
    """读 + 展开。"""
    try:
        return expand(read(path))
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None


def parts_of(cfg: dict) -> list[str]:
    """配置里用到的训练成分，按登记顺序。"""
    from .parts import PARTS
    return [n for n in PARTS if n in cfg]
