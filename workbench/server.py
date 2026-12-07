"""本地服务：读写 runs/，给画布和节点页提供 HTTP JSON API 与静态页。

读接口
    GET  /api/data                   全部实验摘要（画布用）+ canvas.json 里的便签、分组框
    GET  /api/exp/<id>               单个实验详情（节点页用）：信息、commit、启动记录、各方法结果、参考方法默认值与候选、notes
    GET  /api/compare?method=&ref=&split=
                                     方法 vs 参考方法（<实验>/<方法>、identity = 未配准、省略 = 无）：两边结果与差值，
                                     以及有标注 pair 的列表与编号（与 errors 一一对应）
    GET  /api/pair?split=&pair=&method=&ref=[&points=0]
                                     单个 pair：影像尺寸、检查点，两边各自的仿射、失败原因、误差、点对与中间结果清单
                                     （点对与中间结果的状态 ok / not_synced（附 sync 命令）/ absent；points=0 时都不读）
    GET  /api/inter?split=&pair=&method=&name=
                                     单个 pair 的一个中间结果：meta、状态、取值范围（flow 为位移大小）、点集的点、显示用 PNG 的地址
    GET  /inter.png?split=&pair=&method=&name=
                                     显示用 PNG：scalar 为原分辨率热力图，flow 为另一模态按位移摆回 frame 的影像，image 为原图
    GET  /api/exp/<id>/scalars       训练图表：tb/<method>/ 下各 TensorBoard run 的 scalars（续训重叠已按 tag 截断，长曲线分桶抽稀）
    GET  /img?split=&pair=&kind=     原图 PNG（opt / sar）
    GET  /runs/<id>/extra/...        附件
写接口（成功返回 {"ok": true, ...}；被拒绝时 4xx + {"error": "..."}）
    POST   /api/exp                  新建实验 {id?, title?, parent?, init?, x?, y?}
    POST   /api/exp/<id>/parent      改父 / init {parent, init?}；parent 为 null 即断开
    POST   /api/exp/<id>/title       改标题 {title}
    POST   /api/exp/<id>/rename      改编号 {id}（仅未点亮）
    DELETE /api/exp/<id>             删除（仅未点亮）
    PUT    /api/canvas               保存画布 {experiments?, groups?, stickies?}；experiments 按 key 合并，
                                     groups / stickies 整体替换（字段见 canvas.py）
    PUT    /api/exp/<id>/notes       保存 notes.md {text}（UTF-8、LF；第一次保存时才创建）
    POST   /api/exp/<id>/tensorboard 在 TensorBoard 中打开 runs/<id>/tb：起（或复用）子进程，返回 {url}

前端定期重拉 /api/data，所以它必须便宜：exp.toml 每次现读（很小），AUC 按 preds 文件的 mtime 和大小缓存，
只有变了的方法才重算。
"""
from __future__ import annotations

import io
import json
import mimetypes
import re
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple
from urllib.parse import parse_qs, unquote, urlencode, urlparse
from zipfile import BadZipFile

import numpy as np

from . import canvas, inter, perturb, protocol, reference, tb
from moonlib.data_version import CURRENT, LEGACY, root_error, sha256

from . import validation
from .dataset import SPLIT_DIRS, Dataset, to_display
from .evaluate import IDENTITY, evaluate_preds, jsonable, pair_error, pair_errors, read_predictions, unlabelled_val
from .records import (INTER_META, SPLITS, EditError, NotFound, Pred, Run, create_experiment, delete_experiment, load_runs,
                      next_id, rename_experiment, save_notes, set_parent, set_title)

STATIC = Path(__file__).parent / "static"
CARD_AUC = 10.0           # 画布卡片上的 AUC@10 不算 bootstrap CI
DELTA = "auc@10"          # 节点页全表末列：相对父实验同名基础方法的 ΔAUC@10
CTYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
          ".html": "text/html; charset=utf-8", ".woff2": "font/woff2", ".svg": "image/svg+xml"}


class InterRef(NamedTuple):
    """一个方法的一个中间结果在一个 pair 上。"""
    run: Run
    method: str
    name: str
    split: str
    pair: str
    meta: dict

    def data(self):
        return self.run.inter(self.method, self.name, self.split, self.pair, self.meta["kind"])


class Workbench:
    def __init__(self, runs_dir: Path, ds: Dataset | None, repo: Path, *, ds_v2: Dataset | None = None):
        self.runs_dir, self.ds, self.repo = Path(runs_dir), ds, repo
        self.datasets = {LEGACY: ds, CURRENT: ds_v2}
        self._boards: tb.TensorBoards | None = None   # 第一次「在 TensorBoard 中打开」时才建
        self._tb: dict[Path, tuple[tuple, dict]] = {}
        self.lock = threading.RLock()
        self._auc: dict[Path, tuple[tuple, float | None]] = {}
        self._res: dict[Path, tuple[tuple, dict]] = {}
        self._preds: dict[Path, tuple[tuple, tuple[dict[str, Pred], str | None]]] = {}
        self._matches_verified: dict[Path, tuple[tuple[int, int, str], bool]] = {}
        self._identity: dict[tuple, dict] = {}

    # ---------------- 读 ----------------

    def _card_auc(self, r: Run, method: str) -> float | None:
        split = r.primary_split
        p = r.dir / "preds" / method / f"{split}.jsonl"
        if not p.exists():
            return None
        ds = self._ds(r, method, split)
        sig = _prediction_signature(p, r.data_version)
        hit = self._auc.get(p)
        if hit is None or hit[0] != sig:
            v = protocol.auc(pair_errors(ds, split, read_predictions(ds, r, method, split)), CARD_AUC)
            hit = self._auc[p] = (sig, v)
        return hit[1]

    def _result(self, r: Run, method: str, split: str) -> dict | None:
        """一个方法在一个 split 上的 summary 与逐 pair 误差（同 metrics.json），按 preds 文件的 mtime 和大小缓存。
        "_err" 是未取整的误差数组（失败为 ∞），只在服务端用，不下发。"""
        p = r.dir / "preds" / method / f"{split}.jsonl"
        if not p.exists():
            return None
        ds = self._ds(r, method, split)
        sig = _prediction_signature(p, r.data_version)
        hit = self._res.get(p)
        if hit is None or hit[0] != sig:
            preds, _ = self._predictions(r, method, split, ds)
            if unlabelled_val(r, split):
                pairs = ds.pairs(split)
                res = {**validation.evaluate_val(pairs, preds), "_pairs": pairs}
            else:
                res = self._evaluate(split, preds, ds)
            hit = self._res[p] = (sig, {**res, "_data_version": r.data_version, "_split": split})
        return hit[1]

    def _dataset(self, version: str, split: str) -> Dataset:
        ds = self.datasets[version]
        if ds is None or not ds.has_split(split):
            raise EditError(root_error(version, ds.root if ds else None, split))
        return ds

    def _ds(self, r: Run, method: str, split: str):
        return perturb.dataset_for(self._dataset(r.data_version, split), r, method)

    def _identity_result(self, split: str, ds, version) -> dict:
        k = (version, split, getattr(ds, "key", None))
        if k not in self._identity:
            self._identity[k] = {**self._evaluate(split, {p: Pred(p, IDENTITY) for p in ds.pairs(split)}, ds),
                                 "_data_version": version, "_split": split}
        return self._identity[k]

    def _evaluate(self, split: str, preds: dict, ds) -> dict:
        """"_pairs" 是误差的 pair 顺序（ds.labelled），扰动变体会剔掉一些 pair，比较两边时据此对齐。"""
        e = evaluate_preds(ds, split, preds)
        return {"summary": e["summary"], "errors": e["errors"], "_err": pair_errors(ds, split, preds),
                "_pairs": ds.labelled(split), "_perturb": getattr(ds, "key", None)}

    def _try_result(self, r: Run, method: str, split: str) -> dict | None:
        try:
            return self._result(r, method, split)
        except (EditError, ValueError):
            return None

    def _reference_result(self, run: Run, target: Run, method: str, split: str):
        available = target.splits(method)
        if target.data_version != run.data_version and available and split not in available:
            split = target.primary_split if target.primary_split in available else available[0]
        return self._result(target, method, split)

    def _score(self, runs: dict[str, Run], split: str | None = None):
        main = protocol.protocol_info()["main"]

        def score(rid: str, m: str) -> float | None:
            r = runs[rid]
            res = self._try_result(r, m, split or r.primary_split)
            return res["summary"].get("inlier_mean" if res.get("metric") else main) if res else None
        return score

    def _warnings(self, r: Run) -> list[str]:
        warnings = list(r.warnings)
        if r.analysis:
            return warnings
        splits = {r.primary_split} | {s for m in r.methods for s in r.splits(m)}
        for split in sorted(splits):
            try:
                self._dataset(r.data_version, split)
            except (EditError, ValueError) as e:
                warnings.append(str(e))
        return warnings

    def detail(self, rid: str) -> dict:
        """节点页：一个实验的全部事实。"""
        with self.lock:
            r = _get_run(self.runs_dir, rid)
            runs, score = r.runs, self._score(r.runs)
            p = runs.get(r.parent) if r.parent else None
            methods = []
            warnings = self._warnings(r)
            for m in reference.ranked(r, score):
                res = {}
                for s in r.splits(m):
                    try:
                        res[s] = self._result(r, m, s)
                    except (EditError, ValueError) as e:
                        if str(e) not in warnings:
                            warnings.append(str(e))
                base = reference.base_method(m)
                base = f"{p.id}/{base}" if p is not None and base in p.methods else None
                delta, reasons, refs, unmatched = {}, {}, {}, {}
                for s, x in res.items():
                    def eligible(key):
                        if key == reference.UNREGISTERED:
                            return not x.get("metric")
                        target, meth = reference.parse(key, runs)
                        ref = self._try_result(target, meth, s)
                        return ref is not None and _scope_reason(x, ref) is None

                    rank_score = score if r.data_version == LEGACY else self._score(runs, s)
                    refs[s] = reference.default_ref(r, m, runs, rank_score, eligible)
                    original_ref = reference.default_ref(r, m, runs, score)
                    if original_ref and "/" in original_ref and original_ref != refs[s]:
                        target, meth = reference.parse(original_ref, runs)
                        try:
                            b = self._reference_result(r, target, meth, s)
                        except (EditError, ValueError):
                            b = None
                        if b:
                            unmatched[s] = {"key": original_ref, "reason": _scope_reason(x, b),
                                            "summary": b["summary"], "data_version": b["_data_version"],
                                            "split": b["_split"], "metric": b.get("metric")}
                    if base:
                        b = self._try_result(p, base.partition("/")[2], s)
                        reason = _scope_reason(x, b) if b else f"父实验没有可用的 {s.title()} 结果"
                        if reason:
                            reasons[s] = reason
                        elif x["summary"].get(DELTA) is not None and b["summary"].get(DELTA) is not None:
                            delta[s] = x["summary"][DELTA] - b["summary"][DELTA]
                methods.append({"id": m, **r.method_info(m), "ref": refs.get(r.primary_split), "refs": refs,
                                "base": base, "unmatched_reference": unmatched, "delta": delta, "delta_reason": reasons,
                                "results": {k: _public(x) for k, x in res.items()},
                                "selection": r.checkpoint_selection(m) if r.data_version_label == CURRENT else None})
            return jsonable({"id": rid, "title": r.title, "parent": r.parent, "init": r.init,
                             "baseline": r.baseline, "analysis": r.analysis, "date": r.date, "lit": r.lit, "methods": methods,
                             "data_version": r.data_version_label, "default_split": r.primary_split,
                             "children": [k for k, x in runs.items() if x.parent == rid],
                             "commit": r.commit(), "launch": r.launches(), "delta_key": DELTA, "warnings": warnings,
                             "notes": r.notes, "tb": self._tb_methods(r),
                             "reference": {"groups": reference.groups(r, runs, score)},
                             "protocol": protocol.protocol_info()})

    def _logs(self, r: Run) -> dict[str, dict]:
        """{方法: {run: {tag: 曲线}}}，来自 tb/<method>/。run 按 events 文件的名字、大小、mtime 缓存，只重读变了的。"""
        d = r.dir / "tb"
        return {m.name: tb.read_logdir(m, read=self._read_run) for m in sorted(d.iterdir()) if m.is_dir()} if d.is_dir() else {}

    def _read_run(self, d: Path) -> dict:
        sig = tuple((f.name, (st := f.stat()).st_size, st.st_mtime_ns) for f in tb.event_files(d))
        hit = self._tb.get(d)
        if hit is None or hit[0] != sig:
            try:
                hit = self._tb[d] = (sig, tb.read_dir(d))
            except ImportError:
                raise RuntimeError("读取训练图表需要 tensorboard 包：pip install tensorboard") from None
        return hit[1]

    def _tb_methods(self, r: Run) -> list[str]:
        """日志里有 scalar 的方法；没有的实验不显示训练图表。没装 tensorboard 时退而看有没有 events 文件。"""
        try:
            return [m for m, runs in self._logs(r).items() if runs]
        except RuntimeError:
            d = r.dir / "tb"
            return [m.name for m in sorted(d.iterdir()) if m.is_dir() and tb.run_dirs(m)] if d.is_dir() else []

    def scalars(self, rid: str) -> dict:
        """训练图表：各方法各 run 的 scalars，长曲线分桶抽稀。"""
        with self.lock:
            r = _get_run(self.runs_dir, rid)
        methods = [{"method": m, "runs": [{"run": k, "tags": {t: tb.thin(v) for t, v in tags.items()}}
                                          for k, tags in runs.items()]}
                   for m, runs in self._logs(r).items() if runs]
        return jsonable({"logdir": f"runs/{rid}/tb", "max_points": tb.MAX_POINTS, "methods": methods})

    def tensorboard(self, rid: str) -> dict:
        """「在 TensorBoard 中打开」：logdir 为 runs/<id>/tb，每个 logdir 复用一个子进程。"""
        with self.lock:
            r = _get_run(self.runs_dir, rid)
            if not self._tb_methods(r):
                raise EditError(f"{rid} 没有 TensorBoard 日志")
            if self._boards is None:
                self._boards = tb.TensorBoards()
            boards = self._boards
        return {"ok": True, "url": boards.open(r.dir / "tb")}

    def close(self):
        if self._boards is not None:
            self._boards.close()

    def _split(self, q: dict, run: Run) -> str:
        split = q.get("split", run.primary_split)
        if split not in SPLITS:
            raise EditError(f"split 应为 {' / '.join(SPLITS)}")
        return split

    @staticmethod
    def _target(q: dict, name: str, runs: dict[str, Run]):
        """查询参数 method / ref → (实验, 方法)、UNREGISTERED 或 None。method 必须是 <实验>/<方法>。"""
        key = q.get(name) or None
        try:
            target = reference.parse(key, runs)
        except KeyError:
            raise EditError(f"找不到方法 {key}") from None
        if name == "method" and not isinstance(target, tuple):
            raise EditError("method 应写成 <实验>/<方法>")
        return key, target

    def compare(self, q: dict) -> dict:
        """方法 vs 参考方法：两边的 summary 与逐 pair 误差，以及差值（方法 − 参考方法）。"""
        with self.lock:
            runs = load_runs(self.runs_dir)
            key, (run, method) = self._target(q, "method", runs)
            split = self._split(q, run)
            a = self._result(run, method, split)
            if a is None:
                raise EditError(f"{key} 没有 {split} 结果")
            a = {"key": key, "label": reference.label(key, runs), "data_version": run.data_version, "split": split, **a}
            ref, target = self._target(q, "ref", runs)
            b = None
            if target == reference.UNREGISTERED:
                if a.get("metric"):
                    raise EditError("无标注 Val 没有未配准参考值")
                b = self._identity_result(split, self._ds(run, method, split), run.data_version)
            elif target:
                b = self._reference_result(run, *target, split)
                if b is None:
                    raise EditError(f"{ref} 没有 {split} 结果")
            if b:
                b = {"key": ref, "label": reference.label(ref, runs), "data_version": b["_data_version"],
                     "split": b["_split"], **b}
            pairs, subset, diff = a["_pairs"], None, None
            reason = _scope_reason(a, b) if b else None
            if reason and _legacy_perturb_pairing(a, b):
                common = set(b["_pairs"])
                overlap = [p for p in pairs if p in common]
                if overlap:
                    pairs, subset, reason = overlap, len(overlap), None
                    a, b = (_restrict(x, pairs) for x in (a, b))
            if b and not reason:
                if a.get("metric"):
                    diff = {k: a["summary"][k] - b["summary"][k] for k in ("inlier_mean", "inlier_median")
                            if a["summary"][k] is not None and b["summary"][k] is not None}
                else:
                    summary = lambda s: protocol.summarize(s["_err"]) if subset is not None else s["summary"]
                    diff = reference.paired_diff(a["_err"], b["_err"], summary(a), summary(b))
            no = self._dataset(run.data_version, split).numbers(split)
            return jsonable({"split": split, "method": _public(a), "ref": b and _public(b), "diff": diff,
                             "pairs": pairs, "no": [no[p] for p in pairs], "subset": subset, "comparison_reason": reason})

    def pair(self, q: dict) -> dict:
        """单个 pair 的可视化素材：影像尺寸、检查点（无标注为 None），以及方法和参考方法各自的仿射与点对。"""
        with self.lock:
            runs = load_runs(self.runs_dir)
            key, (run, method) = self._target(q, "method", runs)
            split, p = self._split(q, run), q.get("pair") or ""
            ds = self._dataset(run.data_version, split)
            if p not in ds.numbers(split):
                raise EditError(f"{SPLIT_DIRS[split]} 中没有 pair {p}")
            points = q.get("points") != "0"
            # 画面按方法那一侧的坐标系：扰动变体的 SAR 影像与检查点都套上它的 T；参考方法在别的坐标系时换算过来显示
            mds = self._ds(run, method, split)
            cp, T = mds.checkpoints(split, p), _T(mds, split, p)
            side = {"method": self._pair_side(key, (run, method), runs, split, p, mds, T, points)}
            key, target = self._target(q, "ref", runs)
            side["ref"] = None
            if target == reference.UNREGISTERED and not unlabelled_val(run, split):
                side["ref"] = self._pair_side(key, target, runs, split, p, mds, T, points)
            elif isinstance(target, tuple):
                a, b = self._result(run, method, split), self._result(*target, split)
                if a and b and (_scope_reason(a, b) is None or
                                (_legacy_perturb_pairing(a, b) and p in b["_pairs"])):
                    side["ref"] = self._pair_side(key, target, runs, split, p, self._ds(*target, split), T, points)
            return jsonable({"split": split, "pair": p, "no": ds.numbers(split)[p], "data_version": run.data_version,
                             "size": ds.size(split, p, "Optical"), "sar_size": ds.size(split, p, "SAR"),
                             "checkpoints": cp and {"opt": cp[0].tolist(), "sar": cp[1].tolist()},
                             "perturb": getattr(mds, "key", None), "inlier_px": protocol.RANSAC_PX, **side})

    def _pair_side(self, key, target, runs, split, p, ds, T_view, points: bool) -> dict:
        """误差按这一侧自己的真值算（ds）；仿射与点对换到画面的坐标系（T_view，方法那一侧的 T）里显示。"""
        if target == reference.UNREGISTERED:
            out = {"exp": None, "caveat": None, "A": IDENTITY, "fail": None, "extra": {}, "matches": None,
                   "inter": [] if points else None}
        else:
            r, m = target
            if split not in r.splits(m):
                raise EditError(f"{key} 没有 {split} 结果")
            preds, matches_hash = self._predictions(r, m, split, ds)
            pr = preds.get(p)
            A, fail, extra = (pr.A, pr.fail, pr.extra) if pr else (None, "no_pred", {})
            out = {"exp": r.id, "caveat": r.method_info(m)["caveat"], "A": A, "fail": fail, "extra": extra,
                   "inlier_rate": validation.inlier_rate(pr) if unlabelled_val(r, split) else None,
                   "matches": self._matches(r, m, split, p, pr.transform if pr else None, matches_hash)
                   if points else None,
                   "inter": [{"name": k, **{f: meta[f] for f in INTER_META},
                              **self._inter_state(InterRef(r, m, k, split, p, meta))}
                             for k, meta in r.inters(m).items()] if points else None}
            if pr and pr.H is not None:
                out["H"] = pr.H
        transform = out.get("H") if out["fail"] is None and "H" in out else out["A"]
        error = pair_error(ds, split, p, transform)
        M = _to_view(_T(ds, split, p), T_view)
        if M is not None:
            if transform is not None:
                field = "H" if "H" in out else "A"
                out[field] = protocol.compose_affine(M, transform).tolist()
            mt = out["matches"]
            if mt and mt.get("state") == "ok" and mt["n"]:
                q = np.asarray(mt["sar"], np.float64)
                mt["sar"] = np.round(q @ M[:, :2].T + M[:, 2], 2).tolist()
        return {"key": key, "label": reference.label(key, runs), "error": error, **out}

    def _predictions(self, r: Run, method: str, split: str, ds) -> tuple[dict[str, Pred], str | None]:
        """缓存经校验的预测与同一份元数据里的点对散列。"""
        path = r.dir / "preds" / method / f"{split}.jsonl"
        sig = _prediction_signature(path, r.data_version)
        hit = self._preds.get(path)
        if hit is None or hit[0] != sig:
            try:
                meta = r.prediction_meta(method, split)
                preds = read_predictions(ds, r, method, split, meta=meta)
                matches_hash = meta.get("matches_sha256") if r.data_version == CURRENT else None
                hit = self._preds[path] = (sig, (preds, matches_hash))
            except ValueError as e:
                raise EditError(str(e)) from e
        return hit[1]

    def _matches(self, r: Run, method: str, split: str, p: str, A, expected: str | None) -> dict:
        """点对与每个点到估计仿射的残差（失败时为 None）。"""
        path = r.dir / "preds" / method / f"{split}_matches.npz"
        sig = _file_signature(path)
        sync = f"python -m workbench sync {r.id}"
        if sig is None:
            self._matches_verified.pop(path, None)
            return {"state": "not_synced", "sync": sync}
        out_of_sync = {"state": "out_of_sync", "sync": sync}
        try:
            if expected:
                key = (*sig, expected)
                checked = self._matches_verified.get(path)
                if checked is None or checked[0] != key:
                    checked = self._matches_verified[path] = (key, sha256(path) == expected)
                if not checked[1]:
                    return out_of_sync
            x = r.matches(method, split, p)
        except (OSError, ValueError, BadZipFile):
            if not expected:
                raise
            return out_of_sync
        if expected and _file_signature(path) != sig:
            return out_of_sync
        if x is None:
            return {"state": "absent"}
        x = x.astype(np.float64)
        resid = None
        if A is not None:
            delta = protocol.checkpoint_residuals(A, x[:, :2], x[:, 2:4])
            resid = np.round(np.linalg.norm(delta, axis=1), 3).tolist()
        conf = x[:, 4]
        return {"state": "ok", "n": len(x), "opt": np.round(x[:, :2], 2).tolist(), "sar": np.round(x[:, 2:4], 2).tolist(),
                "conf": np.round(conf, 4).tolist() if np.isfinite(conf).any() else None, "resid": resid}

    @staticmethod
    def _inter_state(x: InterRef) -> dict:
        """状态 ok / absent（没写这个 pair 或这个 split）/ not_synced（数据留在服务器上，附 sync 命令）。"""
        st = x.run.inter_state(x.method, x.name, x.split, x.pair)
        return {"state": st, **({"sync": f"python -m workbench sync {x.run.id} --extra {x.name}"} if st == "not_synced" else {})}

    def _inter_target(self, q: dict) -> InterRef:
        runs = load_runs(self.runs_dir)
        key, (r, m) = self._target(q, "method", runs)
        split, p, name = self._split(q, r), q.get("pair") or "", q.get("name") or ""
        if p not in self._dataset(r.data_version, split).numbers(split):
            raise EditError(f"{SPLIT_DIRS[split]} 中没有 pair {p}")
        meta = r.inters(m).get(name)
        if meta is None:
            raise NotFound(f"{key} 没有中间结果 {name}")
        return InterRef(r, m, name, split, p, meta)

    def inter_data(self, q: dict) -> dict:
        """一个 pair 的一个中间结果：meta、状态、取值范围（flow 为位移大小），点集的点；显示用的 PNG 另由 /inter.png 取。"""
        with self.lock:
            x = self._inter_target(q)
            kind = x.meta["kind"]
            out = {"name": x.name, **{k: x.meta[k] for k in INTER_META}, **self._inter_state(x),
                   "shape": None, "vmin": None, "vmax": None, "points": None, "png": None}
            if out["state"] != "ok":
                return out
            a = x.data()
            if kind != "image":
                out["shape"] = list(a.shape)
                out["vmin"], out["vmax"] = inter.value_range(inter.magnitude(kind, a))
            if kind == "points":
                out["points"] = [[round(float(px), 2), round(float(py), 2), _finite(v)] for px, py, v in a]
            else:
                out["png"] = "/inter.png?" + urlencode({"split": x.split, "pair": x.pair, "method": f"{x.run.id}/{x.method}",
                                                        "name": x.name})
            return jsonable(out)

    def inter_png(self, q: dict) -> bytes:
        """显示用的 PNG：scalar 为原分辨率热力图，flow 为另一模态按位移摆回 frame 的影像，image 为原图。"""
        with self.lock:
            x = self._inter_target(q)
            a, kind = x.data(), x.meta["kind"]
            if a is None or kind == "points":
                raise NotFound(f"{x.pair} 没有中间结果 {x.name} 的 PNG")
            if kind == "image":
                return a.read_bytes()
            if kind == "scalar":
                return inter.png(inter.heatmap(a))
        frame = "Optical" if x.meta["frame"] == "opt" else "SAR"
        ds = self._dataset(x.run.data_version, x.split)
        other = to_display(ds.sar(x.split, x.pair) if frame == "Optical" else ds.optical(x.split, x.pair))
        return inter.png(inter.warp(a, ds.size(x.split, x.pair, frame), other))

    def data(self) -> dict:
        with self.lock:
            runs = load_runs(self.runs_dir)
            c = canvas.load(self.runs_dir)
            exps = {}
            for rid, r in runs.items():
                warnings, ms = self._warnings(r), []
                for m in r.methods:
                    try:
                        auc = self._card_auc(r, m)
                    except (EditError, ValueError) as e:
                        auc = None
                        if str(e) not in warnings:
                            warnings.append(str(e))
                    ms.append({"id": m, **r.method_info(m), "auc": auc})
                ms.sort(key=lambda x: (x["auc"] is None, -(x["auc"] or 0)))
                exps[rid] = {"id": rid, "title": r.title, "parent": r.parent, "init": r.init, "baseline": r.baseline,
                             "analysis": r.analysis, "date": r.date, "lit": r.lit, "methods": ms, "warnings": warnings,
                             "data_version": r.data_version_label,
                             "metric": {"key": f"auc@{CARD_AUC:g}", "split": r.primary_split}}
                if r.analysis:
                    exps[rid]["n_extra"] = len(r.extras())
            pos = canvas.place({k: {"parent": e["parent"], "h": self._height(e, exps)} for k, e in exps.items()},
                               c["experiments"])
            for k, e in exps.items():
                e.update(pos[k], placed=k in c["experiments"])
            return jsonable({"metric": {"key": f"auc@{CARD_AUC:g}", "split": "val"},
                             "experiments": list(exps.values()),
                             "canvas": {"groups": c["groups"], "stickies": c["stickies"]}})

    @staticmethod
    def _height(e: dict, exps: dict) -> int:
        """卡片高度估计：默认显示前几个方法，被子实验用作 init 的方法总是显示。"""
        shown = {m["id"] for m in e["methods"][:canvas.SHOWN_METHODS]}
        shown |= {x["init"].partition("/")[2] for x in exps.values()
                  if x["parent"] == e["id"] and (x["init"] or "").startswith(e["id"] + "/")}
        return canvas.node_height(len(e["methods"]), len(shown & {m["id"] for m in e["methods"]}), e["lit"])

    # ---------------- 写 ----------------

    def _pin(self):
        """把还没存过坐标的实验按当前显示的位置写进 canvas.json。

        默认位置是现算的，别的实验一动它就可能跟着挪；所以在画布上做任何改动之前先把它们钉住，
        页面上看到的布局就不会因为这次改动而跳动。只有写接口调用它，读接口从不写文件。
        """
        c = canvas.load(self.runs_dir)
        loose = {e["id"]: {"x": e["x"], "y": e["y"]} for e in self.data()["experiments"] if not e["placed"]}
        if loose:
            c["experiments"].update(loose)
            canvas.save(self.runs_dir, c, load_runs(self.runs_dir))

    def create(self, body: dict) -> dict:
        xy = {a: body.get(a) for a in ("x", "y")}
        if any(v is not None and not _num(v) for v in xy.values()):
            raise EditError("x、y 应为数值")
        with self.lock:
            self._pin()
            rid = body.get("id") or next_id(self.runs_dir)
            create_experiment(self.runs_dir, rid, body.get("title") or "", body.get("parent") or None,
                              body.get("init") or None, data_version=body.get("data_version", CURRENT))
            if None in xy.values():   # 由 canvas.place 摆到父实验右侧、往下避开已有实验
                e = next(e for e in self.data()["experiments"] if e["id"] == rid)
                xy = {"x": e["x"], "y": e["y"]}
            c = canvas.load(self.runs_dir)
            c["experiments"][rid] = xy
            canvas.save(self.runs_dir, c, load_runs(self.runs_dir))
            return {"ok": True, "id": rid}

    def set_parent(self, rid: str, body: dict) -> dict:
        with self.lock:
            self._pin()
            set_parent(self.runs_dir, rid, body.get("parent"), body.get("init"))
            return {"ok": True}

    def save_notes(self, rid: str, body: dict) -> dict:
        with self.lock:
            save_notes(self.runs_dir, rid, body.get("text"))
            return {"ok": True}

    def set_title(self, rid: str, body: dict) -> dict:
        with self.lock:
            set_title(self.runs_dir, rid, str(body.get("title", "")))
            return {"ok": True}

    def rename(self, rid: str, body: dict) -> dict:
        with self.lock:
            new = str(body.get("id", ""))
            self._pin()
            rename_experiment(self.runs_dir, rid, new)
            c = canvas.load(self.runs_dir)
            if rid in c["experiments"]:
                c["experiments"][new] = c["experiments"].pop(rid)
            canvas.save(self.runs_dir, c, load_runs(self.runs_dir))
            return {"ok": True, "id": new}

    def delete(self, rid: str) -> dict:
        with self.lock:
            self._pin()
            delete_experiment(self.runs_dir, rid)
            canvas.save(self.runs_dir, canvas.load(self.runs_dir), load_runs(self.runs_dir))
            return {"ok": True}

    def save_canvas(self, body: dict) -> dict:
        with self.lock:
            self._pin()
            c = canvas.load(self.runs_dir)
            for k, v in (body.get("experiments") or {}).items():
                if not (isinstance(v, dict) and all(_num(v.get(a)) for a in ("x", "y"))):
                    raise EditError(f"{k} 的坐标应为 {{x, y}} 数值")
                c["experiments"][k] = v
            try:
                for key, clean in (("groups", canvas.clean_groups), ("stickies", canvas.clean_stickies)):
                    if key in body:
                        c[key] = clean(body[key])
            except ValueError as e:
                raise EditError(str(e)) from e
            canvas.save(self.runs_dir, c, load_runs(self.runs_dir))
            return {"ok": True}

    # ---------------- 影像 ----------------

    @lru_cache(maxsize=512)
    def image_png(self, split: str, pair: str, kind: str, pkey: str | None = None, version: str = LEGACY) -> bytes:
        """pkey = <实验>/<变体>：SAR 套上难版评测的已知 T（workbench/perturb.py）。"""
        from PIL import Image

        ds = self._dataset(version, split)
        if pair not in ds.numbers(split):
            raise NotFound(f"{SPLIT_DIRS[split]} 中没有 pair {pair}")
        img = to_display(ds.optical(split, pair) if kind == "opt" else ds.sar(split, pair))
        if kind == "sar" and pkey:
            rid, _, v = pkey.partition("/")
            img = perturb.view(ds, self.runs_dir / rid / "perturb" / v).sar_display(img, split, pair)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG", optimize=False, compress_level=3)
        return buf.getvalue()

    def perturb_key_ok(self, pkey: str) -> bool:
        rid, _, v = pkey.partition("/")
        ok = re.fullmatch(r"[\w.-]+", rid) and re.fullmatch(r"[\w.-]+", v)
        return bool(ok) and (self.runs_dir / rid / "perturb" / v).is_dir()

    def projective_png(self, q: dict) -> bytes:
        side = q.get("side", "method")
        if side not in ("method", "ref"):
            raise EditError("无效的结果侧")
        pair = self.pair({**q, "points": "0"})
        result = pair[side]
        if not result or not result.get("H") or result["fail"]:
            raise EditError("没有可用于显示的单应矩阵")
        H = tuple(map(tuple, result["H"]))
        return self._projective_png(pair["split"], pair["pair"], tuple(pair["size"]),
                                    pair["perturb"], pair["data_version"], H)

    @lru_cache(maxsize=32)
    def _projective_png(self, split, pair, size, perturb_key, version, H):
        from PIL import Image

        src = self.image_png(split, pair, "sar", perturb_key, version)
        with Image.open(io.BytesIO(src)) as image:
            sar = np.asarray(image)
        w, h = size
        y, x = np.mgrid[:h, :w] + 0.5
        mapped = protocol.project(H, np.stack((x, y), axis=-1))
        return inter.png(inter.sample_gray(sar, mapped[..., 0], mapped[..., 1]))


def _T(ds, split: str, pair: str):
    return ds.T(split, pair) if isinstance(ds, perturb.PerturbedView) else None


def _to_view(T_own, T_view):
    """把一侧的 SAR 坐标换到画面坐标的仿射 T_view∘T_own⁻¹；两边相同时为 None。"""
    I = np.c_[np.eye(2), np.zeros(2)]
    a, b = (I if T_own is None else T_own), (I if T_view is None else T_view)
    if np.allclose(a, b):
        return None
    Li = np.linalg.inv(a[:, :2])
    return protocol.compose_affine(b, np.c_[Li, -Li @ a[:, 2]])


def _restrict(res: dict, pairs: list[str]) -> dict:
    """一侧结果只留给定 pair 的逐对误差（顺序照 pairs），summary 保持它自己全部 pair 上的值。"""
    idx = {p: i for i, p in enumerate(res["_pairs"])}
    sel = [idx[p] for p in pairs]
    return {**res, "errors": [res["errors"][i] for i in sel], "_err": res["_err"][sel], "_pairs": pairs}


def _file_signature(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size


def _prediction_signature(path: Path, version: str) -> tuple:
    return version, _file_signature(path), _file_signature(path.with_suffix(".meta.json"))


def _scope_reason(a: dict, b: dict) -> str | None:
    if a.get("metric") != b.get("metric"):
        return "两边使用的评测指标不同"
    if a["_split"] != b["_split"]:
        return "两边使用的数据划分不同"
    if a["_pairs"] != b["_pairs"]:
        return "两边的评测 patch 对清单不同"
    return None


def _legacy_perturb_pairing(a: dict, b: dict) -> bool:
    return a["_data_version"] == b["_data_version"] == LEGACY and bool(a.get("_perturb") or b.get("_perturb"))


def _public(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def _get_run(runs_dir: Path, rid: str) -> Run:
    r = load_runs(runs_dir).get(rid)
    if r is None:
        raise NotFound(f"实验 {rid} 不存在")
    return r


def _finite(v) -> float | None:
    return round(float(v), 6) if np.isfinite(v) else None


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


EXP_ACTION = re.compile(r"/api/exp/([^/]+)/(parent|title|rename)")
EXP_ITEM = re.compile(r"/api/exp/([^/]+)")
EXP_NOTES = re.compile(r"/api/exp/([^/]+)/notes")
EXP_SCALARS = re.compile(r"/api/exp/([^/]+)/scalars")
EXP_TB = re.compile(r"/api/exp/([^/]+)/tensorboard")


def make_handler(wb: Workbench):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body: bytes, ctype: str, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, obj, code=200):
            self.send(json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                      "application/json; charset=utf-8", code)

        def send_file(self, f: Path):
            ctype = CTYPES.get(f.suffix) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") and "charset" not in ctype:
                ctype += "; charset=utf-8"
            self.send(f.read_bytes(), ctype)

        def body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            try:
                d = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            except ValueError as e:
                raise EditError(f"请求体不是合法 JSON：{e}") from e
            if not isinstance(d, dict):
                raise EditError("请求体应为 JSON 对象")
            return d

        def route(self, method: str):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            path = unquote(u.path)
            if method == "GET":
                if path in ("/", "/index.html"):
                    return self.send_file(STATIC / "index.html")
                if path.startswith("/static/"):
                    f = (STATIC / path[len("/static/"):]).resolve()
                    if STATIC.resolve() in f.parents and f.is_file():
                        return self.send_file(f)
                if path == "/api/data":
                    return self.send_json(wb.data())
                if m := EXP_SCALARS.fullmatch(path):
                    return self.send_json(wb.scalars(m.group(1)))
                if m := EXP_ITEM.fullmatch(path):
                    return self.send_json(wb.detail(m.group(1)))
                if path == "/api/compare":
                    return self.send_json(wb.compare(q))
                if path == "/api/pair":
                    return self.send_json(wb.pair(q))
                if path == "/api/inter":
                    return self.send_json(wb.inter_data(q))
                if path == "/inter.png":
                    return self.send(wb.inter_png(q), "image/png")
                if path == "/projective.png":
                    return self.send(wb.projective_png(q), "image/png")
                if path == "/img":
                    if q.get("split") in SPLIT_DIRS and q.get("kind") in ("opt", "sar") and q.get("pair"):
                        pk = q.get("perturb") or None
                        rid = q.get("exp") or (pk.partition("/")[0] if pk else None)
                        version = _get_run(wb.runs_dir, rid).data_version if rid else LEGACY
                        if pk and not wb.perturb_key_ok(pk):
                            raise EditError(f"找不到扰动 {pk}")
                        return self.send(wb.image_png(q["split"], q["pair"], q["kind"], pk, version), "image/png")
                if path.startswith("/runs/"):
                    rid, _, rel = path[len("/runs/"):].partition("/")
                    d = wb.runs_dir / rid
                    if (d / "exp.toml").exists():
                        f = (d / rel).resolve()
                        if (d / "extra").resolve() in f.parents and f.is_file():
                            return self.send_file(f)
            elif method == "POST":
                if path == "/api/exp":
                    return self.send_json(wb.create(self.body()))
                if m := EXP_TB.fullmatch(path):
                    return self.send_json(wb.tensorboard(m.group(1)))
                if m := EXP_ACTION.fullmatch(path):
                    rid, act = m.groups()
                    return self.send_json({"parent": wb.set_parent, "title": wb.set_title,
                                           "rename": wb.rename}[act](rid, self.body()))
            elif method == "PUT":
                if path == "/api/canvas":
                    return self.send_json(wb.save_canvas(self.body()))
                if m := EXP_NOTES.fullmatch(path):
                    return self.send_json(wb.save_notes(m.group(1), self.body()))
            elif method == "DELETE":
                if m := EXP_ITEM.fullmatch(path):
                    return self.send_json(wb.delete(m.group(1)))
            self.send_json({"error": "not found"}, 404)

        def handle_method(self, method):
            try:
                self.route(method)
            except ConnectionError:   # 浏览器取消了请求（比如翻页时还没加载完的缩略图），不用回话
                pass
            except NotFound as e:
                self.send_json({"error": str(e)}, 404)
            except EditError as e:
                self.send_json({"error": str(e)}, 400)
            except Exception as e:  # noqa: BLE001 — 本地工具，把错误直接回给页面
                self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)

        def do_GET(self):
            self.handle_method("GET")

        def do_POST(self):
            self.handle_method("POST")

        def do_PUT(self):
            self.handle_method("PUT")

        def do_DELETE(self):
            self.handle_method("DELETE")

    return Handler


def serve(runs_dir: Path, data_root: Path | None, repo: Path, host: str, port: int, *,
          data_root_v2: Path | None = None):
    wb = Workbench(runs_dir, Dataset(data_root) if data_root else None, repo,
                   ds_v2=Dataset(data_root_v2) if data_root_v2 else None)
    httpd = ThreadingHTTPServer((host, port), make_handler(wb))
    print(f"工作台：http://{host}:{port}/  （{len(load_runs(runs_dir))} 个实验；runs/ 的改动几秒内自动出现在画布上）")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("工作台已退出")
    finally:
        wb.close()            # 由工作台起的 TensorBoard 一并结束
        httpd.server_close()
