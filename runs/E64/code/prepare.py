"""逐对核对 E50 标签的来源，只为无法确认的 Moon-v2 Train 对重算。"""
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from baselines.data import Data
from baselines.match import git_head, key
from finetune.label import MIN_INLIERS, MIN_MATCHES
from moonlib.data_version import manifest_sha256, sha256
from moonlib.ransac import fit_affine
from workbench import launch

RUN = ROOT / "runs/E64"
E50 = ROOT / "runs/E50"
CONFIG = "configs/baselines/anymatch_roma__minmax.json"
YGC = Path("/remote-home/xufang/YGC")
WEIGHTS = Path(os.environ.get("MOON_WEIGHTS", YGC / "weights"))
KINDS = ("Optical", "SAR")
FIT = {"threshold": 3, "min_matches": MIN_MATCHES, "min_inliers": MIN_INLIERS}
SAMPLE_NUM = 10000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_pair = {row["pair"]: row for row in rows}
    if len(by_pair) != len(rows):
        raise ValueError(f"重复的 pair：{path}")
    return by_pair


def same_code(commit, paths):
    return subprocess.run(
        ["git", "diff", "--quiet", commit, "HEAD", "--", *paths], cwd=ROOT,
    ).returncode == 0


def same_recipe(session, config, weights_hash, repo_commit):
    cfg = dict(session["config"], method=config["method"])
    params = session["resolved_params"]
    return (
        session.get("finished")
        and not session["perturb"]
        and cfg == config
        and session["weights_sha256"] == weights_hash
        and session["repo_commit"] == repo_commit
        and params["sample_num"] == SAMPLE_NUM
        and params["sample_mode"] == "threshold_balanced"
        and params["sample_thresh"] == 0.05
        and same_code(session["commit"], [
            "baselines/adapters/romatch.py", "baselines/adapters/base.py",
            "baselines/data.py", "baselines/tif.py", "moonlib/inputs.py",
        ])
    )


def legacy_labels(config, weights_hash, repo_commit):
    path = E50 / "extra/labels.jsonl"
    meta = read_json(E50 / "extra/labels_meta.json")
    fits = read_json(E50 / "launch/labels.json")
    fits = [r for r in fits if r["status"] == "ok" and r["end"] and not r["dirty"]]
    source_hash = sha256(path)
    fit_ok = (
        fits and fits[-1]["args"] == FIT
        and same_code(fits[-1]["commit"], ["moonlib/ransac.py"])
    )
    sessions = meta["teacher_sessions"]
    # E50 对 16 个互斥分片汇总标签，逐份核对共同配方与完整覆盖。
    teacher_ok = (
        {s["method"] for s in sessions} == {f"teacher_{i:02d}" for i in range(16)}
        and len(sessions) == 16
        and sum(s["n_pairs"] for s in sessions) == meta["total"] == 7907
        and all(same_recipe(s, config, weights_hash, repo_commit) for s in sessions)
    )
    checks = {
        "e50_labels_sha256": source_hash,
        "e50_labels_hash_matches": source_hash == meta["labels_sha256"],
        "e50_teacher_recipe_matches": bool(teacher_ok),
        "e50_fit_recipe_matches": bool(fit_ok),
    }
    trusted = all(value for key, value in checks.items() if key.endswith("_matches"))
    return (read_rows(path) if trusted else {}), checks


def image_identity(old, current, pair):
    pairs = [(old.path("train", pair, kind), current.path("train", pair, kind)) for kind in KINDS]
    for _, after in pairs:
        if not after.is_file():
            raise FileNotFoundError(after)
    modes = []
    for before, after in pairs:
        if not before.is_file():
            return "missing_e50_image"
        if before.samefile(after):
            modes.append("same_inode")
        elif sha256(before) == sha256(after):
            modes.append("same_sha256")
        else:
            return "different_bytes"
    return "same_sha256" if "same_sha256" in modes else "same_inode"


def prior_admission(row):
    expected = row["A"] is not None and row["n_match"] >= MIN_MATCHES and row["n_inliers"] >= MIN_INLIERS
    affine = np.asarray(row["A"])
    affine_ok = row["A"] is None or (affine.shape == (2, 3) and np.isfinite(affine).all())
    return row["n_match"] == SAMPLE_NUM and 0 <= row["n_inliers"] <= SAMPLE_NUM and affine_ok and row["keep"] == expected


def recompute(data, pairs, weights_hash, repo_commit, config):
    rows, sessions = {}, []
    for start in range(0, len(pairs), 250):
        batch = pairs[start:start + 250]
        name = f"teacher_{start // 250:02d}"
        with TemporaryDirectory(dir=RUN / "raw") as tmp:
            subset = Data(tmp)
            for pair in batch:
                for kind in KINDS:
                    dest = subset.path("train", pair, kind)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.symlink_to(data.path("train", pair, kind))
            subprocess.run([
                sys.executable, "-m", "baselines.match", CONFIG, "--run", str(RUN),
                "--split", "train", "--data", tmp, "--weights-root", str(WEIGHTS),
                "--out", str(RUN / "raw"), "--name", name,
            ], cwd=ROOT, check=True)
        raw = RUN / "raw" / name
        meta = read_json(raw / "train.meta.json")
        logs = read_rows(raw / "train.jsonl")
        if (not same_recipe(meta, config, weights_hash, repo_commit)
                or meta["manifest_sha256"] != manifest_sha256(batch)
                or set(logs) != set(batch)
                or any("error" in r for r in logs.values())):
            raise ValueError(f"重算结果覆盖或来源有误：{raw}")
        sessions.append(meta)
        with np.load(raw / "train.npz") as matches:
            if set(matches.files) != {key(p) for p in batch}:
                raise ValueError(f"重算点对覆盖有误：{raw}")
            for pair in batch:
                points = matches[key(pair)]
                if points.shape != (SAMPLE_NUM, 5) or not np.isfinite(points).all():
                    raise ValueError(f"重算点对数量或坐标有误：{pair}")
                affine, inliers, _ = fit_affine(points, FIT["threshold"])
                n_inliers = int(inliers.sum()) if inliers is not None else 0
                rows[pair] = {
                    "pair": pair, "A": affine.tolist() if affine is not None else None,
                    "n_match": len(points), "n_inliers": n_inliers,
                    "keep": affine is not None and len(points) >= MIN_MATCHES and n_inliers >= MIN_INLIERS,
                }
    return rows, sessions


def prepare():
    data = Data(os.environ.get("MOON_DATA_V2", YGC / "dataset/Moon-v2"))
    old = Data(os.environ.get("MOON_DATA", YGC / "dataset/Moon"))
    pairs = data.pairs("train", labelled_only=False)
    counts = (len(pairs), len(data.pairs("val", labelled_only=False)),
              len(data.pairs("val")), len(data.pairs("test")))
    if counts != (6909, 980, 0, 1605):
        raise ValueError(f"Moon-v2 Train、Val、Val 有标注、Test 有标注的实际对数为 {counts}")
    config = read_json(ROOT / CONFIG)
    weights_hash = sha256(WEIGHTS / config["weights"])
    repo_commit = git_head(ROOT / config["repo"])
    previous, checks = legacy_labels(config, weights_hash, repo_commit)
    reused, missing, identity = {}, [], {}
    for pair in pairs:
        mode = image_identity(old, data, pair)
        identity[pair] = mode
        row = previous.get(pair)
        if mode in ("same_inode", "same_sha256") and row is not None and prior_admission(row):
            reused[pair] = row
        else:
            missing.append(pair)
    print(f"Train {len(pairs)}: reuse={len(reused)} recompute={len(missing)}", flush=True)
    (RUN / "raw").mkdir(exist_ok=True)
    fresh, sessions = recompute(data, missing, weights_hash, repo_commit, config)
    rows = {**reused, **fresh}
    extra = RUN / "extra"
    extra.mkdir(exist_ok=True)
    labels = extra / "labels.jsonl"
    labels.write_text("".join(json.dumps({
        **rows[p], "source": "E50" if p in reused else "recomputed", "image_identity": identity[p],
    }) + "\n" for p in pairs), encoding="utf-8")
    meta = {
        **checks, "data_version": "v2", "train_manifest_sha256": manifest_sha256(pairs),
        "val_manifest_sha256": manifest_sha256(data.pairs("val", labelled_only=False)),
        "test_manifest_sha256": manifest_sha256(data.pairs("test")),
        "initialization": "B0m/anymatch_roma__minmax", "teacher": config,
        "weights_sha256": weights_hash, "repo_commit": repo_commit, "fit": FIT,
        "labels_sha256": sha256(labels), "total": len(rows),
        "reused": len(reused), "recomputed": len(fresh), "kept": sum(r["keep"] for r in rows.values()),
        "reused_kept": sum(r["keep"] for r in reused.values()),
        "recomputed_kept": sum(r["keep"] for r in fresh.values()),
        "teacher_sessions": sessions,
    }
    (extra / "labels_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    entry = Path(__file__).relative_to(ROOT).as_posix()
    launch.begin(RUN, "labels", [sys.executable, entry], entry=entry, args=FIT)
    try:
        prepare()
    except BaseException:
        launch.end(RUN, "labels", "fail")
        raise
    launch.end(RUN, "labels", "ok")
