"""沿用微调驱动，只有 28 个候选的 Val 完整时才进入正式 Test。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.finetune import run

STEPS = list(range(250, 7001, 250))


class CompleteSweep(run.Job):
    def sh(self, cmd, logname, gpu=True):
        if os.environ.get("E64_RESERVED_GPU") == str(self.gpu) and "--eval-only" in sys.argv:
            return run.run(cmd, self.ck / logname, self.env, self.gpu if gpu else None)
        return super().sh(cmd, logname, gpu)

    def select_by_inlier_rate(self, ckpts, online):
        actual = [int(c.stem[5:]) for c in ckpts]
        if actual != STEPS:
            raise run.EvaluationError(f"E64 checkpoint 覆盖不符，实际步数为 {actual}")
        return super().select_by_inlier_rate(ckpts, online)

    def sweep_val(self, ckpts, online):
        candidates = super().sweep_val(ckpts, online)
        missing = [
            c["step"] for c in candidates
            if c.get("summary", {}).get("inlier_mean") is None
        ]
        if missing or [c["step"] for c in candidates] != STEPS:
            raise run.EvaluationError(f"E64 Val 候选覆盖不完整，失败步数 {missing}，详见 sweep.log")
        return candidates


if __name__ == "__main__":
    run.Job = CompleteSweep
    run.ENTRY = "runs/E64/code/run.py"
    run.main()
