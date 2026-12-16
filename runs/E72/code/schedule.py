"""Transition decisions use only the fixed unlabelled validation history."""


def plateau(history, keys, relative, *, maximize=False):
    if len(history) < 3:
        return False
    older, latest = history[-3:-1], history[-1]
    for key in keys:
        reference = (older[0][key] + older[1][key]) / 2
        improvement = (latest[key] - reference) * (1 if maximize else -1)
        if improvement > relative * max(abs(reference), 1e-8):
            return False
    return True


def transition_reason(method, current_stage, stage_start, history, settings):
    step = history[-1]["step"]
    if current_stage == 1:
        if step >= settings["stage1_max"]:
            return "Reached the planned first-stage limit to leave time for later stages"
        keys = ["epe_opt", "epe_sar"]
        if method == "dcflow":
            keys.append("perceptual")
        relative = settings["plateau_relative"]
        # DCFlow may switch before the 8,000-step reference only with stronger plateau evidence.
        if method == "dcflow" and step < settings["stage1_nominal"]:
            relative *= 0.5
        if step >= settings["stage1_min"] and plateau(history, keys, relative):
            return f"Fixed Val improvement was at most {relative:.0%} for each of {', '.join(keys)}"
    elif method == "cmrw" and current_stage == 2:
        if step >= settings["stage2_max"]:
            return "Reached the second-stage limit to leave a full smoothing observation window"
        current = [record for record in history if record["stage"] == 2]
        relative = settings["plateau_relative"]
        if step - stage_start >= settings["stage2_min_duration"] and plateau(
                current, ["inlier_rate", "inlier_coverage"], relative, maximize=True):
            return f"Fixed Val inlier rate and spatial coverage improved by at most {relative:.0%} each"
    return None
