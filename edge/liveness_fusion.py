def clamp(value, minimum=0.0, maximum=1.0):
    return max(minimum, min(maximum, float(value)))


def geometry_live_score(result):
    state = result.get("state", "inconclusive")
    if state not in ("planar_suspected", "non_planar"):
        return 0.5

    residual_ratio = max(0.0, float(result.get("residual_ratio", 0.0)))
    inlier_ratio = clamp(result.get("inlier_ratio", 1.0))

    residual_component = clamp(residual_ratio / 0.006)
    inlier_component = clamp((1.0 - inlier_ratio) / 0.20)
    score = max(residual_component, inlier_component)

    if state == "planar_suspected":
        return min(score, 0.45)
    return max(score, 0.55)


def fuse_liveness_scores(
    pad_live_score,
    geometry_result,
    dnn_weight=0.80,
    pass_threshold=0.70,
    block_threshold=0.35,
):
    dnn_weight = clamp(dnn_weight)
    pad_score = clamp(pad_live_score)
    geometry_score = geometry_live_score(geometry_result)
    fused_score = (
        dnn_weight * pad_score
        + (1.0 - dnn_weight) * geometry_score
    )

    if fused_score >= pass_threshold:
        decision = "pass"
    elif fused_score <= block_threshold:
        decision = "block"
    else:
        decision = "inconclusive"

    return {
        "decision": decision,
        "fused_score": fused_score,
        "pad_live_score": pad_score,
        "geometry_live_score": geometry_score,
        "dnn_weight": dnn_weight,
    }
