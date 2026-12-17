"""预测完成后再评价；没有任何预测模块导入本模块。"""

import numpy as np


def evaluate(predictions, reference, evaluation_start_s=64.0, max_annotator_difference=2.0):
    if predictions.record_id != reference.record_id:
        raise ValueError("Prediction/reference record mismatch")
    frame = predictions.to_frame().copy()
    rates = []
    for w in predictions.windows:
        row = []
        for times in reference.annotator_times:
            b = times[(times >= w.start_s) & (times < w.end_s)]
            row.append(60 * (len(b) - 1) / (b[-1] - b[0]) if len(b) >= 3 else np.nan)
        rates.append(row)
    r = np.asarray(rates).reshape(-1, 2)
    agree = np.isfinite(r).all(axis=1) & (abs(r[:, 0] - r[:, 1]) <= max_annotator_difference)
    frame["ann1_brpm"] = r[:, 0]
    frame["ann2_brpm"] = r[:, 1]
    frame["reference_agree"] = agree
    frame["reference_brpm"] = np.where(agree, r.mean(axis=1), np.nan)
    post = frame.end_s >= evaluation_start_s
    included = post & frame.reference_agree & frame.rr_brpm.notna()
    error = frame.loc[included, "rr_brpm"] - frame.loc[included, "reference_brpm"]
    metrics = {
        "record_id": predictions.record_id,
        "observations": int(included.sum()),
        "postwarmup_windows": int(post.sum()),
        "annotation_order": "source_order_compatibility",
        "annotation_non_increasing_counts": list(reference.non_increasing_counts),
        "reference_valid_windows": int((post & frame.reference_agree).sum()),
        "bias": float(error.mean()) if len(error) else None,
        "mae": float(np.mean(abs(error))) if len(error) else None,
        "rmse": float(np.sqrt(np.mean(error**2))) if len(error) else None,
        "evaluation_coverage": float(included.sum() / post.sum()) if post.any() else None,
        "actual_output_coverage": float(frame.loc[post, "rr_brpm"].notna().mean())
        if post.any()
        else None,
    }
    return frame, metrics
