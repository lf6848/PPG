"""第7课：长平线掩码与论文20秒外层窗口（有限数据路径）。

Adapted from assess_beat_detectors.m, Peter H. Charlton, (c) 2022,
GNU GPL-3.0-or-later, WITHOUT ANY WARRANTY. Original license retained in
upstream assess_beat_detectors.m; see references/UPSTREAM_LICENSE.md.
Commit: c397be7afc0d8a1601a85cd673718372e40f1f59.
不是完整SQI。输入含NaN时明确报错，本课不移植缺失值预处理分支。
"""

import numpy as np

from .msptd_detector import detect_msptd
from .ppg_fiducials import postprocess_ppg


def detect_in_protocol_windows(signal, no_signal, fs=100):
    """原作者20秒窗、重叠5秒、含任一无信号点则跳过；MSPTD仍在内部。"""
    x, missing = np.asarray(signal, dtype=float), np.asarray(no_signal, dtype=bool)
    if (
        fs != 100
        or x.ndim != 1
        or missing.shape != x.shape
        or len(x) < 2001
        or not np.isfinite(x).all()
    ):
        raise ValueError("本课外层只覆盖100Hz、至少20秒的有限数据及同长度掩码")
    starts = np.arange(0, len(x) - 2000, 1500, dtype=int)
    excluded = np.zeros(len(x), dtype=bool)
    collected, traces, pairs = [], [], []
    for number, start in enumerate(starts):
        stop = start + 2001  # MATLAB闭区间：20秒跨度包含2001点。
        no_signal_count = int(missing[start:stop].sum())
        trace = {
            "start": int(start),
            "stop_exclusive": int(stop),
            "no_signal_samples": no_signal_count,
            "skipped": no_signal_count > 0,
        }
        if no_signal_count:
            excluded[start:stop] = True
            trace["mid_amps"] = []
        else:
            if number == 0:
                excluded[start : start + 500] = True
            candidates = detect_msptd(x[start:stop], fs)
            fiducials = postprocess_ppg(x[start:stop], candidates["peaks"], candidates["troughs"])
            global_mids = start + fiducials["mid_amps"]
            collected.append(global_mids)
            pairs.append(start + np.column_stack((fiducials["onsets"], fiducials["peaks"])))
            trace["mid_amps"] = global_mids.tolist()
        traces.append(trace)
    all_mids = np.sort(np.concatenate(collected)) if collected else np.array([], dtype=int)
    # 这里是外层的距离去重；与MSPTD内部只unique下标的规则不同。
    remove = np.r_[False, np.diff(all_mids) < 15] if len(all_mids) else np.array([], dtype=bool)
    mids = all_mids[~remove]
    order = np.argsort(np.concatenate(collected), kind="stable") if collected else []
    selected = np.concatenate(pairs)[order][~remove] if pairs else np.empty((0, 2), int)
    # 源码最后窗口终点及其后均排除，不另贴齐末尾补窗。
    excluded[starts[-1] + 2000 :] = True
    return {
        "pairs": selected,
        "mid_amps": mids,
        "all_mid_amps": all_mids,
        "excluded": excluded,
        "windows": traces,
    }
