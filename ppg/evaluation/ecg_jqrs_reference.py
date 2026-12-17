"""第九课计算模块：125Hz有限ECG的jqrs移植与MECG分段。

Adapted from jqrs.m and run_qrsdet_by_seg.m, Copyright (C) 2014 Joachim Behar;
modifications by Julien Oster, Adriana Vest and Giulia Da Poian; see original headers.
SPDX-License-Identifier: GPL-2.0-or-later
Fixed ppg-beats commit c397be7afc0d8a1601a85cd673718372e40f1f59.
Only finite 125Hz, default THRES=.6, REF_PERIOD=.25, no fid_vec/SIGN_FORCE,
no FECG/NaN/debug. Output is algorithmic candidates, not manual truth.
"""

import numpy as np
from scipy import signal

from ..preprocessing.preprocess_ppg import forward_backward_fir

# 作者的41点Sombrero形核；实际先按fs/250变换系数，再前后向滤波。
SOMBRERO_250 = np.array(
    [
        -7.757327341237223e-05,
        -2.357742589814283e-04,
        -6.689305101192819e-04,
        -0.001770119249103,
        -0.004364327211358,
        -0.010013251577232,
        -0.021344241245400,
        -0.042182820580118,
        -0.077080889653194,
        -0.129740392318591,
        -0.200064921294891,
        -0.280328573340852,
        -0.352139052257134,
        -0.386867664739069,
        -0.351974030208595,
        -0.223363323458050,
        0.0,
        0.286427448595213,
        0.574058766243311,
        0.788100265785590,
        0.867325070584078,
        0.788100265785590,
        0.574058766243311,
        0.286427448595213,
        0.0,
        -0.223363323458050,
        -0.351974030208595,
        -0.386867664739069,
        -0.352139052257134,
        -0.280328573340852,
        -0.200064921294891,
        -0.129740392318591,
        -0.077080889653194,
        -0.042182820580118,
        -0.021344241245400,
        -0.010013251577232,
        -0.004364327211358,
        -0.001770119249103,
        -6.689305101192819e-04,
        -2.357742589814283e-04,
        -7.757327341237223e-05,
    ]
)


def _finite_125(ecg, fs):
    x = np.asarray(ecg, dtype=float)
    if x.ndim != 1 or len(x) < 2 * 125 or fs != 125 or not np.isfinite(x).all():
        raise ValueError("仅支持至少2秒的一维有限125Hz ECG；NaN/其他采样率明确拒绝")
    return x


def jqrs_125(ecg, fs=125):
    """单窗ECG→局部0起始候选、符号/阈值与各阶段数组。

    21点系数、filtfilt、差分平方、3点累加、1点中值（不变）、循环左移2点；
    从第一秒之后的能量排序取98%或99%顺序统计量（非线性插值分位数）。
    0.6倍门限；超长门限区间间隙回查用0.3倍门限；250ms不应期保留大绝对幅值。
    原始设备幅值直接入算法，保留作者0.1幅值闸；不擅自宣称CSV标度为mV。
    """
    x = _finite_125(ecg, fs)
    b = signal.resample_poly(SOMBRERO_250, 1, 2, window=("kaiser", 5.0), padtype="constant")
    filtered = forward_backward_fir(x, b)
    trace = {
        "b": b,
        "filtered": filtered,
        "amplitude_pass": bool(np.mean(np.abs(filtered) > 0.1) > 0.20),
    }
    if not trace["amplitude_pass"]:
        trace.update(r_indices=np.empty(0, dtype=int), sign=np.nan, en_thres=np.nan)
        return trace
    difference = np.diff(filtered)
    squared = difference**2
    integrated = signal.lfilter(np.ones(3), [1.0], squared)
    energy = np.roll(integrated, -2)  # MED_SMOOTH_NB_COEFF=round(125/100)=1。
    xs = np.sort(energy[fs - 1 : fs * 90] if len(x) / fs > 90 else energy[fs - 1 :])
    quantile = 0.98 if len(x) / fs > 10 else 0.99
    en_thres = float(xs[int(np.ceil(quantile * len(xs))) - 1])
    initial = energy > 0.6 * en_thres
    above_indices = np.flatnonzero(initial)
    # MATLAB tm由colon生成；间隙阈值只对>0.01s的间隙取中位数。
    gaps = np.diff((above_indices + 1) / fs)
    eligible = gaps[gaps > 0.01]
    median_gap = float(np.median(eligible)) if len(eligible) else np.nan
    missed = np.flatnonzero(gaps > 1.5 * median_gap)
    above = initial.copy()
    search_intervals = []
    for i in missed:
        a, z = above_indices[i], above_indices[i + 1]
        above[a : z + 1] = energy[a : z + 1] > 0.3 * en_thres
        search_intervals.append((int(a), int(z)))
    transitions = np.diff(np.r_[False, above, False].astype(int))
    left = np.flatnonzero(transitions == 1)
    right = np.flatnonzero(transitions == -1) - 1
    if len(left) == 0:
        raise ValueError("通过幅值闸却无阈值区间，原源码未支持的退化路径")
    locations = np.array([a + np.argmax(np.abs(filtered[a : z + 1])) for a, z in zip(left, right)])
    # 原码length(left<30*fs)是全部区间数；不把注释的“前30秒”替代实际表达式。
    sign_value = float(np.mean(x[locations]))
    values, maxima = [0.0] * len(left), [0] * len(left)
    cursor = 0
    for a, z in zip(left, right):
        pick = np.argmax(x[a : z + 1]) if sign_value > 0 else np.argmin(x[a : z + 1])
        maxima[cursor] = int(a + pick)
        values[cursor] = float(x[a + pick])
        if cursor > 0:
            if maxima[cursor] - maxima[cursor - 1] < 0.25 * fs:
                remove = cursor if abs(values[cursor]) < abs(values[cursor - 1]) else cursor - 1
                del maxima[remove]
                del values[remove]
            else:
                cursor += 1
        else:
            cursor += 1
    trace.update(
        r_indices=np.asarray(maxima, dtype=int),
        sign=sign_value,
        en_thres=en_thres,
        difference=difference,
        squared=squared,
        integrated=integrated,
        energy=energy,
        initial_above=initial,
        above=above,
        left=left,
        right=right,
        median_gap=median_gap,
        search_intervals=np.asarray(search_intervals, dtype=int).reshape(-1, 2),
        raw_regions=len(left),
    )
    return trace


def detect_jqrs_segments(ecg, fs=125):
    """复现MECG 15秒分段包装器：上下文±1秒，输出只保留中央段。

    输入整条有限125HzECG，输出全局候选与窗口轨迹。只处理完整15秒块；
    源码不处理尾部不满15秒部分。单块需足够右侧上下文，不改写其特殊分支。
    """
    x = _finite_125(ecg, fs)
    span = 15 * fs
    count = len(x) // span
    if count < 1 or (count == 1 and len(x) < span + fs):
        raise ValueError("分段包装器需要完整15秒块及首块右侧1秒上下文")
    result, windows = [], []
    for i in range(count):
        start, stop = i * span, (i + 1) * span
        before = 0 if i == 0 else fs
        after = fs if i == 0 or i != count - 1 else 0
        local = jqrs_125(x[start - before : stop + after], fs)
        candidates = local["r_indices"] + start - before
        kept = candidates[(candidates >= start) & (candidates < stop)]
        if len(result) and len(kept) and kept[0] - result[-1] < 0.25 * fs:
            kept = kept[1:]
        result.extend(kept.tolist())
        windows.append(
            {
                "start": start,
                "stop_exclusive": stop,
                "context_start": start - before,
                "context_stop_exclusive": stop + after,
                "candidates": len(kept),
                "sign": float(local["sign"]),
                "en_thres": float(local["en_thres"]),
            }
        )
    return {
        "r_indices": np.asarray(result, dtype=int),
        "windows": windows,
        "processed_stop_exclusive": count * span,
    }
