"""第八课：固定源码的 rpeakdetect 分支，仅支持125Hz有限ECG。

Derived from rpeakdetect by Gari Clifford (GNU General Public License),
and detect_ecg_beats.m by Peter H. Charlton, Copyright (c) 2022.
Upstream commit: c397be7afc0d8a1601a85cd673718372e40f1f59.
SPDX-License-Identifier: GPL-3.0-or-later
See upstream detect_ecg_beats.m and references/UPSTREAM_LICENSE.md.

这只是独立ECG候选流，不是人工标签，也不是双检测器一致性参考。
保留原源码R_index行为；不把返回的R_t当作零起点采样时间。
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal


def _finite_ecg(ecg, fs):
    x = np.asarray(ecg, dtype=float)
    if x.ndim != 1 or len(x) < 40 or not np.isfinite(x).all() or fs != 125:
        raise ValueError("本课仅支持至少40点的一维有限125Hz ECG，不静默补NaN或改采样率")
    return x


def rpeakdetect_125(ecg, fs=125, threshold=0.2):
    """输入一个125Hz ECG窗；输出局部0起始候选下标及所有中间数组。

    去均值→一阶差分→平方→7点因果求和→10点中值→去掉前3点→阈值区域。
    在对应的去均值ECG区间内取最大位置，平局取最早。
    threshold是中间半段能量最大值的比例，并非ECG幅值阈值。
    此采样率下原代码不执行128/256Hz专用带通。
    """
    x = _finite_ecg(ecg, fs)
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("threshold必须在(0,1)内")
    centered = x - np.mean(x)
    difference = np.diff(centered)
    squared = difference**2
    integrated = signal.lfilter(np.ones(7), [1.0], squared)
    # MATLAB medfilt1(v,10)：当前点前5、后4，边缘补0；偶数中值取中间两值均值。
    median_energy = np.median(sliding_window_view(np.pad(integrated, (5, 4)), 10), axis=1)
    energy = median_energy[3:]  # MATLAB delay=4; mdfint(4:end)。不另加定位补偿。
    n = len(difference)
    # MATLAB正数round为floor(x+0.5)；其1起始闭区间转Python半开区间。
    quarter = int(np.floor(n / 4 + 0.5))
    three_quarters = int(np.floor(3 * n / 4 + 0.5))
    max_h = float(np.max(energy[quarter - 1 : three_quarters]))
    above = energy > threshold * max_h
    transitions = np.diff(np.r_[False, above, False].astype(int))
    left = np.flatnonzero(transitions == 1)
    right = np.flatnonzero(transitions == -1) - 1
    if len(left) == 0:
        # 原函数此时使用未定义maxloc/minloc而报错；不擅自制造参考心搏。
        raise ValueError("未产生扫描区域；原函数无候选分支不适用，不生成参考标签")
    maxima = np.array([a + np.argmax(centered[a : b + 1]) for a, b in zip(left, right)])
    minima = np.array([a + np.argmin(centered[a : b + 1]) for a, b in zip(left, right)])
    # 原函数反相判断只交换R_t/R_amp与S_t/S_amp，未更新R_index。
    # 作者包装器实际读取第四输出R_index，所以必须保留maxima，不能替它“修复”。
    return {
        "r_indices": maxima,
        "min_indices": minima,
        "centered": centered,
        "difference": difference,
        "squared": squared,
        "integrated": integrated,
        "median_energy": median_energy,
        "energy": energy,
        "above": above,
        "left": left,
        "right": right,
        "max_h": max_h,
        "threshold_value": threshold * max_h,
        "inversion_branch": bool(minima[-1] < maxima[-1]),
    }


def detect_rpeak_windows(ecg, fs=125):
    """复现固定源码可选rpeakdetect包装分支，不调用其默认jqrs+rdeco。

    输入整条有限125Hz ECG，输出全局0起始候选、分窗轨迹和去重前候选。
    窗口跨度为15*fs-2个样本间隔；步长为10*fs-2。
    它是2023年修改后的源码分窗，不等于论文20秒ECG一致性判定窗。
    这里只做排序后原始邻差<round(.15fs)去重，尚无质量/纳入掩码。
    """
    x = _finite_ecg(ecg, fs)
    span = 15 * fs - 2  # MATLAB变量win_durn实际存样本间隔数。
    if len(x) <= span:
        raise ValueError("当前固定包装器要求数据长于15*fs-2点；短段请只调用内核")
    step = span - 5 * fs
    # MATLAB starts=1:step:(N-span); starts(end+1)=N-span。
    starts = np.unique(np.r_[np.arange(0, len(x) - span, step), len(x) - span - 1])
    candidates, windows = [], []
    for start in starts:
        stop = int(start + span + 1)
        trace = rpeakdetect_125(x[start:stop], fs)
        indices = trace["r_indices"] + start
        candidates.extend(indices.tolist())
        windows.append(
            {"start": int(start), "stop_exclusive": stop, "raw_candidates": len(indices)}
        )
    all_indices = np.sort(np.asarray(candidates, dtype=int))
    min_gap = int(np.floor(0.15 * fs + 0.5))  # 125Hz时19点，严格小于19才删。
    repeated = np.r_[False, np.diff(all_indices) < min_gap]
    return {
        "r_indices": all_indices[~repeated],
        "raw_sorted_indices": all_indices,
        "repeated": repeated,
        "windows": windows,
        "duplicate_threshold_samples": min_gap,
    }
