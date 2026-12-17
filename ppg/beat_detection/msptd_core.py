# SPDX-License-Identifier: MIT
# Python adaptation of the inner function in msptd_beat_detector.m.
# Copyright (c) 2022 Peter H. Charlton; teaching adaptation 2026.
# Source commit: c397be7afc0d8a1601a85cd673718372e40f1f59
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""第 3 课：MSPTD 内层，保留显式双循环，方便逐行对照 MATLAB。

仅检测一个短窗口；外层分窗、局部定位和峰谷整理在后续课实现。
输出下标从 0 开始，位置相对于当前窗口，不是整条记录。
"""

from math import ceil

import numpy as np


def remove_linear_trend(x):
    """对应 MATLAB detrend(x)：拟合并减去一条直线。

    用中心化下标手写最小二乘斜率，减少本课不熟悉的库函数。
    x、centered_n、trend 都是长度为 N 的数组。
    """
    n = np.arange(len(x), dtype=float)
    centered_n = n - np.mean(n)
    mean_x = np.mean(x)
    slope = np.sum(centered_n * (x - mean_x)) / np.sum(centered_n**2)
    trend = mean_x + slope * centered_n
    return x - trend, trend


def detect_msptd_core(x):
    """移植 detect_peaks_and_onsets_using_msptd 的有限短窗路径。"""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("本课输入必须是一维、至少3点、无缺失的短窗")
    if len(x) > 2000:
        raise ValueError("请先取短窗口；矩阵大小随点数近似平方增长，不直接输入整条8分钟记录")

    # 1. 去线性趋势。这里不重新执行第二课的频率滤波。
    detrended, trend = remove_linear_trend(x)
    N = len(x)
    L = ceil(N / 2) - 1

    # 2. 行表示尺度 k=1..L；列表示窗口内样本 n=0..N-1。
    m_max = np.zeros((L, N), dtype=bool)
    m_min = np.zeros((L, N), dtype=bool)
    for k in range(1, L + 1):
        for n in range(k, N - k):
            # k-1 是 Python 中的行下标，实际尺度仍是 k。
            if detrended[n] > detrended[n - k] and detrended[n] > detrended[n + k]:
                m_max[k - 1, n] = True
            if detrended[n] < detrended[n - k] and detrended[n] < detrended[n + k]:
                m_min[k - 1, n] = True

    # 3. 每个尺度统计候选数；取最多者，平局时选最先出现者。
    gamma_max = np.sum(m_max, axis=1)
    gamma_min = np.sum(m_min, axis=1)
    lambda_max = int(np.argmax(gamma_max)) + 1
    lambda_min = int(np.argmax(gamma_min)) + 1

    # 4. 在所保留尺度1..lambda上，每次都像峰/谷的样本才保留。
    # MATLAB: sum(~m_max)为0的列；Python用all直接表达“所有行均True”。
    stable_peaks = np.all(m_max[:lambda_max, :], axis=0)
    stable_troughs = np.all(m_min[:lambda_min, :], axis=0)
    peaks = np.flatnonzero(stable_peaks)
    troughs = np.flatnonzero(stable_troughs)

    # 保留中间结果以供画图和学习，检测器的关键输出是peaks和troughs。
    return {
        "peaks": peaks,
        "troughs": troughs,
        "detrended": detrended,
        "trend": trend,
        "m_max": m_max,
        "m_min": m_min,
        "gamma_max": gamma_max,
        "gamma_min": gamma_min,
        "lambda_max": lambda_max,
        "lambda_min": lambda_min,
        "max_scale": L,
    }
