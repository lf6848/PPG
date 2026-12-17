# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np


def berger_period(peak_t, grid, fs=4.0):
    """Berger 原理重建：宽 2/fs 窗内按重叠比例计算搏数，再倒数成周期。

    r(t) = fs/2 * sum(overlap([t-1/fs,t+1/fs],[p_i,p_i+1])/IBI_i)
    输出 1/r(t) 秒；无完整左右支持时 NaN，禁止端点外推。
    """
    p = np.asarray(peak_t, float)
    if len(p) < 2 or np.any(np.diff(p) <= 0):
        raise ValueError("At least two strictly increasing peaks required")
    grid = np.asarray(grid, float)
    left, right = grid - 1 / fs, grid + 1 / fs
    # cumulative beat phase: 每一个完整 IBI 正好增加一个周期。
    phase_l = np.interp(left, p, np.arange(len(p)), left=np.nan, right=np.nan)
    phase_r = np.interp(right, p, np.arange(len(p)), left=np.nan, right=np.nan)
    rate = (phase_r - phase_l) * fs / 2
    return np.divide(1.0, rate, out=np.full_like(rate, np.nan), where=rate > 0)
