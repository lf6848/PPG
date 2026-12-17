# SPDX-License-Identifier: GPL-3.0-or-later
# Adapted from preprocess_ppg_signal.m, Copyright (c) 2022 Peter H. Charlton.
# Upstream commit: c397be7afc0d8a1601a85cd673718372e40f1f59
# Python teaching adaptation, 2026-11-19. See references/UPSTREAM_LICENSE.md.
"""第 2 课的预处理核心：重采样 → 去高频 → 估计并减去慢基线。

只实现当前有限、完整的 BIDMC 波形路径。暂不移植 no_signal 标志、
NaN 填补及短信号自动降级；遇到这些情况会明确报错。
"""

import numpy as np
from scipy import signal


def design_kaiser_lowpass(pass_edge_hz, stop_edge_hz, fs):
    """对应 MATLAB kaiserord + fir1；返回长度为 N+1 的 FIR 系数。

    按作者实际传参，两带允许误差依次为 [0.01, 0.05]。
    源码字段 Fstop/Fpass 的名字与其实际低通带边角色相反，故这里改用明确名称。
    """
    width = (stop_edge_hz - pass_edge_hz) / (fs / 2)
    if not 0 < pass_edge_hz < stop_edge_hz < fs / 2:
        raise ValueError("低通带边必须满足 0 < pass_edge < stop_edge < fs/2")
    attenuation_db = -20 * np.log10(min(0.01, 0.05))
    numtaps, beta = signal.kaiserord(attenuation_db, width)
    cutoff = (pass_edge_hz + stop_edge_hz) / 2
    b = signal.firwin(numtaps, cutoff, window=("kaiser", beta), fs=fs, scale=True)
    return b, beta


def forward_backward_fir(x, b):
    """对应 filtfilt(b,1,x)；显式采用原 MATLAB 路径的 3*N 边界长度。"""
    padlen = 3 * (len(b) - 1)
    if len(x) <= padlen:
        raise ValueError(f"当前课程的 FIR 路径至少需要 {padlen + 1} 点；应先处理完整记录再截取画图")
    return signal.filtfilt(b, [1.0], x, padtype="odd", padlen=padlen)


def preprocess_bidmc(x, fs_in=125.0, fs_out=100.0):
    """逐阶段返回数组，方便学习者看见每一步；不直接隐藏成一个黑盒输出。"""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("本课只处理一维、有限且无缺失的原始波形")
    if fs_in != 125.0 or fs_out != 100.0:
        raise ValueError("本课只验证了 BIDMC 的 125→100 Hz 路径")

    # 1. MATLAB resample(x,100,125) 将比率约分为 4/5；先抗混叠再变采样率。
    resampled = signal.resample_poly(x, up=4, down=5, window=("kaiser", 5.0), padtype="constant")
    t = np.arange(len(resampled)) / fs_out

    # 2. MATLAB elim_vhfs3：6.93–10 Hz 过渡带的低通，再前后向滤波。
    b_high, beta_high = design_kaiser_lowpass(6.93, 10.0, fs_out)
    lowpassed = forward_backward_fir(resampled, b_high)

    # 3. MATLAB elim_vlfs：用很低频的低通估计慢基线。
    #    先对序列两端各约 0.5 秒作 Tukey 渐变；不能把这个窗与心搏分析窗混淆。
    b_baseline, beta_baseline = design_kaiser_lowpass(0.6, 1.02, fs_out)
    alpha = 1.0 / t[-1]
    taper = signal.windows.tukey(len(lowpassed), alpha=alpha, sym=True)
    baseline = forward_backward_fir(lowpassed * taper, b_baseline)

    # 4. 减去估计的慢基线，留下用于心搏检测的脉动波形。
    filtered = lowpassed - baseline
    return {
        "fs": fs_out,
        "time_s": t,
        "resampled": resampled,
        "lowpassed": lowpassed,
        "baseline": baseline,
        "filtered": filtered,
        "b_high": b_high,
        "b_baseline": b_baseline,
        "taper": taper,
        "beta_high": beta_high,
        "beta_baseline": beta_baseline,
    }
