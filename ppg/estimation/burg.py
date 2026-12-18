"""Pimentel 2017 III-B，Burg 全极点模型与单位输入幅度响应。"""

import numpy as np

from ..core.types import ARModels, EstimationResult, WindowEstimate
from ..core.windowing import iter_windows

ORDERS = np.arange(2, 20)
GRID_SIZE = 2400  # 4 Hz 下每格 0.1 brpm。仅对分母多项式求值。


def standardize(y):
    y = np.asarray(y, float)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        return None
    centered = y - y.mean()
    scale = np.sqrt(np.mean(centered**2))
    if scale <= np.finfo(float).eps * np.max(np.abs(y)) * len(y):
        return None
    return centered / scale


def burg_coefficients(y, max_order=19):
    """逐阶返回分母 [1, -a1, ..., -ap]，右侧补零，首行是 1 阶。"""
    y = np.asarray(y, float)
    if (
        y.ndim != 1
        or not np.isfinite(y).all()
        or not isinstance(max_order, (int, np.integer))
        or not 1 <= max_order < len(y)
    ):
        raise ValueError("Burg requires a finite vector longer than the model order")
    if np.ptp(y) == 0:
        raise ValueError("Burg requires a nonconstant signal")
    models = np.zeros((max_order, max_order + 1))
    a = np.ones(1)
    forward, backward = y[1:], y[:-1]
    for p in range(1, max_order + 1):
        energy = forward @ forward + backward @ backward
        if energy <= np.finfo(float).tiny:
            # 确定性序列残差已耗尽，后续反射系数按零处理。
            models[p - 1 :, :p] = a
            break
        reflection = -2 * (forward @ backward) / energy
        bound = 1 - np.finfo(float).eps
        reflection = np.clip(reflection, -bound, bound)
        a = np.r_[a, 0.0] + reflection * np.r_[0.0, a[::-1]]
        models[p - 1, : p + 1] = a
        forward, backward = (
            (forward + reflection * backward)[1:],
            (backward + reflection * forward)[:-1],
        )
    return models


def amplitude_response(coefficients, band):
    """等距计算 1/|A(exp(jω))|。没有创新方差因子，也不取平方。"""
    denominator = np.fft.rfft(coefficients, n=GRID_SIZE, axis=-1)[..., band]
    return 1.0 / np.maximum(np.abs(denominator), np.finfo(float).eps)


def estimate(extracted, cfg, quality):
    if any(s.fs != 4 for s in extracted.signals.values()) or cfg.window_s * 4 <= ORDERS[-1]:
        raise ValueError("Expected 4 Hz signals and more samples than the maximum order")
    # 用整数格点直接相除，避免 650 * (1/600) 略大于 65/60 而漏掉上界。
    grid = np.arange(GRID_SIZE // 2 + 1) * 4 / GRID_SIZE
    band = (grid >= cfg.lower_hz) & (grid <= cfg.upper_hz)
    if not band.any():
        raise ValueError("Empty AR search band")
    frequencies = grid[band]
    channels = tuple(extracted.signals)
    windows = []
    for start, end, values, bad in iter_windows(extracted, cfg.window_s, cfg.step_s):
        sqi = quality(start, end)
        rates = dict.fromkeys(channels, np.nan)
        models = None
        if sqi["passed"] and not any(bad.values()):
            signals = [standardize(values[name]) for name in channels]
            if all(y is not None for y in signals):
                coeff = np.stack([burg_coefficients(y)[ORDERS - 1] for y in signals])
                amplitude = amplitude_response(coeff, band)
                models = ARModels(ORDERS, frequencies, coeff, amplitude)
                # 各路的中位谱峰仅供诊断，不参与最终选峰。
                peaks = np.argmax(np.median(amplitude, axis=1), axis=1)
                rates = dict(zip(channels, frequencies[peaks] * 60))
        windows.append(
            WindowEstimate(
                start,
                end,
                rates,
                {},
                any(bad.values()) or not sqi["passed"],
                bad,
                ar=models,
                sqi=sqi,
            )
        )
    return EstimationResult(extracted.record_id, channels, "ar", tuple(windows), "burg")
