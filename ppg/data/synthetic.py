"""可公开演示的解析波形。"""

import numpy as np

from ..core.beats import SignalRecord


def demo(seconds=96, start_s=0.0):
    t = np.arange(125 * seconds + 1) / 125
    phase = 2 * np.pi * 0.25 * t
    pulse = np.sin(2 * np.pi * 1.25 * t + 0.28 * np.sin(phase))
    values = 0.5 + 0.06 * np.cos(phase) + (0.25 + 0.045 * np.sin(phase)) * pulse
    return SignalRecord("demo", values, 125, start_s)
