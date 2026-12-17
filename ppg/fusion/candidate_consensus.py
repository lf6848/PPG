# SPDX-License-Identifier: GPL-3.0-or-later
"""候选组合选择：从原三通路数学式扩展为N通路，三通路时与旧结果严格核对。"""

from itertools import product
from math import prod

import numpy as np

from ..core.types import FusedWindow, FusionResult


class CandidateConsensusFusion:
    name = "candidate_consensus"

    def __init__(self, sd_limit=4.0, max_combinations=10000):
        self.sd_limit = float(sd_limit)
        self.max_combinations = int(max_combinations)

    def fuse(self, estimated):
        if estimated.mode != "candidates":
            raise ValueError("candidate_consensus requires candidate estimation output")
        if len(estimated.channels) < 2:
            raise ValueError("Candidate consensus requires at least two channels")
        windows = []
        for w in estimated.windows:
            lists = [w.candidates[n] for n in estimated.channels]
            if prod(map(len, lists)) > self.max_combinations:
                raise ValueError(
                    "Too many candidate combinations; use a dedicated scalable fusion method"
                )
            options = []
            if all(lists):
                for combo in product(*lists):
                    rr = np.asarray([c.rate_brpm for c in combo], float)
                    sd = float(np.std(rr, ddof=1))
                    if sd > self.sd_limit:
                        continue
                    evidence = np.mean([np.log(max(c.confidence, 1e-12)) for c in combo])
                    score = float(evidence - 0.5 * (sd / (60 / (w.end_s - w.start_s))) ** 2)
                    options.append((score, rr, sd))
            options.sort(key=lambda o: o[0], reverse=True)
            selected = {n: np.nan for n in estimated.channels}
            mean = sd = np.nan
            if options:
                score, rr, sd = options[0]
                selected = dict(zip(estimated.channels, rr))
                mean = float(np.mean(rr))
            reason = (
                "no_local_peak_candidate"
                if not all(lists)
                else "no_consistent_candidate_tuple"
                if not options
                else "signal_artifact"
                if w.artifact
                else "accepted"
            )
            ranked = [{"score": o[0], "rr": o[1].tolist(), "sd": o[2]} for o in options]
            windows.append(
                FusedWindow(
                    w.start_s,
                    w.end_s,
                    selected,
                    dict(w.rates),
                    mean,
                    sd,
                    mean if reason == "accepted" else np.nan,
                    w.artifact,
                    reason,
                    {"ranked_combinations": ranked},
                )
            )
        return FusionResult(estimated.record_id, tuple(windows), self.name)
