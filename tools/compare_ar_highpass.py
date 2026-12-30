"""基于已导出的 evaluation.csv 离线比较 Local 与 LocalHP，不参与预测。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ppg.evaluation.comparison import compare


def paired_metrics(base, hp, start_s):
    """误差按各自可评窗及共同窗分别计算，低频误选只在共同窗上追踪。"""
    pair = compare(base, hp, start_s)
    use = base.end_s.to_numpy() >= start_s
    ref = base.reference_brpm.to_numpy()[use]
    x, y = (f.rr_brpm.to_numpy()[use] for f in (base, hp))
    common = np.isfinite(ref) & np.isfinite(x) & np.isfinite(y)

    def low_error(prediction):
        return common & (ref >= 10) & (prediction < 10) & (ref - prediction > 5)

    old, new = low_error(x), low_error(y)
    a, b = np.abs(x - ref), np.abs(y - ref)
    row = {
        "total": len(ref),
        "reference_valid": np.isfinite(ref).sum(),
        "common": common.sum(),
        "gained": pair["gained"]["n"],
        "lost": pair["lost"]["n"],
        "improved": (common & (b < a - 1e-9)).sum(),
        "worse": (common & (b > a + 1e-9)).sum(),
        "persistent": (old & new).sum(),
        "introduced": (~old & new).sum(),
        "corrected_2": (old & (b <= 2)).sum(),
        "still_over_5": (old & (b > 5)).sum(),
        "shifted_over_5": (old & ~new & (b > 5)).sum(),
        "still_below_10": (old & (y < 10)).sum(),
        "reference_below_10": (common & (ref < 10)).sum(),
    }
    for name, v, low, key in (("local", x, old, "common_base"), ("hp", y, new, "common_other")):
        finite = np.isfinite(v)
        valid = finite & np.isfinite(ref)
        e = v[valid] - ref[valid]
        row.update(
            {
                f"{name}_output": finite.sum(),
                f"{name}_evaluated": valid.sum(),
                f"{name}_mae": np.abs(e).mean() if len(e) else np.nan,
                f"{name}_bias": e.mean() if len(e) else np.nan,
                f"{name}_rmse": np.sqrt(np.mean(e**2)) if len(e) else np.nan,
                f"{name}_common_mae": pair[key]["mae"],
                f"{name}_low_error": low.sum(),
                f"{name}_interior_error": (low & (v > 4)).sum(),
                f"{name}_below_10": (common & (v < 10)).sum(),
                f"{name}_within_2": (common & (np.abs(v - ref) <= 2)).sum(),
                f"{name}_error_over_5": (common & (np.abs(v - ref) > 5)).sum(),
            }
        )
    return row


def summarize(rows):
    """按窗加总计数，按记录等权汇总误差。跳过无可评窗的记录。"""
    result = {"records": len(rows)}
    for name in rows.columns:
        if name in ("record", "window", "protocol"):
            continue
        if name.endswith(("_mae", "_bias", "_rmse")):
            values = rows[name].dropna().to_numpy(float)
            result[name + "_n"] = len(values)
            qs = np.quantile(values, [0, 0.25, 0.5, 0.75, 1]) if len(values) else [np.nan] * 5
            for suffix, value in zip(("min", "q1", "median", "q3", "max"), qs):
                result[name + "_" + suffix] = value
        else:
            result[name] = int(rows[name].sum())
    return result


def read_pair(folder, size):
    """同源、同窗、同一局部峰配置，仅高通开关不同。"""
    name = f"Pimentel{size}Local"
    paths = [folder / name, folder / (name + "HP")]
    configs = [json.loads((p / "config.json").read_text(encoding="utf-8")) for p in paths]
    expected = dict(configs[0], id=name + "HP", modulation_highpass_hz=4 / 60)
    if (
        configs[0]["id"] != name
        or configs[0]["fusion"] != "ar_local"
        or configs[0]["parameters"]["window_s"] != size
        or "modulation_highpass_hz" in configs[0]
        or configs[1] != expected
    ):
        raise ValueError(f"Incompatible Local/LocalHP settings in {folder}")
    for filename, key in [("run.json", "record_sha256"), ("metrics.json", "reference_sha256")]:
        values = [json.loads((p / filename).read_text(encoding="utf-8"))[key] for p in paths]
        if values[0] != values[1]:
            raise ValueError(f"Mismatched {key} in {folder}")
    return [pd.read_csv(p / "evaluation.csv", float_precision="round_trip") for p in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="同组各 bidmc_* 记录所在的输出目录")
    parser.add_argument("--windows", type=int, choices=(32, 64), nargs="+", default=[32, 64])
    args = parser.parse_args()
    folders = sorted(p for p in args.batch.glob("bidmc_*") if p.is_dir())
    if not folders:
        parser.error("No BIDMC results found")
    rows = []
    for folder in folders:
        for size in sorted(set(args.windows)):
            base, hp = read_pair(folder, size)
            origin = float(base.start_s.iloc[0])
            for protocol, start in (("all", origin), ("warm", origin + 64)):
                rows.append(
                    dict(
                        record=folder.name,
                        window=size,
                        protocol=protocol,
                        **paired_metrics(base, hp, start),
                    )
                )
    table = pd.DataFrame(rows)
    summary = [
        dict(window=w, protocol=p, **summarize(group))
        for (w, p), group in table.groupby(["window", "protocol"])
    ]
    table.to_csv(args.batch / "paired_summary.csv", index=False)
    pd.DataFrame(summary).to_csv(args.batch / "summary.csv", index=False)


if __name__ == "__main__":
    main()
