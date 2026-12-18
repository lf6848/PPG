"""Run one or more PPG experiments on a demo waveform or local BIDMC files."""

import argparse
import re
from pathlib import Path

from .core.artifacts import write_json
from .core.export import save
from .core.pipeline import PRESETS, Pipeline, load_config
from .data.bidmc import load_bidmc_ppg, load_bidmc_reference
from .data.synthetic import demo
from .evaluation.comparison import compare
from .evaluation.respiration import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "configs", nargs="*", help="JSON files or presets: " + ", ".join(sorted(PRESETS))
    )
    parser.add_argument("--data", type=Path, help="BIDMC directory")
    parser.add_argument("--ids", nargs="+", type=int)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--evaluate", action="store_true", help="Compare RR to two local breath annotations"
    )
    args = parser.parse_args()
    if args.data is None and (args.ids or args.evaluate):
        parser.error("Use --data for BIDMC")
    configs = [load_config(c) for c in args.configs or ["HR", "B", "SQ"]]
    names = [c["id"] for c in configs]
    if len(set(names)) != len(names) or any(not re.fullmatch("[A-Za-z0-9_-]+", s) for s in names):
        parser.error("Choose unique experiment IDs using letters, numbers, - and _")
    if args.evaluate and not any(c["task"] == "rr" for c in configs):
        parser.error("--evaluate needs an RR config")
    for n in args.ids or [1]:
        record = demo() if args.data is None else load_bidmc_ppg(args.data, n)
        folder = args.out / record.record_id
        pipeline = Pipeline()
        predictions = {}
        for config in configs:
            name = config["id"]
            result = pipeline.run(record, config)
            save(result, folder / name)
            if result.hr is not None:
                values, unit = result.hr.hr_bpm, "bpm"
            else:
                predictions[name] = result.fusion
                values, unit = result.fusion.to_frame().rr_brpm, "brpm"
            median = f"{values.median():.3f}" if values.notna().any() else "NA"
            print(
                record.record_id,
                name,
                "beats",
                len(result.beats.peaks),
                "median",
                median,
                unit,
                "outputs",
                f"{values.count()}/{len(values)}",
            )
        if args.evaluate:
            ref = load_bidmc_reference(args.data, record)
            baseline = None
            for name, prediction in predictions.items():
                start = record.start_s + 64
                frame, metrics = evaluate(prediction, ref, start)
                metrics["reference_sha256"] = ref.sha256
                if baseline is None:
                    baseline, base_name = frame, name
                elif baseline[["start_s", "end_s"]].equals(frame[["start_s", "end_s"]]):
                    metrics["vs_" + base_name] = compare(baseline, frame, start)
                else:
                    metrics["comparison_skipped"] = f"Different window grid from {base_name}"
                frame.to_csv(folder / name / "evaluation.csv", index=False)
                write_json(folder / name / "metrics.json", metrics)
                print(
                    name,
                    "MAE",
                    metrics["mae"],
                    "RMSE",
                    metrics["rmse"],
                    "coverage",
                    metrics["evaluation_coverage"],
                )


if __name__ == "__main__":
    main()
