"""Optional comparison with local teaching archives. Run as python -m tools.verify_legacy."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ppg import Pipeline
from ppg.core.artifacts import write_json
from ppg.data.bidmc import load_bidmc_ppg, load_bidmc_reference
from ppg.evaluation.heart import evaluate_ecg
from ppg.evaluation.respiration import evaluate


def same(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=True, err_msg=label)


def heart(root):
    folder = root / "outputs"
    signals = root / "data/raw"
    record = load_bidmc_ppg(signals, 1)
    result = Pipeline().run(record, "HR")
    beats = result.beats
    old = np.load(folder / "lesson07/quality_results.npz")
    for key, arr in {
        "flat_mid_amps": beats.midpoints,
        "flat_excluded": beats.excluded,
        "no_signal_100": ~beats.signal.valid,
        "flat_hr_source_hold": result.hr.held_bpm,
        "flat_hr_gated": result.hr.hr_bpm,
        "grid_time": result.hr.time_s,
    }.items():
        same(arr, old[key], key)
    same(
        beats.signal.values,
        np.load(folder / "lesson02/preprocessed_bidmc01.npz")["filtered"],
        "filtered",
    )
    ecg = pd.read_csv(signals / "bidmc_01_Signals.csv", skipinitialspace=True)["II"].to_numpy()
    history = np.load(folder / "lesson11/evaluation_results.npz")
    metrics = json.loads((folder / "lesson11/lesson11_summary.json").read_text(encoding="utf8"))
    rows = []
    for item in metrics["results"]:
        key = item["variant"]
        res = evaluate_ecg(
            beats,
            ecg,
            paper_quality=key.startswith("paper_"),
            variable_lag=key.endswith("_variable"),
        )
        for name in (
            "ppg_inclusion",
            "reference_inclusion",
            "hr_selected",
            "hr_grid_time",
            "held_ppg_hr",
            "held_reference_hr",
        ):
            same(res[name], history[key + "_" + name], key + " " + name)
        for name in (
            "n_ref",
            "n_ppg",
            "source_n_correct",
            "f1_percent",
            "mae_bpm",
            "mape_percent",
            "hr_selected_count",
        ):
            same(res["metrics"][name], item[name], name)
        rows.append(key)
    print("HR verified", len(beats.midpoints), len(result.hr), rows, flush=True)
    return {"midpoints": len(beats.midpoints), "samples": len(result.hr), "variants": rows}


def respiration(root, ids):
    saved = root / "实验结果/03_FFT频谱融合/比较/round2_20261211_v1"
    records = []
    table = pd.read_csv(root / "算法方案/02_IMS三调制_改进/历史成绩/per_record_metrics.csv")
    frozen = (
        table[(table.scope == "available") & (table.comparison == "own")]
        .rename(columns={"n": "observations", "output_coverage": "actual_output_coverage"})
        .set_index(["record", "variant"])
    )
    with ZipFile(root / "历史归档/整理前复现快照_20261210.zip") as archive:
        for index in ids:
            record = load_bidmc_ppg(root / "data/raw", index)
            pipeline = Pipeline()
            prefix = f"outputs/improvements/{record.record_id}/"
            for profile in [
                "B",
                "F",
                "R",
                "FR",
                "C",
                "FC",
                "RC",
                "FRC",
                "S0",
                "SP",
                "SE",
                "SA",
                "SI",
                "ST",
                "SJ",
                "SQ",
            ]:
                out = pipeline.run(record, profile)
                ref = load_bidmc_reference(root / "data/raw", record)
                frame, metrics = evaluate(out.fusion, ref)
                if profile.startswith("S"):
                    folder = saved / profile / record.record_id
                    scores = json.loads(
                        (folder / "evaluation/metrics.json").read_text(encoding="utf8")
                    )
                    old = pd.read_csv(folder / "evaluation/reference_comparison.csv")
                    np.testing.assert_array_equal(frame.rejection_reason, old.rejection_reason)
                    if profile == "S0":
                        spectra = np.load(folder / "estimation/spectra.npz")
                        specs = [s for w in out.estimation.windows for s in w.spectra.values()]
                        same(
                            np.stack([s.power for s in specs]).reshape(spectra["power"].shape),
                            spectra["power"],
                            "FFT",
                        )
                        q = pd.read_csv(folder / "estimation/quality.csv")
                        for name in [
                            "prominence",
                            "concentration",
                            "autocorrelation",
                            "interval",
                            "temporal",
                            "jitter",
                        ]:
                            same([s.quality[name] for s in specs], q[name], name)
                else:
                    scores = frozen.loc[(index, profile)]
                    old = pd.read_csv(archive.open(prefix + profile + "_windows.csv")).rename(
                        columns={"SmartFusion": "rr_brpm"}
                    )
                    if "C" not in profile:
                        same(
                            out.beats.pairs,
                            pd.read_csv(archive.open(prefix + profile + "_beats.csv")).values,
                            "pairs",
                        )
                for name in [
                    "start_s",
                    "end_s",
                    "RIAV",
                    "RIIV",
                    "RIFV",
                    "sd_brpm",
                    "artifact",
                    "rr_brpm",
                    "reference_brpm",
                ]:
                    same(frame[name], old[name], f"{record.record_id} {profile} {name}")
                for field in (
                    "observations",
                    "mae",
                    "rmse",
                    "evaluation_coverage",
                    "actual_output_coverage",
                ):
                    same(metrics[field], scores[field], f"{index} {profile} {field}")
                records.append(dict(profile=profile, windows=len(frame), **metrics))
            print(record.record_id, "verified", len(frame), "x 16", flush=True)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hr-root", type=Path)
    p.add_argument("--rr-root", type=Path)
    p.add_argument(
        "--ids", nargs="+", type=int, default=[1, 15, 19, 21, 25, 32, 2, 7, 13, 20, 39, 41]
    )
    p.add_argument("--out", type=Path, default=Path("outputs/legacy.json"))
    args = p.parse_args()
    if not (args.hr_root or args.rr_root):
        p.error("Provide a local archive root")
    report = {}
    if args.hr_root:
        report["hr"] = heart(args.hr_root)
    if args.rr_root:
        report["rr"] = respiration(args.rr_root, args.ids)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
