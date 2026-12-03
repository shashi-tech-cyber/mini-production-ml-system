"""Phase 4: drift monitoring (PSI + KS + missing-rate) and a retraining decision rule.

Library use (called by train.py / the demo):
    build_reference(train_raw, val_scores)  -> writes artifacts/reference_stats.json
                                               and artifacts/reference_sample.csv.gz
    compute_drift(new_raw, ref, ref_sample, new_scores) -> DataFrame, one row per feature

CLI:
    python -m src.monitor --demo                    # simulated drift scenarios on the test split
    python -m src.monitor --input new_batch.csv     # drift report for a real batch
"""
import argparse
import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import config as C

log = logging.getLogger("monitor")
SEVERITY = {"OK": 0, "WARN": 1, "ALERT": 2}


# ------------------------------------------------------------ primitives ---
def _edges(x: np.ndarray) -> np.ndarray:
    """Inner decile edges of the reference distribution (ties collapsed)."""
    x = x[~np.isnan(x)]
    qs = np.quantile(x, np.linspace(0.0, 1.0, C.N_BINS + 1))
    return np.unique(qs)[1:-1]


def _bin_fractions(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    x = x[~np.isnan(x)]
    counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
    return counts / max(counts.sum(), 1)


def psi(expected, actual, eps: float = 1e-4) -> float:
    """Population Stability Index between two binned distributions."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def _status(psi_v, ks_stat, ks_p, miss_delta) -> str:
    sev = 0
    sev = max(sev, 2 if psi_v >= C.PSI_ALERT else 1 if psi_v >= C.PSI_WARN else 0)
    if ks_p < 0.01:  # D alone is noisy on tiny batches; require significance too
        sev = max(sev, 2 if ks_stat >= C.KS_ALERT else 1 if ks_stat >= C.KS_WARN else 0)
    sev = max(sev, 2 if miss_delta >= C.MISSING_ALERT else 1 if miss_delta >= C.MISSING_WARN else 0)
    return {v: k for k, v in SEVERITY.items()}[sev]


# ------------------------------------------------------------- reference ---
def build_reference(train_raw: pd.DataFrame, val_scores) -> dict:
    """Snapshot of the TRAINING distribution (features) and VALIDATION scores."""
    ref = {"n_bins": C.N_BINS, "features": {}, "score": {}}
    for c in C.RAW_INPUT_COLS:
        x = pd.to_numeric(train_raw[c], errors="coerce").to_numpy(float)
        edges = _edges(x)
        ref["features"][c] = {
            "edges": edges.tolist(),
            "expected": _bin_fractions(x, edges).tolist(),
            "mean": float(np.nanmean(x)),
            "std": float(np.nanstd(x)),
            "missing_rate": float(np.isnan(x).mean()),
        }
    s = np.asarray(val_scores, dtype=float)
    edges = _edges(s)
    rng = np.random.default_rng(C.SEED)
    ref["score"] = {
        "edges": edges.tolist(),
        "expected": _bin_fractions(s, edges).tolist(),
        "sample": rng.choice(s, size=min(5000, len(s)), replace=False).tolist(),
    }
    C.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (C.ARTIFACT_DIR / "reference_stats.json").write_text(json.dumps(ref))
    train_raw[C.RAW_INPUT_COLS].sample(n=min(10000, len(train_raw)), random_state=C.SEED).to_csv(
        C.ARTIFACT_DIR / "reference_sample.csv.gz", index=False
    )
    return ref


def load_reference():
    ref = json.loads((C.ARTIFACT_DIR / "reference_stats.json").read_text())
    sample = pd.read_csv(C.ARTIFACT_DIR / "reference_sample.csv.gz")
    return ref, sample


# ----------------------------------------------------------------- drift ---
def _row(name, x, edges, expected, ref_sample, ref_missing):
    frac = _bin_fractions(x, np.asarray(edges))
    p = psi(expected, frac)
    xs = x[~np.isnan(x)]
    if len(xs) and len(ref_sample):
        ks = ks_2samp(ref_sample, xs)
        d, pv = float(ks.statistic), float(ks.pvalue)
    else:
        d, pv = 0.0, 1.0
    miss = float(np.isnan(x).mean())
    return {
        "feature": name,
        "psi": p,
        "ks_stat": d,
        "ks_p": pv,
        "missing_rate": miss,
        "ref_missing_rate": ref_missing,
        "status": _status(p, d, pv, miss - ref_missing),
    }


def compute_drift(new_raw: pd.DataFrame, ref: dict, ref_sample: pd.DataFrame, new_scores=None) -> pd.DataFrame:
    rows = []
    for c in C.RAW_INPUT_COLS:
        x = pd.to_numeric(new_raw[c], errors="coerce").to_numpy(float)
        x[~np.isfinite(x)] = np.nan
        r = ref["features"][c]
        rows.append(_row(c, x, r["edges"], r["expected"], ref_sample[c].dropna().to_numpy(float), r["missing_rate"]))
    if new_scores is not None:
        r = ref["score"]
        rows.append(_row("model_score", np.asarray(new_scores, dtype=float), r["edges"], r["expected"], np.asarray(r["sample"]), 0.0))
    return pd.DataFrame(rows)


def decide_action(report: pd.DataFrame) -> str:
    """Retraining policy. Thresholds are documented in the report (Section 5)."""
    # Score drift is the retrain trigger: input features of this dataset (PCA components) drift
    # naturally over the day while the model's output stays stable, so feature alerts alone only
    # open an investigation. Labelled-performance decay (not available here) would also trigger.
    n_alert = int((report["status"] == "ALERT").sum())
    score_alert = bool(((report["feature"] == "model_score") & (report["status"] == "ALERT")).any())
    if score_alert:
        return "TRIGGER_RETRAIN"
    if n_alert >= 1 or (report["status"] == "WARN").sum() >= 3:
        return "INVESTIGATE"
    return "OK"


def summarise(report: pd.DataFrame, baseline: pd.DataFrame = None) -> dict:
    """Summary of one drift report. With a baseline (the clean batch), features are ranked by how much
    their PSI rose versus that baseline, so injected faults stand out from natural drift."""
    feats = report[report["feature"] != "model_score"].copy()
    if baseline is not None:
        base_psi = baseline.set_index("feature")["psi"]
        feats["psi_delta"] = feats["psi"] - feats["feature"].map(base_psi)
    else:
        feats["psi_delta"] = feats["psi"]
    feats = feats.sort_values("psi_delta", ascending=False)
    nulls = feats[(feats["missing_rate"] - feats["ref_missing_rate"]) >= C.MISSING_WARN]
    score = report[report["feature"] == "model_score"]
    return {
        "action": decide_action(report),
        "n_alert": int((report["status"] == "ALERT").sum()),
        "n_warn": int((report["status"] == "WARN").sum()),
        "n_ok": int((report["status"] == "OK").sum()),
        "score_psi": float(score["psi"].iloc[0]) if len(score) else None,
        "top_features": [
            {"feature": r.feature, "psi": round(float(r.psi), 4), "psi_delta": round(float(r.psi_delta), 4), "status": r.status}
            for r in feats.head(3).itertuples()
        ],
        "null_rate_increase": [{"feature": r.feature, "missing_rate": round(float(r.missing_rate), 3)} for r in nulls.itertuples()],
    }


# ------------------------------------------------------------------ demo ---
def _scenarios(test: pd.DataFrame) -> dict:
    rng = np.random.default_rng(C.SEED)
    out = {"no_injected_shift (held-out test)": test.copy()}

    d = test.copy()
    d["Amount"] = d["Amount"] * 3.0
    out["amount_x3 (inflation / new merchant mix)"] = d

    d = test.copy()
    for c in ("V14", "V17"):
        d[c] = d[c] - 2.0 * d[c].std()
    out["V14,V17 shifted -2 std (upstream feature change)"] = d

    d = test.copy()
    d.loc[rng.random(len(d)) < 0.40, "V3"] = np.nan
    out["V3 40% null (broken upstream join)"] = d

    d = test.copy()
    d["hour_of_day"] = (d["hour_of_day"] + 12) % 24
    out["hour_of_day shifted +12h (timezone bug)"] = d
    return out


def run_demo():
    from serving.inference import Scorer  # local import: keeps src/ free of a hard serving dependency

    ref, ref_sample = load_reference()
    scorer = Scorer(n_jobs=-1)
    test = pd.read_csv(C.PROC_DIR / "test.csv")
    results, frames, baseline = {}, [], None
    for name, df in _scenarios(test).items():
        scores = scorer.score_dataframe(df)["fraud_probability"].to_numpy()
        rep = compute_drift(df, ref, ref_sample, scores)
        if baseline is None:  # first scenario = clean held-out batch = "natural drift" baseline
            baseline = rep
        rep.insert(0, "scenario", name)
        frames.append(rep)
        results[name] = summarise(rep, baseline=None if len(frames) == 1 else baseline)
        s = results[name]
        log.info("%-55s -> %s (alerts=%d warns=%d score_psi=%.3f) top=%s nulls=%s", name, s["action"], s["n_alert"], s["n_warn"], s["score_psi"],
                 [(t["feature"], t["psi_delta"]) for t in s["top_features"]], [t["feature"] for t in s["null_rate_increase"]])
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(C.OUTPUT_DIR / "drift_report.csv", index=False)
    (C.OUTPUT_DIR / "drift_report.json").write_text(json.dumps(results, indent=2))
    log.info("Wrote outputs/drift_report.csv and outputs/drift_report.json")


def run_batch(path):
    from serving.inference import Scorer

    ref, ref_sample = load_reference()
    df = pd.read_csv(path)
    scores = Scorer(n_jobs=-1).score_dataframe(df)["fraud_probability"].to_numpy()
    rep = compute_drift(df, ref, ref_sample, scores)
    print(rep.sort_values("psi", ascending=False).head(10).to_string(index=False))
    print("ACTION:", decide_action(rep))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="run simulated drift scenarios on the test split")
    ap.add_argument("--input", help="CSV of a recent scoring batch (same columns as the API contract)")
    args = ap.parse_args()
    if args.demo:
        run_demo()
    elif args.input:
        run_batch(args.input)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
    