"""Draw the two architecture diagrams used in the report (matplotlib only).

    python -m src.make_diagrams   ->  docs/architecture_training.png, docs/architecture_serving.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import config as C

COLORS = {"data": "#dbeafe", "train": "#dcfce7", "artifact": "#fef9c3", "serve": "#fee2e2", "ops": "#ede9fe"}


def _canvas(title, figsize=(11, 4.6)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold")
    return fig, ax


def _box(ax, x, y, w, h, text, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=COLORS[kind], ec="#334155", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)
    return (x, y, w, h)


def _arrow(ax, a, b, label=None, side=("r", "l")):
    def pt(box, s):
        x, y, w, h = box
        return {"r": (x + w, y + h / 2), "l": (x, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}[s]

    p, q = pt(a, side[0]), pt(b, side[1])
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1, color="#334155"))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 1.5, label, ha="center", fontsize=7, color="#475569")


def training():
    fig, ax = _canvas("Training / evaluation pipeline (offline)")
    raw = _box(ax, 1, 32, 14, 12, "creditcard.csv\n284,807 rows\n(0.17% fraud)", "data")
    cln = _box(ax, 19, 32, 15, 12, "Clean\n- drop exact dups\n- sort by Time\n- hour_of_day", "data")
    spl = _box(ax, 38, 32, 17, 12, "TEMPORAL SPLIT\ntrain 70% | val 15%\n| test 15%\n(no shuffling)", "data")
    aud = _box(ax, 59, 32, 18, 12, "Leakage audit\n- time order\n- id/dup overlap\n- 1-feature AUC", "data")
    pre = _box(ax, 38, 14, 17, 12, "Preprocessor\nFeatureBuilder, clip,\nimpute, scale\nFIT ON TRAIN ONLY", "train")
    mod = _box(ax, 59, 14, 18, 12, "Models\nDummy | LogReg(bal.)\nLightGBM + class\nweights, early stop", "train")
    thr = _box(ax, 80, 14, 17, 12, "Threshold\nmin expected cost\n(VALIDATION only)", "train")
    tst = _box(ax, 80, 32, 17, 12, "evaluate.py\nTEST scored once\nPR-AUC, F1, cost", "train")
    art = _box(ax, 38, 1, 59, 8, "artifacts/: preprocessor.joblib | model_lgbm.joblib | baseline_logreg.joblib | metadata.json | reference_stats.json", "artifact")
    _arrow(ax, raw, cln); _arrow(ax, cln, spl); _arrow(ax, spl, aud)
    _arrow(ax, spl, pre, "train", ("b", "t"))
    _arrow(ax, pre, mod); _arrow(ax, mod, thr)
    _arrow(ax, thr, tst, None, ("t", "b"))
    _arrow(ax, mod, art, None, ("b", "t"))
    fig.tight_layout()
    C.ROOT.joinpath("docs").mkdir(exist_ok=True)
    fig.savefig(C.ROOT / "docs" / "architecture_training.png", dpi=170)
    plt.close(fig)


def serving():
    fig, ax = _canvas("Serving and monitoring architecture (online + batch)")
    cli = _box(ax, 1, 33, 14, 10, "Client\n(POST /predict JSON)", "serve")
    api = _box(ax, 20, 33, 22, 10, "FastAPI  serving/app.py\n/health  /predict  /stats\nPydantic validation (422)", "serve")
    bat = _box(ax, 1, 10, 14, 10, "Batch CLI\npredict_batch.py\nCSV in -> CSV out", "serve")
    scr = _box(ax, 47, 20, 24, 14, "Scorer (shared core)\nvalidate -> preprocess\n-> LightGBM\nfallback chain:\nLogReg -> prior", "serve")
    art = _box(ax, 76, 33, 22, 10, "artifacts/\njoblib + metadata.json\n(decoupled from code)", "artifact")
    log = _box(ax, 47, 2, 24, 11, "logs/api.log, batch.log\n/stats: p50/p95/p99,\nfallback rate, 422 rate", "ops")
    mon = _box(ax, 76, 2, 22, 11, "src/monitor.py\nPSI / KS / null-rate vs\ntraining reference\n-> alert / retrain", "ops")
    _arrow(ax, cli, api, "JSON")
    _arrow(ax, api, scr, None, ("r", "t"))
    _arrow(ax, bat, scr, None, ("r", "l"))
    _arrow(ax, art, scr, "load at start", ("b", "r"))
    _arrow(ax, scr, log, None, ("b", "t"))
    _arrow(ax, log, mon)
    fig.tight_layout()
    C.ROOT.joinpath("docs").mkdir(exist_ok=True)
    fig.savefig(C.ROOT / "docs" / "architecture_serving.png", dpi=170)
    plt.close(fig)


def main():
    training()
    serving()
    print("wrote docs/architecture_training.png and docs/architecture_serving.png")


if __name__ == "__main__":
    main()
