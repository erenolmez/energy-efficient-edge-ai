"""Explainer figures from ALREADY SAVED cluster-router results (9-model bank, PC cost model, nothing re-run here).

fig4: cluster size K vs predicted saving (calibration lock) and locked test saving (follow-up, seen before), fallback marked.
fig5: perfect-membership oracle vs predicted-membership router, per clustering.
Accuracy-style numbers only (gap pp, saving %, fallback). No AUROC / Brier.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "cluster_routers"
FIG = ROOT / "explainer" / "figs"
FIG.mkdir(parents=True, exist_ok=True)

SETS = {
    "v2": ROOT / "v2/routers/test/test_rows.json",
    "err": ROOT / "error_clusters/routers/test/test_rows.json",
    "met": ROOT / "metric_embedding/routers/test/test_rows.json",
}
KTXT = {"semantic3": 3, "semantic7": 7, "superclass20": 20}


def kof(head):
    if head.startswith("M-"):
        return None
    h = head.split("-", 1)[1] if "-" in head else head
    if h.endswith("pattern"):
        return None
    m = re.search(r"(\d+)$", h)
    for k, v in KTXT.items():
        if h == k:
            return v
    return int(m.group(1)) if m else None


def load_rows(router="r8w2", batch=1, obj="latency"):
    out = []
    for tag, p in SETS.items():
        for r in json.loads(p.read_text()):
            if r["router"] == router and r["batch"] == batch and r["objective"] == obj and r["arm"] == "locked" and r["head"].startswith(("A-", "M-")):
                out.append(dict(r, src=tag))
    return out


def fig4():
    rows = load_rows()
    rows.sort(key=lambda r: (r["src"], r["head"]))
    n = len(rows)
    fig, ax = plt.subplots(figsize=(13, 5.6))
    x = np.arange(n)
    cal = [0 if r["fallback"] else r["cal_saving_pct"] for r in rows]
    tst = [0 if r["fallback"] else r["saving_pct"] for r in rows]
    cs = {"v2": "#4C78A8", "err": "#E45756", "met": "#72B7B2"}
    ax.bar(x - 0.2, cal, 0.4, color=[cs[r["src"]] for r in rows], label="calibration lock (2k)")
    ax.bar(x + 0.2, tst, 0.4, color=[cs[r["src"]] for r in rows], alpha=0.45, hatch="//", edgecolor="k", linewidth=0.3,
           label="locked test follow-up (10k, seen before)")
    for i, r in enumerate(rows):
        if r["fallback"]:
            ax.text(i, 0.8, "fallback", rotation=90, ha="center", va="bottom", fontsize=7)
        else:
            ax.text(i - 0.2, cal[i] + 0.6, "%+.1f" % r["cal_gap_pp"], ha="center", fontsize=6.5, rotation=90)
            ax.text(i + 0.2, max(tst[i], 0) + 0.6, "%+.1f" % r["gap_pp"], ha="center", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\nK=%s" % (r["head"].replace("A-", "").replace("M-", "metric "), kof(r["head"]) or "-") for r in rows],
                       rotation=90, fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(top=max(max(cal), max(tst)) * 1.15 + 3)
    ax.set_ylabel("predicted latency saving vs fixed ResNet101 (%)")
    ax.set_title("Cluster routers already evaluated (9-model bank, PC cost model, B1 latency, ResNet8x2 membership head)\n"
                 "numbers above bars = accuracy gap to R101 in pp; blue = semantic/visual, red = error-pattern, teal = metric-embedding")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_cluster_size_saving_fallback.png", dpi=150)
    plt.close(fig)
    return rows


def fig5():
    o = json.loads((ROOT / "v2/oracle.json").read_text())["calibration"]["rows"]
    best = {}
    for r in o:
        if r["objective"] != "latency" or r["kind"] != "per-image" or r["gap_pp"] < -1 - 1e-9:
            continue
        s = r["saving"]["1"]
        if r["grouping"] not in best or s > best[r["grouping"]][0]:
            best[r["grouping"]] = (s, r["gap_pp"], r["delta"])
    e = json.loads((ROOT / "error_clusters/oracle.json").read_text())["banks"]["9"]["merged"]
    for r in e:
        if r["objective"] != "latency" or r["kind"] != "per-image" or r["gap_pp"] < -1 - 1e-9:
            continue
        g = "err-" + r["grouping"]
        s = r["saving"]["1"]
        if g not in best or s > best[g][0]:
            best[g] = (s, r["gap_pp"], r["delta"])
    act = {}
    for r in load_rows():
        g = r["head"].replace("A-", "")
        act[g] = (0 if r["fallback"] else r["cal_saving_pct"], r["fallback"], r["cal_gap_pp"])
    names = [g for g in best if g in act]
    names.sort(key=lambda g: -best[g][0])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(names))
    ax.bar(x - 0.2, [best[g][0] for g in names], 0.4, color="#54A24B", label="oracle: true membership, no router cost")
    ax.bar(x + 0.2, [act[g][0] for g in names], 0.4, color="#F58518", label="actual: predicted membership (ResNet8x2 head), router cost charged")
    for i, g in enumerate(names):
        if act[g][1]:
            ax.text(i + 0.2, 0.8, "fallback", rotation=90, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("predicted B1 latency saving (%), calibration 2k")
    ax.set_title("Oracle ceiling vs actual cluster router (best policy within 1 pp of R101 on calibration; 9-model bank, PC costs)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_oracle_vs_actual.png", dpi=150)
    plt.close(fig)
    return {g: dict(oracle_saving=best[g][0], oracle_gap=best[g][1], actual_saving=act[g][0], fallback=act[g][1]) for g in names}


if __name__ == "__main__":
    r = fig4()
    f5 = fig5()
    (ROOT / "explainer").mkdir(exist_ok=True)
    (ROOT / "explainer" / "existing_results_fig45.json").write_text(json.dumps(
        dict(fig4=[{k: x[k] for k in ("src", "head", "fallback", "cal_saving_pct", "cal_gap_pp", "saving_pct", "gap_pp")} for x in r], fig5=f5), indent=1))
    print(len(r), list(f5)[:30])
