"""Static charts for the slides (matplotlib), built from the saved outputs.

    python plots.py          # needs out/ from run_day1.py

Writes PNGs to out/plots/.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("out")
PLOTS = OUT / "plots"
GRAY, LIGHT, RED, PINK, BLUE, DARK = "#9a9a9a", "#d9d9d9", "#c44e52", "#e8b4b5", "#4c72b0", "#333333"

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})

F = json.loads((OUT / "findings.json").read_text())
EV, FIND = F["evidence"], {f["id"]: f for f in F["findings"]}
L = pd.read_parquet(OUT / "structured/vm_lifecycles.parquet").set_index("instance_id")
LIMIT = EV[FIND["F6"]["evidence"][0]]["limit_s"]
MEDIAN = EV[FIND["F4"]["evidence"][0]]["phase_medians_s"]["image_to_boot"]
FAILED = L[L.labeled_failure]
HEALTHY = L.loc[L.role.isin(["train", "holdout"]), "image_to_boot"].dropna()
RUNS = [("healthy_A", "train", "Healthy A"), ("healthy_B", "holdout", "Healthy B"), ("failure_run", "test", "Failure run")]


def save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / name)
    plt.close(fig)
    print("  ", PLOTS / name)


def failure_run_timeline():
    t = L[L.role == "test"].sort_values("image")
    slow = t.image_to_boot > LIMIT
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.scatter(t.image[~slow], t.image_to_boot[~slow], s=14, color=GRAY, label=f"other VMs ({(~slow).sum()})")
    ax.scatter(FAILED.image, FAILED.image_to_boot, s=48, color=RED, label="labelled failure (4)", zorder=3)
    extra = t[slow & ~t.labeled_failure]
    ax.scatter(extra.image, extra.image_to_boot, s=48, facecolors="none", edgecolors=RED, linewidths=1.6,
               label="slow, not in the label file", zorder=3)
    for inst, r in pd.concat([FAILED, extra]).iterrows():
        ax.annotate(inst[:8], (r.image, r.image_to_boot), xytext=(6, 3), textcoords="offset points", fontsize=9)
    ax.axhline(LIMIT, ls="--", lw=1, color=DARK)
    ax.axhline(MEDIAN, ls=":", lw=1, color=GRAY)
    x0 = t.image.min()
    ax.text(x0, LIMIT + 0.7, f"alert limit {LIMIT:.1f} s", fontsize=9)
    ax.text(x0, MEDIAN - 2.3, f"healthy median {MEDIAN:.1f} s", fontsize=9, color="#666666")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_ylim(0, 50)
    ax.set_xlabel("time of 'Creating image', failure run (14 May 2017)")
    ax.set_ylabel("Creating image to VM Started (s)")
    ax.set_title("Failure run: boot phase duration per VM")
    ax.legend(loc="upper left")
    save(fig, "01_failure_run_boot_phase.png")


def boot_distribution():
    test = L.loc[L.role == "test", "image_to_boot"].dropna()
    bins = np.arange(0, 47, 0.5)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(HEALTHY, bins=bins, color=LIGHT, edgecolor=GRAY, linewidth=0.4, label=f"healthy runs A and B ({len(HEALTHY):,} VMs)")
    ax.hist(test, bins=bins, histtype="step", color=RED, linewidth=1.8, label=f"failure run ({len(test)} VMs)")
    ax.axvline(LIMIT, ls="--", lw=1, color=DARK)
    ax.text(LIMIT + 0.4, 700, f"alert limit {LIMIT:.1f} s", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("Creating image to VM Started (s)")
    ax.set_ylabel("number of VMs (log scale)")
    ax.set_title(f"Boot phase duration: healthy maximum {HEALTHY.max():.1f} s, labelled failures "
                 f"{FAILED.image_to_boot.min():.1f} to {FAILED.image_to_boot.max():.1f} s")
    ax.legend(loc="upper right")
    save(fig, "02_boot_phase_distribution.png")


def detector_comparison():
    b = pd.DataFrame(F["detector_board"])
    b["name"] = b.detector.replace({"Error / warning spikes per minute": "Error and warning spikes",
                                    "LogPulse phase timing (z + practical gate)": "LogPulse: gated phase timing",
                                    "LogPulse missing event watchdog (replay)": "LogPulse: missing event watchdog"})
    colors = [BLUE if d.startswith("LogPulse") else GRAY for d in b.detector]
    y = np.arange(len(b))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
    a1.barh(y, b.tp, color=colors, height=0.6)
    a1.set_xlim(0, 4.7)
    a1.set_xticks(range(5))
    a1.set_xlabel("labelled failures caught (of 4)")
    a2.barh(y, b.holdout_false_alarms, color=colors, height=0.6)
    a2.set_xlim(0, b.holdout_false_alarms.max() * 1.15)
    a2.set_xlabel("false alarms on healthy run B (20.8 h, unseen)")
    for ax, col in [(a1, "tp"), (a2, "holdout_false_alarms")]:
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        for yi, v in zip(y, b[col]):
            ax.text(v + ax.get_xlim()[1] * 0.01, yi, str(v), va="center", fontsize=10)
    a1.set_yticks(y, b.name)
    a1.invert_yaxis()
    fig.suptitle("Detectors trained on healthy A, scored on healthy B and the failure run", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    save(fig, "03_detector_comparison.png")


def errors_and_warnings():
    cnt = EV[FIND["F1"]["evidence"][0]]["counts"]
    ph = EV[FIND["F2"]["evidence"][0]]["per_hour_by_run"]
    names = [n for *_, n in RUNS]
    colors = [GRAY, GRAY, RED]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    v1 = [cnt.get(r, 0) for r, *_ in RUNS]
    a1.bar(names, v1, color=colors, width=0.55)
    a1.set_title("ERROR and CRITICAL lines")
    v2 = [ph.get(r, 0) for r, *_ in RUNS]
    a2.bar(names, v2, color=colors, width=0.55)
    a2.set_title("Warnings per hour (98% one housekeeping template)")
    for ax, vals, fmt in [(a1, v1, "{:.0f}"), (a2, v2, "{:.0f}")]:
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.02, fmt.format(v), ha="center", fontsize=10)
        ax.set_ylim(0, max(vals) * 1.15)
    fig.tight_layout()
    save(fig, "04_errors_and_warnings_by_run.png")


def watchdog_lead():
    f = FAILED.sort_values("image")
    spawn = (f.spawned - f.image).dt.total_seconds()
    y = np.arange(len(f))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.barh(y, f.image_to_boot, color=PINK, height=0.5, label="Creating image to VM Started")
    ax.scatter(spawn, y, marker="|", s=260, color=DARK, linewidths=2, label="nova logs the slow spawn", zorder=3)
    ax.axvline(LIMIT, color=BLUE, lw=2, label=f"watchdog alert at {LIMIT:.1f} s")
    ax.axvline(MEDIAN, color=GRAY, lw=1, ls=":", label=f"healthy median {MEDIAN:.1f} s")
    for yi, boot, sp in zip(y, f.image_to_boot, spawn):
        ax.text(sp + 1.0, yi, f"alert came {boot - LIMIT:.0f} s before the boot ended", va="center", fontsize=9)
    ax.set_yticks(y, [i[:8] for i in f.index])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0, spawn.max() * 1.55)
    ax.set_xlabel("seconds after 'Creating image'")
    ax.set_title("Labelled failures: the watchdog fires before the VM finishes booting")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=9)
    save(fig, "05_watchdog_lead_time.png")


def threshold_sweep():
    grid = np.arange(12.0, 30.01, 0.05)
    caught = [(FAILED.image_to_boot > g).sum() for g in grid]
    flagged = [(HEALTHY > g).sum() for g in grid]
    lo, hi = HEALTHY.max(), FAILED.image_to_boot.min()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"hspace": 0.12})
    a1.step(grid, caught, where="post", color=RED, lw=1.8)
    a1.set_ylim(-0.2, 4.5)
    a1.set_yticks(range(5))
    a1.set_ylabel("failures caught")
    a2.step(grid, flagged, where="post", color=DARK, lw=1.8)
    a2.set_yscale("symlog")
    a2.set_ylabel("healthy VMs flagged")
    a2.set_xlabel("boot limit (s)")
    for ax in (a1, a2):
        ax.axvspan(lo, hi, color=BLUE, alpha=0.1, lw=0)
        ax.axvline(LIMIT, color=BLUE, lw=1.2, ls="--")
    a1.text(LIMIT + 0.2, 0.3, f"limit used: {LIMIT:.1f} s (set on healthy A only)", fontsize=9)
    a1.text(hi + 0.3, 3.45, f"shaded: any limit from {lo:.1f} to {hi:.1f} s\n"
            "catches 4 of 4 with 0 healthy VMs flagged", fontsize=9, va="bottom")
    a1.set_title("Sensitivity of the result to the boot limit")
    save(fig, "06_boot_limit_sensitivity.png")


def bgl_severity():
    p = OUT / "datasets_overview.json"
    if not p.exists():
        print("   skip BGL chart: run run_day1.py first")
        return
    ds = json.loads(p.read_text(encoding="utf-8"))
    bgl = next(d for d in ds["datasets"] if d["dataset"] == "BGL")
    lv = sorted(bgl["alerts_by_level"].items(), key=lambda kv: -kv[1]["lines"])
    names = [k for k, _ in lv]
    alerts = np.array([v["alerts"] for _, v in lv])
    other = np.array([v["lines"] - v["alerts"] for _, v in lv])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(names, other, color=LIGHT, edgecolor=GRAY, linewidth=0.5, width=0.55, label="no alert label")
    ax.bar(names, alerts, bottom=other, color=RED, width=0.55, label="labelled alert")
    for i, (o, a) in enumerate(zip(other, alerts)):
        ax.text(i, o + a + 25, f"{a} of {o + a}", ha="center", fontsize=10)
    ax.set_ylim(0, (other + alerts).max() * 1.12)
    ax.set_ylabel("log lines")
    ax.set_title("BGL sample (2,000 lines): alert label by severity level")
    ax.legend(loc="upper right")
    save(fig, "07_bgl_severity_vs_alerts.png")


def hdfs_serving_exceptions():
    pq = OUT / "structured/more_logs.parquet"
    if not pq.exists():
        print("   skip HDFS chart: run run_day1.py first")
        return
    df = pd.read_parquet(pq)
    h = df[df.dataset == "HDFS"].copy()
    h["hour"] = pd.to_datetime(h["ts"]).dt.floor("h")
    g = h.groupby("hour").agg(
        total=("ref", "size"),
        warns=("level", lambda s: int((s == "WARN").sum())),
        served=("content", lambda s: int(s.str.contains("Served block", regex=False).sum())),
        deletes=("content", lambda s: int(s.str.contains(r"Deleting block|invalidSet", regex=True).sum())),
    )
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True, gridspec_kw={"hspace": 0.16})
    a1.bar(g.index, g["served"], width=0.032, color=LIGHT, edgecolor=GRAY, linewidth=0.4, label="Served block (INFO)")
    a1.bar(g.index, g["warns"], bottom=g["served"], width=0.032, color=RED, label="Serving exception (WARN)")
    a1.set_ylabel("events / hour")
    a1.set_title("HDFS (37.7 h): read-serving exception bursts vs GC deletion waves")
    a1.legend(loc="upper right")
    a2.bar(g.index, g["total"] - g["deletes"], width=0.032, color=LIGHT, edgecolor=GRAY, linewidth=0.4, label="write / other ops")
    a2.bar(g.index, g["deletes"], bottom=g["total"] - g["deletes"], width=0.032, color=BLUE, label="block delete / invalidSet")
    a2.set_ylabel("events / hour")
    a2.set_xlabel("hour (Nov 2008)")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    a2.legend(loc="upper right")
    save(fig, "08_hdfs_exceptions_and_gc_waves.png")


def bgl_model_precision():
    p = OUT / "datasets_overview.json"
    if not p.exists():
        return
    ds = json.loads(p.read_text(encoding="utf-8"))
    bgl_m = next(m for m in ds["model"] if m["dataset"] == "BGL")
    labels = ["Severity alone\n(FATAL/ERROR/SEVERE)", "LogPulseModel\n(unseen 5-token family)"]
    vals = [bgl_m["baseline_severity_precision"], bgl_m["precision"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    bars = ax.bar(labels, vals, color=[GRAY, BLUE], width=0.48)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 0.62)
    ax.set_ylabel("precision on second half (100% recall: 47/47 caught)")
    ax.set_title("BGL second-half precision: severity rule vs LogPulseModel")
    save(fig, "09_bgl_precision_comparison.png")


if __name__ == "__main__":
    print(f"writing charts to {PLOTS}")
    for fn in (failure_run_timeline, boot_distribution, detector_comparison, errors_and_warnings, watchdog_lead,
               threshold_sweep, bgl_severity, hdfs_serving_exceptions, bgl_model_precision):
        fn()
