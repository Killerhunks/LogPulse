"""LogPulse Day 1: one command builds everything.

    python run_day1.py --open     # parse, detect, write out/day1_report.html and the DuckDB store, open the report
    python run_day1.py --no-llm   # skip the optional Gemini summary
"""
import argparse
import time
import webbrowser
from pathlib import Path

from logpulse.agent import LogAnalysisAgent
from logpulse.report import build_report

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/openstack")
    ap.add_argument("--out", default="out")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--open", action="store_true", help="open the report in the browser when done")
    a = ap.parse_args()

    t0 = time.time()
    print("LogPulse Day 1 (OpenStack + BGL + HDFS)\n")
    agent = LogAnalysisAgent(a.raw, a.out, use_llm=not a.no_llm).run()
    multi = agent.state["multi"]
    profiles, stored, board = multi["profiles"], agent.state.get("more_stored", 0), multi["board"]
    for p in profiles:
        extra = f", {p['alerts']} labelled alerts" if "alerts" in p else f", {p['spikes']['elevated_spike_count']} WARN spike hrs"
        print(f"[+ ] {p['dataset'] + ' deep':<26} {p['parsed']:,}/{p['lines']:,} lines parsed, {p['templates']} templates{extra}")
    print("\nOne unified model across all three (timing gate + structural family novelty + rate spikes):")
    for b in board:
        fa = "" if b["false_alarms"] is None else f", {b['false_alarms']} false alarms"
        prec = "" if not b.get("precision") else f" (precision {b['precision']:.2f})"
        print(f"  {b['dataset']:<10} per {b['entity']:<16} {b['flagged']:>4} flagged, caught {b['caught']}{fa}{prec}")
    report = build_report(agent, Path(a.out) / "day1_report.html", profiles=profiles, model_board=board)
    print(f"\nreport  -> {report}")
    print(f"duckdb  -> {Path(a.out) / 'logpulse.duckdb'}  (OpenStack + more_logs ({stored:,} HDFS & BGL) + correlations/early_warnings/metrics)")
    print(f"done in {time.time() - t0:.1f} s")
    if a.open:
        webbrowser.open(Path(report).resolve().as_uri())
