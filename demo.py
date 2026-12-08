"""Terminal walkthrough of the Day 1 results. Run python run_day1.py first, then: python demo.py
Press Enter to move to the next section."""
import json
import sys

import duckdb
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 90)
con = duckdb.connect("out/logpulse.duckdb", read_only=True)
F = json.load(open("out/findings.json", encoding="utf-8"))
FIND = {f["id"]: f for f in F["findings"]}
AUTO = "--no-pause" in sys.argv


def q(sql):
    print(con.execute(sql).df().to_string(index=False))


def section(title, fid=None):
    if not AUTO:
        input("\n[Enter] ")
    print("\n" + "=" * 90 + f"\n{title}\n" + "=" * 90)
    if fid:
        f = FIND[fid]
        print(f"{f['title']}\n{f['statement']}  {f['evidence'][:3]}\n")


section("1. DATA: 3 runs of loghub OpenStack")
q("""SELECT run, count(*) AS lines, round(date_diff('second', min(ts), max(ts)) / 3600, 1) AS hours,
     (SELECT count(*) FROM vm_lifecycles v WHERE v.run = l.run) AS vms FROM logs l GROUP BY run ORDER BY run""")
print("\nOne parsed row (every row keeps file:line):")
q("SELECT ref, ts, service, level, component, request_id, instance_id, content FROM logs WHERE content = 'Creating image' OR content LIKE '%Creating image' LIMIT 1")

section("2. SERVICES")
q("""SELECT service, count(*) AS lines, round(100 * count(*) / sum(count(*)) OVER (), 1) AS share_pct,
     count(DISTINCT component) AS components, round(100 * avg((request_id IS NOT NULL)::INT), 1) AS request_id_pct,
     round(100 * avg((instance_id IS NOT NULL)::INT), 1) AS instance_id_pct FROM logs GROUP BY 1 ORDER BY 2 DESC""")

section("3. EVENTS: 53 Drain3 templates, levels by run")
q("SELECT template_id, count, services, levels, left(template, 80) AS template FROM templates ORDER BY count DESC LIMIT 8")
print()
q("SELECT level, count(*) FILTER (WHERE run='healthy_A') AS healthy_A, count(*) FILTER (WHERE run='healthy_B') AS healthy_B, "
  "count(*) FILTER (WHERE run='failure_run') AS failure_run FROM logs GROUP BY 1 ORDER BY 2 DESC")

section("4. METRICS parsed out of message text")
q("SELECT run, count(*) AS api_calls, round(median(rt), 3) AS p50_s, round(quantile_cont(rt, 0.99), 3) AS p99_s FROM api_requests GROUP BY 1 ORDER BY 1")
print()
q("SELECT run, count(*) AS snapshots, round(max(ram_pct), 2) AS ram_max_pct, round(max(vcpu_pct), 2) AS vcpu_max_pct FROM host_resources GROUP BY 1 ORDER BY 1")
print()
q("""SELECT run, count(*) AS vms, round(median(claim_to_image), 2) AS claim_s, round(median(image_to_boot), 2) AS boot_s,
     round(max(image_to_boot), 2) AS boot_max_s, round(median(boot_to_ready), 2) AS ready_s FROM vm_lifecycles GROUP BY 1 ORDER BY 1""")

section("5. PATTERN: errors are only in the healthy runs", "F1")
q("SELECT run, level, count(*) AS n FROM logs WHERE level IN ('ERROR','CRITICAL') GROUP BY 1, 2 ORDER BY 1, 2")
section("6. PATTERN: warnings are one housekeeping message", "F2")
section("7. PATTERN: API, RAM and vCPU do not change", "F3")

section("8. THE FAILURE: same events, only the boot phase is slower", "F5")
q("""SELECT left(instance_id, 8) AS vm, strftime(image, '%H:%M:%S') AS creating_image, round(image_to_boot, 1) AS boot_s,
     round(boot_to_ready, 1) AS ready_s, labeled_failure FROM vm_lifecycles WHERE run = 'failure_run' ORDER BY image_to_boot DESC LIMIT 6""")
print("\nRaw evidence for one failed VM (note the 44 s gap between Creating image and VM Started):")
q("SELECT ref, strftime(ts, '%H:%M:%S.%g') AS ts, left(content, 70) AS content FROM logs "
  "WHERE instance_id = 'a445709b-6ad0-40ec-8860-bec60b6ca0c2' AND (content LIKE '%Creating image%' OR content LIKE '%VM Started%' OR content LIKE '%spawned%') ORDER BY ts")

section("9. EARLY WARNING", "F6")
for e in FIND["F6"]["evidence"]:
    ev = F["evidence"][e]
    if "alerts" in ev:
        print(pd.DataFrame(ev["alerts"]).assign(instance_id=lambda d: d.instance_id.str[:8]).to_string(index=False))
    if "bursts" in ev:
        print()
        print(pd.DataFrame(ev["bursts"]).assign(first=lambda d: d["first"].str[:8]).to_string(index=False))

section("10. DETECTORS COMPARED (trained on healthy A, false alarms on unseen healthy B)", "F7")
print(pd.DataFrame(F["detector_board"])[["detector", "tp", "fp", "precision", "recall", "holdout_false_alarms"]].to_string(index=False))

section("11. HDFS AND BGL: deep metrics, spikes, correlations and early warning")
q("""SELECT dataset, level, count(*) AS lines, count(*) FILTER (WHERE alert) AS labelled_alerts,
     CASE WHEN dataset = 'HDFS' THEN 'unlabelled (WARN = serving exception)' ELSE '' END AS note
     FROM more_logs GROUP BY 1, 2 ORDER BY 1, 3 DESC""")
print("\nHidden metrics extracted from BGL & HDFS log messages:")
q("SELECT dataset, metric, count, left(summary, 95) AS summary FROM dataset_metrics")

section("12. ONE UNIFIED MODEL ON OPENSTACK, BGL AND HDFS", "F9")
print("Same multi-signal model across all 3: gated step timing + structural 5-token family novelty + windowed rate spikes.\n")
q("""SELECT dataset, entity, learned_on, scored_on, flagged, caught, false_alarms::INT AS false_alarms,
     holdout_false_alarms::INT AS fa_healthy_B, precision, baseline_severity_precision AS sev_only_prec
     FROM model_board""")
print("\nOpenStack flagged steps (model found Creating image -> VM Started without being told):")
q("SELECT ref, left(entity, 8) AS vm, prev || ' -> ' || template_id AS step, round(gap, 1) AS gap_s FROM model_alerts WHERE dataset = 'OpenStack'")
print("\nBGL top flagged unseen event families:")
q("SELECT level, template_id, count(*) AS n, left(any_value(content), 72) AS example FROM model_alerts WHERE dataset = 'BGL' AND unseen_step GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 6")
print("\nHDFS flagged rare operational anomalies & WARN spike lines:")
q("SELECT level, template_id, count(*) AS n, sum(unseen_step::INT) AS rare_op, sum(rate_spike::INT) AS spike_lines, left(any_value(content), 60) AS example FROM model_alerts WHERE dataset = 'HDFS' GROUP BY 1, 2 ORDER BY 3 DESC")

section("13. ERROR PATTERNS, CORRELATIONS & MULTI-DATASET EARLY WARNING", "F8")
print("Top error/warning template correlations across OpenStack, BGL and HDFS:")
q("""SELECT dataset, template_a || ' <-> ' || template_b AS pair, pearson_r, left(desc_a, 42) AS event_a, left(desc_b, 42) AS event_b
     FROM error_correlations WHERE involves_error_or_warn ORDER BY abs(pearson_r) DESC LIMIT 10""")
print("\nEarly warning burst follow-through on BGL and HDFS:")
q("SELECT dataset, events, followed_count, followed_pct, multi_event_bursts, lead_median_s FROM early_warnings")
print("\nDone. Full report: out/day1_report.html")
