"""Ask the structured log store questions in SQL (DuckDB). Handy for live demos.

    python query.py                         # runs the demo queries below
    python query.py "SELECT level, count(*) FROM logs GROUP BY 1"

Tables: logs, vm_lifecycles, api_requests, host_resources, minute_metrics, templates (OpenStack, from run_day1.py)
and more_logs (HDFS and BGL samples). All are built by run_day1.py.
"""
import sys

import duckdb

DEMO = {
    "Lines per run and service":
        "SELECT run, service, count(*) AS lines FROM logs GROUP BY 1, 2 ORDER BY 1, 2",
    "Where do ERROR lines live?":
        "SELECT run, level, count(*) AS n FROM logs WHERE level IN ('ERROR','CRITICAL') GROUP BY 1, 2 ORDER BY 1",
    "Slowest boot phases in the failure run":
        "SELECT instance_id, image AS creating_image, image_to_boot AS boot_s, labeled_failure "
        "FROM vm_lifecycles WHERE run = 'failure_run' ORDER BY image_to_boot DESC LIMIT 6",
    "Raw evidence for one failed VM":
        "SELECT ref, ts, service, content FROM logs WHERE instance_id = 'a445709b-6ad0-40ec-8860-bec60b6ca0c2' ORDER BY ts LIMIT 12",
    "Three datasets side by side":
        "SELECT 'OpenStack' AS dataset, count(*) AS lines, count(DISTINCT template_id) AS templates, "
        "count(DISTINCT service) AS services FROM logs "
        "UNION ALL SELECT dataset, count(*), count(DISTINCT template_id), count(DISTINCT service) FROM more_logs GROUP BY dataset "
        "ORDER BY lines DESC",
    "BGL: does severity match the alert label?":
        "SELECT level, count(*) AS lines, count(*) FILTER (WHERE alert) AS alert_lines FROM more_logs "
        "WHERE dataset = 'BGL' GROUP BY level ORDER BY lines DESC",
    "HDFS: what are the warnings?":
        "SELECT template_id, count(*) AS n, any_value(template) AS template FROM more_logs "
        "WHERE dataset = 'HDFS' AND level = 'WARN' GROUP BY template_id ORDER BY n DESC",
    "Top error & warning correlations across all 3 datasets":
        "SELECT dataset, template_a, template_b, pearson_r, involves_error_or_warn, left(desc_a, 45) AS event_a, left(desc_b, 45) AS event_b "
        "FROM error_correlations ORDER BY involves_error_or_warn DESC, abs(pearson_r) DESC LIMIT 12",
    "Sequential error cascades across all 3 datasets":
        "SELECT dataset, from_template || ' -> ' || to_template AS cascade, occurrences, same_group_count, median_gap_s, sample_ref "
        "FROM error_cascades ORDER BY occurrences DESC LIMIT 10",
    "Early warning burst follow-through (BGL & HDFS)":
        "SELECT dataset, events, followed_count, followed_pct, multi_event_bursts, lead_median_s FROM early_warnings",
    "Unified model scoreboard (OpenStack, BGL, HDFS)":
        "SELECT dataset, entity, flagged, caught, precision, baseline_severity_precision, signal_driver FROM model_board",
}

if __name__ == "__main__":
    con = duckdb.connect("out/logpulse.duckdb", read_only=True)
    queries = {"your query": sys.argv[1]} if len(sys.argv) > 1 else DEMO
    for title, q in queries.items():
        print(f"\n== {title}\n{q}\n")
        try:
            print(con.execute(q).df().to_string(index=False, max_colwidth=110))
        except duckdb.Error as e:
            hint = " (run python run_day1.py first)" if "more_logs" in str(e) else ""
            print(f"query failed: {e}{hint}")
