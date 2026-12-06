#!/usr/bin/env python3
"""
What did the human contribute?

The scorer already folds the human's decisions into Arm C's accuracy,
because in Arm C the human's answer becomes the prediction. This looks
at the escalated cases on their own and asks the three questions the
aggregate figure hides:

  1. Was escalation aimed at the right cases? If the autonomous system
     would have been right anyway, the human's time was wasted.
  2. Did the human beat the autonomous resolution? The orchestrator's
     answer is what Arm B would have recorded, so comparing it with the
     human's answer on the same cases isolates the human's contribution
     from every other difference between the arms.
  3. What did involving a human cost, in waiting and in deliberation?

Usage
-----
    python analyse_escalations.py                 # latest Arm C run
    python analyse_escalations.py --run-id C_dev_r1_20261207T093000
"""

import argparse
import json
import os
import statistics as stats

import pandas as pd
from sqlalchemy import create_engine, text

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_DB = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://homas:homas@localhost:5432/homas")


def pct(n, d):
    return f"{n / d:.0%}" if d else "  -"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--episodes", default="episodes/episodes.jsonl")
    args = ap.parse_args()

    truth, n_decisions = {}, 0
    for line in open(args.episodes, encoding="utf-8"):
        e = json.loads(line)
        if e["split"] != args.split:
            continue
        truth[e["episode_id"]] = e["truth"]
        # Every label an arm is asked for is a decision that could have
        # been escalated; the rate is measured against these.
        n_decisions += len([l for l in e["labels_requested"]
                            if l in ("severity", "resolution_class")])

    engine = create_engine(args.db)
    with engine.connect() as con:
        run_id = args.run_id
        if not run_id:
            run_id = con.execute(text("""
                SELECT run_id FROM runs WHERE arm='C' AND split=:s
                ORDER BY started DESC LIMIT 1"""),
                {"s": args.split}).scalar()
        if not run_id:
            raise SystemExit(f"No Arm C run found for split={args.split}")
        df = pd.read_sql(text("""
            SELECT episode_id, label, agent_answer, orch_answer,
                   human_answer, action, latency_seconds, decision_seconds
            FROM approvals
            WHERE run_id = :r AND status = 'decided'
            ORDER BY created_at"""), con, params={"r": run_id})

    print(f"run {run_id}")
    print(f"{len(df)} escalations of {n_decisions} decisions "
          f"({pct(len(df), n_decisions)} of the workload)\n")

    if df.empty:
        raise SystemExit("No decided escalations to analyse.")

    df["t"] = [truth.get(e, {}).get(l)
               for e, l in zip(df["episode_id"], df["label"])]
    df = df[df["t"].notna()].copy()
    for who in ("agent", "orch", "human"):
        df[f"{who}_ok"] = df[f"{who}_answer"] == df["t"]

    for label, g in list(df.groupby("label")) + [("ALL LABELS", df)]:
        n = len(g)
        print(f"=== {label}   n={n} escalated ===")
        print(f"  functional agent   {pct(g['agent_ok'].sum(), n):>5}   "
              f"what the specialist said")
        print(f"  orchestrator       {pct(g['orch_ok'].sum(), n):>5}   "
              f"what Arm B would have recorded")
        print(f"  human              {pct(g['human_ok'].sum(), n):>5}   "
              f"what Arm C recorded")

        gain = g["human_ok"].sum() - g["orch_ok"].sum()
        print(f"\n  human vs autonomous: {gain:+d} of {n} cases")

        # Escalation precision: of the cases referred upward, how many
        # would the autonomous system have got wrong? A low figure means
        # the trigger is spending human attention on cases that did not
        # need it.
        would_fail = n - g["orch_ok"].sum()
        print(f"  escalation precision: {pct(would_fail, n)} of escalated "
              f"cases would have been wrong without the human")

        acts = g["action"].value_counts().to_dict()
        print(f"\n  decisions: " + ", ".join(
            f"{k.replace('accepted_', 'sided with ').replace('_', ' ')} {v}"
            for k, v in acts.items()))
        unmodified = sum(v for k, v in acts.items() if k.startswith("accepted"))
        print(f"  acceptance rate: {pct(unmodified, n)} accepted one of the "
              f"two judgements unmodified")

        lat = [x for x in g["latency_seconds"] if x is not None]
        dec = [x for x in g["decision_seconds"] if x is not None]
        if lat:
            print(f"\n  blocked:   median {stats.median(lat):>6.0f}s   "
                  f"total {sum(lat) / 60:.1f} min")
        if dec:
            print(f"  deciding:  median {stats.median(dec):>6.0f}s   "
                  f"total {sum(dec) / 60:.1f} min")
        print()

    if "no_human_available" in set(df["action"]):
        n_auto = (df["action"] == "no_human_available").sum()
        print(f"!! {n_auto} escalations were resolved without a human "
              f"(no terminal attached).\n   Exclude them or re-run; they "
              f"are not human decisions.\n")

    print("=" * 68)
    print("Reading this: the orchestrator row is the counterfactual. It is\n"
          "what Arm B recorded on these same cases, so the difference\n"
          "between it and the human row is the human's contribution with\n"
          "everything else held constant. Escalation precision says whether\n"
          "the trigger is aiming at cases that needed attention.")


if __name__ == "__main__":
    main()