#!/usr/bin/env python3
"""
Did the orchestrator's override help or hurt?

In Arm B, when an orchestrator disagrees with its functional agent the
orchestrator's correction becomes the answer. Whether that was the right
call is not visible in the scores, because only the final answer is
recorded there. This recovers the agent's original judgement from the
call log and scores both against the truth.

The answer is a design input for Arm C. If the orchestrator's
corrections are usually better, an escalated case should show the human
the correction. If the agent was usually right, hierarchical override is
itself a source of error - which is a finding worth reporting - and the
human should see both judgements and arbitrate.

Usage
-----
    python analyse_override.py                # latest Arm B dev run
    python analyse_override.py --split held_out
"""

import argparse
import json
import os
import re

import pandas as pd
from sqlalchemy import create_engine, text

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_DB = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://homas:homas@localhost:5432/homas")

# agent name suffixes written by run_functional and run_review
PAIRS = {
    "severity":         ("/severity-agent",   "/review-severity"),
    "resolution_class": ("/resolution-agent", "/review-resolution_class"),
}

JSON_RE = re.compile(r"\{.*\}", re.S)


def parse(raw):
    if not raw:
        return None
    s = raw.strip()
    for fence in ("```json", "```"):
        s = s.removeprefix(fence)
    s = s.removesuffix("```").strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    m = JSON_RE.search(s)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def field(raw, key):
    """Pull one value out, tolerating JSON truncated at 500 characters."""
    p = parse(raw)
    if isinstance(p, dict) and key in p:
        return p[key]
    if not raw:
        return None
    m = re.search(rf'"{key}"\s*:\s*"([^"]*)"', raw)
    if m:
        return m.group(1)
    m = re.search(rf'"{key}"\s*:\s*(true|false)', raw, re.I)
    if m:
        return m.group(1).lower() == "true"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--episodes", default="episodes/episodes.jsonl")
    args = ap.parse_args()

    truth = {}
    for line in open(args.episodes, encoding="utf-8"):
        e = json.loads(line)
        truth[e["episode_id"]] = e["truth"]

    engine = create_engine(args.db)
    with engine.connect() as con:
        run_id = con.execute(text("""
            SELECT run_id FROM runs WHERE arm='B' AND split=:s
            ORDER BY started DESC LIMIT 1"""), {"s": args.split}).scalar()
        if not run_id:
            raise SystemExit(f"No Arm B run found for split={args.split}")
        calls = pd.read_sql(text(
            "SELECT episode_id, agent, ok, raw FROM agent_calls "
            "WHERE run_id = :r"), con, params={"r": run_id})

    print(f"run {run_id}   {len(calls)} logged calls\n")

    rows = []
    for label, (fn_suffix, rv_suffix) in PAIRS.items():
        for ep_id, g in calls.groupby("episode_id"):
            t = truth.get(ep_id, {}).get(label)
            if t is None:
                continue
            fn = g[g["agent"].str.endswith(fn_suffix)]
            rv = g[g["agent"].str.endswith(rv_suffix)]
            if fn.empty or rv.empty:
                continue

            agent_ans = field(fn.iloc[0]["raw"], label)
            agreed = field(rv.iloc[0]["raw"], "agree")
            orch_ans = field(rv.iloc[0]["raw"], "answer")
            if agent_ans is None or agreed is None:
                continue

            final = agent_ans if agreed else (orch_ans or agent_ans)
            rows.append({"episode": ep_id, "label": label, "truth": t,
                         "agent": str(agent_ans), "agreed": bool(agreed),
                         "final": str(final)})

    if not rows:
        raise SystemExit("Could not recover any agent/review pairs from the "
                         "log. Check that agent_calls holds this run.")

    df = pd.DataFrame(rows)
    df["agent_right"] = df["agent"] == df["truth"]
    df["final_right"] = df["final"] == df["truth"]

    for label, g in df.groupby("label"):
        agr = g[g["agreed"]]
        dis = g[~g["agreed"]]
        print(f"=== {label}  (n={len(g)}) ===")
        if len(agr):
            print(f"  orchestrator AGREED    n={len(agr):<3} "
                  f"agent correct {agr['agent_right'].mean():.0%}")
        if len(dis):
            print(f"  orchestrator OVERRULED n={len(dis):<3} "
                  f"agent would have been correct "
                  f"{dis['agent_right'].mean():.0%}  ->  "
                  f"after override correct {dis['final_right'].mean():.0%}")
            delta = dis["final_right"].mean() - dis["agent_right"].mean()
            verdict = ("the override HELPED" if delta > 0.001 else
                       "the override HURT" if delta < -0.001 else
                       "the override made no difference")
            print(f"  -> {verdict} ({delta:+.0%} on overruled cases)")

        print(f"\n  overall: agent alone {g['agent_right'].mean():.0%}   "
              f"after review {g['final_right'].mean():.0%}\n")

        if len(dis):
            print("  overruled cases:")
            print(f"    {'episode':10s} {'truth':<18}{'agent':<18}{'orch':<18}")
            for r in dis.itertuples():
                mark = ("agent was right" if r.agent_right else
                        "orch was right" if r.final_right else "both wrong")
                print(f"    {r.episode:10s} {r.truth:<18}{r.agent:<18}"
                      f"{r.final:<18}{mark}")
            print()

    print("=" * 68)
    print("What this decides: if the override consistently HURT, the "
          "orchestrator's\ncorrection should not silently replace the "
          "agent's answer. Arm C would then\nshow the human both "
          "judgements rather than only the correction, and\n"
          "hierarchical override becomes a reportable source of error.")


if __name__ == "__main__":
    main()