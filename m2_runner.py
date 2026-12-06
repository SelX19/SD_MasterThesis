#!/usr/bin/env python3
"""
M2 - The harness.

Loads episodes, runs one arm over them, logs everything, writes
predictions in the format m1_score.py expects.

The agents do the thinking; this does the bookkeeping: rate limiting,
retries, timing, token accounting, and failure handling.

ARM A0 - single agent, no delegation
    One agent answers every requested label in one call. Sampled k times
    at a non-zero temperature; the modal answer wins and the proportion
    agreeing becomes the confidence. This is self-consistency, which is
    better calibrated than asking a model to rate its own confidence, and
    it is the only confidence signal available to an architecture with
    one agent. Arms B and C will instead derive confidence from agreement
    between agents, which is a property of orchestration.

Usage
-----
    python m2_runner.py --arm A0 --split dev
    python m2_runner.py --arm A0 --split dev --limit 3 --k 2   # quick probe
    python m1_score.py --predictions runs/A0_dev.jsonl --split dev --db ...
"""

import argparse
import json
import os
import random
import re
import threading
import time
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sqlalchemy import create_engine, text

load_dotenv()   # before DEFAULT_DB reads the environment, not after

# Put DATABASE_URL in .env so no command needs the connection string.
DEFAULT_DB = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://homas:homas@localhost:5432/homas")

# Pinned and recorded with every run. Changing the model mid-study would
# invalidate earlier runs, so the value is written into the runs table.

# Selected after benchmarking: Flash Lite returned 3 parseable responses in
# 3 s against Gemma's 2 in 146 s, despite Gemma's far larger daily quota.
# A quota that cannot be consumed in the available time is not capacity.
DEFAULT_MODEL = "models/gemini-3.5-flash-lite"

# Per-model free-tier ceilings, read from the AI Studio rate-limit console.
LIMITS = {
    "models/gemma-4-31b-it":        (30, 14_400),
    "models/gemma-4-26b-a4b-it":    (30, 14_400),
    "models/gemini-3.5-flash-lite": (15, 500),
    "models/gemini-3.1-flash-lite": (15, 500),
}

TEMPERATURE = 0.7          # non-zero: self-consistency needs variation
MAX_OUTPUT_TOKENS = 800
# Gemma reasons internally before answering, which dominated latency at
# roughly 150 s per call. Zero asks for no reasoning; models that ignore
# the setting simply behave as before.
THINKING_BUDGET = 0
TIMEOUT_MS = 120_000
# Reduced from 5: self-consistency was shown not to discriminate
# (F3), so the extra samples bought nothing and cost 40% of A0's quota.
K_SAMPLES = 3
MAX_RETRIES = 4
WORKERS = 8                # calls in flight; the limiter still governs rate


# ----------------------------------------------------------- rate limiting

class RateLimiter:
    """Requests per minute and per day, enforced locally.

    Cheaper to wait than to be refused: a 429 still consumes latency and
    the daily quota resets only at midnight Pacific.
    """

    def __init__(self, rpm, rpd):
        self.rpm, self.rpd = rpm, rpd
        self.minute, self.day = [], 0
        self.started = time.time()
        self._lock = threading.Lock()   # several calls are in flight at once

    def wait(self):
        with self._lock:
            self._wait_locked()

    def _wait_locked(self):
        if self.day >= self.rpd:
            raise SystemExit(
                f"Daily quota exhausted ({self.rpd}). Resets midnight Pacific.")
        now = time.time()
        self.minute = [t for t in self.minute if now - t < 60]
        if len(self.minute) >= self.rpm:
            sleep = 60 - (now - self.minute[0]) + 0.5
            if sleep > 0:
                print(f"    [rate limit: sleeping {sleep:.0f}s]", flush=True)
                time.sleep(sleep)
                now = time.time()
                self.minute = [t for t in self.minute if now - t < 60]
        self.minute.append(time.time())
        self.day += 1


# -------------------------------------------------------------- model call

def _config(temperature, no_thinking=True):
    kw = dict(temperature=temperature,
              max_output_tokens=MAX_OUTPUT_TOKENS,
              http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    if no_thinking:
        try:
            kw["thinking_config"] = types.ThinkingConfig(
                thinking_budget=THINKING_BUDGET)
        except Exception:
            pass
    return types.GenerateContentConfig(**kw)


def call_model(client, prompt, limiter, temperature, model):
    """One call, with backoff. Returns (text, usage, seconds, error)."""
    no_thinking = True
    for attempt in range(MAX_RETRIES):
        limiter.wait()
        t0 = time.time()
        try:
            r = client.models.generate_content(
                model=model,
                contents=prompt,
                config=_config(temperature, no_thinking),
            )
            u = r.usage_metadata
            usage = {
                "tokens_in": getattr(u, "prompt_token_count", 0) or 0,
                "tokens_out": getattr(u, "candidates_token_count", 0) or 0,
                # Gemma reasons internally before answering; these tokens
                # dominate the bill and must be counted separately or the
                # resource-efficiency metric is badly wrong.
                "tokens_thinking": getattr(u, "thoughts_token_count", 0) or 0,
            }
            txt = r.text or ""
            if not txt.strip():
                print(f"    [EMPTY response from {model}; "
                      f"usage={usage}]", flush=True)
            return txt, usage, time.time() - t0, None
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            # Models differ on whether a zero thinking budget is legal: the
            # Gemini 2.5 family rejects it with a generic 400 rather than a
            # message naming the field. Drop the setting and retry rather
            # than failing the episode.
            if no_thinking and ("thinking" in str(e).lower()
                                or "INVALID_ARGUMENT" in str(e)
                                or "400" in str(e)):
                print(f"    [{model} rejected thinking_budget; "
                      f"retrying without it]", flush=True)
                no_thinking = False
                continue
            transient = any(s in str(e) for s in
                            ("429", "500", "503", "504", "timeout", "UNAVAILABLE"))
            if attempt == MAX_RETRIES - 1 or not transient:
                # A silent failure looks identical to a fast success in the
                # summary line, so say what happened.
                print(f"    [FAILED {model}: {msg[:200]}]", flush=True)
                return "", {}, time.time() - t0, msg
            backoff = 2 ** attempt + random.random()
            print(f"    [retry {attempt + 1}: {msg[:70]} - {backoff:.1f}s]",
                  flush=True)
            time.sleep(backoff)
    return "", {}, 0.0, "exhausted retries"


JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_json(raw):
    """Models wrap JSON in fences, prefaces and trailing commentary.
    Strip what we can; a failure here is a real failure and is counted."""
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


# ------------------------------------------------------------------ prompt

SYSTEM = (
    "You are an experienced QA engineer triaging incoming bug reports for "
    "Sourcetree, a desktop Git client for Windows. You assign each report "
    "the labels the triage team would record.\n"
)


def build_prompt(ep):
    i, asked = ep["input"], ep["labels_requested"]
    parts = [SYSTEM]

    parts.append("\nPreviously triaged reports from this project, with the "
                 "labels the team assigned:\n")
    for r in i["reference_examples"]:
        parts.append(f"- \"{r['summary']}\" -> severity: {r['severity']}, "
                     f"component: {r['component']}, "
                     f"outcome: {r['resolution_class']}\n")

    parts.append("\n--- REPORT TO TRIAGE ---\n")
    parts.append(f"Summary: {i['summary']}\n")
    if i.get("description"):
        parts.append(f"Description: {i['description']}\n")
    parts.append(f"Type: {i['issue_type']}\n")
    parts.append(f"Reported: {i['created']}\n")
    parts.append(f"Attachment included: {'yes' if i['has_attachment'] else 'no'}\n")

    parts.append("\n--- YOUR TASK ---\n")
    fields = []
    if "severity" in asked:
        parts.append(f"severity, one of: {', '.join(i['valid_severities'])}\n")
        fields.append('"severity": "..."')
    # component is always answered: the Router's domain derives from it
    parts.append(f"component, one of: {', '.join(i['valid_components'])}\n")
    fields.append('"component": "..."')
    if "resolution_class" in asked:
        parts.append("the outcome this report will eventually receive, one of: "
                     f"{', '.join(i['valid_resolution_classes'])}\n")
        fields.append('"resolution_class": "..."')
    fields.append('"reasoning": "one short sentence"')

    parts.append("\nRespond with ONLY a JSON object. No markdown fences, no "
                 "commentary before or after:\n")
    parts.append("{" + ", ".join(fields) + "}")
    return "".join(parts)


DOMAIN_MAP = {
    "Git": "Core VCS", "branch": "Core VCS", "remote": "Core VCS",
    "Stash": "Core VCS", "Mercurial": "Core VCS", "hg": "Core VCS",
    "Bitbucket": "Integrations", "REST": "Integrations", "Web": "Integrations",
    "Askpass": "Integrations", "MercurialCredentialManager": "Integrations",
    "UX": "Client and UX", "ChangeSetViewManager": "Client and UX",
    "Beta": "Client and UX", "mac": "Client and UX",
    "General": "General",
}

# ------------------------------------------------- agent definitions

AGENTS_DIR = Path(__file__).resolve().parent / "agents"


def load_agents(path=AGENTS_DIR):
    """Read the TOML agent definitions into {name: definition}.

    Definitions are data, not code. The same two functional-agent files
    serve all four domains, with the domain injected when the prompt is
    built, so there are two definitions but eight runtime agents. What
    varies between domains is the orchestrator's context, never a
    hand-written variant of the functional prompt - otherwise a
    difference between domains could be the prompt rather than the
    architecture.
    """
    defs = {}
    for f in sorted(Path(path).glob("*.toml")):
        with open(f, "rb") as fh:
            d = tomllib.load(fh)
        if "name" not in d:
            raise SystemExit(f"{f.name}: no 'name' field")
        defs[d["name"]] = d
    if not defs:
        raise SystemExit(f"No agent definitions found in {path}")
    return defs


def orchestrator_for(agents, domain):
    """The orchestrator that owns this domain."""
    for d in agents.values():
        if d.get("role") == "orchestrator" and d.get("domain") == domain:
            return d
    return None


VALID_FOR = {
    "severity": "valid_severities",
    "resolution_class": "valid_resolution_classes",
}


def build_functional_prompt(ep, agent, orch, n_examples=20):
    """One agent, one label, and only the context that label requires.

    Reference examples are filtered to the fields named in the agent's
    sees_reference_fields. The severity agent sees summary and severity
    and never learns which component or outcome those earlier reports
    received. This filtering is the thesis hypothesis that a layered
    architecture narrows context, made executable and so measurable
    against Arm A0, where a single agent sees every field of all twenty
    examples.
    """
    i = ep["input"]
    label = agent["answers"]
    fields = agent["sees_reference_fields"]
    domain = orch["domain"]

    parts = [agent["instruction"].format(domain=domain).strip(), "\n\n"]
    parts.append(orch["context"].format(domain=domain).strip())

    parts.append("\n\nReports your team has handled before:\n")
    for r in i["reference_examples"][-n_examples:]:
        bits = []
        for f in fields:
            v = r.get(f)
            if v is None:
                continue
            bits.append(f'"{v}"' if f == "summary" else str(v))
        if len(bits) >= 2:
            parts.append("- " + " -> ".join(bits) + "\n")

    parts.append("\n--- REPORT TO ASSESS ---\n")
    parts.append(f"Summary: {i['summary']}\n")
    if i.get("description"):
        parts.append(f"Description: {i['description']}\n")
    parts.append(f"Type: {i['issue_type']}\n")
    parts.append(f"Reported: {i['created']}\n")
    parts.append(f"Attachment included: "
                 f"{'yes' if i['has_attachment'] else 'no'}\n")

    valid = i[VALID_FOR[label]]
    parts.append(f"\nRecord the {label} for this report, one of: "
                 f"{', '.join(valid)}\n")
    parts.append("Give your reasoning in one or two sentences. Your team "
                 "lead will review it, so state what in the report led you "
                 "to this judgement.\n")
    parts.append("Respond with ONLY a JSON object, no markdown fences:\n")
    parts.append('{"' + label + '": "...", "reasoning": "..."}')
    return "".join(parts)


def run_functional(client, ep, agent, orch, limiter, model, pool, log):
    """One functional agent, one call.

    Not sampled k times: in Arms B and C confidence comes from the
    orchestrator's review, not from repeating the same agent. Arm A0
    showed repeated sampling to be near-constant and, for the Router,
    inversely related to accuracy.
    """
    label = agent["answers"]
    prompt = build_functional_prompt(ep, agent, orch)
    raw, usage, secs, err = call_model(client, prompt, limiter,
                                       TEMPERATURE, model)
    parsed = parse_json(raw)

    log.append({"episode_id": ep["episode_id"],
                "agent": f"{orch['domain']}/{agent['name']}",
                "sample": 1, "ok": parsed is not None, "error": err,
                "raw": (raw or "")[:500], **usage})

    answer = reasoning = None
    if parsed:
        answer = parsed.get(label)
        reasoning = parsed.get("reasoning")
        if answer is not None and str(answer) not in ep["input"][VALID_FOR[label]]:
            answer = None          # an invented label is a failure
    return answer, reasoning, usage, secs

def build_review_prompt(ep, agent, orch, answer, reasoning):
    """The orchestrator reviews one functional agent's judgement.

    It sees the report and the agent's conclusion with its reasoning,
    in its own context - not the agent's prompt, and not the reference
    examples the agent worked from. The vantage point is deliberately
    different. Arm A0 showed that sampling one agent repeatedly produces
    near-constant agreement, and for the Router that agreement was
    inversely related to accuracy; a reviewer who has seen the argument
    but not the evidence behind it is a structurally different signal.
    """
    i = ep["input"]
    label = agent["answers"]
    domain = orch["domain"]

    parts = [orch["context"].format(domain=domain).strip(), "\n\n"]
    parts.append("--- REPORT ---\n")
    parts.append(f"Summary: {i['summary']}\n")
    if i.get("description"):
        parts.append(f"Description: {i['description']}\n")
    parts.append(f"Type: {i['issue_type']}\n")
    parts.append(f"Reported: {i['created']}\n")
    parts.append(f"Attachment included: "
                 f"{'yes' if i['has_attachment'] else 'no'}\n")

    # The orchestrator sees the same precedents as its agent. Withholding
    # them produced a systematic downgrade: five of seven overrides on
    # the development set lowered severity, because the orchestrator was
    # applying a generic rubric while the agent had calibrated to how
    # this team actually labels. A team lead has seen more of the team's
    # precedents than a junior engineer, not fewer.
    label_field = agent["sees_reference_fields"][-1]
    parts.append("\n--- HOW YOUR TEAM HAS LABELLED PREVIOUS REPORTS ---\n")
    for r in i["reference_examples"][-20:]:
        v = r.get(label_field)
        if v is not None:
            parts.append(f'- "{r["summary"]}" -> {v}\n')
    parts.append("\n--- YOUR TEAM MEMBER'S JUDGEMENT ---\n")
    parts.append(f"{agent['name']} recorded {label}: {answer}\n")
    parts.append(f"Their reasoning: {reasoning}\n")

    parts.append("\n" + orch["review_instruction"].format(domain=domain).strip())
    parts.append(f"\n\nValid values for {label}: "
                 f"{', '.join(i[VALID_FOR[label]])}\n")
    parts.append("Respond with ONLY a JSON object, no markdown fences:\n")
    parts.append('{"agree": true or false, "answer": "the value you '
                 'consider correct", "reasoning": "one sentence"}')
    return "".join(parts)

def run_review(client, ep, agent, orch, answer, reasoning,
               limiter, model, pool, log):
    """Returns (final, agreed, usage, seconds, orch_answer, orch_reasoning).

    agreed is the confidence signal for Arms B and C. Where the
    orchestrator disagrees, Arm B takes its correction - a team lead
    overruling a team member - while Arm C refers the case to the human
    instead. That branch is the whole difference between the two arms;
    the agent definitions are identical across both.
    """
    label = agent["answers"]
    prompt = build_review_prompt(ep, agent, orch, answer, reasoning)
    raw, usage, secs, err = call_model(client, prompt, limiter,
                                       TEMPERATURE, model)
    parsed = parse_json(raw)

    log.append({"episode_id": ep["episode_id"],
                "agent": f"{orch['domain']}/review-{label}",
                "sample": 1, "ok": parsed is not None, "error": err,
                "raw": (raw or "")[:500], **usage})

    if not parsed:
        # A failed review leaves the agent's judgement standing, with no
        # confidence signal rather than a fabricated one.
        return answer, None, usage, secs, None, None

    agreed = bool(parsed.get("agree"))
    corrected = parsed.get("answer")
    orch_reasoning = parsed.get("reasoning")

    if (not agreed and corrected
            and str(corrected) in ep["input"][VALID_FOR[label]]):
        return (str(corrected), False, usage, secs,
                str(corrected), orch_reasoning)

    # Disagreement without a usable alternative is not a disagreement we
    # can act on, so the agent's answer stands and it is recorded as
    # agreement.
    return answer, agreed, usage, secs, answer, orch_reasoning

# Set in main(). The arm functions have a fixed signature, so the
# database handle and run id are reached this way rather than threaded
# through every call in the chain.
_ENGINE = None
_RUN_ID = None
_INTERFACE = "cli"


def record_escalation(ep, label, agent, orch, agent_answer, agent_reasoning,
                      orch_answer, orch_reasoning):
    """Insert a pending approval and return its id.

    Written the moment the disagreement occurs, by both interfaces, so
    the approvals table holds the same rows however the decision was
    taken and the measurements do not depend on the interface.
    """
    i = ep["input"]
    ctx = {"summary": i["summary"],
           "description": i.get("description"),
           "issue_type": i["issue_type"],
           "created": i["created"],
           "has_attachment": bool(i["has_attachment"]),
           "domain": orch["domain"],
           "valid": i[VALID_FOR[label]]}
    with _ENGINE.begin() as con:
        return con.execute(text("""
            INSERT INTO approvals
              (run_id, episode_id, label, agent_name, agent_answer,
               agent_reasoning, orch_name, orch_answer, orch_reasoning,
               context, status)
            VALUES (:run, :ep, :lab, :an, :aa, :ar, :on, :oa, :orr,
                    CAST(:ctx AS jsonb), 'pending')
            RETURNING id"""),
            {"run": _RUN_ID, "ep": ep["episode_id"], "lab": label,
             "an": agent["name"], "aa": agent_answer, "ar": agent_reasoning,
             "on": orch["name"], "oa": orch_answer, "orr": orch_reasoning,
             "ctx": json.dumps(ctx)}).scalar()


def resolve_escalation(approval_id, answer, action, decision_seconds):
    """Mark an approval decided. latency_seconds is computed in the
    database from created_at, so it covers the whole period the run was
    blocked, including any time the operator was away."""
    with _ENGINE.begin() as con:
        con.execute(text("""
            UPDATE approvals
               SET human_answer=:a, action=:act, decision_seconds=:ds,
                   decided_at=now(),
                   latency_seconds=EXTRACT(EPOCH FROM (now() - created_at)),
                   status='decided'
             WHERE id=:id"""),
            {"a": answer, "act": action, "ds": decision_seconds,
             "id": approval_id})

def wait_for_web_decision(approval_id, poll_seconds=2, timeout=3600):
    """Block until the interface records a decision for this row."""
    print(f"    [escalation #{approval_id} waiting at "
          f"http://localhost:8000 ]", flush=True)
    t0 = time.time()
    while time.time() - t0 < timeout:
        with _ENGINE.connect() as con:
            row = con.execute(text(
                "SELECT status, human_answer, action FROM approvals "
                "WHERE id=:id"), {"id": approval_id}).mappings().first()
        if row and row["status"] == "decided":
            print(f"    [decided: {row['human_answer']} "
                  f"({row['action']})]", flush=True)
            return row["human_answer"], row["action"]
        time.sleep(poll_seconds)
    raise SystemExit(f"No decision for approval #{approval_id} within "
                     f"{timeout}s. Is the interface running?")

def ask_human(ep, label, agent, orch, agent_answer, agent_reasoning,
              orch_answer, orch_reasoning):
    """Present a disagreement to the human and record the decision.

    Both judgements are shown rather than the orchestrator's correction
    alone. Before the orchestrator was given the team's precedents its
    overrides were wrong 86% of the time; afterwards agent and
    orchestrator were roughly equally reliable. Showing both is robust
    to either being right, and mirrors a manager arbitrating between an
    engineer and a team lead.

    Returns (answer, action, latency_seconds).
    """
    i = ep["input"]
    valid = i[VALID_FOR[label]]
    bar = "=" * 72

    print(f"\n{bar}\nESCALATION   {ep['episode_id']}   {label}\n{bar}")
    print(f"Summary: {i['summary']}")
    if i.get("description"):
        d = i["description"]
        print(f"Description: {d[:500]}{' ...' if len(d) > 500 else ''}")
    print(f"Type: {i['issue_type']}   Reported: {i['created']}   "
          f"Attachment: {'yes' if i['has_attachment'] else 'no'}")

    print(f"\n  [1] {agent['name']}  ->  {agent_answer}")
    print(f"      {agent_reasoning}")
    print(f"\n  [2] {orch['name']}  ->  {orch_answer}")
    print(f"      {orch_reasoning}")
    print(f"\n  valid: {', '.join(valid)}")
    print("\nEnter 1, 2, or type a value:", end=" ", flush=True)

    t0 = time.time()
    try:
        raw = input().strip()
    except EOFError:
        # No terminal attached: fall back to the agent's judgement and
        # mark it, so an unattended run cannot silently fabricate a
        # human decision.
        print("  (no input available - keeping the agent's answer)")
        return agent_answer, "no_human_available", 0.0
    latency = time.time() - t0

    if raw in ("", "1"):
        return agent_answer, "accepted_agent", latency
    if raw == "2":
        return orch_answer, "accepted_orchestrator", latency
    for v in valid:
        if raw.lower() == v.lower():
            if v == agent_answer:
                return v, "accepted_agent", latency
            if v == orch_answer:
                return v, "accepted_orchestrator", latency
            return v, "modified", latency

    print(f"  (not a valid value - keeping {agent_answer})")
    return agent_answer, "accepted_agent", latency

# Each domain is anchored to the component names that belong to it. An
# abstract description alone ("version control operations") performed
# poorly: the model matches concrete terms that appear in report text far
# more readily than a category invented for this study.
DOMAIN_SCOPE = {
    "Core VCS": "owns the components Git, branch, remote, Stash, Mercurial "
                "and hg. Version control itself: commits, branches, merges, "
                "rebases, stashes, tags, fetching and pushing to remotes, "
                "cloning, repository corruption, Git or Mercurial errors",
    "Integrations": "owns the components Bitbucket, REST, Web, Askpass and "
                    "MercurialCredentialManager. Connections outward: "
                    "Bitbucket or GitHub accounts, hosting services, "
                    "authentication, passwords, tokens, OAuth, credential "
                    "storage, APIs",
    "Client and UX": "owns the components UX, ChangeSetViewManager, Beta and "
                     "mac. The application itself: windows, dialogs, layout, "
                     "theming, fonts, the commit log and diff views, "
                     "keyboard and mouse behaviour",
    "General": "owns the component General. Installation and update "
               "problems, crashes with no identified area, performance, "
               "and reports spanning several areas or too vague to place",
}

# ---------------------------------------------------------------- Router

def build_router_prompt(ep, n_examples=12):
    """The Router sees the report and the team scopes - never the recorded
    component, which is itself a value under evaluation. Routing on the
    true component would leak the answer key into every agent downstream."""
    i = ep["input"]
    parts = [
        "You are the intake lead for the Sourcetree for Windows bug tracker. "
        "Every report is tagged with one component, and each component "
        "belongs to one of four specialist teams. Your job is to identify "
        "the component this report concerns; the team follows from it.\n\n"
        "The teams and what they own:\n"
    ]
    for d in i["valid_domains"]:
        parts.append(f"- {d}: {DOMAIN_SCOPE.get(d, '')}\n")

    parts.append(f"\nComponents: {', '.join(i['valid_components'])}\n")

    parts.append("\nRecent reports, their component and their team:\n")
    for r in i["reference_examples"][-n_examples:]:
        dom = DOMAIN_MAP.get(r["component"])
        if dom:
            parts.append(f"- \"{r['summary']}\" -> {r['component']} ({dom})\n")

    parts.append("\n--- REPORT TO ROUTE ---\n")
    parts.append(f"Summary: {i['summary']}\n")
    if i.get("description"):
        parts.append(f"Description: {i['description'][:1500]}\n")
    parts.append(f"Type: {i['issue_type']}\n")

    parts.append("\nWhich component does this report concern? Choose the "
                 "most specific one the report supports. General is for "
                 "reports naming no identifiable area; it is not a "
                 "default.\n")
    parts.append("Respond with ONLY a JSON object, no markdown fences:\n")
    parts.append('{"component": "one of the components above", '
                 '"reasoning": "one short sentence"}')
    return "".join(parts)


def route(client, ep, limiter, model, pool, k, log):
    """Predict the component, from which the owning domain follows.

    Returns (component, domain, confidence, usage, seconds).

    The component is PREDICTED, never read from the episode's truth -
    reading it would leak the answer key into every agent downstream.
    Routing at component granularity rather than domain granularity is
    deliberate: the four domains are an abstraction introduced for this
    study, while component names appear literally in report text.
    """
    prompt = build_router_prompt(ep)
    futures = [pool.submit(call_model, client, prompt, limiter,
                           TEMPERATURE, model) for _ in range(k)]

    votes, usage_tot, secs_tot = [], Counter(), 0.0
    for n, fut in enumerate(futures):
        raw, usage, secs, err = fut.result()
        secs_tot += secs
        usage_tot.update(usage)
        parsed = parse_json(raw)
        log.append({"episode_id": ep["episode_id"], "agent": "router",
                    "sample": n + 1, "ok": parsed is not None, "error": err,
                    "raw": (raw or "")[:500], **usage})
        if parsed and parsed.get("component"):
            votes.append(str(parsed["component"]).strip())

    if not votes:
        return None, None, 0.0, usage_tot, secs_tot
    top, n = Counter(votes).most_common(1)[0]
    # An invented component is a failure, not a near miss.
    if top not in ep["input"]["valid_components"]:
        return None, None, 0.0, usage_tot, secs_tot
    return top, DOMAIN_MAP.get(top), n / len(votes), usage_tot, secs_tot


def run_router(client, ep, limiter, k, log, model, pool):
    """Routing alone, so its accuracy can be measured independently."""
    comp, domain, conf, usage, secs = route(client, ep, limiter, model, pool, k, log)
    ok = sum(1 for l in log if l["episode_id"] == ep["episode_id"]
             and l["agent"] == "router" and l["ok"])
    return {
        "predictions": ({"component": comp, "domain": domain}
                        if domain else {}),
        "confidence": ({"component": conf, "domain": conf}
                       if domain else {}),
        "meta": {"tokens_in": usage["tokens_in"],
                 "tokens_out": usage["tokens_out"],
                 "tokens_thinking": usage["tokens_thinking"],
                 "seconds": round(secs, 2),
                 "samples_ok": ok, "samples_failed": k - ok, "calls": k},
    }

def _mas(client, ep, limiter, log, model, pool, human):
    """Shared implementation of Arms B and C.

    The arms differ at exactly one point: where an orchestrator
    disagrees with its functional agent, Arm B takes the orchestrator's
    correction and Arm C refers the case to a human. Routing, agent
    definitions, prompts and the review step are identical, so any
    difference between the arms is attributable to the human rather
    than to the architecture.

    Four calls per episode against Arm A0's three to five. The counts
    are not equalised: resource efficiency is itself under comparison,
    so each architecture's cost is reported as measured.
    """
    agents = load_agents()

    comp, domain, _, r_usage, r_secs = route(
        client, ep, limiter, model, pool, 1, log)
    if domain is None:
        domain, comp = "General", "General"      # routing failed; generalist
    orch = orchestrator_for(agents, domain)

    predictions = {"component": comp, "domain": domain}
    confidence, agreements, escalated = {}, {}, {}
    usage_tot, secs_tot = Counter(r_usage), r_secs
    asked = set(ep["labels_requested"])

    board = [{"author": "router", "key": "domain", "value": domain,
              "reasoning": f"component predicted as {comp}"}]

    for agent in (agents["severity-agent"], agents["resolution-agent"]):
        label = agent["answers"]
        if label not in asked:
            continue

        answer, reasoning, u1, s1 = run_functional(
            client, ep, agent, orch, limiter, model, pool, log)
        usage_tot.update(u1)
        secs_tot += s1
        if answer is None:
            continue
        board.append({"author": agent["name"], "key": label,
                      "value": answer, "reasoning": reasoning})

        final, agreed, u2, s2, orch_answer, orch_reasoning = run_review(
            client, ep, agent, orch, answer, reasoning,
            limiter, model, pool, log)
        usage_tot.update(u2)
        secs_tot += s2
        board.append({"author": orch["name"], "key": f"review-{label}",
                      "value": ("agree" if agreed else "disagree"),
                      "reasoning": orch_reasoning})

        esc = False
        if agreed is False and human:
            esc = True
            approval_id = record_escalation(
                ep, label, agent, orch, answer, reasoning,
                orch_answer, orch_reasoning)
            if _INTERFACE == "web":
                final, action = wait_for_web_decision(approval_id)
            else:
                final, action, secs = ask_human(
                    ep, label, agent, orch, answer, reasoning,
                    orch_answer, orch_reasoning)
                resolve_escalation(approval_id, final, action, secs)
            board.append({"author": "human", "key": label,
                          "value": final, "reasoning": action})

        predictions[label] = final
        agreements[label] = agreed
        escalated[label] = esc
        # Binary by construction: the orchestrator either stands behind
        # its team member's call or it does not.
        confidence[label] = (None if agreed is None else float(agreed))

    calls = 1 + 2 * len([l for l in asked
                         if l in ("severity", "resolution_class")])
    ok = sum(1 for l in log if l["episode_id"] == ep["episode_id"] and l["ok"])
    return {
        "predictions": predictions,
        "confidence": confidence,
        "escalated": escalated,
        "meta": {"tokens_in": usage_tot["tokens_in"],
                 "tokens_out": usage_tot["tokens_out"],
                 "tokens_thinking": usage_tot["tokens_thinking"],
                 "seconds": round(secs_tot, 2),
                 "domain_routed_to": domain,
                 "orchestrator": orch["name"],
                 "agreements": agreements,
                 "n_escalated": sum(1 for v in escalated.values() if v),
                 "blackboard": board,
                 "samples_ok": ok, "samples_failed": max(calls - ok, 0),
                 "calls": calls},
    }

def run_b(client, ep, limiter, k, log, model, pool):
    """Arm B: autonomous. Disagreements resolved by the orchestrator."""
    return _mas(client, ep, limiter, log, model, pool, human=False)


def run_c(client, ep, limiter, k, log, model, pool):
    """Arm C: HOMAS. Disagreements referred to the human."""
    return _mas(client, ep, limiter, log, model, pool, human=True)


# -------------------------------------------------------------------- arms

def run_a0(client, ep, limiter, k, log, model, pool):
    """Single agent, sampled k times. Mode wins; agreement is confidence.

    The k samples are independent, so they are issued concurrently. The
    rate limiter still governs how fast requests leave, so this reduces
    wall-clock time without exceeding any quota.
    """
    prompt = build_prompt(ep)
    asked = set(ep["labels_requested"]) | {"component"}

    futures = [pool.submit(call_model, client, prompt, limiter,
                           TEMPERATURE, model) for _ in range(k)]

    samples, usage_tot, secs_tot, failures = [], Counter(), 0.0, 0
    for s, fut in enumerate(futures):
        raw, usage, secs, err = fut.result()
        secs_tot += secs
        usage_tot.update(usage)
        parsed = parse_json(raw)
        log.append({
            "episode_id": ep["episode_id"], "agent": "single-agent",
            "sample": s + 1, "ok": parsed is not None,
            "error": err, "raw": (raw or "")[:500], **usage,
        })
        if parsed:
            samples.append(parsed)
        else:
            failures += 1

    predictions, confidence = {}, {}
    for label in asked:
        votes = [str(s.get(label)) for s in samples if s.get(label)]
        if votes:
            top, n = Counter(votes).most_common(1)[0]
            predictions[label] = top
            confidence[label] = n / len(votes)

    if predictions.get("component"):
        predictions["domain"] = DOMAIN_MAP.get(predictions["component"])
        confidence["domain"] = confidence.get("component", 0.0)

    return {
        "predictions": predictions,
        "confidence": confidence,
        "meta": {
            "tokens_in": usage_tot["tokens_in"],
            "tokens_out": usage_tot["tokens_out"],
            "tokens_thinking": usage_tot["tokens_thinking"],
            "seconds": round(secs_tot, 2),   # summed API time, not wall clock
            "samples_ok": len(samples),
            "samples_failed": failures,
            "calls": k,
        },
    }


ARMS = {"A0": run_a0, "ROUTER": run_router, "B": run_b, "C": run_c}


# -------------------------------------------------------------------- main

def ensure_tables(engine):
    with engine.begin() as con:
        con.execute(text("""
            CREATE TABLE IF NOT EXISTS runs (
              run_id text PRIMARY KEY, arm text, split text, model text,
              temperature double precision, k_samples int,
              n_episodes int, started timestamptz, finished timestamptz,
              tokens_in bigint, tokens_out bigint, tokens_thinking bigint,
              seconds double precision, failures int)"""))
        con.execute(text("""
            CREATE TABLE IF NOT EXISTS agent_calls (
              run_id text, episode_id text, agent text, sample int,
              ok boolean, error text, raw text,
              tokens_in int, tokens_out int, tokens_thinking int)"""))

        # Run-scoped shared workspace. Each participant records what it
        # found, so an episode leaves an auditable trace and the Arm C
        # interface has something to read. Horizontal exchange between
        # orchestrators is supported but not exercised, since routing
        # assigns one domain owner per report.
        con.execute(text("""
            CREATE TABLE IF NOT EXISTS blackboard (
              run_id text, episode_id text, author text,
              key text, value text, reasoning text,
              created_at timestamptz DEFAULT now())"""))

        # One row per escalation, written the moment it is raised and
        # resolved when the decision arrives. Both interfaces write the
        # same rows, so the measurements do not depend on which is used.
        # `context` is denormalised so the interface renders from one
        # query rather than joining back through episodes and issues.
        con.execute(text("DROP TABLE IF EXISTS approvals"))
        con.execute(text("""
            CREATE TABLE approvals (
              id serial PRIMARY KEY,
              run_id text, episode_id text, label text,
              agent_name text, agent_answer text, agent_reasoning text,
              orch_name text, orch_answer text, orch_reasoning text,
              context jsonb,
              status text DEFAULT 'pending',
              human_answer text, action text,
              latency_seconds double precision,
              decision_seconds double precision,
              created_at timestamptz DEFAULT now(),
              decided_at timestamptz)"""))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="A0", choices=sorted(ARMS))
    ap.add_argument("--split", default="dev", choices=["dev", "held_out"])
    ap.add_argument("--episodes", default="episodes/episodes.jsonl")
    ap.add_argument("--outdir", default="runs")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--k", type=int, default=K_SAMPLES)
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after N episodes (for a quick probe)")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--interface", default="cli", choices=["cli", "web"],
                    help="where Arm C asks for a decision. cli prompts in "
                         "the terminal; web waits for homas_ui.py. Both "
                         "write identical approvals rows.")
    ap.add_argument("--preview", action="store_true",
                    help="print a built prompt and exit, no API calls")
    args = ap.parse_args()

    if args.preview:
        _preview()
        return

    if args.split == "held_out":
        print("\n!! HELD-OUT SET. Run this once, when the system is finished.")
        if input("   Type 'yes' to proceed: ").strip().lower() != "yes":
            raise SystemExit("aborted")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    rpm, rpd = LIMITS.get(args.model, (15, 500))
    limiter = RateLimiter(rpm, rpd)

    global _ENGINE, _RUN_ID, _INTERFACE
    _ENGINE = create_engine(args.db, pool_pre_ping=True)
    _INTERFACE = args.interface
    ensure_tables(_ENGINE)

    episodes = [json.loads(l) for l in open(args.episodes, encoding="utf-8")]
    episodes = [e for e in episodes if e["split"] == args.split]
    if args.limit:
        episodes = episodes[:args.limit]

    run_id = f"{args.arm}_{args.split}_r{args.rep}_" \
             f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    print(f"\nrun {run_id}\n  model {args.model}  k={args.k}  "
          f"{rpm} rpm / {rpd} rpd  {args.workers} workers\n  "
          f"{len(episodes)} episodes  ~{len(episodes) * args.k} calls\n")
    _RUN_ID = run_id

    started = datetime.now(timezone.utc)
    rows, log = [], []
    pool = ThreadPoolExecutor(max_workers=args.workers)
    for n, ep in enumerate(episodes, 1):
        t0 = time.time()
        out = ARMS[args.arm](client, ep, limiter, args.k, log,
                             args.model, pool)
        rows.append({"episode_id": ep["episode_id"], "arm": args.arm,
                     "rep": args.rep, **out})
        p = out["predictions"]
        ok = out["meta"]["samples_ok"]
        if args.arm == "ROUTER":
            truth = ep["truth"]["domain"]
            got = p.get("domain", "-")
            mark = "OK " if got == truth else "XX "
            print(f"  [{n:>3}/{len(episodes)}] {mark}{ep['episode_id']}  "
                  f"routed={str(got):<16} truth={truth:<16} "
                  f"{time.time() - t0:.0f}s", flush=True)
        elif args.arm in ("B", "C"):
            ag = out["meta"]["agreements"]
            marks = " ".join(
                f"{l[:3]}={'OK' if v else ('XX' if v is False else '??')}"
                for l, v in ag.items())
            print(f"  [{n:>3}/{len(episodes)}] {ep['episode_id']}  "
                  f"-> {out['meta']['domain_routed_to']:<14} "
                  f"sev={out['predictions'].get('severity', '-'):<9} "
                  f"{marks}  {time.time() - t0:.0f}s", flush=True)
        else:
            print(f"  [{n:>3}/{len(episodes)}] {ep['episode_id']}  "
                  f"sev={p.get('severity', '-'):<9} "
                  f"comp={p.get('component', '-'):<14} "
                  f"ok={ok}/{args.k}  {time.time() - t0:.0f}s", flush=True)
    finished = datetime.now(timezone.utc)
    pool.shutdown(wait=True)

    # Lift the blackboard and escalation records out of meta before the
    # predictions file is written: they belong in their own tables, and
    # the predictions file stays readable.
    board_rows = [{**b, "run_id": run_id, "episode_id": r["episode_id"]}
                  for r in rows for b in r["meta"].pop("blackboard", [])]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = args.model.split("/")[-1].replace(".", "")
    path = (outdir /
            f"{args.arm}_{args.split}_r{args.rep}_{tag}_{run_id[-15:]}.jsonl")
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot = Counter()
    for r in rows:
        tot.update({k: v for k, v in r["meta"].items() if isinstance(v, (int, float))})

    engine = _ENGINE          # created before the run, tables already ensured
    with engine.begin() as con:
        con.execute(text("""
            INSERT INTO runs VALUES (:run_id,:arm,:split,:model,:temperature,
              :k,:n,:started,:finished,:ti,:to,:tt,:secs,:fail)"""), {
            "run_id": run_id, "arm": args.arm, "split": args.split,
            "model": args.model, "temperature": TEMPERATURE, "k": args.k,
            "n": len(rows), "started": started, "finished": finished,
            "ti": tot["tokens_in"], "to": tot["tokens_out"],
            "tt": tot["tokens_thinking"], "secs": tot["seconds"],
            "fail": tot["samples_failed"]})
    pd.DataFrame([{**c, "run_id": run_id} for c in log]).to_sql(
        "agent_calls", engine, if_exists="append", index=False)

    if board_rows:
        pd.DataFrame(board_rows).to_sql("blackboard", engine,
                                        if_exists="append", index=False)

    print(f"\nwritten: {path}")
    print(f"  {tot['tokens_in']:,} in + {tot['tokens_thinking']:,} thinking "
          f"+ {tot['tokens_out']:,} out   {tot['seconds']:.0f}s   "
          f"{tot['samples_failed']} failed samples")
    print(f"\nScore it:\n  python m1_score.py --predictions {path} "
          f"--split {args.split} --db \"{args.db}\"")

def _preview():
    """Print a built prompt without calling the API, so the context
    narrowing can be inspected directly."""
    agents = load_agents()
    print(f"loaded {len(agents)} definitions: {', '.join(sorted(agents))}\n")
    ep = json.loads(open("episodes/episodes.jsonl", encoding="utf-8")
                    .readline())
    orch = orchestrator_for(agents, ep["truth"]["domain"])
    print(f"episode {ep['episode_id']}  domain {ep['truth']['domain']}  "
          f"-> {orch['name']}\n")
    print("=" * 70)
    print(build_functional_prompt(ep, agents["severity-agent"], orch))
    print("=" * 70)

if __name__ == "__main__":
    main()