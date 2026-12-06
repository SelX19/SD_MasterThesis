#!/usr/bin/env python3
"""
HOMAS approval interface.

A decision queue, not a dashboard. It shows one pending escalation at a
time and records what the human decided and how long it took. Reporting
belongs to SQL and the analysis scripts, so there are no charts, no run
history and no authentication; this runs on localhost for one operator.

The runner blocks on the approvals table while this page is open, so an
escalation raised by an orchestrator appears here within two seconds and
the run continues the moment a decision is submitted.

The human is deliberately not shown the reference examples the agents
worked from. Showing the same precedents would anchor the human toward
conventions the agents have already absorbed; what the comparison
isolates is whether independent professional judgement outperforms the
agents on cases they could not agree on.

Run
---
    pip install fastapi uvicorn
    uvicorn homas_ui:app --port 8000
    # then open http://localhost:8000
"""

import os
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from sqlalchemy import create_engine, text

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DB = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://homas:homas@localhost:5432/homas")

engine = create_engine(DB, pool_pre_ping=True)
app = FastAPI(title="HOMAS approvals")


class Decision(BaseModel):
    id: int
    answer: str
    action: str
    decision_seconds: float


@app.get("/api/pending")
def pending():
    """The oldest undecided escalation, plus how many are waiting."""
    with engine.connect() as con:
        n = con.execute(text(
            "SELECT COUNT(*) FROM approvals WHERE status='pending'")).scalar()
        row = con.execute(text("""
            SELECT id, episode_id, label, agent_name, agent_answer,
                   agent_reasoning, orch_name, orch_answer, orch_reasoning,
                   context
            FROM approvals WHERE status='pending'
            ORDER BY created_at LIMIT 1""")).mappings().first()
    if not row:
        return JSONResponse({"waiting": n, "item": None})
    return JSONResponse({"waiting": n, "item": dict(row)})


@app.post("/api/decide")
def decide(d: Decision):
    """Record the decision and release the waiting run.

    latency_seconds is computed from created_at server-side, so it
    measures the whole time the run was blocked, including any period
    the operator was away. decision_seconds comes from the browser and
    measures only the time the card was on screen being considered.
    """
    with engine.begin() as con:
        ok = con.execute(text("""
            UPDATE approvals
               SET human_answer = :a,
                   action = :act,
                   decision_seconds = :ds,
                   decided_at = now(),
                   latency_seconds = EXTRACT(EPOCH FROM (now() - created_at)),
                   status = 'decided'
             WHERE id = :id AND status = 'pending'
            RETURNING id"""),
            {"a": d.answer, "act": d.action,
             "ds": d.decision_seconds, "id": d.id}).first()
    if not ok:
        return JSONResponse({"ok": False, "error": "already decided"},
                            status_code=409)
    return JSONResponse({"ok": True})


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HOMAS - decisions</title>
<style>
  :root {
    --ink:#1a1a1a; --mute:#6b6b6b; --line:#e2e2e2;
    --bg:#fafaf9; --card:#ffffff; --accent:#2d5f8a; --warm:#8a5a2d;
  }
  * { box-sizing:border-box; }
  body {
    margin:0; padding:32px 20px; background:var(--bg); color:var(--ink);
    font:16px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  .wrap { max-width:860px; margin:0 auto; }
  header {
    display:flex; justify-content:space-between; align-items:baseline;
    border-bottom:2px solid var(--ink); padding-bottom:10px; margin-bottom:24px;
  }
  h1 { font-size:17px; margin:0; letter-spacing:.02em; }
  #count { font-size:14px; color:var(--mute); }
  .card {
    background:var(--card); border:1px solid var(--line);
    border-radius:6px; padding:24px; margin-bottom:20px;
  }
  .meta { font-size:13px; color:var(--mute); margin-bottom:14px;
          font-variant-numeric:tabular-nums; }
  .summary { font-size:20px; font-weight:600; line-height:1.3;
             margin:0 0 12px; }
  .desc { white-space:pre-wrap; font-size:15px; color:#333;
          max-height:260px; overflow-y:auto; padding-right:8px; }
  .facts { font-size:13px; color:var(--mute); margin-top:14px;
           padding-top:12px; border-top:1px solid var(--line); }
  .pair { display:grid; grid-template-columns:1fr 1fr; gap:16px;
          margin-top:4px; }
  .judge { border:1px solid var(--line); border-radius:6px; padding:16px;
           background:var(--card); display:flex; flex-direction:column; }
  .who { font-size:12px; text-transform:uppercase; letter-spacing:.06em;
         color:var(--mute); margin-bottom:8px; }
  .verdict { font-size:22px; font-weight:650; margin-bottom:10px; }
  .agent .verdict { color:var(--accent); }
  .orch  .verdict { color:var(--warm); }
  .why { font-size:14px; color:#444; flex:1; }
  button {
    font:inherit; font-size:14px; padding:9px 16px; margin-top:14px;
    border:1px solid var(--ink); background:var(--ink); color:#fff;
    border-radius:5px; cursor:pointer;
  }
  button.ghost { background:transparent; color:var(--ink); }
  button:hover { opacity:.85; }
  .other { margin-top:20px; padding-top:18px; border-top:1px solid var(--line); }
  .other h3 { font-size:13px; text-transform:uppercase; letter-spacing:.06em;
              color:var(--mute); font-weight:600; margin:0 0 10px; }
  .opts { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  label.opt { display:inline-flex; align-items:center; gap:6px;
              border:1px solid var(--line); border-radius:20px;
              padding:6px 14px; cursor:pointer; font-size:14px; }
  label.opt:has(input:checked) { border-color:var(--ink); background:#f0efed; }
  .idle { text-align:center; color:var(--mute); padding:70px 20px;
          font-size:15px; }
  .dot { display:inline-block; width:7px; height:7px; border-radius:50%;
         background:#5a9e5a; margin-right:7px; animation:p 1.6s infinite; }
  @keyframes p { 0%,100%{opacity:1} 50%{opacity:.25} }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>HOMAS &mdash; decisions pending</h1>
    <span id="count"></span>
  </header>
  <div id="root"></div>
</div>

<script>
let current = null;      // the escalation on screen
let shownAt = null;      // when it appeared, for decision_seconds

const esc = s => (s ?? "").replace(/[&<>]/g,
  c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));

function idle(n) {
  current = null;
  document.getElementById("count").textContent = "";
  document.getElementById("root").innerHTML =
    `<div class="idle"><span class="dot"></span>
     Nothing pending &mdash; the run is working.</div>`;
}

function render(it, waiting) {
  current = it;
  shownAt = Date.now();
  const c = it.context || {};
  const valid = c.valid || [];

  document.getElementById("count").textContent =
    waiting === 1 ? "1 waiting" : waiting + " waiting";

  document.getElementById("root").innerHTML = `
    <div class="card">
      <div class="meta">${esc(it.episode_id)} &middot; ${esc(it.label)}
        &middot; routed to ${esc(c.domain)}</div>
      <p class="summary">${esc(c.summary)}</p>
      <div class="desc">${esc(c.description) || "<em>No description.</em>"}</div>
      <div class="facts">${esc(c.issue_type)} &middot;
        reported ${esc(c.created)} &middot;
        ${c.has_attachment ? "attachment included" : "no attachment"}</div>
    </div>

    <div class="pair">
      <div class="judge agent">
        <div class="who">${esc(it.agent_name)}</div>
        <div class="verdict">${esc(it.agent_answer)}</div>
        <div class="why">${esc(it.agent_reasoning)}</div>
        <button onclick="send('${esc(it.agent_answer)}','accepted_agent')">
          Accept</button>
      </div>
      <div class="judge orch">
        <div class="who">${esc(it.orch_name)}</div>
        <div class="verdict">${esc(it.orch_answer)}</div>
        <div class="why">${esc(it.orch_reasoning)}</div>
        <button onclick="send('${esc(it.orch_answer)}','accepted_orchestrator')">
          Accept</button>
      </div>
    </div>

    <div class="card other">
      <h3>Or decide differently</h3>
      <div class="opts">
        ${valid.map(v => `<label class="opt">
            <input type="radio" name="own" value="${esc(v)}"> ${esc(v)}
          </label>`).join("")}
        <button class="ghost" onclick="sendOwn()">Submit</button>
      </div>
    </div>`;
}

function sendOwn() {
  const picked = document.querySelector('input[name="own"]:checked');
  if (!picked) { alert("Choose a value first."); return; }
  const v = picked.value;
  const action = v === current.agent_answer ? "accepted_agent"
               : v === current.orch_answer  ? "accepted_orchestrator"
               : "modified";
  send(v, action);
}

async function send(answer, action) {
  if (!current) return;
  const body = {
    id: current.id, answer, action,
    decision_seconds: (Date.now() - shownAt) / 1000
  };
  current = null;                       // stop double submission
  await fetch("/api/decide", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body)
  });
  poll();
}

async function poll() {
  try {
    const r = await fetch("/api/pending");
    if (!r.ok) throw new Error("server returned " + r.status);
    const d = await r.json();
    if (!d.item) { idle(); return; }
    // Re-rendering the same card would restart its timer, so leave it.
    if (!current || current.id !== d.item.id) render(d.item, d.waiting);
  } catch (e) {
    // Silence here cost an hour once: a missing table looked like an
    // empty queue. Say what went wrong.
    document.getElementById("root").innerHTML =
      `<div class="idle">Cannot read the approvals table.<br>
       <small>${esc(String(e))} &mdash; check the uvicorn log.</small></div>`;
  }
}

poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE