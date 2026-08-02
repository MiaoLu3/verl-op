"""Local Flask app for browsing agent trajectory dumps.

Supports two on-disk formats. The kind is auto-detected per run:

- **alfworld**: each file is a single JSON object, fields:
  ``request_id, gamefile, won, final_reward, num_turns,
  num_invalid_actions, turns (list with raw_response / <think>/<action>)``.
- **mini_swe**: each file is JSON-lines, one record per turn plus a
  trailing ``{"summary": true, ...}`` record. Turn fields:
  ``{turn, text, actions[], outputs[], returncodes[]}``. Summary fields:
  ``{instance_id, request_id, exit_status, reward_score, submission_chars}``.

Run:  python app.py [--port 5000]
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from flask import (
    Flask,
    abort,
    render_template,
    request,
    url_for,
)
from markupsafe import Markup

TRAJ_ROOT = Path("/scratch/m000069-pm05/miaolu/verl/trajectories")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Index cache
# ---------------------------------------------------------------------------
# Per-run index: list of small dicts, one per trajectory file (no turns,
# no full_decoded_sequence). Built on first request for that run.
# Structure:
#   _INDEX[run_name] = {
#       "built_at": float,
#       "entries": [ {..lightweight fields..}, ... ],
#   }
_INDEX: Dict[str, Dict[str, Any]] = {}
_INDEX_LOCK = threading.Lock()

# Aggregate stats for the home page. Built lazily per run too.
_AGG: Dict[str, Dict[str, Any]] = {}

LIGHT_KEYS = (
    "request_id",
    "gamefile",
    "won",
    "final_reward",
    "num_turns",
    "num_invalid_actions",
    "prompt_length_final",
    "response_length_final",
    "response_mask_1_count",
    "response_mask_0_count",
    "global_step",
    "validate",
)

# mini_swe-style light fields (sourced from the trailing summary line plus
# a non-summary-line count for num_turns).
LIGHT_KEYS_MINI_SWE = (
    "instance_id",
    "request_id",
    "exit_status",
    "reward_score",
    "submission_chars",
    "num_turns",
    "global_step",
    "validate",
)


def _detect_kind(run_dir: Path) -> str:
    """Return 'alfworld' or 'mini_swe' based on one sample file in run_dir.

    Heuristic: mini_swe JSONL has >1 JSON lines. Line 1 is EITHER
    ``{"kind": "initial", "messages": [...]}`` (new dumper) OR
    ``{"turn": N, "text": ...}`` (older dumper). Alfworld files are a
    single JSON object.
    """
    sample = next(run_dir.rglob("*.jsonl"), None)
    if sample is None:
        return "alfworld"
    try:
        with open(sample, "r") as f:
            first = f.readline()
            second = f.readline()
    except Exception:
        return "alfworld"
    if not second.strip():
        return "alfworld"
    try:
        first_obj = json.loads(first)
    except Exception:
        return "alfworld"
    if isinstance(first_obj, dict):
        if "turn" in first_obj or "summary" in first_obj:
            return "mini_swe"
        if first_obj.get("kind") == "initial":
            return "mini_swe"
    return "alfworld"


def _light_read_mini_swe(p: Path, run_dir: Path) -> Optional[Dict[str, Any]]:
    """Parse a mini_swe JSONL file's summary + turn count without loading text.

    Streams the file; only the trailing summary line is JSON-decoded. Turn
    count is the number of non-summary, non-``initial`` lines.
    """
    try:
        last_line = ""
        n_lines = 0
        has_initial = False
        has_summary = False
        with open(p, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                last_line = line
                n_lines += 1
        if not last_line:
            return None
        summary = json.loads(last_line)
        if summary.get("summary"):
            has_summary = True
        else:
            summary = {}
        # Cheap pass: check whether first line is the initial-messages record
        # so we can exclude it from the turn count.
        with open(p, "r") as f:
            first = f.readline()
        try:
            first_obj = json.loads(first)
            if isinstance(first_obj, dict) and first_obj.get("kind") == "initial":
                has_initial = True
        except Exception:
            pass
        n_turns = n_lines - (1 if has_summary else 0) - (1 if has_initial else 0)
    except Exception:
        return None
    entry: Dict[str, Any] = {k: summary.get(k) for k in LIGHT_KEYS_MINI_SWE}
    entry["num_turns"] = n_turns  # authoritative: count from file
    rel = str(p.relative_to(run_dir))
    entry["filename"] = rel
    entry["kind"] = "mini_swe"
    if entry.get("global_step") is None or entry.get("validate") is None:
        step, validate = _step_from_path(p, run_dir)
        if entry.get("global_step") is None:
            entry["global_step"] = step
        if entry.get("validate") is None:
            entry["validate"] = validate
    return entry


def _step_from_path(p: Path, run_dir: Path) -> tuple[Optional[int], bool]:
    """Parse ``step_<N>[_val]`` from the immediate parent of ``p``.

    Returns ``(step, validate)`` where step is None for legacy flat layouts.
    """
    try:
        rel = p.relative_to(run_dir).parts
    except ValueError:
        return None, False
    if len(rel) < 2:
        return None, False
    parent = rel[0]
    m = re.match(r"^step_(\d+)(_val)?$", parent)
    if not m:
        if parent == "step_unknown":
            return None, False
        if parent == "step_unknown_val":
            return None, True
        return None, False
    return int(m.group(1)), bool(m.group(2))


def _safe_run(run_name: str) -> Path:
    """Resolve a run name to a directory inside TRAJ_ROOT; guard traversal."""
    if not run_name or "/" in run_name or run_name.startswith("."):
        abort(400, "bad run name")
    run_dir = (TRAJ_ROOT / run_name).resolve()
    try:
        run_dir.relative_to(TRAJ_ROOT.resolve())
    except ValueError:
        abort(400, "path escapes traj root")
    if not run_dir.is_dir():
        abort(404, "run not found")
    return run_dir


def _light_read(p: Path, run_dir: Path) -> Optional[Dict[str, Any]]:
    """Read one trajectory file, return only the lightweight top-level fields.

    Uses json.load; the files are single-object JSON so this is fine.
    Returns None on read/parse failure.
    """
    try:
        with open(p, "r") as f:
            data = json.load(f)
    except Exception:
        return None
    entry = {k: data.get(k) for k in LIGHT_KEYS}
    entry["kind"] = "alfworld"
    # relpath (e.g. "step_46/abc.jsonl") is the URL-friendly handle;
    # also fill step/validate from the parent dir when the file itself
    # predates the global_step field.
    rel = str(p.relative_to(run_dir))
    entry["filename"] = rel
    if entry.get("global_step") is None or entry.get("validate") is None:
        step, validate = _step_from_path(p, run_dir)
        if entry.get("global_step") is None:
            entry["global_step"] = step
        if entry.get("validate") is None:
            entry["validate"] = validate
    return entry


def _build_index(run_name: str) -> Dict[str, Any]:
    """Build (or reuse) the index for a single run. Thread-safe."""
    with _INDEX_LOCK:
        if run_name in _INDEX:
            return _INDEX[run_name]

    run_dir = _safe_run(run_name)
    kind = _detect_kind(run_dir)
    reader = _light_read_mini_swe if kind == "mini_swe" else _light_read
    # Recursive: handles both flat legacy layout and new step_<N>/ layout.
    files = sorted(run_dir.rglob("*.jsonl"))
    entries: List[Dict[str, Any]] = []
    t0 = time.time()
    for p in files:
        e = reader(p, run_dir)
        if e is not None:
            entries.append(e)
    elapsed = time.time() - t0

    # Aggregates — two flavors depending on kind.
    n = len(entries)
    if kind == "mini_swe":
        solved_n = sum(1 for e in entries if (e.get("reward_score") or 0) > 0.5)
        mean_turns = (
            sum((e.get("num_turns") or 0) for e in entries) / n if n else 0.0
        )
        mean_sub_chars = (
            sum((e.get("submission_chars") or 0) for e in entries) / n
            if n
            else 0.0
        )
        agg = {
            "kind": kind,
            "count": n,
            "won": solved_n,
            "win_rate": (solved_n / n) if n else 0.0,
            "mean_turns": mean_turns,
            "mean_sub_chars": mean_sub_chars,
            "build_secs": elapsed,
        }
    else:
        won_n = sum(1 for e in entries if e.get("won"))
        mean_turns = (
            sum((e.get("num_turns") or 0) for e in entries) / n if n else 0.0
        )
        mean_invalid = (
            sum((e.get("num_invalid_actions") or 0) for e in entries) / n
            if n
            else 0.0
        )
        agg = {
            "kind": kind,
            "count": n,
            "won": won_n,
            "win_rate": (won_n / n) if n else 0.0,
            "mean_turns": mean_turns,
            "mean_invalid": mean_invalid,
            "build_secs": elapsed,
        }

    with _INDEX_LOCK:
        _INDEX[run_name] = {"built_at": time.time(), "entries": entries, "kind": kind}
        _AGG[run_name] = agg
    return _INDEX[run_name]


def _get_agg(run_name: str) -> Optional[Dict[str, Any]]:
    return _AGG.get(run_name)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.route("/")
def home():
    if not TRAJ_ROOT.is_dir():
        abort(500, f"TRAJ_ROOT does not exist: {TRAJ_ROOT}")
    runs = sorted(
        [p.name for p in TRAJ_ROOT.iterdir() if p.is_dir()],
        reverse=True,
    )
    # Lightweight: for each run, file count via glob (cheap) + cached aggs.
    rows = []
    for r in runs:
        run_dir = TRAJ_ROOT / r
        try:
            file_count = sum(1 for _ in run_dir.rglob("*.jsonl"))
        except Exception:
            file_count = 0
        agg = _get_agg(r)
        # Parse date + job id from the run name suffix (mini_swe_smoke_<jid>_<yyyymmdd>_<hhmmss>),
        # falling back to ALFWorld-style (<...>_<yyyymmdd>_<hhmmss>) when no job id is present.
        job_id = ""
        date_display = ""
        m = re.search(r"(?:_(\d{5,}))?_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})$", r)
        if m:
            if m.group(1):
                job_id = m.group(1)
            date_display = f"{m.group(2)}-{m.group(3)}-{m.group(4)} {m.group(5)}:{m.group(6)}"
        rows.append(
            {
                "name": r,
                "file_count": file_count,
                "agg": agg,
                "job_id": job_id,
                "date_display": date_display,
            }
        )
    return render_template("home.html", rows=rows, traj_root=str(TRAJ_ROOT))


@app.route("/run/<run_name>/index")
def build_run_index(run_name: str):
    """Force-build index for a run (used by home 'Index' button)."""
    _build_index(run_name)
    return ("", 204)


@app.route("/run/<run_name>/")
def run_view(run_name: str):
    _safe_run(run_name)
    idx = _build_index(run_name)
    entries = idx["entries"]
    kind = idx.get("kind", "alfworld")

    # Filters
    won_filter = request.args.get("won", "all")  # all | won | lost
    if kind == "mini_swe":
        if won_filter == "won":
            entries = [e for e in entries if (e.get("reward_score") or 0) > 0.5]
        elif won_filter == "lost":
            entries = [e for e in entries if (e.get("reward_score") or 0) <= 0.5]
    else:
        if won_filter == "won":
            entries = [e for e in entries if e.get("won")]
        elif won_filter == "lost":
            entries = [e for e in entries if not e.get("won")]

    # Sort — different key allow-list per kind.
    sort_key = request.args.get("sort", None)
    sort_dir = request.args.get("dir", "asc")
    if kind == "mini_swe":
        allowed = {
            "instance_id",
            "exit_status",
            "reward_score",
            "num_turns",
            "submission_chars",
            "request_id",
        }
        default_sort = "instance_id"
    else:
        allowed = {
            "request_id",
            "gamefile",
            "won",
            "final_reward",
            "num_turns",
            "num_invalid_actions",
        }
        default_sort = "request_id"
    if sort_key not in allowed:
        sort_key = default_sort

    def _key(e):
        v = e.get(sort_key)
        if sort_key == "gamefile":
            v = os.path.basename(v or "")
        if v is None:
            return (1, "")
        return (0, v)

    entries = sorted(entries, key=_key, reverse=(sort_dir == "desc"))

    # Paginate
    try:
        page = max(1, int(request.args.get("page", 1)))
    except ValueError:
        page = 1
    per_page = 50
    total = len(entries)
    total_pages = max(1, (total + per_page - 1) // per_page)
    page = min(page, total_pages)
    start = (page - 1) * per_page
    page_entries = entries[start : start + per_page]

    if kind == "alfworld":
        for e in page_entries:
            e["_gamefile_base"] = os.path.basename(e.get("gamefile") or "")

    return render_template(
        "run.html",
        run_name=run_name,
        kind=kind,
        agg=_get_agg(run_name),
        entries=page_entries,
        page=page,
        total_pages=total_pages,
        total=total,
        won_filter=won_filter,
        sort_key=sort_key,
        sort_dir=sort_dir,
        run_meta=_load_run_meta(run_name) if kind == "mini_swe" else {},
    )


# Raw response rendering ----------------------------------------------------
# We escape once (HTML-safe) then swap in the colored <think>/<action> blocks.
# _THINK_RE and _ACTION_RE run on already-escaped text, so we look for the
# escaped forms (&lt;think&gt;, etc).

_THINK_RE = re.compile(
    r"&lt;think&gt;(.*?)&lt;/think&gt;", flags=re.DOTALL
)
_ACTION_RE = re.compile(
    r"&lt;action&gt;(.*?)&lt;/action&gt;", flags=re.DOTALL
)
_OPEN_THINK_RE = re.compile(r"&lt;think&gt;")
_CLOSE_THINK_RE = re.compile(r"&lt;/think&gt;")


def render_raw_response(raw: str) -> Tuple[str, bool]:
    """Return (html, truncated_mid_think) for a raw_response string."""
    escaped = html.escape(raw or "")
    n_open = len(_OPEN_THINK_RE.findall(escaped))
    n_close = len(_CLOSE_THINK_RE.findall(escaped))
    truncated = n_open > n_close

    def _repl_think(m: re.Match) -> str:
        inner = m.group(1)
        return f'<span class="think">&lt;think&gt;{inner}&lt;/think&gt;</span>'

    def _repl_action(m: re.Match) -> str:
        inner = m.group(1)
        return f'<span class="action">&lt;action&gt;{inner}&lt;/action&gt;</span>'

    out = _THINK_RE.sub(_repl_think, escaped)
    out = _ACTION_RE.sub(_repl_action, out)

    # If truncated, wrap any dangling open <think>...EOF into a think span.
    if truncated:
        # Find last unclosed <think>: all <think> positions minus matched ones.
        last_open = None
        for m in _OPEN_THINK_RE.finditer(out):
            last_open = m
        if last_open is not None:
            # Only wrap if it's not already inside a rendered span
            # (simple heuristic: the matched &lt;think&gt; is still literal).
            pre = out[: last_open.start()]
            tail = out[last_open.start() :]
            tail = (
                '<span class="think think-truncated">' + tail + "</span>"
            )
            out = pre + tail

    return out, truncated


_BASH_OPEN_RE = re.compile(r"### BEGIN BASH COMMAND ###")
_BASH_CLOSE_RE = re.compile(r"### END BASH COMMAND ###")
_FINAL_MARKER_RE = re.compile(r"### MINI_SWE_AGENT_FINAL_OUTPUT ###")


def render_mini_swe_text(text: str) -> str:
    """HTML-escape the text and highlight BASH COMMAND / FINAL OUTPUT markers.

    Operates on already-escaped text so the replacement markers are literal.
    """
    escaped = html.escape(text or "")
    escaped = _BASH_OPEN_RE.sub(
        '<span class="bash-marker">### BEGIN BASH COMMAND ###</span>',
        escaped,
    )
    escaped = _BASH_CLOSE_RE.sub(
        '<span class="bash-marker">### END BASH COMMAND ###</span>',
        escaped,
    )
    escaped = _FINAL_MARKER_RE.sub(
        '<span class="final-marker">### MINI_SWE_AGENT_FINAL_OUTPUT ###</span>',
        escaped,
    )
    return escaped


@app.route("/run/<run_name>/traj/<path:filename>")
def traj_view(run_name: str, filename: str):
    run_dir = _safe_run(run_name)
    if not filename.endswith(".jsonl") or ".." in filename.split("/"):
        abort(400, "bad filename")
    path = (run_dir / filename).resolve()
    try:
        path.relative_to(run_dir.resolve())
    except ValueError:
        abort(400, "path escape")
    if not path.is_file():
        abort(404, "trajectory not found")

    kind = _build_index(run_name).get("kind", "alfworld")

    if kind == "mini_swe":
        return _traj_view_mini_swe(run_name, filename, path)

    with open(path, "r") as f:
        data = json.load(f)

    show_full = request.args.get("full") == "1"
    full_seq = data.pop("full_decoded_sequence", None) if not show_full else (
        data.get("full_decoded_sequence")
    )
    full_seq_len = len(full_seq) if show_full and full_seq else None

    # Pre-render each turn's raw_response HTML (Markup so Jinja doesn't
    # escape it again).
    for t in data.get("turns", []):
        raw = t.get("raw_response", "") or ""
        body, trunc = render_raw_response(raw)
        t["_raw_html"] = Markup(body)
        t["_truncated_think"] = trunc

    # Decide prev/next for nav inside the currently-cached (filtered) list
    # skipped for simplicity -- user can go back.

    return render_template(
        "traj.html",
        run_name=run_name,
        filename=filename,
        data=data,
        show_full=show_full,
        full_seq=full_seq,
        full_seq_len=full_seq_len,
    )


def _load_run_meta(run_name: str) -> Dict[str, Any]:
    """Extract training-run parameters by parsing the SLURM log's CLI.

    Trajectory dirs follow the pattern ``<prefix>_<jobid>_<timestamp>``; we
    pull ``<jobid>`` and grep the matching ``slurm-*-<jobid>.out`` file for
    the ``python3 -m verl.trainer.main_ppo ...`` invocation, extracting
    useful hydra overrides.

    Returns ``{}`` if anything fails (unknown layout, missing log, etc.).
    Cached per-run.
    """
    if run_name in _RUN_META_CACHE:
        return _RUN_META_CACHE[run_name]
    meta: Dict[str, Any] = {}
    m = re.search(r"(\d{5,})_\d{8}_\d{6}$", run_name)
    if m:
        jobid = m.group(1)
        meta["job_id"] = jobid
        # CLI args land in .err (via `set -x`) while human-readable headers
        # land in .out. Parse both so model / batch-size / etc. come from the
        # actual command, header-style "Node:" / "GPUs:" / training wall come
        # from the stdout banner.
        verl_root = Path("/scratch/m000069-pm05/miaolu/verl")
        out_log = next(verl_root.glob(f"slurm-*-{jobid}.out"), None)
        err_log = next(verl_root.glob(f"slurm-*-{jobid}.err"), None)
        # Order matters: parse .err first so CLI kwargs win, then overlay
        # headers from .out (which carries Node:, GPUs:, Training Progress:).
        if err_log is not None:
            meta.update(_parse_main_ppo_cli(err_log))
        if out_log is not None:
            out_meta = _parse_main_ppo_cli(out_log)
            # Preserve anything already captured from .err; fill gaps from .out.
            for k, v in out_meta.items():
                meta.setdefault(k, v)
            meta["slurm_log"] = str(out_log)
        elif err_log is not None:
            meta["slurm_log"] = str(err_log)
    _RUN_META_CACHE[run_name] = meta
    return meta


_RUN_META_CACHE: Dict[str, Dict[str, Any]] = {}

_META_KEYS = (
    ("model", r"actor_rollout_ref\.model\.path=(\S+)"),
    ("experiment_name", r"trainer\.experiment_name=(\S+)"),
    ("train_batch_size", r"data\.train_batch_size=(\S+)"),
    ("rollout_n", r"actor_rollout_ref\.rollout\.n=(\S+)"),
    ("num_workers", r"actor_rollout_ref\.rollout\.agent\.num_workers=(\S+)"),
    ("tensor_model_parallel_size", r"actor_rollout_ref\.rollout\.tensor_model_parallel_size=(\S+)"),
    ("n_gpus_per_node", r"trainer\.n_gpus_per_node=(\S+)"),
    ("total_training_steps", r"trainer\.total_training_steps=(\S+)"),
    ("max_prompt_length", r"data\.max_prompt_length=(\S+)"),
    ("max_response_length", r"data\.max_response_length=(\S+)"),
    ("max_model_len", r"actor_rollout_ref\.rollout\.max_model_len=(\S+)"),
    ("gpu_memory_utilization", r"actor_rollout_ref\.rollout\.gpu_memory_utilization=(\S+)"),
    ("max_assistant_turns", r"actor_rollout_ref\.rollout\.multi_turn\.max_assistant_turns=(\S+)"),
    ("learning_rate", r"actor_rollout_ref\.actor\.optim\.lr=(\S+)"),
    ("kl_loss_coef", r"actor_rollout_ref\.actor\.kl_loss_coef=(\S+)"),
    ("adv_estimator", r"algorithm\.adv_estimator=(\S+)"),
)


def _parse_main_ppo_cli(log_path: Path) -> Dict[str, Any]:
    """Best-effort parse of the python3 -m verl.trainer.main_ppo CLI line."""
    out: Dict[str, Any] = {}
    try:
        text = log_path.read_text(errors="replace")
    except Exception:
        return out
    # Optional: extract node + start timestamp for display.
    m = re.search(r"Node:\s*(\S+)", text)
    if m: out["node"] = m.group(1)
    m = re.search(r"GPUs:\s*(\S+)", text)
    if m: out["gpus_visible"] = m.group(1)
    # Parse the CLI kwargs.
    for key, pat in _META_KEYS:
        m = re.search(pat, text)
        if m:
            out[key] = m.group(1)
    # Also pick up the wall clock elapsed from the "Training Progress: 100%"
    # marker, if present, as a rough training-time indicator.
    m = re.search(r"Training Progress:\s*100%\|[^\|]+\|\s*\d+/\d+\s*\[(\d+:\d+:?\d*)", text)
    if m: out["training_wall"] = m.group(1)
    return out


# Legacy-dump helpers: reconstruct initial system+user messages that older
# mini_swe dumps didn't record. Uses the vendored swebench_v2.yaml and the
# instance's problem_statement from the SWE-bench-Lite HF dataset.

_SWEBENCH_CFG_PATH = Path(
    "/scratch/m000069-pm05/miaolu/verl/recipe/mini_swe/configs/swebench_v2.yaml"
)
_SWEBENCH_CFG_CACHE: Optional[Dict[str, Any]] = None
_PROBLEM_STATEMENT_CACHE: Dict[str, Optional[str]] = {}
_HF_LOAD_ATTEMPTED = False


def _load_swebench_cfg() -> Dict[str, Any]:
    global _SWEBENCH_CFG_CACHE
    if _SWEBENCH_CFG_CACHE is not None:
        return _SWEBENCH_CFG_CACHE
    try:
        import yaml  # PyYAML ships with verl env
        with open(_SWEBENCH_CFG_PATH, "r") as f:
            _SWEBENCH_CFG_CACHE = yaml.safe_load(f) or {}
    except Exception:
        _SWEBENCH_CFG_CACHE = {}
    return _SWEBENCH_CFG_CACHE


def _populate_problem_statements() -> None:
    """Best-effort: load SWE-bench-Lite problem_statements once."""
    global _HF_LOAD_ATTEMPTED
    if _HF_LOAD_ATTEMPTED:
        return
    _HF_LOAD_ATTEMPTED = True
    try:
        from datasets import load_dataset
        ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
        for r in ds:
            _PROBLEM_STATEMENT_CACHE[r["instance_id"]] = r.get("problem_statement")
    except Exception:
        # Network / datasets package unavailable — fall back to None per-id.
        pass


def _reconstruct_initial_messages(instance_id: str) -> Optional[List[Dict[str, Any]]]:
    """Re-render ``[system, user]`` for a legacy dump missing initial_messages.

    Returns None on failure (template missing, or Jinja2 missing).
    """
    cfg = _load_swebench_cfg()
    agent = cfg.get("agent", {})
    system_tpl = agent.get("system_template") or ""
    instance_tpl = agent.get("instance_template") or ""
    if not (system_tpl or instance_tpl):
        return None
    _populate_problem_statements()
    problem_statement = _PROBLEM_STATEMENT_CACHE.get(instance_id)
    if problem_statement is None:
        problem_statement = (
            f"(problem_statement for '{instance_id}' not loaded — "
            "HF dataset unavailable)"
        )
    try:
        from jinja2 import Environment, StrictUndefined
        je = Environment(undefined=StrictUndefined, autoescape=False)
        system_rendered = je.from_string(system_tpl).render() if system_tpl else ""
        instance_rendered = (
            je.from_string(instance_tpl).render(
                task=problem_statement, cwd="/testbed", env={}
            )
            if instance_tpl
            else ""
        )
    except Exception:
        system_rendered = system_tpl
        instance_rendered = (
            f"{instance_tpl}\n\n--- problem_statement ---\n{problem_statement}"
        )
    out: List[Dict[str, Any]] = []
    if system_rendered.strip():
        out.append({"role": "system", "content": system_rendered})
    if instance_rendered.strip():
        out.append({"role": "user", "content": instance_rendered})
    return out or None


def _reconstruct_obs_text(turn: Dict[str, Any]) -> str:
    """Fallback: for old dumps that didn't include obs_text, approximate it.

    Uses the same format ``MiniSweAgentLoop._format_observation`` produces.
    Returns "" if there are no outputs (i.e. nudge path; we cannot reconstruct
    the exact nudge message).
    """
    actions = turn.get("actions") or []
    outputs = turn.get("outputs") or []
    rcs = turn.get("returncodes") or []
    if not outputs:
        return ""
    parts = []
    for i, (cmd, out) in enumerate(zip(actions, outputs), start=1):
        rc = rcs[i - 1] if i - 1 < len(rcs) else None
        parts.append(
            f"[Command {i} / returncode={rc}]\n"
            f"$ {cmd}\n"
            f"{(out or '').rstrip()}"
        )
    return "\n\n".join(parts) + "\n"


def _traj_view_mini_swe(run_name: str, filename: str, path: Path):
    """Render a mini_swe JSONL trajectory as a rollout-style conversation."""
    initial_messages: List[Dict[str, Any]] = []
    turns: List[Dict[str, Any]] = []
    summary: Optional[Dict[str, Any]] = None
    try:
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("summary"):
                    summary = rec
                elif rec.get("kind") == "initial":
                    initial_messages = rec.get("messages") or []
                else:
                    turns.append(rec)
    except Exception as e:
        abort(500, f"failed to parse mini_swe JSONL: {e}")

    # Build a single chronological conversation of message-turns.
    # Order:
    #   1. Each initial_messages entry (system / user). For legacy dumps that
    #      didn't record these, re-render from the vendored swebench_v2.yaml +
    #      the HF dataset's problem_statement.
    #   2. For each turn N: assistant(turn.text) → user(turn.obs_text).
    #      If the turn emitted a FINAL marker (turn.final), it's the terminal
    #      assistant message with no following user message.
    initial_reconstructed = False
    initial_n_tokens: Optional[int] = None
    # Re-scan the file once for the initial-record's n_tokens (not otherwise
    # surfaced). Cheap: only the first JSON object.
    try:
        with open(path, "r") as f:
            first = f.readline()
        if first.strip():
            first_obj = json.loads(first)
            if isinstance(first_obj, dict) and first_obj.get("kind") == "initial":
                initial_n_tokens = first_obj.get("n_tokens")
    except Exception:
        pass
    if not initial_messages and summary and summary.get("instance_id"):
        recon = _reconstruct_initial_messages(summary["instance_id"])
        if recon:
            initial_messages = recon
            initial_reconstructed = True
    convo: List[Dict[str, Any]] = []
    # When we have an exact n_tokens_initial for the whole ``system+user``
    # prefix (new dumps), attribute it to the LAST initial message so the
    # header shows a real token count somewhere. Older dumps don't have it.
    for idx, m in enumerate(initial_messages):
        is_last_initial = idx == len(initial_messages) - 1
        convo.append({
            "role": m.get("role", "user"),
            "kind": "initial",
            "text_html": Markup(render_mini_swe_text(m.get("content") or "")),
            "len": len(m.get("content") or ""),
            "n_tokens": initial_n_tokens if is_last_initial else None,
            "n_tokens_aggregate": bool(is_last_initial and initial_n_tokens),
            "reconstructed": initial_reconstructed,
        })
    for t in turns:
        turn_idx = t.get("turn")
        text = t.get("text") or ""
        convo.append({
            "role": "assistant",
            "kind": "turn",
            "turn": turn_idx,
            "text_html": Markup(render_mini_swe_text(text)),
            "len": len(text),
            "n_tokens": t.get("n_tokens_assistant"),
            "n_actions": len(t.get("actions") or []),
            "submitted": "final" in t,
            "final_submission": t.get("final"),
        })
        # obs_text is the exact next user message (new dumps). Old dumps
        # don't have it; reconstruct from outputs for parity.
        obs_text = t.get("obs_text")
        if obs_text is None:
            obs_text = _reconstruct_obs_text(t)
            obs_reconstructed = True
        else:
            obs_reconstructed = False
        if "final" in t:
            # Terminal turn — no user response is sent back.
            continue
        convo.append({
            "role": "user",
            "kind": "obs",
            "turn": turn_idx,
            "text_html": Markup(html.escape(obs_text or "")),
            "len": len(obs_text or ""),
            "n_tokens": t.get("n_tokens_obs"),
            "n_outputs": len(t.get("outputs") or []),
            "reconstructed": obs_reconstructed,
            "returncodes": t.get("returncodes") or [],
        })

    return render_template(
        "traj_mini_swe.html",
        run_name=run_name,
        filename=filename,
        summary=summary or {},
        convo=convo,
        has_initial_messages=bool(initial_messages),
        initial_reconstructed=initial_reconstructed,
    )


# ---------------------------------------------------------------------------
# Jinja filters
# ---------------------------------------------------------------------------


@app.template_filter("basename")
def _basename_filter(p: str) -> str:
    return os.path.basename(p or "")


@app.template_filter("pct")
def _pct_filter(v: Optional[float]) -> str:
    if v is None:
        return "-"
    return f"{v * 100:.1f}%"


@app.template_filter("round2")
def _round2(v: Any) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.2f}"
    except Exception:
        return str(v)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
