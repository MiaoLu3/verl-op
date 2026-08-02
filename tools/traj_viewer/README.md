# Trajectory Viewer

Local Flask app for browsing agent trajectory dumps under
`/scratch/m000069-pm05/miaolu/verl/trajectories/`.

Supports two on-disk formats (auto-detected per run directory):

- **alfworld** — one JSON object per file (`raw_response`, `<think>`/`<action>` tags, `gamefile`, `won`, `final_reward`).
- **mini_swe** — JSON-lines per file; each line is a turn record
  (`{turn, text, actions, outputs, returncodes}`) ending with a
  `{"summary": true, instance_id, request_id, exit_status, reward_score, submission_chars}`.

## Run

```bash
# Conda env that already has flask installed:
conda activate /scratch/m000069-pm05/miaolu/conda_env/verl-agent
# (or: pip install flask)

cd /scratch/m000069-pm05/miaolu/verl/tools/traj_viewer
python app.py --port 5000
```

The app binds to `127.0.0.1:5000` (localhost only).

## Access from your laptop

SSH tunnel:

```bash
ssh -L 5000:localhost:5000 <cluster>
# then in a browser: http://localhost:5000
```

## Pages

- `/` — list of all run directories (auto-detected kind shown per row)
- `/run/<run_name>/` — paginated, filterable, sortable trajectory table
  (50/page). Columns and filters adapt to the run's kind:
  - alfworld: request_id / gamefile / won / final_reward / num_turns / invalid
  - mini_swe: instance_id / request_id / exit_status / reward / num_turns / sub_chars
- `/run/<run_name>/traj/<filename>` — full trajectory detail with every turn.
  - alfworld: `<think>` blocks shown in muted italic, `<action>` blocks highlighted;
    warning banner if the response was truncated mid-`<think>`.
    `full_decoded_sequence` only loads on demand.
  - mini_swe: each turn shows the assistant text with
    `### BEGIN BASH COMMAND ###`/`### END BASH COMMAND ###`/`### MINI_SWE_AGENT_FINAL_OUTPUT ###`
    markers highlighted, then collapsible sections for parsed actions and
    per-action bash outputs (with return codes).

## Caching

First open of a run indexes all `*.jsonl` files in that directory (only
top-level fields are read; the heavy `turns` / `full_decoded_sequence`
lists are skipped). For ~8k files expect ~30-60s. Subsequent opens and
pagination are instant. The cache is per-process in memory; restart the
app to rebuild.

## Deps

- `flask` (only external dep)

## Stack

Python + Flask + Jinja2 + vanilla HTML/CSS. No build step, no JS
framework.
