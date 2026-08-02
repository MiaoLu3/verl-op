"""Upload a merged-HF checkpoint folder to a HuggingFace Hub repo.

Reads all auth + repo settings from environment variables so no secrets
are ever stored on disk:

    HF_TOKEN     write-scope HF token (required if not already `hf auth login`'d)
    HF_REPO      target repo, e.g. "MiaoLu3/qwen3-8b-alfworld-rl-step570" (required)
    HF_PRIVATE   "true"/"false" -- create the repo private (default: true)
    LOCAL_DIR    path to the merged-HF folder to upload
                 (default: <repo>/checkpoints/merged_hf/qwen3_8b_rl_step570)
    COMMIT_MSG   commit message for this upload
                 (default: "upload qwen3-8b-rl alfworld step570 ckpt")
    WRITE_README "true"/"false" -- write a minimal README.md if missing
                 (default: true)

Usage:
    HF_TOKEN=hf_xxx HF_REPO=MiaoLu3/qwen3-8b-alfworld-rl-step570 HF_PRIVATE=true \\
        python -m recipe.alfworld.upload_ckpt_to_hf

Resumable: huggingface_hub's upload_large_folder does multi-part chunked
uploads with resume-on-failure, so re-running picks up where it left off.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, create_repo, whoami


def _bool_env(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "t")


DEFAULT_LOCAL_DIR = "/scratch/m000069-pm05/miaolu/verl/checkpoints/merged_hf/qwen3_8b_rl_step570"

DEFAULT_README = """\
---
library_name: transformers
license: apache-2.0
base_model: Qwen/Qwen3-8B
pipeline_tag: text-generation
tags:
- agent
- alfworld
- reinforcement-learning
- qwen3
---

# Qwen3-8B ALFWorld RL (step 570)

Qwen3-8B fine-tuned with reinforcement learning on the ALFWorld text-world
benchmark. This is a snapshot at training step 570.

* **Base model:** [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
* **Task:** ALFWorld (TextWorld variant; 6 task types, valid_seen / valid_unseen)
* **Training step:** 570
* **Validation success rate (valid_seen, T=0.4, 8 rollouts/game):** ~0.957
* **Inference:** Qwen3 chat template with thinking enabled (`enable_thinking=True`).
  The model reasons inside `<think>...</think>` and emits the chosen action
  inside `<action>...</action>` tags, conditioned on the current observation
  and admissible-action list.
* **Tokenizer:** identical to `Qwen/Qwen3-8B` (vocab 151643).

## Intended use

Distillation source for smaller students (Qwen3-0.6B / Qwen2.5-0.5B), and
as a strong baseline for ALFWorld policy work. Released alongside the
training recipe at <https://github.com/MiaoLu3/verl>.
"""


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    repo = os.environ.get("HF_REPO")
    if not repo:
        sys.exit("HF_REPO env var is required (e.g. HF_REPO=MiaoLu3/qwen3-8b-alfworld-rl-step570)")
    private = _bool_env("HF_PRIVATE", True)
    local_dir = os.environ.get("LOCAL_DIR", DEFAULT_LOCAL_DIR)
    commit_msg = os.environ.get("COMMIT_MSG", "upload qwen3-8b-rl alfworld step570 ckpt")
    write_readme = _bool_env("WRITE_README", True)

    local_path = Path(local_dir).resolve()
    if not local_path.is_dir():
        sys.exit(f"LOCAL_DIR is not a directory: {local_path}")

    files = sorted(p.name for p in local_path.iterdir() if p.is_file())
    total_bytes = sum(p.stat().st_size for p in local_path.iterdir() if p.is_file())
    print(f"[upload] local_dir      = {local_path}")
    print(f"[upload]   files = {len(files)}  total_size = {total_bytes / 1024 ** 3:.2f} GB")
    print(f"[upload]   contents (first 12): {files[:12]}{'...' if len(files) > 12 else ''}")
    print(f"[upload] target repo    = {repo}")
    print(f"[upload] private        = {private}")
    print(f"[upload] commit message = {commit_msg!r}")
    print(f"[upload] write_readme   = {write_readme}")
    print()

    api = HfApi(token=token)
    try:
        me = api.whoami()
        print(f"[upload] auth ok: logged in as {me.get('name')!r} (orgs: "
              f"{[o['name'] for o in me.get('orgs', [])]})")
    except Exception as e:
        sys.exit(
            f"[upload] HF auth failed: {type(e).__name__}: {e}\n"
            "Set HF_TOKEN=<write-scope token> or run `hf auth login` first."
        )

    # Create or get the repo.
    try:
        info = create_repo(
            repo_id=repo,
            repo_type="model",
            private=private,
            exist_ok=True,
            token=token,
        )
        print(f"[upload] repo ready: {info.url}")
    except Exception as e:
        sys.exit(f"[upload] create_repo failed: {type(e).__name__}: {e}")

    # Optionally drop in a README.md if the repo doesn't have one already
    # AND the local folder doesn't carry one.
    readme_local = local_path / "README.md"
    if write_readme and not readme_local.exists():
        existing = []
        try:
            existing = api.list_repo_files(repo_id=repo, repo_type="model", token=token)
        except Exception:
            existing = []
        if "README.md" not in existing:
            print(f"[upload] writing default README.md -> {readme_local}")
            readme_local.write_text(DEFAULT_README)

    print(f"[upload] starting upload_large_folder ... (multi-part, resumable)")
    api.upload_large_folder(
        folder_path=str(local_path),
        repo_id=repo,
        repo_type="model",
    )
    print(f"[upload] done.")
    print(f"[upload] view at: https://huggingface.co/{repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
