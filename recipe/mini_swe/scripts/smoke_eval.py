"""Eval-only smoke: feed the dataset's gold ``patch`` to :func:`score_patch`
and assert the reward comes out to 1.0.

This isolates the new eval pipeline (official ``MAP_REPO_TO_PARSER`` +
``MAP_REPO_VERSION_TO_SPECS`` + START/END markers + install re-run + gold
``test_patch`` application) from the agent rollout so a regression in the
reward path is easy to attribute.

Usage::

    SIF_CACHE_DIR=/path/to/sifs python -m recipe.mini_swe.scripts.smoke_eval \\
        --instance-id django__django-11099 \\
        --instance-id astropy__astropy-12907

Each instance must have its SIF in ``$SIF_CACHE_DIR``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

from datasets import load_dataset

from recipe.mini_swe.environments.apptainer import ApptainerEnvironment
from recipe.mini_swe.reward import score_patch


def _row_for(instance_id: str) -> dict:
    """Load the matching SWE-bench-Lite row, or fall back to SWE-bench-Full
    if the instance isn't in Lite (e.g. when smoke-testing on a non-Lite id).
    """
    for hf_name in ("princeton-nlp/SWE-bench_Lite", "princeton-nlp/SWE-bench"):
        ds = load_dataset(hf_name, split="test")
        hits = [r for r in ds if r["instance_id"] == instance_id]
        if hits:
            return hits[0]
    raise KeyError(f"instance_id={instance_id!r} not found in SWE-bench Lite/Full")


def smoke_one(instance_id: str, sif_cache_dir: str, timeout_s: int) -> bool:
    print(f"\n========== {instance_id} ==========", flush=True)
    sif_path = os.path.join(sif_cache_dir, f"{instance_id}.sif")
    if not os.path.isfile(sif_path):
        print(f"  SKIP: no SIF at {sif_path}", flush=True)
        return False

    row = _row_for(instance_id)
    repo = row["repo"]
    version = str(row.get("version", ""))
    base_commit = row["base_commit"]
    test_patch = row.get("test_patch", "") or ""
    gold_patch = row["patch"]
    fail_to_pass = (
        row["FAIL_TO_PASS"]
        if isinstance(row["FAIL_TO_PASS"], list)
        else __import__("json").loads(row["FAIL_TO_PASS"])
    )
    pass_to_pass = (
        row["PASS_TO_PASS"]
        if isinstance(row["PASS_TO_PASS"], list)
        else __import__("json").loads(row["PASS_TO_PASS"])
    )
    print(f"  repo={repo}  version={version}  base={base_commit[:12]}", flush=True)
    print(
        f"  F2P={len(fail_to_pass)}  P2P={len(pass_to_pass)}  "
        f"test_patch={len(test_patch)} bytes  gold_patch={len(gold_patch)} bytes",
        flush=True,
    )

    env = ApptainerEnvironment(sif_path=sif_path, timeout=timeout_s)
    try:
        t0 = time.time()
        reward = score_patch(
            gold_patch,
            env,
            base_commit,
            fail_to_pass,
            pass_to_pass,
            repo,
            version,
            test_patch=test_patch,
        )
        elapsed = time.time() - t0
        print(f"  reward = {reward}   ({elapsed:.1f}s)", flush=True)

        # On failure, re-run the combined command via the same env and dump
        # everything we'd need to attribute the 0.0: directives, test cmd,
        # slice of captured output, parser status_map, and which F2P/P2P
        # ids weren't PASSED.
        if reward != 1.0:
            from recipe.mini_swe.dataset_adapters.swe_bench_runners import (
                parse_log,
                PASSED,
                START_TEST_OUTPUT,
                END_TEST_OUTPUT,
            )
            from recipe.mini_swe.reward import (
                _build_combined_command,
                _slice_test_output,
            )
            from swebench.harness.test_spec.python import get_test_directives

            instance = {"repo": repo, "test_patch": test_patch}
            directives = get_test_directives(instance)
            print(f"  --- DEBUG (reward != 1.0) ---", flush=True)
            print(f"  test_directives ({len(directives)}): {directives}", flush=True)

            cmd = _build_combined_command(repo, version, test_patch)
            print(f"  combined cmd (first 500): {cmd[:500]}", flush=True)
            r = env.execute({"command": cmd, "timeout": timeout_s})
            out = r["output"]
            print(
                f"  cmd returncode={r['returncode']} stdout/err total={len(out)} bytes  "
                f"START seen={START_TEST_OUTPUT in out}  END seen={END_TEST_OUTPUT in out}",
                flush=True,
            )
            sliced = _slice_test_output(out)
            print(
                f"  --- raw stdout/err ({len(out)} bytes) ---\n{out}",
                flush=True,
            )
            print(
                f"  --- log slice ({len(sliced)} bytes) ---\n{sliced}",
                flush=True,
            )
            try:
                status_map = parse_log(repo, sliced)
            except Exception as e:  # noqa: BLE001
                print(f"  parser raised: {e!r}", flush=True)
                status_map = {}
            print(f"  status_map size: {len(status_map)}", flush=True)
            sample_keys = list(status_map.keys())[:5]
            print(f"  sample status_map keys: {sample_keys}", flush=True)
            print(f"  sample F2P ids: {fail_to_pass[:3]}", flush=True)
            print(f"  sample P2P ids: {pass_to_pass[:3]}", flush=True)
            missing_f2p = [t for t in fail_to_pass if status_map.get(t) != PASSED]
            missing_p2p = [t for t in pass_to_pass if status_map.get(t) != PASSED]
            print(
                f"  F2P not-PASSED: {len(missing_f2p)}/{len(fail_to_pass)}  "
                f"P2P not-PASSED: {len(missing_p2p)}/{len(pass_to_pass)}",
                flush=True,
            )
            for t in missing_f2p[:5]:
                print(f"    F2P  {t!r}  status={status_map.get(t)!r}", flush=True)
            for t in missing_p2p[:3]:
                print(f"    P2P  {t!r}  status={status_map.get(t)!r}", flush=True)

        return reward == 1.0
    finally:
        env.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--instance-id",
        action="append",
        required=True,
        help="One or more instance ids to smoke-test (repeat the flag)",
    )
    ap.add_argument(
        "--sif-cache-dir",
        default=os.environ.get("SIF_CACHE_DIR", ""),
        help="Dir containing <instance_id>.sif files (default: $SIF_CACHE_DIR).",
    )
    ap.add_argument(
        "--timeout-s",
        type=int,
        default=int(os.environ.get("MSWE_SCORE_TIMEOUT_S", "900")),
        help="Per-command timeout fed to ApptainerEnvironment.execute.",
    )
    args = ap.parse_args()
    if not args.sif_cache_dir or not os.path.isdir(args.sif_cache_dir):
        print(
            f"ERROR: --sif-cache-dir not a directory: {args.sif_cache_dir!r}",
            file=sys.stderr,
        )
        return 2

    logging.basicConfig(
        level=logging.INFO, format="[%(levelname)s %(name)s] %(message)s"
    )

    results: dict[str, bool] = {}
    for iid in args.instance_id:
        try:
            results[iid] = smoke_one(iid, args.sif_cache_dir, args.timeout_s)
        except Exception as e:  # noqa: BLE001
            print(f"  ERROR: {e!r}", flush=True)
            results[iid] = False

    print("\n========== summary ==========", flush=True)
    n_pass = sum(1 for ok in results.values() if ok)
    for iid, ok in results.items():
        print(f"  {iid:50s}  {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"  {n_pass}/{len(results)} reward==1.0", flush=True)
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
