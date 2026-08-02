"""Deterministic reward computation for mini-swe-agent rollouts on SWE-bench.

Given a patch produced by the agent and a long-lived
:class:`ApptainerEnvironment`, this module mirrors the official
``swebench.harness.run_evaluation`` flow as closely as possible:

  1. ``git reset --hard <base_commit>`` (we reuse the container across
     rollouts of the same instance, so this re-establishes a clean tree).
  2. ``git apply <model_patch>``. Failure → 0.0.
  3. Replicate the official "test_patch dance":
     ``git checkout <base> -- <test_patch's modified files>`` +
     ``rm -f <test_patch's new files>`` +
     ``git apply <test_patch>``. This installs the gold tests on top of
     the model's edits while clobbering any model edits to test files.
  4. Run ``MAP_REPO_VERSION_TO_SPECS[repo][version]['install']``,
     ``eval_commands``, and ``test_cmd`` (with directives derived from
     ``test_patch`` paths via upstream's ``get_test_directives``) in a
     single shell invocation so env vars from ``export`` lines persist.
     Wrap the test command with the upstream ``START_TEST_OUTPUT`` /
     ``END_TEST_OUTPUT`` markers.
  5. Slice the captured stdout/stderr between the markers and feed it to
     ``MAP_REPO_TO_PARSER[repo]``. The resulting ``{test_id: status}``
     map is checked by exact id lookup against ``fail_to_pass`` and
     ``pass_to_pass``.

Apply / test failures return ``0.0`` rather than raising. Only unexpected
infrastructure problems (e.g. reset fails completely) raise
:class:`RewardError`.
"""

from __future__ import annotations

import logging
import os
import shlex
from pathlib import Path

from . import _swebench_compat  # noqa: F401  (must be first)
from .dataset_adapters.swe_bench_runners import (
    END_TEST_OUTPUT,
    PASSED,
    START_TEST_OUTPUT,
    get_eval_commands,
    get_install_cmd,
    get_test_cmd_template,
    has_specs,
    parse_log,
)
from .environments.apptainer import ApptainerEnvironment

# Upstream helper that turns a test_patch into a list of test directives
# (file paths, or dotted module names for django). Doing the same thing
# upstream does keeps us aligned on per-repo quirks (e.g. dropping
# non-test extensions, the ``tests/`` prefix strip for django).
from swebench.harness.test_spec.python import get_test_directives  # noqa: E402

logger = logging.getLogger(__name__)


class RewardError(Exception):
    """Raised for unexpected reward-pipeline failures (reset, etc.).

    Apply / test failures return ``0.0`` instead of raising.
    """


# Upper bound on the combined install + eval_commands + test_cmd shell
# call. Some repos (astropy, scikit-learn, sympy) need 3-5 min for an
# editable install plus the F2P/P2P tests. Tunable via env var so SLURM
# scripts can override without code changes.
SCORE_TIMEOUT_S: int = int(os.environ.get("MSWE_SCORE_TIMEOUT_S", "900"))


# ---------------------------------------------------------------------------
# Repo state helpers
# ---------------------------------------------------------------------------


def reset_repo_to_base(env: ApptainerEnvironment, base_commit: str) -> None:
    """Revert tracked files AND any pre-applied gold patch.

    DO NOT ``git clean -fdx``. That destroys compiled .so / *.egg-info baked
    into the testbed env at image build time for repos like astropy /
    scikit-learn / matplotlib. We only need tracked files reset.

    Falls back to ``git checkout -f base_commit`` if reset fails (handles
    the case where HEAD is not descended from ``base_commit``).
    """
    cmd = f"git reset --hard {shlex.quote(base_commit)}"
    r = env.execute({"command": cmd})
    if r["returncode"] != 0:
        # Fallback: detached-HEAD style checkout
        r2 = env.execute(
            {"command": f"git checkout -f {shlex.quote(base_commit)}"}
        )
        if r2["returncode"] != 0:
            raise RewardError(
                f"reset+checkout failed: {r['output']} | {r2['output']}"
            )


# Apply-patch fallback chain for ``fuzzy_fallback=True`` callers (model_patch).
# Mirrors :data:`swebench.harness.run_evaluation.GIT_APPLY_CMDS` order. Each
# command is appended with the in-container patch path at call time. The
# chain is permissive on purpose:
#
#   1. ``git apply`` — strict, byte-exact context match. The default and
#      what we want when the patch is pristine (gold test_patch).
#   2. ``git apply --reject`` — partial apply: hunks that can't apply are
#      written to ``<file>.rej`` instead of failing the whole patch.
#      Returns 0 even when some hunks were rejected, so this can let a
#      patch through that the model didn't fully land. Accepted as a
#      tradeoff for parity with the official harness's leaderboard
#      semantics (see Slack thread for rationale).
#   3. ``patch --batch --fuzz=5 -p1 -i`` — GNU ``patch`` tolerating up to
#      5 lines of context drift and any whitespace differences.
_FUZZY_APPLY_CMDS = (
    "git apply",
    "git apply --reject",
    "patch --batch --fuzz=5 -p1 -i",
)


def apply_patch(
    env: ApptainerEnvironment,
    patch_text: str,
    patch_name: str = "submission.patch",
    fuzzy_fallback: bool = False,
) -> tuple[bool, str]:
    """Apply ``patch_text`` via the pre-mounted host scratch dir.

    Returns ``(ok, output)``. ``ok`` is ``True`` iff at least one apply
    strategy returned exit code 0. ``output`` is the captured stream from
    whichever strategy succeeded, or from the last failure if all failed.

    When ``fuzzy_fallback`` is ``True``, the strict ``git apply`` is
    followed by ``git apply --reject`` and then ``patch --fuzz=5``,
    matching :data:`swebench.harness.run_evaluation.GIT_APPLY_CMDS`. Use
    this **only** for model_patch — gold ``test_patch`` from the dataset
    is pristine and any apply failure there should fail loudly.
    """
    if not patch_text or not patch_text.strip():
        return False, "empty patch"
    scratch = env.config.patch_scratch_dir
    if not scratch or not os.path.isdir(scratch):
        return False, "apptainer env has no patch_scratch_dir; cannot apply"
    host_path = Path(scratch) / patch_name
    host_path.write_text(patch_text)
    # In-container path matches the bind: <scratch> -> /mswe/patches
    container_path = f"/mswe/patches/{patch_name}"

    if not fuzzy_fallback:
        # Strict-only path (test_patch). Pre-check then apply so we don't
        # leave the working tree mutated on a partial-apply failure.
        check = env.execute(
            {"command": f"git apply --check {shlex.quote(container_path)}"}
        )
        if check["returncode"] != 0:
            return False, f"git apply --check failed: {check['output']}"
        apply_ = env.execute(
            {"command": f"git apply {shlex.quote(container_path)}"}
        )
        if apply_["returncode"] == 0:
            return True, apply_["output"]
        return False, f"git apply failed: {apply_['output']}"

    # Fuzzy chain (model_patch). Try each strategy in order; first 0 wins.
    last_output = ""
    for cmd in _FUZZY_APPLY_CMDS:
        r = env.execute(
            {"command": f"{cmd} {shlex.quote(container_path)}"}
        )
        if r["returncode"] == 0:
            return True, r["output"]
        last_output = f"{cmd!r} failed: {r['output']}"
    return False, last_output


# ---- test_patch path extraction ----
#
# Before applying ``test_patch``, the official harness runs
# ``git checkout <base> -- <modified files>`` and ``rm -f <newly added files>``
# to undo any model_patch changes that would conflict with test_patch.

def parse_test_patch_paths(test_patch: str) -> tuple[list[str], list[str]]:
    """Return ``(modified_files, new_files)`` for paths mentioned in ``test_patch``.

    Both lists are deduplicated and stable-ordered. Empty input → ``([], [])``.
    """
    if not test_patch or not test_patch.strip():
        return [], []
    modified: list[str] = []
    added: list[str] = []
    seen_mod, seen_add = set(), set()
    lines = test_patch.splitlines()
    for i in range(len(lines) - 1):
        a, b = lines[i], lines[i + 1]
        if not a.startswith("--- ") or not b.startswith("+++ "):
            continue
        old_path = a[4:].strip()
        new_path = b[4:].strip()
        if old_path == "/dev/null" and new_path.startswith("b/"):
            p = new_path[2:]
            if p not in seen_add:
                seen_add.add(p)
                added.append(p)
        elif old_path.startswith("a/"):
            p = old_path[2:]
            if p not in seen_mod:
                seen_mod.add(p)
                modified.append(p)
    return modified, added


def revert_paths_to_base(
    env: ApptainerEnvironment,
    base_commit: str,
    modified_files: list[str],
    new_files: list[str],
) -> None:
    """Undo any model_patch changes to files that ``test_patch`` will touch.

    Called between applying model_patch and applying test_patch. Failures
    here are warnings, not errors: ``git checkout`` may legitimately fail
    (e.g. file did not exist at base_commit) and the subsequent test_patch
    apply will surface any real problem.
    """
    if modified_files:
        quoted = " ".join(shlex.quote(p) for p in modified_files)
        env.execute(
            {"command": f"git checkout {shlex.quote(base_commit)} -- {quoted}"}
        )
    if new_files:
        quoted = " ".join(shlex.quote(p) for p in new_files)
        env.execute({"command": f"rm -f -- {quoted}"})


# ---------------------------------------------------------------------------
# Test execution + parsing (matches official harness eval.sh layout)
# ---------------------------------------------------------------------------


def _build_combined_command(repo: str, version: str, test_patch: str) -> str:
    """Stitch install + eval_commands + START marker + test_cmd + END marker
    into a single shell invocation, so ``export FOO=...`` from eval_commands
    is visible to the test process.

    Errors short-circuit via ``&&`` between install / eval_commands /
    test_cmd; the ``echo`` markers use ``;`` so the END marker prints even
    if the test process exits non-zero (tests can legitimately fail).
    """
    install = get_install_cmd(repo, version)
    eval_cmds = get_eval_commands(repo, version)
    test_cmd_prefix = get_test_cmd_template(repo, version)

    instance = {"repo": repo, "test_patch": test_patch}
    directives = get_test_directives(instance)
    test_cmd = " ".join(
        [test_cmd_prefix, *(shlex.quote(d) for d in directives)]
    )

    setup_parts: list[str] = []
    if install:
        setup_parts.append(install)
    setup_parts.extend(eval_cmds)

    setup = " && ".join(setup_parts) if setup_parts else "true"
    # ``;`` after START / before END so the markers always appear, even if
    # the test command exits non-zero. ``2>&1`` keeps pytest's stderr
    # output (where summary lines often land) inside the captured slice.
    return (
        f"{setup} && "
        f"echo {shlex.quote(START_TEST_OUTPUT)} ; "
        f"{test_cmd} ; "
        f"echo {shlex.quote(END_TEST_OUTPUT)}"
    )


def _slice_test_output(output: str) -> str:
    """Extract the substring between the two upstream markers.

    Falls back to the full output if either marker is missing — better to
    let the parser see too much than to silently return an empty status_map
    (which would short-circuit reward to 0 even on a passing run).
    """
    s = output.find(START_TEST_OUTPUT)
    e = output.find(END_TEST_OUTPUT)
    if s == -1 or e == -1 or e <= s:
        return output
    return output[s + len(START_TEST_OUTPUT) : e]


def _check_resolved(
    status_map: dict[str, str],
    fail_to_pass: list[str],
    pass_to_pass: list[str],
) -> bool:
    """All F2P PASSED AND all P2P PASSED, by exact id lookup.

    If both lists are empty we return ``False`` rather than ``True`` —
    "no tests at all" is almost always a misconfigured runner / parser
    rather than a legitimately solved instance.
    """
    if not fail_to_pass and not pass_to_pass:
        return False
    for t in fail_to_pass:
        if status_map.get(t) != PASSED:
            return False
    for t in pass_to_pass:
        if status_map.get(t) != PASSED:
            return False
    return True


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------


def score_patch(
    patch_text: str,
    env: ApptainerEnvironment,
    base_commit: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    repo: str,
    version: str,
    test_patch: str = "",
) -> float:
    """Deterministic 0.0 / 1.0 scoring (no partial credit).

    Returns ``0.0`` for any of: missing ``(repo, version)`` specs,
    ``git reset`` failure, ``git apply`` failure on either patch, or any
    F2P/P2P test not reported as PASSED in the parsed status_map.
    Returns ``1.0`` only when every F2P and every P2P is PASSED.
    """
    if not has_specs(repo, version):
        logger.warning(
            "reward: no upstream specs for (%s, %s); returning 0.0",
            repo, version,
        )
        return 0.0

    # --- step 1: reset to base
    try:
        reset_repo_to_base(env, base_commit)
    except RewardError as e:
        logger.warning("reward: reset failed, returning 0.0 (%s)", e)
        return 0.0

    # --- step 2: apply model_patch (with fuzzy fallback for whitespace /
    # context drift, which LLM-emitted patches commonly have)
    ok, _msg = apply_patch(env, patch_text, fuzzy_fallback=True)
    if not ok:
        logger.info("reward: model_patch did not apply, returning 0.0")
        return 0.0

    # --- step 3: test_patch dance (revert model edits to test files, then
    # apply gold test_patch on top)
    if test_patch and test_patch.strip():
        modified, added = parse_test_patch_paths(test_patch)
        revert_paths_to_base(env, base_commit, modified, added)
        tp_ok, tp_msg = apply_patch(env, test_patch, patch_name="test.patch")
        if not tp_ok:
            logger.warning(
                "reward: test_patch did not apply, returning 0.0 (%s)", tp_msg
            )
            return 0.0

    # --- step 4: install + eval_commands + tests, captured in one shell
    cmd = _build_combined_command(repo, version, test_patch)
    r = env.execute({"command": cmd, "timeout": SCORE_TIMEOUT_S})

    # --- step 5: slice between markers + parse
    log_segment = _slice_test_output(r["output"])
    try:
        status_map = parse_log(repo, log_segment)
    except Exception as e:  # noqa: BLE001  # one parser bug shouldn't crash a rollout
        logger.warning("reward: parser raised %r, returning 0.0", e)
        return 0.0

    return 1.0 if _check_resolved(status_map, fail_to_pass, pass_to_pass) else 0.0
