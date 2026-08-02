"""Thin wrapper around the upstream ``swebench`` package's per-(repo,version)
specs and per-repo log parsers.

We import :data:`MAP_REPO_VERSION_TO_SPECS` (install command, test command,
eval setup snippets) and :data:`MAP_REPO_TO_PARSER` (log → status_map) from
the upstream package and surface them through three small helpers used by
:func:`recipe.mini_swe.reward.score_patch`:

* :func:`get_install_cmd` — shell snippet to re-run install before tests.
* :func:`get_test_cmd_template` — prefix command for the test runner; tests
  ids are appended at call time. Already includes per-repo flags such as
  Django's ``--parallel 1``.
* :func:`get_eval_commands` — list of extra setup commands the official
  harness runs inside ``eval.sh`` (e.g. ``locale-gen`` for django).
* :func:`parse_log` — repo-keyed log parser that returns
  ``dict[test_id, status_str]`` where status is one of the
  :class:`swebench.harness.constants.TestStatus` enum string values.

This module replaces the earlier in-repo ``RUNNER_MAP`` /
``OUTCOME_PARSERS`` / ``TestRunnerSpec`` scaffolding (which only covered
django/django and used count-based parsing — the G1 false-positive risk).
By delegating to upstream we get all 12 SWE-bench-Lite repos plus SWE-Gym
and SWE-Rebench coverage for free, plus per-test_id status which makes
the reward signal correct rather than over-permissive.
"""

from __future__ import annotations

# Side-effect import: stubs ``swebench.harness.modal_eval`` so the eager
# top-level swebench import doesn't try to pull in the ``modal`` package.
from .. import _swebench_compat  # noqa: F401

from swebench.harness.constants import (  # noqa: E402
    END_TEST_OUTPUT,
    MAP_REPO_VERSION_TO_SPECS,
    START_TEST_OUTPUT,
    TestStatus,
)
from swebench.harness.log_parsers import MAP_REPO_TO_PARSER  # noqa: E402

__all__ = [
    "END_TEST_OUTPUT",
    "PASSED",
    "START_TEST_OUTPUT",
    "TestStatus",
    "get_eval_commands",
    "get_install_cmd",
    "get_test_cmd_template",
    "has_specs",
    "parse_log",
]

# Convenience: the literal string that ``parse_log`` uses for a passing test.
PASSED: str = TestStatus.PASSED.value


def has_specs(repo: str, version: str) -> bool:
    """``True`` if upstream has both a parser for ``repo`` and specs for
    ``(repo, version)``. Reward computation is skipped (returns 0.0) when
    this is ``False``.
    """
    return (
        repo in MAP_REPO_TO_PARSER
        and repo in MAP_REPO_VERSION_TO_SPECS
        and str(version) in MAP_REPO_VERSION_TO_SPECS[repo]
    )


def _spec(repo: str, version: str) -> dict:
    return MAP_REPO_VERSION_TO_SPECS[repo][str(version)]


def get_install_cmd(repo: str, version: str) -> str:
    """Shell command that (re-)installs the project, e.g.
    ``python -m pip install -e .``. May be empty for repos that don't need
    a re-install (rare in SWE-bench).
    """
    return _spec(repo, version).get("install", "") or ""


def get_test_cmd_template(repo: str, version: str) -> str:
    """Prefix command for the test runner. Test ids are appended at call
    time. Example for django/django 3.0:
    ``./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1``.
    """
    return _spec(repo, version).get("test_cmd", "") or ""


def get_eval_commands(repo: str, version: str) -> list[str]:
    """Extra setup commands run inside the official harness's ``eval.sh``
    before the test command (e.g. ``locale-gen`` for django).
    Returns ``[]`` if none are specified.
    """
    cmds = _spec(repo, version).get("eval_commands", [])
    return list(cmds) if cmds else []


def parse_log(repo: str, log_text: str) -> dict[str, str]:
    """Run upstream's ``MAP_REPO_TO_PARSER[repo]`` against ``log_text``.

    Returns a ``{test_id: status}`` dict where ``status`` is a
    :class:`TestStatus` value string (``"PASSED"``, ``"FAILED"``, ...).
    The upstream parsers accept a ``test_spec`` argument but none of them
    actually reference it in their bodies, so we pass ``None``.
    """
    parser = MAP_REPO_TO_PARSER[repo]
    return parser(log_text, None)
