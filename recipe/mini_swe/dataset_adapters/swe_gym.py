"""SWE-Gym adapter.

Schema is identical to SWE-bench (same instance_id / repo / base_commit /
problem_statement / FAIL_TO_PASS / PASS_TO_PASS fields). The only differences
are:

- HF name: ``SWE-Gym/SWE-Gym`` (train split only, 2438 instances)
- Image registry: ``docker.io/xingyaoww/sweb.eval.x86_64.<slug>``. The slug
  replaces ``__`` with ``_s_`` (unlike SWE-bench which uses ``_1776_``).
  Example: ``getmoto__moto-7365`` → ``xingyaoww/sweb.eval.x86_64.getmoto_s_moto-7365``.

SWE-Gym's 11 Python repos overlap with the SWE-bench-Verified repo set, so
callers that reserve Verified as held-out eval should pass
``filter_verified_repos=True``.
"""

from __future__ import annotations

from . import register_adapter
from .swe_bench import SweBenchAdapter


@register_adapter
class SweGymAdapter(SweBenchAdapter):
    name = "swe_gym"
    hf_name = "SWE-Gym/SWE-Gym"
    default_split = "train"

    def _image_uri(self, r: dict) -> str:
        iid = r["instance_id"].replace("__", "_s_")
        return f"docker://xingyaoww/sweb.eval.x86_64.{iid}:latest"
