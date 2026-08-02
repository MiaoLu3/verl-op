"""Import shim for the upstream ``swebench`` PyPI package.

The ``swebench`` package's ``__init__.py`` greedily imports every harness
submodule, including ``swebench.harness.modal_eval`` -- which transitively
pulls in ``modal`` and its grpc / synchronicity dependency tree. We don't
need cloud-modal evaluation; we only consume the lightweight pieces
(``MAP_REPO_TO_PARSER`` from ``log_parsers``, ``MAP_REPO_VERSION_TO_SPECS``
from ``constants``).

Importing this module installs a stub for ``swebench.harness.modal_eval``
in :data:`sys.modules` so the eager top-level import succeeds without
modal installed. The stub provides the two names ``run_evaluation.py``
re-exports (``run_instances_modal``, ``validate_modal_credentials``); both
raise ``RuntimeError`` if called, which is fine because we never call
them.

Any module that touches the ``swebench`` package must import this shim
*first* (before any ``import swebench``). The recommended pattern is a
single ``from . import _swebench_compat  # noqa: F401`` at the top of the
file that does the swebench import.
"""

from __future__ import annotations

import sys
import types

_STUB_NAME = "swebench.harness.modal_eval"


def _unavail(*args, **kwargs):
    raise RuntimeError(
        "swebench.harness.modal_eval was stubbed at import time; "
        "modal-based evaluation is not available in this environment"
    )


if _STUB_NAME not in sys.modules:
    _stub = types.ModuleType(_STUB_NAME)
    _stub.run_instances_modal = _unavail
    _stub.validate_modal_credentials = _unavail
    sys.modules[_STUB_NAME] = _stub
