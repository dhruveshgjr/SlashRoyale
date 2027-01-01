"""In-memory compatibility shim for diagnostic/sim entrypoints (Task 19.1).

Historical diagnostic scripts (``eval_league4``, ``diag_*``, …) construct
``FirstLightBridge(..., counter_efficiency=False)``.  The bridge constructor
historically did not accept that keyword, so every such entrypoint crashed
before running a single game.  This shim wraps ``FirstLightBridge.__init__``
**in memory only** (no file is modified at runtime beyond this process),
popping the ``counter_efficiency`` kwarg before delegating, so the sim stack
runs against the current bridge API while the counter rules-engine stays
disabled in every diagnostic arm — prior counter/bridge ablations failed,
and no entrypoint here may silently enable it.

Usage::

    from hog26.diag_eval_compat import install
    install()          # idempotent; call before importing/running diag mains
    # or as a CLI wrapper around eval_league4:
    .venv/bin/python -m hog26.diag_eval_compat -- <eval_league4 args...>

The popped value is recorded on the instance as
``_counter_efficiency_popped`` / ``counter_efficiency_requested`` and the
effective ``counter_efficiency`` flag is always False under the shim.
"""

from __future__ import annotations

import functools
from typing import Any, Callable

_SHIM_ATTR = "_counter_efficiency_shimmed"


def install() -> bool:
    """Install the kwarg-popping shim once.  Returns True if newly installed."""
    from hog26.firstlight_bridge import FirstLightBridge

    if getattr(FirstLightBridge, _SHIM_ATTR, False):
        return False
    orig_init = FirstLightBridge.__init__

    @functools.wraps(orig_init)
    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        popped = kwargs.pop("counter_efficiency", False)
        orig_init(self, *args, **kwargs)
        # The shim's contract: diagnostics never enable the rules engine.
        self.counter_efficiency = False
        self._counter_efficiency_popped = bool(popped)
        self.counter_efficiency_requested = bool(popped)

    _patched_init._orig_init = orig_init  # type: ignore[attr-defined]
    FirstLightBridge.__init__ = _patched_init  # type: ignore[method-assign]
    setattr(FirstLightBridge, _SHIM_ATTR, True)
    return True


def uninstall() -> bool:
    """Restore the original ``__init__`` (used by tests)."""
    from hog26.firstlight_bridge import FirstLightBridge

    if not getattr(FirstLightBridge, _SHIM_ATTR, False):
        return False
    orig = getattr(FirstLightBridge.__init__, "_orig_init", None)
    if orig is not None:
        FirstLightBridge.__init__ = orig  # type: ignore[method-assign]
    try:
        delattr(FirstLightBridge, _SHIM_ATTR)
    except AttributeError:
        pass
    return True


def wrap_entrypoint(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a diag ``main`` so the shim is installed before it runs."""

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        install()
        return fn(*args, **kwargs)

    return _wrapped


@wrap_entrypoint
def run_eval_league4(argv: list[str] | None = None) -> int:
    """Run ``hog26.eval_league4.main`` under the shim."""
    from hog26.eval_league4 import main as _eval_main

    return int(_eval_main(argv))


def main(argv: list[str] | None = None) -> int:
    import sys

    raw = list(sys.argv[1:] if argv is None else argv)
    if raw[:1] == ["--"]:
        raw = raw[1:]
    return run_eval_league4(raw)


if __name__ == "__main__":
    raise SystemExit(main())
