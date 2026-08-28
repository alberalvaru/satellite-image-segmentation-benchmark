# src/utils/power.py
from __future__ import annotations

import os
from contextlib import contextmanager

@contextmanager
def prevent_sleep(prevent_display: bool = True):
    """
    Prevents Windows from suspending the system (and optionally turning off the display)
    while the block is active.

    On Windows, it uses SetThreadExecutionState.
    On other OS, it does nothing.
    """
    if os.name != "nt":
        yield
        return

    import ctypes

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ES_DISPLAY_REQUIRED = 0x00000002

    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    if prevent_display:
        flags |= ES_DISPLAY_REQUIRED

    # Activate
    ctypes.windll.kernel32.SetThreadExecutionState(flags)  # type: ignore[attr-defined]
    try:
        yield
    finally:
        # Restore the previous power-management state.
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)  # type: ignore[attr-defined]