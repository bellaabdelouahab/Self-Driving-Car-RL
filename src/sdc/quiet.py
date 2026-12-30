"""Keep TensorFlow's startup notes out of the terminal."""

from __future__ import annotations

import os
import re
import sys
import threading

# notes and warnings start with I0000 or W0000; errors (E0000, F0000) are still shown
NOISE = re.compile(
    rb"WARNING: All log messages before absl|[IW]\d{4} \d\d:\d\d:|To enable the foll"
)


def hide_tensorflow_notes() -> None:
    """TensorFlow writes them from C++, past Python's logging and past its own setting for
    this, so everything C++ code says goes through a filter. Python's errors don't."""
    try:
        real = os.dup(2)
        read, write = os.pipe()
        sys.stderr.flush()
        sys.stderr = open(real, "w", buffering=1, errors="backslashreplace")  # noqa: SIM115
        os.dup2(write, 2)
        os.close(write)
    except (OSError, AttributeError):  # there is no terminal
        return
    threading.Thread(target=_filter, args=(read, real), daemon=True).start()


def _filter(read: int, real: int) -> None:
    with open(read, "rb") as lines:
        for line in lines:
            if not NOISE.match(line):
                os.write(real, line)
