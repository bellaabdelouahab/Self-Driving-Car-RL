"""TensorFlow's notes stay out of the terminal, real errors don't."""

import subprocess
import sys

SCRIPT = r"""
import os, sys, time
from sdc.quiet import hide_tensorflow_notes
hide_tensorflow_notes()
os.write(2, b"WARNING: All log messages before absl::InitializeLog() is called\n")
os.write(2, b"I0000 00:00:1798654736.197286   20832 port.cc:153] oneDNN custom operations\n")
os.write(2, b"E0000 00:00:1798654736.197286   20832 x.cc:1] a real problem\n")
time.sleep(0.5)
print("from Python", file=sys.stderr)
raise RuntimeError("a crash")
"""


def test_only_the_notes_are_hidden():
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True)
    assert "oneDNN" not in done.stderr and "WARNING" not in done.stderr
    for kept in ("a real problem", "from Python", "RuntimeError: a crash"):
        assert kept in done.stderr
