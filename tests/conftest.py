# Make the repo root importable so tests can use eval.footage (test-footage locations, env-configurable).
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


SF_DATALESS = 0x40000000          # macOS st_flags: an iCloud placeholder (reading it downloads the whole file)


def footage_local(path: str) -> bool:
    """The clip exists AND its bytes are on this disk (an evicted iCloud file would be downloaded by a read: GBs
    on a nearly full disk, and the read blocks until it finishes)."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    return not (getattr(st, 'st_flags', 0) & SF_DATALESS)
