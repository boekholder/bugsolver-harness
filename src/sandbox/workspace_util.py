import os
import shutil
import stat
from pathlib import Path

def _force_remove(func, path, _exc):
    """Windows: .git objects are read-only, so chmod and retry."""
    os.chmod(path, stat.S_IWRITE)
    func(path)

def rmtree(path: Path) -> None:
    shutil.rmtree(path, onexc=_force_remove)