"""Runs all smoke checks in one go.

    python run_all.py
    python run_all.py <profile_name> --ctx 12000
    python run_all.py --only langfuse
"""
from __future__ import annotations

import argparse
import sys

from . import inference_check
from . import langfuse_check
from .smoke import SmokeRunner


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", nargs="?", default=None)
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--only", choices=["langfuse", "inference"], default=None)
    args = ap.parse_args()

    r = SmokeRunner()
    if args.only in (None, "langfuse"):
        print("== Langfuse ==")
        langfuse_check.run(r)
        print()
    if args.only in (None, "inference"):
        print("== Inference ==")
        inference_check.run(r, args.profile, args.ctx)
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())