"""pytest plugin for the task builder: writes every collected test (with its parametrize
indices) and the outcome of every test to the JSON file named by OFS_REPORT.
Loaded with `-p ofs_pytest_plugin` and this folder on PYTHONPATH."""
import json
import os

_collected: dict[str, dict] = {}
_results: dict[str, str] = {}


def pytest_collection_modifyitems(session, config, items):
    for item in items:
        spec = getattr(item, "callspec", None)
        _collected[item.nodeid] = {
            "function": getattr(item, "originalname", item.name),
            "indices": dict(spec.indices) if spec else None,
        }


def pytest_runtest_logreport(report):
    if report.failed:
        _results[report.nodeid] = "failed"
    elif report.skipped and _results.get(report.nodeid) != "failed":
        _results[report.nodeid] = "skipped"
    else:
        _results.setdefault(report.nodeid, "passed")


def pytest_sessionfinish(session, exitstatus):
    import sys
    module = sys.modules.get("order_fulfillment")
    out = os.environ.get("OFS_REPORT")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"exitstatus": int(exitstatus), "package": getattr(module, "__file__", None),
                       "collected": _collected, "results": _results}, f, indent=1)
