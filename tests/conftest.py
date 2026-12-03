"""Shared pytest setup.

Tests marked @pytest.mark.integration call real external APIs (Gemini) and use quota. They
are skipped unless selected explicitly:

    python -m pytest tests/test_parse_specs.py -m integration
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: calls a real external API; run with -m integration")


def pytest_collection_modifyitems(config, items):
    if "integration" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="real-API test; run with -m integration")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)
