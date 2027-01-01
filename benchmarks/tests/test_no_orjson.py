"""CVE-2026-111182: the benchmark sidecar never decodes JSON with orjson."""
import importlib
import sys

import pytest


def test_importing_the_package_blocks_orjson():
    import cascade_benchmark  # noqa: F401

    with pytest.raises(ImportError):
        importlib.import_module("orjson")


def test_gluonts_json_falls_back_to_a_safe_decoder():
    import cascade_benchmark  # noqa: F401

    sys.modules.pop("gluonts.json", None)
    gj = importlib.import_module("gluonts.json")
    assert gj.variant != "orjson"
    assert gj.loads('{"a": 1, "b": 2}') == {"a": 1, "b": 2}
