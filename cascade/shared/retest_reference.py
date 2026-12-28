"""The fixed reference model of the retrospective aug re-test (owner
2026-12-28): every king of lanes B and D is graded against
``mistralai/Timestral-209M`` instead of against the model it beat.

The pin is exact: the Hub revision and the sha256 + byte size of both
files (the weights' from the Hub's linked etag, owner 2026-12-28; the
config's hashed from the revision's ``config.json``). The model runs on the
contract torch 2.4.1 through the ``[marketcast]`` extra
(:mod:`cascade.eval.timestral_adapter`, timestral pinned at git commit
a534bdbd). Weights licence: Modified-MIT with a revenue restriction (as
Timestral-28M; see docs/LANE_B_V2.md).

Scoring the reference (once per window set, cached) is a separate step:
until it lands, a re-test whose reference has no scores retries; it is
never a fail.
"""

from __future__ import annotations

TIMESTRAL_209M = "timestral-209m"

REFERENCES: dict[str, dict] = {
    TIMESTRAL_209M: {
        "repo": "mistralai/Timestral-209M",
        "revision": "9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
        "files": {
            "model.safetensors": {
                "sha256": "1456effb9927e3daa8c7234f10497e3424233869245a9c72b8ecebaf7ad2b7fa",
                "bytes": 837_271_648},
            "config.json": {
                "sha256": "1764139bb6d37ee5ff543f470495c086cfa6c373f7134fc61c7e3d844538bfd8",
                "bytes": 1130}},
        "runtime": "cascade[marketcast] (timestral a534bdbd, torch 2.4.1)",
        "license": "Modified-MIT (revenue restriction)",
    },
}


def reference_id(name: str) -> str:
    """The digest-like key the re-test tables score the reference under."""
    if name not in REFERENCES:
        raise ValueError(f"unknown aug re-test reference {name!r} (known {sorted(REFERENCES)})")
    pin = REFERENCES[name]
    return f"reference:{name}@{pin['revision'][:12]}"


__all__ = ["REFERENCES", "TIMESTRAL_209M", "reference_id"]
