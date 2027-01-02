#!/usr/bin/env python3
"""Lane D source registry (owner 2027-01-02, the source-registry migration;
cascade/shared/lane_d_source_registry.py, docs/LANE_D_REGISTRY_MIGRATION.md).

Builder side, read-only toward the subnet; nothing downloads and nothing
signs. ``build --index NAME=DIR [--index ...] [--licence NAME=CLASS:TEXT]
[--publication NAME=URL] [--extra-share F] --out DIR`` writes the canonical
registry document ``<sha256>.json`` of the verified indexes (every pin, count
and hash read from the release and the index, never typed; both base sources
are ``per_item`` pending verification, owner 2027-01-02) and prints
``{"ref_file": "lane_d_source_registry.json", "sha256": ..., "path": ...}``.
Publishing it (an HF dataset revision holding it as
``lane_d_source_registry.json``) and setting ``[lane_d] public_registry_ref``
/ ``public_registry_sha256`` are the owner's steps; arming the report is
``report_registry_from_block`` (refused unless explicitly acknowledged).
``verify --file F [--sha256 S]`` parses one and prints its sha256.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _pairs(items, what: str) -> dict:
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or not k or not v:
            raise SystemExit(f"--{what} wants NAME=VALUE; got {it!r}")
        out[k] = v
    return out


def main(argv=None) -> int:
    from cascade.eval.lane_d_public_extra import build_registry
    from cascade.shared.lane_d_source_registry import (
        REGISTRY_FILE,
        canonical,
        parse_registry,
        sha256_hex,
    )

    p = argparse.ArgumentParser(prog="laned_source_registry.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--index", action="append", required=True)
    b.add_argument("--licence", action="append", default=[])
    b.add_argument("--publication", action="append", default=[])
    b.add_argument("--extra-share", type=float, default=0.0)
    b.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--file", required=True)
    v.add_argument("--sha256", default="")
    a = p.parse_args(argv)
    if a.cmd == "verify":
        data = Path(a.file).read_bytes()
        parse_registry(data)
        got = sha256_hex(data)
        if a.sha256 and got != a.sha256:
            print(f"sha256 {got} is not {a.sha256}", file=sys.stderr)
            return 1
        print(json.dumps({"sha256": got, "ok": True}))
        return 0
    lic = {}
    for k, val in _pairs(a.licence, "licence").items():
        cls, sep, text = val.partition(":")
        if not sep or not text:
            raise SystemExit(f"--licence wants NAME=CLASS:TEXT; got {k}={val}")
        lic[k] = (cls, text)
    doc = build_registry(_pairs(a.index, "index"), licences=lic,
                         publications=_pairs(a.publication, "publication"),
                         extra_share=a.extra_share)
    data = canonical(doc)
    sha = sha256_hex(data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{sha}.json").write_bytes(data)
    print(json.dumps({"ref_file": REGISTRY_FILE, "sha256": sha, "path": str(out / f"{sha}.json"),
                      "sources": [s["name"] for s in doc["sources"]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
