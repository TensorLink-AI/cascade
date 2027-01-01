"""Lane D report privacy (owner 2027-01-01, default off): the published signed
report carries no hidden-disguise grouping and no diagnostic score beyond what
public verification needs. ``[lane_d] report_privacy_from_block = B`` (0 = off,
every report byte for byte as before) applies at every settlement ``>= B``;
reports signed before ``B`` are never touched.

What changes in a report at or after ``B`` (applied to the assembled report
right before it is signed, after every verdict, gate, court and pay value is
computed, so none of them can move):

1. OPAQUE COPY IDS. A hidden copy's id ``aug|<parent>|h<seed>.<j>`` becomes
   ``aug|<parent>|hx<16 hex>``, the hex an HMAC-SHA256 of the private salt
   (``CASCADE_AUG_SALT``, box only), the boundary, the boundary block hash
   and the copy's own internal id: salted per settlement and per copy, so no
   token is shared by two copies of one transform, or by one parent or one
   transform across settlements. Every opaque id has the same length and
   form. The order is unchanged: ids sort by parent first and a signed half
   holds at most one hidden copy per parent (verdict seed 0; confirmation
   copies are never signed), so every list keeps its order and every number
   a satellite re-derives from the rows is bit-identical; this module
   refuses (fail closed) a report where the renaming would reorder anything.
   Public-family copies (``tsmix``, ``tirex``) keep their public names.
2. EXTENSIONS ALLOWLIST (private by default). Only :data:`PUBLIC_EXTENSIONS`
   reach the report, and inside ``disguise`` / ``disguise_retro`` only the
   fields public verification or the released format needs
   (:data:`DISGUISE_PUBLIC_KEYS`; the retro's per-hidden-group gains are
   dropped). Everything else -- the real per-copy CRPS / MASE behind the
   encoded rows, the per-hidden-group counts, any extension added later and
   not listed here -- moves to the PRIVATE SIDECAR.
3. THE SIDECAR ``<state dir>/<state stem>_private/lane_d_private_<boundary>.json``
   (dir 0700, file 0600, root only, never published; the same retention as
   the reports): the moved fields, the opaque-to-internal id map and the
   signed public rows' sha256. Its sha256 is signed in the report
   (``extensions.report_privacy.sidecar_sha256``): the commitment.

Who can verify what (docs/LANE_D.md, "Report privacy"): a satellite or the
public still verifies the signature, the signed rows and their sha256, and
replays every verdict, the gate, the court and the pay from the signed rows
(unchanged). The owner or an auditor holding the sidecar verifies the
redacted part with ``python -P -m cascade.validator.lane_d_privacy verify``:
the commitment, the id map against the signed rows, and the encoding check
(:func:`cascade.shared.disguise.encoded_rows_problems`) re-run on the
sidecar's real scores; with the salt in the env, every opaque token too.

Numpy only; lazily imported by :mod:`cascade.validator.lane_d` (the e2e heap
budget counts module compile).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import logging
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

log = logging.getLogger("cascade.validator.lane_d")

EXTENSION = "report_privacy"
SCHEMA = "lane-d-report-privacy/1"
SIDECAR_SCHEMA = "lane-d-private-sidecar/1"
ID_TAG = "cascade-laned-public-copy-id/1"
ID_RULE = ("hx + the first 16 hex of HMAC-SHA256(private salt, "
           f"{ID_TAG}:<boundary>:<boundary block hash>:<internal copy id>): salted per "
           "settlement and per copy")
ID_FORM = "aug|<parent window id>|<public family or hx<16 hex>>"
_HIDDEN_COPY = re.compile(r"\A(aug\|[^|]+)\|h\d+\.\d+\Z")
OPAQUE_RE = re.compile(r"\Ahx[0-9a-f]{16}\Z")
# the extensions a published report may carry (every one the producer signs
# today; a key not listed here is private by default: it goes to the sidecar)
PUBLIC_EXTENSIONS = frozenset({
    "prior_state_sha256",        # RV7 B1: recovery binds the state it ran from
    "eval_pool_guard",           # owner 2026-12-07: the eval pool guard's numbers
    "confirm_state_migration",   # W7c: the one legacy migration
    "eval_image",                # W-IMG: the eval image identity
    "public_keep",               # owner 2026-11-30: the public size rule as applied
    "public_draw",               # owner 2027-01-01: the storage-weighted draw rule
    "disguise",                  # redacted to DISGUISE_PUBLIC_KEYS
    "disguise_retro",            # redacted: no per-hidden-group gains
    EXTENSION,                   # this record (the commitment)
})
# inside extensions.disguise: the rule and the counts a reader needs to read
# the encoded rows (never a per-copy score, never a per-hidden-group field)
DISGUISE_PUBLIC_KEYS = frozenset({"schema", "mode", "families", "hidden", "per_family",
                                  "parents", "parents_dropped_as", "rule", "encoding",
                                  "id_form"})


class PrivacyError(RuntimeError):
    """A report the privacy step cannot redact without changing a signed
    value (fail closed: nothing is signed, written or published)."""


def privacy_active(cfg, boundary: int) -> bool:
    b = int(getattr(cfg, "report_privacy_from_block", 0) or 0)
    return b > 0 and int(boundary) >= b


def _is_label(k) -> bool:
    return isinstance(k, str) and re.fullmatch(r"h\d+\.\d+", k) is not None


def opaque_token(salt: bytes, *, boundary: int, block_hash: str, internal_id: str) -> str:
    msg = f"{ID_TAG}:{int(boundary)}:{block_hash}:{internal_id}".encode()
    return "hx" + hmac.new(bytes(salt), msg, hashlib.sha256).hexdigest()[:16]


def _hidden_ids(report: Mapping) -> list[str]:
    out = []
    for s in ((report.get("public") or {}).get("sources") or ()):
        for key in ("windows", "dropped"):
            for w in s.get(key) or ():
                if _HIDDEN_COPY.match(str(w.get("window_id"))):
                    out.append(str(w["window_id"]))
    for r in ((report.get("public") or {}).get("rows") or ()):
        if _HIDDEN_COPY.match(str(r.get("window_id"))):
            out.append(str(r["window_id"]))
    return sorted(set(out))


def _id_map(ids, salt: bytes | None, *, boundary: int, block_hash) -> dict[str, str]:
    if not ids:
        return {}
    if salt is None:
        raise PrivacyError("report privacy: hidden copies but no private salt")
    if not block_hash:
        raise PrivacyError("report privacy: hidden copies but no boundary block hash")
    out = {}
    for i in ids:
        out[i] = _HIDDEN_COPY.match(i).group(1) + "|" + opaque_token(
            salt, boundary=boundary, block_hash=str(block_hash), internal_id=i)
    if len(set(out.values())) != len(out):
        raise PrivacyError("report privacy: opaque id collision")
    return out


def _rename_public(pub: dict, ren: Mapping[str, str]) -> None:
    """Rename in place; refuse any reordering (module docstring, 1)."""
    for s in pub.get("sources") or ():
        for key in ("windows", "dropped"):
            lst = s.get(key) or []
            before = [w["window_id"] for w in lst]
            for w in lst:
                w["window_id"] = ren.get(w["window_id"], w["window_id"])
            after = [w["window_id"] for w in lst]
            if before == sorted(before) and after != sorted(after):
                raise PrivacyError(f"report privacy: renaming would reorder {key} of "
                                   f"{s.get('source')}")
    rows = pub.get("rows") or []
    before = [(r["window_id"], r["digest"]) for r in rows]
    for r in rows:
        r["window_id"] = ren.get(r["window_id"], r["window_id"])
    after = [(r["window_id"], r["digest"]) for r in rows]
    if before == sorted(before) and after != sorted(after):
        raise PrivacyError("report privacy: renaming would reorder the public rows")


def _redact_disguise(ext: Mapping, ren: Mapping[str, str]) -> tuple[dict, dict]:
    pub, moved = {}, {}
    for k, v in ext.items():
        if k == "families" and isinstance(v, Mapping):
            fams = {f: n for f, n in v.items() if not _is_label(f)}
            hid = [n for f, n in v.items() if _is_label(f)]
            pub["families"] = dict(sorted(fams.items()))
            pub["hidden"] = {"groups": len(hid), "per_group": min(hid) if hid else 0}
            if hid:
                moved["families"] = dict(v)
        elif k == "id_form":
            pub["id_form"] = ID_FORM
        elif k in DISGUISE_PUBLIC_KEYS:
            pub[k] = copy.deepcopy(v)
        else:
            v = copy.deepcopy(v)
            if k == "real" and isinstance(v, dict) and isinstance(v.get("window_ids"), list):
                v["window_ids"] = [ren.get(w, w) for w in v["window_ids"]]
            moved[k] = v
    return pub, moved


def _redact_retro(ext: Mapping) -> tuple[dict, list]:
    out = copy.deepcopy(dict(ext))
    moved = []
    for i, st in enumerate((out.get("outcome") or {}).get("steps") or ()):
        for j, sd in enumerate(st.get("seeds") or ()):
            pbf = sd.get("public_by_family")
            if isinstance(pbf, dict) and any(_is_label(k) for k in pbf):
                moved.append({"step": i, "seed": j,
                              "public_by_family": {k: v for k, v in pbf.items() if _is_label(k)}})
                sd["public_by_family"] = {k: v for k, v in pbf.items() if not _is_label(k)}
    return out, moved


def privatize(report: Mapping, *, boundary: int, block_hash: str | None,
              salt: bytes | None = None) -> tuple[dict, dict]:
    """``(the report to sign, the private sidecar)`` (module docstring). The
    input is never mutated. ``salt``: the private salt (read from the env when
    None and the report holds a hidden copy)."""
    from .lane_d_report import canonical_json, rows_sha256

    out = copy.deepcopy(dict(report))
    out.pop("signature", None)
    ids = _hidden_ids(out)
    if ids and salt is None:
        from ..shared.aug_registry import load_salt

        try:
            salt = load_salt()
        except Exception as e:  # noqa: BLE001 — never the value
            raise PrivacyError(f"report privacy: no private salt ({type(e).__name__})") from None
    ren = _id_map(ids, salt, boundary=int(boundary), block_hash=block_hash)
    if "public" in out:
        _rename_public(out["public"], ren)
        out["public"]["rows_sha256"] = rows_sha256(out["public"]["rows"])
    moved: dict = {}
    ext_in = dict(out.get("extensions") or {})
    ext_out: dict = {}
    for k in sorted(ext_in):
        v = ext_in[k]
        if k == "disguise" and isinstance(v, Mapping):
            ext_out[k], m = _redact_disguise(v, ren)
            if m:
                moved[k] = m
        elif k == "disguise_retro" and isinstance(v, Mapping):
            ext_out[k], m = _redact_retro(v)
            if m:
                moved[k] = {"public_by_family_hidden": m}
        elif k in PUBLIC_EXTENSIONS and k != EXTENSION:
            ext_out[k] = v
        else:
            # private by default: an extension nobody listed as needed for
            # public verification (the key name only is logged)
            moved[k] = v
            log.warning("lane_d_report_privacy boundary=%s extension %r is not public: "
                        "moved to the private sidecar", int(boundary), k)
    sidecar = {"schema": SIDECAR_SCHEMA, "boundary": int(boundary),
               "public_rows_sha256": (out.get("public") or {}).get("rows_sha256"),
               "ids": [[ren[i], i] for i in sorted(ren, key=lambda x: ren[x])],
               "moved": moved}
    side_sha = hashlib.sha256(canonical_json(sidecar)).hexdigest()
    ext_out[EXTENSION] = {"schema": SCHEMA, "sidecar_sha256": side_sha, "id_rule": ID_RULE,
                          "moved": sorted(moved)}
    out["extensions"] = ext_out
    return out, sidecar


# ── the sidecar on disk ─────────────────────────────────────────────────────


def sidecar_dir(state_path) -> Path:
    p = Path(state_path)
    return p.parent / f"{p.stem}_private"


def sidecar_path(state_path, boundary: int) -> Path:
    return sidecar_dir(state_path) / f"lane_d_private_{int(boundary)}.json"


def sidecar_bytes(sidecar: Mapping) -> bytes:
    from .lane_d_report import canonical_json

    return canonical_json(sidecar)


def save_sidecar(state_path, boundary: int, sidecar: Mapping) -> Path:
    """Write (dir 0700, file 0600, atomic); an existing file must be byte
    identical (a re-call at a settled boundary is deterministic)."""
    d = sidecar_dir(state_path)
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    path = sidecar_path(state_path, boundary)
    data = sidecar_bytes(sidecar)
    if path.exists():
        if path.read_bytes() != data:
            raise PrivacyError(f"{path}: an existing private sidecar differs (never "
                               "overwritten)")
        os.chmod(path, 0o600)
        return path
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return path


# ── verification (the owner / an auditor holding the sidecar) ──────────────


def verify(report: Mapping, sidecar_raw: bytes, *, salt: bytes | None = None) -> list[str]:
    """Problems (``[]`` = verified): the signed commitment, the id map
    against the signed report, the encoding check on the sidecar's real
    scores, and (``salt`` given) every opaque token."""
    from ..shared.disguise import encoded_rows_problems
    from .lane_d_report import rows_sha256

    rec = ((report.get("extensions") or {}).get(EXTENSION) or {})
    if rec.get("schema") != SCHEMA:
        return ["the report carries no report_privacy record"]
    probs = []
    if hashlib.sha256(bytes(sidecar_raw)).hexdigest() != rec.get("sidecar_sha256"):
        probs.append("sidecar sha256 is not the signed commitment")
    try:
        side = json.loads(sidecar_raw)
    except ValueError:
        return probs + ["sidecar is not JSON"]
    if side.get("schema") != SIDECAR_SCHEMA or side.get("boundary") != report.get("boundary"):
        probs.append("sidecar schema / boundary is not the report's")
    pub = report.get("public") or {}
    if pub and side.get("public_rows_sha256") != rows_sha256(pub.get("rows") or []):
        probs.append("sidecar public_rows_sha256 is not the signed rows'")
    ids = {str(a): str(b) for a, b in side.get("ids") or ()}
    signed = set()
    for s in pub.get("sources") or ():
        for w in s.get("windows") or ():
            part = str(w["window_id"]).split("|")
            if len(part) == 3 and part[0] == "aug" and OPAQUE_RE.match(part[2]):
                signed.add(str(w["window_id"]))
            elif len(part) == 3 and _is_label(part[2]):
                probs.append(f"a hidden label in a signed copy id ({part[2][:1]}...)")
    if signed != set(ids):
        probs.append(f"id map covers {len(ids)} ids, the report signs {len(signed)}")
    for pid, iid in ids.items():
        m = _HIDDEN_COPY.match(iid)
        if m is None or not pid.startswith(m.group(1) + "|"):
            probs.append("an id map entry is not <parent>-preserving")
            break
        if salt is not None and pid != m.group(1) + "|" + opaque_token(
                salt, boundary=int(report["boundary"]), block_hash=_block_hash(report),
                internal_id=iid):
            probs.append("an opaque token is not the salted HMAC of its copy")
            break
    real = ((side.get("moved") or {}).get("disguise") or {}).get("real")
    if real is not None:
        full = copy.deepcopy(dict(report))
        full.setdefault("extensions", {}).setdefault("disguise", {})["real"] = real
        probs += [f"encoding: {p}" for p in encoded_rows_problems(full)]
    return probs


def _block_hash(report: Mapping) -> str:
    for k, f in (("draw", "boundary_block_hash"), ("gate", "block_hash")):
        v = (report.get(k) or {}).get(f) if isinstance(report.get(k), Mapping) else None
        if v:
            return str(v)
    src = ((report.get("public") or {}).get("sources") or [{}])[0]
    return str(src.get("seed", "")).partition(":")[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -P -m cascade.validator.lane_d_privacy",
                                 description="Verify a lane D private sidecar against the "
                                             "signed report's commitment.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--report", required=True, help="the signed lane_d_report_<b>.json")
    v.add_argument("--sidecar", help="the sidecar (default: beside --state)")
    v.add_argument("--state", help="lane_d_state.json (locates the sidecar)")
    v.add_argument("--tokens", action="store_true",
                   help="also check every opaque token (needs CASCADE_AUG_SALT in the env)")
    a = ap.parse_args(argv)
    report = json.loads(Path(a.report).read_text())
    side = Path(a.sidecar) if a.sidecar else (
        sidecar_path(a.state, int(report["boundary"])) if a.state else None)
    if side is None:
        ap.error("--sidecar or --state is required")
    salt = None
    if a.tokens:
        from ..shared.aug_registry import load_salt

        salt = load_salt()
    probs = verify(report, side.read_bytes(), salt=salt)
    for p in probs:
        print(f"FAIL {p}")
    print("OK" if not probs else f"{len(probs)} problem(s)")
    return 0 if not probs else 1


__all__ = ["DISGUISE_PUBLIC_KEYS", "EXTENSION", "ID_FORM", "OPAQUE_RE", "PUBLIC_EXTENSIONS",
           "PrivacyError", "opaque_token", "privacy_active", "privatize", "save_sidecar",
           "sidecar_path", "verify"]

if __name__ == "__main__":
    sys.exit(main())
