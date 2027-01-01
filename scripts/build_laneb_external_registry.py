#!/usr/bin/env python3
"""(Re)build the lane B external-weights registry
(``cascade/laneb_arch/data/external_registry.json``,
:mod:`cascade.laneb_arch.external_screen`) from PINNED Hugging Face
revisions. Nothing is stored on disk but the registry: each
``model.safetensors`` is STREAMED once (one range request from the header
on), and every float tensor with >= MIN_ELEMS elements is summarised (shape,
absolute byte range, sha256, norm, first HEAD values) while it passes
through. No weights are committed, nothing is unpickled, nothing runs.

The code vocabulary (rule 3) comes from the pinned public TSFM package
sources: PyPI wheels (sha256-checked) and GitHub tarballs at a commit, read
in memory and parsed with ``ast`` (never imported). An identifier counts
when it is DISTINCTIVE (compound, >= 6 chars), in exactly one package and in
no cascade source (the repo's own vocabulary + builtins is the baseline).

    nice -n 19 python -P scripts/build_laneb_external_registry.py [--out PATH] [--only REPO]

Network: ~6.5 GB streamed (the 22 checkpoints), ~4 MB of package sources.
Memory: one tensor at a time (the largest is 37.7M elements, ~0.3 GB f64).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import struct
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cascade.laneb_arch import external_screen as X  # noqa: E402

# the design audit's 22 public checkpoints (2027-01-01), pinned by revision
MODELS = (
    ("mistralai/Timestral-5M", "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"),
    ("mistralai/Timestral-28M", "49b26409ac87b5935539a5d8ffe7f397b720db47"),
    ("mistralai/Timestral-123M", "5a147287addda85f6acd8da3fb8858fe9af7e8f7"),
    ("mistralai/Timestral-209M", "9874d252ab0aae16f7f7c999f98f98d6ad7d8365"),
    ("amazon/chronos-bolt-tiny", "b2a474ce261ca45f27a2113e01fc731cf34f9095"),
    ("amazon/chronos-bolt-mini", "45d786f01ea3f5a3aa89da750b4ffc276122e111"),
    ("amazon/chronos-bolt-small", "a910a04544e1ca518777f0ebc30f0ca2a0ea08bb"),
    ("amazon/chronos-3-tiny", "54f1ce6f9b179e4d276c025ba91ccb17c93df235"),
    ("amazon/chronos-3-synth-tiny", "93409134b8e43dc29d3c3db93f762eba2dc19b56"),
    ("amazon/chronos-3-mini", "beab35ff4ac40b6a0c1c814cc2911c87af64cc2f"),
    ("amazon/chronos-2", "915ec4364a8c2ad819c5cbfaf17fb092943969b0"),
    ("amazon/chronos-t5-tiny", "66d386d445a0bec4ac959388767900d8157f72f7"),
    ("Datadog/Toto-2.0-4m", "8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9"),
    ("Datadog/Toto-2.0-22m", "685e4ae3e2be8d8998025e53dd98e7fdcb296a89"),
    ("Datadog/Toto-2.0-313m", "a7bab288f5e95f8606f8306f86659357e1c001ef"),
    ("Datadog/Toto-Open-Base-1.0", "0411ceb27bdf7fc3e4892e99edc8ad08192dc3c5"),
    ("google/timesfm-2.5-200m-pytorch", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"),
    ("Salesforce/moirai-1.1-R-small", "0c24ab99db2c1a70ea2a0fc03bf113329772ac64"),
    ("Salesforce/moirai-2.0-R-small", "30f43ff08c8494f4943ae1521e9d4e94a0fbb389"),
    ("Salesforce/moirai-moe-1.0-R-small", "deabb2c17d2b5c5a1c13d522473beb29ff354c3f"),
    ("NX-AI/TiRex-2", "352636173653592b6dceb3fbeee9224ca97952a9"),
    ("AutonLab/MOMENT-1-small", "411e288267f82cce86296dbe4d6c8bc533cc162f"),
)

# the 2027-01-01 hardening's extension (cascade/laneb_arch/data/
# external_registry_ext.json; merged only with external_screen_hardened):
# further public forecasters, pinned by revision (safetensors checkpoints
# only: nothing is unpickled)
EXT_MODELS = (
    ("ibm-granite/granite-timeseries-ttm-r1", "f04bebdd4c13475b006ce72672e74c9dc28871dc"),
    ("ibm-granite/granite-timeseries-ttm-r2", "d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f"),
    ("ibm-granite/granite-timeseries-flowstate-r1", "05effc6cb39ee16dce9dd0064ed1a76e4b8ff464"),
    ("ibm-granite/granite-timeseries-patchtst-fm-r1", "151f9c6d576281b95c2ff784d0863bd3f12c80f1"),
    ("time-series-foundation-models/Lag-Llama", "72dcfc29da106acfe38250a60f4ae29d1e56a3d9"),
    ("Maple728/TimeMoE-50M", "446753ee48ff3726d0606a81d0092d54acee995e"),
    ("Maple728/TimeMoE-200M", "794591bfeb1225fdf742cec0f4c71f20c3f3b87e"),
    ("mldi-lab/Kairos_10m", "786ecafbb3fb1e33208ebdd706e0ccb09e3486ef"),
    ("mldi-lab/Kairos_23m", "5123edcc9d6ee6f495bef78ec9fb63bb00ce878d"),
    ("mldi-lab/Kairos_50m", "b788434dd95f9893be002e6858bfb2afb0e3f360"),
    ("amazon/chronos-t5-mini", "dfd63b70f89d0839c6475db37fc86a52f166ab32"),
    ("amazon/chronos-t5-small", "9f3b5a35068afff053d560264a07c79f8f777a53"),
    ("amazon/chronos-t5-base", "532b2355ce68626be9929d01754c8cd9def1f06d"),
    ("amazon/chronos-t5-large", "8959a67124eaa6219911b50c06d832c64c541836"),
    ("amazon/chronos-bolt-base", "64e60f42d25e2774fb7b95e1f6ea8d9999d6dcd3"),
    ("thuml/sundial-base-128m", "3212e42564493f520593e5414af4367fc4b49226"),
)

# the public TSFM package sources (the audit's set), pinned
WHEELS = (
    ("chronos", "https://files.pythonhosted.org/packages/8a/83/8907d104e2e80751ce04283b1775a6d2d1"
                "a0b8967de6ba51cebd46ae1f92/chronos_forecasting-3.0.0-py3-none-any.whl",
     "8d0fada954b4823477ecfe5d06672183083bb6081751541cdc0184afe3894119"),
    ("toto", "https://files.pythonhosted.org/packages/94/b6/5b84590d2618d318429d63f07bba6148464"
             "bb874e194655c4c659406ae77/toto_ts-0.2.0-py3-none-any.whl",
     "8b51bb55ccf6a4dad4a517760accf3f41300f4256ad9a388fd1fe0f045a7bb9e"),
    ("timesfm", "https://files.pythonhosted.org/packages/d9/08/06f17372e1843e203d579241ce199594"
                "a22d5c705a3315623697f50697f6/timesfm-3.0.2-py3-none-any.whl",
     "cfa3d22ddc3f019f0d9d95f19055428c4a4713526dafd7e5d1a7769782e7613f"),
    ("uni2ts", "https://files.pythonhosted.org/packages/c7/63/88496b93cdf9f8dad1b984a0f9d3c3df3e"
               "4c25e0e16a68bce93214ac0a1b/uni2ts-2.0.0-py3-none-any.whl",
     "7bb185392885e3f0cb53773a5fb0b922d99bf56e93790332d23abb3a4fa01612"),
    ("tirex", "https://files.pythonhosted.org/packages/2a/03/25b6e53bfef109ea29d1fce4c7224aa5ea"
              "5e5ca42433d2494058262a4a64/tirex_ts-1.4.2-py3-none-any.whl",
     "e470b2e1a4ad2fe6ab95012da6b92ffa20f69ff3a5d44b5b37ba3cd86ff2b2e0"),
    ("moment", "https://files.pythonhosted.org/packages/e1/96/640c2c6e59431ba0a108fef5cea00f1686"
               "a61dfcfa9d289725e48ee05c3c/momentfm-0.1.4-py3-none-any.whl",
     "3ddf7b6b034a9fda406d759daf1e23b757565e22ebf2d0804de30ad324bfd165"),
)
GIT = (
    # the [marketcast] extra's pin (pyproject.toml)
    ("timestral", "mistralai/timestral", "a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"),
    ("lag-llama", "time-series-foundation-models/lag-llama",
     "df7531a83a19b3c6a0222d703ca9bf59ef7a6ab9"),
)
# third-party model / publisher names (a NOTICE or licence naming one is rule 3)
NAMES = ("Timestral", "Mistral AI", "Chronos", "Chronos-Bolt", "Toto", "Datadog", "TimesFM",
         "Moirai", "uni2ts", "Salesforce", "TiRex", "NX-AI", "MOMENT-1", "momentfm", "AutonLab",
         "Lag-Llama", "lag_llama", "Sundial", "Time-MoE", "TimeGPT", "Granite", "TTM",
         "PatchTST-FM", "FlowState")
UA = {"User-Agent": "cascade-laneb-external-registry"}


def _get(url: str, headers: dict | None = None, timeout: float = 120.0):
    return urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(headers or {})}),
                                  timeout=timeout)


def _read_exact(r, n: int, h) -> bytes:
    out = bytearray()
    while len(out) < n:
        b = r.read(min(n - len(out), 8 << 20))
        if not b:
            raise RuntimeError("stream ended early")
        out += b
    h.update(out)
    return bytes(out)


def summarise(repo: str, revision: str) -> dict:
    """One pinned checkpoint, streamed."""
    m = {"repo": repo, "revision": revision, "file": "model.safetensors"}
    url = X.model_url(m)
    h = hashlib.sha256()
    t0 = time.monotonic()
    with _get(url) as r:
        size = int(r.headers.get("Content-Length") or 0)
        (n,) = struct.unpack("<Q", _read_exact(r, 8, h))
        header = json.loads(_read_exact(r, n, h))
        header.pop("__metadata__", None)
        base = 8 + n
        order = sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])
        pos = 0
        rows, float_elems, n_float, n_const = [], 0, 0, 0
        for name, t in order:
            a, b = t["data_offsets"]
            if a > pos:
                _read_exact(r, a - pos, h)                 # padding between tensors
            raw = _read_exact(r, b - a, h)
            pos = b
            dt, shape = t["dtype"], [int(x) for x in t["shape"]]
            if dt not in X._FLOAT:
                continue
            numel = math.prod(shape)
            n_float += 1
            float_elems += numel
            row = X.registry_row(name, dt, shape, base + a, raw)
            if row is not None:
                rows.append(row)
            elif numel >= X.MIN_ELEMS:
                n_const += 1
        tail = r.read()
        h.update(tail)
    m.update(bytes=size or base + pos + len(tail), sha256=h.hexdigest(),
             float_elems=int(float_elems), float_tensors=n_float, trivial_tensors=n_const,
             tensors=rows)
    print(f"{repo:36} {revision[:12]} {len(rows):4} rows  {float_elems / 1e6:8.2f}M float elems"
          f"  sha {m['sha256'][:12]}  {time.monotonic() - t0:6.1f}s", flush=True)
    return m


def _py_texts_from_wheel(url: str, sha: str) -> list[str]:
    with _get(url) as r:
        blob = r.read()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise RuntimeError(f"{url}: sha256 mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return [z.read(n).decode("utf-8", "replace") for n in z.namelist() if n.endswith(".py")]


def _py_texts_from_git(slug: str, commit: str) -> list[str]:
    with _get(f"https://codeload.github.com/{slug}/tar.gz/{commit}") as r:
        blob = r.read()
    out = []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".py") and "/tests/" not in m.name:
                f = tf.extractfile(m)
                if f is not None:
                    out.append(f.read().decode("utf-8", "replace"))
    return out


def code_vocabulary() -> dict:
    pk: dict[str, set] = {}
    sources = {}
    for name, url, sha in WHEELS:
        pk[name] = set().union(*(X.identifiers(t) for t in _py_texts_from_wheel(url, sha)))
        sources[name] = {"wheel": url.rsplit("/", 1)[-1], "sha256": sha}
    for name, slug, commit in GIT:
        pk[name] = set().union(*(X.identifiers(t) for t in _py_texts_from_git(slug, commit)))
        sources[name] = {"git": f"https://github.com/{slug}", "commit": commit}
    base = set(X.BASE_WORDS)
    for p in sorted((REPO_ROOT / "cascade").rglob("*.py")):
        base |= X.identifiers(p.read_text(encoding="utf-8", errors="replace"))
    out = {}
    for name, ids in sorted(pk.items()):
        others = set().union(*(v for k, v in pk.items() if k != name))
        spec = sorted(i for i in ids - others - base if X.distinctive(i))
        out[name] = {**sources[name], "ids": spec}
        print(f"code {name:10} {len(ids):6} ids, {len(spec):5} specific", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(X.REGISTRY_PATH))
    ap.add_argument("--only", action="append", default=None,
                    help="rebuild only these repos (the rest is kept from --out)")
    ap.add_argument("--skip-code", action="store_true", help="keep the code vocabulary")
    ap.add_argument("--ext", action="store_true",
                    help="build the hardening's extension registry (EXT_MODELS, no code "
                         "vocabulary) into external_registry_ext.json")
    args = ap.parse_args(argv)
    if args.ext and args.out == str(X.REGISTRY_PATH):
        args.out = str(X.EXT_REGISTRY_PATH)
    out = Path(args.out)
    old = json.loads(out.read_text()) if out.is_file() else {}
    keep = {m["repo"]: m for m in old.get("models") or []}
    models = []
    for repo, rev in (EXT_MODELS if args.ext else MODELS):
        if args.only and repo not in args.only and repo in keep and keep[repo]["revision"] == rev:
            models.append(keep[repo])
            continue
        models.append(summarise(repo, rev))
    code = {"packages": {}, "names": []} if args.ext else \
        dict(old.get("code") or {}) if args.skip_code else {
            "packages": code_vocabulary(), "names": list(NAMES)}
    doc = {"schema": X.REGISTRY_SCHEMA, "min_elems": X.MIN_ELEMS, "head": X.HEAD,
           "built": time.strftime("%Y-%m-%d", time.gmtime()),
           "row": ["name", "dtype", "shape", "offset", "nbytes", "norm", "sha256", "head"],
           "models": models, "code": code}
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, separators=(",", ":"), sort_keys=True)
    out.write_text(text + "\n")
    print(f"wrote {out} ({len(text) / 1e3:.0f} kB, {sum(len(m['tensors']) for m in models)} rows,"
          f" sha {hashlib.sha256((text + chr(10)).encode()).hexdigest()[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
