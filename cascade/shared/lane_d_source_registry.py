"""Lane D's content-addressed public SOURCE REGISTRY (owner 2027-01-02: the
extensible, backward-compatible satellite migration; activation disabled).

``lane-d-report/1`` names its two public sources through code constants that
every released satellite checker pins (``cascade/audit/lane_d.py``
``PUBLIC_PINS``), so a new historical source needs a satellite release. The
registry replaces those constants with DATA, once:

* the **registry** (this module's format, :data:`REGISTRY_SCHEMA`) is one
  canonical-JSON document listing every public source in force: its name, its
  pinned revision (an HF commit, or a snapshot's content hash), its index and
  file-list hashes, its licence class, its draw parameters and its keep-quota
  rule, plus the keep rule's parameters. It is addressed by the sha256 of its
  bytes, and its bytes must be the canonical serialisation of the document
  (:func:`canonical`), so the hash is unambiguous;
* the signed ``lane-d-report/2`` commits it (``public.registry = {schema,
  ref, sha256}``);
* the config in force names it: ``[lane_d] public_registry_ref``
  (``<repo>@<revision>``, a content-addressed data key, the
  ``real_corpus_ref`` precedent) and ``[lane_d] public_registry_sha256``;
* a dual-read checker takes its pin set from the registry the report
  commits, after checking that the commitment is the config's and that the
  bytes hash to it (:class:`RegistryStore`).

A future source is then a registry revision plus a config change, never a
satellite release. Stdlib only: the audit (invariant 12) and the producer
both read this FORMAT; each re-states its own checks of a report against it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path

REGISTRY_SCHEMA = "lane-d-source-registry/1"
# The file a published registry revision holds (an HF dataset repo at a
# pinned commit); the local store keeps it as ``<sha256>.json``.
REGISTRY_FILE = "lane_d_source_registry.json"
RELEASE_STORE = Path(__file__).resolve().parents[2] / "data" / "lane_d" / "source_registries"
STORE_ENV = "CASCADE_LANE_D_REGISTRY_DIR"
DEFAULT_CACHE = Path.home() / ".cache" / "cascade" / "lane_d_registries"

# A source name: also the window-id prefix and a verdict ``sources`` key.
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HF_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
PROVENANCE_KINDS = ("hf", "snapshot")
# The licence class (owner 2027-01-02 rule: only clearly permitted sources):
#   redistributable: collection, commercial evaluation, derived data and
#     redistribution all permitted;
#   eval_only: collection, commercial evaluation and derived data permitted,
#     redistribution not (the snapshot is never redistributed);
#   per_item: a collection whose items carry their own licences, each item
#     admitted only under a permitted one (RMISC's per-folder meta.json).
# A source on licence hold is never in a registry.
LICENCE_CLASSES = ("redistributable", "eval_only", "per_item")
QUOTA_RULES = ("series", "fixed")
SOURCE_KEYS = frozenset({"name", "provenance", "index_sha256", "files_sha256", "n_series",
                         "total_values", "licence", "draw", "quota"})
PROVENANCE_KEYS = frozenset({"kind", "repo", "revision", "publication"})
DRAW_KEYS = frozenset({"n_windows", "min_history", "multi_window"})
KEEP_KEYS = frozenset({"total", "extra_share", "source_cap", "small_cap", "small_values"})
TOP_KEYS = frozenset({"schema", "keep", "sources"})
MAX_SOURCES = 256


class RegistryError(ValueError):
    """The registry document is malformed (the committed bytes are at fault)."""


class RegistryUnavailable(LookupError):
    """The registry bytes a commitment names cannot be obtained or do not hash
    to it (the store is at fault, never the report: a checker retries)."""


def canonical(doc) -> bytes:
    """The registry's one byte form: ``sort_keys``, compact, ASCII, no NaN."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


def is_ref(value) -> bool:
    """``<repo>@<revision>`` with both parts non-empty (the PINNED_REF_KEYS form)."""
    if not isinstance(value, str):
        return False
    repo, sep, rev = value.partition("@")
    return bool(sep and repo.strip() and rev.strip()) and "@" not in rev


def is_sha(value) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _int(x, what: str, lo: int = 0) -> int:
    if type(x) is not int or x < lo:
        raise RegistryError(f"{what} must be an integer >= {lo}; got {x!r}")
    return x


def _unit(x, what: str, lo_open: bool = False) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) \
            or not (float(x) > 0.0 if lo_open else float(x) >= 0.0) or float(x) > 0.30:
        raise RegistryError(f"{what} must be a number in {'(' if lo_open else '['}0, 0.30]; "
                            f"got {x!r}")
    return float(x)


def _closed(obj, keys: frozenset, what: str) -> dict:
    if not isinstance(obj, dict):
        raise RegistryError(f"{what} must be an object")
    if set(obj) != set(keys):
        raise RegistryError(f"{what}: keys {sorted(obj)} are not {sorted(keys)}")
    return obj


def _source(i: int, s) -> dict:
    s = _closed(s, SOURCE_KEYS, f"sources[{i}]")
    name = s["name"]
    if not isinstance(name, str) or not NAME_RE.fullmatch(name) or name == "live":
        raise RegistryError(f"sources[{i}].name {name!r} is not ^[a-z][a-z0-9_]{{1,63}}$ "
                            "(or is the reserved 'live')")
    at = f"source {name}"
    for k in ("index_sha256", "files_sha256"):
        if not is_sha(s[k]):
            raise RegistryError(f"{at}: {k} must be 64 lower-case hex characters")
    _int(s["n_series"], f"{at}: n_series", 1)
    _int(s["total_values"], f"{at}: total_values", 1)
    p = _closed(s["provenance"], PROVENANCE_KEYS, f"{at}: provenance")
    if p["kind"] not in PROVENANCE_KINDS:
        raise RegistryError(f"{at}: provenance.kind must be one of {PROVENANCE_KINDS}")
    pub = p["publication"]
    if not isinstance(pub, str) or not pub or any(c.isspace() for c in pub):
        raise RegistryError(f"{at}: provenance.publication must be a URL or 'withheld'")
    if p["kind"] == "hf":
        if not isinstance(p["repo"], str) or not _HF_REPO.fullmatch(p["repo"]) \
                or not isinstance(p["revision"], str) or not _HEX40.fullmatch(p["revision"]):
            raise RegistryError(f"{at}: an hf source pins <org>/<repo> at a 40-hex commit")
    else:
        if p["repo"] != f"private:{name}" or p["revision"] != s["files_sha256"]:
            raise RegistryError(f"{at}: a snapshot source is repo 'private:{name}' at revision "
                                "= files_sha256 (content-addressed)")
    lic = s["licence"]
    if not isinstance(lic, dict) or set(lic) != {"class", "name"} \
            or lic["class"] not in LICENCE_CLASSES \
            or not isinstance(lic["name"], str) or not lic["name"].strip():
        raise RegistryError(f"{at}: licence must be {{class in {LICENCE_CLASSES}, name}}")
    d = _closed(s["draw"], DRAW_KEYS, f"{at}: draw")
    _int(d["n_windows"], f"{at}: draw.n_windows", 1)
    _int(d["min_history"], f"{at}: draw.min_history", 1)
    if not isinstance(d["multi_window"], bool):
        raise RegistryError(f"{at}: draw.multi_window must be a boolean")
    q = s["quota"]
    if not isinstance(q, dict) or set(q) != {"rule"} or q["rule"] not in QUOTA_RULES:
        raise RegistryError(f"{at}: quota must be {{rule in {QUOTA_RULES}}}")
    return s


def parse_registry(data: bytes) -> dict:
    """The validated registry document of ``data`` (:class:`RegistryError`
    names the first defect). ``data`` must be the document's canonical bytes."""
    try:
        doc = json.loads(bytes(data).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise RegistryError(f"registry is not JSON: {e}") from None
    if not isinstance(doc, dict) or doc.get("schema") != REGISTRY_SCHEMA:
        got = doc.get("schema") if isinstance(doc, dict) else type(doc).__name__
        raise RegistryError(f"registry schema {got!r}")
    try:
        if canonical(doc) != bytes(data):
            raise RegistryError("registry bytes are not its canonical serialisation")
    except (TypeError, ValueError) as e:
        raise RegistryError(f"registry is not canonical JSON: {e}") from None
    _closed(doc, TOP_KEYS, "registry")
    keep = _closed(doc["keep"], KEEP_KEYS, "keep")
    _int(keep["total"], "keep.total", 1)
    _unit(keep["extra_share"], "keep.extra_share")
    cap = _unit(keep["source_cap"], "keep.source_cap", lo_open=True)
    if _unit(keep["small_cap"], "keep.small_cap", lo_open=True) > cap:
        raise RegistryError("keep.small_cap must be <= keep.source_cap")
    _int(keep["small_values"], "keep.small_values", 0)
    srcs = doc["sources"]
    if not isinstance(srcs, list) or not 1 <= len(srcs) <= MAX_SOURCES:
        raise RegistryError(f"sources must be a list of 1..{MAX_SOURCES} sources")
    for i, s in enumerate(srcs):
        _source(i, s)
    names = [s["name"] for s in srcs]
    if names != sorted(set(names)):
        raise RegistryError("sources must be unique and sorted by name")
    if not any(s["quota"]["rule"] == "series" for s in srcs):
        raise RegistryError("at least one source must take the series-proportional rest")
    if keep["extra_share"] > 0.0 and not any(s["quota"]["rule"] == "fixed" for s in srcs):
        raise RegistryError("keep.extra_share > 0 with no fixed-quota source")
    return doc


def sources_of(doc: Mapping) -> dict[str, dict]:
    return {str(s["name"]): s for s in doc["sources"]}


def _even_split(total: int, caps: Mapping[str, int]) -> dict[str, int]:
    """Re-stated from ``cascade/eval/lane_d_public_extra._even_split`` (the
    tests pin the equality): water-filling, remainders to the first keys."""
    got = {k: 0 for k in caps}
    left = int(total)
    open_ = sorted(k for k in caps if caps[k] > 0)
    while left > 0 and open_:
        share, rem = divmod(left, len(open_))
        nxt = []
        for i, k in enumerate(open_):
            want = share + (1 if i < rem else 0)
            take = min(want, caps[k] - got[k])
            got[k] += take
            left -= take
            if got[k] < caps[k]:
                nxt.append(k)
        open_ = nxt
    return got


def fixed_quotas(doc: Mapping) -> dict[str, int] | None:
    """The fixed keep quotas the registry's ``keep`` parameters give its
    ``fixed``-rule sources (``None`` when it has none: the series rule alone,
    as under ``lane-d-report/1``): ``floor(extra_share * total)`` split
    evenly, each source capped at ``source_cap`` of the total, or
    ``small_cap`` below ``small_values`` stored values."""
    keep = doc["keep"]
    fixed = {str(s["name"]): int(s["total_values"]) for s in doc["sources"]
             if s["quota"]["rule"] == "fixed"}
    if not fixed:
        return None
    total = int(keep["total"])
    budget = int(math.floor(float(keep["extra_share"]) * total + 1e-9))
    caps = {k: int(math.floor((float(keep["small_cap"]) if v < int(keep["small_values"])
                               else float(keep["source_cap"])) * total + 1e-9))
            for k, v in fixed.items()}
    return dict(sorted(_even_split(budget, caps).items()))


def commitment(doc: Mapping, ref: str) -> dict:
    """The report's ``public.registry`` for ``doc`` published at ``ref``."""
    return {"schema": REGISTRY_SCHEMA, "ref": str(ref), "sha256": sha256_hex(canonical(doc))}


# ── the local, content-addressed store ─────────────────────────────────────


def _hf_download(ref: str) -> bytes:   # pragma: no cover - network, never in tests
    from huggingface_hub import hf_hub_download

    repo, _, rev = ref.partition("@")
    path = hf_hub_download(repo_id=repo, filename=REGISTRY_FILE, revision=rev,
                           repo_type="dataset")
    return Path(path).read_bytes()


class RegistryStore:
    """Registry bytes by sha256: an in-memory mapping (``{sha256: bytes}``),
    then the release's ``data/lane_d/source_registries/<sha256>.json``, then
    the local cache (``$CASCADE_LANE_D_REGISTRY_DIR`` or
    ``~/.cache/cascade/lane_d_registries``), then, when ``fetch`` is set, one
    download of ``ref`` (written to the cache once it hashes right). Bytes
    that do not hash to the asked sha256 are never returned."""

    def __init__(self, mapping: Mapping[str, bytes] | None = None, *, dirs=None,
                 fetch: Callable[[str], bytes] | None = None):
        self.mapping = {str(k): bytes(v) for k, v in (mapping or {}).items()}
        if dirs is None:
            dirs = [RELEASE_STORE, Path(os.environ.get(STORE_ENV) or DEFAULT_CACHE)]
        self.dirs = [Path(d) for d in dirs]
        self.fetch = fetch

    @classmethod
    def of(cls, registries) -> RegistryStore:
        """``registries`` as a store: a store, a ``{sha256: bytes}`` mapping,
        a directory, or ``None`` (the default store, no download)."""
        if isinstance(registries, RegistryStore):
            return registries
        if registries is None:
            return cls()
        if isinstance(registries, Mapping):
            return cls(registries, dirs=[])
        return cls(dirs=[Path(registries)])

    def get(self, sha256: str, ref: str = "") -> bytes:
        if not is_sha(sha256):
            raise RegistryUnavailable(f"registry sha256 {sha256!r} is not 64 hex")
        bad = []
        cands = [self.mapping[sha256]] if sha256 in self.mapping else []
        for d in self.dirs:
            p = d / f"{sha256}.json"
            try:
                cands.append(p.read_bytes())
            except OSError:
                continue
        for data in cands:
            if sha256_hex(data) == sha256:
                return data
            bad.append("a stored copy does not hash to it")
        if self.fetch is not None and is_ref(ref):
            try:
                data = bytes(self.fetch(ref))
            except Exception as e:  # noqa: BLE001 - any download failure is a retry
                raise RegistryUnavailable(f"registry {ref} ({sha256[:12]}) download failed: "
                                          f"{type(e).__name__}: {e}") from None
            if sha256_hex(data) != sha256:
                raise RegistryUnavailable(f"registry {ref} does not hash to {sha256[:12]}")
            for d in self.dirs[1:] or self.dirs:
                try:
                    d.mkdir(parents=True, exist_ok=True)
                    tmp = d / f".{sha256}.json.tmp"
                    tmp.write_bytes(data)
                    tmp.replace(d / f"{sha256}.json")
                    break
                except OSError:
                    continue
            return data
        raise RegistryUnavailable(f"registry {ref or '?'} ({sha256[:12]}) is not in the local "
                                  f"store{' (' + bad[0] + ')' if bad else ''}; fetch "
                                  f"{REGISTRY_FILE} at that ref into "
                                  f"{self.dirs[-1] if self.dirs else 'the store'}/"
                                  f"<sha256>.json")

    def document(self, sha256: str, ref: str = "") -> dict:
        """The parsed document (``RegistryUnavailable`` / ``RegistryError``)."""
        return parse_registry(self.get(sha256, ref))


def default_store(*, fetch: bool = False) -> RegistryStore:
    """The store a validator uses: release dir + cache, with the HF download
    when ``fetch`` (the satellite's audit path; never in a test)."""
    return RegistryStore(fetch=_hf_download if fetch else None)


__all__ = ["DEFAULT_CACHE", "LICENCE_CLASSES", "NAME_RE", "PROVENANCE_KINDS", "QUOTA_RULES",
           "REGISTRY_FILE", "REGISTRY_SCHEMA", "RELEASE_STORE", "STORE_ENV", "RegistryError",
           "RegistryStore", "RegistryUnavailable", "canonical", "commitment", "default_store",
           "fixed_quotas", "is_ref", "is_sha", "parse_registry", "sha256_hex", "sources_of"]
