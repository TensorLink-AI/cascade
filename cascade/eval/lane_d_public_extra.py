"""Lane D public half: EXTRA historical sources (owner 2027-01-02, corpus
expansion phase 2; default OFF).

The public half draws from the pinned sources of
:data:`~cascade.eval.lane_d_public_index.PUBLIC_SOURCES` (GiftEvalPretrain,
RMISC). This module adds a second, release-pinned registry of extra
historical sources (``data/lane_d/public_extra_sources.toml``,
:data:`REGISTRY_SCHEMA`) and the rule that lets them into a settlement:

* **Registry** (release content, never an overlay): one ``[[source]]`` per
  private, versioned snapshot built by ``scripts/laned_public_admit.py``.
  Each pins ``repo`` (``private:<name>``), ``revision`` (= the snapshot's
  ``files_sha256``: content-addressed), ``index_sha256``, ``files_sha256``,
  ``n_series`` and ``total_values``, plus its licence matrix row (four
  separate columns: collection, commercial evaluation, derived data,
  redistribution) and per-model contamination metadata. An index whose
  manifest does not carry the pinned hashes is refused
  (:func:`~cascade.eval.lane_d_public_index.load_manifest`). Only
  ``licence.verdict = "clear"`` sources may be listed.
* **In force** (:func:`sources_in_force`): the base sources, plus every
  registry source named in ``[lane_d] public_extra_sources`` once the
  settlement boundary is ``>= public_extra_from_block > 0``. Empty list or
  block 0 = off: the draw, the keep rule and the signed report are byte for
  byte as before.
* **Allocation** (:func:`extra_fixed_quotas`): the extra sources together
  get ``floor(public_extra_share * total)`` of the judged public windows,
  split evenly (water-filling, ties by name), each capped at
  ``public_extra_source_cap`` of the total, or ``public_extra_small_cap``
  for a source holding fewer than ``public_extra_small_values`` stored
  values (length x channels over its index: a family a history bank of that
  size stores whole). What the caps leave stays with the base sources, which
  are displaced in proportion to their keep with the extras off (owner
  2027-01-02 "proportional displacement": RMISC's fill of a GiftEvalPretrain
  shortfall shrinks by the same fraction as GiftEvalPretrain;
  :func:`~cascade.validator.lane_d_public.keep_plan`).

Everything is a pure function of the registry, the config, the indexes and
the block hash, so an auditor re-derives it (``extensions.public_keep``
records the fixed quotas). Stdlib + numpy.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .lane_d_public_index import PublicSource

REGISTRY_SCHEMA = "lane-d-public-extra/1"
REGISTRY_PATH = (Path(__file__).resolve().parents[2] / "data" / "lane_d"
                 / "public_extra_sources.toml")
F64_LAYOUT = "f64_concat"
LICENCE_COLUMNS = ("collection", "commercial_eval", "derived", "redistribution")
LICENCE_ANSWERS = ("yes", "no", "conditional", "unclear")
LICENCE_VERDICTS = ("clear", "hold")
CONTAMINATION_STATUSES = ("verified_overlap", "unknown", "none_found")
# owner 2027-01-02: each new source <= 2% of the public windows, particularly
# small ones <= 1%; the B3 T1 history bank (values a family fits whole in).
DEFAULT_SOURCE_CAP = 0.02
DEFAULT_SMALL_CAP = 0.01
DEFAULT_SMALL_VALUES = 20_700_000
MAX_EXTRA_SHARE = 0.30
_HEX = set("0123456789abcdef")
# The public draw's constants and the keep total (cascade/validator/
# lane_d_public.py PUBLIC_WINDOWS_PER_SOURCE / PUBLIC_MIN_HISTORY /
# PUBLIC_KEEP_TOTAL), re-stated so this module never imports the validator
# package (the audit's static import closure reaches it through the config
# loader); tests/unit/test_lane_d_source_registry.py pins the equality.
PUBLIC_WINDOWS_PER_SOURCE = 5000
PUBLIC_MIN_HISTORY = 128
PUBLIC_KEEP_TOTAL = 5000


class ExtraRegistryError(ValueError):
    """The registry file or a source entry is malformed."""


@dataclass(frozen=True)
class ExtraSource:
    """One registry entry: the draw spec plus its pins and metadata."""

    spec: PublicSource
    index_sha256: str
    files_sha256: str
    n_series: int
    total_values: int
    domains: Mapping[str, str] = field(default_factory=dict)
    licence: Mapping[str, object] = field(default_factory=dict)
    contamination: Mapping[str, object] = field(default_factory=dict)
    publisher: str = ""

    @property
    def name(self) -> str:
        return self.spec.name


# Owner 2027-01-02: a reserved holdout (independent datasets that NEVER enter
# ordinary scoring). The list itself is private; the release carries only
# hashes: sha256 of each reserved source name and the reserved snapshots'
# files / index sha256. The registry parser and the builder refuse them.
HOLDOUT_PATH = (Path(__file__).resolve().parents[2] / "data" / "lane_d"
                / "holdout_reserve.toml")
HOLDOUT_SCHEMA = "lane-d-holdout-reserve/1"


@lru_cache(maxsize=4)
def _holdout_load(path: str, mtime_ns: int) -> frozenset[str]:
    doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != HOLDOUT_SCHEMA or set(doc) - {"schema", "sha256"}:
        raise ExtraRegistryError(f"{path}: not a {HOLDOUT_SCHEMA} file")
    return frozenset(_hex64(x, "holdout sha256") for x in doc.get("sha256", []))


def holdout_hashes(path=None) -> frozenset[str]:
    """The release's reserved-holdout hashes (empty when the file is absent)."""
    p = Path(path or HOLDOUT_PATH)
    return _holdout_load(str(p), p.stat().st_mtime_ns) if p.exists() else frozenset()


def holdout_reserved(name: str, *pins: str, path=None) -> bool:
    """``name`` (by its sha256) or any of the snapshot ``pins`` is reserved."""
    import hashlib

    hs = holdout_hashes(path)
    return hashlib.sha256(str(name).encode()).hexdigest() in hs or any(p in hs for p in pins)


def _hex64(x, what: str) -> str:
    if not isinstance(x, str) or len(x) != 64 or set(x) - _HEX:
        raise ExtraRegistryError(f"{what} must be 64 lower-case hex characters; got {x!r}")
    return x


def _check_licence(name: str, lic) -> dict:
    if not isinstance(lic, dict):
        raise ExtraRegistryError(f"source {name}: licence must be a table")
    for col in LICENCE_COLUMNS:
        cell = lic.get(col)
        if not isinstance(cell, dict) or cell.get("answer") not in LICENCE_ANSWERS \
                or not isinstance(cell.get("evidence"), str) or not cell["evidence"].strip():
            raise ExtraRegistryError(f"source {name}: licence.{col} needs answer in "
                                     f"{LICENCE_ANSWERS} and a non-empty evidence string")
    if lic.get("verdict") not in LICENCE_VERDICTS:
        raise ExtraRegistryError(f"source {name}: licence.verdict must be one of "
                                 f"{LICENCE_VERDICTS}")
    # the owner's rule: proceed only with clearly permitted sources. We never
    # redistribute, so redistribution may be "no"; the other three must be yes.
    ok = all(lic[c]["answer"] == "yes" for c in ("collection", "commercial_eval", "derived"))
    if lic["verdict"] == "clear" and not ok:
        raise ExtraRegistryError(f"source {name}: verdict clear needs collection, "
                                 "commercial_eval and derived = yes")
    return dict(lic)


def _check_contamination(name: str, cont) -> dict:
    if not isinstance(cont, dict) or not cont:
        raise ExtraRegistryError(f"source {name}: contamination must be a non-empty table "
                                 "(one entry per model)")
    for model, rec in cont.items():
        if not isinstance(rec, dict) or rec.get("status") not in CONTAMINATION_STATUSES \
                or not isinstance(rec.get("evidence"), str) or not rec["evidence"].strip():
            raise ExtraRegistryError(f"source {name}: contamination.{model} needs status in "
                                     f"{CONTAMINATION_STATUSES} and an evidence string")
        cut = rec.get("cutoff", "")
        if not isinstance(cut, str):
            raise ExtraRegistryError(f"source {name}: contamination.{model}.cutoff must be a "
                                     "string (ISO date or empty)")
    return {k: dict(v) for k, v in cont.items()}


def parse_registry(text: str) -> dict[str, ExtraSource]:
    """Parse and validate a registry (``ExtraRegistryError`` on any defect)."""
    doc = tomllib.loads(text)
    if doc.get("schema") != REGISTRY_SCHEMA:
        raise ExtraRegistryError(f"registry schema {doc.get('schema')!r}")
    extra = set(doc) - {"schema", "source"}
    if extra:
        raise ExtraRegistryError(f"registry: unknown keys {sorted(extra)}")
    from .lane_d_public_index import PUBLIC_SOURCES

    out: dict[str, ExtraSource] = {}
    for i, s in enumerate(doc.get("source", [])):
        if not isinstance(s, dict):
            raise ExtraRegistryError(f"source {i} must be a table")
        name = s.get("name")
        if not isinstance(name, str) or not name or ":" in name or name in PUBLIC_SOURCES \
                or name in out:
            raise ExtraRegistryError(f"source {i}: bad or duplicate name {name!r}")
        files = _hex64(s.get("files_sha256"), f"source {name}: files_sha256")
        index = _hex64(s.get("index_sha256"), f"source {name}: index_sha256")
        if s.get("revision") != files:
            raise ExtraRegistryError(f"source {name}: revision must equal files_sha256 "
                                     "(a content-addressed snapshot)")
        if s.get("repo") != f"private:{name}":
            raise ExtraRegistryError(f"source {name}: repo must be 'private:{name}'")
        if s.get("layout") != F64_LAYOUT:
            raise ExtraRegistryError(f"source {name}: layout must be {F64_LAYOUT!r}")
        for k in ("n_series", "total_values"):
            if type(s.get(k)) is not int or s[k] < 1:
                raise ExtraRegistryError(f"source {name}: {k} must be a positive integer")
        pub = s.get("publisher", "")
        if not isinstance(pub, str):
            raise ExtraRegistryError(f"source {name}: publisher must be a string")
        doms = s.get("domains", {})
        if not isinstance(doms, dict) or not all(isinstance(v, str) for v in doms.values()):
            raise ExtraRegistryError(f"source {name}: domains must map dataset -> domain")
        if holdout_reserved(name, files, index):
            raise ExtraRegistryError(f"source {name}: a reserved holdout dataset never enters "
                                     "ordinary scoring")
        lic = _check_licence(name, s.get("licence"))
        spec = PublicSource(name=name, repo=s["repo"], revision=files, layout=F64_LAYOUT,
                            multi_window=False, licence=str(lic.get("name", "")))
        out[name] = ExtraSource(spec=spec, index_sha256=index, files_sha256=files,
                                n_series=int(s["n_series"]),
                                total_values=int(s["total_values"]), domains=dict(doms),
                                publisher=pub.strip(),
                                licence=lic,
                                contamination=_check_contamination(name,
                                                                   s.get("contamination")))
    return out


@lru_cache(maxsize=4)
def _load(path: str, mtime_ns: int) -> dict[str, ExtraSource]:
    return parse_registry(Path(path).read_text(encoding="utf-8"))


def extra_sources(path=None) -> dict[str, ExtraSource]:
    """The release's registry (``{}`` when the file is absent)."""
    p = Path(path or REGISTRY_PATH)
    if not p.exists():
        return {}
    return _load(str(p), p.stat().st_mtime_ns)


def _cfg_names(cfg) -> tuple[str, ...]:
    return tuple(str(x) for x in (getattr(cfg, "public_extra_sources", ()) or ()))


def extra_active(cfg, boundary) -> bool:
    """The extra sources are in force at ``boundary``: a non-empty list, an
    activation block > 0 and ``boundary >= block``. ``boundary`` ``None``
    (a caller without the block) is never active."""
    names = _cfg_names(cfg)
    start = int(getattr(cfg, "public_extra_from_block", 0) or 0)
    return bool(names) and start > 0 and boundary is not None and int(boundary) >= start


def sources_in_force(cfg, boundary, *, registry=None) -> dict[str, PublicSource]:
    """``{name: PublicSource}`` the settlement at ``boundary`` draws from."""
    from .lane_d_public_index import PUBLIC_SOURCES

    out = dict(PUBLIC_SOURCES)
    if not extra_active(cfg, boundary):
        return out
    reg = extra_sources() if registry is None else registry
    for n in _cfg_names(cfg):
        if n not in reg:
            raise ExtraRegistryError(f"[lane_d] public_extra_sources names {n!r}, not in the "
                                     "release's registry")
        if reg[n].licence.get("verdict") != "clear":
            raise ExtraRegistryError(f"extra source {n!r} is on licence HOLD")
        out[n] = reg[n].spec
    return out


def _even_split(total: int, caps: Mapping[str, int]) -> dict[str, int]:
    """``total`` over the keys of ``caps``, as even as the caps allow
    (water-filling: each round splits what is left evenly over the uncapped
    keys, remainders to the first keys by name)."""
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


def publisher_balance_active(cfg, boundary) -> bool:
    """Owner 2027-01-02: ``[lane_d] public_extra_publisher_balance_from_block
    > 0`` and ``boundary >=`` it (``None`` never)."""
    start = int(getattr(cfg, "public_extra_publisher_balance_from_block", 0) or 0)
    return start > 0 and boundary is not None and int(boundary) >= start


def extra_fixed_quotas(cfg, values: Mapping[str, int], total: int,
                       publishers: Mapping[str, str] | None = None) -> dict[str, int]:
    """Owner 2027-01-02: the extra sources' judged-window quotas (module
    docstring). ``values``: each in-force extra source's stored values
    (length x channels over its index). ``publishers`` (``{source:
    publisher}``, publisher balancing in force): the budget is split equally
    per publisher first (each capped at the sum of its sources' caps), then
    equally over that publisher's sources, under the same per-source caps;
    ``None`` = the equal per-source split, byte for byte."""
    share = float(getattr(cfg, "public_extra_share", 0.0) or 0.0)
    cap = float(getattr(cfg, "public_extra_source_cap", DEFAULT_SOURCE_CAP))
    small = float(getattr(cfg, "public_extra_small_cap", DEFAULT_SMALL_CAP))
    small_v = int(getattr(cfg, "public_extra_small_values", DEFAULT_SMALL_VALUES))
    budget = int(math.floor(share * int(total) + 1e-9))
    caps = {k: int(math.floor((small if int(v) < small_v else cap) * int(total) + 1e-9))
            for k, v in values.items()}
    if publishers is None:
        return dict(sorted(_even_split(budget, caps).items()))
    if set(publishers) != set(caps) or not all(str(p).strip() for p in publishers.values()):
        raise ValueError("publisher balancing needs a publisher for every in-force extra source")
    pubs: dict[str, list[str]] = {}
    for k in sorted(caps):
        pubs.setdefault(str(publishers[k]), []).append(k)
    per_pub = _even_split(budget, {p: sum(caps[k] for k in ks) for p, ks in pubs.items()})
    out: dict[str, int] = {}
    for p, ks in pubs.items():
        out.update(_even_split(per_pub[p], {k: caps[k] for k in ks}))
    return dict(sorted(out.items()))


def registry_active(cfg, boundary) -> bool:
    """Owner 2027-01-02 (the source-registry migration): the settlement at
    ``boundary`` signs ``lane-d-report/2`` and draws the registry's sources
    (``[lane_d] report_registry_from_block > 0`` and ``boundary >=`` it).
    ``boundary`` ``None`` is never active."""
    start = int(getattr(cfg, "report_registry_from_block", 0) or 0)
    return start > 0 and boundary is not None and int(boundary) >= start


def registry_document(cfg, store=None) -> dict:
    """The parsed source registry ``[lane_d] public_registry_ref`` /
    ``public_registry_sha256`` name, from the local store (no download on
    the box), checked against THIS release's pins: every source is one the
    release can draw (the base pins or the extra-source registry) at the same
    repo, revision and ``multi_window``, an extra source at its pinned index
    and file-list hashes, with the release's draw constants and keep total.
    ``ValueError`` names the first mismatch (the box never signs a report
    whose registry it does not draw)."""
    from ..shared.lane_d_source_registry import RegistryStore, RegistryUnavailable
    from .lane_d_public_index import PUBLIC_SOURCES, get_source

    ref = str(getattr(cfg, "public_registry_ref", "") or "")
    sha = str(getattr(cfg, "public_registry_sha256", "") or "")
    try:
        doc = RegistryStore.of(store).document(sha, ref)
    except RegistryUnavailable as e:
        raise ValueError(f"source registry unavailable: {e}") from None
    if int(doc["keep"]["total"]) != int(PUBLIC_KEEP_TOTAL):
        raise ValueError(f"source registry keep.total {doc['keep']['total']} is not the "
                         f"release's {PUBLIC_KEEP_TOTAL}")
    reg = extra_sources()
    for s in doc["sources"]:
        name = s["name"]
        spec = get_source(name)
        if spec is None:
            raise ValueError(f"source registry names {name!r}, a source this release cannot draw")
        p, d = s["provenance"], s["draw"]
        if (p["repo"], p["revision"], d["multi_window"]) != \
                (spec.repo, spec.revision, bool(spec.multi_window)):
            raise ValueError(f"source registry {name}: {p['repo']}@{p['revision']} "
                             f"multi_window={d['multi_window']} is not this release's pin")
        if (d["n_windows"], d["min_history"]) != (PUBLIC_WINDOWS_PER_SOURCE, PUBLIC_MIN_HISTORY):
            raise ValueError(f"source registry {name}: draw constants are not the release's")
        if (p["kind"] == "hf") != (name in PUBLIC_SOURCES):
            raise ValueError(f"source registry {name}: provenance kind {p['kind']!r} mislabels "
                             "the source")
        if name not in PUBLIC_SOURCES:
            ex = reg[name]
            if ex.licence.get("verdict") != "clear" \
                    or (s["index_sha256"], s["files_sha256"]) != (ex.index_sha256,
                                                                  ex.files_sha256) \
                    or (s["n_series"], s["total_values"]) != (ex.n_series, ex.total_values):
                raise ValueError(f"source registry {name}: not the release's licence-clear "
                                 "pinned snapshot")
    return doc


def public_plan(cfg, boundary, public_indexes: Mapping, *, total: int,
                registry=None, store=None) -> tuple[dict, dict[str, int] | None]:
    """``(indexes, fixed)``: the configured ``{source: index dir}`` cut to the
    sources in force at ``boundary`` (``ValueError`` naming the missing ones
    when an in-force source has no index), and the extra sources' fixed keep
    quotas (``None`` when no extra source is in force: the rule as before).
    An extra source's index configured while the knob is off is ignored."""
    if registry_active(cfg, boundary):
        # owner 2027-01-02: lane-d-report/2 draws exactly the registry's
        # sources; the fixed keep quotas follow from its keep parameters
        if extra_active(cfg, boundary):
            raise ValueError("the source registry and public_extra_sources cannot both be in "
                             "force")
        from ..shared.lane_d_source_registry import fixed_quotas

        doc = registry_document(cfg, store)
        names = sorted(s["name"] for s in doc["sources"])
        idx = {str(k): v for k, v in public_indexes.items() if str(k) in names}
        if sorted(idx) != names:
            raise ValueError(f"indexes for {sorted(idx)}, not {names}")
        if int(total) != int(doc["keep"]["total"]):
            raise ValueError(f"keep total {total} is not the registry's {doc['keep']['total']}")
        return idx, fixed_quotas(doc)
    reg = extra_sources() if registry is None else registry
    force = sources_in_force(cfg, boundary, registry=reg)
    idx = {str(k): v for k, v in public_indexes.items() if str(k) in force}
    if sorted(idx) != sorted(force):
        raise ValueError(f"indexes for {sorted(idx)}, not {sorted(force)}")
    extras = sorted(k for k in force if k not in _base_names())
    if not extras:
        return idx, None
    # owner 2027-01-02: publisher balancing (default off: the per-source split)
    pubs = ({k: reg[k].publisher for k in extras} if publisher_balance_active(cfg, boundary)
            else None)
    fixed = extra_fixed_quotas(cfg, {k: reg[k].total_values for k in extras}, int(total), pubs)
    return idx, fixed


# Owner 2027-01-02: "Classify both GIFT and RMISC licences per item pending
# verification." Both base collections aggregate items under their own
# licences (GiftEvalPretrain's repo-level apache-2.0 covers the collection,
# not every constituent dataset; RMISC carries per-folder licences in
# meta.json), so each base source enters a registry as ``per_item`` until
# every item is verified. The builder refuses any other class for them.
BASE_LICENCE_CLASS = "per_item"
EXTRA_LICENCE_CLASS = "per_item"
BASE_LICENCES: dict[str, tuple[str, str]] = {
    "gift_eval_pretrain": (BASE_LICENCE_CLASS,
                           "apache-2.0 (collection); per-item licences pending verification"),
    "rmisc": (BASE_LICENCE_CLASS,
              "mit (per-folder licences in meta.json); per-item licences pending verification"),
}


def build_registry(index_dirs: Mapping, *, licences: Mapping[str, tuple[str, str]] | None = None,
                   publications: Mapping[str, str], extra_share: float = 0.0,
                   source_cap: float = DEFAULT_SOURCE_CAP, small_cap: float = DEFAULT_SMALL_CAP,
                   small_values: int = DEFAULT_SMALL_VALUES) -> dict:
    """Owner 2027-01-02 (the source-registry migration): the registry
    document (``cascade.shared.lane_d_source_registry``) of the sources whose
    verified indexes are ``index_dirs`` (``{name: dir}``). Every pin, count
    and hash is read from this release and the index itself, never typed: a
    base source (``hf``, series rule) at its release pin, an extra source
    (``snapshot``, fixed rule) at its registry entry, ``n_series`` and
    ``total_values`` (length x channels) streamed from the index. A base
    source's licence is :data:`BASE_LICENCES` (class ``per_item``, owner
    2027-01-02); ``licences[name] = (class, name)`` may restate its text but
    not change its class, and a base source missing from both is refused. An
    extra source enters as ``per_item`` too (:data:`EXTRA_LICENCE_CLASS`,
    pending owner verification; its licence matrix is the admission reading)
    and ``licences`` may not override it. ``publications[name]`` is where a third party fetches
    the bytes, or ``withheld``."""
    from ..shared.lane_d_source_registry import canonical, parse_registry
    from .lane_d_public_index import PUBLIC_SOURCES, iter_index, load_manifest

    licences = dict(licences or {})
    reg = extra_sources()
    out = []
    for name in sorted(index_dirs):
        m = load_manifest(index_dirs[name])
        if m["source"] != name:
            raise ValueError(f"{index_dirs[name]}: index of {m['source']!r}, not {name!r}")
        n = vals = 0
        for row in iter_index(index_dirs[name]):
            n += 1
            vals += int(row["length"]) * int(row["n_channels"])
        if name in PUBLIC_SOURCES:
            spec = PUBLIC_SOURCES[name]
            if name not in licences and name not in BASE_LICENCES:
                raise ValueError(f"{name}: a base source needs an explicit licence class")
            cls, lic_name = licences.get(name) or BASE_LICENCES[name]
            if cls != BASE_LICENCE_CLASS:
                raise ValueError(f"{name}: a base source's licence class is "
                                 f"{BASE_LICENCE_CLASS!r} pending per-item verification "
                                 f"(owner 2027-01-02), not {cls!r}")
            prov = {"kind": "hf", "repo": spec.repo, "revision": spec.revision}
            rule, multi = "series", bool(spec.multi_window)
        else:
            ex = reg.get(name)
            if ex is None or ex.licence.get("verdict") != "clear":
                raise ValueError(f"{name}: not a licence-clear source of the release registry")
            if name in licences:
                raise ValueError(f"{name}: an extra source's licence class follows from its "
                                 "licence matrix")
            # owner 2027-01-02: licences stay per_item while unverified; an
            # extra source's matrix is our admission reading, not an owner
            # verification, so it enters a registry as per_item too
            cls, lic_name = EXTRA_LICENCE_CLASS, \
                f"{ex.licence.get('name', '')}; pending owner verification"
            prov = {"kind": "snapshot", "repo": ex.spec.repo, "revision": ex.spec.revision}
            rule, multi = "fixed", False
            if (n, vals) != (ex.n_series, ex.total_values):
                raise ValueError(f"{name}: the index holds {n} series / {vals} values, the "
                                 f"registry {ex.n_series} / {ex.total_values}")
        out.append({"name": name, "provenance": {**prov, "publication":
                                                 str(publications.get(name, "withheld"))},
                    "index_sha256": m["index_sha256"], "files_sha256": m["files_sha256"],
                    "n_series": n, "total_values": vals,
                    "licence": {"class": cls, "name": lic_name},
                    "draw": {"n_windows": PUBLIC_WINDOWS_PER_SOURCE,
                             "min_history": PUBLIC_MIN_HISTORY, "multi_window": multi},
                    "quota": {"rule": rule}})
    doc = {"schema": "lane-d-source-registry/1", "sources": out,
           "keep": {"total": int(PUBLIC_KEEP_TOTAL), "extra_share": float(extra_share),
                    "source_cap": float(source_cap), "small_cap": float(small_cap),
                    "small_values": int(small_values)}}
    return parse_registry(canonical(doc))


def _base_names() -> set[str]:
    from .lane_d_public_index import PUBLIC_SOURCES

    return set(PUBLIC_SOURCES)


__all__ = ["publisher_balance_active", "HOLDOUT_PATH", "holdout_hashes", "holdout_reserved", "public_plan", "registry_active", "registry_document", "build_registry",
           "BASE_LICENCES", "BASE_LICENCE_CLASS", "CONTAMINATION_STATUSES", "DEFAULT_SMALL_CAP", "DEFAULT_SMALL_VALUES",
           "DEFAULT_SOURCE_CAP", "ExtraRegistryError", "ExtraSource", "F64_LAYOUT",
           "LICENCE_COLUMNS", "MAX_EXTRA_SHARE", "REGISTRY_PATH", "REGISTRY_SCHEMA",
           "extra_active", "extra_fixed_quotas", "extra_sources", "parse_registry",
           "sources_in_force"]
