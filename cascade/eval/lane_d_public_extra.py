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
  size stores whole). What the caps leave stays with the base sources,
  which split the rest by their number of series exactly as before
  (:func:`~cascade.validator.lane_d_public.keep_quotas`).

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

    @property
    def name(self) -> str:
        return self.spec.name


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
        doms = s.get("domains", {})
        if not isinstance(doms, dict) or not all(isinstance(v, str) for v in doms.values()):
            raise ExtraRegistryError(f"source {name}: domains must map dataset -> domain")
        lic = _check_licence(name, s.get("licence"))
        spec = PublicSource(name=name, repo=s["repo"], revision=files, layout=F64_LAYOUT,
                            multi_window=False, licence=str(lic.get("name", "")))
        out[name] = ExtraSource(spec=spec, index_sha256=index, files_sha256=files,
                                n_series=int(s["n_series"]),
                                total_values=int(s["total_values"]), domains=dict(doms),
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


def extra_fixed_quotas(cfg, values: Mapping[str, int], total: int) -> dict[str, int]:
    """Owner 2027-01-02: the extra sources' judged-window quotas (module
    docstring). ``values``: each in-force extra source's stored values
    (length x channels over its index)."""
    share = float(getattr(cfg, "public_extra_share", 0.0) or 0.0)
    cap = float(getattr(cfg, "public_extra_source_cap", DEFAULT_SOURCE_CAP))
    small = float(getattr(cfg, "public_extra_small_cap", DEFAULT_SMALL_CAP))
    small_v = int(getattr(cfg, "public_extra_small_values", DEFAULT_SMALL_VALUES))
    budget = int(math.floor(share * int(total) + 1e-9))
    caps = {k: int(math.floor((small if int(v) < small_v else cap) * int(total) + 1e-9))
            for k, v in values.items()}
    return dict(sorted(_even_split(budget, caps).items()))


def public_plan(cfg, boundary, public_indexes: Mapping, *, total: int,
                registry=None) -> tuple[dict, dict[str, int] | None]:
    """``(indexes, fixed)``: the configured ``{source: index dir}`` cut to the
    sources in force at ``boundary`` (``ValueError`` naming the missing ones
    when an in-force source has no index), and the extra sources' fixed keep
    quotas (``None`` when no extra source is in force: the rule as before).
    An extra source's index configured while the knob is off is ignored."""
    reg = extra_sources() if registry is None else registry
    force = sources_in_force(cfg, boundary, registry=reg)
    idx = {str(k): v for k, v in public_indexes.items() if str(k) in force}
    if sorted(idx) != sorted(force):
        raise ValueError(f"indexes for {sorted(idx)}, not {sorted(force)}")
    extras = sorted(k for k in force if k not in _base_names())
    if not extras:
        return idx, None
    fixed = extra_fixed_quotas(cfg, {k: reg[k].total_values for k in extras}, int(total))
    return idx, fixed


def _base_names() -> set[str]:
    from .lane_d_public_index import PUBLIC_SOURCES

    return set(PUBLIC_SOURCES)


__all__ = ["public_plan", "CONTAMINATION_STATUSES", "DEFAULT_SMALL_CAP", "DEFAULT_SMALL_VALUES",
           "DEFAULT_SOURCE_CAP", "ExtraRegistryError", "ExtraSource", "F64_LAYOUT",
           "LICENCE_COLUMNS", "MAX_EXTRA_SHARE", "REGISTRY_PATH", "REGISTRY_SCHEMA",
           "extra_active", "extra_fixed_quotas", "extra_sources", "parse_registry",
           "sources_in_force"]
