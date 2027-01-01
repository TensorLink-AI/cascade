"""The HIDDEN disguises of the disguised public half (owner 2026-12-29
~12:00-13:00 UTC), both lanes. Numpy only.

Beside the public families (``tsmix``, ``tirex``), every settlement's
disguised half pools copies from the PRIVATE transform pool
(:mod:`cascade.shared.aug_registry`: code in the private directory, never in
this repository):

* the box draws ONE seed per settlement (``disguise_retro_seeds`` seeds for
  the one-time retro replay) of ``disguise_hidden_k`` transforms from
  ``HMAC(salt, block hash)`` (:func:`plan`); the salt never leaves the box;
* only transforms admitted as FAIR (the honest panel's entry test) AND
  declared history-only (``"history_levels": True``) may be drawn
  (:func:`cascade.shared.aug_registry.disguise_pool`); the copy builder
  refuses any other (:func:`cascade.shared.aug_registry.history_only`),
  and the registry's load-time leak test demotes a declaration that does
  not hold;
* every scored public window gives at most ONE copy per seed (no parent
  under two hidden disguises of one seed), built with history levels
  (:func:`build`); a copy's family label is opaque (``h<seed>.<j>``,
  :func:`cascade.shared.disguise.hidden_label`): transform names stay on the
  box and our own eval host, never in a report, a record or a log.

THE STRATIFIED DRAW (owner 2026-12-31 / 2027-01-01): with
``disguise_hidden_strata`` set (one slot category per hidden transform,
:func:`cascade.shared.disguise.check_hidden_strata`) each seed draws one
transform per slot from its category (the private manifest's
``"disguise_category"``), without replacement, the slots shuffled per
settlement, from the same salted stream
(:func:`cascade.shared.aug_registry.hidden_strata_draws`); a category with no
eligible transform left falls back to ``"any"`` (logged, counts only). Empty
(the default): the uniform draw, byte-identical. The spec, its labels, the
seeds and the commitment keep their shape; no category is in the spec.

THE ELIGIBILITY POOLS (owner 2027-01-01, review P0): an ordinary duel draws
ONLY from the private manifest's ``"main"`` pool
(:func:`cascade.shared.aug_registry.disguise_pool`; an untagged entry is
main), uniform or stratified alike; ``"challenge"`` and ``"reserve"``
transforms are never drawn. When the manifest carries any
``"disguise_pool"`` tag the spec also carries ``"pool": {"rule",
"commitment"}`` (:data:`cascade.shared.aug_registry.POOL_RULE`, a salted
commitment to the eligible set): it folds into :func:`commitment` (so a
retro record's draw commitment pins the pool in force), the box's record
keeps it, and the eval host refuses a spec under that rule naming a
transform its own (sha-identical) manifest does not tag main. An untagged
manifest: no ``"pool"`` key, every spec and commitment byte-identical to
before. No pool name, membership or size is in a spec, record or log.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence

from . import aug_registry as R
from . import disguise as D

HIDDEN_TAG = "cascade-disguise-hidden/1"
_log = logging.getLogger(__name__)


def plan(cfg, *, block_hash: str, seeds: int, lane: str,
         env: Mapping[str, str] | None = None) -> tuple[dict | None, str]:
    """``(hidden spec, "")`` for one settlement, ``(None, why)`` when off or
    unavailable (no private directory, no salt, no eligible transform).
    The spec holds the drawn transform names and their HMAC seeds (sent only
    to our own eval host, as the adaptive guard's spec) and the private
    directory's sha256. Never raises."""
    k = int(getattr(cfg, "disguise_hidden_k", 0) or 0)
    if k <= 0:
        return None, "off"
    d = str(getattr(cfg, "aug_private_dir", "") or "")
    if not d:
        return None, "no aug_private_dir"
    try:
        from .aug_honest import EntryRule

        reg = R.load_private(d)
        salt = R.load_salt(env)
        pool = R.disguise_pool(reg, EntryRule.of(cfg))
    except Exception as e:  # noqa: BLE001 — scrubbed: a private error may name a transform
        return None, scrub(e)
    if len(pool) < k:
        # re-audit N5: never a smaller k than configured (fail closed)
        return None, (f"hidden pool short: {len(pool)} eligible < disguise_hidden_k "
                      f"(admitted, history-only, leak-tested)")
    extra = _pool_record(reg, salt, lane=lane, pool=pool)
    strata = tuple(getattr(cfg, "disguise_hidden_strata", ()) or ())
    if not strata:
        draws = R.hidden_draws(salt, tag=f"{HIDDEN_TAG}:{lane}", block_hash=str(block_hash),
                               pool=pool, k=k, seeds=int(seeds))
        return _with_confirm({"private_dir": d, "registry_sha256": reg.sha256, "seeds": draws,
                              **extra}, cfg, salt=salt, block_hash=block_hash, pool=pool,
                             lane=lane, seeds=int(seeds)), ""
    try:
        strata = D.check_hidden_strata(list(strata), k)
    except ValueError as e:
        return None, str(e)                      # fail closed (the loaders refuse it first)
    try:
        draws, fell = R.hidden_strata_draws(salt, tag=f"{HIDDEN_TAG}:{lane}",
                                            block_hash=str(block_hash), pool=pool,
                                            strata=strata, category_of=R.categories(reg),
                                            seeds=int(seeds))
    except Exception as e:  # noqa: BLE001 — scrubbed, as above
        return None, scrub(e)
    if fell:
        # counts only: never a transform name or a pool's per-category size
        _log.warning("disguise hidden strata (%s): %d of %d slot(s) fell back to \"any\" "
                     "(%s)", lane, sum(fell.values()), len(strata) * int(seeds),
                     ", ".join(f"{c} {n}" for c, n in sorted(fell.items())))
    return _with_confirm({"private_dir": d, "registry_sha256": reg.sha256, "seeds": draws,
                          **extra}, cfg, salt=salt, block_hash=block_hash, pool=pool, lane=lane,
                         seeds=int(seeds)), ""


def confirm_k(cfg) -> int:
    """The confirmation draw's transforms (owner 2027-01-01, crown
    integrity; 0 = no confirmation draw): ``[*.integrity] confirm_k`` when
    its ``confirm_mode`` is not off."""
    ic = getattr(cfg, "integrity", None)
    if ic is None or getattr(ic, "confirm_mode", "off") == "off":
        return 0
    return int(getattr(ic, "confirm_k", 0) or 0)


def _with_confirm(h: dict, cfg, **kw) -> dict:
    """Owner 2027-01-01: the confirmation seed when armed
    (:func:`cascade.shared.crown_integrity.with_confirm_seed`); else ``h``."""
    if confirm_k(cfg) <= 0 or int(kw.get("seeds") or 0) != 1:
        return h
    from .crown_integrity import with_confirm_seed

    return with_confirm_seed(h, confirm_k(cfg), **kw)


def confirm_seed(h: Mapping | None) -> int | None:
    """The spec's confirmation seed index (None: no confirmation draw)."""
    v = (h or {}).get("confirm_seed")
    return int(v) if isinstance(v, int) and not isinstance(v, bool) else None


def verdict_seeds(h: Mapping | None) -> list[dict]:
    """The spec's verdict seeds (every seed but the confirmation one)."""
    c = confirm_seed(h)
    return [s for s in (h or {}).get("seeds") or () if c is None or int(s["index"]) != c]


def confirm_labels(h: Mapping | None) -> list[str]:
    """The confirmation seed's copy labels (``h<index>.<j>``; [] when none)."""
    c = confirm_seed(h)
    if c is None:
        return []
    s = next((s for s in (h or {}).get("seeds") or () if int(s["index"]) == c), None)
    return [D.hidden_label(c, j) for j in range(len((s or {}).get("transforms") or ()))]


def build_split(parents, h: Mapping, confirm_parents, **kw) -> list[dict]:
    """Owner 2027-01-01 (#1175 follow-up): :func:`build` of a spec's VERDICT
    seeds on ``parents`` (the kept cut), exactly as without a confirmation
    seed, and of its CONFIRMATION seed on ``confirm_parents`` only (the
    draw's spare windows, :func:`cascade.shared.crown_integrity.spare_ids`;
    none when not given): never on the verdict's parents."""
    c = confirm_seed(h)
    if c is None:
        return build(parents, h, **kw)
    verdict = {**{k: v for k, v in h.items() if k != "confirm_seed"}, "seeds": verdict_seeds(h)}
    out = build(parents, verdict, **kw)
    if confirm_parents:
        conf = {**verdict, "seeds": [s for s in h["seeds"] if int(s["index"]) == c]}
        out += build(list(confirm_parents), conf, **kw)
    return out


def confirm_parents_spec(cfg, h: Mapping | None) -> dict:
    """A lane D disguise spec's confirmation parents rule beside a
    confirmation seed (``{}`` otherwise: the spec byte for byte as before):
    the draw's SPARE public windows, at most ``confirm_max_parents``. A host
    without this code ignores it and builds no confirmation on spare parents
    (the box: unavailable, the verdict untouched)."""
    if confirm_seed(h) is None:
        return {}
    from . import crown_integrity as CI

    return {"confirm_parents": {"rule": CI.CONFIRM_PARENTS_RULE,
                                "n": int(CI.of(cfg).confirm_max_parents)}}


def confirm_parents_of(spec: Mapping | None) -> dict | None:
    """A disguise spec's confirmation parents rule (None: none asked)."""
    cp = (spec or {}).get("confirm_parents")
    return dict(cp) if isinstance(cp, Mapping) else None


def check_confirm_parents(spec: Mapping) -> None:
    """The eval host's check of a disguise spec's ``confirm_parents``."""
    from .crown_integrity import check_confirm_parents as check

    check(spec.get("confirm_parents"), confirm_seed(spec.get("hidden")))


def transform_of_label(h: Mapping | None) -> dict[str, str]:
    """``{label: transform name}`` over every seed (box and our eval host
    only: names never leave them)."""
    return {D.hidden_label(int(x["index"]), j): str(t["name"])
            for x in (h or {}).get("seeds") or () for j, t in enumerate(x.get("transforms") or ())}


def _pool_record(reg, salt: bytes, *, lane: str, pool) -> dict:
    """``{"pool": {"rule", "commitment"}}`` when the manifest tags any pool
    (module docstring, THE ELIGIBILITY POOLS), else ``{}`` (byte-identical
    specs). A tag outside the known pools is logged by count only."""
    if not R.pool_tagged(reg):
        return {}
    bad = R.bad_pool_tags(reg)
    if bad:
        _log.warning("disguise hidden pools (%s): %d manifest entr%s with an unknown "
                     "disguise_pool value are in no pool (never drawn)", lane, len(bad),
                     "y" if len(bad) == 1 else "ies")
    return {"pool": {"rule": R.POOL_RULE,
                     "commitment": R.pool_commitment(salt, lane=lane,
                                                     registry_sha256=reg.sha256, pool=pool)}}


def pool_of(h: Mapping | None) -> dict | None:
    """A hidden spec's pool record (``{"rule", "commitment"}``), or None
    (an untagged manifest, or no hidden draw). Safe for the box's own
    records: a rule id and a salted hash, never a name or a size."""
    p = (h or {}).get("pool")
    return {"rule": str(p.get("rule")), "commitment": str(p.get("commitment"))} \
        if isinstance(p, Mapping) else None


class HiddenBuildError(RuntimeError):
    """The hidden copies could not be built. The message is a GENERIC code
    (:func:`scrub`): a private plugin's own error text may carry a transform
    name or parameter, which must never reach a reply, a log or a record."""


def scrub(e: BaseException) -> str:
    """A private-pool error as a generic code: its class only (the registry
    mismatch keeps its two short sha256 prefixes, which name no transform)."""
    msg = str(e)
    if msg.startswith(("aug_registry_mismatch:", "aug_pool_mismatch")):
        return msg[:80]
    if isinstance(e, R.SaltError):
        return "salt_unavailable"
    if isinstance(e, R.PrivateDirError):
        return "private_dir_refused"
    return f"private_failed:{type(e).__name__}"


def commitment(h: Mapping | None) -> str | None:
    """A one-way commitment to a hidden spec's draws (names, HMAC seeds and
    the registry sha256): what a retro run record keeps, so a replay that
    re-draws under another registry or draw is visible; reveals nothing."""
    import hashlib
    import json

    if not h:
        return None
    body = {"registry_sha256": h.get("registry_sha256"), "seeds": h.get("seeds")}
    if h.get("pool") is not None:
        # owner 2027-01-01: the pool in force (absent = the pre-pools body)
        body["pool"] = h.get("pool")
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def check_spec(h) -> dict:
    """The eval host's check of a hidden spec (``ValueError`` otherwise)."""
    if not isinstance(h, dict):
        raise ValueError("hidden spec must be an object")
    d = h.get("private_dir")
    if not isinstance(d, str) or not d.startswith("/"):
        raise ValueError("hidden spec private_dir must be an absolute path")
    sha = h.get("registry_sha256")
    if not isinstance(sha, str) or len(sha) != 64:
        raise ValueError("hidden spec registry_sha256 must be sha256 hex")
    seeds = h.get("seeds")
    if not isinstance(seeds, list) or not seeds or len(seeds) > D.MAX_RETRO_SEEDS:
        raise ValueError(f"hidden spec seeds must be a list of 1..{D.MAX_RETRO_SEEDS}")
    for i, s in enumerate(seeds):
        ts = s.get("transforms") if isinstance(s, dict) else None
        if not isinstance(s, dict) or s.get("index") != i or not isinstance(s.get("seed"), str) \
                or not isinstance(ts, list) or not ts or len(ts) > D.MAX_HIDDEN_K:
            raise ValueError("hidden spec seeds: {index, seed, transforms} each, in order")
        names = [t.get("name") if isinstance(t, dict) else None for t in ts]
        if len(set(names)) != len(names) or not all(
                isinstance(n, str) and R.NAME_RE.match(n) and isinstance(t.get("seed"), str)
                for n, t in zip(names, ts, strict=True)):
            raise ValueError("hidden spec transforms: {name, seed} each, names unique")
    c = h.get("confirm_seed")
    if c is not None and (not isinstance(c, int) or isinstance(c, bool) or c != len(seeds) - 1
                          or len(seeds) < 2):
        raise ValueError("hidden spec confirm_seed must be the last seed's index")
    p = h.get("pool")
    if p is not None:
        c = p.get("commitment") if isinstance(p, dict) else None
        if not isinstance(p, dict) or p.get("rule") != R.POOL_RULE or not isinstance(c, str) \
                or len(c) != 64:
            raise ValueError(f"hidden spec pool must be {{rule: {R.POOL_RULE!r}, "
                             f"commitment: sha256 hex}}")
    return h


def seed_count(h: Mapping | None) -> int:
    """The spec's VERDICT seeds (the confirmation seed is not one)."""
    return len(verdict_seeds(h))


def labels(h: Mapping | None) -> list[str]:
    """Every VERDICT hidden copy label a spec asks for, seed by seed (the
    confirmation seed's: :func:`confirm_labels`)."""
    return [D.hidden_label(int(s["index"]), j) for s in verdict_seeds(h)
            for j in range(len(s.get("transforms") or ()))]


def build(parents: Sequence[Mapping], h: Mapping, *, copy_id: Callable[[str, str], str],
          horizon_of: Callable[[Mapping], int | None], max_history: int | None,
          min_finite_history: int, max_draws: int, dataset_key: Callable,
          series_id: Callable, per_transform: int = 0) -> list[dict]:
    """Every seed's hidden copies of ``parents`` (module docstring): per
    seed :func:`cascade.shared.aug_registry.build_copies` with history
    levels and the history-only refusal, ``per_transform`` copies per
    transform (owner 2026-12-29 ~13:40: "the same 1,000 each", as many as one
    public family; 0 = enough for every parent, one copy per parent per
    seed). Each copy's id is
    ``copy_id(parent id, label)`` and its ``aug_family`` the opaque label.
    Raises :class:`HiddenBuildError` (a generic code, :func:`scrub`) on any
    failure, among them a private directory that is not the box's (sha256)."""
    try:
        return _build(parents, h, copy_id=copy_id, horizon_of=horizon_of,
                      max_history=max_history, min_finite_history=min_finite_history,
                      max_draws=max_draws, dataset_key=dataset_key, series_id=series_id,
                      per_transform=per_transform)
    except HiddenBuildError:
        raise
    except Exception as e:  # noqa: BLE001 — scrubbed (module docstring)
        raise HiddenBuildError(f"hidden_build_failed: {scrub(e)}") from None


def _build(parents, h, *, copy_id, horizon_of, max_history, min_finite_history, max_draws,
           dataset_key, series_id, per_transform) -> list[dict]:
    reg = R.load_private(h["private_dir"])
    if reg.sha256 != h["registry_sha256"]:
        raise RuntimeError(f"aug_registry_mismatch: host {reg.sha256[:12]} != box "
                           f"{str(h['registry_sha256'])[:12]}")
    if h.get("pool") is not None:
        # owner 2027-01-01: under the main-only rule every drawn transform is
        # main in this host's (sha-identical) manifest
        tags = R.pool_tags(reg)
        if any(tags.get(str(t["name"])) != R.MAIN_POOL for s in h["seeds"]
               for t in s["transforms"]):
            raise RuntimeError("aug_pool_mismatch: a drawn transform is not in the main pool")
    registry_of = R.registry(h["private_dir"])
    out: list[dict] = []
    for s in h["seeds"]:
        ts = list(s["transforms"])
        n = int(per_transform) if int(per_transform) > 0 else max(
            1, math.ceil(len(parents) / len(ts)))
        got = R.build_copies(parents, transforms=ts, registry_of=registry_of,
                             seed=str(s["seed"]), n_per=n, horizon_of=horizon_of,
                             max_history=max_history, min_finite_history=min_finite_history,
                             max_draws=max_draws, dataset_key=dataset_key, series_id=series_id,
                             label="hid", levels="history", require_history_levels=True)
        lab = {str(t["name"]): D.hidden_label(int(s["index"]), j) for j, t in enumerate(ts)}
        for w in got:
            label = lab[str(w["aug_family"])]
            w.pop("aug_set", None)
            w["window_id"] = copy_id(str(w["parent"]), label)
            w["aug_family"] = label
            out.append(w)
    out.sort(key=lambda w: w["window_id"])
    return out


__all__ = ["HIDDEN_TAG", "HiddenBuildError", "build", "build_split", "check_confirm_parents",
           "check_spec", "commitment", "confirm_k", "confirm_parents_of", "confirm_parents_spec", "confirm_labels", "confirm_seed", "labels", "plan", "pool_of", "scrub",
           "seed_count", "transform_of_label", "verdict_seeds"]
