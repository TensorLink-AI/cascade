"""The adaptive augmentation guard's HONEST PANEL as configuration (owner
2026-12-28 ~23:10 UTC: "outside foundation models: Timestral, Chronos-3,
Toto2, and others where they can run ... a configurable list of pinned
outside models, not a hard-coded pair"). Stdlib only (the config loaders
import it).

A panel model is an OUTSIDE foundation model nobody on the subnet trained:
:class:`HonestModel` = its name, its pin (Hub repo, revision, weights
sha256), which host or image runs it (``runs_on``), its model family
(``arch``, what the runner loads it with), its context and the score-file
stems the offline tools know it by. Our kings, the house and the 69.02M
reference are never panel models.

The panel is the ``[lane_d]`` / ``[lane_b_arch]`` knob ``aug_honest_panel``:
a list whose items are either the NAME of a built-in pin (:data:`BUILTIN`)
or a full table::

    aug_honest_panel = ["chronos-3", "timestral-209m",
      {name = "toto2-x", repo = "Org/Repo", revision = "<40 hex>",
       weights_sha256 = "<64 hex>", runs_on = "offline", arch = "toto2"}]

``runs_on``:

* ``lane_d_eval_host``: the lane D eval host forecasts it on the adaptive
  copies (the broken monitor's rows on lane D); a runner exists for
  ``arch = "timestral"`` only, any other arch is refused by the host and
  recorded;
* ``lane_b_judge``: the lane B judge image; lane B's pod forecasts the base
  model only, so the lane B monitor's row is the panel model whose pin is the
  ``[lane_b_arch.base_model]`` pin (Chronos-3);
* ``offline``: scored by the offline entry-test tooling only (admission).

Default panel: Chronos-3 + Timestral-209M (owner: "until the others are
validated").
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .retest_reference import REFERENCES, TIMESTRAL_209M

RUNS_ON = ("lane_d_eval_host", "lane_b_judge", "offline")
_NAME = re.compile(r"^[a-z][a-z0-9._-]{1,40}$")
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_STEM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_OURS = frozenset({"house", "ref", "reference", "king", "king_d"})


@dataclass(frozen=True)
class HonestModel:
    """One pinned outside model of the honest panel (module docstring)."""

    name: str
    repo: str
    revision: str
    weights_sha256: str
    runs_on: str
    arch: str
    context: int = 4096
    aliases: tuple = ()

    def pin(self) -> dict:
        return {"name": self.name, "repo": self.repo, "revision": self.revision,
                "weights_sha256": self.weights_sha256, "runs_on": self.runs_on,
                "arch": self.arch, "context": int(self.context)}


_TS = REFERENCES[TIMESTRAL_209M]
CHRONOS_3 = "chronos-3"
TIMESTRAL = TIMESTRAL_209M
BUILTIN: dict[str, HonestModel] = {
    # [lane_b_arch.base_model] (deploy/laneb_arch.mainnet.toml); torch >= 2.7
    CHRONOS_3: HonestModel(
        name=CHRONOS_3, repo="amazon/chronos-3-large",
        revision="7145d9f8c5e26d06b13dd03a26cb3276e22be9f6",
        weights_sha256="a99ca9fd8fa07d3ad629a41cd4b462db98ba8142e3514820bb35621f3c1a580a",
        runs_on="lane_b_judge", arch="chronos", context=4096, aliases=("chronos3",)),
    # cascade/shared/retest_reference.py; torch 2.4.1 via the [marketcast] extra
    TIMESTRAL: HonestModel(
        name=TIMESTRAL, repo=_TS["repo"], revision=_TS["revision"],
        weights_sha256=_TS["files"]["model.safetensors"]["sha256"],
        runs_on="lane_d_eval_host", arch="timestral", context=4096, aliases=("timestral",)),
}
DEFAULT_PANEL: tuple = (BUILTIN[CHRONOS_3], BUILTIN[TIMESTRAL])


def _model(item) -> HonestModel:
    if isinstance(item, HonestModel):
        return item
    if isinstance(item, str):
        if item not in BUILTIN:
            raise ValueError(f"aug_honest_panel: {item!r} is not a built-in pin "
                             f"(known {sorted(BUILTIN)}); give a full table")
        return BUILTIN[item]
    if not isinstance(item, Mapping):
        raise ValueError(f"aug_honest_panel: an item must be a name or a table; got {item!r}")
    extra = sorted(set(item) - {"name", "repo", "revision", "weights_sha256", "runs_on", "arch",
                                "context", "aliases"})
    if extra:
        raise ValueError(f"aug_honest_panel: unknown keys {extra}")
    name, repo, rev = item.get("name"), item.get("repo"), item.get("revision")
    sha, runs, arch = item.get("weights_sha256"), item.get("runs_on"), item.get("arch")
    ctx, al = item.get("context", 4096), item.get("aliases", ())
    if not isinstance(name, str) or not _NAME.match(name) or name in _OURS:
        raise ValueError(f"aug_honest_panel: bad name {name!r}")
    if not isinstance(repo, str) or not _REPO.match(repo):
        raise ValueError(f"aug_honest_panel: {name}: repo must be <org>/<repo>")
    if not isinstance(rev, str) or not _HEX40.match(rev):
        raise ValueError(f"aug_honest_panel: {name}: revision must be a 40-hex commit")
    if not isinstance(sha, str) or not _HEX64.match(sha):
        raise ValueError(f"aug_honest_panel: {name}: weights_sha256 must be 64 hex")
    if runs not in RUNS_ON:
        raise ValueError(f"aug_honest_panel: {name}: runs_on must be one of {RUNS_ON}")
    if not isinstance(arch, str) or not _NAME.match(arch):
        raise ValueError(f"aug_honest_panel: {name}: arch must be a short lowercase id")
    if isinstance(ctx, bool) or not isinstance(ctx, int) or not 16 <= ctx <= 131072:
        raise ValueError(f"aug_honest_panel: {name}: context must be an int in [16, 131072]")
    if not isinstance(al, (list, tuple)) or not all(isinstance(a, str) and _STEM.match(a)
                                                     and a not in _OURS for a in al):
        raise ValueError(f"aug_honest_panel: {name}: aliases must be score-file stems")
    return HonestModel(name=name, repo=repo, revision=rev, weights_sha256=sha, runs_on=runs,
                       arch=arch, context=int(ctx), aliases=tuple(al))


def resolve(items: Iterable | None) -> tuple:
    """``aug_honest_panel`` as a tuple of :class:`HonestModel` (``ValueError``
    on a bad item, a repeated name, or fewer than 2 models: the admission
    rule compares panel models with each other)."""
    out = tuple(_model(x) for x in (DEFAULT_PANEL if items is None else items))
    names = [m.name for m in out]
    if len(set(names)) != len(names):
        raise ValueError(f"aug_honest_panel: repeated names {names}")
    if len(out) < 2:
        raise ValueError("aug_honest_panel: at least 2 outside models")
    return out


def panel_id(m: HonestModel) -> str:
    """The digest-like key a panel model's rows are filed under
    (``honest:<name>@<revision[:12]>``); never a lane D digest."""
    return f"honest:{m.name}@{m.revision[:12]}"


def panel_of_id(key, panel: Iterable) -> HonestModel | None:
    """The panel model ``key`` names, else None."""
    for m in panel:
        if key == panel_id(m):
            return m
    return None


def stems(panel: Iterable) -> dict[str, str]:
    """``{score file stem: panel model name}`` (each name and its aliases)."""
    out = {}
    for m in panel:
        for s in (m.name, *m.aliases):
            out[s] = m.name
    return out


__all__ = ["BUILTIN", "CHRONOS_3", "DEFAULT_PANEL", "RUNS_ON", "TIMESTRAL", "HonestModel",
           "panel_id", "panel_of_id", "resolve", "stems"]
