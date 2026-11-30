"""``cascade lane-d example-round``: the public lane D example round.

An example round is real lane D evaluation data a miner can score a
checkpoint on before submitting: a retired live pool (every target past its
embargo, never judged again) plus the public-benchmark windows one settlement
judged, each window carrying the score of the king it was judged against
(the house: the lane A king, BF16). The round stores the king's per-window
scores, so no king checkpoint is needed.

``cascade lane-d example-round`` downloads the round and checks every file against
the manifest pinned here. With ``--candidate`` it also forecasts every window
with that checkpoint, scores it with the validators' own ``score_window`` and
judges it with their ``judge_cohort`` by the settlement rule::

    L = (1 - w) * L_live + w * L_public        (w = public_weight)
    cleared = LCB(L) >= bar  and  live gain > 0  and  public gain > 0

It is an example, not a settlement: nothing is signed and nothing is
submitted. A settlement draws up to ``max_windows_per_settlement`` windows of
the newest, private pool; the example uses every retired window (after the
per-source cap).

The validators' lane D modules are loaded at call time (W9 invariant 12:
``cascade.miner.lane_d`` loads this module by name, never statically).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from .output import OK, REJECTED, USAGE, reporter

BASE_URL = "https://s3.hippius.com/cascade-manifests/lane-d/example-round"
DEFAULT_ROUND = "9615600"
# round -> sha256 of its manifest.json; the manifest pins every other file.
ROUNDS = {
    "9615600": "874c37af89522bb0d2af895791da932c74d2354d3ccc14ba61f99b8c5cef1a62",  # replaced 2026-11-30
}
MANIFEST = "manifest.json"
README = "README.md"                    # prose only: fetched best-effort, not pinned
LIVE, PUBLIC = "live_windows.npz", "public_windows.npz"
SCHEMA = "lane-d-example-round/2"
# /1: live half at horizon 64 (target (n, 64)); /2: per-window horizons (target_offsets)
SCHEMAS = frozenset({"lane-d-example-round/1", SCHEMA})
DEFAULT_OUT = Path("lane-d-example-round")
TIMEOUT_S = 60
_CHUNK = 1 << 20
_PARAMS = ("public_weight", "alpha", "bootstrap_B", "window_ratio_floor", "max_source_share")


class ExampleError(Exception):
    def __init__(self, code: str, message: str, exit_code: int = REJECTED):
        super().__init__(message)
        self.code, self.message, self.exit_code = code, message, exit_code


def add_lane_d_example(lsub) -> None:
    x = lsub.add_parser(
        "example-round", help="Download the public example round (real evaluation windows with the "
                        "king's score on each) and score a checkpoint on it; submits nothing.")
    x.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help=f"Folder to download into (default ./{DEFAULT_OUT}); files already "
                        "there with the right sha256 are kept.")
    x.add_argument("--candidate", type=Path, default=None,
                   help="Your checkpoint directory (config.json + weights.safetensors). Given, "
                        "the round is scored after the download; without it, download only.")
    x.add_argument("--context", type=int, default=4096,
                   help="The context you would declare (scored at the highest context armed "
                        "at the example's settlement at or below it).")
    x.add_argument("--device", default="cpu", help="Torch device for the forecasts (e.g. cuda).")
    x.add_argument("--max-windows", type=int, default=None,
                   help="Smoke run: only the first N windows of each half.")
    x.add_argument("--bar", type=float, default=None,
                   help="Crown bar as a fraction (default: the bar of the example's "
                        "settlement, in its manifest).")
    x.add_argument("--round", default=DEFAULT_ROUND,
                   help=f"Example round id (default {DEFAULT_ROUND}).")
    x.add_argument("--base-url", default=BASE_URL, help="Where example rounds are published.")
    x.add_argument("--chain-toml", type=Path, default=None, help="Override chain.toml path.")
    x.set_defaults(func=cmd_lane_d_example, command="lane-d example-round")


def cmd_lane_d_example(args) -> int:
    out = reporter(args)
    try:
        got = download(Path(args.out), round_id=str(args.round), base_url=str(args.base_url),
                       log=out.info)
        if args.candidate is None:
            out.result(example_only=True, round=got["name"], dir=str(args.out),
                       url=got["url"], files=got["files"])
            out.info(f"example round {got['name']} is in {args.out}")
            out.info(f"score a checkpoint: cascade lane-d example-round --out {args.out} "
                     "--candidate CKPT_DIR --context 4096 --device cuda")
            return OK
        from ..shared.config import load_chain_config

        res = score_round(Path(args.out), Path(args.candidate), context=int(args.context),
                          device=str(args.device), bar=args.bar, max_windows=args.max_windows,
                          lane_d=load_chain_config(args.chain_toml).lane_d, log=out.info)
    except ExampleError as e:
        return out.fail(e.code, e.message, e.exit_code)
    except ImportError as e:
        return out.fail("torch_unavailable", "scoring the example round needs the [train] "
                                             f"extra (torch): {e}", USAGE)
    except (ValueError, OSError) as e:
        return out.fail("lane_d_example_failed", str(e), REJECTED)
    for line in describe(res):
        out.info(line)
    out.result(**res, dir=str(args.out), url=got["url"], files=got["files"])
    return OK


# ── download ───────────────────────────────────────────────────────────────


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(url: str, dest: Path) -> None:
    """``url`` -> ``dest`` (streamed; a failure leaves nothing at ``dest``)."""
    part = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, _CHUNK)
        os.replace(part, dest)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ExampleError("example_download_failed", f"could not download {url}: {e}") from e
    finally:
        part.unlink(missing_ok=True)


def _pinned(url: str, dest: Path, sha: str, log) -> str:
    """Make ``dest`` hold the bytes with ``sha``: keep a good copy, else
    download and verify (a wrong download is removed, never left in place)."""
    if dest.is_file() and _sha256(dest) == sha:
        return "kept"
    log(f"downloading {dest.name}")
    tmp = dest.with_name(dest.name + ".new")
    try:
        _fetch(url, tmp)
        got = _sha256(tmp)
        if got != sha:
            raise ExampleError("example_sha_mismatch",
                               f"{url} has sha256 {got}, expected {sha}: refusing it")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return "downloaded"


def download(out_dir: Path, *, round_id: str = DEFAULT_ROUND, base_url: str = BASE_URL,
             log=print) -> dict:
    """Download example round ``round_id`` into ``out_dir`` and verify it.

    The manifest must match the sha256 pinned in :data:`ROUNDS`; every other
    file must match the manifest. Returns ``{"name", "url", "files": {name:
    "kept" | "downloaded"}}``."""
    pin = ROUNDS.get(round_id)
    if pin is None:
        raise ExampleError("example_round_unknown",
                           f"unknown example round {round_id!r}; known: {sorted(ROUNDS)} "
                           "(a newer round needs a newer cascade)", USAGE)
    url = f"{base_url.rstrip('/')}/{round_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {MANIFEST: _pinned(f"{url}/{MANIFEST}", out_dir / MANIFEST, pin, log)}
    man = load_manifest(out_dir)
    for name, meta in sorted(man["files"].items()):
        if Path(name).name != name:
            raise ExampleError("example_manifest_invalid", f"manifest names a path: {name!r}")
        files[name] = _pinned(f"{url}/{name}", out_dir / name, str(meta["sha256"]), log)
    if not (out_dir / README).is_file():
        try:
            _fetch(f"{url}/{README}", out_dir / README)
            files[README] = "downloaded"
        except ExampleError:
            pass
    return {"name": man["name"], "url": url, "files": files}


def load_manifest(round_dir: Path) -> dict:
    try:
        man = json.loads((round_dir / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ExampleError("example_manifest_invalid",
                           f"{round_dir / MANIFEST} is not a readable manifest: {e}") from e
    if man.get("schema") not in SCHEMAS or not isinstance(man.get("files"), dict):
        raise ExampleError("example_manifest_invalid",
                           f"{round_dir / MANIFEST} is not a {SCHEMA} manifest")
    return man


# ── the round's windows ────────────────────────────────────────────────────


def load_live(path: Path) -> list[dict]:
    """The retired live pool's windows that carry a house score: the /2
    layout (per-window horizons, as :func:`load_public` reads them) or the
    /1 spent pool preview layout (flat ``history`` + ``history_offsets``,
    target ``(n, 64)``, ``has_house``)."""
    z = np.load(path, allow_pickle=False)
    if "target_offsets" in z.files:
        return [{k: v for k, v in w.items() if k != "family"} for w in _load_flat(z)]
    hist, off, tgt = z["history"], z["history_offsets"], z["target"]
    wid, src, sp = z["window_id"], z["source"], z["seasonal_period"]
    crps, mase, has = z["house_crps"], z["house_mase"], z["has_house"]
    return [{"window_id": str(wid[i]), "source": str(src[i]),
             "history": np.asarray(hist[off[i]:off[i + 1]], dtype=np.float64),
             "target": np.asarray(tgt[i], dtype=np.float64),
             "seasonal_period": int(sp[i]),
             "house": (float(crps[i]), float(mase[i]))}
            for i in range(len(wid)) if bool(has[i])]


def load_public(path: Path) -> list[dict]:
    """The public half: per window ``n_channels`` series, each history
    ``history_len`` long and each target ``h`` long, flat row-major."""
    return _load_flat(np.load(path, allow_pickle=False))


def _load_flat(z) -> list[dict]:
    hist, ho, tgt, to = z["history"], z["history_offsets"], z["target"], z["target_offsets"]
    wid, src, freq = z["window_id"], z["source"], z["freq"]
    fam = z["family"] if "family" in z.files else np.array([""] * len(wid))
    sp, hh, nc, hl = z["seasonal_period"], z["h"], z["n_channels"], z["history_len"]
    crps, mase = z["house_crps"], z["house_mase"]
    out = []
    for i in range(len(wid)):
        c = int(nc[i])
        a = np.asarray(hist[ho[i]:ho[i + 1]], dtype=np.float64).reshape(c, int(hl[i]))
        t = np.asarray(tgt[to[i]:to[i + 1]], dtype=np.float64).reshape(c, int(hh[i]))
        out.append({"window_id": str(wid[i]), "source": str(src[i]), "family": str(fam[i]),
                    "freq": str(freq[i]), "history": a[0] if c == 1 else a,
                    "target": t[0] if c == 1 else t, "seasonal_period": int(sp[i]),
                    "house": (float(crps[i]), float(mase[i]))})
    return out


# ── scoring ────────────────────────────────────────────────────────────────


def _score(ckpt: Path, ws: list[dict], *, context: int, armed, device: str, log):
    """``(crps, mase)`` per window, as the eval host does it: one forecast
    call per horizon, each history cut to its last ``context`` points, the
    score taken against the full stored history."""
    from ..eval import lane_d_scorer as scorer

    groups: dict[int, list[dict]] = {}
    for w in ws:
        groups.setdefault(int(np.shape(w["target"])[-1]), []).append(w)
    got = {}
    for hz in sorted(groups):
        part = groups[hz]
        hists = [np.asarray(w["history"])[..., -int(context):] for w in part]
        q = scorer.forecast_quantiles(ckpt, hists, context=int(context), horizon=hz,
                                      contexts=armed, device=device)
        rows = scorer.forecast_rows(hists)
        off = np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
        for i, w in enumerate(part):
            fc = q[off[i]] if rows[i] == 1 else q[off[i]:off[i + 1]]
            got[w["window_id"]] = scorer.score_window(fc, w["target"], w["history"],
                                                      w["seasonal_period"])
        log(f"  horizon {hz}: {len(part)} windows")
    return (np.asarray([got[w["window_id"]][0] for w in ws], dtype=np.float64),
            np.asarray([got[w["window_id"]][1] for w in ws], dtype=np.float64))


def _geomean(sc) -> float:
    lc = float(np.mean(np.log(np.maximum(sc[0], 1e-12))))
    lm = float(np.mean(np.log(np.maximum(sc[1], 1e-9))))
    return math.sqrt(math.exp(lc) * math.exp(lm))


def _house(ws: list[dict]):
    return (np.asarray([w["house"][0] for w in ws], dtype=np.float64),
            np.asarray([w["house"][1] for w in ws], dtype=np.float64))


def score_round(round_dir: Path, candidate: Path, *, context: int, device: str, lane_d,
                bar: float | None = None, max_windows: int | None = None,
                log=print) -> dict:
    """Judge ``candidate`` against the house scores stored in ``round_dir``.

    ``lane_d`` is the loaded ``[lane_d]`` config; the values the example's
    settlement ran with (its manifest ``params``) replace the local ones, so
    the result does not depend on the local chain.toml."""
    from ..eval.lane_d_scorer import effective_context
    from ..validator.lane_d import judge_cohort
    from ..validator.lane_d_frozen import cap_source_share

    for name in ("config.json", "weights.safetensors"):
        if not (candidate / name).is_file():
            raise ExampleError("candidate_incomplete", f"{candidate} has no {name}", USAGE)
    man = load_manifest(round_dir)
    p = man.get("params") or {}
    ld = dataclasses.replace(lane_d, **{k: type(getattr(lane_d, k))(p[k]) for k in _PARAMS
                                        if k in p and hasattr(lane_d, k)})
    armed = tuple(int(c) for c in man["armed_contexts"])
    try:
        ctx = effective_context(int(context), armed)
    except ValueError as e:
        raise ExampleError("context_invalid", str(e), USAGE) from e
    if ctx is None:
        raise ExampleError("context_not_armed", f"context {context} is below every context "
                                                f"armed at this settlement {list(armed)}", USAGE)
    bar = float(man["crown_bar"]["margin"] if bar is None else bar)

    live = load_live(round_dir / LIVE)
    keep = {w["window_id"] for w in cap_source_share(
        [{"window_id": w["window_id"], "source": w["source"]} for w in live],
        max_share=float(ld.max_source_share), seed=f"lane-d/1:cap:example:{man['boundary']}")}
    live = sorted((w for w in live if w["window_id"] in keep), key=lambda w: w["window_id"])
    pub = sorted(load_public(round_dir / PUBLIC), key=lambda w: w["window_id"])
    if max_windows:
        live, pub = live[:int(max_windows)], pub[:int(max_windows)]

    log(f"live half: {len(live)} windows")
    c_live = _score(candidate, live, context=ctx, armed=armed, device=device, log=log)
    log(f"public half: {len(pub)} windows")
    c_pub = _score(candidate, pub, context=ctx, armed=armed, device=device, log=log)
    k_live, k_pub = _house(live), _house(pub)
    public = {"anchor": k_pub, "members": [c_pub],
              "clusters": [f"{w['source']}|{w.get('family') or w.get('freq') or 'default'}"
                           for w in pub],
              "sources": [w["source"] for w in pub]}
    (v,) = judge_cohort(k_live, [c_live], clusters=[w["source"] for w in live], cfg=ld,
                        seed=f"lane-d/1:example:{man['boundary']}", public=public, bar=bar)
    halves = v["halves"]
    return {
        "example_only": True, "round": man["name"], "candidate": str(candidate),
        "context": {"declared": int(context), "effective": int(ctx)},
        "public_weight": float(ld.public_weight), "crown_bar": bar,
        "cleared": bool(v["cleared"]), "lcb": float(v["lcb"]), "gain": float(v["gain"]),
        "halves": {h: {"n": int(halves[h]["n"]), "gain": float(halves[h]["gain"])}
                   for h in ("live", "public")},
        "house": {"live_geomean": _geomean(k_live), "public_geomean": _geomean(k_pub)},
        "you": {"live_geomean": _geomean(c_live), "public_geomean": _geomean(c_pub)},
        "windows": {
            "live": [{"window_id": w["window_id"], "crps": float(c_live[0][i]),
                      "mase": float(c_live[1][i]), "house_crps": w["house"][0],
                      "house_mase": w["house"][1]} for i, w in enumerate(live)],
            "public": [{"window_id": w["window_id"], "crps": float(c_pub[0][i]),
                        "mase": float(c_pub[1][i]), "house_crps": w["house"][0],
                        "house_mase": w["house"][1]} for i, w in enumerate(pub)]},
    }


def _pct(x) -> str:
    return f"{100 * float(x):+.2f}%"


def describe(res: dict) -> list[str]:
    h, ho, yo = res["halves"], res["house"], res["you"]
    return [
        f"example round {res['round']} (unsigned example, not a settlement)",
        f"  live half    n={h['live']['n']:5d}  gain vs king {_pct(h['live']['gain'])}  "
        f"(king {ho['live_geomean']:.4f}, you {yo['live_geomean']:.4f})",
        f"  public half  n={h['public']['n']:5d}  gain vs king {_pct(h['public']['gain'])}  "
        f"(king {ho['public_geomean']:.4f}, you {yo['public_geomean']:.4f})",
        f"  combined gain {_pct(res['gain'])}, lower bound {_pct(res['lcb'])}, "
        f"bar {_pct(res['crown_bar'])}",
        f"  would clear: {'YES' if res['cleared'] else 'no'} "
        "(needs lower bound >= bar and a positive gain on BOTH halves)",
    ]
