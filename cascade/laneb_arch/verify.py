"""The TRUSTED MoE verifier (security audit 2026-12-08, item 2). Runs in its
own sandbox launch on the judge pod and NEVER imports miner Python: its
inputs are data only — the exported program JSON and code-generated
constants the entry child produced, the entry's ``weights.safetensors``
(already header-checked on the box), the smoke histories and the entry's own
forecasts on them.

Checks, all of which must hold (each a charged loss for the entry):

1. **Ops.** Every node target in the graph JSON is an ATen / prims /
   ``operator`` op (:data:`OP_PREFIXES`); no custom op, no higher-order op,
   no extension (scanned BEFORE deserialising).
2. **State.** Every parameter / buffer the graph names exists in the weights
   file with the same shape; parameters + buffers + code-generated constants
   together hold at most ``param_cap`` elements (tied weights are one graph
   input: counted once).
3. **Repo MoE on the path.** The weights hold at least the base number of
   MoE triples ``<p>.router.weight / <p>.w_in / <p>.w_out`` with the base
   geometry and expert-count multiset, each a graph input with consumers.
4. **Faithful.** The graph's forecasts on the smoke windows match the
   entry's own forecasts (``consistency_tol``, relative per window, averaged); a ``laneb-arch/2``
   graph is fed the same side arrays (graph inputs, never state).
5. **Material.** Ablating the MoE changes the forecasts materially
   (relative mean absolute change of the quantiles, per window at its own
   scale, averaged over the smoke windows): all experts zeroed
   ``>= ablate_all_min``; per layer, its experts permuted (router kept) and
   its router zeroed, each ``>= ablate_layer_min``. ``1e-9 * moe(x) +
   dense(x)``, tiny experts or a router-blind average all fail here.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np

OP_PREFIXES = ("torch.ops.aten.", "torch.ops.prims.", "_operator.")
SAFE_BUILTINS = frozenset({"getitem"})


class VerifyFailed(ValueError):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


def graph_targets(doc) -> list[str]:
    """Every ``target`` string of every node in a serialized exported
    program (walks the JSON; pure)."""
    out = []

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("target"), str) and ("inputs" in o or "outputs" in o):
                out.append(o["target"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(doc)
    return out


def op_problems(graph_json: bytes) -> list[str]:
    try:
        doc = json.loads(graph_json.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return ["graph JSON unparseable"]
    targets = graph_targets(doc)
    if not targets:
        return ["graph has no op nodes"]
    bad = sorted({t for t in targets
                  if not t.startswith(OP_PREFIXES) and t not in SAFE_BUILTINS})
    return [f"op {t}" for t in bad[:10]]


_TRIPLE = re.compile(r"^(?P<p>.+)\.router\.weight$")


def moe_triples(shapes: dict[str, tuple], base) -> list[str]:
    """Prefixes ``p`` with ``p.router.weight`` (E, d), ``p.w_in`` (E, d, h)
    and ``p.w_out`` (E, h, d) at the base geometry (pure)."""
    out = []
    d, h = int(base.d_model), int(base.expert_hidden)
    for name, shp in shapes.items():
        m = _TRIPLE.match(name)
        if not m:
            continue
        p = m.group("p")
        r, wi, wo = tuple(shp), tuple(shapes.get(f"{p}.w_in", ())), tuple(shapes.get(f"{p}.w_out", ()))
        if len(r) == 2 and r[1] == d and wi == (r[0], d, h) and wo == (r[0], h, d):
            out.append(p)
    return sorted(out)


def triples_problem(shapes: dict[str, tuple], base) -> str | None:
    ps = moe_triples(shapes, base)
    need = len(tuple(base.moe_blocks))
    if len(ps) < need:
        return f"{len(ps)} repo MoE weight triples < base {need}"
    have = Counter(int(shapes[f"{p}.router.weight"][0]) for p in ps)
    want = Counter(int(e) for e in base.experts_per_layer)
    if want - have:
        return f"expert counts {dict(have)} lack base {dict(want - have)}"
    return None


def rel_change(a: np.ndarray, b: np.ndarray) -> float:
    """Mean over windows (axis 0) of each window's relative mean absolute
    change, every window scaled by its OWN ``mean |a|`` (floored at 1e-12:
    the unified head's softplus gaps keep quantiles >= 1e-4 apart, so a real
    forecast never has a zero scale; a floor tied to the LARGEST window
    would re-create the swamping on exactly the small windows).

    2026-12-11 dry run: one pooled denominator let a single ~9e6-level smoke
    window swamp the other seven, so the per-layer ablation read ~1e-4 on
    whichever entry drew it (one entry on one draw, another on the next, the
    SAME weights passing on a third) and the consistency check was blind on
    every small-scale window."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if not np.isfinite(b).all():
        return float("inf")
    if a.ndim < 2:
        a, b = a[None], b[None]
    a2, b2 = a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)
    den = np.abs(a2).mean(axis=1)
    den = np.maximum(den, 1e-12)
    return float(np.mean(np.abs(a2 - b2).mean(axis=1) / den))


def graph_state_kinds(doc) -> tuple[frozenset[str], frozenset[str]]:
    """``(parameters, non-persistent buffers)`` as the exported graph's
    signature declares them. torch.export's deserializer wants parameters as
    nn.Parameter in the state dict, persistent buffers as plain tensors in the
    state dict, and NON-persistent buffers in the constants table."""
    params, transient = set(), set()

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("parameter_name"), str):
                params.add(o["parameter_name"])
            if isinstance(o.get("buffer_name"), str) and o.get("persistent") is False:
                transient.add(o["buffer_name"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(doc)
    return frozenset(params), frozenset(transient)


# The verifier's own verdicts on the entry's graph. Any other fault while the
# verifier runs (its launch, a crash in OUR code, a timeout) is infra: the
# verifier holds no miner code, so it never charges the entry.
# the materialised arrays ride the verifier's ready frame (popped from the
# report by the sandbox child; never a report field)
MATERIALISED_KEY = "_materialised_arrays"

VERDICT_CODES = frozenset({"graph_ops", "moe_missing", "graph_state", "param_cap",
                           "moe_bypassed", "graph_unfaithful", "moe_immaterial"})


def verify_fault_is_entry(code: str) -> bool:
    return str(code) in VERDICT_CODES


def repo_nonpersistent_buffers(pm, base) -> dict:
    """``{leaf name: tensor}`` of the repo pyramid's non-persistent buffers
    for ``base`` (trusted: built from the pinned repo module, no miner code;
    today the time-axis attention's ``inv_freq`` / ``zeta``)."""
    att = pm._GatedAttention(base, "time")
    keep = set(att._non_persistent_buffers_set)
    return {k: v.detach().clone() for k, v in att.named_buffers(recurse=False) if k in keep}


def run(spec: dict, files: dict) -> dict:  # pragma: no cover — pod only (torch)
    """The verifier body. ``files``: paths of graph.json, constants.npz,
    weights.safetensors, smoke.npz (histories + the entry's forecasts)."""
    import io

    import torch
    from safetensors import safe_open
    from torch._export.serde.serialize import SerializedArtifact, deserialize

    from cascade.trainer import pyramid_model as pm

    from .moe_rule import pyramid_sha256
    from .sandbox_child import forecast_loaded

    if pyramid_sha256(pm) != spec["pyramid_sha256"]:
        raise VerifyFailed("infra_pyramid", "pyramid source is not the pinned one")
    base = pm.CascadeMoEConfig.from_dict(dict(spec["base_moe"]))
    with open(files["graph"], "rb") as fh:
        graph_json = fh.read()
    bad = op_problems(graph_json)
    if bad:
        raise VerifyFailed("graph_ops", "; ".join(bad))
    weights = {}
    with safe_open(files["weights"], framework="pt", device="cpu") as f:
        for k in f.keys():  # noqa: SIM118 — safe_open is not a dict
            weights[k] = f.get_tensor(k).to(torch.float32)
    with np.load(files["constants"], allow_pickle=False) as z:
        consts = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
    shapes = {k: tuple(v.shape) for k, v in weights.items()}
    why = triples_problem(shapes, base)
    if why:
        raise VerifyFailed("moe_missing", why)
    doc = json.loads(graph_json)
    sig = json.dumps(doc)
    names = sorted(set(re.findall(r'"(?:parameter|buffer)_name": "([^"]+)"', sig)))
    if not names:
        names = sorted(n for n in weights if f'"{n}"' in sig)
    # The repo pyramid's NON-persistent buffers (rotary inv_freq / zeta) are
    # graph state but never saved to weights.safetensors (2026-12-10 e2e:
    # every pyramid model, the lane D king included, failed graph_state).
    # Their values come from the REPO module here, never from the miner.
    trusted = repo_nonpersistent_buffers(pm, base)
    for n in names:
        if n not in weights and n.rsplit(".", 1)[-1] in trusted:
            weights[n] = trusted[n.rsplit(".", 1)[-1]].to(torch.float32)
    missing = [n for n in names if n not in weights]
    if missing:
        raise VerifyFailed("graph_state", f"graph names state the weights lack: {missing[:3]}")
    total = sum(int(weights[n].numel()) for n in names) + sum(int(t.numel()) for t in consts.values())
    if total > int(spec["param_cap"]):
        raise VerifyFailed("param_cap", f"{total} graph state elements > {spec['param_cap']}")
    for p in moe_triples(shapes, base):
        for leaf in ("router.weight", "w_in", "w_out"):
            if f"{p}.{leaf}" not in names:
                raise VerifyFailed("moe_bypassed", f"{p}.{leaf} is not a graph input")

    def save(obj) -> bytes:
        buf = io.BytesIO()
        torch.save(obj, buf)       # our OWN tensors, never miner bytes
        return buf.getvalue()

    with np.load(files["smoke"], allow_pickle=False) as z:
        hists = [np.array(z[f"h{i}"]) for i in range(int(spec["n_smoke"]))]
        entry_q = np.array(z["entry_q"])
        # laneb-arch/2: the same side arrays the entry saw on its smoke windows
        side = {k[2:]: np.array(z[k]) for k in z.files if k.startswith("s_")}
    side_inputs = tuple(spec.get("side_inputs") or ())
    device = spec["device"]

    # torch.export's deserializer checks the state dict against the graph
    # signature: a "parameter_name" input must be an nn.Parameter, a buffer a
    # plain tensor (2026-12-11 dry run: SpecViolationError on every honest entry)
    # (2026-12-11 dry run: SpecViolationError on every honest entry, twice)
    params, transient = graph_state_kinds(doc)

    def module(state: dict):
        sd = {n: (torch.nn.Parameter(state[n], requires_grad=False) if n in params else state[n])
              for n in names if n not in transient}
        table = {**consts, **{n: state[n] for n in names if n in transient}}
        art = SerializedArtifact(graph_json, save(sd), save(table), save(((), {})))
        return deserialize(art).module()

    def forecast(state: dict) -> np.ndarray:
        mod = module(state).to(device)
        cfg = base
        return forecast_loaded(pm, cfg, mod, hists, context=int(spec["context"]),
                               contexts=tuple(spec["contexts"]), horizon=int(spec["horizon"]),
                               device=device, side_inputs=side_inputs, side=side)

    q0 = forecast(weights)
    cons = rel_change(entry_q, q0)
    if not cons <= float(spec["consistency_tol"]):
        raise VerifyFailed("graph_unfaithful", f"graph vs entry forecasts differ {cons:.3g}")
    report = {"consistency": cons, "graph_state_elements": total, "ablate": {}}
    if spec.get("materialise"):
        # the external-weights screen hardening (default off): the tensors the
        # graph computes from its state alone, where they meet the input
        # (:mod:`.materialise`); screened on the box, never here
        from .materialise import MaterialiseError, derived_state

        try:
            # on the traced device: the graph carries the device its
            # input-free ops were traced on
            arrays, mrep = derived_state(module(weights).to(device), frozenset(names),
                                         max_elems=int(spec["materialise_max_elems"]))
        except MaterialiseError as e:
            arrays, mrep = {}, {"incomplete": str(e)[:200]}
        except Exception as e:  # noqa: BLE001 — never the verifier's verdict
            arrays, mrep = {}, {"incomplete": f"{type(e).__name__}: {e}"[:200]}
        report["materialised"] = mrep
        report[MATERIALISED_KEY] = arrays
    zero = dict(weights)
    for p in moe_triples(shapes, base):
        zero[f"{p}.w_in"] = torch.zeros_like(weights[f"{p}.w_in"])
        zero[f"{p}.w_out"] = torch.zeros_like(weights[f"{p}.w_out"])
    c_all = rel_change(q0, forecast(zero))
    report["ablate"]["all_experts_zero"] = c_all
    if not c_all >= float(spec["ablate_all_min"]):
        raise VerifyFailed("moe_immaterial", f"zeroing every expert moves forecasts {c_all:.3g}")
    gen = torch.Generator().manual_seed(int(spec["ablate_seed"]))
    for p in moe_triples(shapes, base):
        e = weights[f"{p}.w_in"].shape[0]
        perm = torch.randperm(e, generator=gen)
        st = dict(weights)
        st[f"{p}.w_in"] = weights[f"{p}.w_in"][perm]
        st[f"{p}.w_out"] = weights[f"{p}.w_out"][perm]
        c_perm = rel_change(q0, forecast(st))
        st = dict(weights)
        st[f"{p}.router.weight"] = torch.zeros_like(weights[f"{p}.router.weight"])
        c_route = rel_change(q0, forecast(st))
        report["ablate"][p] = {"experts_permuted": c_perm, "router_zero": c_route}
        lo = float(spec["ablate_layer_min"])
        if not (c_perm >= lo and c_route >= lo):
            raise VerifyFailed("moe_immaterial", f"{p}: permute {c_perm:.3g} / router "
                                                 f"{c_route:.3g} < {lo}")
    return report
