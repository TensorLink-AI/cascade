"""Lane B v2, Track A ("arch"): miner architecture plug-ins on the
cascade_pyramid MoE backbone (owner 2026-12-07 / 2026-12-08, LOCAL build).

One lane B slot, ``["arch"]``, pure king-of-the-hill. A miner submits a small
Python package (their model code), ``weights.safetensors`` and
``config.json``. The model is built from the miner's code on an on-demand
Lium judge pod, inside a sandbox, and MUST be made of the repo's own
``cascade_pyramid`` MoE blocks (:mod:`.moe_rule`). It is judged paired
against the sitting arch king (the lane D king while the slot is vacant) on
lane B's OWN fresh live windows; the public half is a guard only. When the
main validator's ``laneb_arch.toml`` pins a trained reference checkpoint
(``[lane_b_arch.reference]``, owner 2026-12-21), that reference replaces the
lane D king as the base, the wall reference and the vacant-slot bar, and the
arch king is never re-checked against the lane D king.

Layout (box = validator box, pod = judge pod):

* :mod:`.config`      main-only knobs (``laneb_arch.toml``); consensus terms
  stay in the signed ``[lane_b]`` overlay keys the frozen satellites read;
* :mod:`.intake`      the PRIVATE intake (private vault, digest-only commitment;
  box, torch-free; owner 2026-12-09);
* :mod:`.artifact`    the entry format registry (box, torch-free);
* :mod:`.side`        the opt-in side-information channel (``laneb-arch/2``):
  calendar / graph features and the side request (box + pod, numpy);
* :mod:`.encoders`    our pinned trusted text / vision encoders (pod only, torch);
* :mod:`.windows`     lane B's own window eligibility + draw (box);
* :mod:`.stats`       paired scoring + the single-target verdict row (box);
* :mod:`.jobs`        the job ledger keyed (settlement, entry, king) (box);
* :mod:`.crown`       KOTH fold into lane B's existing state file (box);
* :mod:`.handshake`   pod code-hash handshake (box + pod);
* :mod:`.pod`         box <-> pod transport, pod policy (box);
* :mod:`.pod_job`     the pod's job entry point (pod only, torch);
* :mod:`.sandbox`     the pod sandbox launcher (pod only);
* :mod:`.sandbox_boot` / :mod:`.sandbox_child` inside the sandbox (pod only);
* :mod:`.moe_rule`    the "keep the base pyramid MoE" enforcement (pod, torch);
* :mod:`.overlay_snapshot` the full-snapshot go-live overlay verifier (box);
* :mod:`.replay`      G3: paired SE vs the 3 % margin (box, numpy);
* :mod:`.events`      cascade-ops event lines.

The box never imports miner code and never imports torch for this track:
every box-side module here is numpy/stdlib only.
"""

SLOT = "arch"
