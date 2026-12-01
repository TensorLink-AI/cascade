"""W13: the king mirrors come from config (owner 2026-12-01).

Lane D king weights are published to the Hippius Hub only unless
``[lane_d_ops] king_mirrors`` names more (a non-empty subset of hub / r2 /
hf). Every path uses that set: publication and its read-back, the
one-digest check, the takedown, the cards and the live clients. With the
default nothing touches R2 or HF and no check reports them missing.

The R2 / HF mirrors here are :class:`Untouchable`: any call on them is an
assertion failure, so "no R2/HF call" is checked, not assumed.
"""

from __future__ import annotations

import json

import pytest

from . import helpers as h
from .helpers import no_network  # noqa: F401

CROWN = 9_000_900


class Untouchable:
    """A mirror client nothing may call (hub-only publication)."""

    def __init__(self, name: str):
        self.name = name

    def __getattr__(self, attr):
        raise AssertionError(f"the {self.name} mirror was used ({attr}) under the Hub-only "
                             "default")


def _hub_only():
    hub = h.FakeMirror("hub")
    return hub, {"hub": hub, "r2": Untouchable("r2"), "hf": Untouchable("hf")}


def _copy_to_hub(vault, hotkey: str, digest: str, hub) -> None:
    """The king on the Hub as publication leaves it (vault bytes, mirror keys)."""
    src = f"lane-d/{hotkey}/{digest}/"
    for key in vault.list(src):
        hub.objects[f"lane-d-kings/{digest}/{key[len(src):]}"] = bytes(vault.get(key))


@pytest.fixture(scope="module")
def signer():
    return h.fixture_key("signer")


# ── config: [lane_d_ops] king_mirrors ───────────────────────────────────────


def test_default_king_mirrors_are_the_hub_only():
    from cascade.shared.config import lane_d_ops

    pub = h.publish()
    ops = lane_d_ops.parse_lane_d_ops(None)
    assert getattr(ops, "king_mirrors", None) == ("hub",), ops
    assert getattr(pub, "DEFAULT_KING_MIRRORS", None) == h.DEFAULT_KING_MIRRORS
    assert getattr(lane_d_ops, "KING_MIRROR_NAMES", None) == tuple(pub.MIRRORS) == h.MIRRORS


def test_king_mirrors_round_trip_through_load_chain_config(tmp_path):
    from cascade.shared.config import load_chain_config
    from cascade.shared.config.lane_d_ops import lane_d_ops_config

    shipped = lane_d_ops_config(load_chain_config(h.REPO / "chain.toml"))
    assert getattr(shipped, "king_mirrors", None) == ("hub",), "the shipped file: Hub only"
    for names, want in ((["hf", "hub"], ("hub", "hf")), (["r2"], ("r2",)),
                        (["hub", "r2", "hf"], h.MIRRORS)):
        path = h.chain_toml_with_king_mirrors(tmp_path, names)
        try:
            got = getattr(lane_d_ops_config(load_chain_config(path)), "king_mirrors", None)
        except ValueError as e:
            got = e
        assert got == want, (names, got)


def test_bad_king_mirrors_are_refused():
    from cascade.shared.config.lane_d_ops import parse_lane_d_ops

    assert getattr(parse_lane_d_ops({}), "king_mirrors", None) == ("hub",)
    for bad in ([], ["hub", "hub"], ["s3"], "hub", [1], None):
        with pytest.raises(ValueError):
            parse_lane_d_ops({"king_mirrors": bad})


# ── publication, read-back and the one-digest check ─────────────────────────


def test_hub_only_publish_makes_no_r2_or_hf_call(tmp_path):
    pub = h.publish()
    hotkey = h.fixture_key("king").ss58_address
    vault, digest, files = h.vault_with_king(tmp_path, hotkey)
    hub, mirrors = _hub_only()
    out = pub.publish_king(hotkey=hotkey, digest=digest, vault=vault, mirrors=mirrors,
                           alert=[].append)
    assert out["mirrors"] == {"hub": "ok"}
    assert sorted(k.rsplit("/", 1)[-1] for k in hub.keys_with(digest)) == sorted(
        [*files, "manifest.json"])
    # a mapping with the Hub alone is enough
    hub2 = h.FakeMirror("hub")
    out2 = pub.publish_king(hotkey=hotkey, digest=digest, vault=vault, mirrors={"hub": hub2},
                            alert=[].append)
    assert out2["mirrors"] == {"hub": "ok"}


def test_hub_only_check_one_digest_passes_without_r2_or_hf(tmp_path, signer):
    pub = h.publish()
    hotkey = h.fixture_key("king").ss58_address
    vault, digest, _ = h.vault_with_king(tmp_path, hotkey)
    hub, mirrors = _hub_only()
    _copy_to_hub(vault, hotkey, digest, hub)
    index = pub.build_index([h.king_record(hotkey, digest, crown_block=CROWN)], signer)
    report = {"crowned": digest, "boundary": CROWN}
    assert pub.check_one_digest(index=index, report=report, vault=vault,
                                mirrors={"hub": hub}) == []
    assert pub.check_one_digest(index=index, report=report, vault=vault, mirrors=mirrors) == []
    # the Hub is still checked: a broken Hub copy is named
    key = hub.key_ending(digest, "weights.safetensors")
    hub.objects[key] = b"overwritten in place"
    assert pub.check_one_digest(index=index, report=report, vault=vault,
                                mirrors={"hub": hub}) == ["hub_digest_mismatch"]


def test_hub_only_takedown_touches_the_hub_alone(tmp_path, signer):
    pub = h.publish()
    hotkey = h.fixture_key("king").ss58_address
    vault, digest, _ = h.vault_with_king(tmp_path, hotkey)
    hub, mirrors = _hub_only()
    _copy_to_hub(vault, hotkey, digest, hub)
    index = pub.build_index([h.king_record(hotkey, digest, crown_block=CROWN)], signer)
    out = pub.takedown(index, digest=digest, reason="licence", block=CROWN + 1,
                       mirrors=mirrors, signer=signer)
    assert hub.keys_with(digest) == []
    assert out["kings"][0]["takedown"] == {"reason": "licence", "block": CROWN + 1}
    report = {"crowned": digest, "boundary": CROWN}
    assert pub.check_one_digest(index=out, report=report, vault=vault,
                                mirrors={"hub": hub}) == []


def test_hub_only_cards_name_the_hub_alone(tmp_path, signer):
    pub = h.publish()
    king = h.king_record(h.fixture_key("king").ss58_address, h.sha256(b"w13 card"))
    pub.sync_cards(tmp_path, pub.build_index([king], signer), signer.ss58_address)
    d = tmp_path / "champions" / "lane_d" / king["digest"]
    prov = json.loads((d / "PROVENANCE.json").read_text(encoding="utf-8"))
    card = (d / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "hf_repo" not in prov, prov
    assert "Hippius Hub" in card
    for word in ("R2", "Hugging Face", h.HF_REPO):
        assert word not in card, word
    # the index entry schema is unchanged (no mirror field)
    index = json.loads((tmp_path / "champions" / "lane_d" / "index.json").read_text())
    assert set(index["kings"][0]) == set(h.KING_FIELDS)


def test_live_clients_default_to_the_hub_alone():
    from types import SimpleNamespace

    from cascade.lane_d.mirrors import open_live_mirrors

    cfg = SimpleNamespace(storage=SimpleNamespace(hub_namespace="cascade", backup_bucket="",
                                                  manifest_bucket="cascade-manifests",
                                                  backup_s3_endpoint="https://r2.example"))
    ms = open_live_mirrors(cfg, context=8192, hotkey="5" * 48, digest="a" * 64, environ={},
                           hub_api=object(), hf_api=Untouchable("hf"),
                           r2_client=Untouchable("r2"))
    assert sorted(ms) == ["hub"]
