"""W-EVALPUB public half (owner 2026-12-01): each lane D settlement's judged
PUBLIC windows, published at report time as
``lane-d/evals/<boundary>/public_windows.npz`` + ``public_manifest.json``.

Torch-free: an in-memory S3, an in-process eval host over a real
:class:`~cascade.eval.lane_d_public_cut.CutCache` (the settlement's cut file
plus a decoy of another settlement). Every test reaches the new code through
:func:`pub` / :func:`export`, which ASSERT it exists, so on main each fails
by assertion.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from tests.accept.w_evalpub.helpers import FakeS3, evals, mod

BASE = "https://s3.example/b"
B = 9623700
BH = "0x" + "2b" * 32
KING = "b0" * 32            # KING_D and the house (the house reigns)
MEMBER = "7b" * 32
NOW = 1_796_100_000


def pub():
    m = evals()
    for name in ("publish_laned_public", "public_request", "verify_public_npz", "laned_index",
                 "PUBLIC_NPZ", "PUBLIC_MANIFEST"):
        assert hasattr(m, name), f"settlement_evals.{name} is missing"
    return m


def export():
    return mod("cascade.eval.lane_d_public_export")


def _series(seed: int, shape) -> np.ndarray:
    return np.random.default_rng(seed).normal(10.0, 1.0, shape)


def drawn(src: str, n: int, *, h: int = 8, bh: str = BH) -> list[dict]:
    tag = bh[2:6]
    return [{"window_id": f"{src}:{tag}_S{i}#{i}:{200 + i}:h{h}", "ordinal": i,
             "family": f"fam{i % 2}", "freq": "H", "cut": 200 + i, "h": h,
             "length": 400 + i, "band": "short"} for i in range(n)]


def cut_window(w: dict, src: str, i: int) -> dict:
    multi = i == 1
    hist = _series(i + 10, (2, 150 + i) if multi else (150 + i,))
    tgt = _series(i + 50, (2, w["h"]) if multi else (w["h"],))
    sid = w["window_id"].split(":")[1]
    return {"window_id": w["window_id"], "series_id": sid, "source": src,
            "family": w["family"], "freq": w["freq"], "seasonal_period": 24,
            "history": hist, "target": tgt,
            "channels": ({"series_id": sid, "n_channels_raw": 3, "empty_channels": [],
                          "n_channels": 2, "channels": [0, 2], "channels_sha256": "ee" * 32}
                         if multi else None)}


def setting(tmp_path, *, with_cut: bool = True, bh: str = BH, boundary: int = B):
    """A report with a public block (two sources, one drawn window dropped),
    its rows for KING_D/house and a member, and the eval host's cut cache."""
    from cascade.eval.lane_d_public_cut import CutCache

    srcs, cut, dropped = [], [], {}
    for src, n in (("gift_eval_pretrain", 4), ("rmisc", 3)):
        ws = drawn(src, n, bh=bh)
        srcs.append({"source": src, "repo": f"repo/{src}", "revision": "c0ffee" + src[:2],
                     "index_sha256": hashlib.sha256(src.encode()).hexdigest(),
                     "files_sha256": "11" * 32, "seed": f"{bh}:lane_d_public:{src}",
                     "n_windows": 5000, "horizon": 64, "min_history": 128,
                     "multi_window": src == "rmisc", "capacity": {}, "quota": {},
                     "windows": ws,
                     "dropped": [{"window_id": ws[-1]["window_id"],
                                  "reason": "public_short_history"}]})
        dropped[src] = srcs[-1]["dropped"]
        cut += [cut_window(w, src, i) for i, w in enumerate(ws[:-1])]
    cut.sort(key=lambda w: w["window_id"])
    rows = []
    for k, w in enumerate(cut):
        for dg in sorted((KING, MEMBER)):
            rows.append({"window_id": w["window_id"], "digest": dg,
                         "crps": 0.1 + k / 100 + (dg == MEMBER) / 7,
                         "mase": 1.0 + k / 10 + (dg == MEMBER) / 3})
    rep = {"schema": "lane-d-report/1", "boundary": boundary, "boundary_ts": NOW - 3600,
           "king_before": {"digest": KING, "house": True},
           "house": {"digest": KING, "house": True},
           "entries": [{"digest": MEMBER, "context": 4096, "status": "lost"}],
           "extensions": {"public_keep": {"schema": "lane-d-public-keep/1", "total": 5000}},
           "windows": [], "rows": [],
           "public": {"schema": "lane-d-public/1", "sources": srcs, "rows": rows,
                      "rows_sha256": "cd" * 32}}
    reports = tmp_path / "lane_d_state_reports"
    reports.mkdir(exist_ok=True)
    rp = reports / f"lane_d_report_{boundary}.json"
    rp.write_text(json.dumps(rep))
    cut_dir = tmp_path / "public_cache" / "cut"
    if with_cut:
        CutCache(cut_dir).store("a" * 64 if bh == BH else "c" * 64, cut, dropped)
    return SimpleNamespace(report=rep, path=rp, reports=reports, cut=cut, cut_dir=cut_dir)


def decoy(tmp_path):
    """A newer cut file of ANOTHER settlement (other draw) in the same cache."""
    from cascade.eval.lane_d_public_cut import CutCache

    other = [cut_window(w, "rmisc", i) for i, w in enumerate(drawn("rmisc", 3,
                                                                   bh="0x" + "9f" * 32))]
    CutCache(tmp_path / "public_cache" / "cut").store("d" * 64, other, {"rmisc": []})


class Host:
    """The eval host in-process (EvalHost's public interface)."""

    def __init__(self, cut_dir, work):
        self.cut_dir, self.work = cut_dir, work
        self.requests: list[bytes] = []
        self.built = []

    def build_public(self, request):
        raw = json.dumps(request).encode()
        self.requests.append(raw)
        return export().build(json.loads(raw), cut_dir=self.cut_dir,
                              out_dir=self.work / f"public-{request['boundary']}")

    def fetch_public(self, b, dest):
        shutil.copyfile(self.work / f"public-{b}" / "public_windows.npz", dest)

    def cleanup_public(self, b):
        shutil.rmtree(self.work / f"public-{b}", ignore_errors=True)


def put_report(s3, b=B):
    s3.objects[f"lane-d/reports/lane_d_report_{b}.json"] = {"body": b"{}"}


def run_public(m, s3, st, host, tmp_path, **kw):
    return m.publish_laned_public(client=s3, bucket="b", base_url=BASE,
                                  reports_dir=st.reports, host=host,
                                  stage=tmp_path / "stage", now=NOW, log=lambda s: None, **kw)


def judged_ids(rep) -> list[str]:
    out = []
    for r in rep["public"]["rows"]:
        if r["window_id"] not in out:
            out.append(r["window_id"])
    return out


def test_public_npz_is_the_reports_public_draw_exactly(tmp_path):
    m = pub()
    st = setting(tmp_path)
    decoy(tmp_path)
    s3, host = FakeS3(), Host(st.cut_dir, tmp_path / "host")
    put_report(s3)
    got = run_public(m, s3, st, host, tmp_path)
    assert got["built"] == [B]
    pre = f"{m.LANED_PREFIX}/{B}/"
    assert [k for k in s3.puts if k.startswith(pre)] == [pre + "public_windows.npz",
                                                         pre + "public_manifest.json"]
    assert all(s3.objects[k]["ACL"] == "public-read" for k in s3.puts)
    z = np.load(io.BytesIO(s3.objects[pre + "public_windows.npz"]["body"]))
    ids = judged_ids(st.report)
    assert [str(x) for x in z["window_id"]] == ids              # the report's order, exactly
    by = {w["window_id"]: w for w in st.cut}
    for i, wid in enumerate(ids):
        c = int(z["n_channels"][i])
        hist = z["history"][z["history_offsets"][i]:z["history_offsets"][i + 1]].reshape(c, -1)
        tgt = z["target"][z["target_offsets"][i]:z["target_offsets"][i + 1]].reshape(c, -1)
        assert hist.dtype == np.float64
        assert np.array_equal(hist, np.atleast_2d(by[wid]["history"]))   # bit for bit
        assert np.array_equal(tgt, np.atleast_2d(by[wid]["target"]))
        assert str(z["source"][i]) == wid.split(":", 1)[0]
        assert int(z["h"][i]) == 8 and str(z["band"][i]) == "short"
        ch = str(z["channels"][i])
        assert (json.loads(ch)["channels"] == [0, 2]) if by[wid]["channels"] else ch == ""
    assert [str(x) for x in z["models"]] == sorted((KING, MEMBER))
    roles = dict(zip([str(x) for x in z["models"]], [str(x) for x in z["roles"]], strict=True))
    assert roles == {KING: "king_d+house", MEMBER: "member"}
    rows = {(r["window_id"], r["digest"]): r for r in st.report["public"]["rows"]}
    for i, wid in enumerate(ids):
        for j, dg in enumerate(str(x) for x in z["models"]):
            assert z["crps"][i, j] == rows[(wid, dg)]["crps"]
            assert z["mase"][i, j] == rows[(wid, dg)]["mase"]
    man = json.loads(s3.objects[pre + "public_manifest.json"]["body"])
    assert man["report_sha256"] == hashlib.sha256(st.path.read_bytes()).hexdigest()
    assert man["boundary"] == B and man["boundary_block_hash"] == BH
    assert man["draw_seeds"]["rmisc"] == f"{BH}:lane_d_public:rmisc"
    assert man["data"]["gift_eval_pretrain"]["revision"] == "c0ffeegi"
    assert man["files"]["public_windows.npz"]["sha256"] == hashlib.sha256(
        s3.objects[pre + "public_windows.npz"]["body"]).hexdigest()
    assert man["cut_key"] == "a" * 64 and man["windows"] == len(ids)
    assert not (tmp_path / "host" / f"public-{B}").exists()        # host stage cleaned


def test_published_at_report_time_not_retirement(tmp_path):
    """The live half still waits (its window is not retired); the public half
    goes out as soon as the signed report is in the bucket, not before."""
    m = pub()
    st = setting(tmp_path)
    rep = dict(st.report)
    rep["windows"] = [{"window_id": f"tsforge__a~a.c0:{NOW}:h64", "origin": NOW,
                       "min_target_ts": NOW, "min_first_seen_ts": NOW + 1800,
                       "snapshot_sha256": "ff" * 32, "h": 64}]
    st.path.write_text(json.dumps(rep))
    s3, host = FakeS3(), Host(st.cut_dir, tmp_path / "host")

    class NoRetired:
        def build(self, req):
            raise AssertionError("the retired build must wait")

        def __getattr__(self, name):
            return getattr(host, name)

    def run():
        return m.publish_laned(client=s3, bucket="b", base_url=BASE, reports_dir=st.reports,
                               state={"entries": {}}, state_mtime=NOW, embargo_hours=48.0,
                               host=NoRetired(), stage=tmp_path / "stage", now=NOW,
                               log=lambda s: None)

    first = run()                                    # the report is not published yet
    assert first["public"]["unpublished"] == [B] and not host.requests
    put_report(s3)
    second = run()
    assert second["public"]["built"] == [B]
    assert [w["boundary"] for w in second["plan"]["waiting"]] == [B]   # live half waits
    assert f"{m.LANED_PREFIX}/{B}/manifest.json" not in s3.objects
    assert f"{m.LANED_PREFIX}/{B}/public_windows.npz" in s3.objects
    n = len(s3.puts)
    third = run()
    assert third["public"]["built"] == [] and len(host.requests) == 1   # never rebuilt
    assert len(s3.puts) == n


OLD_ITEM_KEYS = ("boundary", "windows", "windows_sha256", "windows_bytes", "cut_ts", "built_ts",
                 "report_url", "manifest_url", "windows_url", "readme_url")


def old_reader(doc: dict) -> list[tuple]:
    """The pre-2026-12-01 index reader: the schema, then every old key."""
    assert doc["schema"] == "lane-d-evals-index/1"
    assert isinstance(doc["count"], int) and isinstance(doc["waiting"], list)
    return [tuple(it[k] for k in OLD_ITEM_KEYS) for it in doc["items"]]


def test_index_gains_public_fields_and_old_readers_still_parse(tmp_path):
    m = pub()
    st = setting(tmp_path)
    s3, host = FakeS3(), Host(st.cut_dir, tmp_path / "host")
    put_report(s3)
    # an older settlement whose retired set is out (and has no public half)
    s3.objects[f"{m.LANED_PREFIX}/9603900/manifest.json"] = {"body": json.dumps(
        {"windows": 3, "files": {"windows.npz": {"sha256": "ab" * 32, "bytes": 10}},
         "retired_rule": {"cut_ts": 5}, "built_ts": 6, "report_url": "r"}).encode()}
    run_public(m, s3, st, host, tmp_path)
    doc, wrote = m.laned_index(s3, "b", base_url=BASE, now=NOW, waiting=[], dry_run=False)
    assert wrote
    doc = json.loads(s3.objects[f"{m.LANED_PREFIX}/index.json"]["body"])
    rows = old_reader(json.loads(json.dumps(doc)))
    assert [r[0] for r in rows] == [9603900, B] and doc["count"] == 2
    old, new = doc["items"]
    assert old["windows_url"].endswith("/9603900/windows.npz")
    assert "public_windows" not in old                   # optional: absent when none
    assert new["windows_url"] is None and new["manifest_url"] is None   # not retired yet
    pre = f"{BASE}/{m.LANED_PREFIX}/{B}/"
    assert new["public_windows"] == len(judged_ids(st.report))
    assert new["public_windows_url"] == pre + "public_windows.npz"
    assert new["public_windows_sha256"] == hashlib.sha256(
        s3.objects[f"{m.LANED_PREFIX}/{B}/public_windows.npz"]["body"]).hexdigest()
    assert new["report_url"].endswith(f"lane_d_report_{B}.json")
    # a public-only id never counts as a retired set (the retired pass rebuilds it)
    assert m.published_ids(s3, "b", m.LANED_PREFIX) == ["9603900"]


def test_nothing_large_loaded_on_the_box(tmp_path, monkeypatch):
    """The box sends ids + scores (no arrays), fetches to disk and reads only
    the id / model / score-shape members; history and target never; no
    torch / pyarrow; and a file out of the report's order is refused."""
    m = pub()
    st = setting(tmp_path)
    s3 = FakeS3()
    put_report(s3)
    opened: list[str] = []
    real_open = zipfile.ZipFile.open

    def spy(self, name, *a, **kw):
        opened.append(str(getattr(name, "filename", name)))
        return real_open(self, name, *a, **kw)

    class BoxHost(Host):
        def build_public(self, request):
            monkeypatch.setattr(zipfile.ZipFile, "open", real_open)     # host side: free
            try:
                return super().build_public(request)
            finally:
                monkeypatch.setattr(zipfile.ZipFile, "open", spy)

    bh = BoxHost(st.cut_dir, tmp_path / "host")
    monkeypatch.setattr(zipfile.ZipFile, "open", spy)
    got = run_public(m, s3, st, bh, tmp_path)
    monkeypatch.setattr(zipfile.ZipFile, "open", real_open)
    assert got["built"] == [B]
    assert opened and not {"history.npy", "target.npy"} & set(opened)
    assert set(opened) <= {"window_id.npy", "models.npy", "crps.npy", "mase.npy"}
    req = json.loads(bh.requests[0])
    assert "history" not in json.dumps(req) and len(bh.requests[0]) < 20_000
    assert "torch" not in sys.modules and "pyarrow" not in sys.modules
    # a reordered file is refused on the box
    bad = tmp_path / "bad.npz"
    ids = [w["window_id"] for w in req["windows"]]
    with zipfile.ZipFile(bad, "w") as zf:
        for name, arr in (("window_id", np.asarray(ids[::-1])),
                          ("models", np.asarray([x["digest"] for x in req["models"]])),
                          ("crps", np.zeros((len(ids), 2))), ("mase", np.zeros((len(ids), 2)))):
            with zf.open(name + ".npy", "w") as f:
                np.lib.format.write_array(f, arr)
    with pytest.raises(RuntimeError, match="public draw"):
        m.verify_public_npz(bad, req)


def test_missing_cut_file_is_recorded_once_and_nothing_published(tmp_path):
    m = pub()
    st = setting(tmp_path, with_cut=False)
    decoy(tmp_path)                                  # another settlement's file never matches
    s3, host = FakeS3(), Host(st.cut_dir, tmp_path / "host")
    put_report(s3)
    got = run_public(m, s3, st, host, tmp_path)
    assert got["unavailable"] == [B] and got["built"] == []
    assert not [k for k in s3.objects if "/evals/" in k]
    again = run_public(m, s3, st, host, tmp_path)
    assert again["unavailable"] == [] and len(host.requests) == 1


def test_report_without_public_rows_is_skipped(tmp_path):
    m = pub()
    st = setting(tmp_path)
    rep = dict(st.report)
    rep["public"] = {**rep["public"], "rows": []}
    st.path.write_text(json.dumps(rep))
    s3, host = FakeS3(), Host(st.cut_dir, tmp_path / "host")
    put_report(s3)
    got = run_public(m, s3, st, host, tmp_path)
    assert got["empty"] == [B] and not host.requests


def test_eval_host_exports_niced_from_the_inputs_cut_dir(tmp_path):
    m = pub()
    hosts = tmp_path / "hosts.toml"
    hosts.write_text('[[host]]\nname = "laned-eval"\nhost = "1.2.3.4"\nport = 22\nuser = "root"\n'
                     'remote_python = "/r/.venv/bin/python"\nworkdir = "/r"\n')
    inputs = tmp_path / "in.toml"
    inputs.write_text(f'eval_hosts = "{hosts}"\neval_host_name = "laned-eval"\n'
                      'eval_pool_root = "/root/lane_d_pool_d/pool_d"\n'
                      'eval_public_cache_dir = "/workspace/lane_d_public_cache"\n')
    calls = []

    def run(argv, **kw):
        calls.append((argv, kw))
        if "stdout" in kw:
            kw["stdout"].write(b"NPZ")
            return SimpleNamespace(returncode=0, stdout=None, stderr=b"")
        return SimpleNamespace(returncode=0, stdout=b'{"ok": true}\n', stderr=b"")

    h = m.EvalHost(inputs, run=run)
    assert h.build_public({"boundary": 7}) == {"ok": True}
    cmd = calls[0][0][-1]
    for part in ("timeout", "nice -n 19", "ionice -c 3", "cascade.eval.lane_d_public_export",
                 "--cut-cache-dir /workspace/lane_d_public_cache/cut",
                 f"{m.HOST_STAGE}/public-7"):
        assert part in cmd
    h.fetch_public(7, tmp_path / "got.npz")
    assert (tmp_path / "got.npz").read_bytes() == b"NPZ"
    assert f"{m.HOST_STAGE}/public-7/public_windows.npz" in calls[1][0][-1]
