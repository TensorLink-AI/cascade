"""R13: a STANDING pool_d builder on a Lium pod (owner 2026-12-27).

2026-12-25 20:00 UTC the Shadeform builder VM was reclaimed and its IP reused:
every hourly run refused ``host_key_changed`` (correct) and no pool_d snapshot
was published for 30+ h. The owner moved the builder to a cheap Lium pod the
operator rents and keeps. ``provider = "lium"`` takes a fixed host / port /
user / known_hosts, never rents or deletes, keeps the same bootstrap / build /
publish steps and pins the host key on first contact.
"""

from __future__ import annotations

import pytest

from .helpers import REPO, T0, mod

STANDING = """schema = "laned_elastic/1"
state_dir = "{state}"
[pool_d_builder]
provider        = "lium"
host            = "198.51.100.9"
port            = 44101
host_name       = "laned-pool-builder-0"
ssh_user        = "root"
ssh_key_path    = "~/.ssh/id_ed25519"
workdir         = "/root/cascade"
forge_dir       = "/root/tsforge"
work_root       = "/root/pool_d_work"
env_file        = "{env}"
remote_env_file = "/root/.cascade-pool-d.env"
release_dir     = "{repo}"
chain_toml      = "{repo}/chain.toml"
build_args      = ["--mv-pack", "--max-panel-series-per-feed", "20"]
{extra}
"""


def _write(tmp_path, extra=""):
    env = tmp_path / "pool-d.env"
    env.write_text("TSFORGE_BUCKET=x\n")
    env.chmod(0o600)
    p = tmp_path / "elastic.toml"
    p.write_text(STANDING.format(state=tmp_path / "state", env=env, repo=REPO, extra=extra))
    return p


def _cli(argv):
    from cascade.laned.cli import main

    return main(["elastic", *argv])


def test_standing_lium_builder_parses_to_a_fixed_instance(tmp_path):
    m = mod()
    cfg = m.load_config(_write(tmp_path))
    b = cfg.builder
    assert b.provider == "lium" and b.host == "198.51.100.9" and b.port == 44101
    inst = m.standing_builder(cfg)
    assert inst["id"] == "laned-pool-builder-0" and inst["ip"] == "198.51.100.9"
    assert inst["port"] == 44101 and inst["user"] == "root" and inst["standing"]
    # default known_hosts: one file per standing host, under the state dir
    assert m.known_hosts_for(cfg, inst) == str(tmp_path / "state" / "known_hosts"
                                               / "laned-pool-builder-0")
    own = tmp_path / "kh_pool_builder"
    cfg = m.load_config(_write(tmp_path, f'known_hosts = "{own}"'))
    assert m.known_hosts_for(cfg, m.standing_builder(cfg)) == str(own)


@pytest.mark.parametrize("body", [
    'provider = "lium"',                                         # no host
    'provider = "lium"\nhost = "198.51.100.9"',                  # no host_name
    'provider = "lium"\nhost = "h"\nhost_name = "../etc/x"',     # not a plain name
    'provider = "lium"\nhost = "h"\nhost_name = "n"\nport = 0',
    'host = "198.51.100.9"',                                     # shadeform + fixed host
    'provider = "vast"',
])
def test_standing_builder_refusals(tmp_path, body):
    m = mod()
    p = tmp_path / "e.toml"
    p.write_text(f'schema = "laned_elastic/1"\n[pool_d_builder]\n{body}\n')
    with pytest.raises(m.ElasticError) as ei:
        m.load_config(p)
    assert ei.value.code == "usage"


@pytest.mark.parametrize("act", ["quote", "up", "cycle", "down"])
def test_standing_builder_never_rents_or_deletes(tmp_path, monkeypatch, capsys, act):
    m = mod()

    def no_shadeform(*a, **k):
        raise AssertionError("a standing builder must never reach Shadeform")

    monkeypatch.setattr(m, "ShadeformCpuOnly", no_shadeform)
    rc = _cli([act, "--role", "pool-d-builder", "--config", str(_write(tmp_path)),
               "--dry-run"])
    assert rc == m.EXIT["usage"]
    assert "standing pod" in capsys.readouterr().err
    assert not (tmp_path / "state" / "spend.jsonl").exists()


def _plan(capsys):
    out = capsys.readouterr().out
    return out, [ln.split(" ", 2)[1:] for ln in out.splitlines() if ln.startswith("PLAN ")]


def test_bootstrap_pins_on_first_contact_then_same_steps(tmp_path, monkeypatch, capsys):
    m = mod()
    monkeypatch.setattr(m, "ShadeformCpuOnly", None)
    rc = _cli(["bootstrap", "--role", "pool-d-builder", "--config", str(_write(tmp_path)),
               "--dry-run"])
    assert rc == 0
    out, plan = _plan(capsys)
    assert [n for n, _ in plan] == ["keyscan", "pin_host_key", "release_sync",
                                    "env_file", "env_mode"]
    kh = str(tmp_path / "state" / "known_hosts" / "laned-pool-builder-0")
    steps = dict(plan)
    assert "ssh-keyscan -p 44101 198.51.100.9" in steps["keyscan"]
    assert "pin-host-key" in steps["pin_host_key"] and kh in steps["pin_host_key"]
    assert "--port 44101" in steps["pin_host_key"]
    assert "pod_bootstrap.sh" in out and "POD_PORT=44101" in out    # multi-line script
    assert "root@198.51.100.9:/root/.cascade-pool-d.env" in steps["env_file"]
    for name in ("env_file", "env_mode"):
        assert "StrictHostKeyChecking=yes" in steps[name] and f"UserKnownHostsFile={kh}" in steps[name]
        assert "accept-new" not in steps[name]


def test_run_is_the_shadeform_build_on_the_standing_host(tmp_path, monkeypatch):
    m = mod()
    cfg = m.load_config(_write(tmp_path))
    inst = m.standing_builder(cfg)
    steps = m.builder_run_steps(cfg, inst, now_ts=T0)
    assert [n for n, _ in steps] == ["release_sync", "state_pull", "mirror_sync",
                                     "pool_d_build_publish"]
    build = " ".join(steps[-1][1])
    assert "root@198.51.100.9" in build and "-p 44101" in " ".join(steps[-1][1][:3])
    assert "--mv-pack" in build and "--max-panel-series-per-feed" in build
    assert "pool_d_publish publish" in build and "elastic state-push" in build
    assert ". /root/.cascade-pool-d.env" in build
