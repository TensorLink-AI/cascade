"""Exercise the actual browser projection, frontier and king-history functions."""
from __future__ import annotations

import json

import pytest

from .test_website_render import _bucket, _html, _render


def run_js(tmp_path, *calls, fixtures=None):
    return _render("index.html", fixtures or {}, "localhost", list(calls), tmp_path)


def test_strict_dominance_ties_and_axis_projections(tmp_path):
    run_js(tmp_path, """
      var pts=[{id:'a',x:1,y:3},{id:'b',x:2,y:2},{id:'c',x:3,y:3},
               {id:'tie',x:2,y:2},{id:'d',x:4,y:1}];
      if(paretoFrontier(pts).map(p=>p.id).join(',')!=='a,b,tie,d') throw Error('wrong dominance');
      var p={parameters:191496256,active:27951168,mase:.6,crps:.4};
      _paretoAxes='size-mase';
      if(paretoCoordinates(p).x!==191496256||paretoCoordinates(p).y!==.6) throw Error('wrong total size');
      _paretoAxes='size-crps';
      if(paretoCoordinates(p).y!==.4) throw Error('wrong CRPS');
      _paretoAxes='mase-crps';
      if(paretoCoordinates(p).x!==.6||paretoCoordinates(p).y!==.4) throw Error('wrong loss axes');
      if(paretoCoordinates({mase:NaN,crps:.4})||paretoCoordinates({mase:.6,crps:null})) throw Error('invalid losses');
      _paretoAxes='size-mase';
      if(paretoCoordinates({parameters:0,mase:.6})) throw Error('invalid size');
      if(checkpointSize({size:'moe-220m'}).total!==null) throw Error('guessed preset size');
    """)


def test_reigns_follow_promotions_not_best_public_scores(tmp_path):
    run_js(tmp_path, """
      _index={rounds:[{epoch_start_block:3,post_round_king_hotkey:'b'}]}; _v2={king:{pointer:'b2'}};
      function entry(hk,ptr,mase,crowned){return {hotkey:hk,pointer:ptr,size:'s',six:{gifteval_mase:mase},crowned:crowned};}
      var a=entry('a','a1',.4), a2=entry('a','a2',.8), b=entry('b','b1',.7,true), b2=entry('b','b2',.9);
      var loser=entry('loser','l1',.1,false);
      var rows=[{id:'1',king:a,entries:[a,loser]}, {id:'2',king:a2,entries:[a2,b]}, {id:'3',king:b2,entries:[b2]}];
      var result=kingTrajectory(rows);
      if(result.history.map(x=>x.entry.pointer).join(',')!=='a2,b2') throw Error('cherry-picked or included loser');
      if(result.current.entry!==b2) throw Error('wrong current king');
      _v2.king.pointer='not-benched';
      if(!kingTrajectory(rows).pending||kingTrajectory(rows).current) throw Error('stale checkpoint presented as current');
    """)


def test_never_connects_across_missing_measurements_and_escapes_labels(tmp_path):
    run_js(tmp_path, """
      _paretoAxes='mase-crps';
      var points=[{id:'1',label:'<img onerror=bad>',kind:'king',x:.8,y:.5,order:0},
                  {id:'3',label:'king',kind:'current',x:.7,y:.4,order:2}];
      var html=paretoChartSVG(points,1000,420);
      if(html.includes('class="king-trajectory"')||html.includes('<img')) throw Error('bridged gap or unescaped label');
      points[1].order=1;
      if(!paretoChartSVG(points,1000,420).includes('class="king-trajectory"')) throw Error('missing chronological edge');
    """)


@pytest.mark.parametrize('suite', ['gifteval', 'boom', 'time', 'fev'])
def test_suite_selection_and_known_revision_mismatches(tmp_path, suite):
    run_js(tmp_path, f"_paretoBenchmark={json.dumps(suite)}", """
      _paretoCatalog={models:[
        {id:'gift-only',label:'gift only',parameters:10,scores:{gifteval:{mase:.8,crps:.5}}},
        {id:'measured',label:'measured',parameters:20,scores:{
          gifteval:{mase:.7,crps:.4,data_revisions:{'gift-eval':'old'}},
          boom:{mase:.7,crps:.4,data_revisions:{boom:'old'}},
          time:{mase:.7,crps:.4,data_revisions:{time:'old'}},
          fev:{mase:.7,crps:.4,data_revisions:{fev:'old'}}}}]};
      _refBench={}; _index={rounds:[]}; _v2={king:{pointer:'k'}};
      var e={hotkey:'hk',pointer:'k',size:'s',params:30,revisions:{'gift-eval':'new',boom:'new',time:'new',fev:'new'},
        six:{gifteval_mase:.6,gifteval_crps:.3,boom_mase:.6,boom_crps:.3,time_mase:.6,time_crps:.3,fev_mase:.6,fev_crps:.3}};
      var data=modelPoints([{id:'r',entries:[e],king:e}]);
      if(data.references.length!==(_paretoBenchmark==='gifteval'?2:1)) throw Error('borrowed another suite');
      if(paretoCoordinates(data.references.find(p=>p.id==='ref:measured'))) throw Error('compared mismatched revisions');
      if(!paretoCoordinates(data.kings[0])) throw Error('lost current king');
    """)


def test_packaged_frontier_renders_and_missing_sizes_are_not_guessed(tmp_path):
    fx = _bucket(v2_from=1000, block=50000, lane_b=True)
    els = run_js(tmp_path, "setPage('train')", "renderTrain()", fixtures=fx)
    assert 'Timestral-5M' in _html(els, 'pareto-rows')
    assert 'TiRex' not in _html(els, 'pareto-rows')
    assert 'missing size/score' in _html(els, 'pareto-status')
    els = run_js(tmp_path, "setPage('train')", "_paretoAxes='mase-crps';renderTrain()", fixtures=fx)
    assert 'TiRex' in _html(els, 'pareto-rows')


@pytest.mark.parametrize('published', [None, {'schema': 99, 'models': []}])
def test_static_catalog_fallback_on_missing_or_invalid_bucket_object(tmp_path, published):
    fx = _bucket(v2_from=1000, block=50000, lane_b=True)
    catalog = fx.pop('benchmarks/model-frontier.json')
    fx['data/benchmark-models.json'] = catalog
    if published is not None:
        fx['benchmarks/model-frontier.json'] = published
    els = run_js(tmp_path, "setPage('train')", "renderTrain()", fixtures=fx)
    assert 'Timestral-5M' in _html(els, 'pareto-rows')


def test_matrix_follows_newly_crowned_king_and_its_actual_training(tmp_path):
    fx = _bucket(v2_from=1000, block=50000, lane_b=True)
    row = fx['receipts/index.json']['rounds'][0]
    row.update(dethroned=True, chal_hotkey='new', post_round_king_hotkey='new')
    bench = fx[f"benchmarks/round-{row['round_id']}.json"]
    challenger = {**bench['entries'][0], 'role': 'challenger', 'miner_hotkey': 'new',
                  'trained_pointer': 'new-pointer', 'scores': {**bench['entries'][0]['scores'],
                                                             'gifteval_mase': .1234}}
    bench['entries'].append(challenger)
    fx['status/v2.json']['king']['pointer'] = 'new-pointer'
    fx[f"training/round-{row['round_id']}.json"] = {
        'legs': [{'role': 'king', 'trained_pointer': bench['entries'][0]['trained_pointer'],
                  'steps': 100, 'tokens_seen': 1000, 'channel_tokens': 1000, 'measured': True},
                 {'role': 'challenger', 'trained_pointer': 'new-pointer',
                  'steps': 200, 'tokens_seen': 2000, 'channel_tokens': 2000, 'measured': True}]}
    els = run_js(tmp_path, "setPage('train')", "renderTrain()", fixtures=fx)
    assert '0.1234' in _html(els, 'train-stats')
    assert '>2k<' in _html(els, 'train-stats')


# ── lane D kings on the Benchmarks tab (status/lane_d.json bench) ────────────

LD_HK, LD_PRIOR = "5LaneDKing" + "k" * 38, "5LaneDPrior" + "p" * 37
LD_REV = {"boom": "b" * 40, "gift": "g" * 40, "time": "t" * 40}


def _ld_bench(**scores):
    # lane-d-king-bench/1, the shape the validator publishes
    flat = {f"{s}_{m}": v for s, (c, a) in scores.items() for m, v in (("crps", c), ("mase", a))}
    return {"schema": "lane-d-king-bench/1", "as_of": "2026-12-02T19:52:54Z",
            "bench_method": "observed_mask/3", "complete": len(scores) == 4,
            "data_revisions": dict(LD_REV), "digest": "e" * 64, **flat}


def _lane_d_status(king_bench, prior_bench=None, house=False):
    king = {"digest": "e" * 64, "hotkey": None if house else LD_HK, "house": house,
            "since_boundary": 9_634_500, "tenure_blocks": 1800}
    if king_bench is not None:
        king["bench"] = king_bench
    prior = [{"digest": "0" * 64, "hotkey": LD_PRIOR, "reveal_ts": 1, "bench": prior_bench}] if prior_bench else []
    return {"block": 9_636_300, "boundary": 9_636_300, "era": 2676, "lane": "open",
            "king": king, "prior_kings": prior, "house": {"digest": "h" * 64}, "queue": []}


def _train_render(tmp_path, lane_d, *calls):
    fx = _bucket(v2_from=1000, block=50000, lane_b=True)
    if lane_d is not None:
        fx["status/lane_d.json"] = lane_d
    bench = next(v for k, v in fx.items() if k.startswith("benchmarks/round-"))
    return run_js(tmp_path, f"_bench[{json.dumps(bench['round_id'])}]={json.dumps(bench)}",
                  "setPage('train')", *calls, fixtures=fx)


PARTIAL = _ld_bench(gifteval=(0.4824, 0.7006), boom=(0.3691, 0.6142), time=(0.5237, 0.6742))
FULL = _ld_bench(gifteval=(0.5198, 0.7486), boom=(0.3815, 0.6457), time=(0.5, 0.6), fev=(0.6081, 0.7539))


def test_lane_d_kings_join_the_pareto_rows_tiles_and_checkpoints(tmp_path):
    els = _train_render(tmp_path, _lane_d_status(PARTIAL, FULL), "renderTrain()")
    rows, stats, table = _html(els, "pareto-rows"), _html(els, "train-stats"), _html(els, "train-rows")
    # size axis: the lane D contract preset's total parameter count (1.23B)
    assert "Model training king" in rows and "1.23B" in rows and "0.7006" in rows and "0.4824" in rows
    assert "partial (3/4 suites)" in rows and "Model training prior king" in rows and "0.7486" in rows
    assert "Timestral-5M" in rows                    # lane A references still render
    assert 'data-metric="gifteval_crps">0.4700' in stats    # the lane A king's row is unchanged
    ld = stats.split('data-ld-metric="gifteval_crps">', 1)[1].split("</td>", 1)[0]
    assert ld.startswith("0.4824")
    fev = stats.split('data-ld-metric="fev_crps">', 1)[1].split("</td>", 1)[0]
    assert "pending" in fev and "0.6081" not in fev          # the current king's FEV is not swept
    assert "Synthetic data MASE" in stats and "Model training CRPS" in stats and "partial (3/4 suites)" in stats
    assert "model training king" in table and "model training prior king" in table and "cascade-moe-v2-120m" in table
    assert "pending" in table
    for html in (rows, stats, table):
        assert "undefined" not in html and "NaN" not in html
    assert "model training king" in _html(els, "pareto-status")


def test_missing_lane_d_suite_is_pending_not_plotted(tmp_path):
    els = _train_render(tmp_path, _lane_d_status(PARTIAL), "_paretoBenchmark='fev'; renderTrain()",
                        "if(modelPoints(trainRows().rows).laned.length) throw Error('plotted a suite never swept')")
    rows = _html(els, "pareto-rows")
    assert "Model training king" in rows and "FEV pending" in rows
    assert "model training FEV pending" in _html(els, "pareto-status")


@pytest.mark.parametrize("lane_d", [None, _lane_d_status(None), _lane_d_status(PARTIAL, house=True),
                                    _lane_d_status({"gifteval_crps": "0.1", "gifteval_mase": None}), "garbage"])
def test_lane_a_renders_unchanged_without_a_lane_d_bench(tmp_path, lane_d):
    els = _train_render(tmp_path, lane_d, "renderTrain()")
    rows, stats, table = _html(els, "pareto-rows"), _html(els, "train-stats"), _html(els, "train-rows")
    assert "Timestral-5M" in rows and 'data-metric="gifteval_crps">0.4700' in stats
    assert 'scope="row">MASE' in stats and "king" in table
    for html in (rows, stats, table):
        assert "Model training" not in html and "model training" not in html and "data-ld-metric" not in html


def test_lane_d_points_never_join_the_lane_a_trajectory(tmp_path):
    run_js(tmp_path, """
      _paretoAxes='mase-crps';
      var points=[{id:'1',label:'king',kind:'current',x:.8,y:.5,order:0},
                  {id:'2',label:'Lane D king',kind:'laned',x:.7,y:.4,order:1}];
      var html=paretoChartSVG(points,1000,420);
      if(html.includes('class="king-trajectory"')) throw Error('bridged lane A to lane D');
      if(!html.includes('class="laned-point"')||!html.includes('>Lane D king<')) throw Error('lane D marker or label missing');
    """)
