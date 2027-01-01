"""2026-12-29 real-model dry run: ``_retro_half`` reassigned its ``cap`` argument
(the generator max_channels, 32) to ``disguise_retro_max_attempts`` (3), so the
retro pinned max_channels = 3, the eval host never matched the public cut and
answered ``aug_no_cut`` until the retro ended in the status quo. The fake hosts
ignore max_channels, so guard the source: nothing in ``_retro_half`` may rebind
``cap``, and ``retro_pin`` must receive the argument unchanged."""
import ast
import inspect
import textwrap

from cascade.validator import lane_d_inputs


def _retro_half_tree():
    src = textwrap.dedent(inspect.getsource(lane_d_inputs.LaneDInputsSource._retro_half))
    return ast.parse(src).body[0]


def test_retro_half_never_rebinds_cap():
    fn = _retro_half_tree()
    assert "cap" in [a.arg for a in fn.args.kwonlyargs]
    rebinds = [n.lineno for n in ast.walk(fn)
               if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr))
               for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
               if isinstance(t, ast.Name) and t.id == "cap"]
    assert rebinds == [], f"_retro_half rebinds its max_channels arg `cap` at {rebinds}"


def test_retro_pin_gets_the_max_channels_argument():
    fn = _retro_half_tree()
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", None) == "retro_pin"]
    assert calls, "_retro_half no longer calls retro_pin"
    for c in calls:
        kw = {k.arg: k.value for k in c.keywords}
        assert isinstance(kw.get("cap"), ast.Name) and kw["cap"].id == "cap"
