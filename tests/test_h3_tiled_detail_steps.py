"""CPU tests for the H3 Tiled Detail Steps node. No ComfyUI needed.

Run from the repo root:  python -m pytest -q --rootdir=tests tests
(The repo root has an __init__.py for ComfyUI, so pytest without --rootdir=tests tries to import
it as a package and every test errors at setup.)

Set H3_TEST_DIR to load the node from another folder (used to run the tests against old code).
"""
import importlib.util
import json
import os
import sys

sys.dont_write_bytecode = True

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.environ.get("H3_TEST_DIR") or REPO


def _load(name, path, **kwargs):
    spec = importlib.util.spec_from_file_location(name, path, **kwargs)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def h3():
    return _load("h3_node_under_test", os.path.join(FOLDER, "h3_tiled_detail_steps.py"))


class FakePatcher:
    def __init__(self, model_options=None):
        self.model_options = model_options if model_options is not None else {}

    def clone(self):
        return FakePatcher(dict(self.model_options))

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn


# 64 px tile = 4 cells, 32 px overlap = 2 cells
def make_wrapper(h3, previous=None, sigma_below=0.6, tile_px=64, overlap_px=32, active_mp=0.0):
    model = FakePatcher({"model_function_wrapper": previous} if previous else {})
    patched = h3.H3TiledDetailSteps().patch(model, sigma_below, tile_px, overlap_px, active_mp)[0]
    return patched.model_options["model_function_wrapper"]


class Recorder:
    def __init__(self, fn=lambda x: x * 2.0):
        self.fn = fn
        self.calls = []

    def __call__(self, x, t, **c):
        self.calls.append((x, t, c))
        return self.fn(x)


def call(wrapper, apply_model, x, sigma=0.3, c=None):
    t = torch.full((x.shape[0],), sigma)
    return wrapper(apply_model, {"input": x, "timestep": t, "c": c or {}, "cond_or_uncond": [0]})


def test_package_load():
    mod = _load("h3_pack_under_test", os.path.join(FOLDER, "__init__.py"))
    assert "H3TiledDetailSteps" in mod.NODE_CLASS_MAPPINGS
    assert "H3TiledDetailSteps" in mod.NODE_DISPLAY_NAME_MAPPINGS


def test_wrapper_chain(h3):
    seen = []

    # the earlier wrapper changes the input before the model and the output after it, so the
    # test fails unless the tiled model call really happens inside the earlier wrapper
    def previous(apply_model, args):
        seen.append(tuple(args["input"].shape))
        return apply_model(args["input"] + 1.0, args["timestep"], **args["c"]) * 3.0

    x = torch.randn(1, 3, 1, 14, 21)
    model = Recorder()
    out = call(make_wrapper(h3, previous=previous), model, x)
    assert seen == [tuple(x.shape)]
    ys, th = h3.tile_starts(14, 4, 2)
    xs, tw = h3.tile_starts(21, 4, 2)
    assert len(model.calls) == len(ys) * len(xs) > 1
    expected = [(x + 1.0)[..., y:y + th, xx:xx + tw] for y in ys for xx in xs]
    for (tile_x, _, _), want in zip(model.calls, expected):
        assert torch.equal(tile_x, want)
    assert torch.allclose(out, (x + 1.0) * 2.0 * 3.0, atol=1e-5)


def test_no_previous_wrapper(h3):
    x = torch.randn(1, 3, 1, 14, 21)
    model = Recorder()
    out = call(make_wrapper(h3), model, x)
    assert len(model.calls) > 1
    assert torch.allclose(out, x * 2.0, atol=1e-5)


@pytest.mark.parametrize("case", ["sigma", "megapixels", "single_tile"])
def test_pass_through(h3, case):
    x = torch.randn(1, 3, 1, 14, 21)
    kwargs, sigma = {}, 0.3
    if case == "sigma":
        sigma = 0.9
    elif case == "megapixels":
        kwargs["active_mp"] = 1.0  # canvas is 294 cells = 0.075 MP
    else:
        x = torch.randn(1, 3, 1, 4, 3)
    model = Recorder()
    out = call(make_wrapper(h3, **kwargs), model, x, sigma=sigma)
    assert len(model.calls) == 1
    assert model.calls[0][0] is x
    assert torch.equal(out, x * 2.0)


@pytest.mark.parametrize("length", list(range(1, 40)) + [255, 256, 257, 300, 513])
@pytest.mark.parametrize("tile,overlap", [(4, 2), (8, 2), (8, 4), (16, 6), (256, 64)])
def test_tile_starts(h3, length, tile, overlap):
    starts, size = h3.tile_starts(length, tile, overlap)
    assert size == min(length, tile)
    assert starts[0] == 0
    assert starts[-1] + size == length
    covered = set()
    for s in starts:
        covered.update(range(s, s + size))
    assert covered == set(range(length))
    if len(starts) > 1:
        for a, b in zip(starts, starts[1:]):
            assert a + size - b >= overlap
    if length % 2 == 0:
        assert all(s % 2 == 0 for s in starts)


def test_blend_exact_and_tiles_are_slices(h3):
    x = torch.randn(2, 4, 1, 14, 21)
    model = Recorder()
    out = call(make_wrapper(h3), model, x)
    ys, th = h3.tile_starts(14, 4, 2)
    xs, tw = h3.tile_starts(21, 4, 2)
    assert len(ys) > 1 and len(xs) > 1
    assert len(model.calls) == len(ys) * len(xs)
    expected = [x[..., y:y + th, xx:xx + tw] for y in ys for xx in xs]
    for (tile_x, _, _), want in zip(model.calls, expected):
        assert torch.equal(tile_x, want)
    assert torch.allclose(out, x * 2.0, atol=1e-5)


def test_conditioning_crop(h3):
    x = torch.randn(1, 3, 1, 14, 21)
    spatial = torch.randn(1, 2, 1, 14, 21)
    text = torch.randn(1, 14, 21)  # coincides with the canvas size but is not latent-shaped
    model = Recorder()
    call(make_wrapper(h3), model, x, c={"concat": spatial, "text": text})
    ys, th = h3.tile_starts(14, 4, 2)
    xs, tw = h3.tile_starts(21, 4, 2)
    i = 0
    for y in ys:
        for xx in xs:
            c = model.calls[i][2]
            assert torch.equal(c["concat"], spatial[..., y:y + th, xx:xx + tw])
            assert c["text"] is text
            i += 1


WORKFLOWS = sorted(f for f in os.listdir(os.path.join(REPO, "example_workflows")) if f.endswith(".json"))


@pytest.mark.parametrize("name", WORKFLOWS)
def test_example_workflow(name):
    with open(os.path.join(REPO, "example_workflows", name), encoding="utf-8") as f:
        wf = json.load(f)
    nodes = list(wf["nodes"])
    for sg in (wf.get("definitions") or {}).get("subgraphs", []):
        nodes += sg.get("nodes", [])
    h3_nodes = [n for n in nodes if n["type"] == "H3TiledDetailSteps"]
    assert h3_nodes
    assert all("widgets_values_named" in n for n in h3_nodes)
    # the frontend saves each node's settings twice; the two copies must agree
    for n in nodes:
        if "widgets_values_named" in n:
            assert list(n["widgets_values_named"].values()) == n["widgets_values"], (name, n["id"])


def test_minimax_payload(h3):
    x = torch.randn(1, 3, 1, 14, 21)
    payload = {"layout": object(), "seed": 1}
    layout = payload["layout"]
    model = Recorder()
    call(make_wrapper(h3), model, x, c={"minimax_payload": payload})
    assert len(model.calls) > 1
    for _, _, c in model.calls:
        assert c["minimax_payload"]["layout"] is None
        assert c["minimax_payload"]["seed"] == 1
    assert payload["layout"] is layout and payload["seed"] == 1


SCHEDULE = [1.0, 0.968, 0.888, 0.750, 0.534, 0.233, 0.0]


class FakeBar:
    instances = []

    def __init__(self, total, node_id=None):
        self.total = total
        self.updates = []
        self.fail_at = FakeBar.fail_at
        FakeBar.instances.append(self)

    def update_absolute(self, value, total=None, preview=None):
        if self.fail_at is not None and len(self.updates) + 1 >= self.fail_at:
            raise RuntimeError("interrupted")
        self.updates.append((value, total if total is not None else self.total, preview))


FakeBar.fail_at = None


@pytest.fixture
def fake_comfy(monkeypatch):
    import types
    FakeBar.instances = []
    FakeBar.fail_at = None
    comfy = types.ModuleType("comfy")
    utils = types.ModuleType("comfy.utils")
    utils.ProgressBar = FakeBar
    comfy.utils = utils
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    return FakeBar


def sched_c():
    return {"transformer_options": {"sample_sigmas": torch.tensor(SCHEDULE)}}


def n_tiles_for(h3, h=14, w=21):
    return len(h3.tile_starts(h, 4, 2)[0]) * len(h3.tile_starts(w, 4, 2)[0])


def test_progress_per_tile(h3, fake_comfy):
    x = torch.randn(1, 3, 1, 14, 21)
    n = n_tiles_for(h3)
    call(make_wrapper(h3), Recorder(), x, sigma=0.534, c=sched_c())
    assert len(fake_comfy.instances) == 1
    updates = fake_comfy.instances[0].updates
    assert len(updates) == n
    fractions = [v / t for v, t, _ in updates]
    assert fractions == sorted(fractions) and len(set(fractions)) == n
    assert fractions[0] > 4 / 6
    assert fractions[-1] == pytest.approx(5 / 6)
    # sigma 0.534 is step 4 of 6, so tile i reports exactly 4 * n + i out of 6 * n
    assert [(v, t) for v, t, _ in updates] == [(4 * n + i, 6 * n) for i in range(1, n + 1)]
    assert all(p is None for _, _, p in updates)


def test_progress_repeat_runs_and_cancel(h3, fake_comfy):
    x = torch.randn(1, 3, 1, 14, 21)
    n = n_tiles_for(h3)
    wrapper = make_wrapper(h3)
    for _ in range(2):
        call(wrapper, Recorder(), x, sigma=0.233, c=sched_c())
    first, second = (b.updates for b in fake_comfy.instances)
    assert first == second
    assert len(second) == n
    assert second[0][0] == 5 * n + 1 and second[-1][0] == 6 * n
    # Cancel: the exception from update_absolute stops the tile loop
    fake_comfy.fail_at = 2
    model = Recorder()
    with pytest.raises(RuntimeError, match="interrupted"):
        call(wrapper, model, x, sigma=0.233, c=sched_c())
    assert len(model.calls) == 2


@pytest.mark.parametrize("case", ["no_sigmas", "no_comfy"])
def test_progress_unavailable(h3, monkeypatch, case):
    x = torch.randn(1, 3, 1, 14, 21)
    c = {} if case == "no_sigmas" else sched_c()
    if case == "no_comfy":
        monkeypatch.setitem(sys.modules, "comfy", None)
        monkeypatch.setitem(sys.modules, "comfy.utils", None)
    model = Recorder()
    out = call(make_wrapper(h3), model, x, sigma=0.534, c=c)
    assert len(model.calls) == n_tiles_for(h3)
    assert torch.allclose(out, x * 2.0, atol=1e-5)


def test_no_progress_when_untiled(h3, fake_comfy):
    x = torch.randn(1, 3, 1, 14, 21)
    model = Recorder()
    call(make_wrapper(h3), model, x, sigma=0.9, c=sched_c())
    assert len(model.calls) == 1
    assert fake_comfy.instances == []


def test_tile_log_lines(h3, caplog):
    x = torch.randn(1, 3, 1, 14, 21)
    n = n_tiles_for(h3)
    with caplog.at_level("INFO"):
        call(make_wrapper(h3), Recorder(), x, sigma=0.534)
    messages = [r.getMessage() for r in caplog.records]
    assert sum(m.startswith("H3 tiled step at sigma 0.534:") for m in messages) == 1
    tile_lines = [m for m in messages if m.startswith("H3 tile ")]
    assert len(tile_lines) == n
    assert tile_lines[0].startswith("H3 tile 1/%d at sigma 0.534: " % n)
    assert " left in this step" in tile_lines[0]
    assert tile_lines[-1].startswith("H3 tile %d/%d at sigma 0.534: " % (n, n))
    assert "left" not in tile_lines[-1]


def test_format_duration(h3):
    assert h3.format_duration(0) == "0 s"
    assert h3.format_duration(59.4) == "59 s"
    assert h3.format_duration(166) == "2 min 46 s"
    assert h3.format_duration(120) == "2 min 0 s"
