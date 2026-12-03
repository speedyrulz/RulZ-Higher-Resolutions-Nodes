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
