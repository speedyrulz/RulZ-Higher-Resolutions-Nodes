"""CPU tests for the H3 Tiled Detail Steps node. No ComfyUI needed.

Run from the repo root:  python -m pytest -q --rootdir=tests tests
(The repo root has an __init__.py for ComfyUI, so pytest without --rootdir=tests tries to import
it as a package and every test errors at setup.)

Set H3_TEST_DIR to load the node from another folder (used to run the tests against old code).
"""
import importlib.util
import json
import logging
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
    assert sum(m.startswith("Tiled step at sigma 0.534:") for m in messages) == 1
    tile_lines = [m for m in messages if m.startswith("Tile ")]
    assert len(tile_lines) == n
    assert tile_lines[0].startswith("Tile 1/%d at sigma 0.534: " % n)
    assert " left in this step" in tile_lines[0]
    assert tile_lines[-1].startswith("Tile %d/%d at sigma 0.534: " % (n, n))
    assert "left" not in tile_lines[-1]


def test_format_duration(h3):
    assert h3.format_duration(0) == "0 s"
    assert h3.format_duration(59.4) == "59 s"
    assert h3.format_duration(166) == "2 min 46 s"
    assert h3.format_duration(120) == "2 min 0 s"


# ---- tile_positions / reference_images (F3, F5) ------------------------------------------------------------
# The real PackedLayout needs ComfyUI. This fake mirrors the parts the node relies on, copied from
# comfy/ldm/minimax/model.py (ComfyUI 0.46.0): _axis_from_sqrt_area, _frame_grid, and PackedLayout for
# [text | image references | target video]. It was also checked against the real classes in WSL (CPU only).
import math
import types


def _fake_axis(dim, patch, sqrt_area):
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def _fake_frame_grid(h, w):
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_fake_axis(h, 2, area), _fake_axis(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)


class FakePackedLayout:
    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None):
        assert audio_t == 0 and not keyframes
        segments, pos = [("text", text_len)], []
        g = torch.zeros(text_len, 3, dtype=torch.float64)
        g[:, 0] = torch.arange(text_len, dtype=torch.float64)
        pos.append(g)
        cursor = float(text_len) + float(len(refs or ()))
        cur = float(text_len)
        for blk in refs or ():
            frame = _fake_frame_grid(blk["latent_h"], blk["latent_w"])
            g = torch.empty(frame.shape[0], 3, dtype=torch.float64)
            g[:, 0] = cur
            g[:, 1:] = frame
            segments.append(("ref_img", frame.shape[0]))
            pos.append(g)
            cur += 1.0
        frame = _fake_frame_grid(latent_h, latent_w)
        g = torch.empty(latent_t, frame.shape[0], 3, dtype=torch.float64)
        g[:, :, 0] = cursor
        g[:, :, 1:] = frame[None]
        segments.append(("video", latent_t * frame.shape[0]))
        pos.append(g.reshape(-1, 3))
        self.position_ids = torch.cat(pos)
        self.signature = (text_len, latent_t, latent_h, latent_w, audio_t)
        self.segments, off = [], 0
        for kind, n in segments:
            self.segments.append((off, off + n, kind))
            off += n
        self.seq_len = off


@pytest.fixture
def fake_minimax(monkeypatch):
    pkg = types.ModuleType("comfy")
    mod = types.ModuleType("comfy.ldm.minimax.model")
    mod.PackedLayout = FakePackedLayout
    for name, m in (("comfy", pkg), ("comfy.ldm", types.ModuleType("comfy.ldm")),
                    ("comfy.ldm.minimax", types.ModuleType("comfy.ldm.minimax")),
                    ("comfy.ldm.minimax.model", mod)):
        monkeypatch.setitem(sys.modules, name, m)
    return mod


TEXT_LEN = 5


def make_payload(refs=(), layout="default"):
    refs = list(refs)
    payload = {"seed": 1, "refs": refs, "cond_video_latents": [r["latent"] for r in refs], "cond_audio_latents": []}
    payload["layout"] = None if layout is None else object()
    return payload


def image_ref(h, w):
    return {"kind": "image", "latent_h": h, "latent_w": w, "latent": torch.randn(1, 24, 1, h, w)}


def run_tiles(h3, x, payload, **opts):
    """Run the node with the options; return the per-tile kwargs of every model call."""
    model = FakePatcher({})
    patched = h3.H3TiledDetailSteps().patch(model, 0.6, 64, 32, 0.0, **opts)[0]
    wrapper = patched.model_options["model_function_wrapper"]
    rec = Recorder()
    c = {"c_crossattn": torch.randn(1, TEXT_LEN, 8), "minimax_payload": payload}
    call(wrapper, rec, x, c=c)
    return [cc for _, _, cc in rec.calls], rec


def check_window(got, full_h, full_w, y0, x0, th, tw):
    """Even starts: bit-equal to the full canvas grid cropped to the window. Odd starts: the same formula at half-patch offsets."""
    hp, wp = (full_h + 1) // 2 * 2, (full_w + 1) // 2 * 2
    want = true_window(full_h, full_w, y0, x0, th, tw)
    if y0 % 2 == 0 and x0 % 2 == 0:
        full = _fake_frame_grid(hp, wp).reshape(hp // 2, wp // 2, 2)
        want = full[y0 // 2:y0 // 2 + th // 2, x0 // 2:x0 // 2 + tw // 2].reshape(-1, 2)
        assert torch.equal(got, want)
    else:
        assert torch.allclose(got, want, rtol=0, atol=1e-12)


def true_window(full_h, full_w, y0, x0, th, tw):
    hp, wp = (full_h + 1) // 2 * 2, (full_w + 1) // 2 * 2
    area = math.sqrt(hp * wp)
    # reference value: the real full-canvas grid; odd starts sit half a patch in
    ys = (torch.arange(th // 2, dtype=torch.float64) + y0 / 2.0) * (2.0 / area) + (1.0 - hp / area) / 2.0
    xs = (torch.arange(tw // 2, dtype=torch.float64) + x0 / 2.0) * (2.0 / area) + (1.0 - wp / area) / 2.0
    hh, ww = torch.meshgrid(ys * 32.0, xs * 32.0, indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)


def test_defaults_unchanged(h3, fake_minimax):
    x = torch.randn(1, 3, 1, 14, 21)
    ref = image_ref(14, 21)
    payload = make_payload([ref])
    kwargs, _ = run_tiles(h3, x, payload)
    assert len(kwargs) > 1
    for c in kwargs:
        assert c["minimax_payload"]["layout"] is None
        assert c["minimax_payload"]["refs"][0] is ref
        assert c["minimax_payload"]["cond_video_latents"][0] is ref["latent"]
    # explicit defaults behave the same
    kwargs2, _ = run_tiles(h3, x, payload, tile_positions="tile", reference_images="whole")
    assert all(c["minimax_payload"]["layout"] is None for c in kwargs2)


def test_input_types_optional_after_active_above_mp(h3):
    inputs = h3.H3TiledDetailSteps.INPUT_TYPES()
    assert list(inputs["optional"]) == ["active_above_mp", "tile_positions", "reference_images", "tile_gpus"]
    assert inputs["optional"]["tile_positions"][1]["default"] == "tile"
    assert inputs["optional"]["reference_images"][1]["default"] == "whole"
    assert inputs["optional"]["tile_gpus"][0] == ["1", "all"]
    assert inputs["optional"]["tile_gpus"][1]["default"] == "1"


@pytest.mark.parametrize("hw", [(14, 21), (16, 16), (15, 10)])
def test_full_canvas_positions(h3, fake_minimax, hw):
    full_h, full_w = hw
    x = torch.randn(1, 3, 1, full_h, full_w)
    payload = make_payload([image_ref(6, 8)])
    kwargs, rec = run_tiles(h3, x, payload, tile_positions="full canvas")
    ys, th = h3.tile_starts(full_h, 4, 2)
    xs, tw = h3.tile_starts(full_w, 4, 2)
    tiles = [(y, xx) for y in ys for xx in xs]
    assert len(kwargs) == len(tiles) > 1
    assert any(xx % 2 for _, xx in tiles) or any(y % 2 for y, _ in tiles) or hw == (16, 16)
    for (y0, x0), c, (tx, _, _) in zip(tiles, kwargs, rec.calls):
        layout = c["minimax_payload"]["layout"]
        plain = FakePackedLayout(TEXT_LEN, 1, th, tw, 0, refs=payload["refs"])
        # the model accepts the layout: signature equals what _forward computes for the padded tile
        assert layout.signature == (TEXT_LEN, 1, (tx.shape[3] + 1) // 2 * 2, (tx.shape[4] + 1) // 2 * 2, 0)
        a, b, kind = layout.segments[-1]
        assert kind == "video"
        check_window(layout.position_ids[a:b, 1:3], full_h, full_w, y0, x0, th, tw)
        assert torch.equal(layout.position_ids[a:b, 0], plain.position_ids[a:b, 0])
        # text and reference rows keep their positions
        assert torch.equal(layout.position_ids[:a], plain.position_ids[:a])
    # the caller's payload keeps its layout object
    assert payload["layout"] is not None and not isinstance(payload["layout"], FakePackedLayout)


def test_full_canvas_odd_tile_logged(h3, fake_minimax, caplog):
    x = torch.randn(1, 3, 1, 14, 21)  # 21 cells: the last tile starts at an odd cell
    with caplog.at_level("INFO"):
        run_tiles(h3, x, make_payload(), tile_positions="full canvas")
    assert sum("odd latent cell" in r.getMessage() for r in caplog.records) == 1


def test_reference_crop(h3, fake_minimax, caplog):
    x = torch.randn(1, 3, 1, 16, 24)
    match = image_ref(16, 24)             # same size as the canvas
    small = image_ref(8, 12)              # half size, same aspect
    wide = image_ref(10, 40)              # different aspect: stays whole
    video = {"kind": "video", "latent_h": 16, "latent_w": 24, "latent_t": 1, "ref_audio_t": 0, "latent": torch.randn(1, 24, 1, 16, 24)}
    refs = [match, small, wide, video]
    payload = make_payload(refs)
    before = (list(payload["refs"]), list(payload["cond_video_latents"]), [dict(r) for r in refs])
    with caplog.at_level("INFO"):
        kwargs, rec = run_tiles(h3, x, payload, reference_images="crop to tile")
    ys, th = h3.tile_starts(16, 4, 2)
    xs, tw = h3.tile_starts(24, 4, 2)
    tiles = [(y, xx) for y in ys for xx in xs]
    for (y0, x0), c in zip(tiles, kwargs):
        p = c["minimax_payload"]
        r_match, r_small, r_wide, r_video = p["refs"]
        # same size as the canvas: the window itself
        assert (r_match["latent_h"], r_match["latent_w"]) == (th, tw)
        assert torch.equal(r_match["latent"], match["latent"][..., y0:y0 + th, x0:x0 + tw])
        # half size: window scaled by 0.5 and rounded to even cells, at least 2 per side
        sy0, sy1 = int(round(y0 * 0.25)) * 2, int(round((y0 + th) * 0.25)) * 2
        sy1 = 8 if y0 + th >= 16 else sy1
        sx1 = 12 if x0 + tw >= 24 else int(round((x0 + tw) * 0.25)) * 2
        sx0 = int(round(x0 * 0.25)) * 2
        assert r_small["latent_h"] == max(2, sy1 - sy0) and r_small["latent_w"] == max(2, sx1 - sx0)
        assert r_small["latent_h"] % 2 == 0 and r_small["latent_w"] % 2 == 0
        assert r_small["latent"].shape[-2:] == (r_small["latent_h"], r_small["latent_w"])
        assert torch.equal(r_small["latent"], small["latent"][..., sy0:sy0 + r_small["latent_h"], sx0:sx0 + r_small["latent_w"]])
        # mismatched aspect and the video block stay whole (same objects)
        assert r_wide is wide and r_video is video
        # cond_video_latents follow the refs in order
        assert len(p["cond_video_latents"]) == 4
        for blk, z in zip(p["refs"], p["cond_video_latents"]):
            assert z.shape[-2:] == (blk["latent_h"], blk["latent_w"])
        assert p["cond_video_latents"][2] is wide["latent"] and p["cond_video_latents"][3] is video["latent"]
        # the layout the node would otherwise rebuild matches the cropped refs
        layout = p["layout"]
        assert layout.signature[2:4] == (th, tw)
        ref_rows = [b - a for a, b, k in layout.segments if k == "ref_img"]
        assert ref_rows[0] == (th // 2) * (tw // 2)
    # caller's payload, blocks and latents are untouched
    assert payload["refs"] == before[0] and all(a is b for a, b in zip(payload["refs"], before[0]))
    assert all(a is b for a, b in zip(payload["cond_video_latents"], before[1]))
    for r, saved in zip(refs, before[2]):
        assert r == saved or all(r[k] is saved[k] for k in r)
    messages = [r.getMessage() for r in caplog.records]
    assert sum("reference 3 stays whole" in m for m in messages) == 1
    assert sum("reference 4 stays whole" in m for m in messages) == 1


def test_reference_crop_min_two_cells(h3, fake_minimax):
    x = torch.randn(1, 3, 1, 14, 14)
    ref = image_ref(6, 6)  # 6 / 14 of a 4-cell tile is under 2 cells: at least 2 are kept
    kwargs, _ = run_tiles(h3, x, make_payload([ref]), reference_images="crop to tile")
    assert len(kwargs) > 1
    for c in kwargs:
        blk = c["minimax_payload"]["refs"][0]
        assert blk["latent_h"] >= 2 and blk["latent_w"] >= 2
        assert blk["latent_h"] % 2 == 0 and blk["latent_w"] % 2 == 0
        assert blk["latent"].shape[-2:] == (blk["latent_h"], blk["latent_w"])


def test_full_canvas_and_crop_together(h3, fake_minimax):
    x = torch.randn(1, 3, 1, 14, 21)
    ref = image_ref(8, 12)  # 12 / 8 = 1.5 vs 21 / 14 = 1.5
    payload = make_payload([ref])
    kwargs, _ = run_tiles(h3, x, payload, tile_positions="full canvas", reference_images="crop to tile")
    ys, th = h3.tile_starts(14, 4, 2)
    xs, tw = h3.tile_starts(21, 4, 2)
    tiles = [(y, xx) for y in ys for xx in xs]
    full_ref_grid = _fake_frame_grid(8, 12).reshape(4, 6, 2)
    for (y0, x0), c in zip(tiles, kwargs):
        p = c["minimax_payload"]
        blk = p["refs"][0]
        layout = p["layout"]
        ra, rb, _ = layout.segments[1]
        assert rb - ra == (blk["latent_h"] // 2) * (blk["latent_w"] // 2)
        scale_y, scale_x = 8 / 14, 12 / 21
        ry0 = min(max(int(round(y0 * scale_y / 2.0)) * 2, 0), 6)
        rx0 = min(max(int(round(x0 * scale_x / 2.0)) * 2, 0), 10)
        want = full_ref_grid[ry0 // 2:ry0 // 2 + blk["latent_h"] // 2, rx0 // 2:rx0 // 2 + blk["latent_w"] // 2].reshape(-1, 2)
        assert torch.equal(layout.position_ids[ra:rb, 1:3], want)
        a, b, _ = layout.segments[-1]
        check_window(layout.position_ids[a:b, 1:3], 14, 21, y0, x0, th, tw)
    assert payload["refs"][0] is ref


@pytest.mark.parametrize("opts", [{"tile_positions": "full canvas"}, {"reference_images": "crop to tile"}])
def test_missing_comfy_module_falls_back(h3, monkeypatch, caplog, opts):
    monkeypatch.setitem(sys.modules, "comfy", None)
    monkeypatch.setitem(sys.modules, "comfy.ldm.minimax.model", None)
    x = torch.randn(1, 3, 1, 14, 21)
    ref = image_ref(14, 21)
    payload = make_payload([ref])
    with caplog.at_level("INFO"):
        kwargs, rec = run_tiles(h3, x, payload, **opts)
    assert len(kwargs) == n_tiles_for(h3)
    for c in kwargs:
        assert c["minimax_payload"]["layout"] is None
        assert c["minimax_payload"]["refs"][0] is ref
    warnings = [r for r in caplog.records if r.levelname == "WARNING" and "not available" in r.getMessage()]
    assert len(warnings) == 1
    out = call(make_wrapper(h3), Recorder(), x)
    assert torch.allclose(out, x * 2.0, atol=1e-5)


# ---- packed audio+video latents (p-h3-image) ----

AUDIO_T = 6


def make_packed(h3, B=1, H=14, W=21, T=1, audio_t=AUDIO_T, seed=0):
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(B, 3, T, H, W, generator=g)
    audio = torch.randn(B, 2, 2, audio_t, generator=g)
    shapes = [video.shape, audio.shape]
    return h3.pack_streams([video, audio]), shapes, video, audio


class PackedRecorder:
    """Fake apply_model on a packed tensor; position independent unless `audio_fn` is given."""

    def __init__(self, fn=lambda x: x * 0.5 + 1.0):
        self.fn = fn
        self.calls = []

    def __call__(self, x, t, **c):
        self.calls.append((x, t, c))
        return self.fn(x)


def test_pack_unpack_round_trip(h3):
    for B in (1, 2):
        x, shapes, video, audio = make_packed(h3, B=B)
        assert x.shape == (B, 1, video[0].numel() + audio[0].numel())
        parts = h3.unpack_streams(x, shapes)
        assert torch.equal(parts[0], video) and torch.equal(parts[1], audio)
        assert torch.equal(h3.pack_streams(parts), x)
    # the tensor's own batch wins over the batch in the shapes
    x, shapes, video, audio = make_packed(h3, B=2)
    odd_shapes = [torch.Size([1] + list(s)[1:]) for s in shapes]
    parts = h3.unpack_streams(x, odd_shapes)
    assert parts[0].shape == video.shape and parts[1].shape == audio.shape


@pytest.mark.parametrize("hw", [(14, 21), (16, 16), (15, 10), (7, 30)])
@pytest.mark.parametrize("B", [1, 2])
def test_packed_tiled_equals_untiled(h3, hw, B):
    x, shapes, _, _ = make_packed(h3, B=B, H=hw[0], W=hw[1])
    model = PackedRecorder()
    out = call(make_wrapper(h3), model, x, c={"latent_shapes": shapes})
    assert len(model.calls) > 1
    assert out.shape == x.shape
    assert torch.allclose(out, x * 0.5 + 1.0, atol=1e-5)


def test_packed_tile_calls(h3):
    x, shapes, video, audio = make_packed(h3, B=2)
    orig_shapes = list(shapes)
    orig_entries = list(shapes)
    mask = torch.rand(2, 1, 1, 14, 21)
    text = torch.randn(2, 5, 4)
    other = torch.randn(2, 1, 1, 14, 20)
    c = {"latent_shapes": shapes, "denoise_mask": mask, "c_crossattn": text, "other": other,
         "minimax_payload": {"seed": 1, "layout": "full"}}
    model = PackedRecorder()
    call(make_wrapper(h3), model, x, c=c)
    ys, th = h3.tile_starts(14, 4, 2)
    xs, tw = h3.tile_starts(21, 4, 2)
    positions = [(y, xx) for y in ys for xx in xs]
    assert len(model.calls) == len(positions) > 1
    for (y0, x0), (tx, _, tc) in zip(positions, model.calls):
        ts = tc["latent_shapes"]
        assert isinstance(ts, list) and all(isinstance(s, torch.Size) for s in ts)
        assert ts[0] == torch.Size([2, 3, 1, th, tw]) and ts[1] == audio.shape
        parts = h3.unpack_streams(tx, ts)
        assert torch.equal(parts[0], video[..., y0:y0 + th, x0:x0 + tw])
        assert torch.equal(parts[1], audio)
        # video denoise mask of the canvas size is cropped; non-canvas conds are not
        assert torch.equal(tc["denoise_mask"], mask[..., y0:y0 + th, x0:x0 + tw])
        assert tc["c_crossattn"] is text and tc["other"] is other
        assert tc["minimax_payload"]["layout"] is None
    # the caller's list and entries are untouched
    assert c["latent_shapes"] is shapes and shapes == orig_shapes
    assert all(a is b for a, b in zip(shapes, orig_entries))
    assert shapes[0] == video.shape and shapes[1] == audio.shape
    assert c["minimax_payload"]["layout"] == "full"


def test_packed_audio_is_mean_over_tiles(h3):
    x, shapes, video, audio = make_packed(h3)
    counter = {"n": 0}

    def fake(tx, t, **tc):
        counter["n"] += 1
        parts = h3.unpack_streams(tx, tc["latent_shapes"])
        return h3.pack_streams([parts[0] * 2.0, torch.full_like(parts[1], float(counter["n"]))])

    out = call(make_wrapper(h3), fake, x, c={"latent_shapes": shapes})
    n = counter["n"]
    assert n > 1
    got_video, got_audio = h3.unpack_streams(out, shapes)
    assert torch.allclose(got_video, video * 2.0, atol=1e-5)
    assert torch.allclose(got_audio, torch.full_like(audio, (n + 1) / 2.0), atol=1e-5)


def _warnings(caplog):
    return [r for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.parametrize("case", ["frames", "keyframe", "sum", "no_shapes_3d", "one_shape_3d", "two_rows",
                                  "not_audio"])
def test_packed_pass_through_with_one_warning(h3, caplog, case):
    x, shapes, video, audio = make_packed(h3)
    c = {"latent_shapes": shapes}
    if case == "two_rows":
        # [B, 2, N] whose per-row counts add up: must not be unpacked
        x = torch.cat([x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]], dim=1)
        c["latent_shapes"] = [torch.Size([1, 3, 1, 7, 21]), torch.Size([1, 2, 2, AUDIO_T // 2])]
    elif case == "not_audio":
        # a second 5-D stream (another multi-stream model) is not p-h3-image's audio
        x = h3.pack_streams([video, video])
        c["latent_shapes"] = [video.shape, video.shape]
    elif case == "frames":
        x, shapes, _, _ = make_packed(h3, T=2)
        c = {"latent_shapes": shapes}
    elif case == "keyframe":
        c["minimax_payload"] = {"keyframes": [{"latent": torch.zeros(1)}]}
    elif case == "sum":
        c["latent_shapes"] = [torch.Size([1, 3, 1, 14, 20]), audio.shape]
    elif case == "no_shapes_3d":
        c = {}
    else:
        c = {"latent_shapes": [shapes[0]]}
    model = PackedRecorder()
    with caplog.at_level("INFO"):
        out = call(make_wrapper(h3), model, x, c=c)
    assert len(model.calls) == 1 and model.calls[0][0] is x
    assert model.calls[0][2].get("latent_shapes") is c.get("latent_shapes")
    assert torch.equal(out, x * 0.5 + 1.0)
    assert len(_warnings(caplog)) == 1


def test_packed_keyframe_without_latent_is_tiled(h3):
    x, shapes, _, _ = make_packed(h3)
    model = PackedRecorder()
    call(make_wrapper(h3), model, x, c={"latent_shapes": shapes,
                                        "minimax_payload": {"keyframes": [{"latent": None}]}})
    assert len(model.calls) > 1


@pytest.mark.parametrize("case", ["sigma", "megapixels", "single_tile"])
def test_packed_pass_through_untiled(h3, caplog, case):
    x, shapes, _, _ = make_packed(h3)
    kwargs, sigma = {}, 0.3
    if case == "sigma":
        sigma = 0.9
    elif case == "megapixels":
        kwargs["active_mp"] = 1.0
    else:
        x, shapes, _, _ = make_packed(h3, H=4, W=3)
    model = PackedRecorder()
    with caplog.at_level("INFO"):
        out = call(make_wrapper(h3, **kwargs), model, x, sigma=sigma, c={"latent_shapes": shapes})
    assert len(model.calls) == 1 and model.calls[0][0] is x
    assert model.calls[0][2]["latent_shapes"] is shapes
    assert torch.equal(out, x * 0.5 + 1.0)
    assert not _warnings(caplog)


@pytest.mark.parametrize("opts", [{"tile_positions": "full canvas"}, {"reference_images": "crop to tile"},
                                  {"tile_positions": "full canvas", "reference_images": "crop to tile"}])
def test_packed_options_fall_back_to_defaults(h3, caplog, opts):
    x, shapes, video, audio = make_packed(h3)
    payload = {"seed": 1, "layout": "full", "refs": [image_ref(14, 21)]}
    c = {"latent_shapes": shapes, "minimax_payload": payload, "c_crossattn": torch.randn(1, 5, 4)}
    patched = h3.H3TiledDetailSteps().patch(FakePatcher(), 0.6, 64, 32, 0.0, **opts)[0]
    wrapper = patched.model_options["model_function_wrapper"]
    ref_model = PackedRecorder()
    with caplog.at_level("INFO"):
        out = call(wrapper, ref_model, x, c=c)
    notes = [r for r in caplog.records if "not available for the audio+video model" in r.getMessage()]
    assert len(notes) == 1 and notes[0].levelname == "INFO"
    default_model = PackedRecorder()
    default = call(make_wrapper(h3), default_model, x, c=c)
    assert torch.equal(out, default)
    assert len(ref_model.calls) == len(default_model.calls)
    for (_, _, a), (_, _, b) in zip(ref_model.calls, default_model.calls):
        assert a["minimax_payload"]["layout"] is None and b["minimax_payload"]["layout"] is None
        assert a["minimax_payload"]["refs"] is payload["refs"]
        assert a["latent_shapes"] == b["latent_shapes"]


def test_packed_progress(h3, fake_comfy):
    x, shapes, _, _ = make_packed(h3)
    n = n_tiles_for(h3)
    c = sched_c()
    c["latent_shapes"] = shapes
    call(make_wrapper(h3), PackedRecorder(), x, sigma=0.534, c=c)
    assert len(fake_comfy.instances) == 1
    updates = fake_comfy.instances[0].updates
    assert [(v, t) for v, t, _ in updates] == [(4 * n + i, 6 * n) for i in range(1, n + 1)]


def test_packed_tile_log_lines(h3, caplog):
    x, shapes, _, _ = make_packed(h3)
    n = n_tiles_for(h3)
    with caplog.at_level("INFO"):
        call(make_wrapper(h3), PackedRecorder(), x, sigma=0.534, c={"latent_shapes": shapes})
    messages = [r.getMessage() for r in caplog.records]
    assert sum(m.startswith("Tiled step at sigma 0.534:") for m in messages) == 1
    assert sum(m.startswith("Tile ") for m in messages) == n


def test_three_d_without_shapes_passes_through(h3, caplog):
    x = torch.randn(1, 1, 50)
    model = Recorder()
    with caplog.at_level("INFO"):
        out = call(make_wrapper(h3), model, x)
    assert len(model.calls) == 1 and model.calls[0][0] is x
    assert torch.equal(out, x * 2.0)
    assert len(_warnings(caplog)) == 1


# ---- H3 Latent Add Audio (p-h3-image stage 2) ----

class MiniMaxH3AV:
    """Stand-in with ComfyUI's class name; fix_empty_latent mirrors comfy.latent_formats.MiniMaxH3AV."""

    def __init__(self):
        self.calls = 0

    def fix_empty_latent(self, latent):
        self.calls += 1
        frames_per_token = (1, 4, 4, 4, 4)
        frame_count = sum(frames_per_token[i % 5] for i in range(latent.shape[2]))
        audio = latent.new_zeros((latent.shape[0], 32, 2, round(frame_count * 5.0 / 3.0)))
        return ("nested", latent[:, :24].clone(), audio)


class OtherFormat:
    def fix_empty_latent(self, latent):
        raise AssertionError("must not be called")


class FormatModel:
    def __init__(self, fmt):
        self.fmt = fmt

    def get_model_object(self, name):
        assert name == "latent_format"
        return self.fmt


def test_add_audio_for_av_model(h3):
    fmt = MiniMaxH3AV()
    lat = torch.randn(1, 24, 1, 6, 8)
    mask = torch.ones(1, 6, 8)
    (out,) = h3.H3LatentAddAudio().add(FormatModel(fmt), {"samples": lat, "noise_mask": mask, "batch_index": [0]})
    assert fmt.calls == 1
    kind, video, audio = out["samples"]
    assert kind == "nested" and torch.equal(video, lat) and audio.shape == (1, 32, 2, 2)
    assert out["noise_mask"] is mask and out["batch_index"] == [0]


def test_add_audio_passes_through(h3):
    lat = torch.randn(1, 24, 1, 6, 8)
    node = h3.H3LatentAddAudio()
    samples = {"samples": lat}
    # another model (H3 Image): unchanged, same dict
    assert node.add(FormatModel(OtherFormat()), samples)[0] is samples
    # already nested, 4-D, or too few channels: unchanged
    fmt = MiniMaxH3AV()
    nested = types.SimpleNamespace(is_nested=True, ndim=5)
    assert node.add(FormatModel(fmt), {"samples": nested})[0]["samples"] is nested
    assert node.add(FormatModel(fmt), {"samples": torch.randn(1, 24, 6, 8)})[0]["samples"].ndim == 4
    assert node.add(FormatModel(fmt), {"samples": torch.randn(1, 16, 1, 6, 8)})[0]["samples"].shape[1] == 16
    assert fmt.calls == 0


def test_add_audio_node_registered(h3):
    assert h3.NODE_CLASS_MAPPINGS["H3LatentAddAudio"] is h3.H3LatentAddAudio
    assert "H3LatentAddAudio" in h3.NODE_DISPLAY_NAME_MAPPINGS


# ---- model detection and Qwen-Image-2.1 ----

class QwenImage21:
    """Stand-in with ComfyUI's class name for the Qwen-Image-2.1 latent format."""
    spacial_downscale_ratio = 16


class MiniMaxH3Video:
    spacial_downscale_ratio = 16


class ScaleEight:
    spacial_downscale_ratio = 8


class FormatPatcher(FakePatcher):
    def __init__(self, fmt, model_options=None):
        super().__init__(model_options)
        self.fmt = fmt

    def clone(self):
        return FormatPatcher(self.fmt, dict(self.model_options))

    def get_model_object(self, name):
        assert name == "latent_format"
        return self.fmt


def format_wrapper(h3, fmt, sigma_below=1.0, tile_px=0, overlap_px=0, active_mp=0.0, **opts):
    patched = h3.H3TiledDetailSteps().patch(FormatPatcher(fmt), sigma_below, tile_px, overlap_px, active_mp, **opts)[0]
    return patched.model_options["model_function_wrapper"]


@pytest.mark.parametrize("fmt,want", [
    (QwenImage21(), ("qwen_image21", 16)),
    (MiniMaxH3Video(), ("minimax", 16)),
    (MiniMaxH3AV(), ("minimax", 16)),  # no spacial_downscale_ratio on this stand-in: fallback 16
    (ScaleEight(), ("other", 8)),
    (OtherFormat(), ("other", 16)),
])
def test_model_profile(h3, fmt, want):
    assert h3.model_profile(FormatPatcher(fmt)) == want


def test_model_profile_without_latent_format(h3):
    assert h3.model_profile(FakePatcher()) == ("other", 16)


def _tile_shapes(model):
    return {tuple(call[0].shape[-2:]) for call in model.calls}


def test_qwen_auto_tile_size(h3, caplog):
    # 4096 x 4096 px Qwen canvas: auto tiles of 2048 px (128 cells), auto overlap 512 px -> 3 x 3
    x = torch.randn(1, 64, 256, 256)
    model = Recorder()
    with caplog.at_level(logging.INFO):
        out = call(format_wrapper(h3, QwenImage21()), model, x, sigma=0.666)
    assert len(model.calls) == 9
    assert _tile_shapes(model) == {(128, 128)}
    assert torch.allclose(out, x * 2.0, atol=1e-5)
    assert any(r.getMessage() == "Tiled step at sigma 0.666: 3 x 3 tiles of 2048 x 2048 px" for r in caplog.records)


def test_minimax_auto_tile_size(h3):
    # 8192 x 4096 px canvas with the H3 format: auto tiles of 4096 px (256 cells), overlap 1024 px
    x = torch.randn(1, 2, 1, 256, 512)
    model = Recorder()
    call(format_wrapper(h3, MiniMaxH3Video()), model, x, sigma=0.5)
    assert _tile_shapes(model) == {(256, 256)}
    assert len(model.calls) == len(h3.tile_starts(512, 256, 64)[0])


def test_explicit_tile_size_wins(h3):
    x = torch.randn(1, 64, 256, 256)
    model = Recorder()
    call(format_wrapper(h3, QwenImage21(), tile_px=1024, overlap_px=256), model, x)
    assert _tile_shapes(model) == {(64, 64)}


def test_latent_scale_from_format(h3):
    # 8 px per cell: a 64 px tile is 8 cells
    x = torch.randn(1, 4, 40, 40)
    model = Recorder()
    call(format_wrapper(h3, ScaleEight(), tile_px=64, overlap_px=16, active_mp=0.001), model, x)
    assert _tile_shapes(model) == {(8, 8)}


@pytest.mark.parametrize("cells,tiled", [((128, 160), False), ((156, 156), False), ((160, 160), True), ((192, 192), True)])
def test_qwen_auto_active_above(h3, cells, tiled):
    # automatic threshold: 1.5 tiles' area = 24576 cells (6.3 MP) for 2048 px Qwen tiles
    x = torch.randn(1, 64, *cells)
    model = Recorder()
    call(format_wrapper(h3, QwenImage21()), model, x)
    assert (len(model.calls) > 1) == tiled
    if not tiled:
        assert model.calls[0][0] is x


def test_explicit_active_above_wins(h3):
    x = torch.randn(1, 64, 192, 192)  # 9.4 MP
    model = Recorder()
    call(format_wrapper(h3, QwenImage21(), active_mp=10.0), model, x)
    assert len(model.calls) == 1


def test_qwen_kwargs_pass_through(h3):
    # ref_latents (a list), image_slots and the prefix K/V cache reach every tile as the same objects;
    # a canvas-shaped control latent is cropped like the picture
    x = torch.randn(2, 64, 256, 256)
    refs = [torch.randn(1, 64, 64, 48)]
    slots = [5]
    cache = object()
    control = torch.randn(2, 129, 256, 256)
    model = Recorder()
    out = call(format_wrapper(h3, QwenImage21()), model, x,
               c={"ref_latents": refs, "image_slots": slots, "prefix_cache": cache, "control": control})
    ys, th = h3.tile_starts(256, 128, 32)
    xs, tw = h3.tile_starts(256, 128, 32)
    assert len(model.calls) == len(ys) * len(xs)
    i = 0
    for y in ys:
        for xx in xs:
            tile_x, _, c = model.calls[i]
            assert tile_x.ndim == 4 and torch.equal(tile_x, x[..., y:y + th, xx:xx + tw])
            assert c["ref_latents"] is refs and c["image_slots"] is slots and c["prefix_cache"] is cache
            assert torch.equal(c["control"], control[..., y:y + th, xx:xx + tw])
            i += 1
    assert torch.allclose(out, x * 2.0, atol=1e-5)


@pytest.mark.parametrize("opts", [{"tile_positions": "full canvas"}, {"reference_images": "crop to tile"}])
def test_qwen_minimax_options_fall_back(h3, caplog, opts):
    x = torch.randn(1, 64, 256, 256)
    model = Recorder()
    with caplog.at_level(logging.INFO):
        out = call(format_wrapper(h3, QwenImage21(), **opts), model, x, c={"minimax_payload": {"layout": None}})
    assert torch.allclose(out, x * 2.0, atol=1e-5)
    notes = [r for r in caplog.records if "only for MiniMax H3 Image" in r.getMessage()]
    assert len(notes) == 1


def test_qwen_steps_above_threshold_run_whole(h3):
    x = torch.randn(1, 64, 256, 256)
    model = Recorder()
    call(format_wrapper(h3, QwenImage21(), sigma_below=0.8), model, x, sigma=0.857)
    assert len(model.calls) == 1 and model.calls[0][0] is x


# ---- tile_gpus 'all': tiles of one step on several GPUs (F4) ----
# Two fake "GPUs": the devices are torch.device("cuda", 0 / 1) objects, but every tensor stays on the CPU
# (_to_device is replaced by a function that records the target and returns the tensor unchanged).
import threading

DEV0, DEV1 = torch.device("cuda", 0), torch.device("cuda", 1)


class FakeInterrupt(BaseException):
    pass


class FakeOOM(RuntimeError):
    pass


def _merge_nested_dicts(dict1, dict2, copy_dict1=True):
    # comfy.patcher_extension.merge_nested_dicts / copy_nested_dicts (ComfyUI 0.48.0)
    def copy_nested(d):
        new = d.copy()
        for k, v in d.items():
            if isinstance(v, dict):
                new[k] = copy_nested(v)
            elif isinstance(v, list):
                new[k] = v.copy()
        return new
    merged = copy_nested(dict1) if copy_dict1 else dict1
    for k, v in dict2.items():
        if isinstance(v, dict):
            merged[k] = _merge_nested_dicts(merged.setdefault(k, {}), v)
        elif isinstance(v, list):
            merged.setdefault(k, []).extend(v)
        else:
            merged[k] = v
    return merged


class ExtraModel:
    """The model of the copy on DEV1; records each call with the thread it ran on."""

    def __init__(self, gpu, fn):
        self.gpu = gpu
        self.fn = fn
        self.calls = []
        self.current_patcher = self

    def apply_hooks(self, hooks=None):
        return {"from_hooks": hooks}

    def apply_model(self, x, t, **c):
        self.calls.append({"x": x, "t": t, "c": c, "thread": threading.current_thread().name,
                           "grad": torch.is_grad_enabled()})
        return self.fn(x, len(self.calls))


class ExtraPatcher:
    def __init__(self, gpu, device):
        self.gpu = gpu
        self.load_device = device
        self.model = ExtraModel(gpu, gpu.extra_fn)


class GpuPatcher(FakePatcher):
    def __init__(self, model_options=None, fmt=None):
        super().__init__(model_options)
        self.fmt = fmt
        self.wrappers = {}
        self.additional = {}

    def clone(self):
        n = GpuPatcher(dict(self.model_options), self.fmt)
        n.wrappers = {k: {k1: list(w) for k1, w in v.items()} for k, v in self.wrappers.items()}
        n.additional = {k: list(v) for k, v in self.additional.items()}
        return n

    def get_model_object(self, name):
        if self.fmt is None:
            raise AttributeError(name)
        return self.fmt

    def add_wrapper_with_key(self, kind, key, fn):
        self.wrappers.setdefault(kind, {}).setdefault(key, []).append(fn)

    def remove_wrappers_with_key(self, kind, key):
        self.wrappers.get(kind, {}).pop(key, None)

    def get_additional_models_with_key(self, key):
        return self.additional.get(key, [])

    def calc_wrappers(self):
        return [w for ws in self.wrappers.get("calc_cond_batch", {}).values() for w in ws]


@pytest.fixture
def gpus(monkeypatch, fake_comfy):
    """Fake comfy.model_management, comfy.multigpu, comfy.patcher_extension, comfy.samplers, comfy.model_prefetch."""
    comfy = sys.modules["comfy"]
    state = types.SimpleNamespace(devices=[DEV0, DEV1], interrupted=False, set_device=[], cleanups=[], casts=[],
                                  moves=[], deepclone_calls=[], deepclone_error=None, extra_fn=lambda x, n: x * 2.0 - 0.5,
                                  extra=None)

    mm = types.ModuleType("comfy.model_management")
    mm.InterruptProcessingException = FakeInterrupt
    mm.get_all_torch_devices = lambda exclude_current=False: list(state.devices)
    mm.set_torch_device = lambda d: state.set_device.append((threading.current_thread().name, d))
    mm.processing_interrupted = lambda: state.interrupted

    def throw():
        if state.interrupted:
            state.interrupted = False
            raise FakeInterrupt()
    mm.throw_exception_if_processing_interrupted = throw
    mm.is_oom = lambda e: isinstance(e, FakeOOM)

    mg = types.ModuleType("comfy.multigpu")

    def create(model, max_gpus, gpu_options=None, reuse_loaded=False):
        state.deepclone_calls.append((max_gpus, reuse_loaded, model.calc_wrappers(),
                                      model.model_options.get("model_function_wrapper")))
        if state.deepclone_error is not None:
            raise state.deepclone_error
        n = model.clone()
        state.extra = ExtraPatcher(state, DEV1)
        n.additional["multigpu"] = [state.extra]
        return n
    mg.create_multigpu_deepclones = create

    pe = types.ModuleType("comfy.patcher_extension")
    pe.WrappersMP = types.SimpleNamespace(CALC_COND_BATCH="calc_cond_batch")
    pe.merge_nested_dicts = _merge_nested_dicts

    sm = types.ModuleType("comfy.samplers")
    sm.cast_transformer_options = lambda options, device=None, dtype=None: state.casts.append((id(options), device))

    mp = types.ModuleType("comfy.model_prefetch")
    mp.cleanup_malloc_graph = lambda: state.cleanups.append(threading.current_thread().name)

    for name, mod in (("model_management", mm), ("multigpu", mg), ("patcher_extension", pe), ("samplers", sm),
                      ("model_prefetch", mp)):
        setattr(comfy, name, mod)
        monkeypatch.setitem(sys.modules, "comfy." + name, mod)

    def move(value, device):
        state.moves.append(device)
        return value
    monkeypatch.setattr(h3_module(), "_to_device", move)
    monkeypatch.delenv("H3_TILE_GPUS_FORCE", raising=False)
    return state


def h3_module():
    return sys.modules["h3_node_under_test"]


def gpu_patch(h3, tile_gpus="all", fmt=None, tile_px=64, overlap_px=32, sigma_below=0.6, **opts):
    return h3.H3TiledDetailSteps().patch(GpuPatcher(fmt=fmt), sigma_below, tile_px, overlap_px, 0.0,
                                         tile_gpus=tile_gpus, **opts)[0]


class HomeModel(Recorder):
    """apply_model of the primary GPU; records the thread too."""

    def __call__(self, x, t, **c):
        self.calls.append((x, t, c, threading.current_thread().name))
        return self.fn(x)


def run_step(patched, home, x, sigma=0.233, c=None, n_conds=1, pool="pool-1", multigpu_options=None, cond=None,
             primary_apply=None):
    """One sampler step as core runs it with copies: the calc_cond_batch wrappers, then (for the primary GPU) the
    model_function_wrapper with a transformer_options built from model_options, as _handle_batch does."""
    clones = {DEV0: patched}
    for m in patched.get_additional_models_with_key("multigpu"):
        clones[m.load_device] = m
    model_options = {"multigpu_clones": clones, "multigpu_thread_pool": pool,
                     "transformer_options": {"sample_sigmas": torch.tensor(SCHEDULE)}}
    if multigpu_options is not None:
        model_options["multigpu_options"] = multigpu_options
    conds = [[dict(cond or {"model_conds": {}})] for _ in range(n_conds)]
    seen = {}

    def executor(model_, conds_, x_in, timestep, options):
        seen["options"] = options
        to = _merge_nested_dicts({}, options["transformer_options"])
        to.update({"cond_or_uncond": [0], "uuids": ["u0"], "sigmas": timestep, "multigpu_thread_device": DEV0})
        cc = dict(c or {})
        cc["transformer_options"] = to
        seen["primary_options"] = to
        seen["primary_snapshot"] = dict(to)
        return patched.model_options["model_function_wrapper"](
            home, {"input": x_in, "timestep": timestep, "c": cc, "cond_or_uncond": [0]})

    # the primary copy's BaseModel: the apply_model core passes to the wrapper is its bound apply_model
    patched.model = types.SimpleNamespace(apply_model=home if primary_apply is None else primary_apply)
    fn = executor
    for w in reversed(patched.calc_wrappers()):
        fn = (lambda w, inner: lambda *a: w(inner, *a))(w, fn)
    t = torch.full((x.shape[0],), sigma)
    out = fn(None, conds, x, t, model_options)
    run_step.seen = seen
    return out


def reference(h3, x, fn, c=None, fmt=None, sigma=0.233, **kw):
    """Output of the same step with tile_gpus '1' (one GPU)."""
    wrapper = gpu_patch(h3, tile_gpus="1", fmt=fmt, **kw).model_options["model_function_wrapper"]
    cc = dict(c or {})
    cc["transformer_options"] = {"sample_sigmas": torch.tensor(SCHEDULE)}
    t = torch.full((x.shape[0],), sigma)
    return wrapper(Recorder(fn), {"input": x, "timestep": t, "c": cc, "cond_or_uncond": [0]})


def no_worker_threads():
    return not any(th.name.startswith("H3TiledDetail") for th in threading.enumerate())


def test_tile_gpus_default_imports_nothing(h3, monkeypatch):
    for name in ("comfy", "comfy.multigpu", "comfy.model_management", "comfy.patcher_extension"):
        monkeypatch.setitem(sys.modules, name, None)  # any import would raise
    patched = gpu_patch(h3, tile_gpus="1")
    assert patched.wrappers == {} and patched.additional == {}
    x = torch.randn(1, 3, 1, 14, 21)
    model = Recorder()
    assert torch.allclose(call(patched.model_options["model_function_wrapper"], model, x), x * 2.0, atol=1e-5)
    assert len(model.calls) == n_tiles_for(h3)


def test_tile_gpus_setup(h3, gpus):
    patched = gpu_patch(h3)
    assert len(gpus.deepclone_calls) == 1
    max_gpus, reuse, calc, unet = gpus.deepclone_calls[0]
    # both wrappers are on the patcher handed to create_multigpu_deepclones, so the copies carry them too
    assert max_gpus == 2 and reuse is True and len(calc) == 1 and unet is not None
    assert len(patched.calc_wrappers()) == 1
    assert patched.get_additional_models_with_key("multigpu") == [gpus.extra]


@pytest.mark.parametrize("case", ["one_device", "no_cached_patcher_init", "no_copy"])
def test_tile_gpus_setup_fallback(h3, gpus, caplog, case):
    if case == "one_device":
        gpus.devices = [DEV0]
    elif case == "no_cached_patcher_init":
        gpus.deepclone_error = RuntimeError("cached_patcher_init is not initialized")
    with caplog.at_level(logging.INFO):
        if case == "no_copy":
            sys.modules["comfy.multigpu"].create_multigpu_deepclones = lambda model, max_gpus, reuse_loaded=False: model.clone()
        patched = gpu_patch(h3)
    warnings = [r.getMessage() for r in _warnings(caplog)]
    assert len(warnings) == 1 and "tile_gpus 'all' is not available" in warnings[0]
    assert patched.calc_wrappers() == [] and patched.get_additional_models_with_key("multigpu") == []
    x = torch.randn(1, 3, 1, 14, 21)
    model = HomeModel()
    out = call(patched.model_options["model_function_wrapper"], model, x)
    assert torch.equal(out, reference(h3, x, lambda v: v * 2.0, sigma=0.3))
    assert len(model.calls) == n_tiles_for(h3)


def _cases_5d():
    return [torch.randn(1, 3, 1, h, w, generator=torch.Generator().manual_seed(h * 100 + w))
            for h, w in [(14, 21), (15, 10), (7, 30), (16, 16), (13, 13)]]


@pytest.mark.parametrize("x", _cases_5d(), ids=lambda x: "x".join(map(str, x.shape[-2:])))
def test_tile_gpus_equals_one_gpu_5d(h3, gpus, x):
    fn = lambda v: v * 2.0 - 0.5
    gpus.extra_fn = lambda v, n: fn(v)
    patched = gpu_patch(h3)
    home = HomeModel(fn)
    out = run_step(patched, home, x)
    assert torch.equal(out, reference(h3, x, fn))
    n = len(h3.tile_starts(x.shape[-2], 4, 2)[0]) * len(h3.tile_starts(x.shape[-1], 4, 2)[0])
    extra = gpus.extra.model.calls
    assert len(home.calls) + len(extra) == n and len(extra) > 0 and len(home.calls) > len(extra)
    assert no_worker_threads()


@pytest.mark.parametrize("hw", [(14, 21), (15, 10), (7, 30)])
@pytest.mark.parametrize("B", [1, 2])
def test_tile_gpus_equals_one_gpu_packed(h3, gpus, hw, B):
    x, shapes, _, _ = make_packed(h3, B=B, H=hw[0], W=hw[1])
    fn = lambda v: v * 0.5 + 1.0
    gpus.extra_fn = lambda v, n: fn(v)
    patched = gpu_patch(h3)
    home = HomeModel(fn)
    out = run_step(patched, home, x, c={"latent_shapes": shapes})
    assert torch.equal(out, reference(h3, x, fn, c={"latent_shapes": shapes}))
    assert len(gpus.extra.model.calls) > 0
    for rec in gpus.extra.model.calls:
        ts = rec["c"]["latent_shapes"]
        assert ts[1] == shapes[1] and rec["x"].shape[-1] == sum(math.prod(s[1:]) for s in ts)


@pytest.mark.parametrize("hw", [(20, 27), (9, 33), (16, 16)])
def test_tile_gpus_equals_one_gpu_qwen(h3, gpus, hw):
    x = torch.randn(1, 64, *hw)
    fn = lambda v: v * 3.0 + 0.25
    gpus.extra_fn = lambda v, n: fn(v)
    refs = [torch.randn(1, 64, 8, 8)]
    c = {"ref_latents": refs, "prefix_cache": {}}
    patched = gpu_patch(h3, fmt=QwenImage21())
    home = HomeModel(fn)
    out = run_step(patched, home, x, c=c)
    assert torch.equal(out, reference(h3, x, fn, c=c, fmt=QwenImage21()))
    assert len(gpus.extra.model.calls) > 0
    for rec in gpus.extra.model.calls:
        assert rec["x"].ndim == 4
        assert rec["c"]["prefix_cache"] is c["prefix_cache"]
        assert all(torch.equal(a, b) for a, b in zip(rec["c"]["ref_latents"], refs))


def test_assign_tiles(h3):
    for n in range(1, 40):
        a = h3.assign_tiles(n, [1.0, 0.72])
        assert a == h3.assign_tiles(n, [1.0, 0.72])  # deterministic
        want = h3.round_preserved([n / 1.72, n * 0.72 / 1.72])
        assert [a.count(0), a.count(1)] == want
        assert a[0] == 0
        # interleaved: after any number of tiles each device is within one tile of its share
        for i in range(1, n + 1):
            assert abs(a[:i].count(1) - want[1] * i / n) < 1.0 + 1e-9
    assert h3.assign_tiles(12, [1.0, 0.72]) == [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
    assert h3.assign_tiles(6, [1.0, 1.0, 1.0]) == [0, 1, 2, 0, 1, 2]


def test_tile_speeds(h3):
    assert h3.tile_speeds([DEV0, DEV1], None) == [1.0, 0.72]
    # ComfyUI's own default (every device 1.0) counts as "no speeds set"
    assert h3.tile_speeds([DEV0, DEV1], {DEV0: {"relative_speed": 1.0}, DEV1: {"relative_speed": 1.0}}) == [1.0, 0.72]
    assert h3.tile_speeds([DEV0, DEV1], {DEV0: {"relative_speed": 2.0}, DEV1: {"relative_speed": 1.0}}) == [2.0, 1.0]
    assert h3.tile_speeds([DEV0, DEV1], {DEV0: {"relative_speed": 2.0}}) == [1.0, 0.72]


def test_tile_gpus_assignment_follows_speed(h3, gpus):
    x = torch.randn(1, 3, 1, 14, 21)
    n = n_tiles_for(h3)
    patched = gpu_patch(h3)
    tiles = [(y, xx) for y in h3.tile_starts(14, 4, 2)[0] for xx in h3.tile_starts(21, 4, 2)[0]]

    for options, speeds in [(None, [1.0, 0.72]),
                            ({DEV0: {"relative_speed": 1.0}, DEV1: {"relative_speed": 3.0}}, [1.0, 3.0])]:
        gpus.extra = patched.get_additional_models_with_key("multigpu")[0]
        gpus.extra.model.calls.clear()
        home = HomeModel()
        run_step(patched, home, x, multigpu_options=options)
        plan = h3.assign_tiles(n, speeds)
        want_extra = [tiles[i] for i, a in enumerate(plan) if a == 1]
        got_extra = []
        for rec in gpus.extra.model.calls:
            got_extra.append(next(p for p in tiles if torch.equal(rec["x"], x[..., p[0]:p[0] + 4, p[1]:p[1] + 4])))
        assert got_extra == want_extra
        assert len(home.calls) == plan.count(0)


def test_tile_gpus_worker_mirrors_core(h3, gpus):
    x = torch.randn(1, 3, 1, 14, 21)
    patched = gpu_patch(h3)
    home = HomeModel()
    run_step(patched, home, x, cond={"model_conds": {}, "hooks": "H"})
    extra = gpus.extra.model.calls
    assert extra and all(not rec["grad"] for rec in extra)
    worker_threads = {rec["thread"] for rec in extra}
    assert len(worker_threads) == 1 and next(iter(worker_threads)).startswith("H3TiledDetail")
    assert (next(iter(worker_threads)), DEV1) in gpus.set_device
    assert next(iter(worker_threads)) in gpus.cleanups
    # home tiles run on the calling thread
    assert {rec[3] for rec in home.calls} == {threading.current_thread().name}
    to = extra[0]["c"]["transformer_options"]
    assert to["from_hooks"] == "H" and to["multigpu_thread_device"] == DEV1
    assert to["cond_or_uncond"] == [0] and to["uuids"] == ["u0"]
    assert (id(to), DEV1) in gpus.casts
    # the primary's transformer_options were not changed by the worker
    seen = run_step.seen
    assert seen["primary_options"] == seen["primary_snapshot"]
    assert seen["primary_options"]["multigpu_thread_device"] == DEV0
    assert all(rec[2]["transformer_options"] is seen["primary_options"] for rec in home.calls)
    assert DEV1 in gpus.moves and DEV0 in gpus.moves  # inputs to the extra GPU, predictions back


def test_tile_gpus_two_conds_do_not_split(h3, gpus):
    x = torch.randn(1, 3, 1, 14, 21)
    patched = gpu_patch(h3)
    home = HomeModel()
    out = run_step(patched, home, x, n_conds=2)
    assert gpus.extra.model.calls == []
    assert len(home.calls) == n_tiles_for(h3)
    assert torch.equal(out, reference(h3, x, lambda v: v * 2.0))
    # the conds reached core unchanged: no hand-off object in transformer_options
    assert not any(k.startswith("h3_tiled_detail_split_") for k in run_step.seen["options"]["transformer_options"])
    # one cond: split
    home = HomeModel()
    run_step(patched, home, x, n_conds=1)
    assert len(gpus.extra.model.calls) > 0


def test_tile_gpus_controlnet_does_not_split(h3, gpus, caplog):
    x = torch.randn(1, 3, 1, 14, 21)
    patched = gpu_patch(h3)
    with caplog.at_level(logging.INFO):
        for _ in range(2):
            run_step(patched, HomeModel(), x, cond={"model_conds": {}, "control": object()})
    assert gpus.extra.model.calls == []
    assert len([r for r in _warnings(caplog) if "ControlNet" in r.getMessage()]) == 1


def test_tile_gpus_no_copies_in_options(h3, gpus):
    # sampler without multigpu_clones (for example the copies were not loaded): single GPU, no hand-off
    x = torch.randn(1, 3, 1, 14, 21)
    patched = gpu_patch(h3)
    calc = patched.calc_wrappers()[0]
    seen = {}

    def executor(model_, conds, x_in, timestep, options):
        seen["options"] = options
        return "ran"
    options = {"transformer_options": {}}
    assert calc(executor, None, [[{}]], x, torch.tensor([0.2]), options) == "ran"
    assert seen["options"] is options


def test_tile_gpus_error_on_extra(h3, gpus):
    x = torch.randn(1, 3, 1, 14, 21)

    def bad(v, n):
        if n == 2:
            raise ValueError("boom")
        return v * 2.0
    gpus.extra_fn = bad
    patched = gpu_patch(h3)
    with pytest.raises(RuntimeError, match=r"tile \d+/\d+ on cuda:1 failed: ValueError: boom") as info:
        run_step(patched, HomeModel(), x)
    assert isinstance(info.value.__cause__, ValueError)
    assert len(gpus.extra.model.calls) == 2
    assert no_worker_threads()
    assert any(name.startswith("H3TiledDetail") for name in gpus.cleanups)


def test_tile_gpus_error_on_primary_joins_workers(h3, gpus):
    x = torch.randn(1, 3, 1, 14, 21)

    def bad(v):
        raise ValueError("home failed")
    patched = gpu_patch(h3)
    with pytest.raises(ValueError, match="home failed"):
        run_step(patched, HomeModel(bad), x)
    assert no_worker_threads()


def test_tile_gpus_oom_on_extra(h3, gpus, caplog):
    x = torch.randn(1, 3, 1, 14, 21)
    n = n_tiles_for(h3)
    fn = lambda v: v * 2.0 - 0.5

    def oom_second(v, k):
        if k == 2:
            raise FakeOOM("CUDA out of memory")
        return fn(v)
    gpus.extra_fn = oom_second
    patched = gpu_patch(h3)
    home = HomeModel(fn)
    with caplog.at_level(logging.INFO):
        out = run_step(patched, home, x)
    assert torch.equal(out, reference(h3, x, fn))
    extra = gpus.extra.model.calls
    assert len(extra) == 2  # the second failed
    assert len(home.calls) == n - 1
    oom = [r.getMessage() for r in _warnings(caplog) if "out of memory" in r.getMessage()]
    assert len(oom) == 1 and "cuda:1" in oom[0]
    # later calls in the same run stay on the primary, without a second warning
    home2 = HomeModel(fn)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        out2 = run_step(patched, home2, x)
    assert torch.equal(out2, reference(h3, x, fn))
    assert len(extra) == 2 and len(home2.calls) == n
    assert not [r for r in _warnings(caplog) if "out of memory" in r.getMessage()]
    # a new sampling run (ComfyUI makes a new thread pool) tries the extra GPU again
    gpus.extra_fn = lambda v, k: fn(v)
    gpus.extra.model.fn = gpus.extra_fn
    run_step(patched, HomeModel(fn), x, pool="pool-2")
    assert len(extra) > 2
    assert no_worker_threads()


def test_tile_gpus_cancel_on_primary(h3, gpus):
    x = torch.randn(1, 3, 1, 14, 21)
    count = {"n": 0}
    cancelled = threading.Event()

    def home_fn(v):
        count["n"] += 1
        if count["n"] == 2:
            gpus.interrupted = True
            cancelled.set()
        return v * 2.0

    def extra_fn(v, k):
        cancelled.wait(5)  # the worker's first tile ends after the cancel
        return v * 2.0
    gpus.extra_fn = extra_fn
    patched = gpu_patch(h3)
    with pytest.raises(FakeInterrupt):
        run_step(patched, HomeModel(home_fn), x)
    assert count["n"] == 2
    assert len(gpus.extra.model.calls) == 1  # the worker stopped before its next tile
    assert gpus.interrupted is False  # the flag was consumed by the raise, as ComfyUI does
    assert no_worker_threads()


def test_tile_gpus_cancel_on_extra(h3, gpus):
    x = torch.randn(1, 3, 1, 14, 21)
    release = threading.Event()

    def extra_fn(v, k):
        gpus.interrupted = True
        release.set()
        return v * 2.0

    def home_fn(v):
        release.wait(5)  # let the worker see the cancel first
        return v * 2.0
    gpus.extra_fn = extra_fn
    patched = gpu_patch(h3)
    with pytest.raises(FakeInterrupt):
        run_step(patched, HomeModel(home_fn), x)
    assert len(gpus.extra.model.calls) == 1
    assert no_worker_threads()


def test_tile_gpus_progress_and_logs(h3, gpus, caplog):
    x = torch.randn(1, 3, 1, 14, 21)
    n = n_tiles_for(h3)
    patched = gpu_patch(h3)
    with caplog.at_level(logging.INFO):
        run_step(patched, HomeModel(), x, sigma=0.534)
    updates = gpus_bar_updates()
    assert [(v, t) for v, t, _ in updates] == [(4 * n + i, 6 * n) for i in range(1, n + 1)]
    messages = [r.getMessage() for r in caplog.records]
    tile_lines = [m for m in messages if m.startswith("Tile ")]
    assert [m.split(" at ")[0] for m in tile_lines] == ["Tile %d/%d" % (i, n) for i in range(1, n + 1)]
    plan = h3.assign_tiles(n, [1.0, 0.72])
    for line, a in zip(tile_lines, plan):
        assert (" on cuda:%d" % a) in line
    assert "left" not in tile_lines[-1] and " left in this step" in tile_lines[0]
    split = [m for m in messages if "tiles per GPU" in m]
    assert split == ["Tiled step at sigma 0.534: tiles per GPU: cuda:0 %d, cuda:1 %d" % (plan.count(0), plan.count(1))]


def gpus_bar_updates():
    assert len(FakeBar.instances) == 1
    return FakeBar.instances[0].updates


def test_tile_gpus_progress_cancel(h3, gpus):
    # the progress bar's interrupt (raised from update_absolute) still stops the step, with the workers joined
    x = torch.randn(1, 3, 1, 14, 21)
    FakeBar.fail_at = 2
    patched = gpu_patch(h3)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_step(patched, HomeModel(), x)
    assert no_worker_threads()


@pytest.mark.parametrize("index,on_extra", [("1", True), ("0", False)])
def test_tile_gpus_force_env(h3, gpus, monkeypatch, index, on_extra):
    monkeypatch.setenv("H3_TILE_GPUS_FORCE", index)
    x = torch.randn(1, 3, 1, 14, 21)
    n = n_tiles_for(h3)
    fn = lambda v: v * 2.0 - 0.5
    gpus.extra_fn = lambda v, k: fn(v)
    patched = gpu_patch(h3)
    home = HomeModel(fn)
    out = run_step(patched, home, x)
    assert torch.equal(out, reference(h3, x, fn))
    assert len(gpus.extra.model.calls) == (n if on_extra else 0)
    assert len(home.calls) == (0 if on_extra else n)


def test_tile_gpus_untiled_steps_untouched(h3, gpus):
    x = torch.randn(1, 3, 1, 14, 21)
    patched = gpu_patch(h3)
    home = HomeModel()
    out = run_step(patched, home, x, sigma=0.9)
    assert len(home.calls) == 1 and home.calls[0][0] is x
    assert gpus.extra.model.calls == []
    assert torch.equal(out, x * 2.0)


# ---- review fixes (F4) ----

def tile_of(h3, x, crop, tile=4, overlap=2):
    """Index (in tile order) of the 5-D tile whose input is `crop`."""
    ys, th = h3.tile_starts(x.shape[-2], tile, overlap)
    xs, tw = h3.tile_starts(x.shape[-1], tile, overlap)
    for i, (y, xx) in enumerate((y, xx) for y in ys for xx in xs):
        if torch.equal(crop, x[..., y:y + th, xx:xx + tw]):
            return i
    raise AssertionError("not a tile")


def test_tile_gpus_earlier_wrapper_options_reach_extra(h3, gpus):
    def previous(apply_model, args):
        args["c"]["transformer_options"]["marker"] = "up"  # an earlier wrapper changes the call's options
        return apply_model(args["input"], args["timestep"], **args["c"])
    patched = h3.H3TiledDetailSteps().patch(GpuPatcher({"model_function_wrapper": previous}), 0.6, 64, 32, 0.0,
                                            tile_gpus="all")[0]
    x = torch.randn(1, 3, 1, 14, 21)
    home = HomeModel()
    run_step(patched, home, x)
    extra = gpus.extra.model.calls
    assert extra and all(rec["c"]["transformer_options"]["marker"] == "up" for rec in extra)
    assert all(rec["c"]["transformer_options"]["multigpu_thread_device"] == DEV1 for rec in extra)
    primary = run_step.seen["primary_options"]
    assert primary["marker"] == "up" and primary["multigpu_thread_device"] == DEV0
    assert all(rec[2]["transformer_options"] is primary for rec in home.calls)


def test_tile_gpus_later_wrapper_keeps_one_gpu(h3, gpus, caplog):
    x = torch.randn(1, 3, 1, 14, 21)
    patched = gpu_patch(h3)
    home = HomeModel()

    def later(tx, t, **c):  # what a later node's wrapper hands to ours instead of the model's own apply_model
        return home(tx, t, **c)
    with caplog.at_level(logging.INFO):
        for _ in range(2):
            out = run_step(patched, later, x, primary_apply=home)
    assert gpus.extra.model.calls == []
    assert len(home.calls) == 2 * n_tiles_for(h3)
    assert torch.equal(out, reference(h3, x, lambda v: v * 2.0))
    assert len([r for r in _warnings(caplog) if "later node wraps" in r.getMessage()]) == 1


def test_tile_gpus_window_holds_primary(h3, gpus):
    # the extra GPU is stuck on its first tile (tile 1): the primary may not run ahead past tile 1 + window
    x = torch.randn(1, 3, 1, 14, 21)
    released = threading.Event()
    timer = threading.Timer(0.5, released.set)

    def extra_fn(v, k):
        released.wait(5)
        return v * 2.0
    gpus.extra_fn = extra_fn
    patched = gpu_patch(h3)
    seen = []

    def home_fn(v):
        seen.append((tile_of(h3, x, v), released.is_set()))
        return v * 2.0
    timer.start()
    out = run_step(patched, HomeModel(home_fn), x)
    timer.join()
    window = 4  # 2 tiles per GPU
    early = [i for i, rel in seen if not rel]
    assert early and max(early) < 1 + window
    assert any(rel for _, rel in seen)
    assert torch.equal(out, reference(h3, x, lambda v: v * 2.0))


def test_tile_gpus_window_holds_worker(h3, gpus):
    # the primary is stuck on tile 0: the extra GPU may not start a tile at or past 0 + window
    x = torch.randn(1, 3, 1, 14, 21)
    released = threading.Event()
    timer = threading.Timer(0.5, released.set)
    seen = []

    def extra_fn(v, k):
        seen.append((tile_of(h3, x, v), released.is_set()))
        return v * 2.0
    gpus.extra_fn = extra_fn
    patched = gpu_patch(h3)

    def home_fn(v):
        if tile_of(h3, x, v) == 0:
            released.wait(5)
        return v * 2.0
    timer.start()
    out = run_step(patched, HomeModel(home_fn), x)
    timer.join()
    early = [i for i, rel in seen if not rel]
    assert early == [1, 3]
    assert torch.equal(out, reference(h3, x, lambda v: v * 2.0))
    assert no_worker_threads()


def test_tile_gpus_oom_in_worker_setup(h3, gpus, caplog):
    x = torch.randn(1, 3, 1, 14, 21)
    n = n_tiles_for(h3)
    patched = gpu_patch(h3)
    tries = []

    def bad_hooks(hooks=None):
        tries.append(hooks)
        raise FakeOOM("CUDA out of memory")
    gpus.extra.model.apply_hooks = bad_hooks
    home = HomeModel()
    with caplog.at_level(logging.INFO):
        out = run_step(patched, home, x)
        out2 = run_step(patched, HomeModel(), x)
    assert torch.equal(out, reference(h3, x, lambda v: v * 2.0)) and torch.equal(out2, out)
    assert len(home.calls) == n and gpus.extra.model.calls == []
    assert len(tries) == 1  # dropped for the rest of the run
    assert len([r for r in _warnings(caplog) if "out of memory on cuda:1" in r.getMessage()]) == 1


def test_tile_gpus_oom_copying_back_is_the_primarys(h3, gpus, monkeypatch):
    x = torch.randn(1, 3, 1, 14, 21)
    patched = gpu_patch(h3)
    move = h3._to_device

    def failing_move(value, device):
        if device == DEV0 and threading.current_thread().name.startswith("H3TiledDetail"):
            raise FakeOOM("CUDA out of memory on the primary")
        return move(value, device)
    monkeypatch.setattr(h3, "_to_device", failing_move)
    with pytest.raises(RuntimeError, match=r"failed on the primary GPU cuda:0 while copying its result back: FakeOOM"):
        run_step(patched, HomeModel(), x)
    assert no_worker_threads()
    # the extra GPU was not dropped: the next call (same run) uses it again
    monkeypatch.setattr(h3, "_to_device", move)
    calls_before = len(gpus.extra.model.calls)
    run_step(patched, HomeModel(), x)
    assert len(gpus.extra.model.calls) > calls_before


def test_tile_gpus_oom_building_packed_input_is_the_primarys(h3, gpus, monkeypatch):
    x, shapes, _, _ = make_packed(h3)
    patched = gpu_patch(h3)
    pack = h3.pack_streams

    def failing_pack(streams):
        if threading.current_thread().name.startswith("H3TiledDetail"):
            raise FakeOOM("CUDA out of memory on the primary")
        return pack(streams)
    monkeypatch.setattr(h3, "pack_streams", failing_pack)
    with pytest.raises(RuntimeError, match=r"failed on the primary GPU cuda:0 while building its input"):
        run_step(patched, HomeModel(lambda v: v * 0.5 + 1.0), x, c={"latent_shapes": shapes})
    assert gpus.extra.model.calls == []
    monkeypatch.setattr(h3, "pack_streams", pack)
    run_step(patched, HomeModel(lambda v: v * 0.5 + 1.0), x, c={"latent_shapes": shapes})
    assert len(gpus.extra.model.calls) > 0


def test_tile_gpus_copy_events(h3, gpus, monkeypatch):
    x = torch.randn(1, 3, 1, 14, 21)
    made, waited = [], []

    def make(pred):
        token = ("event", len(made))
        made.append((token, threading.current_thread().name))
        return token
    monkeypatch.setattr(h3, "_copy_ready_event", make)
    monkeypatch.setattr(h3, "_wait_copy_ready",
                        lambda event, device: waited.append((event, device, threading.current_thread().name)))
    patched = gpu_patch(h3)
    run_step(patched, HomeModel(), x)
    extra = len(gpus.extra.model.calls)
    assert len(made) == extra and all(name.startswith("H3TiledDetail") for _, name in made)
    real = [w for w in waited if w[0] is not None]
    # every copied tile is waited for once, on the main thread, on the primary GPU, in tile order
    assert [w[0] for w in real] == [m[0] for m in made]
    assert all(w[1] == DEV0 and w[2] == threading.current_thread().name for w in real)
    assert len(waited) == n_tiles_for(h3)  # home tiles pass None


def test_copy_event_helpers_on_cpu(h3):
    assert h3._copy_ready_event(torch.zeros(2)) is None
    h3._wait_copy_ready(None, DEV0)  # no-op without an event


def test_tile_gpus_payload_per_tile(h3, gpus):
    x = torch.randn(1, 3, 1, 14, 21)
    payload = {"seed": 1}  # no layout: tile_conds itself would pass this dict on unchanged
    patched = gpu_patch(h3)
    home = HomeModel()
    run_step(patched, home, x, c={"minimax_payload": payload})
    got = [rec[2]["minimax_payload"] for rec in home.calls] + [rec["c"]["minimax_payload"] for rec in gpus.extra.model.calls]
    assert len(got) == n_tiles_for(h3)
    assert all(p == {"seed": 1} and p is not payload for p in got)
    assert len({id(p) for p in got}) == len(got)
    assert payload == {"seed": 1}


def test_tile_gpus_interrupt_from_extra_model_stays_interrupt(h3, gpus):
    # ComfyUI 0.48's InterruptProcessingException is a BaseException; it must reach the caller as itself
    assert issubclass(FakeInterrupt, BaseException) and not issubclass(FakeInterrupt, Exception)
    x = torch.randn(1, 3, 1, 14, 21)

    def extra_fn(v, k):
        raise FakeInterrupt()
    gpus.extra_fn = extra_fn
    patched = gpu_patch(h3)
    with pytest.raises(FakeInterrupt):
        run_step(patched, HomeModel(), x)
    assert no_worker_threads()
