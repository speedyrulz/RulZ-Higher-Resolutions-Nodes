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
    assert list(inputs["optional"]) == ["active_above_mp", "tile_positions", "reference_images"]
    assert inputs["optional"]["tile_positions"][1]["default"] == "tile"
    assert inputs["optional"]["reference_images"][1]["default"] == "whole"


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
