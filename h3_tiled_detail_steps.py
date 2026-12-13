"""Tiled Detail Steps: a ComfyUI model patch for MiniMax H3 Image, p-h3-image and Qwen-Image-2.1 at very large sizes.

Sampling steps whose sigma is at or below `tile_below_sigma` are evaluated on overlapping
tiles of the latent instead of on the whole canvas. Each tile goes through the model as an
image of its own, so the transformer works at its native token spacing. The tile predictions
are blended back into ONE latent before the sampler takes its step, so every step still
updates a single shared canvas and tiles cannot drift apart.

Steps above the threshold run on the full canvas as usual; that is where layout is decided.

p-h3-image (the audio+video H3 model) is tiled too. Its sampler packs video and audio into one tensor; each tile
gets its video crop and the whole audio, the video predictions are blended, and the audio predictions are averaged
over the tiles. Only one-frame renders without keyframe latents are tiled; anything else runs untiled with a warning.
tile_positions 'full canvas' and reference_images 'crop to tile' are not available for p-h3-image yet.

Qwen-Image-2.1 (and Turbo) is tiled through the same picture-latent path. Its native size is about 4 MP, so the
automatic tile size is 2048 px instead of H3's 4096 px. Its text prefix cache is keyed on the canvas shape, and all
tiles of a step share one shape, so the tiles share one cache entry.

Install: clone this repo into ComfyUI/custom_nodes/ (or copy this one file there) and restart ComfyUI.
Use:     Load Diffusion Model -> H3 Tiled Detail Steps -> (guider and scheduler as before).

The tile grid is worked out from whatever latent size arrives, so the node works at any canvas
size and aspect ratio. Canvases at or below `active_above_mp` megapixels pass straight through,
so the node can stay in a workflow permanently.

With the H3 Image six-step schedule (sigmas 1.0, 0.968, 0.888, 0.750, 0.534, 0.233, 0):
    tile_below_sigma 0.30 -> only the last step is tiled
    tile_below_sigma 0.60 -> the last two steps are tiled (default)
    tile_below_sigma 0.80 -> the last three steps are tiled

tile_gpus 'all' runs the tiles of each tiled step on two or more GPUs at once. It loads a second copy of the model on
each extra GPU with ComfyUI's own multi-GPU support (the same copies ComfyUI's MultiGPU CFG Split node makes, so
ComfyUI's CFG split is on as well). The faster primary GPU takes more tiles than the extra one; each tile always goes
to the same GPU, and the tiles are blended in the same order as on one GPU. If ComfyUI already sent the positive and
negative prompt to different GPUs, each GPU runs its own tiles as usual. The default '1' changes nothing.
"""

import heapq
import logging
import math
import os
import queue
import threading
import time
import uuid

import torch

LATENT_PX = 16  # fallback scale: one latent cell is 16x16 pixels (H3 and Qwen-Image-2.1 VAEs)

# native tile edge in pixels per model family; tile_size 0 picks it
NATIVE_TILE_PX = {"minimax": 4096, "qwen_image21": 2048, "other": 4096}


def model_profile(model):
    """(family, pixels per latent cell) of a ComfyUI model patcher, read from its latent format.

    family is "minimax", "qwen_image21" or "other". Anything that cannot be read falls back to ("other", 16).
    """
    try:
        latent_format = model.get_model_object("latent_format")
    except Exception:
        return "other", LATENT_PX
    name = type(latent_format).__name__
    if name.startswith("MiniMax"):
        family = "minimax"
    elif name == "QwenImage21":
        family = "qwen_image21"
    else:
        family = "other"
    scale = getattr(latent_format, "spacial_downscale_ratio", None)
    try:
        scale = int(scale)
    except (TypeError, ValueError):
        scale = LATENT_PX
    return family, scale if scale > 0 else LATENT_PX


def format_duration(seconds):
    """`X s` under a minute, `M min S s` above."""
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return "%d s" % seconds
    return "%d min %d s" % divmod(seconds, 60)


def start_step_progress(c, sigma, n_tiles):
    """Progress bar for one tiled model call, or None when it cannot be shown.

    Returns (bar, step_index, total_steps). The sampler's own bar only moves between steps, so the
    tile loop reports (step_index * n_tiles + tiles_done) out of (total_steps * n_tiles); that rises
    between the sampler's updates and lands on the value the sampler sends at the end of the step.
    Nothing is remembered between calls: each call makes its own bar, so a cached patched model never
    carries a stale value into the next run. A step split into two model calls (CFGGuider with cond and
    uncond run apart) makes the bar restart once for that step; the shipped workflows do not do that.
    """
    options = c.get("transformer_options")
    sigmas = options.get("sample_sigmas") if isinstance(options, dict) else None
    if sigmas is None:
        return None
    try:
        import comfy.utils
    except ImportError:
        return None
    flat = torch.as_tensor(sigmas).detach().flatten().float().cpu()
    total_steps = flat.numel() - 1
    if total_steps < 1:
        return None
    # a schedule that repeats a sigma value maps both steps to the first one (bar may step back once)
    step_index = int((flat[:-1] - sigma).abs().argmin())
    return comfy.utils.ProgressBar(total_steps * n_tiles), step_index, total_steps


def unpack_streams(packed, shapes):
    """Split a packed [B, 1, N] latent into its streams (same math as comfy.utils.unpack_latents).

    The batch is the tensor's own, not the one in `shapes`.
    """
    streams = []
    for shape in shapes:
        cut = math.prod(shape[1:])
        part = packed[:, :, :cut]
        packed = packed[:, :, cut:]
        streams.append(part.reshape([part.shape[0]] + list(shape)[1:]))
    return streams


def pack_streams(streams):
    """Pack streams into one [B, 1, N] latent (same math as comfy.utils.pack_latents, without the shapes)."""
    return torch.cat([s.reshape(s.shape[0], 1, -1) for s in streams], dim=-1)


def packed_skip_reason(x, shapes, payload):
    """Why a packed audio+video latent cannot be tiled, or None when it can."""
    try:
        video = shapes[0]
        if len(video) != 5:
            return "the first stream is not a 5-D video latent"
        if int(video[2]) != 1:
            return "the latent has %d frames (only one-frame renders are tiled)" % int(video[2])
        if any(len(s) != 4 for s in shapes[1:]):
            return "the streams after the video are not 4-D audio latents"
        counts = [math.prod(s[1:]) for s in shapes]
    except (TypeError, ValueError):
        return "latent_shapes is not a list of shapes"
    if x.shape[1] != 1:
        return "the packed latent has %d rows, not 1" % x.shape[1]
    if sum(counts) != x.shape[-1]:
        return "latent_shapes (%d values) do not add up to the packed latent (%d values)" % (sum(counts), x.shape[-1])
    keyframes = payload.get("keyframes") if isinstance(payload, dict) else None
    for kf in keyframes or []:
        if isinstance(kf, dict) and (kf.get("latent") is not None or kf.get("audio_latent") is not None):
            return "the render has a keyframe with a latent (image-to-video)"
    return None


def tile_starts(length, tile, min_overlap):
    """Start offsets (in latent cells; even, except the last tile on an axis with an odd number of cells) of tiles covering `length`, and the tile length."""
    if length <= tile:
        return [0], length
    count = max(2, math.ceil((length - min_overlap) / (tile - min_overlap)))
    span = length - tile
    starts = [int(round(i * span / (count - 1) / 2.0)) * 2 for i in range(count)]
    starts[-1] = span
    return starts, tile


def axis_weights(starts, size, device, dtype):
    """One 1-D blend weight per tile: 1 in the middle, a linear ramp across each overlap."""
    weights = []
    for i, start in enumerate(starts):
        w = torch.ones(size, device=device, dtype=dtype)
        if i > 0:
            overlap = starts[i - 1] + size - start
            if overlap > 0:
                ramp = (torch.arange(overlap, device=device, dtype=dtype) + 1.0) / (overlap + 1.0)
                w[:overlap] *= ramp
        if i < len(starts) - 1:
            overlap = start + size - starts[i + 1]
            if overlap > 0:
                ramp = (torch.arange(overlap, device=device, dtype=dtype) + 1.0) / (overlap + 1.0)
                w[size - overlap:] *= torch.flip(ramp, dims=[0])
        weights.append(w)
    return weights


ASPECT_TOLERANCE = 0.02  # a reference is cropped per tile only if its aspect ratio matches the canvas within 2 %


def axis_positions(start, count, dim, sqrt_area):
    """Rope positions of `count` 2-cell patches along one axis, starting at latent cell `start`.

    Same formula as ComfyUI's `_axis_from_sqrt_area` (comfy/ldm/minimax/model.py), but the first patch may start
    at an odd cell: patch k of the full axis starts at cell 2k, so a window starting at cell s has its first patch
    at k = s / 2. For an even `start` the values are identical to the full axis grid cropped to the window.
    `dim` is the axis length in cells (even; the canvas padded to the patch grid).
    """
    ratio = dim / sqrt_area
    n = dim // 2
    k = start / 2.0 + torch.arange(count, dtype=torch.float64)
    return (k * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def window_grid(y_start, y_count, x_start, x_count, dim_h, dim_w):
    """[y_count * x_count, 2] (h, w) positions of a window of 2x2 patches of a dim_h x dim_w frame."""
    area = math.sqrt(dim_h * dim_w)
    hh, ww = torch.meshgrid(axis_positions(y_start, y_count, dim_h, area),
                            axis_positions(x_start, x_count, dim_w, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)


def reference_window(ref_h, ref_w, full_h, full_w, y0, y1, x0, x1):
    """(ry0, ry1, rx0, rx1): the part of a ref_h x ref_w reference that matches the tile, in even cells, at least 2 per side."""
    def axis(ref, full, a, b):
        scale = ref / full
        ra = int(round(a * scale / 2.0)) * 2
        rb = ref if b >= full else int(round(b * scale / 2.0)) * 2
        ra = min(max(ra, 0), ref - 2)
        rb = min(max(rb, ra + 2), ref)
        return ra, rb
    ry0, ry1 = axis(ref_h, full_h, y0, y1)
    rx0, rx1 = axis(ref_w, full_w, x0, x1)
    return ry0, ry1, rx0, rx1


def _reference_skip_reason(blk, full_h, full_w):
    """Why this reference stays whole under "crop to tile", or None when it can be cropped."""
    if not isinstance(blk, dict) or blk.get("kind") != "image":
        return "not an image"
    latent = blk.get("latent")
    rh, rw = blk.get("latent_h"), blk.get("latent_w")
    if not torch.is_tensor(latent) or not isinstance(rh, int) or not isinstance(rw, int):
        return "no usable latent"
    if latent.ndim < 2 or (latent.shape[-2], latent.shape[-1]) != (rh, rw):
        return "latent size differs from its block"
    if rh < 2 or rw < 2 or rh % 2 or rw % 2:
        return "odd or tiny size"
    if abs((rw / rh) / (full_w / full_h) - 1.0) > ASPECT_TOLERANCE:
        return "aspect ratio differs from the canvas"
    return None


def tile_payload(payload, c, frames, full_h, full_w, y0, y1, x0, x1, full_positions, crop_refs, note):
    """Per-tile copy of the minimax payload for the "full canvas" positions and "crop to tile" references options.

    Returns None (caller keeps the default behaviour) when ComfyUI's PackedLayout or the text length is missing.
    Never changes the caller's payload, its reference blocks or its latents.
    """
    try:
        from comfy.ldm.minimax.model import PackedLayout
    except Exception:  # ImportError, or a ComfyUI without the MiniMax model
        note("import", "H3 tiled detail: comfy.ldm.minimax.model is not available; tile_positions and "
                       "reference_images fall back to their defaults")
        return None
    context = c.get("c_crossattn")
    old_layout = payload.get("layout")
    if torch.is_tensor(context) and context.ndim >= 2:
        text_len = int(context.shape[1])
    elif old_layout is not None and hasattr(old_layout, "signature"):
        text_len = int(old_layout.signature[0])
    else:
        note("text", "H3 tiled detail: text length unknown; tile_positions and reference_images fall back to their defaults")
        return None

    out = dict(payload)
    refs = payload.get("refs")
    cropped = {}  # index in refs -> (new block, (ry0, ry1, rx0, rx1))
    if crop_refs and refs:
        cond = payload.get("cond_video_latents")
        # cond_video_latents order (model_base._cond_latents): keyframe latents, then each reference's latent
        n_kf = sum(1 for kf in (payload.get("keyframes") or []) if kf.get("latent") is not None)
        with_latent = [i for i, r in enumerate(refs) if isinstance(r, dict) and "latent" in r]
        aligned = isinstance(cond, list) and len(cond) == n_kf + len(with_latent)
        if not aligned:
            note("cond", "H3 tiled detail: reference latents do not line up with cond_video_latents; references stay whole")
        new_cond = list(cond) if aligned else None
        for pos_in_cond, i in enumerate(with_latent, start=n_kf):
            blk = refs[i]
            reason = _reference_skip_reason(blk, full_h, full_w) if aligned else "no cond_video_latents"
            if reason is None and cond[pos_in_cond].shape != blk["latent"].shape:
                reason = "cond_video_latents entry differs from the block"
            if reason is not None:
                note("ref%d" % i, "H3 tiled detail: reference %d stays whole (%s)", i + 1, reason)
                continue
            ry0, ry1, rx0, rx1 = reference_window(blk["latent_h"], blk["latent_w"], full_h, full_w, y0, y1, x0, x1)
            new = dict(blk)
            new["latent"] = blk["latent"][..., ry0:ry1, rx0:rx1]
            new["latent_h"], new["latent_w"] = ry1 - ry0, rx1 - rx0
            cropped[i] = (new, (ry0, ry1, rx0, rx1))
            new_cond[pos_in_cond] = cond[pos_in_cond][..., ry0:ry1, rx0:rx1]
        if cropped:
            out["refs"] = [cropped[i][0] if i in cropped else r for i, r in enumerate(refs)]
            out["cond_video_latents"] = new_cond

    pad_h, pad_w = (y1 - y0 + 1) // 2 * 2, (x1 - x0 + 1) // 2 * 2
    layout = PackedLayout(text_len, frames, pad_h, pad_w, 0, refs=out.get("refs"))
    if full_positions or cropped:
        pos = layout.position_ids.clone()
        if full_positions:
            hp, wp = (full_h + 1) // 2 * 2, (full_w + 1) // 2 * 2
            a, b, kind = layout.segments[-1]
            if kind != "video":
                raise RuntimeError("H3 tiled detail: the last layout segment is not the target image")
            window = window_grid(y0, pad_h // 2, x0, pad_w // 2, hp, wp)
            pos[a:b, 1:3] = window.repeat(frames, 1)
            if y0 % 2 or x0 % 2:
                note("odd", "H3 tiled detail: tiles at an odd latent cell get their full-canvas positions from the "
                            "same formula at half-patch offsets")
        if full_positions and cropped:
            # a cropped reference's rows take the full reference grid cropped to its window
            ref_segments = [s for s in layout.segments if s[2] == "ref_img"]
            seg_of = {}
            n = 0
            for i, r in enumerate(refs):
                if isinstance(r, dict) and r.get("kind") in ("image", "video", "video_audio"):
                    seg_of[i] = ref_segments[n]
                    n += 1
            for i, (_, (ry0, ry1, rx0, rx1)) in cropped.items():
                a, b, _ = seg_of[i]
                grid = window_grid(ry0, (ry1 - ry0) // 2, rx0, (rx1 - rx0) // 2,
                                   refs[i]["latent_h"], refs[i]["latent_w"])
                pos[a:b, 1:3] = grid
        layout.position_ids = pos
    out["layout"] = layout
    return out


def tile_conds(c, full_h, full_w, y0, y1, x0, x1, frames=1, full_positions=False, crop_refs=False, note=None):
    """Per-tile copy of the model kwargs."""
    out = {}
    for key, value in c.items():
        # crop only latent-shaped tensors ([B, C, H, W] or [B, C, T, H, W]) whose last two dims are the canvas
        # (masks, concat latents); lower-rank tensors such as text embeddings are never cropped by coincidence
        if torch.is_tensor(value) and value.ndim >= 4 and value.shape[-2] == full_h and value.shape[-1] == full_w:
            value = value[..., y0:y1, x0:x1]
        out[key] = value
    payload = out.get("minimax_payload")
    if isinstance(payload, dict) and payload.get("layout") is not None:
        # the cached position layout was built for the full canvas; the model rebuilds it for the tile
        payload = dict(payload)
        payload["layout"] = None
        out["minimax_payload"] = payload
    original = c.get("minimax_payload")
    if (full_positions or crop_refs) and isinstance(original, dict):
        tiled = tile_payload(original, c, frames, full_h, full_w, y0, y1, x0, x1, full_positions, crop_refs,
                             note or (lambda *a: None))
        if tiled is not None:
            out["minimax_payload"] = tiled
    return out


# ---- tile_gpus 'all': the tiles of one step on several GPUs ----

EXTRA_GPU_SPEED = 0.72  # speed of an extra GPU against the primary when ComfyUI has no speeds (5060 Ti vs 4060 Ti, H3)

# Debug only: H3_TILE_GPUS_FORCE=<device index> sends every tile of a split step to that GPU (for example 1 for
# cuda:1), so the same tiles can be compared on each card. Not for normal use.
FORCE_ENV = "H3_TILE_GPUS_FORCE"


def _to_device(value, device):
    """value moved to device (a separate function so the CPU tests can fake the devices)."""
    return value.to(device)


def round_preserved(values):
    """Round each value, keeping the rounded sum equal to the rounded sum (same rule as comfy.multigpu.round_preserved)."""
    floored = [int(v) for v in values]
    remainder = round(sum(values)) - sum(floored)
    order = sorted(range(len(values)), key=lambda i: values[i] - floored[i], reverse=True)
    for i in order[:remainder]:
        floored[i] += 1
    return floored


def assign_tiles(n_tiles, speeds):
    """Device position (index into speeds) for each tile, in tile order.

    Each device gets a share of the tiles in proportion to its speed (comfy.multigpu.load_balance_devices math),
    and the shares are interleaved: tile i goes to the device furthest behind its share after i tiles (ties go to
    the earlier device, so the primary). The same grid and speeds always give the same pattern.
    """
    total = float(sum(speeds))
    counts = round_preserved([n_tiles * s / total for s in speeds])
    taken = [0] * len(speeds)
    out = []
    for i in range(n_tiles):
        best = None
        for d, want in enumerate(counts):
            if taken[d] >= want:
                continue
            behind = want * (i + 1) - taken[d] * n_tiles  # (share after i + 1 tiles - tiles taken) * n_tiles
            if best is None or behind > best_behind:
                best, best_behind = d, behind
        out.append(best)
        taken[best] += 1
    return out


def tile_speeds(devices, multigpu_options):
    """Relative speed of each device for the tile split.

    ComfyUI's multigpu_options (relative_speed per device) are used when they give the devices different speeds.
    ComfyUI fills them with 1.0 for every device when no speeds were set, so equal speeds count as "not set" and the
    primary gets 1.0, each extra device EXTRA_GPU_SPEED.
    """
    default = [1.0] + [EXTRA_GPU_SPEED] * (len(devices) - 1)
    if not isinstance(multigpu_options, dict):
        return default
    try:
        speeds = [float(multigpu_options[d]["relative_speed"]) for d in devices]
    except (KeyError, TypeError, ValueError):
        return default
    if len(set(speeds)) < 2 or min(speeds) <= 0:
        return default
    return speeds


class _SplitCall:
    """What the calc_cond_batch wrapper hands to the tile code of one model call (via transformer_options).

    A plain object, not a dict, so ComfyUI's merge of transformer_options passes it on as it is.
    """
    __slots__ = ("clones", "hooks", "multigpu_options")

    def __init__(self, clones, hooks, multigpu_options):
        self.clones = clones  # {device: ModelPatcher}, primary first
        self.hooks = hooks
        self.multigpu_options = multigpu_options


def _move_conds(tile_c, device):
    """Copy of the tile kwargs with top-level tensors and lists of tensors on device (as core's cond_cat does)."""
    out = {}
    for key, value in tile_c.items():
        if torch.is_tensor(value):
            value = _to_device(value, device)
        elif isinstance(value, list) and value and all(torch.is_tensor(v) for v in value):
            value = [_to_device(v, device) for v in value]
        out[key] = value
    return out


def _device_transformer_options(model, call, primary, timestep, device):
    """transformer_options for one extra device, made from the dict this call received on the primary.

    Starting from the received dict keeps whatever an earlier model wrapper put in it. It is copied (nested dicts
    and lists, as core's merge does), so the primary's dict, which another thread reads, is never changed or cast.
    The copy's apply_hooks runs as in core's _handle_batch (it patches that copy's weights for the cond's hooks); the
    options it returns were already merged into the received dict on the primary for the same hooks, so only keys the
    received dict lacks are taken from it (taking all would list hook wrappers and patches twice).
    """
    import comfy.patcher_extension
    import comfy.samplers
    primary = primary if isinstance(primary, dict) else {}
    options = comfy.patcher_extension.merge_nested_dicts({}, primary)
    hook_options = model.current_patcher.apply_hooks(hooks=call.hooks)
    for key, value in (hook_options or {}).items():
        options.setdefault(key, value)
    for key in ("cond_or_uncond", "uuids"):
        if key in primary:
            options[key] = list(primary[key])
    sigmas = primary.get("sigmas")
    options["sigmas"] = _to_device(sigmas if torch.is_tensor(sigmas) else timestep, device)
    if torch.is_tensor(options.get("sample_sigmas")):
        options["sample_sigmas"] = _to_device(options["sample_sigmas"], device)
    options["multigpu_thread_device"] = device
    comfy.samplers.cast_transformer_options(options, device=device)
    return options


def _is_oom(exc, mm):
    check = getattr(mm, "is_oom", None)
    if check is not None:
        try:
            return bool(check(exc))
        except Exception:
            pass
    types = [getattr(torch.cuda, "OutOfMemoryError", None), getattr(mm, "OOM_EXCEPTION", None)]
    types = tuple(t for t in types if isinstance(t, type) and t is not Exception)
    return bool(types) and isinstance(exc, types)


def _cleanup_thread():
    try:
        import comfy.model_prefetch
    except ImportError:
        return
    cleanup = getattr(comfy.model_prefetch, "cleanup_malloc_graph", None)
    if cleanup is not None:
        cleanup()


def _copy_ready_event(pred):
    """On the worker, right after copying a prediction to the primary GPU: an event on the primary's current stream
    that completes when the copy is done (None for a tensor that is not on a GPU).

    The main thread makes its own stream wait for it (_wait_copy_ready) before blending, so the blend never reads a
    copy still in flight, and neither side stalls the CPU on the other GPU's running work.
    """
    if not pred.is_cuda:
        return None
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(pred.device))
    return event


def _wait_copy_ready(event, device):
    """On the main thread, before blending a tile from another GPU: the primary's current stream waits for its copy."""
    if event is not None:
        torch.cuda.current_stream(device).wait_event(event)


def _own_payload(tile_c):
    """tile_c with its own shallow copy of minimax_payload, so two threads never share one payload dict."""
    payload = tile_c.get("minimax_payload")
    if isinstance(payload, dict):
        tile_c["minimax_payload"] = dict(payload)
    return tile_c


class H3TiledDetailSteps:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "tile_below_sigma": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.01,
                                               "tooltip": "Steps starting at or below this sigma run tile by tile; 1.0 tiles every step (enlarged stages), 0 disables tiling. Six-step H3 Image schedule: 0.30 = last step, 0.60 = last two, 0.80 = last three. Qwen-Image-2.1 with lcm/simple at 8 steps: 0.80 = last five. Other schedules put their steps elsewhere; the console line 'Tiled step at sigma ...' shows them."}),
                "tile_size": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 32,
                                      "tooltip": "Tile edge in pixels. 0 = the model's native size: 4096 (16 MP) for MiniMax H3, 2048 (4 MP) for Qwen-Image-2.1, 4096 for other models."}),
                "min_overlap": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32,
                                        "tooltip": "Minimum overlap between neighbouring tiles in pixels, at most half the tile. Tiles are spread evenly, so the real overlap is at least this. 0 = a quarter of the tile (1024 for 4096 px tiles, 512 for 2048 px tiles)."}),
            },
            "optional": {
                "active_above_mp": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.5,
                                              "tooltip": "Canvases at or below this many megapixels run normally, with no tiling, so the node can stay in the workflow at every size. 0 = automatic: 1.5 tiles' area (about 24 MP with 4096 px tiles, 6 MP with 2048 px tiles)."}),
                "tile_positions": (["tile", "full canvas"], {"default": "tile",
                                                             "tooltip": "MiniMax H3 Image only. Where each tile sits for the model's position encoding. 'full canvas' gives every tile the positions it has in the whole picture; 'tile' is the original behaviour, each tile positioned as a picture of its own."}),
                "reference_images": (["whole", "crop to tile"], {"default": "whole",
                                                                 "tooltip": "MiniMax H3 Image only. What each tile sees of a reference image. 'crop to tile' gives it only the matching part of the reference latents whose aspect ratio matches the canvas (within 2 %); the text encoder's view of each picture stays whole. 'whole' is the original behaviour, every tile gets every reference whole."}),
                "tile_gpus": (["1", "all"], {"default": "1",
                                             "tooltip": "'all' runs the tiles of each tiled step on every GPU ComfyUI can see at the same time, so it needs two or more GPUs. It loads a second copy of the model on each extra GPU (more RAM and VRAM, and a slower first run), and it also turns on ComfyUI's own CFG split. '1' runs every tile on one GPU, as before."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model/patch"
    DESCRIPTION = ("Runs the late, low-noise sampling steps of MiniMax H3 Image, p-h3-image and Qwen-Image-2.1 on "
                   "overlapping tiles and blends them back into one latent each step.\n\n"
                   "tile_gpus 'all' shares the tiles of each step between two or more GPUs, with a copy of the model "
                   "on each extra GPU; the result is blended in the same order as on one GPU.")

    def patch(self, model, tile_below_sigma, tile_size, min_overlap, active_above_mp=0.0,
              tile_positions="tile", reference_images="whole", tile_gpus="1"):
        family, latent_px = model_profile(model)
        full_positions = tile_positions == "full canvas"
        crop_refs = reference_images == "crop to tile"
        tile_px = int(tile_size) if tile_size and tile_size > 0 else NATIVE_TILE_PX[family]
        overlap_px = int(min_overlap) if min_overlap and min_overlap > 0 else tile_px // 4
        tile = max(2, (tile_px // latent_px) // 2 * 2)
        overlap = max(2, min(overlap_px // latent_px, tile // 2) // 2 * 2)
        threshold = float(tile_below_sigma)
        if active_above_mp and active_above_mp > 0:
            min_cells = float(active_above_mp) * 1e6 / (latent_px * latent_px)
        else:
            min_cells = 1.5 * tile * tile
        minimax_options = family != "qwen_image21"  # unknown models keep the old behaviour

        previous = model.model_options.get("model_function_wrapper")

        # tile_gpus 'all': per-patched-model state, guarded by its lock
        split_key = "h3_tiled_detail_split_" + uuid.uuid4().hex if tile_gpus == "all" else None
        split_state = {"lock": threading.Lock(), "pool": None, "disabled": set(), "warned": set(), "device_locks": {}}

        def device_lock(device):
            # held by our worker while it runs a model copy. Limit: core's own pool thread does not take it, so if a
            # later calc_cond_batch wrapper turns one cond into two after ours ran, core can still run the second cond
            # on that copy at the same time as our worker; the lock only keeps two of OUR workers off one copy.
            with split_state["lock"]:
                return split_state["device_locks"].setdefault(device, threading.Lock())

        def warn_once(key, message, *args):
            # once per sampling run (the set is cleared when a new run starts)
            with split_state["lock"]:
                if key in split_state["warned"]:
                    return
                split_state["warned"].add(key)
            logging.warning(message, *args)

        def calc_cond_batch_wrapper(executor, model_, conds, x_in, timestep, model_options):
            """Hands the multi-GPU model copies to the tile code of this call when the call carries the whole step.

            Runs on the sampler thread; the model call itself may run on one of ComfyUI's pool threads, so the hand-off
            goes through a copy of model_options["transformer_options"], which core merges into each call's own.
            """
            clones = model_options.get("multigpu_clones")
            if not isinstance(clones, dict) or len(clones) < 2:
                return executor(model_, conds, x_in, timestep, model_options)
            pool = model_options.get("multigpu_thread_pool")
            with split_state["lock"]:
                if pool is not split_state["pool"]:
                    # ComfyUI makes a new thread pool for every sampling run: a GPU dropped after running out of
                    # memory, and the one-time warnings, start fresh in each run
                    split_state["pool"] = pool
                    split_state["disabled"].clear()
                    split_state["warned"].clear()
            entries = [cd for cl in conds if cl is not None for cd in cl]
            if len(entries) != 1:
                # two or more conds: core already gives them to different GPUs, each runs its tiles as usual
                return executor(model_, conds, x_in, timestep, model_options)
            cond = entries[0]
            if not isinstance(cond, dict) or "default" in cond or "gligen" in cond:
                return executor(model_, conds, x_in, timestep, model_options)
            if cond.get("control") is not None:
                warn_once("control", "Tiled detail: tile_gpus 'all' keeps the tiles on one GPU when a ControlNet is used")
                return executor(model_, conds, x_in, timestep, model_options)
            new_options = dict(model_options)
            options = dict(model_options.get("transformer_options") or {})
            options[split_key] = _SplitCall(clones, cond.get("hooks"), model_options.get("multigpu_options"))
            new_options["transformer_options"] = options
            return executor(model_, conds, x_in, timestep, new_options)

        def wrapper(apply_model, args):
            def tiled_apply(x, t, **c):
                sigma = float(t.flatten()[0])
                shapes = c.get("latent_shapes")
                packed = None  # original stream shapes when x is a packed audio+video latent
                if x.ndim == 3 and isinstance(shapes, (list, tuple)) and len(shapes) >= 2:
                    if sigma > threshold:
                        return apply_model(x, t, **c)
                    reason = packed_skip_reason(x, shapes, c.get("minimax_payload"))
                    if reason is not None:
                        logging.warning("Tiled detail: not tiling this step: %s", reason)
                        return apply_model(x, t, **c)
                    packed = shapes
                    full_h, full_w = int(shapes[0][-2]), int(shapes[0][-1])
                elif x.ndim in (4, 5):
                    full_h, full_w = x.shape[-2], x.shape[-1]
                else:
                    if sigma <= threshold:
                        logging.warning("Tiled detail: not tiling this step: the input is a %d-D tensor, "
                                        "neither a picture latent nor a valid packed latent", x.ndim)
                    return apply_model(x, t, **c)
                if sigma > threshold or full_h * full_w <= min_cells or (full_h <= tile and full_w <= tile):
                    return apply_model(x, t, **c)

                ys, th = tile_starts(full_h, tile, overlap)
                xs, tw = tile_starts(full_w, tile, overlap)
                logging.info("Tiled step at sigma %.3f: %d x %d tiles of %d x %d px",
                             sigma, len(xs), len(ys), tw * latent_px, th * latent_px)

                seen = set()
                seen_lock = threading.Lock()

                def note(key, message, *args):
                    # each message once per model call, not once per tile
                    with seen_lock:
                        if key in seen:
                            return
                        seen.add(key)
                    (logging.warning if key in ("import", "text", "cond") else logging.info)(message, *args)

                if packed is not None and (full_positions or crop_refs):
                    note("packed", "H3 tiled detail: tile_positions 'full canvas' and reference_images 'crop to tile' "
                                   "are not available for the audio+video model (p-h3-image) yet; using the defaults")
                if (full_positions or crop_refs) and not minimax_options:
                    note("family", "Tiled detail: tile_positions 'full canvas' and reference_images 'crop to tile' "
                                   "are only for MiniMax H3 Image; using the defaults")
                options = minimax_options and x.ndim == 5 and (full_positions or crop_refs)
                frames = int(x.shape[2]) if x.ndim == 5 else 1
                n_tiles = len(xs) * len(ys)
                tiles = [(iy, ix, y0, x0) for iy, y0 in enumerate(ys) for ix, x0 in enumerate(xs)]
                streams = unpack_streams(x, packed) if packed is not None else None
                acc = {}  # blend buffers, made from the first prediction

                def tile_input(y0, x0):
                    """(model input, kwargs, packed stream shapes or None) of the tile at (y0, x0)."""
                    y1, x1 = y0 + th, x0 + tw
                    if packed is not None:
                        tile_c = tile_conds(c, full_h, full_w, y0, y1, x0, x1)
                        tile_shapes = [torch.Size(list(packed[0][:3]) + [th, tw])] + [torch.Size(s) for s in packed[1:]]
                        tile_c["latent_shapes"] = tile_shapes
                        return pack_streams([streams[0][..., y0:y1, x0:x1]] + streams[1:]), tile_c, tile_shapes
                    if options:
                        tile_c = tile_conds(c, full_h, full_w, y0, y1, x0, x1, frames, full_positions, crop_refs, note)
                    else:
                        tile_c = tile_conds(c, full_h, full_w, y0, y1, x0, x1)
                    return x[..., y0:y1, x0:x1], tile_c, None

                def blend(iy, ix, y0, x0, pred, tile_shapes):
                    """Adds one tile's prediction to the canvas. Tiles must arrive in tile order."""
                    y1, x1 = y0 + th, x0 + tw
                    if packed is not None:
                        parts = unpack_streams(pred, tile_shapes)
                        if not acc:
                            acc["out"] = torch.zeros(tuple(streams[0].shape), device=pred.device, dtype=pred.dtype)
                            acc["total"] = torch.zeros((full_h, full_w), device=pred.device, dtype=pred.dtype)
                            acc["wy"] = axis_weights(ys, th, pred.device, pred.dtype)
                            acc["wx"] = axis_weights(xs, tw, pred.device, pred.dtype)
                            acc["others"] = [torch.zeros_like(p) for p in parts[1:]]  # running sum of the other streams
                        weight = acc["wy"][iy][:, None] * acc["wx"][ix][None, :]
                        acc["out"][..., y0:y1, x0:x1] += parts[0] * weight
                        acc["total"][y0:y1, x0:x1] += weight
                        for a, p in zip(acc["others"], parts[1:]):
                            a += p
                    else:
                        if not acc:
                            acc["out"] = torch.zeros(tuple(x.shape), device=pred.device, dtype=pred.dtype)
                            acc["total"] = torch.zeros((full_h, full_w), device=pred.device, dtype=pred.dtype)
                            acc["wy"] = axis_weights(ys, th, pred.device, pred.dtype)
                            acc["wx"] = axis_weights(xs, tw, pred.device, pred.dtype)
                        weight = acc["wy"][iy][:, None] * acc["wx"][ix][None, :]
                        acc["out"][..., y0:y1, x0:x1] += pred * weight
                        acc["total"][y0:y1, x0:x1] += weight

                progress = start_step_progress(c, sigma, n_tiles)
                started = time.perf_counter()
                clock = {"done": 0, "tile_started": started}

                def tile_done(seconds=None, device=None):
                    """Log line and progress bar for one blended tile (main thread only)."""
                    clock["done"] += 1
                    done = clock["done"]
                    now = time.perf_counter()
                    line = "Tile %d/%d at sigma %.3f: %.1f s" % (
                        done, n_tiles, sigma, now - clock["tile_started"] if seconds is None else seconds)
                    if device is not None:
                        line += " on %s" % device
                    if done < n_tiles:
                        line += ", about %s left in this step" % format_duration(
                            (now - started) / done * (n_tiles - done))
                    logging.info(line)
                    clock["tile_started"] = now
                    if progress is not None:
                        # may raise ComfyUI's interrupt exception (Cancel); let it propagate
                        progress[0].update_absolute(progress[1] * n_tiles + done, progress[2] * n_tiles)

                plan = split_plan(c, n_tiles, apply_model) if split_key is not None else None
                if plan is None:
                    for iy, ix, y0, x0 in tiles:
                        tile_x, tile_c, tile_shapes = tile_input(y0, x0)
                        pred = apply_model(tile_x, t, **tile_c)
                        del tile_x
                        blend(iy, ix, y0, x0, pred, tile_shapes)
                        if pred.is_cuda:
                            # wait for this tile's GPU work, so its time and the bar are not ahead of it
                            torch.cuda.synchronize(pred.device)
                        del pred
                        tile_done()
                else:
                    run_split(plan, apply_model, x, t, c, sigma, tiles, tile_input, blend, tile_done)
                out, total = acc["out"], acc["total"]
                if packed is not None:
                    # video: the blend; audio and any other stream: plain mean over the tiles
                    # in place, so packing makes the only extra full-size copy
                    out.div_(total)
                    return pack_streams([out] + [a.div_(n_tiles) for a in acc["others"]])
                return out / total

            # the earlier wrapper stays outermost: it sees the full canvas as it would without this node
            if previous is not None:
                return previous(tiled_apply, args)
            return tiled_apply(args["input"], args["timestep"], **args["c"])

        def split_plan(c, n_tiles, apply_model):
            """(call, devices, assignment) when this call's tiles are shared between GPUs, else None."""
            options = c.get("transformer_options")
            call = options.get(split_key) if isinstance(options, dict) else None
            if not isinstance(call, _SplitCall):
                return None  # no copies, or core gave the conds to different GPUs
            devices = list(call.clones)
            home = devices[0]
            if options.get("multigpu_thread_device", home) != home:
                return None
            # a node after this one that set its own model_function_wrapper and chains ours hands us its wrapped
            # function; the extra GPU would call the copy's plain apply_model and skip that wrapper, so stay on one GPU
            home_model = getattr(call.clones[home], "model", None)
            if home_model is None or apply_model != getattr(home_model, "apply_model", None):
                warn_once("wrapped", "Tiled detail: tile_gpus 'all' keeps the tiles on one GPU: a later node wraps the "
                                     "model call, and its wrapper would not run on the other GPUs")
                return None
            with split_state["lock"]:
                usable = [home] + [d for d in devices[1:] if d not in split_state["disabled"]]
            forced = os.environ.get(FORCE_ENV, "").strip()
            if forced:
                match = [d for d in usable if str(getattr(d, "index", None)) == forced]
                if match:
                    assignment = [usable.index(match[0])] * n_tiles
                    warn_once("force", "Tiled detail: %s=%s: every tile of a split step runs on %s (debug)",
                              FORCE_ENV, forced, match[0])
                    return call, usable, assignment
                warn_once("force-missing", "Tiled detail: %s=%s matches no GPU in use (%s); ignored",
                          FORCE_ENV, forced, ", ".join(str(d) for d in usable))
            if len(usable) < 2:
                return None
            assignment = assign_tiles(n_tiles, tile_speeds(usable, call.multigpu_options))
            if all(a == 0 for a in assignment):
                return None
            return call, usable, assignment

        def run_split(plan, apply_model, x, t, c, sigma, tiles, tile_input, blend, tile_done):
            """Runs the tiles on several GPUs and blends them in tile order on this thread.

            Tiles of the primary GPU run here; each extra GPU gets one worker thread for this call. Predictions are
            blended as soon as every earlier tile is back. No GPU starts a tile more than `window` tiles ahead of the
            next tile to blend, so at most about `window` predictions wait on the primary GPU at any time.
            """
            import comfy.model_management as mm
            call, devices, assignment = plan
            home = devices[0]
            n_tiles = len(tiles)
            # 2 tiles per GPU: each GPU can have one tile running and one finished tile waiting for its turn, which
            # covers the gaps of the interleaved assignment (a GPU's next tile is at most 3 places on for 1 : 0.72)
            window = 2 * len(devices)
            logging.info("Tiled step at sigma %.3f: tiles per GPU: %s", sigma, ", ".join(
                "%s %d" % (d, sum(1 for a in assignment if a == k)) for k, d in enumerate(devices)))
            home_todo = [i for i, a in enumerate(assignment) if a == 0]  # a heap: lowest tile first
            per_device = {d: [i for i, a in enumerate(assignment) if a == k] for k, d in enumerate(devices) if k > 0}
            results = queue.Queue()
            stop = threading.Event()
            turn = threading.Condition()
            blended = [0]  # next tile to blend, as the workers see it (guarded by `turn`)
            primary_options = c.get("transformer_options")  # as this call received it, after any earlier wrapper

            def wait_turn(i):
                """Blocks until tile i is inside the window. False when the step stops or is cancelled."""
                with turn:
                    while i >= blended[0] + window:
                        if stop.is_set() or mm.processing_interrupted():
                            return False
                        turn.wait(0.1)  # woken by every blend; the timeout only rechecks Cancel
                return not (stop.is_set() or mm.processing_interrupted())

            def worker(device, indices):
                # mirrors core's MultiGPUThreadPool._worker_loop and _handle_batch for this device
                try:
                    with torch.no_grad():
                        try:
                            mm.set_torch_device(device)
                            model = call.clones[device].model
                            lock = device_lock(device)
                            with lock:  # apply_hooks patches this copy's weights: never while another worker runs it
                                dev_options = _device_transformer_options(model, call, primary_options, t, device)
                            t_dev = _to_device(t, device)
                        except Exception as e:
                            # out of memory before the first tile: the same fallback as during a tile
                            results.put(("oom", device, list(indices)) if _is_oom(e, mm)
                                        else ("error", device, None, e, "extra"))
                            return
                        for pos, i in enumerate(indices):
                            if not wait_turn(i):
                                results.put(("stopped", device))
                                return
                            started = time.perf_counter()
                            phase = "input"  # building the tile input reads (and for p-h3-image allocates on) the primary
                            try:
                                tile_x, tile_c, tile_shapes = tile_input(tiles[i][2], tiles[i][3])
                                _own_payload(tile_c)
                                phase = "extra"
                                tile_c = _move_conds(tile_c, device)
                                tile_c["transformer_options"] = dev_options
                                with lock:
                                    pred_dev = model.apply_model(_to_device(tile_x, device), t_dev, **tile_c)
                                del tile_x, tile_c
                                if pred_dev.is_cuda:
                                    torch.cuda.synchronize(pred_dev.device)  # the tile's time is this GPU's own work
                                phase = "copy"  # the copy allocates on the primary
                                pred = _to_device(pred_dev, home)
                                ready = _copy_ready_event(pred)
                                del pred_dev
                            except Exception as e:
                                if phase == "extra" and _is_oom(e, mm):
                                    results.put(("oom", device, indices[pos:]))
                                else:
                                    results.put(("error", device, i, e, phase))
                                return
                            results.put(("tile", device, i, pred, tile_shapes, time.perf_counter() - started, ready))
                            del pred, ready
                    results.put(("done", device))
                except BaseException as e:  # InterruptProcessingException is a BaseException
                    results.put(("error", device, None, e, "extra"))
                finally:
                    _cleanup_thread()

            def raise_interrupt():
                mm.throw_exception_if_processing_interrupted()
                raise mm.InterruptProcessingException()

            pending = {}  # tile index -> (prediction on the primary GPU, stream shapes, seconds, device, copy event)
            live = set()

            def handle(message):
                kind, device = message[0], message[1]
                if kind == "tile":
                    _, _, i, pred, tile_shapes, seconds, ready = message
                    pending[i] = (pred, tile_shapes, seconds, device, ready)
                    return
                live.discard(device)
                if kind == "oom":
                    rest = message[2]
                    with split_state["lock"]:
                        split_state["disabled"].add(device)
                    warn_once("oom:%s" % device, "Tiled detail: out of memory on %s; its %d remaining tile(s) of this "
                              "step run on %s, and %s takes no more tiles in this run", device, len(rest), home, device)
                    for i in rest:
                        heapq.heappush(home_todo, i)
                elif kind == "stopped":
                    if not stop.is_set():
                        stop.set()
                        raise_interrupt()
                elif kind == "error":
                    stop.set()
                    _, _, i, exc, phase = message
                    if not isinstance(exc, Exception):
                        raise exc  # Cancel and other BaseExceptions as they are
                    where = "tile %d/%d" % (i + 1, n_tiles) if i is not None else "setup"
                    if phase == "extra":
                        raise RuntimeError("Tiled detail: %s on %s failed: %s: %s"
                                           % (where, device, type(exc).__name__, exc)) from exc
                    doing = "building its input" if phase == "input" else "copying its result back"
                    raise RuntimeError("Tiled detail: %s of %s failed on the primary GPU %s while %s: %s: %s"
                                       % (where, device, home, doing, type(exc).__name__, exc)) from exc

            threads = []
            try:
                for device, indices in per_device.items():
                    if indices:
                        thread = threading.Thread(target=worker, args=(device, indices), daemon=True,
                                                  name="H3TiledDetail %s" % device)
                        live.add(device)
                        threads.append(thread)
                        thread.start()
                next_blend = 0
                while next_blend < n_tiles:
                    while True:  # every result that is already back
                        try:
                            handle(results.get_nowait())
                        except queue.Empty:
                            break
                    if next_blend in pending:
                        while next_blend in pending:
                            pred, tile_shapes, seconds, device, ready = pending.pop(next_blend)
                            _wait_copy_ready(ready, home)
                            iy, ix, y0, x0 = tiles[next_blend]
                            blend(iy, ix, y0, x0, pred, tile_shapes)
                            del pred, ready
                            next_blend += 1
                            tile_done(seconds, device)
                        with turn:
                            blended[0] = next_blend
                            turn.notify_all()
                    if next_blend >= n_tiles:
                        break
                    if mm.processing_interrupted():
                        stop.set()
                        raise_interrupt()
                    if home_todo and home_todo[0] < next_blend + window:
                        i = heapq.heappop(home_todo)
                        started = time.perf_counter()
                        tile_x, tile_c, tile_shapes = tile_input(tiles[i][2], tiles[i][3])
                        pred = apply_model(tile_x, t, **_own_payload(tile_c))
                        del tile_x, tile_c
                        if pred.is_cuda:
                            torch.cuda.synchronize(pred.device)
                        pending[i] = (pred, tile_shapes, time.perf_counter() - started, home, None)
                        del pred
                    elif live:
                        handle(results.get())
                    else:
                        raise RuntimeError("Tiled detail: tile %d/%d never came back from a GPU" % (next_blend + 1, n_tiles))
            finally:
                stop.set()
                with turn:
                    turn.notify_all()
                for thread in threads:
                    thread.join()

        patched = model.clone()
        patched.set_model_unet_function_wrapper(wrapper)
        if split_key is not None:
            patched = prepare_tile_gpus(patched, split_key, calc_cond_batch_wrapper)
        return (patched,)


def prepare_tile_gpus(patched, key, calc_cond_batch_wrapper):
    """The patched model with a copy on every extra GPU for tile_gpus 'all', or `patched` unchanged on any failure.

    The tile wrapper is already set on `patched`. The calc_cond_batch wrapper goes on next, then
    create_multigpu_deepclones clones `patched`, so the returned main patcher and its copies (match_multigpu_clones
    clones the main patcher onto each copy's model) all carry both wrappers. The sampler matches the copies to the
    main patcher again before each run.
    """
    try:
        import comfy.model_management
        import comfy.multigpu
        import comfy.patcher_extension
        devices = comfy.model_management.get_all_torch_devices()
        if len(devices) < 2:
            raise RuntimeError("ComfyUI sees %d GPU" % len(devices))
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.CALC_COND_BATCH, key, calc_cond_batch_wrapper)
        try:
            out = comfy.multigpu.create_multigpu_deepclones(patched, max_gpus=len(devices), reuse_loaded=True)
            copies = out.get_additional_models_with_key("multigpu")
            if not copies:
                raise RuntimeError("no model copy was made on another GPU")
        except BaseException:
            patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.CALC_COND_BATCH, key)
            raise
    except Exception as e:
        logging.warning("Tiled detail: tile_gpus 'all' is not available (%s: %s); the tiles run on one GPU",
                        type(e).__name__, e)
        return patched
    logging.info("Tiled detail: tile_gpus 'all': model copies on %s", ", ".join(str(m.load_device) for m in copies))
    return out


def add_audio_part(latent_format, samples):
    """`samples` with the empty audio part an audio+video H3 model needs, or unchanged when it is not needed.

    ComfyUI adds that part only to an all-zero starting latent (comfy.sample.fix_empty_latent_channels). A latent
    from VAE Encode has picture content, so it reaches an audio+video model (p-h3-image) without the part and the
    model fails ("index 1 is out of bounds"). This calls the model's own `fix_empty_latent`, which keeps the
    picture and adds zero audio of the matching length.
    """
    if getattr(samples, "is_nested", False) or samples.ndim != 5:
        return samples
    if type(latent_format).__name__ != "MiniMaxH3AV" or not hasattr(latent_format, "fix_empty_latent"):
        return samples
    if samples.shape[1] < 24:
        return samples
    return latent_format.fix_empty_latent(samples)


class H3LatentAddAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The model the latent will be sampled with. Only the audio+video H3 model (p-h3-image) needs the audio part; for any other model the latent passes through unchanged."}),
                "samples": ("LATENT", {"tooltip": "A picture latent, for example from VAE Encode."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "add"
    CATEGORY = "latent/minimax"
    DESCRIPTION = ("Gives a picture latent (for example from VAE Encode) the empty audio part that p-h3-image needs, so it "
                   "can be sampled with p-h3-image, for example in stage 2 of a two-stage workflow. Latents for other models "
                   "and latents that already have the part pass through unchanged.")

    def add(self, model, samples):
        latent_format = model.get_model_object("latent_format")
        new = add_audio_part(latent_format, samples["samples"])
        if new is samples["samples"]:
            return (samples,)
        # a plain noise_mask stays as it is: the sampler applies it to the picture and fully denoises the audio part
        out = dict(samples)
        out["samples"] = new
        return (out,)


NODE_CLASS_MAPPINGS = {"H3TiledDetailSteps": H3TiledDetailSteps, "H3LatentAddAudio": H3LatentAddAudio}
NODE_DISPLAY_NAME_MAPPINGS = {"H3TiledDetailSteps": "Tiled Detail Steps (H3, Qwen Image 2.1)", "H3LatentAddAudio": "H3 Latent Add Audio (p-h3-image)"}
