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
"""

import logging
import math
import time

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
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model/patch"
    DESCRIPTION = ("Runs the late, low-noise sampling steps of MiniMax H3 Image, p-h3-image and Qwen-Image-2.1 on "
                   "overlapping tiles and blends them back into one latent each step.")

    def patch(self, model, tile_below_sigma, tile_size, min_overlap, active_above_mp=0.0,
              tile_positions="tile", reference_images="whole"):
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

                def note(key, message, *args):
                    # each message once per model call, not once per tile
                    if key not in seen:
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
                progress = start_step_progress(c, sigma, n_tiles)
                done = 0
                started = time.perf_counter()
                tile_started = started
                out = None
                total = None
                wy = wx = None
                if packed is not None:
                    streams = unpack_streams(x, packed)
                    others = None  # running sum of every stream after the video
                for iy, y0 in enumerate(ys):
                    for ix, x0 in enumerate(xs):
                        y1, x1 = y0 + th, x0 + tw
                        if packed is not None:
                            tile_c = tile_conds(c, full_h, full_w, y0, y1, x0, x1)
                            tile_shapes = [torch.Size(list(packed[0][:3]) + [th, tw])] + [torch.Size(s) for s in packed[1:]]
                            tile_c["latent_shapes"] = tile_shapes
                            tile_x = pack_streams([streams[0][..., y0:y1, x0:x1]] + streams[1:])
                            pred = apply_model(tile_x, t, **tile_c)
                            del tile_x
                            parts = unpack_streams(pred, tile_shapes)
                            if out is None:
                                out = torch.zeros(tuple(streams[0].shape), device=pred.device, dtype=pred.dtype)
                                total = torch.zeros((full_h, full_w), device=pred.device, dtype=pred.dtype)
                                wy = axis_weights(ys, th, pred.device, pred.dtype)
                                wx = axis_weights(xs, tw, pred.device, pred.dtype)
                                others = [torch.zeros_like(p) for p in parts[1:]]
                            weight = wy[iy][:, None] * wx[ix][None, :]
                            out[..., y0:y1, x0:x1] += parts[0] * weight
                            total[y0:y1, x0:x1] += weight
                            for acc, p in zip(others, parts[1:]):
                                acc += p
                            del parts
                        else:
                            if options:
                                tile_c = tile_conds(c, full_h, full_w, y0, y1, x0, x1, frames, full_positions, crop_refs, note)
                            else:
                                tile_c = tile_conds(c, full_h, full_w, y0, y1, x0, x1)
                            pred = apply_model(x[..., y0:y1, x0:x1], t, **tile_c)
                            if out is None:
                                out = torch.zeros(tuple(x.shape), device=pred.device, dtype=pred.dtype)
                                total = torch.zeros((full_h, full_w), device=pred.device, dtype=pred.dtype)
                                wy = axis_weights(ys, th, pred.device, pred.dtype)
                                wx = axis_weights(xs, tw, pred.device, pred.dtype)
                            weight = wy[iy][:, None] * wx[ix][None, :]
                            out[..., y0:y1, x0:x1] += pred * weight
                            total[y0:y1, x0:x1] += weight
                        if pred.is_cuda:
                            # wait for this tile's GPU work, so its time and the bar are not ahead of it
                            torch.cuda.synchronize(pred.device)
                        del pred
                        done += 1
                        now = time.perf_counter()
                        line = "Tile %d/%d at sigma %.3f: %.1f s" % (done, n_tiles, sigma, now - tile_started)
                        if done < n_tiles:
                            line += ", about %s left in this step" % format_duration(
                                (now - started) / done * (n_tiles - done))
                        logging.info(line)
                        tile_started = now
                        if progress is not None:
                            # may raise ComfyUI's interrupt exception (Cancel); let it propagate
                            progress[0].update_absolute(progress[1] * n_tiles + done, progress[2] * n_tiles)
                if packed is not None:
                    # video: the blend; audio and any other stream: plain mean over the tiles
                    # in place, so packing makes the only extra full-size copy
                    out.div_(total)
                    return pack_streams([out] + [acc.div_(n_tiles) for acc in others])
                return out / total

            # the earlier wrapper stays outermost: it sees the full canvas as it would without this node
            if previous is not None:
                return previous(tiled_apply, args)
            return tiled_apply(args["input"], args["timestep"], **args["c"])

        patched = model.clone()
        patched.set_model_unet_function_wrapper(wrapper)
        return (patched,)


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
