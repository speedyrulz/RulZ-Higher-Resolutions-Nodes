"""H3 Tiled Detail Steps: a ComfyUI model patch for MiniMax H3 Image at very large sizes.

Sampling steps whose sigma is at or below `tile_below_sigma` are evaluated on overlapping
tiles of the latent instead of on the whole canvas. Each tile goes through the model as an
image of its own, so the transformer works at its native token spacing. The tile predictions
are blended back into ONE latent before the sampler takes its step, so every step still
updates a single shared canvas and tiles cannot drift apart.

Steps above the threshold run on the full canvas as usual; that is where layout is decided.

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

LATENT_PX = 16  # H3 VAE: one latent cell is 16x16 pixels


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


def tile_conds(c, full_h, full_w, y0, y1, x0, x1):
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
    return out


class H3TiledDetailSteps:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "tile_below_sigma": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.01,
                                               "tooltip": "Steps starting at or below this sigma run tile by tile. 0.30 = last step, 0.60 = last two, 0.80 = last three (six-step H3 Image schedule). 0 disables tiling."}),
                "tile_size": ("INT", {"default": 4096, "min": 1024, "max": 8192, "step": 32,
                                      "tooltip": "Tile edge in pixels. 4096 is the model's 16 MP sweet spot."}),
                "min_overlap": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 32,
                                        "tooltip": "Minimum overlap between neighbouring tiles in pixels. Tiles are spread evenly, so the real overlap is at least this."}),
            },
            "optional": {
                "active_above_mp": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 1000.0, "step": 0.5,
                                              "tooltip": "Canvases at or below this many megapixels run normally, with no tiling. The model's own range ends at about 20 MP, so the node can stay in the workflow at every size."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model/patch/minimax"
    DESCRIPTION = "Runs the late, low-noise sampling steps of MiniMax H3 Image on overlapping tiles and blends them back into one latent each step."

    def patch(self, model, tile_below_sigma, tile_size, min_overlap, active_above_mp=24.0):
        tile = max(2, (tile_size // LATENT_PX) // 2 * 2)
        overlap = max(2, min(min_overlap // LATENT_PX, tile // 2) // 2 * 2)
        threshold = float(tile_below_sigma)
        min_cells = float(active_above_mp) * 1e6 / (LATENT_PX * LATENT_PX)

        previous = model.model_options.get("model_function_wrapper")

        def wrapper(apply_model, args):
            def tiled_apply(x, t, **c):
                sigma = float(t.flatten()[0])
                full_h, full_w = x.shape[-2], x.shape[-1]
                if sigma > threshold or full_h * full_w <= min_cells or (full_h <= tile and full_w <= tile):
                    return apply_model(x, t, **c)

                ys, th = tile_starts(full_h, tile, overlap)
                xs, tw = tile_starts(full_w, tile, overlap)
                logging.info("H3 tiled step at sigma %.3f: %d x %d tiles of %d x %d px",
                             sigma, len(xs), len(ys), tw * LATENT_PX, th * LATENT_PX)

                n_tiles = len(xs) * len(ys)
                progress = start_step_progress(c, sigma, n_tiles)
                done = 0
                started = time.perf_counter()
                tile_started = started
                out = None
                total = None
                wy = wx = None
                for iy, y0 in enumerate(ys):
                    for ix, x0 in enumerate(xs):
                        y1, x1 = y0 + th, x0 + tw
                        pred = apply_model(x[..., y0:y1, x0:x1], t, **tile_conds(c, full_h, full_w, y0, y1, x0, x1))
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
                        line = "H3 tile %d/%d at sigma %.3f: %.1f s" % (done, n_tiles, sigma, now - tile_started)
                        if done < n_tiles:
                            line += ", about %s left in this step" % format_duration(
                                (now - started) / done * (n_tiles - done))
                        logging.info(line)
                        tile_started = now
                        if progress is not None:
                            # may raise ComfyUI's interrupt exception (Cancel); let it propagate
                            progress[0].update_absolute(progress[1] * n_tiles + done, progress[2] * n_tiles)
                return out / total

            # the earlier wrapper stays outermost: it sees the full canvas as it would without this node
            if previous is not None:
                return previous(tiled_apply, args)
            return tiled_apply(args["input"], args["timestep"], **args["c"])

        patched = model.clone()
        patched.set_model_unet_function_wrapper(wrapper)
        return (patched,)


NODE_CLASS_MAPPINGS = {"H3TiledDetailSteps": H3TiledDetailSteps}
NODE_DISPLAY_NAME_MAPPINGS = {"H3TiledDetailSteps": "H3 Tiled Detail Steps"}
