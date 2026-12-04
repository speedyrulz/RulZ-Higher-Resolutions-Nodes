# Plan: Qwen-Image-2.1 Turbo support

Goal: render very large images (100 MP and up) with Qwen-Image-2.1 Turbo in ComfyUI, using this pack's tiled-step node, on a 16 GB card.

Status: built and tested on a GPU (RTX 4060 Ti 16 GB, 2026-12-04): both example workflows pass on 16 GB with no visible seams. Results are in the README (Tested results, Qwen-Image-2.1 results). Open: tune the denoise of the enlarged stages, which soften mid-sized structure.

## Starting point

- **Model:** `qwen_image_2.1_turbo_*.safetensors` (Comfy-Org/Qwen-Image-2.1), `qwen3vl_8b_*` text encoder (`CLIPLoader`, type `qwen_image`), `qwen_image_2.1_vae_bf16.safetensors`.
- **Sampling:** `KSampler`, sampler `lcm`, scheduler `simple`, 8 steps, cfg 1.
- **Sigmas this gives:** Qwen-Image-2.1's model sampling uses a fixed shift of `0.69` (`comfy/supported_models.py`), not one that changes with image size, so `simple` with 8 steps is always `1.0, 0.933, 0.857, 0.769, 0.666, 0.545, 0.399, 0.222, 0` (worked out with ComfyUI's `flux_time_shift` and `simple_scheduler`). A `ModelSampling*` node in the workflow would change these; the node's console line `Tiled step at sigma ...` shows the real values.
- **Native size:** about 4 MP (2048 x 2048), per the model card and the official ComfyUI template.

## What ComfyUI's Qwen-Image-2.1 code means for tiling

Read from ComfyUI's source (`comfy/ldm/qwen_image21/model.py`, `comfy/model_base.py`, `comfy/supported_models.py`, `comfy/latent_formats.py`, `comfy_extras/nodes_qwen.py`; checkout of 2026-12-03):

| Fact | Effect on the node |
| --- | --- |
| Latent is `[B, 64, H/16, W/16]` (4-D, `spacial_downscale_ratio = 16`) | The node's existing 4-D path and `LATENT_PX = 16` already fit. |
| One token per latent cell (no 2x2 patching) | A 2048 px Qwen tile is 16,384 tokens, the same as a 4096 px H3 tile. Full canvases cost 4x the tokens of H3 at the same size. |
| Image positions are centred on the target canvas | Each tile is positioned as a picture of its own, which is the node's default (`tile_positions = tile`). The H3 `full canvas` option does not apply. |
| Text (and reference) tokens form a prefix whose K/V is cached per sampling run, keyed on prompt and **target shape** | All tiles in one step have the same shape, so they share one cache entry; a run that mixes full-canvas and tiled steps refills it once when it switches. Should work as is; if something looks wrong, `Qwen Image 2.1 Cache` with `device = off` rules the cache out. |
| Reference images for edits come in as `ref_latents` (a list), not canvas-shaped tensors | The node passes them whole to every tile. Edits are out of scope for the first version (see Later). |
| The shift is fixed at `0.69` | The sigma values below are the same at every image size. |

## Rendering approach (multi-stage, every enlarged stage fully tiled)

A full-canvas step stops fitting on 16 GB somewhere around 25 MP (estimate from the H3 runs: H3 passed at 97k tokens and failed at 195k; Qwen at 25 MP is about 98k tokens), and composition is likely to suffer well before that. So:

Each stage is a `KSampler` with `lcm` / `simple`; in the enlarged stages, `steps` and `denoise` pick which part of the 8-step schedule runs (ComfyUI builds a schedule of `steps / denoise` steps and runs its last `steps`):

| Stage | Size | KSampler | Sigmas run | Tiles (2048 px) | Tile evaluations |
| --- | --- | --- | --- | --- | --- |
| 1, composition | 2048 x 2048 (4.2 MP) | 8 steps, denoise 1.0 | all eight | none: the node passes it through (below `active_above_mp`) | 0 |
| 2 | enlarge 2x (lanczos) to 4096 x 4096 (16.8 MP) | 4 steps, denoise 0.5 | `0.666, 0.545, 0.399, 0.222` | 3 x 3 | 36 |
| 3 | enlarge 2.5x to 10240 x 10240 (104.9 MP) | 3 steps, denoise 0.375 | `0.545, 0.399, 0.222` | 7 x 7 | 147 |

Stages 2 and 3 each start from **VAE Encode** of the enlarged image and use `tile_below_sigma = 1.0`, so every step runs on tiles.

For about 400 MP, stage 3 goes 2x to 8192 x 8192 (67 MP, 5 x 5 tiles, 75 tile evaluations) and a stage 4 goes 2.5x to 20480 x 20480 (419 MP, 13 x 13 tiles) with 2 steps at denoise 0.25 (`0.399, 0.222`: 338 tile evaluations).

Tile counts assume `tile_size = 2048`, `min_overlap = 512`. The denoise of each stage is a first guess and the main thing to tune: more denoise adds more new detail but can change the picture and draw new objects in empty areas; less keeps the enlarged picture closer.

Stages 2 and up use a subject-free prompt for the tiles (as the H3 two-stage workflows do), since every tile sees the whole prompt.

## Code changes

1. **Latent scale from the model.** Read `latent_format.spacial_downscale_ratio` from the patched model instead of the hard-coded `LATENT_PX = 16`; fall back to 16 when it is missing. Same value for both models today, but keeps px-based settings correct for any future model.
2. **Tile size default per model.** `tile_size = 0` means "the model's native size": 4096 for MiniMax H3 Image, 2048 for Qwen-Image-2.1 (detected from the latent format's class name), 4096 otherwise. Existing workflows that store 4096 keep it.
3. **Automatic settings.** `tile_size`, `min_overlap` and `active_above_mp` accept `0` for automatic: the native tile, a quarter of the tile, and 1.5 tiles' area. Their minimums are now `0`, so any tile size can be set by hand.
4. **Generic names in logs and docs.** Log lines read `Tiled step at sigma ...` and `Tile 7/49 ...`. The node gets a generic display name; its class id stays `H3TiledDetailSteps` so saved workflows keep loading.
5. **MiniMax-only options stay MiniMax-only.** `tile_positions = full canvas` and `reference_images = crop to tile` log a note and fall back to defaults on any non-MiniMax model (as they already do for p-h3-image).
6. **Tooltips.** `tile_below_sigma` tooltip covers both models: on Qwen-Image-2.1 with `simple` and 8 steps, `0.80` tiles the last five steps; set `1.0` in enlarged stages.

## Tests (CPU, no ComfyUI)

- A Qwen-shaped model stub: 4-D latent `[1, 64, H, W]`, `latent_format.spacial_downscale_ratio = 16`, `ref_latents`, `image_slots` and a `prefix_cache` object in the kwargs.
- Tiles see 2048 px crops, kwargs other than canvas-shaped tensors pass through untouched (`ref_latents`, `image_slots`, `prefix_cache` identical objects), blended output matches the untiled output for a model that acts per cell.
- `tile_size = 0` picks 2048 for the Qwen stub and 4096 for an H3 stub.
- Existing H3 and p-h3-image tests unchanged and passing.

## Example workflows

Built from the official `image_qwen_image_2_1_turbo_t2i` template's loaders and encoder (UNETLoader, CLIPLoader `qwen_image`, VAELoader, TextEncodeQwenImage21; the experimental QwenImage21Cache node is left out, since its default is the same as leaving it out), with a `KSampler` (`lcm` / `simple`) per stage as in the table above:

- `qwen_image_2.1_turbo_100mpx_three_stage.json`: stages 1-3 above.
- `qwen_image_2.1_turbo_400mpx_four_stage.json`: stages 1-4.

Both use `VAEEncodeTiled` / `VAEDecodeTiled` from stage 2 on.

## Testing on GPU (done 2026-12-04, all five passed; results in the README)

Nothing here runs on a GPU without your explicit permission. Suggested order once you approve:

1. **Seam and quality check at 16.8 MP:** stage 2 tiled vs. the same stage untiled (`tile_below_sigma = 0`; 65k tokens should still fit). Same seed; compare difference and fine detail as in the H3 runs.
2. **Denoise sweep for stage 2:** 4 steps at denoise `0.6`, `0.5`, `0.4`.
3. **100 MP three-stage run:** time, peak VRAM, seams.
4. **400 MP four-stage run.**
5. **Cache check:** one run with `Qwen Image 2.1 Cache` set to `off`; the result should match the cached run.

Results go into the README's Tested results section.

## Later (not in the first version)

- Edits with reference images (each tile carries every reference whole; memory cost of large references).
- RGBA (transparent) output at large sizes.
- The official Turbo template's schedule (`ManualSigmas` `1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0` with euler) as an alternative.
