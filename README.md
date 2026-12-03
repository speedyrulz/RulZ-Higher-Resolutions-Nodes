# MiniMax H3 Image Tiled Detail Steps

ComfyUI model patch node (`H3 Tiled Detail Steps`) for generating very large images natively with MiniMax H3 Image (and p-h3-image, see below).

The node and original workflows are by q5sys ([q5sys/minimax-h3-image-100mpx-and-beyond](https://github.com/q5sys/minimax-h3-image-100mpx-and-beyond)). This repository is a fork with fixes, tests, documentation, and an additional example workflow.

## How it works

This pack's main node is **H3 Tiled Detail Steps** (class `H3TiledDetailSteps`, category `model/patch/minimax`). Place it between the diffusion model loader and the guider/scheduler, as shown in the example workflows. A small helper, **H3 Latent Add Audio (p-h3-image)**, is only needed for two-stage workflows with p-h3-image (see p-h3-image below).

MiniMax H3 Image uses a six-step schedule (sigmas `1.0`, `0.968`, `0.888`, `0.750`, `0.534`, `0.233`, `0`). The node splits that schedule at `tile_below_sigma`:

- Steps starting above `tile_below_sigma` run on the full canvas, which sets global composition.
- Steps starting at or below `tile_below_sigma` run on overlapping tiles (default `4096` px, the model's 16 MP sweet spot). Each tile is evaluated with its own position layout, as if it were an independent 16 MP image. After each step, tile predictions are blended back into one shared latent using linear ramps across the overlaps.
- Canvases at or below `active_above_mp` megapixels pass through unchanged, so the node can stay in a workflow at any resolution.

## Install

1. Clone this repository into `ComfyUI/custom_nodes/` and restart ComfyUI:

   ```bash
   git clone https://github.com/speedyrulz/minimax-h3-image-100mpx-and-beyond
   ```

   Copying `h3_tiled_detail_steps.py` alone into `ComfyUI/custom_nodes/` also works.

2. Use a ComfyUI version with built-in MiniMax H3 Image support (including `MiniMaxH3ImageConditioning`). Tested on ComfyUI 0.46.0.

3. For the example workflows, install **ComfyUI-Custom-Scripts** (by pythongosssss). They use its Math Expression node (`MathExpression|pysssss`) inside the `Resolution Fix` subgraph. Every other node in the example workflows is built into ComfyUI.

## Models

The example workflows expect the following files under `ComfyUI/models/`:

| Role | File | Folder |
| --- | --- | --- |
| Text encoder | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | `text_encoders` |
| Diffusion model | `minimax_h3_image_pruned_int8_convrot.safetensors` | `diffusion_models` |
| VAE | `minimax_h3_image_vae_fp16.safetensors` | `vae` |

The workflows reference the int8 text encoder. The nvfp4 build (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`) also works and was used for the tested results below; select whichever file you have in the `CLIPLoader` node. nvfp4 runs natively on RTX 50-series GPUs.

## Example workflows

The workflows live in `example_workflows/`. ComfyUI lists a node pack's `example_workflows` in its template browser, or you can drag a `.json` file directly onto the canvas.

| File | What it does | Final size | Notes |
| --- | --- | --- | --- |
| `200mpx_clean.json` | One pass: the whole image at the target size | 200 MP (14144 x 14144) | First three steps run on the full 200 MP canvas; failed on a 16 GB card (see Tested results). |
| `400mpx_clean.json` | Two stages: 100 MP base, enlarged 2x, then last three steps on tiles | about 400 MP (19968 x 19968) | Tested on a 16 GB card (about 40 min). |
| `200mpx_two_stage_16gb.json` | Same two-stage graph with a 50 MP base | about 200 MP (14144 x 14144) | Tested on a 16 GB card. |
| `100mpx_one_pass_tile_prompt.json` | One pass at 100 MP, with a separate subject-free prompt for the tiled steps | 100 MP (9984 x 9984) | The same prompt switch was tested at 36 MP (see Tested results); this 100 MP file has not been run yet. |
| `p_h3_image_400mpx_two_stage.json` | `400mpx_clean.json` for p-h3-image: same two stages, with the changes p-h3-image needs (see p-h3-image below) | about 400 MP | Not yet run as shipped. Stage 1 of the same graph passed at 100 MP; stage 2 is untested. |

### Sizing and two-stage rendering

In all five workflows, target dimensions are controlled by the **Resolution Fix** node (aspect ratio and megapixels). In the two-stage workflows, that megapixel value is the **base** size, not the final size:

`final megapixels = base megapixels x scale x scale`

where `scale` is set in the **Enlarge** node (`ImageScaleBy`, set to `2.0` in both two-stage workflows).

In stage 2, the base image is enlarged with `lanczos`, VAE-encoded, given 75% noise, and denoised over the last three steps (sigma `0.750`, `0.534`, `0.233`; `BasicScheduler` set to `3` steps, denoise `0.5`). Because stage 2 starts below sigma `0.80`, every stage-2 step runs on tiles, so the full-size canvas never passes through the diffusion model in one piece. That allows two-stage runs to reach sizes that fail in a single pass on the same GPU.

Stage 2 uses its own prompt, which is sent to every tile. A prompt that names a subject causes tiles to draw that subject in empty areas. Keep the stage-2 prompt free of people, objects, and places. The shipped stage-2 prompt is:

> A section of a very high resolution professional photograph. Natural fine detail and texture, sharp focus, realistic lighting.

Leave **H3 Tiled Detail Steps** at `tile_below_sigma = 0.80` in these workflows.

### Tile prompt in a one-pass workflow

In a one-pass workflow the tiled steps (sigma `0.750`, `0.534`, `0.233`) would use the main prompt, which names the subject, so tiles can draw extra copies of it in empty areas. `100mpx_one_pass_tile_prompt.json` avoids this with two prompts and ComfyUI's built-in nodes, with no extra node code:

- The main prompt runs only on the full-canvas steps (sigma `1.0`, `0.968`, `0.888`).
- A second, subject-free prompt (the tile prompt) runs only on the tiled steps.
- Each prompt goes through a **ConditioningSetTimestepRange** node (main `0.0` to `0.417`, tile `0.417` to `1.0`), and a **ConditioningCombine** node feeds the guider.

The switch is at `0.417` because on the six-step H3 Image schedule this percent is sigma `0.819`, halfway between `0.888` (last full-canvas step) and `0.750` (first tiled step). It sits just above `tile_below_sigma = 0.80`, so the tile prompt covers exactly the tiled steps, with room on both sides. Only one of the two prompts is active on any step, so the model never receives both. If you change the step count or `tile_below_sigma`, move the switch to match.

The two-stage workflows already do this: stage 2 has its own subject-free prompt, so they need no switch.

## Node settings

Inputs for `H3 Tiled Detail Steps` (`H3TiledDetailSteps`):

| Input | Type | Default | Range / Step | Description |
| --- | --- | --- | --- | --- |
| `model` | `MODEL` | required | — | Diffusion model to patch. |
| `tile_below_sigma` | `FLOAT` | `0.60` | `0.0` to `1.0` (`0.01`) | Steps starting at or below this sigma run tile by tile. On the six-step H3 Image schedule: `0.30` = last step, `0.60` = last two, `0.80` = last three. `0` disables tiling. Example workflows use `0.80`. |
| `tile_size` | `INT` | `4096` | `1024` to `8192` (`32`) | Tile edge in pixels. `4096` is the model's 16 MP sweet spot. |
| `min_overlap` | `INT` | `1024` | `64` to `4096` (`32`) | Minimum overlap between neighbouring tiles in pixels. Tiles are spread evenly, so actual overlap is at least this value. Capped at half of `tile_size` (for example, a 4096 px tile uses at most 2048 px here). |
| `active_above_mp` | `FLOAT` (optional) | `24.0` | `0.0` to `1000.0` (`0.5`) | Canvases at or below this many megapixels run normally with no tiling. The model's own range ends at about 20 MP, so the node can remain in the workflow at every size. |
| `tile_positions` | combo (optional) | `tile` | `tile`, `full canvas` | `tile` (the original behaviour) positions each tile for the model as a picture of its own. `full canvas` gives each tile the positions it has in the whole picture. The model spreads its positions over the whole picture, so with `full canvas` a tile's tokens sit closer together than the model's usual spacing (about 1.5x at 36 MP, 3.5x at 200 MP, 5x at 400 MP), the same spacing the full-canvas steps already use. Tested: slightly softer at 36 MP and clearly worse at 200 MP (see Option comparisons), so leave it at `tile`. |
| `reference_images` | combo (optional) | `whole` | `whole`, `crop to tile` | For edits with reference images (`MiniMaxH3ImageConditioning` with `images`). `whole` (the original behaviour) gives every tile every reference image whole. `crop to tile` gives each tile only the matching part of each reference latent (the reference picture as the model sees it in pixels) whose aspect ratio matches the canvas within 2 %; other references stay whole. The text encoder has already seen each picture whole, and that part cannot be cropped per tile. Tested at 36 MP: almost no difference from `whole` (see Option comparisons). |

## p-h3-image

The node also works with p-h3-image (`p-h3-image_*.safetensors`, conditioned with `PH3ImageConditioning`). p-h3-image runs on ComfyUI's audio and video MiniMax H3 model, so its latent carries a small audio part next to the picture. The node tiles only the picture and gives every tile the audio part whole; the tiles' pictures are blended as for H3 Image, and their audio parts are averaged.

- **Steps:** p-h3-image workflows use their own schedule (for example 8 `beta` steps), so the sigma values differ from the H3 Image list above. The console line `H3 tiled step at sigma ...` shows which steps run on tiles; set `tile_below_sigma` from those values.
- **Not tiled:** multi-frame video and image-to-video renders with keyframe images run untiled, with a warning in the console.
- **Options:** `tile_positions = full canvas` and `reference_images = crop to tile` have no effect on p-h3-image; the node logs a note and uses the defaults.
- **Edits:** `PH3ImageConditioning` scales reference images to the canvas area at most, so large reference photos stay large, and every tile carries every reference whole. Tiling saves less memory on edits with big references than on text-to-image.
- **Two-stage workflows:** `p_h3_image_400mpx_two_stage.json` is set up this way. Converting an H3 Image two-stage workflow needs two changes:
  1. **Audio part for stage 2.** p-h3-image needs an audio part next to the picture in every latent it samples. ComfyUI adds it only to an empty starting latent, so stage 2, which starts from **VAE Encode**, fails with `index 1 is out of bounds for dimension 0 with size 1`. Put **H3 Latent Add Audio (p-h3-image)** (`H3LatentAddAudio`, also in this pack) between **VAE Encode** and stage 2's sampler, with the model connected. It adds the empty audio part for p-h3-image and passes the latent through unchanged for H3 Image, so the same graph works with both models. A noise mask on the latent keeps working.
  2. **A second H3 Tiled Detail Steps for stage 2, at `tile_below_sigma = 1.00`.** p-h3-image's schedule is shifted higher than H3 Image's: with the `simple` scheduler, 3 steps and denoise `0.5`, stage 2's first step starts above `0.80`, so with one shared node at `0.80` that step runs on the whole enlarged canvas. At 400 MP this fails on a 16 GB card, seen as `CUDA error: device not ready`. Feed stage 2's guider, scheduler and H3 Latent Add Audio from a second node set to `1.00` (every step on tiles), and leave the first node at `0.80` for stage 1, whose early steps set the composition on the full canvas.

Before this version, the node failed on p-h3-image with an error like `shape '[1, 24, 1, 382, 256]' is invalid for input of size 256`.

Tested on 2026-12-03 on the RTX 5060 Ti 16 GB at 36 MP (6016 x 6016), text-to-image, seed 77, `euler`, 8 `beta` steps, `MiniMaxH3SigmaShift` 1 / 1, `tile_below_sigma = 0.80` (the last five steps, sigma `0.671` to `0.058`, ran on 2 x 2 tiles of 4096 px):

| Run | Result | Time |
| --- | --- | --- |
| Tiled | Passed, no visible seams; same picture as the untiled run (average difference 5.4 on a 0 to 255 scale) with the same amount of fine detail; about 9.4 s per tile | 313 s, including model loading |
| Untiled (`tile_below_sigma = 0`) | Passed | 241 s |

At 36 MP both images look smeary at 1:1 with and without tiling, so that comes from running p-h3-image far above its native size of about 2912 x 2912 (8.5 MP), not from the tiles.

## Tested results

Measured on 2026-12-02 and 2026-12-03 on a single RTX 5060 Ti 16 GB, ComfyUI 0.46.0 with dynamic VRAM, using the nvfp4 text encoder (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`). Times are cold runs including model loading.

| Run | Result | Time | Tiles |
| --- | --- | --- | --- |
| 36 MP one pass (6016 x 6016) | Passed, no visible seams | 278 s | 2 x 2 tiles of 4096 px on the last 3 steps |
| 200 MP one pass (`200mpx_clean.json`) | Failed on the first step: CUDA error while preparing attention for the full 200 MP canvas (195,364 tokens) | stopped after 9 s | none reached |
| 200 MP two-stage (50 MP base x 2) | Passed, no visible seams; peak 15.0 GB VRAM | 1145 s (about 19 min) | stage 1: 2 x 2; stage 2: 5 x 5 tiles of 4096 px on each of 3 steps |
| 400 MP two-stage (`400mpx_clean.json`, 100 MP base x 2, 19968 x 19968) | Passed, no visible seams; peak 15.1 GB VRAM; PNG about 380 MB | 2371 s (about 40 min): stage 1 about 11 min (the three full-canvas steps at 100 MP took 6 min 35 s, including model start-up), stage 2 22 min, the rest is loading, enlarging, VAE and saving | stage 1: 3 x 3; stage 2: 7 x 7 tiles of 4096 px on each of 3 steps; about 9 s per tile |

On a 16 GB card, use a two-stage workflow for 200 MP and above. The full-canvas steps work at 100 MP (stage 1 of the 400 MP run is a one-pass 100 MP render) and fail at 200 MP; sizes in between were not measured. The sample images in the repository root (`800mpx-*.jpg`) are by the original author on unknown hardware.

### Option comparisons

Measured on 2026-12-03 with the same setup. Each run used the same prompt and seed as its baseline and changed one thing. The 36 MP runs are one pass at 6016 x 6016 (2 x 2 tiles); the 200 MP run is the two-stage workflow with a 50 MP base. "Difference" is the average per-pixel difference from the baseline on a 0 to 255 scale.

| Change | Result | Difference | Time |
| --- | --- | --- | --- |
| None (36 MP baseline, current code) | Pixel-identical to the 36 MP image from 2026-12-02, so the new options change nothing while left at their defaults | 0 | 233 s, including model loading |
| `tile_positions = full canvas`, 36 MP | Slightly softer: fabric weave and stitching less crisp, small details such as an earring dropped; about 2 % less fine detail | 2.4 | 205 s |
| `tile_positions = full canvas`, 200 MP two-stage | The 50 MP base is almost unchanged (difference 4.0), but the 200 MP result is clearly worse: hair turns into a fuzzy texture without separate strands, fabric gets a noisy grain, skin loses pores and freckles, and background trees blur into dark smudges | 9.5 | 1277 s |
| Tile prompt on the tiled steps (`ConditioningSetTimestepRange` switch at `0.417`), 36 MP | Almost identical, with no loss of detail. A 2 x 2 tile portrait does not show the extra-subject problem the tile prompt is meant to prevent, so this only shows it does no harm | 2.7 | 209 s |
| Edit with a reference image (`reference_images = whole`), 36 MP | The edit works (the shirt changed, everything else stayed in place), but the tank top and skin get a blotchy texture and fine detail drops by about a quarter. Tiling does not cause this: see the next rows | 14.4 from the baseline | 289 s |
| `reference_images = crop to tile`, same edit | Almost identical to `whole`; the blotchy texture remains | 2.35 from the `whole` edit | 250 s |
| Same edit with tiling off (`tile_below_sigma = 0`, all six steps on the full canvas) | Same blotchy texture, with slightly less fine detail than the tiled edit, so the texture comes from editing at 36 MP, not from the tiles | 2.9 from the tiled edit | 242 s |

The first attempt at the 200 MP `full canvas` run stopped the ComfyUI server in stage 1 with `cuBLAS handle creation error`, while a second ComfyUI server was busy on the other GPU. The rerun with the other server idle passed with the same settings; the cause of the first failure is not known.

## Known behaviour

- **Pillow DecompressionBombError warning:** After saving an image larger than about 179 MP, ComfyUI logs `Failed to enrich output entry with media metadata ... DecompressionBombError`. This happens when ComfyUI inspects the saved file's dimensions with Pillow. The image file is saved normally, though ComfyUI may omit its dimensions or preview in the history panel.
- **File size and save time:** A 200 MP PNG is about 225 MB and takes a noticeable amount of time to write to disk.
- **Model wrapper ordering:** Nodes that install a model wrapper before `H3 Tiled Detail Steps` continue to work; this node runs its tiling inside theirs. A node placed after `H3 Tiled Detail Steps` that replaces `model_function_wrapper` without chaining it disables tiling.
- **Console logging:** The node logs one line per tiled step, for example:
  `H3 tiled step at sigma 0.750: 5 x 5 tiles of 4096 x 4096 px`
  Use this log line to confirm tiling is active.
  After each tile it logs one more line with the time that tile took and an estimate of the time left in the step, for example:
  `H3 tile 7/25 at sigma 0.534: 9.1 s, about 2 min 46 s left in this step`
  ComfyUI's progress bar also moves after every tile, not only after every step.

## Tests

The test suite runs on CPU only and does not require ComfyUI or a GPU (only `torch` and `pytest`). From the repository root:

```bash
python -m pytest -q --rootdir=tests tests
```

`--rootdir=tests` is required because the repository root contains an `__init__.py` for ComfyUI. GitHub Actions runs this suite on every push and pull request.
