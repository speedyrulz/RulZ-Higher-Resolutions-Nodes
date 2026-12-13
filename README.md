# RulZ Higher Resolutions Nodes

ComfyUI model patch node (**Tiled Detail Steps**) for generating very large images natively with MiniMax H3 Image, p-h3-image and Qwen-Image-2.1 (see the sections below).

The node and original workflows are by q5sys ([q5sys/minimax-h3-image-100mpx-and-beyond](https://github.com/q5sys/minimax-h3-image-100mpx-and-beyond)). This repository is a fork with fixes, tests, documentation, and an additional example workflow.

## How it works

This pack's main node is **Tiled Detail Steps (H3, Qwen Image 2.1)** (class `H3TiledDetailSteps`, category `model/patch`; it was called H3 Tiled Detail Steps before, and saved workflows load unchanged). Place it between the diffusion model loader and the guider/scheduler, as shown in the example workflows. A small helper, **H3 Latent Add Audio (p-h3-image)**, is only needed for two-stage workflows with p-h3-image (see p-h3-image below).

MiniMax H3 Image uses a six-step schedule (sigmas `1.0`, `0.968`, `0.888`, `0.750`, `0.534`, `0.233`, `0`). The node splits that schedule at `tile_below_sigma`:

- Steps starting above `tile_below_sigma` run on the full canvas, which sets global composition.
- Steps starting at or below `tile_below_sigma` run on overlapping tiles (default `4096` px, the model's 16 MP sweet spot). Each tile is evaluated with its own position layout, as if it were an independent 16 MP image. After each step, tile predictions are blended back into one shared latent using linear ramps across the overlaps.
- Canvases at or below `active_above_mp` megapixels pass through unchanged, so the node can stay in a workflow at any resolution.

## Install

1. Clone this repository into `ComfyUI/custom_nodes/` and restart ComfyUI:

   ```bash
   git clone https://github.com/speedyrulz/RulZ-Higher-Resolutions-Nodes
   ```

   Copying `h3_tiled_detail_steps.py` alone into `ComfyUI/custom_nodes/` also works.

2. Use a ComfyUI version with built-in support for your model: MiniMax H3 Image (including `MiniMaxH3ImageConditioning`; tested on ComfyUI 0.46.0) or Qwen-Image-2.1 (`TextEncodeQwenImage21`).

3. For the H3 example workflows, install **ComfyUI-Custom-Scripts** (by pythongosssss). They use its Math Expression node (`MathExpression|pysssss`) inside the `Resolution Fix` subgraph. Every other node in the example workflows is built into ComfyUI.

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
| `qwen_image_2.1_turbo_100mpx_three_stage.json` | Qwen-Image-2.1 Turbo: 2048 x 2048 base, enlarged 2x then 2.5x, every enlarged step on tiles (see Qwen-Image-2.1 below) | 104.9 MP (10240 x 10240) | Tested on a 16 GB card (about 17 min). Uses only built-in ComfyUI nodes and this pack. |
| `qwen_image_2.1_turbo_400mpx_four_stage.json` | Same, enlarged 2x, 2x, then 2.5x | 419.4 MP (20480 x 20480) | Tested on a 16 GB card (about 63 min). |
| `p_h3_image_400mpx_two_stage.json` | `400mpx_clean.json` for p-h3-image: same two stages, with the changes p-h3-image needs (see p-h3-image below) | about 400 MP | Not yet run as shipped. Stage 1 of the same graph passed at 100 MP; stage 2 is untested. |

### Sizing and two-stage rendering

In the five H3 workflows, target dimensions are controlled by the **Resolution Fix** node (aspect ratio and megapixels). In the two-stage workflows, that megapixel value is the **base** size, not the final size:

`final megapixels = base megapixels x scale x scale`

where `scale` is set in the **Enlarge** node (`ImageScaleBy`, set to `2.0` in both two-stage workflows).

In stage 2, the base image is enlarged with `lanczos`, VAE-encoded, given 75% noise, and denoised over the last three steps (sigma `0.750`, `0.534`, `0.233`; `BasicScheduler` set to `3` steps, denoise `0.5`). Because stage 2 starts below sigma `0.80`, every stage-2 step runs on tiles, so the full-size canvas never passes through the diffusion model in one piece. That allows two-stage runs to reach sizes that fail in a single pass on the same GPU.

Stage 2 uses its own prompt, which is sent to every tile. A prompt that names a subject causes tiles to draw that subject in empty areas. Keep the stage-2 prompt free of people, objects, and places. The shipped stage-2 prompt is:

> A section of a very high resolution professional photograph. Natural fine detail and texture, sharp focus, realistic lighting.

Leave **Tiled Detail Steps** at `tile_below_sigma = 0.80` in these workflows.

### Tile prompt in a one-pass workflow

In a one-pass workflow the tiled steps (sigma `0.750`, `0.534`, `0.233`) would use the main prompt, which names the subject, so tiles can draw extra copies of it in empty areas. `100mpx_one_pass_tile_prompt.json` avoids this with two prompts and ComfyUI's built-in nodes, with no extra node code:

- The main prompt runs only on the full-canvas steps (sigma `1.0`, `0.968`, `0.888`).
- A second, subject-free prompt (the tile prompt) runs only on the tiled steps.
- Each prompt goes through a **ConditioningSetTimestepRange** node (main `0.0` to `0.417`, tile `0.417` to `1.0`), and a **ConditioningCombine** node feeds the guider.

The switch is at `0.417` because on the six-step H3 Image schedule this percent is sigma `0.819`, halfway between `0.888` (last full-canvas step) and `0.750` (first tiled step). It sits just above `tile_below_sigma = 0.80`, so the tile prompt covers exactly the tiled steps, with room on both sides. Only one of the two prompts is active on any step, so the model never receives both. If you change the step count or `tile_below_sigma`, move the switch to match.

The two-stage workflows already do this: stage 2 has its own subject-free prompt, so they need no switch.

## Node settings

Inputs for **Tiled Detail Steps** (`H3TiledDetailSteps`):

| Input | Type | Default | Range / Step | Description |
| --- | --- | --- | --- | --- |
| `model` | `MODEL` | required | — | Diffusion model to patch. |
| `tile_below_sigma` | `FLOAT` | `0.60` | `0.0` to `1.0` (`0.01`) | Steps starting at or below this sigma run tile by tile; `1.0` tiles every step, `0` disables tiling. On the six-step H3 Image schedule: `0.30` = last step, `0.60` = last two, `0.80` = last three. H3 example workflows use `0.80`; the Qwen workflows use `1.0`. |
| `tile_size` | `INT` | `0` (automatic) | `0` to `8192` (`32`) | Tile edge in pixels. `0` uses the model's native size: `4096` (16 MP) for MiniMax H3 Image and p-h3-image, `2048` (4 MP) for Qwen-Image-2.1, `4096` for other models. Before this version the default was `4096`; saved workflows keep the value they store. |
| `min_overlap` | `INT` | `0` (automatic) | `0` to `4096` (`32`) | Minimum overlap between neighbouring tiles in pixels. Tiles are spread evenly, so actual overlap is at least this value. Capped at half of the tile (for example, a 4096 px tile uses at most 2048 px here). `0` uses a quarter of the tile: `1024` for 4096 px tiles (the old default), `512` for 2048 px tiles. |
| `active_above_mp` | `FLOAT` (optional) | `0` (automatic) | `0.0` to `1000.0` (`0.5`) | Canvases at or below this many megapixels run normally with no tiling, so the node can remain in the workflow at every size. `0` uses 1.5 tiles' area: about 25 MP with 4096 px tiles (the old default was `24`), about 6.3 MP with 2048 px tiles. |
| `tile_positions` | combo (optional) | `tile` | `tile`, `full canvas` | MiniMax H3 Image only; on other models the node logs a note and uses `tile`. `tile` (the original behaviour) positions each tile for the model as a picture of its own. `full canvas` gives each tile the positions it has in the whole picture. The model spreads its positions over the whole picture, so with `full canvas` a tile's tokens sit closer together than the model's usual spacing (about 1.5x at 36 MP, 3.5x at 200 MP, 5x at 400 MP), the same spacing the full-canvas steps already use. Tested: slightly softer at 36 MP and clearly worse at 200 MP (see Option comparisons), so leave it at `tile`. |
| `reference_images` | combo (optional) | `whole` | `whole`, `crop to tile` | MiniMax H3 Image only; on other models the node logs a note and uses `whole`. For edits with reference images (`MiniMaxH3ImageConditioning` with `images`). `whole` (the original behaviour) gives every tile every reference image whole. `crop to tile` gives each tile only the matching part of each reference latent (the reference picture as the model sees it in pixels) whose aspect ratio matches the canvas within 2 %; other references stay whole. The text encoder has already seen each picture whole, and that part cannot be cropped per tile. Tested at 36 MP: almost no difference from `whole` (see Option comparisons). |
| `tile_gpus` | combo (optional) | `1` | `1`, `all` | `1` (the original behaviour) runs every tile on one GPU. `all` shares the tiles of each tiled step between every GPU ComfyUI can see (see Two GPUs below). Not yet tested on a GPU. |

### Two GPUs (`tile_gpus = all`)

With `tile_gpus = all`, the node loads a second copy of the model on each extra GPU (the same way ComfyUI's own **MultiGPU CFG Split** node does) and, during each tiled step, runs some tiles there while the main GPU runs the rest. The full-canvas steps stay on the main GPU. The tiles are still blended in the same order on the main GPU, so there are no extra seams from the split itself.

- ComfyUI must see both GPUs: do not start it with `--cuda-device` limited to one card. The main GPU is the one ComfyUI uses by default.
- Each extra GPU needs room for its own copy of the model (about 20 GB for MiniMax H3, loaded with dynamic VRAM) and enough RAM for both copies.
- Tiles are split by speed and in a fixed pattern, so the same seed gives the same image every time. By default an extra GPU gets tiles as if it were 0.72 times as fast as the main one (measured on an RTX 4060 Ti next to an RTX 5060 Ti: 12.9 s against 9.3 s per 4096 px tile).
- GPUs compute slightly differently: the same seed rendered entirely on another GPU can give a different picture. In this mode only the late, low-noise tiled steps use the extra GPU, so differences are limited to fine detail.
- It works with one cond (for example `BasicGuider`). With two or more conds (for example `CFGGuider` with a negative prompt), ComfyUI's own CFG split already puts the conds on different GPUs, and the tiles are not split further.
- A step stays on one GPU, with a warning, when a ControlNet is used or when a later node wraps the model call.
- If an extra GPU runs out of memory, its remaining tiles run on the main GPU and that GPU is not used again for the rest of the run.
- If ComfyUI sees only one GPU, or the model's loader does not support model copies, the node logs a warning and uses one GPU.

## p-h3-image

The node also works with p-h3-image (`p-h3-image_*.safetensors`, conditioned with `PH3ImageConditioning`). p-h3-image runs on ComfyUI's audio and video MiniMax H3 model, so its latent carries a small audio part next to the picture. The node tiles only the picture and gives every tile the audio part whole; the tiles' pictures are blended as for H3 Image, and their audio parts are averaged.

- **Steps:** p-h3-image workflows use their own schedule (for example 8 `beta` steps), so the sigma values differ from the H3 Image list above. The console line `Tiled step at sigma ...` shows which steps run on tiles; set `tile_below_sigma` from those values.
- **Not tiled:** multi-frame video and image-to-video renders with keyframe images run untiled, with a warning in the console.
- **Options:** `tile_positions = full canvas` and `reference_images = crop to tile` have no effect on p-h3-image; the node logs a note and uses the defaults.
- **Edits:** `PH3ImageConditioning` scales reference images to the canvas area at most, so large reference photos stay large, and every tile carries every reference whole. Tiling saves less memory on edits with big references than on text-to-image.
- **Two-stage workflows:** `p_h3_image_400mpx_two_stage.json` is set up this way. Converting an H3 Image two-stage workflow needs two changes:
  1. **Audio part for stage 2.** p-h3-image needs an audio part next to the picture in every latent it samples. ComfyUI adds it only to an empty starting latent, so stage 2, which starts from **VAE Encode**, fails with `index 1 is out of bounds for dimension 0 with size 1`. Put **H3 Latent Add Audio (p-h3-image)** (`H3LatentAddAudio`, also in this pack) between **VAE Encode** and stage 2's sampler, with the model connected. It adds the empty audio part for p-h3-image and passes the latent through unchanged for H3 Image, so the same graph works with both models. A noise mask on the latent keeps working.
  2. **A second Tiled Detail Steps node for stage 2, at `tile_below_sigma = 1.00`.** p-h3-image's schedule is shifted higher than H3 Image's: with the `simple` scheduler, 3 steps and denoise `0.5`, stage 2's first step starts above `0.80`, so with one shared node at `0.80` that step runs on the whole enlarged canvas. At 400 MP this fails on a 16 GB card, seen as `CUDA error: device not ready`. Feed stage 2's guider, scheduler and H3 Latent Add Audio from a second node set to `1.00` (every step on tiles), and leave the first node at `0.80` for stage 1, whose early steps set the composition on the full canvas.

Before this version, the node failed on p-h3-image with an error like `shape '[1, 24, 1, 382, 256]' is invalid for input of size 256`.

Tested on 2026-12-03 on the RTX 5060 Ti 16 GB at 36 MP (6016 x 6016), text-to-image, seed 77, `euler`, 8 `beta` steps, `MiniMaxH3SigmaShift` 1 / 1, `tile_below_sigma = 0.80` (the last five steps, sigma `0.671` to `0.058`, ran on 2 x 2 tiles of 4096 px):

| Run | Result | Time |
| --- | --- | --- |
| Tiled | Passed, no visible seams; same picture as the untiled run (average difference 5.4 on a 0 to 255 scale) with the same amount of fine detail; about 9.4 s per tile | 313 s, including model loading |
| Untiled (`tile_below_sigma = 0`) | Passed | 241 s |

At 36 MP both images look smeary at 1:1 with and without tiling, so that comes from running p-h3-image far above its native size of about 2912 x 2912 (8.5 MP), not from the tiles.

## Qwen-Image-2.1

The node also works with Qwen-Image-2.1 and Qwen-Image-2.1 Turbo (`qwen_image_2.1*.safetensors`, conditioned with `TextEncodeQwenImage21`). Tested on a 16 GB card up to 419 MP (see Qwen-Image-2.1 results under Tested results).

What differs from H3 Image, from ComfyUI's Qwen-Image-2.1 code:

- **Native size about 4 MP** (2048 x 2048), so the automatic tile size is 2048 px. A 2048 px Qwen tile has the same number of tokens (16,384) as a 4096 px H3 tile, because Qwen uses one token per latent cell where H3 groups 2 x 2 cells.
- **Full canvases are expensive.** At the same size a full canvas has 4x the tokens of H3. From the H3 runs on a 16 GB card, full-canvas steps probably stop fitting around 25 MP, and the picture is likely to suffer well before that. So the Qwen workflows render the composition at the native size and run every step of every enlarged stage on tiles.
- **Fixed schedule.** Qwen-Image-2.1's shift is fixed (`0.69`), so `lcm` / `simple` at 8 steps is always sigma `1.0`, `0.933`, `0.857`, `0.769`, `0.666`, `0.545`, `0.399`, `0.222`, `0`, at every size. A `ModelSampling*` node in the workflow changes this; the console line `Tiled step at sigma ...` shows the real values.
- **Prompt cache.** ComfyUI caches the prompt's attention keys and values for a whole sampling run, keyed on the canvas shape. All tiles of a step have the same shape, so they share one cache entry. If something looks wrong, put ComfyUI's **Qwen Image 2.1 Cache** node with `device = off` after the model loader to rule the cache out.
- **Edits** (reference images through `TextEncodeQwenImage21`) give every tile every reference whole. Not tried yet.
- **Alpha channel.** The Qwen-Image-2.1 VAE decodes to RGBA, so saved PNGs have an alpha channel. In the test runs it was 245 to 255 (almost but not quite opaque) everywhere, with or without tiling. Flatten or drop the alpha channel if a viewer shows the image as slightly see-through.

### Qwen workflows

Both use a `KSampler` with `lcm` / `simple` and cfg 1 per stage, and one **Tiled Detail Steps** node at `tile_below_sigma = 1.0` with everything else automatic. In the enlarged stages `steps` and `denoise` pick the tail of the 8-step schedule (ComfyUI builds `steps / denoise` steps and runs the last `steps`):

| Stage | Size | KSampler | Sigmas run | Tiles (2048 px) |
| --- | --- | --- | --- | --- |
| 1 | 2048 x 2048 (4.2 MP) | 8 steps, denoise 1.0 | all eight | none (below the automatic `active_above_mp`) |
| 2 | 2x to 4096 x 4096 (16.8 MP) | 4 steps, denoise 0.5 | `0.666` to `0.222` | 3 x 3 |
| 3 (100 MP file) | 2.5x to 10240 x 10240 (104.9 MP) | 3 steps, denoise 0.375 | `0.545` to `0.222` | 7 x 7 |
| 3 (400 MP file) | 2x to 8192 x 8192 (67.1 MP) | 3 steps, denoise 0.375 | `0.545` to `0.222` | 5 x 5 |
| 4 (400 MP file) | 2.5x to 20480 x 20480 (419.4 MP) | 2 steps, denoise 0.25 | `0.399`, `0.222` | 13 x 13 |

Stages 2 and up start from **VAE Encode (Tiled)** of the lanczos-enlarged image and use a separate, subject-free tile prompt, as the H3 two-stage workflows do. The denoise values were a first guess and are not yet tuned: more denoise adds more new detail but can redraw the picture and put new objects into empty areas; less keeps it closer to the enlarged image. In the test runs every enlarged stage added fine grain but softened mid-sized structure (see Qwen-Image-2.1 results), and the last stage of the 400 MP file made the image softer than a plain enlargement of the 67 MP stage.

Models: `qwen_image_2.1_turbo_int8_convrot.safetensors` (`diffusion_models`), `qwen3vl_8b_int8_convrot.safetensors` (`text_encoders`, CLIPLoader type `qwen_image`), `qwen_image_2.1_vae_bf16.safetensors` (`vae`), all from [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1).

## Tested results

Measured on 2026-12-02 and 2026-12-03 on a single RTX 5060 Ti 16 GB, ComfyUI 0.46.0 with dynamic VRAM, using the nvfp4 text encoder (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`). Times are cold runs including model loading.

| Run | Result | Time | Tiles |
| --- | --- | --- | --- |
| 36 MP one pass (6016 x 6016) | Passed, no visible seams | 278 s | 2 x 2 tiles of 4096 px on the last 3 steps |
| 200 MP one pass (`200mpx_clean.json`) | Failed on the first step: CUDA error while preparing attention for the full 200 MP canvas (195,364 tokens) | stopped after 9 s | none reached |
| 200 MP two-stage (50 MP base x 2) | Passed, no visible seams; peak 15.0 GB VRAM | 1145 s (about 19 min) | stage 1: 2 x 2; stage 2: 5 x 5 tiles of 4096 px on each of 3 steps |
| 400 MP two-stage (`400mpx_clean.json`, 100 MP base x 2, 19968 x 19968) | Passed, no visible seams; peak 15.1 GB VRAM; PNG about 380 MB | 2371 s (about 40 min): stage 1 about 11 min (the three full-canvas steps at 100 MP took 6 min 35 s, including model start-up), stage 2 22 min, the rest is loading, enlarging, VAE and saving | stage 1: 3 x 3; stage 2: 7 x 7 tiles of 4096 px on each of 3 steps; about 9 s per tile |

On a 16 GB card, use a two-stage workflow for 200 MP and above. The full-canvas steps work at 100 MP (stage 1 of the 400 MP run is a one-pass 100 MP render) and fail at 200 MP; sizes in between were not measured. The sample images in the repository root (`800mpx-*.jpg`) are by the original author on unknown hardware.

### Qwen-Image-2.1 results

Measured on 2026-12-04 on a rented RTX 4060 Ti 16 GB (vast.ai), ComfyUI 0.47.0 (commit `46cae1d`) with dynamic VRAM, using the int8 models listed above and the workflows as shipped (prompt and seed in the files). Times are cold runs including model loading. "Difference" is the average per-pixel difference on a 0 to 255 scale. "Fine detail" is the mean absolute Laplacian of the grey image: higher is sharper at the pixel level.

| Run | Result | Time | Tiles |
| --- | --- | --- | --- |
| Stage 2 only (16.8 MP, 4 steps, denoise 0.5), tiled | Passed, no visible seams; peak 15.8 GB VRAM | 256 s; 34.4 s per step (3.8 s per tile) | 3 x 3 tiles of 2048 px on each step |
| Same, untiled (`tile_below_sigma = 0`, 65,536 tokens on the full canvas) | Passed; tiled vs untiled difference 2.4, tiled has about 5 % less fine detail (slightly softer forest texture) | 179 s; 29.5 s per step | none |
| Same, tiled, with `Qwen Image 2.1 Cache` `device = off` | Pixel-identical to the cached run, so the tiles share the prompt cache correctly | 255 s | 3 x 3 |
| `qwen_image_2.1_turbo_100mpx_three_stage.json` (10240 x 10240) | Passed, no visible seams (edge strength along tile blend lines within the range of the rest of the image); peak 15.8 GB VRAM; PNG 110 MB | 1043 s (about 17 min); the last stage's steps take 188 s each | stage 2: 3 x 3; stage 3: 7 x 7 tiles on each of 3 steps |
| `qwen_image_2.1_turbo_400mpx_four_stage.json` (20480 x 20480) | Passed, no visible seams; peak 15.6 GB VRAM; PNG 383 MB | 3765 s (about 63 min): stage 3 about 95 s per step, stage 4 21.5 min (647 s per step), the VAE decode at 20480 x 20480 about 22 min | stage 3: 5 x 5; stage 4: 13 x 13 tiles on each of 2 steps |

Stage 2 denoise sweep (4 steps each, same seed; differences from the lanczos-enlarged base; plain enlargement fine detail 3.83):

| Denoise | Sigmas run | Difference from the enlarged base | Fine detail | Look |
| --- | --- | --- | --- | --- |
| 0.4 | `0.666` to `0.181` | 9.7 | 5.16 | Layout unchanged |
| 0.5 (shipped) | `0.666` to `0.222` | 10.5 | 5.27 | Layout unchanged |
| 0.6 | `0.800` to `0.285` | 11.9 | 5.16 | Windows move and change shape |

Every enlarged stage adds pixel-level detail but softens mid-sized structure (the outlines of stones in a wall, for example). Measured at half and quarter size, the refined images have less edge contrast than a plain lanczos enlargement of the stage before: at 100 MP, 2.60 vs 3.23 at half size and 4.60 vs 6.72 at quarter size. This happens without tiling too (stage 2 untiled 13.7 vs 17.0 for the plain enlargement at quarter size; tiled 12.0), so it mostly comes from the Turbo model redrawing an enlarged image; lower denoise keeps more of it. At 1:1 the final 400 MP image is visibly softer than a lanczos enlargement of its 67 MP stage. The denoise of the last stages still needs tuning.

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
- **Model wrapper ordering:** Nodes that install a model wrapper before **Tiled Detail Steps** continue to work; this node runs its tiling inside theirs. A node placed after **Tiled Detail Steps** that replaces `model_function_wrapper` without chaining it disables tiling.
- **Console logging:** The node logs one line per tiled step, for example:
  `Tiled step at sigma 0.750: 5 x 5 tiles of 4096 x 4096 px`
  Use this log line to confirm tiling is active.
  After each tile it logs one more line with the time that tile took and an estimate of the time left in the step, for example:
  `Tile 7/25 at sigma 0.534: 9.1 s, about 2 min 46 s left in this step`
  ComfyUI's progress bar also moves after every tile, not only after every step.

## Tests

The test suite runs on CPU only and does not require ComfyUI or a GPU (only `torch` and `pytest`). From the repository root:

```bash
python -m pytest -q --rootdir=tests tests
```

`--rootdir=tests` is required because the repository root contains an `__init__.py` for ComfyUI. GitHub Actions runs this suite on every push and pull request.
