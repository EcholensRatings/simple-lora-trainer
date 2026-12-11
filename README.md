# simple-lora-trainer

A single-file LoRA trainer for **MOSS-Image** (OpenMOSS). Put images in
`images/`, optionally give each one a `.txt` caption with the same name, and
run one script. The result is a `.safetensors` LoRA that loads in Forge Neo and ComfyUI.

## Requirements

- An NVIDIA GPU with about 16 GB of VRAM. The frozen base model is held in fp8 (~4.7 GB).
- About 32 GB of system RAM. The Qwen3.5-9B text encoder (~17 GB in bf16) is held in RAM
  and copied to the GPU one layer at a time while it encodes captions.
- About 20 GB of free disk space for the text encoder and VAE, which download on the first
  run. Cached caption embeddings add about 1.5 MB per caption, in both disk and RAM.
- Python 3.10 or newer.

## Setup

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` installs the CUDA 13.2 build of PyTorch, which needs an
NVIDIA driver that supports CUDA 13.2 or newer (`nvidia-smi` shows the version).
For an older driver, change the `--extra-index-url` line and the `torch` pin
to a build from https://download.pytorch.org/whl/ that your driver supports.

On Windows it also installs `triton-windows`, which `torch.compile` needs
(`COMPILE`). Its version must match torch: 3.9 for torch 2.15, 3.7 for torch
2.13, and so on. If you change the torch pin, change that line too. It
bundles its own C compiler, so you don't need Visual Studio.

Put one MOSS-Image transformer checkpoint (any `.safetensors` file name) in
`model/`, or set `TRANSFORMER_PATH` to where yours is. The default
`model/*.safetensors` takes whichever single file is there; if several match,
the script stops and asks you to name one. Both checkpoint layouts work: the official one (separate q/k/v) and
ComfyUI-saved ones (fused qkv). The text encoder, tokenizer and VAE download
from `OpenMOSS-Team/MOSS-Image-Base` on Hugging Face.

## Dataset

Each image is captioned by the `.txt` file with the same name next to it, if
there is one:

```
images/
  dog_01.jpg
  dog_01.txt      a photo of sks dog lying on a beach
  dog_02.png
  dog_02.txt      a photo of sks dog in the snow, close-up
  dog_03.jpg      no .txt: trains on DEFAULT_CAPTION
  extra/
    dog_04.webp   sub-folders are scanned too
    dog_04.txt
```

- Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`.
- Captions are optional. An image without a `.txt` file trains on
  `DEFAULT_CAPTION`, which is the empty prompt unless you set it (for example
  to a trigger word like `sks style`).
- An empty `.txt` file trains that image on the empty prompt.
- Images that can't be opened and images whose short side is under
  `MIN_SHORT_SIDE` (768 px) are skipped and listed when the script starts.
  Upscaled small images teach the LoRA blur.
- Each image is resized to about 768×768 pixels in total, keeping its aspect
  ratio. Anything more elongated than 2:1 is center-cropped.
- The text encoder only runs for captions it hasn't seen before. The results
  are cached, so editing one caption re-encodes only that caption.
- Each image is VAE-encoded once, before training, and cached. Editing or
  replacing an image re-encodes only that image.
- After the first download, the model files load from the local Hugging Face
  cache, so training works without an internet connection.

## Training

```powershell
venv\Scripts\python.exe train_moss_lora.py
```

Each run writes to `output/<OUTPUT_NAME>/`:

| File | What it is |
| --- | --- |
| `<OUTPUT_NAME>.safetensors` | the final LoRA |
| `<OUTPUT_NAME>_epoch0.25.safetensors`, ... | a checkpoint each time another 1/`SAVES_PER_EPOCH` of an epoch is complete |
| `samples/epoch_0.25.png`, ... | preview grid at each checkpoint: base model next to the LoRA |
| `train_state.pt` | resume state (resuming continues the interrupted epoch in the same image order) |

Caption embeddings are cached in `output/text_embeds.pt` and image latents in
`output/latents.pt` (about 0.6 MB per image), shared by all runs.

With `COMPILE` on, the first steps and the first preview grid take a minute
or two longer while `torch.compile` builds its kernels. Later runs reuse its
on-disk cache.

Stopping and running the script again resumes from the last checkpoint. To
start a new run, change `OUTPUT_NAME` or delete that folder.

## Configuration

There are no command-line flags. All settings are constants in the
`# Config` block at the top of `train_moss_lora.py`. The ones you will most
likely change:

| Setting | Default | Notes |
| --- | --- | --- |
| `OUTPUT_NAME` | `moss_lora_768` | file name and output sub-folder |
| `EPOCHS` | `2` | passes over the dataset; fractions work; the start-up log shows the step count |
| `GRAD_ACCUM` | `4` | images per optimizer step |
| `LEARNING_RATE` | `1e-4` | |
| `RANK` / `ALPHA` | `32` / `32` | LoRA size and scale; keep them equal |
| `TRAIN_AREA` | `768 * 768` | training resolution, in pixels |
| `MIN_SHORT_SIDE` | `768` | smaller images are skipped; keep it at least the side of `TRAIN_AREA` |
| `FLIP_PROB` | `0.0` | `0.5` mirrors half the images; leave at 0 if they contain text, logos or other one-sided details |
| `DEFAULT_CAPTION` | `""` | caption for images with no `.txt` file; `""` is the empty prompt |
| `CAPTION_DROPOUT` | `0.05` | fraction of steps trained on the empty prompt |
| `SAMPLE_PROMPTS` | `[]` | preview prompts, one grid row each; when empty, `SAMPLE_COUNT` non-empty captions spread across the dataset are used (the empty prompt if there are none) |
| `SAMPLE_COUNT` | `6` | number of preview rows taken from the dataset |
| `SAVES_PER_EPOCH` | `4` | checkpoint + preview grid every 1/4 epoch |
| `SAMPLE_PREVIEWS` | `True` | set to `False` to save checkpoints without preview grids |
| `BASE_FP8` | `True` | set to `False` to keep the base model in bf16 (~9.5 GB) |
| `FP8_MATMUL` | `True` | runs the base model's matmuls on fp8 tensor cores (RTX 40xx or newer): about 1.8× faster, slightly less exact |
| `COMPILE` | `True` | `torch.compile` each block; needs `triton-windows` on Windows |
| `UNCHECKPOINTED_BLOCKS` | `16` | blocks that skip gradient checkpointing: faster, ~0.26 GB of VRAM each; lower it if you run out of memory |

## Using the LoRA

The saved keys follow ai-toolkit's MOSS layout
(`diffusion_model.layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}.lora_A/B.weight`).
The alpha scale is already folded into `lora_B`, so strength 1.0 in Forge Neo
or ComfyUI matches what the trainer used. Block 22 has no LoRA, matching
MOSS's CFG negative branch and ai-toolkit's MOSS LoRAs.

## License

MIT. See [LICENSE](LICENSE). The model code is a port of OpenMOSS's reference
MOSS-Image pipeline (Apache-2.0).
