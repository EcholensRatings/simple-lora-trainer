"""
LoRA trainer for MOSS-Image (OpenMOSS).

Trains an ordinary LoRA on the images in IMAGES_DIR, each optionally captioned
by the .txt file with the same name next to it:

    images/cat_01.png   images/cat_01.txt   ("a photo of sks cat on a sofa")
    images/cat_02.jpg   images/cat_02.txt
    images/cat_03.jpg   (no .txt: trains on DEFAULT_CAPTION)
    ...

Sub-folders are scanned too. Every step applies the LoRA at strength 1 and uses
the ordinary flow-matching loss on one image with its caption.

Output keys use ai-toolkit's MOSS layout
(diffusion_model.layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}.lora_A/B.weight, no
alpha: the scale is baked into lora_B). Forge Neo and ComfyUI load that format on
both fused-qkv (ComfyUI-saved) and split-qkv (official) checkpoints.

Run from this folder:
    venv\\Scripts\\python.exe train_moss_lora.py

First run downloads the Qwen3.5-9B text encoder (~17 GB) and the FLUX.2 VAE from
HF_REPO into the Hugging Face cache; later runs load them from the cache without
touching the network. The text encoder runs on the GPU before training starts,
only for captions it has not seen; embeddings are cached in TEXT_EMBEDS_PATH
(shared by all runs), so editing a caption only re-encodes that caption. Images
are likewise VAE-encoded once and cached in LATENTS_PATH.

Speed: the frozen blocks run their matmuls on fp8 tensor cores (FP8_MATMUL), are
compiled with torch.compile (COMPILE; needs triton-windows on Windows, see
requirements.txt), and the last UNCHECKPOINTED_BLOCKS blocks skip gradient
checkpointing. The first steps and the first preview are slow while compiling.
"""

import gc
import importlib.util
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

# =============================================================================
# Config
# =============================================================================
DATA_DIR = Path(__file__).resolve().parent
IMAGES_DIR = DATA_DIR / "images"  # foo.jpg is captioned by foo.txt in the same folder (optional); sub-folders included
DEFAULT_CAPTION = ""             # caption for images with no .txt file; "" = empty prompt, or e.g. a trigger word like "sks style"

TRANSFORMER_PATH = DATA_DIR / "model" / "*.safetensors"  # MOSS-Image transformer checkpoint; wildcards OK if they match exactly one file
HF_REPO = "OpenMOSS-Team/MOSS-Image-Base"  # text encoder, tokenizer and VAE come from here

OUTPUT_NAME = "moss_lora_768"
OUTPUT_DIR = DATA_DIR / "output" / OUTPUT_NAME  # checkpoints, resume state, previews
TEXT_EMBEDS_PATH = DATA_DIR / "output" / "text_embeds.pt"  # caption-embedding cache, keyed by caption text, shared by all runs
LATENTS_PATH = DATA_DIR / "output" / "latents.pt"  # VAE-latent cache, keyed by image file and resize settings, shared by all runs

# LoRA
RANK = 8
ALPHA = 8.0                    # keep equal to RANK: the update is scaled by ALPHA / RANK
LORA_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
SKIP_LORA_LAYERS = (22,)        # MOSS skips block 22 in the CFG negative branch; ai-toolkit's MOSS LoRAs leave it out too

# Data
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
TRAIN_AREA = 768 * 768          # every image is resized to ~this many pixels, aspect kept, sides multiples of 16
MIN_SHORT_SIDE = 768            # smaller images are skipped: upscaling them teaches the LoRA blur. Keep >= sqrt(TRAIN_AREA)
MAX_ASPECT = 2.0                # center-crop anything more elongated than 2:1
CAPTION_DROPOUT = 0.05          # fraction of steps trained on the empty prompt, so the CFG negative branch keeps up
FLIP_PROB = 0.0                 # 0.5 doubles the data, but mirrors anything asymmetric (text, logos, a hair part)
NUM_WORKERS = 4

# Optimization
EPOCHS = 8                      # passes over the dataset; fractions work (e.g. 1.5)
GRAD_ACCUM = 4                  # images per optimizer step (micro-batch is 1 image)
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 100
GRAD_CLIP = 1.0
TIMESTEP_SHIFT = 3.0            # sigma = shift(sigmoid(N(0,1))); MOSS samples with shift 5
SEED = 0

# Speed and memory
BASE_FP8 = True                 # frozen block weights in fp8 (~4.7 GB instead of ~9.5 GB)
FP8_MATMUL = True               # run those blocks' matmuls on fp8 tensor cores (~2x faster); needs BASE_FP8 and an RTX 40xx or newer
COMPILE = True                  # torch.compile each block, fusing its elementwise ops; needs Triton (pip install triton-windows on Windows)
UNCHECKPOINTED_BLOCKS = 16      # last N of the 42 blocks skip gradient checkpointing: each ~6 ms/image faster but holds ~0.26 GB
                                # (~0.55 GB without COMPILE). Lower it on out-of-memory; raise it while the logged vram stays under ~13 GB
TEXT_ENCODER_BATCH_TOKENS = 16384  # captions per text-encoder pass x their padded length; lower it if encoding runs out of VRAM

# Checkpoints and preview grids
SAVES_PER_EPOCH = 1             # LoRA checkpoint + preview grid each time another 1/4 epoch is complete
SAMPLE_PREVIEWS = True          # False: save checkpoints only, no preview grids
RESUME = True                   # continue from OUTPUT_DIR/train_state.pt if it exists
LOG_EVERY = 10                  # optimizer steps between log lines
SAMPLE_PROMPTS = []             # one grid row per prompt; empty = SAMPLE_COUNT captions spread across the dataset
SAMPLE_COUNT = 4
SAMPLE_MULTIPLIERS = (0.0, 1.0)  # grid columns: 0 = base model, 1 = LoRA as trained
SAMPLE_WIDTH = 768
SAMPLE_HEIGHT = 768
SAMPLE_STEPS = 30
SAMPLE_CFG = 3.0
SAMPLE_UNCOND_SKIP_LAYERS = (22,)  # MOSS default: negative branch skips block 22
SAMPLE_SHIFT = 5.0
SAMPLE_SEED = 42

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16


# =============================================================================
# MOSS-Image transformer
# Port of OpenMOSS's reference pipeline_moss_image.py (Apache-2.0) with frozen
# (optionally fp8) base weights, LoRA on the block projections and gradient
# checkpointing. One text length per batch (training uses batch size 1).
# =============================================================================
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def to_fp8(x):
    """x ~= q * scale, with q in e4m3 and one fp32 scale for the whole tensor.

    Per-tensor rather than per-row: fp8 matmuls on RTX 40xx only take per-tensor scales, and on MOSS's
    weights the quantization error is the same either way (2.65% vs 2.64%).
    """
    scale = (x.abs().amax().float().clamp(min=1e-12) / FP8_MAX).to(x.dtype)
    return (x / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale.float()


class FP8Linear(torch.autograd.Function):
    """x @ (weight * scale).T for a frozen e4m3 weight.

    The base layers need no weight gradient, so backward only needs the weight: nothing else is saved,
    in particular no bf16 copy of the weight (which F.linear would keep for every block that skips
    gradient checkpointing).
    """

    @staticmethod
    def forward(ctx, x, weight, scale):
        ctx.save_for_backward(weight, scale)
        if not FP8_MATMUL:
            return F.linear(x, weight.to(x.dtype) * scale.to(x.dtype))
        xq, xs = to_fp8(x.reshape(-1, x.shape[-1]))
        y = torch._scaled_mm(xq, weight.t(), scale_a=xs, scale_b=scale, out_dtype=x.dtype)
        return y.view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, grad):
        weight, scale = ctx.saved_tensors
        if not FP8_MATMUL:
            return grad @ (weight.to(grad.dtype) * scale.to(grad.dtype)), None, None
        gq, gs = to_fp8(grad.reshape(-1, grad.shape[-1]))
        # fp8 matmuls take their second operand column-major, so the weight is transposed into a temporary copy
        dx = torch._scaled_mm(gq, weight.t().contiguous().t(), scale_a=gs, scale_b=scale, out_dtype=grad.dtype)
        return dx.view(*grad.shape[:-1], -1), None, None


class FrozenLinear(nn.Module):
    def __init__(self, weight, bias, fp8):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        weight = weight.to(DEVICE)
        if fp8:
            q, scale = to_fp8(weight.float())
            self.register_buffer("weight", q)
            self.register_buffer("scale", scale)
        else:
            self.register_buffer("weight", weight.to(DTYPE))
            self.register_buffer("scale", None)
        self.register_buffer("bias", None if bias is None else bias.to(DEVICE, DTYPE))

    def forward(self, x):
        if self.scale is None:
            return F.linear(x, self.weight.to(x.dtype), self.bias)
        y = FP8Linear.apply(x, self.weight, self.scale)
        return y if self.bias is None else y + self.bias


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(RANK, base.in_features, device=DEVICE))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, RANK, device=DEVICE))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.multiplier = 1.0

    def forward(self, x):
        y = self.base(x)
        if self.multiplier == 0.0:
            return y
        lora = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return y + lora * (self.multiplier * ALPHA / RANK)


class RMSNorm(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight.to(DEVICE, DTYPE))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


def situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def rotate(x, rope):
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def attention(q, k, v, rope, heads):
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = rotate(q.reshape(shape), rope).transpose(1, 2)
    k = rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    return F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v).transpose(1, 2).flatten(2)


def rope_table(height, width, text_len, head_dim, device):
    # Axes (r, f, h, w); sequence order is image tokens then text tokens.
    num_bands = head_dim // 8
    bands = (1 / (10000.0 ** (torch.arange(num_bands, dtype=torch.float32) / num_bands))).to(device)
    h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    image = torch.stack((torch.zeros_like(h), torch.full_like(h, text_len), h, w), -1).flatten(0, 1).float()
    image[:, 2] -= (height - 1) / 2
    image[:, 3] -= (width - 1) / 2
    text = torch.zeros(text_len, 4, device=device, dtype=torch.float32)
    text[:, 1] = torch.arange(text_len, device=device)
    phase = torch.cat((image, text), 0).unsqueeze(-1) * bands
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


class TextBlock(nn.Module):
    def __init__(self, sd, p, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(sd.pop(p + "norm1.weight")), RMSNorm(sd.pop(p + "norm2.weight"))
        self.q_norm, self.k_norm = RMSNorm(sd.pop(p + "q_norm.weight")), RMSNorm(sd.pop(p + "k_norm.weight"))
        for name in ("qkv", "proj", "ffn_gate", "ffn_up", "ffn_down"):
            setattr(self, name, FrozenLinear(sd.pop(p + name + ".weight"), sd.pop(p + name + ".bias"), False))

    def forward(self, x, rope):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(attention(q, k, v, rope, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class Block(nn.Module):
    def __init__(self, sd, p, heads, index):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(sd.pop(p + "norm1.weight")), RMSNorm(sd.pop(p + "norm2.weight"))
        self.q_norm, self.k_norm = RMSNorm(sd.pop(p + "q_norm.weight")), RMSNorm(sd.pop(p + "k_norm.weight"))
        if p + "proj.qkv.weight" in sd:  # ComfyUI-saved checkpoints fuse q/k/v
            q, k, v = sd.pop(p + "proj.qkv.weight").chunk(3, 0)
        else:
            q, k, v = (sd.pop(f"{p}proj.{n}.weight") for n in ("q", "k", "v"))
        weights = {"q": q, "k": k, "v": v, "o": sd.pop(p + "proj.o.weight"),
                   "ffn_up_gate": sd.pop(p + "proj.ffn_up_gate.weight"), "ffn_down": sd.pop(p + "proj.ffn_down.weight")}
        self.proj = nn.ModuleDict()
        for name, w in weights.items():
            layer = FrozenLinear(w, None, BASE_FP8)
            if name in LORA_TARGETS and index not in SKIP_LORA_LAYERS:
                layer = LoRALinear(layer)
            self.proj[name] = layer

    def forward(self, x, rope, mod):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.unbind(1)
        y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        q = self.q_norm(self.proj["q"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(self.proj["k"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj["o"](attention(q, k, self.proj["v"](y), rope, self.heads)) * gate_a[:, None]
        y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](situ(hidden, gate)) * gate_f[:, None]


class MOSSTransformer(nn.Module):
    """Built directly from a (prefix-stripped) state dict; consumes every key it uses."""

    def __init__(self, sd):
        super().__init__()
        dim, self.latent_channels = sd["video_embedder.weight"].shape
        self.head_dim = sd["layers.0.q_norm.weight"].shape[0]
        heads = dim // self.head_dim
        num_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("layers."))
        num_text = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("text_embedder.blocks."))

        def linear(name, bias=True):
            return FrozenLinear(sd.pop(name + ".weight"), sd.pop(name + ".bias") if bias else None, False)

        self.video_embedder = linear("video_embedder")
        self.text_proj = linear("text_embedder.proj")
        self.text_blocks = nn.ModuleList([TextBlock(sd, f"text_embedder.blocks.{i}.", heads) for i in range(num_text)])
        self.time_in, self.time_out = linear("time_embedding.0"), linear("time_embedding.2")
        self.shared_block_modulation = linear("shared_block_modulation")
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(Block(sd, f"layers.{i}.", heads, i))
            torch.cuda.empty_cache()
        self.final_norm_video = RMSNorm(sd.pop("final_norm_video.weight"))
        self.final_linear_video = linear("final_linear_video", bias=False)
        self.video_head_modulation = linear("video_head_modulation")
        sd.pop("rope.bands", None)  # derived constant in the official format
        if sd:
            raise ValueError(f"Checkpoint has keys this trainer does not understand: {sorted(sd)[:10]}")
        self.lora_modules = {f"layers.{i}.proj.{name}": m for i, layer in enumerate(self.layers)
                             for name, m in layer.proj.items() if isinstance(m, LoRALinear)}

    def forward(self, x, sigma, context, skip_layers=()):
        """x: [B, C, H, W] normalized latents, sigma: [B] in [0, 1], context: [B, S, text_dim]."""
        batch, _, height, width = x.shape
        half = self.time_in.in_features // 2
        freq = 10000 ** (-torch.arange(half, device=x.device, dtype=torch.float64) / half)
        phase = (sigma.double() * 1000)[:, None] * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float().to(DTYPE)
        time = self.time_out(F.silu(self.time_in(embedding))).float()
        mod = self.shared_block_modulation(time.to(DTYPE)).view(batch, 6, -1)
        head = self.video_head_modulation(time.to(DTYPE)).view(batch, 2, -1)

        video = self.video_embedder(x.flatten(2).transpose(1, 2).to(DTYPE).contiguous())
        rope = rope_table(height, width, context.shape[1], self.head_dim, x.device).to(video.dtype)
        text = self.text_proj(context.to(DTYPE))
        for block in self.text_blocks:
            text = block(text, rope[:, height * width:])
        h = torch.cat((video, text), 1)
        for i, layer in enumerate(self.layers):
            if i in skip_layers:
                continue
            if torch.is_grad_enabled() and i < len(self.layers) - UNCHECKPOINTED_BLOCKS:
                h = checkpoint(layer, h, rope, mod, use_reentrant=False)
            else:
                h = layer(h, rope, mod)
        h = self.final_norm_video(h[:, : height * width])
        h = h * (1 + head[:, 1, None]) + head[:, 0, None]
        return self.final_linear_video(h).transpose(1, 2).reshape(batch, -1, height, width)


def find_transformer():
    """The checkpoint TRANSFORMER_PATH points to. Its file name may be a pattern like *.safetensors."""
    matches = sorted(TRANSFORMER_PATH.parent.glob(TRANSFORMER_PATH.name))
    if not matches:
        raise SystemExit(f"No transformer checkpoint matches {TRANSFORMER_PATH}.")
    if len(matches) > 1:
        raise SystemExit(f"{TRANSFORMER_PATH} matches {len(matches)} checkpoints "
                         f"({', '.join(p.name for p in matches)}); set TRANSFORMER_PATH to the one to train on.")
    return matches[0]


def load_transformer(path):
    print(f"Loading transformer from {path} ({'fp8' if BASE_FP8 else 'bf16'} base weights)")
    sd = {}
    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():
            name = key
            for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer.", "model."):
                if name.startswith(prefix):
                    name = name[len(prefix):]
                    break
            sd[name] = f.get_tensor(key)
    model = MOSSTransformer(sd).eval().requires_grad_(False)
    model.checkpoint_name = path.name  # recorded in the saved LoRA's metadata
    for m in model.lora_modules.values():
        m.lora_A.requires_grad_(True)
        m.lora_B.requires_grad_(True)
    if COMPILE:
        # All blocks share one Block.forward; each variant (training, previews at each LoRA strength,
        # block 22 without LoRA, new sequence lengths) is a recompile, more than the default limit of 8.
        torch._dynamo.config.recompile_limit = 64
        for layer in model.layers:
            layer.compile()
    del sd
    gc.collect()
    return model


def set_multiplier(model, value):
    for m in model.lora_modules.values():
        m.multiplier = value


# =============================================================================
# Text encoder and VAE
# =============================================================================
def from_hub(cls, **kwargs):
    """cls.from_pretrained(HF_REPO) from the local Hugging Face cache; only goes online if something isn't cached."""
    try:
        return cls.from_pretrained(HF_REPO, local_files_only=True, **kwargs)
    except OSError:
        return cls.from_pretrained(HF_REPO, **kwargs)


def stream_to_gpu(module):
    """Keep the module's weights on the CPU and copy them to the GPU only while it runs."""
    tensors = [(t, t.data) for t in (*module.parameters(), *module.buffers())]

    def load(*_):
        for t, cpu in tensors:
            t.data = cpu.to(DEVICE)

    def unload(*_):
        for t, cpu in tensors:
            t.data = cpu

    module.register_forward_pre_hook(load)
    module.register_forward_hook(unload)


@torch.no_grad()
def encode_prompts(prompts):
    """Qwen3.5 last hidden state over the chat template, as in the official pipeline.

    Cached on disk by prompt text. Returned on the CPU as [1, S, D]; move each to the GPU when used.

    Runs on the GPU before the VAE and transformer are loaded. The ~16 GB of decoder layers don't fit, so
    each layer's weights are copied in only while it runs, and prompts go through in length-sorted batches
    so each copy serves many prompts. Prompts are right-padded: the model is causal (attention, conv and
    delta-rule recurrence), so padding after a prompt never changes that prompt's hidden states.
    """
    path = TEXT_EMBEDS_PATH
    cache = torch.load(path, weights_only=True) if path.exists() else {}
    missing = [p for p in dict.fromkeys(prompts) if p not in cache]
    if missing:
        from transformers import AutoModel, AutoTokenizer

        print(f"Encoding {len(missing)} prompt(s) with the text encoder (cached for later runs)")
        tokenizer = from_hub(AutoTokenizer, subfolder="tokenizer")
        text_model = from_hub(AutoModel, subfolder="text_encoder", dtype=torch.bfloat16).language_model.eval()
        for name, child in text_model.named_children():
            if name == "layers":
                for layer in child:
                    stream_to_gpu(layer)
            else:
                child.to(DEVICE)  # token embeddings (~2 GB), final norm, rotary table

        token_ids = []
        for prompt in missing:
            text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=True)
            token_ids.append(tokenizer(text)["input_ids"])
        batches = []
        for i in sorted(range(len(missing)), key=lambda i: len(token_ids[i])):
            if batches and (len(batches[-1]) + 1) * len(token_ids[i]) <= TEXT_ENCODER_BATCH_TOKENS:
                batches[-1].append(i)
            else:
                batches.append([i])

        pad_id = tokenizer.pad_token_id or 0
        t0, done = time.time(), 0
        for n, batch in enumerate(batches, 1):
            lengths = [len(token_ids[i]) for i in batch]
            ids = torch.full((len(batch), max(lengths)), pad_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row, (i, length) in enumerate(zip(batch, lengths)):
                ids[row, :length] = torch.tensor(token_ids[i])
                mask[row, :length] = 1
            hidden = text_model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE), use_cache=False).last_hidden_state
            hidden = hidden.to(torch.bfloat16).cpu()
            for row, (i, length) in enumerate(zip(batch, lengths)):
                cache[missing[i]] = hidden[row, :length].clone()
            done += len(batch)
            if n % 10 == 0 or n == len(batches):
                elapsed = time.time() - t0
                print(f"  {done}/{len(missing)} encoded, {elapsed:.0f}s, ETA {elapsed / done * (len(missing) - done):.0f}s")
        del text_model
        gc.collect()
        torch.cuda.empty_cache()
        tmp = path.with_suffix(".pt.tmp")
        torch.save(cache, tmp)
        tmp.replace(path)
    return {p: cache[p][None] for p in prompts}


def load_vae():
    from diffusers import AutoencoderKLFlux2

    vae = from_hub(AutoencoderKLFlux2, subfolder="vae", torch_dtype=torch.float32)
    return vae.to(DEVICE).eval().requires_grad_(False)


@torch.no_grad()
def vae_encode(vae, pixels):
    """[B, 3, H, W] in [-1, 1] -> MOSS latents [B, 128, H/16, W/16] (FLUX.2 VAE, 2x2 patchify, BN-normalized)."""
    z = vae.encode(pixels.to(DEVICE, torch.float32)).latent_dist.mode()
    b, c, h, w = z.shape
    z = z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
    return (z - mean) / std


@torch.no_grad()
def vae_decode(vae, z):
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
    z = z.float() * std + mean
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    return vae.decode(z, return_dict=False)[0].clamp(-1, 1)


# =============================================================================
# Data
# =============================================================================
def build_dataset():
    """Returns [(image_path, caption)]: every usable image in IMAGES_DIR, captioned by its same-name .txt or DEFAULT_CAPTION."""
    files = sorted(p for p in IMAGES_DIR.rglob("*") if p.is_file())
    images = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
    unsupported = sum(p.suffix.lower() not in (*IMAGE_EXTS, ".txt") for p in files)

    entries, no_txt = [], set()
    for path in images:
        txt = path.with_suffix(".txt")
        if txt.is_file():
            caption = txt.read_text(encoding="utf-8-sig").strip()  # utf-8-sig: Notepad's BOM
        else:
            caption = DEFAULT_CAPTION
            no_txt.add(path)
        entries.append((path, caption))

    def image_size(path):
        try:
            with Image.open(path) as im:
                return im.size
        except Exception:
            return None

    print(f"Scanning {len(entries)} images in {IMAGES_DIR}...")
    with ThreadPoolExecutor(16) as ex:
        sizes = list(ex.map(image_size, [p for p, _ in entries]))

    items, unreadable, too_small = [], [], []
    upscaled = uncaptioned = empty_txt = 0
    for (path, caption), size in zip(entries, sizes):
        if size is None:
            unreadable.append(path)
        elif min(size) < MIN_SHORT_SIDE:
            too_small.append(path)
        else:
            upscaled += size[0] * size[1] < TRAIN_AREA
            uncaptioned += path in no_txt
            empty_txt += path not in no_txt and not caption
            items.append((str(path), caption))

    def names(paths):
        shown = ", ".join(p.relative_to(IMAGES_DIR).as_posix() for p in paths[:10])
        return shown + (f", ... (+{len(paths) - 10})" if len(paths) > 10 else "")

    if unreadable:
        print(f"Skipping {len(unreadable)} unreadable image(s): {names(unreadable)}")
    if too_small:
        print(f"Skipping {len(too_small)} image(s) with a short side under {MIN_SHORT_SIDE}px: {names(too_small)}")
    if not items:
        raise SystemExit(f"No usable images in {IMAGES_DIR}.")

    print(f"\nUsing {len(items)} images, {len({c for _, c in items})} distinct captions.")
    if uncaptioned:
        default = repr(DEFAULT_CAPTION) if DEFAULT_CAPTION else "the empty prompt"
        print(f"  {uncaptioned} image(s) have no .txt caption; they train on {default} (DEFAULT_CAPTION).")
    if empty_txt:
        print(f"  {empty_txt} caption file(s) are empty; those images train on the empty prompt.")
    if upscaled:
        print(f"  {upscaled} image(s) are under {TRAIN_AREA / 1e6:.2f} MP and get upscaled (may come out soft).")
    if unsupported:
        print(f"  Ignored {unsupported} other file(s) (e.g. HEIC).")
    print()
    return items


def load_image(path, flip):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    if w > h * MAX_ASPECT:
        cw = int(h * MAX_ASPECT)
        im = im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
    elif h > w * MAX_ASPECT:
        ch = int(w * MAX_ASPECT)
        im = im.crop((0, (h - ch) // 2, w, (h - ch) // 2 + ch))
    w, h = im.size
    scale = math.sqrt(TRAIN_AREA / (w * h))
    tw, th = max(16, round(w * scale / 16) * 16), max(16, round(h * scale / 16) * 16)
    s = max(tw / w, th / h)
    rw, rh = max(tw, round(w * s)), max(th, round(h * s))
    im = im.resize((rw, rh), Image.LANCZOS)
    left, top = (rw - tw) // 2, (rh - th) // 2
    im = im.crop((left, top, left + tw, top + th))
    if flip:
        im = ImageOps.mirror(im)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 127.5 - 1


class ImageDataset(Dataset):
    """(key, pixels) for each (key, path, flip) job; pixels is None if the image can't be decoded."""

    def __init__(self, jobs):
        self.jobs = jobs

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, i):
        key, path, flip = self.jobs[i]
        try:
            return key, load_image(path, flip)
        except Exception as e:
            print(f"Unreadable image, skipping: {path} ({e})")
            return key, None


def latent_key(path, flip):
    """Changes whenever the image file or the resize settings change, so stale latents are never used."""
    st = os.stat(path)
    return f"{path}|{st.st_size}|{st.st_mtime_ns}|{TRAIN_AREA}|{MAX_ASPECT}|{'flipped' if flip else ''}"


@torch.no_grad()
def encode_latents(vae, items):
    """VAE latents of every image (and its mirror image if FLIP_PROB > 0), cached on disk like the captions.

    Returns (items that could be decoded, [[latent, mirrored latent], ...]), latents fp16 [128, H/16, W/16] on the CPU.
    """
    path = LATENTS_PATH
    cache = torch.load(path, weights_only=True) if path.exists() else {}
    flips = (False, True) if FLIP_PROB > 0 else (False,)
    keys = [[latent_key(p, flip) for flip in flips] for p, _ in items]
    jobs = [(key, p, flip) for (p, _), ks in zip(items, keys) for key, flip in zip(ks, flips) if key not in cache]
    if jobs:
        print(f"Encoding {len(jobs)} image(s) with the VAE (cached for later runs)")
        t0 = time.time()
        loader = DataLoader(ImageDataset(jobs), batch_size=None, num_workers=NUM_WORKERS)
        for n, (key, pixels) in enumerate(loader, 1):
            if pixels is not None:
                cache[key] = vae_encode(vae, pixels[None])[0].to(torch.float16).cpu()
            if n % 50 == 0 or n == len(jobs):
                elapsed = time.time() - t0
                print(f"  {n}/{len(jobs)} encoded, {elapsed:.0f}s, ETA {elapsed / n * (len(jobs) - n):.0f}s")
        tmp = path.with_suffix(".pt.tmp")
        torch.save(cache, tmp)
        tmp.replace(path)

    kept, latents = [], []
    for item, ks in zip(items, keys):
        if all(key in cache for key in ks):
            kept.append(item)
            latents.append([cache[key] for key in ks])
    if len(kept) < len(items):
        print(f"Skipping {len(items) - len(kept)} image(s) that could not be decoded.")
    return kept, latents


def shuffled_indices(size, seed, skip):
    """Endless run of shuffled epochs (every image once per epoch), the same order on every run.

    The first `skip` indices are dropped, so a resumed run picks up mid-epoch where the last one stopped.
    """
    g = torch.Generator().manual_seed(seed)
    while True:
        order = torch.randperm(size, generator=g).tolist()
        yield from order[skip:]
        skip = max(0, skip - size)


def sample_sigma():
    u = torch.sigmoid(torch.randn(()))
    return float(TIMESTEP_SHIFT * u / (1 + (TIMESTEP_SHIFT - 1) * u))


# =============================================================================
# Previews (official MOSSImageScheduler sigmas, Euler, CFG with block-22-skipped negative)
# =============================================================================
def moss_sigmas(steps):
    total = 1000

    def grid(count, shift):
        values = torch.linspace(1, shift / (total + shift - 1), count)
        return shift * values / (1 + (shift - 1) * values)

    sigmas = grid(steps, SAMPLE_SHIFT)
    training = grid(total, 1.0).flip(0)
    upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)
    sigmas = torch.unique_consecutive(training[nearest])
    return torch.cat((sigmas, sigmas.new_zeros(1))).tolist()


@torch.no_grad()
def sample_previews(model, vae, embeds, prompts, epoch, base_images):
    """base_images: prompt -> base-model image. The base column never changes, so it is rendered once and reused."""
    vae.to(DEVICE)  # kept on the CPU between previews: training only needs the cached latents
    sigmas = moss_sigmas(SAMPLE_STEPS)
    uncond_context = embeds[""].to(DEVICE)
    rows = []
    for prompt in prompts:
        context = embeds[prompt].to(DEVICE)
        row = []
        for strength in SAMPLE_MULTIPLIERS:
            if strength == 0 and prompt in base_images:
                row.append(base_images[prompt])
                continue
            set_multiplier(model, strength)
            g = torch.Generator(DEVICE).manual_seed(SAMPLE_SEED)
            x = torch.randn((1, model.latent_channels, SAMPLE_HEIGHT // 16, SAMPLE_WIDTH // 16),
                            generator=g, device=DEVICE, dtype=torch.float32)
            for s, s_next in zip(sigmas[:-1], sigmas[1:]):
                t = torch.full((1,), s, device=DEVICE)
                cond = model(x, t, context).float()
                uncond = model(x, t, uncond_context, skip_layers=SAMPLE_UNCOND_SKIP_LAYERS).float()
                x = x + (s_next - s) * (uncond + SAMPLE_CFG * (cond - uncond))
            img = (vae_decode(vae, x)[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5
            row.append(Image.fromarray(img.round().clip(0, 255).astype(np.uint8)))
            if strength == 0:
                base_images[prompt] = row[-1]
        rows.append(row)
    set_multiplier(model, 1.0)
    vae.cpu()

    label_h = 32
    grid = Image.new("RGB", (SAMPLE_WIDTH * len(SAMPLE_MULTIPLIERS), label_h + SAMPLE_HEIGHT * len(rows)), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=22)
    for c, strength in enumerate(SAMPLE_MULTIPLIERS):
        label = "base model" if strength == 0 else f"LoRA {strength:g}"
        draw.text((c * SAMPLE_WIDTH + 10, 4), label, fill="black", font=font)
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            grid.paste(img, (c * SAMPLE_WIDTH, label_h + r * SAMPLE_HEIGHT))
    path = OUTPUT_DIR / "samples" / f"epoch_{epoch:.2f}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
    print(f"Saved preview grid {path}")


# =============================================================================
# Saving
# =============================================================================
def save_lora(model, path, step, num_images):
    scale = ALPHA / RANK
    tensors = {}
    for name, m in model.lora_modules.items():
        tensors[f"diffusion_model.{name}.lora_A.weight"] = m.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[f"diffusion_model.{name}.lora_B.weight"] = (m.lora_B.detach() * scale).to(torch.bfloat16).cpu().contiguous()
    metadata = {
        "format": "pt",
        "name": OUTPUT_NAME,
        "ss_output_name": OUTPUT_NAME,
        "ss_base_model_version": "moss_image",
        "modelspec.architecture": "moss/lora",
        "ss_network_dim": str(RANK),
        "ss_network_alpha": str(RANK),  # ALPHA/RANK is already folded into lora_B
        "ss_num_train_images": str(num_images),
        "training_info": json.dumps({"step": step, "epoch": round(step * GRAD_ACCUM / num_images, 3),
                                     "images": num_images, "base": model.checkpoint_name}),
    }
    save_file(tensors, str(path), metadata=metadata)
    print(f"Saved LoRA {path}")


def save_state(model, optimizer, scheduler, step):
    lora = {name: (m.lora_A.detach().cpu(), m.lora_B.detach().cpu()) for name, m in model.lora_modules.items()}
    tmp = OUTPUT_DIR / "train_state.pt.tmp"
    torch.save({"step": step, "lora": lora, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, tmp)
    tmp.replace(OUTPUT_DIR / "train_state.pt")


# =============================================================================
# Training
# =============================================================================
def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Settings problems surface here, before the slow caption and image encoding.
    transformer_path = find_transformer()
    if BASE_FP8 and FP8_MATMUL and torch.cuda.get_device_capability() < (8, 9):
        raise SystemExit("FP8_MATMUL needs an RTX 40xx or newer GPU (compute capability 8.9); set FP8_MATMUL = False.")
    if COMPILE:
        triton = importlib.util.find_spec("triton")
        if triton is None:
            raise SystemExit("COMPILE needs Triton. On Windows: pip install triton-windows (version: see requirements.txt), "
                             "or set COMPILE = False.")
        # triton-windows bundles a C compiler but only finds it in the system site-packages, not a per-user install.
        tcc = Path(triton.origin).parent / "runtime" / "tcc" / "tcc.exe"
        if "CC" not in os.environ and tcc.exists():
            os.environ["CC"] = str(tcc)
    items = build_dataset()
    captions = list(dict.fromkeys(caption for _, caption in items))
    previewable = [c for c in captions if c] or [""]  # prefer real captions; all-uncaptioned data previews the empty prompt
    count = min(SAMPLE_COUNT, len(previewable))
    sample_prompts = SAMPLE_PROMPTS or [previewable[i * len(previewable) // count] for i in range(count)]
    base_images = {}
    if SAMPLE_PREVIEWS:
        print("Preview prompts:\n" + "\n".join(f"  {p!r}" for p in sample_prompts) + "\n")
    embeds = encode_prompts([*captions, "", *sample_prompts])
    vae = load_vae()
    items, latents = encode_latents(vae, items)
    vae.cpu()  # back on the GPU only while previews decode
    model = load_transformer(transformer_path)

    params = [p for m in model.lora_modules.values() for p in (m.lora_A, m.lora_B)]
    print(f"LoRA: rank {RANK}, {len(model.lora_modules)} modules, {sum(p.numel() for p in params) / 1e6:.1f}M params")
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / WARMUP_STEPS))

    start = 0
    state_path = OUTPUT_DIR / "train_state.pt"
    if RESUME and state_path.exists():
        state = torch.load(state_path, weights_only=True)
        for name, (a, b) in state["lora"].items():
            model.lora_modules[name].lora_A.data.copy_(a)
            model.lora_modules[name].lora_B.data.copy_(b)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["step"]
        print(f"Resumed from step {start} (epoch {start * GRAD_ACCUM / len(items):.2f})")

    # Steps after which each 1/SAVES_PER_EPOCH of an epoch is complete -> that epoch count.
    total_steps = math.ceil(EPOCHS * len(items) / GRAD_ACCUM)
    saves = {}
    for k in range(1, math.ceil(EPOCHS * SAVES_PER_EPOCH) + 1):
        epoch = min(k / SAVES_PER_EPOCH, EPOCHS)
        saves[min(total_steps, math.ceil(epoch * len(items) / GRAD_ACCUM))] = epoch
    if start >= total_steps:
        print(f"Already at step {start} of {total_steps} ({EPOCHS:g} epochs); nothing to do.")
        return

    order = shuffled_indices(len(items), SEED, start * GRAD_ACCUM)

    print(f"Training {EPOCHS:g} epochs over {len(items)} images = {total_steps} steps of {GRAD_ACCUM} images, "
          f"~{TRAIN_AREA / 1e6:.2f} MP per image. Saving every 1/{SAVES_PER_EPOCH} epoch "
          f"(every ~{len(items) / SAVES_PER_EPOCH / GRAD_ACCUM:.0f} steps).")
    t0, log_loss, log_n = time.time(), 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    for step in range(start, total_steps):
        for _ in range(GRAD_ACCUM):
            i = next(order)
            flip = FLIP_PROB > 0 and random.random() < FLIP_PROB
            x0 = latents[i][1 if flip else 0][None].to(DEVICE, torch.float32)
            prompt = "" if random.random() < CAPTION_DROPOUT else items[i][1]
            sigma = sample_sigma()
            noise = torch.randn_like(x0)
            xt = (1 - sigma) * x0 + sigma * noise
            pred = model(xt, torch.full((1,), sigma, device=DEVICE), embeds[prompt].to(DEVICE))
            loss = F.mse_loss(pred.float(), noise - x0)
            (loss / GRAD_ACCUM).backward()
            log_loss += loss.item()
            log_n += 1
        grad_norm = torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        done = step + 1
        if done % LOG_EVERY == 0:
            elapsed = time.time() - t0
            per_step = elapsed / (done - start)
            eta = per_step * (total_steps - done)
            print(f"epoch {done * GRAD_ACCUM / len(items):.2f}/{EPOCHS:g}  step {done}/{total_steps}  "
                  f"loss {log_loss / log_n:.4f}  grad {grad_norm:.3f}  lr {scheduler.get_last_lr()[0]:.2e}  "
                  f"{per_step:.2f}s/step  ETA {eta / 3600:.1f}h  vram {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
            log_loss, log_n = 0.0, 0
        if done in saves:
            epoch = saves[done]
            save_lora(model, OUTPUT_DIR / f"{OUTPUT_NAME}_epoch{epoch:.2f}.safetensors", done, len(items))
            save_state(model, optimizer, scheduler, done)
            if SAMPLE_PREVIEWS:
                sample_previews(model, vae, embeds, sample_prompts, epoch, base_images)

    save_lora(model, OUTPUT_DIR / f"{OUTPUT_NAME}.safetensors", total_steps, len(items))


if __name__ == "__main__":
    main()
