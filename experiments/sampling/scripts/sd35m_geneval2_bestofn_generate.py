"""SD3.5-medium best-of-N generation for GenEval2.

Layout (matches DPG-Bench best-of-N convention):
    <outdir>/{prompt_idx:04d}/sample_{sample_idx:04d}.png

Resumable: skips existing PNGs.
Per-sample seed: seed + prompt_idx*10000 + sample_idx (stable across resumes).
Sharding: pass --shard_id S --num_shards K to handle indices i where i % K == S.
"""

import argparse
import json
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark_data", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
    p.add_argument("--num_samples", type=int, default=64)
    p.add_argument("--cfg", type=float, required=True)
    p.add_argument("--H", type=int, default=1024)
    p.add_argument("--W", type=int, default=1024)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--max_sequence_length", type=int, default=512)
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    return p.parse_args()


def pending_samples(pdir, num_samples):
    """Reject broken existing images instead of silently treating them as done."""
    from PIL import Image

    pending = []
    for i in range(num_samples):
        png = pdir / f"sample_{i:04d}.png"
        if not png.exists():
            pending.append(i)
            continue
        try:
            with Image.open(png) as image:
                image.verify()
        except (OSError, ValueError) as error:
            raise ValueError(f"Invalid existing image {png}; repair or remove it before resuming") from error
    return pending


def main():
    a = parse_args()
    if a.num_samples < 1 or a.batch_size < 1 or a.steps < 1:
        raise SystemExit("num_samples, batch_size, and steps must be positive")
    if not 0 <= a.shard_id < a.num_shards:
        raise SystemExit("Require 0 <= shard_id < num_shards")

    import torch
    from tqdm import tqdm
    from diffusers import StableDiffusion3Pipeline

    torch.set_grad_enabled(False)

    with open(a.benchmark_data) as f:
        data = [json.loads(line) for line in f]
    local_indices = [i for i in range(len(data)) if i % a.num_shards == a.shard_id]
    print(f"[gen] shard {a.shard_id}/{a.num_shards}: {len(local_indices)} prompts, "
          f"N={a.num_samples}, cfg={a.cfg}, size={a.H}x{a.W}, steps={a.steps}, batch={a.batch_size}")

    dtype = torch.bfloat16 if a.dtype == "bfloat16" else torch.float16
    pipe = StableDiffusion3Pipeline.from_pretrained(
        a.model, torch_dtype=dtype, variant="fp16",
    ).to("cuda")

    outdir = Path(a.outdir)
    for idx in tqdm(local_indices, desc=f"shard{a.shard_id}"):
        prompt = data[idx]["prompt"]
        pdir = outdir / f"{idx:04d}"
        pdir.mkdir(parents=True, exist_ok=True)
        todo = pending_samples(pdir, a.num_samples)
        if not todo:
            continue
        for start in range(0, len(todo), a.batch_size):
            batch = todo[start:start + a.batch_size]
            generators = [
                torch.Generator("cpu").manual_seed(a.seed + idx * 10000 + i)
                for i in batch
            ]
            images = pipe(
                prompt,
                height=a.H, width=a.W,
                num_inference_steps=a.steps,
                guidance_scale=a.cfg,
                num_images_per_prompt=len(batch),
                generator=generators,
                max_sequence_length=a.max_sequence_length,
            ).images
            for i, img in zip(batch, images):
                target = pdir / f"sample_{i:04d}.png"
                temporary = pdir / f"sample_{i:04d}.tmp.png"
                img.save(temporary)
                temporary.replace(target)

    print(f"[gen] shard {a.shard_id} done.")


if __name__ == "__main__":
    main()
