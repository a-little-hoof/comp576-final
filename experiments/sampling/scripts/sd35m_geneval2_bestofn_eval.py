"""Best-of-N GenEval2 scoring with Qwen3-VL Soft-TIFA, with prompt-shard support.

Two modes:
1. Score mode (default): for the local subset of prompts (i % num_shards == shard_id),
   score every sample and write `<image_root>/scores_shard{S}of{N}.json` containing
   {prompt_idx_str: [sample_gm, ...]}.
2. The legacy --aggregate_only mode is disabled: it computed first-k prefix
   maxima, not the exact-subset estimates in the report. Use
   analysis/sampling/aggregate_sampling.py from the repository root.

Per-prompt layout (from sd35m_geneval2_bestofn_generate.py):
    <image_root>/{prompt_idx:04d}/sample_{sample_idx:04d}.png
"""

import argparse
import json
from pathlib import Path

import math


_NUMERIC = {'one':'1','two':'2','three':'3','four':'4','five':'5',
            'six':'6','seven':'7','eight':'8','nine':'9','ten':'10'}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark_data", required=True)
    p.add_argument("--image_root", required=True,
                   help="Dir containing per-prompt subdirs (0000/, 0001/, ...)")
    p.add_argument("--n_list", default="1,2,4,8,16,32,64")
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--aggregate_only", action="store_true",
                   help="Disabled legacy prefix aggregation; use analysis/sampling/aggregate_sampling.py.")
    return p.parse_args()


def vqa_prob(processor, model, prompt_text, image_path, answer_list):
    import torch

    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(image_path)},
        {"type": "text", "text": prompt_text},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                             output_scores=True, return_dict_in_generate=True)
    probs = torch.nn.functional.softmax(outputs.scores[0], dim=-1)
    lm_prob = 0.0
    for ans in answer_list:
        ans_token_id = processor.tokenizer.encode(ans)[0]
        lm_prob += probs[0, ans_token_id].item()
    return lm_prob


def soft_tifa_score_list(processor, model, vqa_list, image_path):
    scores = []
    for question, answer in vqa_list:
        if question.startswith("How many"):
            answer_list = [answer, answer.capitalize(), ' '+answer,
                           ' '+answer.capitalize(), _NUMERIC.get(answer, 'other'),
                           ' '+_NUMERIC.get(answer, 'other')]
        else:
            answer_list = ['Yes', 'yes', ' yes', ' Yes']
        scores.append(vqa_prob(processor, model,
                               f'{question} Answer in one word.',
                               image_path, answer_list))
    return scores


def load_vqa_model():
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    print("Loading Qwen")
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen3-VL-8B-Instruct", torch_dtype='auto', device_map='auto')
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3-VL-8B-Instruct", dtype="auto", device_map="auto")
    return processor, model


def validate_image_pool(image_root, indices, max_n):
    """Fail before model loading if any requested image is missing or corrupt."""
    from PIL import Image

    for idx in indices:
        for i in range(max_n):
            png = Path(image_root) / f"{idx:04d}" / f"sample_{i:04d}.png"
            try:
                with Image.open(png) as image:
                    image.verify()
            except (OSError, ValueError) as error:
                raise ValueError(f"Missing or invalid image {png}; finish generation before scoring") from error


def complete_resume_record(record, max_n, atom_count):
    """Only reuse complete, finite score records matching the current request."""
    gms = record.get("sample_gms", [])
    atoms = record.get("sample_atoms", [])
    if len(gms) != max_n or len(atoms) != max_n or atom_count < 1:
        return False
    for gm, values in zip(gms, atoms):
        if len(values) != atom_count:
            return False
        if not all(isinstance(v, (int, float)) and math.isfinite(v)
                   and 0 <= v <= 1.000001 for v in [gm, *values]):
            return False
        expected = 0.0 if 0 in values else math.exp(sum(map(math.log, values)) / atom_count)
        if not math.isclose(gm, expected, rel_tol=1e-8, abs_tol=1e-10):
            return False
    return True


def score_shard(a, n_list, max_n, benchmark):
    from scipy.stats import gmean
    from tqdm import tqdm

    local_indices = [i for i in range(len(benchmark)) if i % a.num_shards == a.shard_id]
    print(f"[shard {a.shard_id}/{a.num_shards}] {len(local_indices)} prompts, N={max_n}")
    validate_image_pool(a.image_root, local_indices, max_n)
    out_gm, out_atoms = {}, {}
    resume_path = Path(a.image_root) / f"resume_shard{a.shard_id}of{a.num_shards}.jsonl"
    if resume_path.exists():
        with resume_path.open() as file:
            for line in file:
                if not line.strip():
                    continue
                record = json.loads(line)
                pid = str(record["pid"])
                if pid not in {str(i) for i in local_indices}:
                    continue
                # A later incomplete record must not preserve an earlier cached value.
                out_gm.pop(pid, None)
                out_atoms.pop(pid, None)
                if complete_resume_record(record, max_n, len(benchmark[int(pid)]["vqa_list"])):
                    out_gm[pid] = record["sample_gms"]
                    out_atoms[pid] = record["sample_atoms"]
        print(f"[shard {a.shard_id}] reused {len(out_gm)} complete prompts")

    # Resume is valid only for the same benchmark/model/image contents. Keep separate
    # output roots for different experiments; extending N rescores short records.
    pending = [idx for idx in local_indices if str(idx) not in out_gm]
    processor, model = load_vqa_model() if pending else (None, None)
    for idx in tqdm(pending, desc=f"shard{a.shard_id}"):
        pdir = Path(a.image_root) / f"{idx:04d}"
        sample_gms, sample_atoms = [], []
        for i in range(max_n):
            png = pdir / f"sample_{i:04d}.png"
            scores = soft_tifa_score_list(processor, model, benchmark[idx]['vqa_list'], png)
            sample_gms.append(float(gmean(scores)))
            sample_atoms.append([float(s) for s in scores])
        record = {"pid": str(idx), "sample_gms": sample_gms, "sample_atoms": sample_atoms}
        if not complete_resume_record(record, max_n, len(benchmark[idx]["vqa_list"])):
            raise ValueError(f"Invalid or incomplete score record for prompt {idx}")
        out_gm[str(idx)] = sample_gms
        out_atoms[str(idx)] = sample_atoms
        with resume_path.open("a") as file:
            file.write(json.dumps(record) + "\n")

    assert set(out_gm) == {str(i) for i in local_indices}
    for prefix, data in [("scores", out_gm), ("atoms", out_atoms)]:
        path = Path(a.image_root) / f"{prefix}_shard{a.shard_id}of{a.num_shards}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data))
        temporary.replace(path)
        print(f"[shard {a.shard_id}] wrote {path}")


def main():
    a = parse_args()
    if a.aggregate_only:
        raise SystemExit("Legacy first-k aggregation is disabled. Use analysis/sampling/aggregate_sampling.py --archive runs for report scores.")
    if not 0 <= a.shard_id < a.num_shards:
        raise SystemExit("Require 0 <= shard_id < num_shards")
    n_list = sorted({int(x) for x in a.n_list.split(",") if x.strip()})
    if not n_list or n_list[0] < 1:
        raise SystemExit("n_list must contain positive sample budgets")
    max_n = max(n_list)
    benchmark = [json.loads(line) for line in open(a.benchmark_data)]

    score_shard(a, n_list, max_n, benchmark)


if __name__ == "__main__":
    main()
