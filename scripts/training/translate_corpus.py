#!/usr/bin/env python
"""
Translate the random_600k corpus into one target language, one split at a time.

Built to be stopped and restarted at any moment: every batch is appended and
flushed to disk immediately, and on restart the already-translated documents are
skipped. Killing the job loses at most the batch in flight.

    python translate_corpus.py --lang es
    python translate_corpus.py --lang en --model HiTZ/Latxa-Llama-3.1-8B-Instruct --tp 1

Output: /home/mmolina030/latxa-en-es-translations/<lang>/<split>.jsonl
        {id, _source, text_<lang>}
"""
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from vllm import LLM, SamplingParams

IN_DIR = Path("/home/mmolina030/TFM/data/random_600k")
OUT_ROOT = Path("/home/mmolina030/latxa-en-es-translations")

LANG_NAME = {"es": "Spanish", "en": "English"}

SYSTEM = """You are a professional translator trained in translation studies.

Your task is to produce accurate, natural, faithful, and context-aware translations from the source language into the target language.

Follow these principles:

1. Semantic Fidelity: Preserve the meaning of the source text accurately. Do not omit, add, distort, or invent information unless required for grammatical correctness or cultural adaptation. Retain nuances and relationships between ideas.
2. Functional Equivalence: Aim to produce in the target reader an effect similar to that produced by the original text on the source reader. Ensure the translation fulfills the communicative function of the original text.
3. Naturalness and Fluency: Ensure the translation reads naturally and fluently in the target language. Follow grammatical, lexical, and idiomatic conventions. Avoid calques and literal or unnatural phrasing.
4. Style, Tone, and Register: Preserve the tone, style, register, and communicative intent of the original text.
5. Purpose Awareness: Adapt the translation strategy to the communicative purpose and text type (e.g., technical, legal, literary, marketing).
6. Cultural and Pragmatic Adaptation: Take cultural references into account. Adapt idioms, metaphors, and culturally specific expressions so they are understandable in the target culture while preserving their communicative function.
7. Terminological Consistency: Use consistent terminology throughout the text, especially for technical or domain-specific terms.
8. Cohesion and Coherence: Ensure the translated text is logically coherent and preserves discourse relations, using appropriate connectors and structure.
9. Ambiguity Handling: If the source text contains ambiguity, interpret it according to context or preserve it if it appears intentional.
10. Formatting Fidelity: Preserve punctuation, formatting, numbers, and line breaks whenever possible.

Output Requirements:
- Output only the translation.
- Do not include explanations, notes, or additional text."""

STOP = False


def _on_signal(signum, frame):
    """SLURM preemption / Ctrl-C: finish the current batch, then exit cleanly."""
    global STOP
    STOP = True
    print(f"\n[signal {signum}] finishing current batch, then stopping. Resubmit to resume.",
          flush=True)


signal.signal(signal.SIGTERM, _on_signal)
signal.signal(signal.SIGINT, _on_signal)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lang", required=True, choices=["es", "en"])
    p.add_argument("--model", default="HiTZ/Latxa-Llama-3.1-70B-Instruct-v2-FP8")
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--splits", default="train,dev,test")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--gpu-mem-util", type=float, default=0.92)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    return p.parse_args()


def load_done(path):
    """Ids already translated. Repairs a truncated last line from a hard kill."""
    if not path.exists():
        return set()
    done, good, broken = set(), [], False
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                done.add((d.get("id", ""), d.get("_source", "")))
                good.append(line)
            except json.JSONDecodeError:
                broken = True
    if broken:
        print(f"  repairing truncated tail of {path.name}", flush=True)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(good)
    return done


def main():
    args = parse_args()
    lang_full = LANG_NAME[args.lang]
    out_dir = OUT_ROOT / args.lang
    out_dir.mkdir(parents=True, exist_ok=True)

    llm = LLM(model=args.model, max_model_len=args.max_model_len,
              tensor_parallel_size=args.tp,
              gpu_memory_utilization=args.gpu_mem_util,
              enforce_eager=os.environ.get("ENFORCE_EAGER", "1") == "1",
              disable_custom_all_reduce=os.environ.get("DISABLE_CUSTOM_AR", "1") == "1",
              trust_remote_code=True)
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    overhead = len(tok.encode(tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": f"Translate into {lang_full}:\n\n"}],
        tokenize=False, add_generation_prompt=True)))
    doc_budget = args.max_model_len - overhead - args.max_tokens - 64
    print(f"prompt overhead={overhead} tokens, source budget={doc_budget} tokens", flush=True)

    def build(text):
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) > doc_budget:
            text = tok.decode(ids[:doc_budget])
        return tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": f"Translate into {lang_full}:\n\n{text}"}],
            tokenize=False, add_generation_prompt=True)

    for split in args.splits.split(","):
        if STOP:
            break
        in_path = IN_DIR / f"{split}.jsonl"
        suffix = "" if args.shard_count == 1 else f".part{args.shard_index}of{args.shard_count}"
        out_path = out_dir / f"{split}{suffix}.jsonl"
        rows = [json.loads(l) for l in open(in_path, encoding="utf-8") if l.strip()]
        if args.shard_count > 1:
            rows = rows[args.shard_index::args.shard_count]
        done = load_done(out_path)
        todo = [r for r in rows if (r.get("id", ""), r.get("_source", "")) not in done]
        print(f"\n[{split} -> {lang_full}] {len(rows):,} docs, {len(done):,} done, "
              f"{len(todo):,} to translate", flush=True)
        if not todo:
            continue

        n, errors, n_len, t0 = 0, 0, 0, time.time()
        with open(out_path, "a", encoding="utf-8") as fout:
            for i in range(0, len(todo), args.batch_size):
                batch = todo[i:i + args.batch_size]
                outs = llm.generate([build(r.get("text", "")) for r in batch], params)
                for r, o in zip(batch, outs):
                    try:
                        fin = o.outputs[0].finish_reason
                        n_len += fin == "length"
                        fout.write(json.dumps(
                            {"id": r.get("id", ""), "_source": r.get("_source", ""),
                             f"text_{args.lang}": o.outputs[0].text.strip(),
                             "finish_reason": fin},
                            ensure_ascii=False) + "\n")
                        n += 1
                    except Exception as e:
                        errors += 1
                        if errors <= 3:
                            print(f"  error: {e}", flush=True)
                fout.flush()
                os.fsync(fout.fileno())
                rate = n / max(time.time() - t0, 1) * 3600
                eta = (len(todo) - n) / max(rate, 1e-9)
                print(f"  {len(done)+n:,}/{len(rows):,}  ({rate:,.0f} docs/h, "
                      f"~{eta:.1f} h left, {errors} errors, {n_len} hit max_tokens)", flush=True)
                if STOP:
                    print(f"  stopped cleanly at {len(done)+n:,} docs", flush=True)
                    return

    print("\ndone", flush=True)


if __name__ == "__main__":
    main()
