"""
Pre-tokenised training data for the next students: propella's Basque labels, with the
basque_country flag from the country pass added to country_relevance, and no training
signal from the labels the three languages do not agree on.

    python build_sft_masked.py --model HiTZ/Latxa-Qwen3.5-2B --mask unanimous

Each example is the same prompt and JSON answer the current student was trained on, as
token ids plus a completion_mask (1 = the student learns from this token). TRL's SFTTrainer
takes such data as it is: prompt tokens and masked label tokens are left out of the loss.

  --mask unanimous     learn a label only when the eu, es and en annotations agree (default)
  --mask outvoted      leave out only labels where es and en agree against eu, or all differ
  --mask none          learn every label, as the current student did
  --mask country-only  learn country_relevance alone (not even the description): for teaching
                       propella the basque_country value without re-teaching it its own labels

country_relevance (it carries the new flag) and one_sentence_description (free text) are
always learned, except under country-only. The student still reads and writes every field:
masking removes the loss on a label's tokens, not the label itself.

  --no-description     leave one_sentence_description out of the answer altogether (a shorter
                       answer; the prompt is unchanged). The folder name gets "-nodesc".

The country pass skips the odd document whose answer it could not parse (cut at its token
limit). Such a document keeps propella's country_relevance, but it is not learned from:
whether it is Basque is unknown. More than 0.1% of a split without a result means the pass
has not finished, and the build refuses.

Writes <out>/{train,validation} (datasets.save_to_disk), <out>/{train,validation}_ids.jsonl
(the document behind each row) and <out>/validation_prompts.jsonl (the exact prompts, for
eval_student.py --prompts). Validation is the dev split.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/mmolina030/TFM")
sys.path.insert(0, "/home/mmolina030/scripts/annotators")
from propella import create_messages  # noqa: E402

FIELDS = [
    "content_integrity", "content_ratio", "content_length", "one_sentence_description",
    "content_type", "business_sector", "technical_content", "information_density",
    "content_quality", "audience_level", "commercial_bias", "time_sensitivity",
    "content_safety", "educational_value", "reasoning_indicators", "pii_presence",
    "regional_relevance", "country_relevance",
]
MULTI = {"content_type", "business_sector", "technical_content", "regional_relevance",
         "country_relevance"}
ALWAYS_LEARNED = {"one_sentence_description", "country_relevance"}
NO_FLAG = "no country-pass result (country not learned)"
MARGIN = 32


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="HiTZ/Latxa-Qwen3.5-2B", help="the student: its tokenizer and template")
    p.add_argument("--corpus", type=Path, default=ROOT / "data/random_600k")
    p.add_argument("--annotations", type=Path, default=ROOT / "data/random_600k_annotated",
                   help="propella's annotations, one folder per language (eu, es, en)")
    p.add_argument("--country", type=Path, default=ROOT / "data/country_qwen32b_600k",
                   help="the country pass, files {split}.en.jsonl")
    p.add_argument("--allow-missing-country", action="store_true",
                   help="documents without a country-pass result count as not Basque, however many (trial runs only)")
    p.add_argument("--mask", choices=["unanimous", "outvoted", "none", "country-only"], default="unanimous")
    p.add_argument("--no-description", action="store_true",
                   help="write the answer without one_sentence_description")
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--limit", type=int, default=0, help="first N documents per split (trial runs)")
    p.add_argument("--num-proc", type=int, default=16)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def key(d):
    return d["id"], d.get("_source", "")


def load_annotations(path):
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                out[key(d)] = d["annotation"]
    return out


def load_flags(path):
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                out[key(d)] = "basque_country" in (d.get("country_relevance") or [])
    return out


def same(f, a, b):
    if f in MULTI:
        return a is not None and b is not None and set(a) == set(b)
    return a == b


def learned(f, eu, es, en, rule):
    """Whether the student learns field f from this document."""
    if rule == "country-only":
        return f == "country_relevance"
    if rule == "none" or f in ALWAYS_LEARNED:
        return True
    if es is None or en is None:
        return False
    x, y, z = eu.get(f), es.get(f), en.get(f)
    if rule == "unanimous":
        return same(f, x, y) and same(f, x, z)
    return same(f, x, y) or same(f, x, z)


def answer_and_spans(ann, flag, learn, fields=FIELDS):
    """The answer as the first student was trained on it (json.dumps with compact separators), and
    the character spans of the values the student must not learn from."""
    text, spans = "{", []
    for i, f in enumerate(fields):
        v = ann[f]
        if f == "country_relevance" and flag:
            v = [c for c in v if c not in ("none", "basque_country")] + ["basque_country"]
        text += ("," if i else "") + json.dumps(f, ensure_ascii=False) + ":"
        val = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        if not learn[f]:
            spans.append((len(text), len(text) + len(val)))
        text += val
    return text + "}", spans


def main():
    args = parse_args()
    from datasets import Dataset
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(args.model)
    tok = getattr(proc, "tokenizer", proc)
    render = lambda doc: proc.apply_chat_template(create_messages(doc), tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
    probe = proc.apply_chat_template(create_messages("") + [{"role": "assistant", "content": "X"}],
                                     tokenize=False)
    assert probe.startswith(render("")), "the generation prompt is not a prefix of the full chat"
    suffix = probe[len(render("")):]
    assert suffix.startswith("X"), f"unexpected text before the answer: {suffix[:40]!r}"
    suffix = suffix[1:]
    overhead = len(tok(render(""), add_special_tokens=False)["input_ids"])
    name = args.model.rstrip("/").split("/")[-1].lower()
    fields = [f for f in FIELDS if not (args.no_description and f == "one_sentence_description")]
    variant = args.mask + ("-nodesc" if args.no_description else "")
    out = args.out or ROOT / f"data/sft/random_600k-eu-bc-{variant}-{name}-pc{args.max_length}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.model}: prompt overhead {overhead} tokens, answer suffix {suffix!r}\nwriting {out}", flush=True)

    for split, dst in (("dev", "validation"), ("train", "train")):
        eu = load_annotations(args.annotations / "eu" / f"{split}.jsonl")
        es = load_annotations(args.annotations / "es" / f"{split}.jsonl")
        en = load_annotations(args.annotations / "en" / f"{split}.jsonl")
        flags = load_flags(args.country / f"{split}.en.jsonl")
        rows, stats, masked, seen = [], Counter(), Counter(), 0
        for line in open(args.corpus / f"{split}.jsonl", encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line)
            seen += 1
            k = key(d)
            a = eu.get(k)
            if a is None or any(f not in a for f in FIELDS):
                stats["no Basque annotation (skipped)"] += 1
                continue
            learn = {f: learned(f, a, es.get(k), en.get(k), args.mask) for f in fields}
            if k not in flags:
                if args.allow_missing_country:
                    stats["no country flag (taken as not Basque)"] += 1
                else:
                    stats[NO_FLAG] += 1
                    learn["country_relevance"] = False
            for f, ok in learn.items():
                masked[f] += not ok
            answer, spans = answer_and_spans(a, flags.get(k, False), learn, fields)
            rows.append({"id": k[0], "_source": k[1], "text": d["text"][:args.max_length * 12],
                         "answer": answer, "spans": [list(s) for s in spans]})
            stats["basque_country added"] += flags.get(k, False)
            if args.limit and len(rows) >= args.limit:
                break
        if stats[NO_FLAG] > seen // 1000:
            sys.exit(f"{split}: {stats[NO_FLAG]:,} of {seen:,} documents have no country-pass result; "
                     f"finish that pass first (or --allow-missing-country for a trial)")

        def build(batch):
            docs = tok(batch["text"], add_special_tokens=False)["input_ids"]
            comp = tok([a + suffix for a in batch["answer"]], add_special_tokens=False,
                       return_offsets_mapping=True)
            res = {"input_ids": [], "completion_mask": [], "prompt_text": [], "cut": [], "n_tokens": []}
            for text, d_ids, c_ids, offs, spans in zip(batch["text"], docs, comp["input_ids"],
                                                       comp["offset_mapping"], batch["spans"]):
                budget = args.max_length - overhead - len(c_ids) - MARGIN
                while True:
                    doc = tok.decode(d_ids[:max(budget, 0)]) if len(d_ids) > budget else text
                    prompt = render(doc)
                    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
                    if len(p_ids) + len(c_ids) <= args.max_length or budget <= 0:
                        break
                    budget -= 64
                cm = [0 if any(s < e2 and s2 < e for s2, e2 in spans) else 1 for s, e in offs]
                res["input_ids"].append(p_ids + c_ids)
                res["completion_mask"].append([0] * len(p_ids) + cm)
                res["prompt_text"].append(doc)
                res["cut"].append(len(d_ids) > budget)
                res["n_tokens"].append(len(p_ids) + len(c_ids))
            return res

        ds = Dataset.from_list(rows).map(build, batched=True, batch_size=64, num_proc=args.num_proc,
                                         remove_columns=["text", "answer", "spans"],
                                         desc=f"tokenising {split}")
        too_long = sum(x > args.max_length for x in ds["n_tokens"])
        ds.select_columns(["input_ids", "completion_mask"]).save_to_disk(str(out / dst))
        with open(out / f"{dst}_ids.jsonl", "w", encoding="utf-8") as f:
            for i, s in zip(ds["id"], ds["_source"]):
                f.write(json.dumps({"id": i, "_source": s}, ensure_ascii=False) + "\n")
        if dst == "validation":
            with open(out / "validation_prompts.jsonl", "w", encoding="utf-8") as f:
                for i, s, t in zip(ds["id"], ds["_source"], ds["prompt_text"]):
                    f.write(json.dumps({"id": i, "_source": s, "prompt": create_messages(t)},
                                       ensure_ascii=False) + "\n")
        n = len(ds)
        print(f"\n{split}: {n:,} examples, {sum(ds['cut']):,} documents cut to fit, {too_long} over "
              f"{args.max_length} tokens", flush=True)
        for s, v in stats.items():
            print(f"  {s}: {v:,}")
        tot = sum(masked.values())
        can_mask = [f for f in fields if args.mask == "country-only" or f not in ALWAYS_LEARNED]
        print(f"  labels not learned ({variant}): {tot:,} of {n * len(can_mask):,}")
        for f in fields:
            if masked[f]:
                print(f"    {f:22s} {masked[f] / n:6.1%}")
    (out / "build_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))


if __name__ == "__main__":
    main()
