"""
Cross-validation folds for a second, short training on the 500 human-reviewed dev documents.

The question it serves: does a little training on the reviewer's own labels move a student
towards the reviewer (propella's labels cannot: a student copies propella's leanings)? Dev is
the only human-labelled set, so the answer comes from cross-validation: train on four fifths,
score on the fifth the model has not seen, five times.

Each fold folder holds
  train/, validation/   token ids + completion_mask (as build_sft_masked.py writes them); the
                        validation part is cut from the training documents, so choosing the
                        checkpoint never looks at the held-out fifth
  test_prompts.jsonl    the held-out documents, for eval_student.py --prompts
The answer is the reviewed annotation: the reviewer's value where there is one, propella's Basque
label where the field was left untouched (what eval_student.py scores against), propella's
description, every field learned. With --labels-only the description stays in the answer but
is not learned from: the loss, and so the choice of checkpoint, is on the 17 labels alone (the
description is three quarters of a trained student's dev loss, and the review never changed it).

With --train-n N each fold trains on N of its reviewed documents only (the validation part and
the held-out fifth stay the same), to see how many reviews the gain needs.

With --no-description the answer has no description sentence at all, for a student that was
trained without it (build_sft_masked.py --no-description); give it that student's dev prompts.

    python build_sft_gold.py --model HiTZ/Latxa-Qwen3.5-2B \
        --prompts data/sft/random_600k-eu-bc-unanimous-latxa-qwen3.5-2b-pc8192/validation_prompts.jsonl
"""
import argparse
import importlib.util
import json
import random
from pathlib import Path

ROOT = Path("/home/mmolina030/TFM")
spec = importlib.util.spec_from_file_location("build_sft_masked", ROOT / "scripts/training/build_sft_masked.py")
bsm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bsm)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="HiTZ/Latxa-Qwen3.5-2B", help="the student's tokenizer and chat template")
    p.add_argument("--prompts", type=Path, required=True,
                   help="validation_prompts.jsonl of the data the student was trained on: its dev prompts")
    p.add_argument("--annotations", type=Path, default=ROOT / "data/random_600k_annotated/eu/dev.jsonl")
    p.add_argument("--reviews", type=Path, default=ROOT / "data/human_reviews/dev_reviews.jsonl")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--inner-val", type=int, default=40, help="training documents set aside to choose the checkpoint")
    p.add_argument("--train-n", type=int, default=0,
                   help="train each fold on this many reviewed documents only (0 = all): how many reviews are needed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--labels-only", action="store_true",
                   help="do not learn from the description sentence (it stays in the answer)")
    p.add_argument("--no-description", action="store_true",
                   help="leave the description sentence out of the answer (a student trained without it)")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    from datasets import Dataset
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(args.model)
    tok = getattr(proc, "tokenizer", proc)
    render = lambda msgs: proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
    probe = proc.apply_chat_template(bsm.create_messages("") + [{"role": "assistant", "content": "X"}],
                                     tokenize=False)
    base = render(bsm.create_messages(""))
    assert probe.startswith(base) and probe[len(base):].startswith("X")
    suffix = probe[len(base) + 1:]

    rows = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()]
    eu = bsm.load_annotations(args.annotations)
    edits = {}
    for line in open(args.reviews, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            if d.get("reviewed"):
                edits[d["id"]] = d.get("values") or {}
    missing = [r["id"] for r in rows if r["id"] not in edits]
    if missing:
        raise SystemExit(f"{len(missing)} dev documents have no review: {missing[:3]}")

    fields = [f for f in bsm.FIELDS if not (args.no_description and f == "one_sentence_description")]
    examples, too_long, changed = [], 0, 0
    for r in rows:
        ann = dict(eu[(r["id"], r.get("_source", ""))])
        for f, v in edits[r["id"]].items():
            if f in bsm.FIELDS and f != "one_sentence_description":
                changed += ann.get(f) != v
                ann[f] = v
        learn = {f: not (args.labels_only and f == "one_sentence_description") for f in bsm.FIELDS}
        answer, spans = bsm.answer_and_spans(ann, False, learn, fields)
        p_ids = tok(render(r["prompt"]), add_special_tokens=False)["input_ids"]
        comp = tok(answer + suffix, add_special_tokens=False, return_offsets_mapping=True)
        c_ids = comp["input_ids"]
        cm = [0 if any(s < e2 and s2 < e for s2, e2 in spans) else 1 for s, e in comp["offset_mapping"]]
        fits = len(p_ids) + len(c_ids) <= args.max_length
        too_long += not fits
        examples.append({"id": r["id"], "_source": r.get("_source", ""), "prompt": r["prompt"], "fits": fits,
                         "input_ids": p_ids + c_ids, "completion_mask": [0] * len(p_ids) + cm})
    print(f"{len(examples)} reviewed documents, {changed} field values differ from propella's, "
          f"{too_long} too long with the reviewed answer (never trained on, still scored)")

    name = args.model.rstrip("/").split("/")[-1].lower()
    out = args.out or ROOT / (f"data/sft/gold-cv-{name}{'-labels' if args.labels_only else ''}"
                              f"{'-nodesc' if args.no_description else ''}")
    order = list(range(len(examples)))
    random.Random(args.seed).shuffle(order)
    for k in range(args.folds):
        test = order[k::args.folds]
        held = set(test)
        rest = [i for i in order if i not in held and examples[i]["fits"]]
        val, train = rest[:args.inner_val], rest[args.inner_val:]
        if args.train_n:
            train = train[:args.train_n]
        d = out / f"fold{k}"
        d.mkdir(parents=True, exist_ok=True)
        for part, idx in (("train", train), ("validation", val)):
            Dataset.from_dict({"input_ids": [examples[i]["input_ids"] for i in idx],
                               "completion_mask": [examples[i]["completion_mask"] for i in idx]}
                              ).save_to_disk(str(d / part))
        with open(d / "test_prompts.jsonl", "w", encoding="utf-8") as f:
            for i in test:
                e = examples[i]
                f.write(json.dumps({"id": e["id"], "_source": e["_source"], "prompt": e["prompt"]},
                                   ensure_ascii=False) + "\n")
        (d / "fold_info.json").write_text(json.dumps(
            {"train": [examples[i]["id"] for i in train], "validation": [examples[i]["id"] for i in val],
             "test": [examples[i]["id"] for i in test]}, indent=1))
        print(f"  fold {k}: train {len(train)}, validation {len(val)}, held out {len(test)}")
    (out / "build_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
