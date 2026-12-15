# The scripts

Only the essential code is here: the pipeline, from the sample to a scored model. 18 Python
scripts.

- `training/` (12 scripts): the pipeline, from the sample to the trained model.
- `evaluation/` (6 scripts): the review of dev, running a model on dev, and the scores.

## How the code is organised

- **Files of JSON lines.** Every step reads `.jsonl` files and writes new ones. A document is
  `{"id", "_source", "text"}`; an annotation adds `"annotation"` with propella's 18
  properties. A document is identified by `id` and `_source` together (some ids repeat across
  sources).
- **Long jobs can be stopped.** They write each batch at once and skip what is already done
  when they start again.
- **Dev only.** Every score is made on the dev split. The test split has not been used for any
  score.
- **Paths.** `ROOT` at the top of each script is the project folder on the server where
  everything ran.
- **The queue.** Everything ran on a server with a SLURM queue, two L40S GPUs per job. The job
  scripts belong to that server and are not in the repository. "How each step is run" below
  gives the commands they ran, with their options.

## The pipeline

| Step | Script | What it does |
|---|---|---|
| 1. Sample | `training/sample_random_600k.py` | uniform draw of 600,000 documents (seed 42), split into train (598,750), dev (500) and test (750) |
| 2. Translate | `training/translate_corpus.py` | first pass: Spanish and English, one document per request |
| | `training/translate_full.py` | long or failed documents in full: in pieces, every piece checked and retried |
| | `training/translate_lines.py` | single lines left in Basque inside a translation |
| 3. Deliver the translations | `training/translation_notes.py` | removes the notes the translator model added |
| | `training/export_translations.py` | builds the delivered corpora and the list of documents still incomplete |
| 4. Annotate | `training/annotate_600k.py` | propella-1-4b on the Basque, Spanish and English text, schema enforced; labels and confidences |
| 5. Basque Country | `training/annotate_country_latxa.py` | one label, with the new value `basque_country`, read from the English text |
| 6. Review of dev | `evaluation/build_dev_review_data.py` | the data the review page shows |
| | `evaluation/ingest_corrections.py` | turns the page's export into the reviews file |
| 7. Training data | `training/build_sft_masked.py` | prompt, answer, and the mask of the labels that are not learned |
| 8. Train | `training/train_chat_template.py` | LoRA training |
| 9. Evaluate | `evaluation/eval_student.py` | answers on dev (GPU), then scores against the review (CPU) |
| 10. Review step | `training/build_sft_gold.py` | five folds of the 500 reviewed documents |
| | `evaluation/score_gold_cv.py` | scores the 500 held-out answers together |
| 11. Scores | `evaluation/devscore.py` | the definition of every score and of its interval |
| | `evaluation/score_runs.py` | any systems against a reference system, with intervals; the accuracy of every label |

`training/wandb_progress.py` is a helper: the translation and the Basque Country pass use it
to report their progress.

## How each step is run

The commands the job scripts ran. A script's first lines describe its other options.

```bash
# 1. the sample
python scripts/training/sample_random_600k.py

# 2. first pass, each language in two halves (--shard-index 0 and 1), on two GPUs
python scripts/training/translate_corpus.py --lang es --model HiTZ/Latxa-Llama-3.1-70B-Instruct-v2-FP8 \
    --tp 2 --batch-size 512 --shard-index 0 --shard-count 2          # the same with --lang en

#    long or failed documents in full, in pieces of 750 tokens; then the final check; then single lines
python scripts/training/translate_full.py translate --lang es --phase step2 \
    --todo data/translation_qc/full_step2.jsonl --chunk-tokens 750 --batch-pieces 2048   # then --lang en
python scripts/training/translate_full.py check --phase step2 --todo data/translation_qc/full_step2.jsonl
python scripts/training/translate_lines.py collect --workers 12
python scripts/training/translate_lines.py translate --lang es                           # then --lang en

# 3. the delivered corpora (CPU)
python scripts/training/export_translations.py

# 4. propella on each language; --redo annotates again the documents whose translation changed
python scripts/training/annotate_600k.py --lang eu --splits train --batch-size 256       # also es, en
python scripts/training/annotate_600k.py --lang es --splits train --batch-size 256 \
    --redo data/translation_qc/stale_retranslated.jsonl

# 5. the Basque Country label; this script takes its settings from the environment
REGION_MODEL=HiTZ/Latxa-Qwen3-VL-32B-Instruct TP=2 MAX_MODEL_LEN=8192 GPU_MEM_UTIL=0.90 ENFORCE_EAGER=1 \
BATCH_SIZE=128 DOC_LANG=en SPLIT=train COUNTRY_OUT=data/country_qwen32b_600k \
    python scripts/training/annotate_country_latxa.py

# 6. the review of dev: the data for the review page, then the page's export into the reviews file (CPU)
python scripts/evaluation/build_dev_review_data.py dev
python scripts/evaluation/ingest_corrections.py <export of the review page>.jsonl --split dev

# 7. training data (CPU); one build per model, because each has its tokenizer and chat template
python scripts/training/build_sft_masked.py --model HiTZ/Latxa-Qwen3.5-2B --mask unanimous --num-proc 16
#    also --model HiTZ/Latxa-Qwen3.5-4B and --model ellamind/propella-1-4b

# 8. training on two GPUs: 1 document x 8 accumulation steps x 2 GPUs = 16 documents per step
torchrun --standalone --nproc_per_node=2 scripts/training/train_chat_template.py \
    --model HiTZ/Latxa-Qwen3.5-2B \
    --data-dir data/sft/random_600k-eu-bc-unanimous-latxa-qwen3.5-2b-pc8192 \
    --output-dir models/latxa-qwen35-2b-eu-bc-unanimous-lora-output \
    --adapter-dir models/latxa-qwen35-2b-eu-bc-unanimous-adapter \
    --run-name latxa-qwen35-2b-eu-bc-unanimous \
    --max-length 8192 --batch-size 1 --grad-accum 8 --eval-steps 1000

# 9. evaluation on dev: one half of the documents per GPU (--shard 0 and 1), then the scores
python scripts/evaluation/eval_student.py --generate --shard 0 --nshards 2 \
    --base HiTZ/Latxa-Qwen3.5-2B --adapter models/latxa-qwen35-2b-eu-bc-unanimous-adapter \
    --schema propella+bc --max-new-tokens 300 \
    --prompts data/sft/random_600k-eu-bc-unanimous-latxa-qwen3.5-2b-pc8192/validation_prompts.jsonl \
    --out data/student_eval/latxa-qwen35-2b-eu-bc-unanimous-schema
python scripts/evaluation/eval_student.py --score       # with the same options

# 10. the review step: the folds, then for each fold a short training and its held-out answers
python scripts/training/build_sft_gold.py --model HiTZ/Latxa-Qwen3.5-2B --labels-only \
    --prompts data/sft/random_600k-eu-bc-unanimous-latxa-qwen3.5-2b-pc8192/validation_prompts.jsonl \
    --out data/sft/gold-cv-latxa-qwen3.5-2b-labels
python scripts/training/train_chat_template.py --model models/latxa-qwen35-2b-eu-bc-unanimous-adapter-merged \
    --data-dir data/sft/gold-cv-latxa-qwen3.5-2b-labels/fold0 \
    --output-dir models/gold-cv/q2-L/fold0-output --adapter-dir models/gold-cv/q2-L/fold0-adapter \
    --max-length 8192 --batch-size 1 --grad-accum 8 --learning-rate 1e-4 --num-epochs 3 --warmup-steps 10 \
    --eval-steps 15 --report-to none
python scripts/evaluation/eval_student.py --generate \
    --base models/latxa-qwen35-2b-eu-bc-unanimous-adapter-merged --adapter models/gold-cv/q2-L/fold0-adapter \
    --prompts data/sft/gold-cv-latxa-qwen3.5-2b-labels/fold0/test_prompts.jsonl \
    --out data/student_eval/gold-cv/q2-L/fold0
python scripts/evaluation/score_gold_cv.py --run data/student_eval/gold-cv/q2-L \
    --baseline data/student_eval/latxa-qwen35-2b-eu-bc-unanimous

# 11. the scores of any systems against a reference system, with 95% intervals, and the accuracy
#     of every label (CPU, seconds)
python scripts/evaluation/score_runs.py <reference folder> <name>=<folder> [<name>=<folder> ...]
```

## The other runs of the report

They use the same scripts with other options:

| Run | How |
|---|---|
| The 2B student on 10,000, 30,000 and 100,000 documents | `train_chat_template.py --max-train-samples N` (a random draw with seed 42; each smaller set is inside the larger ones) |
| Every label in the loss; only outvoted labels left out (100,000 documents) | `build_sft_masked.py --mask none`, `--mask outvoted` |
| Answers without the description (100,000 documents) | `build_sft_masked.py --no-description`, evaluated with `--schema propella+bc-nodesc` |
| propella-1-1.7b and propella-1-0.6b (100,000 documents) | `train_chat_template.py --model ellamind/propella-1-1.7b` on propella-1-4b's training data (same tokenizer and template) |
| propella-1-4b trained for the Basque Country label only (30,000 documents) | `build_sft_masked.py --mask country-only`, then `train_chat_template.py --learning-rate 1e-4 --warmup-steps 100` |
| The review step on every trained model | step 10, starting from each model with its adapter merged |
| Fewer reviews; other splits of the 500 documents | `build_sft_gold.py --train-n 50`, `100`, `200`; `--seed 1`, `2` |

## What is not here

- The optional code: the tables and figures of the report, the single analyses behind its
  numbers, the extra experiments (annotation speed, loss by label, value probabilities, the
  profile of the corpus, a reference annotation with a commercial model) and the checks of the
  translations.
- Earlier versions of several steps: the 2,000-document pilot of the summer, the first samples
  and annotation passes, the first evaluation code and the confidence plots.
- The job scripts of the server's queue. The repository holds Python only.
