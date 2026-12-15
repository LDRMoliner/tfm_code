"""
LoRA fine-tuning of a student on propella annotations: a Latxa-Qwen model (Qwen3-VL or
Qwen3.5), or propella-1-4b itself (a text-only Qwen3).

Takes either prompt/completion text records (the first student) or the token ids
with a completion_mask written by build_sft_masked.py, built with the same --max-length:
that is what limits the loss to the JSON answer and guarantees the answer survives
truncation.

    python train_chat_template.py [--resume]
"""
import argparse
import os
import re

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset, load_from_disk

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data-dir", default="/home/mmolina030/TFM/data/propella_annotations/"
                                     "colossal-oscar-annotated-v2-pc8192")
p.add_argument("--output-dir", default="/home/mmolina030/TFM/models/latxa-lora-output")
p.add_argument("--adapter-dir", default="/home/mmolina030/TFM/models/latxa-qwen-final-adapter")
p.add_argument("--max-length", type=int, default=8192,
               help="must match the --max-length the data was prepared with")
p.add_argument("--batch-size", type=int, default=1)
p.add_argument("--grad-accum", type=int, default=16,
               help="1 x 16 keeps the original effective batch of 16 at 4x the sequence length")
p.add_argument("--resume", action="store_true",
               help="continue from the latest checkpoint in --output-dir, if there is one")
p.add_argument("--model", default="HiTZ/Latxa-Qwen3-VL-4B-Instruct")
p.add_argument("--max-train-samples", type=int, default=0,
               help="train on a random subset of this size (0 = all)")
p.add_argument("--max-steps", type=int, default=-1, help="stop early, e.g. for a smoke test")
p.add_argument("--eval-steps", type=int, default=100, help="also the checkpoint interval")
p.add_argument("--learning-rate", type=float, default=2e-4, help="peak rate; it decays linearly to 0")
p.add_argument("--num-epochs", type=float, default=1.0)
p.add_argument("--warmup-steps", type=int, default=0, help="steps of linear warm-up before the decay")
p.add_argument("--report-to", default="wandb")
p.add_argument("--run-name", default="latxa-qwen3-chat-template-lora")
p.add_argument("--cpu", action="store_true",
               help="dry run on the CPU (no bf16): checks data, LoRA layers and one step, not speed")
p.add_argument("--dataset-num-proc", type=int, default=16,
               help="processes for tokenising; single-process takes ~95 min on the 600k set")
args = p.parse_args()

model_id = args.model
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
tokenizer = getattr(processor, "tokenizer", processor)
tokenizer.pad_token = tokenizer.eos_token
world = int(os.environ.get("WORLD_SIZE", 1))
vision = getattr(AutoConfig.from_pretrained(model_id, trust_remote_code=True), "vision_config", None) is not None
model = (AutoModelForImageTextToText if vision else AutoModelForCausalLM).from_pretrained(
    model_id,
    device_map={"": int(os.environ.get("LOCAL_RANK", 0))} if world > 1 else "auto",
    dtype=torch.bfloat16,
)

if os.path.isdir(f"{args.data_dir}/train"):
    train_dataset = load_from_disk(f"{args.data_dir}/train")
    val_dataset = load_from_disk(f"{args.data_dir}/validation")
else:
    dataset = load_dataset("json", data_files={
        "train": f"{args.data_dir}/train_00000.jsonl",
        "validation": f"{args.data_dir}/valid_00000.jsonl",
    })
    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]
if args.max_train_samples and args.max_train_samples < len(train_dataset):
    train_dataset = train_dataset.shuffle(seed=42).select(range(args.max_train_samples))
if "prompt" not in train_dataset.column_names and "completion_mask" not in train_dataset.column_names:
    raise SystemExit(f"{args.data_dir} has neither prompt/completion text nor a completion_mask: "
                     f"regenerate it, or the loss covers the prompt as well as the answer")

print(f"Size of the train set: {len(train_dataset)}. Size of the validation set: {len(val_dataset)}")
print("Instance example:")
ex = train_dataset[0]
print({k: (f"{len(v)} tokens, {sum(v)} learned" if k == "completion_mask" else
           f"{len(v)} token ids" if k == "input_ids" else v) for k, v in ex.items()})


targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
if model.config.model_type == "qwen3_5":
    targets += ["in_proj_qkv", "in_proj_z", "out_proj"]
print(f"LoRA on {targets}")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=targets,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

sft_config = SFTConfig(
    output_dir=args.output_dir,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    ddp_find_unused_parameters=world > 1,
    dataset_num_proc=args.dataset_num_proc,
    ddp_timeout=4 * 3600,
    learning_rate=args.learning_rate,
    warmup_steps=args.warmup_steps,
    bf16=not args.cpu,
    use_cpu=args.cpu,
    logging_steps=10,
    save_total_limit=20,
    num_train_epochs=args.num_epochs,
    max_steps=args.max_steps,
    save_steps=args.eval_steps,
    eval_strategy="steps",
    eval_steps=args.eval_steps,
    load_best_model_at_end=True,
    save_strategy="steps",
    max_length=args.max_length,
    completion_only_loss=True,
    report_to=args.report_to,
    run_name=args.run_name,
)

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    args=sft_config,
    peft_config=lora_config,
    processing_class=processor
)

def last_complete_checkpoint(out_dir):
    """Newest checkpoint that finished saving. The Trainer writes trainer_state.json last,
    so a job stopped in the middle of a save leaves a folder without it -- which the
    library's get_last_checkpoint would still pick, and then fail to resume from."""
    if not os.path.isdir(out_dir):
        return None
    done = [(int(m.group(1)), os.path.join(out_dir, name))
            for name in os.listdir(out_dir)
            if (m := re.fullmatch(r"checkpoint-(\d+)", name))
            and os.path.isfile(os.path.join(out_dir, name, "trainer_state.json"))]
    return max(done)[1] if done else None


last = last_complete_checkpoint(args.output_dir) if args.resume else None
print(f"resuming from {last}" if last else "starting a fresh run")
trainer.train(resume_from_checkpoint=last)
trainer.save_model(args.adapter_dir)
