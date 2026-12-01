"""LoRA bf16 SFT of Qwen3-1.7B (or 0.6B) on curated dictation pairs + chronological holdout eval.

Follows Biderman et al. (TMLR 2024, "LoRA Learns Less and Forgets Less"):
- Low-rank adaptation (r=32, alpha=64 across attention + MLP) preserves pretrained long-paragraph
  stability and world knowledge while adapting formatting, disfluency removal, and <glossary> lookup.
- Computes loss over assistant output + <|im_end|> with enable_thinking=False.
- Evaluates every epoch on the fixed 40-row holdout, saves best LoRA adapter, then merges cleanly
  into a standalone HF checkpoint ready for GGUF conversion.
"""
import argparse
import difflib
import json
import math
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_polish_sft import (
    EN_NUM_RE,
    RANHOU_RE,
    extract_entities,
    load_and_split,
    selection_score,
)


def build_example(tokenizer, system_prompt: str, asr: str, typeless: str, max_len: int = 1024):
    prompt_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": asr},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": typeless}]
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_text = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "labels": labels}


@torch.no_grad()
def evaluate(model, tokenizer, system_prompt: str, val_rows, label: str):
    model.eval()
    preds, sims = [], []
    runaways = over_expands = under_drops = think_leaks = filler_ranhou = 0
    pres_ok = pres_tot = preserve_error_rows = 0
    t0 = time.perf_counter()
    for r in val_rows:
        prompt_msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": r["asr"]},
        ]
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        max_new = min(512, max(64, int(len(r["asr"]) * 1.8)))
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        hit_cap = len(gen_ids) >= max_new and (gen_ids[-1].item() != tokenizer.eos_token_id)
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if hit_cap:
            runaways += 1
        if "<think>" in pred or "</think>" in pred:
            think_leaks += 1
        if len(pred) > max(30, int(len(r["asr"]) * 1.5)):
            over_expands += 1
        if len(r["asr"]) >= 40 and len(pred) < int(len(r["asr"]) * 0.55):
            under_drops += 1
        filler_ranhou += len(RANHOU_RE.findall(pred))
        keep_e = extract_entities(r["asr"]) & extract_entities(r["typeless"])
        pred_e = extract_entities(pred)
        miss_e = sorted(keep_e - pred_e)
        pres_tot += len(keep_e)
        pres_ok += len(keep_e) - len(miss_e)
        if miss_e:
            preserve_error_rows += 1
        sim = difflib.SequenceMatcher(None, pred, r["typeless"]).ratio()
        sims.append(sim)
        preds.append(
            {
                "id": r["id"],
                "asr": r["asr"],
                "ref": r["typeless"],
                "pred": pred,
                "sim": round(sim, 4),
                "runaway": hit_cap,
                "missing_asr_entities": miss_e,
            }
        )
    elapsed = time.perf_counter() - t0
    summary = {
        "label": label,
        "n": len(val_rows),
        "mean_char_sim": round(sum(sims) / len(sims), 4),
        "median_char_sim": round(sorted(sims)[len(sims) // 2], 4),
        "p0_preserve_recall": round(pres_ok / pres_tot, 4) if pres_tot else 1.0,
        "p0_preserve_error_rows": preserve_error_rows,
        "filler_ranhou_hits": filler_ranhou,
        "runaways": runaways,
        "over_expands": over_expands,
        "under_drops": under_drops,
        "think_leaks": think_leaks,
        "eval_s": round(elapsed, 2),
    }
    print(f"EVAL {label}: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--system-prompt-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--val-size", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "best_adapter"
    merged_dir = out_dir / "checkpoint"

    system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8").strip()
    train_rows, val_rows, dropped = load_and_split(args.pairs, args.val_size)
    print(f"Loaded train={len(train_rows)}, val={len(val_rows)}, dropped={dropped}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    train_examples = []
    for r in train_rows:
        ex = build_example(tokenizer, system_prompt, r["asr"], r["typeless"])
        if ex is not None:
            train_examples.append(ex)
    print(f"Tokenized train examples={len(train_examples)}", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(train_examples) / args.grad_accum) * args.epochs
    warmup_steps = max(1, int(total_steps * 0.1))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    t_train = time.perf_counter()
    global_step = 0
    epoch_history = []
    best_score = None
    best_epoch = None
    best_summary = None
    best_preds = None

    for ep in range(args.epochs):
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        g = torch.Generator().manual_seed(args.seed + ep)
        perm = torch.randperm(len(train_examples), generator=g).tolist()
        ep_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for i, idx in enumerate(perm):
            ex = train_examples[idx]
            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device="cuda")
            labels = torch.tensor([ex["labels"]], dtype=torch.long, device="cuda")
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss / args.grad_accum
            loss.backward()
            ep_loss += out.loss.item()
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(perm):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
        avg_loss = round(ep_loss / len(perm), 4)
        print(f"Epoch {ep + 1}/{args.epochs} avg_loss={avg_loss:.4f} steps={global_step}", flush=True)

        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        ep_summary, ep_preds = evaluate(model, tokenizer, system_prompt, val_rows, f"lora_epoch_{ep + 1}")
        ep_summary["avg_loss"] = avg_loss
        ep_summary["epoch"] = ep + 1
        epoch_history.append(ep_summary)
        (out_dir / f"epoch_{ep + 1}_preds.json").write_text(
            json.dumps({"summary": ep_summary, "preds": ep_preds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        sc = selection_score(ep_summary)
        if best_score is None or sc > best_score:
            best_score = sc
            best_epoch = ep + 1
            best_summary = ep_summary
            best_preds = ep_preds
            model.save_pretrained(adapter_dir)
            print(f"NEW BEST LoRA adapter at epoch {best_epoch}: score={sc}", flush=True)

    train_s = round(time.perf_counter() - t_train, 2)
    peak_gib = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(f"LoRA training done in {train_s}s, peak_mem={peak_gib} GiB; merging best epoch {best_epoch}...", flush=True)

    # Free training model and merge best LoRA adapter cleanly into standalone HF checkpoint
    del model, base_model, optimizer
    torch.cuda.empty_cache()
    fresh_base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    peft_loaded = PeftModel.from_pretrained(fresh_base, adapter_dir)
    merged = peft_loaded.merge_and_unload()
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    summary = {
        "method": "lora",
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_n": len(train_examples),
        "val_n": len(val_rows),
        "dropped": dropped,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "lr": args.lr,
        "train_s": train_s,
        "peak_mem_gib": peak_gib,
        "sft": best_summary,
        "epoch_history": epoch_history,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "eval_compare.jsonl").open("w", encoding="utf-8") as f:
        for s in best_preds:
            f.write(
                json.dumps(
                    {
                        "id": s["id"],
                        "asr": s["asr"],
                        "ref": s["ref"],
                        "sft_pred": s["pred"],
                        "sft_sim": s["sim"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print("ALL DONE:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
