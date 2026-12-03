#!/usr/bin/env python3
"""Pure-PyTorch LoRA DPO + NLL (RPO-style) post-training on top of a merged SFT checkpoint.

Design:
1. Precomputes exact frozen reference log-probabilities (sum over assistant tokens incl. <|im_end|>)
   using the merged SFT model, then frees the reference model from VRAM (~6 GiB peak total).
2. Attaches a clean LoRA (default r=16, alpha=32) on top of the merged SFT checkpoint so step 0 has
   exact logp_pi == logp_ref, keeping the base SFT checkpoint 100% untouched.
3. Optimizes DPO sigmoid loss (beta=0.1) + length-normalized NLL anchor on chosen (nll_weight=0.2)
   to prevent likelihood displacement and length collapse.
4. Evaluates holdout40 after each epoch and saves per-epoch adapters plus best_dpo_adapter.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_polish_lora import evaluate
from train_polish_sft import load_and_split, selection_score


def build_tokens(tokenizer, system_prompt: str, asr: str, resp: str):
    prompt_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": asr},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": resp}]
    p_ids = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    f_ids = tokenizer.apply_chat_template(
        full_msgs, tokenize=True, add_generation_prompt=False, enable_thinking=False
    )
    if not isinstance(p_ids, list):
        p_ids = p_ids["input_ids"]
    if not isinstance(f_ids, list):
        f_ids = f_ids["input_ids"]
    prompt_len = len(p_ids)
    if len(f_ids) <= prompt_len or len(f_ids) > 1536:
        return None
    return f_ids, prompt_len


def seq_logp(model, input_ids_list, prompt_len: int, device: str):
    inp = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    out = model(input_ids=inp, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    targets = inp[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [1, T-1]
    # Response tokens start at index prompt_len in inp -> index prompt_len-1 in targets
    resp_logp = tok_logp[:, prompt_len - 1 :]
    return resp_logp.sum(), resp_logp.shape[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-model", required=True, help="Merged SFT checkpoint directory")
    ap.add_argument("--dpo-pairs", required=True, help="JSONL with asr, chosen, rejected")
    ap.add_argument("--val-pairs", required=True, help="Full SFT pairs JSONL (last val_size used for holdout eval)")
    ap.add_argument("--system-prompt-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll-weight", type=float, default=0.2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--val-size", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8").strip()
    _, val_rows, _ = load_and_split(args.val_pairs, args.val_size)
    raw_dpo = [json.loads(l) for l in Path(args.dpo_pairs).read_text(encoding="utf-8").splitlines() if l.strip()]

    tokenizer = AutoTokenizer.from_pretrained(args.sft_model)
    examples = []
    skipped = 0
    for r in raw_dpo:
        ch = build_tokens(tokenizer, system_prompt, r["asr"], r["chosen"])
        rj = build_tokens(tokenizer, system_prompt, r["asr"], r["rejected"])
        if ch is None or rj is None:
            skipped += 1
            continue
        examples.append({
            "id": r.get("id", ""),
            "ch_ids": ch[0], "ch_plen": ch[1],
            "rj_ids": rj[0], "rj_plen": rj[1],
        })
    print(f"Loaded DPO pairs={len(examples)}, skipped={skipped}, val={len(val_rows)}", flush=True)

    # Step 1: Precompute frozen reference logps from merged SFT model
    t0 = time.perf_counter()
    ref_model = AutoModelForCausalLM.from_pretrained(args.sft_model, dtype=torch.bfloat16, device_map="cuda").eval()
    with torch.no_grad():
        for ex in examples:
            rc, _ = seq_logp(ref_model, ex["ch_ids"], ex["ch_plen"], "cuda")
            rr, _ = seq_logp(ref_model, ex["rj_ids"], ex["rj_plen"], "cuda")
            ex["ref_ch"] = float(rc.item())
            ex["ref_rj"] = float(rr.item())
    print(f"Precomputed reference logps in {time.perf_counter()-t0:.1f}s", flush=True)

    # Step 2: Attach fresh DPO LoRA on top of the exact SFT base
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(ref_model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01,
    )
    steps_per_ep = math.ceil(len(examples) / args.grad_accum)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(1, int(total_steps * 0.1))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    t_train = time.perf_counter()
    global_step = 0
    epoch_history = []
    best_score = None
    best_epoch = None
    best_summary = None
    best_preds = None
    best_adapter_dir = out_dir / "best_dpo_adapter"

    for ep in range(args.epochs):
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        order = list(range(len(examples)))
        rng.shuffle(order)

        ep_dpo_loss = 0.0
        ep_nll_loss = 0.0
        ep_hits = 0
        ep_margin_sum = 0.0
        optimizer.zero_grad(set_to_none=True)

        for idx_i, ex_i in enumerate(order):
            ex = examples[ex_i]
            pi_ch, n_ch = seq_logp(model, ex["ch_ids"], ex["ch_plen"], "cuda")
            pi_rj, _ = seq_logp(model, ex["rj_ids"], ex["rj_plen"], "cuda")

            ch_rew = pi_ch - ex["ref_ch"]
            rj_rew = pi_rj - ex["ref_rj"]
            margin = ch_rew - rj_rew
            dpo_loss = -F.logsigmoid(args.beta * margin)
            nll_loss = -pi_ch / float(max(1, n_ch))
            loss = (dpo_loss + args.nll_weight * nll_loss) / float(args.grad_accum)
            loss.backward()

            ep_dpo_loss += float(dpo_loss.item())
            ep_nll_loss += float(nll_loss.item())
            ep_margin_sum += float(margin.item())
            if margin.item() > 0:
                ep_hits += 1

            if (idx_i + 1) % args.grad_accum == 0 or (idx_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        n_ex = len(order)
        metrics_train = {
            "avg_dpo_loss": round(ep_dpo_loss / n_ex, 4),
            "avg_nll_loss": round(ep_nll_loss / n_ex, 4),
            "reward_acc": round(ep_hits / n_ex, 4),
            "mean_margin": round(ep_margin_sum / n_ex, 4),
            "steps": global_step,
        }
        print(f"DPO Epoch {ep + 1}/{args.epochs} {metrics_train}", flush=True)

        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.save_pretrained(out_dir / f"dpo_adapter_epoch_{ep + 1}")
        ep_summary, ep_preds = evaluate(model, tokenizer, system_prompt, val_rows, f"dpo_epoch_{ep + 1}")
        ep_summary.update(metrics_train)
        ep_summary["epoch"] = ep + 1
        epoch_history.append(ep_summary)
        (out_dir / f"dpo_epoch_{ep + 1}_preds.json").write_text(
            json.dumps({"summary": ep_summary, "preds": ep_preds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        sc = selection_score(ep_summary)
        if best_score is None or sc > best_score:
            best_score = sc
            best_epoch = ep + 1
            best_summary = ep_summary
            best_preds = ep_preds
            model.save_pretrained(best_adapter_dir)
            print(f"NEW BEST DPO adapter at epoch {best_epoch}: score={sc}", flush=True)

    train_s = round(time.perf_counter() - t_train, 2)
    peak_gib = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    summary = {
        "method": "lora_dpo_rpo",
        "sft_model": args.sft_model,
        "dpo_n": len(examples),
        "val_n": len(val_rows),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "lr": args.lr,
        "beta": args.beta,
        "nll_weight": args.nll_weight,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_s": train_s,
        "peak_mem_gib": peak_gib,
        "sft": best_summary,
        "epoch_history": epoch_history,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "eval_compare.jsonl").open("w", encoding="utf-8") as f:
        for s in best_preds:
            f.write(json.dumps({
                "id": s["id"], "asr": s["asr"], "ref": s["ref"],
                "sft_pred": s["pred"], "sft_sim": s["sim"],
            }, ensure_ascii=False) + "\n")
    print("DPO DONE:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
