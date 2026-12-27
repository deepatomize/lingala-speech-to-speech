#!/usr/bin/env python3
"""Fine-tuning LoRA BF16 (PyTorch pur, zéro dépendance peft/accelerate) de NLLB-200-distilled-600M.

Points clés d'ingénierie NMT :
  - Entraînement conjoint 4 directions (lin->eng, eng->lin, lin->fra, fra->lin)
  - Masquage du token tgt_lang à la position 0 de `labels` tout en le gardant dans `decoder_input_ids`
    (évite les gradients contradictoires sur lin->{eng,fra} au pas 0)
  - Base figée en BF16 (~1.23 Go VRAM sur RTX Ada) + adaptateurs LoRA FP32 (r=32, alpha=64) sur q/k/v/out/fc1/fc2
  - Label smoothing = 0.1, AdamW (betas 0.9/0.98), cosinus avec warmup, gradient clipping
  - Validation par génération réelle (chrF++ macro sur les 4 directions) + sauvegarde du meilleur checkpoint
  - Fusion sans perte (`merge_and_unload`) -> checkpoint HF standard + conversion CT2 int8_float16 automatique.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from sacrebleu.metrics import CHRF
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from finetuning.eval.common import ROOT_DIR, free_memory, get_gpu_peak_mb, reset_gpu_peak, resolve_hf_snapshot, sanitize_path  # noqa: E402
from pipeline.text_clean import detect_morphological_degeneration  # noqa: E402
from scripts.convert_ct2 import convert_model  # noqa: E402


class LoRALinear(nn.Module):
    """Couche LoRA légère (poids de base figés en BF16, adaptateurs A/B en FP32)."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x.float()), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def to_merged_linear(self, out_dtype: torch.dtype = torch.float16) -> nn.Linear:
        w = (self.base.weight.float() + self.scaling * (self.lora_B @ self.lora_A)).to(out_dtype)
        has_bias = self.base.bias is not None
        merged = nn.Linear(self.base.in_features, self.base.out_features, bias=has_bias, dtype=out_dtype)
        merged.weight.copy_(w.cpu())
        if has_bias:
            merged.bias.copy_(self.base.bias.detach().to(out_dtype).cpu())
        return merged


def inject_lora(
    model: nn.Module,
    target_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"),
    r: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
) -> int:
    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
    return replaced


def get_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in state.items():
            params[k].copy_(v.to(params[k].device, dtype=params[k].dtype))


def merge_and_unload_lora(model: nn.Module, out_dtype: torch.dtype = torch.float16) -> nn.Module:
    model.to("cpu")
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.to_merged_linear(out_dtype=out_dtype))
    model.to(out_dtype)
    return model


def load_jsonl(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode_nllb_example(tokenizer: Any, ex: dict[str, str], max_len: int) -> tuple[list[int], list[int]]:
    tokenizer.src_lang = ex["src_lang"]
    src_ids = tokenizer.encode(ex["src_text"], add_special_tokens=True, truncation=True, max_length=max_len)
    tokenizer.src_lang = ex["tgt_lang"]
    tgt_ids = tokenizer.encode(ex["tgt_text"], add_special_tokens=True, truncation=True, max_length=max_len)
    return src_ids, tgt_ids


def collate_nllb_batch(
    batch: list[tuple[list[int], list[int]]],
    pad_id: int,
    eos_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_s = max(len(s) for s, _ in batch)
    max_t = max(len(t) for _, t in batch)
    bsz = len(batch)

    input_ids = torch.full((bsz, max_s), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_s), dtype=torch.long)
    decoder_input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)

    for i, (s_ids, t_ids) in enumerate(batch):
        ls, lt = len(s_ids), len(t_ids)
        input_ids[i, :ls] = torch.tensor(s_ids, dtype=torch.long)
        attention_mask[i, :ls] = 1
        # NLLB/M2M100 decoder_input_ids = [</s>, tgt_lang, w1, w2, ...]
        dec_in = [eos_id] + t_ids[:-1]
        decoder_input_ids[i, :lt] = torch.tensor(dec_in, dtype=torch.long)
        # Labels : masque la position 0 (tgt_lang) car forcée à l'inférence ; garde [w1, w2, ..., </s>]
        if lt > 1:
            labels[i, 1:lt] = torch.tensor(t_ids[1:], dtype=torch.long)

    return (
        input_ids.to(device, non_blocking=True),
        attention_mask.to(device, non_blocking=True),
        decoder_input_ids.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
    )


@torch.inference_mode()
def evaluate_validation_chrf(
    model: nn.Module,
    tokenizer: Any,
    val_by_dir: dict[tuple[str, str], list[dict[str, str]]],
    device: torch.device,
    batch_size: int = 16,
    num_beams: int = 3,
) -> dict[str, Any]:
    model.eval()
    chrf_metric = CHRF(word_order=2)
    per_dir: dict[str, float] = {}
    degen_total = 0
    count_total = 0

    for (src_lang, tgt_lang), rows in sorted(val_by_dir.items()):
        tokenizer.src_lang = src_lang
        bos_id = tokenizer.convert_tokens_to_ids(tgt_lang)
        preds: list[str] = []
        refs = [r["tgt_text"] for r in rows]

        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            srcs = [r["src_text"] for r in chunk]
            enc = tokenizer(srcs, return_tensors="pt", padding=True, truncation=True, max_length=160).to(device)
            max_new = min(140, max(48, int(enc["input_ids"].shape[-1] * 2.2) + 16))
            gen = model.generate(
                **enc,
                forced_bos_token_id=bos_id,
                num_beams=num_beams,
                max_new_tokens=max_new,
                no_repeat_ngram_size=3,
            )
            dec = [s.strip() for s in tokenizer.batch_decode(gen, skip_special_tokens=True)]
            preds.extend(dec)

        score = round(chrf_metric.corpus_score(preds, [refs]).score, 2)
        per_dir[f"{src_lang}->{tgt_lang}"] = score
        if tgt_lang.startswith("lin"):
            for p in preds:
                count_total += 1
                if detect_morphological_degeneration(p):
                    degen_total += 1

    macro = round(sum(per_dir.values()) / max(1, len(per_dir)), 2)
    model.train()
    return {
        "macro_chrf++": macro,
        "per_direction": per_dir,
        "degeneration_rate": round(degen_total / max(1, count_total), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tuning LoRA BF16 de NLLB-200-distilled-600M")
    parser.add_argument("--data-dir", default=str(ROOT_DIR / "finetuning" / "data" / "ttt_v1"))
    parser.add_argument("--base-model", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--run-dir", default=str(ROOT_DIR / "finetuning" / "runs" / "nllb_lora_v1"))
    parser.add_argument("--merged-hf-dir", default=str(ROOT_DIR / "models" / "nllb-ft-v1-hf"))
    parser.add_argument("--ct2-out-dir", default=str(ROOT_DIR / "models" / "nllb-ft-v1-ct2-int8"))
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-len", type=int, default=144)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--val-per-dir", type=int, default=60)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    data_dir = Path(args.data_dir)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model_snap = resolve_hf_snapshot(args.base_model, required_file="config.json")
    print(f"[TRAIN] Chargement modèle de base : {sanitize_path(model_snap)} sur {device} (BF16)")
    # Garde-fou critique : jamais fix_mistral_regex=True sur NLLB sous transformers 5.x
    tokenizer = AutoTokenizer.from_pretrained(model_snap, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_snap,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to(device)
    model.config.use_cache = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None

    n_replaced = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] LoRA injecté sur {n_replaced} couches linéaires | {trainable:,} / {total_params:,} params ({100*trainable/total_params:.2f}%)")

    # Chargement + pré-tokenisation (rapide : ~20K phrases en ~3s -> 0 goulot CPU pendant l'entraînement)
    t_tok = time.perf_counter()
    train_raw = load_jsonl(data_dir / "train.jsonl")
    val_raw = load_jsonl(data_dir / "val.jsonl")
    train_encoded = [encode_nllb_example(tokenizer, ex, args.max_len) for ex in train_raw]

    # Sous-ensemble stratifié de validation (N par direction) pour une éval chrF++ rapide et fiable
    val_grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for ex in val_raw:
        val_grouped[(ex["src_lang"], ex["tgt_lang"])].append(ex)
    val_eval_subset: dict[tuple[str, str], list[dict[str, str]]] = {}
    for k, rows in val_grouped.items():
        # Priorise un mix équilibré (flores_dev + amaniopia + djioni)
        rng_v = random.Random(args.seed)
        shuffled = list(rows)
        rng_v.shuffle(shuffled)
        val_eval_subset[k] = shuffled[: args.val_per_dir]
    print(
        f"[TRAIN] {len(train_encoded)} exemples train encodés en {time.perf_counter()-t_tok:.1f}s | "
        f"val subset = {sum(len(v) for v in val_eval_subset.values())} ({args.val_per_dir}/dir)"
    )

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    steps_per_epoch = math.ceil(len(train_encoded) / (args.batch_size * args.grad_accum))
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = max(20, int(0.06 * total_opt_steps))
    print(f"[TRAIN] {args.epochs} époques | {steps_per_epoch} opt_steps/ép | total={total_opt_steps} steps | warmup={warmup_steps}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.98),
        weight_decay=args.weight_decay,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Évaluation baseline (step 0) avant toute mise à jour !
    metrics_log = run_dir / "train_metrics.jsonl"
    metrics_log.write_text("", encoding="utf-8")

    model.config.use_cache = True
    base_val = evaluate_validation_chrf(model, tokenizer, val_eval_subset, device=device)
    model.config.use_cache = False
    print(f"[STEP 0 / BASELINE] val_macro_chrF++={base_val['macro_chrf++']:.2f} | {base_val['per_direction']} | degen={base_val['degeneration_rate']:.1%}")
    with metrics_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": 0, "epoch": 0, "val": base_val}, ensure_ascii=False) + "\n")

    best_score = base_val["macro_chrf++"]
    best_step = 0
    best_lora_path = run_dir / "lora_best.pt"
    torch.save(get_lora_state_dict(model), best_lora_path)
    no_improve = 0

    reset_gpu_peak()
    global_step = 0
    t_train_start = time.perf_counter()
    stop_early = False

    for epoch in range(1, args.epochs + 1):
        if stop_early:
            break
        random.shuffle(train_encoded)
        model.train()
        running_loss = 0.0
        running_micro = 0
        optimizer.zero_grad(set_to_none=True)
        t_ep = time.perf_counter()

        for start in range(0, len(train_encoded), args.batch_size):
            batch = train_encoded[start : start + args.batch_size]
            input_ids, attn_mask, dec_in, labels = collate_nllb_batch(batch, pad_id, eos_id, device)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                decoder_input_ids=dec_in,
                use_cache=False,
            )
            flat_labels = labels.view(-1)
            valid_mask = flat_labels != -100
            valid_logits = outputs.logits.view(-1, outputs.logits.size(-1))[valid_mask].float()
            loss = F.cross_entropy(
                valid_logits,
                flat_labels[valid_mask],
                label_smoothing=args.label_smoothing,
            )
            del outputs, valid_logits
            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            running_micro += 1

            is_last_batch = (start + args.batch_size) >= len(train_encoded)
            if running_micro % args.grad_accum == 0 or is_last_batch:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 50 == 0:
                    avg_l = running_loss / max(1, running_micro)
                    cur_lr = scheduler.get_last_lr()[0]
                    elapsed = time.perf_counter() - t_train_start
                    print(
                        f"  [ep {epoch}/{args.epochs} | step {global_step:4d}/{total_opt_steps}] "
                        f"loss={avg_l:.4f} lr={cur_lr:.2e} vram_peak={get_gpu_peak_mb():.0f}MB t={elapsed:.0f}s"
                    )
                    running_loss = 0.0
                    running_micro = 0

                if (global_step % args.eval_every == 0) or is_last_batch:
                    torch.cuda.empty_cache()
                    model.config.use_cache = True
                    val_res = evaluate_validation_chrf(model, tokenizer, val_eval_subset, device=device)
                    model.config.use_cache = False
                    torch.cuda.empty_cache()
                    improved = val_res["macro_chrf++"] > best_score
                    tag = "NEW BEST!" if improved else f"no_imp({no_improve + 1}/{args.patience})"
                    print(
                        f"==> [VAL ep {epoch} step {global_step}] macro_chrF++={val_res['macro_chrf++']:.2f} "
                        f"(Δ={val_res['macro_chrf++'] - base_val['macro_chrf++']:+.2f}) | {val_res['per_direction']} | {tag}"
                    )
                    with metrics_log.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"step": global_step, "epoch": epoch, "val": val_res}, ensure_ascii=False) + "\n")
                    if improved:
                        best_score = val_res["macro_chrf++"]
                        best_step = global_step
                        no_improve = 0
                        torch.save(get_lora_state_dict(model), best_lora_path)
                    else:
                        no_improve += 1
                        if no_improve >= args.patience:
                            print(f"[TRAIN] Early stopping déclenché (meilleur step={best_step}, macro_chrF++={best_score:.2f}).")
                            stop_early = True
                            break

        print(f"[TRAIN] Fin époque {epoch} en {time.perf_counter() - t_ep:.1f}s")

    total_train_s = time.perf_counter() - t_train_start
    print(f"\n[MERGE] Rechargement du meilleur checkpoint LoRA (step={best_step}, val_macro_chrF++={best_score:.2f}, Δ={best_score - base_val['macro_chrf++']:+.2f})...")
    best_state = torch.load(best_lora_path, map_location="cpu", weights_only=True)
    load_lora_state_dict(model, best_state)

    merged_hf_dir = Path(args.merged_hf_dir)
    if merged_hf_dir.exists():
        shutil.rmtree(merged_hf_dir)
    merged_hf_dir.mkdir(parents=True, exist_ok=True)

    model.config.use_cache = True
    merged_model = merge_and_unload_lora(model, out_dtype=torch.float16)
    merged_model.save_pretrained(str(merged_hf_dir), safe_serialization=True)
    # Copie propre des fichiers tokenizer originaux (sans altérer la config NLLB / Metaspace)
    for fname in ("tokenizer.json", "sentencepiece.bpe.model", "tokenizer_config.json", "special_tokens_map.json"):
        src_f = Path(model_snap) / fname
        if src_f.exists():
            shutil.copy2(src_f, merged_hf_dir / fname)
    del merged_model
    del model
    free_memory()
    print(f"[MERGE] Modèle HF fusionné sauvegardé -> {merged_hf_dir}")

    # Conversion directe en CTranslate2 int8_float16 pour le déploiement !
    ct2_out_dir = Path(args.ct2_out_dir)
    print(f"[CT2] Conversion en CTranslate2 int8_float16 -> {ct2_out_dir}")
    convert_model("nllb", str(merged_hf_dir), str(ct2_out_dir), quantization="int8_float16", force=True)

    summary = {
        "base_model": args.base_model,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_examples": len(train_encoded),
        "epochs_configured": args.epochs,
        "best_step": best_step,
        "baseline_val": base_val,
        "best_val_macro_chrf++": best_score,
        "val_delta_chrf++": round(best_score - base_val["macro_chrf++"], 2),
        "train_duration_s": round(total_train_s, 1),
        "peak_vram_mb": get_gpu_peak_mb(),
        "merged_hf_dir": sanitize_path(merged_hf_dir),
        "ct2_out_dir": sanitize_path(ct2_out_dir),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FINE-TUNING + EXPORT CT2 TERMINÉS ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
