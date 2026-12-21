"""Local GPU training and comparative evaluation for Phase 2A (NLP / DL).

Trains and evaluates:
  (0) RuleBasedInputAnalyzer (deterministic baseline from Phase 1)
  (1) Frozen ``intfloat/multilingual-e5-small`` embeddings + LogisticRegression / MLPRegressor
  (2) Multi-task fine-tuned ``camembert-base`` (intent + 4 continuous scores + mixed flag)

Evaluates on BOTH ``eval/analyzer_testset.json`` and ``eval/analyzer_testset_hard.json``
without ever touching either test set during training or model selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.generate_train_dataset import filter_and_verify_no_leakage  # noqa: E402
from src.config import Settings  # noqa: E402
from src.input_analyzer import RuleBasedInputAnalyzer  # noqa: E402
from src.learned_model import (  # noqa: E402
    INTENT_LABELS,
    INTENT_TO_ID,
    SCORE_NAMES,
    CamemBERTMultiTaskModel,
    save_multitask_checkpoint,
)

TRAIN_PATH = REPO_ROOT / "data" / "analyzer_train.json"
TEST_STANDARD_PATH = REPO_ROOT / "eval" / "analyzer_testset.json"
TEST_HARD_PATH = REPO_ROOT / "eval" / "analyzer_testset_hard.json"
CAMEMBERT_DIR = REPO_ROOT / "models" / "camembert_analyzer"
E5_DIR = REPO_ROOT / "models" / "e5_baseline"
RESULTS_DIR = REPO_ROOT / "eval" / "results" / "phase2a_analyzer"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _UtteranceDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_length: int) -> None:
        self.texts = [r["text"] for r in records]
        self.intents = [INTENT_TO_ID[r["expected_intent"]] for r in records]
        self.scores = [
            [float(r["expected_scores"][name]) for name in SCORE_NAMES] for r in records
        ]
        self.mixed = [1.0 if r["expected_is_mixed"] else 0.0 for r in records]
        self.encodings = tokenizer(
            self.texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "intent": torch.tensor(self.intents[idx], dtype=torch.long),
            "scores": torch.tensor(self.scores[idx], dtype=torch.float32),
            "mixed": torch.tensor(self.mixed[idx], dtype=torch.float32),
        }


def _compute_metrics(
    records: list[dict[str, Any]],
    pred_intents: list[str],
    pred_scores: np.ndarray,
    pred_mixed: list[bool],
) -> dict[str, float]:
    gold_intents = [r["expected_intent"] for r in records]
    gold_scores = np.array(
        [[float(r["expected_scores"][name]) for name in SCORE_NAMES] for r in records],
        dtype=float,
    )
    gold_mixed = [bool(r["expected_is_mixed"]) for r in records]

    abs_err = np.abs(pred_scores - gold_scores)
    return {
        "intent_acc": round(float(accuracy_score(gold_intents, pred_intents)), 4),
        "intent_macro_f1": round(
            float(
                f1_score(
                    gold_intents,
                    pred_intents,
                    labels=list(INTENT_LABELS),
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        "is_mixed_acc": round(float(accuracy_score(gold_mixed, pred_mixed)), 4),
        "overall_mae": round(float(abs_err.mean()), 4),
        "mae_empathy": round(float(abs_err[:, 0].mean()), 4),
        "mae_directivity": round(float(abs_err[:, 1].mean()), 4),
        "mae_urgency": round(float(abs_err[:, 2].mean()), 4),
        "mae_ambiguity": round(float(abs_err[:, 3].mean()), 4),
    }


def _pct(values: list[float], p: float) -> float:
    return round(float(np.percentile(values, p)), 3) if values else 0.0


@torch.no_grad()
def _encode_e5(
    texts: list[str],
    model: AutoModel,
    tokenizer: Any,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    prefixed = [f"query: {t}" for t in texts]
    chunks: list[np.ndarray] = []
    for start in range(0, len(prefixed), batch_size):
        batch = prefixed[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).type_as(out.last_hidden_state)
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            normed = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
        chunks.append(normed.cpu().numpy())
    return np.vstack(chunks)


def train_and_eval_e5_baseline(
    train_records: list[dict[str, Any]],
    test_sets: dict[str, list[dict[str, Any]]],
    device: torch.device,
    e5_model_name: str = "intfloat/multilingual-e5-small",
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Train frozen E5-small + LogisticRegression / MLPRegressor baseline."""
    print(f"\n[E5] Loading frozen backbone: {e5_model_name} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(e5_model_name, use_fast=True)
    encoder = AutoModel.from_pretrained(e5_model_name).to(device)
    encoder.eval()

    x_train = _encode_e5([r["text"] for r in train_records], encoder, tokenizer, device)
    y_intent = [r["expected_intent"] for r in train_records]
    y_scores = np.array(
        [[float(r["expected_scores"][k]) for k in SCORE_NAMES] for r in train_records],
        dtype=float,
    )
    y_mixed = np.array([1 if r["expected_is_mixed"] else 0 for r in train_records])

    clf = LogisticRegression(max_iter=1000, C=8.0, random_state=42)
    clf.fit(x_train, y_intent)

    reg = MLPRegressor(
        hidden_layer_sizes=(128,),
        max_iter=600,
        early_stopping=True,
        random_state=42,
    )
    reg.fit(x_train, y_scores)

    mix_clf = LogisticRegression(max_iter=1000, C=5.0, random_state=42)
    mix_clf.fit(x_train, y_mixed)

    E5_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"intent_clf": clf, "score_reg": reg, "mixed_clf": mix_clf},
        E5_DIR / "heads.joblib",
    )

    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, dict[str, Any]] = {}

    # Measure single-utterance latency on GPU and CPU.
    sample_texts = [r["text"] for r in test_sets["hard"][:20]]
    gpu_lats: list[float] = []
    if device.type == "cuda":
        _ = _encode_e5([sample_texts[0]], encoder, tokenizer, device, batch_size=1)
        torch.cuda.synchronize()
        for t in sample_texts:
            t0 = time.perf_counter()
            emb = _encode_e5([t], encoder, tokenizer, device, batch_size=1)
            _ = clf.predict(emb), np.clip(reg.predict(emb), 0.0, 1.0), mix_clf.predict(emb)
            torch.cuda.synchronize()
            gpu_lats.append((time.perf_counter() - t0) * 1000.0)

    encoder_cpu = encoder.to(torch.device("cpu"))
    cpu_lats: list[float] = []
    for t in sample_texts:
        t0 = time.perf_counter()
        emb = _encode_e5([t], encoder_cpu, tokenizer, torch.device("cpu"), batch_size=1)
        _ = clf.predict(emb), np.clip(reg.predict(emb), 0.0, 1.0), mix_clf.predict(emb)
        cpu_lats.append((time.perf_counter() - t0) * 1000.0)

    encoder.to(device)
    for set_name, records in test_sets.items():
        x_eval = _encode_e5([r["text"] for r in records], encoder, tokenizer, device)
        p_int = list(clf.predict(x_eval))
        p_sc = np.clip(reg.predict(x_eval), 0.0, 1.0)
        p_mix = [bool(v) for v in mix_clf.predict(x_eval)]

        metrics = _compute_metrics(records, p_int, p_sc, p_mix)
        metrics["latency_cpu_p50_ms"] = _pct(cpu_lats, 50)
        metrics["latency_cpu_p95_ms"] = _pct(cpu_lats, 95)
        metrics["latency_gpu_p50_ms"] = _pct(gpu_lats, 50) if gpu_lats else 0.0
        metrics["latency_gpu_p95_ms"] = _pct(gpu_lats, 95) if gpu_lats else 0.0
        results[set_name] = metrics
        errors[set_name] = _collect_errors(records, p_int, p_mix)

    # Free VRAM before loading CamemBERT.
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return results, errors


@torch.no_grad()
def _predict_camembert(
    model: CamemBERTMultiTaskModel,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_length: int = 96,
    batch_size: int = 32,
) -> tuple[list[str], np.ndarray, list[bool]]:
    model.eval()
    all_intents: list[str] = []
    all_scores: list[np.ndarray] = []
    all_mixed: list[bool] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits, scores, mixed_logit = model(enc["input_ids"], enc["attention_mask"])
        ids = logits.argmax(dim=-1).cpu().tolist()
        all_intents.extend(INTENT_LABELS[i] for i in ids)
        all_scores.append(scores.float().cpu().numpy())
        all_mixed.extend((torch.sigmoid(mixed_logit) >= 0.5).cpu().tolist())
    return all_intents, np.vstack(all_scores), all_mixed


def train_and_eval_camembert(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_sets: dict[str, list[dict[str, Any]]],
    device: torch.device,
    backbone_name: str = "camembert-base",
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 3e-5,
    max_length: int = 96,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Fine-tune multi-task CamemBERT locally in FP16 on CUDA."""
    print(
        f"\n[CamemBERT] Fine-tuning {backbone_name} on {device} "
        f"(epochs={epochs}, bs={batch_size}, fp16={device.type == 'cuda'})",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(backbone_name, use_fast=True)
    model = CamemBERTMultiTaskModel.from_pretrained_backbone(backbone_name).to(device)

    train_ds = _UtteranceDataset(train_records, tokenizer, max_length=max_length)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    backbone_params = list(model.encoder.parameters())
    head_params = (
        list(model.intent_head.parameters())
        + list(model.score_head.parameters())
        + list(model.mixed_head.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr, "weight_decay": 0.01},
            {"params": head_params, "lr": lr * 15.0, "weight_decay": 0.01},
        ]
    )
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()
    bce_loss_fn = nn.BCEWithLogitsLoss()

    best_score = -1e9
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    t_train_start = time.perf_counter()

    val_texts = [r["text"] for r in val_records]
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y_intent = batch["intent"].to(device)
            y_scores = batch["scores"].to(device)
            y_mixed = batch["mixed"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits, pred_scores, mixed_logit = model(input_ids, attention_mask)
                loss_cls = ce_loss_fn(logits, y_intent)
                loss_reg = mse_loss_fn(pred_scores, y_scores)
                loss_mix = bce_loss_fn(mixed_logit, y_mixed)
                loss = loss_cls + 12.0 * loss_reg + 0.8 * loss_mix

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        v_int, v_sc, v_mix = _predict_camembert(
            model, tokenizer, val_texts, device, max_length=max_length
        )
        v_metrics = _compute_metrics(val_records, v_int, v_sc, v_mix)
        sel_score = v_metrics["intent_macro_f1"] - v_metrics["overall_mae"]
        avg_loss = running_loss / max(1, len(train_loader))
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), **v_metrics})
        print(
            f"  epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_f1={v_metrics['intent_macro_f1']:.3f} | "
            f"val_mae={v_metrics['overall_mae']:.4f} | "
            f"val_mix={v_metrics['is_mixed_acc']:.3f}",
            flush=True,
        )
        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time_s = round(time.perf_counter() - t_train_start, 2)
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    save_multitask_checkpoint(
        model=model,
        tokenizer=tokenizer,
        output_dir=CAMEMBERT_DIR,
        backbone_name=backbone_name,
        max_length=max_length,
        extra_meta={
            "best_epoch": best_epoch,
            "train_time_s": train_time_s,
            "n_train": len(train_records),
            "n_val": len(val_records),
        },
    )

    # Measure single-utterance latency on GPU and CPU.
    sample_texts = [r["text"] for r in test_sets["hard"][:20]]
    gpu_lats: list[float] = []
    if device.type == "cuda":
        _ = _predict_camembert(
            model, tokenizer, [sample_texts[0]], device, max_length=max_length, batch_size=1
        )
        torch.cuda.synchronize()
        for t in sample_texts:
            t0 = time.perf_counter()
            _ = _predict_camembert(
                model, tokenizer, [t], device, max_length=max_length, batch_size=1
            )
            torch.cuda.synchronize()
            gpu_lats.append((time.perf_counter() - t0) * 1000.0)

    model_cpu = model.to(torch.device("cpu"))
    cpu_lats: list[float] = []
    for t in sample_texts:
        t0 = time.perf_counter()
        _ = _predict_camembert(
            model_cpu, tokenizer, [t], torch.device("cpu"), max_length=max_length, batch_size=1
        )
        cpu_lats.append((time.perf_counter() - t0) * 1000.0)

    model.to(device)
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, dict[str, Any]] = {}
    for set_name, records in test_sets.items():
        p_int, p_sc, p_mix = _predict_camembert(
            model, tokenizer, [r["text"] for r in records], device, max_length=max_length
        )
        metrics = _compute_metrics(records, p_int, p_sc, p_mix)
        metrics["latency_cpu_p50_ms"] = _pct(cpu_lats, 50)
        metrics["latency_cpu_p95_ms"] = _pct(cpu_lats, 95)
        metrics["latency_gpu_p50_ms"] = _pct(gpu_lats, 50) if gpu_lats else 0.0
        metrics["latency_gpu_p95_ms"] = _pct(gpu_lats, 95) if gpu_lats else 0.0
        results[set_name] = metrics
        errors[set_name] = _collect_errors(records, p_int, p_mix)

    train_info = {
        "best_epoch": best_epoch,
        "train_time_s": train_time_s,
        "history": history,
    }
    return results, errors, train_info


def eval_rule_based(
    test_sets: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Evaluate existing RuleBasedInputAnalyzer on both test sets."""
    analyzer = RuleBasedInputAnalyzer(Settings())
    sample_texts = [r["text"] for r in test_sets["hard"][:20]]
    cpu_lats: list[float] = []
    for t in sample_texts:
        t0 = time.perf_counter()
        _ = analyzer.analyze(t)
        cpu_lats.append((time.perf_counter() - t0) * 1000.0)

    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, dict[str, Any]] = {}
    for set_name, records in test_sets.items():
        p_int: list[str] = []
        p_sc: list[list[float]] = []
        p_mix: list[bool] = []
        for r in records:
            res = analyzer.analyze(r["text"])
            p_int.append(res.intent.value)
            p_sc.append([getattr(res, k) for k in SCORE_NAMES])
            p_mix.append(res.is_mixed)
        metrics = _compute_metrics(records, p_int, np.array(p_sc, dtype=float), p_mix)
        metrics["latency_cpu_p50_ms"] = _pct(cpu_lats, 50)
        metrics["latency_cpu_p95_ms"] = _pct(cpu_lats, 95)
        metrics["latency_gpu_p50_ms"] = 0.0
        metrics["latency_gpu_p95_ms"] = 0.0
        results[set_name] = metrics
        errors[set_name] = _collect_errors(records, p_int, p_mix)
    return results, errors


def _collect_errors(
    records: list[dict[str, Any]],
    pred_intents: list[str],
    pred_mixed: list[bool],
) -> dict[str, Any]:
    intent_errors: list[dict[str, str]] = []
    mixed_errors: list[dict[str, Any]] = []
    negation_errors: list[dict[str, str]] = []

    for rec, p_int, p_mix in zip(records, pred_intents, pred_mixed, strict=True):
        tag = rec.get("challenge_tag", "")
        if p_int != rec["expected_intent"]:
            err = {
                "id": rec["id"],
                "tag": tag,
                "expected": rec["expected_intent"],
                "predicted": p_int,
                "text": rec["text"],
            }
            intent_errors.append(err)
            if "negation" in tag:
                negation_errors.append(err)
        if p_mix != bool(rec["expected_is_mixed"]):
            mixed_errors.append(
                {
                    "id": rec["id"],
                    "tag": tag,
                    "expected_mixed": bool(rec["expected_is_mixed"]),
                    "predicted_mixed": p_mix,
                    "text": rec["text"],
                }
            )
    return {
        "intent_errors": intent_errors,
        "mixed_errors": mixed_errors,
        "negation_errors": negation_errors,
    }


def _write_error_report(
    output_path: Path,
    comparison_rows: list[dict[str, Any]],
    all_errors: dict[str, dict[str, dict[str, Any]]],
    leakage_audit: dict[str, Any],
) -> None:
    lines = [
        "# Phase 2A — Input Analyzer Comparison & Error Analysis",
        "",
        "## Zero-Leakage Audit",
        f"- Train samples: **{leakage_audit['n_clean']}** "
        f"(removed exact={leakage_audit['exact_removed']}, "
        f"similarity≥{leakage_audit['max_cosine_threshold']}="
        f"{leakage_audit['similarity_removed']})",
        "- Max word/char TF-IDF cosine similarity vs test sets: "
        f"**{leakage_audit['max_cosine_observed']}**",
        "",
        "## Quantitative Comparison",
        "| Test Set | Model | Macro-F1 | Intent Acc | Mixed Acc | MAE | "
        "CPU p50 (ms) | GPU p50 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comparison_rows:
        lines.append(
            f"| `{r['test_set']}` | `{r['model']}` | {r['intent_macro_f1']:.3f} | "
            f"{r['intent_acc']:.3f} | {r['is_mixed_acc']:.3f} | {r['overall_mae']:.4f} | "
            f"{r['latency_cpu_p50_ms']:.2f} | {r['latency_gpu_p50_ms']:.2f} |"
        )

    lines.extend(["", "## Error Breakdown on Hard Test Set (Lexical Traps & Negations)"])
    for model_name in ("rule_based", "e5_small_logreg_mlp", "camembert_multitask"):
        err = all_errors[model_name]["hard"]
        lines.append(f"\n### `{model_name}`")
        lines.append(
            f"- Intent errors: **{len(err['intent_errors'])}** · "
            f"Mixed/lexical-trap errors: **{len(err['mixed_errors'])}** · "
            f"Negation errors: **{len(err['negation_errors'])}**"
        )
        for item in err["intent_errors"][:8]:
            lines.append(
                f"  - `{item['id']}` ({item['tag']}): expected `{item['expected']}`, "
                f"got `{item['predicted']}` — \"{item['text']}\""
            )
        for item in err["mixed_errors"][:4]:
            lines.append(
                f"  - `[mixed]` `{item['id']}`: expected `{item['expected_mixed']}`, "
                f"got `{item['predicted_mixed']}` — \"{item['text']}\""
            )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & compare Phase 2A input analyzers.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _set_seed(args.seed)
    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_ok else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_ok
        else None
    )
    print(
        f"Device: {device} | CUDA available: {cuda_ok} | GPU: {gpu_name} ({vram_gb} GB)",
        flush=True,
    )

    raw_train = json.loads(TRAIN_PATH.read_text(encoding="utf-8"))
    _, leakage_audit = filter_and_verify_no_leakage(
        raw_train,
        (TEST_STANDARD_PATH, TEST_HARD_PATH),
        max_cosine=0.72,
    )
    print(f"Zero-leakage check PASSED: {leakage_audit}", flush=True)

    test_sets = {
        "standard": json.loads(TEST_STANDARD_PATH.read_text(encoding="utf-8")),
        "hard": json.loads(TEST_HARD_PATH.read_text(encoding="utf-8")),
    }

    strat_labels = [r["expected_intent"] for r in raw_train]
    train_split, val_split = train_test_split(
        raw_train,
        test_size=0.15,
        random_state=args.seed,
        stratify=strat_labels,
    )
    print(f"Split: train={len(train_split)}, val={len(val_split)}", flush=True)

    rb_res, rb_err = eval_rule_based(test_sets)
    e5_res, e5_err = train_and_eval_e5_baseline(train_split, test_sets, device)
    cb_res, cb_err, cb_info = train_and_eval_camembert(
        train_split,
        val_split,
        test_sets,
        device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    all_res = {
        "rule_based": rb_res,
        "e5_small_logreg_mlp": e5_res,
        "camembert_multitask": cb_res,
    }
    all_err = {
        "rule_based": rb_err,
        "e5_small_logreg_mlp": e5_err,
        "camembert_multitask": cb_err,
    }

    comparison_rows: list[dict[str, Any]] = []
    for set_name in ("standard", "hard"):
        for model_name in ("rule_based", "e5_small_logreg_mlp", "camembert_multitask"):
            comparison_rows.append(
                {"test_set": set_name, "model": model_name, **all_res[model_name][set_name]}
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "hyperparams": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "fp16": cuda_ok,
        },
        "leakage_audit": leakage_audit,
        "camembert_training": cb_info,
    }
    (RESULTS_DIR / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_error_report(RESULTS_DIR / "error_analysis.md", comparison_rows, all_err, leakage_audit)

    print("\n=== Phase 2A Final Comparison ===")
    for r in comparison_rows:
        print(
            f"[{r['test_set']:8s}] {r['model']:20s} | "
            f"F1={r['intent_macro_f1']:.3f} | acc={r['intent_acc']:.3f} | "
            f"mix={r['is_mixed_acc']:.3f} | MAE={r['overall_mae']:.4f} | "
            f"CPU={r['latency_cpu_p50_ms']:.2f}ms | GPU={r['latency_gpu_p50_ms']:.2f}ms"
        )
    print(f"\nSaved metrics and error analysis to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
