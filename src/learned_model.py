"""Multi-task CamemBERT model for joint intent classification and score regression (Phase 2A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.schemas import Intent

INTENT_LABELS: tuple[str, ...] = tuple(intent.value for intent in Intent)
INTENT_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(INTENT_LABELS)}
SCORE_NAMES: tuple[str, ...] = (
    "empathy_score",
    "directivity_score",
    "urgency_score",
    "ambiguity",
)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve PyTorch device with safe CPU fallback when CUDA is unavailable."""
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class CamemBERTMultiTaskModel(nn.Module):
    """Transformer encoder with joint intent, 4-score regression, and mixed-cue heads."""

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int,
        num_intents: int = len(INTENT_LABELS),
        num_scores: int = len(SCORE_NAMES),
        dropout_p: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout_p)
        self.intent_head = nn.Linear(hidden_size, num_intents)
        self.score_head = nn.Linear(hidden_size, num_scores)
        self.mixed_head = nn.Linear(hidden_size, 1)

    @classmethod
    def from_pretrained_backbone(
        cls,
        backbone_name: str = "camembert-base",
        dropout_p: float = 0.2,
    ) -> CamemBERTMultiTaskModel:
        """Instantiate model initialized from a Hugging Face pretrained encoder."""
        config = AutoConfig.from_pretrained(backbone_name)
        encoder = AutoModel.from_pretrained(backbone_name, config=config)
        return cls(encoder=encoder, hidden_size=config.hidden_size, dropout_p=dropout_p)

    def _mean_pool(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
        summed = (last_hidden_state * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(intent_logits, scores_0_1, mixed_logit)``."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._mean_pool(outputs.last_hidden_state, attention_mask)
        features = self.dropout(pooled)
        intent_logits = self.intent_head(features)
        scores = torch.sigmoid(self.score_head(features))
        mixed_logit = self.mixed_head(features).squeeze(-1)
        return intent_logits, scores, mixed_logit


def save_multitask_checkpoint(
    model: CamemBERTMultiTaskModel,
    tokenizer: Any,
    output_dir: Path,
    backbone_name: str,
    max_length: int = 96,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Save encoder config, tokenizer, metadata, and PyTorch state_dict."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.config.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    torch.save(model.state_dict(), output_dir / "weights.pt")

    meta: dict[str, Any] = {
        "backbone_name": backbone_name,
        "intent_labels": list(INTENT_LABELS),
        "score_names": list(SCORE_NAMES),
        "max_length": max_length,
        "hidden_size": int(model.encoder.config.hidden_size),
    }
    if extra_meta:
        meta.update(extra_meta)
    (output_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_multitask_checkpoint(
    model_dir: Path,
    device: str = "auto",
) -> tuple[CamemBERTMultiTaskModel, Any, dict[str, Any], torch.device]:
    """Load saved multi-task model and tokenizer without re-downloading weights."""
    resolved = resolve_device(device)
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    config = AutoConfig.from_pretrained(str(model_dir))
    encoder = AutoModel.from_config(config)
    model = CamemBERTMultiTaskModel(
        encoder=encoder,
        hidden_size=int(meta["hidden_size"]),
        num_intents=len(meta["intent_labels"]),
        num_scores=len(meta["score_names"]),
    )
    state_dict = torch.load(model_dir / "weights.pt", map_location=resolved, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(resolved)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    return model, tokenizer, meta, resolved
