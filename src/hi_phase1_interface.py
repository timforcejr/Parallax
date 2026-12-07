"""Versioned Hindi occurrence encoder and frozen-bank exchange format.

Vectors are L2-normalized, 768-wide contextual word spans. A bank record is
one mined occurrence, never a deduplicated lexical type or bilingual label.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import RobertaConfig, RobertaForMaskedLM

INTERFACE = "hi_phase1_bank_v1"
WIDTH = 768


@dataclass(frozen=True)
class OccurrenceKey:
    occurrence_id: str
    pair_id: str
    family_id: str
    verse: str
    split: str
    hi_start: int
    hi_end: int
    en_start: int
    en_end: int


def student_config(vocab_size: int, *, layers: int = 12, heads: int = 12,
                   intermediate: int = 3072, max_positions: int = 514) -> RobertaConfig:
    """Construct a newly initialized Hindi MLM backbone; no pretrained load path."""
    return RobertaConfig(vocab_size=vocab_size, hidden_size=WIDTH,
                         num_hidden_layers=layers, num_attention_heads=heads,
                         intermediate_size=intermediate, max_position_embeddings=max_positions,
                         type_vocab_size=1, pad_token_id=1, bos_token_id=0, eos_token_id=2)


def new_student(config: RobertaConfig) -> RobertaForMaskedLM:
    if config.hidden_size != WIDTH:
        raise ValueError("Hindi student output must be 768")
    return RobertaForMaskedLM(config)


def pool_word(hidden: torch.Tensor, offsets: torch.Tensor,
              spans: torch.Tensor) -> torch.Tensor:
    """Mean overlapping subwords for each batch row's [start,end) character span."""
    if hidden.ndim != 3 or hidden.shape[-1] != WIDTH or offsets.shape != hidden.shape[:2] + (2,):
        raise ValueError("Invalid hidden/offset shape")
    if spans.shape != (hidden.shape[0], 2):
        raise ValueError("Invalid span shape")
    overlap = (offsets[:, :, 0] < spans[:, None, 1]) & (offsets[:, :, 1] > spans[:, None, 0])
    overlap &= offsets[:, :, 1] > offsets[:, :, 0]
    if not overlap.any(dim=1).all():
        raise ValueError("Word span has no subword; truncation or tokenizer mismatch")
    pooled = (hidden * overlap.unsqueeze(-1)).sum(1) / overlap.sum(1, keepdim=True)
    return F.normalize(pooled, dim=-1)


def encode_student(model: RobertaForMaskedLM, input_ids: torch.Tensor,
                   attention_mask: torch.Tensor, offsets: torch.Tensor,
                   spans: torch.Tensor) -> torch.Tensor:
    hidden = model.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    return pool_word(hidden, offsets, spans)


def bank_record(key: OccurrenceKey, hindi: torch.Tensor, english: torch.Tensor,
                *, checkpoint_sha256: str, tokenizer_sha256: str,
                teacher_sha256: str, anchor_sha256: str) -> dict:
    if hindi.shape != (WIDTH,) or english.shape != (WIDTH,):
        raise ValueError("Bank vectors must be 768-dimensional")
    h, e = F.normalize(hindi.detach().float(), dim=0), F.normalize(english.detach().float(), dim=0)
    if not torch.isfinite(h).all() or not torch.isfinite(e).all():
        raise ValueError("Nonfinite bank vector")
    return {"interface": INTERFACE, "key": vars(key), "hindi": h.cpu(), "english": e.cpu(),
            "checkpoint_sha256": checkpoint_sha256, "tokenizer_sha256": tokenizer_sha256,
            "teacher_sha256": teacher_sha256, "anchor_sha256": anchor_sha256}
