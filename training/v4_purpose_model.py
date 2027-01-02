"""PLM V4 purpose model: the same bidirectional GRU architecture as weiqi-evolution."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

INPUT_FEATURE_COUNT = 191
PURPOSE_ROLE_NAMES = ("primary", "supporting", "incidental")


class GoPurposeUnderstandingV4(nn.Module):
    """Predict teacher-reviewed concept roles from exact V4 rule-fact sequences."""

    def __init__(self, concept_count: int, hidden: int = 32, dropout: float = 0.25) -> None:
        super().__init__()
        if concept_count < 1:
            raise ValueError("concept_count must be positive")
        self.concept_count = concept_count
        self.encoder = nn.GRU(
            input_size=INPUT_FEATURE_COUNT,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(hidden * 2, 1, bias=False)
        self.norm = nn.LayerNorm(hidden * 4)
        self.dropout = nn.Dropout(dropout)
        self.role_head = nn.Linear(hidden * 4, concept_count * len(PURPOSE_ROLE_NAMES))
        self.primary_head = nn.Linear(hidden * 4, concept_count)
        self.variation_outcome_head = nn.Linear(hidden * 4, 2)

    def forward(self, sequences, lengths):
        packed = pack_padded_sequence(
            sequences, lengths.detach().cpu(), batch_first=True,
            enforce_sorted=False,
        )
        packed_output, hidden = self.encoder(packed)
        encoded, _ = torch.nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True, total_length=sequences.size(1),
        )
        positions = torch.arange(encoded.size(1), device=encoded.device).unsqueeze(0)
        padding_mask = positions >= lengths.to(encoded.device).unsqueeze(1)
        scores = self.attention(encoded).squeeze(-1).masked_fill(padding_mask, -1.0e4)
        weights = torch.softmax(scores, dim=1)
        attended = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        final_state = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        pooled = self.dropout(self.norm(torch.cat((final_state, attended), dim=-1)))
        return {
            "concept_roles": self.role_head(pooled).view(-1, self.concept_count, len(PURPOSE_ROLE_NAMES)),
            "primary_concept": self.primary_head(pooled),
            "variation_outcome": self.variation_outcome_head(pooled),
        }


class ExportablePurposeModel(nn.Module):
    """ONNX wrapper for a single unpadded sequence."""

    def __init__(
        self, model: GoPurposeUnderstandingV4,
        supported_role_mask: torch.Tensor | None = None,
        primary_supported_mask: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("supported_role_mask", supported_role_mask)
        self.register_buffer("primary_supported_mask", primary_supported_mask)

    def forward(self, sequences):
        encoded, hidden = self.model.encoder(sequences)
        weights = torch.softmax(self.model.attention(encoded).squeeze(-1), dim=1)
        attended = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        final_state = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        pooled = self.model.dropout(self.model.norm(torch.cat((final_state, attended), dim=-1)))
        roles = self.model.role_head(pooled).view(-1, self.model.concept_count, len(PURPOSE_ROLE_NAMES))
        primary = self.model.primary_head(pooled)
        if self.supported_role_mask is not None:
            roles = roles.masked_fill(~self.supported_role_mask, -1.0e4)
        if self.primary_supported_mask is not None:
            primary = primary.masked_fill(~self.primary_supported_mask, -1.0e4)
        return roles, primary, self.model.variation_outcome_head(pooled)
