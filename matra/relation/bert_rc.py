"""BERT relation classifier used by MatSciBERT relation_classification_inference.py.

The encoder is MatSciBERT. [E1] and [E2] marker states are concatenated and
passed through a linear layer over the 16 synthesis-relation labels.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


class BERT_RC(nn.Module):
    def __init__(self, config, tokenizer_size: int):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_config(copy.copy(config))
        self.encoder.resize_token_embeddings(tokenizer_size)
        self.dropout = nn.Dropout(0.1)
        self.linear = nn.Linear(2 * config.hidden_size, config.num_labels)

    def forward(self, input_ids, attention_mask, entity_markers):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0]
        rows = torch.arange(hidden.size(0), device=hidden.device)
        outs = torch.cat(
            [hidden[rows, entity_markers[:, 0]], hidden[rows, entity_markers[:, 1]]],
            dim=1,
        )
        return self.linear(self.dropout(outs))
