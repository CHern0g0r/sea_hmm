import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .config import ModelConfig


def _phase(length: int, width: int) -> Tensor:
    frequencies = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
    return torch.arange(length)[:, None] * frequencies


class _RotaryLayer(nn.Module):
    def __init__(self, config: ModelConfig, max_length: int):
        super().__init__()
        self.heads = config.heads
        self.head_width = config.width // config.heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.output = nn.Linear(config.width, config.width)
        self.feedforward = nn.Sequential(nn.Linear(config.width, config.feedforward), nn.ReLU(),
                                         nn.Dropout(config.dropout), nn.Linear(config.feedforward, config.width))
        self.attention_norm = nn.LayerNorm(config.width)
        self.feedforward_norm = nn.LayerNorm(config.width)
        self.residual_dropout = nn.Dropout(config.dropout)
        phase = _phase(max_length, self.head_width)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def _rotate(self, value: Tensor) -> Tensor:
        cos = self.cos[:value.shape[-2]].to(value.dtype)
        sin = self.sin[:value.shape[-2]].to(value.dtype)
        even, odd = value[..., ::2], value[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, values: Tensor, mask: Tensor) -> Tensor:
        batch, width, _ = values.shape
        q, k, v = self.qkv(values).reshape(batch, width, 3, self.heads, self.head_width).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(
            self._rotate(q), self._rotate(k), v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        ).transpose(1, 2).reshape_as(values)
        values = self.attention_norm(values + self.residual_dropout(self.output(attended)))
        return self.feedforward_norm(values + self.residual_dropout(self.feedforward(values)))


class SequenceClassifier(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        *,
        num_symbols: int | None,
        num_targets: int,
        max_length: int,
        anchored: bool,
        feature_shape: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_symbols, config.width) if num_symbols is not None else None
        self.continuous = None
        self.anchored = anchored
        self.bidirectional = config.bidirectional
        self.causal = config.causal
        self.position_kind = config.position
        input_width = config.width if self.embedding is not None else (feature_shape[0] if feature_shape else 1)
        if self.embedding is None and config.normalize_continuous:
            self.continuous = nn.Sequential(nn.Linear(input_width, config.width), nn.LayerNorm(config.width))
            input_width = config.width
        input_width += int(anchored)
        self.transformer = config.type == "transformer"
        if self.transformer:
            self.input_projection = nn.Linear(input_width, config.width)
            if config.position == "learned":
                self.position = nn.Embedding(max_length, config.width)
            elif config.position == "sinusoidal":
                phase = _phase(max_length, config.width)
                encoding = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :config.width]
                self.register_buffer("sinusoidal", encoding, persistent=False)
            if config.position == "rope":
                self.encoder = nn.ModuleList(_RotaryLayer(config, max_length) for _ in range(config.layers))
            else:
                self.encoder = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(
                        config.width, config.heads, config.feedforward, config.dropout, batch_first=True
                    ),
                    config.layers,
                    enable_nested_tensor=False,
                )
        else:
            self.encoder = nn.LSTM(
                input_width, config.width, config.layers, batch_first=True, bidirectional=config.bidirectional,
                dropout=config.dropout if config.layers > 1 else 0
            )
        summary_width = config.width * (2 if config.bidirectional else 1)
        self.output = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(summary_width, num_targets))

    def _features(self, values: Tensor) -> Tensor:
        if self.embedding is not None:
            return self.embedding(values)
        values = values.to(dtype=self.output[-1].weight.dtype)
        if values.ndim == 2:
            values = values.unsqueeze(-1)
        return values if self.continuous is None else self.continuous(values)

    def forward(self, observations: Tensor, lengths: Tensor, anchors: Tensor | None = None) -> Tensor:
        positions = torch.arange(observations.shape[1], device=observations.device)
        lengths_device = lengths.to(observations.device)
        padding = positions >= lengths_device[:, None]
        values = observations.masked_fill(padding.unsqueeze(-1) if observations.ndim == 3 else padding, 0)
        features = self._features(values)
        if self.anchored:
            if anchors is None:
                raise ValueError("anchored classifiers require anchor positions")
            anchors = anchors.to(observations.device)
            marker = positions == anchors[:, None]
            features = torch.cat((features, marker.to(features.dtype).unsqueeze(-1)), dim=-1)

        if self.transformer:
            projected = self.input_projection(features)
            causal = positions[None, :] > positions[:, None] if self.causal else None
            if self.position_kind == "rope":
                allowed = ~padding[:, None, None, :]
                if causal is not None:
                    allowed = allowed & ~causal
                encoded = projected
                for layer in self.encoder:
                    encoded = layer(encoded, allowed)
            else:
                if self.position_kind == "learned":
                    projected = projected + self.position(positions)
                else:
                    projected = projected + self.sinusoidal[:len(positions)].to(projected.dtype)
                encoded = self.encoder(projected, mask=causal, src_key_padding_mask=padding)
            summary = encoded.masked_fill(padding.unsqueeze(-1), 0).sum(dim=1) / lengths_device[:, None]
        else:
            packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
            encoded, (hidden, _) = self.encoder(packed)
            if self.bidirectional:
                encoded, _ = pad_packed_sequence(encoded, batch_first=True)
                summary = encoded[torch.arange(len(lengths), device=encoded.device), anchors.minimum(lengths_device - 1)]
            else:
                summary = hidden[-1]
        return self.output(summary)

    def cached_rollouts(self, prefixes: Tensor, suffixes: Tensor) -> Tensor:
        """Score fixed-length suffixes after computing each static LSTM prefix state once."""
        if self.transformer or self.anchored or self.bidirectional:
            raise ValueError("prefix caching requires a unidirectional static LSTM")
        _, state = self.encoder(self._features(prefixes))
        count = suffixes.shape[1]
        state = tuple(value.repeat_interleave(count, dim=1) for value in state)
        _, (hidden, _) = self.encoder(self._features(suffixes.flatten(0, 1)), state)
        return self.output(hidden[-1]).unflatten(0, (len(prefixes), count))
