import math

import torch
import torch.nn as nn

from ..history import StepLogger


class _IncrementalTransformerBlock(nn.Module):
    """One pre-norm causal block evaluated for only the current token."""

    def __init__(self, hidden_size, num_heads, feedforward_dim, dropout):
        super().__init__()
        self.norm_attn = nn.LayerNorm(hidden_size)
        self.attention = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ff = nn.LayerNorm(hidden_size)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_size, feedforward_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, current, cached_inputs):
        # Query length is one. Keys/values contain detached past tokens followed
        # by the current token, so no future position exists to attend to.
        kv_inputs = (
            current
            if cached_inputs is None or cached_inputs.shape[1] == 0
            else torch.cat((cached_inputs, current), dim=1)
        )
        query = self.norm_attn(current)
        keys_values = self.norm_attn(kv_inputs)
        attended, _ = self.attention(
            query,
            keys_values,
            keys_values,
            need_weights=False,
        )
        current = current + attended
        current = current + self.feedforward(self.norm_ff(current))
        return current


class PatientEncoder(nn.Module):
    """Recurrent history summary h_t = RNN(x_<=t, s_<=t).

    Input is the observation plus the raw binary shock indicator s_t. Reward and action are
    deliberately NOT fed: the latent cause is about the shock contingency, and reward is a
    deterministic function of shock and action, so the raw 0/1 shock is the right signal."""

    def __init__(
        self,
        x_dim,
        s_dim,
        hidden_size,
        num_layers,
        dropout,
        encoder_type="lstm",
        transformer_num_layers=1,
        transformer_num_heads=4,
        transformer_feedforward_dim=512,
        transformer_cache_size=64,
    ):
        super().__init__()
        input_size = x_dim + s_dim
        self.encoder_type = encoder_type
        self.hidden_size = hidden_size
        self.transformer_cache_size = transformer_cache_size
        if encoder_type == "lstm":
            # Keep the historical attributes and construction order unchanged;
            # the default state_dict and initialization stream remain identical.
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout,
            )
        elif encoder_type == "transformer":
            self.input_projection = nn.Linear(input_size, hidden_size)
            self.transformer_blocks = nn.ModuleList(
                _IncrementalTransformerBlock(
                    hidden_size,
                    transformer_num_heads,
                    transformer_feedforward_dim,
                    dropout,
                )
                for _ in range(transformer_num_layers)
            )
        else:
            raise ValueError(f"unknown encoder_type {encoder_type!r}")
        self.proj = nn.Linear(hidden_size, hidden_size)

    def _position(self, position, device, dtype):
        indices = torch.arange(0, self.hidden_size, 2, device=device, dtype=dtype)
        rates = torch.exp(-math.log(10000.0) * indices / self.hidden_size)
        angles = position * rates
        encoding = torch.zeros(self.hidden_size, device=device, dtype=dtype)
        encoding[0::2] = torch.sin(angles)
        if self.hidden_size > 1:
            encoding[1::2] = torch.cos(angles[: encoding[1::2].shape[0]])
        return encoding.view(1, 1, self.hidden_size)

    def detach_state(self, state):
        if state is None:
            return None
        if self.encoder_type == "lstm":
            return tuple(item.detach() for item in state)
        return {
            "cache": tuple(item.detach() for item in state["cache"]),
            "position": int(state["position"]),
        }

    def forward(self, x, s, state=None):
        seq_input = torch.cat((x, s), dim=-1)
        if self.encoder_type == "lstm":
            seq_out, state_out = self.lstm(seq_input, state)
            h_t = self.proj(seq_out[:, -1, :])

            log = StepLogger.instance()
            log.add(
                enc_x_norm=float(x.detach().norm().item()),
                enc_s_norm=float(s.detach().norm().item()),
                enc_seq_out_norm=float(seq_out.detach().norm().item()),
                enc_h_norm=float(h_t.detach().norm().item()),
                enc_lstm_h_norm=float(state_out[0].detach().norm().item()),
                enc_lstm_c_norm=float(state_out[1].detach().norm().item()),
            )
            return h_t, state_out

        if seq_input.shape[1] != 1:
            raise ValueError("online Transformer expects exactly one current token")
        position = 0 if state is None else int(state["position"])
        old_cache = (
            tuple(None for _ in self.transformer_blocks)
            if state is None
            else tuple(item.detach() for item in state["cache"])
        )
        current = self.input_projection(seq_input)
        current = current + self._position(position, current.device, current.dtype)
        new_cache = []
        for index, block in enumerate(self.transformer_blocks):
            layer_input = current
            cached = old_cache[index]
            combined = (
                layer_input
                if cached is None
                else torch.cat((cached, layer_input), dim=1)
            )
            new_cache.append(
                combined[:, -self.transformer_cache_size :, :].detach()
            )
            current = block(layer_input, cached)
        h_t = self.proj(current[:, -1, :])
        state_out = {"cache": tuple(new_cache), "position": position + 1}

        log = StepLogger.instance()
        log.add(
            enc_x_norm=float(x.detach().norm().item()),
            enc_s_norm=float(s.detach().norm().item()),
            enc_seq_out_norm=float(current.detach().norm().item()),
            enc_h_norm=float(h_t.detach().norm().item()),
            enc_transformer_cache_length=int(new_cache[0].shape[1]),
            enc_transformer_position=position,
            enc_transformer_cache_norm=float(
                sum(item.norm().item() for item in new_cache)
            ),
        )
        return h_t, state_out
