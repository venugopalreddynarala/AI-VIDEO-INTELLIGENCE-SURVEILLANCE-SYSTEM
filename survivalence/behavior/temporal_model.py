"""
Temporal Behavior Model using Transformer/LSTM/GRU.

Design Decision:
    The behavior model operates on sequences of per-track feature vectors
    (pose descriptors + trajectory features + contextual features) and
    outputs a probability distribution over behavior classes.

    We support three architectures:
    - Transformer: Best accuracy, uses self-attention over the temporal
      window. Preferred for GPU inference.
    - LSTM: Good accuracy with lower memory, bidirectional by default.
    - GRU: Fastest training, suitable for edge deployment.

    The model is designed to be pre-trained on action recognition datasets
    and fine-tuned on surveillance behavior data. It can also be used as
    a feature extractor where the rule-based detectors use its intermediate
    representations.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

from survivalence.core.config import BehaviorConfig
from survivalence.core.logging import get_logger

logger = get_logger(__name__)

# Guard: nn.Module subclasses require torch
_Module = nn.Module if nn is not None else object


class PositionalEncoding(_Module):
    """Sinusoidal positional encoding for transformer input."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerBehaviorModel(_Module):
    """Transformer-based temporal behavior classifier.

    Input: (batch, seq_len, feature_dim) feature sequences
    Output: (batch, num_classes) behavior probabilities
    """

    def __init__(
        self,
        feature_dim: int = 128,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.3,
        seq_len: int = 30,
    ):
        super().__init__()
        self.input_proj = nn.Linear(feature_dim, hidden_dim)
        self.pos_enc = PositionalEncoding(hidden_dim, max_len=seq_len, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.transformer(x, src_key_padding_mask=mask)
        # Global average pooling over time
        if mask is not None:
            # Zero out padded positions
            x = x * (~mask).unsqueeze(-1).float()
            x = x.sum(dim=1) / (~mask).sum(dim=1, keepdim=True).float()
        else:
            x = x.mean(dim=1)
        return self.classifier(x)


class LSTMBehaviorModel(_Module):
    """Bidirectional LSTM temporal behavior classifier."""

    def __init__(
        self,
        feature_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        output, (hn, cn) = self.lstm(x)
        # Use last hidden state from both directions
        last_hidden = torch.cat([hn[-2], hn[-1]], dim=1)
        return self.classifier(last_hidden)


class GRUBehaviorModel(_Module):
    """GRU temporal behavior classifier (lightweight)."""

    def __init__(
        self,
        feature_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        output, hn = self.gru(x)
        last_hidden = torch.cat([hn[-2], hn[-1]], dim=1)
        return self.classifier(last_hidden)


# ---------------------------------------------------------------------------
# Unified wrapper
# ---------------------------------------------------------------------------

class TemporalBehaviorModel:
    """Unified interface for temporal behavior models.

    Handles model selection, loading, and inference with automatic
    device management and feature normalization.
    """

    MODEL_MAP = {
        "transformer": TransformerBehaviorModel,
        "lstm": LSTMBehaviorModel,
        "gru": GRUBehaviorModel,
    }

    EVENT_CLASSES = [
        "abandoned_object",
        "loitering",
        "sudden_running",
        "aggression",
        "restricted_zone",
    ]

    def __init__(self, config: BehaviorConfig, device: str = "cpu") -> None:
        self.config = config
        self.device = device
        self.model = None
        self.num_classes = len(self.EVENT_CLASSES)

    def build(self) -> None:
        """Build model architecture (creates untrained model)."""
        if torch is None:
            logger.warning("PyTorch not installed, temporal model unavailable")
            return
        model_type = self.config.model_type.lower()
        model_cls = self.MODEL_MAP.get(model_type)
        if model_cls is None:
            raise ValueError(f"Unknown model type: {model_type}")

        kwargs = {
            "feature_dim": self.config.feature_dim,
            "hidden_dim": self.config.hidden_dim,
            "num_layers": self.config.num_layers,
            "num_classes": self.num_classes,
            "dropout": self.config.dropout,
        }

        if model_type == "transformer":
            kwargs["num_heads"] = self.config.num_heads
            kwargs["seq_len"] = self.config.sequence_length

        self.model = model_cls(**kwargs).to(self.device)
        self.model.eval()

        param_count = sum(p.numel() for p in self.model.parameters())
        logger.info("Behavior model built",
                    type=model_type, params=param_count, device=self.device)

    def load_weights(self, path: Optional[str] = None) -> bool:
        """Load pre-trained weights if available."""
        if torch is None or self.model is None:
            return False
        path = path or self.config.model_path
        try:
            state_dict = torch.load(path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            logger.info("Loaded behavior model weights", path=path)
            return True
        except FileNotFoundError:
            logger.warning("No pre-trained weights found, using random init", path=path)
            return False
        except Exception as e:
            logger.error("Failed to load weights", error=str(e))
            return False

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict behavior probabilities from feature sequence.

        Args:
            features: Shape (seq_len, feature_dim) or (batch, seq_len, feature_dim)

        Returns:
            Probability array of shape (num_classes,) or (batch, num_classes)
        """
        if torch is None or self.model is None:
            raise RuntimeError("Model not built. Call build() first.")

        if features.ndim == 2:
            features = features[np.newaxis, ...]  # Add batch dim

        # Pad/truncate to expected sequence length
        seq_len = self.config.sequence_length
        if features.shape[1] < seq_len:
            pad = np.zeros(
                (features.shape[0], seq_len - features.shape[1], features.shape[2]),
                dtype=np.float32,
            )
            features = np.concatenate([features, pad], axis=1)
        elif features.shape[1] > seq_len:
            features = features[:, -seq_len:]

        with torch.no_grad():
            x = torch.from_numpy(features).float().to(self.device)
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        if probs.shape[0] == 1:
            return probs[0]
        return probs

    def save_weights(self, path: str) -> None:
        """Save model weights."""
        if torch is not None and self.model is not None:
            torch.save(self.model.state_dict(), path)
            logger.info("Saved behavior model weights", path=path)
