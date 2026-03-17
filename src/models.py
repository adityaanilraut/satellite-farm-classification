"""
PyTorch model definitions:
    1. GRUClassifier     — GRU on monthly feature sequences
    2. Conv1DClassifier  — 1D temporal CNN on monthly feature sequences
    3. CNNGRUClassifier  — small per-month CNN encoder + GRU (optional)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    CNN_CHANNELS,
    CNN_EMBED_DIM,
    CNN_IMG_SIZE,
    NUM_CLASSES,
    NUM_MONTHS,
    SEQ_DROPOUT,
    SEQ_HIDDEN,
    SEQ_LAYERS,
)


class GRUClassifier(nn.Module):
    """Bidirectional GRU on (batch, seq_len, input_dim) feature sequences."""

    def __init__(self, input_dim: int, hidden_dim: int = SEQ_HIDDEN,
                 num_layers: int = SEQ_LAYERS, dropout: float = SEQ_DROPOUT,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, mask=None):
        # x: (B, T, F), mask: (B, T) — unused here, GRU processes all steps
        out, _ = self.gru(x)       # (B, T, 2*H)
        last = out[:, -1, :]       # use last time step
        return self.fc(self.dropout(last))


class Conv1DClassifier(nn.Module):
    """1D temporal CNN: two Conv1d layers + global average pooling."""

    def __init__(self, input_dim: int, hidden_dim: int = SEQ_HIDDEN,
                 dropout: float = SEQ_DROPOUT, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, mask=None):
        # x: (B, T, F) -> (B, F, T) for Conv1d
        x = x.transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.mean(dim=-1)  # global avg pool over time
        return self.fc(self.dropout(x))


class CNNGRUClassifier(nn.Module):
    """
    Small per-month CNN encoder + GRU classifier.

    Input: (B, T, C, H, W) — T monthly images, each C×H×W.
    The CNN is shared across months; its output is fed as a sequence to a GRU.
    """

    def __init__(self, img_size: int = CNN_IMG_SIZE,
                 hidden_dim: int = SEQ_HIDDEN, dropout: float = SEQ_DROPOUT,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        c1, c2 = CNN_CHANNELS  # [16, 32]
        self.cnn = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),  # -> c2 * 4 * 4 = 512
        )
        cnn_out = c2 * 4 * 4

        self.gru = nn.GRU(
            cnn_out, hidden_dim, num_layers=1,
            batch_first=True, bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, mask=None):
        # x: (B, T, C, H, W)
        B, T = x.shape[:2]
        # Flatten batch and time, pass through shared CNN
        x_flat = x.view(B * T, *x.shape[2:])   # (B*T, C, H, W)
        embeddings = self.cnn(x_flat)            # (B*T, cnn_out)
        embeddings = embeddings.view(B, T, -1)   # (B, T, cnn_out)

        out, _ = self.gru(embeddings)            # (B, T, 2*H)
        last = out[:, -1, :]
        return self.fc(self.dropout(last))
