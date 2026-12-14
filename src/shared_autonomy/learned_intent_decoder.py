"""Small candidate-conditioned sequence decoder for held-out intent evaluation.

The model deliberately consumes only raw interaction history and raw candidate
coordinates.  It does not contain a geometric observability score, a Bayesian
belief update, a target-direction feature, or an optimizer-derived margin.
"""

from __future__ import annotations

import torch
from torch import nn


class CandidateGRUIntentDecoder(nn.Module):
    """Score a variable-size candidate set from a raw trajectory prefix."""

    def __init__(
        self,
        trajectory_input_dim: int = 6,
        trajectory_hidden_dim: int = 48,
        candidate_hidden_dim: int = 32,
        compatibility_hidden_dim: int = 64,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.trajectory_input_dim = int(trajectory_input_dim)
        self.trajectory_hidden_dim = int(trajectory_hidden_dim)
        self.candidate_hidden_dim = int(candidate_hidden_dim)
        self.compatibility_hidden_dim = int(compatibility_hidden_dim)
        self.dropout = float(dropout)

        self.trajectory_encoder = nn.GRU(
            input_size=self.trajectory_input_dim,
            hidden_size=self.trajectory_hidden_dim,
            batch_first=True,
        )
        self.trajectory_projection = nn.Sequential(
            nn.Linear(self.trajectory_hidden_dim, self.candidate_hidden_dim),
            nn.ReLU(),
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(2, self.candidate_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.candidate_hidden_dim, self.candidate_hidden_dim),
            nn.ReLU(),
        )
        joint_dim = 3 * self.candidate_hidden_dim
        self.compatibility = nn.Sequential(
            nn.Linear(joint_dim, self.compatibility_hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.compatibility_hidden_dim, 1),
        )

    def config(self) -> dict:
        return {
            "trajectory_input_dim": self.trajectory_input_dim,
            "trajectory_hidden_dim": self.trajectory_hidden_dim,
            "candidate_hidden_dim": self.candidate_hidden_dim,
            "compatibility_hidden_dim": self.compatibility_hidden_dim,
            "dropout": self.dropout,
        }

    def forward(
        self,
        trajectory: torch.Tensor,
        candidate_xy: torch.Tensor,
        candidate_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return logits shaped ``[batch, time, candidates]``.

        ``trajectory`` is ``[B,T,F]`` and ``candidate_xy`` is ``[B,M,2]``.
        The same learned scorer is applied to every candidate, so reordering the
        candidate set only reorders the output logits.
        """

        if trajectory.ndim != 3:
            raise ValueError("trajectory must have shape [batch,time,features]")
        if candidate_xy.ndim != 3 or candidate_xy.shape[-1] != 2:
            raise ValueError("candidate_xy must have shape [batch,candidates,2]")
        if trajectory.shape[0] != candidate_xy.shape[0]:
            raise ValueError("trajectory and candidate_xy batch sizes differ")

        encoded_trajectory, _ = self.trajectory_encoder(trajectory)
        trajectory_embedding = self.trajectory_projection(encoded_trajectory)
        candidate_embedding = self.candidate_encoder(candidate_xy)

        batch, time, _ = trajectory_embedding.shape
        candidates = candidate_embedding.shape[1]
        trajectory_expanded = trajectory_embedding.unsqueeze(2).expand(
            batch, time, candidates, self.candidate_hidden_dim)
        candidate_expanded = candidate_embedding.unsqueeze(1).expand(
            batch, time, candidates, self.candidate_hidden_dim)
        joint = torch.cat(
            (
                trajectory_expanded,
                candidate_expanded,
                trajectory_expanded * candidate_expanded,
            ),
            dim=-1,
        )
        logits = self.compatibility(joint).squeeze(-1)
        if candidate_mask is not None:
            if candidate_mask.shape != candidate_xy.shape[:2]:
                raise ValueError("candidate_mask must have shape [batch,candidates]")
            logits = logits.masked_fill(~candidate_mask.bool().unsqueeze(1), -1.0e9)
        return logits

