"""Torch inference backend for real-time goal-conditioned Q evaluation."""

from pathlib import Path
from time import perf_counter

import numpy as np


class LearnedQBackendError(RuntimeError):
    """Raised when learned-Q inference cannot be used safely."""


class LearnedQBackend:
    def __init__(self, checkpoint_path, device="cpu", ood_zmax=12.0):
        import torch

        from .model import GoalConditionedQNetwork

        self.torch = torch
        self.device = torch.device(str(device))
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if not self.checkpoint_path.is_file():
            raise LearnedQBackendError(
                "checkpoint_not_found:{}".format(self.checkpoint_path)
            )

        try:
            checkpoint = torch.load(
                str(self.checkpoint_path),
                map_location=self.device,
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(
                str(self.checkpoint_path), map_location=self.device
            )
        self.model = GoalConditionedQNetwork(
            int(checkpoint["state_dim"]),
            int(checkpoint.get("action_dim", 3)),
            tuple(checkpoint.get("hidden_dims", (256, 256, 128))),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.state_dim = int(checkpoint["state_dim"])
        self.state_mean = np.asarray(checkpoint["state_mean"], dtype=np.float32)
        self.state_std = np.asarray(checkpoint["state_std"], dtype=np.float32)
        self.max_action_m = float(checkpoint["max_action_m"])
        self.state_schema = dict(checkpoint["state_schema"])
        metadata = dict(checkpoint.get("dataset_metadata") or {})
        self.object_names = [str(name) for name in metadata.get("object_names", [])]
        mask_start, mask_end = self.state_schema["object_mask"]
        self.max_objects = int(metadata.get("max_objects", mask_end - mask_start))
        self.ood_zmax = max(0.0, float(ood_zmax))
        self.training_step = int(checkpoint.get("training_step", 0))
        self.validation_loss = float(
            checkpoint.get("best_validation_bellman_huber_loss", float("nan"))
        )

        if self.state_mean.shape != (self.state_dim,):
            raise LearnedQBackendError("invalid_state_mean_shape")
        if self.state_std.shape != (self.state_dim,):
            raise LearnedQBackendError("invalid_state_std_shape")
        if not np.all(np.isfinite(self.state_mean)) or not np.all(
            np.isfinite(self.state_std)
        ):
            raise LearnedQBackendError("nonfinite_checkpoint_normalization")
        if np.any(self.state_std <= 0.0) or self.max_action_m <= 0.0:
            raise LearnedQBackendError("invalid_checkpoint_scale")

    def evaluate(self, raw_states, actions):
        """Return a goal-by-action Q-cost matrix and inference diagnostics."""
        states = np.asarray(raw_states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != self.state_dim:
            raise LearnedQBackendError(
                "state_shape:{} expected=(*,{})".format(states.shape, self.state_dim)
            )
        if actions.ndim != 2 or actions.shape[1] != 3 or not len(actions):
            raise LearnedQBackendError("action_shape:{}".format(actions.shape))
        if not np.all(np.isfinite(states)) or not np.all(np.isfinite(actions)):
            raise LearnedQBackendError("nonfinite_input")

        normalized = (states - self.state_mean[None, :]) / self.state_std[None, :]
        max_abs_z = float(np.max(np.abs(normalized))) if normalized.size else 0.0
        if self.ood_zmax > 0.0 and max_abs_z > self.ood_zmax:
            flat_index = int(np.argmax(np.abs(normalized)))
            goal_index, state_index = np.unravel_index(
                flat_index, normalized.shape
            )
            feature_name = "unknown"
            for name, bounds in self.state_schema.items():
                if int(bounds[0]) <= state_index < int(bounds[1]):
                    feature_name = "{}[{}]".format(
                        name, state_index - int(bounds[0])
                    )
                    break
            raise LearnedQBackendError(
                "state_ood_zmax:{:.3f}>{:.3f} goal={} feature={}".format(
                    max_abs_z, self.ood_zmax, goal_index, feature_name
                )
            )

        goal_count = states.shape[0]
        action_count = actions.shape[0]
        expanded_states = np.repeat(normalized[:, None, :], action_count, axis=1)
        expanded_actions = np.repeat(actions[None, :, :], goal_count, axis=0)

        start = perf_counter()
        with self.torch.no_grad():
            state_tensor = self.torch.as_tensor(
                expanded_states.reshape(goal_count * action_count, self.state_dim),
                dtype=self.torch.float32,
                device=self.device,
            )
            action_tensor = self.torch.as_tensor(
                expanded_actions.reshape(goal_count * action_count, 3)
                / self.max_action_m,
                dtype=self.torch.float32,
                device=self.device,
            )
            values = self.model(state_tensor, action_tensor).reshape(
                goal_count, action_count
            )
            values = values.detach().cpu().numpy().astype(np.float64)
        latency_ms = (perf_counter() - start) * 1000.0

        if not np.all(np.isfinite(values)):
            raise LearnedQBackendError("nonfinite_q_output")
        return values, {
            "inference_latency_ms": float(latency_ms),
            "normalized_state_max_abs": max_abs_z,
            "goal_count": int(goal_count),
            "action_count": int(action_count),
        }
