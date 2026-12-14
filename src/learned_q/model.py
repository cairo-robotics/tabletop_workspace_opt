"""Feature schema and neural model for goal-conditioned Q costs."""

import numpy as np
import torch
from torch import nn


STATE_KEYS = (
    "ee_position",
    "ee_velocity",
    "joint_position",
    "goal_position",
    "goal_relative",
    "objects_relative",
    "object_mask",
)


def flatten_observation(observation):
    return np.concatenate(
        [np.asarray(observation[key], dtype=np.float32).reshape(-1) for key in STATE_KEYS]
    ).astype(np.float32)


def state_schema(max_objects):
    sizes = {
        "ee_position": 3,
        "ee_velocity": 3,
        "joint_position": 7,
        "goal_position": 3,
        "goal_relative": 3,
        "objects_relative": int(max_objects) * 4,
        "object_mask": int(max_objects),
    }
    offset = 0
    schema = {}
    for key in STATE_KEYS:
        schema[key] = [offset, offset + sizes[key]]
        offset += sizes[key]
    return schema


class GoalConditionedQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim=3, hidden_dims=(256, 256, 128)):
        super().__init__()
        dimensions = [int(state_dim) + int(action_dim)] + [int(v) for v in hidden_dims] + [1]
        layers = []
        for input_dim, output_dim in zip(dimensions[:-2], dimensions[1:-1]):
            layers.extend((nn.Linear(input_dim, output_dim), nn.ReLU()))
        layers.append(nn.Linear(dimensions[-2], dimensions[-1]))
        self.network = nn.Sequential(*layers)

    def forward(self, state, action):
        return self.network(torch.cat((state, action), dim=-1)).squeeze(-1)


def candidate_actions(
    states,
    schema,
    max_action_m,
    direction_count=8,
    include_zero=True,
):
    """Build the finite QMDP-style action set for a batch of raw states."""
    states = np.asarray(states, dtype=np.float32)
    batch_size = states.shape[0]
    actions = []
    if include_zero:
        actions.append(np.zeros((batch_size, 3), dtype=np.float32))
    for index in range(int(direction_count)):
        angle = 2.0 * np.pi * float(index) / float(direction_count)
        action = np.zeros((batch_size, 3), dtype=np.float32)
        action[:, 0] = np.cos(angle) * max_action_m
        action[:, 1] = np.sin(angle) * max_action_m
        actions.append(action)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            action = np.zeros((batch_size, 3), dtype=np.float32)
            action[:, axis] = sign * max_action_m
            actions.append(action)

    start, end = schema["goal_relative"]
    direction = states[:, start:end].copy()
    norm = np.linalg.norm(direction, axis=1, keepdims=True)
    direction = direction / np.maximum(norm, 1e-8)
    actions.append(direction.astype(np.float32) * float(max_action_m))

    planar = direction.copy()
    planar[:, 2] = 0.0
    planar_norm = np.linalg.norm(planar, axis=1, keepdims=True)
    planar = planar / np.maximum(planar_norm, 1e-8)
    actions.append(planar.astype(np.float32) * float(max_action_m))
    return np.stack(actions, axis=1)
