#!/usr/bin/env python3
"""Train a goal-conditioned cost Q function with offline fitted Q iteration."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional


def _package_root():
    return Path(__file__).resolve().parents[1]


def _metadata(dataset):
    value = dataset["metadata_json"]
    return json.loads(str(value.item() if value.shape == () else value.reshape(-1)[0]))


def _evaluate(model, target_model, arrays, indices, normalizer, metadata, device, gamma):
    if not len(indices):
        return {}
    states = arrays["states"][indices]
    actions = arrays["actions"][indices]
    next_states = arrays["next_states"][indices]
    costs = arrays["costs"][indices]
    dones = arrays["dones"][indices]
    state_mean, state_std = normalizer
    max_action = float(metadata["max_action_m"])
    schema = metadata["state_schema"]
    from learned_q.model import candidate_actions

    model.eval()
    losses = []
    direct_goal_selected = []
    batch_size = 1024
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            stop = min(start + batch_size, len(indices))
            raw_state = states[start:stop]
            raw_next = next_states[start:stop]
            candidates = candidate_actions(raw_next, schema, max_action)
            state_tensor = torch.as_tensor(
                (raw_state - state_mean) / state_std, dtype=torch.float32, device=device
            )
            action_tensor = torch.as_tensor(
                actions[start:stop] / max_action, dtype=torch.float32, device=device
            )
            next_tensor = torch.as_tensor(
                (raw_next - state_mean) / state_std, dtype=torch.float32, device=device
            )
            candidate_tensor = torch.as_tensor(
                candidates / max_action, dtype=torch.float32, device=device
            )
            batch, count, _ = candidate_tensor.shape
            expanded_state = next_tensor[:, None, :].expand(-1, count, -1)
            online_values = model(
                expanded_state.reshape(batch * count, -1),
                candidate_tensor.reshape(batch * count, -1),
            ).reshape(batch, count)
            selected = torch.argmin(online_values, dim=1)
            target_values = target_model(
                expanded_state.reshape(batch * count, -1),
                candidate_tensor.reshape(batch * count, -1),
            ).reshape(batch, count)
            next_q = target_values.gather(1, selected[:, None]).squeeze(1)
            target = torch.as_tensor(costs[start:stop], device=device) + gamma * (
                1.0 - torch.as_tensor(dones[start:stop], device=device)
            ) * next_q
            prediction = model(state_tensor, action_tensor)
            losses.append(float(functional.smooth_l1_loss(prediction, target).item()))
            # The penultimate candidate is the direct 3-D goal action.
            direct_goal_selected.extend((selected == count - 2).cpu().numpy().tolist())
    return {
        "bellman_huber_loss": float(np.mean(losses)),
        "direct_goal_action_rate": float(np.mean(direct_goal_selected)),
        "samples": int(len(indices)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/learned_q/sawyer_transitions.npz")
    parser.add_argument("--output", default="results/learned_q/goal_q_model.pt")
    parser.add_argument("--metrics-output", default="results/learned_q/goal_q_metrics.json")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--target-update", type=int, default=250)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument("--min-training-steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.steps <= 0 or args.batch_size <= 0:
        parser.error("--steps and --batch-size must be positive")
    if args.eval_interval <= 0 or args.min_training_steps < 0:
        parser.error("--eval-interval must be positive and --min-training-steps non-negative")
    if args.early_stopping_patience < 0:
        parser.error("--early-stopping-patience must be non-negative")

    sys.path.insert(0, str(_package_root() / "src"))
    from learned_q.model import GoalConditionedQNetwork, candidate_actions

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )

    dataset = np.load(Path(args.input).expanduser().resolve(), allow_pickle=False)
    metadata = _metadata(dataset)
    arrays = {key: dataset[key] for key in ("states", "actions", "costs", "next_states", "dones", "episode_ids")}
    episodes = np.unique(arrays["episode_ids"])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(episodes)
    validation_count = max(1, int(round(len(episodes) * args.validation_fraction)))
    validation_episodes = set(episodes[:validation_count].tolist())
    validation_mask = np.asarray(
        [episode in validation_episodes for episode in arrays["episode_ids"]], dtype=bool
    )
    train_indices = np.flatnonzero(~validation_mask)
    validation_indices = np.flatnonzero(validation_mask)
    if not len(train_indices):
        raise RuntimeError("dataset has no training transitions after episode split")

    state_mean = arrays["states"][train_indices].mean(axis=0).astype(np.float32)
    state_std = arrays["states"][train_indices].std(axis=0).astype(np.float32)
    state_std[state_std < 1e-4] = 1.0
    max_action = float(metadata["max_action_m"])
    state_dim = int(arrays["states"].shape[1])
    model = GoalConditionedQNetwork(state_dim).to(device)
    target_model = GoalConditionedQNetwork(state_dim).to(device)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    losses = []
    validation_history = []
    best_validation_loss = float("inf")
    best_step = 0
    best_model_state = None
    best_target_state = None
    checks_without_improvement = 0
    trained_steps = 0

    for step in range(1, args.steps + 1):
        indices = rng.choice(train_indices, size=args.batch_size, replace=True)
        raw_state = arrays["states"][indices]
        raw_next = arrays["next_states"][indices]
        candidates = candidate_actions(
            raw_next, metadata["state_schema"], max_action
        )
        state_tensor = torch.as_tensor(
            (raw_state - state_mean) / state_std, dtype=torch.float32, device=device
        )
        action_tensor = torch.as_tensor(
            arrays["actions"][indices] / max_action, dtype=torch.float32, device=device
        )
        next_tensor = torch.as_tensor(
            (raw_next - state_mean) / state_std, dtype=torch.float32, device=device
        )
        candidate_tensor = torch.as_tensor(
            candidates / max_action, dtype=torch.float32, device=device
        )
        cost_tensor = torch.as_tensor(arrays["costs"][indices], device=device)
        done_tensor = torch.as_tensor(arrays["dones"][indices], device=device)

        with torch.no_grad():
            batch, count, _ = candidate_tensor.shape
            expanded_state = next_tensor[:, None, :].expand(-1, count, -1)
            flat_state = expanded_state.reshape(batch * count, -1)
            flat_action = candidate_tensor.reshape(batch * count, -1)
            online_next = model(flat_state, flat_action).reshape(batch, count)
            selected = torch.argmin(online_next, dim=1)
            target_next = target_model(flat_state, flat_action).reshape(batch, count)
            next_q = target_next.gather(1, selected[:, None]).squeeze(1)
            target = cost_tensor + args.gamma * (1.0 - done_tensor) * next_q

        prediction = model(state_tensor, action_tensor)
        loss = functional.smooth_l1_loss(prediction, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        losses.append(float(loss.item()))
        if step % args.target_update == 0:
            target_model.load_state_dict(model.state_dict())
        trained_steps = step

        if step % args.eval_interval == 0 or step == args.steps:
            validation_snapshot = _evaluate(
                model,
                target_model,
                arrays,
                validation_indices,
                (state_mean, state_std),
                metadata,
                device,
                args.gamma,
            )
            validation_loss = validation_snapshot["bellman_huber_loss"]
            validation_history.append(
                {
                    "step": step,
                    "bellman_huber_loss": validation_loss,
                    "direct_goal_action_rate": validation_snapshot[
                        "direct_goal_action_rate"
                    ],
                }
            )
            if (
                validation_loss
                < best_validation_loss - args.early_stopping_min_delta
            ):
                best_validation_loss = validation_loss
                best_step = step
                best_model_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                best_target_state = {
                    name: value.detach().cpu().clone()
                    for name, value in target_model.state_dict().items()
                }
                checks_without_improvement = 0
            else:
                checks_without_improvement += 1
            model.train()
            if (
                args.early_stopping_patience > 0
                and step >= args.min_training_steps
                and checks_without_improvement
                >= args.early_stopping_patience
            ):
                break

    if best_model_state is None:
        raise RuntimeError("training completed without a validation checkpoint")
    model.load_state_dict(best_model_state)
    target_model.load_state_dict(best_target_state)
    model.to(device)
    target_model.to(device)

    train_metrics = _evaluate(
        model, target_model, arrays, train_indices, (state_mean, state_std), metadata, device, args.gamma
    )
    validation_metrics = _evaluate(
        model, target_model, arrays, validation_indices, (state_mean, state_std), metadata, device, args.gamma
    )
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "version": "goal_conditioned_q_fqi_v1",
        "model_state_dict": model.cpu().state_dict(),
        "state_dim": state_dim,
        "action_dim": 3,
        "hidden_dims": [256, 256, 128],
        "state_mean": state_mean,
        "state_std": state_std,
        "max_action_m": max_action,
        "state_schema": metadata["state_schema"],
        "dataset_metadata": metadata,
        "training_step": best_step,
        "best_validation_bellman_huber_loss": best_validation_loss,
    }
    torch.save(checkpoint, output)
    metrics = {
        "version": checkpoint["version"],
        "input": str(Path(args.input).expanduser().resolve()),
        "output": str(output),
        "device": str(device),
        "steps": trained_steps,
        "requested_steps": args.steps,
        "trained_steps": trained_steps,
        "best_step": best_step,
        "batch_size": args.batch_size,
        "gamma": args.gamma,
        "eval_interval": args.eval_interval,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "loss_tail_mean": float(
            np.mean(losses[-min(100, len(losses)) :])
        ),
        "loss_tail_mean_at_stop": float(
            np.mean(losses[-min(100, len(losses)) :])
        ),
        "validation_history": validation_history,
        "train": train_metrics,
        "validation": validation_metrics,
        "train_episodes": int(len(episodes) - validation_count),
        "validation_episodes": int(validation_count),
    }
    metrics_output = Path(args.metrics_output).expanduser().resolve()
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
