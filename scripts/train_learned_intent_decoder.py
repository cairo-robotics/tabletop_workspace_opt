#!/usr/bin/env python3
"""Train and evaluate the held-out candidate-conditioned GRU intent decoder."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shared_autonomy.learned_intent_decoder import CandidateGRUIntentDecoder  # noqa: E402


def load_arrays(path: Path):
    payload = np.load(path, allow_pickle=False)
    trajectory = np.concatenate(
        (payload["state_xy"], payload["joystick_xy"], payload["displacement_xy"]),
        axis=-1,
    ).astype(np.float32)
    return {
        "trajectory": trajectory,
        "candidate_xy": payload["candidate_xy"].astype(np.float32),
        "candidate_mask": payload["candidate_mask"].astype(np.bool_),
        "target_index": payload["target_index"].astype(np.int64),
        "time_sec": payload["time_sec"].astype(np.float32),
        "layout_id": payload["layout_id"].astype(str),
        "intended_goal_id": payload["intended_goal_id"].astype(str),
        "simulation_seed": payload["simulation_seed"].astype(np.int64),
        "repetition": payload["repetition"].astype(np.int64),
        "episode_id": payload["episode_id"].astype(str),
        "requested_start_xy": payload["requested_start_xy"].astype(np.float32),
        "actual_start_xy": payload["actual_start_xy"].astype(np.float32),
    }


def normalization_from_train(train):
    trajectory_mean = train["trajectory"].mean(axis=(0, 1), keepdims=True)
    trajectory_std = train["trajectory"].std(axis=(0, 1), keepdims=True)
    candidate_mean = train["candidate_xy"].mean(axis=(0, 1), keepdims=True)
    candidate_std = train["candidate_xy"].std(axis=(0, 1), keepdims=True)
    trajectory_std = np.maximum(trajectory_std, 1.0e-6)
    candidate_std = np.maximum(candidate_std, 1.0e-6)
    return {
        "trajectory_mean": trajectory_mean.astype(np.float32),
        "trajectory_std": trajectory_std.astype(np.float32),
        "candidate_mean": candidate_mean.astype(np.float32),
        "candidate_std": candidate_std.astype(np.float32),
    }


def normalized_tensors(data, normalization):
    trajectory = (
        (data["trajectory"] - normalization["trajectory_mean"])
        / normalization["trajectory_std"]
    )
    candidate_xy = (
        (data["candidate_xy"] - normalization["candidate_mean"])
        / normalization["candidate_std"]
    )
    return (
        torch.from_numpy(trajectory.astype(np.float32)),
        torch.from_numpy(candidate_xy.astype(np.float32)),
        torch.from_numpy(data["candidate_mask"]),
        torch.from_numpy(data["target_index"]),
    )


def loader_for(data, normalization, batch_size, shuffle, seed):
    dataset = TensorDataset(*normalized_tensors(data, normalization))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def repeated_targets(target, steps):
    return target.unsqueeze(1).expand(target.shape[0], steps).reshape(-1)


def run_epoch(model, loader, optimizer, device):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    correct = 0
    observations = 0
    for trajectory, candidates, mask, target in loader:
        trajectory = trajectory.to(device)
        candidates = candidates.to(device)
        mask = mask.to(device)
        target = target.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        logits = model(trajectory, candidates, mask)
        target_all = repeated_targets(target, logits.shape[1])
        loss = criterion(logits.reshape(-1, logits.shape[-1]), target_all)
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        count = int(target_all.numel())
        loss_sum += float(loss.detach().cpu()) * count
        correct += int((logits.argmax(dim=-1).reshape(-1) == target_all).sum().detach().cpu())
        observations += count
    return {
        "loss": loss_sum / max(1, observations),
        "timestep_accuracy": correct / max(1, observations),
    }


@torch.no_grad()
def predict(model, data, normalization, batch_size, device):
    loader = loader_for(data, normalization, batch_size, False, 0)
    probabilities = []
    model.eval()
    for trajectory, candidates, mask, _ in loader:
        logits = model(
            trajectory.to(device), candidates.to(device), mask.to(device))
        probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probabilities, axis=0)


def inference_metrics(probabilities, data, confidence_threshold, margin_threshold):
    targets = data["target_index"]
    times = data["time_sec"]
    top = probabilities.argmax(axis=-1)
    sorted_probabilities = np.sort(probabilities, axis=-1)
    confidence = sorted_probabilities[:, :, -1]
    margin = sorted_probabilities[:, :, -1] - sorted_probabilities[:, :, -2]
    confident = (confidence >= confidence_threshold) & (margin >= margin_threshold)
    correct = top == targets[:, None]
    first_correct = []
    wrong_confident_fraction = []
    for episode in range(len(targets)):
        indices = np.flatnonzero(confident[episode] & correct[episode])
        first_correct.append(float(times[episode, indices[0]]) if len(indices) else None)
        wrong_confident_fraction.append(float(np.mean(
            confident[episode] & ~correct[episode])))
    valid_first = [value for value in first_correct if value is not None]
    return {
        "episodes": int(len(targets)),
        "timestep_accuracy": float(np.mean(correct)),
        "final_accuracy": float(np.mean(correct[:, -1])),
        "mean_negative_log_likelihood": float(np.mean(
            -np.log(np.maximum(
                probabilities[np.arange(len(targets))[:, None],
                              np.arange(probabilities.shape[1])[None, :],
                              targets[:, None]],
                1.0e-12)))),
        "first_correct_confident_rate": float(len(valid_first) / max(1, len(targets))),
        "mean_first_correct_confident_sec_observed": (
            float(np.mean(valid_first)) if valid_first else None),
        "mean_wrong_confident_fraction": float(np.mean(wrong_confident_fraction)),
        "confidence_threshold": float(confidence_threshold),
        "margin_threshold": float(margin_threshold),
    }


def evaluate_by_layout(probabilities, data, confidence_threshold, margin_threshold):
    indices = defaultdict(list)
    for index, layout_id in enumerate(data["layout_id"]):
        indices[str(layout_id)].append(index)
    return {
        layout_id: inference_metrics(
            probabilities[selected],
            {key: value[selected] for key, value in data.items()},
            confidence_threshold,
            margin_threshold,
        )
        for layout_id, selected in sorted(indices.items())
    }


def serializable_normalization(normalization):
    return {
        key: np.asarray(value).reshape(-1).tolist()
        for key, value in normalization.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=2026110501)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--trajectory-hidden-dim", type=int, default=48)
    parser.add_argument("--candidate-hidden-dim", type=int, default=32)
    parser.add_argument("--compatibility-hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--confidence-threshold", type=float, default=0.70)
    parser.add_argument("--margin-threshold", type=float, default=0.20)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device_name = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    device = torch.device(device_name)

    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets = {
        split: load_arrays(dataset_dir / (split + ".npz"))
        for split in ("train", "validation", "heldout_test", "named_evaluation")
    }
    normalization = normalization_from_train(datasets["train"])
    train_loader = loader_for(
        datasets["train"], normalization, args.batch_size, True, args.seed)
    validation_loader = loader_for(
        datasets["validation"], normalization, args.batch_size, False, args.seed)

    model = CandidateGRUIntentDecoder(
        trajectory_input_dim=6,
        trajectory_hidden_dim=args.trajectory_hidden_dim,
        candidate_hidden_dim=args.candidate_hidden_dim,
        compatibility_hidden_dim=args.compatibility_hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    history = []
    best_validation_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    checkpoint_path = output_dir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device)
        validation_metrics = run_epoch(model, validation_loader, None, device)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_timestep_accuracy": train_metrics["timestep_accuracy"],
            "validation_loss": validation_metrics["loss"],
            "validation_timestep_accuracy": validation_metrics["timestep_accuracy"],
        }
        history.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        if validation_metrics["loss"] < best_validation_loss - 1.0e-6:
            best_validation_loss = validation_metrics["loss"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save({
                "schema_version": 1,
                "model_state_dict": model.state_dict(),
                "model_config": model.config(),
                "normalization": {
                    key: torch.from_numpy(value) for key, value in normalization.items()
                },
                "training_seed": int(args.seed),
                "best_epoch": int(best_epoch),
                "best_validation_loss": float(best_validation_loss),
                "feature_contract": {
                    "trajectory": [
                        "state_x", "state_y", "joystick_x", "joystick_y",
                        "displacement_x", "displacement_y",
                    ],
                    "candidate": ["candidate_x", "candidate_y"],
                    "forbidden": [
                        "J_obs", "direction margin", "cost-to-go", "belief",
                        "optimizer score", "semantic target identity",
                    ],
                },
            }, checkpoint_path)
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    results = {}
    for split, data in datasets.items():
        probabilities = predict(model, data, normalization, args.batch_size, device)
        results[split] = {
            "aggregate": inference_metrics(
                probabilities, data, args.confidence_threshold, args.margin_threshold),
            "by_layout": evaluate_by_layout(
                probabilities, data, args.confidence_threshold, args.margin_threshold),
        }

    run_config = {
        "schema_version": 1,
        "purpose": "held-out decoder training; layout optimizer never sees decoder outputs",
        "dataset_dir": str(dataset_dir),
        "seed": int(args.seed),
        "device": str(device),
        "model_config": model.config(),
        "optimizer": {
            "name": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.epochs,
            "early_stopping_patience": args.patience,
        },
        "normalization": serializable_normalization(normalization),
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(best_validation_loss),
        "checkpoint": str(checkpoint_path.resolve()),
        "results": results,
    }
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8")
    (output_dir / "metrics.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "checkpoint": str(checkpoint_path.resolve()),
        "metrics": str((output_dir / "metrics.json").resolve()),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "heldout_test": results["heldout_test"]["aggregate"],
        "named_evaluation": results["named_evaluation"]["by_layout"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

