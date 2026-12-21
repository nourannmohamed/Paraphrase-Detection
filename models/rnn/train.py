"""Train the shared-encoder RNN on official PAWS train and validation splits."""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import load_train_validation
from .metrics import classification_metrics, select_macro_f1_threshold
from .rnn_model import RNNClassifier


MODEL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = MODEL_DIR / "results"


def make_logger(run_results_dir: Path) -> logging.Logger:
    run_results_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("paws_rnn")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(run_results_dir / "training.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_scores(model, loader, device, loss_function=None) -> tuple[float | None, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    count = 0
    score_batches, label_batches = [], []
    with torch.inference_mode():
        for batch in loader:
            sentence1 = batch["sentence1"].to(device)
            length1 = batch["length1"]
            sentence2 = batch["sentence2"].to(device)
            length2 = batch["length2"]
            labels = batch["label"].to(device)
            logits = model(sentence1, length1, sentence2, length2)
            if loss_function is not None:
                total_loss += loss_function(logits, labels).item() * labels.size(0)
            score_batches.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
            label_batches.append(labels.cpu().numpy())
            count += labels.size(0)
    average_loss = total_loss / count if loss_function is not None else None
    return average_loss, np.concatenate(score_batches), np.concatenate(label_batches)


def train_epoch(
    model, loader, optimizer, loss_function, device, epoch, epochs, logger, gradient_clip_norm
):
    model.train()
    total_loss = 0.0
    count = 0
    total_gradient_norm = 0.0
    clipped_batches = 0
    progress = tqdm(loader, desc=f"Epoch {epoch}/{epochs} train", unit="batch")
    for batch_number, batch in enumerate(progress, start=1):
        sentence1 = batch["sentence1"].to(device)
        length1 = batch["length1"]
        sentence2 = batch["sentence2"].to(device)
        length2 = batch["length2"]
        labels = batch["label"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(sentence1, length1, sentence2, length2)
        loss = loss_function(logits, labels)
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=gradient_clip_norm
        )
        total_gradient_norm += float(gradient_norm)
        clipped_batches += int(float(gradient_norm) > gradient_clip_norm)
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        count += batch_size
        progress.set_postfix(
            loss=f"{total_loss / count:.4f}",
            grad_norm=f"{total_gradient_norm / batch_number:.3f}",
        )
        if batch_number % 100 == 0:
            logger.info(
                "Epoch %d/%d training progress: %d/%d batches, mean loss=%.4f mean_grad_norm=%.3f clipped_batches=%d",
                epoch,
                epochs,
                batch_number,
                len(loader),
                total_loss / count,
                total_gradient_norm / batch_number,
                clipped_batches,
            )
    return {
        "loss": total_loss / count,
        "mean_gradient_norm": total_gradient_norm / max(len(loader), 1),
        "clipped_batches": clipped_batches,
        "clipped_batch_fraction": clipped_batches / max(len(loader), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="bidirectional64_cross_attention")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--embedding-dimension", type=int, default=128)
    parser.add_argument("--hidden-dimension", type=int, default=64)
    parser.add_argument("--recurrent-layers", type=int, default=1)
    parser.add_argument(
        "--bidirectional", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--cross-attention", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--embedding-dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("epochs, patience, and batch-size must be positive")
    if args.gradient_clip_norm <= 0:
        parser.error("gradient-clip-norm must be positive")

    run_results_dir = RESULTS_DIR / args.run_name
    checkpoint = MODEL_DIR / "checkpoints" / args.run_name / "best_model.pt"
    logger = make_logger(run_results_dir)
    set_seed(args.seed)
    torch.set_num_threads(max(1, args.num_threads))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(
        "Device: %s | torch threads: %d | seed: %d | gradient clip norm: %.3f",
        device,
        torch.get_num_threads(),
        args.seed,
        args.gradient_clip_norm,
    )
    logger.info("Loading official PAWS train/validation; test remains unopened")
    train_data, validation_data, vocabulary, metadata = load_train_validation()
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    label_counts = np.bincount(train_data.labels.numpy(), minlength=2)
    logger.info(
        "Rows: train=%d labels={0:%d, 1:%d}; validation=%d; vocab=%d; max_len=%d",
        len(train_data),
        label_counts[0],
        label_counts[1],
        len(validation_data),
        len(vocabulary),
        metadata["max_sequence_length"],
    )

    model_config = {
        "vocabulary_size": len(vocabulary),
        "embedding_dimension": args.embedding_dimension,
        "hidden_dimension": args.hidden_dimension,
        "recurrent_layers": args.recurrent_layers,
        "bidirectional": args.bidirectional,
        "cross_attention": args.cross_attention,
        "dropout": args.dropout,
        "embedding_dropout": args.embedding_dropout,
        "pad_id": metadata["pad_id"],
    }
    model = RNNClassifier(**model_config).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    history = []
    best_validation_loss = float("inf")
    best_validation_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        train_stats = train_epoch(
            model,
            train_loader,
            optimizer,
            loss_function,
            device,
            epoch,
            args.epochs,
            logger,
            args.gradient_clip_norm,
        )
        train_loss = train_stats["loss"]
        validation_loss, validation_scores, validation_labels = collect_scores(
            model, validation_loader, device, loss_function
        )
        validation_threshold = select_macro_f1_threshold(
            validation_scores, validation_labels
        )
        validation_metrics = classification_metrics(
            validation_scores, validation_labels, validation_threshold["threshold"]
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "mean_gradient_norm": train_stats["mean_gradient_norm"],
            "clipped_batches": train_stats["clipped_batches"],
            "clipped_batch_fraction": train_stats["clipped_batch_fraction"],
            "validation_loss": validation_loss,
            "validation_threshold": validation_threshold["threshold"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "duration_seconds": time.perf_counter() - epoch_started,
        }
        history.append(row)
        logger.info(
            "Epoch %d/%d: train_loss=%.4f val_loss=%.4f val_acc=%.4f val_macro_f1=%.4f mean_grad_norm=%.3f clipped=%d/%d duration=%.1fs",
            epoch,
            args.epochs,
            train_loss,
            validation_loss,
            validation_metrics["accuracy"],
            validation_metrics["macro_f1"],
            train_stats["mean_gradient_norm"],
            train_stats["clipped_batches"],
            len(train_loader),
            row["duration_seconds"],
        )

        score_improved = validation_metrics["macro_f1"] > best_validation_macro_f1 + 1e-4
        tie_break_improved = (
            abs(validation_metrics["macro_f1"] - best_validation_macro_f1) <= 1e-4
            and validation_loss < best_validation_loss - 1e-4
        )
        if score_improved or tie_break_improved:
            best_validation_loss = validation_loss
            best_validation_macro_f1 = validation_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "validation_macro_f1": validation_metrics["macro_f1"],
                    "validation_threshold": validation_threshold,
                    "validation_metrics": validation_metrics,
                    "seed": args.seed,
                    "max_sequence_length": metadata["max_sequence_length"],
                    "vocabulary_path": "models/rnn/artifacts/vocabulary.json",
                    "run_name": args.run_name,
                },
                checkpoint,
            )
            logger.info("Saved new best validation-macro-F1 checkpoint: %s", checkpoint)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                logger.info(
                    "Early stopping after epoch %d; best validation-macro-F1 epoch was %d",
                    epoch,
                    best_epoch,
                )
                break

    best = torch.load(checkpoint, map_location=device, weights_only=True)

    (run_results_dir / "training_history.json").write_text(
        json.dumps(
            {
                "experiment": "Shared-encoder RNN on official PAWS",
                "run_name": args.run_name,
                "train_rows": len(train_data),
                "validation_rows": len(validation_data),
                "train_label_counts": {"0": int(label_counts[0]), "1": int(label_counts[1])},
                "selection_metric": "validation macro-F1 after validation-only threshold selection",
                "hyperparameters": {
                    **model_config,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "gradient_clip_norm": args.gradient_clip_norm,
                    "patience": args.patience,
                    "epochs_requested": args.epochs,
                    "seed": args.seed,
                    "device": str(device),
                },
                "best_epoch": best_epoch,
                "best_validation_loss": best["validation_loss"],
                "best_validation_macro_f1": best["validation_macro_f1"],
                "history": history,
                "validation_threshold": best["validation_threshold"],
                "validation_metrics": best["validation_metrics"],
                "test_split_used": False,
                "training_duration_seconds": time.perf_counter() - started,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Best checkpoint: epoch=%d val_loss=%.4f tuned_val_accuracy=%.4f tuned_val_macro_f1=%.4f threshold=%.6f",
        best_epoch,
        best["validation_loss"],
        best["validation_metrics"]["accuracy"],
        best["validation_macro_f1"],
        best["validation_threshold"]["threshold"],
    )
    logger.info("Training finished in %.1f seconds", time.perf_counter() - started)
    logger.info("Test data has not been loaded")


if __name__ == "__main__":
    main()
