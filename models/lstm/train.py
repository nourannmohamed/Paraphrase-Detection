"""Train the Siamese LSTM using train and validation splits only."""

import argparse
import json
import random
import time

import torch
from torch import nn

from . import config
from .data_loader import create_dataloader, load_datasets
from .model import SiameseLSTM


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_function, optimizer, device, training):
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    for batch in loader:
        sentence1 = batch["sentence1"].to(device)
        sentence2 = batch["sentence2"].to(device)
        length1 = batch["length1"].to(device)
        length2 = batch["length2"].to(device)
        labels = batch["label"].to(device)

        with torch.set_grad_enabled(training):
            logits = model(sentence1, length1, sentence2, length2)
            loss = loss_function(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_items += labels.size(0)
    return total_loss / total_items, total_correct / total_items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--device", default=None)
    parser.add_argument("--experiment", default="improved")
    args = parser.parse_args()

    set_seed(config.RANDOM_SEED)
    config.BATCH_SIZE = args.batch_size
    experiment_dir = config.experiment_directory(args.experiment)
    checkpoint_dir = config.checkpoint_directory(args.experiment)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    datasets, metadata, vocabulary = load_datasets()
    train_loader = create_dataloader(datasets["train"], shuffle=True)
    validation_loader = create_dataloader(datasets["validation"], shuffle=False)
    model = SiameseLSTM(
        vocabulary_size=len(vocabulary),
        embedding_dimension=config.EMBEDDING_DIMENSION,
        hidden_dimension=config.HIDDEN_DIMENSION,
        lstm_layers=config.LSTM_LAYERS,
        dropout=config.DROPOUT,
        pad_id=metadata["pad_id"],
    ).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.LR_FACTOR,
        patience=config.LR_PATIENCE,
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
        "learning_rate": [],
    }
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    start_time = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, loss_function, optimizer, device, True)
        validation_loss, validation_accuracy = run_epoch(
            model, validation_loader, loss_function, optimizer, device, False
        )
        scheduler.step(validation_loss)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_loss"].append(validation_loss)
        history["validation_accuracy"].append(validation_accuracy)
        history["learning_rate"].append(optimizer.param_groups[0]["lr"])
        print(
            f"Epoch {epoch}/{args.epochs} | train loss={train_loss:.4f} "
            f"train accuracy={train_accuracy:.4f} | validation loss={validation_loss:.4f} "
            f"validation accuracy={validation_accuracy:.4f} lr={optimizer.param_groups[0]['lr']:.6f}"
        )
        if validation_loss < best_validation_loss - config.MIN_DELTA:
            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocabulary_size": len(vocabulary),
                    "metadata": metadata,
                    "config": {
                        "embedding_dimension": config.EMBEDDING_DIMENSION,
                        "hidden_dimension": config.HIDDEN_DIMENSION,
                        "lstm_layers": config.LSTM_LAYERS,
                        "dropout": config.DROPOUT,
                        "pad_id": metadata["pad_id"],
                        "max_sequence_length": metadata["max_sequence_length"],
                    },
                    "epoch": epoch,
                    "validation_accuracy": validation_accuracy,
                    "validation_loss": validation_loss,
                    "experiment": args.experiment,
                },
                checkpoint_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping after epoch {epoch}; best epoch was {best_epoch}.")
                break

    experiment_dir.mkdir(parents=True, exist_ok=True)
    with (experiment_dir / "training_history.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "experiment": args.experiment,
                "hyperparameters": {
                    "embedding_dimension": config.EMBEDDING_DIMENSION,
                    "hidden_dimension": config.HIDDEN_DIMENSION,
                    "lstm_layers": config.LSTM_LAYERS,
                    "dropout": config.DROPOUT,
                    "batch_size": config.BATCH_SIZE,
                    "learning_rate": config.LEARNING_RATE,
                    "weight_decay": config.WEIGHT_DECAY,
                    "lr_patience": config.LR_PATIENCE,
                    "lr_factor": config.LR_FACTOR,
                    "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
                    "min_delta": config.MIN_DELTA,
                    "epochs_requested": args.epochs,
                    "random_seed": config.RANDOM_SEED,
                },
                "best_epoch": best_epoch,
                "best_validation_loss": best_validation_loss,
                "history": history,
            },
            file,
            indent=2,
        )
    elapsed = time.perf_counter() - start_time
    print(f"Best checkpoint saved to {checkpoint_dir / 'best_model.pt'}")
    print(f"Training completed in {elapsed:.1f} seconds on {device}")


if __name__ == "__main__":
    main()
