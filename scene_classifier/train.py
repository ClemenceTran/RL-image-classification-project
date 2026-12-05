"""Train or evaluate the baseline Intel scene classifier."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn

from .data import CLASS_NAMES, create_dataloaders
from .model import SceneClassifier, load_classifier


def select_device() -> torch.device:
    """Prefer CUDA, then Apple's MPS backend, and fall back to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate(model: nn.Module, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    correct = total = 0
    per_class_correct = [0] * len(CLASS_NAMES)
    per_class_total = [0] * len(CLASS_NAMES)
    for images, labels in loader:
        labels = labels.to(device)
        predictions = model(images.to(device)).argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.numel()
        for label, prediction in zip(labels.tolist(), predictions.tolist()):
            per_class_total[label] += 1
            per_class_correct[label] += int(label == prediction)
    if not total:
        raise ValueError("Evaluation loader contains no images.")
    result = {"accuracy": correct / total}
    result.update({
        f"accuracy_{name}": per_class_correct[i] / per_class_total[i] if per_class_total[i] else 0.0
        for i, name in enumerate(CLASS_NAMES)
    })
    return result


def train(args: argparse.Namespace) -> None:
    _seed_everything(args.seed)
    device = select_device()
    loaders = create_dataloaders(args.data_dir, batch_size=args.batch_size, workers=args.workers, seed=args.seed)
    model = SceneClassifier(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = examples = 0
        for images, labels in loaders.train:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            examples += labels.size(0)
        scheduler.step()
        validation = evaluate(model, loaders.validation, device)
        record = {"epoch": epoch, "train_loss": loss_sum / examples, **validation}
        history.append(record)
        print(json.dumps(record))
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            torch.save({"model_state": model.state_dict(), "class_names": CLASS_NAMES, "epoch": epoch}, output / "best.pt")
    model = load_classifier(output / "best.pt", device)
    test_metrics = evaluate(model, loaders.test, device)
    result = {"history": history, "best_validation_accuracy": best_accuracy, "test": test_metrics}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"test": test_metrics}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="outputs/baseline")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--evaluate", metavar="CHECKPOINT")
    args = parser.parse_args()
    _seed_everything(args.seed)
    if args.evaluate:
        device = select_device()
        loaders = create_dataloaders(args.data_dir, batch_size=args.batch_size, workers=args.workers, seed=args.seed)
        print(json.dumps(evaluate(load_classifier(args.evaluate, device), loaders.test, device), indent=2))
    else:
        train(args)


if __name__ == "__main__":
    main()
