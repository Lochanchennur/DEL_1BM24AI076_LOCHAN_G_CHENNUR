"""Continuous Evaluation Program 1: gradient descent and Fashion-MNIST MLPs."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any


def _regression_loss(weight: float, bias: float, data: list[tuple[float, float]]) -> float:
    return sum((weight * x + bias - y) ** 2 for x, y in data) / len(data)


def run_gradient_descent_demo(epochs: int = 100, seed: int = 42) -> list[dict[str, Any]]:
    """Compare update granularities on a fixed, tiny linear-regression dataset."""
    data = [
        (-3.0, -5.2), (-2.0, -2.8), (-1.0, -1.1), (0.0, 1.2),
        (1.0, 2.7), (2.0, 5.3), (3.0, 6.8), (4.0, 9.1),
    ]
    methods = (
        ("batch", len(data), 0.02),
        ("stochastic", 1, 0.01),
        ("mini-batch", 2, 0.02),
    )
    results = []
    for method, batch_size, learning_rate in methods:
        weight, bias = 0.0, 0.0
        updates = 0
        rng = random.Random(seed)
        for _ in range(epochs):
            epoch_data = data[:]
            if method == "stochastic":
                rng.shuffle(epoch_data)
            for start in range(0, len(epoch_data), batch_size):
                batch = epoch_data[start : start + batch_size]
                count = len(batch)
                grad_weight = 2.0 * sum(
                    (weight * x + bias - y) * x for x, y in batch
                ) / count
                grad_bias = 2.0 * sum(
                    weight * x + bias - y for x, y in batch
                ) / count
                weight -= learning_rate * grad_weight
                bias -= learning_rate * grad_bias
                updates += 1
        results.append(
            {
                "method": method,
                "epochs": epochs,
                "updates": updates,
                "weight": weight,
                "bias": bias,
                "final_mse": _regression_loss(weight, bias, data),
            }
        )
    return results


def _load_torch() -> tuple[Any, Any, Any, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Subset
        from torchvision import datasets, transforms
    except ImportError as exc:
        raise RuntimeError(
            "Fashion-MNIST experiments require PyTorch and torchvision. "
            "Install the packages listed in requirements.txt."
        ) from exc
    return torch, (nn, DataLoader, Subset), datasets, transforms


def _build_models(nn: Any) -> tuple[type, type]:
    class ResidualBlock(nn.Module):
        def __init__(self, width: int, dropout: float):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(width, width),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(width, width),
            )
            self.activation = nn.ReLU()

        def forward(self, inputs: Any) -> Any:
            return self.activation(inputs + self.layers(inputs))

    class PlainMLP(nn.Module):
        def __init__(self, hidden_size: int, dropout: float, classes: int = 10):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Flatten(),
                nn.Linear(28 * 28, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, classes),
            )

        def forward(self, inputs: Any) -> Any:
            return self.layers(inputs)

    class ResidualMLP(nn.Module):
        def __init__(self, hidden_size: int, dropout: float, classes: int = 10):
            super().__init__()
            self.flatten = nn.Flatten()
            self.stem = nn.Sequential(nn.Linear(28 * 28, hidden_size), nn.ReLU())
            self.blocks = nn.Sequential(
                ResidualBlock(hidden_size, dropout),
                ResidualBlock(hidden_size, dropout),
            )
            self.head = nn.Linear(hidden_size, classes)

        def forward(self, inputs: Any) -> Any:
            features = self.stem(self.flatten(inputs))
            return self.head(self.blocks(features))

    return PlainMLP, ResidualMLP


def _balanced_split(labels: list[int], train_size: int, val_size: int, seed: int) -> tuple[list[int], list[int]]:
    classes = sorted(set(labels))
    per_class: dict[int, list[int]] = {label: [] for label in classes}
    for index, label in enumerate(labels):
        per_class[label].append(index)
    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for class_index, label in enumerate(classes):
        class_indices = per_class[label]
        rng.shuffle(class_indices)
        train_count = train_size // len(classes) + (class_index < train_size % len(classes))
        val_count = val_size // len(classes) + (class_index < val_size % len(classes))
        if train_count + val_count > len(class_indices):
            raise ValueError("Requested subset sizes exceed available examples per class.")
        train_indices.extend(class_indices[:train_count])
        val_indices.extend(class_indices[train_count : train_count + val_count])
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def _experiment_configs(experiment: str) -> list[dict[str, Any]]:
    optimizer_configs = [
        {"group": "optimizers", "variant": "sgd_momentum_constant", "optimizer": "sgd", "schedule": "constant"},
        {"group": "optimizers", "variant": "sgd_momentum_step_lr", "optimizer": "sgd", "schedule": "step"},
        {"group": "optimizers", "variant": "adam_constant", "optimizer": "adam", "schedule": "constant"},
        {"group": "optimizers", "variant": "adam_step_lr", "optimizer": "adam", "schedule": "step"},
    ]
    regularization_configs = [
        {"group": "regularization", "variant": "baseline", "dropout": 0.0, "weight_decay": 0.0, "augmentation": False},
        {"group": "regularization", "variant": "dropout", "dropout": 0.3, "weight_decay": 0.0, "augmentation": False},
        {"group": "regularization", "variant": "l2_weight_decay", "dropout": 0.0, "weight_decay": 1e-4, "augmentation": False},
        {"group": "regularization", "variant": "translation_augmentation", "dropout": 0.0, "weight_decay": 0.0, "augmentation": True},
    ]
    architecture_configs = [
        {"group": "architectures", "variant": "plain_mlp", "architecture": "plain"},
        {"group": "architectures", "variant": "residual_mlp", "architecture": "residual"},
    ]
    all_configs = optimizer_configs + regularization_configs + architecture_configs
    return all_configs if experiment == "all" else [
        config for config in all_configs if config["group"] == experiment
    ]


def _train_one(
    config: dict[str, Any],
    args: argparse.Namespace,
    torch: Any,
    nn: Any,
    DataLoader: Any,
    Subset: Any,
    train_base: Any,
    train_augmented: Any,
    val_dataset: Any,
    test_dataset: Any,
    train_indices: list[int],
    val_indices: list[int],
    test_indices: list[int],
    model_types: tuple[type, type],
) -> dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    train_data = train_augmented if config.get("augmentation", False) else train_base
    train_loader = DataLoader(
        Subset(train_data, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(Subset(val_dataset, val_indices), batch_size=args.batch_size)
    test_loader = DataLoader(Subset(test_dataset, test_indices), batch_size=args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    architecture = config.get("architecture", "plain")
    model_type = model_types[0] if architecture == "plain" else model_types[1]
    model = model_type(args.hidden_size, config.get("dropout", 0.0)).to(device)
    optimizer_name = config.get("optimizer", "adam")
    weight_decay = config.get("weight_decay", 0.0)
    learning_rate = args.sgd_learning_rate if optimizer_name == "sgd" else args.learning_rate
    config = {**config, "learning_rate": learning_rate}
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    scheduler = None
    if config.get("schedule", "constant") == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, args.epochs // 2), gamma=0.3
        )

    criterion = nn.CrossEntropyLoss()

    def evaluate(loader: Any, training: bool) -> tuple[float, float]:
        model.train(training)
        total_loss, correct, total = 0.0, 0, 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, labels)
                if training:
                    loss.backward()
                    optimizer.step()
                count = labels.size(0)
                total_loss += loss.item() * count
                correct += (logits.argmax(dim=1) == labels).sum().item()
                total += count
        return total_loss / total, correct / total

    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = evaluate(train_loader, training=True)
        val_loss, val_accuracy = evaluate(val_loader, training=False)
        history.append(
            {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if scheduler is not None:
            scheduler.step()
        if epochs_without_improvement >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("Training completed without a validation checkpoint.")
    model.load_state_dict(best_state)
    test_loss, test_accuracy = evaluate(test_loader, training=False)
    return {
        **config,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "best_val_loss": best_loss,
        "best_val_accuracy": history[best_epoch - 1]["val_accuracy"],
        "history": history,
    }


def run_fashion_experiments(args: argparse.Namespace) -> list[dict[str, Any]]:
    torch, modules, datasets, transforms = _load_torch()
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    nn, DataLoader, Subset = modules
    plain_mlp, residual_mlp = _build_models(nn)
    base_transform = transforms.ToTensor()
    augmented_transform = transforms.Compose(
        [
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08)),
            transforms.ToTensor(),
        ]
    )
    train_base = datasets.FashionMNIST(args.data_dir, train=True, download=True, transform=base_transform)
    train_augmented = datasets.FashionMNIST(
        args.data_dir, train=True, download=True, transform=augmented_transform
    )
    test_dataset = datasets.FashionMNIST(args.data_dir, train=False, download=True, transform=base_transform)
    labels = [int(label) for label in train_base.targets]
    train_indices, val_indices = _balanced_split(labels, args.train_samples, args.val_samples, args.seed)
    test_labels = [int(label) for label in test_dataset.targets]
    test_indices, _ = _balanced_split(test_labels, args.test_samples, 0, args.seed + 1)
    configs = _experiment_configs(args.experiment)
    results = []
    for config in configs:
        result = _train_one(
            config,
            args,
            torch,
            nn,
            DataLoader,
            Subset,
            train_base,
            train_augmented,
            train_base,
            test_dataset,
            train_indices,
            val_indices,
            test_indices,
            (plain_mlp, residual_mlp),
        )
        results.append(result)
        print(
            f"{result['group']}/{result['variant']}: "
            f"val_loss={result['best_val_loss']:.4f}, "
            f"test_accuracy={result['test_accuracy']:.3f}, "
            f"best_epoch={result['best_epoch']}"
        )
    return results


def _write_fashion_results(results: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "fashion_results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    columns = (
        "group", "variant", "best_epoch", "epochs_completed",
        "best_val_loss", "best_val_accuracy", "test_loss", "test_accuracy",
    )
    with (output_dir / "fashion_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: result.get(column) for column in columns} for result in results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("all", "gd-demo", "fashion"), default="all")
    parser.add_argument(
        "--experiment",
        choices=("all", "optimizers", "regularization", "architectures"),
        default="all",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/program1"))
    parser.add_argument("--train-samples", type=int, default=1200)
    parser.add_argument("--val-samples", type=int, default=300)
    parser.add_argument("--test-samples", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--sgd-learning-rate", type=float, default=5e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even when CUDA is available.")
    args = parser.parse_args()
    if min(args.train_samples, args.val_samples, args.test_samples, args.epochs, args.patience,
           args.batch_size, args.hidden_size) < 1:
        parser.error("sample counts, epochs, patience, batch size, and hidden size must be positive.")
    if args.learning_rate <= 0 or args.sgd_learning_rate <= 0:
        parser.error("learning rates must be positive.")
    return args


def main() -> None:
    args = parse_args()
    if args.task in ("all", "gd-demo"):
        demo_results = run_gradient_descent_demo(seed=args.seed)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "gd_demo.json").open("w", encoding="utf-8") as file:
            json.dump(demo_results, file, indent=2)
        for result in demo_results:
            print(
                f"gradient-descent/{result['method']}: "
                f"final_mse={result['final_mse']:.6f}, updates={result['updates']}"
            )
    if args.task in ("all", "fashion"):
        results = run_fashion_experiments(args)
        _write_fashion_results(results, args.output_dir)


if __name__ == "__main__":
    main()
