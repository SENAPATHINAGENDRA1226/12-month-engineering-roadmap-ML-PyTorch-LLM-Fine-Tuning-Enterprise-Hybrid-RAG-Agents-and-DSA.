"""Train a small MLP with explicit PyTorch training and validation loops."""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_classes: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def run_epoch(
    model: nn.Module,
    batches: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    sample_count = 0

    for features, labels in batches:
        if training:
            optimizer.zero_grad()
        predictions = model(features)
        loss = loss_fn(predictions, labels)
        if training:
            loss.backward()
            optimizer.step()
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        sample_count += batch_size

    return total_loss / sample_count


def main() -> None:
    torch.manual_seed(42)
    features = torch.randn(1_000, 10)
    labels = (features[:, 0] + features[:, 1] > 0).long()
    train_data = TensorDataset(features[:800], labels[:800])
    validation_data = TensorDataset(features[800:], labels[800:])
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=64)

    model = MLP(input_size=10, hidden_size=32, num_classes=2)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, 11):
        train_loss = run_epoch(model, train_loader, loss_fn, optimizer)
        validation_loss = run_epoch(model, validation_loader, loss_fn)
        print(
            f"Epoch {epoch:02d}: train_loss={train_loss:.4f}, "
            f"validation_loss={validation_loss:.4f}"
        )


if __name__ == "__main__":
    main()
