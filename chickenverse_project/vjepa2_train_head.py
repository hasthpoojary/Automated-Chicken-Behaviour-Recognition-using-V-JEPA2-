
import argparse
import random
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score


class BehaviorHead(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def get_split(data, name):
    mask = torch.tensor(
        [s == name for s in data["splits"]], dtype=torch.bool
    )
    return data["features"][mask].float(), data["labels"][mask].long()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="features_full.pt")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Loading:", args.features)
    data = torch.load(args.features, map_location="cpu", weights_only=False)

    classes = data["classes"]
    xtr, ytr = get_split(data, "train")
    xva, yva = get_split(data, "val")
    xte, yte = get_split(data, "test")

    if min(len(xtr), len(xva), len(xte)) == 0:
        raise ValueError("Train, validation, or test split is empty.")

    print("Classes:", len(classes))
    print("Train:", len(xtr), "| Validation:", len(xva), "| Test:", len(xte))
    print("Feature dimension:", xtr.shape[1])

    # Normalize using training data only.
    mu = xtr.mean(dim=0, keepdim=True)
    sd = xtr.std(dim=0, keepdim=True).clamp_min(1e-6)

    xtr = ((xtr - mu) / sd).clamp(-10, 10)
    xva = ((xva - mu) / sd).clamp(-10, 10)
    xte = ((xte - mu) / sd).clamp(-10, 10)

    # Moderate class balancing for the imbalanced dataset.
    counts = torch.bincount(ytr, minlength=len(classes)).float()
    weights = counts.sum() / (len(classes) * counts.clamp_min(1))
    weights = weights.sqrt()
    weights = weights / weights.mean()

    model = BehaviorHead(xtr.shape[1], len(classes)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6
    )

    train_loader = DataLoader(
        TensorDataset(xtr, ytr),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    best_f1 = -1.0
    best_state = None
    wait = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_seen = 0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * len(xb)
            total_seen += len(xb)

        model.eval()
        with torch.no_grad():
            val_preds = []
            for start in range(0, len(xva), 1024):
                xb = xva[start:start + 1024].to(device)
                val_preds.extend(model(xb).argmax(1).cpu().tolist())

        val_acc = accuracy_score(yva.numpy(), val_preds)
        val_f1 = f1_score(
            yva.numpy(), val_preds,
            labels=list(range(len(classes))),
            average="macro", zero_division=0
        )
        scheduler.step(val_f1)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"loss {total_loss / total_seen:.4f} | "
            f"val_acc {val_acc:.4f} | "
            f"val_macro_f1 {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy({
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            })
            wait = 0

            torch.save({
                "head": best_state,
                "classes": classes,
                "mu": mu,
                "sd": sd,
                "input_dim": xtr.shape[1],
                "hidden_dims": [512, 256],
                "architecture": "BehaviorHead",
                "best_val_macro_f1": best_f1
            }, "behavior_head_best.pt")
        else:
            wait += 1

        if wait >= args.patience:
            print("Early stopping: validation score has stopped improving.")
            break

    if best_state is None:
        raise RuntimeError("Training failed to produce a model checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    # Evaluate the held-out test set using the selected validation checkpoint.
    test_preds = []
    with torch.no_grad():
        for start in range(0, len(xte), 1024):
            xb = xte[start:start + 1024].to(device)
            test_preds.extend(model(xb).argmax(1).cpu().tolist())

    test_acc = accuracy_score(yte.numpy(), test_preds)
    test_f1 = f1_score(
        yte.numpy(), test_preds,
        labels=list(range(len(classes))),
        average="macro", zero_division=0
    )

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Best validation macro-F1: {best_f1:.4f}")
    print(f"Test accuracy:            {test_acc:.4f}")
    print(f"Test macro-F1:             {test_f1:.4f}")
    print("\nPer-class report:")
    print(classification_report(
        yte.numpy(), test_preds,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0,
        digits=4
    ))
    print("Confusion matrix:")
    print(confusion_matrix(
        yte.numpy(), test_preds,
        labels=list(range(len(classes)))
    ))

    print("\nSaved model: behavior_head_best.pt")
    print("Keep the test results for your research report.")


if __name__ == "__main__":
    main()
