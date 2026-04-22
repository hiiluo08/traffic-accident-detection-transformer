"""
src/train.py
Pipeline huấn luyện và đánh giá mô hình AccidentDetector.

Usage:
    python src/train.py
"""

import os
import sys
import torch
import torch.nn as nn
import wandb
from tqdm import tqdm

# Thêm src/ vào path để import nội bộ
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    LEARNING_RATE, BATCH_SIZE, NUM_EPOCHS,
    WEIGHT_DECAY, CLASS_WEIGHTS,
    CHECKPOINT_DIR,
    WANDB_ENTITY, WANDB_PROJECT,
)
from dataset import build_dataloaders
from model import AccidentDetector


# ── Device ────────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# ── Checkpoint path ───────────────────────────────────────────────────────────
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
CKPT_PATH = os.path.join(CHECKPOINT_DIR, f"lr{LEARNING_RATE}-bs{BATCH_SIZE}.pth")


# ── Train one epoch ───────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, epoch, total_epochs):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for features, labels, mask in tqdm(
        loader, desc=f"Epoch {epoch+1}/{total_epochs} [Train]"
    ):
        features = features.to(device)
        labels   = labels.to(device)
        mask     = mask.to(device)

        optimizer.zero_grad()
        outputs = model(features, src_key_padding_mask=mask)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, preds  = torch.max(outputs, 1)
        total_loss += loss.item() * features.size(0)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


# ── Evaluate (val / test) ─────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, criterion, desc="[Eval]"):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for features, labels, mask in tqdm(loader, desc=desc):
        features = features.to(device)
        labels   = labels.to(device)
        mask     = mask.to(device)

        outputs = model(features, src_key_padding_mask=mask)
        loss    = criterion(outputs, labels)

        _, preds  = torch.max(outputs, 1)
        total_loss += loss.item() * features.size(0)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


# ── Save checkpoint ───────────────────────────────────────────────────────────
def save_checkpoint(model, val_acc, epoch):
    state_dict = model.state_dict()
    if isinstance(model, nn.DataParallel):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    torch.save({
        "model":    state_dict,
        "acc":      val_acc,
        "epoch":    epoch,
        "wandb_id": wandb.run.id if wandb.run else None,
    }, CKPT_PATH)
    print(f"  💾 Checkpoint saved (val_acc={val_acc:.4f})")


# ── Load checkpoint ───────────────────────────────────────────────────────────
def load_checkpoint(model):
    if not os.path.isfile(CKPT_PATH):
        print("No checkpoint found — training from scratch.")
        return model, 0, 0.0

    print(f"Resuming from {CKPT_PATH} ...")
    ckpt       = torch.load(CKPT_PATH, map_location=device)
    state_dict = {k.replace("module.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state_dict)
    print(f"  → Resumed epoch {ckpt['epoch']}, best_acc={ckpt['acc']:.4f}")
    return model, ckpt["epoch"] + 1, ckpt["acc"]


# ── Main training loop ────────────────────────────────────────────────────────
def main():
    # Data
    train_loader, val_loader, test_loader = build_dataloaders()

    # Model
    model = AccidentDetector().to(device)
    model, start_epoch, best_acc = load_checkpoint(model)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    # Loss & Optimizer
    weights   = torch.tensor(CLASS_WEIGHTS).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6,
    )
    # Warm-up scheduler nếu resume
    for _ in range(start_epoch):
        scheduler.step()

    # Wandb
    ckpt_wandb_id = None
    if os.path.isfile(CKPT_PATH):
        ckpt_wandb_id = torch.load(CKPT_PATH, map_location="cpu").get("wandb_id")

    wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=f"lr{LEARNING_RATE}-bs{BATCH_SIZE}",
        id=ckpt_wandb_id,
        resume="allow" if start_epoch > 0 else None,
        config={
            "learning_rate":   LEARNING_RATE,
            "batch_size":      BATCH_SIZE,
            "num_epochs":      NUM_EPOCHS,
            "weight_decay":    WEIGHT_DECAY,
            "class_weights":   CLASS_WEIGHTS,
        },
    )

    # ── Training loop ──────────────────────────────────────────────────────────
    for epoch in range(start_epoch, start_epoch + NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion,
            epoch, start_epoch + NUM_EPOCHS,
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion,
            desc=f"Epoch {epoch+1}/{start_epoch + NUM_EPOCHS} [Val]",
        )
        scheduler.step()

        print(
            f"Epoch {epoch+1:>3} | "
            f"Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
            f"Val Loss={val_loss:.4f} Acc={val_acc:.4f}"
        )

        wandb.log({
            "train_loss": train_loss,
            "train_acc":  train_acc,
            "val_loss":   val_loss,
            "val_acc":    val_acc,
            "lr":         scheduler.get_last_lr()[0],
        })

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(model, val_acc, epoch)

    # ── Test ──────────────────────────────────────────────────────────────────
    print("\n--- Final Test ---")
    test_loss, test_acc = evaluate(model, test_loader, criterion, desc="[Test]")
    print(f"Test Loss={test_loss:.4f} | Test Acc={test_acc:.4f}")
    wandb.log({"test_loss": test_loss, "test_acc": test_acc})

    wandb.finish()


if __name__ == "__main__":
    main()
