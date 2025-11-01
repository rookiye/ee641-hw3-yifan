"""
Training script for sorting classifier with different positional encodings.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import json
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import json

from model import create_model
from dataset import create_dataloaders


def train_epoch(model, dataloader, criterion, optimizer, device):
    """
    Train for one epoch.
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    progress = tqdm(dataloader, desc="Training")
    for batch in progress:
        sequences = batch['sequence'].to(device)
        labels = batch['label'].to(device)
        masks = batch['mask'].to(device)

        # Forward pass
        logits = model(sequences, masks)
        # Compute loss
        loss = criterion(logits, labels)
        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Update weights
        optimizer.step()

        # Compute accuracy
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{correct/total:.2%}'
        })

        total_loss += loss.item()

    return total_loss / len(dataloader), correct / total


def evaluate(model, dataloader, criterion, device):
    """
    Evaluate model.
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            sequences = batch['sequence'].to(device)
            labels = batch['label'].to(device)
            masks = batch['mask'].to(device)

            # Forward pass
            logits = model(sequences, masks)
            # Compute loss
            loss = criterion(logits, labels)

            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item()

    return total_loss / len(dataloader), correct / total


def plot_training_curves(history, save_path):
    """
    Plot training curves.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history['train_loss']) + 1)
    ax1.plot(epochs, history['train_loss'], label='Train')
    ax1.plot(epochs, history['val_loss'], label='Validation')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, history['train_acc'], label='Train')
    ax2.plot(epochs, history['val_acc'], label='Validation')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# extra function to  check why acc = 0.5
def sanity_overfit_one_batch(model, train_loader, device, steps=200, lr=3e-3):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    batch = next(iter(train_loader))
    x       = batch['sequence'].to(device)   # [B, L]
    y       = batch['label'].to(device)      # [B]
    mask    = batch['mask'].to(device)       # [B, L]
    lengths = batch['length'].to(device)     # [B]

    best_acc = 0.0
    for step in range(steps):
        logits = model(x, mask)              # [B, 2]
        loss = criterion(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            acc = (preds == y).float().mean().item()
            best_acc = max(best_acc, acc)

        if (step + 1) % 20 == 0:
            print(f"[sanity] step {step+1}/{steps}  loss={loss.item():.4f}  acc={acc:.2%}  best={best_acc:.2%}")

    print(f">>> Sanity overfit done. Best acc on this single batch: {best_acc:.2%}")

def cache_first_k_batches(loader, k, device):
    cached = []
    it = iter(loader)
    for _ in range(k):
        try:
            b = next(it)
        except StopIteration:
            break
        x = b["sequence"].to(device)
        y = b["label"].to(device)
        m = b.get("mask", None)
        if m is not None: m = m.to(device)
        cached.append({"sequence": x, "label": y, "mask": m})
    return cached

def log_pad_ratio(batch, prefix="train"):
    m = batch.get("mask", None)
    if m is None: return
    with torch.no_grad():
        valid = m.sum(dim=1).float()           
        L = m.size(1)
        ratio = (valid / L).mean().item()
        print(f"[{prefix}] pad_ratio(mean real/L)={ratio:.3f}  (L={L})")



def main():
    parser = argparse.ArgumentParser(description='Train sorting classifier')
    parser.add_argument('--encoding', choices=['sinusoidal', 'learned', 'none'],
                        required=True, help='Positional encoding type')
    parser.add_argument('--data-dir', default='data', help='Data directory')
    parser.add_argument('--output-dir', default='results', help='Output directory')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--d-model', type=int, default=128, help='Model dimension')
    parser.add_argument('--num-heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--num-layers', type=int, default=4, help='Number of encoder layers')
    parser.add_argument('--d-ff', type=int, default=512, help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--sanity', action='store_true',
                    help='Overfit a single batch to sanity-check learning signal')
    parser.add_argument('--sanity-kbatches', type=int, default=0,
                    help='If >0, cache the first K batches from train_loader and only train on them (repeat).')
    parser.add_argument('--log-pad-stats', action='store_true',
                    help='Log pad ratio per batch (real_tokens/seq_len) for debugging.')





    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)



    output_dir = Path(args.output_dir) / args.encoding
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training with {args.encoding} positional encoding")
    print(f"Output directory: {output_dir}")

    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_dir, args.batch_size
    )

    model = create_model(
        encoding_type=args.encoding,
        vocab_size=101,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        dropout=args.dropout
    ).to(args.device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Initialize optimizer (Adam recommended)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    # Initialize loss function (use nn.CrossEntropyLoss)
    criterion = nn.CrossEntropyLoss()

    if args.sanity:
        print("\n>>> Running single-batch sanity overfit ...")
        sanity_overfit_one_batch(model, train_loader, args.device,
                                steps=500, lr=1e-3)
        return  

    if args.sanity_kbatches > 0:
        print(f">>> Sanity-K mode: caching first {args.sanity_kbatches} batches ...")
        cached = cache_first_k_batches(train_loader, args.sanity_kbatches, args.device)
        if len(cached) == 0:
            print("No batch to cache; check your loader.")
            return
        model.train()
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr or 1e-3)
        best = 0.0
        steps = 0
        for epoch in range(args.epochs or 20):
            for b in cached:
                if args.log_pad_stats:
                    log_pad_ratio(b, prefix=f"train/e{epoch}")
                x, m = b["sequence"], b["mask"]
                if m is not None:
                    lengths = m.long().sum(dim=1)
                    Lb = int(lengths.max().item())
                    x = x[:, :Lb]
                    m = m[:, :Lb]

                logits = model(x, m)
                loss = criterion(logits, b["label"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                with torch.no_grad():
                    acc = (logits.argmax(-1) == b["label"]).float().mean().item()
                    best = max(best, acc)
                steps += 1
                if steps % 20 == 0:
                    print(f"[K={len(cached)}] e{epoch:02d} step{steps:04d}  loss={loss.item():.4f}  acc={acc*100:.2f}%  best={best*100:.2f}%")
        print(f">>> Done. Best acc on these {len(cached)} batches: {best*100:.2f}%")

        enc_dir = Path(args.output_dir) / args.encoding
        enc_dir.mkdir(parents=True, exist_ok=True)

        summary = {
            "mode": "sanity_kbatches",
            "K": len(cached),
            "epochs": args.epochs,
            "lr": args.lr,
            "best_acc": float(best),
            "total_steps": int(steps)
        }
        (enc_dir / "sanity_results.json").write_text(json.dumps(summary, indent=2))
        print(f"Saved results to {enc_dir / 'sanity_results.json'}")
        return



    # Initialize learning rate scheduler (ReduceLROnPlateau recommended)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, args.device
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, args.device
        )

        # Step learning rate scheduler (pass val_loss)
        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}")
        print(f"Val Loss:   {val_loss:.4f}, Val Acc:   {val_acc:.2%}")

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), output_dir / 'best_model.pth')
            print(f"Saved best model with validation accuracy: {val_acc:.2%}")

    model.load_state_dict(torch.load(output_dir / 'best_model.pth'))
    test_loss, test_acc = evaluate(model, test_loader, criterion, args.device)
    print(f"\nTest Loss: {test_loss:.4f}, Test Acc: {test_acc:.2%}")

    history['test_loss'] = test_loss
    history['test_acc'] = test_acc
    with open(output_dir / 'training_log.json', 'w') as f:
        json.dump(history, f, indent=2)

    plot_training_curves(history, output_dir / 'training_curves.png')
    print(f"\nTraining complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()
