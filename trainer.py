from args import get_args
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
from utils import dice_loss_from_logits, dice_score_from_logits, save_loss_curve


def train_model (model, train_loader, val_loader, device):
    args = get_args()

    
    # Create directory to save weights
    os.makedirs(args.out_dir, exist_ok=True)
    best_model_path = os.path.join(args.out_dir, "best_model.pth")

    bce = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay =args.wd)

    model.to(device)

    best_dice = 0.0 # Track best validation Dice

    train_losses = []
    val_losses = []
    val_dices = []
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        for data_batch in train_loader:
            images = data_batch['image'].to(device=device)
            masks= data_batch['masks'].to(device=device)

            optimizer.zero_grad()
            outputs = model(images)
            loss_bce = bce(outputs, masks)   # binary cross entropy
            # Note!
            loss_dice = dice_loss_from_logits(outputs, masks)
            loss = loss_bce + loss_dice

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)           # avg loss value
        train_losses.append(train_loss)

        # validation
        val_loss, val_dice = validate_model(model, val_loader, bce, device)
        val_losses.append(val_loss)
        val_dices.append(val_dice)

        print(f"Epoch {epoch+1}/ {args.epochs} | "
              f"Train loss {train_loss:.4f} | "
              f"Val loss {val_loss:.4f} | "
              f"Val Dice {val_dice:.4f}| ")
                #  Save best model

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), best_model_path)
            print(f" Best model updated (Dice={best_dice:.4f}) saved to {best_model_path}")

    save_loss_curve(train_losses, val_losses,val_dices, args.out_dir)
    print(f"\nTraining complete. Best Dice Score: {best_dice:.4f}")




def validate_model(model, val_loader, loss_fn, device):
    model.eval()
    val_loss = 0.0
    val_score = 0.0

    with torch.no_grad():
        for data_batch in val_loader:
            images = data_batch['image'].to(device)
            masks= data_batch['masks'].to(device)

            outputs = model(images)

            loss_bce = loss_fn(outputs, masks)                  # loss from binary cross entropy
            loss_dice = dice_loss_from_logits(outputs, masks)        # loss from dice_loss
            loss = loss_bce + loss_dice


            val_loss += loss.item()
            val_score += dice_score_from_logits(outputs, masks)

        val_epoch_loss = val_loss / len(val_loader)        # validation loss of entire each epoch
        val_epoch_dice = val_score / len(val_loader)

    return val_epoch_loss, val_epoch_dice











