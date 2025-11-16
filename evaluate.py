import os
import torch
import matplotlib.pyplot as plt
from datasets import Knee_dataset, read_xray, read_mask
from torch.utils.data import DataLoader
from model import UNetLext
from utils import dice_score_from_logits
import pandas as pd
from args import get_args

def evaluate(model, val_loader, device):
    model.eval()
    all_dice_scores = []

    with torch.no_grad():
        for data in val_loader:
            images = data['image'].to(device)
            masks = data['masks'].to(device)

            outputs = model(images)
            dice = dice_score_from_logits(outputs, masks)
            all_dice_scores.append(dice)

    avg_dice = sum(all_dice_scores) / len(all_dice_scores)
    print(f"Average Dice Score on Validation Set: {avg_dice:.4f}")
    return all_dice_scores

def visualize_predictions(model, dataset, device, num_samples=5, out_dir='predictions'):
    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    for i in range(num_samples):
        sample = dataset[i]
        image = torch.tensor(sample['image']).unsqueeze(0).to(device)
        mask = sample['masks'][0]  # remove channel dim

        with torch.no_grad():
            output = torch.sigmoid(model(image))[0,0]  # (H,W)

        pred_mask = (output > 0.5).cpu().numpy()

        plt.figure(figsize=(12,4))
        plt.subplot(1,3,1)
        plt.imshow(image[0,0].cpu(), cmap='gray')
        plt.title('X-ray')
        plt.axis('off')

        plt.subplot(1,3,2)
        plt.imshow(mask.cpu(), cmap='gray')
        plt.title('Ground Truth')
        plt.axis('off')

        plt.subplot(1,3,3)
        plt.imshow(pred_mask, cmap='gray')
        plt.title('Prediction')
        plt.axis('off')

        plt.savefig(os.path.join(out_dir, f'prediction_{i}.png'))
        plt.close()

    print(f"Saved {num_samples} predictions to {out_dir}")

if __name__ == "__main__":
    args = get_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load validation CSV
    val_set = pd.read_csv(os.path.join(args.csv_dir, 'val.csv'))
    val_dataset = Knee_dataset(val_set)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Initialize model
    model = UNetLext(input_channels=1, output_channels=1)
    best_model_path = os.path.join(args.out_dir, "best_model.pth")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.to(device)

    # Evaluate
    evaluate(model, val_loader, device)
    visualize_predictions(model, val_dataset, device, num_samples=5, out_dir=args.out_dir)
