import os
from args import get_args
import pandas as pd
import torch
from datasets import Knee_dataset
from torch.utils.data import DataLoader
from model import UNetLext
from trainer import train_model


def main(xray=None):
    args = get_args()

    #step 1 reading the csv files
    train_set = pd.read_csv(os.path.join(args.csv_dir, 'train.csv'))
    val_set = pd.read_csv(os.path.join(args.csv_dir, 'val.csv'))

    # step 2 preparing our dataset
    train_dataset = Knee_dataset(train_set)
    val_dataset = Knee_dataset(val_set)

    # step 3 initializing the dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # step 4 Initializing the model
    model = UNetLext(input_channels=1,
                     output_channels=1,
                     pretrained=False,
                     path_pretrained=" ",
                     restore_weights=False,
                     path_weights=""
                     )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_model(model, train_loader, val_loader, device)


if __name__ == "__main__":
    main()

