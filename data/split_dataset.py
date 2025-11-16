import pandas as pd
from sklearn.model_selection import train_test_split
import os


os.makedirs("CSVs", exist_ok=True)

# Load the main dataset CSV
df = pd.read_csv("~/machine_vision/projects/bone_segmentation/data/CSVs/dataset.csv")

# Select the 50 test images → where masks are None
df_test = df[df['masks'].isna()].copy()

# Remaining images where masks exist
df_labeled = df[df['masks'].notna()].copy()

# Split remaining 100 labeled images → 80% train, 20% val
train_df, val_df = train_test_split(df_labeled, test_size=0.2, random_state=42)

# Save them to CSV files
df_test.to_csv("data/CSVs/test.csv", index=False)
train_df.to_csv("data/CSVs/train.csv", index=False)
val_df.to_csv("data/CSVs/val.csv", index=False)

print(" Split complete!")
print(f"Test: {len(df_test)} samples")
print(f"Train: {len(train_df)} samples")
print(f"Val: {len(val_df)} samples")
