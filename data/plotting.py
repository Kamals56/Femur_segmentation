import os
import pandas as pd
import matplotlib.pyplot as plt

folder = "CSVs"
files = ["train.csv", "val.csv", "test.csv", "dataset.csv"]
counts = {}

for f in files:
    path = os.path.join(folder, f)
    if os.path.exists(path):
        df = pd.read_csv(path)
        counts[f.split(".")[0]] = len(df)
    else:
        counts[f.split(".")[0]] = 0

plt.figure()
bars = plt.bar(counts.keys(), counts.values())
plt.ylabel("Number of samples")
plt.title("Dataset split counts")

# write numbers on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height, str(height), ha='center', va='bottom')

plt.show()
