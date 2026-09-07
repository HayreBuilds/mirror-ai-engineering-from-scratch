import pandas as pd
import re

rows = []
with open("train.log") as f:
    for line in f:
        m = re.match(r"epoch (\d+) loss: ([\d.]+) lr: ([\d.]+)", line)
        if m:
            rows.append({
                "epoch": int(m.group(1)),
                "loss": float(m.group(2)),
                "lr": float(m.group(3)),
            })

df = pd.DataFrame(rows)
print(df.head())
print(f"Min loss: {df['loss'].min()} at epoch {df.loc[df['loss'].idxmin(), 'epoch']}")

df.to_csv("train_data.csv", index=False)
df.to_parquet("train_data.parquet", index=False)

import os
csv_size = os.path.getsize("train_data.csv")
pq_size = os.path.getsize("train_data.parquet")
print(f"CSV: {csv_size} bytes, Parquet: {pq_size} bytes")

def moving_average(values, window=5):
    result = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        chunk = values[start:i+1]
        result.append(sum(chunk) / len(chunk))
    return result

print(moving_average(df["loss"].tolist()))
