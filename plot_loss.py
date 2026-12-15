import argparse

import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--history", default="runs/gpt3/loss_history.csv")
parser.add_argument("--out", default="runs/gpt3/loss_curves.png")
args = parser.parse_args()

df = pd.read_csv(args.history)

plt.figure(figsize=(10, 6))
plt.plot(df["step"], df["train_loss"], label="Training Loss", color="blue", linewidth=2)
plt.plot(df["step"], df["val_loss"], label="Validation Loss", color="orange", linestyle="--", linewidth=2)

plt.title("GPT-3 Training Convergence Curves", fontsize=14, fontweight="bold")
plt.xlabel("Optimizer steps", fontsize=12)
plt.ylabel("Cross-Entropy Loss", fontsize=12)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(fontsize=12)

plt.savefig(args.out, dpi=300)
print(f"saved {args.out}")
