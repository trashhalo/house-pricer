#!/usr/bin/env python3
"""
Load California Housing dataset from sklearn.
Target: median house value ($100K units).
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing


def main():
    print("Fetching California Housing dataset...")
    data = fetch_california_housing(as_frame=True)
    df = data.frame

    print(f"Loaded {len(df)} samples")
    print(f"Target (MedHouseVal): ${df['MedHouseVal'].min()*100:.0f}K - ${df['MedHouseVal'].max()*100:.0f}K")
    print(f"Features: {list(df.columns[:-1])}")

    # 80/20 split
    np.random.seed(42)
    mask = np.random.rand(len(df)) < 0.8
    train_df = df[mask].reset_index(drop=True)
    eval_df = df[~mask].reset_index(drop=True)

    train_df.to_csv("training_data.csv", index=False)
    eval_df.to_csv("eval.csv", index=False)
    print(f"\nSaved {len(train_df)} training, {len(eval_df)} eval examples")


if __name__ == "__main__":
    main()
