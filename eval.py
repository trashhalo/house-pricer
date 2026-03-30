#!/usr/bin/env python3
"""
Weave evaluation for house-pricer MDN model.
Shows confidence filtering in action.
"""

import asyncio
import numpy as np
import pandas as pd
import torch
import weave

from train_model import PointModel, MDN, FEATURES, TARGET, N_GAUSSIANS

# Load models
checkpoint = torch.load("house-model/models.pt", weights_only=True)

POINT_MODEL = PointModel(n_features=len(FEATURES))
POINT_MODEL.load_state_dict(checkpoint["point_state"])
POINT_MODEL.eval()

MDN_MODEL = MDN(n_features=len(FEATURES), n_gaussians=N_GAUSSIANS)
MDN_MODEL.load_state_dict(checkpoint["mdn_state"])
MDN_MODEL.eval()

SCALER_MEAN = checkpoint["scaler_mean"]
SCALER_SCALE = checkpoint["scaler_scale"]


def _scale(vals):
    return (vals - SCALER_MEAN) / SCALER_SCALE


@weave.op()
def predict_house(**kwargs) -> dict:
    vals = np.array([kwargs[f] for f in FEATURES], dtype=np.float32)
    x = torch.tensor(_scale(vals), dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        point_pred = float(POINT_MODEL(x)[0])
        mdn_pred, mdn_sigma = MDN_MODEL.predict(x)

    return {
        "point_prediction": round(point_pred, 3),
        "mdn_prediction": round(float(mdn_pred[0]), 3),
        "confidence_sigma": round(float(mdn_sigma[0]), 3),
    }


@weave.op()
def scorer(MedHouseVal: float, output: dict) -> dict:
    point_err = abs(MedHouseVal - output["point_prediction"])
    mdn_err = abs(MedHouseVal - output["mdn_prediction"])
    return {
        "point_error": round(point_err, 4),
        "mdn_error": round(mdn_err, 4),
        "sigma": output["confidence_sigma"],
        "mdn_wins": mdn_err < point_err,
    }


async def main():
    weave.init("house-pricer")

    eval_df = pd.read_csv("eval.csv")
    eval_data = eval_df.to_dict("records")
    print(f"Loaded {len(eval_data)} evaluation examples")

    evaluation = weave.Evaluation(
        dataset=eval_data,
        scorers=[scorer],
        name="house-pricer-eval",
    )

    results = await evaluation.evaluate(predict_house)

    print("\n" + "=" * 60)
    print(f"Results: {results}")
    print("View detailed results in W&B Weave dashboard")


if __name__ == "__main__":
    asyncio.run(main())
