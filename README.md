# House Pricer: Confidence Filtering with Mixture Density Networks

Your model already knows when it's wrong. This demo shows how to listen.

## The Problem

Most models give you one number: "this house is worth $250K." But not all predictions are equal — some the model is sure about, others it's guessing. A standard model treats every prediction the same. You can't tell the confident ones from the wild guesses.

## The Solution

A **Mixture Density Network** (MDN) predicts a distribution instead of a point. For each house, you get:

- **Prediction** (mu): the expected price
- **Confidence** (sigma): how sure the model is

Then **filter by confidence** — throw away the predictions where sigma is high. The remaining predictions are dramatically more accurate.

## Results

Predicting California median house values from 8 features:

| Keep % | Samples | RMSE | vs All |
|---|---|---|---|
| 100% | 4,127 | 0.521 | — |
| 90% | 3,714 | 0.437 | 16% better |
| 80% | 3,301 | 0.392 | 25% better |
| 70% | 2,889 | 0.353 | 32% better |
| 60% | 2,476 | 0.321 | 38% better |
| **50%** | **2,064** | **0.277** | **47% better** |

**47% better by just throwing away the bottom half.** The model already knew which predictions to trust.

### High confidence (model is sure)

| Actual | Predicted | Sigma | Error |
|---|---|---|---|
| 0.75 | 0.75 | 0.060 | 0.006 |
| 0.68 | 0.69 | 0.061 | 0.007 |

### Low confidence (model is guessing)

| Actual | Predicted | Sigma | Error |
|---|---|---|---|
| 0.68 | 5.42 | 7.389 | 4.747 |
| 1.62 | 3.35 | 7.389 | 1.729 |

## Quick Start

```bash
# Download California Housing dataset
uv run prepare_data.py

# Train: point model → MDN → confidence filtering analysis
uv run train_model.py

# Evaluate with W&B Weave
uv run eval.py
```

## How It Works

### Act 1: Standard Model

A normal neural network trained with MSE loss. One output per input. RMSE = 0.52 on holdout. No way to know which predictions to trust.

### Act 2: Mixture Density Network

Instead of predicting one number, the MDN predicts a **mixture of 3 Gaussians**:

```
P(price | features) = w1 * N(mu1, sigma1) + w2 * N(mu2, sigma2) + w3 * N(mu3, sigma3)
```

Each component has a weight, mean, and standard deviation. The model learns when to be confident (tight sigmas) and when to hedge (wide sigmas or multiple modes).

The overall prediction is the weighted mean. The overall confidence is the total standard deviation of the mixture.

### Act 3: Filter by Confidence

Sort predictions by sigma. Discard the high-sigma ones. What remains is much more accurate — not because the model got better, but because you stopped listening to it when it was uncertain.

## When to Use This

Confidence filtering helps whenever:

- **Not all predictions need to be acted on.** In trading, you only take trades above a confidence threshold. In medical screening, you flag low-confidence cases for human review.
- **The cost of a wrong prediction varies.** If being wrong is expensive, only act on high-confidence predictions.
- **Your data has hard-to-predict regions.** Some houses are in weird locations, some patients have unusual symptoms. The model can tell you when it's in unfamiliar territory.

## Applying to Your Own Data

### 1. Replace the dataset

Update `FEATURES` and `TARGET` in `train_model.py`. Any regression problem works.

### 2. Tune the MDN

- **`N_GAUSSIANS`**: 2-5 components. More = captures multi-modal targets. 3 is a good default.
- **Epochs**: MDN needs more training than point models (NLL loss is harder to optimize). Watch for the loss still dropping.

### 3. Choose your confidence threshold

The right threshold depends on your use case:
- **Keep 80%** for modest improvement with broad coverage
- **Keep 50%** for maximum accuracy on the predictions you keep
- Plot the keep% vs RMSE curve and pick the knee

### 4. What if there's no improvement?

If filtering doesn't help, your model has **uniform uncertainty** — it's equally (un)sure about everything. This means either:
- The problem is uniformly hard (unlikely)
- The MDN isn't learning useful uncertainty (try more components, more epochs, or a bigger encoder)

## Dataset

[California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) — 20,640 census block groups with 8 features (income, house age, rooms, population, location) and median house value.

## See Also

- [food-classifier](https://github.com/trashhalo/food-classifier) — Transfer learning with SetFit
- [concrete-strength](https://github.com/trashhalo/concrete-strength) — Hybrid modeling with PySR + transformer
- [wine-codebook](https://github.com/trashhalo/wine-codebook) — Learned codebooks as model x-ray glasses
