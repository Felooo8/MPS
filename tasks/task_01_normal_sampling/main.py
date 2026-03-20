from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mps.statistics import sample_standard_deviation, sample_variance

OUTPUT_PATH = Path(__file__).with_name("normal_histogram.png")
SAMPLE_SIZE = 100
REPETITIONS = 49
THEORETICAL_MEAN = 1.0
THEORETICAL_STD = 0.1
RNG_SEED = 42


def simulate_sample(sample_size: int = SAMPLE_SIZE, rng: np.random.Generator | None = None) -> tuple[np.ndarray, dict[str, float]]:
    rng = rng or np.random.default_rng()
    sample = rng.normal(THEORETICAL_MEAN, THEORETICAL_STD, sample_size)

    mean = float(np.mean(sample))
    std_dev = sample_standard_deviation(sample)
    variance = sample_variance(sample)
    within_two_std = float(np.mean((mean - 2 * std_dev < sample) & (sample < mean + 2 * std_dev)) * 100)

    metrics = {
        "mean": mean,
        "variance": variance,
        "mean_difference": abs(THEORETICAL_MEAN - mean),
        "variance_difference": abs(THEORETICAL_STD**2 - variance),
        "within_two_std_pct": within_two_std,
    }
    return sample, metrics


def save_histogram(sample: np.ndarray, output_path: Path = OUTPUT_PATH) -> None:
    fig, ax = plt.subplots()
    ax.hist(sample, density=True, bins=30)
    ax.set_title("Normal distribution sample")
    ax.set_ylabel("Probability density")
    ax.set_xlabel("x")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(RNG_SEED)
    first_sample, first_metrics = simulate_sample(rng=rng)
    percentages = [first_metrics["within_two_std_pct"]]

    for _ in range(REPETITIONS - 1):
        _, metrics = simulate_sample(rng=rng)
        percentages.append(metrics["within_two_std_pct"])

    save_histogram(first_sample)

    print(f"First sample mean difference: {first_metrics['mean_difference']:.6f}")
    print(f"First sample variance difference: {first_metrics['variance_difference']:.6f}")
    print(f"Computed sample variance: {first_metrics['variance']:.6f}")
    print(f"Average share within two standard deviations across {REPETITIONS} runs: {np.mean(percentages):.2f}%")
    print(f"Histogram saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
