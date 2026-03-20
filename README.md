# MPS — Statistical Methods in Python

This repository contains five Python implementations of probability and statistics exercises completed as part of the **Theory of Probability and Statistics** course at **Warsaw University of Technology**.

The focus is on clear implementations of core statistical methods — simulation, correlation analysis, linear regression, exponential regression, and multiple regression — with each task producing numerical results and visualizations.

## Implemented tasks

1. **Normal sampling simulation** — compare empirical mean and variance with a theoretical normal distribution and estimate the share of values within two standard deviations.
2. **Simple linear regression** — fit a line, compute correlation and \(R^2\), and make a point prediction.
3. **Model comparison** — compare linear and quadratic regression on the same dataset.
4. **Exponential regression** — fit an exponential decay model by linearizing the response.
5. **Multiple linear regression** — compare single-variable regressions with a two-predictor regression model.

## Tech stack

- Python 3.10+
- NumPy
- Matplotlib
- Pytest for lightweight validation

## Project structure

```text
.
├── mps/
│   └── statistics.py              # shared statistical helpers
├── tasks/
│   ├── task_01_normal_sampling/
│   ├── task_02_simple_linear_regression/
│   ├── task_03_model_comparison/
│   ├── task_04_exponential_regression/
│   └── task_05_multiple_regression/
├── tests/
│   └── test_statistics.py
├── requirements.txt
└── README.md
```

Each task directory contains a `main.py` script and saves its generated plots into the same folder.

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run individual tasks as Python modules from the repository root:

```bash
python -m tasks.task_01_normal_sampling.main
python -m tasks.task_02_simple_linear_regression.main
python -m tasks.task_03_model_comparison.main
python -m tasks.task_04_exponential_regression.main
python -m tasks.task_05_multiple_regression.main
```

Each script prints the computed metrics to the terminal and saves the generated figures into its task folder.

## Implementation notes

- Shared statistical helpers are collected in `mps/statistics.py` to keep the task scripts focused on the underlying methods.
- Plots are saved using Matplotlib's non-interactive backend so the scripts can run in headless environments.
- The repository is intentionally lightweight and centered on the exercise implementations themselves.

## Validation

Run the test suite with:

```bash
pytest
```

## Data and assumptions

- The datasets used here come directly from the assignment prompts and are therefore fixed and intentionally compact.
- The repository focuses on transparent implementations of the required methods rather than a broader statistical toolkit.
- The simulation task uses a fixed random seed so its results are reproducible.
