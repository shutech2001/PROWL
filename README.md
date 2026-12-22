# PROWL

Materials for "**[PAC-Bayesian Reward-Certified Outcome Weighted Learning](https://arxiv.org/abs/2604.01946)**".

## What is This Repository?

This repository provides a Python implementation of PROWL and scripts to reproduce the simulations and the ELAIA-1 trial analysis reported in the paper.
PROWL extends outcome weighted learning to settings where the recorded reward may overstate the target reward.
Given a valid lower bound on the target reward, PROWL constructs simultaneous PAC-Bayesian lower confidence bounds on the target values of individualized treatment rules.
It maximizes these bounds separately over deterministic candidate rules and their randomized mixtures.
The resulting finite-sample bounds remain valid after selection.

## How to use

### Setup

With Python 3.13 and Poetry installed, run these commands from the repository root.

```sh
poetry install
```

### Simulations

The simulations require no external data.

```sh
poetry run python -m experiments.run --experiment simulation --workers 4
```

Use `--workers` to change the number of parallel processes.

### ELAIA-1 analysis

The repository does not include the ELAIA-1 trial data.
Save the deidentified CSV at `real_world/AKI-alert-trial/ELAIA-1_deidentified_data_10-6-2020.csv` without changing the row order.

```sh
poetry run python -m experiments.run --experiment elaia
```

To run both analyses, use `poetry run python -m experiments.run`.

## Citation

```bibtex
@article{ishikawa2026pac,
    author = {Ishikawa, Yuya and Tamano, Shu},
    journal= {arXiv preprint arXiv:2604.01946},
    title  = {{PAC-Bayesian} Reward-Certified Outcome Weighted Learning},
    year   = {2026},
}
```

## Contact

For questions, contact [tamano-shu212@g.ecc.u-tokyo.ac.jp](mailto:tamano-shu212@g.ecc.u-tokyo.ac.jp).
