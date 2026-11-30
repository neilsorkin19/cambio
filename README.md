# Cambio

A four-player simulator for the single-deck Cambio house rules, with strategy experiments, position-based memory, physical reach timing, and an interactive game replay.

## Get started

From the repository root, use Python 3.12 and install the dependencies.

```sh
python -m pip install -r requirements.txt
python cambio_experiment.py --games 20 --output /tmp/cambio-smoke
```

## Explore the project

- [Interactive replay](cambio_replay/cambio-player-view.html) — open the file in a browser to play through a match from each player's perspective, including remembered cards, X-ray, and estimated odds.
- [Engine](cambio_engine.py) and [player policy](cambio_policy.py) — scoring, calls, card powers, and matching.
- [Memory](cambio_positions.py) and [physical timing](cambio_neural.py) — seat positions, reach timing, and placement forgetting.
- [Strategy experiments](cambio_style_results/findings.md), [neural tournament](cambio_neural_results/README.md), and [final league](cambio_final_results/findings.md).
- [Luck and skill study](cambio_luck_results/methodology.md) — how the stronger bot fared across different score limits.

The result directories contain the data and saved models used by the experiments. The replay estimates odds from each player's observed state. Tournament results measure performance against the simulated opponents.
