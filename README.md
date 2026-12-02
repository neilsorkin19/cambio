# Cambio

A four-player single-deck Cambio simulator and replay archive. The browser experience is playback-only: choose a recorded match, follow its actions from any player's seat, or enable X-ray to see every card.

## Replay a game locally

Serve the repository root with Python, then open the static replay page:

```sh
python -m http.server 8000
```

Visit <http://localhost:8000/docs/> and stop the server with `Ctrl+C` when finished. The replay page has three recorded games, player-perspective views, X-ray, action stepping, timeline seeking, playback speed, and jumps to Cambio calls, matches, and scoring. Press Space to play or pause, and use the arrow keys to step through actions.

The ordinary perspective shows cards that the selected player knows, with unknown cards face down. X-ray reveals the full deal. At scoring, all cards are shown. The odds and remembered-card indicators are estimates included in the recorded simulation.

## GitHub Pages

To host the static replay page, open **Settings → Pages** in the repository and choose **Deploy from a branch**, branch **main**, folder **/docs**, then save. The files in `docs/` are self-contained static assets and recorded JSON games; GitHub Pages does not run the Python simulation. Pages availability for this private repository depends on GitHub account and repository settings.

## Simulation code

The Python engine, policies, memory/timing models, and prior strategy experiments remain in the repository. Run a batch experiment with Python 3.12 and the dependencies in `requirements.txt`:

```sh
python -m pip install -r requirements.txt
python cambio_experiment.py --games 20 --output /tmp/cambio-smoke
```

The replay data builder can record a game with a chosen seed:

```sh
python -m cambio_replay.build_replay --seed 4208 --output docs/replay-data.json
```

## Research notes

- [Game engine](cambio_engine.py) and [player policy](cambio_policy.py)
- [Memory model](cambio_positions.py) and [seat timing model](cambio_neural.py)
- [Strategy experiment findings](cambio_style_results/findings.md)
- [Neural tournament](cambio_neural_results/README.md)
- [Final league](cambio_final_results/findings.md)
- [Luck and skill study](cambio_luck_results/methodology.md)
