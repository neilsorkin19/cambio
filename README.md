# Cambio

A four-player single-deck Cambio simulator and replay archive. The browser experience is playback-only: choose a recorded match, follow its actions from any player's seat, or enable X-ray to see every card.

## Replay a game locally

Serve the repository root with Python, then open the static replay page:

```sh
python -m http.server 8000
```

Visit <http://localhost:8000/docs/> and stop the server with `Ctrl+C` when finished. Choose a recorded game or follow the key moments in the Jack chain and baseline replays. Press Space to play or pause, and use the arrow keys to step through actions.

The ordinary perspective shows the selected player's knowledge. A punishment card arrives face down and can carry a memory label if the viewer tracked it from earlier. **Show who knows each card** draws lines from cards to the seats that remember them. **Reveal all** shows every card face. At scoring, all cards are shown.

## GitHub Pages

To host the static replay page, open **Settings → Pages** in the repository and choose **Deploy from a branch**, branch **main**, folder **/docs**, then save. The files in `docs/` are self-contained static assets and recorded JSON games; GitHub Pages does not run the Python simulation. Pages availability for this repository depends on GitHub account and repository settings.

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

## Position-aware blind swaps

The `opening_aware` policy prefers equally valued blind-swap targets whose owners have had no visible opportunity to see the card, then prefers cards fewer rivals have seen. It tracks the two opening peeks and visible peeks and transfers throughout the round. The `pass_aware` policy also lowers the weight of a rank when a clean match window closed without a match and the holder had seen the card. The rank remains possible because players can forget or choose to pass.

Run both variants alongside the existing arena strategies:

```sh
python cambio_arena.py --include-opening-aware
```

We tested four settings on 4,096 matched seeds each at the Python simulator’s physical table. The focal seat rotated, and all three opponents used the same evolved rules.

| Focal blind-swap strategy | Match wins | Change vs. evolved |
| --- | ---: | ---: |
| Evolved rules | 25.71% | |
| Exposure tie-break alone | 23.27% | −2.44 pp |
| Missed-match evidence alone | 29.61% | +3.91 pp |
| Both together | 31.13% | +5.42 pp |

The combined policy gained 5.42 percentage points over evolved (paired 95% interval +3.78 to +7.01) and 1.51 points over missed-match evidence alone (+0.27 to +2.71). The matches used seeds 5,000,000 through 5,004,095, with the focal seat equal to the zero-based fixture index modulo four.

## Research notes

- [Game engine](cambio_engine.py) and [player policy](cambio_policy.py)
- [Memory model](cambio_positions.py) and [seat timing model](cambio_neural.py)
- [Strategy experiment findings](cambio_style_results/findings.md)
- [Neural tournament](cambio_neural_results/README.md)
- [Final league](cambio_final_results/findings.md)
- [Luck and skill study](cambio_luck_results/methodology.md)
