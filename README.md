# Cambio

A four-player single-deck Cambio simulator and replay archive. The browser experience is playback-only: choose a recorded match, follow its actions from any player's seat, or enable X-ray to see every card.

## Replay a game locally

Serve the repository root with Python, then open the static replay page:

```sh
python -m http.server 8000
```

Visit <http://localhost:8000/docs/> and stop the server with `Ctrl+C` when finished. Choose a recorded game or follow the key moments in the knowledge-aware Jack chain and baseline replays. Press Space to play or pause, and use the arrow keys to step through actions.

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

## Public knowledge and missed matches

The `opening_aware` policy breaks equal-value swap ties toward cards their owners have not seen. The `pass_only` policy uses a different clue: after a clean single-card match window closes without a match, it lowers the weight of that rank for cards their owners had seen. The rank remains possible because players can forget or choose to pass. `pass_aware` combines both signals.

Run the variants alongside the arena strategies:

```sh
python cambio_arena.py --include-opening-aware
```

The focused evaluation uses 4,096 paired matches per policy at the physical table. Each policy takes every focal seat 1,024 times and faces the same three opponents: evolved, repeat-evolved, and cautious. Bootstrap intervals resample matched fixtures. The evaluation can be rerun with:

```sh
python cambio_knowledge_results/evaluate.py --games 4096 --workers 8
```

| Focal policy | Match wins | Change vs. evolved | Mean final score |
| --- | ---: | ---: | ---: |
| Evolved rules | 27.17% | — | 83.89 |
| Avoid cards their owner has seen on ties | 26.20% | −0.98 pp (95% CI −2.34 to +0.37) | 84.20 |
| Missed-match evidence only | **33.96%** | **+6.79 pp** (95% CI +5.05 to +8.40) | 81.14 |
| Both signals | 33.42% | +6.25 pp (95% CI +4.57 to +7.89) | **81.05** |

The missed-match signal helped in this matchup. Exposure tie-breaking alone did not improve the win rate, and adding it to pass evidence did not beat pass evidence by itself: the paired difference was −0.54 pp (95% CI −1.71 to +0.63). Average match length and failed-call rate stayed similar across all four policies, so the gain came from card decisions rather than a changed call threshold.

Missed-match clues are soft estimates. The engine only records them when a clean match window closes without a match or wrong grab, and only on cards their holders have seen. They are not hard exclusions. See the paired results in [summary.json](cambio_knowledge_results/summary.json), the fixture data in [matched_games.csv](cambio_knowledge_results/matched_games.csv), and the [evaluation script](cambio_knowledge_results/evaluate.py).

## Research notes

- [Game engine](cambio_engine.py) and [player policy](cambio_policy.py)
- [Memory model](cambio_positions.py) and [seat timing model](cambio_neural.py)
- [Strategy experiment findings](cambio_style_results/findings.md)
- [Public knowledge and missed-match study](cambio_knowledge_results/findings.md)
- [Neural tournament](cambio_neural_results/README.md)
- [Final league](cambio_final_results/findings.md)
- [Luck and skill study](cambio_luck_results/methodology.md)
