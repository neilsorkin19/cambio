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

## CUDA self-play league

Build from an **x64 Native Tools Command Prompt for Visual Studio** with the CUDA Toolkit on `PATH`. This example targets the RTX 3070. Adjust `sm_86` for other GPUs.

```cmd
nvcc -O3 -arch=sm_86 cambio_cuda_selfplay.cu -o cambio_cuda_selfplay.exe
python -m venv .venv
.venv\Scripts\python -m pip install numpy
.venv\Scripts\python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python run_cambio_cuda_selfplay.py --output work/cuda-league --epochs 100
```

| Each epoch | What happens |
| --- | --- |
| Self-play | The champion searches from one rotating seat per match. The other seats mix champion mirrors, earlier champions, and a frozen rules plus learned call hybrid. The simulator alternates two recall settings. |
| Search | The policy head supplies action priors. PUCT allocates continuations between the two root actions. It samples hidden cards from the acting player's information and uses the seated policies to play through to the end of the match. |
| Fit | CUDA trains on root visit fractions and whether that seat ultimately won the match. A rolling window supplies examples from recent epochs. |
| Arena | Challenger and champion take the same seat on fresh matched deals, surrounded by champion copies or a mixed table of frozen hybrid, tight call, and late red King agents. The challenger needs a positive one-sided 95% lower bound on the champion table and must stay within one percentage point on the mixed table. |

The network can learn drawing from the deck versus the discard, keeping versus discarding a draw, and calling versus waiting. The rules choose slots and handle powers and matching races. All agents get the exact public scoreboard before each round. In match training they also get each player's recent round win rate, call rate, early call rate and failed call rate. An early call is a completed call made by turn eight. Light and higher forgetting retain up to four and two completed rounds, respectively. Hidden cards and other players' private memories stay outside the policy inputs.

By default, arena agents play their network policies directly. Set `--arena-simulations 8` to give both focal agents search, or `--train-heads call` to train a hybrid with rule-based draw and keep decisions. Full-match continuations are more expensive than round search. Use `--objective round` to resume the earlier round-reward runs from their original replay data. To train for match wins from an old checkpoint, start a fresh output directory and bootstrap its weights. Rebuild both CUDA executables for the new checkpoint layout. The timed Python cross-check supports the older checkpoints without public history inputs.

The run saves each contender, its examples, and paired arena results. Open `learning_curve.csv` to compare epochs and `manifest.json` to find the current champion. Repeat the command with `--resume` and the same training settings to continue or extend a run. For a brief GPU check, use `--epochs 1 --games 48 --arena-games 48 --simulations 4 --fit-passes 1 --gpu-batch 64`.

The [100-epoch pilot](cambio_az_results/cuda_selfplay.md) includes a fresh comparison with the starting hybrid. Start a new league from its [promoted checkpoint](cambio_az_results/cuda_selfplay_champion.json) with `--bootstrap cambio_az_results/cuda_selfplay_champion.json --bootstrap-heads all`.

### Time limits and a wider arena

Add `--time-limit-seconds 3600` when starting or resuming training to finish the current epoch at the one-hour mark. Set `--epochs` above the expected final epoch. If you previously ran an extra evaluation on the next training seed blocks, reserve those blocks with `--skip-fixture-epochs` on the first resumed command.

Use `--expanded-league` to add opponents with tight, late King, greedy, immediate call, cautious call, and random decision policies to self-play. Each challenger starts from the current champion. To be promoted it must also meet a minimum result against the starting checkpoint on a second set of deals.

Build the wider league with the same compiler:

```cmd
nvcc -O3 -arch=sm_86 cambio_cuda_league.cu -o cambio_cuda_league.exe
.venv\Scripts\python run_cambio_cuda_league.py --run work/cuda-selfplay-100 --before model_0085.json --output work/cuda-wide-arena --seed 72865131 --pair-games 24576 --timed-games 3072
```

The league keeps the policies fixed and evaluates the trained checkpoint in two-seat matchups, a self mirror, and all lineups of four distinct agents. It rotates the seats, reverses clockwise arrangements, and balances two recall settings. Use `--alternate-run` to seat a promoted champion from a second training run. The optional timed comparison checks the checkpoints in the original Python engine against the missed-match clue reader, repeat-evolved policy, and scoreboard policy.

See the [one-hour continuation](cambio_az_results/cuda_selfplay_hour.md) for the full comparison across training settings and opponents.

See the [match-win training hour](cambio_az_results/cuda_match_win_hour.md) for a full-match self-play run using cumulative scores and bounded public history, its paired arena results, and an independent checkpoint holdout.

## Wider decisions and timed reactions

The experimental Python tournament compares wider action search with a smaller search and a rules policy on the same deals. Fixed reaction slots give each eligible player a choice to pass or attempt a grab. At most one grab resolves per slot. The next slot starts from the updated table, so a player can pass, see a play or power resolve, and react later. The next draw starts after the window closes.

An attempt can target an occupied card whose rank the player knows is wrong. Such an attempt uses the normal wrong-grab rule, including a face-down deck penalty when a card is available. Players only see their own observations during search. The simulator samples hidden cards and compares candidate actions across the same sampled worlds.

Run the paired pilot on eight CPU workers:

```powershell
python run_cambio_wide_search.py --output work/wide-pilot --games 24 --workers 8 --slot-counts 2,4 --budget 20 --seed 20261205
```

Each setting plays all 24 fixtures against the same three opponents and uses both memory profiles. The runner records match wins, timing, options evaluated, and attempted reactions. Use `--conditions` to select specific policies and `--rule-only --slot-counts 0,2,4` to compare timing with the original engine. See the [pilot results](cambio_wide_search_results/findings.md) for the measured costs and match outcomes.

The CUDA follow-up compares 0, 1, 2, 4, 8, and 16 slots on matched complete matches, then tests a full-match search that treats each replacement slot as its own candidate. Results and reproduction steps are in [the CUDA findings report](cambio_wide_search_results/cuda_slots/findings.md). Build `cambio_cuda_slots.cu` and `cambio_cuda_wide_search.cu` from a Visual Studio x64 developer prompt with `nvcc`; the first reproduces the slot sweep and the second accepts a packed checkpoint written with `run_cambio_cuda_selfplay.save_weights()`.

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
