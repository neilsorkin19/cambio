# Evolutionary neural Cambio

## What learns

The model has 48 inputs, two ReLU hidden layers of 32 and 16 units, and three binary decision heads. Its inputs come from the acting player's view. They include estimated scores and known/unknown counts, cumulative totals, whose call is active, turn and seat, the public discard, the privately drawn card when applicable, and the number of unlocated clues. The network starts each decision afresh. Its inputs do not include hidden card faces or a private state that could preserve a forgotten position.

The model chooses the draw source, whether to keep a face-down draw, and whether to call Cambio. Rules enforce legality. The evolved rules player supplies the exact replacement slot, the power target and exchange, matching, and gift selection. This is a hybrid rather than a learner that controls every possible action.

## Stages and experiments

1. Collect game decisions from the previous evolved rules player at a physical table. Fit the network by supervised imitation.
2. Run seven generations of nine genomes. Each genome plays 80 full games on matched generation-specific deals. Mutations perturb network weights and biases. The three highest-win genomes survive into the next round, with score as the tie-breaker. The imitation net is always eligible.
3. Compare the finalists on a separate 200-deal playoff before choosing the final neural model. Freeze that model.
4. Compare the frozen model, the unmutated imitation model, the strongest previous rules player, and the original baseline. Each uses 500 matched game seeds per table setting. This compares policies in the same focal seat with the same opponents and first deal. Later decisions can send the games down different paths.
5. Run direct games with the evolved net, imitation net, evolved rules player and a rotating fourth specialist. A four-game block cycles all bots through all physical seats. The specialists in this direct test include three policies absent from the training opponents.

Game win is the selection objective. Training-generation wins are measured on different samples and should not be treated as a learning curve on a fixed test set. Test intervals resample paired seeds, and the aggregate interval retains the pairing across memory and timing settings. Direct games report descriptive rates from rotation blocks.

## Timing, memory and geometry

Seats are at (0, −0.52), (0.78, 0), (0, 0.52) and (−0.78, 0) metres around the table. A slot has a fixed position relative to its owner's seat. The discard pile sits at (0.16, −0.12). A timed nomination gets a simulated landing time from reaction delay and the two travel distances to the card and pile. Earlier private information subtracts 120 ms from a prepared action. Typical reaction is 180 ms with 32 ms noise, reach speed 2.4 m/s, and the power event is scheduled at 230 ms. Everyone gets the same parameters. Exact ties are random. The existing immediate Queen-follow-up rule still applies. This is an approximate landing-time race. It does not model collisions, hand trajectories, or actual physical claim time as a separate event.

The reference memory model retains own placements with probability 99% per four draws and other placements with probability 97% minus one percentage point per occupied card up to eight cards. A forgetting multiplier m raises the reference retention to the power m, so 3× decay gives about 80.4% retention for an opponent with four cards. Forgetting leaves possible positions for the remembered card. A new peek refreshes its placement. The perfect-memory setting uses a multiplier of zero. None of the timings or forgetting rates is calibrated to human data.

## Reproduce or change the dials

Run from the archive directory with Python, NumPy and Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python run_cambio_neural.py
OPENBLAS_NUM_THREADS=1 python cambio_neural_bouts.py
python report_cambio_neural.py
```

The bout runner accepts a custom pile location, four physical seat coordinates, mean reaction delay, reach speed, and forgetting multiplier. To preserve the published bout data, use a separate directory containing a copy of models.npz for custom runs.

```sh
python cambio_neural_bouts.py --output custom --games 640 --pile 0 0 --forgetting 1.5 --reaction-ms 220 --reach-speed 2
```
