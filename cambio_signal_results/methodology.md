# Turn-one Cambio with both red Kings

This conditional experiment starts the nominated player in the opening seat of round one, with both red Kings in the two slots they can peek. The other 50 cards are uniformly shuffled. This tests a particular opening rather than counting how frequently the opening appears in ordinary four-player games. A given starter sees this exact pair once in 1,326 uniformly shuffled deals on average.

For each seed the opening deck order, opening actions, and all information available at the moment of the call are identical across four replays.

| Replay | Opening player's decision | Opponent behavior |
|---|---|---|
| Wait | Use the existing baseline timing policy | Baseline |
| Call, baseline | Call immediately when both peek slots still contain red Kings | Baseline already favors targeting a caller when candidate targets are tied |
| Call, strong-hand inference | Same immediate call | When evaluating a blind 10/Jack swap, opponents value an unknown caller slot at 3.5 points or the unseen-card mean, whichever is lower. They know the call is a signal of low cards, with no exact rank inference. |
| Call, known rule | Same immediate call | Opponents know the exact deterministic two-King rule and infer the two peeked positions. They use the estimated value and rank of those cards to choose swaps, King exchanges, and matching grabs. They follow the inferred positions through visible physical moves. |

The supplied signal belongs only to the opening turn of round one. All later rounds use baseline policies. The knowledge model has perfect recall. Reaction and reach are equal and instantaneous, with random public ties and the engine's fixed private-preview priority.

## Reading the results

Post-opening actual score is the simulator's retrospective total of the four cards or remaining slots after the common opening action. Post-opening estimate uses only the opening player's observations. A lead is the nearest rival's finalized round total minus the focal player's finalized round total, so positive numbers favor the focal player. Full-game wins measure the effect of changing the opening call for one round once. They do not measure repeating that strategy every round against an adapting table.

The sample is paired by seed, so uncertainty intervals bootstrap whole seeds. Intervals describe simulation variation under these modeled strategies. Opponents who know the rule represent a strong information benchmark. Seeing an early call in ordinary play may imply many different opening hands, represented here by the generic strong-hand response. Future rounds and turns can diverge after changed calls or swaps.

## Reproduce

```sh
python cambio_signal.py --samples 1800 --seed 15333 --workers 2
```

Outputs include one line per seed and scenario, paired summary metrics by visible post-opening strength, and retrospectively annotated traces from examples. Card rank IDs in the traces are in four-card groups from Ace to King, with suit order Hearts, Diamonds, Clubs, Spades. Seat and card-slot indices start at zero.
