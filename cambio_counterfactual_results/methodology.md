# A counterfactual Cambio caller

This prototype changes only the timing of a Cambio call. Draw source, card replacements, powers, gifts and match races continue to use the evolved policy.

## Learning an action from paired continuations

In 300 training games, three opponents came from the existing styles. The focal player played the evolved policy. At selected legal call opportunities, the recorder copied the entire physical round and independently resolved two continuations using the same state and pseudorandom streams.

- Call now and let the existing final-turn sequence run.
- Pass at this opportunity and let the same players decide what to do on later turns.

Both branches finished the round. If a unique winner existed after the 100-point trigger, the target gave the winner full credit. Otherwise a smooth forecast assigned an estimated future win share from the cumulative totals, with more uncertainty farther from the threshold. The regression target was the difference between the call and wait branch forecasts. A branch used the physical engine to move hidden cards, while the decision model received only public totals and the focal player's observation of card values, counts and positions. Thus the model learned from possible hidden outcomes without using hidden cards at inference.

## Evaluation

The gradient-boosted tree fitted 6,468 sampled call decisions. Three configurations differed in how much projected advantage was needed, or whether the new rule applied only when somebody was already at 65 or more. They were compared on 140 separate paired seeds. The winning configuration was frozen for 500 new matched games. The evolved control played the same seats against the same opponents with the same opening seeds. The physical and more-forgetful tables share reaction parameters and reachable geometry within each pair.

The forecast was a training heuristic. Reported outcomes are wins from fully played games under the real scoring threshold and tie rules. Paired bootstrap intervals describe uncertainty under the simulated opponents and table settings.

## Reproduction

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python cambio_counterfactual.py --training 300 --select 140 --test 500 --workers 1
```

Run `python cambio_counterfactual_diagnostics.py` to reproduce the separate 96-game interpretable decision diagnostic. This reports the same rollout utility target grouped by player observations and uses a whole-game bootstrap.

The fitted local model and the selected policy settings are included. To construct the policy from those files, call `cambio_counterfactual.load_policy()` from the project directory. Loading trained model files through joblib assumes those files are trusted.
