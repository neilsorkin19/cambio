# Cambio competition bundle

This bundle contains the original four-player engine, the placement-memory and physical-seat models, trained neural weights, policy challengers, and reproducible tournaments. Launch commands use the bundle directory as the working directory.

## Original neural experiment

Use `python run_cambio_neural.py`, `python cambio_neural_bouts.py`, and `python report_cambio_neural.py` to recreate the first experiment. See `methodology.md` in this directory for the seat, reach, reaction and memory assumptions.

## Second round and independent final league

The subsequent policy experiments are in their own directories. The final league first rotates new challengers and fixed controls around the physical table. It then takes the top new challenger and replays fresh deals with either the challenger or the prior evolved rules player in the same focal seat. Selection uses the first stage only.

Dependencies are Python, NumPy, Matplotlib and scikit-learn (including joblib). The CPU runs used single-threaded numerical routines inside each game worker.

```sh
OPENBLAS_NUM_THREADS=1 python cambio_neural_league.py
OPENBLAS_NUM_THREADS=1 python cambio_counterfactual.py --training 300 --select 140 --test 500 --workers 1
OPENBLAS_NUM_THREADS=1 python run_cambio_belief.py --games 120 --workers 1
OPENBLAS_NUM_THREADS=1 python cambio_final_league.py \
   --candidate 'Residual neural=cambio_neural_league:load_league_policy' \
   --candidate 'Belief caller=cambio_belief:make_belief:calls' \
   --candidate 'Rollout caller=cambio_counterfactual:load_policy'
python report_cambio_final.py
```
