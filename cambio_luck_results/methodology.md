# Luck and skill in Cambio

The test uses 640 independently seeded tables with one previously evolved rules bot and three copies of the original heuristic. The focal seat is balanced across the four positions. All seats share the same positional memory and physical timing model from the neural experiments. Deals, reaction noise and memory are sampled independently through the engine's separate random streams.

Each seed shares the same history across score limits of 50, 100, 200 and 400. The tested policies use the same strategy at every limit. The program records the first whole-round result after a limit is reached and continues through ties until the lowest total is unique. A separate 100-point replay replaces only the focal bot with the original heuristic, creating the four-equal-player control.

The table-wide win rate is the share of wins by the focal policy. The pairwise rate gives one point for beating a randomly selected rival's final score, half for a tie and zero for a loss. The program averages this across the three rivals in each game. The 95% intervals resample whole seeds. The stronger-player label refers to the tested policies, without making claims about human skill or a universal fraction of luck.

Run `OPENBLAS_NUM_THREADS=1 python cambio_luck.py` and `python report_cambio_luck.py` from the workspace.
