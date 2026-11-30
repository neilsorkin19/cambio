# Residual neural league results

The selected model was g3-3. It uses the first evolved network for drawing and keeping cards, and the imitation network for calling Cambio. It adds learned offsets to the draw and keep decisions and gives the rules’ recommendation some weight when keeping cards and calling. The fixed rules choose slots, powers, and grabs.

Training ran 2,880 games. The frozen model won 48 of 160 playoff fixtures, tying another neural candidate on wins. The rules control won 53 of 160. The playoff chose among the neural candidates before the test.

## Independent fixed-opponent holdout

All four candidates played the same 480 fresh seeds, with 120 games of each table type. Each fixture used the same seat and opponents across candidates.

| Policy | Wins | Win share | Mean final total |
|---|---:|---:|---:|
| Evolved rules | 108 | 22.50% | 84.66 |
| First-generation neural | 131 | 27.29% | 84.19 |
| Imitation neural | 133 | 27.71% | 85.12 |
| Residual league neural | 127 | 26.46% | 84.32 |

The residual model gained 3.96 percentage points against the evolved rules in this league. The paired 95% interval was 0.00 to +7.71 points. Against the first-generation neural model, the change was −0.83 points, with an interval of −5.21 to +3.54. These tests show that the opponent lineup affects the ranking. The original imitation policy remains a strong comparator.

On the perfect-memory physical table the residual model won 37 of 120 games, the highest observed count among the four models. On the standard physical table it won 30, compared with 38 for the first-generation network. Each table-specific interval for the residual model against the rules included zero.
