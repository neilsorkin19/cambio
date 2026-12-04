# Wider decisions and timed reactions in Cambio

The full search won **0 of 24** matches with two slots and **0 of 24** with four. Filtering remembered nonmatches still allowed blind guesses and produced the same win counts. Restricting grabs to remembered matches restored the rules player's win counts in both windows.

## What a slot means

After the discard, each eligible seat gets one opportunity per slot to pass or nominate an occupied card. If players compete, the existing reaction and reach model selects the first arrival. The engine resolves up to one grab and then opens the next slot with fresh observations. All players can reconsider after passing. A power resolves before the second slot, or before the only slot when the window length is one. The next draw waits for the window to close. The slots are ordered opportunities. Their count is independent of the millisecond delays used to rank competing grabs.

A wrong grab reveals the attempted card and draws a face-down penalty when one is available. To prevent an identical attempt from repeatedly consuming the window, the engine suppresses a wrong attempt by the same seat at the same slot against the same rank for the rest of that window.

## Paired pilot

Each row used the same 24 deals per window, rotating the focal seat and splitting the deals between physical and forgetful tables. The other seats played evolved, repeat evolved, and cautious rules. The search cap was 20 candidate evaluations per decision. Candidates use the same sampled hidden worlds within a decision. The evaluation estimates the chance of finishing lowest from immediate consequences and cumulative scores. Complete matches determine the reported wins.

| Policy choices | Wins, two slots | Wins, four slots | Wrong grabs, two / four | Milliseconds per turn, two / four |
| --- | ---: | ---: | ---: | ---: |
| Rules | 5 / 24 | 6 / 24 | 0 / 0 | 0.38 / 0.61 |
| At most two options per decision | 4 / 24 | 2 / 24 | 0 / 0 | 15.84 / 27.33 |
| Wider replacement slots only | 6 / 24 | 6 / 24 | 0 / 0 | 3.22 / 4.51 |
| Wider choices, including known wrong grabs | 0 / 24 | 0 / 24 | 508 / 814 | 20.94 / 41.89 |
| Wider choices, filtering known wrong grabs | 0 / 24 | 0 / 24 | 433 / 828 | 18.70 / 42.26 |
| Wider choices, remembered matches or pass | 5 / 24 | 6 / 24 | 0 / 0 | 16.94 / 28.03 |

The full-width setting searched draw source, replacement slot, power target, King exchange, and grab or pass. The action cap can limit coverage of large power and grab menus. At 20 candidate evaluations, a 17-action reaction menu gets one hidden world per action. A lucky match in that world can make a poor guess look good. On eight fresh deals per window, 34 of the unrestricted policy's 466 wrong grabs targeted cards the player remembered were wrong. The other wrong grabs occurred on hidden cards. Filtering known wrong grabs prevented deliberate penalties but still produced 491 wrong guesses in that diagnostic run.

The replacement-only setting won one more match on the two-slot table. The paired 95% bootstrap interval was −12.5 to +20.8 percentage points. All results for the remembered-match control also had intervals spanning zero.

## Compute cost

The rules-only timing control used 128 deals per setting. Its mean elapsed time was 0.25 ms per turn in the original engine, 0.33 ms with two slots, and 0.53 ms with four. Four slots roughly doubled the engine cost in this run. The unrestricted search averaged about 21 ms per turn with two slots and 42 ms with four on the CPU. It often lost much earlier, so per-turn time is a better comparison than time per match for this pilot. These runs used Python process workers.

The pilot separates the cost of waiting for reactions from the cost of searching each opportunity. It uses a short local forecast and fixed budget. Timing, additional samples per choice, and stronger estimates of the consequences of a blind grab remain separate experimental variables.

## Data

- [Run configurations](runs.json)
- [Rules-only timing control](timing_control.csv)
- [24-deal paired pilot](pilot.csv)
- [Remembered-match control on the same 24 deals](known_match_control.csv)
- [Eight-deal grab diagnostics](grab_diagnostics.csv)
