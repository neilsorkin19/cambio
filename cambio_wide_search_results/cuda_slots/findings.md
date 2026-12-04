# CUDA reaction slots and wider action search

## Reaction-window sweep

The RTX 3070 evaluated **1,179,648 complete matches**: 16,384 matched fixtures for each of 12 focal tactics at 0, 1, 2, 4, 8, and 16 slots. The same fixture seeds, focal seats, and two memory settings were used at each width. The zero-slot control retained the CUDA simulator's original event-driven reaction loop. Each fixed slot re-evaluates all players' known-match nominations; at most the fastest one resolves before the next slot. A Queen peek is visible before the second slot, or before the first when there is only one.

The runner checked host/CUDA parity on 128 fixtures per tactic and slot count, including the new reaction counters. The full batch took **10.38 seconds** on the RTX 3070 Laptop GPU. Compact, paired results are in [slot_summary.csv](slot_summary.csv) and [slot_summary.json](slot_summary.json). The raw per-match CSV was about 75 MB and was kept outside the Git repository.

| Tactic | Wins in 16,384 matches at 4 slots | Change vs. rules | Paired 95% interval |
| --- | ---: | ---: | ---: |
| Rules | 4,147 (25.31%) | — | — |
| Learned call | 4,524 (27.61%) | +2.30 pp | +1.64 to +2.95 pp |
| Use a 7–9 peek over a known high-card replacement | 4,266 (26.04%) | +0.73 pp | +0.37 to +1.09 pp |
| Pass on a late match | 4,200 (25.63%) | +0.32 pp | +0.09 to +0.56 pp |
| Automatically grab late matches | 2,929 (17.88%) | −7.43 pp | −8.09 to −6.76 pp |

**Four slots were already enough for this simulator and policy set.** Across 196,608 paired tactic/fixture rows, increasing from 4 to 8 changed zero measured wins, final scores, margins, round counts, calls, failed calls, or successful grabs. Increasing 8 to 16 also changed none. No successful grab occurred after slot four, and none occurred after slot eight. At eight slots, 7.72 of the 8 opportunities per reaction window were empty on average; at sixteen, 15.72 were empty.

The fixed windows did change the event-driven control's sequence and small score outcomes, but did not measurably improve match wins. Against the original event-driven control, the rules policy's win rate changed by +0.16 pp (95% paired interval −0.53 to +0.82). The learned-call policy changed by −0.21 pp (−0.82 to +0.38). The 4-slot rules hand had 0.25 fewer average match points than the event-driven control, a small score change that did not translate to more wins.

## What this says about the slot count

The concern that four windows cut off useful reactions is not supported in this CUDA batch: the model usually had no eligible known match to make even in the first window, and all useful matches had resolved before the fifth. More slots make sense only if the policy can create new opportunities later, such as a player revising an earlier pass after an intervening action, or if reactions include deliberate guesses. The current CUDA nomination policy does neither: it proposes remembered rank matches only. The Python timed engine permits any occupied target, but blind or known-wrong grabs have been very damaging in its wider-search pilot.

## Action-space size

The CUDA search previously reduced the keep decision to two choices: discard the drawn card or replace the estimated worst slot. The experimental wider search now considers the discard plus every occupied slot as separate actions, and runs full-match continuations for those candidates. With four live own slots, that is five root actions; transferred cards can make the hand and menu larger. Other turn choices remain conditional: drawing can have two sources; a 10/J swap or King exchange has up to 48 target-slot pairs plus pass with four cards in hand; a Queen can peek at up to 12 opponent cards plus pass; each reaction window can expose up to 16 card targets plus pass. These are not all available on every turn, and blindly multiplying the maxima would overstate the real tree.

The one-step turn menus are small enough to enumerate. The expensive part is estimating each choice under hidden cards and future rounds. A full-match rollout per option costs much more than scoring one hand; slot count itself was cheap on CUDA.

### Paired full-match wider-choice pilot

The CUDA checkpoint played 512 matched fixtures at four reaction slots. For each fixture, one copy used the established binary keep search (discard the draw or replace the estimated worst card); the paired copy searched the discard plus every occupied own slot. Both used an eight-evaluation budget against the same three direct-play copies of the checkpoint, raised to one evaluation per action if a menu was larger than the budget. Seats and the two forgetting settings were balanced. This expanded search averaged 4.20 legal actions and 8.00 evaluations over 27.28 keep decisions per match. All 1,024 matches completed without invalid states; the run took 1,045 seconds on CUDA.

| Search | Match wins | Win rate |
| --- | ---: | ---: |
| Binary keep choice | 79 / 512 | 15.43% |
| Discard plus all occupied slots | 62 / 512 | 12.11% |

The wider search won 46 paired fixtures and lost 63. Its estimated change was **−3.32 percentage points**, with a paired 95% bootstrap interval of **−7.42 to +0.59 points**. This gives no evidence that searching every replacement slot improves match wins at an eight-evaluation budget. The point estimate favors the narrower choice, but the interval still allows a small gain. With a fixed budget, opening more children leaves less evidence per choice; a larger budget would be a separate test.

This is a targeted test of replacement choices. Power targets and reactions still use the CUDA simulator's known-match rules. Those menus can be much larger: a 10/J swap or King exchange can have 48 target-slot pairs plus pass in an ordinary four-card hand, and each reaction slot can offer up to 16 occupied-card targets plus pass. A practical search can enumerate these legal actions but grow the tree gradually as a state is visited more often (progressive widening), rather than evaluating every combination up front. For one player, four reaction slots by themselves expose up to 17⁴ = 83,521 possible target/pass sequences in the loose initial-hand upper bound; in these games almost all such opportunities were empty or ineligible.

## Reproduction

From a Visual Studio x64 developer prompt with CUDA on `PATH`:

```powershell
python export_cambio_cuda_weights.py cambio_az_results/model_100.json work/cambio_call100.bin
nvcc -O3 --fmad=false -arch=sm_86 -Xcompiler=/O2 cambio_cuda_slots.cu -o work/cambio_cuda_slots.exe
work/cambio_cuda_slots.exe 16384 892624713 work/cambio_call100.bin work/cuda_slots.csv 0,1,2,4,8,16 0
python summarize_cambio_cuda_slots.py work/cuda_slots.csv cambio_wide_search_results/cuda_slots
```

To reproduce the wider-choice pilot, pack one checkpoint into all four model seats, then compile and run its paired full-match evaluator:

```powershell
python -c "from pathlib import Path; from run_cambio_cuda_selfplay import PolicyValue, save_weights, ALL_HEADS; model=PolicyValue.load('cambio_az_results/cuda_selfplay_champion.json'); save_weights(Path('work/cambio_search.bin'), [(model, ALL_HEADS)] * 4)"
nvcc -O3 --fmad=false -arch=sm_86 -Xcompiler=/O2 cambio_cuda_wide_search.cu -o work/cambio_cuda_wide_search.exe
work/cambio_cuda_wide_search.exe 512 92746133 8 16 work/cambio_search.bin 4 work/wide_search.csv
python summarize_cambio_cuda_wide.py work/wide_search.csv work/wide_search_summary.json
```

The original rule engine and replay behavior are unchanged when slot count is zero. Fixed windows are an experimental setting in the CUDA research simulator, not a proposed change to the browser game.
