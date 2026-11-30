# First neural Cambio tournament

The first experiment ran 14,400 full simulated games, including training and separate held-out tests. The hand-written evolved player provided imitation examples. Mutations changed the neural weights over seven generations, selecting for full-game wins. The network controlled draw source, keep or discard, and calling Cambio. The existing rules player handled matching, exact targets and punishment transfers.

| Held-out setting | Original rules | Evolved rules | Imitation net | Evolved net |
|---|---:|---:|---:|---:|
| Instant races, reference memory | 19.6% | 28.0% | 27.6% | 27.6% |
| Physical seats, reference memory | 24.0% | 28.6% | 31.0% | 26.8% |
| Physical seats, triple placement decay | 22.0% | 29.2% | 28.4% | 25.6% |
| Physical seats, perfect placement | 22.0% | 28.4% | 29.8% | 29.8% |
| Mean over settings | 21.9% | 28.6% | 29.2% | 27.5% |

Each cell uses the same 500 initial deals and focal seats. Overall, the evolved net was 1.1 percentage points behind evolved rules (paired 95% interval −3.8 to +1.5) and 1.75 points behind its own imitation starting point (−3.85 to +0.2). High win rates in some training generations did not carry over to the held-out games.

In 640 direct games, the strongest hand-written player won 174 (27.2%), imitation won 167 (26.1%), and the evolved net won 147 (23.0%). Three different hand-written specialists rotated through the fourth seat. Each four-game block rotated all four players through the physical seats.

The data support imitation as a competitive starting point. These mutations did not establish an improvement over it.
