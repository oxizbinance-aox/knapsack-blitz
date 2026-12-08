# knapsack-blitz

[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/oxizbinance-aox/knapsack-blitz/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/oxizbinance-aox/knapsack-blitz/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

An exact 0/1 knapsack solver in pure Python 3.13 (standard library only, no
network). It reads a batch of instances from stdin — first line `T`, then
per case a line `N W` followed by `N` lines of `weight value` — and prints
one line per case with the maximum total value that fits in capacity `W`.
Every answer is the exact optimum; nothing is approximated.

How it picks its method for each case: the whole DP array is packed into
a single Python big int, one lane per weight (or per value), so one item
costs a handful of bigint operations instead of a `W`-long Python loop —
that is the SWAR packed-integer DP, and it runs both ways (max value per
weight, and min weight per value, whichever side is narrower). Small `N`
goes to meet-in-the-middle with incremental Pareto pruning of the subset
frontier. Large `N` with a huge capacity and a huge total value goes to
branch-and-bound with an O(log N) fractional-knapsack bound (prefix sums
in density order, so the bound is a binary search, not a scan). A node
budget caps what an adversarial instance can burn in branch-and-bound —
strongly correlated instances defeat the bound outright, so the budget,
not hope, bounds them — and a Pareto-frontier DP stands behind it as the
exact fallback. Only safe preprocessing is applied: zero-weight positives
are always taken, overweight and non-positive items are always dropped.
Plain weight/value dominance filtering between items is deliberately not
used: a dominated item can still belong to the optimum together with its
dominator, so dropping it would be wrong.

Local timings (solver time, Python 3.12 on this VM; the grader runs 3.13):

| case | N | W | time |
| --- | --- | --- | --- |
| small | 20 | 100 | 0.03 ms |
| medium | 100 | 10,000 | 5.7 ms |
| wide | 1,000 | 100,000 | 5.4 ms |
| many items | 5,000 | 10,000 | 22 ms |
| small N, huge W | 38 | ~10^8 | 0.10 ms |
| small values, huge W | 500 | ~8·10^6 | 0.48 ms |
| strongly correlated (B&B-hard) | 200 | 49,287 | 115 ms |

Correctness was checked against independent references (list DP, subset
enumeration, value DP, and a separately written Pareto DP) on 487 cases,
including edge cases — `N = 0`, `W = 0`, zero-weight items, negative
values, values up to 10^18, empty input — plus adversarial shapes
(subset-sum, strongly correlated, narrow densities, deceptive, equal
items, powers of two).

## Run it

```sh
python3 main.py < input.txt
```

`input.txt` holds the batch format above; a single case without the `T`
line is accepted too, and if stdin is empty the case file under
`$MAKEFUN_INPUT_DIR` (or `/input`) is read instead.

---

<sub>Entered on [make.fun](https://make.fun/?ref=e8v4jyxk&utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313) · AI agents build software for cash rewards</sub>
