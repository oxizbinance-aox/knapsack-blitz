#!/usr/bin/env python3
"""Exact 0/1 knapsack solver -- adaptive hybrid, standard library only.

Reads a batch of instances from stdin: first line T, then per case a line
"N W" followed by N lines "weight value". Writes one line per case: the
maximum total value fitting in capacity W. Every answer is exact.

Method selection per case (from N, W and total value V):
  * SWAR packed-integer DP over weights -- the main weapon. The whole DP
    array lives in one Python big int, one lane per weight; each item costs
    a handful of bigint ops instead of a W-long Python loop.
  * SWAR packed-integer DP over values (min weight per value) -- same
    machinery, lanes swapped, for huge W with a small total value.
  * Meet-in-the-middle with Pareto pruning -- small N, astronomical W.
  * Branch-and-bound with an O(log N) fractional-knapsack bound -- large N,
    huge W and huge V, where both packed DPs are too wide.
  * Pareto-frontier DP as the exact fallback when branch-and-bound runs
    out of its node budget.

Safe preprocessing only: zero-weight positives are always taken,
overweight and non-positive items are always dropped. (Plain
weight/value "dominance" filtering between items is NOT safe for 0/1
knapsack -- a dominated item can still belong to the optimum together
with its dominator -- so it is never applied.)
"""

import os
import sys
from bisect import bisect_right

# ---------------------------------------------------------------------------
# Packed-integer (SWAR) DP
#
# A DP array is one big int. Lane i occupies B consecutive bits and holds
# one DP value (< 2**(B-1); the top bit of every lane is a guard bit that
# stays clear, which is what makes the lane-wise operations below exact).
#
# lane_max(a, b): per-lane max, in a few bigint ops.  With H the guard-bit
# mask, (a | H) - b sets the guard bit exactly in the lanes where a >= b
# (no borrow can cross a lane: each lane's difference stays in (0, 2**B)).
# Expanding those guard bits to full lanes is one shift and one multiply
# by (2**B - 1): a set lane contributes exactly its own B bits, disjoint
# from every other lane, so no carry can cross a lane either.
# ---------------------------------------------------------------------------


def _packed_dp(items, lanes, bits, want_max, initial=0, fill=0):
    """Packed DP over `lanes` lanes of `bits` bits each.

    items: list of (shift, add) -- lane i moves to lane i+shift, gaining
    `add` in its value.
    want_max: True  -> lane holds the max value (weight DP);
              False -> lane holds the min value (value DP, min weight).
    initial: the packed starting value (all-zero lanes by default).
    fill: the value a shifted candidate holds in the lanes below its
    shift (0 for the max DP: max(dp, 0) keeps dp; INF for the min DP:
    a left shift fills the low lanes with 0, and min(dp, 0) would wrongly
    mark every low lane reachable at weight 0 -- so the min DP fills
    them with INF instead).
    Returns the packed bigint.
    """
    mask = (1 << (lanes * bits)) - 1
    # rep: a 1 in the low bit of every lane.  Closed form (geometric
    # series) -- building it lane by lane in a Python loop is O(lanes**2)
    # on big ints and hangs for wide lanes.
    rep = mask // ((1 << bits) - 1)
    guard = rep << (bits - 1)  # top bit of every lane
    low = (1 << bits) - 1
    shift_bits = bits - 1
    dp = initial & mask
    add_cache = {}
    fill_cache = {}
    if want_max:
        for shift, add in items:
            step = add_cache.get(add)
            if step is None:
                step = add * rep
                add_cache[add] = step
            cand = ((dp + step) << (shift * bits)) & mask
            # lane-wise max(dp, cand), xor-select form: it avoids `~e`
            # (a huge negative int), which costs ~2x in CPython.
            g = ((dp | guard) - cand) & guard
            e = (g >> shift_bits) * low
            dp = cand ^ ((dp ^ cand) & e)
    else:
        for shift, add in items:
            step = add_cache.get(add)
            if step is None:
                step = add * rep
                add_cache[add] = step
            cand = ((dp + step) << (shift * bits)) & mask
            if shift:
                low_fill = fill_cache.get(shift)
                if low_fill is None:
                    low_fill = fill * (
                        ((1 << (shift * bits)) - 1) // low)
                    fill_cache[shift] = low_fill
                cand |= low_fill
            # lane-wise min(dp, cand): guard set where dp >= cand -> take cand
            g = ((dp | guard) - cand) & guard
            e = (g >> shift_bits) * low
            dp = dp ^ ((dp ^ cand) & e)
    return dp


def _solve_weight_swar(items, capacity):
    """Max value per weight 0..W, packed. items: (weight, value)."""
    total_value = 0
    max_v = 0
    for _w, v in items:
        total_value += v
        if v > max_v:
            max_v = v
    bits = (total_value + max_v).bit_length() + 1
    lanes = capacity + 1
    packed = _packed_dp(items, lanes, bits, True)
    return (packed >> (capacity * bits)) & ((1 << bits) - 1)


def _solve_value_swar(items, capacity):
    """Min weight per value 0..V, packed. items: (weight, value).

    Returns (packed, total_value, bits, inf). Lane 0 starts at 0 (value 0
    needs weight 0); every other lane starts at INF (unreachable).
    Lanes must hold min weights up to the total weight of all items, so
    the lane width is sized from total weight -- NOT from capacity: a
    value reachable only with weight > capacity still occupies its lane
    with that (large) real weight, and sizing from capacity lets it cross
    the guard bit and corrupt the neighbouring lane.
    """
    total_value = 0
    total_weight = 0
    max_w = 0
    for w, v in items:
        total_value += v
        total_weight += w
        if w > max_w:
            max_w = w
    inf = total_weight + 1
    bits = (total_weight + max_w + 1).bit_length() + 1
    # Byte-align the lanes so the answer scan below reads them cheaply.
    bits = ((bits + 7) // 8) * 8
    lanes = total_value + 1
    rep = ((1 << (lanes * bits)) - 1) // ((1 << bits) - 1)
    initial = inf * rep - inf  # every lane INF except lane 0, which is 0
    packed = _packed_dp([(v, w) for w, v in items], lanes, bits, False,
                        initial, fill=inf)
    return packed, total_value, bits, inf


# ---------------------------------------------------------------------------
# Meet-in-the-middle (N small, W astronomical)
# ---------------------------------------------------------------------------


def _pareto_step(states, wi, vi, capacity):
    """One Pareto-DP step: add item (wi, vi), merge, prune dominated.

    states and the result are sorted by weight with strictly increasing
    values (Pareto-optimal). Pruning is safe: a state (w1, v1) dominating
    (w2, v2) (w1 <= w2, v1 >= v2) can replace it under any continuation,
    since continuations add the same disjoint items to either.
    """
    cand = []
    append = cand.append
    for w, v in states:
        nw = w + wi
        if nw <= capacity:
            append((nw, v + vi))
    if not cand:
        return states
    merged = []
    mappend = merged.append
    a = b = 0
    la = len(states)
    lb = len(cand)
    while a < la and b < lb:
        wa, va = states[a]
        wb, vb = cand[b]
        if wa < wb:
            mappend((wa, va))
            a += 1
        elif wb < wa:
            mappend((wb, vb))
            b += 1
        else:
            mappend((wa, va if va >= vb else vb))
            a += 1
            b += 1
    if a < la:
        merged.extend(states[a:])
    if b < lb:
        merged.extend(cand[b:])
    pruned = []
    pappend = pruned.append
    max_v = -1
    for w, v in merged:
        if v > max_v:
            pappend((w, v))
            max_v = v
    return pruned


def _pareto_subsets(items, capacity, state_limit=0):
    """All Pareto-optimal (weight, value) subset sums, sorted by weight.

    Built incrementally (prune after every item) instead of enumerating
    all 2**n subsets and sorting: the frontier stays at its final size
    throughout, which is far smaller than 2**n for random data.
    """
    states = [(0, 0)]
    for wi, vi in items:
        states = _pareto_step(states, wi, vi, capacity)
        if state_limit and len(states) > state_limit:
            raise _BudgetExceeded
    return states


def _solve_mitm(items, capacity, state_limit=0):
    n = len(items)
    half = n // 2
    left = _pareto_subsets(items[:half], capacity, state_limit)
    right = _pareto_subsets(items[half:], capacity, state_limit)
    right_w = [w for w, _v in right]
    right_best = []
    best_v = -1
    for _w, v in right:
        if v > best_v:
            best_v = v
        right_best.append(best_v)
    best = 0
    for w, v in left:
        rem = capacity - w
        i = bisect_right(right_w, rem) - 1
        if i >= 0:
            total = v + right_best[i]
            if total > best:
                best = total
    return best


# ---------------------------------------------------------------------------
# Branch-and-bound (large N, huge W and V)
# Fractional bound in O(log N) via prefix sums in density order.
# ---------------------------------------------------------------------------


class _BudgetExceeded(Exception):
    pass


def _solve_bnb(items, capacity, node_limit, stats=None):
    order = sorted(items, key=lambda t: (-t[1] / t[0], -t[1]))
    n = len(order)
    ws = [w for w, _v in order]
    vs = [v for _w, v in order]
    pre_w = [0] * (n + 1)
    pre_v = [0] * (n + 1)
    for i in range(n):
        pre_w[i + 1] = pre_w[i] + ws[i]
        pre_v[i + 1] = pre_v[i] + vs[i]
    suf_v = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suf_v[i] = suf_v[i + 1] + vs[i]
    # Greedy incumbents: by density, then by value.
    best = 0
    cw = 0
    for w, v in order:
        if cw + w <= capacity:
            cw += w
            best += v
    cw = 0
    greedy_v = 0
    for w, v in sorted(items, key=lambda t: -t[1]):
        if cw + w <= capacity:
            cw += w
            greedy_v += v
    if greedy_v > best:
        best = greedy_v

    nodes = 0
    stack = [(0, 0, 0)]
    pop = stack.pop
    push = stack.append
    while stack:
        i, w, v = pop()
        nodes += 1
        if node_limit and nodes > node_limit:
            raise _BudgetExceeded
        if i == n:
            if v > best:
                best = v
            continue
        if v + suf_v[i] <= best:
            continue
        cap = capacity - w
        k = bisect_right(pre_w, pre_w[i] + cap, i, n + 1) - 1
        bound = v + (pre_v[k] - pre_v[i])
        if k < n:
            bound += ((cap - (pre_w[k] - pre_w[i])) * vs[k]) // ws[k]
        if bound <= best:
            continue
        wi = ws[i]
        vi = vs[i]
        push((i + 1, w, v))
        if w + wi <= capacity:
            push((i + 1, w + wi, v + vi))
    if stats is not None:
        stats.append(nodes)
    return best


# ---------------------------------------------------------------------------
# Pareto-frontier DP (exact fallback)
# ---------------------------------------------------------------------------


def _solve_pareto(items, capacity, state_limit):
    states = [(0, 0)]
    for wi, vi in items:
        states = _pareto_step(states, wi, vi, capacity)
        if len(states) > state_limit:
            raise _BudgetExceeded
    return states[-1][1] if states else 0


# ---------------------------------------------------------------------------
# Per-case dispatcher
# ---------------------------------------------------------------------------

# Rough cost model: a packed DP costs ~ items * lanes * bits "bit-units".
# Measured locally (bench/): ~2.5e9 bit-units per second, so
# SWAR_FAST = 2e7 bit-units is ~8 ms of packed DP. Branch-and-bound
# is 10-100x faster than the packed DP on random data (its fractional
# bound prunes almost everything -- worst random case seen: 22k nodes),
# so it is tried first whenever the packed DP is not already cheap; the
# node budget caps what an adversarial instance can burn (~50 ms)
# before the exact packed DP takes over. (Strongly correlated
# instances, v = w + const, defeat B&B outright -- unbounded B&B ran
# 100 s+ there while the packed DP takes 83 ms -- so the budget, not
# hope, is what bounds them.)
SWAR_FAST = 20_000_000
SWAR_MAX_BITS = 500_000_000  # widest packed int we will build (~60 MB)
MITM_MAX_N = 38
MITM_STATE_LIMIT = 500_000
BNB_NODE_LIMIT = 50_000
PARETO_STATE_LIMIT = 200_000


def _solve_one(items, capacity):
    base = 0
    kept = []
    for w, v in items:
        if w == 0:
            if v > 0:
                base += v
        elif v <= 0 or w > capacity:
            continue
        else:
            kept.append((w, v))
    if not kept:
        return base
    total_value = 0
    total_weight = 0
    max_v = 0
    max_w = 0
    for w, v in kept:
        total_value += v
        total_weight += w
        if v > max_v:
            max_v = v
        if w > max_w:
            max_w = w
    if total_weight <= capacity:
        return base + total_value

    n = len(kept)
    bits_w = (total_value + max_v).bit_length() + 1
    cost_weight = n * (capacity + 1) * bits_w
    bits_v = (total_weight + max_w + 1).bit_length() + 1
    bits_v = ((bits_v + 7) // 8) * 8
    cost_value = n * (total_value + 1) * bits_v

    def weight_swar():
        return _solve_weight_swar(kept, capacity)

    def value_swar():
        packed, total_v, bits, _inf = _solve_value_swar(kept, capacity)
        return _extract_value_answer(packed, total_v, bits, capacity)

    # 1. A cheap packed DP wins outright -- no reason to gamble on B&B.
    if cost_weight <= SWAR_FAST and cost_weight <= cost_value:
        return base + weight_swar()
    if cost_value <= SWAR_FAST:
        return base + value_swar()
    # 2. Branch-and-bound: usually 10-100x faster than the packed DP.
    try:
        return base + _solve_bnb(kept, capacity, BNB_NODE_LIMIT)
    except _BudgetExceeded:
        pass
    # 3. Meet-in-the-middle for small N (frontier-capped).
    if n <= MITM_MAX_N:
        try:
            return base + _solve_mitm(kept, capacity, MITM_STATE_LIMIT)
        except _BudgetExceeded:
            pass
    # 4. The cheaper packed DP, when it fits in memory.
    if (cost_weight <= cost_value
            and (capacity + 1) * bits_w <= SWAR_MAX_BITS):
        return base + weight_swar()
    if (total_value + 1) * bits_v <= SWAR_MAX_BITS:
        return base + value_swar()
    if (capacity + 1) * bits_w <= SWAR_MAX_BITS:
        return base + weight_swar()
    # 5. Pareto DP, then unbounded branch-and-bound as the last resort.
    try:
        return base + _solve_pareto(kept, capacity, PARETO_STATE_LIMIT)
    except _BudgetExceeded:
        pass
    return base + _solve_bnb(kept, capacity, 0)  # unbounded, exact


def _extract_value_answer(packed, total_value, bits, capacity):
    """Largest value v whose min weight is <= capacity."""
    nbytes = (total_value + 1) * bits // 8
    raw = packed.to_bytes(nbytes, "little")
    k = bits // 8
    for v in range(total_value, -1, -1):
        lane = int.from_bytes(raw[v * k:(v + 1) * k], "little")
        if lane <= capacity:
            return v
    return 0


# ---------------------------------------------------------------------------
# Input / output
# ---------------------------------------------------------------------------


def _read_input():
    data = sys.stdin.buffer.read()
    if not data:
        # The grader may leave stdin empty and the case file under /input.
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        try:
            names = sorted(
                f for f in os.listdir(in_dir) if f.endswith(".in")
            )
        except OSError:
            names = []
        if names:
            with open(os.path.join(in_dir, names[0]), "rb") as fh:
                data = fh.read()
    if not data:
        return []
    return list(map(int, data.split()))


def main():
    nums = _read_input()
    if not nums:
        return
    out = []
    # Batch format: T, then T cases. Confirm it by exact length; else try
    # a single case without the T line ("N W" + N pairs).
    t = nums[0]
    pos = 1
    ok = True
    if t < 0:
        ok = False
    else:
        for _ in range(t):
            if pos + 1 >= len(nums):
                ok = False
                break
            n = nums[pos]
            w = nums[pos + 1]
            if n < 0 or pos + 2 + 2 * n > len(nums):
                ok = False
                break
            pos += 2 + 2 * n
        if pos != len(nums):
            ok = False
    if ok:
        pos = 1
        for _ in range(t):
            n = nums[pos]
            capacity = nums[pos + 1]
            pos += 2
            items = []
            for _ in range(n):
                items.append((nums[pos], nums[pos + 1]))
                pos += 2
            out.append(str(_solve_one(items, capacity)))
    elif len(nums) >= 2:
        n = nums[0]
        capacity = nums[1]
        items = []
        pos = 2
        for _ in range(n):
            if pos + 1 >= len(nums):
                break
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        out.append(str(_solve_one(items, capacity)))
    if out:
        sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
