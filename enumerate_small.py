"""Small-market census. Quotient repeated persons and permuted empty targets.

Positive-load vertices are labelled by their index within a descending integer
partition (isomorphic ties may still be counted). People with the same origin
are interchangeable for welfare and feasibility. Empty targets are canonically
labelled by their incoming multiplicity columns in non-increasing lexicographic
order. The generator retains only the necessary final-load condition for
strictly optimal binary menus. No floating-point arithmetic is used.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement
from pathlib import Path
import json
import csv
import sys
from time import perf_counter
from gate import simple, peel, check, check_core

HERE = Path(__file__).resolve().parent


def partitions(n, top=None):
    if n == 0:
        yield ()
    else:
        for i in range(min(top or n, n), 0, -1):
            for tail in partitions(n-i, i):
                yield (i,) + tail


def eligible(initial):
    """Generate move profiles S with d_a>d_b and c_a>=c_b on every move."""
    m = len(initial)
    prev = [sum(initial)] * m
    arrives = [0] * m

    # Each empty-column state is (arrivals, smallest final load among senders,
    # start of new group of distinguishable prefixes). A new row of counts
    # must be decreasing within each tied class of previous column prefixes.
    def distribute(count, empty, src_final, j=0, upper=0):
        if j == len(empty):
            for parts in partitions(count, src_final):
                if parts and parts[0] > src_final:
                    continue
                suffix = tuple((x, src_final, i == 0 or parts[i-1] != x)
                               for i, x in enumerate(parts))
                yield suffix, parts
            return
        old, lim, head = empty[j]
        cap = min(count, lim-old, max(0, src_final-old))
        if not head:
            cap = min(cap, upper)
        for x in range(cap, -1, -1):
            col = (old+x, min(lim, src_final) if x else lim, head or x != upper)
            for tail, nums in distribute(count-x, empty, src_final, j+1, x):
                yield (col,) + tail, (x,) + nums

    def walk(a, empty, moves):
        if a == m:
            yield moves
            return
        opts = tuple(b for b in range(a+1, m) if initial[b] < initial[a])
        for k in range(initial[a]+1):
            end = initial[a] - k + arrives[a]
            if end > prev[a] or (k and end == 0):
                continue
            for real in range(k+1 if opts else 1):
                for targets in combinations_with_replacement(opts, real):
                    counts = Counter(targets)
                    if any(arrives[b]+z > min(prev[b], end) for b, z in counts.items()):
                        continue
                    saved = {b: prev[b] for b in counts}
                    for b, z in counts.items():
                        arrives[b] += z
                        prev[b] = min(prev[b], end)
                    front = moves + tuple((a, b) for b in targets)
                    if k == real:
                        yield from walk(a+1, empty, front)
                    else:
                        for new, nums in distribute(k-real, empty, end):
                            next_moves = front + tuple((a, m+b) for b, z in enumerate(nums)
                                                        for _ in range(z))
                            yield from walk(a+1, new, next_moves)
                    for b, z in counts.items():
                        arrives[b] -= z
                        prev[b] = saved[b]
    yield from walk(0, (), ())


def table(loads, moves, p=Fraction(1, 2)):
    """Exact F values for all subplans, scaled by denominator(p)^n."""
    n = sum(loads.values())
    denom, miss = p.denominator, p.denominator-p.numerator
    scale = denom**n
    f = [scale-miss**k*denom**(n-k) for k in range(n+1)]
    ans = []
    for mask in range(1 << len(moves)):
        d = Counter(loads)
        for j, (a, b) in enumerate(moves):
            if mask >> j & 1:
                d[a] -= 1
                d[b] += 1
        ans.append(sum(f[x] for x in d.values()))
    return ans, scale


def census(n, log, cross=True):
    stat = Counter()
    sample = {}
    for initial in partitions(n):
        d = dict(enumerate(initial))
        for moves in eligible(initial):
            stat['terminal_candidates'] += 1
            sol = simple(d, moves)
            if cross:
                fast = peel(d, moves)
                assert (sol.windows, sol.core) == (fast.windows, fast.core)
                if sol.core:
                    assert check_core(d, moves, sol.core)
                else:
                    assert check(d, moves, sol.windows)
            if sol.core or (cross and n <= 7):
                vals, _ = table(d, moves)
                assert vals[-1] > max(vals[:-1], default=-1)
                if not sol.core:
                    assert min(vals) == vals[0]
                if min(vals) < vals[0]:
                    stat["below_floor"] += 1
                    continue
            stat["optimal_binary_W"] += 1
            if sol.core:
                stat["W_no_order"] += 1
                name = "no_order"
            else:
                stat["ordered"] += 1
                stat["max_rounds"] = max(stat["max_rounds"], sol.rounds)
                if sol.rounds <= 1:
                    stat["M"] += 1
                    continue
                stat["multi"] += 1
                name = f"r{sol.rounds}"
            ex = dict(n=n, initial=initial, moves=moves, windows=sol.windows, core=sol.core)
            if name not in sample or len(moves) < len(sample[name]['moves']):
                sample[name] = ex
            if n <= 8:
                log.append(ex)
    keys = ("terminal_candidates", "below_floor", "optimal_binary_W",
            "M", "multi", "ordered", "W_no_order", "max_rounds")
    return dict(n=n, **{k: stat[k] for k in keys}), sample


def run(last=10):
    then = perf_counter()
    totals, ex, log = [], {}, []
    for n in range(1, last+1):
        row, sample = census(n, log)
        totals.append(row)
        ex[n] = sample
        print(row, f"{perf_counter()-then:.2f}s", flush=True)
        if n <= 6:
            print(sample, flush=True)
    assert all(t['multi'] + t['W_no_order'] == 0 for t in totals if t['n'] < 5)
    if last >= 5:
        assert totals[4]['multi'] == 1 and totals[4]['W_no_order'] == 0
    if last >= 6:
        assert totals[5]['W_no_order'] >= 1
    out = HERE/'results'
    out.mkdir(exist_ok=True)
    with (out / 'census.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=totals[0])
        w.writeheader()
        w.writerows(totals)
    for name, data in [('small_witnesses', ex), ('exceptions_through_8', log)]:
        (out/f'{name}.json').write_text(json.dumps(data, indent=2), encoding='utf-8')


if __name__ == '__main__':
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
