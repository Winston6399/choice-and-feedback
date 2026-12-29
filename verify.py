"""Definition-level tests independent of load inequalities, peeling and flow.

Checks all earlier sets and explores every possible next question in the game
tree. Cross-checks the optimizer against enumerating all menus. Stdlib only.
"""
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import json
from math import ceil, log2
from pathlib import Path
from random import Random
from time import perf_counter

from contingent import feedback, floor_failure, play
from gate import simple, peel, check, check_core
from solve import EXAMPLES, Instance, chain

FOLDER = Path(__file__).resolve().parent/'results'


def masks(k):
    """Nonempty submasks."""
    j = k
    while j:
        yield j
        j = (j-1) & k


def truth(loads, moves, p=F(1, 2)):
    """Return full objective, W feasible, minimum fixed rounds, A feasible."""
    k = len(moves)
    allbits = (1 << k)-1
    sites = tuple(set(loads).union(*(set(m) for m in moves)))
    d = tuple(loads.get(v, 0) for v in sites)
    edge = tuple((sites.index(a), sites.index(b)) for a,b in moves)
    den, num = p.denominator, p.denominator-p.numerator
    n = sum(d)
    unit = den**n
    val = [unit - num**r*den**(n-r) for r in range(n+1)]
    f = []
    for s in range(allbits+1):
        occ = list(d)
        for i, (a,b) in enumerate(edge):
            if s & (1<<i):
                occ[a] -= 1
                occ[b] += 1
        assert min(occ, default=0) >= 0
        f.append(sum(val[j] for j in occ))
    full = F(f[-1], unit)
    weak = min(f) == f[0]
    # For a given group placed last in a prefix, forbid any member which
    # can individually lower the score on *any* submask of that prefix.
    best = [0] + [k+1]*allbits
    for after in range(allbits+1):
        fails = 0
        for j in masks(after):
            for i in range(k):
                bit = 1 << i
                if j & bit and f[j] < f[j^bit]:
                    fails |= bit
        for group in masks(after):
            if not (fails & group):
                best[after] = min(best[after], 1+best[after^group])
    rounds = best[-1] if best[-1] <= k else None

    @lru_cache(None)
    def adaptive(remaining, yes):
        if not remaining:
            return True
        for i in range(k):
            bit = 1 << i
            if remaining & bit and f[yes|bit] >= f[yes]:
                if adaptive(remaining^bit, yes|bit) and adaptive(remaining^bit, yes):
                    return True
        return False

    can = adaptive(allbits, 0)
    assert rounds is None or can
    assert not can or weak
    return full, weak, rounds, can


def test_plan(loads, moves, p=F(1, 2), replay=False):
    full, w, rounds, a = truth(loads, moves, p)
    slow = simple(loads, moves)
    fast = peel(loads, moves)
    assert (fast.core, fast.windows) == (slow.core, slow.windows)
    assert rounds == fast.rounds
    if fast.core:
        assert check_core(loads, moves, fast.core)
    else:
        assert check(loads, moves, fast.windows)
    res = feedback(loads, moves)
    assert a == res.ok
    if not res.ok:
        assert res.witness and not truth(loads, tuple(moves[j] for j in res.witness), p)[3]
    if replay and a:
        for x in range(1 << len(moves)):
            accepts = {j for j in range(len(moves)) if (x >> j) & 1}
            play(loads, moves, res.policy, accepts)
    witness = floor_failure(loads, moves, p)
    assert not bool(witness) == w
    if witness:
        d = Counter(loads)
        for i in witness:
            a0, b0 = moves[i]
            d[a0] -= 1
            d[b0] += 1
        assert sum(1-(1-p)**n for n in d.values()) < sum(1-(1-p)**n for n in loads.values())
    return full, w, rounds, a


MODES = (('M',None), ('P',2), ('P',3), ('P',None), ('A',None), ('W',None), ('U',None))


def brute(inst, test_every_plan=False):
    ans = {key: None for key in MODES}
    tried = 0
    for plan in product(*(row or (None,) for row in inst.menus)):
        tried += 1
        moves = tuple((a,b) for a,b in zip(inst.base, plan) if a != b)
        if test_every_plan:
            value, weak, r, a = test_plan(inst.d, moves, inst.p, replay=True)
        else:
            value, weak, r, a = truth(inst.d, moves, inst.p)
        cost = sum(c[x] for x, c in zip(plan,inst.costs) if x is not None)
        obj = (value, -cost, -len(moves))
        for mode, cond in zip(MODES, [r is not None and r<=1, r is not None and r<=2,
                              r is not None and r<=3, r is not None, a, weak, True]):
            if cond and (ans[mode] is None or obj > ans[mode]):
                ans[mode] = obj
    return ans, tried


def random_markets(limit, seed=901283):
    rng = Random(seed)
    for case in range(limit):
        n = 2 + case%5
        m = rng.randrange(2, 6)
        rows = []
        for i in range(n):
            start = rng.randrange(0, max(1, min(3, m-1)))
            pool = [x for x in range(m) if x != start]
            row = (start, *rng.sample(pool, min(len(pool),rng.randrange(0, 3))))
            rows.append(() if rng.random() < .05 else row)
        p = [F(1, 2), F(1, 3), F(3, 4), F(1, 9), F(9, 10)][case//5 % 5]
        costs = [{b: (rng.randrange(0, 5) if i else 0) for i, b in enumerate(row)} for row in rows]
        yield Instance(rows, costs, p)


def tests(limit=300):
    counts = Counter()
    start = perf_counter()
    probs = (F(1, 19), F(1, 3), F(1,2), F(2,3), F(18,19))
    for n, rows in EXAMPLES.items():
        for p in probs:
            inst = Instance(rows, p=p)
            ans, total = brute(inst, True)
            counts['exact_examples'] += 1
            counts['example_subplans'] += total
            gap = p**2 if n==5 else p**2*(1-p)
            assert ans['W',None][0]-ans['M',None][0] == gap
            if n == 5:
                assert ans['P',2][0] == ans['W',None][0] == 5*p
            elif n == 6:
                assert ans['M',None][0] == ans['P',None][0] == ans['A',None][0]
                assert ans['W',None][0] == 2*(1-(1-p)**2)+2*p
            else:
                assert ans['M',None][0] == ans['P',None][0]
                assert ans['A',None][0] == ans['W',None][0] == 4*(1-(1-p)**2)
            for (mode, cap), obj in ans.items():
                for ag in (True, False):
                    sol = inst.solve(mode, cap, aggregate=ag)
                    assert sol.key == obj, (n,p,mode,ag,sol,obj)
                    counts['example_optimizer_checks'] += 1
    then = perf_counter()
    print('Examples OK', round(then-start,2), flush=True)

    for i, inst in enumerate(random_markets(limit)):
        ans, tot = brute(inst)
        counts['random_menus'] += 1
        counts['enumerated_assignments'] += tot
        for (mode, cap), obj in ans.items():
            sol = inst.solve(mode, cap)
            assert sol.key == obj, (inst.menus, inst.costs, mode, cap, sol, obj)
            if sol.cuts or i%23==0:
                alt = inst.solve(mode, cap, shrink=False, aggregate=False)
                assert alt.key == obj
                counts['individual_cut_controls'] += 1
            counts['random_optimizer_checks'] += 1
        if i % 100 == 99:
            print('Menus OK', i+1, round(perf_counter()-then,2), flush=True)

    rng = Random(69315)
    for i in range(1200):
        m = rng.randrange(2,6)
        k = 1+i%7
        moves = tuple(tuple(rng.sample(range(m), 2)) for _ in range(k))
        d = Counter(a for a,b in moves)
        d.update({v: rng.randrange(4) for v in range(m)})
        if i%2:
            for v in range(m):
                d[v] += 3*(m-v)
            moves = tuple((a,b) for a,b in moves if d[a]>d[b])
        r = test_plan(d, moves, probs[i%len(probs)], replay=i%20==0)
        counts['random_plans'] += 1
        counts['random_W'] += int(r[1])
        counts['random_A'] += int(r[3])
        counts['random_P'] += int(r[2] is not None)

    for r in range(1, 51):
        s = chain(r)
        full = tuple(row[-1] for row in s.menus)
        _, moves = s.separate(full)
        ans = peel(s.d, moves)
        assert ans.rounds == r and check(s.d, moves, ans.windows)
        assert ans.tests <= len(set(moves))*(2+ceil(log2(2*max(1,len(moves)))))
        if r <= 8:
            assert s.solve("P").plan == full
            if r>1:
                assert s.solve("P", r-1).score < s.key(full)[0]
        counts['chain_checks'] += 1

    # Compare event scheduling and rescanning on dense, cyclic and parallel cases.
    for i in range(800):
        q = rng.randrange(3, 90)
        m = rng.randrange(2, 24)
        moves = tuple(tuple(rng.sample(range(m), 2)) for _ in range(q))
        loads = Counter(a for a,b in moves)
        for v in range(m):
            loads[v] += rng.randrange(m)
        if i%2:
            moves = tuple((a,b) for a,b in moves if loads[a]>loads[b])
        f, s = peel(loads, moves), simple(loads, moves)
        assert (f.windows, f.core)==(s.windows, s.core)
        counts['larger_peeling_checks'] += 1
    print(counts, round(perf_counter()-start,2))
    FOLDER.mkdir(exist_ok=True)
    (FOLDER/'tests.json').write_text(json.dumps(counts,indent=2), encoding='utf-8')


if __name__ == '__main__':
    tests()
