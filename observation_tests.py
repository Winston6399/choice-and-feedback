"""Independent belief-set recursion and exhaustive checks of response budgets."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement, product
from pathlib import Path
import csv
import json
import random

from contingent import feedback, floor_failure
from enumerate_small import eligible, partitions
from gate import peel
from monitor import minimum_reads, evaluate_policy, repeated_triangle
from verify import truth
from solve import EXAMPLES, Instance

OUT = Path(__file__).resolve().parent/'results'


def belief_min(loads, moves):
    """Definition only. Maintain all exact possible states of the world.
    Does not compress uncertainty to a per-offer lower bound.
    """
    sites = tuple(set(loads).union(*(set(m) for m in moves)))
    init = tuple(loads.get(v, 0) for v in sites)
    n = sum(init)
    scaled = tuple(2**n-2**(n-i) for i in range(n+1))
    index = tuple((sites.index(a),sites.index(b)) for a,b in moves)
    inf = len(moves)+1

    @lru_cache(None)
    def score(s):
        return sum(scaled[x] for x in s)

    def adjust(s, a, b):
        c = list(s)
        c[a] -= 1
        c[b] += 1
        return tuple(c)

    @lru_cache(None)
    def choose(remaining, belief):
        if not remaining:
            return 0
        best = inf
        for j in remaining:
            a,b = index[j]
            nxt = {s:adjust(s,a,b) for s in belief}
            if any(score(nxt[s])<score(s) for s in belief):
                continue
            yes = frozenset(nxt.values())
            rest = tuple(i for i in remaining if i != j)
            x = choose(rest, belief|yes)
            if not x:
                return 0
            y = 1+max(choose(rest, yes), choose(rest, belief))
            best = min(best,x,y)
        return best
    optimum = choose(tuple(range(len(moves))), frozenset([init]))
    return optimum if optimum != inf else None


def replay(d, moves, solution):
    top = 0
    for x in range(1<<len(moves)):
        outcome = {i for i in range(len(moves)) if (x>>i)&1}
        cost, _ = evaluate_policy(d,moves,solution.policy,outcome)
        top = max(top,cost)
    assert solution.reads == top


def independent_profiles(n):
    """Second census with no row pruning or generator-specific symmetry state.
    Allow all choices to real targets and a multiset of empty-column vectors.
    Positive initial sites of the same size retain their labels.
    """
    def parts(total, maximum):
        if not total:
            return [()]
        out = []
        for v in range(1, min(total,maximum)+1):
            out.extend([(v,)+t for t in parts(total-v,v)])
        return out

    @lru_cache(None)
    def columns(left, first):
        if not sum(left):
            return ((),)
        result=[]
        for vec in product(*(range(x+1) for x in left)):
            if not any(vec) or vec > first:
                continue
            rest = tuple(x-y for x,y in zip(left,vec))
            for tail in columns(rest,vec):
                result.append((vec,)+tail)
        return tuple(result)

    for initial in parts(n,n):
        k = len(initial)
        options=[]
        for i,d in enumerate(initial):
            targets = [j for j,x in enumerate(initial) if x<d]
            options.append(list(combinations_with_replacement([i,*targets,-1],d)))
        for groups in product(*options):
            empty = tuple(g.count(-1) for g in groups)
            positive = tuple((i,j) for i,g in enumerate(groups) for j in g if j!=-1 and j!=i)
            for cols in columns(empty,empty):
                extras = tuple((i,j+k) for j,v in enumerate(cols) for i,x in enumerate(v)
                               for _ in range(x))
                moves = positive+extras
                final = Counter(dict(enumerate(initial)))
                for a,b in moves:
                    final[a]-=1
                    final[b]+=1
                if all(final[a]>=final[b] for a,b in moves):
                    yield initial,tuple(sorted(moves))


def check_independent_census(n):
    first = [(d,tuple(sorted(m))) for d in partitions(n) for m in eligible(d)]
    second = list(independent_profiles(n))
    assert len(set(first)) == len(first) and len(set(second)) == len(second)
    assert set(first) == set(second)
    return len(second)


def run(last=10):
    OUT.mkdir(exist_ok=True)
    stats=Counter()
    for n in range(1,10):
        c = check_independent_census(n)
        stats['second_generator_all_through_9'] += c
        print(n,c,flush=True)
    for rows in EXAMPLES.values():
        inst = Instance(rows)
        _,moves = inst.separate(tuple(row[-1] for row in rows))
        z = minimum_reads(inst.d, moves)
        assert z.reads == belief_min(inst.d,moves)
        if z.ok:
            replay(inst.d,moves,z)
        stats['belief_example_tests'] += 1
    rng=random.Random(384398)
    for j in range(440):
        m=rng.randrange(2,6)
        moves=tuple(tuple(sorted(rng.sample(range(m),2))) for _ in range(j%5+1))
        d=Counter(a for a,b in moves)
        for v in range(m):
            d[v] += (rng.randrange(3) if j%2 else m-v)
        z = minimum_reads(d,moves)
        assert z.reads == belief_min(d,moves)
        if z.ok:
            replay(d,moves,z)
        stats['belief_random_tests']+=1
    rows, examples = [], {}
    for n in range(1,last+1):
        c = Counter()
        for initial in partitions(n):
            d=dict(enumerate(initial))
            for moves in eligible(initial):
                c['terminal']+=1
                static = peel(d,moves)
                z = minimum_reads(d,moves)
                assert (z.reads==0) == (not static.core)
                if z.reads == 0:
                    c['fixed']+=1
                elif z.ok:
                    c['feedback_only']+=1
                    c['max_reads'] = max(c['max_reads'], z.reads)
                    if n <= 9:
                        left = tuple(moves[i] for i in static.core)
                        vertices = sorted({v for e in left for v in e},
                                          key=lambda v:d.get(v,0),reverse=True)
                        assert len(vertices)==3 and z.reads==1
                        x,y,w = vertices
                        assert sorted(left)==sorted(((x,y),(x,w),(y,w)))
                        assert d[x]-d[y]==d[y]-d.get(w,0)==1
                        stats['three_edge_cores_through_9']+=1
                    tag = f"n{n}_q{z.reads}"
                    if tag not in examples:
                        examples[tag]=dict(loads=initial,moves=moves,tree=z.policy)
                    replay(d,moves,z)
                elif not floor_failure(d,moves,Fraction(1,2)):
                    c['floor_only']+=1
                else:
                    c['unsafe']+=1
                if static.core:
                    assert z.ok == feedback(d,moves).ok
                    stats['unrestricted_feedback_core_comparisons']+=1
                if n<=9:
                    full, w, r, a = truth(d,moves)
                    assert a==z.ok and r==static.rounds
                    assert w == (not floor_failure(d,moves,Fraction(1,2)))
                    stats['direct_case_checks_through_9']+=1
                    if static.core:
                        assert z.reads==belief_min(d,moves)
                        stats['belief_terminal_core_tests']+=1
        assert sum(c[k] for k in ('fixed','feedback_only','floor_only','unsafe')) == c['terminal']
        assert c['feedback_only']==0 if n<8 else c['feedback_only']>=1
        row = dict(n=n, **{k:c[k] for k in
            ('terminal','fixed','feedback_only','floor_only','unsafe','max_reads')})
        print(row,flush=True)
        rows.append(row)
    for k in range(1,6):
        d,m = repeated_triangle(k)
        z=minimum_reads(d,m)
        assert z.reads==k
        stats['disjoint_copies']+=1
    with (OUT/'adaptive.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (OUT/'adaptive_examples.json').write_text(json.dumps(examples,indent=2),encoding='utf-8')
    (OUT/'adaptive_tests.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(stats)


if __name__ == '__main__':
    run()
