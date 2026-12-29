"""Exact and stress tests of the gap-one/two path theorem. No timing in correctness."""
from collections import Counter
from itertools import combinations_with_replacement, product
from pathlib import Path
from random import Random
from time import perf_counter
import json
from gate import peel, check
from narrow import path_plan, staircase
from monitor import minimum_reads
from observation_tests import belief_min
from enumerate_small import partitions, eligible
from solve import EXAMPLES, Instance

OUT=Path(__file__).resolve().parent/'results'


def check_schedule(d,m,plan,accept):
    """Check each window against all skips and orders conditional on observed answers."""
    windows=plan.windows(accept)
    assert sorted(i for w in windows for i in w)==list(range(len(m)))
    counts=Counter(d)
    if plan.watch:
        assert windows[0]==plan.watch
        wm=tuple(m[j] for j in plan.watch)
        assert check(counts,wm,[tuple(range(len(wm)))])
        for j in plan.watch:
            if j in accept:
                a,b=m[j]
                counts[a]-=1
                counts[b]+=1
        windows=windows[1:]
    after=tuple(j for w in windows for j in w)
    labels={j:i for i,j in enumerate(after)}
    rest=tuple(m[j] for j in after)
    assert check(counts,rest,tuple(tuple(labels[j] for j in w) for w in windows))


def verify_case(d,m,c,use_belief=False):
    fast=path_plan(d,m)
    if fast is None:
        c['outside_theorem']+=1
        return
    gen=minimum_reads(d,m)
    assert gen.reads==fast.reads, (d,m,gen,fast)
    c['matches_general']+=1
    if use_belief:
        assert fast.reads==belief_min(d,m)
        c['direct_belief']+=1
    if not fast.ok:
        assert fast.witness
        core=tuple(m[i] for i in fast.witness)
        assert not minimum_reads(d,core).ok
        c[fast.reason]+=1
        return
    c['feasible']+=1
    if fast.reads:
        c['positive_reads']+=1
    used=set()
    for b in fast.lower:
        assert not used.intersection(b)
        used.update(b)
        assert peel(d,tuple(m[i] for i in b)).core
    assert len(fast.lower)==fast.reads
    for mask in range(1<<fast.reads):
        obs={j for k,j in enumerate(fast.watch) if (mask>>k)&1}
        check_schedule(d,m,fast,obs)
        c['conditional_schedules_checked']+=1


def all_narrow(n):
    """All gap-one/two move multisets, <=2 labelled empty targets. No terminal filter."""
    for start in partitions(n):
        d=dict(enumerate(start))
        sites=start+(0,0)
        groups=[]
        for i,x in enumerate(start):
            dest=[j for j,y in enumerate(sites) if x-y in (1,2)]
            rows=[]
            for k in range(x+1):
                for b in combinations_with_replacement(dest,k):
                    rows.append(tuple((i,j) for j in b))
            groups.append(rows)
        for rows in product(*groups):
            yield d,tuple(e for row in rows for e in row)


def extended(segments, lengths):
    """Join successive tight edges by odd alternating paths of gap-two edges."""
    p=segments+3
    d={('u',j):p-j for j in range(segments+1)}
    m=[(('u',j),('u',j+1)) for j in range(segments)]
    for j, k in enumerate(lengths):
        # connect the tail of tight j to the head of tight j+1
        head=('u',j)
        for a in range(k):
            y=('y',j,a)
            x=('x',j,a)
            d[y]=p-j-2
            d[x]=p-j
            m+=[(head,y),(x,y)]
            head=x
        m.append((head,('u',j+2)))
    return d,tuple(m)


def run():
    OUT.mkdir(exist_ok=True)
    c=Counter()
    start=perf_counter()
    for n,rows in EXAMPLES.items():
        inst=Instance(rows)
        full=tuple(row[-1] for row in rows)
        verify_case(inst.d,inst.separate(full)[1],c,True)
    for n in range(1,9):
        for d,m in all_narrow(n):
            verify_case(d,m,c,use_belief=(n<=5 or (len(m)<=5 and c['complete']%47==0)))
            c['complete']+=1
        print(n, c['complete'], round(perf_counter()-start,2), flush=True)

    for n in range(1,11):
        for ld in partitions(n):
            for m in eligible(ld):
                d=dict(enumerate(ld))
                verify_case(d,m,c)
                c['terminal_extensions']+=1
    print('All terminal profiles',c['terminal_extensions'],flush=True)
    rng=Random(13787)
    for s in range(2,8):
        for _ in range(15):
            d,m=extended(s,[rng.randrange(2) for j in range(s-1)])
            m=list(m)
            rng.shuffle(m)
            sol=path_plan(d,m)
            assert sol.reads==s//2
            for mask in range(1<<sol.reads):
                obs={j for k,j in enumerate(sol.watch) if (mask>>k)&1}
                check_schedule(d,m,sol,obs)
            if len(m)<=13:
                verify_case(d,tuple(m),c)
            c['longer_blocks']+=1

    for q in range(1,12):
        d,m=staircase(q)
        p=path_plan(d,m)
        assert p.reads==q//2
        verify_case(d,m,c,use_belief=(q<=4))
        c['staircases']+=1
    for j in range(900):
        n=rng.randint(6,15)
        d={v:rng.randint(0,6) for v in range(n)}
        opts=[(a,b) for a in d for b in d if d[a]-d[b] in (1,2)]
        rng.shuffle(opts)
        m=[]
        out=Counter()
        for a,b in opts:
            if out[a]<d[a] and len(m)<10 and rng.random()<=.53:
                m.append((a,b))
                out[a]+=1
        verify_case(d,tuple(m),c)
        c['random_narrow']+=1
    # A pure gap-two square: no move can be last if every member accepts.
    verify_case(dict(A=2,B=2),tuple(map(tuple,['AC','AD','BC','BD'])),c,True)
    print('Results',c,round(perf_counter()-start,2),flush=True)
    (OUT/'path_tests.json').write_text(json.dumps(c,indent=2),encoding='utf-8')


if __name__=='__main__':
    run()
