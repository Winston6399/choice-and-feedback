"""Budget/coverage frontier, fast-screen scaling and independent optimizer checks."""
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter
from math import ceil, log2
import json,csv

from solve import EXAMPLES, Instance, chain
from verify import random_markets
from narrow import staircase, path_plan
from observation_tests import belief_min
from monitor import minimum_reads
from gate import peel, simple, check

OUT = Path(__file__).resolve().parent/'results'


def save(file,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/file).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def stairs_case(r):
    d,m=staircase(r)
    places=[]
    for a in range(1,r+1):
        targets=[b for x,b in m if x==a]
        places.extend((a,b) for b in targets)
        places.extend([(a,)]*(a-len(targets)))
    return Instance(places)


def run_tradeoff():
    rows=[]
    for n,inst in [(n,Instance(row)) for n,row in EXAMPLES.items()] + [
            (r*(r+1)//2,stairs_case(r)) for r in (4,5,6,7)]:
        for mode,cap in [('M',None),('P',2),('P',None),('Q',0),('Q',1),
                          ('Q',2),('Q',3),('A',None),('W',None)]:
            ans=inst.solve(mode,cap)
            if mode=='Q':
                assert ans.certificate.reads<=cap
            rows.append(dict(n=n,mode=mode,limit=cap,score=str(ans.score),rank=ans.rank,
                             moves=len(ans.moves),flows=ans.nodes,cut_nodes=ans.cuts,
                             reads=ans.certificate.reads if mode=='Q' else None))
    save('frontier.csv',rows)


def test_budget():
    checks=menus=examined=0
    for inst in [Instance(x) for x in EXAMPLES.values()]+list(random_markets(110,39179))+[stairs_case(4)]:
        best=[None]*3
        menus+=1
        for plan in product(*(row or (None,) for row in inst.menus)):
            examined+=1
            _,moves=inst.separate(plan)
            val=belief_min(inst.d, moves)
            if val is None:
                continue
            key=inst.key(plan)
            for q in range(val,3):
                if best[q] is None or key>best[q]:
                    best[q]=key
        for q in range(3):
            assert inst.solve('Q',q).key==best[q]
            checks+=1
        assert inst.solve('Q',0).key==inst.solve('P').key
        assert inst.solve('Q').key==inst.solve('A').key
    out=dict(menus=menus,subplans=examined,budget_optimizer_checks=checks,
             endpoint_checks=menus*2)
    print(out,flush=True)
    (OUT/'budget_tests.json').write_text(json.dumps(out,indent=2),encoding='utf-8')


def chain_counts(L):
    # Direct construction, avoiding large exact probability denominators.
    d={('A',0):3}
    m=[(('A',0),('B',1))]
    for h in range(1,L//2+1):
        d['A',h]=4
        m.append((('A',h),('B',h)))
        if 2*h<L:
            m.append((('A',h),('B',h+1)))
    for h in range(1,(L+1)//2+1):
        d['B',h]=2
        m.extend([(('B',h),('X',h)),(('B',h),('Y',h))])
    return d,tuple(m)


def timed(fun,args,times=3):
    measures=[]
    for _ in range(times):
        then=perf_counter()
        result=fun(*args)
        measures.append(perf_counter()-then)
    return result,median(measures)


def sizes():
    rec=[]
    for L in (16,64,256,1024,4096,16384):
        d,m=chain_counts(L)
        x,t=timed(peel,(d,m))
        assert x.rounds==L and check(d,m,x.windows)
        assert x.tests<=len(set(m))*(2+ceil(log2(2*len(m))))
        base_count=len(m)+L*(L-1)//2
        old_t=''
        if L<=1024:
            y,old_t=timed(simple,(d,m))
            assert x.windows==y.windows and base_count==y.tests
        rec.append(dict(L=L,n=sum(d.values()),moves=len(m),event_tests=x.tests,
                        reference_tests=base_count,reference_measured=int(old_t!=''),
                        event_seconds=round(t,6),reference_seconds=round(old_t,6) if old_t!='' else ''))
        print('chain',L,x.tests,base_count,flush=True)
    save('scaling.csv',rec)
    records=[]
    for r in (4,8,10,11,25,100,1000,10000):
        d,m=staircase(r)
        z,t=timed(path_plan,(d,m))
        assert z.reads==r//2
        old_t=states=''
        if r<=11:
            a,old_t=timed(minimum_reads,(d,m))
            assert a.reads==z.reads
            states=a.states
        records.append(dict(r=r,persons=sum(d.values()),moves=len(m),min_reads=z.reads,
                            dp_states=states,path_seconds=round(t,6),
                            dp_seconds=round(old_t,6) if old_t!='' else ''))
        print('stairs',r,z.reads,flush=True)
    save('path_scaling.csv',records)


def aggregate_comparison():
    records=[]
    for k in (2,4,6,8,10):
        # k interchangeable registrations at A could all switch to B.
        # With d_A=k+2,d_B=2 and two B departures, a flow optimum may
        # contain several parallel moves. The cap is shared, not per-user.
        inst=Instance(['AB']*k+['A','A','BC','BD'])
        for m in ('M','P','A','W'):
            a=inst.solve(m)
            b=inst.solve(m, aggregate=False)
            assert a.key==b.key
            records.append(dict(k=k,n=inst.n,mode=m,score=str(a.score),
                                grouped_flows=a.nodes,individual_flows=b.nodes))
    save('aggregate_control.csv',records)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    run_tradeoff()
    test_budget()
    sizes()
    aggregate_comparison()
