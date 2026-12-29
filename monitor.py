"""Minimize the worst-case number of immediate yes/no replies read by a scheduler.

All offers must be made once. Each offer either records its answer immediately
or never reports it to the scheduler. No side observations of site loads.
Every harmful accepted step is prohibited, including on unobserved branches.
Only the residual after static peeling needs the exponential recursion.
"""
from dataclasses import dataclass
from functools import lru_cache
from gate import peel


@dataclass(frozen=True)
class Budget:
    reads: int | None
    policy: tuple | None
    core_size: int
    states: int

    @property
    def ok(self):
        return self.reads is not None


def minimum_reads(loads, moves):
    moves = tuple(moves)
    fixed = peel(loads, moves)
    if not fixed.core:
        return Budget(0, ('sequence', fixed.windows), 0, 1)
    core = fixed.core
    edges = tuple(moves[i] for i in core)
    m = len(edges)
    infinity = m+1
    # Sending i first can harm j by C and help j by H, never both.
    C = tuple(tuple(int(a==u)+int(b==v) for u,v in edges) for a,b in edges)
    H = tuple(tuple(int(a==v)+int(b==u) for u,v in edges) for a,b in edges)
    initial = tuple(loads[a]-loads.get(b,0)-1 for a,b in edges)
    if min(initial) < 0:
        return Budget(None, None, m, 1)
    failed = infinity, None

    @lru_cache(None)
    def value(ids, slacks):
        if not ids:
            return 0, ('sequence', ())
        if min(slacks)<0:
            return failed
        # Maximal safe last group (under every hidden response so far).
        last = tuple(i for i,z in zip(ids,slacks)
                     if z >= sum(C[j][i] for j in ids if j != i))
        if last:
            rest = tuple(i for i in ids if i not in last)
            new = tuple(z for i,z in zip(ids,slacks) if i not in last)
            cost, prefix = value(rest,new)
            if prefix is None:
                return failed
            tail = ('sequence', (tuple(core[i] for i in last),))
            return cost, ('then', (prefix, tail))

        # No fixed continuation is possible in this state. If no future
        # move helps another one, even the all-accept continuation fails.
        if not any(H[i][j] for i in ids for j in ids if i!=j):
            return failed
        best = failed
        seen = set()
        for pos, i in enumerate(ids):
            e = edges[i]
            if e in seen:
                continue
            seen.add(e)
            rest = ids[:pos]+ids[pos+1:]
            no = slacks[:pos]+slacks[pos+1:]
            yes = tuple(z-C[i][j]+H[i][j] for j,z in zip(rest,no))
            if min(yes,default=0)<0:
                continue
            blind = tuple(min(x,y) for x,y in zip(no,yes))
            low, cont = value(rest, blind)
            if low < best[0]:
                best = low, ('blind', core[i], cont)
                if low == 1:
                    break
            # If yes or no dominates the other, blind equals its worse branch.
            if blind == yes or blind == no:
                continue
            good, pos_branch = value(rest,yes)
            if 1+good>=best[0]:
                continue
            bad, neg_branch = value(rest,no)
            total = 1+max(good,bad)
            if total < best[0]:
                best = total, ('take', core[i], pos_branch, neg_branch)
                if total == 1:
                    break
        return best

    reads, tree = value(tuple(range(m)), initial)
    if tree is not None and fixed.windows:
        tree = ('then', (tree, ('sequence',fixed.windows)))
    return Budget(reads if tree is not None else None, tree, m, value.cache_info().currsize)


def evaluate_policy(loads, moves, tree, yes):
    """A direct trace verifier using physical counts and a hidden response set."""
    from collections import Counter
    d = Counter(loads)
    seen, log = set(), []

    def ask(i, observe):
        a,b = moves[i]
        assert d[a] > d[b] and i not in seen
        seen.add(i)
        accepted = i in yes
        if accepted:
            d[a] -= 1
            d[b] += 1
        log.append((i, observe, accepted))
        return accepted

    def execute(p):
        tag = p[0]
        if tag == 'sequence':
            for group in p[1]:
                for i in group:
                    ask(i,False)
        elif tag == 'then':
            for part in p[1]:
                execute(part)
        elif tag == 'blind':
            ask(p[1],False)
            execute(p[2])
        elif tag == 'take':
            execute(p[2] if ask(p[1],True) else p[3])
        else:
            raise ValueError("unrecognized policy node")
    execute(tree)
    assert len(seen) == len(moves)
    return sum(observe for i,observe,accepted in log), log


def repeated_triangle(k):
    """k disjoint blocks, each with optimum requiring one observed response."""
    d, arcs = {}, []
    for j in range(k):
        d.update({(j,'A'):5, (j,'B'):2, (j,'C'):1})
        arcs += [((j,a),(j,b)) for a,b in ("AB","AB","AC","BC","BD","CD")]
    return d, tuple(arcs)


if __name__ == '__main__':
    for k in range(1,5):
        d,m = repeated_triangle(k)
        z = minimum_reads(d,m)
        assert z.reads == k
        print(k, z.reads, z.states, z.policy if k==1 else '')
