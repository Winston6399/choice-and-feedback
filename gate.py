"""Robust registration windows for unit moves. Python 3.10+, standard library.

Each move (a, b) is from a different person initially registered at a.
Windows are announced in advance. A person can move once in their window
or decline. Within a window the participants act in arbitrary order.
Missing keys in loads represent empty projects. No model of uptake is used.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Schedule:
    # Complete order if core is empty. Otherwise windows is only a peeled suffix.
    windows: tuple[tuple[int, ...], ...]
    core: tuple[int, ...]
    tests: int

    @property
    def rounds(self):
        return None if self.core else len(self.windows)

    def fits(self, limit=None):
        return not self.core and (limit is None or len(self.windows) <= limit)


def _prepare(loads, moves):
    if any(type(t) is not int or t < 0 for t in loads.values()):
        raise ValueError("Initial counts must be nonnegative integers")
    moves = tuple(moves)
    out = Counter(a for a, b in moves)
    inc = Counter(b for a, b in moves)
    if any(a == b for a, b in moves):
        raise ValueError("Omit stays from the recommendations")
    if any(n > loads.get(a, 0) for a, n in out.items()):
        raise ValueError("More departures than initial registrants at one project")
    return moves, out, inc


def peel(loads, moves):
    """Return the minimum number of windows and one schedule, or a nonempty core.

    Edges with identical endpoints are processed together. We never materialize
    the (potentially quadratic) multigraph of conflicting recommendations.
    A blocked type with deficit r need not be inspected until one of its two
    counters increases by ceil(r/2). Each such inspection at least halves r.
    """
    moves, out, inc = _prepare(loads, moves)
    mult = Counter(moves)
    need = {(a, b): out[a]+inc[b]-loads[a]+loads.get(b, 0)-1 for a, b in mult}
    removed = Counter()            # Separate counters for tails and heads.
    waiting = defaultdict(set)     # (endpoint, threshold) -> blocked types
    alarms = {}                    # at most two live events per type
    level = {}
    tests = 0
    pending = set(mult)
    depth = 0
    while pending:
        ready = []
        for e in pending:
            # All endpoints have already incorporated the entire previous layer.
            for key in alarms.pop(e, ()):
                if key in waiting:
                    waiting[key].discard(e)
                    if not waiting[key]:
                        del waiting[key]
            ends = ((0, e[0]), (1, e[1]))
            r = need[e] - removed[ends[0]] - removed[ends[1]]
            tests += 1
            if r <= 0:
                ready.append(e)
            else:
                half = (r + 1) // 2
                alarms[e] = tuple((v, removed[v]+half) for v in ends)
                for key in alarms[e]:
                    waiting[key].add(e)
        if not ready:
            break
        pending = set()
        depth += 1
        for e in ready:
            level[e] = depth
            for v in ((0, e[0]), (1, e[1])):
                lo = removed[v]
                hi = lo + mult[e]
                for t in range(lo+1, hi+1):
                    pending.update(waiting.pop((v, t), ()))
                removed[v] = hi
    windows = [[] for _ in range(depth)]
    core = []
    for i, e in enumerate(moves):
        if e in level:
            windows[depth-level[e]].append(i)
        else:
            core.append(i)
    return Schedule(tuple(map(tuple, windows)), tuple(core), tests)


def check(loads, moves, windows):
    """Independently check an announced timetable in forward order, in O(m) scan."""
    moves, _, _ = _prepare(loads, moves)
    earlier_out, earlier_in = Counter(), Counter()
    used = set()
    for w in windows:
        w = tuple(w)
        if not w:
            return False
        for i in w:
            if type(i) is not int or not 0 <= i < len(moves) or i in used:
                return False
            used.add(i)
            a, b = moves[i]
            earlier_out[a] += 1
            earlier_in[b] += 1
        for i in w:
            a, b = moves[i]
            if loads[a] - earlier_out[a] < loads.get(b, 0) + earlier_in[b] - 1:
                return False
    return len(used) == len(moves)


def check_core(loads, moves, core):
    """Every proposed last member fails against a subset of this obstruction."""
    moves, _, _ = _prepare(loads, moves)
    core = tuple(core)
    if not core or len(set(core)) != len(core):
        return False
    if any(type(i) is not int or not 0 <= i < len(moves) for i in core):
        return False
    out, inc = Counter(moves[i][0] for i in core), Counter(moves[i][1] for i in core)
    for i in core:
        a, b = moves[i]
        if loads[a] - out[a] >= loads.get(b, 0) + inc[b] - 1:
            return False
    return True


def simple(loads, moves):
    """Reference implementation by rescanning. Returns the same maximum layers."""
    moves, out, inc = _prepare(loads, moves)
    alive = list(range(len(moves)))
    suffix = []
    tests = 0
    while alive:
        tests += len(alive)
        layer = tuple(i for i in alive if loads[moves[i][0]] - out[moves[i][0]]
                      >= loads.get(moves[i][1], 0) + inc[moves[i][1]] - 1)
        if not layer:
            break
        done = set(layer)
        alive = [i for i in alive if i not in done]
        for i in layer:
            a, b = moves[i]
            out[a] -= 1
            inc[b] -= 1
        suffix.append(layer)
    return Schedule(tuple(reversed(suffix)), tuple(alive), tests)


def demo():
    for title, loads, moves in [
        ("n=5", dict(A=3, B=2), ("AB", "AC", "BD", "BE")),
        ("n=6", dict(A=4, B=2), ("AB", "AB", "BC", "BD")),
    ]:
        pairs = tuple(map(tuple, moves))
        result = peel(loads, pairs)
        print(title, loads, moves)
        if result.core:
            assert check_core(loads, pairs, result.core)
            print("  No fixed timetable. Obstruction:", [i+1 for i in result.core])
        else:
            assert check(loads, pairs, result.windows)
            print("  Minimum windows:", result.rounds)
            for t, w in enumerate(result.windows, 1):
                print(f"  {t}.", [f"#{i+1} {moves[i]}" for i in w])


if __name__ == "__main__":
    demo()
