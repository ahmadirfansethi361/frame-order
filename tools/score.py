"""Score a predicted order: order.py DIR | score.py DIR.truth

tau: Kendall rank correlation (+1 perfect, -1 perfect but reversed).
adjacent: share of true neighbours that end up next to each other (direction-free).
forward_adjacent: same, in the right direction."""
import sys
truth = open(sys.argv[1]).read().split()
pred = sys.stdin.read().split()
assert sorted(truth) == sorted(pred), 'frames missing or duplicated'
n = len(truth); pos = {f: i for i, f in enumerate(pred)}
p = [pos[f] for f in truth]
conc = sum(1 for i in range(n) for j in range(i + 1, n) if p[i] < p[j])
tau = 2 * conc / (n * (n - 1) / 2) - 1 if n > 1 else 1
adj = sum(1 for i in range(n - 1) if abs(p[i] - p[i + 1]) == 1) / max(1, n - 1)
fwd = sum(1 for i in range(n - 1) if p[i + 1] - p[i] == 1) / max(1, n - 1)
print(f'n={n} tau={tau:+.3f} adjacent={adj:.3f} forward_adjacent={fwd:.3f} exact={int(p == list(range(n)))}')
