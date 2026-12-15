"""Put the shuffled frames of a video back in order.

Idea: consecutive frames of a video look alike, so the original order is (close to)
the shortest path that visits every frame once. That is an open travelling-salesman
problem over a frame-to-frame distance matrix:

1. Describe each frame with a small thumbnail (plus a coarse edge map).
2. Build an N x N distance matrix: raw pixels plus a PCA-denoised version.
3. Build a path with greedy edge matching, then improve it with 2-opt and Or-opt.
4. Pick the playback direction with a few weak "arrow of time" cues.
"""
import os
import sys
import time

import numpy as np
from PIL import Image

THUMB = 48          # long side of the colour thumbnail, in pixels
GREY = 96           # long side of the grey image used to judge direction
NEIGHBOURS = 12     # candidate list size for local search
SEARCH_SECONDS = 90 # local search stops here; the path is valid at every step


# ---------------------------------------------------------------- features

def load_frames(directory):
    """Read every PNG once. Returns the readable frames' names and features, plus
    the names of files that could not be decoded (they still get printed)."""
    names = sorted(n for n in os.listdir(directory) if n.lower().endswith('.png'))
    good, bad, feats, stats, greys = [], [], [], [], []
    size = gsize = None
    for name in names:
        try:
            with Image.open(os.path.join(directory, name)) as im:
                im = im.convert('RGB')
                if size is None:
                    # Frames share one size; fix the thumbnail sizes from the first
                    # one so every feature vector lines up even if a frame is odd.
                    w, h = im.size
                    scale = THUMB / max(w, h)
                    size = (max(1, round(w * scale)), max(1, round(h * scale)))
                    gscale = GREY / max(w, h)
                    gsize = (max(8, round(w * gscale)), max(8, round(h * gscale)))
                small = np.asarray(im.resize(size, Image.BOX), dtype=np.float32) / 255.0
                grey_big = np.asarray(im.convert('L').resize(gsize, Image.BOX), dtype=np.float32)
        except Exception as exc:
            print(f'frame-order: cannot read {name}: {exc}', file=sys.stderr)
            bad.append(name)
            continue
        grey = small.mean(axis=2)
        # Edges make the distance care about structure, not only colour, which helps
        # when lighting drifts slowly but the scene moves.
        gx = np.abs(np.diff(grey, axis=1))
        gy = np.abs(np.diff(grey, axis=0))
        feats.append(np.concatenate([small.ravel(), 0.5 * gx.ravel(), 0.5 * gy.ravel()]))
        stats.append((grey.mean(), grey.std()))
        greys.append(grey_big)
        good.append(name)
    x = np.stack(feats) if feats else np.zeros((0, 0), dtype=np.float32)
    return good, x, np.array(stats), greys, bad


def _sqdist_to_dist(d2):
    """In place: clip rounding below zero, take the root, zero the diagonal."""
    np.maximum(d2, 0.0, out=d2)
    np.sqrt(d2, out=d2)
    np.fill_diagonal(d2, 0.0)
    return d2


def distance_matrix(x):
    x = np.asarray(x, dtype=np.float32)
    sq = (x * x).sum(axis=1)
    d = x @ x.T
    d *= -2.0
    d += sq[:, None]
    d += sq[None, :]
    return _sqdist_to_dist(d)


def _typical_gap(d):
    """Median nearest-neighbour distance, used to put two distances on one scale."""
    if len(d) < 2:
        return 1.0
    np.fill_diagonal(d, np.inf)
    m = float(np.median(d.min(axis=1)))
    np.fill_diagonal(d, 0.0)
    return m if m > 1e-12 else (float(d.mean()) or 1.0)


def top_components(xc, max_k=96, iters=3, seed=0):
    """Randomized SVD: the leading principal components of the centred feature
    matrix without forming any N x N or D x D matrix. Returns (scores, variances)."""
    n, dim = xc.shape
    k = min(max_k, n, dim)
    rng = np.random.default_rng(seed)
    q = xc @ rng.standard_normal((dim, min(k + 10, n, dim))).astype(np.float32)
    for _ in range(iters):                      # power iterations sharpen the spectrum
        q, _ = np.linalg.qr(q)
        q, _ = np.linalg.qr(xc @ (xc.T @ q))
    q, _ = np.linalg.qr(q)
    u, sv, _ = np.linalg.svd(q.T @ xc, full_matrices=False)
    u, sv = (q @ u)[:, :k], sv[:k]
    return u * sv, sv * sv


def hybrid_distance(x, keep=0.90, min_dims=16):
    """Pixel distance plus a denoised (PCA) distance, each scaled by its typical
    nearest-neighbour gap.

    At 25-30 fps neighbouring frames differ by a fraction of a pixel, so sensor and
    compression noise can swamp the real change. Projecting onto the components that
    hold most of the variance removes most of that noise. The raw distance stays in
    the mix because some content (fine textures, small objects) lives outside the top
    components. Tested on synthetic pans, zooms, cuts, noise and cellular automata:
    the mix was never worse than either part alone.

    float32 and in place throughout: the N x N matrix is the only big allocation."""
    xc = np.asarray(x, dtype=np.float32)
    xc = xc - xc.mean(axis=0)
    total = float(np.einsum('ij,ij->', xc, xc))
    raw = distance_matrix(xc)
    if total <= 0 or len(xc) < 3:
        return raw
    scores, var = top_components(xc)
    del xc
    frac = np.cumsum(var) / total
    k = int(np.searchsorted(frac, keep) + 1)
    k = min(len(var), max(min_dims, k))
    pca = distance_matrix(scores[:, :k])
    raw /= _typical_gap(raw)
    pca /= _typical_gap(pca)
    raw += pca
    return raw


def nearest(d, k, chunk=1024):
    """Indices of the k nearest other frames for every frame, sorted by distance.
    Works in row chunks so it never builds an N x N index matrix."""
    n = len(d)
    k = min(k, n - 1)
    out = np.empty((n, k), dtype=np.int64)
    for lo in range(0, n, chunk):
        rows = d[lo:lo + chunk].copy()
        rows[np.arange(len(rows)), np.arange(lo, lo + len(rows))] = np.inf   # skip self
        part = np.argpartition(rows, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(rows, part, axis=1), axis=1, kind='stable')
        out[lo:lo + chunk] = np.take_along_axis(part, order, axis=1)
    return out


# ---------------------------------------------------------------- path search

def greedy_path(d, k=16):
    """Greedy edge matching: take the shortest edges first while keeping every
    node at degree <= 2 and never closing a cycle. N-1 edges give one path.

    Pass 1 only looks at each frame's k nearest neighbours (memory stays O(N k)).
    That leaves a few path fragments; pass 2 joins them by running the same greedy
    rule over every pair of fragment ends."""
    n = len(d)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    degree = [0] * n
    adj = [[] for _ in range(n)]
    added = 0

    def run(pairs, weights):
        nonlocal added
        for idx in np.argsort(weights, kind='stable'):
            a, b = int(pairs[idx, 0]), int(pairs[idx, 1])
            if a == b or degree[a] >= 2 or degree[b] >= 2:
                continue
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            parent[ra] = rb
            degree[a] += 1
            degree[b] += 1
            adj[a].append(b)
            adj[b].append(a)
            added += 1
            if added == n - 1:
                return

    nb = nearest(d, k)
    a = np.repeat(np.arange(n), nb.shape[1])
    b = nb.ravel()
    pairs = np.unique(np.sort(np.stack([a, b], axis=1), axis=1), axis=0)
    run(pairs, d[pairs[:, 0], pairs[:, 1]])

    if added < n - 1:
        ends = np.array([i for i in range(n) if degree[i] < 2])
        iu, ju = np.triu_indices(len(ends), k=1)
        pairs = np.stack([ends[iu], ends[ju]], axis=1)
        run(pairs, d[pairs[:, 0], pairs[:, 1]])

    start = next(i for i in range(n) if degree[i] <= 1)
    path, prev = [start], -1
    while len(path) < n:
        cur = path[-1]
        nxt = next(v for v in adj[cur] if v != prev)
        prev = cur
        path.append(nxt)
    return path


def path_cost(d, path):
    return float(sum(d[path[i], path[i + 1]] for i in range(len(path) - 1)))


class _with_virtual_node:
    """Read-only view of d with one extra node at distance 0 from everything,
    without copying the N x N matrix."""

    def __init__(self, d):
        self.d, self.n = d, len(d)

    def __getitem__(self, ij):
        i, j = ij
        if i == self.n or j == self.n:
            return 0.0
        return self.d[i, j]


def improve(d, path, max_rounds=50, seconds=None):
    """2-opt and Or-opt on an open path. A virtual node with distance 0 to every
    frame turns the open path into a cycle, so the ends can move freely."""
    n = len(path)
    if n < 4:
        return path
    deadline = time.monotonic() + (SEARCH_SECONDS if seconds is None else seconds)

    def out_of_time(i):
        return i % 128 == 0 and time.monotonic() > deadline

    D = _with_virtual_node(d)
    tour = list(path) + [n]          # n is the virtual node
    m = n + 1
    nbrs = nearest(d, NEIGHBOURS)

    def two_opt(tour):
        pos = [0] * m
        for i, v in enumerate(tour):
            pos[v] = i
        improved = False
        for i in range(m):
            if out_of_time(i):
                return improved
            a, b = tour[i], tour[(i + 1) % m]
            if a == n or b == n:
                cands = range(n)
            else:
                cands = nbrs[a]
            for c in cands:
                c = int(c)
                j = pos[c]
                dd = tour[(j + 1) % m]
                if c in (a, b) or dd == a:
                    continue
                delta = D[a, c] + D[b, dd] - D[a, b] - D[c, dd]
                if delta < -1e-9:
                    # reverse the segment b..c (positions i+1 .. j, cyclically)
                    lo, hi = (i + 1) % m, j
                    seg = []
                    k = lo
                    while True:
                        seg.append(tour[k])
                        if k == hi:
                            break
                        k = (k + 1) % m
                    seg.reverse()
                    k = lo
                    for v in seg:
                        tour[k] = v
                        pos[v] = k
                        k = (k + 1) % m
                    improved = True
                    break
        return improved

    def or_opt(tour):
        """Move a run of 1-3 frames elsewhere (optionally flipped) when that
        shortens the path. Candidate spots come from the neighbour lists."""
        improved = False
        pos = [0] * m
        for k, v in enumerate(tour):
            pos[v] = k
        for seglen in (1, 2, 3):
            i = 0
            while i < m:
                if out_of_time(i):
                    return improved
                seg = [tour[(i + k) % m] for k in range(seglen)]
                p, q = tour[(i - 1) % m], tour[(i + seglen) % m]
                if n in seg or p in seg or q in seg:
                    i += 1
                    continue
                remove_gain = D[p, seg[0]] + D[seg[-1], q] - D[p, q]
                if remove_gain <= 1e-9:
                    i += 1
                    continue
                inseg = set(seg)
                cands = set(int(c) for c in nbrs[seg[0]])
                cands.update(int(c) for c in nbrs[seg[-1]])
                cands.add(n)
                best_gain, best_u, best_s = 1e-9, None, None
                for u in cands:
                    if u in inseg or u == p:
                        continue
                    v = tour[(pos[u] + 1) % m]
                    if v in inseg:
                        continue
                    for s in (seg, seg[::-1]):
                        gain = remove_gain - (D[u, s[0]] + D[s[-1], v] - D[u, v])
                        if gain > best_gain:
                            best_gain, best_u, best_s = gain, u, s
                if best_u is not None:
                    rest = [v for v in tour if v not in inseg]
                    k = rest.index(best_u)
                    tour[:] = rest[:k + 1] + list(best_s) + rest[k + 1:]
                    for k2, v in enumerate(tour):
                        pos[v] = k2
                    improved = True
                i += 1
        return improved

    for _ in range(max_rounds):
        a = two_opt(tour)
        b = or_opt(tour)
        if not (a or b) or time.monotonic() > deadline:
            break

    k = tour.index(n)
    return tour[k + 1:] + tour[:k]


# ---------------------------------------------------------------- direction

def zoom_in(img, s):
    """Centre crop of img scaled back up by factor s (what a forward step looks like)."""
    # An exact affine map about the centre. Integer crops would shift the centre by
    # half a pixel, which looks like a pan and fools the comparison.
    h, w = img.shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    inv = 1.0 / s
    coeffs = (inv, 0.0, cx - inv * cx, 0.0, inv, cy - inv * cy)
    out = Image.fromarray(img).transform((w, h), Image.AFFINE, coeffs, resample=Image.BILINEAR)
    return np.asarray(out, dtype=np.float32)


def expansion_vote(path, greys):
    """Cameras move forward and zoom in far more often than the reverse, so the
    picture tends to expand over time. For frames a few steps apart (so a slow zoom
    adds up), ask whether the later frame is a zoom-in of the earlier one or the
    other way round. A pair only votes when a zoom really explains the change,
    so pans, cuts and noise stay silent.
    Returns a score in [-1, 1]; positive means the current direction expands."""
    n = len(path)
    stride = 3 if n > 12 else 1
    margin = 6
    scales = (1.005, 1.01, 1.02, 1.035, 1.05, 1.08, 1.12)

    def err(x, y):
        return float(np.abs(x - y)[margin:-margin, margin:-margin].mean())

    pairs = range(0, n - stride, max(1, (n - stride) // 120))   # cap the work
    votes = []
    for i in pairs:
        a, b = greys[path[i]], greys[path[i + stride]]
        if a.shape[0] <= 2 * margin + 2 or a.shape[1] <= 2 * margin + 2:
            return 0.0
        base = err(a, b)
        if base < 1e-6:
            continue
        best_fwd = min(err(zoom_in(a, s), b) for s in scales)
        best_bwd = min(err(zoom_in(b, s), a) for s in scales)
        # A pan is better explained by a plain shift; only count pairs where a
        # zoom beats every small shift, so sideways motion cannot vote.
        best_shift = min(err(np.roll(a, (dy, dx), axis=(0, 1)), b)
                         for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2))
        explained = min(best_fwd, best_bwd) < 0.85 * min(base, best_shift)
        if explained and abs(best_bwd - best_fwd) / base > 0.05:
            votes.append(1.0 if best_fwd < best_bwd else -1.0)
    if len(votes) < max(3, len(pairs) // 5):
        return 0.0
    return float(np.mean(votes))


def choose_direction(path, stats, greys):
    """There is no exact arrow of time in raw pixels, so a few cues vote:
    - expansion: forward camera motion and zoom-ins beat the reverse (strong cue);
    - fade in: videos more often open from black than close to it (weak cue).
    Returns the path, possibly reversed."""
    n = len(path)
    if n < 3:
        return path
    vote = 2.0 * expansion_vote(path, greys)
    mean, std = stats[path, 0], stats[path, 1]
    k = max(1, n // 20)
    start_flat = std[:k].mean() + mean[:k].mean()
    end_flat = std[-k:].mean() + mean[-k:].mean()
    if abs(start_flat - end_flat) > 0.08:
        vote += 0.5 if start_flat < end_flat else -0.5
    return path if vote >= 0 else path[::-1]


# ---------------------------------------------------------------- main

def order(directory):
    names, feats, stats, greys, bad = load_frames(directory)
    n = len(names)
    if n <= 2:
        return names + bad
    d = hybrid_distance(feats)
    path = greedy_path(d)
    path = improve(d, path)
    path = choose_direction(path, stats, greys)
    return [names[i] for i in path] + bad   # unreadable frames go last


def main():
    directory = sys.argv[1] if len(sys.argv) > 1 else '/frames'
    try:
        result = order(directory)
    except Exception as exc:  # never fail the run: a valid answer beats no answer
        print(f'frame-order: falling back to name order ({exc!r})', file=sys.stderr)
        result = sorted(n for n in os.listdir(directory) if n.lower().endswith('.png'))
    sys.stdout.write(''.join(name + '\n' for name in result))


if __name__ == '__main__':
    main()
