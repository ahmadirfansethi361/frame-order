# Notes

## Approach

Neighbouring frames look alike, so the original order is close to the shortest path
that visits every frame once. `order.py` treats it as an open travelling-salesman
problem:

1. **Features.** Each frame becomes a 48 px colour thumbnail plus a coarse edge map
   (the edges keep slow lighting drift from dominating).
2. **Distance.** An N x N matrix that adds two parts, each scaled by its typical
   nearest-neighbour gap:
   - plain pixel distance;
   - the same distance after PCA (randomized SVD, so no N x N eigen-decomposition),
     keeping the components that hold 90% of the variance. At 25-30 fps neighbours
     differ by a fraction of a pixel, and noise can swamp that. PCA removes most of it.
3. **Path.** Greedy edge matching (shortest edges first, no node above degree 2, no
   cycles) over each frame's 16 nearest neighbours, then the same rule over the
   leftover fragment ends, gives one path. 2-opt and Or-opt improve it, using
   12-nearest-neighbour candidate lists. A virtual node at distance 0 from every frame
   lets the ends move. The search has a 90 s budget and the path is valid at every step.
4. **Direction.** Similarity can't tell forward from backward, so cues vote:
   - **expansion** (strong): cameras dolly forward and zoom in far more often than the
     reverse. For frames 3 steps apart, I test whether one is a zoom of the other
     (exact affine zoom about the centre). A pair only votes if the zoom beats every
     small shift, so pans, cuts and noise stay silent;
   - **fade in** (weak): videos open from black more often than they close to it.
5. **Never fail.** Unreadable files are printed at the end. Any unexpected error falls
   back to name order, so every frame is printed exactly once.

## How I tested

`tools/` makes test videos with a known order, shuffles them with random names, runs
the Docker image the way the README does (`--network none`, read-only mount), and
scores the result. `tools/run_tests.sh` does all of it.

- `adjacent`: share of true neighbours that end up next to each other (ignores direction)
- `tau`: Kendall rank correlation; +1 is perfect, -1 is perfect but reversed

| Video | Frames | What it tests | adjacent | tau |
|---|---:|---|---:|---:|
| digits (example) | 5 | colour gradient | 1.000 | +1 |
| mandelbrot zoom | 150 | zoom in | 1.000 | +1 |
| testsrc2 | 120 | moving shapes | 1.000 | +1 |
| cellular automaton | 100 | fine texture | 1.000 | +1 |
| zoom + blocks + light drift | 180 | compression-like noise | 1.000 | +1 |
| three scenes with hard cuts | 150 | scene cuts | 0.987 | +1 |
| sub-pixel pan + noise | 240 | pan, no direction cue | 1.000 | -1 |
| small object, noisy static scene | 150 | tiny motion | 1.000 | ±1 |
| slow noisy drift | 1000 | very small steps | 0.99 | ±1 |
| slower noisy drift | 3000 | extreme case | 0.89 | ±1 |
| near-static drift (0.04 px/frame) | 10000 | scale | 0.73 | ±1 |

Edge cases also pass: empty directory, 1 / 2 / 3 frames, 30 identical frames, 4x4
frames, 1080p frames, RGBA / grey / palette / 16-bit PNGs, `.PNG` names, non-PNG
files, and a corrupt PNG.

Speed and memory: about 1 s for 150 frames, 2.5 s for 1,000, 8 s / 540 MB for 3,000,
and 25 s / 1.8 GB for 10,000. Matrices are float32 and built in place. The one N x N
distance matrix still grows with N², so past ~20,000 frames I'd switch to approximate
nearest neighbours and never build it.

## What I tried that didn't help

- PCA alone with a small fixed number of components: great on noisy video, but it
  broke the cellular automaton (100% → 42%).
  Raw alone is weak on slow noisy video (87%). The sum was never worse than either part.
- Bigger thumbnails (64, 96 px): worse on fine textures. 48 px was the best balance.
- Re-solving on features smoothed along the first path: no gain.
- A blurred quarter-size view to calm flicker: no gain, slightly worse elsewhere.

## Where it still goes wrong

- **Direction without a cue.** A pan or a static shot has no arrow of time in the
  pixels, so direction is a coin flip there. On a 50/50 guess, a reversed video scores
  far worse on position-based metrics than on neighbour-based ones. A learned
  arrow-of-time model (motion and gravity cues) is the real fix, but it needs training
  data and a model that runs offline on CPU.
- **Flicker and period-2 patterns.** Blinking lights, strobes, or Game of Life
  oscillators make frame i look more like i+2 than i+1. The path then zig-zags
  (85% adjacency on plain Life).
- **Very slow, noisy footage.** When frames move less than ~0.2 px, neighbours within
  2-3 frames get swapped (88% on the 3,000-frame test).
- **Scene cuts.** Each scene comes out internally right, but the order of the scenes
  and the direction of each one are guesses. Splitting at large jumps and orienting each
  scene on its own would help.
- **Loops and repeated shots.** If a shot returns to the same place, the path can
  jump between the two visits.
