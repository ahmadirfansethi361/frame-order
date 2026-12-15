"""Make test videos with known order: tools/make_test_videos.py OUT_DIR

Needs ffmpeg on PATH. Writes OUT_DIR/raw_<name>/00000.png ... in true order.
Shuffle one with tools/shuffle.py, then score with tools/score.py.
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

out = sys.argv[1] if len(sys.argv) > 1 else 'testdata'
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)


def ffmpeg(name, *args):
    d = os.path.join(out, 'raw_' + name)
    os.makedirs(d, exist_ok=True)
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', *args, os.path.join(d, '%05d.png')], check=True)


def save(name, frames):
    d = os.path.join(out, 'raw_' + name)
    os.makedirs(d, exist_ok=True)
    for i, f in enumerate(frames):
        Image.fromarray(np.clip(f, 0, 255).astype(np.uint8)).save(os.path.join(d, f'{i:05d}.png'))


ffmpeg('mandel', '-f', 'lavfi', '-i', 'mandelbrot=s=160x120:rate=25', '-frames:v', '150')
ffmpeg('testsrc2', '-f', 'lavfi', '-i', 'testsrc2=s=160x120:rate=25', '-frames:v', '120')
ffmpeg('life', '-f', 'lavfi', '-i', 'life=s=160x120:mold=10:rate=25:ratio=0.1', '-frames:v', '120')
ffmpeg('cellauto', '-f', 'lavfi', '-i', 'cellauto=s=160x120:rate=25:rule=110', '-frames:v', '100')

big_path = os.path.join(out, 'big.png')
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i', 'mandelbrot=s=1280x960:rate=1',
                '-frames:v', '1', big_path], check=True)
big = Image.open(big_path).convert('RGB')


def window(x, y, z=1.0, size=(320, 240)):
    return np.asarray(big.transform(size, Image.AFFINE, (1 / z, 0, x, 0, 1 / z, y), resample=Image.BILINEAR),
                      dtype=float)


# pan with sub-pixel motion and sensor noise
save('pan', [window(200 + i * 1.7, 150 + i * 0.6) + rng.normal(0, 6, (240, 320, 3)) for i in range(240)])

# small object on a noisy static background
bg = np.asarray(big.resize((320, 240)), dtype=float) * 0.6
frames = []
for i in range(150):
    f = bg + rng.normal(0, 8, bg.shape)
    cx, cy = int(20 + i * 1.8), int(120 + 40 * np.sin(i / 15))
    f[cy - 6:cy + 6, cx - 6:cx + 6] = 255
    frames.append(f)
save('smallobj', frames)

# slow zoom-in with blockiness and brightness drift
frames = []
for i in range(180):
    z = 1 + i * 0.004
    w, h = 1280 / z / 2, 960 / z / 2
    crop = big.crop((640 - w, 480 - h, 640 + w, 480 + h)).resize((320, 240), Image.BILINEAR)
    a = np.asarray(crop.resize((160, 120)).resize((320, 240)), dtype=float) * (0.9 + 0.1 * np.sin(i / 30))
    frames.append(a + rng.normal(0, 4, a.shape))
save('zoom', frames)

# long, very slow, noisy drift (hardest case)
save('long1k', [window(100 + 0.6 * i + 30 * np.sin(i / 40), 100 + 0.5 * i, 1 + 0.3 * np.sin(i / 300), (160, 120))
                + rng.normal(0, 5, (120, 160, 3)) for i in range(1000)])
