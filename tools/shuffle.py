"""Copy a video directory with random frame names: shuffle.py SRC DST [SEED]

Writes DST.truth with the true order."""
import glob
import os
import random
import shutil
import sys
src, dst, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0
rnd = random.Random(seed)
frames = sorted(glob.glob(os.path.join(src, '*.png')))
shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
names = []
for f in frames:
    n = '%08x.png' % rnd.getrandbits(32)
    shutil.copy(f, os.path.join(dst, n)); names.append(n)
open(dst.rstrip('/') + '.truth', 'w').write('\n'.join(names) + '\n')
