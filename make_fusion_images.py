"""
Builds the fusion images: scanpath (left) and AOI sequence (right) of the same
child and clip, side by side (224 x 448). Run once, after the other images exist:

  python make_fusion_images.py --dataset_root path/to/WebGaze-ASD

Writes derived/fusion/{ASD,TD}/<image_id>.png. Then use `fusion` like any other
representation, e.g. python run_all.py --reps fusion ...
"""
import argparse
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', required=True)
    ap.add_argument('--left', default='scanpath')
    ap.add_argument('--right', default='aoi_sequence')
    a = ap.parse_args()
    d = Path(a.dataset_root) / 'derived'
    n, missing = 0, []
    for lab in ['ASD', 'TD']:
        out = d / 'fusion' / lab
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted((d / a.left / lab).glob('*.png')):
            g = d / a.right / lab / f.name
            if not g.exists():
                missing.append(f.name); continue
            s = Image.open(f).convert('RGB').resize((224, 224), Image.NEAREST)
            r = Image.open(g).convert('RGB').resize((224, 224), Image.NEAREST)
            im = Image.new('RGB', (448, 224))
            im.paste(s, (0, 0)); im.paste(r, (224, 0))
            im.save(out / f.name)
            n += 1
    print(f'{n} fusion images written to {d / "fusion"}')
    if missing:
        print(f'{len(missing)} images without an AOI sequence, skipped: {missing[:5]}')


if __name__ == '__main__':
    main()
