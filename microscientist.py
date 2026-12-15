"""Offline baseline for registered quadrant and AFM exports."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

CHANNELS = ('nw', 'ne', 'sw', 'se', 'afm')


def demo():
    y, x = np.mgrid[:256, :320]
    rng = np.random.default_rng(42)
    z = 18*np.exp(-((x-92)**2+(y-88)**2)/650)
    z -= 12*np.exp(-((x-248)**2+(y-157)**2)/380)
    gy, gx = np.gradient(z)
    base = 100 + 30*((x-173)**2+(y-164)**2 < 28**2)
    q = [base*(1+0.2*(i*gx+j*gy)) + rng.normal(0, 0.7, x.shape)
         for i, j in [(-1,-1), (1,-1), (-1,1), (1,1)]]
    return q + [np.roll(z, (7,-5), axis=(0,1))]


def load(folder):
    arrays = []
    for name in CHANNELS:
        paths = [folder/(name+s) for s in ('.npy','.tif','.tiff','.png')]
        found = [p for p in paths if p.is_file()]
        if len(found) != 1:
            raise ValueError(f'Expected one file for {name}, got {found}')
        p = found[0]
        if p.suffix == '.npy':
            a = np.load(p, allow_pickle=False)
        else:
            with Image.open(p) as im:
                if getattr(im, 'n_frames', 1) != 1:
                    raise ValueError('Export one plane per file')
                a = np.array(im)
        arrays.append(a.astype(float))
    return arrays


def register(ref, moving):
    """Estimate integer shift via normalized cross power. Mask wrapped edges."""
    f = np.fft.fft2(ref-ref.mean()) * np.fft.fft2(moving-moving.mean()).conj()
    c = np.fft.ifft2(f/np.maximum(abs(f), 1e-12)).real
    peak = np.array(np.unravel_index(c.argmax(), c.shape))
    shift = np.where(peak > np.array(c.shape)//2, peak-c.shape, peak)
    return shift.tolist(), ndi.shift(moving, shift, order=0, cval=np.nan)


def analyze(arrays):
    if len(arrays) != 5 or len({a.shape for a in arrays}) != 1:
        raise ValueError('Need five matching planes')
    if arrays[0].ndim != 2 or min(arrays[0].shape) < 32:
        raise ValueError('Use 2D arrays at least 32 pixels wide and high')
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError('Nonfinite values in input')
    nw, ne, sw, se, z = [a.astype(float) for a in arrays]
    total = nw+ne+sw+se
    if min(a.min() for a in [nw,ne,sw,se]) < 0 or total.min() <= 0:
        raise ValueError('Need nonnegative quadrants with positive sum')
    gx = ndi.gaussian_filter((ne+se-nw-sw)/total, 2)
    gy = ndi.gaussian_filter((sw+se-nw-ne)/total, 2)
    slope = np.hypot(gx, gy)
    afm = np.hypot(*np.gradient(ndi.gaussian_filter(z, 2)))
    if min(slope.std(), afm.std()) < 1e-10:
        raise ValueError('Insufficient gradient variation for registration')
    shift, aligned = register(slope, afm)
    valid = np.isfinite(aligned)
    corr = float(np.corrcoef(slope[valid], aligned[valid])[0,1])
    if not np.isfinite(corr) or corr < .25:
        raise ValueError('Weak gradient agreement. Inspect orientation and field overlap.')
    def scale(a):
        return np.clip(a/max(np.nanpercentile(a, 99), 1e-12), 0, 1)
    b, a = scale(slope), scale(aligned)
    contrast = scale(abs(ndi.gaussian_filter(total, 2)-np.median(total)))
    mismatch = abs(b-a)
    score = .45*contrast + .35*b + .2*mismatch
    radius = max(5, min(total.shape)//20)
    safe = ndi.minimum_filter(valid.astype(int), 2*radius+1, mode='constant') > 0
    priority = np.where(safe, ndi.uniform_filter(np.nan_to_num(score), 2*radius+1), -1)
    rows = []
    for rank in range(1, 6):
        y, x = np.unravel_index(priority.argmax(), total.shape)
        if priority[y,x] <= 0:
            break
        roi = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
        s, h, d, k = [float(m[roi].mean()) for m in (b,a,mismatch,contrast)]
        action = ('Check registration and repeat AFM' if d > .25 else
                  'Check composition with EDS' if k > s else 'Inspect surface with AFM')
        rows.append(dict(rank=rank, x=int(x), y=int(y), radius_px=radius,
                         score=float(priority[y,x]), bsd_slope=s, afm_slope=h,
                         disagreement=d, sum_contrast=k, next_measurement=action))
        priority[max(0,y-5*radius):y+5*radius+1,max(0,x-5*radius):x+5*radius+1] = -1
    return rows, dict(shift_yx=shift, gradient_correlation=corr,
                      overlap=float(valid.mean())), (total,b,a,mismatch)


def run(arrays, out, source):
    rows, info, maps = analyze(arrays)
    out.mkdir(parents=True, exist_ok=False)
    info.update(source=source, candidate_count=len(rows))
    (out/'registration.json').write_text(json.dumps(info, indent=2))
    with (out/'targets.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['rank','x','y'])
        writer.writeheader()
        writer.writerows(rows)
    for name, m in zip(('survey','bsd','afm','disagreement'), maps):
        lo, hi = np.nanpercentile(m, [1,99]) if name=='survey' else (0,1)
        gray = np.clip(np.nan_to_num((m-lo)/max(hi-lo,1e-12))*255,0,255)
        im = Image.fromarray(gray.astype('uint8')).convert('RGB')
        draw = ImageDraw.Draw(im)
        for row in rows:
            x,y,r = [row[key] for key in ('x','y','radius_px')]
            draw.rectangle((x-r,y-r,x+r,y+r), outline='#00e6c3', width=2)
            draw.text((x-r+3,y-r+2),str(row['rank']),fill='white',stroke_width=1,stroke_fill='black')
        im.save(out/(name+'.png'))
    print(info)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--demo', action='store_true')
    group.add_argument('--input', type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    run(demo() if args.demo else load(args.input), args.out,
        'synthetic' if args.demo else args.input.name)
