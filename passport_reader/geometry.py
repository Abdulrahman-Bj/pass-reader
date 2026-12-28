"""Find TD3 lines from edge density, without assuming an upright or single page."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass
class Page:
    image: np.ndarray
    rotation: int
    x: float
    pitch: float
    y: float
    gap: float

    def zone(self):
        y, gap, x, pitch = self.y, self.gap, self.x, self.pitch
        return self.image[max(0, round(y-1.43*gap)):round(y+.43*gap),
                          max(0, round(x-.18*pitch)):round(x+44.18*pitch)]


def _rows(image):
    """Score a pair of thin, high-frequency bands for each possible line slope."""
    small = cv.resize(image, (640, round(640 * image.shape[0] / image.shape[1])), interpolation=cv.INTER_AREA)
    h, w = small.shape
    start = int(.42*h)
    edges = cv.absdiff(small[start:, 2:], small[start:, :-2])[:, 39:599]
    blocks = edges.reshape(h-start, 56, 10).mean(2).clip(0, 60)
    xs = np.arange(56)
    yy = np.arange(h-start)[:, None]
    gaps = np.arange(21, 42)[:, None]
    bottoms = np.arange(max(65, round(.53*h)-start), h-start-3)
    best = (0, 0, 0, 0)
    if not len(bottoms):
        return best
    for angle in np.arange(-16, 16.25, .5):
        shift = np.rint((xs*10-275)*np.tan(np.radians(angle))).astype(int)
        profile = blocks[(yy+shift).clip(0, h-start-1), xs].mean(1)
        ink = np.convolve(profile, np.ones(10)/10, 'same')
        scores = np.minimum(ink[bottoms], ink[bottoms-gaps]) + .2*(ink[bottoms]+ink[bottoms-gaps])
        scores -= ink[bottoms-gaps//2] + .3*ink[bottoms-gaps*3//2]
        i, j = np.unravel_index(scores.argmax(), scores.shape)
        if scores[i, j] > best[0]:
            best = scores[i, j], float(angle), int(bottoms[j]+start), int(gaps[i, 0])
    return best


def _grid(strip):
    """Fit the 44 character cells by correlating ink with their expected gutters."""
    ink = cv.subtract(cv.GaussianBlur(strip, (0, 0), 9), strip).clip(0, 85).mean(0)
    smooth = np.convolve(ink, [1/3]*3, 'same')
    pitches = np.arange(21., len(ink)/43, .05)[:, None, None]
    starts = np.arange(0, 40, .75)[None, :, None]
    gutter = starts + np.arange(77)*pitches
    middle = gutter + pitches/2
    score = (np.interp(middle, np.arange(len(ink)), smooth, right=0) -
             np.interp(gutter, np.arange(len(ink)), smooth, right=0)).sum(2)
    i, j = np.unravel_index(score.argmax(), score.shape)
    pitch = pitches[i, 0, 0]
    cells = gutter[i,j]
    cells = cells[cells < len(ink)-pitch/2]
    levels = np.array([ink[round(c):round(c+pitch)].mean() for c in cells])
    if len(cells) < 39 or np.median(levels) < 1.5:
        return None
    # Ignore border specks and tolerate missing trailing filler cells.
    weights = np.clip(levels / np.median(levels), 0, 1)
    runs = np.flatnonzero(np.convolve(weights, np.ones(3), 'valid') > 2.5)
    if not len(runs):
        return None
    left = runs[0]
    return cells[left], pitch


def locate(gray):
    (score, angle, center, distance), turns = max((_rows(np.rot90(gray, -k)), k) for k in range(4))
    if score < 11:
        return None
    image = np.rot90(gray, -turns)
    h, w = image.shape
    scale = 1600/w
    # Sample the source only once, leaving room for edges moved by rotation.
    mat = cv.getRotationMatrix2D((w/2, center*w/640), angle, scale)
    mat[:, 2] += (800-w/2, 1050-center*w/640)
    upright = cv.warpAffine(image, mat, (1600, 1120), flags=cv.INTER_CUBIC, borderValue=255)
    gap = distance*2.5
    grid = _grid(upright[round(1050-1.4*gap):round(1050+.4*gap)])
    if not grid:
        return None
    return Page(upright, turns*90, *grid, 1050, gap)


# Relative row heights on the bilingual Yemeni data page, in MRZ pitches.
LABELS = ('authority', 'issue', 'expiry', 'birthplace', 'born', 'family', 'given', 'header')
ROWS = np.array([9.2, 11.4, 14, 16.6, 19.1, 21.6, 24.1, 26.25])


def _column(ink, page, right, other=None):
    """Fit a vertical grid to each side independently to allow keystone distortion."""
    pitch = page.pitch
    bases, scales = np.mgrid[7.5:11.3:.05, .78:1.16:.01]
    best = None
    for offset in (range(38, 46) if right else range(14, 17)):
        edge = page.x + pitch*offset
        x0, x1 = (edge-3*pitch, edge) if right else (edge, edge+4*pitch)
        window = ink[:, max(0, round(x0)):round(x1)]
        if window.shape[1] < pitch:
            continue
        prof = np.maximum(window.astype(np.float32) - 18, 0).mean(axis=1)
        integral = np.r_[0, np.cumsum(prof)]
        radius = scales*pitch
        score = np.zeros_like(scales)
        for r in ROWS if right else ROWS[:-1]:
            center = page.y - (bases + (r-ROWS[0])*scales)*pitch

            def mean(a, b):
                lo = np.rint(center + a*radius).astype(int).clip(0, len(prof))
                hi = np.rint(center + b*radius).astype(int).clip(0, len(prof))
                return (integral[hi] - integral[lo]) / np.maximum(1, hi-lo)

            score += mean(-.4, .4).clip(0, 24) - .5*(mean(-.9, -.55)+mean(.55, .9))
        if other:
            score[(abs(bases-other[1]) > 1.15) | (abs(scales-other[2]) > .095)] = -1
        k = np.unravel_index(score.argmax(), score.shape)
        if best is None or score[k] > best[-1]:
            best = offset, bases[k], scales[k], score[k]
    return best


class Layout:
    def __init__(self, page):
        self.page = page
        p = page.pitch
        image = page.image
        # Camera photos produce weaker ink than flatbed scans; a fixed gain
        # lets faint Arabic strokes pass the column-fit sanity threshold.
        self.ink = cv.subtract(cv.GaussianBlur(image, (0, 0), .34*p),
                               cv.GaussianBlur(image, (0, 0), .042*p)) * 1.5
        self.left = _column(self.ink, page, False)
        self.right = _column(self.ink, page, True, self.left)

    def valid(self):
        return bool(self.left and self.right and self.left[-1] > 18 and self.right[-1] > 15)

    def line(self, key, arabic, radius=.62):
        """Resample along the local baseline before removing decorative patterns."""
        page = self.page
        pitch = page.pitch
        le, lb, ls, _ = self.left
        re, rb, rs, _ = self.right
        row = LABELS.index(key)
        delta = ROWS[row]-ROWS[0]
        slope = (rb-lb+delta*(rs-ls))/(re-le-3.5)
        edge, base, scale, _ = self.right if arabic else self.left
        span = {'given': 12, 'family': 8, 'birthplace': 10, 'authority': 7, 'issue': 6}
        latin = {'given': 14, 'family': 18, 'birthplace': 14, 'authority': 7, 'issue': 7}
        start, stop = (-span[key], 1.25) if arabic else (-1.4 if key in ('authority', 'issue', 'birthplace') else -.9, latin[key])
        left = max(0, round(page.x+(edge+start)*pitch))
        right = min(page.image.shape[1], round(page.x+(edge+stop)*pitch))
        half = round(radius*pitch*scale)
        xs = np.arange(left, right, dtype=np.float32)
        dx = (xs-page.x)/pitch-edge+(1.5 if arabic else -2)
        centers = page.y - (base+delta*scale+slope*dx)*pitch
        ys = centers[None, :] + np.arange(-half, half)[:, None]
        pixels = cv.remap(self.ink, np.broadcast_to(xs, ys.shape), ys.astype(np.float32), cv.INTER_LINEAR)
        level = max(10., np.percentile(pixels, 97.2))
        strokes = np.flatnonzero((pixels[2:-2] > level*.62).sum(0) >= max(2, half*.22))
        if len(strokes) > 1:
            # Strip unrelated ink after a large gap, keeping internal word spaces.
            gap = {'given': 1.5, 'birthplace': 2.7}.get(key, .85)
            if arabic:
                cuts = np.flatnonzero((np.diff(strokes) > pitch*gap) & (strokes[1:] < len(xs)-1.65*pitch))
                if len(cuts):
                    strokes = strokes[cuts[-1]+1:]
            elif key == 'authority':
                cuts = np.flatnonzero((np.diff(strokes) > .85*pitch) & (strokes[:-1] > pitch*2))
                if len(cuts):
                    strokes = strokes[:cuts[0]+1]
            pixels = pixels[:, max(0, round(strokes[0]-.22*pitch)):round(strokes[-1]+.22*pitch)]
        return np.clip(pixels/level, 0, 2).astype(np.float32)


def render(line, height, threshold, stretch=1):
    width = max(3, round(line.shape[1]*height*stretch/line.shape[0]))
    pixels = cv.resize(line, (width, height), interpolation=cv.INTER_CUBIC)
    image = (255*np.clip(1-(pixels-threshold)/.46, 0, 1)).astype('uint8')
    return cv.copyMakeBorder(image, 8, 8, 12, 12, cv.BORDER_CONSTANT, value=255)
