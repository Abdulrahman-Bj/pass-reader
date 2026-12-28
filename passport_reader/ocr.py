"""Tesseract via anonymous pipes. No image paths or OCR output in logs."""
import os
import re
import subprocess
from dataclasses import dataclass

import cv2 as cv


class EngineError(RuntimeError):
    pass


@dataclass(frozen=True)
class Word:
    text: str
    confidence: float
    x: int
    y: int


def tesseract(image, lang='eng', psm=6, *, whitelist='', tsv=False):
    args = ['tesseract', 'stdin', 'stdout', '-l', lang, '--psm', str(psm)]
    if whitelist:
        args.extend(['-c', 'tessedit_char_whitelist='+whitelist,
                     '-c', 'load_system_dawg=0', '-c', 'load_freq_dawg=0'])
    if tsv:
        args.append('tsv')
    try:
        proc = subprocess.run(args, input=cv.imencode('.png', image)[1].tobytes(),
                              capture_output=True, check=True, timeout=10,
                              env={**os.environ, 'OMP_THREAD_LIMIT': '1'})
    except (OSError, subprocess.SubprocessError) as exc:
        raise EngineError('OCR engine unavailable') from exc
    text = proc.stdout.decode('utf8', 'replace')
    if not tsv:
        return text.strip()
    words = []
    for line in text.splitlines():
        cols = line.split('\t')
        if len(cols) == 12 and cols[0] == '5':
            value = re.sub(r'[ـ\u064b-\u065f\u200e\u200f]', '', cols[-1])
            words.append(Word(value, float(cols[10]), int(cols[6])+int(cols[8])//2,
                              int(cols[7])+int(cols[9])//2))
    return words


def batch(images, lang):
    """Read several single-line crops in one call, retaining empty lines."""
    import numpy as np
    stride = max(im.shape[0] for im in images)+40
    width = max(im.shape[1] for im in images)+100
    canvas = np.full((stride*len(images), width), 255, dtype=np.uint8)
    for i, image in enumerate(images):
        h, w = image.shape
        x = width-w-45 if lang == 'ara' else 45
        canvas[i*stride:i*stride+h, x:x+w] = image
    result = [[] for _ in images]
    for word in tesseract(canvas, lang, 6, tsv=True):
        index = word.y//stride
        if 0 <= index < len(result):
            result[index].append(word)
    for line in result:
        line.sort(key=lambda w: w.x, reverse=lang == 'ara')
    return result


def arabic_text(words):
    return ' '.join(t for w in words for t in re.findall(r'[ء-غف-ي]{2,}', w.text))


def english_text(words):
    return ' '.join(t for w in words for t in re.findall('[A-Z]{2,}', w.text))
