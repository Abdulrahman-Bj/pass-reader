"""Optional local recognizer. Model installation is explicit and separate from requests."""
from difflib import SequenceMatcher
import re


class EasyArabic:
    def __init__(self):
        from easyocr import Reader
        self.reader = Reader(['ar', 'en'], gpu=False, detector=False, download_enabled=False,
                             verbose=False)

    def __call__(self, image, anchors, reference=None):
        # Some readers return display order. Compare both directions to the
        # independent Arabic passes before using an observation in voting.
        results = self.reader.recognize(image, detail=1, paragraph=False)
        observations = []
        for _, text, confidence in results:
            clean = ' '.join(re.findall('[ء-غف-ي]{2,}', text))
            if not clean or confidence < .25:
                continue
            def similarity(s):
                return max((SequenceMatcher(None, s, t).ratio() for t in anchors if t), default=0)
            selected = max((clean, clean[::-1]), key=similarity)
            if similarity(selected) >= .45:
                observations.append((selected, confidence*100))
        return observations
