"""Reconcile independent printed readings without guessing absent names or locations."""
from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import re

from .ocr import arabic_text, english_text

_PLACES = json.loads(Path(__file__).with_name('places.json').read_text(encoding='utf8'))


def key(s):
    return re.sub(r"[\s.,’'،ـ/–—-]", "", re.sub('[إأآ]', 'ا', s.upper()))


_LOOKUP = {key(v): name for table in _PLACES.values() for name, variants in table.items()
           for v in [name, *variants.split()]}


def known_place(s):
    direct = _LOOKUP.get(key(s))
    if direct:
        return direct
    words = re.split(r'[\s,،/–—-]+', s.strip())
    for i in range(1, len(words)):
        a = _LOOKUP.get(key(''.join(words[:i])))
        b = _LOOKUP.get(key(''.join(words[i:])))
        if b in _PLACES['countries']:
            a, b = b, a
        if a in _PLACES['countries'] and b in _PLACES['cities']:
            return a + ' - ' + b
    return None


def place(arabic, english):
    # A country by itself must never displace the actual place of birth.
    votes = Counter()
    originals = Counter()
    for text in arabic + english:
        known = known_place(text)
        if known and known not in _PLACES['countries']:
            votes[known] += 1
        elif (text in arabic and re.fullmatch(r'[ء-غف-ي]{2,}(?: [ء-غف-ي]{2,}){0,3}', text)
              and not known and not any(key(t) in _LOOKUP for t in text.split())):
            originals[text] += 1
    if votes:
        cities = Counter()
        for value, count in votes.items():
            cities[value.split(' - ')[-1]] += count
        winners = cities.most_common()
        if len(winners) > 1 and winners[0][1] == winners[1][1]:
            return None
        winner = winners[0][0]
        complete = [v for v in votes if v.endswith(' - '+winner)]
        return complete[0] if len(complete) == 1 else winner
    if originals and originals.most_common()[0][1] >= 3:
        return originals.most_common()[0][0]
    return None


def issue_date(readings, fields):
    dates = set()
    for text in readings:
        for a, m, b in re.findall(r'(?<!\d)(\d{4}|\d{2})\s*[/.-]\s*(\d{2})\s*[/.-]\s*(\d{4}|\d{2})(?!\d)', text):
            if len(a) == len(b):
                continue
            year, day = (a, b) if len(a) == 4 else (b, a)
            try:
                value = date(int(year), int(m), int(day)).isoformat()
            except ValueError:
                continue
            if (fields.get('dateOfBirth', '') < value < fields.get('dateOfExpiry', '9999')
                    and value <= date.today().isoformat()):
                dates.add(value)
    return dates.pop() if len(dates) == 1 else None


def latin(mrz, readings):
    """Use printed evidence at the same position, especially for MRZ filler errors."""
    rows = [english_text(words).split() for words in readings]
    if not mrz:
        candidates = Counter(tuple(row) for row in rows if row)
        if candidates and candidates.most_common()[0][1] >= 2:
            return list(candidates.most_common()[0][0])
        return []
    # Restore printed spacing only when all letters align across two passes.
    clear = [tuple(row) for row, words in zip(rows, readings)
             if row and all(w.confidence >= 80 for w in words)]
    for row, count in Counter(clear).most_common():
        if count >= 2 and ''.join(row) == ''.join(mrz):
            return list(row)
    same = [row for row in rows if len(row) == len(mrz)]
    out = list(mrz)
    for i, token in enumerate(mrz):
        votes = Counter(row[i] for row in same)
        for alternative, count in votes.most_common():
            if count >= 2 and token in ('K'+alternative, alternative+'K'):
                out[i] = alternative
                break
    # A merged pair of printed names can still verify a single stray filler.
    compact = Counter(''.join(row) for row in rows if row)
    if out == mrz:
        repairs = []
        for i, token in enumerate(mrz):
            if len(token) < 3:
                continue
            for candidate in (token.removeprefix('K'), token.removesuffix('K')):
                trial = mrz[:i]+[candidate]+mrz[i+1:]
                if candidate != token and compact[''.join(trial)] >= 2:
                    repairs.append(trial)
        if len(repairs) == 1:
            return repairs[0]
    return out


_TRANSLIT = dict(zip('بتثجحخدذرزسشصضطظغفقكلمنهة',
                     'B T TH J H KH D DH R Z S SH S D T Z GH F Q K L M N H H'.split()))


def sound(text):
    text = ''.join(_TRANSLIT.get(ch, ch) for ch in text)
    return re.sub(r'(.)\1+', r'\1', re.sub('[^BCDFGHJKLMNPQRSTVXZ]', '', text.upper()))


def name(lines, reference, extra=()):
    """Vote by position within each segmentation, never invent an Arabic token."""
    grouped = defaultdict(list)
    for words in lines:
        parts = arabic_text(words).split()
        if 1 <= len(parts) <= 7:
            conf = [w.confidence for w in words if arabic_text([w])]
            grouped[len(parts)].append((parts, conf if len(parts) == len(conf) else [min(conf)]*len(parts)))
    for text, confidence in extra:
        parts = text.split()
        if 1 <= len(parts) <= 7 and all(re.fullmatch('[ء-غف-ي]{2,}', w) for w in parts):
            grouped[len(parts)].append((parts, [confidence]*len(parts)))
    best, score = '', -1
    for size, rows in grouped.items():
        aligned = len(reference) == size
        total = 0
        parts = []
        for i in range(size):
            candidates = defaultdict(list)
            for values, confidence in rows:
                candidates[values[i]].append(confidence[i])
            def rank(word):
                votes = candidates[word]
                letters = sound(word)
                match = aligned and letters and letters == sound(reference[i])
                return min(len(votes), 4)*7 + max(votes)*.47 + (68 if match and len(letters) >= 3 else 40 if match else 0)
            winner = max(candidates, key=rank)
            parts.append(winner)
            total += rank(winner)
        full = ' '.join(parts)
        matches = reference and sound(full) == sound(''.join(reference))
        current = total/size + (15 if aligned else 0) + (24 if matches else 0)
        if current > score:
            score, best = current, full
    return best
