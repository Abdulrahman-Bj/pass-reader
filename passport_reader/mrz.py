"""ICAO TD3 parsing. A valid check digit applies only to its own field."""
from dataclasses import dataclass
from datetime import date
import re

import cv2 as cv

from .ocr import tesseract

NUMERIC = str.maketrans('OQILZSB', '0011258')
ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<'


def digit(text):
    return str(sum((0 if c == '<' else int(c, 36)) * (7, 3, 1)[i % 3]
                   for i, c in enumerate(text)) % 10)


def checked_date(text, birth, today):
    text = text.translate(NUMERIC)
    if not text.isdigit() or digit(text[:6]) != text[6]:
        return None
    year = 2000 + int(text[:2])
    month, day = int(text[2:4]), int(text[4:6])
    if (birth and (year, month, day) > (today.year, today.month, today.day)) or (
            not birth and year > today.year + 20):
        year -= 100
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


@dataclass
class Identity:
    issuer: str
    fields: dict
    checked: list
    given: list
    family: list

    @property
    def score(self):
        return len(self.checked)*3 + bool(self.given) + bool(self.family)


def parse(text, today=None):
    today = today or date.today()
    rows = [re.sub('[^A-Z0-9<]', '', s.upper().replace('«', '<')) for s in text.splitlines()]
    best = None
    for i, row in enumerate(rows):
        if not re.match(r'^[A-Z0-9<]{10}[A-Z]{3}[0-9OQILZSB]{7}[MF<][0-9OQILZSB]{7}', row):
            continue
        fields = {}
        number = row[:9]
        if row[10:13] == 'YEM' and not digit(number) == row[9].translate(NUMERIC):
            number = number.translate(NUMERIC)
        if re.fullmatch('[A-Z0-9]+<*', number) and digit(number) == row[9].translate(NUMERIC):
            fields['passportNumber'] = number.rstrip('<')
        for key, value in [('dateOfBirth', row[13:20]), ('dateOfExpiry', row[21:28])]:
            day = checked_date(value, key == 'dateOfBirth', today)
            if day:
                fields[key] = day
        if fields.get('dateOfBirth', '') >= fields.get('dateOfExpiry', '9999'):
            fields.pop('dateOfBirth', None)
            fields.pop('dateOfExpiry', None)
        checked = list(fields)
        top = rows[i-1] if i else ''
        header = re.match(r'^P[A-Z<]([A-Z]{3})([A-Z]+(?:<[A-Z]+)*)<<([A-Z]+(?:<[A-Z]+)*)', top)
        if not checked or (not header and len(checked) < 2):
            continue
        if row[20] in 'MF':
            fields['gender'] = 'ذكر' if row[20] == 'M' else 'أنثى'
        # A damaged header does not establish the issuing state from nationality alone.
        issuer = top[2:5] if re.match('^P[A-Z<][A-Z]{3}', top) else ''
        family, given = [], []
        if header:
            family = header[2].split('<')
            given = header[3].split('<')
            fields['englishName'] = ' '.join(given+family)
        result = Identity(issuer, fields, checked, given, family)
        if not best or result.score > best.score:
            best = result
    return best


def read(page):
    zone = page.zone()
    best = None
    for width in [zone.shape[1], 1450, 1900, 1280]:
        image = zone if width == zone.shape[1] else cv.resize(
            zone, (width, round(zone.shape[0]*width/zone.shape[1])), interpolation=cv.INTER_CUBIC)
        if width != zone.shape[1]:
            image = cv.normalize(image, None, 0, 255, cv.NORM_MINMAX)
        identity = parse(tesseract(image, whitelist=ALPHABET))
        if identity and (not best or identity.score > best.score):
            best = identity
            if best.score == 11:
                break
    return best


def alternate(page, original):
    """Accept alternate lettering only from another reading of the same verified document."""
    zone = page.zone()
    for width in (1280, 1450, 1900):
        image = cv.resize(zone, (width, round(zone.shape[0]*width/zone.shape[1])), interpolation=cv.INTER_CUBIC)
        other = parse(tesseract(cv.normalize(image, None, 0, 255, cv.NORM_MINMAX), whitelist=ALPHABET))
        if (other and len(other.checked) == 3 and len(other.given) == len(original.given)
                and all(other.fields[k] == original.fields.get(k) for k in other.checked)):
            yield other.given
