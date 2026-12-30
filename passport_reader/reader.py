from io import BytesIO
from PIL import Image, ImageOps, UnidentifiedImageError
import cv2 as cv
import numpy as np

from . import mrz
from .fields import issue_date, latin, name, place, sound
from .geometry import Layout, locate, render
from .ocr import arabic_text, batch, english_text, tesseract

LIMIT = 10*1024*1024


class InvalidImage(ValueError):
    pass


def normalize(image):
    """Flatten uneven lighting so shaded ink reads as dark as unshaded ink."""
    kernel = max(9, round(min(image.shape)*.06)|1)
    background = cv.GaussianBlur(image, (kernel, kernel), 0)
    return cv.divide(image, background, scale=180)


def decode(data):
    if len(data) > LIMIT:
        raise InvalidImage
    try:
        with Image.open(BytesIO(data), formats=['JPEG', 'PNG', 'WEBP']) as source:
            w, h = source.size
            if (w*h > 40_000_000 or min(w, h) < 150 or max(w, h) > min(w, h)*4
                    or getattr(source, 'n_frames', 1) != 1):
                raise InvalidImage
            return normalize(np.asarray(ImageOps.exif_transpose(source).convert('L')))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError) as exc:
        raise InvalidImage from exc


def printed(layout, identity, secondary=None):
    fields = identity.fields
    keys = ['given', 'family', 'birthplace', 'authority', 'issue']
    ar = {key: [] for key in keys}
    en = {key: [] for key in keys}
    for arabic, target, settings in [
        (False, en, [(44, .21, .56), (60, .09, .62), (64, .30, .66)]),
        (True, ar, [(44, .20, .62), (82, .06, .64), (94, .23, .64), (64, .32, .64)])
    ]:
        # The English and Arabic surname rows are on opposite baselines.
        rows = keys if arabic else ['family', 'given', *keys[2:]]
        for height, cutoff, radius in settings:
            images = [render(layout.line(row, arabic, radius), height, cutoff) for row in rows]
            for key, words in zip(keys, batch(images, 'ara' if arabic else 'eng')):
                target[key].append(words)

    given = latin(identity.given, en['given'])
    family = latin(identity.family, en['family'])
    if given and family:
        fields['englishName'] = ' '.join(given+family)

    for height, cutoff, radius, width in [(44, .09, .64, 1), (82, .06, .72, 1),
                                          (108, .22, .72, .85), (64, .32, .64, .9)]:
        image = render(layout.line('given', True, radius), height, cutoff, width)
        ar['given'].append(tesseract(image, 'ara', 13, tsv=True))
    ar['family'].append(tesseract(render(layout.line('family', True, .71), 58, .21), 'ara', 13, tsv=True))

    # A slightly tighter crop can remove the dots of the label below the surname.
    if len({arabic_text(row) for row in ar['family']}) > 1:
        line = layout.line('family', True, .55)
        for cutoff in (.12, .23):
            ar['family'].extend(batch([render(line, 60, cutoff, s) for s in (.8, 1, 1.2, 1.4, 1.6)], 'ara'))

    def choose(key, reference):
        extra = []
        if secondary:
            image = render(layout.line(key, True), 70, .15)
            extra = secondary(image, [arabic_text(row) for row in ar[key]], reference)
        return name(ar[key], reference, extra)

    first = choose('given', given)
    if given and sound(first) != sound(''.join(given)):
        # Joined letters can separate at a different horizontal scale.
        for radius, height, cutoff in [(.64, 64, .32), (.67, 44, .26)]:
            line = layout.line('given', True, radius)
            images = [render(line, height, cutoff, s) for s in (1, 1.18, 1.28, 1.38, 1.5, 1.65)]
            ar['given'].extend(batch(images, 'ara'))
        first = choose('given', given)
    if first and len(first.split()) == len(given) and given == identity.given:
        parts = first.split()
        if any(sound(a) != sound(b) for a, b in zip(parts, given)):
            given = list(given)
            for other in mrz.alternate(layout.page, identity):
                for i, word in enumerate(parts):
                    if len(sound(word)) >= 2 and sound(word) != sound(given[i]) and sound(word) == sound(other[i]):
                        given[i] = other[i]
            if family:
                fields['englishName'] = ' '.join(given+family)
    # The Latin column may put spaces after an article like AL. Those
    # spaces do not necessarily separate words on the Arabic surname line.
    reference = identity.family if ''.join(identity.family) == ''.join(family) else family
    last = choose('family', reference)
    if first and last and (len(first.split()) > 1 or len(given) == 1):
        fields['name'] = first+' '+last

    for key, field in [('birthplace', 'placeOfBirth'), ('authority', 'issuingAuthority')]:
        arabic = [arabic_text(row) for row in ar[key]]
        english = [english_text(row) for row in en[key]]
        result = place(arabic, english)
        if field == 'issuingAuthority' and not result:
            line = layout.line(key, False)
            for ratio in (1, .82):
                image = render(line[:, :round(line.shape[1]*ratio)], 54, .2)
                english.append(tesseract(image, 'eng', 7, whitelist='ABCDEFGHIJKLMNOPQRSTUVWXYZ'))
            result = place(arabic, english)
        if result:
            fields[field] = result

    dates = [' '.join(w.text for w in line) for line in en['issue'] + ar['issue']]
    isolated = []
    for arabic in (False, True):
        isolated.append(tesseract(render(layout.line('issue', arabic, .53), 60, .20), 'eng', 7,
                               whitelist='0123456789/'))
    # Two matching, isolated dates override stray digits from the multi-line OCR.
    isolated_days = [issue_date([value], fields) for value in isolated]
    issued = (isolated_days[0] if isolated_days[0] and isolated_days[0] == isolated_days[1]
              else issue_date(dates+isolated, fields))
    if issued:
        fields['dateOfIssue'] = issued


def scan(data, secondary=None):
    page = locate(decode(data))
    identity = mrz.read(page) if page else None
    if not identity:
        return None
    # Mild sharpening recovers strokes softened by camera capture.
    blur = cv.GaussianBlur(page.image, (0, 0), 1.2)
    page.image = cv.addWeighted(page.image, 1.6, blur, -.6, 0)
    warnings = ['راجع الاسم والحقول المطبوعة مع الجواز قبل الحفظ.']
    if identity.issuer == 'YEM':
        layout = Layout(page)
        if layout.valid():
            printed(layout, identity, secondary)
    else:
        warnings.append('تتوفر قراءة السطرين السفليين فقط لهذا التخطيط.')
    review = [k for k in identity.fields if k not in identity.checked]
    return dict(status='success', fields=identity.fields, checked=identity.checked, review=review,
                rotation=page.rotation, confirmName=True, warnings=warnings)
