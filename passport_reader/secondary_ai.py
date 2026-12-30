"""Remote vision-model corrector for single Arabic lines.

Sends only the rendered line crop (never the full passport page) together with
the printed English transliteration, and returns a corrected Arabic reading.
Any failure silently yields no observations so the caller falls back to the
local OCR votes."""
import base64
import json
import re
import urllib.request

import cv2


class AILine:
    def __init__(self, key, model, url, timeout=20):
        self.key = key
        self.model = model
        self.url = url
        self.timeout = timeout

    def __call__(self, image, anchors, reference=None):
        ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok or not self.key:
            return []
        guesses = ' | '.join(a for a in anchors if a) or 'none'
        reference = ' '.join(reference) if reference else 'unknown'
        prompt = (
            'This image is a single line of Arabic text (a personal name) printed on a Yemeni passport.\n'
            f'The English transliteration printed on the passport reads: {reference}\n'
            f'Previous OCR attempts produced: {guesses}\n'
            'Return ONLY the corrected Arabic text exactly as printed. No translation, no explanation.'
        )
        body = json.dumps({
            'model': self.model,
            'temperature': 0,
            'max_tokens': 60,
            'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {
                    'url': 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()}},
                {'type': 'text', 'text': prompt}
            ]}]
        }).encode()
        request = urllib.request.Request(self.url, data=body, headers={
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.key}'
        })
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as res:
                data = json.loads(res.read())
        except Exception:
            return []
        choices = data.get('choices') or []
        text = ' '.join((choices[0].get('message', {}).get('content', '') if choices else '').split())
        if not text or not all(re.fullmatch('[ء-غف-ي]{2,}', word) for word in text.split()):
            return []
        return [(text, 90)]
