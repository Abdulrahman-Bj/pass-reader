import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .reader import scan, InvalidImage, LIMIT
from .ocr import EngineError


def main():
    parser = argparse.ArgumentParser(description='Local passport OCR')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--image', type=Path, help='Read one file and print JSON instead of serving HTTP')
    source.add_argument('--stdin', action='store_true', help='Read image bytes from stdin and print JSON')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8091)
    parser.add_argument('--hybrid', action='store_true', help='Also use preinstalled EasyOCR Arabic weights')
    args = parser.parse_args()
    try:
        langs = subprocess.check_output(['tesseract', '--list-langs'], text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        parser.error('Install Tesseract 5 with ara and eng.')
    if not {'ara', 'eng'} <= set(langs.splitlines()):
        parser.error('Missing Tesseract languages. Install ara and eng.')
    secondary = None
    mode = (os.environ.get('OCR_SECONDARY') or ('easy' if args.hybrid else '')).strip().lower()
    if mode == 'ai':
        key = os.environ.get('AI_OCR_API_KEY', '').strip()
        if not key:
            parser.error('Set AI_OCR_API_KEY when OCR_SECONDARY=ai.')
        from .secondary_ai import AILine
        secondary = AILine(
            key,
            os.environ.get('AI_OCR_MODEL', 'google/gemma-4-31b-it:free'),
            os.environ.get('AI_OCR_URL', 'https://openrouter.ai/api/v1/chat/completions'))
    elif mode == 'easy':
        from .secondary import EasyArabic
        try:
            secondary = EasyArabic()
        except (ImportError, RuntimeError, OSError):
            parser.error('Install the optional EasyOCR dependencies and Arabic weights first. See README.md.')
    if args.stdin:
        try:
            result = scan(sys.stdin.buffer.read(LIMIT+1), secondary)
        except InvalidImage:
            result = None
        except EngineError:
            return 2
        else:
            if result is None:
                result = {'fields': {}}
        print(json.dumps(result))
        return 0
    if args.image:
        try:
            with args.image.open('rb') as handle:
                result = scan(handle.read(LIMIT+1), secondary)
        except (InvalidImage, OSError, EngineError):
            result = None
        print(json.dumps(result or {'status': 'error', 'message': 'تعذرت قراءة الجواز.'}, ensure_ascii=False))
        return 0 if result else 1
    from aiohttp import web
    from .api import create_app
    token = os.environ.get('PASSPORT_API_TOKEN', '')
    if args.host not in ('127.0.0.1', 'localhost', '::1') and not token:
        parser.error('Set PASSPORT_API_TOKEN before listening outside loopback.')
    web.run_app(create_app(token, secondary), host=args.host, port=args.port, access_log=None)
    return 0


if __name__ == '__main__':
    sys.exit(main())
