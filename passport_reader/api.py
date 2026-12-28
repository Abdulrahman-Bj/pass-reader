"""Small, local, in-memory HTTP service for one passport per request."""
import asyncio
import hmac
import json
from pathlib import Path

from aiohttp import web, BodyPartReader

from .reader import InvalidImage, scan, LIMIT
from .ocr import EngineError

HEADERS = {'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
           'Referrer-Policy': 'no-referrer', 'X-Frame-Options': 'DENY'}


def reply(data, status=200):
    return web.json_response(data, status=status, headers=HEADERS,
                             dumps=lambda value: json.dumps(value, ensure_ascii=False))


def error(code, message):
    return reply({'status': 'error', 'message': message}, code)


async def upload(request):
    if request.content_type != 'multipart/form-data':
        raise ValueError
    parts = await request.multipart()
    part = await parts.next()
    if not isinstance(part, BodyPartReader) or part.name != 'passportPicture':
        raise ValueError
    body = bytearray()
    while not part.at_eof():
        chunk = await part.read_chunk(65536)
        if len(chunk)+len(body) > LIMIT:
            raise OverflowError
        body.extend(chunk)
    if not body or await parts.next() is not None:
        raise ValueError
    return bytes(body)


def create_app(token='', secondary=None):
    app = web.Application(client_max_size=LIMIT+65536)
    lock = asyncio.Lock()

    async def home(request):
        return web.Response(text=Path(__file__).with_name('index.html').read_text(encoding='utf8'),
                            content_type='text/html', headers=HEADERS)

    async def health(request):
        return reply({'status': 'ok', 'engine': 'hybrid' if secondary else 'tesseract'})

    async def extract(request):
        if token and not hmac.compare_digest(request.headers.get('Authorization', '').encode(),
                                             ('Bearer '+token).encode()):
            return error(401, 'رمز الدخول غير صحيح.')
        if request.headers.get('Sec-Fetch-Site') == 'cross-site':
            return error(403, 'لا يُسمح بالرفع من موقع آخر.')
        if request.content_length and request.content_length > LIMIT+65536:
            return error(413, 'الحد الأقصى للصورة 10 ميجابايت.')
        if request.headers.get('Content-Encoding', 'identity') != 'identity':
            return error(415, 'صيغة الطلب غير مدعومة.')
        if lock.locked():
            return error(429, 'القارئ مشغول. أعد المحاولة بعد قليل.')
        async with lock:
            try:
                data = await asyncio.wait_for(upload(request), 20)
            except (OverflowError, web.HTTPRequestEntityTooLarge):
                return error(413, 'الحد الأقصى للصورة 10 ميجابايت.')
            except asyncio.TimeoutError:
                return error(408, 'انتهت مهلة رفع الصورة.')
            except (ValueError, TypeError, KeyError, AssertionError, LookupError, web.HTTPBadRequest):
                return error(400, 'أرسل صورة واحدة باسم passportPicture.')
            try:
                result = await asyncio.to_thread(scan, data, secondary)
            except InvalidImage:
                return error(400, 'اختر صورة JPG أو PNG أو WebP سليمة حتى 40 ميجابكسل.')
            except EngineError:
                return error(503, 'تعذر تشغيل محرك القراءة.')
            except Exception:
                # Never include document text or image bytes in an error response.
                return error(500, 'تعذرت معالجة الصورة.')
            if not result:
                return error(422, 'تعذرت قراءة السطرين أسفل الجواز. أرفق صورة واضحة لصفحة البيانات.')
            return reply(result)

    app.router.add_get('/', home)
    app.router.add_get('/health', health)
    app.router.add_post('/api/v1/clients/scan-passport', extract)
    return app
