import asyncio
import json
import socket
import unittest
from unittest.mock import patch

from aiohttp import web

from passport_reader.api import create_app


async def request(body=b'', path='/api/v1/clients/scan-passport', *, token='', auth='', method='POST'):
    """Run the HTTP protocol over a socket pair without opening a listening port."""
    loop = asyncio.get_running_loop()
    runner = web.AppRunner(create_app(token), access_log=None)
    await runner.setup()
    server, client = socket.socketpair()
    server.setblocking(False)
    client.setblocking(False)
    transport, _ = await loop.connect_accepted_socket(runner.server, server)
    try:
        headers = [f'{method} {path} HTTP/1.1', 'Host: localhost', 'Connection: close',
                   'Content-Type: multipart/form-data; boundary=sample', f'Content-Length: {len(body)}']
        if auth:
            headers.append('Authorization: Bearer '+auth)
        await loop.sock_sendall(client, ('\r\n'.join(headers)+'\r\n\r\n').encode()+body)
        data = bytearray()
        while True:
            chunk = await asyncio.wait_for(loop.sock_recv(client, 65536), timeout=30)
            if not chunk:
                break
            data.extend(chunk)
        head, content = bytes(data).split(b'\r\n\r\n', 1)
        return int(head.split()[1]), head, content
    finally:
        client.close()
        transport.close()
        await runner.cleanup()


def multipart(data, key='passportPicture'):
    return (f'--sample\r\nContent-Disposition: form-data; name="{key}"; filename="sample.png"\r\n'
            'Content-Type: image/png\r\n\r\n').encode()+data+b'\r\n--sample--\r\n'


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_health(self):
        status, _, body = await request(path='/health', method='GET')
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['engine'], 'tesseract')

    async def test_input(self):
        self.assertEqual((await request(multipart(b'broken')))[0], 400)
        self.assertEqual((await request(multipart(b'broken', 'x')))[0], 400)
        self.assertEqual((await request(multipart(b'x'), token='test'))[0], 401)
        with patch('passport_reader.api.LIMIT', 3):
            self.assertEqual((await request(multipart(b'four')))[0], 413)

    async def test_response(self):
        with patch('passport_reader.api.scan', return_value={'fields': {'name': 'اسم تجريبي'}}) as scan:
            status, head, body = await request(multipart(b'example'), token='test', auth='test')
            self.assertEqual(status, 200)
            self.assertIn(b'Cache-Control: no-store', head)
            self.assertEqual(json.loads(body)['fields']['name'], 'اسم تجريبي')
            scan.assert_called_once_with(b'example', None)
        with patch('passport_reader.api.scan', return_value=None):
            self.assertEqual((await request(multipart(b'example')))[0], 422)

    async def test_page(self):
        status, _, content = await request(path='/', method='GET')
        self.assertEqual(status, 200)
        self.assertIn(b'passportPicture', content)
        self.assertIn(b'/api/v1/clients/scan-passport', content)
