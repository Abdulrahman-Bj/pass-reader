import io
import unittest
from datetime import date
from PIL import Image

from passport_reader.fields import issue_date, latin, name, place
from passport_reader.mrz import parse
from passport_reader.ocr import Word
from passport_reader.reader import scan, InvalidImage

TOP = 'P<YEMTEST<<NADER<ALI'.ljust(44, '<')
LOWER = '1234567897YEM9003129M2904054<<<<<<<<<<<<<<02'


def row(s, confidence=88):
    return [Word(w, confidence, i, 10) for i, w in enumerate(s.split())]


class Fields(unittest.TestCase):
    def test_identity(self):
        result = parse(TOP+'\n'+LOWER, date(2026, 12, 28))
        self.assertEqual(result.fields['englishName'], 'NADER ALI TEST')
        self.assertEqual(result.fields['dateOfBirth'], '1990-03-12')
        self.assertEqual(result.fields['dateOfExpiry'], '2029-04-05')
        self.assertEqual(result.checked, ['passportNumber', 'dateOfBirth', 'dateOfExpiry'])
        self.assertNotIn('dateOfIssue', result.fields)

    def test_individual_checks(self):
        result = parse(TOP+'\n'+LOWER.replace('7897', '7898'))
        self.assertNotIn('passportNumber', result.fields)
        self.assertIn('dateOfBirth', result.checked)
        self.assertIsNone(parse('not a passport'))

    def test_bilingual_votes(self):
        rows = [row('تادر علي سالم'), row('نادر على سالم'), row('نادر علي شالم')]
        self.assertEqual(name(rows, ['NADER', 'ALI', 'SALEM']), 'نادر علي سالم')
        self.assertEqual(name([], ['NADER']), '')
        self.assertEqual(name([row('تادر')], ['NADER']), 'تادر')

    def test_filler(self):
        self.assertEqual(latin(['OMAR', 'KALI'], [row('OMAR ALI')]*2), ['OMAR', 'ALI'])
        self.assertEqual(latin(['OMAR', 'KALI'], [row('OMARALI')]*2), ['OMAR', 'ALI'])
        self.assertEqual(latin(['BINSALEM'], [row('BIN SALEM')]*2), ['BIN','SALEM'])
        self.assertEqual(latin(['KAMAL'], [row('AMAL')]), ['KAMAL'])

    def test_places(self):
        self.assertEqual(place(['اليمن'], ['HADRAMOUT YEM']), 'اليمن - حضرموت')
        self.assertEqual(place(['اليمن اب'], ['IBB YEM']), 'اليمن - إب')
        self.assertEqual(place(['المكاد'], ['MUKALLA']), 'المكلا')
        self.assertIsNone(place([], ['UNKNOWN']))
        self.assertIsNone(place(['اليمن'], []))
        self.assertIsNone(place(['عدن'], ['TAIZ']))

    def test_dates(self):
        fields = dict(dateOfBirth='1990-03-12', dateOfExpiry='2029-04-05')
        self.assertEqual(issue_date(['2023/04/05','05/04/2023'], fields), '2023-04-05')
        self.assertIsNone(issue_date(['2023/04/05','07/04/2023'], fields))
        self.assertIsNone(issue_date(['31/02/2023'], fields))

    def test_bad_image(self):
        with self.assertRaises(InvalidImage):
            scan(b'invalid')
        image = io.BytesIO()
        Image.new('L', (680, 430), 255).save(image, 'PNG')
        self.assertIsNone(scan(image.getvalue()))

    def test_secondary_orientation(self):
        from passport_reader.secondary import EasyArabic
        from unittest.mock import Mock
        engine = EasyArabic.__new__(EasyArabic)
        engine.reader = Mock()
        engine.reader.recognize.return_value = [(None, 'يلع ردان', .86)]
        self.assertEqual(engine(None, ['نادر علي']), [('نادر علي', 86)])
        self.assertEqual(engine(None, ['مختلف']), [])
