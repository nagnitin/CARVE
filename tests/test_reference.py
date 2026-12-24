import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from scripts.cubs_reference import read_trace, compare
from src.io import read_array


class ReferenceTests(unittest.TestCase):
    def test_matched_effects(self):
        from scripts.paired_effects import effects
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'subjects.csv'
            rows = ['unit,subject_id,method,dice']
            for key in ['one','two']:
                rows.extend(f'mm,{key},{m},{v}' for m,v in zip('ABCD',[.3,.9,.5,.8]))
            path.write_text('\n'.join(rows))
            c,d = effects(path,['dice'])
            self.assertAlmostEqual(c['low95'],.2)
            self.assertAlmostEqual(d['high95'],-.1)
            path.write_text('\n'.join(rows[:-1]))
            with self.assertRaises(ValueError):
                list(effects(path,['dice']))

    def test_thickness_and_direction(self):
        x = np.arange(12)
        lines = [np.column_stack([x, x*0+y]) for y in (3,9,4,12)]
        result = compare(lines, .1)
        self.assertAlmostEqual(result['thickness_bias_mm'], .2)
        self.assertAlmostEqual(result['li_mae_mm'], .1)
        self.assertAlmostEqual(result['ma_mae_mm'], .3)
        self.assertAlmostEqual(result['middle_mm'], .2)
        self.assertAlmostEqual(result['span_mm'], 1.1)
        self.assertTrue(np.array_equal(read_trace(b'2 4\n1 3'), [[1,3],[2,4]]))

    def test_invalid_and_crossing(self):
        with self.assertRaises(ValueError):
            read_trace(b'1 2\n1 3')
        bottom = np.array([[0,4],[5,4]])
        top = np.array([[0,2],[5,2]])
        with self.assertRaisesRegex(ValueError, 'crossed'):
            compare([top,bottom,np.array([[0,2],[1.5,4.1],[5,2]]),bottom],.1)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            compare([top,bottom,top+10,bottom+10],.1)

    def test_misnamed_bitmap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.tiff'
            Image.new('RGB',(42,38)).save(path,format='BMP')
            self.assertEqual(read_array(path).shape,(38,42,3))
