import tempfile
import unittest
from pathlib import Path
import numpy as np
import microscientist as m


class Baseline(unittest.TestCase):
    def test_shift(self):
        _, info, maps = m.analyze(m.demo())
        self.assertEqual(info['shift_yx'], [-7, 5])
        self.assertTrue(np.isnan(maps[2][:,:5]).all())

    def test_targets(self):
        rows, _, _ = m.analyze(m.demo())
        self.assertIn('EDS', rows[0]['next_measurement'])
        self.assertTrue(any('AFM' in r['next_measurement'] for r in rows))
        for i, r in enumerate(rows):
            for t in rows[:i]:
                self.assertGreater(max(abs(r[k]-t[k]) for k in ('x','y')),5*r['radius_px'])

    def test_flat(self):
        with self.assertRaises(ValueError):
            m.analyze([np.ones((64,64))]*5)

    def test_invalid(self):
        for bad in [np.zeros((100,100)), np.full((256,320),np.nan)]:
            with self.assertRaises(ValueError):
                m.analyze(m.demo()[:4]+[bad])

    def test_disk(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, arr in zip(m.CHANNELS, m.demo()):
                np.save(root/name, arr)
            out = root/'result'
            m.run(m.load(root), out, 'test')
            self.assertEqual(len(list(out.iterdir())), 6)
            with self.assertRaises(FileExistsError):
                m.run(m.load(root),out,'test')
