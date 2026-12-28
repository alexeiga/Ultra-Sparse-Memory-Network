"""Host-only tiling and ownership checks, independent of CANN and PyTorch."""
from ascendc_ops.tiling import shape
import unittest

class Geometry(unittest.TestCase):
    def test_tiles(self):
        for op in ('p','v'):
            for d in range(16,257 if op=='p' else 769,16):
                for k in range(16,129,16):
                    cfg=shape(op,k,d)
                    rows,features=(cfg['tile'],d) if op=='p' else (k,cfg['tile'])
                    m,n=(1,rows) if op=='p' else (4,features)
                    self.assertEqual((k%rows,d%features),(0,0))
                    self.assertLessEqual(8*rows*features*(2 if op=='p' else 1),65536)
                    self.assertLessEqual(2*16*4*n*4,262144)
                    # One destination block per (token, panel, selected position).
                    per_panel=rows*(4 if op=='p' else 1)
                    dest=set()
                    for t in range(4):
                        first=t*(rows if op=='p' else rows*features//16)
                        for p in range(features//16):
                            for i in range(rows):
                                dest.add(first+p*per_panel+i)
                    self.assertEqual(dest,set(range(4*rows*features//16)))
                    for t in range(4):
                        for g in range(m):
                            for j in (0,15,n-1):
                                self.assertEqual((t*(n+m)+g+j//16*16)*16+j%16,
                                                 ((t*n+j)//16*16+t*m+g)*16+j%16)

    def test_reject(self):
        for args in [('p',8,64),('p',16,272),('v',144,192),('v',32,24),('q',32,192)]:
            with self.assertRaises(ValueError):shape(*args)

if __name__=='__main__':unittest.main()
