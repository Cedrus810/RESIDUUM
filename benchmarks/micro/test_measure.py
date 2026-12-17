import tempfile
from pathlib import Path
import unittest
import struct
from unittest.mock import patch
import measure as m


class Measures(unittest.TestCase):
    def test_stats_and_resume(self):
        rows={}
        for i,r in m.JOBS:
            rows[m.key(i,r)]=m.summarize(i,r,511,1023,[(60,32,16,1000000,0)]*20,
                                         (50,50),[3]*20)
        self.assertEqual(len(rows),35)
        for variant in ('ones','random'):
            pair=rows['concurrency',variant]
            self.assertAlmostEqual(pair['primary_pct'],100*50/60)
            self.assertAlmostEqual(pair['secondary_pct'],100*50/60)
            self.assertAlmostEqual(pair['overlap'],.8)
            self.assertAlmostEqual(pair['secondary_TOPS'],16*256*1023*1024/60e9)
        self.assertEqual(rows['fp32_fma_dep','base']['cycles_per_dep_fma'],3)
        self.assertEqual(rows['mma_int8','random']['c2'],1)
        self.assertEqual(rows['mma_int8','ones']['c2'],0)
        self.assertEqual(rows['mma_mxfp4','random']['c2'],0)
        self.assertEqual(rows['mem_copy','base']['median'],rows['mem_write','base']['median']*2)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            m.save(out,rows)
            self.assertEqual(list(m.load(out)),list(rows))

    def test_rejection(self):
        for data in ([1]*19,[2]*19+[float('nan')],[0]*20):
            with self.assertRaises(ValueError):
                m.stats(data)
        self.assertFalse(any(m.inspect_sass('').values()))
        for ms,solos in ((20,(40,40)),(60,(10,10))):
            with self.assertRaises(ValueError):
                m.summarize(16,1,100,200,[(ms,32,16,1,0)]*20,solos)
        self.assertEqual(m.summarize(16,1,100,200,[(60,32,16,1,0)]*20,(40,80))['status'],'unbalanced')

    def test_steady(self):
        trace=[(i/2,65,450,2700) for i in range(12)]
        self.assertFalse(m.steady(trace[:9]))
        self.assertTrue(m.steady(trace))
        for last in [(6,69,450,2700),(6,65,300,2700),(6,65,450,2100)]:
            self.assertFalse(m.steady(trace+[last]))

    def test_calibrate(self):
        self.assertTrue(m.adjust(511,20)>511>m.adjust(511,100))
        self.assertEqual(m.adjust(511,65),511)
        self.assertEqual(m.overlap(70,60,130),0)
        self.assertEqual(m.overlap(70,60,70),1)
        self.assertLess(m.overlap(70,60,140),0)

    def test_warp_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'warps.bin'
            path.write_bytes(b''.join(struct.pack('<QQII',10,30+role,0,role)*8 for role in (0,1)))
            self.assertEqual(m.warp_cycles(path,[(60,1,1,0,0)]),(20,21))
            path.write_bytes(path.read_bytes()[:-24])
            with self.assertRaises(ValueError):
                m.warp_cycles(path,[(60,1,1,0,0)])

    def test_synthetic_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary=Path(tmp)/'mock'
            binary.write_text("""#!/usr/bin/env python3
import sys,struct
for row in sys.stdin:
    i,r,part,a,b,save=map(int,row.split())
    ms=a/10 if part==1 else b/20 if part==2 else 75
    if save:
        with open('warps.bin','ab') as f:
            for role in (0,1):
                f.write(struct.pack('<QQII',0,10+role,0,role)*8)
    print(ms,1,1,1,0,flush=True)
""")
            binary.chmod(0o700)
            with patch.object(m,'steady',return_value=True),patch.object(m,'telemetry',return_value='now,60,480,2700'):
                row=m.run_job(binary,Path(tmp),18,1)
            self.assertGreater(row['tc_loops'],row['loops'])
            self.assertEqual(row['warp_b_cycles'],11)
            self.assertAlmostEqual(row['primary_pct']+row['primary_drop_pct'],100)

    def test_uniform_ops_are_not_simt(self):
        header='Function : _Z6kernelILi10EEvP6Recordijj\n'
        body='/*0040*/ FFMA R1,R2,R3,R4;\n'*8
        self.assertTrue(m.inspect_sass(header+body)['fp32_fma'])
        self.assertFalse(m.inspect_sass(header+body.replace('FFMA','UFFMA'))['fp32_fma'])


if __name__=='__main__':
    unittest.main()
