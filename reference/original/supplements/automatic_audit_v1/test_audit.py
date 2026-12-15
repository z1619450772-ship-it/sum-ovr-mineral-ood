from pathlib import Path
import hashlib
import io
import itertools
import tempfile
import unittest
import numpy as np
from PIL import Image,PngImagePlugin
from hashes import image_hashes,resolve_image,fingerprint,radius_pairs
from audit import duplicate_pairs,risk_summary,write_csv


class AuditTests(unittest.TestCase):
    def png(self):
        im=Image.fromarray(np.random.default_rng(19).integers(0,256,(45,37,3),dtype=np.uint8))
        out=io.BytesIO();im.save(out,format='PNG');return im,out.getvalue()

    def test_hashes_are_deterministic(self):
        _,raw=self.png();x=image_hashes(raw);self.assertEqual(x,image_hashes(raw))
        self.assertEqual((x['width'],x['height']),(37,45));self.assertEqual(len(x['phash64']),16)

    def test_same_pixels_different_container(self):
        im,raw=self.png();out=io.BytesIO();meta=PngImagePlugin.PngInfo();meta.add_text('note','different metadata')
        im.save(out,format='PNG',pnginfo=meta);other=out.getvalue()
        self.assertNotEqual(hashlib.sha256(raw).hexdigest(),hashlib.sha256(other).hexdigest())
        self.assertEqual(image_hashes(raw),image_hashes(other))

    def test_strict_decoding(self):
        _,raw=self.png()
        with self.assertRaises(Exception):image_hashes(raw[:30])

    def test_path_and_snapshot_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);directory=root/'Test_OOD/A';directory.mkdir(parents=True)
            _,raw=self.png();p=directory/'x.png';p.write_bytes(raw);s=p.stat()
            row=dict(relative_path='Test_OOD/A/x.png',role='ood_test',label='A',bytes=len(raw),source_group='x')
            pinned={'Test_OOD/A':str(directory)};expected=hashlib.sha256(raw).hexdigest();snap=[s.st_size,s.st_mtime_ns]
            result=fingerprint((row,root,pinned,expected,snap));self.assertEqual(result['status'],'ok')
            self.assertTrue(result['matches_historical_cache'])
            self.assertEqual(fingerprint((row,root,pinned,'0'*64,snap))['status'],'error')
            self.assertEqual(fingerprint((row,root,pinned,expected,[1,2]))['status'],'error')
            (root/'outside.png').write_bytes(raw);(directory/'escape.png').symlink_to(root/'outside.png')
            with self.assertRaises(RuntimeError):resolve_image(root,{**row,'relative_path':'Test_OOD/A/escape.png'},pinned)
            with self.assertRaises(ValueError):resolve_image(root,{**row,'relative_path':'/x.png'},pinned)
            with self.assertRaises(ValueError):resolve_image(root,{**row,'role':'other'},pinned)

    def test_multi_index_exact_recall_vs_bruteforce(self):
        rng=np.random.default_rng(12);values=[int(x) for x in rng.integers(0,2**64-1,size=60,dtype=np.uint64)]
        base=values[0]
        for flips in ((0,),(15,28),(0,15,28),(0,15,28,41),(0,15,28,41,56)):
            code=base
            for b in flips:code^=1<<b
            values.append(code)
        values.append(base)
        got=set(radius_pairs(values));expected={(i,j,(x^y).bit_count()) for i,x in enumerate(values) for j,y in enumerate(values) if i<j and (x^y).bit_count()<=4}
        self.assertEqual(got,expected)

    def test_no_silent_limits_or_new_radius(self):
        with self.assertRaises(ValueError):list(radius_pairs([1,2],radius=3))
        with self.assertRaises(RuntimeError):list(radius_pairs([1,1,1],max_pairs=1))
        with self.assertRaises(RuntimeError):list(radius_pairs([0,1],max_comparisons=0))

    def test_duplicate_role_and_label_accounting(self):
        rr=[dict(path='a',role='train_id',label='A',image_sha256='x',dhash64='0'),
            dict(path='b',role='test_id',label='A',image_sha256='x',dhash64='0'),
            dict(path='c',role='test_id',label='B',image_sha256='x',dhash64='1')]
        s=risk_summary(duplicate_pairs(rr,'image_sha256'))
        self.assertEqual(s,dict(pairs=3,cross_role_pairs=2,cross_label_pairs=2,distinct_paths=3))

    def test_error_export_preserves_full_record_elsewhere(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'error.csv';write_csv(p,[dict(path='a',error='bad',extra='full inventory field')],['path','error'])
            self.assertIn('a,bad',p.read_text())


if __name__=='__main__':unittest.main()
