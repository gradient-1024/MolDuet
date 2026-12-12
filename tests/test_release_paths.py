"""Scientific asset replacement and independent evaluation regression controls."""
import importlib.util
from pathlib import Path
import hashlib,tempfile,unittest,zipfile

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('fetch_assets',ROOT/'scripts/fetch_assets.py')
fetch=importlib.util.module_from_spec(spec);spec.loader.exec_module(fetch)

class ExtractionTests(unittest.TestCase):
    def test_live_digest_rejects_same_size_changed_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'data.zip'
            with zipfile.ZipFile(path,'w') as archive:archive.writestr('data','aaaa')
            item=dict(name=path.name,bytes=path.stat().st_size)
            remote_digest='sha256:'+hashlib.sha256(path.read_bytes()).hexdigest()
            fetch.verify_asset(path,item,remote_digest)
            with self.assertRaisesRegex(RuntimeError,'unavailable'):
                fetch.verify_asset(path,item)
            with zipfile.ZipFile(path,'w') as archive:archive.writestr('data','bbbb')
            self.assertEqual(path.stat().st_size,item['bytes'])
            with self.assertRaisesRegex(RuntimeError,'SHA256'):fetch.verify_asset(path,item,remote_digest)
            with self.assertRaisesRegex(ValueError,'Unsupported GitHub'):
                fetch.verify_asset(path,item,'sha256:invalid')
    def test_existing_scientific_file_requires_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);dest=base/'data';dest.mkdir();(dest/'sample').write_text('old')
            (dest/'unrelated').write_text('keep');z=base/'input.zip'
            with zipfile.ZipFile(z,'w') as f:f.writestr('sample','current')
            with self.assertRaises(RuntimeError):fetch.extract_archive(z,dest)
            self.assertEqual((dest/'sample').read_text(),'old')
            fetch.extract_archive(z,dest,replace_existing=True)
            self.assertEqual((dest/'sample').read_text(),'current')
            self.assertEqual((dest/'unrelated').read_text(),'keep')
    def test_traversal_preflight_does_not_partially_extract(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);z=base/'input.zip';dest=base/'data'
            with zipfile.ZipFile(z,'w') as f:
                f.writestr('okay','data');f.writestr('../escaped','bad')
            with self.assertRaises(RuntimeError):fetch.extract_archive(z,dest,True)
            self.assertFalse((dest/'okay').exists());self.assertFalse((base/'escaped').exists())

if __name__=='__main__':unittest.main()
