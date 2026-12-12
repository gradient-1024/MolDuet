"""Exercise native-library loading in an isolated interpreter."""
import os
from importlib.metadata import distribution
from pathlib import Path
import platform
import re
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]


class NativeImportTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux") and platform.libc_ver()[0] == "glibc",
                         "ELF symbol-binding isolation is specific to Linux/glibc")
    def test_scoring_import_keeps_boost_globals_in_their_own_library(self):
        # Other tests import RDKit first. A separate process prevents that from
        # masking an unsafe dependency order in the production scoring entrypoint.
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT),
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        libraries = {
            package: list(Path(distribution(package).locate_file(package + ".libs")).glob(
                "libboost_program_options*.so*"))
            for package in ("rdkit", "vina")
        }
        if not all(libraries.values()):
            self.skipTest("These builds do not bundle both Boost program_options libraries")
        env["LD_DEBUG"] = "bindings"
        env.pop("LD_DEBUG_OUTPUT", None)  # Keep diagnostics in captured stderr, never a file.
        result = subprocess.run(
            [sys.executable, "-B"] + (["-P"] if sys.version_info >= (3,11) else []) + ["-c", "import evaluation.score_pose"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        # A wrong binding causes two Boost static destructors to release the
        # same std::string. It can remain latent even when the process exits 0.
        pattern = re.compile(
            r"binding file (.+?) \[\d+\] to (.+?) \[\d+\]: "
            r"normal symbol [`']_ZN5boost15program_options3argE['`]"
        )
        bindings = pattern.findall(result.stderr)
        sources = {Path(source).resolve() for source, _ in bindings}
        boost_libraries = {path.resolve() for paths in libraries.values() for path in paths}
        for package, paths in libraries.items():
            self.assertTrue(any(path.resolve() in sources for path in paths),
                            f"The Linux loader did not report {package}'s Boost global binding")
        for source, provider in bindings:
            if Path(source).resolve() in boost_libraries:
                self.assertEqual(Path(source).resolve(), Path(provider).resolve(),
                                 f"A Boost global was interposed across libraries: {source} -> {provider}")


if __name__ == "__main__":
    unittest.main()
