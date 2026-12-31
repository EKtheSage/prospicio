"""Exercise the CRAN test selection and helper rewrite without building R or Rust."""

import shutil
import tempfile
import unittest
from pathlib import Path

import cran_tarball as ct


class TestStaging(unittest.TestCase):
    def test_current_package(self):
        # A new test may run from the repository but fail to stage for
        # R CMD check. Exercise the same staging function on the real suite.
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            tests = stage / "tests"
            shutil.copytree(ct.PKG / "tests", tests, ignore=shutil.ignore_patterns("*.Rout*"))
            total = len(list(tests.glob("test-*.R")))
            omitted = ct.leave_out_tests(stage)
            cases = tests / "cases"
            self.assertEqual(len(list(cases.glob("test-*.R"))), total - len(omitted))
            self.assertGreater(total, len(omitted))
            self.assertTrue((cases / "helper.R").is_file())
            # R CMD check starts a process for each file here: one driver.
            self.assertEqual([p.name for p in tests.glob("*.R")], ["run-all.R"])

    def test_unrecognised_helper_lookup_reports_the_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            tests = stage / "tests"
            tests.mkdir()
            (tests / "test-missing.R").write_text("library(prospicio)\n", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, r"test-missing\.R.*helper"):
                ct.leave_out_tests(stage)

    def test_only_code_needs_the_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            tests = stage / "tests"
            tests.mkdir()
            (tests / "helper.R").write_text("near <- function(a, b) TRUE\n", encoding="utf-8")
            standalone = tests / "test-standalone.R"
            standalone.write_text(
                'source("R/prospicio/tests/helper.R")\n'
                "  # The same example as validation/tests/example.rs\n"
                "stopifnot(near(1, 1))\n",
                encoding="utf-8",
            )
            data = tests / "test-with-data.R"
            data.write_text('read.csv(validation("data", "raa.csv"))\n', encoding="utf-8")
            self.assertEqual(ct.leave_out_tests(stage), [data.name])
            staged = tests / "cases" / standalone.name
            self.assertEqual(staged.read_text(encoding="utf-8").splitlines()[0], 'source("helper.R")')
            self.assertEqual([p.name for p in tests.iterdir() if p.is_file()], ["run-all.R"])


if __name__ == "__main__":
    unittest.main()
