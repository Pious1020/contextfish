"""Independent offline grader for the Requests #2148 exception boundary.

The test is derived from the public issue description: a socket failure while
reading a response body should surface through Requests' exception API. It uses
only a local fake raw response; no network access or upstream fix is involved.
Run with the checkout at the issue's exact base (plus the candidate patch) as
the current working directory.
"""

from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import unittest


CHECKOUT = Path.cwd().resolve()
sys.path.insert(0, str(CHECKOUT))
import requests  # noqa: E402

if Path(requests.__file__).resolve().parent != (CHECKOUT / "requests").resolve():
    raise RuntimeError("grader must import Requests from the isolated checkout")


class _RawStream:
    def __init__(self, chunks=(), error=None):
        self.chunks = tuple(chunks)
        self.error = error

    def stream(self, chunk_size, decode_content=True):
        if self.error is not None:
            raise self.error
        return iter(self.chunks)

    def read(self, chunk_size):
        return b""


def _response(raw):
    response = requests.Response()
    response.raw = raw
    return response


class ResponseReadBoundaryTests(unittest.TestCase):
    def test_socket_error_is_exposed_as_requests_connection_error(self):
        response = _response(_RawStream(error=socket.error("synthetic reset")))
        with self.assertRaises(requests.exceptions.ConnectionError):
            _ = response.content

    def test_successful_stream_still_assembles_content(self):
        response = _response(_RawStream(chunks=(b"first", b" second")))
        self.assertEqual(response.content, b"first second")

    def test_existing_decode_error_mapping_is_preserved(self):
        decode_error = requests.packages.urllib3.exceptions.DecodeError(
            "synthetic decode failure"
        )
        response = _response(_RawStream(error=decode_error))
        with self.assertRaises(requests.exceptions.ContentDecodingError):
            _ = response.content


OFFLINE_REGRESSIONS = (
    "test_requests.py::TestCaseInsensitiveDict::test_mapping_init",
    "test_requests.py::TestContentEncodingDetection::test_html_charset",
    "test_requests.py::TestMorselToCookieExpires::test_expires_valid_str",
    "test_requests.py::TestMorselToCookieMaxAge::test_max_age_valid_int",
    "test_requests.py::RequestsTestCase::test_basic_building",
    "test_requests.py::RequestsTestCase::test_invalid_url",
    "test_requests.py::RequestsTestCase::test_no_content_length",
    "test_requests.py::RequestsTestCase::test_path_is_not_double_encoded",
    "test_requests.py::RequestsTestCase::test_params_are_added_before_fragment",
    "test_requests.py::RequestsTestCase::test_headers_on_session_with_None_are_not_sent",
)


def main():
    boundary = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ResponseReadBoundaryTests)
    )
    environment = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    regressions = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *OFFLINE_REGRESSIONS],
        cwd=str(CHECKOUT),
        env=environment,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    print(regressions.stdout, end="")
    summary = {
        "checkout": str(CHECKOUT),
        "boundary_tests_passed": boundary.testsRun - len(boundary.failures) - len(boundary.errors),
        "boundary_tests_run": boundary.testsRun,
        "upstream_offline_test_returncode": regressions.returncode,
        "upstream_offline_test_count": len(OFFLINE_REGRESSIONS),
    }
    print(json.dumps(summary, sort_keys=True))
    return 0 if boundary.wasSuccessful() and regressions.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
