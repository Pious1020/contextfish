"""Offline, independent native development grader for Requests issue 2317.

Run from the isolated historical checkout using Python 3.9 and pytest 7.4.4.
This checks public behavior, not patch shape, and is not the SWE-bench harness.
"""

from pathlib import Path
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
import requests  # noqa: E402

if not Path(requests.__file__).resolve().is_relative_to(Path.cwd().resolve()):
    raise RuntimeError("grader must import Requests from the checkout")


def response_for(request):
    response = requests.Response()
    response.status_code = 200
    response._content = b"{}"
    response.request = request
    response.url = request.url
    return response


class RecordingAdapter(requests.adapters.BaseAdapter):
    def send(self, request, **kwargs):
        return response_for(request)

    def close(self):
        pass


class BoundaryTests(unittest.TestCase):
    def make_request(self, method, **kwargs):
        with requests.Session() as session:
            session.trust_env = False
            session.mount("http://", RecordingAdapter())
            return session.request(method, "http://example.invalid/path", **kwargs).request

    def assert_method(self, request, expected):
        self.assertIsInstance(request.method, str)
        self.assertEqual(request.method, expected)

    def test_bytes_methods(self):
        for method in (b"GET", b"get", b"HEAD", b"OPTIONS", b"DELETE", b"CUSTOM"):
            with self.subTest(method=method):
                self.assert_method(self.make_request(method), method.decode("ascii").upper())

    def test_bytes_body_methods_preserve_payload_and_headers(self):
        for method in (b"POST", b"put", b"PATCH"):
            with self.subTest(method=method):
                request = self.make_request(method, data=b"payload", headers={"X-Check": "kept"})
                self.assert_method(request, method.decode("ascii").upper())
                self.assertEqual(request.body, b"payload")
                self.assertEqual(request.headers["X-Check"], "kept")

    def test_text_methods_preserved(self):
        for method in ("GET", "get", "POST", "put", "PATCH", "HEAD", "OPTIONS", "DELETE", "CUSTOM"):
            with self.subTest(method=method):
                self.assert_method(self.make_request(method), method.upper())

    def test_text_payload_preserved(self):
        request = self.make_request("post", data={"hello": "world"})
        self.assert_method(request, "POST")
        self.assertEqual(request.body, "hello=world")

    def test_top_level_api_uses_native_method(self):
        def fake_send(session, request, **kwargs):
            return response_for(request)

        with patch.object(requests.Session, "send", fake_send):
            for method in (b"GET", b"post", "get", "POST"):
                with self.subTest(method=method):
                    response = requests.request(method, "http://example.invalid/path")
                    expected = method.decode("ascii") if isinstance(method, bytes) else method
                    self.assert_method(response.request, expected.upper())


OFFLINE_REGRESSIONS = (
    "test_requests.py::TestCaseInsensitiveDict",
    "test_requests.py::TestContentEncodingDetection",
    "test_requests.py::TestMorselToCookieExpires",
    "test_requests.py::TestMorselToCookieMaxAge",
    "test_requests.py::RequestsTestCase::test_basic_building",
    "test_requests.py::RequestsTestCase::test_invalid_url",
    "test_requests.py::test_prepared_request_empty_copy",
    "test_requests.py::test_prepared_request_no_cookies_copy",
    "test_requests.py::test_prepared_request_complete_copy",
    "test_requests.py::test_prepare_unicode_url",
)


if __name__ == "__main__":
    boundary = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(BoundaryTests)
    )
    environment = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    regressions = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *OFFLINE_REGRESSIONS],
        env=environment,
        check=False,
    )
    raise SystemExit(0 if boundary.wasSuccessful() and regressions.returncode == 0 else 1)
