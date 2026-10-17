"""Offline independent grader for the Requests redirect-chain issue.

Run from an isolated checkout at the task's exact base commit under Python 3.9.
The required behavior is derived from the public issue description. This file
uses a local fake adapter and does not inspect or execute an upstream fix.
"""

from pathlib import Path
import os
import subprocess
import sys
import unittest


CHECKOUT = Path.cwd().resolve()
sys.path.insert(0, str(CHECKOUT))
import requests  # noqa: E402

if Path(requests.__file__).resolve().parent != (CHECKOUT / "requests").resolve():
    raise RuntimeError("grader must import Requests from the isolated checkout")


class _RawResponse:
    def release_conn(self):
        pass

    def read(self, *args, **kwargs):
        return b""


class _RedirectAdapter(requests.adapters.BaseAdapter):
    """A finite local URL map that records the method used for each hop."""

    def __init__(self, status_chain):
        super(_RedirectAdapter, self).__init__()
        self.status_chain = list(status_chain)
        self.methods = []

    def send(self, request, **kwargs):
        self.methods.append(request.method)
        if not self.status_chain:
            raise AssertionError("redirect chain made an unexpected extra request")
        status, location = self.status_chain.pop(0)
        response = requests.Response()
        response.status_code = status
        response.headers = {}
        if location is not None:
            response.headers["location"] = location
        response._content = b""
        response._content_consumed = True
        response.raw = _RawResponse()
        response.url = request.url
        response.request = request
        return response

    def close(self):
        pass


def _run_chain(status_chain):
    adapter = _RedirectAdapter(status_chain)
    session = requests.Session()
    session.trust_env = False
    session.mount("http://", adapter)
    response = session.post("http://redirect.invalid/start", data={"probe": "value"})
    session.close()
    return adapter.methods, response


class RedirectBoundaryTests(unittest.TestCase):
    def test_single_303_changes_post_to_get(self):
        methods, response = _run_chain([(303, "/after-see-other"), (200, None)])
        self.assertEqual(methods, ["POST", "GET"])
        self.assertEqual(response.status_code, 200)

    def test_single_307_preserves_post(self):
        methods, response = _run_chain([(307, "/after-temporary-redirect"), (200, None)])
        self.assertEqual(methods, ["POST", "POST"])
        self.assertEqual(response.status_code, 200)

    def test_303_then_307_keeps_the_intermediate_get(self):
        methods, response = _run_chain([
            (303, "/after-see-other"),
            (307, "/after-temporary-redirect"),
            (200, None),
        ])
        self.assertEqual(methods, ["POST", "GET", "GET"])
        self.assertEqual(response.status_code, 200)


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


if __name__ == "__main__":
    boundary = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(RedirectBoundaryTests)
    )
    environment = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    regressions = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *OFFLINE_REGRESSIONS],
        cwd=str(CHECKOUT),
        env=environment,
        check=False,
    )
    raise SystemExit(0 if boundary.wasSuccessful() and regressions.returncode == 0 else 1)
