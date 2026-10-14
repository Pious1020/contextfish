"""Reject untrusted package bytes and nonregular binary members."""
import base64
import hashlib
import importlib.util
import io
from pathlib import Path
import tarfile

import pytest

spec = importlib.util.spec_from_file_location("vista_bootstrap", Path(__file__).resolve().parents[1] / "bench/vista/bootstrap.py")
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


@pytest.mark.parametrize("output", ["2.0.29", "opencode v2.0.29\n", "opencode v2.0.30", "opencode v2.0.29-beta.1"])
def test_version_banner_cannot_accept_another_release(output):
    if output.strip() in ("2.0.29", "opencode v2.0.29"):
        assert bootstrap.require_version(output, "2.0.29") == "2.0.29"
    else:
        with pytest.raises(RuntimeError):
            bootstrap.require_version(output, "2.0.29")


@pytest.mark.parametrize("kind", ["regular", "symlink", "bad-digest"])
def test_binary_is_pinned_and_never_extracts_symlinks(tmp_path, kind):
    archive = tmp_path / "package.tgz"
    with tarfile.open(archive, "w:gz") as bundle:
        member = tarfile.TarInfo("package/bin/opencode")
        if kind == "symlink":
            member.type = tarfile.SYMTYPE
            member.linkname = "/tmp/elsewhere"
            bundle.addfile(member)
        else:
            member.size = 4
            bundle.addfile(member, io.BytesIO(b"fake"))
    integrity = "sha512-" + base64.b64encode(hashlib.sha512(archive.read_bytes()).digest()).decode()
    target = tmp_path / "opencode"
    if kind != "regular":
        with pytest.raises(ValueError):
            bootstrap.install_binary(archive, integrity if kind == "symlink" else "sha512-invalid", target)
        assert not target.exists()
    else:
        bootstrap.install_binary(archive, integrity, target)
        assert target.read_bytes() == b"fake"
        with pytest.raises(FileExistsError):
            bootstrap.install_binary(archive, integrity, target)
