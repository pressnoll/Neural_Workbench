import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

import pytest
import torch

import neuratrace as nt
from neuratrace import browser, notebook


@pytest.fixture(autouse=True)
def environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for var in (
        "NEURATRACE_OPEN_BROWSER",
        "NEURATRACE_JUPYTER_BASE",
        "KAGGLE_KERNEL_RUN_TYPE",
        "KAGGLE_URL_BASE",
        "JUPYTERHUB_SERVICE_PREFIX",
        "COLAB_RELEASE_TAG",
    ):
        monkeypatch.delenv(var, raising=False)
    template = tmp_path / "template"
    template.write_text("__NT_REPORT__")
    monkeypatch.setattr(browser, "TEMPLATE", template)
    monkeypatch.setattr(
        browser.webbrowser,
        "open_new_tab",
        lambda url: pytest.fail("host browser called"),
    )
    monkeypatch.setattr(notebook, "KAGGLE", tmp_path)
    frontend = Mock()
    monkeypatch.setattr(notebook, "import_module", lambda module: frontend)
    return frontend


def test_colab(environment, monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    r = nt.inspect(torch.nn.Identity())
    environment.download.assert_called_once_with(r.viewer_path)
    assert Path(r.viewer_path).exists() and r.viewer_url is None


def test_colab_failure(environment, capsys):
    environment.download.side_effect = RuntimeError()
    r = nt.inspect(torch.nn.Identity(), delivery="colab")
    assert r.viewer_path in capsys.readouterr().out and r.status == "ok"


def test_kaggle(environment, monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setenv("NEURATRACE_JUPYTER_BASE", "/")
    r = nt.inspect(torch.nn.Identity())
    assert Path(r.viewer_path).parent == tmp_path
    assert r.viewer_url is None
    environment.FileLink.assert_called_once()
    assert r.viewer_path not in r.model_dump_json()


def test_detection(monkeypatch):
    shell = SimpleNamespace(kernel=object())
    monkeypatch.setitem(
        sys.modules, "IPython", SimpleNamespace(get_ipython=lambda: shell)
    )
    assert notebook.detect() == "jupyter"
    shell.kernel = None
    assert notebook.detect() == "local"


@pytest.mark.parametrize(
    "base", ["//other/", "https://other/", "/../", "/user/%2f/", "/user/test"]
)
def test_invalid_proxy_prefix(base, monkeypatch):
    monkeypatch.setenv("NEURATRACE_JUPYTER_BASE", base)
    assert notebook.proxy_base() is None


def test_real_loopback(monkeypatch, environment):
    monkeypatch.setenv("NEURATRACE_JUPYTER_BASE", "/user/test/")
    r = nt.inspect(torch.nn.Identity(), delivery="jupyter")
    port, route = r.viewer_url.removeprefix("/user/test/proxy/").split("/")
    host = f"http://127.0.0.1:{port}/"
    opener = build_opener(ProxyHandler({}))
    with opener.open(host + route, timeout=3) as response:
        assert response.read() == Path(r.viewer_path).read_bytes()
        assert response.headers["Cache-Control"] == "no-store"
        assert "sandbox allow-scripts" in response.headers["Content-Security-Policy"]
    with pytest.raises(HTTPError) as error:
        opener.open(host + "wrong", timeout=3)
    assert error.value.code == 404
    assert route not in r.model_dump_json()
    assert environment.display.call_count == 2


def test_proxy_failure(monkeypatch, environment):
    monkeypatch.setenv("NEURATRACE_JUPYTER_BASE", "/")
    monkeypatch.setattr(notebook, "open_proxy", Mock(side_effect=OSError()))
    r = nt.inspect(torch.nn.Identity(), delivery="jupyter")
    assert r.viewer_url is None and Path(r.viewer_path).is_file()
    environment.FileLink.assert_called_once()


def test_disabled(environment):
    r = nt.inspect(torch.nn.Identity(), browser=False, delivery="colab")
    assert not r.viewer_path
    environment.download.assert_not_called()


def test_invalid_delivery():
    with pytest.raises(ValueError):
        nt.inspect(torch.nn.Identity(), delivery="unknown")


def test_unwritable_directory(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(notebook, "directory", lambda target: tmp_path / "missing")
    r = nt.inspect(torch.nn.Identity(), delivery="jupyter")
    assert r.status == "ok" and r.viewer_path is None
    assert "writable" in capsys.readouterr().err


def test_expired_link():
    import time

    link = notebook.open_proxy(b"expired", "/", ttl=0.02)
    port, route = link.removeprefix("/proxy/").split("/")
    time.sleep(0.1)
    with pytest.raises(OSError):
        build_opener(ProxyHandler({})).open(
            f"http://127.0.0.1:{port}/{route}", timeout=1
        )
