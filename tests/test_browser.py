from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

import neuratrace as nt
from neuratrace import browser


@pytest.fixture
def launch(monkeypatch, tmp_path):
    template = tmp_path / "viewer.html"
    template.write_text("<script>__NT_REPORT__</script>")
    monkeypatch.setattr(browser, "TEMPLATE", template)
    monkeypatch.setattr(browser.tempfile, "tempdir", str(tmp_path))
    monkeypatch.delenv("NEURATRACE_OPEN_BROWSER", raising=False)
    monkeypatch.setenv("DISPLAY", ":1")
    handler = Mock()
    monkeypatch.setattr(browser.webbrowser, "open_new_tab", handler)
    return handler


@pytest.mark.parametrize("outcome", [True, False, OSError("no browser")])
def test_browser(launch, outcome, capsys, tmp_path):
    launch.side_effect = [outcome]
    model = torch.nn.Linear(2, 1)
    result = nt.inspect(model)
    launch.assert_called_once_with(result.viewer_url)
    assert result.viewer_url in capsys.readouterr().err
    assert "viewer_url" not in result.model_dump_json()
    assert result.status == "ok"
    html = next(tmp_path.glob("neuratrace-*.html")).read_text()
    assert '"param_count": 3' in html


def test_disabled(launch, monkeypatch, tmp_path):
    model = torch.nn.Identity()
    assert nt.inspect(model, browser=False).viewer_url is None
    monkeypatch.setenv("NEURATRACE_OPEN_BROWSER", "0")
    assert nt.inspect(model).viewer_url is None
    assert not list(tmp_path.glob("neuratrace-*.html"))
    assert nt.inspect(model, browser=True).viewer_url
    launch.assert_called_once()


def test_isolated_files_and_escaping(launch, tmp_path):
    model = torch.nn.Identity()
    model.extra_repr = lambda: "</script><script>alert(1)</script>"
    one = nt.inspect(model)
    two = nt.inspect(torch.nn.Linear(2, 1), torch.ones(1, 4))
    assert one.viewer_url != two.viewer_url
    assert two.status == "error"
    for path in tmp_path.glob("neuratrace-*.html"):
        assert path.read_text().count("</script>") == 1


def test_missing_bundle(launch, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(browser, "TEMPLATE", Path(tmp_path, "missing"))
    result = nt.inspect(torch.nn.Identity())
    assert result.status == "ok" and result.viewer_url is None
    assert "pnpm -C web build" in capsys.readouterr().err
    launch.assert_not_called()
