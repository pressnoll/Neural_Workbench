from tests.fixtures.models import bug_shape
from tests.test_inspect import cli
from tests.test_shapes import run


def test_failure():
    r = cli("tests/fixtures/models/bug_shape.py:build", "--forward")
    assert r["error"]["module_path"] == "1" and r["error"]["line"] == 8
    assert r["root"]["children"][0]["out_shapes"][0]["shape"] == [2, 20]
    assert r["root"]["children"][1]["in_shapes"][0]["shape"] == [2, 20]
    m = bug_shape.build().to("meta")
    assert run(m, {"input": bug_shape.EXAMPLE_INPUT["input"].to("meta")}).error
    assert all(not x._forward_hooks and not x._forward_pre_hooks for x in m.modules())


def test_dynamic_error():
    error = cli("tests/fixtures/models/bug_dynamic.py:build", "--forward")["error"]
    assert "value-dependent" in error["message"] and error["line"] == 9
