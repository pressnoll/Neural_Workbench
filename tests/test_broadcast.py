from neuratrace.runner.shapes import parse
from tests.fixtures.models import bug_broadcast
from tests.test_inspect import cli
from tests.test_shapes import run


def test_broadcast():
    target = "tests/fixtures/models/bug_broadcast.py:build"
    assert not cli(target, "--forward")["warnings"]
    w = cli(target, "--warn-broadcast")["warnings"]
    assert (
        len(w) == 1 and w[0]["line"] == 9 and w[0]["file"].endswith("bug_broadcast.py")
    )
    assert not run(
        bug_broadcast.build(), parse(["x:float32[2,1,8,8]", "y:float32[2,4,8,8]"])
    ).warnings


def test_deduplicate_and_override(tmp_path):
    path = tmp_path / "pair.py"
    path.write_text("""import torch
EXAMPLE_INPUT={'x':torch.ones(4),'y':torch.ones(4)}
class Pair(torch.nn.Module):
    def forward(self,x,y):
        return x+y,y+x
def build():
    return Pair()
""")
    data = cli(
        str(path) + ":build",
        "--warn-broadcast",
        "--input",
        "x:float32[5]",
        "--input",
        "y:float32[5,1]",
    )
    assert data["status"] == "ok"
    assert len(data["warnings"]) == 1
    assert data["warnings"][0]["line"] == 5
    assert data["root"]["out_shapes"][1]["shape"] == [5, 5]
