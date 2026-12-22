import json, pytest, torch
from PIL import Image
from demo import fixture
from vision.assignment import build_assignment
from validation import volunteer_summary
from workflow import cutter, log_inspector
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


@pytest.mark.parametrize("bad", ["white", "black", "corrupt"])
def test_reject(tmp_path, bad):
    p = tmp_path / "image.png"
    if bad == "corrupt":
        p.write_bytes(b"bad")
    else:
        Image.new("L", (500, 500), bad).save(p)
    with pytest.raises(ValueError, match="Retry"):
        cutter.cut(p)


def test_stock_tilt(tmp_path):
    p = tmp_path / "paper.png"
    Image.new("RGB", (300, 400), (245, 227, 214)).save(p)
    b = [dict(text="one two three")]

    def generate(a):
        return build_assignment(
            fixture(b), b, tmp_path, seed=11, paper_photo=p, tilt_deg=a, ruled=False
        )[0]

    first = generate(0.6)
    assert first.tobytes() == generate(0.6).tobytes()
    assert first.getpixel((400, 400))[0] > first.getpixel((400, 400))[2]
    positions = json.loads((tmp_path / "layout.json").read_text())
    assert [item["index"] for item in positions] == [0, 1, 2]
    assert all(
        0 < x < 1240 and 0 < y < 1754 for i in positions for x, y in i["polygon"]
    )
    assert first.tobytes() != generate(0).tobytes()
    with pytest.raises(ValueError):
        generate(3)


def test_tensorboard(tmp_path):
    with SummaryWriter(str(tmp_path)) as writer:
        log_inspector(writer, 1, torch.tensor([[0.5]]), torch.tensor([[-0.5]]))
        log_inspector(writer, 2, torch.tensor([[1.0]]), torch.tensor([[-2.0]]))
    a = EventAccumulator(str(tmp_path)).Reload()
    assert len(a.Scalars("Inspector/accuracy")) == 2
    assert [v.value for v in a.Scalars("Inspector/real_to_fake_hinge_ratio")] == [1.0]


def test_volunteer_gate():
    rows = [
        dict(
            id=f"V{i:02}",
            sha256=f"{i:064x}",
            consent="yes",
            auto="pass" if i <= 16 else "fail",
            pipeline="pass",
            reason="test",
        )
        for i in range(1, 21)
    ]
    assert volunteer_summary(rows)["target_met"]
    rows[0]["auto"] = "fail"
    assert not volunteer_summary(rows)["target_met"]
    rows[0]["consent"] = ""
    with pytest.raises(ValueError):
        volunteer_summary(rows)
