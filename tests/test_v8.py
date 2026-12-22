from bridge import generate_document, validate_words
from vision.assignment import build_assignment
from vision.boundary import isolate
import json, torch, pytest, numpy as np


def sample():
    t = torch.ones(3, 1, 32, 128)
    t[:, :, 5:25, 4:55] = -1
    return t


def test_integration(tmp_path):
    def predict(tokens, refs):
        assert tokens == ["Total", "12", "12"] and refs.shape == (1, 10, 1, 32, 128)
        return sample()

    generate_document(
        predict,
        torch.ones(10, 1, 32, 128),
        [dict(kind="total", text="Total", debit="12", credit="12")],
        tmp_path,
    )
    assert [
        b["box"][2] for b in json.loads((tmp_path / "layout.json").read_text())[1:]
    ] == [906, 1160]


def test_invalid_count():
    with pytest.raises(ValueError):
        validate_words(sample(), [dict(text="a b")])


def test_crossing():
    a = np.full((100, 120), 255, np.uint8)
    a[15:60, 25:35] = 0
    a[45:52, 25:80] = 0
    a[75:80, 40:70] = 0
    crop, _ = isolate(a, (22, 22, 60, 40))
    assert crop.shape == (45, 55)


def test_seed(tmp_path):
    args = (sample(), [dict(text="one two three")])
    a = build_assignment(*args, tmp_path / "a")[0]
    b = build_assignment(*args, tmp_path / "b")[0]
    assert a.tobytes() == b.tobytes()
