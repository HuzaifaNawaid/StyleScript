import numpy as np, pytest, json
from vision.edges import separate, extend
from vision.assignment import word_mask, validate_layout, build_assignment
from demo import fixture
from review_import import fingerprints, apply_reviews
from PIL import Image


def test_keep_connected():
    p = np.full((100, 180), 255, np.uint8)
    p[10:50, 4:95] = 0
    p[34:91, 120:176] = 0
    assert separate(p, (0, 0, 180, 100)) == (4, 10, 91, 40)
    p[45:48, 85:134] = 0
    assert separate(p, (0, 0, 180, 100)) == (0, 0, 180, 100)


def test_suffix_on_rule():
    p = np.full((110, 300), 255, np.uint8)
    p[48:88, 52:135] = 0
    p[89, :] = 200
    p[34:90, 152:156] = 0
    p[84:88, 152:174] = 0
    assert extend(p, (50, 50, 100, 40)) == (50, 34, 124, 56)
    p[89, :] = 255
    assert extend(p, (50, 50, 100, 40)) == (50, 50, 100, 40)


def test_faint():
    p = np.full((35, 70), 255, np.uint8)
    p[10:26, 7:55] = 176
    assert np.asarray(word_mask(p, 30)).max() > 175


def test_short_final_line(tmp_path):
    blocks = [
        dict(
            text="one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
        )
    ]
    build_assignment(fixture(blocks), blocks, tmp_path, varied=False)
    pos = json.loads((tmp_path / "layout.json").read_text())
    assert abs(pos[-1]["box"][3] - pos[-2]["box"][3]) < 15


def test_reject_collision():
    with pytest.raises(ValueError, match="Overlapping"):
        validate_layout(
            [dict(index=j, page=1, box=[200, 130, 300, 155]) for j in range(2)], 2
        )


def test_reordered_review(tmp_path):
    folder = tmp_path / "P001" / "auto"
    folder.mkdir(parents=True)
    Image.new("L", (768, 480), 255).save(folder / "review.png")
    boxes = [dict(xywh=[i * 20, 0, 16, 10]) for i in range(10)]
    report = folder / "report.json"
    report.write_text(json.dumps(dict(selected=boxes)))
    archive = tmp_path / "reviews.json"
    archive.write_text(json.dumps({"source": {next(fingerprints(folder)): "0"}}))
    report.write_text(json.dumps(dict(selected=boxes[::-1])))
    apply_reviews(tmp_path, {"P001": ["input", "source"]}, archive)
    assert (folder.parent / "marks.txt").read_text() == "?????????0"
