from types import SimpleNamespace
import json
import pytest
import torch
from data.loader import load_config, Word
from models.reader import Reader
from models.writer_check import WriterCheck
import reference_training as rt


def dataset(prefix, tokens):
    pools = {prefix+str(i): [] for i in range(8)}
    targets = []
    for writer, pool in pools.items():
        for i,t in enumerate(tokens*2):
            word = Word(f"{writer}-{i}",None,writer,t,True)
            pool.append(word)
            targets.append(word)
    return SimpleNamespace(writers=set(pools), references=pools, targets=targets,
                           writer_indices={w:i for i,w in enumerate(pools)})


WORDS = "the cat dog one two six size stop post and on in he his its go".split()


def test_sampler():
    ds = dataset("t",WORDS)
    groups = rt.Groups(ds,set(WORDS),load_config()["reference_training"])
    audit = groups.audit(updates=3)
    assert audit["draws"] == 96 and audit["epochs_started"] == 2
    assert sum(audit["eligible_counts"].values()) == len(ds.targets)
    assert groups.epoch(3) == groups.epoch(3)
    assert groups.audit(8)["distinct_crops"] == len(ds.targets)
    for group in groups.epoch(0)[0]:
        excluded = {w.text for w in group}
        refs = rt.references(ds,group[0].writer,excluded,"seed")
        assert len(set(refs)) == 10 and all(w.text not in excluded for w in refs)


def test_loss():
    y = torch.ones(2,1,32,128)
    y[:,:,3:24,4:10] = -1
    weights = [.5,.3,.2]
    assert rt.reconstruction(y,y,weights)[0].item() == pytest.approx(0)
    blank = torch.ones_like(y,requires_grad=True)
    loss, metrics = rt.reconstruction(blank,y,weights)
    loss.backward()
    assert torch.isfinite(blank.grad).all() and blank.grad.abs().sum()>0
    assert metrics["dice_loss"] > .99


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg = load_config()
    data = SimpleNamespace(train=dataset("t",WORDS+["outside"]),
                           val=dataset("v",WORDS+["outside","novel"]*2),
                           writer_check=WriterCheck(cfg,8),reader=Reader(),identity={"source":"synthetic"})
    monkeypatch.setattr(rt,"vocabulary",lambda ds,scope="initial":set(WORDS+["outside"] if scope=="full" else WORDS))
    monkeypatch.setattr(rt,"check_data",lambda data,cfg:rt.Groups(data.train,set(WORDS),cfg["reference_training"]))
    monkeypatch.setattr(rt.Program,"_image",lambda self,key:torch.linspace(-1,1,4096).view(1,32,128))
    return lambda name:rt.Program(data,cfg,tmp_path,name)


def test_zero_and_review(setup):
    run = setup("trial")
    assert run.run() == 0
    folder = run.out/"update-00000"
    assert json.loads((folder/"metrics.json").read_text())["gpu_hours"] == 0
    assert (folder/"swaps.png").exists() and (folder/"blind-07.png").exists()
    key = json.loads((folder/"private-key.json").read_text())
    assert rt.preliminary(folder,{k:"?" for k in key})["human_reviewers"]==0
    with pytest.raises(ValueError):
        run.run()
    with pytest.raises(ValueError,match="approval"):
        run.run(2,resume=True,stage="content")


def test_resume_and_gradients(setup,monkeypatch):
    monkeypatch.setattr(rt.Program,"evaluate",lambda self,path: (path.mkdir(exist_ok=True) or
                        {"validation":{"reconstruction":1.}}))
    run = setup("trial")
    for a,b in zip(run.writer.body.parameters(),run.e.body.parameters()):
        assert torch.equal(a,b) and a.data_ptr()!=b.data_ptr()
    run.run(1)
    assert all(run.last_metrics[k]>0 for k in ("generator_grad","text_grad","style_grad"))
    assert all(p.grad is None for m in (run.reader,run.writer) for p in m.parameters())
    assert run.d is None and run.last_metrics["noise"]==0
    assert run.last_metrics["total"] == run.last_metrics["reconstruction"]
    assert all(k not in run.last_metrics for k in ("content", "style", "adversarial"))
    assert run.runtime_seconds > 0
    random_probe = torch.rand(3)
    run.update()
    restart = setup("trial")
    assert restart.open(resume=True) == 1
    assert torch.equal(random_probe, torch.rand(3))
    restart.run(2,resume=True)
    for a,b in zip(run.g.parameters(),restart.g.parameters()):
        assert torch.equal(a,b)
    assert run.last_metrics==restart.last_metrics
    restart.identity["schema"]=9
    with pytest.raises(ValueError,match="identity"):
        restart.run(3,resume=True)


def test_later_stages_require_approval(setup,monkeypatch):
    monkeypatch.setattr(rt,"ENDS",tuple(range(1,8)))
    monkeypatch.setattr(rt.Program,"evaluate",lambda self,path: (path.mkdir(exist_ok=True) or
                        {"validation":{"reconstruction":1.}}))
    run = setup("later")
    run.run(1)
    for step,stage in enumerate(rt.STAGES[1:],2):
        approval = dict(sha256=rt.file_digest(run.ck/f"step-{step-1:05}.pt"),approve=stage,evidence="synthetic")
        run=setup("later")
        run.run(step,resume=True,stage=stage,approval=approval,weight=.01 if 3<=step<=5 else None)
    assert run.last_metrics["adversarial"] and run.last_metrics["style"]


def test_milestone_integrity(setup, monkeypatch):
    monkeypatch.setattr(rt.Program,"evaluate",lambda self,path: (path.mkdir(exist_ok=True) or
                        {"validation":{"reconstruction":1.}}))
    run = setup("integrity")
    run.open()
    record = run.out / "update-00000" / "complete.json"
    record.write_text(json.dumps({"sha256":"mismatch"}))
    with pytest.raises(ValueError,match="disagree"):
        setup("integrity").open(resume=True)


def test_notebook_has_no_automatic_training():
    path = rt.Path(rt.__file__).parent / "notebooks/05_reference_training.ipynb"
    notebook = json.loads(path.read_text())
    cells = [c for c in notebook["cells"] if c["cell_type"]=="code"]
    assert len(cells)==10 and notebook["nbformat"] == 4
    for cell in cells:
        assert not cell["outputs"] and cell["execution_count"] is None
        compile("".join(cell["source"]),str(path),"exec")
    assert "RUN_TRAINING = False" in "".join(cells[7]["source"])
