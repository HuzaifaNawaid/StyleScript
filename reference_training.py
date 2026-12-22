"""Staged reference-conditioned training. Run via notebook 05. No S3 initialization."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
from string import ascii_lowercase
from time import monotonic

import numpy as np
import torch

from data.preprocess import preprocess_word
from data.smoke_loader import atomic_json
from evaluation.joint_gan import _decode, _grid
from evaluation.metrics import edit_distance
from models.generator import Generator
from models.style_encoder import StyleEncoder
from models.text_encoder import encode_word
from train import atomic_save, file_digest, model_config, _rng_state, _restore_rng, gradient_norm, check_finite

STAGES = ("initial", "supervised", "content", "style", "adversarial", "expanded", "full")
ENDS = (4000, 12000, 14000, 16000, 22000, 32000, 52000)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def vocabulary(dataset, scope="initial"):
    counts = Counter(t for _, t in {(w.writer, w.text) for w in dataset.targets})
    if scope == "full":
        return set(counts)
    if scope == "expanded":
        return {t for t in counts if len(t) <= 8 and counts[t] >= 5}
    return {t for t in counts if 2 <= len(t) <= 6 and counts[t] >= 20} | {"size"}


def references(dataset, writer, excluded, seed):
    pool = [w for w in dataset.references[writer] if w.text.casefold() not in excluded]
    refs = random.Random(seed).sample(pool, 10)
    if len({w.word_id for w in refs}) != 10 or any(w.writer != writer for w in refs):
        raise ValueError("Invalid reference group")
    return refs


class Groups:
    """Random-access epoch order. Rotate labels first, then occurrences of each label."""
    def __init__(self, dataset, vocab, options):
        self.dataset = dataset
        self.seed = options["seed"]
        self.size, self.width = options["writers"], options["targets"]
        slots = options["samples_per_writer_epoch"]
        if (self.size, self.width, slots) != (8, 4, 8):
            raise ValueError("This schedule requires 8 writers, four targets and two rounds.")
        groups = defaultdict(lambda: defaultdict(list))
        for w in dataset.targets:
            if w.text in vocab:
                groups[w.writer][w.text].append(w)
        self.writers = sorted(groups)
        if set(groups) != dataset.writers or len(groups) < 8 or len(groups) % 4:
            raise ValueError("Need full writer coverage and complete groups")
        self.rings = {}
        self.count = 0
        for writer in self.writers:
            rng = random.Random(f"{self.seed}:{writer}")
            words = groups[writer]
            for crops in words.values():
                rng.shuffle(crops)
                self.count += len(crops)
            # Reserve one slot for a rare-letter word if present. Cycle all other
            # labels without replacement, independently of their crop frequencies.
            rare = [t for t in words if set(t) & set("jqxz")]
            regular = [t for t in words if t not in rare]
            if len(regular) < 7:
                rare, regular = [], list(words)
            rng.shuffle(regular)
            rng.shuffle(rare)
            if len(words) < slots:
                raise ValueError("Insufficient different words for a writer epoch")
            self.rings[writer] = words, regular, rare

    def __len__(self):
        return len(self.writers) * 2 // self.size

    def choose(self, writer, epoch):
        words, regular, rare = self.rings[writer]
        picked = []
        for ring, count in ((rare, int(bool(rare))), (regular, 8 - int(bool(rare)))):
            for pos in range(epoch * count, (epoch + 1) * count):
                cycle, index = divmod(pos, len(ring))
                crops = words[ring[index]]
                picked.append(crops[cycle % len(crops)])
        random.Random(f"{self.seed}:order:{epoch}:{writer}").shuffle(picked)
        return picked

    def epoch(self, epoch):
        order = self.writers.copy()
        random.Random(f"{self.seed}:writers:{epoch}").shuffle(order)
        picks = {w: self.choose(w, epoch) for w in order}
        groups = [picks[w][i:i+4] for i in (0, 4) for w in order]
        return [groups[i:i+8] for i in range(0, len(groups), 8)]

    def audit(self, epochs=31, *, updates=None):
        seen, counts, letters = set(), Counter(), Counter()
        if updates is None:
            updates = epochs * len(self)
        epochs = (updates + len(self) - 1) // len(self)
        for ep in range(epochs):
            used = set()
            for batch in self.epoch(ep)[:updates - ep * len(self)]:
                if len({g[0].writer for g in batch}) != 8:
                    raise ValueError("Repeated writer in batch")
                for group in batch:
                    if len({w.text for w in group}) != 4:
                        raise ValueError("Repeated target label")
                    for w in group:
                        if w.word_id in used:
                            raise ValueError("Repeated crop within epoch")
                        used.add(w.word_id)
                        counts[w.text] += 1
                        letters.update(w.text)
            seen.update(used)
        raw = Counter()
        for words, _, _ in self.rings.values():
            raw.update({text: len(crops) for text, crops in words.items()})
        return dict(epochs_started=epochs, updates=updates, distinct_crops=len(seen), available=self.count,
                    eligible_counts=dict(sorted(raw.items())), sampled_counts=dict(sorted(counts.items())),
                    words=len(counts), letters=dict(sorted(letters.items())),
                    most_common=counts.most_common(5), draws=sum(counts.values()))


def reconstruction(fake, target, weights):
    """Per-image normalized 3:1 L1, soft Dice and soft tone coverage on continuous ink."""
    x, y = ((1 - t.flatten(1)) / 2 for t in (fake, target))
    w = 1 + 2 * (y >= .25).float()
    mae = (((x-y).abs()*w).sum(1) / w.sum(1)).mean()
    dice = (1 - (2*(x*y).sum(1)+1e-6) / ((x*x+y*y).sum(1)+1e-6)).mean()
    levels = x.new_tensor([.25, .50, .75])

    def mass(ink):
        return ((ink[..., None]-levels)/.15+.5).clamp(0, 1).sum(1)

    a, b = mass(x), mass(y)
    tone = ((a-b).abs()/(a+b+1e-5)).mean()
    total = sum(c*l for c, l in zip(weights, (mae, dice, tone), strict=True))
    return total, dict(weighted_l1=mae.item(), dice_loss=dice.item(), coverage_loss=tone.item())


def check_data(data, cfg):
    if data.train.writers & data.val.writers:
        raise ValueError("Writer overlap")
    vocab = vocabulary(data.train)
    groups = Groups(data.train, vocab, cfg["reference_training"])
    if (len(vocab), groups.count, len(groups.writers), len(data.val.writers)) != (299, 42309, 524, 66):
        raise ValueError("Unexpected IAM curriculum or writer counts")
    if set("".join(vocab)) != set(ascii_lowercase):
        raise ValueError("Incomplete alphabet")
    for dataset in (data.train, data.val):
        for pool in dataset.references.values():
            common = Counter(w.text.casefold() for w in pool).most_common(4)
            if len(pool) - sum(n for _, n in common) < 10:
                raise ValueError("Cannot exclude all four targets")
    return groups


def fixed_panels(data, groups):
    """Persist ID-only plans. Outside and novel strata stay relative to the initial curriculum."""
    vocab = vocabulary(data.train)
    all_words = vocabulary(data.train, "full")
    reference_words = {r.text.casefold() for pool in data.train.references.values() for r in pool}
    panels = {}
    for name, dataset, pool, n in (
        ("train", data.train, [w for g in groups.epoch(0)[0] for w in g], 32),
        ("validation", data.val, [w for w in data.val.targets if w.text in vocab], 100),
        ("outside", data.val, [w for w in data.val.targets if w.text in all_words and w.text not in vocab], 32),
        ("novel", data.val, [w for w in data.val.targets if w.text not in all_words and w.text not in reference_words], 32),
    ):
        rng = random.Random(f"{groups.seed}:panel:{name}")
        rng.shuffle(pool)
        seen = Counter()
        selected = []
        for _ in range(n):
            w = min(pool, key=lambda t: seen[t.writer])
            pool.remove(w)
            seen[w.writer] += 1
            refs = references(dataset, w.writer, {w.text}, f"panel:{groups.seed}:{w.word_id}")
            selected.append((w.word_id, w.text, [r.word_id for r in refs]))
        panels[name] = selected
    probes = ["got", "tog", "stop", "post", "cat", "car", "the", "she", "one", "on"]
    writers = sorted(data.val.writers)
    rng = random.Random(groups.seed)
    panels["swaps"] = [[r.word_id for r in references(data.val, w, set(probes), f"swap:{w}")]
                       for w in rng.sample(writers, 4)]
    panels["substitutions"] = probes
    return panels


class Program:
    """One run, one writer process. All budgets are absolute Generator updates."""
    def __init__(self, data, cfg, root, name, device="cpu"):
        if not name or Path(name).name != name or name == "..":
            raise ValueError("Use a simple run name")
        self.data, self.cfg = data, cfg
        self.opt = cfg["reference_training"]
        self.device = torch.device(device)
        self.groups = check_data(data, cfg)
        self.panels = fixed_panels(data, self.groups)
        self.index = {w.word_id: w for ds in (data.train, data.val)
                      for pool in ds.references.values() for w in pool}
        self.out, self.ck = [Path(root)/kind/"m2-reference"/name for kind in ("outputs", "checkpoints")]
        dependencies = ("train.py", "models/generator.py", "models/text_encoder.py", "models/style_encoder.py",
                        "models/reader.py", "models/writer_check.py", "models/discriminator.py",
                        "data/loader.py", "data/preprocess.py", "evaluation/joint_gan.py")
        self.identity = dict(schema=1, modules={f: file_digest(Path(__file__).parent/f) for f in dependencies},
                             artifacts=data.identity, cfg=json.loads(json.dumps(cfg)), panels=digest(self.panels),
                             vocabulary=sorted(vocabulary(data.train)), torch=str(torch.__version__),
                             device=str(self.device), source=file_digest(__file__),
                             init="fresh-generator+writer-body", steps_per_epoch=len(self.groups))
        seed = self.opt["seed"]
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        mc = model_config(cfg)
        self.g = Generator(mc).to(device)
        if sum(p.numel() for p in self.g.parameters()) != 320193:
            raise ValueError("Expected global residual Generator")
        self.e = StyleEncoder(mc).to(device)
        self.e.body.load_state_dict(data.writer_check.body.state_dict())
        self.optimizer = torch.optim.Adam([
            {"params": list(self.g.parameters()) + list(self.e.project.parameters())},
            {"params": self.e.body.parameters(), "lr": self.opt["body_lr"]}],
            lr=self.opt["lr"], betas=tuple(self.opt["betas"]))
        self.d = self.dopt = None
        self.reader = data.reader.to(device).eval().requires_grad_(False)
        self.writer = data.writer_check.to(device).eval().requires_grad_(False)
        self.stage, self.step, self.approvals = 0, 0, []
        self.last_metrics = {}
        self.runtime_seconds = 0.
        self.cache = lru_cache(maxsize=16000)(self._image)
        self._order = None

    def _image(self, key):
        # The joint loader normally augments training. Use deterministic geometry here.
        return preprocess_word(self.index[key].path, self.cfg)[0]

    def _inputs(self, txt, ref_ids):
        ids = torch.stack([encode_word(t, self.cfg)[0] for t in txt]).to(self.device)
        refs = torch.stack([torch.stack([self.cache(i) for i in group]) for group in ref_ids])
        style = self.e(refs.to(self.device)).repeat_interleave(len(txt)//len(ref_ids), dim=0)
        return ids, style

    def _draw(self, ids, style, scale=0., rng=None):
        noise = torch.zeros(len(ids), 10, 8, device=self.device)
        if scale:
            noise.normal_(generator=rng).mul_(scale)
        return self.g(ids, ids.ne(0), style, noise)

    def _scope(self):
        self.groups = Groups(self.data.train, vocabulary(self.data.train, STAGES[self.stage]), self.opt)
        self._order = None

    def _inspector(self):
        from models.discriminator import Discriminator
        self.d = Discriminator(canvas_h=self.cfg["canvas_h"], canvas_w=self.cfg["canvas_w"]).to(self.device)
        self.dopt = torch.optim.Adam(self.d.parameters(), lr=.00005, betas=(.5, .999))

    def _scale(self):
        if self.stage < 4:
            return 0.
        t = self.step - ENDS[3]
        return .05 if t < 500 else .10 if t < 1000 else .25 if t < 2000 else min(1., .25+(t-2000)/4000)

    def update(self):
        from train import evaluating
        from models.discriminator import d_loss, g_adv_loss, inspector_metrics
        from models.reader import reader_loss
        from models.writer_check import writer_loss

        ep, pos = divmod(self.step, len(self.groups))
        if self._order is None or pos == 0:
            self._order = self.groups.epoch(ep)
        batch = self._order[pos]
        items = [w for group in batch for w in group]
        ref_ids = [[r.word_id for r in references(self.data.train, group[0].writer,
                    {w.text for w in group}, f"{self.opt['seed']}:{self.step}:{i}")]
                   for i, group in enumerate(batch)]
        target = torch.stack([self.cache(w.word_id) for w in items]).to(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        ids, style = self._inputs([w.text for w in items], ref_ids)
        anchor = self._draw(ids, style)
        total, metrics = reconstruction(anchor, target, self.opt["loss_weights"])
        metrics["reconstruction"] = total.item()
        fake = anchor
        if self.stage >= 4:
            fake = self._draw(ids, style, self._scale())
            self.dopt.zero_grad(set_to_none=True)
            real_logits, fake_logits = self.d(target), self.d(fake.detach())
            loss = d_loss(real_logits, fake_logits)
            loss.backward()
            metrics.update(inspector=loss.item(), inspector_grad=gradient_norm(self.d.parameters()))
            metrics.update(inspector_metrics(real_logits, fake_logits))
            check_finite(metrics.values())
            self.dopt.step()
            self.dopt.zero_grad(set_to_none=True)
            with evaluating(self.d, freeze=True):
                adv = g_adv_loss(self.d(fake))
            metrics["adversarial"] = adv.item()
            total = total + self.approvals[3]["weight"] * adv
        if self.stage >= 2:
            content = reader_loss(fake, ids, ids.ne(0).sum(1).cpu(), reader=self.reader)
            metrics["content"] = content.item()
            total = total + self.approvals[1]["weight"] * content
        if self.stage >= 3:
            labels = torch.tensor([self.data.train.writer_indices[w.writer] for w in items], device=self.device)
            style_loss = writer_loss(fake, labels, writer_check=self.writer)
            metrics["style"] = style_loss.item()
            total = total + self.approvals[2]["weight"] * style_loss
        total.backward()
        metrics.update(total=total.item(), generator_grad=gradient_norm(self.g.parameters()),
                       text_grad=gradient_norm(self.g.text_encoder.parameters()),
                       style_grad=gradient_norm(self.e.parameters()), noise=self._scale())
        check_finite(metrics.values())
        self.optimizer.step()
        self.step += 1
        self.last_metrics = metrics
        return metrics

    @torch.inference_mode()
    def evaluate(self, folder):
        from train import evaluating
        with evaluating(self.g, self.e):
            return self._evaluate(folder)

    def _evaluate(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        stats = {}
        blind = []
        for name in ("train", "validation", "outside", "novel"):
            panel = self.panels[name]
            targets = torch.stack([self.cache(row[0]) for row in panel])
            generated = []
            for j in range(0, len(panel), 16):
                chunk = panel[j:j+16]
                ids, styles = self._inputs([r[1] for r in chunk], [r[2] for r in chunk])
                generated.append(self._draw(ids, styles).cpu())
            fake = torch.cat(generated)
            loss, scores = reconstruction(fake, targets, self.opt["loss_weights"])
            a, b = fake <= .5, targets <= .5
            intersection = (a & b).sum().item()
            guesses = _decode(self.reader, fake.to(self.device))
            labels = [r[1] for r in panel]
            scores.update(reconstruction=loss.item(), l1=(fake-targets).abs().mean().item(),
                          ink=a.float().mean().item(), real_ink=b.float().mean().item(),
                          dark=(fake < 0).float().mean().item(), saturation=(fake.abs() >= .99).float().mean().item(),
                          precision=intersection/max(1,a.sum().item()), recall=intersection/max(1,b.sum().item()),
                          iou=intersection/max(1,(a|b).sum().item()),
                          cer=sum(edit_distance(x,y) for x,y in zip(labels, guesses))/sum(map(len, labels)),
                          exact=sum(x == y for x,y in zip(labels, guesses)), samples=len(panel))
            check_finite(scores.values())
            stats[name] = scores
            rows = [(f"{t} / {p}", (real, draw)) for t,p,real,draw in zip(labels, guesses, targets, fake)]
            for j in range(0,len(rows),20):
                _grid(rows[j:j+20], ["Target", "Generated"]).save(folder/f"{name}-{j//20+1}.png")
            if name != "train":
                blind.extend((name, r[0], r[1], img) for r,img in zip(panel, fake))
        words = self.panels["substitutions"]
        swap = [self._draw(*self._inputs(words, [refs])).cpu() for refs in self.panels["swaps"]]
        _grid(list(zip(words, zip(*swap))), [f"Writer {i}" for i in range(4)]).save(folder/"swaps.png")
        _grid([(f"Reference {j+1}", [self.cache(group[j]) for group in self.panels["swaps"]])
               for j in range(10)], [f"Writer {i}" for i in range(4)]).save(folder/"references.png")
        stats["swap_mae"] = torch.pdist(torch.stack(swap).flatten(1),p=1).mean().item()/swap[0].numel()
        if self.stage >= 4:
            rng = torch.Generator(device=self.device).manual_seed(51)
            ids, style = self._inputs(words, [self.panels["swaps"][0]])
            samples = [self._draw(ids,style,self._scale(),rng).cpu() for _ in range(10)]
            _grid(list(zip(words, zip(*samples))), [str(i) for i in range(10)]).save(folder/"variation.png")
        random.Random(f"blind:{self.step}").shuffle(blind)
        key, tiles = {}, []
        for i,(name, uid, text, img) in enumerate(blind):
            code = f"W{i+1:03}"
            key[code] = [name, uid, text]
            tiles.append((code, (img,)))
        for j in range(0,len(tiles),24):
            _grid(tiles[j:j+24], ["AI preliminary"]).save(folder/f"blind-{j//24+1:02}.png")
        atomic_json(folder/"private-key.json",key)
        atomic_json(folder/"metrics.json", dict(step=self.step, stage=STAGES[self.stage],
                    panels=stats, last_training_update=self.last_metrics,
                    runtime_seconds=self.runtime_seconds,
                    gpu_hours=self.runtime_seconds/3600 if self.device.type == "cuda" else 0.,
                    gpu=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                    peak_allocated_bytes=(torch.cuda.max_memory_allocated(self.device)
                                          if self.device.type == "cuda" else 0)))
        print("Evaluation",self.step,stats["validation"])
        return stats

    def _save(self, path):
        state = dict(identity=self.identity, step=self.step, stage=self.stage,
                     runtime_seconds=self.runtime_seconds,
                     approvals=self.approvals, last=self.last_metrics, rng=_rng_state(self.device),
                     sampler=dict(epoch=self.step//len(self.groups), offset=self.step%len(self.groups),
                                  seed=self.opt["seed"], scope=STAGES[self.stage]),
                     generator=self.g.state_dict(), encoder=self.e.state_dict(),
                     optimizer=self.optimizer.state_dict())
        if self.d is not None:
            state.update(inspector=self.d.state_dict(), inspector_optimizer=self.dopt.state_dict())
        atomic_save(path,state)

    def _restore(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != self.identity:
            raise ValueError("Run identity changed. Check source, configuration, panels, device and artifacts.")
        self.runtime_seconds = state["runtime_seconds"]
        self.stage, self.step = state["stage"], state["step"]
        if not 0 <= self.stage < len(STAGES) or not (
                (ENDS[self.stage-1] + 1 if self.stage else 0) <= self.step <= ENDS[self.stage]):
            raise ValueError("Checkpoint step outside stage bounds")
        self.approvals, self.last_metrics = state["approvals"], state["last"]
        self._scope()
        if (len(self.approvals) != self.stage or state["sampler"] != dict(
                epoch=self.step//len(self.groups), offset=self.step%len(self.groups),
                seed=self.opt["seed"], scope=STAGES[self.stage])):
            raise ValueError("Checkpoint stage or sampler mismatch")
        self.g.load_state_dict(state["generator"])
        self.e.load_state_dict(state["encoder"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.step and {int(x["step"]) for x in self.optimizer.state.values()} != {self.step}:
            raise ValueError("Adam step mismatch")
        if self.stage >= 4:
            self._inspector()
            self.d.load_state_dict(state["inspector"])
            self.dopt.load_state_dict(state["inspector_optimizer"])
            if {int(x["step"]) for x in self.dopt.state.values()} != {self.step - ENDS[3]}:
                raise ValueError("Inspector Adam step mismatch")
        _restore_rng(state["rng"],self.device)

    def _evidence(self, path):
        folder = self.out/f"update-{self.step:05}"
        if (folder/"complete.json").exists():
            if json.loads((folder/"complete.json").read_text())["sha256"] != file_digest(path):
                raise ValueError("Evidence and checkpoint disagree")
            return
        stats = self.evaluate(folder)
        summary = dict(step=self.step, sha256=file_digest(path), stage=STAGES[self.stage],
                       validation=stats["validation"])
        atomic_json(folder/"complete.json", summary)
        best = self.out/f"best-{STAGES[self.stage]}.json"
        if not best.exists() or (summary["validation"]["reconstruction"] <
                                 json.loads(best.read_text())["validation"]["reconstruction"]):
            atomic_json(best, summary)  # immutable milestone referenced by step and hash

    def open(self, *, resume=False):
        """Verify or initialize without taking an optimizer step."""
        if not resume:
            return self.run()
        saved = sorted(self.ck.glob("step-*.pt"))
        if not saved:
            raise ValueError("No checkpoints to resume")
        state = torch.load(saved[-1], map_location="cpu", weights_only=True)
        return self.run(state["step"], resume=True, stage=STAGES[state["stage"]])

    def run(self, target=0, *, resume=False, stage="initial", approval=None, weight=None):
        """One explicit stage at a time. Approval records the reviewed parent digest and rationale."""
        requested = STAGES.index(stage)
        if type(target) is not int or not 0 <= target <= ENDS[requested]:
            raise ValueError("Invalid absolute update target for this stage")
        self.ck.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        saved = sorted(self.ck.glob("step-*.pt"))
        if resume:
            if not saved:
                raise ValueError("No checkpoints to resume")
            parent = saved[-1]
            self._restore(parent)
            if int(parent.stem[5:]) != self.step or target < self.step:
                raise ValueError("Invalid checkpoint or backward target")
            if (json.loads((self.out/"identity.json").read_text()) != self.identity or
                    digest(json.loads((self.out/"panels.json").read_text())) != self.identity["panels"]):
                raise ValueError("Mismatch in stored identity or panels")
            self._evidence(parent)
            if requested != self.stage:
                if (requested != self.stage+1 or self.step != ENDS[self.stage] or target <= self.step
                        or not approval or approval.get("sha256") != file_digest(parent)
                        or approval.get("approve") != stage or not approval.get("evidence","").strip()):
                    raise ValueError("Advance one stage only from its reviewed endpoint with explicit approval")
                if requested in (2,3,4) and (weight is None or not 0 < weight <= (.05 if requested < 4 else .10)):
                    raise ValueError("Set a positive, calibrated objective weight within the cap")
                if requested not in (2,3,4) and weight is not None:
                    raise ValueError("This transition adds no loss weight")
                self.approvals.append(dict(**approval,weight=weight))
                self.stage = requested
                self._scope()
                if requested == 4:
                    self._inspector()
                    for group in self.optimizer.param_groups:
                        group["lr"] *= .5
            elif approval is not None or weight is not None:
                raise ValueError("Resume an existing stage without overriding approval or weights")
        else:
            if saved or any(self.out.iterdir()) or any(self.ck.iterdir()) or requested or self.step:
                raise ValueError("Use a new run name or resume existing evidence")
            atomic_json(self.out/"identity.json",self.identity)
            atomic_json(self.out/"panels.json",self.panels)
            atomic_json(self.out/"sampler.json",self.groups.audit(updates=4000))
            initial = self.ck/"step-00000.pt"
            self._save(initial)
            self._evidence(initial)
        started, previous = monotonic(), self.runtime_seconds
        while self.step < target:
            metrics = self.update()
            milestone = self.step == target or self.step in self.opt["milestones"] or self.step % 1000 == 0
            epoch_end = self.step % len(self.groups) == 0
            if self.step == 1 or self.step % 25 == 0:
                print(self.step, STAGES[self.stage], metrics, flush=True)
            if milestone or epoch_end or self.step % self.opt["recovery_interval"] == 0:
                self.runtime_seconds = previous + monotonic() - started
                path = self.ck/f"step-{self.step:05}.pt"
                self._save(path)
                if milestone:
                    self._evidence(path)
                recent = sorted(self.ck.glob("step-*.pt"))
                epochs = [p for p in recent if int(p.stem[5:])%len(self.groups)==0]
                for old in recent[:-3]:
                    if old not in epochs[-3:] and not (self.out/f"update-{old.stem[5:]}").exists():
                        old.unlink()
        print("Stopped at",self.step,STAGES[self.stage],"No automatic progression.")
        return self.step


def preliminary(folder, responses):
    """Score a mapping of blinded IDs to AI readings. Never grants a stage approval."""
    key = json.loads((Path(folder)/"private-key.json").read_text())
    if set(key) != set(responses) or not all(isinstance(v,str) and v.strip() for v in responses.values()):
        raise ValueError("Answer every ID with a reading or ?")
    scores = defaultdict(Counter)
    for code,(name,_,text) in key.items():
        answer = responses[code].strip()
        scores[name].update(samples=1, exact=int(answer==text), edits=edit_distance(text,answer), chars=len(text))
    return dict(mode="preliminary-ai-assisted", human_reviewers=0,
                panels={name:dict(c,cer=c["edits"]/c["chars"]) for name,c in scores.items()})
