"""Score source-blind transcription with corpus rates and clustered intervals."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from data.loader import load_config
from .metrics import normalize, transcription_counts
from .prepare_transcriptions import (
    EV02_CER_TARGET, KEY_COLUMNS, P5_PER_SOURCE, RESPONSE_COLUMNS, SOURCES, read_table, write_table,
)


def aggregate(groups):
    edits, characters, word_edits, words, matches, responses = map(sum, zip(*groups))
    return edits / characters, word_edits / words, matches / responses


def percentile(sorted_values, quantile):
    rank = (len(sorted_values) - 1) * quantile
    index = int(rank)
    return sorted_values[index] + (rank - index) * (
        sorted_values[min(len(sorted_values) - 1, index + 1)] - sorted_values[index]
    )


def summarize(items, *, seed, resamples, by_writer=False):
    clusters = defaultdict(list)
    for item, readings in items:
        cluster = item["writer_id"] if by_writer else item["item_id"]
        for reading in readings:
            clusters[cluster].append(transcription_counts(item["text"], reading))
    observed = [tuple(map(sum, zip(*cluster))) for cluster in clusters.values()]
    summary = {
        "items": len(items), "items_with_response": sum(bool(readings) for _, readings in items),
        "responses": sum(len(readings) for _, readings in items), "clusters": len(observed),
        "interval_unit": "writer" if by_writer else "item",
    }
    names = ("cer", "wer", "exact_match")
    if not observed:
        return summary | {name: {"estimate": None, "ci95": None} for name in names}
    totals = tuple(map(sum, zip(*observed)))
    summary.update(zip(("character_edits", "reference_characters", "word_edits", "reference_words"), totals[:4]))
    estimates = aggregate(observed)
    intervals = [None] * len(names)
    if len(observed) > 1:
        rng = random.Random(seed)
        samples = [aggregate(rng.choices(observed, k=len(observed))) for _ in range(resamples)]
        intervals = [[percentile(values, 0.025), percentile(values, 0.975)]
                     for values in (sorted(column) for column in zip(*samples))]
    return summary | {name: {"estimate": value, "ci95": bounds}
                      for name, value, bounds in zip(names, estimates, intervals)}


def write_report(path, report):
    def formatted(metric):
        estimate, interval = metric["estimate"], metric["ci95"]
        if estimate is None:
            return "—"
        label = f"{estimate:.1%}"
        return label if interval is None else f"{label} [{interval[0]:.1%}, {interval[1]:.1%}]"

    lines = [
        "# StyleScript transcription results", "",
        f"Run mode **{report['mode']}**. Bootstrap resamples **{report['bootstrap_resamples']}**.", "",
        "| Source | Items | Responses | Items with ≥2 readers | Blanks | Missing to minimum | CER [95% CI] | WER [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for source, result in report["by_source"].items():
        lines.append(
            f"| {source} | {result['items']} | {result['responses']} | {result['items_with_two_distinct_readers']} | "
            f"{result['submitted_blanks']} | {result['missing_readings_to_minimum']} | "
            f"{formatted(result['cer'])} | {formatted(result['wer'])} |"
        )
    if report["ev03"]:
        lines.extend(["", "## EV-03 training vocabulary strata", "",
                      "| Source | Vocabulary | Items | Responses | CER [95% CI] | Exact match [95% CI] |",
                      "|---|---|---:|---:|---|---|"])
        for source, strata in report["ev03"].items():
            for group, result in strata.items():
                lines.append(f"| {source} | {group} | {result['items']} | {result['responses']} | "
                             f"{formatted(result['cer'])} | {formatted(result['exact_match'])} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def score_transcriptions(responses, key, cfg, seed, out_dir, *, resamples=2000, study=None):
    if resamples < 1:
        raise ValueError("Run at least one bootstrap resample.")
    paths = [Path(path) for path in responses]
    key, out_dir = Path(key), Path(out_dir)
    items = {}
    for row in read_table(key, KEY_COLUMNS):
        item_id = row["item_id"]
        if (
            not item_id or item_id in items or row["source"] not in SOURCES
            or not normalize(row["text"]) or row["seen_in_train"] not in ("", "true", "false")
        ):
            raise ValueError(f"Invalid or duplicate answer key row: {item_id}")
        items[item_id] = row
    if not items:
        raise ValueError("The answer key is empty.")
    key_hash = sha256(key.read_bytes()).hexdigest()
    study_path = Path(study) if study is not None else key.with_name("study.json")
    metadata = json.loads(study_path.read_text(encoding="utf-8")) if study is not None or study_path.is_file() else {}
    if metadata and metadata["answer_key_sha256"] != key_hash:
        raise ValueError("The answer key differs from the prepared study.")
    if metadata.get("mode") == "p5" and (
        seed != metadata["bootstrap_seed"] or resamples != metadata["bootstrap_resamples"]
        or cfg.get("split_hash") not in (None, metadata["split_hash"])
    ):
        raise ValueError("Scoring settings differ from the frozen P5 protocol.")

    submitted = defaultdict(dict)
    for path in paths:
        for row in read_table(path, RESPONSE_COLUMNS):
            item_id, reader = row["item_id"], row["reader_id"].strip().casefold()
            if item_id not in items or not reader or reader in submitted[item_id]:
                raise ValueError(f"Unknown item, missing reader ID or duplicate response: {item_id}, {reader!r}")
            submitted[item_id][reader] = row["response"]

    groups = {
        source: [(item, list(submitted[item_id].values())) for item_id, item in items.items()
                 if item["source"] == source]
        for source in SOURCES
    }
    by_source = {}
    for source, group in groups.items():
        by_source[source] = summarize(group, seed=f"{seed}:{source}", resamples=resamples) | {
            "items_with_two_distinct_readers": sum(len(readings) >= 2 for _, readings in group),
            "submitted_blanks": sum(not normalize(reading) for _, readings in group for reading in readings),
            "missing_readings_to_minimum": sum(max(0, 2 - len(readings)) for _, readings in group),
        }
    ev02_ready = metadata.get("mode") == "p5" and all(
        stats["items"] == P5_PER_SOURCE and stats["items_with_two_distinct_readers"] == P5_PER_SOURCE
        for stats in by_source.values()
    )
    ev03 = {}
    for source in ("generated", "real"):
        strata = {}
        for status, group_name in (("true", "seen"), ("false", "unseen")):
            group = [(item, readings) for item, readings in groups[source]
                     if item["seen_in_train"] == status and item["writer_id"]]
            if group:
                strata[group_name] = summarize(
                    group, seed=f"{seed}:{source}:{group_name}", resamples=resamples, by_writer=True,
                )
        if strata:
            ev03[source] = strata

    out_dir.mkdir(parents=True, exist_ok=True)
    coverage = (
        (item_id, item["source"], len(submitted[item_id]), max(0, 2 - len(submitted[item_id])))
        for item_id, item in items.items()
    )
    write_table(out_dir / "coverage.csv", ("item_id", "source", "readers", "missing_to_minimum"), coverage)
    failures = []
    rng = random.Random(f"{seed}:failure-examples")
    for source in SOURCES:
        candidates = [
            (item["item_id"], source, item["text"], reading)
            for item, readings in groups[source] for reading in readings
            if normalize(item["text"]) != normalize(reading)
        ]
        failures.extend(rng.sample(candidates, min(len(candidates), 10)))
    write_table(out_dir / "failure_examples.csv", ("item_id", "source", "reference", "response"), failures)
    report = {
        "mode": metadata.get("mode", "development"), "scoring_seed": seed, "bootstrap_resamples": resamples,
        "coverage_passed_for_ev02": ev02_ready, "ev02_generated_target": EV02_CER_TARGET,
        "ev02_generated_target_passed": (
            by_source["generated"]["cer"]["estimate"] <= EV02_CER_TARGET if ev02_ready else None
        ),
        "config": {**cfg, "split_hash": metadata.get("split_hash", cfg.get("split_hash"))},
        "study_metadata": metadata, "answer_key_sha256": key_hash,
        "response_files": [{"name": path.name, "sha256": sha256(path.read_bytes()).hexdigest()} for path in paths],
        "by_source": by_source, "ev03": ev03,
    }
    (out_dir / "transcription_scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_report(out_dir / "transcription_report.md", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", action="append", required=True, help="Repeat for each reader CSV")
    parser.add_argument("--key", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--study")
    args = parser.parse_args()
    report = score_transcriptions(args.responses, args.key, load_config(args.config), args.seed,
                                  args.out_dir, resamples=args.resamples, study=args.study)
    print(json.dumps({"mode": report["mode"], "by_source": report["by_source"],
                      "coverage_passed_for_ev02": report["coverage_passed_for_ev02"]}, indent=2))


if __name__ == "__main__":
    main()
