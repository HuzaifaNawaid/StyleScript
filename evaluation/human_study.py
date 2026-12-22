"""Realism (EV-06) and style match (EV-04) study assignment and analysis with Wilson intervals (M3-T7)."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import random

from data.loader import load_config


PAGE_TYPES = ("R", "G", "B")


def wilson_interval(successes, total, z):
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("Wilson interval needs 0 <= successes <= total and total >= 1.")
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def rate_summary(successes, total, z):
    low, high = wilson_interval(successes, total, z)
    return {"count": successes, "total": total, "percent": 100 * successes / total,
            "ci95_low_percent": 100 * low, "ci95_high_percent": 100 * high}


def item_code(seed, *parts):
    return "P" + sha256(":".join(map(str, (seed, *parts))).encode("utf-8")).hexdigest()[:8].upper()


def realism_key(texts, seed):
    return [{"code": item_code(seed, "realism", text, kind), "text_id": text, "type": kind}
            for text in texts for kind in PAGE_TYPES]


def realism_assignments(texts, raters, seed, per_type):
    """Each rater sees every text once; the type of each text rotates R, G, B across consecutive raters."""
    if len(texts) != 3 * per_type or len(set(texts)) != len(texts):
        raise ValueError(f"The realism test needs exactly {3 * per_type} distinct texts.")
    if raters < 3:
        raise ValueError("Use at least three raters so every text appears as R, G and B.")
    shuffled = sorted(texts)
    random.Random(f"{seed}:groups").shuffle(shuffled)
    groups = [shuffled[start:start + per_type] for start in range(0, len(shuffled), per_type)]
    rows = []
    for rater in range(raters):
        pages = [(text, PAGE_TYPES[(group + rater) % 3]) for group, members in enumerate(groups) for text in members]
        random.Random(f"{seed}:order:{rater}").shuffle(pages)
        rater_id = f"R{rater + 1:02d}"
        rows += [{"rater_id": rater_id, "position": position, "code": item_code(seed, "realism", text, kind)}
                 for position, (text, kind) in enumerate(pages, start=1)]
    return rows


def style_assignments(questions, raters, seed, per_rater):
    """Two-choice style match: each question has one matching and one other-writer page; B or C is random."""
    if len(questions) < per_rater or len({question["question_id"] for question in questions}) != len(questions):
        raise ValueError(f"Provide at least {per_rater} distinct style questions.")
    rows = []
    for rater in range(raters):
        rng = random.Random(f"{seed}:style:{rater}")
        rater_id = f"S{rater + 1:02d}"
        start = (rater * per_rater) % len(questions)
        chosen = [questions[(start + offset) % len(questions)] for offset in range(per_rater)]
        rng.shuffle(chosen)
        for position, question in enumerate(chosen, start=1):
            matching_is_b = rng.random() < 0.5
            rows.append({
                "rater_id": rater_id, "position": position, "question_id": question["question_id"],
                "image_a": question["real"], "image_b": question["match" if matching_is_b else "other"],
                "image_c": question["other" if matching_is_b else "match"], "correct": "B" if matching_is_b else "C",
            })
    return rows


def completed(responses, expected):
    by_rater = defaultdict(list)
    for row in responses:
        by_rater[row["rater_id"]].append(row)
    return {rater: rows for rater, rows in by_rater.items() if len({row["item"] for row in rows}) == expected
            and len(rows) == expected}


def analyze_realism(responses, key, cfg, pilot_raters=()):
    """responses: rows with rater_id, item (page code) and answer Human or Computer."""
    z, per_type = cfg["study_wilson_z"], cfg["realism_pages_per_type"]
    types = {row["code"]: row["type"] for row in key}
    responses = [row for row in responses if row["rater_id"] not in set(pilot_raters)]
    if any(row["item"] not in types or row["answer"] not in ("Human", "Computer") for row in responses):
        raise ValueError("Every response needs a known page code and the answer Human or Computer.")
    done = completed(responses, 3 * per_type)
    for rater, rows in done.items():
        if Counter(types[row["item"]] for row in rows) != Counter({kind: per_type for kind in PAGE_TYPES}):
            raise ValueError(f"Rater {rater} did not see {per_type} pages of each type.")
    human, total = Counter(), Counter()
    for rows in done.values():
        for row in rows:
            total[types[row["item"]]] += 1
            human[types[row["item"]]] += row["answer"] == "Human"
    if not done:
        raise ValueError("No completed realism responses.")
    summary = {kind: rate_summary(human[kind], total[kind], z) for kind in PAGE_TYPES}
    gap = summary["G"]["percent"] - summary["B"]["percent"]
    return {
        "completed_raters": len(done), "incomplete_raters": len({row["rater_id"] for row in responses}) - len(done),
        "pilot_raters_excluded": len(set(pilot_raters)), "ratings": sum(total.values()),
        "min_raters": cfg["study_min_raters"], "enough_raters": len(done) >= cfg["study_min_raters"],
        "judged_human": summary, "gap_g_minus_b_points": gap,
        "minimum_pass": gap > 0, "clear_pass": gap >= cfg["realism_gap_target_points"],
        "note": "Wilson intervals treat ratings as independent; ratings from one rater are related (SRS 10.2).",
    }


def analyze_style(responses, assignments, cfg, pilot_raters=()):
    """responses: rows with rater_id, item (question_id) and answer B or C."""
    z, per_rater = cfg["study_wilson_z"], cfg["style_questions_per_rater"]
    correct = {(row["rater_id"], row["question_id"]): row["correct"] for row in assignments}
    responses = [row for row in responses if row["rater_id"] not in set(pilot_raters)]
    if any((row["rater_id"], row["item"]) not in correct or row["answer"] not in ("B", "C") for row in responses):
        raise ValueError("Every response needs an assigned rater and question and the answer B or C.")
    done = completed(responses, per_rater)
    if not done:
        raise ValueError("No completed style match responses.")
    hits = sum(row["answer"] == correct[(rater, row["item"])] for rater, rows in done.items() for row in rows)
    total = sum(len(rows) for rows in done.values())
    summary = rate_summary(hits, total, z)
    return {
        "completed_raters": len(done), "ratings": total, "correct": summary, "chance_percent": 50.0,
        "target_percent": 100 * cfg["style_match_target"], "passed": hits / total >= cfg["style_match_target"],
        "note": "Wilson interval treats answers as independent; four answers per rater are related.",
    }


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("assign-realism", "analyze-realism", "assign-style", "analyze-style"))
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--texts", help="assign-realism: file with one text ID per line")
    parser.add_argument("--questions", help="assign-style: CSV with question_id, real, match, other")
    parser.add_argument("--raters", type=int, help="Number of rater versions to prepare")
    parser.add_argument("--key", help="Realism answer key CSV, or style assignments CSV")
    parser.add_argument("--responses", help="Form export CSV with rater_id, item, answer")
    parser.add_argument("--pilot", nargs="*", default=(), help="Pilot rater IDs to exclude")
    parser.add_argument("--out", required=True, help="Restricted output folder")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    seed = cfg["study_seed"]
    if args.command == "assign-realism":
        texts = [line.strip() for line in Path(args.texts).read_text(encoding="utf-8").splitlines() if line.strip()]
        write_csv(out / "realism_assignments.csv", realism_assignments(texts, args.raters, seed, cfg["realism_pages_per_type"]))
        write_csv(out / "realism_key_private.csv", realism_key(texts, seed))
    elif args.command == "assign-style":
        write_csv(out / "style_assignments_private.csv",
                  style_assignments(read_csv(args.questions), args.raters, seed, cfg["style_questions_per_rater"]))
    else:
        analyze = analyze_realism if args.command == "analyze-realism" else analyze_style
        result = analyze(read_csv(args.responses), read_csv(args.key), cfg, args.pilot)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{args.command.split('-')[1]}_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
