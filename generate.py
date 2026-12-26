import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile

from model import (
    GENERATOR, TASKS, VERIFIER, Gateway, GatewayError, GatewayRejected,
    image_url, json_text, load_prompts, render, validate_generation, validate_verification,
)
from sea1000 import HERE, Sea1000, dataset_root


VILAO_BASE_URL = "https://api.vilao.ai/v1"
ENTITIES_PER_WORKER = 250
WORKER_NAMES = ("HuyPham", "HuyNguyen", "ToanPham", "HungHoang")


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", delete=False,
                            dir=path.parent, prefix=f".{path.name}-") as temporary:
        temporary_path = Path(temporary.name)
        try:
            for line in lines:
                temporary.write(line + "\n")
        except BaseException:
            temporary.close()
            temporary_path.unlink(missing_ok=True)
            raise
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def init_database(db, config):
    with db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS batches (
                entity_id TEXT NOT NULL, image_id TEXT NOT NULL, prompt TEXT NOT NULL,
                input_hash TEXT NOT NULL, generated TEXT NOT NULL, verified TEXT,
                PRIMARY KEY (image_id, prompt)
            );
        """)
        db.execute("INSERT OR IGNORE INTO settings (id, value) VALUES (1, ?)", (config,))
        if db.execute("SELECT value FROM settings WHERE id = 1").fetchone()[0] != config:
            raise ValueError("Checkpoint settings changed. Use a new --out directory.")


def read_batch(db, image_id, prompt):
    return db.execute(
        "SELECT input_hash, generated, verified FROM batches WHERE image_id = ? AND prompt = ?",
        (image_id, prompt),
    ).fetchone()


def generate_batch(db, gateway, template, prompt, entity, image_id, kb, previous_targets, get_image):
    verify_prompt, effort, parameter, count, _, level = TASKS[prompt]
    variables = {"entity_name": entity["entity_name"], "image_id": image_id, "kb": kb, parameter: count}
    if level is not None:
        variables["used_targets"] = json_text(previous_targets)
    message = render(template, **variables)
    image_hash, get_url = get_image
    input_hash = sha256((image_hash + message).encode("utf-8")).hexdigest()
    checkpoint = read_batch(db, image_id, prompt)
    if checkpoint is None:
        items = gateway.ask(GENERATOR, effort, message, get_url(),
                            lambda result: validate_generation(result, prompt, image_id), f"{image_id} {prompt}")
        with db:
            db.execute("INSERT OR IGNORE INTO batches VALUES (?, ?, ?, ?, ?, ?)", (
                entity["entity_id"], image_id, prompt, input_hash, json_text(items), None if items else "[]",
            ))
        checkpoint = read_batch(db, image_id, prompt)
    saved_hash, generated, verified = checkpoint
    if saved_hash != input_hash:
        raise ValueError(f"Inputs changed for {image_id} {prompt}. Use a new --out directory.")
    return json.loads(generated), verified, verify_prompt


def verify_batch(db, gateway, template, prompt, verify_prompt, image_id, kb, items, source_ids, get_url):
    questions = [{key: value for key, value in item.items() if key not in {"target", "reasoning_type"}}
                 for item in items]
    message = render(template, image_id=image_id, kb=kb, questions=json_text(questions))
    verification = gateway.ask(VERIFIER, "medium", message, get_url(),
                               lambda result: validate_verification(result, questions, verify_prompt, source_ids),
                               f"{image_id} {verify_prompt}")
    with db:
        db.execute("UPDATE batches SET verified = ? WHERE image_id = ? AND prompt = ? AND verified IS NULL",
                   (json_text(verification), image_id, prompt))


def process_entity(dataset, entity_id, knowledge, db, gateway, prompts, *, verify):
    entity = dataset.entities[entity_id]
    kb = json_text(knowledge)
    source_ids = {row["subpassage_id"] for row in knowledge}
    previous_targets = {prompt: [] for prompt in ("P2", "P3")}
    blocked = set()
    failures = 0
    for image_id in dataset.images[entity_id]:
        raw_image = dataset.image(image_id)
        encoded = None

        def get_url():
            nonlocal encoded
            if encoded is None:
                encoded = image_url(raw_image)
            return encoded

        image_input = sha256(raw_image).hexdigest(), get_url
        for prompt in TASKS:
            if prompt in blocked:
                continue
            try:
                items, verified, verify_prompt = generate_batch(
                    db, gateway, prompts[prompt], prompt, entity, image_id, kb, previous_targets.get(prompt), image_input,
                )
            except GatewayRejected:
                raise
            except GatewayError as exc:
                print(exc, file=sys.stderr)
                failures += 1
                if prompt in previous_targets:
                    blocked.add(prompt)
                continue
            if prompt in previous_targets:
                previous_targets[prompt].extend(item["target"] for item in items)
            if verify and verified is None:
                try:
                    verify_batch(db, gateway, prompts[verify_prompt], prompt, verify_prompt,
                                 image_id, kb, items, source_ids, get_url)
                except GatewayRejected:
                    raise
                except GatewayError as exc:
                    print(exc, file=sys.stderr)
                    failures += 1
    return failures


def records(db):
    rows = db.execute("SELECT entity_id, image_id, prompt, generated, verified FROM batches "
                      "ORDER BY entity_id, image_id, prompt")
    for entity_id, image_id, prompt, generated, verified in rows:
        verdicts = {item["item_index"]: item for item in json.loads(verified or "[]")}
        for index, question in enumerate(json.loads(generated), start=1):
            verification = verdicts.get(index)
            yield {
                **question,
                "qa_id": f"{image_id}-{prompt}-{index:02d}",
                "entity_id": entity_id,
                "generation_prompt": prompt,
                "verification_prompt": TASKS[prompt][0],
                "verification": verification,
                "verified_reasoning_type": verification["reasoning_type"] if verification else None,
            }


def export(db, worker_dir):
    counts = Counter()

    def audit():
        for item in records(db):
            verification = item["verification"]
            counts[verification["verdict"] if verification is not None else "PENDING"] += 1
            yield json_text(item)

    write_lines(worker_dir / "audit.jsonl", audit())

    def passed():
        for item in records(db):
            if item["verification"] and item["verification"]["verdict"] == "PASS":
                yield json_text(item)

    path = worker_dir / "pass.jsonl"
    write_lines(path, passed())
    print(f"{counts['PASS']} PASS, {counts['FAIL']} FAIL, {counts['PENDING']} pending verification")
    print(f"PASS export: {path}")


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Must be greater than zero")
    return result


def parser():
    cli = argparse.ArgumentParser(description="Generate SEA1000 QA with P1-P3 and optionally verify with P4-P6.")
    cli.add_argument("--data-dir", type=Path, help="SEA1000 snapshot directory containing data/")
    cli.add_argument("--revision", help="Use this Hugging Face revision")
    cli.add_argument("--out", type=Path, default=HERE / "runs")
    cli.add_argument("--seed", type=int, default=42)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="Export assignments without calling Vilao")
    run = commands.add_parser("run", help="Generate questions for one worker's assignment")
    workers = run.add_mutually_exclusive_group(required=True)
    for worker, name in enumerate(WORKER_NAMES, start=1):
        workers.add_argument(f"--{name.lower()}", dest="worker", action="store_const", const=worker,
                             help=f"Run assignment {worker} ({name})")
    workers.add_argument("--worker", type=positive, help="Select an assignment by number")
    run.add_argument("--limit-entities", type=positive, help="Process the first N entities of this assignment")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Run P1-P6, reusing questions from checkpoints")
    mode.add_argument("--generate-only", dest="verify", action="store_false", help="Run P1-P3 only (default)")
    run.set_defaults(verify=False)
    run.add_argument("--attempts", type=positive, default=3)
    run.add_argument("--timeout", type=positive, default=240)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if args.data_dir and args.revision:
        cli.error("Choose either --data-dir or --revision")
    args.out = args.out.resolve()
    try:
        if args.command == "run":
            api_key = os.environ.get("VILAO_API_KEY", "").strip()
            if not api_key or api_key == "YOUR_API_KEY":
                cli.error("Set VILAO_API_KEY in your environment before running")
        data = Sea1000(dataset_root(args.data_dir, args.revision))
        assignments = data.assignments(ENTITIES_PER_WORKER, args.seed)
        if args.command == "plan":
            path = args.out / "assignments.json"
            manifest = {"seed": args.seed, "workers": [
                {"worker": i, "entities": [{**data.entities[e], "image_ids": data.images[e]} for e in ids]}
                for i, ids in enumerate(assignments, start=1)
            ]}
            write_lines(path, [json.dumps(manifest, ensure_ascii=False, indent=2)])
            print(f"{len(data.entities)} entities, {len(data.locations)} images, {len(assignments)} workers in {path}")
            return 0
        if args.worker > len(assignments):
            cli.error(f"--worker must be between 1 and {len(assignments)}")
        assignment = assignments[args.worker - 1]
        entity_ids = assignment[:args.limit_entities]
        kb = data.knowledge(entity_ids)
        prompts = load_prompts()
        base_url = os.environ.get("VILAO_BASE_URL", VILAO_BASE_URL).rstrip("/")
        gateway = Gateway(base_url, api_key, args.timeout, args.attempts)
        assigned_images = {entity_id: data.images[entity_id] for entity_id in assignment}
        settings = json_text([args.seed, assigned_images, base_url, GENERATOR, VERIFIER, TASKS,
                              sha256(json_text(prompts).encode("utf-8")).hexdigest()])
        worker_dir = args.out / f"worker-{args.worker:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)
        failures = 0
        with closing(sqlite3.connect(worker_dir / "checkpoint.sqlite3")) as db:
            init_database(db, settings)
            try:
                for index, entity_id in enumerate(entity_ids, start=1):
                    print(f"[{index}/{len(entity_ids)}] {entity_id}", flush=True)
                    failures += process_entity(data, entity_id, kb[entity_id], db, gateway, prompts,
                                               verify=args.verify)
            finally:
                export(db, worker_dir)
        if failures:
            print(f"{failures} failed API batches. Rerun the same worker to resume.", file=sys.stderr)
        return int(bool(failures))
    except (ValueError, OSError, GatewayError, sqlite3.Error) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
