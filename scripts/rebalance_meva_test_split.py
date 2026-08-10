import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

manifest_path = Path("data/processed/meva_activity/manifest.jsonl")
stats_path = Path("data/processed/meva_activity/stats.json")
backup_path = manifest_path.with_suffix(".jsonl.before_split_fix")

rows = [
    json.loads(line)
    for line in manifest_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

video_rows = defaultdict(list)
video_labels = defaultdict(set)

for row in rows:
    video = str(row["video_name"])
    video_rows[video].append(row)
    video_labels[video].add(str(row["label"]))

all_labels = {str(row["label"]) for row in rows}
test_labels = {
    str(row["label"])
    for row in rows
    if str(row["split"]) == "test"
}

missing_test_labels = all_labels - test_labels

print("Missing test classes:", sorted(missing_test_labels))

if not missing_test_labels:
    raise SystemExit("Nothing to fix: the test split already contains every class.")

train_videos = {
    video
    for video, items in video_rows.items()
    if items[0]["split"] == "train"
}

train_video_count = Counter()

for video in train_videos:
    for label in video_labels[video]:
        train_video_count[label] += 1

selected_videos = set()
remaining = set(missing_test_labels)

while remaining:
    candidates = []

    for video in train_videos - selected_videos:
        covered_missing = video_labels[video] & remaining

        if not covered_missing:
            continue

        # Moving this entire video must not remove any class from training.
        safe = all(
            train_video_count[label] >= 2
            for label in video_labels[video]
        )

        if not safe:
            continue

        candidates.append(video)

    if not candidates:
        raise RuntimeError(
            "Could not create complete test coverage without removing "
            f"a class from training. Remaining: {sorted(remaining)}"
        )

    # Prefer one video covering several missing classes, then the smallest video.
    chosen = min(
        candidates,
        key=lambda video: (
            -len(video_labels[video] & remaining),
            len(video_rows[video]),
            len(video_labels[video]),
            video,
        ),
    )

    selected_videos.add(chosen)

    for label in video_labels[chosen]:
        train_video_count[label] -= 1

    remaining -= video_labels[chosen]

shutil.copy2(manifest_path, backup_path)

for row in rows:
    if str(row["video_name"]) in selected_videos:
        row["split"] = "test"

manifest_path.write_text(
    "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
    encoding="utf-8",
)

split_counts = Counter(str(row["split"]) for row in rows)

if stats_path.exists():
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats["split_counts"] = {
        "train": split_counts["train"],
        "val": split_counts["val"],
        "test": split_counts["test"],
    }
    stats["split_fix"] = {
        "moved_from_train_to_test": sorted(selected_videos),
        "reason": "Ensure every retained class is represented in test",
    }
    stats_path.write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

print("\nMoved complete videos from train to test:")
for video in sorted(selected_videos):
    print(
        f"  {video}: clips={len(video_rows[video])}, "
        f"labels={sorted(video_labels[video])}"
    )

print("\nNew split counts:")
print(dict(split_counts))

new_test_labels = {
    str(row["label"])
    for row in rows
    if str(row["split"]) == "test"
}

print("Missing test classes after fix:", sorted(all_labels - new_test_labels))
print("Backup:", backup_path)
