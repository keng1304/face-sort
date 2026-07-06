# face-sort

Sort a folder of photos by **who is in them** — fully local, free, offline. No cloud, no accounts, no enrolling faces first.

Point it at a folder of event/studio photos and it copies each person's shots into their own folder (`person_01/`, `person_02/`, …). A group photo with several people is copied into **each** of their folders.

Built on [InsightFace](https://github.com/deepinsight/insightface) (`buffalo_l`, 512-d embeddings) for detection + [scikit-learn](https://scikit-learn.org/) for clustering. Everything runs on your CPU; photos never leave your machine.

## Why

- **Free & local** — open-source models on your own machine. Zero cost, full privacy.
- **No enrollment** — you don't build a database of each person first. It clusters whoever it finds.
- **Safe** — copies only, never moves. Your original folder is untouched. Dry-run by default.
- **Handles group shots** — one photo, many people → copied into every matching person's folder.

## Install

Requires Python 3.10–3.12 (3.12 recommended; InsightFace wheels are most reliable there).

```bash
git clone https://github.com/keng1304/face-sort.git
cd face-sort
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

First run downloads the `buffalo_l` model (~300 MB) into `~/.insightface`, then it's cached.

## Usage

```bash
# 1) Dry-run — just prints how it would split (no files touched)
python face_sort.py /path/to/photos

# 2) If you know how many people are in the set, force exactly N groups
python face_sort.py /path/to/photos --people 5

# 3) Happy with the preview? Add --apply to copy into <photos>_sorted/
python face_sort.py /path/to/photos --people 5 --apply
```

Then open `<photos>_sorted/`, glance at each `person_XX/`, and rename the folders to real names.

### Key options

| Option | What it does |
|---|---|
| `--apply` | Actually copy files (omit = dry-run preview only) |
| `--people N` | Force exactly N groups (Agglomerative). Best when you know the head-count. |
| `--drop-tiny K` | Clusters with fewer than K photos are treated as background/noise faces and sent to `_unsorted/`. Default 3. |
| `--sweep` | Scan faces once, print how many groups each `--eps` yields — helps you pick a value. |
| `--eps` / `--min` | DBSCAN knobs for auto-detection when you *don't* know the count. |
| `--recurse` | Include sub-folders. |

Embeddings are cached (`~/.cache/facesort/`), so re-running with different `--people` / `--drop-tiny` is instant — no re-scan.

## Picking the right settings (this is the important part)

If you **know the number of people**, use `--people` — don't fiddle with `--eps`. DBSCAN often has *no* single threshold that lands on exactly N groups.

Two gotchas from real use:

1. **Background/bystander faces form tiny junk clusters.** Set `--people` to *real people + a buffer*, then let `--drop-tiny` sweep the small clusters into `_unsorted/`. Real subjects in a shoot have dozens–hundreds of photos; noise clusters have a handful — so a `--drop-tiny 50` cleanly separates them.
2. **More photos → more noise → the right `--people` value goes up.** The same 4 people needed `--people 5` for a 289-photo set but `--people 6` for the full 1355-photo set. Re-pick per folder; don't reuse last time's number. Rule of thumb: choose the *smallest* N that produces as many *large* clusters as there are real people.

## Notes & limits

- **HEIC** (iPhone) is supported via `pillow-heif`, but less battle-tested than JPEG — watch for read errors on first run.
- Clustering guarantees "same cluster = same person"; **which** person a folder is depends on your eyes — open it and rename.
- CPU-only by default. Large libraries take a few minutes to scan the first time (then cached).

## License

MIT © 2026 keng1304
