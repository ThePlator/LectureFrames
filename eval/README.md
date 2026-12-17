# Evaluation

Measures how well LectureFrames picks slides, against hand-made labels. Tracked in [#3](https://github.com/ThePlator/LectureFrames/issues/3).

| File | Purpose |
|---|---|
| `labels/TEMPLATE.json` | The label format, with comments |
| `labels/<video_id>.json` | One labelled lecture each |
| `suggest_labels.py` | Drafts a label file from a video so you only correct it |
| `labels.py` | Loads and validates label files |
| `metrics.py` | Precision, recall and F1 |
| `run_eval.py` | Runs selection on every reviewed lecture and prints the scores; grid search |

Videos are never committed. Contact sheets go to `eval/review/` and cached features to `eval/cache/`; both are git-ignored.

---

## Labelling a lecture (about 10 minutes)

### 1. Draft it

```bash
python -m eval.suggest_labels "https://www.youtube.com/watch?v=VIDEO_ID" --type slides
```

Use `--type whiteboard`, `screen` or `mixed` as appropriate. This writes:

- `eval/labels/VIDEO_ID.json` with suggested slide intervals and `"status": "draft"`
- `eval/review/VIDEO_ID.jpg`, a contact sheet with one thumbnail per suggested slide and its time range

It also prints **weaker changes** that fell just under the threshold. Check those spots in the video for missed boundaries.

The suggestion threshold (0.05) is deliberately much lower than the pipeline's (0.15). Deleting an extra boundary is faster than finding a missing one, and two text-only slides on a white background can differ by as little as 0.07. Raise it with `--threshold` if a video gets too many suggestions.

### 2. Correct it

Open the video and the contact sheet side by side and go through the `slides` list:

- **Merge** two entries that are the same slide (for example, a split caused by the lecturer walking past).
- **Split** an entry that hides a slide change the helper missed.
- **Move** `start` and `end` to the right moments. `start` is when the slide is fully on screen. `end` is when it starts to change.
- **Add `ignore` spans** for parts with no slide content, such as a speaker-only camera shot or an intro animation. Picks there count as neither right nor wrong.

Times can be seconds (`75.5`) or `"MM:SS"` / `"HH:MM:SS"` (`"01:15.5"`).

### 3. Mark it reviewed

Set `"status": "reviewed"` and fill in `labeller`. Only reviewed files are used in scoring.

### What counts as a slide

| Situation | Label as |
|---|---|
| Slide with bullets that appear one by one | **One** slide covering the whole span. The pipeline should pick the complete version. |
| Whiteboard filling up, then erased | **One** slide from the start of writing to the erase |
| Same slide shown again later | A **second** entry. It is a separate moment in the lecture. |
| Cross-fade between slides | Split at the midpoint of the fade |
| Camera cuts to the speaker for 20 s, then back to the same slide | Two slide entries with an `ignore` span between them |
| Code editor scrolling continuously | A new slide each time the visible code is substantially different. Write a `note` about your rule. |

### Validate

```bash
python -c "from eval.labels import load_labels; print(load_labels('eval/labels/VIDEO_ID.json'))"
```

Errors name the field and the problem, for example overlapping intervals or an `end` past the video's duration.

---

## Running the evaluation

```bash
python -m eval.run_eval                     # current defaults, every reviewed lecture
python -m eval.run_eval --show-picks        # also list each pick and how it was scored
python -m eval.run_eval --change 0.10 --method ssim --person 12
python -m eval.run_eval --video VIDEO_ID    # one lecture only
python -m eval.run_eval --json results.json # save the results
```

The first run per lecture is slow: it downloads the video, samples frames every `--interval` seconds (default 3, as in the pipeline), and runs YOLO, sharpness, both change metrics and perceptual hashes. Those features are cached in `eval/cache/<video_id>/`, and the video and frames are deleted. Every later run only re-runs the selection logic, which takes well under a second per lecture. Use `--refresh` to recompute features, and `--no-yolo` for a quick run without person detection (it treats every frame as person-free).

Selection is run by the real functions in `lectureframes.selector`, fed with the cached values, so the scores match what the pipeline would pick. `tests/test_run_eval.py` checks this against a run on the actual frames.

### Grid search

```bash
python -m eval.run_eval --grid
python -m eval.run_eval --grid "change=0.08,0.1,0.12 person=8,12 method=pixel,ssim"
```

Tries every combination and ranks them by mean per-lecture F1, then pooled F1. The current defaults are marked. Keys left out of the `--grid` string use a built-in range. With fewer than about 8 lectures, treat small differences as noise.

## How scoring works

A pick is **correct** if its timestamp falls inside a labelled slide that no earlier pick has already matched. Each slide counts once.

| Pick lands... | Counted as |
|---|---|
| inside an unmatched slide | correct |
| inside a slide already matched | duplicate (wrong) |
| outside every slide and ignore span | no slide (wrong) |
| inside an ignore span | not counted |

```math
\text{precision} = \frac{N_{\text{correct}}}{N_{\text{picks}}},\qquad
\text{recall} = \frac{N_{\text{found}}}{N_{\text{true}}},\qquad
F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
```

Across lectures, `metrics.micro_total` pools the counts (every slide weighs the same), and `metrics.macro_f1` averages per-lecture F1 (every lecture weighs the same). Report both.

**Example:** 12 labelled slides; the tool outputs 14 pages: 11 correct, 2 duplicates, 1 blurry transition. Precision is 11/14 = 0.786, recall is 11/12 = 0.917, F1 = 0.846.

---

## Choosing lectures

Aim for 8–10 that cover:

- slide talk with a presenter walking in front of the screen
- whiteboard where the lecturer rarely steps away
- screen recording or code tutorial
- slides with a corner webcam (picture-in-picture)
- slow cross-fades between slides
- camera cuts between speaker and slides

Prefer lectures under a Creative Commons licence, or ones you're allowed to download.
