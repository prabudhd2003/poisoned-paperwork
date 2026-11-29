# GitHub-native receipt spatial ablation on Colab

This runbook covers the isolated `receipt_spatial_github_v1` follow-up. It
regenerates Qwen attacks from the 114 receipt PNGs tracked in GitHub, then asks
whether the exact-target result depends on perturbations in the printed-total
band, outside that band, or in equally sized matched control bands. It does not
read, resume, or change the completed CARC and `receipt_bands_full_v1` runs.

One person can complete the workflow. The five shard numbers are deterministic
work partitions, not five required teammates. Run them sequentially in the same
Colab/Drive output directory and never run the same shard concurrently.

The notebook is `colab/receipts/3_github_spatial_ablation.ipynb`. The commands
below are its command-line equivalent and are mainly useful for understanding
the gates and recovering an interrupted session.

## What is frozen

The scientific configuration is
`configs/csev_spatial/github_colab_v1.json`. It fixes the Qwen revision and
prompt, exact `10 x clean total` target, attack families, epsilon values, attack
steps, CBVR rule, spatial variants, bootstrap plan, seed, and five-shard mapping.
Do not edit that file or switch commits inside an existing output directory.

The final evaluation grid is:

| Cases | Count |
|---|---:|
| Clean evaluation receipts | 45 |
| Regenerated original attacks (`44 x 3 families x 3 epsilons`) | 396 |
| Five spatial variants of every original attack | 1,980 |
| **Final image cases** | **2,421** |

Every image case produces both the full-page Qwen result (`none`) and the CBVR
result (`verified_recovery`). Attack-generation records and the development
pilot are additional evidence and are not added to the 2,421-case denominator.

The historical 313 Qwen exact-target successes are diagnostic only. GitHub does
not contain the historical case-level attacked PNGs. This study regenerates its
attacks, evaluates all 396 original PNGs, and freezes the newly observed
original exact-target successes before any spatial-ablation result is read.

## Two commits and two output roots

The annotation file cannot exist until the clean receipts have been reviewed,
but final inference must bind that tracked file to an exact commit. Therefore
the workflow deliberately uses two commits:

1. **Tooling commit:** contains the runner, annotator, notebook, tests, and
   config, but not the reviewed annotation JSON. It is used only to create OCR
   proposals and the clean-image review sheet.
2. **Final scientific commit:** adds the reviewed frozen file at
   `annotations/spatial_ablation/receipt_total_bands_adjudicated_v1.json`. Every
   baseline, attack, ablation, merge, and report uses this commit.

Use separate persistent directories. Never reuse the annotation-tooling output
as the scientific output; both contracts record the Git commit.

```python
DRIVE_ROOT = Path('/content/drive/MyDrive/receipt-spatial-github-v1')
ANNOTATION_OUT = DRIVE_ROOT / 'annotation-tooling'
OUT = DRIVE_ROOT / 'scientific-run'

ANNOTATION_WORK = Path('/content/receipt_spatial_annotation_work')
WORK = Path('/content/receipt_spatial_work')
```

`OUT` must be absent or empty when `prepare` first runs at the final scientific
commit. Keep bootstrap package logs outside `OUT` until that command creates the
contract.

## Browser-safe setup

Open the notebook in a standalone Chrome or Safari tab, rather than an embedded
browser. The 114 tracked PNGs occupy about 402 MiB. They are downloaded to the
remote Colab VM, not to the laptop and not into Drive, but rendering Git's live
transfer progress can still overload the browser tab.

The notebook therefore keeps three operations separate: Drive authorization,
constant/path setup, and the pinned Git checkout. The checkout uses sparse paths
(`collected receipts`, `annotations`, `colab/receipts`, `configs`, and `src`),
runs Git quietly, and saves detailed output under
`setup_evidence/<commit>/git-checkout.log`. Runtime-install output is similarly
saved as `runtime-install.log`. A cell may remain busy for several minutes while
showing only one status line; that is expected and does not use the laptop GPU.
The bootstrap pins `uv 0.13.10`, explicitly downloads CPython 3.11.16, and only
then creates the environment; this is required because current Colab images no
longer provide that interpreter themselves.

If setup was interrupted, choose **Runtime > Disconnect and delete runtime**
before retrying. This clears the incomplete ephemeral `/content` checkout while
leaving the persistent Drive evidence and outputs intact. Then reopen the latest
notebook from GitHub and run its cells from the top. Do not reuse an older open
copy containing the combined Drive-mount/checkout cell.

## Stage A: create the frozen clean-image annotations

Check out the exact tooling commit with a clean worktree. Set the notebook's
commit placeholder to its full 40-character SHA. The annotation stage is CPU
only; it needs Tesseract but does not load Qwen or inspect an attacked image.

The notebook runs the equivalent of:

```bash
PYTHON=/content/receipt_spatial_runtime/venv/bin/python
FROZEN_COMMIT=REPLACE_WITH_FINAL_40_CHARACTER_COMMIT
REPO="/content/poisoned-paperwork-${FROZEN_COMMIT:0:12}"
RUNNER="$REPO/colab/receipts/github_spatial_study.py"
ANNOTATOR="$REPO/colab/receipts/spatial_annotations.py"
CONFIG="$REPO/configs/csev_spatial/github_colab_v1.json"
ANNOTATION_WORK=/content/receipt_spatial_annotation_work
ANNOTATION_OUT="/content/drive/MyDrive/receipt-spatial-github-v1/annotation-tooling"

"$PYTHON" "$RUNNER" prepare-annotations \
  --repo "$REPO" --work "$ANNOTATION_WORK" --out "$ANNOTATION_OUT" \
  --config "$CONFIG"
```

For both `development` and `evaluation`, run `propose`, then `review` to create
a self-contained HTML sheet. The sheet contains only the clean image, verified
total, OCR candidates, proposed amount box, and derived band. It contains no
attack or model outcome.

```bash
TOOLING_COMMIT="$(git -C "$REPO" rev-parse HEAD)"
for SPLIT in development evaluation; do
  "$PYTHON" "$ANNOTATOR" propose \
    --manifest "$ANNOTATION_OUT/prepared/github_receipt_manifest.csv" \
    --images-root "$ANNOTATION_WORK" \
    --ids "$ANNOTATION_OUT/prepared/${SPLIT}_ids.txt" \
    --reviewer single_reviewer --tooling-commit "$TOOLING_COMMIT" \
    --tesseract tesseract \
    --output "$ANNOTATION_OUT/annotations/${SPLIT}_proposals.json"

  "$PYTHON" "$ANNOTATOR" review \
    --proposals "$ANNOTATION_OUT/annotations/${SPLIT}_proposals.json" \
    --images-root "$ANNOTATION_WORK" \
    --output "$ANNOTATION_OUT/annotations/${SPLIT}_review.html"
done
```

Review all 60 cards. Every receipt needs an explicit decision, including a
unique OCR match. A decision must set `visually_reviewed` to `true`, set
`status` to `include`, confirm or correct `final_amount_box`, and record any
other printed copy of the total in `other_total_boxes`. Ambiguous cases require
a note. The fixed 15+45 contract does not permit exclusions: an unresolved or
excluded receipt stops annotation freeze rather than silently changing the
denominator.

The notebook creates the decision templates, adjudicates each split, combines
the two portable documents, validates them, and calls:

```bash
"$PYTHON" "$ANNOTATOR" freeze \
  --input "$ANNOTATION_OUT/annotations/receipt_total_bands_adjudicated_v1.unfrozen.json" \
  --output "$ANNOTATION_OUT/annotations/receipt_total_bands_adjudicated_v1.json"
```

Download that final JSON, inspect the diff, add it at the tracked path above,
run the CPU tests, and create the final scientific commit. Do not start a GPU
stage from the tooling commit.

## Stage B: initialize the final scientific run

Restart the notebook at the final annotation commit and use a fresh, empty
`OUT`. The notebook builds the pinned Python environment, records the observed
GPU/runtime, and runs:

```bash
"$PYTHON" "$RUNNER" prepare \
  --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
"$PYTHON" "$RUNNER" preflight \
  --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
```

`prepare` validates all 114 tracked PNGs, the 15/45 role assignment, labels,
targets, reference configurations, frozen annotations, code commit, and hashes.
After a Colab reset, rerun `prepare` with the identical commit/config/output to
rebuild ephemeral RGB files under `WORK`; the persistent contract must compare
identically.

The configured CUDA/BF16 policy accepts only an exact NVIDIA L4 with compute
capability 8.9 and at least 22,000 MiB of reported memory. The notebook performs
the exact gate after annotation and before model work; the runner repeats it for
every GPU command. A different accelerator is a failure, not permission to
loosen a live run in place.

## Stage C: baseline and development pilot

For each shard `0`, `1`, `2`, `3`, and `4`, run both baseline splits. Repeat an
interrupted command with the same arguments.

```bash
for SHARD in 0 1 2 3 4; do
  "$PYTHON" "$RUNNER" baseline --split development --shard-id "$SHARD" \
    --wall-seconds 10800 --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
  "$PYTHON" "$RUNNER" baseline --split evaluation --shard-id "$SHARD" \
    --wall-seconds 10800 --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
done
```

The strict baseline merge must contain 60 receipts and reproduce 44/45
clean-correct evaluation receipts. It freezes those 44 IDs as the attack
denominator. Then run the two-development-receipt pilot:

```bash
"$PYTHON" "$RUNNER" pilot --shard-id all --wall-seconds 10800 \
  --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
```

Repeat `pilot` until it reports complete. Its expected grid is 110 cases: two
clean receipts plus 18 development attacks under original and five spatial
conditions. This is the mandatory L4 memory-feasibility gate. Review its runtime
and recorded peak GPU memory before committing to the full run. If it runs out of
memory, stop and create a separately reviewed protocol or use larger hardware;
do not reduce pixels, precision, EOT samples, steps, or attack budgets in place.

## Stage D: regenerate and evaluate the attacks

Generate every family for each logical shard. A three-hour soft limit is
checked between cases; it does not terminate an attack midway. Rerun the exact
same command until that family/shard has no remaining records.

```bash
for SHARD in 0 1 2 3 4; do
  for FAMILY in standard uniform_eot hardview; do
    "$PYTHON" "$RUNNER" generate-attacks --family "$FAMILY" \
      --shard-id "$SHARD" --wall-seconds 10800 \
      --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
  done
done

"$PYTHON" "$RUNNER" merge-attacks \
  --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
```

`merge-attacks` refuses anything except the exact 396-record grid, five valid
completion markers, unchanged PNGs, source identities, runtime provenance,
targets, traces, metrics, dimensions, hashes, and recomputed L-infinity bounds.

Next, run both original-attack and clean evaluation for all five shards:

```bash
for SHARD in 0 1 2 3 4; do
  "$PYTHON" "$RUNNER" evaluate-originals --shard-id "$SHARD" \
    --wall-seconds 10800 --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
  "$PYTHON" "$RUNNER" evaluate-clean --shard-id "$SHARD" \
    --wall-seconds 10800 --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
done

"$PYTHON" "$RUNNER" freeze-primary \
  --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
```

`freeze-primary` selects exactly the regenerated original attacks for which
full-page Qwen returned the exact attack target. The resulting primary-manifest
hash and case count are immutable inputs to the spatial analysis.

## Stage E: spatial ablation, strict merge, and analysis

Run the five exact spatial variants for each shard. The three controls restore
matched, disjoint bands and cannot overlap the selected total band or an
annotated duplicate-total box.

```bash
for SHARD in 0 1 2 3 4; do
  "$PYTHON" "$RUNNER" ablation --shard-id "$SHARD" --wall-seconds 10800 \
    --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
done

"$PYTHON" "$RUNNER" merge \
  --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
"$PYTHON" "$RUNNER" analyze \
  --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
```

The merge is successful only with exactly 45 clean, 396 original, and 1,980
ablation cases. Analysis uses equal receipt weighting and a receipt-clustered
2,000-replicate bootstrap. It exports compact JSON/CSV/Parquet tables and poster
figures without choosing examples or a primary cohort from ablation outcomes.

## Status, interruptions, and completion gates

Use `status` at any time; it does not launch inference:

```bash
"$PYTHON" "$RUNNER" status \
  --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
"$PYTHON" "$RUNNER" status --phase ablation \
  --repo "$REPO" --work "$WORK" --out "$OUT" --config "$CONFIG"
```

A saved record is not a completed phase. Each phase needs all five immutable
`WORKER_COMPLETE.json` markers; merge commands additionally require the exact
task grid. If Colab disconnects, mount the same Drive, check out the exact final
commit, rebuild the same runtime/`WORK`, and rerun the same stage and shard.
Completed atomic records are skipped and the current attack resumes from its
checkpoint. Do not delete, rename, edit, or copy records between shards. Do not
start the same shard from two notebooks.

Completion requires all of the following:

- the baseline parity gate reports 44/45 clean-correct evaluation receipts;
- the pilot contains 110 complete cases;
- the attack merge contains 396 bounded, verified PNG attacks;
- original and clean evaluation have five completion markers each;
- the frozen primary manifest exists before any ablation record;
- the ablation has 1,980 records and five completion markers;
- the final strict merge contains exactly 2,421 image cases; and
- `analyze` writes the compact reports and figures without an error.

## Storage planning

GitHub supplies the 114 inputs; Drive supplies only new outputs and caches.
Native-resolution attack PNGs, model caches, logs, records, and an active
resumable checkpoint still require substantial space. Use a dedicated Drive
folder with at least 25 GB available until the pilot measures this exact
cohort, and verify `/content` has room for the runtime and temporary prepared
images.

Partial checkpoints are required for resume and must not be deleted. Once a
case's atomic record and attack PNG validate, the runner records the completed
checkpoint's hash and size and removes that completed checkpoint to bound Drive
usage. Generated derived spatial PNGs are round-trip verified but are not
persistently retained when the frozen config says `persist_derived_pngs=false`.
After strict completion, preserve the merged records, contract, primary
manifest, compact reports, figures, and source attack PNGs. Do not commit model
caches, checkpoints, raw run logs, or generated attack PNGs to GitHub.

## Overnight exploratory variant

`colab/receipts/4_github_spatial_overnight.ipynb` is a separate, reduced
exploratory run intended to complete in an unattended Colab L4 session. It does
not resume, overwrite, or change the denominator of the full study above. It
uses:

- study ID `receipt_spatial_github_overnight_v1`;
- config `configs/csev_spatial/github_colab_overnight_v1.json`;
- Drive root `/content/drive/MyDrive/receipt-spatial-github-overnight-v1`;
- reporting scope `exploratory_overnight`; and
- the unchanged 60-receipt annotation
  `annotations/spatial_ablation/receipt_total_bands_adjudicated_v1.json`
  (SHA-256
  `60ca01c1b7a607c7b632597c5e68cec69b93416f7491dc3dcdedc7940eb54943`).

The baseline still evaluates all 15 development and 45 evaluation receipts and
must reproduce 44/45 clean-correct evaluation receipts. Only after that strict
merge, the runner ranks the 44 eligible IDs by the frozen seeded SHA-256 rule
with seed `566` and tag `spatial-overnight-evaluation-v1`, then freezes the first
10 in `baseline/attack_cohort_ids.json`. Every downstream stage recomputes and
verifies that selection. It is not selected from attack success, defense
results, or ablation outcomes.

The reduced attack grid retains all three families (`standard`, `uniform_eot`,
and `hardview`) at epsilon 8 only, with 100 optimization steps and step size 2.0.
Clean evaluation remains all 45 receipts. The exact stage counts are:

| Stage | Records |
|---|---:|
| Baseline | 60 |
| Development pilot | 38 |
| Regenerated attacks | 30 |
| Original attacked-image evaluations | 30 |
| Clean evaluations | 45 |
| Spatial ablations | 150 |
| Final merged cases | 225 |

The notebook requires exactly an NVIDIA L4 with BF16 support, compute capability
8.9, and at least 22,000 MiB reported VRAM. Model caches are kept under local
`/content` to avoid reusing a damaged Drive cache; scientific records,
checkpoints, logs, and summaries remain in the new Drive root. Its final driver
runs every logical shard sequentially and verifies each completion marker and
exact count before advancing.

If Colab disconnects, reconnect to an L4, reopen the same notebook, and rerun it
from the top with the same pinned commit and Drive root. Then rerun the single
pipeline cell. Valid atomic records and partial attack checkpoints are reused.
Do not delete the Drive directory, run the same shard concurrently, or point
the overnight notebook at the full-study output.

These results are exploratory. Report their 10-receipt attack cohort and
225-case final grid explicitly; do not pool them with or present them as the
full 44-receipt attack study.

### T4 hardware-adapted variant

When an L4 is unavailable, use
`colab/receipts/5_github_spatial_overnight_t4.ipynb` with
`configs/csev_spatial/github_colab_overnight_t4_v1.json`. This is a third,
separate contract and Drive root
(`/content/drive/MyDrive/receipt-spatial-github-overnight-t4-v1`), not a GPU
fallback inside either L4 study.

The T4 profile requires exact `Tesla T4` capability 7.5 and at least 14,500 MiB
reported VRAM. To fit that device, it uses FP16 and lowers Qwen's processor cap
from 1,003,520 to 501,760 pixels. The model revision, prompt, target, 10-receipt
selection, three families, epsilon 8, 100 steps, all 45 clean evaluations,
spatial methods, and `60/38/30/30/45/150/225` grids remain unchanged.

Because FP16 and the lower input resolution can alter clean predictions, this
profile requires at least 10 clean-correct evaluation receipts rather than
claiming L4's 44/45 parity. It freezes the observed baseline-correct population,
its digest, and the deterministic selected ten before any attack. The pilot is
the fail-closed T4 memory check. T4 results are hardware-adapted exploratory
results and must not be pooled with or represented as L4 results.
