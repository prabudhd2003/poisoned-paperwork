# Reproducing the experiments

The work runs in two places, in this order:

1. **CARC pipeline** (`src/`, `scripts/`, `configs/`): prepares the data, measures clean
   accuracy, and generates the saved attacks (standard PGD, uniform EOT, hard-view EOT).
   It runs as checkpointed Slurm jobs on L40S GPUs. Exact commands are in
   [`CARC_END_TO_END.md`](CARC_END_TO_END.md); each stage is described in `00_…` to `09_…`.
2. **Colab studies** (`colab/`): CBVR and the other defenses on those saved attacks, the
   attacks aimed at CBVR, resumes and Donut. The completed notebooks run on one A100
   (an L4 runs out of memory on two-page resumes). The isolated receipt spatial
   follow-up in section 3a is separately frozen to one L4. Every notebook writes
   resumable results to Google Drive.

Everything is frozen by hash: each Colab runner records a `contract.json` (code, inputs,
policy) and refuses to resume into a folder whose contract differs. To change anything,
start a new study ID.

## 0. Environment

```bash
git clone https://github.com/prabudhd2003/poisoned-paperwork && cd poisoned-paperwork
bash scripts/setup_carc.sh        # creates the "paperwork" env; pins in env/requirements.lock.txt
python -m pytest tests -q          # CPU tests, no GPU or model weights needed
```

Models: `Qwen/Qwen2.5-VL-3B-Instruct` and `naver-clova-ix/donut-base-finetuned-docvqa`
(revisions are pinned in the configs). The Colab notebooks build their own Python 3.11
environment with the same package versions.

## 1. Data

| Dataset | Source | Used for |
|---|---|---|
| CORD, SROIE | public receipt sets, downloaded by `notebooks/01_data_loading.ipynb` | development, attacks |
| Resumes | `resume_parsing_vision` (75 validation resumes) | degree task |
| Self-collected receipts | 114 phone photos in `collected receipts/`, labels in `annotations/` | held-out evaluation |

`notebooks/01`–`05` load, inspect and preprocess the data into `data/processed/`
(`master_manifest.parquet`); `scripts/freeze_collected_external.py` freezes the
collected set. The collected receipts were labeled by hand (`annotations/collected_receipt_labels.csv`).

## 2. CARC: baselines and saved attacks

Follow `CARC_END_TO_END.md` sections 0–6. The stages used by the final results are:

| Stage | Config folder | Output |
|---|---|---|
| Clean baselines | `configs/baseline/` | clean accuracy (RESULTS §1) |
| Standard Qwen / Donut attacks | `configs/qwen_attack/`, `configs/donut_attack/` | saved attack PNGs (RESULTS §2) |
| Image-cleaning defenses | `configs/defenses/` | RESULTS §3 |
| Uniform and hard-view EOT | `configs/jpeg_eot_attack/` | saved EOT PNGs |

The Colab receipt studies read the saved attack PNGs listed in
`colab/receipts/inputs/remote_files.txt`; their hashes are in `file_hashes.json`.

## 3. Colab: CBVR on receipts (main result)

```bash
CARC_HOST=user@discovery.usc.edu bash colab/receipts/fetch_full_inputs.sh
```

This copies the 396 + 135 saved attacks and the clean images from CARC, rebuilds
`source.tar` (the code snapshot the runner checks: commit `64aa87b`), verifies every
hash and writes `colab/receipts/csev_full_inputs.zip`. Upload it to Drive, then:

| Step | File | What it does |
|---|---|---|
| 1 | `colab/receipts/1_cbvr_study.ipynb` | preflight → development (210 cases) → **stop and review** → freeze → reserved evaluation (441 cases) → summaries |
| 2a | `2a_direct_attack_part1_cell.py` | paste as a last cell of notebook 1; attacks CBVR on the first 5 frozen receipts (uses `continue_recovery.py`) |
| 2b | `2b_direct_attack_part2_cell.py` | one standalone cell; receipts 6–10 |
| 2c | `2c_direct_attack_part3.ipynb` | ten more receipts, chosen in the same frozen order |

The 80 attack runs took 11.7 A100 hours in total; each Colab session stops after 4 hours and resumes on the next run. Set `DRIVE_FOLDER` in each notebook to your Drive folder. Every stage checkpoints after
each case; if Colab disconnects, run the same cells again and it resumes.
Output: `full_study_results/receipt_bands_full_v1/` (summaries in `results/receipts_qwen/`).

The runner is `colab/receipts/full_study.py` (also embedded in the notebook). Methods,
band geometry and attack budgets are fixed in its `POLICY` dictionary.

### 3a. Isolated Colab follow-up: GitHub-native spatial ablation

`colab/receipts/3_github_spatial_ablation.ipynb` is a new, independent follow-up
that asks which spatial parts of a regenerated perturbation are necessary or
sufficient for preserving Qwen's exact target. It does not modify or resume the
completed `receipt_bands_full_v1` study, and its results must not be mixed with
that study's historical denominators.

The complete single-user command sequence, gates, restart rules and output
accounting are in `docs/RECEIPT_SPATIAL_COLAB.md`.

Unlike the completed receipt study, this follow-up does not require a CARC or
Drive input bundle. Its only scientific inputs are a pinned GitHub commit:

- the 114 PNGs in `collected receipts/`;
- `annotations/collected_receipt_labels.csv`;
- the frozen 15-development / 45-evaluation role file; and
- the tracked Qwen, standard-PGD, uniform-EOT and hard-view-EOT code/configs.

Google Drive is only the resumable destination for newly generated records,
checkpoints, PNGs and reports. Start with a new empty study directory. Do not
point the notebook at `full_study_results/receipt_bands_full_v1` or any other
completed run.

Before GPU work, create and review the clean-image-only total annotations. This
is a two-commit workflow. At the first, tooling-only commit, the notebook calls
`prepare-annotations` into `annotation_tooling/<commit>/`; this directory is
separate from the scientific run and contains no scientific contract. Tesseract
proposes amount boxes and the annotation tool creates self-contained HTML review
sheets showing only each clean receipt, its verified total, OCR candidates and
the proposed full-width band. It never displays an attacked image, model answer,
attack success or ablation result.

The sole reviewer must inspect both HTML sheets and explicitly resolve **all 60**
decision entries: set `status` to `include`, set `visually_reviewed` to `true`,
confirm or correct `final_amount_box`, record any other matching-total boxes and
add a note where needed. Unique OCR matches are not auto-accepted. The fixed
15-development / 45-evaluation denominator permits no annotation exclusions,
and freeze also checks that three full-width, pairwise-disjoint control bands can
fit outside the annotated total regions. If a receipt cannot be resolved, stop
and revise the prospective cohort/configuration transparently; do not silently
drop it.

Freeze produces a portable JSON with the tooling Git commit, source-manifest and
source-receipt digests, but no `/content` or Drive paths. Commit that JSON at
`annotations/spatial_ablation/receipt_total_bands_adjudicated_v1.json`. Then set
`FROZEN_COMMIT` to the new annotation commit and restart the notebook from the
top. The final commit automatically uses a fresh
`scientific_runs/receipt_spatial_github_v1_<commit>/` directory. Package evidence
and runner logs stay in a separate setup directory, so they cannot make the
scientific directory nonempty before `prepare`. Annotation remains blinded to
all attack and ablation outcomes. This study uses one human review plus
deterministic OCR and contract checks; it does not claim two independent
annotators.

Then replace the two explicit notebook placeholders:

```text
FROZEN_COMMIT = "REPLACE_WITH_FINAL_40_CHARACTER_COMMIT"
DRIVE_ROOT = "/content/drive/MyDrive/REPLACE_WITH_NEW_SPATIAL_FOLDER"
```

Run the notebook in order. Annotation may be completed on a CPU runtime. Before
model work, the notebook and runner require an exact NVIDIA L4 with compute
capability 8.9, BF16 support and at least 22,000 MiB reported VRAM. The two-receipt
pilot is the mandatory memory-feasibility gate before full attack generation:

1. at the tooling commit, clone/detach, build the pinned Python 3.11.16
   environment, run `prepare-annotations`, review all 60 clean receipts, freeze
   the portable JSON and commit it;
2. restart from the new final commit and a fresh scientific directory, then run
   `prepare` plus `preflight`;
3. run the baseline shards and require the frozen clean-correct parity gate;
4. run the two-receipt pilot, then regenerate standard, uniform-EOT and
   hard-view-EOT attacks in their deterministic shards;
5. strictly merge the regenerated attacks, evaluate their original saved PNGs
   plus all 45 clean receipts, and freeze the new exact-target-success manifest;
6. only after that manifest is frozen, run the spatial-ablation shards, strict
   merge and analysis.

The aggregate historical value of 313 exact-target successes is diagnostic
only. GitHub does not contain the historical case-level attacked PNGs or their
313-case identity list, so this run freezes its own primary cohort from the
regenerated original PNGs *before* inspecting any ablation outcomes.

Every stage writes an atomic record before moving to the next case. If Colab
disconnects, mount the same Drive, check out the same commit and rerun the same
stage/shard cell. Never run two notebooks on the same logical shard at once,
delete a partial shard, change the study ID in place, or resume a Drive directory
under a different code/config/runtime contract. Partial attack checkpoints are
preserved for resume; completed checkpoints are hash-recorded and removed only
after their atomic record and PNG validate. Generated attack PNGs and model
caches stay out of Git; only the final compact tables, provenance and figures
belong under `results/` and `poster/figures/`.

#### Overnight exploratory variant

For a reduced, restart-safe single-L4 run, use
`colab/receipts/4_github_spatial_overnight.ipynb` with
`configs/csev_spatial/github_colab_overnight_v1.json`. This is a separate study
and Drive root, not a continuation of the full spatial run. It keeps the full
15-development / 45-evaluation baseline, requires 44/45 clean-correct, then
freezes 10 of those 44 using seed 566 and tag
`spatial-overnight-evaluation-v1`. It runs all three attack families at epsilon
8, retains clean evaluation on all 45 receipts, and expects exactly 60 baseline,
38 pilot, 30 attack, 30 original, 45 clean, 150 ablation, and 225 final records.

The existing 60-receipt annotation is reused unchanged. The notebook requires
an exact NVIDIA L4 and keeps model caches in local `/content` while preserving
scientific records and checkpoints in its dedicated Drive folder. After a
disconnect, rerun the notebook from the top and restart the same pipeline cell;
completed records and partial checkpoints are reused. See the “Overnight
exploratory variant” section of
[`RECEIPT_SPATIAL_COLAB.md`](RECEIPT_SPATIAL_COLAB.md) for the frozen selection,
counts, gates, and restart rules. These results are exploratory and must not be
pooled with the full 44-receipt attack study.

If Colab cannot allocate an L4, the separately frozen T4 adaptation is
`colab/receipts/5_github_spatial_overnight_t4.ipynb` with
`configs/csev_spatial/github_colab_overnight_t4_v1.json`. It uses FP16 and a
501,760-pixel processor cap under a new study ID and Drive root, while retaining
the 10-receipt attack cohort size, three families, epsilon 8, 100 steps, all 45
clean evaluations, and the 225-case final grid. It freezes ten from the actual
T4 clean-correct population after requiring at least ten eligible receipts.
This hardware-adapted run is exploratory and is not interchangeable with the
L4 protocol.

## 4. Colab: resumes

On CARC, after the standard resume attack has merged:

```bash
python colab/resumes/export_resume_development.py --root . --out resume_development_inputs_v1.zip
python colab/resumes/export_resume_complete.py   --root . --out resume_complete_inputs_v1.zip
```

Upload both zips (and `source.tar` in the parent folder) to Drive, then run in order:

| Step | File | What it does |
|---|---|---|
| 1 | `colab/resumes/1_development.ipynb` | design the education-band rule on 15 clean development resumes (frozen v4) |
| 2 | `colab/resumes/2_saved_attacks.ipynb` | 15 resumes + 60 saved attacks, development only |
| 3 | `colab/resumes/3_reserved_evaluation_cell.py` | paste below notebook 2; 60 reserved resumes + 236 attacks |
| 4 | `colab/resumes/4_direct_attack.ipynb` | 40 attacks aimed at recovery (10 resumes × ε 8, 16 × 2 tries) |

## 5. Colab: Donut as the reader

`colab/donut/1_donut_cbvr_study.ipynb` uses the same `csev_full_inputs.zip`; Qwen locates
the band and Donut reads it. `2_geometry_diagnostic.ipynb` is a development-only check
of other band sizes (none was adopted).

## 6. Figures and poster

`poster/main.tex` compiles with LuaLaTeX (or pdfLaTeX); `poster/make_results12.py` redraws
the defense chart from the numbers in `results/receipts_qwen/evaluation_summary.csv`.
`midterm/` and `notebooks/` hold the CPU-only analysis notebooks used for earlier reports.
