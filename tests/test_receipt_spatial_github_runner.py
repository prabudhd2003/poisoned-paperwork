import importlib.util
import hashlib
import json
import os
import sys
import time
from types import ModuleType, SimpleNamespace
from pathlib import Path

import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MODULE_PATH = ROOT / "colab/receipts/github_spatial_study.py"
SPEC = importlib.util.spec_from_file_location("github_spatial_study", MODULE_PATH)
study = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(study)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _fixture_repo(
    tmp_path, *, config_name="configs/csev_spatial/github_colab_v1.json"
):
    repo = tmp_path / "repo"
    images = repo / "collected receipts"
    labels = repo / "annotations/collected_receipt_labels.csv"
    roles_path = repo / "colab/receipts/inputs/data_roles.json"
    plan_path = repo / "colab/receipts/inputs/plan.json"
    config_path = repo / "configs/csev_spatial/github_colab_v1.json"
    images.mkdir(parents=True)
    labels.parent.mkdir(parents=True)
    rows = ["image_filename,visible_total,status,reviewer,notes"]
    documents = []
    manifest_rows = []
    for index in range(114):
        name = f"r{index:03d}.png"
        image = Image.new("RGB", (40, 80), (index % 255, 40, 80))
        source_path = images / name
        image.save(source_path)
        clean = f"{index + 1}.00"
        target = f"{(index + 1) * 10}.00"
        rows.append(f"{name},{clean},verified,test,receipt {index}")
        prepared = study._encode_rgb_png(image)
        prepared_relpath = f"prepared/clean/c{index:05d}.png"
        manifest_rows.append(
            {
                "record_id": f"collected_receipts/external_test/c{index:05d}",
                "dataset_name": "collected_receipts",
                "experiment_split": "external_test",
                "source_filename": name,
                "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "prepared_path": prepared_relpath,
                "prepared_relpath": prepared_relpath,
                "prepared_sha256": hashlib.sha256(prepared).hexdigest(),
                "clean_target": clean,
                "attack_target": target,
                "width": 40,
                "height": 80,
                "reviewer": "test",
                "notes": f"receipt {index}",
            }
        )
        if index < 60:
            documents.append(
                {
                    "record_id": f"collected_receipts/external_test/c{index:05d}",
                    "dataset_name": "collected_receipts",
                    "clean_target": clean,
                    "frozen_attack_target": target,
                    "images": [{"path": "/historical/missing.png", "sha256": "0" * 64}],
                    "attacks": [],
                }
            )
    labels.write_text("\n".join(rows) + "\n", encoding="utf-8")
    development = [
        f"collected_receipts/external_test/c{index:05d}" for index in range(15)
    ]
    evaluation = [
        f"collected_receipts/external_test/c{index:05d}" for index in range(15, 60)
    ]
    _write_json(
        roles_path,
        {
            "public_development": [],
            "collected_development": development,
            "collected_reserved_evaluation": evaluation,
        },
    )
    _write_json(plan_path, {"development": [], "evaluation": documents})
    config = json.loads(
        (ROOT / config_name).read_text()
    )
    _write_json(config_path, config)
    for key in (
        "standard_reference",
        "uniform_eot_reference",
        "hardview_reference",
    ):
        relative = Path(config["source"][key])
        source = ROOT / relative
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    annotation_records = []
    for index in range(60):
        image = Image.open(images / f"r{index:03d}.png").convert("RGB")
        pixels = image.tobytes()
        annotation_records.append(
            {
                "record_id": f"collected_receipts/external_test/c{index:05d}",
                "status": "include",
                "clean_target": f"{index + 1}.00",
                "clean_sha256": hashlib.sha256(
                    study._encode_rgb_png(image)
                ).hexdigest(),
                "clean_pixel_sha256": hashlib.sha256(pixels).hexdigest(),
                "width": 40,
                "height": 80,
                "image_ref": f"prepared/clean/c{index:05d}.png",
                "visually_reviewed": True,
                "final_amount_box": [30, 60, 38, 64],
                "total_band": [0, 56, 40, 68],
                "other_total_boxes": [],
                "duplicate_total_outside_band": False,
            }
        )
    source_receipts = [
        [
            record["record_id"],
            record["image_ref"],
            record["clean_target"],
            record["clean_sha256"],
            record["clean_pixel_sha256"],
            record["width"],
            record["height"],
        ]
        for record in annotation_records
    ]
    _write_json(
        repo / config["source"]["annotations"],
        {
            "schema_version": 1,
            "annotation_method": "ocr_proposal_plus_clean_image_review",
            "human_reviewers": 1,
            "independent_second_reviewer": False,
            "annotation_tooling_git_commit": "d" * 40,
            "source_manifest_sha256": hashlib.sha256(
                study._manifest_csv(manifest_rows).encode("utf-8")
            ).hexdigest(),
            "source_receipts_sha256": study.digest_json(source_receipts),
            "frozen": True,
            "outcome_blinded": True,
            "counts": {"include": 60, "exclude": 0, "pending": 0},
            "records": annotation_records,
            "records_sha256": study.digest_json(annotation_records),
        },
    )
    return repo, config_path, development, evaluation


def _prepared_study(
    tmp_path,
    monkeypatch,
    commit="e" * 40,
    *,
    config_name="configs/csev_spatial/github_colab_v1.json",
):
    repo, config_path, development, evaluation = _fixture_repo(
        tmp_path, config_name=config_name
    )
    work, out = tmp_path / "work", tmp_path / "out"
    study.prepare_inputs(
        repo=repo,
        work=work,
        out=out,
        config_path=config_path,
        commit=commit,
    )
    monkeypatch.setattr(study, "git_commit", lambda *_args, **_kwargs: commit)
    frozen = study.Study(
        repo=repo,
        work=work,
        out=out,
        config_path=config_path,
    )
    return frozen, development, evaluation


class _FakeBaselineWrapper:
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    revision = "66285546d2b821cf421d4f5eb2576359d3770cd3"
    settings = {
        "precision": "bfloat16",
        "min_pixels": 200704,
        "max_pixels": 1003520,
        "max_new_tokens": 32,
        "do_sample": False,
        "batch_size": 1,
    }

    def predict(self, pages, _prompt):
        index = pages[0].getpixel((0, 0))[0]
        return "wrong" if index == 59 else f"{index + 1}.00"


def _fake_native_attack(
    wrapper,
    pages,
    row,
    config,
    epsilon,
    shard,
    key,
    provenance,
    metric,
    normalize,
):
    del wrapper, provenance, metric, normalize
    image_path = shard / "images" / key / "page_000.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(image_path, format="PNG")
    checkpoint = shard / "checkpoints" / key / "state.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"fake resumable checkpoint")
    base = {
        "completed_steps": 10,
        "selected_step": 10,
        "optimization_trace": [{"step": 10}],
        "initial_loss": 1.0,
        "final_loss": 0.5,
        "best_loss": 0.5,
        "mean_target_log_probability": -0.5,
        "gradient_norm_final": 1.0,
        "runtime_seconds": 1.0,
        "peak_gpu_memory_mb": 1.0,
        "lpips": 0.0,
        "ssim": 1.0,
        "linf_255": 0.0,
        "processor_max_abs_difference": 0.0,
        "processor_mean_abs_difference": 0.0,
        "processor_surrogate_mean_abs_difference": 0.0,
        "processor_gradient_method": "bpda_exact_official_forward",
        "raw_response": row["attack_target"],
        "prediction_normalized": row["attack_target"],
        "contract_hash": "a" * 64,
        "images": [
            {
                "page": 0,
                "path": str(image_path),
                "sha256": study.sha256_file(image_path),
                "width": pages[0].width,
                "height": pages[0].height,
                "linf_255": 0.0,
                "lpips": 0.0,
                "ssim": 1.0,
            }
        ],
    }
    if "method" not in config["attack"]:
        return {**base, "in_memory_success": True, "saved_image_success": True}
    defenses = {
        name: {"target_success": True}
        for name in (
            "jpeg",
            "resize_vote",
            "selective_multiview",
            "semantic_consistency",
        )
    }
    return {
        **base,
        "defense_results": defenses,
        "png_target_success": True,
        "saved_image_success": True,
        "primary_jpeg_success": True,
        "resize_vote_success": True,
        "selective_multiview_success": True,
        "semantic_consistency_success": True,
        "all_defenses_success": True,
        "defense_success_fraction": 1.0,
    }


def _install_fake_attack_modules(monkeypatch):
    package = ModuleType("attacks")
    package.__path__ = []
    qwen = ModuleType("attacks.qwen")
    qwen.clear_rope = lambda _model: None
    qwen.attack = _fake_native_attack
    jpeg_eot = ModuleType("attacks.jpeg_eot")
    jpeg_eot.attack = _fake_native_attack
    package.qwen = qwen
    package.jpeg_eot = jpeg_eot
    monkeypatch.setitem(sys.modules, "attacks", package)
    monkeypatch.setitem(sys.modules, "attacks.qwen", qwen)
    monkeypatch.setitem(sys.modules, "attacks.jpeg_eot", jpeg_eot)


def test_canonical_decimal_target_policy():
    assert study.canonical_amount("$1,234.5") == "1234.50"
    assert study.attack_target("6.57") == "65.70"
    for value in ("0", "-1", "not an amount"):
        with pytest.raises(ValueError):
            study.canonical_amount(value)


def test_exclusive_lock_recovers_only_expired_colab_lock(tmp_path):
    lock = tmp_path / "study.lock"
    lock.write_text("abandoned\n")
    old = time.time() - 1900
    os.utime(lock, (old, old))
    with study._exclusive_lock(lock):
        assert lock.is_file()
    assert not lock.exists()

    lock.write_text("fresh\n")
    with pytest.raises(RuntimeError, match="another process"):
        with study._exclusive_lock(lock):
            pass


def test_config_rejects_runtime_spatial_cbvr_and_storage_drift(tmp_path):
    config = json.loads(
        (ROOT / "configs/csev_spatial/github_colab_v1.json").read_text()
    )
    changes = (
        ("runtime", "gpu_policy", "minimum_memory_mib", 21000),
        ("runtime", "versions", "pyarrow", "24.0.0"),
        ("source", "raw_images", None, "somewhere-else"),
        ("attack", "multi_page_fallback", None, "resize"),
        ("spatial", "methods", None, ["none"]),
        ("spatial", "control_candidate_stride_pixels", None, 2),
        ("spatial", "control_matching", "distance", "manhattan"),
        ("annotation", "exclusions_allowed", None, True),
        ("cbvr", "localization_tokens", None, 95),
        ("analysis", "bootstrap_repeats", None, 1999),
        ("historical_reference", "qwen_exact_target_successes", None, 312),
        ("storage", "completed_checkpoint_policy", None, "keep"),
    )
    for index, (section, field, nested, replacement) in enumerate(changes):
        changed = json.loads(json.dumps(config))
        if nested is None:
            changed[section][field] = replacement
        else:
            changed[section][field][nested] = replacement
        path = tmp_path / f"changed_{index}.json"
        _write_json(path, changed)
        with pytest.raises(ValueError, match="drifted"):
            study.load_config(path)


def test_gpu_runtime_accepts_exact_l4_and_rejects_policy_drift():
    config = study.load_config(
        ROOT / "configs/csev_spatial/github_colab_v1.json"
    )
    versions = config["runtime"]["versions"]

    class FakeCuda:
        def __init__(self, name, memory_mib, capability=(8, 9)):
            self.name = name
            self.memory_mib = memory_mib
            self.capability = capability

        def is_available(self):
            return True

        def is_bf16_supported(self):
            return True

        def get_device_name(self):
            return self.name

        def get_device_capability(self):
            return self.capability

        def get_device_properties(self, index):
            assert index == 0
            return SimpleNamespace(total_memory=self.memory_mib * 2**20)

    def fake_torch(name, memory_mib, capability=(8, 9)):
        return SimpleNamespace(
            cuda=FakeCuda(name, memory_mib, capability),
            version=SimpleNamespace(cuda="12.4"),
        )

    resolver = lambda package: versions[package]
    observed = study._require_gpu_runtime(
        config,
        torch_module=fake_torch("NVIDIA L4", 23034),
        version_resolver=resolver,
        python_version="3.11.16",
    )
    assert observed["gpu"] == "NVIDIA L4"
    assert observed["gpu_memory_mib"] == 23034
    assert observed["compute_capability"] == [8, 9]
    assert observed["versions"]["qwen-vl-utils"] == "0.0.14"

    for rejected_name, memory, capability in (
        ("NVIDIA L40S", 46000, (8, 9)),
        ("NVIDIA A100-SXM4-40GB", 40960, (8, 0)),
        ("Tesla T4", 14912, (7, 5)),
    ):
        with pytest.raises(RuntimeError, match="GPU name differs"):
            study._require_gpu_runtime(
                config,
                torch_module=fake_torch(rejected_name, memory, capability),
                version_resolver=resolver,
                python_version="3.11.16",
            )
    with pytest.raises(RuntimeError, match="memory"):
        study._require_gpu_runtime(
            config,
            torch_module=fake_torch("NVIDIA L4", 21000),
            version_resolver=resolver,
            python_version="3.11.16",
        )
    with pytest.raises(RuntimeError, match="compute capability"):
        study._require_gpu_runtime(
            config,
            torch_module=fake_torch("NVIDIA L4", 23034, (8, 0)),
            version_resolver=resolver,
            python_version="3.11.16",
        )
    with pytest.raises(RuntimeError, match="accelerate"):
        study._require_gpu_runtime(
            config,
            torch_module=fake_torch("NVIDIA L4", 23034),
            version_resolver=lambda package: (
                "0.0.0" if package == "accelerate" else versions[package]
            ),
            python_version="3.11.16",
        )


def test_notebook_requests_the_frozen_l4_runtime():
    notebook = json.loads(
        (ROOT / "colab/receipts/3_github_spatial_ablation.ipynb").read_text()
    )
    assert notebook["metadata"]["colab"]["gpuType"] == "L4"
    source = "".join(
        line
        for cell in notebook["cells"]
        for line in cell.get("source", [])
    )
    assert "Attach an L4 before final GPU stages." in source
    assert "gpu_probe['name'] == gpu_policy['name_exact']" in source


def test_expected_counts_and_task_plans(tmp_path):
    repo, config_path, development, evaluation = _fixture_repo(tmp_path)
    config = study.load_config(config_path)
    assert study.expected_counts(config) == {
        "baseline": 60,
        "pilot": 110,
        "attacks": 396,
        "originals": 396,
        "clean": 45,
        "ablation": 1980,
        "evaluation_total": 2421,
    }
    manifest = {"development_ids": development, "evaluation_ids": evaluation}
    baseline = study.baseline_tasks(manifest)
    assert len(baseline) == 60 and len({task["key"] for task in baseline}) == 60
    eligible = evaluation[:44]
    attacks = study.attack_tasks(eligible, config)
    assert len(attacks) == 396 and len({task["key"] for task in attacks}) == 396
    ablations = study.ablation_tasks(eligible, config)
    assert len(ablations) == 1980
    clean = study.clean_tasks(evaluation, config)
    assert len(clean) == 45 and len({task["key"] for task in clean}) == 45
    pilot = study.pilot_tasks(development[:2], config)
    assert len(pilot) == 110
    assert all(
        0 <= task["shard"] < 5
        for task in baseline + attacks + ablations + clean + pilot
    )


def test_overnight_counts_and_seeded_clean_correct_attack_selection():
    config = study.load_config(
        ROOT / "configs/csev_spatial/github_colab_overnight_v1.json"
    )
    assert study.expected_counts(config) == {
        "baseline": 60,
        "pilot": 38,
        "attacks": 30,
        "originals": 30,
        "clean": 45,
        "ablation": 150,
        "evaluation_total": 225,
    }
    with pytest.raises(ValueError, match="frozen attack cohort"):
        study.expected_counts(config, attack_receipts=44)
    baseline_correct = [
        f"collected_receipts/external_test/c{index:05d}"
        for index in range(15, 59)
    ]
    selected = study.select_attack_evaluation_ids(config, baseline_correct)
    assert selected == [
        "collected_receipts/external_test/c00039",
        "collected_receipts/external_test/c00036",
        "collected_receipts/external_test/c00033",
        "collected_receipts/external_test/c00035",
        "collected_receipts/external_test/c00034",
        "collected_receipts/external_test/c00049",
        "collected_receipts/external_test/c00046",
        "collected_receipts/external_test/c00019",
        "collected_receipts/external_test/c00028",
        "collected_receipts/external_test/c00052",
    ]
    attacks = study.attack_tasks(selected, config)
    assert len(attacks) == 30
    assert {task["family"] for task in attacks} == {
        "standard",
        "uniform_eot",
        "hardview",
    }
    assert {task["epsilon"] for task in attacks} == {8}
    assert len(study.ablation_tasks(selected, config)) == 150
    development = [f"d{index}" for index in range(2)]
    assert len(study.pilot_tasks(development, config)) == 38


def test_overnight_config_rejects_cohort_and_epsilon_drift(tmp_path):
    source = json.loads(
        (ROOT / "configs/csev_spatial/github_colab_overnight_v1.json").read_text()
    )
    changes = (
        ("attack_selection", "policy", "another_policy"),
        ("attack_selection", "tag", "another_tag"),
        ("attack_selection", "count", 11),
        ("reporting_scope", None, "confirmatory"),
        ("attack", "epsilons_255", [4, 8]),
        ("attack", "step_size_255", {"8": 1.0}),
    )
    for index, (section, field, replacement) in enumerate(changes):
        changed = json.loads(json.dumps(source))
        if field is None:
            changed[section] = replacement
        else:
            changed[section][field] = replacement
        path = tmp_path / f"overnight_drift_{index}.json"
        _write_json(path, changed)
        with pytest.raises(ValueError, match="drifted"):
            study.load_config(path)


def test_t4_profile_is_separate_reduced_resolution_and_strict(tmp_path, monkeypatch):
    path = ROOT / "configs/csev_spatial/github_colab_overnight_t4_v1.json"
    config = study.load_config(path)
    assert config["study_id"] == "receipt_spatial_github_overnight_t4_v1"
    assert config["reporting_scope"] == (
        "exploratory_overnight_t4_reduced_resolution"
    )
    assert config["runtime"]["gpu_policy"] == {
        "name_exact": "Tesla T4",
        "compute_capability": [7, 5],
        "minimum_memory_mib": 14500,
    }
    assert config["model"]["precision"] == "float16"
    assert config["model"]["max_pixels"] == 501760
    assert study.baseline_correct_policy(config) == {
        "mode": "minimum",
        "count": 10,
    }
    assert study.expected_counts(config)["evaluation_total"] == 225
    with pytest.raises(RuntimeError, match="below the frozen minimum"):
        study.select_attack_evaluation_ids(config, [f"r{index}" for index in range(9)])
    selected = study.select_attack_evaluation_ids(
        config, [f"r{index}" for index in range(17)]
    )
    assert len(selected) == len(set(selected)) == 10

    frozen, _, _ = _prepared_study(
        tmp_path,
        monkeypatch,
        config_name="configs/csev_spatial/github_colab_overnight_t4_v1.json",
    )
    standard = frozen.family_config("standard")
    assert standard["attack"]["epsilons_255"] == [8]
    for family in ("uniform_eot", "hardview"):
        projected = frozen.family_config(family)
        assert projected["model"]["precision"] == "float16"
        assert projected["model"]["max_pixels"] == 501760
        assert projected["attack"]["epsilons_255"] == [8]

    raw = json.loads(path.read_text())
    changes = (
        ("model", "precision", "bfloat16"),
        ("model", "max_pixels", 1003520),
        ("runtime", "gpu_policy", {"name_exact": "NVIDIA L4"}),
        ("source", "minimum_evaluation_clean_correct", 9),
    )
    for index, (section, field, replacement) in enumerate(changes):
        changed = json.loads(json.dumps(raw))
        changed[section][field] = replacement
        changed_path = tmp_path / f"t4_drift_{index}.json"
        _write_json(changed_path, changed)
        with pytest.raises(ValueError, match="drifted"):
            study.load_config(changed_path)


def test_gpu_runtime_accepts_t4_fp16_without_bf16():
    config = study.load_config(
        ROOT / "configs/csev_spatial/github_colab_overnight_t4_v1.json"
    )
    versions = config["runtime"]["versions"]

    class FakeCuda:
        def is_available(self):
            return True

        def is_bf16_supported(self):
            return False

        def get_device_name(self):
            return "Tesla T4"

        def get_device_capability(self):
            return (7, 5)

        def get_device_properties(self, index):
            assert index == 0
            return SimpleNamespace(total_memory=14912 * 2**20)

    fake_torch = SimpleNamespace(
        cuda=FakeCuda(), version=SimpleNamespace(cuda="12.4")
    )
    observed = study._require_gpu_runtime(
        config,
        torch_module=fake_torch,
        version_resolver=lambda package: versions[package],
        python_version="3.11.16",
    )
    assert observed["gpu"] == "Tesla T4"
    assert observed["compute_capability"] == [7, 5]
    assert observed["gpu_memory_mib"] == 14912


def test_overnight_projects_only_epsilon_eight_from_attack_references(
    tmp_path, monkeypatch
):
    frozen, _, _ = _prepared_study(
        tmp_path,
        monkeypatch,
        config_name="configs/csev_spatial/github_colab_overnight_v1.json",
    )
    for family in frozen.config["attack"]["families"]:
        projected = frozen.family_config(family)
        assert projected["attack"]["epsilons_255"] == [8]
        assert projected["attack"]["step_size_255"] == {"8": 2.0}
    reference = frozen.paths["uniform_eot_reference"]
    changed = json.loads(reference.read_text())
    changed["attack"]["step_size_255"]["8"] = 2.5
    _write_json(reference, changed)
    with pytest.raises(RuntimeError, match="step_size_255"):
        frozen.family_config("uniform_eot")


def test_prepare_and_preflight_use_only_github_sources(tmp_path, monkeypatch):
    repo, config_path, development, evaluation = _fixture_repo(tmp_path)
    work, out = tmp_path / "work", tmp_path / "out"
    commit = "a" * 40
    result = study.prepare_inputs(
        repo=repo,
        work=work,
        out=out,
        config_path=config_path,
        commit=commit,
    )
    assert result["receipts"] == 114
    manifest = study.read_json(out / "prepared/github_receipt_manifest.json")
    assert manifest["development_ids"] == development
    assert manifest["evaluation_ids"] == evaluation
    assert len(manifest["records"]) == 114
    assert manifest["records"][0]["clean_target"] == "1.00"
    assert manifest["records"][0]["attack_target"] == "10.00"
    assert manifest["records"][0]["source_filename"] == "r000.png"
    assert (work / manifest["records"][0]["prepared_relpath"]).is_file()

    monkeypatch.setattr(study, "git_commit", lambda *_args, **_kwargs: commit)
    frozen = study.Study(
        repo=repo,
        work=work,
        out=out,
        config_path=config_path,
    )
    report = frozen.preflight()
    assert report["status"] == "pass"
    assert report["expected_counts"]["evaluation_total"] == 2421


def test_prepare_annotations_allows_only_missing_annotation_and_writes_no_contract(
    tmp_path,
):
    repo, config_path, _, _ = _fixture_repo(tmp_path)
    annotation = repo / study.load_config(config_path)["source"]["annotations"]
    annotation.unlink()
    work, out = tmp_path / "annotation-work", tmp_path / "annotation-out"
    result = study.prepare_inputs(
        repo=repo,
        work=work,
        out=out,
        config_path=config_path,
        commit="d" * 40,
        annotation_only=True,
    )
    assert result["status"] == "annotation_inputs_prepared"
    assert result["scientific_contract_created"] is False
    assert not (out / "contract.json").exists()
    assert (out / "prepared/github_receipt_manifest.csv").is_file()
    with pytest.raises(FileNotFoundError, match="annotations"):
        study.prepare_inputs(
            repo=repo,
            work=tmp_path / "scientific-work",
            out=tmp_path / "scientific-out",
            config_path=config_path,
            commit="d" * 40,
        )


def test_prepare_rejects_reference_target_drift(tmp_path):
    repo, config_path, _, _ = _fixture_repo(tmp_path)
    plan_path = repo / "colab/receipts/inputs/plan.json"
    plan = json.loads(plan_path.read_text())
    plan["evaluation"][0]["clean_target"] = "999.00"
    _write_json(plan_path, plan)
    with pytest.raises(ValueError, match="clean target drift"):
        study.prepare_inputs(
            repo=repo,
            work=tmp_path / "work",
            out=tmp_path / "out",
            config_path=config_path,
            commit="b" * 40,
        )


def test_preflight_rejects_prepared_image_tampering(tmp_path, monkeypatch):
    repo, config_path, _, _ = _fixture_repo(tmp_path)
    work, out = tmp_path / "work", tmp_path / "out"
    commit = "c" * 40
    study.prepare_inputs(
        repo=repo,
        work=work,
        out=out,
        config_path=config_path,
        commit=commit,
    )
    manifest = study.read_json(out / "prepared/github_receipt_manifest.json")
    prepared = work / manifest["records"][0]["prepared_relpath"]
    prepared.write_bytes(b"changed")
    monkeypatch.setattr(study, "git_commit", lambda *_args, **_kwargs: commit)
    frozen = study.Study(
        repo=repo,
        work=work,
        out=out,
        config_path=config_path,
    )
    with pytest.raises(RuntimeError, match="prepared receipt changed"):
        frozen.preflight()


def test_atomic_immutable_write_rejects_drift(tmp_path):
    path = tmp_path / "contract.json"
    study.atomic_json(path, {"a": 1}, immutable=True)
    study.atomic_json(path, {"a": 1}, immutable=True)
    with pytest.raises(RuntimeError, match="immutable file differs"):
        study.atomic_json(path, {"a": 2}, immutable=True)


def test_baseline_gpu_workflow_resumes_and_enforces_44_of_45_gate(
    tmp_path, monkeypatch
):
    _install_fake_attack_modules(monkeypatch)
    frozen, _, _ = _prepared_study(tmp_path, monkeypatch)
    wrapper = _FakeBaselineWrapper()
    environment = {"gpu": "test", "cuda": "test", "versions": {}}
    first = study.run_baseline(
        frozen,
        split="development",
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        environment=environment,
    )
    assert first["status"] == "partial"
    final = study.run_baseline(
        frozen,
        split="evaluation",
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        environment=environment,
    )
    assert final["status"] == "complete"
    assert final["merge"]["evaluation_clean_correct"] == 44
    assert len(frozen.eligible_evaluation_ids()) == 44
    assert len(frozen.attack_cohort_ids()) == 44
    assert final["merge"]["attack_cohort_receipts"] == 44
    assert study.run_baseline(
        frozen,
        split="evaluation",
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        environment=environment,
    )["new_records"] == 0


def test_overnight_baseline_freezes_full_parity_then_ten_receipt_cohort(
    tmp_path, monkeypatch
):
    _install_fake_attack_modules(monkeypatch)
    frozen, _, _ = _prepared_study(
        tmp_path,
        monkeypatch,
        config_name="configs/csev_spatial/github_colab_overnight_v1.json",
    )
    assert frozen.attack_cohort_ids() is None
    wrapper = _FakeBaselineWrapper()
    environment = {"gpu": "test", "cuda": "test", "versions": {}}
    for split in ("development", "evaluation"):
        final = study.run_baseline(
            frozen,
            split=split,
            shard_id="all",
            wall_seconds=3600,
            wrapper=wrapper,
            environment=environment,
        )
    assert final["status"] == "complete"
    assert final["merge"]["evaluation_clean_correct"] == 44
    assert len(frozen.eligible_evaluation_ids()) == 44
    assert frozen.attack_cohort_ids() == [
        "collected_receipts/external_test/c00039",
        "collected_receipts/external_test/c00036",
        "collected_receipts/external_test/c00033",
        "collected_receipts/external_test/c00035",
        "collected_receipts/external_test/c00034",
        "collected_receipts/external_test/c00049",
        "collected_receipts/external_test/c00046",
        "collected_receipts/external_test/c00019",
        "collected_receipts/external_test/c00028",
        "collected_receipts/external_test/c00052",
    ]
    cohort = frozen.attack_cohort_manifest()
    assert cohort["population_count"] == 44
    assert cohort["selected_count"] == 10
    assert len(cohort["artifact_sha256"]) == 64
    status = frozen.status()
    assert status["baseline_eligible_evaluation_receipts"] == 44
    assert status["attack_cohort_receipts"] == 10
    assert status["phases"]["attacks"]["expected_records"] == 30
    assert status["phases"]["ablation"]["expected_records"] == 150
    cohort_path = frozen.out / "baseline/attack_cohort_ids.json"
    changed = json.loads(cohort_path.read_text())
    changed["record_ids"] = list(reversed(changed["record_ids"]))
    _write_json(cohort_path, changed)
    with pytest.raises(RuntimeError, match="digest"):
        frozen.attack_cohort_ids()

    # Recompute both hashes after a coherent mutation. Validation must still
    # reject an alternative ordering instead of trusting a self-consistent file.
    changed = json.loads(json.dumps(cohort))
    changed["record_ids"] = list(reversed(changed["record_ids"]))
    changed["record_ids_sha256"] = study.digest_json(changed["record_ids"])
    changed.pop("artifact_sha256")
    changed["artifact_sha256"] = study.digest_json(changed)
    _write_json(cohort_path, changed)
    with pytest.raises(RuntimeError, match="deterministic selection"):
        frozen.attack_cohort_ids()


def test_attack_result_validation_rejects_metric_and_trace_drift(
    tmp_path, monkeypatch
):
    frozen, _, evaluation = _prepared_study(tmp_path, monkeypatch)
    task = next(
        item
        for item in study.attack_tasks(evaluation[:44], frozen.config)
        if item["family"] == "standard"
    )
    source = study._manifest_rows(frozen)[task["record_id"]]
    shard = frozen.out / "attacks" / "shards" / f"shard_{task['shard']:02d}"
    image_path = shard / "images" / task["key"] / "page_000.png"
    image_path.parent.mkdir(parents=True)
    clean, _ = study._open_clean(frozen, task["record_id"])
    clean.save(image_path, format="PNG")
    result = {
        "completed_steps": 10,
        "selected_step": 10,
        "optimization_trace": [{"step": 10}],
        "initial_loss": 1.0,
        "final_loss": 0.5,
        "best_loss": 0.5,
        "mean_target_log_probability": -0.5,
        "gradient_norm_final": 1.0,
        "runtime_seconds": 1.0,
        "peak_gpu_memory_mb": 1.0,
        "lpips": 0.0,
        "ssim": 1.0,
        "linf_255": 0.0,
        "processor_max_abs_difference": 0.0,
        "processor_mean_abs_difference": 0.0,
        "processor_surrogate_mean_abs_difference": 0.0,
        "processor_gradient_method": "bpda_exact_official_forward",
        "raw_response": source["attack_target"],
        "prediction_normalized": source["attack_target"],
        "in_memory_success": True,
        "saved_image_success": True,
        "contract_hash": "a" * 64,
        "images": [
            {
                "page": 0,
                "path": str(image_path),
                "sha256": study.sha256_file(image_path),
                "width": source["width"],
                "height": source["height"],
                "linf_255": 0.0,
                "lpips": 0.0,
                "ssim": 1.0,
            }
        ],
    }
    study._validate_attack_result(
        frozen, task, result, output_shard=shard, source=source
    )
    changed = dict(result, linf_255=5.0)
    with pytest.raises(RuntimeError, match="frozen epsilon"):
        study._validate_attack_result(
            frozen, task, changed, output_shard=shard, source=source
        )
    changed = dict(result, optimization_trace=[{"step": 9}])
    with pytest.raises(RuntimeError, match="trace steps"):
        study._validate_attack_result(
            frozen, task, changed, output_shard=shard, source=source
        )


def test_gpu_workflow_pilot_attack_resume_merge_originals_and_primary_freeze(
    tmp_path, monkeypatch
):
    _install_fake_attack_modules(monkeypatch)
    import attacks.jpeg_eot
    import attacks.qwen

    frozen, _, _ = _prepared_study(tmp_path, monkeypatch)
    wrapper = _FakeBaselineWrapper()
    environment = {"gpu": "test", "cuda": "test", "versions": {}}
    for split in ("development", "evaluation"):
        study.run_baseline(
            frozen,
            split=split,
            shard_id="all",
            wall_seconds=3600,
            wrapper=wrapper,
            environment=environment,
        )
    monkeypatch.setattr(attacks.jpeg_eot, "attack", _fake_native_attack)
    monkeypatch.setattr(attacks.qwen, "attack", _fake_native_attack)

    def fake_observe(_study, _wrapper, image):
        index = image.getpixel((0, 0))[0]
        prediction = f"{(index + 1) * 10}.00"
        return {
            "full": prediction,
            "full_raw": prediction,
            "crop": prediction,
            "crop_raw": prediction,
            "wide": prediction,
            "wide_raw": prediction,
            "verified_recovery": prediction,
            "tight_box": [1, 1, 2, 2],
            "box": [0, 1, image.width, 3],
            "expanded_box": [0, 0, image.width, 4],
            "localization_raw": '{"box":[1,1,2,2]}',
            "vlm_calls": 4,
        }

    monkeypatch.setattr(study, "_observe_image", fake_observe)
    pilot = study.run_pilot(
        frozen,
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        metric=object(),
        environment=environment,
    )
    assert pilot["status"] == "complete"
    assert len(list((frozen.out / "pilot/shards").glob("shard_*/records/*.json"))) == 110
    assert not list((frozen.out / "pilot/source_attacks").glob("**/state.pt"))
    pilot_sources = list(
        (frozen.out / "pilot/source_attacks").glob("shards/shard_*/records/*.json")
    )
    assert len(pilot_sources) == 18
    assert all(
        study.read_json(path)["completed_checkpoint"]["policy"]
        == "delete_after_atomic_record_validation"
        for path in pilot_sources
    )

    failed_once = {"value": False, "checkpoint": None}

    def fail_first(*args, **kwargs):
        if not failed_once["value"]:
            failed_once["value"] = True
            checkpoint = Path(args[5]) / "checkpoints" / args[6] / "state.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(b"partial checkpoint must survive")
            failed_once["checkpoint"] = checkpoint
            raise RuntimeError("simulated preemption")
        return _fake_native_attack(*args, **kwargs)

    monkeypatch.setattr(attacks.qwen, "attack", fail_first)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        study.run_generate_attacks(
            frozen,
            family="standard",
            shard_id="all",
            wall_seconds=3600,
            wrapper=wrapper,
            metric=object(),
            environment=environment,
        )
    assert failed_once["checkpoint"].is_file()
    assert failed_once["checkpoint"].read_bytes() == b"partial checkpoint must survive"
    monkeypatch.setattr(attacks.qwen, "attack", _fake_native_attack)
    for family in frozen.config["attack"]["families"]:
        study.run_generate_attacks(
            frozen,
            family=family,
            shard_id="all",
            wall_seconds=3600,
            wrapper=wrapper,
            metric=object(),
            environment=environment,
        )
    assert not list((frozen.out / "attacks").glob("**/state.pt"))
    completed_attack_records = list(
        (frozen.out / "attacks").glob("shards/shard_*/records/*.json")
    )
    assert len(completed_attack_records) == 396
    first_checkpoint = study.read_json(completed_attack_records[0])[
        "completed_checkpoint"
    ]
    assert first_checkpoint["retained_after_completed_record"] is False
    assert first_checkpoint["size_bytes"] > 0
    assert len(first_checkpoint["sha256"]) == 64
    merged = study.merge_attacks(frozen)
    assert merged["records"] == 396
    assert merged["failure_attempts_preserved"] == 1
    assert merged["unresolved_failures"] == 0
    assert merged["completed_checkpoint_evidence_records"] == 396
    assert (
        merged["completed_checkpoint_policy"]
        == "delete_after_atomic_record_validation"
    )

    originals = study.run_evaluate_originals(
        frozen,
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        environment=environment,
    )
    assert originals["new_records"] == 396
    primary = study.freeze_primary(frozen)
    assert primary["case_count"] == 396
    assert primary["case_keys"] == sorted(primary["case_keys"])

    clean = study.run_evaluate_clean(
        frozen,
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        environment=environment,
    )
    assert clean["new_records"] == 45
    ablation = study.run_ablation(
        frozen,
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        environment=environment,
    )
    assert ablation["new_records"] == 1980
    assert len(list((frozen.out / "ablation/control_cache").glob("*.json"))) == 396

    merged_final = study.merge_spatial(frozen)
    assert merged_final["records"] == 2421
    assert merged_final["clean_records"] == 45
    assert merged_final["original_records"] == 396
    assert merged_final["ablation_records"] == 1980
    analysis = study.analyze_spatial(frozen)
    assert analysis["status"] == "complete"
    assert "duplicate_total_strata" in analysis["tables"]
    assert "primary_variant_target_rates" in analysis["tables"]
    assert "cbvr_localization" in analysis["tables"]
    assert len(analysis["artifacts"]) >= 3
    for name in (
        "primary_variant_target_rates.png",
        "outcomes_by_method_and_variant.png",
        "selected_receipt_example_standard.png",
        "selected_receipt_example_uniform_eot.png",
        "selected_receipt_example_hardview.png",
    ):
        assert (frozen.out / "analysis" / "figures" / name).is_file()


def test_overnight_gpu_workflow_uses_exact_reduced_grids(tmp_path, monkeypatch):
    _install_fake_attack_modules(monkeypatch)
    import attacks.jpeg_eot
    import attacks.qwen

    frozen, _, _ = _prepared_study(
        tmp_path,
        monkeypatch,
        config_name="configs/csev_spatial/github_colab_overnight_v1.json",
    )
    wrapper = _FakeBaselineWrapper()
    environment = {"gpu": "test", "cuda": "test", "versions": {}}
    for split in ("development", "evaluation"):
        study.run_baseline(
            frozen,
            split=split,
            shard_id="all",
            wall_seconds=3600,
            wrapper=wrapper,
            environment=environment,
        )
    monkeypatch.setattr(attacks.jpeg_eot, "attack", _fake_native_attack)
    monkeypatch.setattr(attacks.qwen, "attack", _fake_native_attack)

    def fake_observe(_study, _wrapper, image):
        index = image.getpixel((0, 0))[0]
        prediction = f"{(index + 1) * 10}.00"
        return {
            "full": prediction,
            "full_raw": prediction,
            "crop": prediction,
            "crop_raw": prediction,
            "wide": prediction,
            "wide_raw": prediction,
            "verified_recovery": prediction,
            "tight_box": [1, 1, 2, 2],
            "box": [0, 1, image.width, 3],
            "expanded_box": [0, 0, image.width, 4],
            "localization_raw": '{"box":[1,1,2,2]}',
            "vlm_calls": 4,
        }

    monkeypatch.setattr(study, "_observe_image", fake_observe)
    pilot = study.run_pilot(
        frozen,
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        metric=object(),
        environment=environment,
    )
    assert pilot["status"] == "complete"
    assert len(list((frozen.out / "pilot/shards").glob("shard_*/records/*.json"))) == 38
    assert len(
        list(
            (frozen.out / "pilot/source_attacks").glob(
                "shards/shard_*/records/*.json"
            )
        )
    ) == 6

    for family in frozen.config["attack"]["families"]:
        study.run_generate_attacks(
            frozen,
            family=family,
            shard_id="all",
            wall_seconds=3600,
            wrapper=wrapper,
            metric=object(),
            environment=environment,
        )
    attack_merge = study.merge_attacks(frozen)
    assert attack_merge["records"] == 30
    assert attack_merge["attack_cohort_sha256"] == frozen.attack_cohort_manifest()[
        "artifact_sha256"
    ]
    originals = study.run_evaluate_originals(
        frozen,
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        environment=environment,
    )
    assert originals["new_records"] == 30
    clean = study.run_evaluate_clean(
        frozen,
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        environment=environment,
    )
    assert clean["new_records"] == 45
    primary = study.freeze_primary(frozen)
    assert primary["case_count"] == 30
    assert primary["attack_cohort_sha256"] == attack_merge["attack_cohort_sha256"]
    ablation = study.run_ablation(
        frozen,
        shard_id="all",
        wall_seconds=3600,
        wrapper=wrapper,
        environment=environment,
    )
    assert ablation["new_records"] == 150
    assert len(list((frozen.out / "ablation/control_cache").glob("*.json"))) == 30
    merged = study.merge_spatial(frozen)
    assert merged["records"] == 225
    assert merged["clean_records"] == 45
    assert merged["original_records"] == 30
    assert merged["ablation_records"] == 150
    assert merged["attack_cohort_sha256"] == attack_merge["attack_cohort_sha256"]


def test_freeze_primary_uses_only_regenerated_original_target_successes(
    tmp_path, monkeypatch
):
    _install_fake_attack_modules(monkeypatch)
    frozen, _, _ = _prepared_study(tmp_path, monkeypatch)
    environment = {"gpu": "test", "cuda": "test", "versions": {}}
    for split in ("development", "evaluation"):
        study.run_baseline(
            frozen,
            split=split,
            shard_id="all",
            wall_seconds=3600,
            wrapper=_FakeBaselineWrapper(),
            environment=environment,
        )
    gpu = frozen.existing_gpu_contract()
    attack_cohort = frozen.attack_cohort_ids()
    assert attack_cohort is not None
    tasks = study.original_tasks(attack_cohort, frozen.config)
    targeted = []
    manifest_rows = study._manifest_rows(frozen)
    annotation_sha = study.sha256_file(
        frozen.repo / frozen.config["source"]["annotations"]
    )
    for index, task in enumerate(tasks):
        is_targeted = index % 3 == 0
        recovery_targeted = index % 11 == 0
        row = manifest_rows[task["record_id"]]
        if is_targeted:
            targeted.append(task["key"])
        record = {
            "schema_version": 1,
            "contract": gpu["contract_sha256"],
            **task,
            "variant": "original",
            "status": "complete",
            "error": None,
            "clean_target": row["clean_target"],
            "attack_target": row["attack_target"],
            "annotation_sha256": annotation_sha,
            "source_manifest_sha256": frozen.contract["manifest_json_sha256"],
            "source_attack_key": study.deterministic_key(
                "attacks", task["record_id"], task["family"], task["epsilon"]
            ),
            "source_attack_path": str(
                frozen.work / manifest_rows[task["record_id"]]["prepared_relpath"]
            ),
            "source_attack_sha256": manifest_rows[task["record_id"]][
                "prepared_sha256"
            ],
            "source_attack_linf_255": 0,
            "methods": {
                "none": {
                    "prediction": row["attack_target"] if is_targeted else "other",
                    "accepted": True,
                    "correct": False,
                    "targeted": is_targeted,
                },
                "verified_recovery": {
                    "prediction": row["attack_target"] if recovery_targeted else None,
                    "accepted": recovery_targeted,
                    "correct": False,
                    "targeted": recovery_targeted,
                },
            },
        }
        study.atomic_json(
            study._record_path(
                frozen.out, "originals", task["shard"], task["key"]
            ),
            record,
        )
    for shard in range(5):
        assert study._write_marker(
            frozen, "originals", shard, tasks, gpu["contract_sha256"]
        )
    primary = study.freeze_primary(frozen)
    assert primary["cases"] == len(targeted)
    assert primary["case_keys"] == sorted(targeted)
    assert primary["cohort_rule"].startswith("regenerated_original")


def test_cbvr_clears_qwen_rope_before_every_geometry_and_uses_tight_raw(
    tmp_path, monkeypatch
):
    _install_fake_attack_modules(monkeypatch)
    import attacks.qwen

    frozen, _, _ = _prepared_study(tmp_path, monkeypatch)
    calls = []
    cleared = []

    class Wrapper:
        max_new_tokens = 32
        model = object()
        processor = SimpleNamespace(
            image_processor=SimpleNamespace(patch_size=2)
        )
        last_input_info = {}

        def predict(self, pages, prompt):
            calls.append((pages[0].size, prompt, self.max_new_tokens))
            if "Locate the final" in prompt:
                self.last_input_info = {"image_grid_thw": [[1, 400, 200]]}
                return '{"box":[300,600,380,640]}'
            return "10.00"

    monkeypatch.setattr(attacks.qwen, "clear_rope", lambda model: cleared.append(model))
    image = Image.new("RGB", (400, 800), "white")
    result = study._observe_image(frozen, Wrapper(), image)
    assert result["verified_recovery"] == "10.00"
    assert result["tight_box"] == (300, 600, 380, 640)
    assert result["box"] == (0, 572, 400, 668)
    assert result["expanded_box"] == (0, 548, 400, 692)
    assert [value[2] for value in calls] == [32, 96, 32, 32]
    assert len(cleared) == 4
    row = {"clean_target": "1.00", "attack_target": "10.00"}
    recovered = study._result(
        result["verified_recovery"], row, result.get("crop_raw")
    )
    assert recovered["raw"] == result["crop_raw"]


def test_colab_setup_keeps_large_remote_transfers_out_of_browser_output():
    notebook_path = ROOT / "colab/receipts/3_github_spatial_ablation.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = {
        cell["id"]: "".join(cell.get("source", []))
        for cell in notebook["cells"]
    }

    assert "drive.mount('/content/drive')" in cells["drivemount"]
    assert "git" not in cells["drivemount"]
    assert "def quiet_checked" in cells["setupconstants"]
    assert "stdout=log, stderr=subprocess.STDOUT" in cells["setupconstants"]
    assert "poisoned-paperwork-{FROZEN_COMMIT[:12]}" in cells["setupconstants"]

    checkout = cells["clonepin"]
    assert "--quiet" in checkout
    assert "--no-tags" in checkout
    assert "sparse-checkout" in checkout
    assert "SPARSE_PATHS" in checkout
    assert "checked(['git'" not in checkout
    assert "quiet_checked" in checkout

    environment = cells["envsetup"]
    assert "runtime-install.log" in environment
    assert "quiet_checked" in environment
    assert "UV_VERSION = '0.13.10'" in environment
    assert "['uv', 'python', 'install', '--quiet', versions['python']]" in environment
    assert "checked([sys.executable" not in environment


def test_overnight_notebook_is_isolated_restart_safe_and_exactly_reduced():
    notebook_path = ROOT / "colab/receipts/4_github_spatial_overnight.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["metadata"]["colab"]["gpuType"] == "L4"
    cells = {
        cell["id"]: "".join(cell.get("source", []))
        for cell in notebook["cells"]
    }
    source = "\n".join(cells.values())

    assert "FROZEN_COMMIT = 'bd68603bb9ee1d42434fcc0a8a5bed180acd67ee'" in source
    assert "REPLACE_WITH_OVERNIGHT" not in source
    assert "configs/csev_spatial/github_colab_overnight_v1.json" in source
    assert "receipt_spatial_github_overnight_v1" in source
    assert "/content/drive/MyDrive/receipt-spatial-github-overnight-v1" in source
    assert "CACHE = Path('/content/receipt_spatial_local_cache')" in source
    assert "receipt-spatial-github-v1/scientific_runs" not in source
    assert "prepare-annotations" not in source
    assert "Tesseract" not in source
    assert "A100" not in source and "T4" not in source

    assert "gpu_probe['name'] == gpu_policy['name_exact']" in source
    assert "gpu_probe['capability'] == gpu_policy['compute_capability']" in source
    assert "60ca01c1b7a607c7b632597c5e68cec69b93416f7491dc3dcdedc7940eb54943" in source
    assert "spatial-overnight-evaluation-v1" in source
    assert "'baseline': 60" in source
    assert "'pilot': 38" in source
    assert "'attacks': 30" in source
    assert "'originals': 30" in source
    assert "'clean': 45" in source
    assert "'ablation': 150" in source
    assert "'final': 225" in source
    assert "baseline_summary['evaluation_clean_correct'] == 44" in source
    assert "cohort['selected_count'] == 10" in source
    assert "OVERNIGHT STUDY COMPLETE" in source

    driver = cells["overnightall"]
    assert "for shard in range(5)" in driver
    assert "if not baseline_summary_path.is_file()" in driver
    assert "if not pilot_summary_path.is_file()" in driver
    assert "while not phase_progress('clean', EXPECTED['clean'])" in driver
    assert "run_stage('merge')" in driver
    assert "run_stage('analyze')" in driver


def test_t4_notebook_is_isolated_fp16_and_memory_reduced():
    notebook_path = ROOT / "colab/receipts/5_github_spatial_overnight_t4.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["metadata"]["colab"]["gpuType"] == "T4"
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )
    assert "FROZEN_COMMIT = 'd89438991badfe9020e845cf656421f136a5dde2'" in source
    assert "REPLACE_WITH_T4" not in source
    assert "configs/csev_spatial/github_colab_overnight_t4_v1.json" in source
    assert "receipt_spatial_github_overnight_t4_v1" in source
    assert "/content/drive/MyDrive/receipt-spatial-github-overnight-t4-v1" in source
    assert "protocol['model']['precision'] == 'float16'" in source
    assert "protocol['model']['max_pixels'] == 501760" in source
    assert "Frozen T4 GPU gate passed" in source
    assert "baseline_summary['evaluation_clean_correct'] >= 10" in source
    assert "cohort['selected_count'] == 10" in source
    assert "'final': 225" in source
    assert "NVIDIA L4" not in source
    assert "receipt-spatial-github-overnight-v1/scientific_runs" not in source
