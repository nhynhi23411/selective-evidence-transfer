"""Run the B2B-Net smoke test / staged pipeline on a real GPU via Modal
(https://modal.com), still using synthetic data (no BindingDB/DepMap/TCGA
plugged in yet -- see README.md "Plugging in real data").

Purpose of this file specifically: prove the architecture that was only
verified on CPU in this dev environment also runs correctly on a real CUDA
GPU (dtype/device edge cases, torch.linalg.det on GPU, HF encoder .to(cuda),
etc.) -- not to produce a trained model.

Usage:
    modal run modal_app.py::smoke_test
    modal run modal_app.py::staged_pipeline
"""
from __future__ import annotations

import modal

app = modal.App("b2bnet-gpu-check")
hf_cache = modal.Volume.from_name("b2bnet-huggingface-cache", create_if_missing=True)
cv_results_volume = modal.Volume.from_name("b2bnet-cv-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "transformers>=4.46", "rdkit", "gseapy", "scikit-learn", "scipy",
        "numpy", "pandas", "PyYAML",
    )
    .add_local_dir(
        ".", remote_path="/root/b2bnet_code",
        # Exclude large real-data files not needed by run_comparison.py --
        # dtiam_benchmarks/ (236MB, GRAM-DTI downstream eval, unused here) and
        # tier1_binding_quadruplets.csv (110MB, superseded by tier1_training.csv,
        # the discretized-IC50 version the training scripts actually read).
        # Keeps the upload lean (~440MB instead of ~785MB) to avoid the mount
        # stalling out the client's heartbeat on a slow local connection.
        ignore=[
            "data_real/dtiam_benchmarks",
            "data_real/tier1_binding_quadruplets.csv",
            # LINCS signatures and the patient tables are not read by the
            # Tier-2 cohort runs; keeping them out holds the 80-drug mount
            # (tier2_cell_line_80drug.csv alone is 1.2GB) to something a
            # home connection can actually upload.
            # Rebuilt inside the container by scripts/build_tier2_80drug.py from
            # cell_expression_matrix.csv + DC_response.csv (~17MB together), so
            # the 1.2GB materialized table never crosses the wire.
            "data_real/tier2_cell_line_80drug.csv",
            # Stale 22-drug scaffold-CV payloads (43MB of results.json) are
            # outputs, never inputs. The 22-drug table and tier1_training.csv
            # stay in the mount: 39 other configs read the former, and the
            # remote evidence audit reads the latter as its BindingDB source.
            "checkpoints/pretrained_pair_scaffold_cv",
            "data_real/lincs_signatures",
            "data_real/tier3_patient.csv",
            "data_real/tier3_patient_tcga_only.csv",
            "data_real/tcga_patient_metadata.csv",
            "checkpoints/ablation_v3",
            "checkpoints/safe_residual_feasibility",
            "checkpoints/safe_residual_corrected",
            "checkpoints/repro_run1",
            "checkpoints/repro_run2",
            "checkpoints/phenomenon_corruption",
            "ADVISOR_PACKAGE_2026-08-20",
            "ADVISOR_PACKAGE_2026-08-21",
            "qa_advisor_docx",
        ],
    )
)

GPU_KIND = "T4"  # cheapest widely-available GPU on Modal; plenty for this shape-check.
# Real Tier-1 pretraining with the full HF checkpoints (MolFormer-XL, ESM-2)
# will want more VRAM -- bump to "A10G" or "A100" in configs/tier1.yaml's
# encoder_kind: hf path once real data is wired in.


@app.function(image=image, gpu=GPU_KIND, timeout=600)
def smoke_test() -> int:
    import subprocess

    import torch

    print(f"[modal] torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")

    result = subprocess.run(
        ["python", "tests/test_end_to_end_synthetic.py"],
        cwd="/root/b2bnet_code", capture_output=True, text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("smoke test failed on GPU -- see stderr above")
    return result.returncode


@app.function(image=image, gpu=GPU_KIND, timeout=1200)
def staged_pipeline() -> None:
    """Runs train_stage{1,2,3}.py back to back with --device cuda, on
    synthetic data, inside one container (checkpoints/ persists on the local
    container filesystem between the three subprocess calls within this one
    function invocation -- for real multi-day runs where each stage is its
    own Modal call, use a modal.Volume instead, see README note below).
    """
    import subprocess

    cwd = "/root/b2bnet_code"
    # Uses the *_smoke.yaml configs (tiny epoch counts, synthetic data,
    # already validated on CPU) -- this proves the GPU code path, it does
    # not train anything meaningful. Swap in configs/tier{1,2,3}.yaml (real
    # epoch counts) once real data is wired in via data.csv_path.
    steps = [
        ("train_stage1.py", "configs/tier1_smoke.yaml"),
        ("train_stage2.py", "configs/tier2_smoke.yaml"),
        ("train_stage3.py", "configs/tier3_smoke.yaml"),
    ]
    for script, cfg in steps:
        print(f"\n=== {script} (GPU, synthetic data) ===")
        result = subprocess.run(
            ["python", script, "--config", cfg, "--device", "cuda"],
            cwd=cwd, capture_output=True, text=True,
        )
        print(result.stdout)
        if result.returncode != 0:
            print(result.stderr)
            raise RuntimeError(f"{script} failed on GPU -- see stderr above")


@app.function(image=image, gpu="A10G", timeout=7200)
def real_comparison() -> None:
    """Runs run_comparison.py (Kieu 1/2/3) on the REAL data now wired into
    configs/comparison/*.yaml (data_real/tier1_training.csv, 58,967 rows;
    data_real/tier2_cell_line.csv, 13,282 rows; data_real/tier3_patient.csv,
    338 rows; real gene/protein pathway taxonomy). This is the actual
    experiment, not a plumbing check -- may take a while given the
    per-sample (not batch-parallel) graph processing in Tier 2/3.
    """
    import subprocess

    result = subprocess.run(
        ["python", "run_comparison.py"], cwd="/root/b2bnet_code", capture_output=True, text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("real_comparison failed -- see stderr above")


@app.function(image=image, gpu="A10G", timeout=7200)
def safe_residual_feasibility() -> dict:
    """Run the matched safe-residual go/no-go suite on five dev seeds.

    The returned payload contains all four result JSONs and analysis tables,
    allowing the local entrypoint to persist artifacts after the ephemeral
    Modal container exits without requiring a separate Modal Volume.
    """
    import json
    import subprocess
    from pathlib import Path

    import torch

    cwd = Path("/root/b2bnet_code")
    print(f"[modal] torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)
    commands = [
        [
            "python", "-u", "run_ablation_suite.py",
            "--suite", "configs/safe_residual_suite.yaml",
            "--device", "cuda", "--force",
        ],
        [
            "python", "-u", "analyze_ablation_suite.py",
            "--root", "checkpoints/safe_residual_feasibility",
        ],
    ]
    for command in commands:
        print("[modal]", " ".join(command), flush=True)
        subprocess.run(command, cwd=cwd, check=True)

    result_root = cwd / "checkpoints" / "safe_residual_feasibility"
    payload = {"results": {}, "analysis": {}}
    for name in ("no_binding", "observed", "evidence_pathway_shuffle", "evidence_zero"):
        path = result_root / name / "results.json"
        payload["results"][name] = json.loads(path.read_text(encoding="utf-8"))
    for name in ("summary.csv", "per_drug.csv", "gate_diagnostics.csv", "vs_observed.csv", "REPORT.md"):
        payload["analysis"][name] = (result_root / "analysis" / name).read_text(encoding="utf-8")
    return payload


@app.function(image=image, gpu="A10G", timeout=7200)
def safe_residual_corrected() -> dict:
    """Run the bias-free, capacity-matched evidence controls."""
    import json
    import subprocess
    from pathlib import Path

    import torch

    cwd = Path("/root/b2bnet_code")
    print(f"[modal] torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)
    commands = [
        ["python", "-u", "run_ablation_suite.py", "--suite",
         "configs/safe_residual_corrected_suite.yaml", "--device", "cuda", "--force"],
        ["python", "-u", "analyze_ablation_suite.py", "--root",
         "checkpoints/safe_residual_corrected", "--baseline", "evidence_zero"],
    ]
    for command in commands:
        print("[modal]", " ".join(command), flush=True)
        subprocess.run(command, cwd=cwd, check=True)

    result_root = cwd / "checkpoints" / "safe_residual_corrected"
    payload = {"results": {}, "analysis": {}}
    for name in ("observed", "evidence_pathway_shuffle", "evidence_zero"):
        path = result_root / name / "results.json"
        payload["results"][name] = json.loads(path.read_text(encoding="utf-8"))
    for name in ("summary.csv", "per_drug.csv", "gate_diagnostics.csv", "vs_observed.csv", "REPORT.md"):
        payload["analysis"][name] = (result_root / "analysis" / name).read_text(encoding="utf-8")
    return payload


@app.function(image=image, gpu="A10G", timeout=7200)
def gpu_reproducibility_gate() -> dict:
    """Run two independent full observed-evidence jobs and compare exactly."""
    import json
    import os
    import re
    import subprocess
    from pathlib import Path

    import torch

    cwd = Path("/root/b2bnet_code")
    print(f"[modal] torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)

    loss_trajectories = []
    for config in ("configs/repro_smoke_run1.yaml", "configs/repro_smoke_run2.yaml"):
        command = ["python", "-u", "run_ablation_suite.py", "--suite", config,
                   "--device", "cuda", "--force"]
        print("[modal]", " ".join(command), flush=True)
        process = subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
            env={**os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
        )
        losses = []
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            match = re.search(r"\[epoch (\d+)/(\d+)\] L_T2=([0-9.]+)", line)
            if match:
                losses.append(float(match.group(3)))
        if process.wait() != 0:
            raise RuntimeError(f"reproducibility run failed: {config}")
        loss_trajectories.append(losses)

    roots = [cwd / "checkpoints" / "repro_run1" / "observed",
             cwd / "checkpoints" / "repro_run2" / "observed"]
    checkpoints = [torch.load(root / "tier2.pt", map_location="cpu", weights_only=False)
                   for root in roots]
    results = [json.loads((root / "results.json").read_text(encoding="utf-8")) for root in roots]

    tensor_groups = [
        "core_state", "gse_state", "bridge_state", "evidence_gate_state",
        "fragment_embedder_state",
    ]
    mismatches = []
    for group in tensor_groups:
        left, right = checkpoints[0].get(group), checkpoints[1].get(group)
        if left is None or right is None:
            if left is not right:
                mismatches.append(group)
            continue
        for name, tensor in left.items():
            if name not in right or not torch.equal(tensor, right[name]):
                mismatches.append(f"{group}.{name}")
    for name in ("bridge_bias", "evidence_coverage"):
        left, right = checkpoints[0].get(name), checkpoints[1].get(name)
        if left is None or right is None:
            if left is not right:
                mismatches.append(name)
        elif not torch.equal(left, right):
            mismatches.append(name)

    metric_fields = ("aucs", "macro_aucs", "macro_auprs", "seeds")
    metrics_equal = all(results[0].get(field) == results[1].get(field) for field in metric_fields)
    predictions_equal = all(
        a.get("test_predictions") == b.get("test_predictions")
        for a, b in zip(results[0]["seed_metrics"], results[1]["seed_metrics"])
    )
    gates_equal = all(
        a.get("test_gate_values") == b.get("test_gate_values")
        for a, b in zip(results[0]["seed_metrics"], results[1]["seed_metrics"])
    )
    losses_equal = loss_trajectories[0] == loss_trajectories[1]
    passed = not mismatches and metrics_equal and predictions_equal and gates_equal and losses_equal
    comparison = {
        "passed": passed,
        "device": torch.cuda.get_device_name(0),
        "loss_trajectories": loss_trajectories,
        "losses_equal": losses_equal,
        "checkpoint_tensor_mismatch_count": len(mismatches),
        "checkpoint_tensor_mismatches": mismatches,
        "metrics_equal": metrics_equal,
        "predictions_equal": predictions_equal,
        "gate_values_equal": gates_equal,
        "run_macro_aucs": [result.get("aucs") for result in results],
        "run_macro_auprs": [result.get("auprs") for result in results],
    }
    print("[modal] reproducibility comparison", json.dumps(comparison, indent=2), flush=True)
    return {"comparison": comparison, "run1_results": results[0], "run2_results": results[1]}


@app.function(image=image, gpu="A10G", timeout=7200)
def phenomenon_corruption_batch(variants: list[str]) -> dict:
    """Run one balanced batch of the frozen five-seed corruption matrix."""
    import json
    import os
    import subprocess
    from pathlib import Path

    import torch

    cwd = Path("/root/b2bnet_code")
    print(f"[modal] batch={variants} torch={torch.__version__} "
          f"device={torch.cuda.get_device_name(0)}", flush=True)
    command = [
        "python", "-u", "run_ablation_suite.py",
        "--suite", "configs/phenomenon_corruption_suite.yaml",
        "--only", *variants,
        "--device", "cuda", "--force",
    ]
    subprocess.run(
        command, cwd=cwd, check=True,
        env={**os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    )
    root = cwd / "checkpoints" / "phenomenon_corruption"
    return {
        name: json.loads((root / name / "results.json").read_text(encoding="utf-8"))
        for name in variants
    }


@app.function(image=image, gpu="A10G", timeout=7200)
def fixed_checkpoint_inference_audit() -> dict:
    """Train observed Tier 2 once, then corrupt evidence only at Tier-3 inference."""
    import json
    import os
    import subprocess
    from pathlib import Path

    import torch

    cwd = Path("/root/b2bnet_code")
    env = {**os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    print(f"[modal] fixed-checkpoint audit device={torch.cuda.get_device_name(0)}", flush=True)
    commands = [
        ["python", "-u", "train_stage2.py", "--config",
         "configs/fixed_checkpoint_observed_tier2.yaml", "--device", "cuda"],
        ["python", "-u", "run_inference_corruption.py", "--config",
         "configs/fixed_checkpoint_audit_tier3.yaml", "--device", "cuda",
         "--output_dir", "checkpoints/fixed_checkpoint_audit"],
    ]
    for command in commands:
        print("[modal]", " ".join(command), flush=True)
        subprocess.run(command, cwd=cwd, check=True, env=env)
    root = cwd / "checkpoints" / "fixed_checkpoint_audit"
    # Discover completed condition artifacts directly. Importing the runner by
    # module name is brittle here because Modal invokes this function with
    # /root rather than /root/b2bnet_code on sys.path after the subprocess exits.
    names = sorted(path.parent.name for path in root.glob("*/results.json"))
    if not names:
        raise RuntimeError("fixed-checkpoint audit produced no result artifacts")
    return {
        name: json.loads((root / name / "results.json").read_text(encoding="utf-8"))
        for name in names
    }


@app.function(image=image, gpu="A10G", timeout=7200)
def fixed_checkpoint_no_binding() -> dict:
    """Matched no-binding Tier-2/3 baseline on seeds 40-44."""
    import json
    import os
    import subprocess
    from pathlib import Path

    import torch

    cwd = Path("/root/b2bnet_code")
    print(f"[modal] no-binding control device={torch.cuda.get_device_name(0)}", flush=True)
    subprocess.run(
        ["python", "-u", "run_ablation_suite.py", "--suite",
         "configs/fixed_checkpoint_no_binding_suite.yaml", "--only", "no_binding",
         "--device", "cuda", "--force"],
        cwd=cwd, check=True,
        env={**os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    )
    path = cwd / "checkpoints" / "fixed_checkpoint_audit" / "no_binding" / "results.json"
    return json.loads(path.read_text(encoding="utf-8"))


@app.function(image=image, gpu="A10G", timeout=7200)
def matched_collapse_batch(name: str) -> dict:
    """Run one deterministic capacity-matched condition and fingerprint Tier 2."""
    import hashlib
    import json
    import os
    import subprocess
    from pathlib import Path

    import torch

    cwd = Path("/root/b2bnet_code")
    command = [
        "python", "-u", "run_ablation_suite.py", "--suite",
        "configs/matched_collapse_suite.yaml", "--only", name,
        "--device", "cuda", "--force",
    ]
    print(f"[modal] matched condition={name} device={torch.cuda.get_device_name(0)}", flush=True)
    subprocess.run(
        command, cwd=cwd, check=True,
        env={**os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
    )
    root = cwd / "checkpoints" / "matched_collapse_audit" / name
    checkpoint = torch.load(root / "tier2.pt", map_location="cpu", weights_only=False)
    digest = hashlib.sha256()
    for group in (
        "core_state", "gse_state", "bridge_state", "evidence_gate_state",
        "fragment_embedder_state",
    ):
        state = checkpoint.get(group) or {}
        for tensor_name in sorted(state):
            tensor = state[tensor_name].detach().cpu().contiguous()
            digest.update(group.encode())
            digest.update(tensor_name.encode())
            digest.update(tensor.numpy().tobytes())
    for tensor_name in ("bridge_bias", "evidence_coverage"):
        tensor = checkpoint.get(tensor_name)
        if tensor is not None:
            digest.update(tensor_name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return {
        "name": name,
        "tier2_tensor_fingerprint": digest.hexdigest(),
        "results": json.loads((root / "results.json").read_text(encoding="utf-8")),
    }


@app.function(image=image, gpu="A10G", timeout=7200)
def frozen_latent_probe_batch(name: str) -> dict:
    """Rebuild one matched Tier-2 checkpoint and run frozen linear probes."""
    import json
    import os
    import subprocess
    from pathlib import Path

    import torch

    cwd = Path("/root/b2bnet_code")
    env = {**os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    print(f"[modal] latent-probe condition={name} device={torch.cuda.get_device_name(0)}", flush=True)
    subprocess.run([
        "python", "-u", "run_ablation_suite.py", "--suite",
        "configs/matched_collapse_suite.yaml", "--only", name,
        "--device", "cuda", "--force",
    ], cwd=cwd, check=True, env=env)
    checkpoint = cwd / "checkpoints" / "matched_collapse_audit" / name / "tier2.pt"
    subprocess.run([
        "python", "-u", "run_frozen_latent_probe.py",
        "--tier2_checkpoint", str(checkpoint), "--condition", name,
        "--output_dir", "checkpoints/frozen_latent_probe", "--device", "cuda",
    ], cwd=cwd, check=True, env=env)
    root = cwd / "checkpoints" / "frozen_latent_probe"
    return {
        probe: json.loads((root / f"{name}_{probe}" / "results.json").read_text(encoding="utf-8"))
        for probe in ("latent_mean_linear", "frozen_readout_linear", "dummy_prior")
    }


@app.function(image=image, gpu="A10G", timeout=7200)
def readout_ablation_batch(names: list[str]) -> dict:
    """Run one readout family's observed/zero/shuffle matched conditions."""
    import json
    import os
    import subprocess
    from pathlib import Path

    import torch

    cwd = Path("/root/b2bnet_code")
    print(f"[modal] readout batch={names} device={torch.cuda.get_device_name(0)}", flush=True)
    subprocess.run([
        "python", "-u", "run_ablation_suite.py", "--suite",
        "configs/readout_ablation_suite.yaml", "--only", *names,
        "--device", "cuda", "--force",
    ], cwd=cwd, check=True, env={
        **os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    })
    root = cwd / "checkpoints" / "readout_ablation"
    return {
        name: json.loads((root / name / "results.json").read_text(encoding="utf-8"))
        for name in names
    }


@app.function(image=image, gpu="A10G", timeout=7200)
def drug_conditioned_feasibility_batch(names: list[str]) -> dict:
    """Run matched drug-conditioned evidence controls on one GPU."""
    import json
    import os
    import subprocess
    from pathlib import Path

    import torch

    cwd = Path("/root/b2bnet_code")
    print(f"[modal] conditioned batch={names} device={torch.cuda.get_device_name(0)}", flush=True)
    subprocess.run([
        "python", "-u", "run_ablation_suite.py", "--suite",
        "configs/drug_conditioned_feasibility_suite.yaml", "--only", *names,
        "--device", "cuda", "--force",
    ], cwd=cwd, check=True, env={
        **os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    })
    root = cwd / "checkpoints" / "drug_conditioned_feasibility"
    return {
        name: json.loads((root / name / "results.json").read_text(encoding="utf-8"))
        for name in names
    }


@app.function(image=image, gpu="T4", timeout=1800)
def drug_conditioned_feasibility_smoke() -> dict:
    """One-epoch/one-seed end-to-end check for all conditioned controls."""
    import json
    import os
    import subprocess
    from pathlib import Path

    cwd = Path("/root/b2bnet_code")
    names = ["observed", "zero", "drug_shuffle", "pathway_shuffle"]
    subprocess.run([
        "python", "-u", "run_ablation_suite.py", "--suite",
        "configs/drug_conditioned_feasibility_suite.yaml", "--only", *names,
        "--device", "cuda", "--smoke", "--force",
    ], cwd=cwd, check=True, env={
        **os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    })
    root = cwd / "checkpoints" / "drug_conditioned_feasibility" / "smoke"
    return {
        name: json.loads((root / name / "results.json").read_text(encoding="utf-8"))
        for name in names
    }


@app.function(image=image, gpu="A10G", timeout=14400)
def tier2_conditioned_eval(condition: str, smoke: bool = False,
                           suite: str = "configs/drug_conditioned_tier2_eval_suite.yaml") -> dict:
    """Run one five-seed Tier-2 held-out condition (or a one-seed smoke)."""
    import json
    import os
    import subprocess
    from pathlib import Path

    cwd = Path("/root/b2bnet_code")
    command = [
        "python", "-u", "run_tier2_conditioned_suite.py",
        "--suite", suite, "--condition", condition, "--device", "cuda", "--force",
    ]
    if smoke:
        command.append("--smoke")
    subprocess.run(command, cwd=cwd, check=True, env={
        **os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    })
    suite_config = __import__("yaml").safe_load((cwd / suite).read_text(encoding="utf-8"))
    root = cwd / suite_config["output_dir"]
    if smoke:
        root = root / "smoke"
    return json.loads((root / condition / "results.json").read_text(encoding="utf-8"))


@app.function(
    # 32 GiB: the 84-drug table is 1.27GB on disk, and Tier2Dataset holds one
    # 1421-key dict per row, so loading 49,814 rows peaks near 7GB -- above the
    # 8GiB default. Measured locally, not guessed.
    image=image, gpu="A10G", timeout=14400, memory=32768,
    volumes={"/root/cv-results": cv_results_volume,
             "/root/.cache/huggingface": hf_cache},
)
def prepare_80drug(force: bool = False) -> dict:
    """Build the 80-drug cohort's inputs once, for all CV jobs to share.

    Three things cannot come from the local machine: the materialized response
    table is 1.2GB of repeated expression vectors (rebuilt here from ~17MB of
    inputs), and 33 of the 84 drugs need MolFormer-XL embeddings, whose remote
    code requires transformers>=4.46 while the local environment has 4.43.
    Results land in the cv-results volume so the 36 training jobs read them
    instead of each recomputing them.
    """
    import subprocess
    from pathlib import Path

    cwd = Path("/root/b2bnet_code")
    shared = Path("/root/cv-results/prepared_80drug")
    shared.mkdir(parents=True, exist_ok=True)

    table = cwd / "data_real/tier2_cell_line_80drug.csv"
    cache = cwd / "checkpoints/pretrained_embedding_cache_80drug/embeddings.pt"
    audit_dir = cwd / "checkpoints/drug_conditioned_evidence_audit_80drug"
    audit_json = audit_dir / "drug_conditioned_positive_evidence.json"
    evidence = cwd / "checkpoints/pretrained_pair_evidence_80drug/evidence.pt"

    if force or not table.exists():
        subprocess.run([
            "python", "-u", "scripts/build_tier2_80drug.py",
            "--scaleup", "paper_analysis/evidence_scaleup.csv",
            # 1605 nM is the effective-IC50 tertile the evidence audit uses;
            # with Tanimoto 0.9 it gives the 84-drug cohort the paper reports.
            "--ic50-nm", "1605",
        ], cwd=cwd, check=True)
    else:
        print(f"[prepare-80drug] reusing mounted table ({table.stat().st_size / 1e6:.0f} MB)",
              flush=True)

    if force or not cache.exists():
        subprocess.run([
            "python", "-u", "cache_pretrained_embeddings.py",
            "--response_csv", "data_real/tier2_cell_line_80drug.csv",
            "--output_dir", "checkpoints/pretrained_embedding_cache_80drug",
            "--device", "cuda",
        ], cwd=cwd, check=True)

    if force or not audit_json.exists():
        subprocess.run([
            "python", "-u", "audit_drug_conditioned_evidence.py",
            "--tier2_csv", "data_real/tier2_cell_line_80drug.csv",
            "--no_tier3",
            "--output_dir", "checkpoints/drug_conditioned_evidence_audit_80drug",
        ], cwd=cwd, check=True)

    if force or not evidence.exists():
        evidence.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "python", "-u", "precompute_pretrained_pair_evidence.py",
            "--cache", "checkpoints/pretrained_embedding_cache_80drug/embeddings.pt",
            "--audit", "checkpoints/drug_conditioned_evidence_audit_80drug/"
                       "drug_conditioned_positive_evidence.json",
            "--output", "checkpoints/pretrained_pair_evidence_80drug/evidence.pt",
            "--device", "cuda",
        ], cwd=cwd, check=True)

    sizes = {}
    for source in (table, cache, audit_json, evidence):
        target = shared / source.relative_to(cwd)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        sizes[str(source.relative_to(cwd))] = target.stat().st_size
    cv_results_volume.commit()
    for name, size in sizes.items():
        print(f"[prepare-80drug] {name}: {size / 1e6:.1f} MB", flush=True)
    return sizes


@app.function(
    # 32 GiB for the same reason as prepare_80drug; the 22-drug cohort fits in
    # the default, but this function now serves both.
    image=image, gpu="A10G", timeout=14400, memory=32768,
    volumes={"/root/cv-results": cv_results_volume},
)
def tier2_cv_repeats(
    method: str,
    fold: int,
    suite: str = "configs/pretrained_pair_cv_repeats.yaml",
    durable_namespace: str = "",
) -> dict:
    """Run one method/fold over three training seeds."""
    import json
    import os
    import subprocess
    from pathlib import Path

    cwd = Path("/root/b2bnet_code")
    # The 80-drug inputs (table, embedding cache, evidence tensors) are built
    # once by prepare_80drug and shared through the cv-results volume; see the
    # cv_repeats_80drug target. Link them in before training reads them.
    if "80drug" in suite:
        shared = Path("/root/cv-results/prepared_80drug")
        for rel in ("data_real/tier2_cell_line_80drug.csv",
                    "checkpoints/pretrained_embedding_cache_80drug/embeddings.pt",
                    "checkpoints/pretrained_pair_evidence_80drug/evidence.pt",
                    "checkpoints/drug_conditioned_evidence_audit_80drug/"
                    "drug_conditioned_positive_evidence.json"):
            source, target = shared / rel, cwd / rel
            if not source.exists():
                raise RuntimeError(
                    f"missing prepared input {rel}; run prepare_80drug first")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(source.read_bytes())
    subprocess.run([
        "python", "-u", "run_tier2_cv_repeats.py", "--suite", suite, "--method", method,
        "--fold", str(fold), "--device", "cuda", "--force",
    ], cwd=cwd, check=True, env={
        **os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    })
    suite_config = __import__("yaml").safe_load((cwd / suite).read_text(encoding="utf-8"))
    result_root = cwd / suite_config["output_dir"]
    path = result_root / method / f"fold_{fold}.results.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    durable = Path("/root/cv-results")
    if durable_namespace:
        durable = durable / durable_namespace
    durable = durable / method
    durable.mkdir(parents=True, exist_ok=True)
    (durable / f"fold_{fold}.results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    cv_results_volume.commit()
    print(f"[cv-repeats] committed durable result {method}/fold_{fold}.results.json", flush=True)
    return payload


@app.function(
    image=image, gpu="A10G", timeout=14400,
    volumes={"/root/cv-results": cv_results_volume},
)
def tier2_fixed_corruption(fold: int, method: str = "ood_abstention") -> dict:
    """Train three OOD-abstention seeds once, then corrupt evidence only at inference."""
    import json
    import os
    import subprocess
    from pathlib import Path

    cwd = Path("/root/b2bnet_code")
    environment = {**os.environ, "PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    subprocess.run([
        "python", "-u", "run_tier2_cv_repeats.py", "--method", method,
        "--fold", str(fold), "--device", "cuda", "--force",
    ], cwd=cwd, check=True, env=environment)
    runs = []
    for seed in range(50, 53):
        checkpoint = (cwd / "checkpoints" / "pretrained_pair_cv_repeats" /
                      method / f"fold_{fold}" / f"seed_{seed}" / "tier2.pt")
        output = (cwd / "checkpoints" / "pretrained_pair_fixed_corruption" /
                  method / f"fold_{fold}_seed_{seed}.json")
        subprocess.run([
            "python", "-u", "evaluate_stage2_fixed_corruption.py",
            "--checkpoint", str(checkpoint), "--output", str(output),
            "--device", "cuda", "--seed", str(20260822 + seed),
        ], cwd=cwd, check=True, env=environment)
        runs.append({"seed": seed, "result": json.loads(output.read_text(encoding="utf-8"))})
    payload = {"fold": fold, "method": method,
               "protocol": "fixed_checkpoint_inference_only_corruption", "runs": runs}
    durable = Path("/root/cv-results") / f"fixed_corruption_{method}"
    durable.mkdir(parents=True, exist_ok=True)
    path = durable / f"fold_{fold}.results.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    cv_results_volume.commit()
    print(f"[fixed-corruption] committed {path}", flush=True)
    return payload


@app.function(
    image=image, gpu="A10G", timeout=14400,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def pretrained_embedding_cache(feasibility: bool = True) -> dict:
    """Cache frozen MolFormer/ESM-2 embeddings; small mode validates runtime."""
    import json
    import subprocess
    from pathlib import Path

    cwd = Path("/root/b2bnet_code")
    output = cwd / "checkpoints" / (
        "pretrained_embedding_cache_smoke" if feasibility else "pretrained_embedding_cache"
    )
    command = [
        "python", "-u", "cache_pretrained_embeddings.py",
        "--output_dir", str(output), "--device", "cuda",
    ]
    if feasibility:
        command += ["--max_drugs", "32", "--max_proteins", "8",
                    "--drug_batch_size", "16", "--protein_batch_size", "2"]
    subprocess.run(command, cwd=cwd, check=True)
    hf_cache.commit()
    return {
        "manifest": json.loads((output / "manifest.json").read_text(encoding="utf-8")),
        "embeddings": (output / "embeddings.pt").read_bytes(),
    }


@app.function(image=image, gpu="A10G", timeout=7200)
def pretrained_pair_encoder(feasibility: bool = True) -> dict:
    """Train/evaluate IC50 pair latent with scaffold-disjoint splits."""
    import json
    import subprocess
    from pathlib import Path

    cwd = Path("/root/b2bnet_code")
    output = cwd / "checkpoints" / (
        "pretrained_pair_encoder_smoke" if feasibility else "pretrained_pair_encoder"
    )
    command = [
        "python", "-u", "train_pretrained_pair_encoder.py",
        "--cache", "checkpoints/pretrained_embedding_cache/embeddings.pt",
        "--output_dir", str(output), "--device", "cuda",
    ]
    if feasibility:
        command += ["--smoke", "--epochs", "2"]
    subprocess.run(command, cwd=cwd, check=True)
    return {
        "results": json.loads((output / "results.json").read_text(encoding="utf-8")),
        "checkpoint": (output / "pair_encoder.pt").read_bytes(),
    }


@app.function(image=image, timeout=1800, cpu=4.0, memory=8192)
def drug_conditioned_evidence_audit() -> dict:
    """Canonical/scaffold/similarity audit for drug-conditioned evidence feasibility."""
    import subprocess
    from pathlib import Path

    cwd = Path("/root/b2bnet_code")
    subprocess.run([
        "python", "-u", "audit_drug_conditioned_evidence.py",
        "--output_dir", "checkpoints/drug_conditioned_evidence_audit",
    ], cwd=cwd, check=True)
    root = cwd / "checkpoints" / "drug_conditioned_evidence_audit"
    names = (
        "drug_coverage.csv", "threshold_coverage.csv", "nearest_neighbors.csv",
        "drug_pathway_evidence_feasibility.csv",
        "drug_conditioned_positive_evidence.json", "REPORT.md",
    )
    return {name: (root / name).read_text(encoding="utf-8") for name in names}


@app.local_entrypoint()
def main(target: str = "smoke_test"):
    if target == "smoke_test":
        smoke_test.remote()
    elif target == "staged_pipeline":
        staged_pipeline.remote()
    elif target == "real_comparison":
        real_comparison.remote()
    elif target == "safe_residual_feasibility":
        import json
        from pathlib import Path

        payload = safe_residual_feasibility.remote()
        out = Path("checkpoints/safe_residual_feasibility/modal_return")
        out.mkdir(parents=True, exist_ok=True)
        (out / "payload.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        for name, data in payload["results"].items():
            (out / f"{name}_results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        for name, contents in payload["analysis"].items():
            (out / name).write_text(contents, encoding="utf-8")
        print(f"[modal] downloaded feasibility artifacts to {out.resolve()}")
    elif target == "safe_residual_corrected":
        import json
        from pathlib import Path

        payload = safe_residual_corrected.remote()
        out = Path("checkpoints/safe_residual_corrected/modal_return")
        out.mkdir(parents=True, exist_ok=True)
        (out / "payload.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        for name, data in payload["results"].items():
            (out / f"{name}_results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        for name, contents in payload["analysis"].items():
            (out / name).write_text(contents, encoding="utf-8")
        print(f"[modal] downloaded corrected feasibility artifacts to {out.resolve()}")
    elif target == "gpu_reproducibility_gate":
        import json
        from pathlib import Path

        payload = gpu_reproducibility_gate.remote()
        out = Path("checkpoints/gpu_reproducibility_gate")
        out.mkdir(parents=True, exist_ok=True)
        (out / "comparison.json").write_text(
            json.dumps(payload["comparison"], indent=2), encoding="utf-8"
        )
        (out / "run1_results.json").write_text(
            json.dumps(payload["run1_results"], indent=2), encoding="utf-8"
        )
        (out / "run2_results.json").write_text(
            json.dumps(payload["run2_results"], indent=2), encoding="utf-8"
        )
        print(f"[modal] downloaded GPU reproducibility artifacts to {out.resolve()}")
    elif target == "phenomenon_corruption":
        import json
        import subprocess
        from pathlib import Path

        batches = [
            ["observed", "noise_025", "noise_050", "noise_075", "noise_100"],
            ["shuffle_025", "shuffle_050", "shuffle_075", "shuffle_100", "coverage_ones_050"],
            ["removal_025", "removal_050", "removal_075", "removal_100", "coverage_ones_100"],
        ]
        calls = [phenomenon_corruption_batch.spawn(batch) for batch in batches]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/phenomenon_corruption")
        for payload in payloads:
            for name, data in payload.items():
                out = root / name
                out.mkdir(parents=True, exist_ok=True)
                (out / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        subprocess.run([
            "python", "-u", "analyze_ablation_suite.py", "--root", str(root),
            "--baseline", "observed",
        ], check=True)
        print(f"[modal] downloaded and analyzed corruption artifacts at {root.resolve()}")
    elif target == "fixed_checkpoint_audit":
        import json
        import subprocess
        from pathlib import Path

        audit_call = fixed_checkpoint_inference_audit.spawn()
        no_binding_call = fixed_checkpoint_no_binding.spawn()
        payload = audit_call.get()
        payload["no_binding"] = no_binding_call.get()
        root = Path("checkpoints/fixed_checkpoint_audit")
        for name, data in payload.items():
            out = root / name
            out.mkdir(parents=True, exist_ok=True)
            (out / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        subprocess.run([
            "python", "-u", "analyze_ablation_suite.py", "--root", str(root),
            "--baseline", "observed",
        ], check=True)
        print(f"[modal] downloaded and analyzed fixed-checkpoint artifacts at {root.resolve()}")
    elif target == "matched_collapse_audit":
        import json
        import subprocess
        from pathlib import Path

        names = ["observed", "observed_repeat", "evidence_zero", "pathway_shuffle"]
        calls = [matched_collapse_batch.spawn(name) for name in names]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/matched_collapse_audit")
        fingerprints = {}
        for payload in payloads:
            name = payload["name"]
            fingerprints[name] = payload["tier2_tensor_fingerprint"]
            out = root / name
            out.mkdir(parents=True, exist_ok=True)
            (out / "results.json").write_text(
                json.dumps(payload["results"], indent=2), encoding="utf-8"
            )
        observed_results = next(p["results"] for p in payloads if p["name"] == "observed")
        repeat_results = next(p["results"] for p in payloads if p["name"] == "observed_repeat")
        results_equal = all(
            observed_results.get(field) == repeat_results.get(field)
            for field in ("seeds", "aucs", "auprs", "seed_metrics")
        )
        reproducible = (
            fingerprints["observed"] == fingerprints["observed_repeat"]
            and results_equal
        )
        (root / "reproducibility.json").write_text(json.dumps({
            "passed": reproducible, "tier2_tensor_fingerprints": fingerprints,
            "observed_results_exactly_equal": results_equal,
        }, indent=2), encoding="utf-8")
        subprocess.run([
            "python", "-u", "analyze_ablation_suite.py", "--root", str(root),
            "--baseline", "evidence_zero",
        ], check=True)
        print(f"[modal] downloaded matched-collapse artifacts at {root.resolve()}")
    elif target == "frozen_latent_probe":
        import json
        import subprocess
        from pathlib import Path

        names = ["observed", "evidence_zero", "pathway_shuffle"]
        calls = [frozen_latent_probe_batch.spawn(name) for name in names]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/frozen_latent_probe")
        for condition, payload in zip(names, payloads):
            for probe, data in payload.items():
                out = root / f"{condition}_{probe}"
                out.mkdir(parents=True, exist_ok=True)
                (out / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        subprocess.run([
            "python", "-u", "analyze_ablation_suite.py", "--root", str(root),
            "--baseline", "evidence_zero_dummy_prior",
        ], check=True)
        print(f"[modal] downloaded frozen-latent probe artifacts at {root.resolve()}")
    elif target == "readout_ablation":
        import json
        import subprocess
        from pathlib import Path

        batches = [
            ["adaptive_observed", "adaptive_zero", "adaptive_shuffle"],
            ["mean_observed", "mean_zero", "mean_shuffle"],
            ["concat_observed", "concat_zero", "concat_shuffle"],
        ]
        calls = [readout_ablation_batch.spawn(names) for names in batches]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/readout_ablation")
        for payload in payloads:
            for name, data in payload.items():
                out = root / name
                out.mkdir(parents=True, exist_ok=True)
                (out / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        subprocess.run([
            "python", "-u", "analyze_ablation_suite.py", "--root", str(root),
            "--baseline", "adaptive_zero",
        ], check=True)
        print(f"[modal] downloaded readout-ablation artifacts at {root.resolve()}")
    elif target == "drug_conditioned_evidence_audit":
        from pathlib import Path

        payload = drug_conditioned_evidence_audit.remote()
        root = Path("checkpoints/drug_conditioned_evidence_audit")
        root.mkdir(parents=True, exist_ok=True)
        for name, contents in payload.items():
            (root / name).write_text(contents, encoding="utf-8")
        print(f"[modal] downloaded drug-conditioned evidence audit at {root.resolve()}")
    elif target == "drug_conditioned_feasibility":
        import json
        from pathlib import Path

        batches = [["observed", "zero"], ["drug_shuffle", "pathway_shuffle"]]
        calls = [drug_conditioned_feasibility_batch.spawn(names) for names in batches]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/drug_conditioned_feasibility")
        for payload in payloads:
            for name, data in payload.items():
                out = root / name
                out.mkdir(parents=True, exist_ok=True)
                (out / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"[modal] downloaded drug-conditioned feasibility results at {root.resolve()}")
    elif target == "drug_conditioned_feasibility_smoke":
        import json
        from pathlib import Path

        payload = drug_conditioned_feasibility_smoke.remote()
        root = Path("checkpoints/drug_conditioned_feasibility/smoke")
        for name, data in payload.items():
            out = root / name
            out.mkdir(parents=True, exist_ok=True)
            (out / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"[modal] downloaded conditioned smoke results at {root.resolve()}")
    elif target == "adaptive_zero_cv_remaining":
        import json
        from pathlib import Path

        method = "adaptive_zero"
        folds = [1, 2, 3]
        calls = [tier2_cv_repeats.spawn(method, fold) for fold in folds]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/pretrained_pair_cv_repeats") / method
        root.mkdir(parents=True, exist_ok=True)
        for fold, payload in zip(folds, payloads):
            (root / f"fold_{fold}.results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
        print(f"[modal] downloaded adaptive-zero folds 1-3 at {root.resolve()}")
    elif target == "pretrained_pair_cv_repeats":
        import json
        from pathlib import Path

        methods = ["zero", "unnormalized", "ood_abstention"]
        jobs = [(method, fold) for method in methods for fold in range(4)]
        calls = [tier2_cv_repeats.spawn(method, fold) for method, fold in jobs]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/pretrained_pair_cv_repeats")
        combined = {method: [] for method in methods}
        for (method, fold), payload in zip(jobs, payloads):
            out = root / method
            out.mkdir(parents=True, exist_ok=True)
            (out / f"fold_{fold}.results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            combined[method].extend(payload["runs"])
        for method in methods:
            (root / method / "results.json").write_text(json.dumps({
                "method": method, "runs": combined[method],
            }, indent=2), encoding="utf-8")
        print(f"[modal] downloaded repeated CV results at {root.resolve()}")
    elif target.startswith("cv_repeats_80drug_batch"):
        # Budget-sized slice of the 80-drug grid. One job (one method, one
        # fold, three seeds) is ~2 A10G-hours, about $2.20, so eight jobs --
        # two methods over four folds -- fit a $30 account with headroom.
        # Usage: --target cv_repeats_80drug_batch1 .. batch5
        import json
        from pathlib import Path

        batches = {
            "1": ["zero", "unnormalized"],
            "2": ["adaptive_zero", "ood_abstention"],
            "3": ["static", "concat"],
            "4": ["attention", "provenance"],
            "5": ["selectivenet"],
        }
        key = target.replace("cv_repeats_80drug_batch", "") or "1"
        if key not in batches:
            raise SystemExit(f"unknown batch {key!r}; pick one of {sorted(batches)}")
        methods = batches[key]
        suite = "configs/pretrained_pair_cv_repeats_80drug.yaml"
        jobs = [(method, fold) for method in methods for fold in range(4)]
        print(f"[modal] batch {key}: {methods} -> {len(jobs)} jobs "
              f"(~{len(jobs) * 2.0:.0f} A10G-hours, ~${len(jobs) * 2.2:.0f})")
        print("[modal] preparing inputs (reuses mounted artifacts when present)")
        prepared = prepare_80drug.remote()
        for name, size in prepared.items():
            print(f"[modal]   {name}: {size / 1e6:.1f} MB")
        calls = [tier2_cv_repeats.spawn(method, fold, suite, "cv_repeats_80drug")
                 for method, fold in jobs]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/pretrained_pair_cv_repeats_80drug")
        for (method, fold), payload in zip(jobs, payloads):
            out = root / method
            out.mkdir(parents=True, exist_ok=True)
            (out / f"fold_{fold}.results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
        for method in methods:
            runs = []
            for fold in range(4):
                path = root / method / f"fold_{fold}.results.json"
                if path.exists():
                    runs.extend(json.loads(path.read_text(encoding="utf-8"))["runs"])
            (root / method / "results.json").write_text(json.dumps({
                "method": method, "runs": runs,
            }, indent=2), encoding="utf-8")
        print(f"[modal] batch {key} done -> {root.resolve()}")
    elif target == "cv_repeats_80drug":
        # The 80-drug audit: same repeated-CV protocol as the 22-drug cohort,
        # run on data_real/tier2_cell_line_80drug.csv (47,599 response rows,
        # 80 drugs that have pathway evidence at ic50<=1000nM / Tanimoto 0.9).
        # Answers the reviewer complaint that the support rule's behaviour is
        # an artifact of the reduced cohort.
        import json
        from pathlib import Path

        suite = "configs/pretrained_pair_cv_repeats_80drug.yaml"
        methods = ["zero", "adaptive_zero", "unnormalized", "ood_abstention",
                   "static", "concat", "attention", "provenance", "selectivenet"]
        jobs = [(method, fold) for method in methods for fold in range(4)]
        # One container builds the cohort, embedding cache and evidence
        # tensors; the training jobs then read them from the shared volume.
        print("[modal] preparing 80-drug inputs (one container, ~1 GPU-hour)")
        prepared = prepare_80drug.remote()
        for name, size in prepared.items():
            print(f"[modal]   {name}: {size / 1e6:.1f} MB")
        print(f"[modal] launching {len(jobs)} jobs ({len(methods)} methods x 4 folds), "
              f"3 seeds each, on the 80-drug cohort")
        calls = [tier2_cv_repeats.spawn(method, fold, suite, "cv_repeats_80drug")
                 for method, fold in jobs]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/pretrained_pair_cv_repeats_80drug")
        combined = {method: [] for method in methods}
        for (method, fold), payload in zip(jobs, payloads):
            out = root / method
            out.mkdir(parents=True, exist_ok=True)
            (out / f"fold_{fold}.results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            combined[method].extend(payload["runs"])
        for method in methods:
            (root / method / "results.json").write_text(json.dumps({
                "method": method, "runs": combined[method],
            }, indent=2), encoding="utf-8")
        print(f"[modal] downloaded 80-drug CV results at {root.resolve()}")
    elif target == "pretrained_pair_cv_repeats_provenance_unified":
        # Held-out-drug CV for the density-unified provenance mechanism
        # (PROVENANCE_CONFIDENCE_REPORT_2026-08-24.md's third variant: the
        # OOD-abstention threshold itself uses confidence-weighted density,
        # not just a post-hoc soft multiplier). 4 folds x 3 seeds.
        import json
        from pathlib import Path

        method = "provenance_unified"
        jobs = [(method, fold) for fold in range(4)]
        suite = "configs/pretrained_pair_cv_repeats.yaml"
        payloads = [
            call.get() for call in
            [tier2_cv_repeats.spawn(method, fold, suite, "cv_repeats_provenance_unified")
             for method, fold in jobs]
        ]
        root = Path("checkpoints/pretrained_pair_cv_repeats") / method
        root.mkdir(parents=True, exist_ok=True)
        combined = []
        for (m, fold), payload in zip(jobs, payloads):
            (root / f"fold_{fold}.results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            combined.extend(payload["runs"])
        (root / "results.json").write_text(json.dumps({
            "method": method, "runs": combined,
        }, indent=2), encoding="utf-8")
        print(f"[modal] downloaded provenance_unified CV results at {root.resolve()}")
    elif target == "pretrained_pair_cv_repeats_selectivenet":
        # Held-out-drug CV for the SelectiveNet-style (Geifman & El-Yaniv,
        # 2019) coverage-constrained evidence gate -- a training-time loss
        # term only, no new module. 4 folds x 3 seeds.
        import json
        from pathlib import Path

        method = "selectivenet"
        jobs = [(method, fold) for fold in range(4)]
        suite = "configs/pretrained_pair_cv_repeats.yaml"
        payloads = [
            call.get() for call in
            [tier2_cv_repeats.spawn(method, fold, suite, "cv_repeats_selectivenet")
             for method, fold in jobs]
        ]
        root = Path("checkpoints/pretrained_pair_cv_repeats") / method
        root.mkdir(parents=True, exist_ok=True)
        combined = []
        for (m, fold), payload in zip(jobs, payloads):
            (root / f"fold_{fold}.results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            combined.extend(payload["runs"])
        (root / "results.json").write_text(json.dumps({
            "method": method, "runs": combined,
        }, indent=2), encoding="utf-8")
        print(f"[modal] downloaded selectivenet CV results at {root.resolve()}")
    elif target == "pretrained_pair_scaffold_cv":
        import json
        import subprocess
        from pathlib import Path

        methods = ["zero", "ood_abstention"]
        jobs = [(method, fold) for method in methods for fold in range(4)]
        suite = "configs/pretrained_pair_scaffold_cv.yaml"
        # Four concurrent A10Gs avoids scheduler thrashing/preemption observed
        # when all eight method/fold jobs were submitted at once.
        payloads = []
        for batch_start in range(0, len(jobs), 4):
            batch = jobs[batch_start:batch_start + 4]
            calls = [
                tier2_cv_repeats.spawn(method, fold, suite, "scaffold_cv")
                for method, fold in batch
            ]
            payloads.extend(call.get() for call in calls)
        root = Path("checkpoints/pretrained_pair_scaffold_cv/results")
        combined = {method: [] for method in methods}
        for (method, fold), payload in zip(jobs, payloads):
            out = root / method
            out.mkdir(parents=True, exist_ok=True)
            (out / f"fold_{fold}.results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            combined[method].extend(payload["runs"])
        for method in methods:
            (root / method / "results.json").write_text(json.dumps({
                "method": method, "protocol": "scaffold_group_cv",
                "runs": combined[method],
            }, indent=2), encoding="utf-8")
        subprocess.run([
            "python", "-u", "analyze_cv_repeats.py",
            "--root", str(root), "--methods", "zero", "ood_abstention",
            "--title", "Scaffold-disjoint fusion benchmark (4 folds x 3 training seeds)",
            "--protocol-note", (
                "All 22 Tier-2 drugs occur in exactly one Bemis-Murcko "
                "scaffold-disjoint test fold; each fold contains two of the "
                "eight evidence-supported drugs."
            ),
        ], check=True)
        print(f"[modal] downloaded and analyzed scaffold CV results at {root.resolve()}")
    elif target == "pretrained_pair_scaffold_cv_extra":
        # Extends the scaffold-disjoint benchmark (originally scoped to only
        # zero vs ood_abstention per FEASIBILITY_REPORT.md's "first GPU
        # decision experiment") with the same static/concat/attention/
        # unnormalized-gate suite already run under held-out-drug CV, per the
        # advisor's request to compare all fusion methods under every shift
        # protocol, not just held-out-drug. Writes into new method
        # subdirectories; never touches the existing zero/ood_abstention/
        # isolated_residual results.
        import json
        from pathlib import Path

        methods = ["unnormalized", "static", "concat", "attention"]
        jobs = [(method, fold) for method in methods for fold in range(4)]
        suite = "configs/pretrained_pair_scaffold_cv.yaml"
        payloads = []
        for batch_start in range(0, len(jobs), 4):
            batch = jobs[batch_start:batch_start + 4]
            calls = [
                tier2_cv_repeats.spawn(method, fold, suite, "scaffold_cv_extra")
                for method, fold in batch
            ]
            payloads.extend(call.get() for call in calls)
        root = Path("checkpoints/pretrained_pair_scaffold_cv/results")
        combined = {method: [] for method in methods}
        for (method, fold), payload in zip(jobs, payloads):
            out = root / method
            out.mkdir(parents=True, exist_ok=True)
            (out / f"fold_{fold}.results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            combined[method].extend(payload["runs"])
        for method in methods:
            (root / method / "results.json").write_text(json.dumps({
                "method": method, "protocol": "scaffold_group_cv",
                "runs": combined[method],
            }, indent=2), encoding="utf-8")
        print(f"[modal] downloaded scaffold CV extra-methods results at {root.resolve()}")
    elif target == "ijcai_threshold_controls":
        # IJCAI revision: alternative fixed thresholds and random rejection, both protocols.
        import json
        from pathlib import Path

        methods = ["ctrl_fixed3", "ctrl_fixed5", "ctrl_fixed7", "ctrl_random50"]
        for suite, ns, root in [
            ("configs/pretrained_pair_scaffold_cv.yaml", "scaffold_cv_ctrl",
             Path("checkpoints/pretrained_pair_scaffold_cv/results")),
            ("configs/pretrained_pair_cv_repeats.yaml", "heldout_ctrl",
             Path("checkpoints/pretrained_pair_cv_repeats")),
        ]:
            jobs = [(method, fold) for method in methods for fold in range(4)]
            payloads = []
            for batch_start in range(0, len(jobs), 4):
                batch = jobs[batch_start:batch_start + 4]
                calls = [tier2_cv_repeats.spawn(method, fold, suite, ns) for method, fold in batch]
                payloads.extend(call.get() for call in calls)
            for (method, fold), payload in zip(jobs, payloads):
                out = root / method
                out.mkdir(parents=True, exist_ok=True)
                (out / f"fold_{fold}.results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[modal] saved controls under {root.resolve()}")
    elif target == "pretrained_pair_scaffold_cv_provenance":
        # Scaffold-disjoint CV for the new provenance-weighted confidence
        # mechanism (PROVENANCE_CONFIDENCE_REPORT_2026-08-24.md), matching
        # the same 4-fold x 3-seed protocol already run for the other
        # methods. Writes into its own method subdirectory; does not touch
        # any other scaffold CV results.
        import json
        from pathlib import Path

        method = "provenance"
        jobs = [(method, fold) for fold in range(4)]
        suite = "configs/pretrained_pair_scaffold_cv.yaml"
        calls = [
            tier2_cv_repeats.spawn(method, fold, suite, "scaffold_cv_provenance")
            for method, fold in jobs
        ]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/pretrained_pair_scaffold_cv/results")
        out = root / method
        out.mkdir(parents=True, exist_ok=True)
        combined = []
        for (m, fold), payload in zip(jobs, payloads):
            (out / f"fold_{fold}.results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            combined.extend(payload["runs"])
        (out / "results.json").write_text(json.dumps({
            "method": method, "protocol": "scaffold_group_cv", "runs": combined,
        }, indent=2), encoding="utf-8")
        print(f"[modal] downloaded scaffold CV provenance results at {root.resolve()}")
    elif target == "pretrained_pair_scaffold_isolated_residual":
        import json
        import subprocess
        from pathlib import Path

        method = "isolated_residual"
        suite = "configs/pretrained_pair_scaffold_cv.yaml"
        folds = list(range(4))
        calls = [
            tier2_cv_repeats.spawn(method, fold, suite, "scaffold_isolated_residual")
            for fold in folds
        ]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/pretrained_pair_scaffold_cv/results")
        out = root / method
        out.mkdir(parents=True, exist_ok=True)
        combined = []
        for fold, payload in zip(folds, payloads):
            (out / f"fold_{fold}.results.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            combined.extend(payload["runs"])
        (out / "results.json").write_text(json.dumps({
            "method": method, "protocol": "scaffold_group_cv",
            "runs": combined,
        }, indent=2), encoding="utf-8")
        subprocess.run([
            "python", "-u", "analyze_isolated_residual_cv.py", "--root", str(root)
        ], check=True)
        print(f"[modal] downloaded isolated-residual scaffold CV at {root.resolve()}")
    elif target in (
        "tier2_conditioned_eval", "tier2_conditioned_eval_smoke",
        "pretrained_pair_tier2_eval", "pretrained_pair_tier2_eval_smoke",
        "pretrained_pair_heldout_drug", "pretrained_pair_heldout_drug_smoke",
        "pretrained_pair_heldout_drug_cv", "pretrained_pair_heldout_drug_cv_smoke",
        "pretrained_pair_density_sqrt", "pretrained_pair_density_l1",
        "pretrained_pair_ood_abstention",
    ):
        import json
        from pathlib import Path

        smoke = target.endswith("_smoke")
        pretrained = target.startswith("pretrained_pair")
        heldout_cv = target.startswith("pretrained_pair_heldout_drug_cv")
        density_sqrt = target == "pretrained_pair_density_sqrt"
        density_l1 = target == "pretrained_pair_density_l1"
        ood_abstention = target == "pretrained_pair_ood_abstention"
        heldout_drug = target.startswith("pretrained_pair_heldout_drug")
        suite = ("configs/pretrained_pair_ood_abstention_suite.yaml" if ood_abstention else
                 "configs/pretrained_pair_density_sqrt_suite.yaml" if density_sqrt else
                 "configs/pretrained_pair_density_l1_suite.yaml" if density_l1 else
                 "configs/pretrained_pair_heldout_drug_cv_suite.yaml" if heldout_cv else
                 "configs/pretrained_pair_heldout_drug_suite.yaml" if heldout_drug else
                 "configs/pretrained_pair_tier2_eval_suite.yaml" if pretrained else
                 "configs/drug_conditioned_tier2_eval_suite.yaml")
        import yaml
        conditions = list(yaml.safe_load(Path(suite).read_text(encoding="utf-8"))["conditions"])
        calls = [tier2_conditioned_eval.spawn(condition, smoke, suite) for condition in conditions]
        payloads = [call.get() for call in calls]
        root = Path("checkpoints/pretrained_pair_ood_abstention" if ood_abstention else
                    "checkpoints/pretrained_pair_density_sqrt" if density_sqrt else
                    "checkpoints/pretrained_pair_density_l1" if density_l1 else
                    "checkpoints/pretrained_pair_heldout_drug_cv" if heldout_cv else
                    "checkpoints/pretrained_pair_heldout_drug" if heldout_drug else
                    "checkpoints/pretrained_pair_tier2_eval" if pretrained
                    else "checkpoints/drug_conditioned_tier2_eval")
        if smoke:
            root = root / "smoke"
        for condition, payload in zip(conditions, payloads):
            out = root / condition
            out.mkdir(parents=True, exist_ok=True)
            (out / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[modal] downloaded Tier-2 conditioned eval at {root.resolve()}")
    elif target in ("pretrained_embedding_cache_smoke", "pretrained_embedding_cache"):
        import json
        from pathlib import Path

        feasibility = target.endswith("_smoke")
        payload = pretrained_embedding_cache.remote(feasibility)
        root = Path("checkpoints") / target
        root.mkdir(parents=True, exist_ok=True)
        (root / "manifest.json").write_text(
            json.dumps(payload["manifest"], indent=2), encoding="utf-8"
        )
        (root / "embeddings.pt").write_bytes(payload["embeddings"])
        print(f"[modal] downloaded pretrained embedding cache at {root.resolve()}")
    elif target in ("pretrained_pair_encoder_smoke", "pretrained_pair_encoder"):
        import json
        from pathlib import Path

        feasibility = target.endswith("_smoke")
        payload = pretrained_pair_encoder.remote(feasibility)
        root = Path("checkpoints") / target
        root.mkdir(parents=True, exist_ok=True)
        (root / "results.json").write_text(
            json.dumps(payload["results"], indent=2), encoding="utf-8"
        )
        (root / "pair_encoder.pt").write_bytes(payload["checkpoint"])
        print(f"[modal] downloaded pretrained pair encoder at {root.resolve()}")
    else:
        raise ValueError(
            "target must be 'smoke_test', 'staged_pipeline', 'real_comparison', "
            "'safe_residual_feasibility', 'safe_residual_corrected', "
            "'gpu_reproducibility_gate', 'phenomenon_corruption', or "
            "'fixed_checkpoint_audit', 'matched_collapse_audit', or "
            "'frozen_latent_probe', 'readout_ablation', or "
            "'drug_conditioned_evidence_audit', 'drug_conditioned_feasibility', "
            "'drug_conditioned_feasibility_smoke', 'tier2_conditioned_eval', "
            "'tier2_conditioned_eval_smoke', 'pretrained_pair_tier2_eval', "
            "'pretrained_pair_tier2_eval_smoke', 'pretrained_embedding_cache_smoke', "
            "'pretrained_pair_heldout_drug', 'pretrained_pair_heldout_drug_smoke', "
            "'pretrained_pair_heldout_drug_cv', 'pretrained_pair_heldout_drug_cv_smoke', "
            "'pretrained_pair_density_sqrt', 'pretrained_pair_density_l1', "
            "'pretrained_pair_ood_abstention', "
            "'pretrained_pair_cv_repeats', 'pretrained_pair_scaffold_cv', "
            "'pretrained_pair_scaffold_cv_extra', 'pretrained_pair_scaffold_cv_provenance', "
            "'pretrained_pair_cv_repeats_provenance_unified', "
            "'pretrained_pair_cv_repeats_selectivenet', "
            "'pretrained_pair_scaffold_isolated_residual', "
            "'pretrained_embedding_cache', 'pretrained_pair_encoder_smoke', "
            "'pretrained_pair_encoder'"
        )
