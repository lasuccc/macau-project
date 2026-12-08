"""Step 1: record the environment, the required input files and the dataset location.
Writes environment_record.json, environment_record.md and environment_pinned.yml. Read-only for everything else."""
import importlib.metadata as md
import json
import os
import platform
import sys
from baseline_common import HERE, sha256_file
from week8_common import CFG8, now

PKGS = ["numpy", "pandas", "scikit-learn", "scipy", "torch", "matplotlib"]
versions = {}
for p in PKGS:
    try:
        versions[p] = md.version(p)
    except md.PackageNotFoundError:
        versions[p] = None
frozen = json.loads((HERE / "frozen_config.json").read_text())
needed = CFG8["clean_code"] + CFG8["clean_inputs"] + sorted(frozen["file_sha256"]) + ["frozen_config.json", "selected_central.pt", "selected_fedavg.pt"]
needed = list(dict.fromkeys(needed))
inputs = []
for f in needed:
    p = HERE / f
    inputs.append({"file": f, "present": p.exists(), "bytes": p.stat().st_size if p.exists() else None,
                   "sha256": sha256_file(p) if p.exists() else None})
rec = {"recorded_at": now(), "python": platform.python_version(), "python_executable_name": os.path.basename(sys.executable),
       "conda_env": os.environ.get("CONDA_DEFAULT_ENV"), "platform": platform.platform(), "machine": platform.machine(),
       "cpu_count": os.cpu_count(), "torch_threads_used_by_scripts": 1, "device": "CPU", "packages": versions,
       "dataset": CFG8["dataset"], "required_inputs": inputs}
(HERE / "environment_record.json").write_text(json.dumps(rec, indent=2))

pins = "\n".join(f"      - {p}=={v}" for p, v in versions.items() if v)
(HERE / "environment_pinned.yml").write_text(
    "# Pinned from the environment that produced the results (week8_environment.py).\n"
    f"# Exact Python there: {rec['python']}.\n"
    "name: fedhar_repro\nchannels:\n  - conda-forge\ndependencies:\n"
    f"  - python={'.'.join(rec['python'].split('.')[:2])}\n  - pip\n  - pip:\n{pins}\n")

lines = ["# Environment record", "", f"Recorded {rec['recorded_at']} by week8_environment.py.", "",
         "| Item | Value |", "|---|---|",
         f"| Python | {rec['python']} |", f"| Conda environment | {rec['conda_env']} |", f"| Platform | {rec['platform']} |",
         f"| CPU cores | {rec['cpu_count']} (scripts use 1 PyTorch thread on purpose) |", "| Device | CPU |"]
lines += [f"| {p} | {v} |" for p, v in versions.items()]
lines += ["", "## Install", "", "Exact copy of the original environment: `conda env create -f environment_full.yml`.",
          "Minimal pinned version: `conda env create -f environment_pinned.yml`, then `conda activate fedhar_repro`.", "",
          "## Dataset", "", f"- {CFG8['dataset']['name']}, Zenodo doi {CFG8['dataset']['dataset_doi']}, paper doi {CFG8['dataset']['paper_doi']}",
          f"- Licence: {CFG8['dataset']['licence']}", f"- Raw data: {CFG8['dataset']['raw_data']}", "",
          "## Required input files", "", "| File | Present | sha256 (first 16) |", "|---|---|---|"]
lines += [f"| {i['file']} | {'yes' if i['present'] else 'MISSING'} | {(i['sha256'] or '')[:16]} |" for i in inputs]
(HERE / "environment_record.md").write_text("\n".join(lines) + "\n")

print(f"Python {rec['python']}, conda env {rec['conda_env']}, {rec['platform']}")
for p, v in versions.items():
    print(f"  {p:13s} {v}")
miss = [i["file"] for i in inputs if not i["present"]]
print(f"\nRequired input files: {len(inputs) - len(miss)} of {len(inputs)} present" + (f". MISSING: {', '.join(miss)}" if miss else ""))
print("Wrote environment_record.json, environment_record.md, environment_pinned.yml")
print("Next: python week8_tolerances.py")
