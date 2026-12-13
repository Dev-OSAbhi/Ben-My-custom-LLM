#!/usr/bin/env python
"""Push and run local LLM Studio training/prep scripts on a Kaggle GPU via Kaggle CLI."""

import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ACCELERATOR = "NvidiaTeslaT4"
SUPPORTED_ACCELERATORS = ("NvidiaTeslaT4", "NvidiaP100", "NvidiaL4")
STAGES = ("debug", "prepare", "pretrain", "finetune", "evaluate", "convert", "all", "custom")


def slugify_title(title: str) -> str:
    """Convert a Kaggle kernel title into its canonical Kaggle URL slug."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def resolve_kaggle_username(
    explicit: Optional[str] = None,
    introspect: bool = True,
) -> Optional[str]:
    """Resolve Kaggle username from CLI arg, env vars, ~/.kaggle/kaggle.json, or KGAT access token."""
    if explicit:
        return explicit
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        try:
            data = json.loads(kaggle_json.read_text(encoding="utf-8"))
            username = data.get("username")
            if isinstance(username, str) and username.strip():
                return username.strip()
        except Exception:
            pass
    if introspect and (
        os.environ.get("KAGGLE_API_TOKEN")
        or (Path.home() / ".kaggle" / "access_token").exists()
        or (Path.home() / ".kaggle" / "access_token.txt").exists()
    ):
        try:
            import kaggle  # type: ignore[import-untyped]

            kaggle.api.authenticate()
            username = kaggle.api.config_values.get(kaggle.api.CONFIG_NAME_USER)
            if isinstance(username, str) and username.strip():
                return username.strip()
        except Exception:
            pass
    return None


def detect_git_remote_and_branch() -> tuple[str, str]:
    """Detect origin remote URL and current git branch."""
    remote = "https://github.com/Dev-OSAbhi/Ben-My-custom-LLM.git"
    branch = "main"
    try:
        res = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            remote = res.stdout.strip()
    except OSError:
        pass
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip() and res.stdout.strip() != "HEAD":
            branch = res.stdout.strip()
    except OSError:
        pass
    return remote, branch


def build_local_bundle_b64(repo_root: Path = REPO_ROOT) -> str:
    """Create a base64-encoded tar.gz bundle of local training code (models, scripts, tests)."""
    include_paths = ["models", "scripts", "tests", "pyproject.toml"]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in include_paths:
            src = repo_root / rel
            if not src.exists():
                continue

            def _filter(tarinfo: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
                parts = Path(tarinfo.name).parts
                if "__pycache__" in parts or ".pytest_cache" in parts or ".kaggle_build" in parts:
                    return None
                if tarinfo.name.endswith((".pyc", ".pyo", ".pt", ".bin")):
                    return None
                return tarinfo

            tar.add(src, arcname=rel, filter=_filter)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_stage_commands(
    stage: str,
    max_pretrain_samples: int,
    max_instruct_samples: int,
    custom_cmd: Optional[str] = None,
    resume_checkpoint: Optional[str] = None,
) -> List[List[str]]:
    """Build ordered Python commands to execute inside the repo root on Kaggle."""
    cmds: List[List[str]] = []

    if stage == "custom":
        if not custom_cmd:
            raise ValueError("--command is required when --stage custom")
        return [["bash", "-lc", custom_cmd]]

    if stage == "debug":
        cmds.extend([
            ["python", "scripts/count_parameters.py", "--config", "models/configs/gpt_base_150m.yaml"],
            ["pytest", "tests/", "-v"],
            ["python", "scripts/pretrain.py", "--debug", "--output-dir", "/tmp/debug_base"],
        ])
        return cmds

    if stage in ("prepare", "all") and not resume_checkpoint:
        cmds.append([
            "python", "scripts/prepare_pretraining.py",
            "--output-dir", "data",
            "--dataset", "openbmb/UltraChat",
            "--split", "train",
            "--max-samples", str(max_pretrain_samples),
            "--vocab-size", "16000",
            "--block-size", "2048",
            "--tokenizer-dir", "artifacts/tokenizer",
        ])

    if stage in ("pretrain", "all"):
        pretrain_cmd = [
            "python", "scripts/pretrain.py",
            "--config", "models/configs/pretraining.yaml",
            "--model-config", "models/configs/gpt_base_150m.yaml",
            "--data-dir", "data",
            "--tokenizer-dir", "artifacts/tokenizer",
            "--output-dir", "artifacts/gpt-base",
        ]
        if resume_checkpoint:
            pretrain_cmd.extend(["--resume", resume_checkpoint])
        cmds.append(pretrain_cmd)

    if stage == "finetune":
        cmds.extend([
            [
                "python", "scripts/prepare_instruction.py",
                "--output-dir", "data",
                "--dataset", "openbmb/UltraChat",
                "--split", "train",
                "--offset", str(max_pretrain_samples),
                "--max-samples", str(max_instruct_samples),
            ],
            [
                "python", "scripts/finetune.py",
                "--config", "models/configs/instruction_tuning.yaml",
                "--model-config", "models/configs/gpt_instruct_150m.yaml",
                "--data-dir", "data",
                "--tokenizer-dir", "artifacts/tokenizer",
                "--base-model", "artifacts/gpt-base/model.pt",
                "--output-dir", "artifacts/gpt-instruct",
            ],
        ])

    if stage in ("convert", "all"):
        cmds.append([
            "python", "scripts/convert_checkpoint.py",
            "--input", "artifacts/gpt-base/checkpoint_best.pt",
            "--output", "artifacts/gpt-base/model.pt",
            "--dtype", "float16",
            "--model-id", "gpt-base",
            "--display-name", "GPT Base (150M)",
            "--description", "Base decoder-only Transformer pretrained from random initialization on openbmb/UltraChat",
            "--training-stage", "pretrained",
        ])

    if stage in ("evaluate", "all"):
        cmds.extend([
            [
                "python", "scripts/evaluate.py", "perplexity",
                "--model-path", "artifacts/gpt-base/model.pt",
                "--config", "models/configs/gpt_base_150m.yaml",
                "--data-dir", "data",
                "--output-dir", "results/base",
            ],
            [
                "python", "scripts/evaluate.py", "sample",
                "--model-path", "artifacts/gpt-base/model.pt",
                "--config", "models/configs/gpt_base_150m.yaml",
                "--tokenizer-path", "artifacts/tokenizer",
                "--output-dir", "results/base",
            ],
        ])

    return cmds


def fetch_resume_download_urls(resume_from_kernel: str) -> Dict[str, str]:
    """Fetch signed Kaggle session output download URLs needed to resume training."""
    if "/" not in resume_from_kernel:
        raise ValueError(f"--resume-from-kernel must be 'owner/slug', got: {resume_from_kernel!r}")
    owner, slug = resume_from_kernel.split("/", 1)

    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    kaggle.api.authenticate()
    req = ApiListKernelSessionOutputRequest()
    req.user_name = owner
    req.kernel_slug = slug

    needed_exact = {
        "artifacts/gpt-base/checkpoint_latest.pt",
        "artifacts/gpt-base/checkpoint_best.pt",
        "artifacts/gpt-base/checkpoint_metadata.json",
        "data/train.bin",
        "data/val.bin",
        "data/test.bin",
        "data/dataset_metadata.json",
    }

    urls: Dict[str, str] = {}
    with kaggle.api.build_kaggle_client() as client:
        resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
        for item in getattr(resp, "files", None) or []:
            raw_name = getattr(item, "file_name", "") or ""
            url = getattr(item, "url", "") or ""
            if not raw_name or not url:
                continue
            rel = raw_name[len("llm_studio_repo/") :] if raw_name.startswith("llm_studio_repo/") else raw_name
            if rel in needed_exact or rel.startswith("artifacts/tokenizer/"):
                urls[rel] = url

    required = ("artifacts/gpt-base/checkpoint_latest.pt", "data/train.bin", "data/val.bin")
    missing = [path for path in required if path not in urls]
    if missing:
        raise RuntimeError(
            f"Previous kernel {resume_from_kernel} is missing required resume outputs: {missing}"
        )
    return urls


def render_kaggle_entrypoint(
    source_mode: str,
    commands: List[List[str]],
    repo_url: str,
    branch: str,
    bundle_b64: Optional[str] = None,
    resume_from_kernel: Optional[str] = None,
    resume_download_urls: Optional[Dict[str, str]] = None,
) -> str:
    """Render standalone Python script executed inside Kaggle GPU container."""
    setup_block = ""
    if source_mode == "local":
        assert bundle_b64 is not None
        setup_block = f'''
BUNDLE_B64 = {bundle_b64!r}

def setup_workspace(workdir: Path):
    import base64, io, tarfile
    workdir.mkdir(parents=True, exist_ok=True)
    raw = base64.b64decode(BUNDLE_B64.encode("ascii"))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        tar.extractall(path=workdir)
'''
    else:
        setup_block = f'''
REPO_URL = {repo_url!r}
BRANCH = {branch!r}

def setup_workspace(workdir: Path):
    if workdir.exists():
        shutil.rmtree(workdir)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(workdir)], check=True)
'''

    resume_block = ""
    if resume_from_kernel:
        kernel_slug = resume_from_kernel.split("/")[-1]
        urls_literal = resume_download_urls or {}
        resume_block = f'''
RESUME_DOWNLOAD_URLS = {urls_literal!r}


def _download_file(url: str, dst: Path):
    import urllib.request
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    last_err = None
    for attempt in range(1, 4):
        try:
            t0 = time.time()
            total = 0
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    total += len(chunk)
            tmp.replace(dst)
            elapsed = max(time.time() - t0, 1e-3)
            print(f"Downloaded {{dst.name}} ({{total / 1e6:.2f}} MB in {{elapsed:.1f}}s)", flush=True)
            return
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink()
            print(f"Retry {{attempt}}/3 failed for {{dst.name}}: {{exc}}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed downloading {{dst}} from previous kernel outputs: {{last_err}}")


def hydrate_from_previous_kernel(repo_dir: Path):
    input_root = Path("/kaggle/input")
    candidates = [
        input_root / {kernel_slug!r} / "llm_studio_repo",
        input_root / {kernel_slug!r},
    ]
    for p in sorted(input_root.glob("*/llm_studio_repo")):
        if p not in candidates:
            candidates.append(p)
    src_root = next((p for p in candidates if (p / "artifacts" / "gpt-base").exists()), None)
    if src_root is not None:
        print(f"Hydrating data and checkpoints from {{src_root}}", flush=True)

        (repo_dir / "data").mkdir(parents=True, exist_ok=True)
        for fname in ("train.bin", "val.bin", "test.bin", "dataset_metadata.json"):
            src_file = src_root / "data" / fname
            dst_file = repo_dir / "data" / fname
            if src_file.exists() and not dst_file.exists():
                os.symlink(src_file, dst_file)

        tok_src = src_root / "artifacts" / "tokenizer"
        tok_dst = repo_dir / "artifacts" / "tokenizer"
        if tok_src.exists():
            tok_dst.parent.mkdir(parents=True, exist_ok=True)
            if tok_dst.exists():
                shutil.rmtree(tok_dst)
            shutil.copytree(tok_src, tok_dst)

        ckpt_src = src_root / "artifacts" / "gpt-base"
        ckpt_dst = repo_dir / "artifacts" / "gpt-base"
        if ckpt_src.exists():
            ckpt_dst.mkdir(parents=True, exist_ok=True)
            for fname in ("checkpoint_latest.pt", "checkpoint_best.pt", "checkpoint_metadata.json"):
                fsrc = ckpt_src / fname
                if fsrc.exists():
                    shutil.copy2(fsrc, ckpt_dst / fname)
        return

    if RESUME_DOWNLOAD_URLS:
        print(
            f"/kaggle/input mount unavailable for {kernel_slug}; downloading {{len(RESUME_DOWNLOAD_URLS)}} resume files...",
            flush=True,
        )
        for rel_path, url in sorted(RESUME_DOWNLOAD_URLS.items()):
            _download_file(url, repo_dir / rel_path)
        return

    raise FileNotFoundError(f"Could not find previous kernel outputs under /kaggle/input (checked {{candidates}})")
'''

    return f'''"""Auto-generated Kaggle GPU runner for LLM Studio."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

COMMANDS = {json.dumps(commands, indent=2)}
{setup_block}
{resume_block}

def run_step(cmd, cwd: Path):
    print(f"\\n>>> Running: {{' '.join(cmd)}}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main():
    import torch

    print("PyTorch:", torch.__version__, flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        print("VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), flush=True)

    kaggle_working = Path("/kaggle/working")
    repo_dir = kaggle_working / "llm_studio_repo"
    setup_workspace(repo_dir)
    {"hydrate_from_previous_kernel(repo_dir)" if resume_from_kernel else ""}

    req_file = repo_dir / "models" / "requirements.txt"
    if req_file.exists():
        run_step([sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)], repo_dir)

    try:
        for cmd in COMMANDS:
            run_step(cmd, repo_dir)
    finally:
        # Move artifacts, logs, and results directly under /kaggle/working without duplicating disk usage
        for folder in ("artifacts", "logs", "results"):
            src = repo_dir / folder
            dst = kaggle_working / folder
            if src.exists():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.move(str(src), str(dst))


if __name__ == "__main__":
    main()
'''


def prepare_kaggle_kernel_dir(
    build_dir: Path,
    username: str,
    slug: str,
    title: str,
    accelerator: str,
    source_mode: str,
    stage: str,
    max_pretrain_samples: int,
    max_instruct_samples: int,
    repo_url: str,
    branch: str,
    custom_cmd: Optional[str] = None,
    dataset_sources: Optional[List[str]] = None,
    kernel_sources: Optional[List[str]] = None,
    resume_from_kernel: Optional[str] = None,
    resume_download_urls: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """Generate kernel-metadata.json and kaggle_entrypoint.py in build_dir."""
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    attached_kernels = list(kernel_sources or [])
    if resume_from_kernel and resume_from_kernel not in attached_kernels:
        attached_kernels.append(resume_from_kernel)

    resume_checkpoint = (
        "artifacts/gpt-base/checkpoint_latest.pt" if resume_from_kernel else None
    )
    commands = build_stage_commands(
        stage=stage,
        max_pretrain_samples=max_pretrain_samples,
        max_instruct_samples=max_instruct_samples,
        custom_cmd=custom_cmd,
        resume_checkpoint=resume_checkpoint,
    )
    bundle_b64 = build_local_bundle_b64(REPO_ROOT) if source_mode == "local" else None
    script_src = render_kaggle_entrypoint(
        source_mode=source_mode,
        commands=commands,
        repo_url=repo_url,
        branch=branch,
        bundle_b64=bundle_b64,
        resume_from_kernel=resume_from_kernel,
        resume_download_urls=resume_download_urls,
    )
    (build_dir / "kaggle_entrypoint.py").write_text(script_src, encoding="utf-8")

    metadata: Dict[str, object] = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": "kaggle_entrypoint.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": accelerator,
        "dataset_sources": dataset_sources or [],
        "competition_sources": [],
        "kernel_sources": attached_kernels,
        "model_sources": [],
    }
    (build_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main():
    default_remote, default_branch = detect_git_remote_and_branch()

    parser = argparse.ArgumentParser(
        description="Run local LLM Studio scripts on a Kaggle GPU via the Kaggle CLI"
    )
    parser.add_argument("--username", type=str, default=None, help="Kaggle username (or from ~/.kaggle/kaggle.json)")
    parser.add_argument("--slug", type=str, default=None, help="Kaggle kernel slug (auto-derived from --title if omitted)")
    parser.add_argument("--title", type=str, default="LLM Studio 150M Training", help="Kaggle kernel title")
    parser.add_argument(
        "--accelerator",
        type=str,
        default=DEFAULT_ACCELERATOR,
        choices=list(SUPPORTED_ACCELERATORS),
        help="Kaggle GPU machine shape",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="local",
        choices=["local", "git"],
        help="Bundle uncommitted local code ('local') or clone from git ('git')",
    )
    parser.add_argument("--repo-url", type=str, default=default_remote, help="Git repo URL (for --source git)")
    parser.add_argument("--branch", type=str, default=default_branch, help="Git branch (for --source git)")
    parser.add_argument("--stage", type=str, default="all", choices=list(STAGES), help="Pipeline stage to run")
    parser.add_argument("--command", type=str, default=None, help="Custom bash command (with --stage custom)")
    parser.add_argument("--max-pretrain-samples", type=int, default=500000, help="UltraChat samples for pretraining")
    parser.add_argument("--max-instruct-samples", type=int, default=10000, help="UltraChat samples if running --stage finetune")
    parser.add_argument("--dataset-source", action="append", default=[], help="Optional Kaggle dataset slug (owner/dataset)")
    parser.add_argument("--kernel-source", action="append", default=[], help="Optional Kaggle kernel slug (owner/kernel)")
    parser.add_argument(
        "--resume-from-kernel",
        type=str,
        default=None,
        help="Previous Kaggle kernel (owner/slug) whose data & checkpoint_latest.pt should be resumed",
    )
    parser.add_argument("--build-dir", type=str, default=".kaggle_build", help="Staging dir for Kaggle kernel push")
    parser.add_argument("--output-dir", type=str, default="kaggle_output", help="Local dir to download Kaggle outputs")
    parser.add_argument("--wait", action="store_true", help="Poll Kaggle status until complete and download outputs")
    parser.add_argument("--poll-interval", type=int, default=30, help="Seconds between status checks with --wait")
    parser.add_argument("--dry-run", action="store_true", help="Generate Kaggle bundle locally without pushing")
    args = parser.parse_args()

    username = resolve_kaggle_username(args.username, introspect=not args.dry_run)
    if not username:
        if args.dry_run:
            username = "kaggle-user"
        else:
            raise SystemExit(
                "Kaggle credentials/username not found. Set KAGGLE_API_TOKEN='KGAT_...' "
                "(or save it to ~/.kaggle/access_token with chmod 600), "
                "or pass --username alongside KAGGLE_API_TOKEN."
            )

    title = args.title
    if args.resume_from_kernel and title == "LLM Studio 150M Training":
        title = "LLM Studio 150M Resume"
    slug = args.slug or slugify_title(title)

    build_dir = Path(args.build_dir)
    resume_download_urls = (
        fetch_resume_download_urls(args.resume_from_kernel)
        if args.resume_from_kernel and not args.dry_run
        else None
    )
    metadata = prepare_kaggle_kernel_dir(
        build_dir=build_dir,
        username=username,
        slug=slug,
        title=title,
        accelerator=args.accelerator,
        source_mode=args.source,
        stage=args.stage,
        max_pretrain_samples=args.max_pretrain_samples,
        max_instruct_samples=args.max_instruct_samples,
        repo_url=args.repo_url,
        branch=args.branch,
        custom_cmd=args.command,
        dataset_sources=args.dataset_source,
        kernel_sources=args.kernel_source,
        resume_from_kernel=args.resume_from_kernel,
        resume_download_urls=resume_download_urls,
    )

    kernel_ref = str(metadata["id"])
    print(f"Prepared Kaggle GPU bundle in {build_dir} for {kernel_ref} ({args.accelerator})")

    if args.dry_run:
        print("Dry run complete; skipping `kaggle kernels push`.")
        return

    subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(build_dir), "--accelerator", args.accelerator],
        check=True,
    )
    print(f"Submitted job to Kaggle GPU! Track status with: kaggle kernels status {kernel_ref}")

    if args.wait:
        while True:
            res = subprocess.run(
                ["kaggle", "kernels", "status", kernel_ref],
                capture_output=True,
                text=True,
                check=False,
            )
            status_line = (res.stdout or res.stderr).strip()
            print(f"[{time.strftime('%H:%M:%S')}] {status_line}", flush=True)
            lower = status_line.lower()
            if "complete" in lower:
                break
            if "error" in lower or "cancel" in lower:
                raise SystemExit(f"Kaggle kernel failed: {status_line}")
            time.sleep(args.poll_interval)

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["kaggle", "kernels", "output", kernel_ref, "-p", str(out_dir)],
            check=True,
        )
        print(f"Downloaded Kaggle GPU outputs to {out_dir}")


if __name__ == "__main__":
    main()
