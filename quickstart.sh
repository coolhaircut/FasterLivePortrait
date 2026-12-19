#!/usr/bin/env bash
# ==============================================================================
# FasterLivePortrait — Standalone Install & Quick-Start MVP Script
# ==============================================================================
# Self-contained, idempotent bootstrapper for:
#   https://github.com/coolhaircut/FasterLivePortrait
#
# Can be executed from ANY directory (even via curl | bash) or from inside an
# existing checkout. It will:
#   1. Clone (or optionally update) our FasterLivePortrait fork from GitHub.
#   2. Auto-detect hardware (tuned for NVIDIA RTX 30xx 6/8/12 GB GPUs, with
#      clean fallback to native ONNX GPU/CPU) and provision the runtime.
#   3. Download required ONNX checkpoints from Hugging Face (and compile
#      TensorRT engines when using TensorRT).
#   4. Run the quick-start MVP demo (or launch the Gradio WebUI) to verify
#      output quality right away.
#
# Examples:
#   # Standalone one-liner (auto-detects Docker+TensorRT on RTX 30xx, else ONNX):
#   bash quickstart.sh
#
#   # Force Docker + TensorRT (recommended 30+ FPS on Linux with RTX 30xx):
#   bash quickstart.sh --mode docker-trt
#
#   # Native Python + ONNX Runtime (CUDA on RTX 30xx, or CPU fallback):
#   bash quickstart.sh --mode onnx
#
#   # Launch Gradio WebUI on http://localhost:9870 instead of CLI demo:
#   bash quickstart.sh --webui
#
#   # Custom source image & driving video:
#   bash quickstart.sh --src path/to/portrait.jpg --dri path/to/driving.mp4
#
#   # Install & download models only (skip running the demo):
#   bash quickstart.sh --skip-demo
# ==============================================================================

set -Eeuo pipefail

# ------------------------------------------------------------------------------
# Defaults (all overrideable via CLI flags or environment variables)
# ------------------------------------------------------------------------------
REPO_URL="${FLP_REPO_URL:-https://github.com/coolhaircut/FasterLivePortrait.git}"
REPO_BRANCH="${FLP_REPO_BRANCH:-master}"
INSTALL_DIR="${FLP_INSTALL_DIR:-}"
MODE="${FLP_MODE:-auto}"                  # auto | docker-trt | trt | onnx
DOCKER_IMAGE="${FLP_DOCKER_IMAGE:-shaoguo/faster_liveportrait:v3}"
HF_REPO="${FLP_HF_REPO:-warmshao/FasterLivePortrait}"
PYTHON_VERSION="${FLP_PYTHON_VERSION:-3.10}"

SRC_IMAGE="assets/examples/source/s10.jpg"
DRI_VIDEO="assets/examples/driving/d14.mp4"
PASTE_BACK=1
USE_ANIMAL=0
USE_MP=0
USE_WEBUI=0
USE_REALTIME=0
WITH_AUDIO=0
FORCE_CPU=0
UPDATE_REPO=0
SKIP_DEMO=0
DRY_RUN=0
WEBUI_PORT="${FLP_WEBUI_PORT:-9870}"
TORCH_CUDA_INDEX="${FLP_TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu121}"

# Runtime state populated during execution
REPO_DIR=""
RESOLVED_MODE=""
HAS_NVIDIA_GPU=0
GPU_DESC="none"
GPU_VRAM_MB=0
HAS_DOCKER_GPU=0
VENV_DIR=""
VENV_PY=""

# ------------------------------------------------------------------------------
# Logging & helpers
# ------------------------------------------------------------------------------
if [[ -t 1 ]]; then
  C_BLUE='\033[1;34m'
  C_GREEN='\033[1;32m'
  C_YELLOW='\033[1;33m'
  C_RED='\033[1;31m'
  C_RESET='\033[0m'
else
  C_BLUE='' C_GREEN='' C_YELLOW='' C_RED='' C_RESET=''
fi

info() { printf "${C_BLUE}[INFO]${C_RESET} %s\n" "$*"; }
ok()   { printf "${C_GREEN}[ OK ]${C_RESET} %s\n" "$*"; }
warn() { printf "${C_YELLOW}[WARN]${C_RESET} %s\n" "$*" >&2; }
err()  { printf "${C_RED}[ERR ]${C_RESET} %s\n" "$*" >&2; }
step() { printf "\n${C_BLUE}==> %s${C_RESET}\n" "$*"; }

on_error() {
  local line="$1"
  local cmd="$2"
  err "Command failed at line ${line}: ${cmd}"
}
trap 'on_error "${LINENO}" "${BASH_COMMAND}"' ERR

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf "[DRY-RUN]"
    printf " %q" "$@"
    printf "\n"
    return 0
  fi
  "$@"
}

have_cmd() {
  command -v "$1" >/dev/null 2>&1
}

usage() {
  cat <<EOF
Usage: $(basename "${BASH_SOURCE[0]:-quickstart.sh}") [OPTIONS]

Standalone installer and quick-start MVP runner for FasterLivePortrait.

Repository & Environment Options:
  --repo-url URL        GitHub fork URL (default: ${REPO_URL})
  --branch NAME         Git branch to clone/pull (default: ${REPO_BRANCH})
  --dir PATH            Target checkout directory (auto-detected if run inside repo;
                        otherwise defaults to ./FasterLivePortrait)
  --update              Fast-forward pull latest changes if repo already exists
  --mode MODE           Runtime backend: auto | docker-trt | trt | onnx (default: auto)
                          auto: uses docker-trt if NVIDIA GPU + Docker GPU runtime are
                                available, else native trt if TensorRT 8.x is installed,
                                else native onnx (GPU if CUDA available, else CPU)
  --docker-image IMG    Docker image for docker-trt mode (default: ${DOCKER_IMAGE})
  --cpu                 Force CPU-only PyTorch/ONNX in onnx mode (ignores NVIDIA GPU)
  --with-audio          Also download JoyVASA + Kokoro-82M audio/text driving models

Demo / Execution Options:
  --src PATH            Source portrait image/video (default: ${SRC_IMAGE})
  --dri PATH            Driving video or .pkl motion file (default: ${DRI_VIDEO})
  --paste-back          Paste animated face back into original frame (default: enabled)
  --no-paste-back       Disable paste-back (faster crop-only render)
  --animal              Download and run animal model (default src switches to s39.jpg
                        and dri to d0.mp4 if not explicitly overridden)
  --mp                  Use MediaPipe face detector instead of InsightFace
  --webui               Launch Gradio WebUI instead of CLI demo
  --port PORT           Gradio WebUI port (default: ${WEBUI_PORT})
  --realtime            Run live webcam demo (--dri 0 --realtime)
  --skip-demo           Install environment & download checkpoints without running demo
  --dry-run             Print commands without executing them
  -h, --help            Show this help message
EOF
}

# ------------------------------------------------------------------------------
# Argument parsing
# ------------------------------------------------------------------------------
SRC_OVERRIDDEN=0
DRI_OVERRIDDEN=0

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --repo-url)      REPO_URL="$2"; shift 2 ;;
      --branch)        REPO_BRANCH="$2"; shift 2 ;;
      --dir)           INSTALL_DIR="$2"; shift 2 ;;
      --update)        UPDATE_REPO=1; shift ;;
      --mode)          MODE="$2"; shift 2 ;;
      --docker-image)  DOCKER_IMAGE="$2"; shift 2 ;;
      --cpu)           FORCE_CPU=1; shift ;;
      --with-audio)    WITH_AUDIO=1; shift ;;
      --src)           SRC_IMAGE="$2"; SRC_OVERRIDDEN=1; shift 2 ;;
      --dri)           DRI_VIDEO="$2"; DRI_OVERRIDDEN=1; shift 2 ;;
      --paste-back)    PASTE_BACK=1; shift ;;
      --no-paste-back) PASTE_BACK=0; shift ;;
      --animal)        USE_ANIMAL=1; shift ;;
      --mp)            USE_MP=1; shift ;;
      --webui)         USE_WEBUI=1; shift ;;
      --port)          WEBUI_PORT="$2"; shift 2 ;;
      --realtime)      USE_REALTIME=1; shift ;;
      --skip-demo)     SKIP_DEMO=1; shift ;;
      --dry-run)       DRY_RUN=1; shift ;;
      -h|--help)       usage; exit 0 ;;
      *)
        err "Unknown argument: $1"
        usage
        exit 2
        ;;
    esac
  done

  case "${MODE}" in
    auto|docker-trt|trt|onnx) ;;
    *)
      err "Invalid --mode '${MODE}'. Expected one of: auto, docker-trt, trt, onnx"
      exit 2
      ;;
  esac

  if [[ "${USE_ANIMAL}" -eq 1 ]]; then
    [[ "${SRC_OVERRIDDEN}" -eq 0 ]] && SRC_IMAGE="assets/examples/source/s39.jpg"
    [[ "${DRI_OVERRIDDEN}" -eq 0 ]] && DRI_VIDEO="assets/examples/driving/d0.mp4"
  fi
  if [[ "${USE_REALTIME}" -eq 1 && "${DRI_OVERRIDDEN}" -eq 0 ]]; then
    DRI_VIDEO="0"
  fi
}

# ------------------------------------------------------------------------------
# Hardware & backend detection
# ------------------------------------------------------------------------------
detect_hardware() {
  step "Detecting hardware and available runtimes"

  if [[ "${FORCE_CPU}" -eq 0 ]] && have_cmd nvidia-smi; then
    local gpu_info
    if gpu_info="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1)" && [[ -n "${gpu_info}" ]]; then
      HAS_NVIDIA_GPU=1
      local gpu_name gpu_mem
      gpu_name="$(echo "${gpu_info}" | cut -d',' -f1 | xargs)"
      gpu_mem="$(echo "${gpu_info}" | cut -d',' -f2 | xargs)"
      GPU_VRAM_MB="${gpu_mem:-0}"
      GPU_DESC="${gpu_name} (${GPU_VRAM_MB} MiB VRAM)"
      ok "NVIDIA GPU detected: ${GPU_DESC}"
      if [[ "${GPU_VRAM_MB}" -gt 0 && "${GPU_VRAM_MB}" -lt 5500 ]]; then
        warn "Detected VRAM (${GPU_VRAM_MB} MiB) is below 6 GB; FP16 TensorRT or ONNX crop mode is recommended."
      fi
    fi
  fi

  if [[ "${HAS_NVIDIA_GPU}" -eq 0 ]]; then
    info "No NVIDIA GPU detected (or --cpu requested); will use CPU fallback."
  fi

  if [[ "${HAS_NVIDIA_GPU}" -eq 1 ]] && have_cmd docker && docker info >/dev/null 2>&1; then
    if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -qi "nvidia" \
       || have_cmd nvidia-container-runtime \
       || have_cmd nvidia-ctk; then
      HAS_DOCKER_GPU=1
      ok "Docker with NVIDIA GPU runtime detected."
    else
      info "Docker daemon is running, but NVIDIA Container Toolkit was not detected."
    fi
  fi

  if [[ "${MODE}" != "auto" ]]; then
    RESOLVED_MODE="${MODE}"
  elif [[ "${HAS_DOCKER_GPU}" -eq 1 ]]; then
    RESOLVED_MODE="docker-trt"
  elif [[ "${HAS_NVIDIA_GPU}" -eq 1 ]] && python3 -c "import tensorrt as trt; assert int(trt.__version__.split('.')[0]) < 10" >/dev/null 2>&1; then
    RESOLVED_MODE="trt"
  else
    RESOLVED_MODE="onnx"
  fi

  ok "Selected runtime mode: ${RESOLVED_MODE}"
}

# ------------------------------------------------------------------------------
# System prerequisites (git, ffmpeg, optional espeak-ng)
# ------------------------------------------------------------------------------
install_linux_pkg() {
  local pkg="$1"
  if ! have_cmd apt-get; then
    err "Missing required system package '${pkg}' and apt-get is unavailable. Please install '${pkg}' manually."
    exit 1
  fi
  info "Installing missing system package '${pkg}' via apt-get..."
  if [[ "$(id -u)" -eq 0 ]]; then
    run_cmd env DEBIAN_FRONTEND=noninteractive apt-get update -qq
    run_cmd env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${pkg}"
  elif have_cmd sudo; then
    run_cmd sudo env DEBIAN_FRONTEND=noninteractive apt-get update -qq
    run_cmd sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${pkg}"
  else
    err "Cannot install '${pkg}' without root/sudo. Please install it manually and re-run."
    exit 1
  fi
}

ensure_system_deps() {
  step "Checking system prerequisites"

  if ! have_cmd git; then
    if [[ "$(uname -s)" == "Linux" ]]; then
      install_linux_pkg git
    else
      err "'git' is required. Please install git and re-run."
      exit 1
    fi
  fi
  ok "git: $(git --version)"

  if [[ "${RESOLVED_MODE}" == "docker-trt" ]]; then
    if ! have_cmd docker; then
      err "'docker' is required for --mode docker-trt. Install Docker + NVIDIA Container Toolkit or use --mode onnx."
      exit 1
    fi
    if [[ "${DRY_RUN}" -eq 0 ]] && ! docker info >/dev/null 2>&1; then
      err "Docker daemon is not reachable (check permissions or start dockerd)."
      exit 1
    fi
    ok "docker: $(docker --version)"
    return 0
  fi

  # Native modes (onnx / trt) need ffmpeg on host
  if ! have_cmd ffmpeg; then
    case "$(uname -s)" in
      Linux)  install_linux_pkg ffmpeg ;;
      Darwin)
        if have_cmd brew; then
          info "Installing ffmpeg via Homebrew..."
          run_cmd brew install ffmpeg
        else
          err "'ffmpeg' is required. Install it via Homebrew (brew install ffmpeg) and re-run."
          exit 1
        fi
        ;;
      *)
        err "'ffmpeg' is required on PATH. Please install ffmpeg and re-run."
        exit 1
        ;;
    esac
  fi
  ok "ffmpeg: $(ffmpeg -version 2>/dev/null | head -n 1 || echo 'planned')"

  if [[ "${WITH_AUDIO}" -eq 1 && "$(uname -s)" == "Linux" ]] && ! have_cmd espeak-ng; then
    install_linux_pkg espeak-ng
  fi
}

# ------------------------------------------------------------------------------
# Repository bootstrap (standalone & idempotent)
# ------------------------------------------------------------------------------
is_flp_repo() {
  local dir="$1"
  [[ -f "${dir}/run.py" && -f "${dir}/configs/onnx_infer.yaml" && -f "${dir}/src/pipelines/faster_live_portrait_pipeline.py" ]]
}

ensure_repo() {
  step "Preparing FasterLivePortrait repository"

  if [[ -n "${INSTALL_DIR}" ]]; then
    REPO_DIR="${INSTALL_DIR}"
  elif is_flp_repo "${PWD}"; then
    REPO_DIR="${PWD}"
  else
    local script_dir=""
    if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
      script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    fi
    if [[ -n "${script_dir}" ]] && is_flp_repo "${script_dir}"; then
      REPO_DIR="${script_dir}"
    else
      REPO_DIR="${PWD}/FasterLivePortrait"
    fi
  fi

  if is_flp_repo "${REPO_DIR}"; then
    ok "Using existing checkout at: ${REPO_DIR}"
    if [[ "${UPDATE_REPO}" -eq 1 ]]; then
      info "Updating repository (--update)..."
      if [[ "${DRY_RUN}" -eq 0 ]] && [[ -n "$(git -C "${REPO_DIR}" status --porcelain)" ]]; then
        warn "Working tree has local modifications; skipping git pull to avoid clobbering changes."
      else
        run_cmd git -C "${REPO_DIR}" fetch origin "${REPO_BRANCH}"
        run_cmd git -C "${REPO_DIR}" pull --ff-only origin "${REPO_BRANCH}"
      fi
    fi
  elif [[ -e "${REPO_DIR}" ]] && [[ -n "$(ls -A "${REPO_DIR}" 2>/dev/null || true)" ]]; then
    err "Target directory '${REPO_DIR}' already exists and is not a FasterLivePortrait repo. Pass --dir <new-path>."
    exit 1
  else
    info "Cloning ${REPO_URL} (branch: ${REPO_BRANCH}) into ${REPO_DIR}..."
    run_cmd git clone --branch "${REPO_BRANCH}" --single-branch "${REPO_URL}" "${REPO_DIR}"
    ok "Cloned fork to ${REPO_DIR}"
  fi
}

# ------------------------------------------------------------------------------
# Native Python virtual environment & dependencies (onnx / trt modes)
# ------------------------------------------------------------------------------
ensure_python_venv() {
  step "Setting up isolated Python environment (${REPO_DIR}/venv)"

  VENV_DIR="${REPO_DIR}/venv"
  VENV_PY="${VENV_DIR}/bin/python"

  if [[ -x "${VENV_PY}" ]]; then
    ok "Reusing existing virtual environment: ${VENV_DIR} ($("${VENV_PY}" --version 2>&1))"
    return 0
  fi

  if have_cmd uv; then
    info "Creating Python ${PYTHON_VERSION} virtual environment with uv..."
    run_cmd uv venv --python "${PYTHON_VERSION}" --seed "${VENV_DIR}"
  elif have_cmd "python${PYTHON_VERSION}"; then
    info "Creating virtual environment with python${PYTHON_VERSION}..."
    run_cmd "python${PYTHON_VERSION}" -m venv "${VENV_DIR}"
  elif have_cmd python3; then
    warn "python${PYTHON_VERSION} and uv were not found; falling back to system $(python3 --version 2>&1)."
    warn "If wheel resolution fails on Python 3.12+, install uv (https://docs.astral.sh/uv/) or Python 3.10."
    run_cmd python3 -m venv "${VENV_DIR}"
  else
    err "No Python 3 interpreter found. Install Python 3.10 or uv and re-run."
    exit 1
  fi
  ok "Created virtual environment at ${VENV_DIR}"
}

pip_install() {
  if have_cmd uv; then
    run_cmd uv pip install --python "${VENV_PY}" "$@"
  else
    run_cmd "${VENV_PY}" -m pip install "$@"
  fi
}

install_native_deps() {
  step "Installing Python dependencies for mode '${RESOLVED_MODE}'"

  local use_cuda=0
  if [[ "${HAS_NVIDIA_GPU}" -eq 1 && "${FORCE_CPU}" -eq 0 ]]; then
    use_cuda=1
  fi

  local req_hash="dryrun"
  if [[ -f "${REPO_DIR}/requirements.txt" ]]; then
    req_hash="$(sha256sum "${REPO_DIR}/requirements.txt" 2>/dev/null | awk '{print $1}' || shasum -a 256 "${REPO_DIR}/requirements.txt" | awk '{print $1}')"
  fi
  local stamp_file="${VENV_DIR}/.quickstart_deps_stamp"
  local expected_stamp="mode=${RESOLVED_MODE};cuda=${use_cuda};audio=${WITH_AUDIO};req=${req_hash}"

  if [[ -f "${stamp_file}" && "$(cat "${stamp_file}")" == "${expected_stamp}" ]]; then
    ok "Dependencies already installed and up to date (stamp matched)."
    return 0
  fi

  # Upgrade pip/wheel when not using uv
  if ! have_cmd uv; then
    pip_install --upgrade pip setuptools wheel
  fi

  # 1. PyTorch + torchaudio (required by predictor.py, crop.py, torchgeometry, webui.py
  #    but omitted from upstream requirements.txt)
  if [[ "${use_cuda}" -eq 1 ]]; then
    info "Installing CUDA-enabled PyTorch + torchaudio (RTX 30xx compatible)..."
    pip_install torch torchaudio --index-url "${TORCH_CUDA_INDEX}"
  elif [[ "$(uname -s)" == "Linux" ]]; then
    info "Installing CPU PyTorch + torchaudio..."
    pip_install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  else
    info "Installing PyTorch + torchaudio..."
    pip_install torch torchaudio
  fi

  # 2. ONNX Runtime (GPU vs CPU) + missing upstream runtime deps + NumPy < 2 pin
  #    (NumPy 2.x breaks ABI compatibility with older insightface/mediapipe/torchgeometry wheels)
  local ort_pkg="onnxruntime"
  if [[ "${use_cuda}" -eq 1 ]]; then
    ort_pkg="onnxruntime-gpu"
  fi
  info "Installing ${ort_pkg}, numpy<2, and missing upstream runtime packages..."
  pip_install "numpy<2" "${ort_pkg}" tqdm colorama pillow pyyaml

  # 3. Install upstream requirements.txt, filtering out:
  #    - pycuda: unused in upstream Python source and fails without CUDA dev headers (nvcc)
  #    - kokoro/misaki/phonemizer: only needed if --with-audio (avoids heavy NLP deps for MVP)
  local filtered_req
  filtered_req="$(mktemp "${TMPDIR:-/tmp}/flp_requirements.XXXXXX.txt")"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    awk -v with_audio="${WITH_AUDIO}" '
      {
        line = $0
        gsub(/\r$/, "", line)
        low = tolower(line)
        if (low ~ /^[[:space:]]*(#|$)/) next
        if (low ~ /^[[:space:]]*pycuda([[:space:]=<>!]|$)/) next
        if (with_audio == 0 && low ~ /^[[:space:]]*(kokoro|misaki|phonemizer)([[:space:]=<>!\[]|$)/) next
        print line
      }
    ' "${REPO_DIR}/requirements.txt" > "${filtered_req}"
    info "Installing filtered upstream requirements.txt..."
    pip_install -r "${filtered_req}"
    rm -f "${filtered_req}"
    # Re-assert numpy<2 in case a transitive dependency upgraded numpy
    pip_install "numpy<2"
    printf '%s\n' "${expected_stamp}" > "${stamp_file}"
  else
    rm -f "${filtered_req}"
    info "[DRY-RUN] Would install filtered ${REPO_DIR}/requirements.txt (skipping unused pycuda)"
  fi

  # 4. In native trt mode, verify TensorRT 8.x is available
  if [[ "${RESOLVED_MODE}" == "trt" && "${DRY_RUN}" -eq 0 ]]; then
    if ! "${VENV_PY}" -c "import tensorrt as trt; v=int(trt.__version__.split('.')[0]); assert v < 10, f'TensorRT {trt.__version__} >= 10 is unsupported'" 2>/dev/null; then
      err "Native --mode trt requires TensorRT 8.x inside ${VENV_DIR} (versions >= 10.x are incompatible with upstream)."
      err "Recommended: use --mode docker-trt (bundles TensorRT 8.x) or --mode onnx."
      exit 1
    fi
  fi

  ok "Python dependencies installed."
}

# ------------------------------------------------------------------------------
# Checkpoint downloads (Hugging Face, idempotent via snapshot_download)
# ------------------------------------------------------------------------------
download_checkpoints_native() {
  step "Downloading FasterLivePortrait checkpoints into ${REPO_DIR}/checkpoints"

  local ckpt_dir="${REPO_DIR}/checkpoints"
  run_cmd mkdir -p "${ckpt_dir}"

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    info "[DRY-RUN] Would download liveportrait_onnx (and optional animal/audio models) from ${HF_REPO} into ${ckpt_dir}"
    return 0
  fi

  # Use Python huggingface_hub.snapshot_download directly so we are immune to
  # huggingface-cli vs hf CLI renames across huggingface_hub versions.
  "${VENV_PY}" - "${HF_REPO}" "${ckpt_dir}" "${USE_ANIMAL}" "${RESOLVED_MODE}" "${WITH_AUDIO}" <<'PYEOF'
import os
import shutil
import sys
from huggingface_hub import snapshot_download

hf_repo, ckpt_dir, use_animal_s, mode, with_audio_s = sys.argv[1:6]
use_animal = use_animal_s == "1"
with_audio = with_audio_s == "1"

patterns = ["liveportrait_onnx/*"]
ignore_patterns = ["*.whl", "*.dll"]

if use_animal:
    patterns.append("liveportrait_animal_onnx/*")
    if mode in ("trt", "docker-trt"):
        patterns.append("liveportrait_animal_onnx_v1.1/*")

print(f"[INFO] Syncing {hf_repo} ({', '.join(patterns)}) -> {ckpt_dir}")
snapshot_download(
    repo_id=hf_repo,
    local_dir=ckpt_dir,
    allow_patterns=patterns,
    ignore_patterns=ignore_patterns,
)

# Upstream configs/trt_infer.yaml looks for *-v1.1.trt inside checkpoints/liveportrait_animal_onnx/
if use_animal and mode in ("trt", "docker-trt"):
    v11_dir = os.path.join(ckpt_dir, "liveportrait_animal_onnx_v1.1")
    dst_dir = os.path.join(ckpt_dir, "liveportrait_animal_onnx")
    if os.path.isdir(v11_dir):
        os.makedirs(dst_dir, exist_ok=True)
        for fname in os.listdir(v11_dir):
            src_f = os.path.join(v11_dir, fname)
            dst_f = os.path.join(dst_dir, fname)
            if os.path.isfile(src_f) and not os.path.exists(dst_f):
                shutil.copy2(src_f, dst_f)

if with_audio:
    for repo_id, sub in [
        ("TencentGameMate/chinese-hubert-base", "chinese-hubert-base"),
        ("jdh-algo/JoyVASA", "JoyVASA"),
        ("hexgrad/Kokoro-82M", "Kokoro-82M"),
    ]:
        target = os.path.join(ckpt_dir, sub)
        print(f"[INFO] Syncing {repo_id} -> {target}")
        snapshot_download(repo_id=repo_id, local_dir=target)
PYEOF

  # Upstream webui.py calls os.listdir("checkpoints/Kokoro-82M/voices/") at import time
  run_cmd mkdir -p "${ckpt_dir}/Kokoro-82M/voices"
  ok "Checkpoints ready at ${ckpt_dir}"
}

# ------------------------------------------------------------------------------
# Native TensorRT engine compilation (sources upstream scripts)
# ------------------------------------------------------------------------------
build_trt_engines_native() {
  step "Ensuring TensorRT engines are built"

  local human_marker="${REPO_DIR}/checkpoints/liveportrait_onnx/warping_spade-fix.trt"
  local stitch_marker="${REPO_DIR}/checkpoints/liveportrait_onnx/stitching_lip.trt"

  if [[ ! -f "${human_marker}" || ! -f "${stitch_marker}" ]]; then
    info "Building human TensorRT engines via scripts/all_onnx2trt.sh (one-time per GPU)..."
    run_cmd bash -c "cd $(printf '%q' "${REPO_DIR}") && PATH=$(printf '%q' "${VENV_DIR}/bin"):\$PATH bash scripts/all_onnx2trt.sh"
  else
    ok "Human TensorRT engines already present."
  fi

  if [[ "${USE_ANIMAL}" -eq 1 ]]; then
    local animal_marker="${REPO_DIR}/checkpoints/liveportrait_animal_onnx/warping_spade-fix-v1.1.trt"
    if [[ ! -f "${animal_marker}" ]]; then
      info "Building animal TensorRT engines via scripts/all_onnx2trt_animal.sh..."
      run_cmd bash -c "cd $(printf '%q' "${REPO_DIR}") && PATH=$(printf '%q' "${VENV_DIR}/bin"):\$PATH bash scripts/all_onnx2trt_animal.sh"
    else
      ok "Animal TensorRT engines already present."
    fi
  fi
}

# ------------------------------------------------------------------------------
# Native MVP demo / WebUI runner (onnx & trt modes)
# ------------------------------------------------------------------------------
run_native_mvp() {
  if [[ "${SKIP_DEMO}" -eq 1 ]]; then
    ok "Setup complete (--skip-demo specified)."
    return 0
  fi

  local cfg_path
  if [[ "${RESOLVED_MODE}" == "trt" ]]; then
    cfg_path="configs/trt_infer.yaml"
    [[ "${USE_MP}" -eq 1 ]] && cfg_path="configs/trt_mp_infer.yaml"
  else
    cfg_path="configs/onnx_infer.yaml"
    [[ "${USE_MP}" -eq 1 ]] && cfg_path="configs/onnx_mp_infer.yaml"
  fi

  local target_script="run.py"
  local -a py_args=()

  if [[ "${USE_WEBUI}" -eq 1 ]]; then
    step "Launching FasterLivePortrait Gradio WebUI (http://127.0.0.1:${WEBUI_PORT})"
    target_script="webui.py"
    py_args=(--mode "${RESOLVED_MODE}" --port "${WEBUI_PORT}")
    [[ "${USE_MP}" -eq 1 ]] && py_args+=(--use_mp)
  else
    step "Running FasterLivePortrait Quick-Start MVP Demo (${RESOLVED_MODE})"
    info "Source:  ${SRC_IMAGE}"
    info "Driving: ${DRI_VIDEO}"
    info "Config:  ${cfg_path}"
    py_args=(--src_image "${SRC_IMAGE}" --dri_video "${DRI_VIDEO}" --cfg "${cfg_path}")
    [[ "${PASTE_BACK}" -eq 1 ]] && py_args+=(--paste_back)
    [[ "${USE_ANIMAL}" -eq 1 ]] && py_args+=(--animal)
    [[ "${USE_REALTIME}" -eq 1 ]] && py_args+=(--realtime)
  fi

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    run_cmd bash -c "cd $(printf '%q' "${REPO_DIR}") && $(printf '%q' "${VENV_PY}") ${target_script} $(printf '%q ' "${py_args[@]}")"
    return 0
  fi

  # Check if PyTorch has CUDA active; on NVIDIA RTX 30xx this runs upstream directly.
  # On CPU-only hosts, upstream BaseModel/FaceAnalysisModel unconditionally call
  # torch.cuda.current_device() / torch.cuda.current_stream() even in ONNX mode, so
  # we inject a tiny in-memory CPU shim without modifying any tracked repo files.
  local torch_has_cuda
  torch_has_cuda="$("${VENV_PY}" -c "import torch; print(1 if torch.cuda.is_available() else 0)")"

  if [[ "${torch_has_cuda}" -eq 1 ]]; then
    (cd "${REPO_DIR}" && "${VENV_PY}" "${target_script}" "${py_args[@]}")
  else
    info "Running in CPU-only ONNX compatibility mode (in-memory torch.cuda shim; upstream files untouched)..."
    (
      cd "${REPO_DIR}"
      "${VENV_PY}" - "${target_script}" "${py_args[@]}" <<'PYEOF'
import runpy
import sys
import torch

class _DummyStream:
    cuda_stream = 0

if not torch.cuda.is_available():
    torch.cuda.current_device = lambda: torch.device("cpu")
    torch.cuda.current_stream = lambda *args, **kwargs: _DummyStream()

script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
PYEOF
    )
  fi

  if [[ "${USE_WEBUI}" -eq 0 && "${USE_REALTIME}" -eq 0 ]]; then
    local latest_dir
    latest_dir="$(ls -1dt "${REPO_DIR}/results"/*/ 2>/dev/null | head -n 1 || true)"
    if [[ -n "${latest_dir}" ]]; then
      ok "Demo render complete! Output directory: ${latest_dir}"
      ls -lh "${latest_dir}"
    fi
  fi
}

# ------------------------------------------------------------------------------
# Docker + TensorRT mode (recommended 30+ FPS path on NVIDIA RTX 30xx)
# ------------------------------------------------------------------------------
run_docker_trt() {
  step "Setting up FasterLivePortrait with Docker + TensorRT (${DOCKER_IMAGE})"

  if [[ "${DRY_RUN}" -eq 1 ]] || ! docker image inspect "${DOCKER_IMAGE}" >/dev/null 2>&1; then
    info "Pulling Docker image ${DOCKER_IMAGE}..."
    run_cmd docker pull "${DOCKER_IMAGE}"
  else
    ok "Docker image already present locally: ${DOCKER_IMAGE}"
  fi

  local cfg_path="configs/trt_infer.yaml"
  [[ "${USE_MP}" -eq 1 ]] && cfg_path="configs/trt_mp_infer.yaml"

  local host_uid host_gid
  host_uid="$(id -u)"
  host_gid="$(id -g)"

  local -a docker_args=(
    run --rm --gpus=all --ipc=host
    -v "${REPO_DIR}:/root/FasterLivePortrait"
    -w /root/FasterLivePortrait
    -e "HF_REPO=${HF_REPO}"
    -e "USE_ANIMAL=${USE_ANIMAL}"
    -e "WITH_AUDIO=${WITH_AUDIO}"
    -e "SKIP_DEMO=${SKIP_DEMO}"
    -e "USE_WEBUI=${USE_WEBUI}"
    -e "USE_MP=${USE_MP}"
    -e "USE_REALTIME=${USE_REALTIME}"
    -e "PASTE_BACK=${PASTE_BACK}"
    -e "SRC_IMAGE=${SRC_IMAGE}"
    -e "DRI_VIDEO=${DRI_VIDEO}"
    -e "CFG_PATH=${cfg_path}"
    -e "WEBUI_PORT=${WEBUI_PORT}"
    -e "HOST_UID=${host_uid}"
    -e "HOST_GID=${host_gid}"
  )

  if [[ "${USE_WEBUI}" -eq 1 ]]; then
    docker_args+=(-p "${WEBUI_PORT}:${WEBUI_PORT}")
    info "WebUI will be served at http://localhost:${WEBUI_PORT}"
  fi

  # Forward webcam + X11 if --realtime is requested
  if [[ "${USE_REALTIME}" -eq 1 ]]; then
    [[ -e /dev/video0 ]] && docker_args+=(--device /dev/video0:/dev/video0)
    if [[ -n "${DISPLAY:-}" ]]; then
      docker_args+=(-e "DISPLAY=${DISPLAY}" -v /tmp/.X11-unix:/tmp/.X11-unix)
    fi
  fi

  # Inner script runs inside the TensorRT 8.x container:
  #   1. Syncs checkpoints from Hugging Face (idempotent)
  #   2. Builds missing TensorRT engines via upstream scripts/all_onnx2trt.sh
  #   3. Runs demo (run.py) or Gradio WebUI (webui.py)
  #   4. Fixes ownership of host-mounted checkpoints/ and results/ on exit
  local inner_script
  inner_script="$(cat <<'INEOF'
set -Eeuo pipefail
trap 'chown -R "${HOST_UID}:${HOST_GID}" checkpoints results 2>/dev/null || true' EXIT

mkdir -p checkpoints checkpoints/Kokoro-82M/voices

echo "==> [Container] Downloading/verifying ONNX checkpoints from ${HF_REPO}..."
python - <<'PYEOF'
import os, shutil
from huggingface_hub import snapshot_download

hf_repo = os.environ["HF_REPO"]
use_animal = os.environ["USE_ANIMAL"] == "1"
with_audio = os.environ["WITH_AUDIO"] == "1"

patterns = ["liveportrait_onnx/*"]
ignore_patterns = ["*.whl", "*.dll"]
if use_animal:
    patterns += ["liveportrait_animal_onnx/*", "liveportrait_animal_onnx_v1.1/*"]

snapshot_download(
    repo_id=hf_repo,
    local_dir="./checkpoints",
    allow_patterns=patterns,
    ignore_patterns=ignore_patterns,
)

if use_animal:
    v11 = "./checkpoints/liveportrait_animal_onnx_v1.1"
    dst = "./checkpoints/liveportrait_animal_onnx"
    if os.path.isdir(v11):
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(v11):
            sp, dp = os.path.join(v11, f), os.path.join(dst, f)
            if os.path.isfile(sp) and not os.path.exists(dp):
                shutil.copy2(sp, dp)

if with_audio:
    for rid, sub in [
        ("TencentGameMate/chinese-hubert-base", "chinese-hubert-base"),
        ("jdh-algo/JoyVASA", "JoyVASA"),
        ("hexgrad/Kokoro-82M", "Kokoro-82M"),
    ]:
        snapshot_download(repo_id=rid, local_dir=os.path.join("./checkpoints", sub))
PYEOF

if [[ ! -f "./checkpoints/liveportrait_onnx/warping_spade-fix.trt" || ! -f "./checkpoints/liveportrait_onnx/stitching_lip.trt" ]]; then
  echo "==> [Container] Compiling TensorRT engines via scripts/all_onnx2trt.sh (one-time per GPU)..."
  bash scripts/all_onnx2trt.sh
else
  echo "[ OK ] Human TensorRT engines already present."
fi

if [[ "${USE_ANIMAL}" -eq 1 && ! -f "./checkpoints/liveportrait_animal_onnx/warping_spade-fix-v1.1.trt" ]]; then
  echo "==> [Container] Compiling animal TensorRT engines via scripts/all_onnx2trt_animal.sh..."
  bash scripts/all_onnx2trt_animal.sh
fi

if [[ "${SKIP_DEMO}" -eq 1 ]]; then
  echo "[ OK ] Container setup & TensorRT engine build complete (--skip-demo)."
  exit 0
fi

if [[ "${USE_WEBUI}" -eq 1 ]]; then
  echo "==> [Container] Launching Gradio WebUI on 0.0.0.0:${WEBUI_PORT}..."
  mp_flag=()
  [[ "${USE_MP}" -eq 1 ]] && mp_flag+=(--use_mp)
  exec python webui.py --mode trt --host_ip 0.0.0.0 --port "${WEBUI_PORT}" "${mp_flag[@]}"
else
  echo "==> [Container] Running TensorRT MVP demo: ${SRC_IMAGE} + ${DRI_VIDEO}"
  args=(--src_image "${SRC_IMAGE}" --dri_video "${DRI_VIDEO}" --cfg "${CFG_PATH}")
  [[ "${PASTE_BACK}" -eq 1 ]] && args+=(--paste_back)
  [[ "${USE_ANIMAL}" -eq 1 ]] && args+=(--animal)
  [[ "${USE_REALTIME}" -eq 1 ]] && args+=(--realtime)
  python run.py "${args[@]}"
fi
INEOF
)"

  step "Running container setup & quick-start workflow"
  run_cmd docker "${docker_args[@]}" "${DOCKER_IMAGE}" bash -c "${inner_script}"

  if [[ "${DRY_RUN}" -eq 0 && "${SKIP_DEMO}" -eq 0 && "${USE_WEBUI}" -eq 0 && "${USE_REALTIME}" -eq 0 ]]; then
    local latest_dir
    latest_dir="$(ls -1dt "${REPO_DIR}/results"/*/ 2>/dev/null | head -n 1 || true)"
    if [[ -n "${latest_dir}" ]]; then
      ok "TensorRT demo complete! Output directory: ${latest_dir}"
      ls -lh "${latest_dir}"
    fi
  fi
}

# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
main() {
  parse_args "$@"
  detect_hardware
  ensure_system_deps
  ensure_repo

  case "${RESOLVED_MODE}" in
    docker-trt)
      run_docker_trt
      ;;
    trt)
      ensure_python_venv
      install_native_deps
      download_checkpoints_native
      build_trt_engines_native
      run_native_mvp
      ;;
    onnx)
      ensure_python_venv
      install_native_deps
      download_checkpoints_native
      run_native_mvp
      ;;
  esac

  printf "\n"
  ok "All done!"
  if [[ "${USE_WEBUI}" -eq 0 ]]; then
    info "Next steps:"
    info "  Re-run with your own media:  bash ${REPO_DIR}/quickstart.sh --src <portrait.jpg> --dri <driving.mp4>"
    info "  Launch Gradio WebUI:         bash ${REPO_DIR}/quickstart.sh --webui"
    info "  Animal mode demo:            bash ${REPO_DIR}/quickstart.sh --animal"
  fi
}

main "$@"
