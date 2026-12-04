# Environment for the AMI ERDA order jobs (lepinet-ami-*), embedded into the batch script by ucloud-api.
# cwd = /work/ami_erda: a staged folder (dev/115, dev/123, dev/124, a release, the ERDA work lists, lepinet's
# pyproject.toml / uv.lock), not the repo. Dependencies only, from lepinet's lock (torch 2.12.1+cu130, timm).
set -x
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export UV_CACHE_DIR=/tmp/uv-cache UV_PROJECT_ENVIRONMENT=/tmp/venv
cd /work/ami_erda
uv sync --no-dev --frozen --extra timm --no-install-project --python 3.14
# shellcheck disable=SC1091
source /tmp/venv/bin/activate
python - <<'PY' || exit 1
import torch, timm, torchvision
assert torch.cuda.is_available(), "no GPU"
print(torch.__version__, torchvision.__version__, timm.__version__, torch.cuda.get_device_name(0),
      round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")
PY
