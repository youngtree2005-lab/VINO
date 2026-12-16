#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p cache weights logs
checkout() {
  if [[ ! -d "$1" ]]; then git clone --no-checkout "$2" "$1"; fi
  git -C "$1" checkout --detach "$3"
}
checkout upstream https://github.com/AdrianKruse/VINO.git 16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2
checkout Volt https://github.com/YilmazKadir/Volt.git 8dcd608a4d9e75e17005b85c65f8517f2cf9be50
checkout scenefun3d https://github.com/SceneFun3D/scenefun3d.git e37c166fb142f7224a276b0ae30b24e7b3b84eff

if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12 .venv; fi
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match -r exp/requirements-lock.txt
wheel=flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
curl --retry 3 -fLsS -C - -o "cache/$wheel" \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/$wheel"
echo "61ab39b7038d6a05cb97664f3481a92ced300d11aa14529ae3b675300a99f5e6  cache/$wheel" | sha256sum -c
uv pip install --python .venv/bin/python --no-deps "cache/$wheel"

base="${HF_ENDPOINT:-https://huggingface.co}"
weight() {
  if [[ ! -f "weights/$1.pth" ]]; then
    curl --retry 4 -fsSL -C - -o "weights/$1.partial" "$base/$2"
    echo "$3  weights/$1.partial" | sha256sum -c
    mv "weights/$1.partial" "weights/$1.pth"
  fi
  echo "$3  weights/$1.pth" | sha256sum -c
}
weight stage2 adrkruse/VINO/resolve/main/vino_indoor_stage2.pth 1192df183ea845e1c04aed732c1612f1a0d57997c9630398992bede3ff2d4fb4
weight stage1 adrkruse/VINO/resolve/main/vino_indoor_stage1.pth 9697c0580e99edeff6303c9f2a5a0a134108cd6ab6df563857317f7185fe3995
weight volt KadirYilmaz/Volt/resolve/main/Volt_experiments/joint_training_base/scannet200/model/model_last.pth d080506e6135c20f571b1bfaf240f97a6b88dba4825484f37ae7cd4091b2fbd8

