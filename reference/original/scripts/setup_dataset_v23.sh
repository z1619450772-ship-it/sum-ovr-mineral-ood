#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_ROOT="${PROJECT_ROOT}/dataset_v23"
RAW_73="${DATA_ROOT}/73minerals_screening"

if [[ ! -d "${RAW_73}" ]]; then
  echo "缺少上传目录：${RAW_73}" >&2
  echo "请先把 73minerals_screening 上传到该路径。" >&2
  exit 1
fi

mkdir -p "${DATA_ROOT}/Train_OOD"

ln -sfn ../dataset_v22/ID "${DATA_ROOT}/ID"
ln -sfn ../dataset_v22/Test_OOD "${DATA_ROOT}/Test_OOD"

declare -A TRAIN_SOURCES=(
  [Apatite]="Apatite"
  [Barite]="Barite(Baryte)"
  [Dolomite]="Dolomite"
  [Molybdenite]="Molybdenite"
  [Muscovite]="Muscovite"
  [Rutile]="Rutile"
  [Spinel]="Spinel"
  [Titanite]="Titanite"
  [Vesuvianite]="Vesuvianite"
  [Zircon]="Zircon"
)

for dst in "${!TRAIN_SOURCES[@]}"; do
  src="${RAW_73}/${TRAIN_SOURCES[${dst}]}"
  if [[ ! -d "${src}" ]]; then
    echo "73minerals 中缺少目录：${src}" >&2
    exit 1
  fi
  ln -sfn "../73minerals_screening/${TRAIN_SOURCES[${dst}]}" "${DATA_ROOT}/Train_OOD/${dst}"
done

echo "dataset_v23 目录和符号链接已就绪："
find "${DATA_ROOT}" -maxdepth 2 -type l -printf '%p -> %l\n' | sort

