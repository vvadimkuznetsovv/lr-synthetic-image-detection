#!/usr/bin/env bash
# NTIRE-2026 (МГУ) с Hugging Face → $LRSID_DATA/raw/ntire2026/{train,val}.
# Докачка при обрыве – автоматическая (hf download). После скачивания sha256 каждого
# архива сверяется с тем, что хранит Hugging Face, и пишется manifest.json.
# Запуск:  bash scripts/fetch-ntire.sh    (лучше в tmux – около двух часов)
set -euo pipefail
export HF_XET_HIGH_PERFORMANCE=1
DST="${LRSID_DATA:-data}/raw/ntire2026"
mkdir -p "$DST"
for part in train val; do
  echo "== $part: $(date -u '+%F %T') UTC"
  hf download "deepfakesMSU/NTIRE-RobustAIGenDetection-$part" --repo-type dataset --local-dir "$DST/$part"
done
echo "== проверка sha256 и манифест: $(date -u '+%F %T') UTC"
python - "$DST" <<'PY'
import sys, os, json, hashlib, datetime
from huggingface_hub import HfApi
dst = sys.argv[1]; api = HfApi(); manifest = {"source": "huggingface.co/deepfakesMSU", "downloaded": datetime.datetime.utcnow().isoformat() + "Z",
    "license": "в карточке набора не указана", "files": []}
bad = 0
for part in ("train", "val"):
    info = api.dataset_info(f"deepfakesMSU/NTIRE-RobustAIGenDetection-{part}", files_metadata=True)
    for s in info.siblings:
        path = os.path.join(dst, part, s.rfilename)
        if not os.path.exists(path): print("  НЕТ ФАЙЛА:", path); bad += 1; continue
        rec = {"part": part, "file": s.rfilename, "size": os.path.getsize(path)}
        if s.lfs and s.lfs.sha256:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
            rec["sha256"] = h.hexdigest(); rec["ok"] = (h.hexdigest() == s.lfs.sha256)
            if not rec["ok"]: bad += 1
            print(f"  {part}/{s.rfilename}: {rec['size']/2**30:6.2f} ГиБ  sha256 {'OK' if rec['ok'] else 'НЕ СОВПАЛ'}")
        manifest["files"].append(rec)
json.dump(manifest, open(os.path.join(dst, "manifest.json"), "w"), ensure_ascii=False, indent=2)
print("расхождений:", bad)
PY
echo "ГОТОВО $(date -u '+%F %T') UTC"; du -sh "$DST"
