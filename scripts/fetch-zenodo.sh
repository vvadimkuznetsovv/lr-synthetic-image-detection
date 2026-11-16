#!/usr/bin/env bash
# Скачивание записи Zenodo с проверкой md5 из карточки и записью manifest.json.
# Запуск:  bash scripts/fetch-zenodo.sh <id записи> <каталог>
#   Synthbuster:   bash scripts/fetch-zenodo.sh 10066460 $LRSID_DATA/raw/synthbuster
#   OpenForensics: bash scripts/fetch-zenodo.sh 5528418  $LRSID_DATA/raw/openforensics
set -euo pipefail
REC="${1:?id записи}"; DST="${2:?каталог}"
mkdir -p "$DST"; cd "$DST"
curl -sf "https://zenodo.org/api/records/$REC" > record.json
python3 - <<'PY'
import json, datetime
r = json.load(open("record.json"))
print("запись:", r["metadata"]["title"]); print("лицензия:", r["metadata"].get("license", {}).get("id"))
with open("files.txt", "w") as f:
    for x in r["files"]:
        f.write(f'{x["links"]["self"]}\n  out={x["key"]}\n  checksum={x["checksum"].replace("md5:", "md5=")}\n')
        print(f'  {x["key"]}: {x["size"]/2**30:.2f} ГиБ')
json.dump({"source": f"zenodo.org/records/{r['id']}", "title": r["metadata"]["title"], "license": r["metadata"].get("license", {}).get("id"),
           "downloaded": datetime.datetime.utcnow().isoformat() + "Z",
           "files": [{"file": x["key"], "size": x["size"], "md5": x["checksum"].replace("md5:", "")} for x in r["files"]]},
          open("manifest.json", "w"), ensure_ascii=False, indent=2)
PY
aria2c -c -x8 -s8 --file-allocation=none --check-integrity=true -i files.txt --log=aria2.log --log-level=notice --console-log-level=warn --summary-interval=60
echo "ГОТОВО $(date -u '+%F %T') UTC"; du -sh .
