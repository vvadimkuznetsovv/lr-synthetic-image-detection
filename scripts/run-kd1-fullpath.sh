#!/bin/bash
# Статья 1 КД: обратное плечо, факторный опыт, одинаковый коэффициент уменьшения, другие подлинные.
# Подготовка – процессор, затем очередь на картах, затем LR-системы и сводка.
#   bash scripts/run-kd1-fullpath.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
I=$D/interp
F=$D/features
FN=$F/no_resize
FE=$F/equal_factor
FX=$F/factorial
FH=$F/h0
RR=$D/runs
R=$RR/kd1_v3
O=$R/reverse
export PYTHONIOENCODING=utf-8
mkdir -p $FE $FX $FH $O/base $O/nr $R/equal_factor $R/review
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES="" python scripts/prepare_kd1_controls.py --mode ef --kind ntire --index $I/prepared_768/index.csv --out $I/prepared_768_ef --procs 24 | tail -n 1
CUDA_VISIBLE_DEVICES="" python scripts/prepare_kd1_controls.py --mode ef --kind openfake --index $I/openfake_768/index.csv --out $I/openfake_768_ef --procs 24 | tail -n 1
CUDA_VISIBLE_DEVICES="" python scripts/prepare_kd1_controls.py --mode h0 --out $I/h0_768 --procs 24 | tail -n 1
echo "=== подготовка готова $(date)"
for v in base nr; do
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python scripts/kd1_reverse.py --detector clip --variant $v --reps 3 --jobs 24 --out $O/$v > $O/clip_$v.log 2>&1 || echo "ОШИБКА reverse clip $v"
done
echo "=== обратное плечо CLIP-ЛК готово $(date)"
P=$I/prepared_768; K=$I/openfake_768; PN=$I/prepared_768_nr; KN=$I/openfake_768_nr; PE=$I/prepared_768_ef; KE=$I/openfake_768_ef
BASE_W=$RR/strong_resnet50_v2.pt; NR_W=$RR/strong_resnet50_nr.pt
Q=$R/fullpath_queue.txt
: > "$Q"
{
    echo "python scripts/train_strong_detector.py --prepared $PN --openfake $KN --epochs 4 --save-model $NR_W --extra h0=$I/h0_768 --out $FX/strong_nr_on_nr.npz > $R/fp_strong_nr.log 2>&1"
    echo "python scripts/extract_image_features.py --root $PE --out $FE/prepared_768_qg.npz > $R/fp_feat_pe.log 2>&1"
    echo "python scripts/extract_image_features.py --root $KE --out $FE/openfake_768_qg.npz > $R/fp_feat_ke.log 2>&1"
    echo "python scripts/extract_image_features.py --root $I/h0_768 --out $FH/h0_qg.npz > $R/fp_feat_h0.log 2>&1"
    echo "python scripts/train_strong_detector.py --prepared $PE --openfake $KE --epochs 4 --out $FE/strong_scores.npz > $R/fp_strong_ef.log 2>&1"
    echo "python scripts/train_strong_detector.py --load-model $BASE_W --prepared $PN --openfake $KN --out $FX/strong_base_on_nr.npz > $R/fp_strong_b_n.log 2>&1"
    echo "python scripts/train_strong_detector.py --load-model $BASE_W --prepared $P --openfake $K --extra h0=$I/h0_768 --out $FH/strong_base.npz > $R/fp_strong_h0.log 2>&1"
    for det in commfor clipdet bfree; do
        echo "python scripts/score_external_detectors.py --prepared $PE --openfake $KE --detectors $det --out-dir $FE --batch 16 > $R/fp_ef_$det.log 2>&1"
        echo "python scripts/score_external_detectors.py --own $I/h0_768 --detectors $det --out-dir $FH --batch 8 > $R/fp_h0_$det.log 2>&1"
    done
    echo "python scripts/score_external_detectors.py --prepared $PE --openfake $KE --detectors corvi --out-dir $FE --batch 4 > $R/fp_ef_corvi.log 2>&1"
    echo "python scripts/score_external_detectors.py --own $I/h0_768 --detectors corvi --out-dir $FH --batch 2 > $R/fp_h0_corvi.log 2>&1"
    for v in base nr; do
        for rep in 0 1 2; do
            for k in $(seq 0 11); do
                echo "python scripts/kd1_reverse.py --detector resnet --variant $v --fold $k --rep $rep --out $O/$v > $O/resnet_${v}_${k}_r$rep.log 2>&1"
            done
        done
    done
} > "$Q"
echo "заданий на картах: $(wc -l < "$Q")"
card_free() { [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 20000 ]; }
worker() {
    local g=$1 line
    while :; do
        until card_free "$g"; do sleep 60; done
        line=$(flock "$Q.lock" bash -c "head -n 1 '$Q'; sed -i 1d '$Q'")
        [ -z "$line" ] && break
        echo "[$g] $(date +%H:%M) $line" | cut -c1-120
        CUDA_VISIBLE_DEVICES=$g bash -c "$line" || echo "[$g] ОШИБКА: $line"
    done
}
for g in 0 1 2 3; do worker "$g" & done
wait
# веса варианта без уменьшения на основных данных – только когда они уже сохранены
CUDA_VISIBLE_DEVICES=0 python scripts/train_strong_detector.py --load-model $NR_W --prepared $P --openfake $K --out $FX/strong_nr_on_base.npz > $R/fp_strong_n_b.log 2>&1 || echo "ОШИБКА nr_on_base"
python - <<'PY'
import os
import numpy as np
d = np.load(os.path.join(os.environ.get("LRSID_DATA", "data"), "features/factorial/strong_nr_on_nr.npz"), allow_pickle=False)
np.savez_compressed(os.path.join(os.environ.get("LRSID_DATA", "data"), "features/h0/strong_nr.npz"), **{k: d[k] for k in d.files if k.startswith("h0_")})
PY
echo "=== карты готовы $(date)"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for det in crop strong commfor clipdet corvi bfree; do
    case $det in crop) A="--mode crop" ;; *) A="--scores-npz $FE/${det}_scores.npz" ;; esac
    mkdir -p $R/equal_factor/$det
    python scripts/e_kd1_generator_shift.py --train-npz $FE/prepared_768_qg.npz --openfake-npz $FE/openfake_768_qg.npz $A --calibrator iso --out $R/equal_factor/$det > $R/equal_factor/$det/log_iso.txt 2>&1 &
done
wait
python scripts/kd1_reverse.py --summary --out $O > $O/summary.md 2>&1
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python scripts/kd1_review_calc2.py --runs $RR --out $R/review/calc2.md > $R/review/calc2.log 2>&1
echo "=== готово $(date)"
