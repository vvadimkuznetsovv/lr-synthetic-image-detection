#!/bin/bash
# Статья 1 КД: пересчёт после удаления модели nano-banana из OpenFake и исправления реестра ERNIE-Image.
# Только процессор. Прежние результаты – в каталоге before_review_1102.
#   bash scripts/run-kd1-review-fix.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
F=$D/features
FN=$F/no_resize
RR=$D/runs
R=$RR/kd1_v3
B=$RR/before_review_1102
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
if [ ! -d "$B" ]; then
    mkdir -p "$B/kd1_v3/no_resize"
    cp -a $RR/kd1_pooled "$B/"; cp -a $RR/kd1_robustness "$B/"; cp -a $RR/kd1_resample "$B/" 2>/dev/null
    cp -a $R/pooled_raw $R/pooled $R/baselines $R/baselines_nr $R/resample_cal "$B/kd1_v3/"
    for det in crop strong commfor clipdet corvi bfree; do mkdir -p "$B/kd1_v3/no_resize/$det"; cp -a $R/no_resize/$det/pooled_* "$B/kd1_v3/no_resize/$det/"; done
fi
Q=$R/review_jobs.txt
: > "$Q"
A_of() { case $1 in crop) echo "--mode crop" ;; strong) echo "--scores-npz $F/strong_scores_v2all.npz" ;; *) echo "--scores-npz $F/${1}_scores.npz" ;; esac; }
P="python scripts/e_kd1_pooled_calibration.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz"
for det in crop strong commfor clipdet corvi bfree; do
    A=$(A_of $det)
    if [ "$det" = bfree ]; then OWN=""; else OWN=""; fi
    [ $det = crop ] && for p in full e0 e0new late lumina2 omnigen flux2dev2k; do OWN="$OWN --own-npz $F/own_kd3_${p}_768_qg.npz"; done
    for cal in iso platt; do
        echo "$P $A --calibrator $cal --dump-lr --out $R/pooled_raw > $R/pooled_raw/log_${det}_${cal}.txt 2>&1" >> "$Q"
        echo "$P $A $OWN --calibrator $cal --pool own --dump-lr --out $R/pooled_raw > $R/pooled_raw/log_ownpool_${det}_${cal}.txt 2>&1" >> "$Q"
        echo "$P $A --calibrator $cal --add-reals --dump-lr --out $R/pooled > $R/pooled/log_reals_${det}_${cal}.txt 2>&1" >> "$Q"
        for ex in model family access; do
            S=$([ $ex = model ] || echo _$ex)
            echo "$P $A --calibrator $cal --exclude $ex --dump-lr --out $RR/kd1_pooled > $RR/kd1_pooled/log_${det}${S}_${cal}.txt 2>&1" >> "$Q"
        done
        for ex in model family; do
            S=$([ $ex = model ] || echo _$ex)
            echo "$P $A $OWN --calibrator $cal --exclude $ex --pool own --dump-lr --out $RR/kd1_pooled > $RR/kd1_pooled/log_ownpool_${det}${S}_${cal}.txt 2>&1" >> "$Q"
            echo "$P $A --calibrator $cal --exclude $ex --n-pool 1 3 10 25 --n-rep 5 --out $RR/kd1_pooled > $RR/kd1_pooled/log_curve_${det}${S}_${cal}.txt 2>&1" >> "$Q"
        done
        if [ "$det" != bfree ]; then
            echo "$P $A --calibrator $cal --total-fakes 140 --n-pool 1 3 10 25 35 --n-rep 20 --out $R/pooled > $R/pooled/log_curve_${det}_${cal}.txt 2>&1" >> "$Q"
            echo "$P $A --calibrator $cal --total-fakes 140 --single --n-rep 20 --out $R/pooled > $R/pooled/log_single_${det}_${cal}.txt 2>&1" >> "$Q"
        fi
        echo "python scripts/kd1_v3_resample_cal.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz --reps 50 --out $R/resample_cal $A --calibrator $cal > $R/resample_cal/log_${det}_${cal}.txt 2>&1" >> "$Q"
        case $det in crop) AN="--mode crop" ;; *) AN="--scores-npz $FN/${det}_scores.npz" ;; esac
        echo "python scripts/e_kd1_pooled_calibration.py --train-npz $FN/prepared_768_qg.npz --openfake-npz $FN/openfake_768_qg.npz $AN --calibrator $cal --out $R/no_resize/$det > $R/no_resize/$det/log_pool_$cal.txt 2>&1" >> "$Q"
    done
done
echo "=== задания: $(wc -l < "$Q"), старт $(date)"
xargs -P 44 -I{} bash -c "{}" < "$Q"
echo "=== выборки готовы $(date)"
grep -l "Traceback" $R/pooled_raw/log_* $R/pooled/log_* $RR/kd1_pooled/log_* $R/resample_cal/log_* $R/no_resize/*/log_pool_* && echo "=== есть ошибки"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for name in "CLIP-классификатор" "ResNet-50" "Community Forensics" "Corvi 2023" "CLIP-детектор" "B-Free"; do
    python scripts/kd1_v3_baselines.py --runs $RR --out $R/baselines --only "$name" > "$R/baselines_${name// /_}.log" 2>&1 &
    python scripts/kd1_v3_baselines.py --runs $RR --out $R/baselines_nr --variant nr --only "$name" > "$R/baselines_nr_${name// /_}.log" 2>&1 &
done
wait
echo "=== способы исправления готовы $(date)"
python scripts/kd1_robustness.py --runs $RR --out $RR/kd1_robustness > $R/review_robustness.log 2>&1
python scripts/kd1_v3_procedure.py --runs $RR > $R/procedure.md
python scripts/kd1_resample_check.py --out $RR/kd1_resample > $R/review_resample.log 2>&1
echo "=== готово $(date)"
