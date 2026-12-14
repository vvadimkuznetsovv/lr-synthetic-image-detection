#!/bin/bash
# Статья 1 КД, доработка по рецензиям (r1, 12.2026): числа для варианта без уменьшения, который становится основным.
# Только процессор, по сохранённым оценкам и LR; данные только читаются, результаты – в $LRSID_DATA/runs/kd1_r1/out.
#   1) kd1_r1_nr.py: интервалы и худшие случаи, равенство дисперсий, поправки с ELUB и без, доля OpenFake в H₁;
#   2) калибровка на объединённой выборке без уменьшения: контрольные варианты таблицы 5 (подлинные OpenFake, без
#      семейства, другой тип доступа, 140 изображений от одного и от всех генераторов, выборка из изображений авторов –
#      только у CLIP-ЛК: оценки остальных детекторов по изображениям авторов без уменьшения не получались).
# Каталог депозита – LRSID_DEPOSIT (по умолчанию $LRSID_DATA/deposit).
# Запуск:
#   nice -n 19 bash scripts/run-kd1-r1-nr.sh
set -u
cd "$(dirname "$0")/.."
D="${LRSID_DATA:-data}"
FN=$D/features/no_resize
O=$D/runs/kd1_r1/out
P=$O/pooled_nr
mkdir -p "$O" "$P"
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "=== начало $(date)"
python scripts/kd1_r1_nr.py --runs $D/runs --deposit "${LRSID_DEPOSIT:-$D/deposit}" --out $O --only rob,binorm,elub,share --jobs 12 > $O/kd1_r1_nr.log 2>&1 &
MAIN=$!
PC="python scripts/e_kd1_pooled_calibration.py --train-npz $FN/prepared_768_qg.npz --openfake-npz $FN/openfake_768_qg.npz --calibrator iso --out $P"
for det in crop strong commfor clipdet corvi bfree; do
    case $det in crop) A="--mode crop" ;; *) A="--scores-npz $FN/${det}_scores.npz" ;; esac
    PIDS=""
    $PC $A --add-reals > $P/log_reals_$det.txt 2>&1 & PIDS="$PIDS $!"
    $PC $A --exclude family > $P/log_family_$det.txt 2>&1 & PIDS="$PIDS $!"
    $PC $A --exclude access > $P/log_access_$det.txt 2>&1 & PIDS="$PIDS $!"
    $PC $A --total-fakes 140 --single --n-rep 20 > $P/log_single_$det.txt 2>&1 & PIDS="$PIDS $!"
    $PC $A --total-fakes 140 --n-pool 35 --n-rep 1 > $P/log_curve_$det.txt 2>&1 & PIDS="$PIDS $!"
    wait $PIDS
    echo "=== $det готов $(date)"
done
OWN=""
for p in full e0 e0new late lumina2 omnigen flux2dev2k; do OWN="$OWN --own-npz $FN/own_kd3_${p}_768_qg.npz"; done
$PC --mode crop --pool own $OWN > $P/log_ownpool_crop.txt 2>&1
wait $MAIN
grep -l "Traceback\|Error" $P/log_*.txt $O/kd1_r1_nr.log && echo "=== есть ошибки – см. логи"
echo "=== готово $(date)"
