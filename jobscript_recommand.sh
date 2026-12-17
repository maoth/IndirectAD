#!/bin/bash

#SBATCH -J test_revisit
#SBATCH -p gpu
#SBATCH --mail-type=ALL
#SBATCH --mail-user=tianmao@iu.edu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH -A r00067

module load conda/26.3.2
conda activate indirectad
cd revisit_adv_rec-master
python - <<'PY'
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
PY
export PYTHONWARNINGS="ignore::UserWarning"
SEED=$(od -An -N4 -tu4 < /dev/urandom | tr -d '[:space:]')
echo "Seed = $SEED"
python3 -u generate_attack.py -dataset books -att_type WRMF_SGD -pop upper -cut_ratio 50 -unroll 1 -cluster 0 -seed "$SEED"
#python3 -u global_cooccurrence_detector.py --fake_glob './outputs/detectors5/detector_fake_books_*.npz' --output_csv global_cooccurrence_summary5.csv --user_scores_dir ./outputs/user_profile_scores5


