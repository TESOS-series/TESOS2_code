#!/bin/bash
#SBATCH --job-name=reg     # job name
#SBATCH --output=/home/yuezhifeng_lab/yaojingyi/DATA/registration/zhaohu/%x_%j.out               # stdout log
#SBATCH --error=/home/yuezhifeng_lab/yaojingyi/DATA/registration/zhaohu/%x_%j.err                # stderr log
#SBATCH --ntasks=1                        # single task (one program instance)
#SBATCH -p q_gpu_c
#SBATCH -q high
#SBATCH --gres=gpu:1


# -p q_gpu_c
# -q high
# --gres=gpu:1

# -p q_fat,q_fat_2
# -q high
# -c 64 

# Run registration pipeline
sample_root=/GPFS/yuezhifeng_lab_permanent/share/zhaohu_lab/wangjiayu/from_yaojingyi
output_root=/GPFS/yuezhifeng_lab_permanent/share/zhaohu_lab/wangjiayu/from_yaojingyi/
sample_id=$1
echo $sample_id
img_name=img.v3draw


if [ "$SLURM_JOB_PARTITION" = "q_gpu_c" ]; then
    gpu=1
else
    gpu=0
fi

echo $SLURM_JOB_PARTITION
echo $gpu

# sh /home/yuezhifeng_lab/yaojingyi/DATA/registration/run_global_manually.sh ${sample_root}/${sample_id} ${img_name} ${output_root}/${sample_id}/_results/ ${gpu}

sh /home/yuezhifeng_lab/yaojingyi/DATA/registration/run_global.sh ${sample_root}/${sample_id}/${img_name} ${output_root}/${sample_id}/_results/ ${gpu}
sh /home/yuezhifeng_lab/yaojingyi/DATA/registration/run_local.sh ${output_root}/${sample_id}/_results/ ${gpu}

# sh /home/yuezhifeng_lab/yaojingyi/DATA/registration/run_local_special.sh ${output_root}/${sample_id}/_results/ ${gpu}