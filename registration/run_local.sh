#!/bin/bash

globaldir=$1
outdir=${globaldir}
gpu=$2

cfg_file=/GPFS/yuezhifeng_lab_permanent/yaojingyi/mBrainAligner/config/fMOST_withou_seg_config.txt
# cfg_file=/home/yuezhifeng_lab/yaojingyi/DATA/registration/local_config.txt

cp $(readlink -f "$0") $outdir
cp $cfg_file $outdir

module load gcc openblas cuda/10.0 opencv/3.4.1

#<<local_registration.exe>> config
# -p <Algorithm config file>, If the user uses the registration sample data, the interface needs to provide the user with four modes of registration (fMOST,LSFM,VISoR,MRI), 
#                                and the corresponding config file is (the file name is fixed) :fMOST_config.txt,LSFM_config.txt,VISoR_config.txt,MRI_config.txt
#                                If the user is registering with private data, we need to generate "...txt" file (see fmost_config.txt file).
# -s <global_result_image>  The file name is fixed. If the result save path is "result/fMOST/", 
#                           then "-s" is "result/fMOST/global.v3draw".
# -m <fmost_segmentation_result> If you don't have segmentation result, you can still choose "Select_modal=0", but this parameter is not entered.
# -l <landmarks_file_path> example: "high_landmarks.txt" "middle_landmarks.txt" "low_landmarks.txt" 
# -o the result save path
# -u <gpu mode>,0:gpu_off,1:gpu_on  If your runtime environment does not have GPU, please select "0"

time /GPFS/yuezhifeng_lab_permanent/yaojingyi/mBrainAligner/binary/linux_bin/local_registration \
-p $cfg_file \
-s ${globaldir}/global.v3draw \
-l /GPFS/yuezhifeng_lab_permanent/yaojingyi/mBrainAligner/target/25um/target_landmarks/high_landmarks.marker \
-g /GPFS/yuezhifeng_lab_permanent/yaojingyi/mBrainAligner/target/25um/ \
-o ${outdir}/ \
-u ${gpu} | tee ${outdir}/local_registration.log

