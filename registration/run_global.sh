#!/bin/bash

# sample="202205_CH1_u8_25_preprocessed"
sample=$1
echo ${sample}
outdir=$2
gpu=$3

if [ ! -d "${outdir}" ]; then
    mkdir -p "${outdir}"
fi

cp $(readlink -f "$0") $outdir


module load gcc openblas cuda/10.0 opencv/3.4.1

#<<global_registration.exe>> config
# -f fixed_image
# -m moving_image
# -c recentered_image_pad_scr_image (if you select "rpm")
# -d moving_image_threshold (if less than the given threshold,then the pixel value = 0. The default is 30)
# -l the x-axis/y-axis/z-axispadding size of the target image
# -p <registration_methods>，a:affine, r:rpm，f:ffd, example:a+f,r+f (It is recommended that you only need to select one option in "affine" and "rpm")
# -o the result save path
# -u <gpu mode>,0:gpu_off,1:gpu_on

time /GPFS/yuezhifeng_lab_permanent/yaojingyi/mBrainAligner/binary/linux_bin/global_registration  \
-f /GPFS/yuezhifeng_lab_permanent/yaojingyi/mBrainAligner/target/25um/ \
-m ${sample}  \
-p r+f+n \
-o ${outdir}/ \
-d 1 \
-l 0+0+0 \
-u ${gpu}| tee ${outdir}/global_registration.log

