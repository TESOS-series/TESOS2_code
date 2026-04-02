#!/bin/bash
# 
#
# <<swc_registration.exe>> config
# <the path to input file>
# -C <input_atlas_marker> input _RPM_tar.marker file full name.
# -M <input_Manual_marker>	input _RPM_sub.marker file full name.
# -o <input_original_swc>	input original swc file full name.
# -T <input_tar_auto_marker>  input ori_local_registered_tar.marker file full name.
# -S <input_brain_auto_marker>     input ori_local_registered_sub.marker file full name.
# -d <input_FFD_grid>  input _FFD_grid.swc file full name. If FFD is included in the brain registration, add it.
# <the size to resample/stripmove brain image>
# -x <resample image size_x>   original image sample reduction x.
# -y <resample image size_y>   original image sample reduction y.
# -z <resample image size_z>   original image sample reduction z.
# <template brain size; default [528 320 456] matches template volume "CCF_u8_xpad.v3draw" in common mouse atlas workflows>
# -a <average_template image size_x>   input average_template brain image size_x.
# -b <average_template image size_y>   input average_template brain image size_y.
# -c <average_template image size_z>   input average_template brain image size_z.
# <the path to output swc file>
# -r <out_resample_swc>    output resample_swc file full name.
# -g <out_RPM_swc>     output RPM_swc file full name.
# -f <out_FFD_swc>		output FFD_swc file full name.
# -s <out_stps_swc>     output stps_swc file full name.

module load gcc openblas cuda/10.0 opencv/3.4.1

neuron_id=$1
sample_name=$2
mode=$3

work_dir="/GPFS/yuezhifeng_lab_permanent/yaojingyi/mBrainAligner"
input_dir="/GPFS/yuezhifeng_lab_permanent/share/zhaohu_lab/wangjiayu/from_yaojingyi"

if [ "$mode" = "soma" ]; then
    out_dir="/GPFS/yuezhifeng_lab_permanent/share/zhaohu_lab/wangjiayu/from_yaojingyi/${sample_name}/_results/soma_results"
    dir_name="soma_25um"
elif [ "$mode" = "neuron" ]; then
    out_dir="/GPFS/yuezhifeng_lab_permanent/share/zhaohu_lab/wangjiayu/from_yaojingyi/${sample_name}/_results/swc_results"
    dir_name="swc_25um"
elif [ "$mode" = "spine" ]; then
    out_dir="/GPFS/yuezhifeng_lab_permanent/share/zhaohu_lab/wangjiayu/from_yaojingyi/${sample_name}/_results/spine_results"
    dir_name="spine_25um"
else
    echo "WRONG MODE ERROR !!"
fi

if [ ! -d "$out_dir" ]; then
    mkdir -p "$out_dir"
fi

if [ ! -f "${input_dir}/${sample_name}/_results/img_RPM_tar.marker" ];then
    echo "global_manually"
    time ${work_dir}/swc_registration/binary/linux_bin/swc_registration \
    -C ${input_dir}/${sample_name}/ccf.marker \
    -M ${input_dir}/${sample_name}/img.marker \
    -o ${input_dir}/${sample_name}/${dir_name}/${neuron_id}.swc \
    -T ${input_dir}/${sample_name}/_results/semi/result/tar.marker  \
    -S ${input_dir}/${sample_name}/_results/semi/result/sub.marker  \
    -x 1 -y 1 -z 1 -a 528 -b 320 -c 456 \
    -r ${out_dir}/${neuron_id}_resample_data.swc \
    -g ${out_dir}/${neuron_id}_global_data.swc \
    -f ${out_dir}/${neuron_id}_FFD_data.swc \
    -s ${out_dir}/${sample_name}_${neuron_id}.swc \
    | tee ${out_dir}/${neuron_id}_swc_registration.log
else
    echo "global_automatically"
    time ${work_dir}/swc_registration/binary/linux_bin/swc_registration \
    -C ${input_dir}/${sample_name}/_results/img_RPM_tar.marker \
    -M ${input_dir}/${sample_name}/_results/img_RPM_sub.marker \
    -o ${input_dir}/${sample_name}/${dir_name}/${neuron_id}.swc \
    -T ${input_dir}/${sample_name}/_results/semi/result/tar.marker  \
    -S ${input_dir}/${sample_name}/_results/semi/result/sub.marker  \
    -d ${input_dir}/${sample_name}/_results/img_FFD_grid.swc \
    -x 1 -y 1 -z 1 -a 528 -b 320 -c 456 \
    -r ${out_dir}/${neuron_id}_resample_data.swc \
    -g ${out_dir}/${neuron_id}_global_data.swc \
    -f ${out_dir}/${neuron_id}_FFD_data.swc \
    -s ${out_dir}/${sample_name}_${neuron_id}.swc \
    | tee ${out_dir}/${neuron_id}_swc_registration.log
fi