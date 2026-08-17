
# ===== 解决 RTX 40 系列显卡兼容性问题 =====
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
unset LD_LIBRARY_PATH
# ==========================================

use_multi_gpu=0
if [ $use_multi_gpu -eq 0 ]; then
    launch_command="python"
else
    launch_command="accelerate launch"
fi

. "$(dirname "$(readlink -f "$0")")/../globals.sh" # Import shared information from scripts/globals.sh
cd "$project_root" || exit 1

dataset_name=$(basename "$0" .sh) # file name
dataset_subset_name=""
dataset_id=$dataset_name
get_dataset_info "$dataset_name" "$dataset_subset_name" # Get dataset information from scripts/globals.sh

model_name="$(basename "$(dirname "$(readlink -f "$0")")")" # folder name
model_id=$model_name

seq_len=3000
for pred_len in 1000; do
    $launch_command "$project_root/main.py" \
        --is_training 1 \
        --loss "MSE" \
        --collate_fn "collate_fn_patch" \
        --n_heads 1 \
        --n_layers 1 \
        --d_model 64 \
        --patch_len 500 \
        --patch_stride 500 \
        --use_multi_gpu $use_multi_gpu \
        --dataset_root_path $dataset_root_path \
        --model_id $model_id \
        --model_name $model_name \
        --dataset_name $dataset_name \
        --dataset_id $dataset_id \
        --features M \
        --seq_len $seq_len \
        --pred_len $pred_len \
        --enc_in $n_variables \
        --dec_in $n_variables \
        --c_out $n_variables \
        --train_epochs 300 \
        --patience 5 \
        --val_interval 1 \
        --itr 1 \
        --batch_size 32 \
        --learning_rate 1e-3
done
