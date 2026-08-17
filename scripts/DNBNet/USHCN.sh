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

. "$(dirname "$(readlink -f "$0")")/../globals.sh"
cd "$project_root" || exit 1

dataset_name=$(basename "$0" .sh)
dataset_subset_name=""
dataset_id=$dataset_name
get_dataset_info "$dataset_name" "$dataset_subset_name"

model_name="$(basename "$(dirname "$(readlink -f "$0")")")"
model_id=$model_name

seq_len=150
for pred_len in 50; do
    $launch_command "$project_root/main.py" \
    --is_training 1 \
    --collate_fn "collate_fn" \
    --loss "MSE" \
    --dropout 0.1 \
    --d_model 48 \
    --dnbnet_num_basis 24 \
    --dnbnet_te_dim 16 \
    --dnbnet_use_mask_norm 1 \
    --dnbnet_avgpool_window_sizes "[2,4]" \
    --dnbnet_avgpool_strides "[1,2]" \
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
    --patience 10 \
    --val_interval 1 \
    --itr 3 \
    --batch_size 32 \
    --learning_rate 0.005
done
