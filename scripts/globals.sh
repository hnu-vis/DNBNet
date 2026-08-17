# Define the four datasets bundled with the supplementary material.
project_root="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"

# Improve out-of-the-box compatibility on RTX 40-series machines when scripts
# initialize `accelerate` or NCCL-backed PyTorch code paths.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

get_dataset_info() {
    local dataset_name=$1
    local dataset_subset_name=$2

    case $dataset_name in
        HumanActivity)
            dataset_root_path="$project_root/data/datasets/HumanActivity"
            n_variables=12
            ;;
        P12)
            dataset_root_path="$project_root/data/tsdm_cache"
            n_variables=36
            ;;
        StudentLife)
            dataset_root_path="$project_root/data/datasets/StudentLife"
            n_variables=9
            ;;
        USHCN)
            dataset_root_path="$project_root/data/tsdm_cache"
            n_variables=5
            ;;
        *)
            echo "Error: Dataset '$dataset_name' not found in scripts/globals.sh" >&2
            return 1
            ;;
    esac

    return 0
}
