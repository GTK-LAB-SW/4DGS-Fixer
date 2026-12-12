

export CUDA_VISIBLE_DEVICES=1

time python src/mvsanywhere/run_stg_test.py \
    --name mvsanywhere \
    --output_base_path /workspace/output/test \
    --config_file configs/models/mvsanywhere_model.yaml \
    --load_weights_from_checkpoint weights/mvsanywhere_hero.ckpt \
    --data_config_file configs/data/colmap/colmap_empty.yaml \
    --scan_parent_directory /workspace/data/test \
    --fast_cost_volume \
    --num_workers 8 \
    --prefetch_factor 32 \
    --batch_size 16 \
    --image_height 480 \
    --image_width 640 \
    --cache_depths


export CUDA_VISIBLE_DEVICES=1
time python src/mvsanywhere/run_stg.py \
    --name mvsanywhere \
    --output_base_path /workspace/output/sear_steak_test \
    --config_file configs/models/mvsanywhere_model.yaml \
    --load_weights_from_checkpoint weights/mvsanywhere_hero.ckpt \
    --data_config_file configs/data/colmap/colmap_empty.yaml \
    --scan_parent_directory /workspace/data/sear_steak_test \
    --fast_cost_volume \
    --num_workers 12 \
    --prefetch_factor 32 \
    --batch_size 16 \
    --image_height 480 \
    --image_width 640 \
    --cache_depths