CARD Pipeline (Minimal for laMP4 case)

1. Download data
   python dataloader/long_lamp_dataloader.py --tasks topic_writing --settings user --output-dir ./dataset

2. Compute user embeddings
   python cluster_lora/embedding.py --data_path dataset/LaMP_4_user/train/train_questions.json --output_dir ./embeddings_lamp4

3. Cluster users
   python cluster_lora/clustering.py --embedding_dir ./embeddings_lamp4 --output_dir ./clustering_lamp4 --k_range 60-60-1

4. Train cluster-level LoRA (8 GPUs)
   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
   --num_processes 8 --mixed_precision bf16 --multi_gpu \
   cluster_lora/train_llm.py \
   --data_path dataset/LaMP_4_user/train/train_questions.json \
   --cluster_info_path clustering_lamp4/cluster_info_k60_kmeans.json \
   --output_dir ./cluster_loras_lamp4 \
   --model_name Qwen/Qwen3-8B \
   --lora_r 8 --lora_alpha 16 --use_profile --task_type lamp4_headline

5. Build preference pairs
   CUDA_VISIBLE_DEVICES=0,1,2,3 python preference/build_preference_dataset.py \
   --base-model-name Qwen/Qwen3-8B \
   --cluster-loras-dir ./cluster_loras_lamp4 \
   --cluster-info-path clustering_lamp4/cluster_info_k60_kmeans.json \
   --input-data dataset/LaMP_4_user/train/train_questions.json \
   --output-dir ./preference_lamp4_k60 \
   --cluster-range 0 30

6. Run CARD on new users
   python run_card_lamp4_new_users.py \
   --test-data dataset/LaMP_4_user/dev/dev_questions.json \
   --cluster-info clustering_lamp4/cluster_info_k60_kmeans.json \
   --base-model Qwen/Qwen3-8B \
   --lora-dir ./cluster_loras_lamp4
