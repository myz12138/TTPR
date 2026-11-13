#!/bin/bash

# Dataset: Cora  Pretrained: GPPT
python main.py \
    --dataname Cora --train_data_path induced_train_graph_min5_max150_4_shot_10.pkl \
    --val_data_path induced_val_graph_min5_max150_4_shot_10.pkl --test_data_path induced_test_graph_min5_max150_4_shot_10.pkl \
    --device 0  --pretrained_path "./pre_trained_gnn/Cora/GPPT_Cora_GIN2_svd100_hid128(lr0.01_1_e100).pth" \
    --pretrained_method GPPT --crpo_samples_size 32 --crpo_group_size 10 --shot_number 10 --max_prompt_nodes 7  --num_epochs 50 \
    --inppo_incremental_steps 20 --inppo_trajectory_length 10 --graph_state 1 --train_batch_size 16 --val_batch_size 100 \
    --inppo_policy_lr 5e-3 --crpo_policy_e_lr 5e-3 --inppo_value_lr 5e-3  --task_lr 1e-2 \
    --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99 --gae_lambda 0.95  --task_hidden_dim 128 --gnn_hidden_dim 128 \
    --drop_ratio 0.5 --graph_pooling mean --JK last --gnn_layers 2 --gnn_type GCN 


# # Dataset: Cora  Pretrained: Gprompt
# python main.py \
#     --dataname Cora --train_data_path induced_train_graph_min5_max150_4_shot_10.pkl \
#     --val_data_path induced_val_graph_min5_max150_4_shot_10.pkl --test_data_path induced_test_graph_min5_max150_4_shot_10.pkl \
#     --device 0  --pretrained_path "./pre_trained_gnn/Cora/Gprompt_Cora_GIN2_svd100_hid128(lr0.01_0_e100).pth" \
#     --pretrained_method Gprompt --crpo_samples_size 32 --crpo_group_size 10 --shot_number 10 --max_prompt_nodes 7  --num_epochs 50 \
#     --inppo_incremental_steps 20 --inppo_trajectory_length 20 --graph_state 1 --train_batch_size 16 --val_batch_size 100 \
#     --inppo_policy_lr 5e-3 --crpo_policy_e_lr 5e-3 --inppo_value_lr 5e-3  --task_lr 1e-2 \
#     --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99 --gae_lambda 0.95  --task_hidden_dim 128 --gnn_hidden_dim 128 \
#     --drop_ratio 0.5 --graph_pooling mean --JK last --gnn_layers 2 --gnn_type GCN 



# # Dataset: CiteSeer  Pretrained: GPPT
# python main.py 
#     --dataname CiteSeer  --train_data_path induced_train_graph_min20_max150_3_shot_10.pkl \
#     --val_data_path induced_val_graph_min20_max150_3_shot_10.pkl --test_data_path induced_test_graph_min20_max150_3_shot_10.pkl \
#     --device 0  --pretrained_path "./pre_trained_gnn/CiteSeer/GPPT_CiteSeer_GIN2_svd100_hid128(lr0.001_0_e100).pth" \
#     --pretrained_method GPPT --crpo_samples_size 32 --crpo_group_size 10 --shot_number 10 --max_prompt_nodes 5  --num_epochs 50 \
#     --inppo_incremental_steps 20 --inppo_trajectory_length 20 --graph_state 1 --train_batch_size 16 --val_batch_size 100 \
#     --inppo_policy_lr 5e-3 --crpo_policy_e_lr 5e-3 --inppo_value_lr 5e-3  --task_lr 1e-2 \
#     --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99 --gae_lambda 0.95  --task_hidden_dim 128 --gnn_hidden_dim 128 \
#     --drop_ratio 0.5 --graph_pooling mean --JK last --gnn_layers 2 --gnn_type GCN 

# # Dataset: CiteSeer  Pretrained: Gprompt
# python main.py 
#     --dataname CiteSeer  --train_data_path induced_train_graph_min20_max150_3_shot_10.pkl \
#     --val_data_path induced_val_graph_min20_max150_3_shot_10.pkl --test_data_path induced_test_graph_min20_max150_3_shot_10.pkl \
#     --device 0  --pretrained_path "./pre_trained_gnn/CiteSeer/Gprompt_CiteSeer_GIN2_svd100_hid128(lr0.001_0_e100).pth" \
#     --pretrained_method Gprompt --crpo_samples_size 32 --crpo_group_size 10 --shot_number 10 --max_prompt_nodes 5  --num_epochs 50 \
#     --inppo_incremental_steps 20 --inppo_trajectory_length 20 --graph_state 1 --train_batch_size 16 --val_batch_size 100 \
#     --inppo_policy_lr 5e-3 --crpo_policy_e_lr 5e-3 --inppo_value_lr 5e-3  --task_lr 1e-2 \
#     --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99 --gae_lambda 0.95  --task_hidden_dim 128 --gnn_hidden_dim 128 \
#     --drop_ratio 0.5 --graph_pooling mean --JK last --gnn_layers 2 --gnn_type GCN 



# # Dataset: PubMed  Pretrained: GPPT
# python main.py \
#     --dataname PubMed --train_data_path induced_train_graph_min50_max300_2_shot_10.pkl \
#     --val_data_path induced_val_graph_min50_max300_2_shot_10.pkl --test_data_path induced_test_graph_min50_max300_2_shot_10.pkl \
#     --device 0  --pretrained_path "./pre_trained_gnn/PubMed/GPPT_PubMed_GIN2_svd100_hid128(lr0.05_1_e100).pth" \
#     --pretrained_method GPPT --crpo_samples_size 64 --crpo_group_size 10 --shot_number 10 --max_prompt_nodes 5  --num_epochs 50 \
#     --inppo_incremental_steps 20 --inppo_trajectory_length 20 --graph_state 1 --train_batch_size 16 --val_batch_size 100 \
#     --inppo_policy_lr 5e-3 --crpo_policy_e_lr 5e-3 --inppo_value_lr 5e-3   --task_lr 5e-3 \
#     --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99 --gae_lambda 0.95  --task_hidden_dim 128 --gnn_hidden_dim 128 \
#     --drop_ratio 0.5 --graph_pooling mean --JK last --gnn_layers 2 --gnn_type GCN 

# # Dataset: PubMed  Pretrained: Gprompt 
# python main.py \
#     --dataname PubMed --train_data_path induced_train_graph_min50_max300_2_shot_10.pkl \
#     --val_data_path induced_val_graph_min50_max300_2_shot_10.pkl --test_data_path induced_test_graph_min50_max300_2_shot_10.pkl \
#     --device 0  --pretrained_path "./pre_trained_gnn/PubMed/Gprompt_PubMed_GIN2_svd100_hid128(lr0.05_0_e100).pth" \
#     --pretrained_method Gprompt --crpo_samples_size 64 --crpo_group_size 10 --shot_number 10 --max_prompt_nodes 5  --num_epochs 50 \
#     --inppo_incremental_steps 20 --inppo_trajectory_length 20 --graph_state 1 --train_batch_size 16 --val_batch_size 100 \
#     --inppo_policy_lr 5e-3 --crpo_policy_e_lr 5e-3 --inppo_value_lr 5e-3   --task_lr 5e-3 \
#     --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99 --gae_lambda 0.95  --task_hidden_dim 128 --gnn_hidden_dim 128 \
#     --drop_ratio 0.5 --graph_pooling mean --JK last --gnn_layers 2 --gnn_type GCN 



# # Dataset: Computers Pretrained: GPPT
# python main.py \
#     --dataname Computers --train_data_path induced_train_graph_min100_max1000_2_shot_10.pkl \
#     --val_data_path induced_val_graph_min100_max1000_2_shot_10.pkl --test_data_path induced_test_graph_min100_max1000_2_shot_10.pkl \
#     --device 0  --pretrained_path "./pre_trained_gnn/Computers/GPPT_Computers_GIN2_svd100_hid128(lr0.0001_1_e500).pth" \
#     --pretrained_method GPPT --crpo_samples_size 64 --crpo_group_size 15 --shot_number 10 --max_prompt_nodes 5  --num_epochs 50 \
#     --inppo_incremental_steps 20 --inppo_trajectory_length 10 --graph_state 0 --train_batch_size 16 --val_batch_size 100 \
#     --inppo_policy_lr 5e-3 --crpo_policy_e_lr 5e-3 --inppo_value_lr 5e-3  --task_lr 1e-2 \
#     --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99 --gae_lambda 0.95  --task_hidden_dim 128 --gnn_hidden_dim 128 \
#     --drop_ratio 0.5 --graph_pooling mean --JK last --gnn_layers 2 --gnn_type GCN 

# Dataset: Computers  Pretrained: Gprompt 
# python main.py \
#     --dataname Computers --train_data_path induced_train_graph_min100_max1000_2_shot_10.pkl \
#     --val_data_path induced_val_graph_min100_max1000_2_shot_10.pkl --test_data_path induced_test_graph_min100_max1000_2_shot_10.pkl \
#     --device 0  --pretrained_path "./pre_trained_gnn/Computers/Gprompt_Computers_GIN2_svd100_hid128(lr0.005_0_e100).pth" \
#     --pretrained_method Gprompt --crpo_samples_size 64 --crpo_group_size 15 --shot_number 10 --max_prompt_nodes 5  --num_epochs 50 \
#     --inppo_incremental_steps 20 --inppo_trajectory_length 10 --graph_state 0 --train_batch_size 16 --val_batch_size 100 \
#     --inppo_policy_lr 5e-3 --crpo_policy_e_lr 5e-3 --inppo_value_lr 5e-3  --task_lr 1e-2 \
#     --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99 --gae_lambda 0.95  --task_hidden_dim 128 --gnn_hidden_dim 128 \
#     --drop_ratio 0.5 --graph_pooling mean --JK last --gnn_layers 2 --gnn_type GCN 

# # Dataset: Photo  Pretrained: GPPT
# python main.py \
#     --dataname Photo --train_data_path induced_train_graph_min200_max2000_2_shot_10.pkl \
#     --val_data_path induced_val_graph_min200_max2000_2_shot_10.pkl --test_data_path induced_test_graph_min200_max2000_2_shot_10.pkl \
#     --device 0  --pretrained_path "./pre_trained_gnn/Photo/GPPT_Photo_GIN2_svd100_hid128(lr0.0005_1_e100).pth" \
#     --pretrained_method GPPT --crpo_samples_size 64 --crpo_group_size 15 --shot_number 10 --max_prompt_nodes 5  --num_epochs 50 \
#     --inppo_incremental_steps 20 --inppo_trajectory_length 10 --graph_state 0 --train_batch_size 16 --val_batch_size 100 \
#     --inppo_policy_lr 5e-3 --crpo_policy_e_lr 5e-3 --inppo_value_lr 5e-3  --task_lr 1e-2 \
#     --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99 --gae_lambda 0.95  --task_hidden_dim 128 --gnn_hidden_dim 128 \
#     --drop_ratio 0.5 --graph_pooling mean --JK last --gnn_layers 2 --gnn_type GCN 

# # Dataset: Photo  Pretrained: Gprompt 
# python main.py \
#     --dataname Photo --train_data_path induced_train_graph_min200_max2000_2_shot_10.pkl \
#     --val_data_path induced_val_graph_min200_max2000_2_shot_10.pkl --test_data_path induced_test_graph_min200_max2000_2_shot_10.pkl \
#     --device 0  --pretrained_path "./pre_trained_gnn/Photo/Gprompt_Photo_GIN2_svd100_hid128(lr0.005_0_e100).pth" \
#     --pretrained_method Gprompt --crpo_samples_size 64 --crpo_group_size 15 --shot_number 10 --max_prompt_nodes 5  --num_epochs 50 \
#     --inppo_incremental_steps 20 --inppo_trajectory_length 10 --graph_state 0 --train_batch_size 16 --val_batch_size 100 \
#     --inppo_policy_lr 5e-3 --crpo_policy_e_lr 5e-3 --inppo_value_lr 5e-3  --task_lr 1e-2 \
#     --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99 --gae_lambda 0.95  --task_hidden_dim 128 --gnn_hidden_dim 128 \
#     --drop_ratio 0.5 --graph_pooling mean --JK last --gnn_layers 2 --gnn_type GCN 