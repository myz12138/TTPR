#!/bin/bash

# Dataset: bbbbp
python main.py \
    --dataset 'bbbp' --dataseed 0 --dir_path "./dataset" --pretrained_path "./pretrained_models/masking.pth" \  # "./pretrained_models/infomax.pth # "./pretrained_models/contextpred.pth  # "./pretrained_models/gcl.pth
    --crpo_samples_size 32 --crpo_group_size 4 --train_loader_size 8 --val_loader_size 100 \
    --inppo_policy_lr 5e-4 --crpo_policy_e_lr 5e-4 --inppo_value_lr 5e-4  --task_lr 5e-3 \
    --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99  --emb_dim 300 \
    --drop_ratio 0.2 --graph_pooling mean --JK last --gnn_layers 5 --gnn_type GCN 
    

# Dataset: tox21
python main.py \
    --dataset 'tox21' --dataseed 0 --dir_path "./dataset" --pretrained_path "./pretrained_models/contextpred.pth" \  # "./pretrained_models/infomax.pth # "./pretrained_models/contextpred.pth  # "./pretrained_models/gcl.pth
    --device 0 --shot_number 50 --max_prompt_nodes 5 --num_epochs 50 --inppo_incremental_steps 50 --inppo_trajectory_length 10 \
    --crpo_samples_size 64 --crpo_group_size 32 --train_loader_size 16 --val_loader_size 100 \
    --inppo_policy_lr 5e-4 --crpo_policy_e_lr 5e-4 --inppo_value_lr 5e-4  --task_lr 5e-3 \
    --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99  --emb_dim 300 \
    --drop_ratio 0.2 --graph_pooling mean --JK last --gnn_layers 5 --gnn_type GCN 
    

# Dataset: toxcast
python main.py \
    --dataset 'toxcast' --dataseed 0 --dir_path "./dataset" --pretrained_path "./pretrained_models/contextpred.pth" \  # "./pretrained_models/infomax.pth # "./pretrained_models/contextpred.pth  # "./pretrained_models/gcl.pth
    --device 0 --shot_number 50 --max_prompt_nodes 5 --num_epochs 50 --inppo_incremental_steps 50 --inppo_trajectory_length 20 \
    --crpo_samples_size 16 --crpo_group_size 4 --train_loader_size 8 --val_loader_size 100 \
    --inppo_policy_lr 5e-4 --crpo_policy_e_lr 5e-4 --inppo_value_lr 5e-4  --task_lr 5e-3 \
    --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99  --emb_dim 300 \
    --drop_ratio 0.2 --graph_pooling mean --JK last --gnn_layers 5 --gnn_type GCN 
    


# Dataset: sider
python main.py \
    --dataset 'sider' --dataseed 0 --dir_path "./dataset" --pretrained_path "./pretrained_models/contextpred.pth" \  # "./pretrained_models/infomax.pth # "./pretrained_models/contextpred.pth  # "./pretrained_models/gcl.pth
    --device 0 --shot_number 50 --max_prompt_nodes 5 --num_epochs 50 --inppo_incremental_steps 50 --inppo_trajectory_length 10 \
    --crpo_samples_size 32 --crpo_group_size 8 --train_loader_size 8 --val_loader_size 100 \
    --inppo_policy_lr 5e-4 --crpo_policy_e_lr 5e-4 --inppo_value_lr 5e-4  --task_lr 5e-3 \
    --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99  --emb_dim 300 \
    --drop_ratio 0.2 --graph_pooling mean --JK last --gnn_layers 5 --gnn_type GCN 
    

# Dataset: clintox
python main.py \
    --dataset 'clintox' --dataseed 0 --dir_path "./dataset" --pretrained_path "./pretrained_models/contextpred.pth" \  # "./pretrained_models/infomax.pth # "./pretrained_models/contextpred.pth  # "./pretrained_models/gcl.pth
    --device 0 --shot_number 50 --max_prompt_nodes 5 --num_epochs 50 --inppo_incremental_steps 50 --inppo_trajectory_length 10 \
    --crpo_samples_size 64 --crpo_group_size 16 --train_loader_size 16 --val_loader_size 100 \
    --inppo_policy_lr 5e-4 --crpo_policy_e_lr 5e-4 --inppo_value_lr 5e-4  --task_lr 5e-3 \
    --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99  --emb_dim 300 \
    --drop_ratio 0.2 --graph_pooling mean --JK last --gnn_layers 5 --gnn_type GCN 
    


# Dataset:  muv
python main.py \
    --dataset 'muv' --dataseed 0 --dir_path "./dataset" --pretrained_path "./pretrained_models/contextpred.pth" \  # "./pretrained_models/infomax.pth # "./pretrained_models/contextpred.pth  # "./pretrained_models/gcl.pth
    --device 0 --shot_number 50 --max_prompt_nodes 5 --num_epochs 50 --inppo_incremental_steps 50 --inppo_trajectory_length 20 \
    --crpo_samples_size 64 --crpo_group_size 32 --train_loader_size 8 --val_loader_size 100 \
    --inppo_policy_lr 5e-4 --crpo_policy_e_lr 5e-4 --inppo_value_lr 5e-4  --task_lr 5e-3 \
    --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99  --emb_dim 300 \
    --drop_ratio 0.2 --graph_pooling mean --JK last --gnn_layers 5 --gnn_type GCN 
    


# Dataset: hiv
python main.py \
    --dataset 'hiv' --dataseed 0 --dir_path "./dataset" --pretrained_path "./pretrained_models/contextpred.pth" \  # "./pretrained_models/infomax.pth # "./pretrained_models/contextpred.pth  # "./pretrained_models/gcl.pth
    --device 0 --shot_number 50 --max_prompt_nodes 5 --num_epochs 50 --inppo_incremental_steps 50 --inppo_trajectory_length 20 \
    --crpo_samples_size 64 --crpo_group_size 16 --train_loader_size 8 --val_loader_size 100 \
    --inppo_policy_lr 5e-4 --crpo_policy_e_lr 5e-4 --inppo_value_lr 5e-4  --task_lr 5e-3 \
    --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99  --emb_dim 300 \
    --drop_ratio 0.2 --graph_pooling mean --JK last --gnn_layers 5 --gnn_type GCN 
    


# Dataset: bace
python main.py \
    --dataset 'bace' --dataseed 0 --dir_path "./dataset" --pretrained_path "./pretrained_models/contextpred.pth" \   # "./pretrained_models/infomax.pth # "./pretrained_models/contextpred.pth  # "./pretrained_models/gcl.pth
    --device 0 --shot_number 50 --max_prompt_nodes 5 --num_epochs 50 --inppo_incremental_steps 50 --inppo_trajectory_length 10 \
    --crpo_samples_size 32 --crpo_group_size 8 --train_loader_size 8 --val_loader_size 100 \
    --inppo_policy_lr 5e-4 --crpo_policy_e_lr 5e-4 --inppo_value_lr 5e-4  --task_lr 5e-3 \
    --clip_param 0.2 --coeff_ent 0.01  --gamma 0.99  --emb_dim 300 \
    --drop_ratio 0.2 --graph_pooling mean --JK last --gnn_layers 5 --gnn_type GCN 
    
    