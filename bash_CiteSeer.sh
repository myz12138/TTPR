#!/bin/bash

# Default parameters for CiteSeer dataset
python ./Prompt-RL3/node_level3/train2.py \
    --dataname CiteSeer \
    --train_data_path induced_train_graph_min20_max150_3_shot_10.pkl \
    --val_data_path induced_val_graph_min20_max150_3_shot_10.pkl \
    --test_data_path induced_test_graph_min20_max150_3_shot_10.pkl \
    --graph_state True \
    --device 0 \
    --sh_mode 1 \
    --pretrained_path "./Prompt-RL3/node_level3/pre_trained_gnn/CiteSeer/Gprompt_CiteSeer_GIN2_svd100_hid128(lr0.001_0_e100).pth" \
    --pretrained_method Gprompt \
    --connection_samples 32 \
    --grpo_batch 8 \
    --shot_number 10 \
    --max_prompt_nodes 5 \
    --num_episodes 1 \
    --num_epochs 30 \
    --num_steps 50 \
    --minibatch_size 30 \
    --train_batch_size 16 \
    --val_batch_size 100 \
    --agent_a_lr 5e-3 \
    --agent_e_lr 5e-3 \
    --agent_v_lr 5e-3 \
    --agent_p_lr 5e-3 \
    --task_lr 1e-2 \
    --clip_param 0.2 \
    --coeff_ent_node 0.01 \
    --coeff_ent_edge 0.01 \
    --gamma 0.99 \
    --sparse_lambda 0.01 \
    --task_hidden_dim 128 \
    --gnn_hidden_dim 128 \
    --drop_ratio 0.5 \
    --graph_pooling mean \
    --JK last \
    --gnn_layers 2 \
    --gnn_type GCN \
    --ppo_epoch 1 \
    --task_epoch 1 \
   