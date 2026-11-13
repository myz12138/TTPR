

## TTPR
This repository contains the code implementation of the paper: **Beyond Fixed Prompt Configuration: Alternating Policy Learning for Adaptive Topology-Based Prompting in Few-Shot Graph Learning**, which is submitted to ICDE2027.

In this paper, we formulate topology-based prompting configuration as a combinatorial optimization problem and tackle it using a phased Reinforcement Learning (RL) approach-TTPR with a decomposition mechanism.

![Architecture of TTPR](./framework.png)

## Requirements

The core packages for node-level tasks are as below:
* python==3.12.5
* pytorch==2.4.1
* transformers==4.45.1
* torch-geometric==2.6.1
* torch-sparse==0.6.18+pt24cu121
* rdkit==2025.3.3
* scikit-learn==1.5.2

The core packages for graph-level tasks are as below:
* python==3.9.23
* pytorch==2.0.1
* torch-geometric==2.3.1
* torch-cluster==1.6.3+pt20cu117
* torch-scatter==2.1.2+pt20cu117
* torch-sparse==0.6.18+pt20cu117
* torch-spline-conv==1.2.2+pt20cu117
* rdkit==2022.3.4
* scikit-learn==1.2.0


## Datasets

For node-level `Cora, CiteSeer, PubMed, Computers, Photo` datasets, you can download them from [dataset](https://github.com/JasonZhujp/RELIEF/tree/main/node_level/dataset) and put them in `node-level/dataset/`. 

For graph-level, all datasets are referenced from the paper Strategies for Pre-training Graph Neural Networks and are available at their [repositery](https://github.com/snap-stanford/pretrain-gnns/tree/master/chem). Please download the chemistry dataset and unzip it into `graph-level/dataset`.


## Pre-trained Models

Our pre-trained GNN models include [GPPT](https://github.com/MingChen-Sun/GPPT), [GPrompt](https://github.com/Starlien95/GraphPrompt) for node-level task. For graph-level tasks, we employ Deep Graph Infomax, Attribute Masking, Context Prediction and Graph Contrastive Learning strategies. We have trained these models as example files and you can download these models from huggingface:

* [node-level](https://huggingface.co/OurGraph/TTPR/tree/main/pre_trained_gnn)
* [graph-level](https://huggingface.co/OurGraph/TTPR/tree/main/pretrained_models)

Please place each pre-trained model file in the corresponding folder `node-level/pre_trained_gnn/` for node-level tasks and `graph-level/pretrained_models/` for graph-level tasks to facilitate demo training. You can also train your own GNN models based on the parameter settings in files `./node-level/pretrain_gppt.py`, `./node-level/pretrain_gprompt.py`, `./node-level/run_pretrain.sh` and `./graph-level/pretrain.py` for each task.

## Induced datas

We provide the subgraph-induced-datas (following [RELIEF](https://huggingface.co/OurGraph/TTPR/tree/main/pre_trained_gnn)) in huggingface for node-level task and you can download from  [induced_datas](https://huggingface.co/OurGraph/TTPR/tree/main/induced_datas). Please place the induced subgraph files in `node-level/split_datas/<dataset>/`, for example, `node-level/split_datas/Cora/`.


## Running Commands

### 1. node-level 
Use `run_TTPR.sh` under folder `node-level` to run the codes in `./node-level/main.py` and fine-tuning for node-level downstream task on each dataset. 

### 2. graph-level.py
Use `run_TTPR.sh` under folder `graph-level` to run the codes in `./graph-level/main.py` and fine-tuning for graph-level downstream task on each dataset. 

