

## TTPR
This repository contains the code implementation of the paper: TTPR: A Two-stage Topology-based Prompting Reinforcement Framework for Few-shot Graph Learning, which is submitted to WWW2026.

In this paper, we formulate topology-based prompting configuration as a combinatorial optimization problem and tackle it using a phased Reinforcement Learning (RL) approach-TTPR with a decomposition mechanism.

![Architecture of TTPR](./framework.png)

## Requirements

The core packages are as below:
* python==3.12
* numpy==2.1.1
* networkx==3.3
* scikit-learn==1.5.2
* scipy==1.14.1
* tokenizers==0.20.0
* torch==2.4.1+cu121
* torch-geometric==2.6.1
* transformers==4.45.1
* tqdm==4.66.5

## Datasets

For node-level `Cora, CiteSeer, PubMed, Computers, Photo` datasets, you can download them from [dataset](https://github.com/JasonZhujp/RELIEF/tree/main/node_level/dataset) and put them in `node-level/dataset/`. 

For edge-level, all datasets are referenced from the paper Strategies for Pre-training Graph Neural Networks and are available at their [repositery](https://github.com/snap-stanford/pretrain-gnns/tree/master/chem). Please download the chemistry dataset and unzip it into `graph-level/dataset`.

## Pre-trained Models

Our pre-trained GNN models include GPPT, GPrompt for node-level task and Deep Graph Infomax, Attribute Masking, Context Prediction and Graph Contrastive Learning strategies for graph-level task. We have trained these models as example files and you can download these models from huggingface:

* [node-level](https://huggingface.co/OurGraph/TTPR/tree/main/pre_trained_gnn)
* [graph-level](https://huggingface.co/OurGraph/TTPR/tree/main/pretrained_models)

Please put each folder of pre-trained file into `node-level/pre_trained_gnn` and `graph-level/pretrained_models` for demo training. 

## Induced datas

We provide the example of node-induced-datas in huggingface for node-level task and you can download from  [induced_datas](https://huggingface.co/OurGraph/TTPR/tree/main/induced_datas). Please put files into folder `node-level/induced_datas` for demo training.


## Running Commands

### 1. node-level 
Use `run_TTPR.sh` under folder `node-level` to run the codes in `./node-level/main.py` and fine-tuning for node-level downstream task on each dataset. 

### 2. main.py
Use `run_TTPR.sh` under folder `graph-level` to run the codes in `./graph-level/main.py` and fine-tuning for graph-level downstream task on each dataset. 

