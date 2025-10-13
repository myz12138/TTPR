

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

For node-level `Cora, CiteSeer, PubMed, Computers, Photo` datasets, you can download them from [dataset](https://drive.google.com/drive/folders/1bSRCZxt0c11A3717DYDjO112fo_zC8Ec?usp=sharing) and put them in `node-level/dataset/`. Please put 'Cora, CiteSeer, PubMed' into `node-level/dataset/Planetoid` and 'Computers, Photo` into `node-level/dataset/Amazon`.

For edge-level, all datasets are referenced from the paper Strategies for Pre-training Graph Neural Networks and are available at their [repositery](https://github.com/snap-stanford/pretrain-gnns/tree/master/chem). Please download the chemistry dataset and unzip it into `graph-level/dataset`.

## Pretrained Language Models
We use BERT-large, RoBERTa-large, DeBERTa-base as our lm-backbone. You can download these models from huggingface:

* [BERT-large](https://huggingface.co/google-bert/bert-large-uncased)
* [RoBERTa-large](https://huggingface.co/FacebookAI/roberta-large)
* [DeBERTa-base](https://huggingface.co/microsoft/deberta-base)

## Running Commands

### 1. lm_ft.py
Use `run_lm.sh` to run the codes in `./src/LM/lm_ft.py` and fine-tuning the LM.

### 2. main.py
Use `run.sh` to run the codes in `main.py` and reproduce the published results. Please refer to the content listed in the appendix of our paper for parameter adjustments for different datasets.

