#!/bin/bash

# Dataset: Cora  Pretrained: GPPT
python pretrain_gppt.py --dataset_name 'Cora'  --lr '0.01'  --epochs '100'  --lr_descend '1'

# Dataset: CiteSeer  Pretrained: GPPT
python pretrain_gppt.py --dataset_name 'CiteSeer'  --lr '0.001'   --epochs '100'  --lr_descend '0'

# Dataset: PubMed  Pretrained: GPPT
python pretrain_gppt.py --dataset_name 'PubMed'  --lr '0.05'  --epochs '100'  --lr_descend '0'

# Dataset: Computers  Pretrained: GPPT
python pretrain_gppt.py --dataset_name 'Computers'  --lr '0.0001'   --epochs '100'  --lr_descend '1'

# Dataset: Photo  Pretrained: GPPT
python pretrain_gppt.py --dataset_name 'Photo'  --lr '0.0005'   --epochs '100'  --lr_descend '1'



# Dataset: Cora  Pretrained: Gprompt
python pretrain_gprompt.py --dataset_name 'Cora'  --lr '0.01'   --epochs '100'  --lr_descend '1'

# Dataset: CiteSeer  Pretrained: Gprompt
python pretrain_gprompt.py --dataset_name 'CiteSeer'  --lr '0.001'   --epochs '100'  --lr_descend '0'

# Dataset: PubMed  Pretrained: Gprompt
python pretrain_gprompt.py --dataset_name 'PubMed'  --lr '0.05'   --epochs '100'  --lr_descend '0'

# Dataset: Computers  Pretrained: Gprompt
python pretrain_gprompt.py --dataset_name 'Computers'  --lr '0.005'   --epochs '100'  --lr_descend '0'

# Dataset: Photo  Pretrained: Gprompt
python pretrain_gprompt.py --dataset_name 'Photo'  --lr '0.005'   --epochs '100'  --lr_descend '0'
