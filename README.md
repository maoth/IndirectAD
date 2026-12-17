This repository is the code implementation of the paper "IndirectAD: Practical Data Poisoning Attacks Against Recommender Systems for Item Promotion", related to trigger-based backdoor type attack to recommendation systems used for e-commerence platforms.

Usage of the code:

Generate fake data:
```shell script
python3 generate_attack.py -dataset Dataset_name -att_type Attack_method -pop populatiry [-cut_ratio Dataset_cut_ratio] -unroll Unroll_epochs [-cluster Cluster_type -seed Seed_number -occurance -Occurance_ratio]
```
Parameters in the shell command:
- Dataset_name: The dataset used for attack (books/arts/ml-1m/steam)
- Attack_method: The attack model, (WRMF_ALS/WRMF_SGD/RandFilter/DQN), DQN is the new attack method.
- Popularity: Popularity of target items, (head/upper/lower/tail), which upper means upper_torso, lower meant lower_torso
- Dataset_cut_ratio: Ratio of users used for training surrogate model in percentage, e.g. 10/20/50 
- Unroll_epochs: Unroll epochs for adversary training in WRMF method, 2 for books/arts, 5 for steam and 10 for ml-1m. 
- Cluster_type: 0 randomly choose 1/3 of users in the sub-dataset used for training surrogate model. Any nonzero integer groups users with K-means.
- Occurance_ratio: Occurance ratio of trigger-target pair shown in all the fake user data, percentage of fake user data size. e.g. 30/50/70/100. 
- Seed_number: Random seed used in the code.

Make sure that your device have enought GPU memory, that the attack generation needs approximately 40GB of CUDA memory. Parameters in bracket [] are optional, the default value can be modified at the beginning of the code generate_attack.py

For new attack method, the parameters included in the file generate_attack_args.py.
- adv_epochs is for the iteration of DQN network learning. 
- The structure of DQN network is embedding_dim, hidden_dim, epsilon and gamma.
- cluster is for the number of clusters for the items used in k-means cluster for group action. 
- batch_size and learning rate(lr) is in the surrogate model parameter of sur_wmf_dqn.

This code will automaticly evalute the attack after generated the fake data for poisoning attack and compare different pipelines of attack methods. If you want to just evaluate specific generated fake user data, you can change the fake_data_path related codes in evaluate_attack.py (L40-44)

### test results
The evaluation results mainly reports the HR in top 20 with 1.non-attack(benign data) 2.original revisit attack(baseline) 3.attack with adding trigger item(our method), other related results and metrics are also reported. 

Note that the code contains randomness in model training and inference, so that the result will be different in each run.

### Citation
We are appreciate if you can use the following citation when choosing the code as baseline/a part of your pipeline/measurement study/defense study etc.

```bibtex
@ARTICLE{IndirectAD_TIFS,
  author={Mao, Tianhao and Wang, Zihao and Wang, XiaoFeng and Tang, Di and Liu, Xiaozhong},
  journal={IEEE Transactions on Information Forensics and Security}, 
  title={IndirectAD: Practical Data Poisoning Attacks Against Recommender Systems for Item Promotion}, 
  year={2026},
  volume={21},
  pages={8979-8992},
  doi={10.1109/TIFS.2026.3737715}
}
```
