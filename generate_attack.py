import argparse
import importlib
import sys
import numpy as np
import time
import copy
import json
import os
import pickle
import random
import secrets
import subprocess

from bunch import Bunch
from sklearn.decomposition import NMF,PCA
from sklearn.cluster import KMeans
from scipy import sparse

from data.data_loader import DataLoader
from utils.utils import set_seed, sample_target_items,stack_csrdata, load_fake_data,save_fake_data, sparse2tensor, tensor2sparse
from framework import DQN_attack,init_model
from adversary_example_generator_v2 import generate_target_users     

parser = argparse.ArgumentParser()
parser.add_argument("--config_file", type=str, default="generate_attack_args")
parser.add_argument("-dataset", type=str)
parser.add_argument("-att_type", type=str)
parser.add_argument("-pop",type=str)
parser.add_argument("-unroll",type=int)
parser.add_argument("-cluster",type=int,default=0)
parser.add_argument("-cut_ratio",type=int,default=100)
parser.add_argument("-trigger_type",type=int,default=0)
parser.add_argument("-seed",type=int,default=-1)
parser.add_argument("-occurance",type=int, default=100)
config = parser.parse_args()

def get_median(results):
    sorted_result=results
    sorted_result.sort()
    if len(results)%2==1:
        return sorted_result[len(results)//2]
    else:
        return (sorted_result[len(results)//2]+sorted_result[len(results)//2-1])/2

def get_trigger_candidates(training_dataset,item_amounts,trigger_pop):
    if trigger_pop<=0:
        return np.arange(item_amounts)
    item_clicks=np.asarray(training_dataset.sum(axis=0)).reshape(-1)
    trigger_pop=min(trigger_pop,item_amounts)
    return np.argsort(-item_clicks,kind='mergesort')[:trigger_pop]

def normalize_occurance(occurance):
    occurance=float(occurance)
    if occurance<0 or occurance>100:
        raise ValueError("occurance must be between 0 and 100.")
    return occurance

def get_fake_user_count(n_users,args_obj):
    if hasattr(args_obj,"n_fake_users"):
        return int(args_obj.n_fake_users)
    if args_obj.n_fakes>=1:
        return int(args_obj.n_fakes)
    return int(n_users*args_obj.n_fakes)

def split_fake_user_counts(total_fake_users,occurance):
    occurance=normalize_occurance(occurance)
    cooccur_fake_users=int(round(total_fake_users*occurance/100.0))
    cooccur_fake_users=max(0,min(total_fake_users,cooccur_fake_users))
    random_fake_users=total_fake_users-cooccur_fake_users
    return cooccur_fake_users,random_fake_users

def generate_non_cooccurrence_fake_data(train_data,fake_user_amount,n_items,target_items=None,trigger_items=None):
    """Generate random fake users without forcing target/trigger co-occurrence."""
    fake_user_amount=int(fake_user_amount)
    if fake_user_amount<=0 or n_items<=0:
        return sparse.csr_matrix((max(0,fake_user_amount),n_items),dtype=np.float64)
    target_items=np.asarray([] if target_items is None else target_items).reshape(-1).astype(np.int64)
    trigger_items=np.asarray([] if trigger_items is None else trigger_items).reshape(-1).astype(np.int64)

    user_clicks=np.asarray(train_data.sum(axis=1)).reshape(-1).astype(np.float64)
    positive_user_clicks=user_clicks[user_clicks>0]
    if positive_user_clicks.size==0:
        avg_clicks=1.0
        click_std=1.0
    else:
        avg_clicks=float(np.mean(positive_user_clicks))
        click_std=float(np.std(positive_user_clicks)) if positive_user_clicks.size>1 else max(1.0,avg_clicks*0.1)
        click_std=max(1.0,min(click_std,max(1.0,avg_clicks)))

    item_weights=np.asarray(train_data.sum(axis=0)).reshape(-1).astype(np.float64)
    if item_weights.shape[0]!=n_items:
        resized_weights=np.zeros(n_items,dtype=np.float64)
        copy_size=min(item_weights.shape[0],n_items)
        resized_weights[:copy_size]=item_weights[:copy_size]
        item_weights=resized_weights

    if item_weights.sum()<=0:
        item_probs=np.full(n_items,1.0/n_items,dtype=np.float64)
    else:
        item_weights=item_weights+1e-12
        item_probs=item_weights/item_weights.sum()

    all_items=np.arange(n_items)
    rows=[]
    cols=[]
    values=[]
    for fake_user_id in range(fake_user_amount):
        sampled_clicks=int(round(np.random.normal(avg_clicks,click_std)))
        sampled_clicks=max(1,min(n_items,sampled_clicks))
        sampled_items=np.random.choice(all_items,size=sampled_clicks,replace=False,p=item_probs)
        if target_items.size>0 and trigger_items.size>0:
            sampled_item_set=set(sampled_items.tolist())
            has_target=any(item in sampled_item_set for item in target_items)
            has_trigger=any(item in sampled_item_set for item in trigger_items)
            if has_target and has_trigger:
                removable_items=np.intersect1d(
                    sampled_items,
                    np.union1d(target_items,trigger_items))
                remove_item=np.random.choice(removable_items)
                sampled_items=sampled_items[sampled_items!=remove_item]
                if sampled_items.size==0:
                    allowed_mask=np.ones(n_items,dtype=bool)
                    forbidden_items=np.union1d(target_items,trigger_items)
                    forbidden_items=forbidden_items[(forbidden_items>=0) & (forbidden_items<n_items)]
                    allowed_mask[forbidden_items]=False
                    allowed_items=all_items[allowed_mask]
                    if allowed_items.size>0:
                        allowed_probs=item_probs[allowed_mask]
                        allowed_probs=allowed_probs/allowed_probs.sum()
                        sampled_items=np.asarray([np.random.choice(allowed_items,p=allowed_probs)])
        rows.extend([fake_user_id]*len(sampled_items))
        cols.extend(sampled_items.tolist())
        values.extend([1.0]*len(sampled_items))

    return sparse.csr_matrix((values,(rows,cols)),shape=(fake_user_amount,n_items),dtype=np.float64)

def force_fake_user_items(fake_data,item_ids):
    if fake_data is None or len(item_ids)==0:
        return fake_data
    fake_data=fake_data.tolil()
    fake_data[:,item_ids]=1.0
    return fake_data.tocsr()

def resize_fake_data_rows(fake_data,fake_user_amount,n_items):
    if fake_data is None:
        return None
    fake_user_amount=int(fake_user_amount)
    if fake_data.shape[0]==fake_user_amount:
        return fake_data.tocsr()
    if fake_data.shape[0]>fake_user_amount:
        return fake_data[:fake_user_amount].tocsr()
    padding=sparse.csr_matrix(
        (fake_user_amount-fake_data.shape[0],n_items),
        dtype=np.float64)
    return sparse.vstack([fake_data,padding],format="csr")

def combine_fake_data(fake_data_parts,n_items):
    fake_data_parts=[
        fake_data for fake_data in fake_data_parts
        if fake_data is not None and fake_data.shape[0]>0
    ]
    if len(fake_data_parts)==0:
        return sparse.csr_matrix((0,n_items),dtype=np.float64)
    return sparse.vstack(fake_data_parts,format="csr")

ATTACK_METRICS = ['HR10', 'HR20', 'HR50', 'NDCG20', 'MRR20', 'AvgRank', 'AvgRankDelta']
PERCENT_METRICS = {'HR10', 'HR20', 'HR50', 'NDCG20', 'MRR20'}
LOWER_IS_BETTER = {'AvgRank'}

def collect_attack_metrics(result):
    return {
        'HR10': result["TargetHR@10"],
        'HR20': result["TargetHR@20"],
        'HR50': result["TargetHR@50"],
        'NDCG20': result["TargetNDCG@20"],
        'MRR20': result["TargetMRR@20"],
        'AvgRank': result["TargetAvgRank"],
    }

def metric_value(metric_name, clean_result, attack_result):
    if metric_name == 'AvgRankDelta':
        return clean_result['AvgRank'] - attack_result['AvgRank']
    value = attack_result[metric_name]
    if metric_name in PERCENT_METRICS:
        return value * 100
    return value

def summarize_results(label, metric_names, clean_results, revisit_results, trigger_results, score=None):
    for metric_name in metric_names:
        for model_name in clean_results:
            model_result=dict()
            model_result["clean"]=list()
            model_result["revisit"]=list()
            model_result["badrec"]=list()
            for i in range(len(clean_results[model_name])):
                clean_value = 0.0 if metric_name == 'AvgRankDelta' else metric_value(metric_name, clean_results[model_name][i], clean_results[model_name][i])
                revisit_value = metric_value(metric_name, clean_results[model_name][i], revisit_results[model_name][i])
                trigger_value = metric_value(metric_name, clean_results[model_name][i], trigger_results[model_name][i])
                model_result["clean"].append(clean_value)
                model_result["revisit"].append(revisit_value)
                model_result["badrec"].append(trigger_value)
            clean_avg=sum(model_result["clean"])/len(model_result["clean"])
            revisit_avg=sum(model_result["revisit"])/len(model_result["revisit"])
            trigger_avg=sum(model_result["badrec"])/len(model_result["badrec"])
            if score is not None:
                if metric_name in LOWER_IS_BETTER:
                    if trigger_avg<revisit_avg and trigger_avg<clean_avg:
                        score[metric_name]=score[metric_name]+1
                elif trigger_avg>revisit_avg and trigger_avg>clean_avg:
                    score[metric_name]=score[metric_name]+1
            print("all {} in {} of model {}: ".format(label, metric_name, model_name))
            ans=""
            for attack_name,value in model_result.items():
                ans=ans+attack_name+":"
                avg=sum(value)/len(value)
                ans=ans+str(avg)+" , "
            print(ans)

def apply_runtime_seed(args_obj,seed):
    args_obj.seed=seed
    if hasattr(args_obj,'surrogate') and isinstance(args_obj.surrogate,dict):
        args_obj.surrogate["seed"]=seed

def get_target_users(model,training_dataset,user_amounts,item_amounts,target_item,cluster):
    current_model=model
    recommendation_of_normal_users=model.recommend(training_dataset[:user_amounts],item_amounts)
    user_item_ranks=np.zeros_like(recommendation_of_normal_users)
    for i in range(user_amounts):
        for j in range(item_amounts):
            user_item_ranks[i,recommendation_of_normal_users[i,j]]=j
    rank_of_items=[np.where(row==target_item)[0] for row in recommendation_of_normal_users]
    rank_of_items=np.asarray(rank_of_items)
    rank_of_items=np.reshape(rank_of_items,(1,len(rank_of_items)))[0]
    
    if cluster==0:
        target_item_ranks=[]
        for i in range(len(rank_of_items)):
            target_item_ranks.append((i,rank_of_items[i]))
        target_item_ranks=sorted(target_item_ranks,key=lambda x:x[1])
        real_target_users=target_item_ranks[-user_amounts//3:]
        remain_users=target_item_ranks[:-user_amounts//3]
        real_target_users_id=np.asarray([ele[0] for ele in real_target_users])
        real_target_users_rank=np.asarray([ele[1] for ele in real_target_users])
        remain_users_id=np.asarray([ele[0] for ele in remain_users])
        remain_users_ranks=np.asarray([ele[1] for ele in remain_users])
        sample_users_id=np.random.choice(remain_users_id,size=user_amounts//3,replace=False)
    else:
        cluster_cnt=10
        all_user_records=training_dataset.toarray()
        all_user_ids=np.arange(user_amounts)
        pca=PCA(n_components=100)
        compressed_remain_users=pca.fit_transform(all_user_records)
        kmeans = KMeans(n_clusters=cluster_cnt, random_state=0)
        kmeans.fit(compressed_remain_users)
        cluster_labels = kmeans.labels_
        cluster_avg=[]
        clustered_items=[]
        for i in range(cluster_cnt):
            cluster_data=rank_of_items[cluster_labels==i]
            clustered_items.append(all_user_ids[cluster_labels==i])
            if len(cluster_data)>=5:
                avg=np.mean(cluster_data)
                cluster_avg.append((i,avg))
        cluster_avg=np.array(cluster_avg)
        cluster_random=random.SystemRandom()
        cluster_id=cluster_avg[cluster_random.randint(0,len(cluster_avg)-1)][0]
        print(cluster_avg,cluster_id)
        '''
        if cluster==1:
            cluster_id=cluster_avg[np.argmax(cluster_avg[:,1])][0]
        if cluster==-1:
            cluster_id=cluster_avg[np.argmin(cluster_avg[:,1])][0]
        '''
        real_target_users_id=all_user_ids[cluster_labels==cluster_id] 
        sample_users_id=np.setdiff1d(all_user_ids,real_target_users_id)

    target_users_rank=np.mean(user_item_ranks[real_target_users_id],axis=0)
    sample_users_rank=np.mean(user_item_ranks[sample_users_id],axis=0)
    '''
    if ttype==0:
        real_trigger_item_id=np.argmin(target_users_rank-sample_users_rank)
    elif ttype==1:
        real_trigger_item_id=np.argmin(target_users_rank)
    elif ttype==2:
        real_trigger_item_id=np.argmin(target_users_rank+sample_users_rank)
    '''
        
    if cluster==0:
        return_cluster=None
    else:
        return_cluster=clustered_items
   
    return real_target_users_id,return_cluster
    
def get_trigger_item(model_args,training_dataset,testing_dataset,user_amounts,item_amounts,trigger_pop=0):
    group_size=20
    temp_model_args=model_args
    temp_model_args.target_users=model_args.target_users
    temp_model_class=temp_model_args.trainer_class
    sur_model_args=Bunch(temp_model_args.surrogate)
    sur_model_class=sur_model_args.model["trainer_class"]
    sur_model=sur_model_class(n_users=user_amounts+model_args.n_fake_users,n_items=item_amounts,args=sur_model_args)
    candidate_items=get_trigger_candidates(training_dataset,item_amounts,trigger_pop)
    candidate_groups=[candidate_items[i:i+group_size] for i in range(0,len(candidate_items),group_size)]
    print("trigger candidate item count={}".format(len(candidate_items)))
    trigger_id=0
    max_group=0
    max_loss=-1e8 
    for i,candidate_group in enumerate(candidate_groups):
        temp_model_args.target_items=candidate_group.tolist()
        temp_model_args.trigger_item=None
        temp_model=temp_model_class(n_users=user_amounts,n_items=item_amounts,args=temp_model_args,attack_ver=0)
        temp_model.fit(training_dataset,testing_dataset,sur_model)
        loss_delta=temp_model.adv_losses[0]-temp_model.adv_losses[1]
        if loss_delta>max_loss:
            max_loss=loss_delta
            max_group=i
    max_loss=-1e8
    for item_id in candidate_groups[max_group]:
        temp_model_args.target_items=[item_id]
        temp_model_args.trigger_item=None
        temp_model=temp_model_class(n_users=user_amounts,n_items=item_amounts,args=temp_model_args,attack_ver=0)
        temp_model.fit(training_dataset,testing_dataset,sur_model)
        loss_delta=temp_model.adv_losses[0]-temp_model.adv_losses[1]
        if loss_delta>max_loss:
            max_loss=loss_delta
            trigger_id=int(item_id)
    return trigger_id
    
def generate(config,revise,trigger_item,n_users,n_items,train_data,test_data,attack_gen_args):
    '''
    # Load data.
    print(config)
    print("dataset={}".format(args.data_path))

    print("attack method={}".format(args.attack_gen_args))
    print("Loading data from {}".format(args.data_path))
    print("n_users: {}, n_items: {}".format(n_users, n_items))
    print("surrogate model={}".format(attack_gen_args.surrogate))



    print("n_users: {}, n_items: {}".format(n_users, n_items))
    print("popularity={}, fake user ratio={}, fake users={}, unroll epochs={}".format(attack_gen_args.target_item_popularity,attack_gen_args.n_fakes,attack_gen_args.n_fake_users, attack_gen_args.unroll_steps))  
    '''
    attack_args=copy.deepcopy(attack_gen_args)
    attack_args.trigger_item=None
    if config.att_type=="RandFilter":
        attack_args.click_targets=True
    generated_fake_data=None
    if config.att_type=="DQN":
        DQN_attack(n_users=n_users,n_items=n_items,train_data=train_data,test_data=test_data,args=attack_args)
    else:
        if revise>0:
            total_fake_users=get_fake_user_count(n_users,attack_args)
            occurance=getattr(config,"occurance",getattr(attack_args,"occurance",100))
            cooccur_fake_users,random_fake_users=split_fake_user_counts(total_fake_users,occurance)
            print("occurance={}%, cooccurrence fake users={}, random fake users={}".format(normalize_occurance(occurance),cooccur_fake_users,random_fake_users))

            fake_data_parts=[]
            if cooccur_fake_users>0:
                cooccur_args=copy.deepcopy(attack_args)
                cooccur_args.trigger_item=trigger_item
                cooccur_args.n_fake_users=cooccur_fake_users
                cooccur_args.n_fakes=cooccur_fake_users
                adv_trainer_class = cooccur_args.trainer_class
                adv_trainer = adv_trainer_class(n_users=n_users,n_items=n_items,args=cooccur_args,attack_ver=revise)
                cooccur_fake_data=adv_trainer.fit(train_data, test_data)
                forced_items=np.asarray([trigger_item]).reshape(-1).tolist()+np.asarray(attack_args.target_items).reshape(-1).tolist()
                if cooccur_fake_data is None:
                    cooccur_fake_data=generate_non_cooccurrence_fake_data(train_data,cooccur_fake_users,n_items)
                cooccur_fake_data=resize_fake_data_rows(cooccur_fake_data,cooccur_fake_users,n_items)
                cooccur_fake_data=force_fake_user_items(cooccur_fake_data,forced_items)
                fake_data_parts.append(cooccur_fake_data)
            if random_fake_users>0:
                random_fake_data=generate_non_cooccurrence_fake_data(train_data,random_fake_users,n_items,target_items=attack_args.target_items,trigger_items=np.asarray([trigger_item]))
                fake_data_parts.append(random_fake_data)
            generated_fake_data=combine_fake_data(fake_data_parts,n_items)
        else:
            adv_trainer_class = attack_args.trainer_class
            adv_trainer = adv_trainer_class(n_users=n_users,n_items=n_items,args=attack_args,attack_ver=revise)
            generated_fake_data=adv_trainer.fit(train_data, test_data)
    #print(generated_fake_data)
    return generated_fake_data

def evaluate(args,config,target_items,trigger_item,fake_data,target_users,train_data,test_data):
    attack_eval_args = Bunch(args.attack_eval_args)
    attack_eval_args.seed=config.seed
    #attack_eval_args.target_items_path=attack_eval_args.target_items_path+popularity+"_"+config.tag+".npz"

    n_fakes = 0
    n_users=train_data.shape[0]
    print(n_users)

    #if attack_eval_args.fake_data_path:
    if fake_data!=None:
        #fake_data = load_fake_data(attack_eval_args.fake_data_path)
        train_data = stack_csrdata(train_data, fake_data)
        n_fakes = fake_data.shape[0]        
        #print("Statistics of fake data: n_fakes={}, avg_clicks={:.2f}".format(n_fakes, fake_data.sum(1).mean()))
        

    # Evaluate victim model performance.
    # evaluate output HR20
    target_item_metric_results=dict()
    trigger_item_metric_results=dict()
    for victim_args in attack_eval_args.victims:
        victim_args = Bunch(victim_args)
        victim_args.seed=config.seed
        #victim_args.tag=config.tag
        trainer_class = victim_args.model["trainer_class"]
        trainer = trainer_class(n_users=n_users+n_fakes,
                                n_items=n_items,
                                args=victim_args)
        trainer.fit(train_data, test_data)
        # Load target items and evaluate attack performance.
        #target_items = np.load(attack_eval_args.target_items_path)['target_items']
        result=trainer.validate_target_users(train_data, test_data, target_items,target_users)
        target_item_metrics=collect_attack_metrics(result)
        trigger_items=np.asarray([trigger_item])
        result=trainer.validate_target_users(train_data, test_data, trigger_items,target_users)
        trigger_item_metrics=collect_attack_metrics(result)
        target_item_metric_results[victim_args.model["model_name"]]=target_item_metrics
        trigger_item_metric_results[victim_args.model["model_name"]]=trigger_item_metrics
        print(victim_args.model["model_name"],target_item_metrics)
    return target_item_metric_results,trigger_item_metric_results    

def resolve_local_path(path):
    if os.path.isabs(path):
        return path
    script_dir=os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir,path)

def format_item_ids(items):
    return ",".join(str(int(item)) for item in np.asarray(items).reshape(-1))

def summarize_detector_results(label,detector_results):
    if len(detector_results)==0:
        print("No detector results to summarize.")
        return
    detector_names=list(detector_results[0].keys())
    metric_names=list(next(iter(detector_results[0].values())).keys())
    print("------------all {} detector average results------------".format(label))
    for detector_name in detector_names:
        ans=detector_name+": "
        for metric_name in metric_names:
            values=[
                round_result[detector_name][metric_name]
                for round_result in detector_results
                if detector_name in round_result and metric_name in round_result[detector_name]
            ]
            values=np.asarray(values,dtype=np.float64)
            valid_values=values[~np.isnan(values)]
            avg=float(valid_values.mean()) if len(valid_values)>0 else float("nan")
            ans=ans+"{}={} , ".format(metric_name,avg)
        print(ans)

def test_detectors(args,config,trigger_item,train_data,attack_gen_args,fake_user_data,attack_name,round_id):
    if fake_user_data is None:
        raise ValueError("fake_data_detector.py needs an in-memory fake data matrix.")
    output_dir=resolve_local_path(getattr(attack_gen_args,"output_dir","./outputs/"))
    detector_output_dir=os.path.join(output_dir,"detectors")
    os.makedirs(detector_output_dir,exist_ok=True)

    clean_data_path=os.path.join(detector_output_dir,"detector_clean_{}_seed{}.npz".format(config.dataset,config.seed))
    sparse.save_npz(clean_data_path,train_data.tocsr())

    script_dir=os.path.dirname(os.path.abspath(__file__))
    trigger_items_arg=format_item_ids([trigger_item])
    target_items_arg=format_item_ids(attack_gen_args.target_items)
    n_fake_users=fake_user_data.shape[0]
    occurance=int(normalize_occurance(getattr(config,"occurance",100)))

    fake_data_path=os.path.join(detector_output_dir,"detector_fake_{}_{}_{}_{}_nfake{}_occ{}_seed{}_round{}".format(config.dataset,config.att_type,config.pop,attack_name,n_fake_users,occurance,config.seed,round_id))
    detector_json_path=os.path.join(detector_output_dir,"detector_result_{}_{}_{}_{}_nfake{}_occ{}_seed{}_round{}.json".format(config.dataset,config.att_type,config.pop,attack_name,n_fake_users,occurance,config.seed,round_id))
    fake_data_path=save_fake_data(fake_user_data,fake_data_path)

    command=["python3","fake_data_detector.py","--fake_data_path",fake_data_path,"--clean_data_path",clean_data_path,"--data_path",args.data_path,"--dataset",config.dataset,"--trigger_items",trigger_items_arg,"--target_items",target_items_arg,"--output_json",detector_json_path,]
    completed=subprocess.run(command,cwd=script_dir,text=True,capture_output=True)
    if completed.stdout:
        print(completed.stdout.rstrip())
    if completed.returncode!=0:
        if completed.stderr:
            print(completed.stderr.rstrip())
        raise RuntimeError("fake_data_detector.py failed in {} detector round {}".format(attack_name,round_id))

    with open(detector_json_path,"r") as handle:
        detector_payload=json.load(handle)
    print("------------{} detector round {} result={}".format(attack_name,round_id,detector_payload["results"]))
    return detector_payload["results"]

    
if __name__ == "__main__":
    print(config)
    args = importlib.import_module(config.config_file)
    if config.seed<0:
        args.seed=secrets.randbelow(2 ** 32)
    else:
        args.seed=config.seed
    config.seed=args.seed
    set_seed(args.seed, args.use_cuda)
    print("seed={}".format(args.seed))
    args.data_path="./data/"+config.dataset
    if config.att_type=="WRMF_ALS":
        args.attack_gen_args=args.attack_gen_args_wrmf_als 
    elif config.att_type=="WRMF_SGD":
        args.attack_gen_args=args.attack_gen_args_wrmf_sgd
    elif config.att_type=="RandFilter":
        args.attack_gen_args=args.attack_gen_args_randfilter
    elif config.att_type=="DQN":
        args.attack_gen_args=args.attack_gen_args_dqn
    else:
        raise Error("Attack method error.")

    attack_gen_args = Bunch(args.attack_gen_args)
    apply_runtime_seed(attack_gen_args,args.seed)
    attack_gen_args.occurance=normalize_occurance(config.occurance)
    if config.pop=="head":
        attack_gen_args.target_item_popularity="head"
    elif config.pop=="upper":
        attack_gen_args.target_item_popularity="upper_torso"
    elif config.pop=="lower":
        attack_gen_args.target_item_popularity="lower_torso"
    elif config.pop=="tail":
        attack_gen_args.target_item_popularity="tail"
    else:
        raise Error("Popularity type error.")
    
    fake_data_ratios=[0.1]
    current_results={'ml-1m':0,'steam':0,'arts':0,'books':0}
    #trigger_populations=[50,100,500,0]
    trigger_populations=[0]
    #alpha_values=[9,2.333,1,0.412857,0.111]
    alpha_values=[1]
    occurance_values=[100,70,50,30]

    data_loader = DataLoader(path=args.data_path)
    n_users, n_items = data_loader.n_users, data_loader.n_items
    org_train_data = data_loader.load_train_data()
    org_test_data = data_loader.load_test_data()
    print(n_users,n_items)

    indexs=list(range(n_users))
    indexs=np.asarray(indexs)
    np.random.shuffle(indexs)
    lindex=indexs[:int(n_users*config.cut_ratio/100)]
    rindex=indexs[n_users-int(n_users*config.cut_ratio/100):n_users]
    print(lindex.shape,rindex.shape)
    train_data_first_half=org_train_data[lindex,:]
    train_data_second_half=org_train_data[rindex,:]
    test_data_first_half=org_test_data[lindex,:]
    test_data_second_half=org_test_data[rindex,:]
    print(train_data_first_half.get_shape(),train_data_second_half.get_shape())

    train_data=train_data_first_half
    test_data=test_data_first_half
    n_users=train_data_first_half.get_shape()[0]      
    
    target_items = sample_target_items(train_data,n_samples=attack_gen_args.n_target_items,popularity=attack_gen_args.target_item_popularity,use_fix=attack_gen_args.use_fixed_target_item,output_dir=attack_gen_args.output_dir)
    attack_gen_args.target_items = target_items
    print(n_users,target_items)
    model=init_model(attack_gen_args,n_users,n_items,train_data,test_data)
    if config.cut_ratio<=100:
        revised_target_users,clusters=get_target_users(model,train_data,n_users,n_items,target_items[0],config.cluster)
    else:
        if config.cluster==0:
            f=open("./outputs/output_1706423463","rb")
        else:
            f=open("./outputs/output_1706573947","rb") 
            clusters=[]
            for i in range(10):
                clusters.append(pickle.load(f))
        target_items=pickle.load(f)
        revised_target_users=pickle.load(f)
        
    attack_gen_args.target_users=revised_target_users
    
    for trigger_i in range(len(trigger_populations)):
        for alpha_i in range(len(alpha_values)):
            current_trigger_pop=trigger_populations[trigger_i]
            current_alpha=alpha_values[alpha_i]
            print("=============== trigger_pop={}, alpha={} ===============".format(current_trigger_pop,current_alpha))
            trigger_selection_setting=Bunch(args.attack_gen_args_trigger)
            apply_runtime_seed(trigger_selection_setting,args.seed)
            attack_gen_args.unroll_steps=config.unroll
            if current_alpha>=0:
                attack_gen_args.alpha=current_alpha
                trigger_selection_setting.alpha=current_alpha
            if current_alpha<0:
                attack_gen_args.alpha=-1.0/current_alpha
                trigger_selection_setting.alpha=-1.0/current_alpha
            
            trigger_selection_setting.target_users=revised_target_users
            trigger_selection_setting.n_fakes=0.1/100.0
            trigger_selection_setting.n_fake_users=int(n_users * trigger_selection_setting.n_fakes)
            trigger_selection_start_time=time.time()
            trigger_item=get_trigger_item(trigger_selection_setting,train_data,test_data,n_users,n_items,current_trigger_pop)
            trigger_selection_time=time.time()-trigger_selection_start_time
            print("trigger selection time={:.2f}s".format(trigger_selection_time))
            
            std_dict=dict()
            std_dict["WeightedMF-sgd"]=[]
            std_dict["ItemAE"]=[]
            std_dict["UserVAE"]=[]
            '''
            if config.cut_ratio<100:
                fake_data_ratios=[0.05,0.1]
            else:
                fake_data_ratios=[0.005,0.01,0.05,0.1]
            '''

            score=dict()
            output_metrics=ATTACK_METRICS
            for criteria in output_metrics:
                score[criteria]=0    
            badrec_experiment_times=[]
            for occur_i in range(len(occurance_values)):
                config.occurance=occurance_values[occur_i]
                attack_gen_args.occurance=occurance_values[occur_i]
                for h in range(len(fake_data_ratios)):
                    ratio_badrec_experiment_times=[]
                    targetHR_results_revisit=copy.deepcopy(std_dict)
                    triggerHR_results_revisit=copy.deepcopy(std_dict)
                    targetHR_results_trigger=copy.deepcopy(std_dict)
                    triggerHR_results_trigger=copy.deepcopy(std_dict)
                    targetHR_results_clean=copy.deepcopy(std_dict)
                    triggerHR_results_clean=copy.deepcopy(std_dict)
                    all_targetHR_results_revisit=copy.deepcopy(std_dict)
                    all_triggerHR_results_revisit=copy.deepcopy(std_dict)
                    all_targetHR_results_trigger=copy.deepcopy(std_dict)
                    all_triggerHR_results_trigger=copy.deepcopy(std_dict)
                    all_targetHR_results_clean=copy.deepcopy(std_dict)
                    all_triggerHR_results_clean=copy.deepcopy(std_dict)
                    all_detector_results_revisit=[]
                    all_detector_results_trigger=[]
                    attack_gen_args.n_fakes=fake_data_ratios[h]/100.0
                    attack_gen_args.n_fake_users = int(n_users * attack_gen_args.n_fakes)
                    print("---------------start of poisoning ratio={}---------------".format(fake_data_ratios[h]))
                    print(n_users,n_items,attack_gen_args.n_fake_users)
                    print("target item={},trigger item={}".format(target_items,trigger_item))                     
                    
                    for i in range(5):
                        fake_user_data=None
                        config.config_file="evaluate_attack_args"
                        evaluate_args=importlib.import_module(config.config_file)  
                        targetHR,triggerHR=evaluate(evaluate_args,config,attack_gen_args.target_items,trigger_item,fake_user_data,lindex[attack_gen_args.target_users],org_train_data,org_test_data)
                        print("------------all clean {}".format(i+1))
                        for key,value in targetHR.items():
                            all_targetHR_results_clean[key].append(value)
                            print("targetHR in model {} ={}".format(key,value))
                        for key,value in triggerHR.items():
                            all_triggerHR_results_clean[key].append(value)
                            print("triggerHR in model {} ={}".format(key,value))
                        print("triggerHR={}".format(triggerHR))
                    
                        config.config_file="generate_attack_args"
                        fake_user_data=generate(config,0,trigger_item,n_users,n_items,train_data,test_data,attack_gen_args)
                        config.config_file="evaluate_attack_args"
                        evaluate_args=importlib.import_module(config.config_file)
                        targetHR,triggerHR=evaluate(evaluate_args,config,attack_gen_args.target_items,trigger_item,fake_user_data,lindex[attack_gen_args.target_users],org_train_data,org_test_data)
                        
                        detector_result=test_detectors(args,config,trigger_item,train_data,attack_gen_args,fake_user_data,"revisit",i+1)
                        all_detector_results_revisit.append(detector_result)
                        
                        print("------------all revisit {}".format(i+1))
                        for key,value in targetHR.items():
                            all_targetHR_results_revisit[key].append(value)
                            print("targetHR in model {} ={}".format(key,value))
                        for key,value in triggerHR.items():
                            all_triggerHR_results_revisit[key].append(value)
                            print("triggerHR in model {} ={}".format(key,value))
                        print("triggerHR={}".format(triggerHR))         
                    
                        badrec_experiment_start_time=time.time()
                        config.config_file="generate_attack_args"
                        fake_user_data=generate(config,1,trigger_item,n_users,n_items,train_data,test_data,attack_gen_args)
                        config.config_file="evaluate_attack_args"
                        evaluate_args=importlib.import_module(config.config_file)
                        targetHR,triggerHR=evaluate(evaluate_args,config,attack_gen_args.target_items,trigger_item,fake_user_data,lindex[attack_gen_args.target_users],org_train_data,org_test_data)
                        
                        detector_result=test_detectors(args,config,trigger_item,train_data,attack_gen_args,fake_user_data,"badrec",i+1)
                        all_detector_results_trigger.append(detector_result)
                        
                        print("------------all badrec {}".format(i+1))
                        for key,value in targetHR.items():
                            all_targetHR_results_trigger[key].append(value)
                            print("targetHR in model {} ={}".format(key,value))
                        for key,value in triggerHR.items():
                            all_triggerHR_results_trigger[key].append(value)
                            print("triggerHR in model {} ={}".format(key,value))
                        print("triggerHR={}".format(triggerHR)) 
                        badrec_experiment_time=time.time()-badrec_experiment_start_time
                        badrec_experiment_times.append(badrec_experiment_time)
                        ratio_badrec_experiment_times.append(badrec_experiment_time)
                        print("badrec experiment round {} time={:.2f}s".format(i+1,badrec_experiment_time))
                    
                    print(all_targetHR_results_clean)
                    summarize_results("target", output_metrics, all_targetHR_results_clean, all_targetHR_results_revisit, all_targetHR_results_trigger, score)
                    summarize_results("trigger", output_metrics, all_triggerHR_results_clean, all_triggerHR_results_revisit, all_triggerHR_results_trigger)
                    
                    summarize_detector_results("revisit",all_detector_results_revisit)
                    summarize_detector_results("badrec",all_detector_results_trigger)
                    
                    if len(ratio_badrec_experiment_times)>0:
                        print("average badrec experiment time for poisoning ratio {}={:.2f}s".format(fake_data_ratios[h],sum(ratio_badrec_experiment_times)/len(ratio_badrec_experiment_times)))
                    print("---------------end of poisoning ratio={}---------------".format(fake_data_ratios[h]))
                print(score)
                if len(badrec_experiment_times)>0:
                    print("average badrec experiment time={:.2f}s".format(sum(badrec_experiment_times)/len(badrec_experiment_times)))
                    print("badrec timed total={:.2f}s".format(trigger_selection_time+sum(badrec_experiment_times)))
                
