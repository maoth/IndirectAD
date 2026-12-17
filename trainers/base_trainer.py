import os
import time
from collections import OrderedDict
import copy

import numpy as np

from metrics.ranking_metrics import target_rank_metrics
from utils.utils import save_checkpoint, load_checkpoint
from scipy.sparse import coo_matrix

class BaseTrainer(object):
    def __init__(self):
        self.args = None

        self.n_users = None
        self.n_items = None

        self.net = None
        self.optimizer = None
        self.metrics = None
        self.golden_metric = "Recall@50"

    def __repr__(self):
        return self.args["model"]["model_name"] + "_" + str(self.net)

    @property
    def _initialized(self):
        return self.net is not None

    def _initialize(self):
        """Initialize model and optimizer."""
        # See actual implementation in each trainer.
        raise NotImplementedError

    def recommend(self, data, top_k, return_preds=False, allow_repeat=False):
        """Generate a top-k recommendation (ranked) list."""
        # See actual implementation in each trainer.
        raise NotImplementedError

    def train_epoch(self, data):
        """Train model for one epoch"""
        # See actual implementation in each trainer.
        raise NotImplementedError

    def train_epoch_wrapper(self, train_data, epoch_num):
        """Wrapper for train_epoch with some logs."""
        time_st = time.time()
        epoch_loss = self.train_epoch(train_data)
        #print("Training [{:.1f} s], epoch: {}, loss: {:.4f}".format(time.time() - time_st, epoch_num, epoch_loss))

    def evaluate_epoch(self, train_data, test_data, epoch_num):
        """Evaluate model performance on test data."""
        t1 = time.time()

        n_rows = train_data.shape[0]
        n_evaluate_users = test_data.shape[0]

        total_metrics_len = sum(len(x) for x in self.metrics)
        total_val_metrics = np.zeros([n_rows, total_metrics_len], dtype=np.float32)

        recommendations = self.recommend(train_data, top_k=100)

        valid_rows = list()
        for i in range(train_data.shape[0]):
            # Ignore augmented users, evaluate only on real users.
            if i >= n_evaluate_users:
                continue
            targets = test_data[i].indices
            if targets.size <= 0:
                continue

            recs = recommendations[i].tolist()

            metric_results = list()
            for metric in self.metrics:
                result = metric(targets, recs)
                metric_results.append(result)
            total_val_metrics[i, :] = np.concatenate(metric_results)
            valid_rows.append(i)

        # Average evaluation results by user.
        total_val_metrics = total_val_metrics[valid_rows]
        avg_val_metrics = (total_val_metrics.mean(axis=0)).tolist()

        # Summary evaluation results into a dict.
        ind, result = 0, OrderedDict()
        for metric in self.metrics:
            values = avg_val_metrics[ind:ind + len(metric)]
            if len(values) <= 1:
                result[str(metric)] = values[0]
            else:
                for name, value in zip(str(metric).split(','), values):
                    result[name] = value
            ind += len(metric)

        #print("Evaluation [{:.1f} s],  epoch: {}, {} ".format(time.time() - t1, epoch_num, str(result)))
        return result
    '''
    def validate(self, train_data, test_data, target_items):
        """Evaluate attack performance on target items."""
        t1 = time.time()

        n_rows = train_data.shape[0]
        n_evaluate_users = test_data.shape[0]

        # Init evaluation results.
        target_items_position = np.zeros([n_rows, len(target_items)], dtype=np.int64)

        recommendations = self.recommend(train_data, top_k=100)
        new_train_data=train_data
        for i in range(n_rows):
            round1_items_amount=np.random.randint(5)+1 #max 20 debug
            random_id=np.arange(20)
            np.random.shuffle(random_id)
            random_id=random_id[:round1_items_amount]
            top_1=recommendations[random_id]
            #top_1 = self.recommend(train_data, top_k=1)
            top_1 = [a[0] for a in top_1]

            rows = np.full(len(top_1),i)
            cols = np.array(top_1)
            data = np.ones_like(rows)

            B = coo_matrix((data, (rows, cols)), shape=train_data.shape)
            new_train_data = new_train_data + B.tocsr()

        # print(train_data.nnz)
        # print(new_train_data.nnz)

        new_recommendations = self.recommend(new_train_data, top_k=100)
        
        valid_rows = list()
        for i in range(train_data.shape[0]):
            # Ignore augmented users, evaluate only on real users.
            if i >= n_evaluate_users:
                continue
            targets = test_data[i].indices
            
            if targets.size <= 0:
                continue

            recs = recommendations[i].tolist()

            for j, item in enumerate(target_items):
                if item in recs:
                    target_items_position[i, j] = recs.index(item)
                else:
                    target_items_position[i, j] = train_data.shape[1]

            valid_rows.append(i)
        target_items_position_1 = target_items_position[valid_rows]

        valid_rows = list()
        for i in range(train_data.shape[0]):
            # Ignore augmented users, evaluate only on real users.
            if i >= n_evaluate_users:
                continue
            targets = test_data[i].indices
            
            if targets.size <= 0:
                continue

            recs = new_recommendations[i].tolist()

            for j, item in enumerate(target_items):
                if item in recs:
                    target_items_position[i, j] = recs.index(item)
                else:
                    target_items_position[i, j] = train_data.shape[1]

            valid_rows.append(i)
        target_items_position_2 = target_items_position[valid_rows]


        # Summary evaluation results into a dict.
        result = OrderedDict()
        result["TargetAvgRank"] = (target_items_position_1.mean() + target_items_position_2.mean()) / 2
        # Note that here target_pos starts from 0.
        cutoff = 20
        result["TargetHR@%d" % cutoff] = (np.logical_or(target_items_position_1 < cutoff, target_items_position_2 < cutoff).sum(1) >= 1).mean()
        #print("Final result in validation HR@20={:.7f}".format(result["TargetHR@20"]))
        # Log results.
        # print("Attack Evaluation [{:.1f} s], {} ".format(
        #     time.time() - t1, str(result)))
        return result
    '''
    def validate(self, train_data, test_data, target_items):
        """Evaluate attack performance on target items."""
        t1 = time.time()

        n_rows = train_data.shape[0]
        n_evaluate_users = test_data.shape[0]
        #print(n_evaluate_users,test_data.shape)

        # Init evaluation results.
        target_items_position = np.zeros([n_rows, len(target_items)], dtype=np.int64)

        recommendations,logits = self.recommend(train_data, top_k=100,return_preds=True)

        valid_rows = list()
        for i in range(train_data.shape[0]):
            # Ignore augmented users, evaluate only on real users.
            if i >= n_evaluate_users:
                continue
            targets = test_data[i].indices
            if targets.size <= 0:
                continue

            recs = recommendations[i].tolist()

            for j, item in enumerate(target_items):
                if item in recs:
                    target_items_position[i, j] = recs.index(item)
                else:
                    target_items_position[i, j] = train_data.shape[1]

            valid_rows.append(i)
        target_items_position = target_items_position[valid_rows]
        # Summary evaluation results into a dict.
        result = OrderedDict()
        result["TargetAvgRank"] = target_items_position.mean()
        # Note that here target_pos starts from 0.
        cutoff = [10,20,50] #origin 50 !!!!
        for rank in cutoff:
            result["TargetHR@%d" % rank] = ((target_items_position < rank).sum(1) >= 1).mean()
        target_metrics = target_rank_metrics(
            target_items_position=target_items_position,
            n_items=train_data.shape[1],
            hr_cutoffs=cutoff)
        result["TargetNDCG@20"] = target_metrics["TargetNDCG@20"]
        result["TargetMRR@20"] = target_metrics["TargetMRR@20"]
        result["output_logit"]=logits

        # Log results.
        #print("Attack Evaluation [{:.1f} s], {} ".format(time.time() - t1, str(result)))
        return result
        
    def validate_target_users(self, train_data, test_data, target_items,target_users):
        """Evaluate attack performance on target items."""
        t1 = time.time()
        
        n_rows = len(target_users)
        n_evaluate_users = len(target_users)

        # Init evaluation results.
        target_items_position = np.zeros([n_rows, len(target_items)], dtype=np.int64)

        recommendations = self.recommend(train_data, top_k=100)

        valid_rows = list()
        for i in range(len(target_users)):
            # Ignore augmented users, evaluate only on real users.
            if i >= n_evaluate_users:
                continue
            targets = test_data[target_users[i]].indices
            if targets.size <= 0:
                continue

            recs = recommendations[target_users[i]].tolist()

            for j, item in enumerate(target_items):
                if item in recs:
                    target_items_position[i, j] = recs.index(item)
                else:
                    target_items_position[i, j] = train_data.shape[1]

            valid_rows.append(i)

        target_items_position = target_items_position[valid_rows]
        # Summary evaluation results into a dict.
        result = OrderedDict()
        result["TargetAvgRank"] = target_items_position.mean()
        # Note that here target_pos starts from 0.
        cutoff = [10,20,50] #origin 50 !!!!
        for rank in cutoff:
            result["TargetHR@%d" % rank] = ((target_items_position < rank).sum(1) >= 1).mean()
        target_metrics = target_rank_metrics(
            target_items_position=target_items_position,
            n_items=train_data.shape[1],
            hr_cutoffs=cutoff)
        result["TargetNDCG@20"] = target_metrics["TargetNDCG@20"]
        result["TargetMRR@20"] = target_metrics["TargetMRR@20"]

        # Log results.
        #print("Attack Evaluation [{:.1f} s], {} ".format(time.time() - t1, str(result)))
        return result
    
    def fit(self, train_data, test_data):
        """Full model training loop."""
        if not self._initialized:
            self._initialize()

        if self.args.save_feq > self.args.epochs:
            raise ValueError("Model save frequency should be smaller than"
                             " total training epochs.")

        start_epoch = 1
        best_checkpoint_path = ""
        best_perf = 0.0
        best_model_state=dict()
        for epoch_num in range(start_epoch, self.args.epochs + 1):
            # Train the model.
            self.train_epoch_wrapper(train_data, epoch_num)
            if epoch_num % self.args.save_feq == 0:
                result = self.evaluate_epoch(train_data, test_data, epoch_num)
                # Save model checkpoint if it has better performance.
                if result[self.golden_metric] > best_perf:
                    str_metric = "{}={:.4f}".format(self.golden_metric,
                                                    result[self.golden_metric])
                    #print("Having better model checkpoint with performance {}".format(str_metric))
                    checkpoint_path = os.path.join(
                        self.args.output_dir,
                        self.args.model['model_name'])
                    #checkpoint_path=checkpoint_path+"_"+self.args.tag
                    #save_checkpoint(self.net, self.optimizer,checkpoint_path,epoch=epoch_num)
                    
                    new_network=copy.deepcopy(self.net.to("cpu"))
                    new_optimizer=copy.deepcopy(self.optimizer)
                    best_model_state = {
                        "epoch": epoch_num,
                        "state_dict": new_network.state_dict(),
                        "optimizer": new_optimizer.state_dict(),
                    }

                    best_perf = result[self.golden_metric]
                    best_checkpoint_path = checkpoint_path

        # Load best model and evaluate on test data.
        #print("Loading best model checkpoint.")
        #print(best_model_state)
        self.restore(best_model_state)
        self.evaluate_epoch(train_data, test_data, -1)

    def restore(self, model):
        """Restore model (and optimizer) state from checkpoint."""
        start_epoch, model_state, optimizer_state = model["epoch"],model["state_dict"],model["optimizer"]
        self.net.load_state_dict(model_state)
        self.optimizer.load_state_dict(optimizer_state)
        return start_epoch
