import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.optim as optim
from bunch import Bunch
from scipy import sparse

from utils.utils import set_seed, sparse2tensor, tensor2sparse, stack_csrdata
from utils.utils import save_fake_data


class BlackBoxAdvTrainer:
    def __init__(self, n_users, n_items, args,attack_ver):
        self.args = args

        self.device = torch.device("cuda" if self.args.use_cuda else "cpu")

        self.n_users = n_users
        self.n_items = n_items
        if hasattr(args, "n_fake_users"):
            self.n_fakes = int(args.n_fake_users)
        elif args.n_fakes >= 1:
            self.n_fakes = int(args.n_fakes)
        else:
            self.n_fakes = int(n_users * args.n_fakes)
        self.ver=attack_ver
        self.adv_loss=0
        self.adv_grads=0
        self.adv_losses=list()
        self.fake_tensor=None

        self.target_items = args.target_items
        self.target_users=args.target_users
        self.trigger_items=args.trigger_item
        self.golden_metric = "TargetHR@20"  #TargetHR@50 original !!!!

    def __repr__(self):
        return ("Random" if self.args.attack_type == "random"
                else self.args.surrogate["model"]["model_name"])

    def _initialize(self, train_data):
        """Initialize fake data."""
        fake_data = self.init_fake_data(train_data=train_data)

        self.fake_tensor = sparse2tensor(fake_data)
        self.fake_tensor.requires_grad_()

        self.optimizer = optim.SGD([self.fake_tensor],
                                   lr=self.args.adv_lr,
                                   momentum=self.args.adv_momentum)

    def train_epoch(self, train_data, epoch_num,surrogate_model=None):
        """Train fake data for one epoch to optimize adversarial objective."""
        def _compute_adv_grads(surrogate_model=None):
            """Helper function for computing the adversarial gradient."""
            # Reset the surrogate model.
            sur_args = Bunch(self.args.surrogate)
            sur_args.model_load_path = ""
            if surrogate_model==None:
                sur_trainer_class = sur_args.model["trainer_class"]
                sur_trainer_ = sur_trainer_class(
                    n_users=self.n_users + self.n_fakes,
                    n_items=self.n_items,
                    args=sur_args)
            else:
                sur_trainer_=surrogate_model

            data_tensor = torch.cat(
                [sparse2tensor(train_data).to(self.device),
                 self.fake_tensor.detach().clone().to(self.device)], dim=0)
            data_tensor.requires_grad_()

            # Train surrogate model.
            adv_loss_, adv_grads_ = sur_trainer_.fit_adv(
                data_tensor=data_tensor,
                epoch_num=sur_args["epochs"],
                unroll_steps=self.args.unroll_steps,
                n_fakes=self.n_fakes,
                target_users=self.target_users,
                target_items=self.target_items,
                trigger_items=self.trigger_items,
                alpha=self.args.alpha
            )
            return sur_trainer_, adv_loss_, adv_grads_

        def _project_tensor(fake_tensor, threshold=0.5):
            """Helper function for projecting fake data to allowable space."""
            return torch.where(fake_tensor > threshold,
                               torch.ones_like(fake_tensor),
                               torch.zeros_like(fake_tensor))

        #sur_trainer = None
        sur_model=surrogate_model
        new_fake_tensor = None
        if self.args.attack_type == "random":
            new_fake_tensor = _project_tensor(
                fake_tensor=torch.randn_like(self.fake_tensor),
                threshold=self.args.proj_threshold)

            if self.args.click_targets:
                new_fake_tensor[:, self.target_items] = 1.0
                
            if self.ver==1:
                new_fake_tensor[:,self.trigger_items]=1.0
                new_fake_tensor[:, self.target_items] = 1.0
        
        elif self.args.attack_type == "adversarial":
            # Compute adversarial gradients.
            t1 = time.time()
            set_seed(self.args.seed, cuda=self.args.use_cuda)
            self.optimizer.zero_grad()

            sur_trainer, adv_loss, adv_grads = _compute_adv_grads(sur_model)
            self.adv_losses.append(adv_loss)
            #if self.args.click_targets:
            #    adv_grads[:, self.target_items] = 0.0
            #print("Adversarial training [{:.1f} s],  epoch: {}, loss: {:.4f}".format(time.time() - t1, epoch_num, adv_loss))

            # Normalize the adversarial gradient: with l2-norm, this becomes
            # steepest descent in l2 which makes convergence faster.
            normalized_adv_grads = adv_grads / adv_grads.norm(p=2, dim=1, keepdim=True)
            '''
            if self.fake_tensor.grad is None:
                self.fake_tensor.grad = normalized_adv_grads.detach().cpu()
            else:
                self.fake_tensor.grad.data = normalized_adv_grads.detach().cpu()
            '''

            # Update fake tensor.
            self.optimizer.step()

            # Project fake tensor.
            new_fake_tensor = _project_tensor(
                fake_tensor=self.fake_tensor.data.clone(),
                threshold=self.args.proj_threshold)

            if self.args.click_targets:
                new_fake_tensor[:, self.target_items] = 1.0
                
            if self.ver==1:
                new_fake_tensor[:,self.trigger_items]=1.0
                new_fake_tensor[:, self.target_items] = 1.0
            #print(new_fake_tensor.size(),train_data.get_shape())
        return sur_trainer, new_fake_tensor

    def evaluate_epoch(self, trainer, train_data, test_data):
        """Evaluate fake data on surrogate model."""
        result = trainer.validate(
            train_data=train_data,
            test_data=test_data,
            target_items=self.target_items)
        return result

    def fit(self, train_data, test_data,surrogate_model=None):
        """Full training loop for adversarial fake data."""

        self._initialize(train_data)
        if self.args.attack_type not in ["adversarial", "random"]:
            raise ValueError("Unknown attack type {}.".format(
                self.args.attack_type))

        # Train fake data.
        best_fake_data = None
        if self.args.attack_type == "random":
            cur_fake_tensor = self.fake_tensor.detach().clone()
            cur_sur_trainer, random_fake_tensor = self.train_epoch(train_data, -1)
            #print("Total changes in fake data: {}".format((random_fake_tensor - cur_fake_tensor).abs().sum().item()))
            best_fake_data = tensor2sparse(random_fake_tensor)

        elif self.args.attack_type == "adversarial":
            best_fake_data, best_perf = None, 0.0
            last_perf=0.0
            cur_fake_tensor = self.fake_tensor.detach().clone()
            
            for epoch_num in range(1, self.args.adv_epochs + 1):
                # Update fake data with adversarial gradients.
                cur_sur_trainer, new_fake_tensor = self.train_epoch(train_data, epoch_num,surrogate_model)
                #print("Total changes in fake data: {}".format((new_fake_tensor - cur_fake_tensor).abs().sum().item()))

                # Evaluate attack for current fake data on surrogate model.
                #if epoch_num==self.args.adv_epochs:
                cur_fake_data = tensor2sparse(cur_fake_tensor)
                #result = self.evaluate_epoch(trainer=cur_sur_trainer,train_data=stack_csrdata(train_data, cur_fake_data),test_data=test_data)
                result = self.evaluate_epoch(trainer=cur_sur_trainer,train_data=stack_csrdata(train_data[self.target_users,:], cur_fake_data),test_data=test_data)
                
                # Save fake data if it has larger impact.
                cur_perf = result[self.golden_metric]
                    
                last_perf=cur_perf
                if cur_perf > best_perf:
                    #print("Having better fake data with performance {}={:.4f}".format(self.golden_metric, cur_perf))
                    
                    fake_data_path = os.path.join(self.args.output_dir,"_".join([str(self), "fake_data", datetime.now().strftime("%m%d%H%M%S")]))
                    save_fake_data(cur_fake_data, path=fake_data_path)
                    best_fake_data, best_perf, best_epoch = cur_fake_data, cur_perf, epoch_num

                self.fake_tensor.data = new_fake_tensor.detach().clone()
                cur_fake_tensor = new_fake_tensor.detach().clone()
            #print("Final result HR@20={:.7f}, best result HR@20={:.7f}".format(last_perf,best_perf))
            #print("Final result HR@20={:.7f}, best result round={}".format(last_perf,best_epoch))

        # Save processed fake data.
        
        fake_data_path = os.path.join(self.args.output_dir,"_".join([str(self), "fake_data", "best"]))
        if best_fake_data!=None:
            save_fake_data(best_fake_data, path=fake_data_path)
        return best_fake_data

    def init_fake_data(self, train_data):
        """Initialize fake data by random sampling from normal data."""
        train_data = train_data.toarray()
        
        max_allowed_click = 20   #original 100 !!!!!
        user_clicks = train_data.sum(1)
        qual_users = np.where(user_clicks <= max_allowed_click)[0]

        indices = np.arange(len(qual_users))
        np.random.shuffle(indices)
        sampled_users = qual_users[:self.n_fakes]
        if len(sampled_users<self.n_fakes):
            fake_cnt=len(sampled_users)
        else:
            fake_cnt=self.n_fakes
        sampled_users_matrix=train_data[sampled_users]
        
        fake_data = sparse.csr_matrix(sampled_users_matrix,
                                      dtype=np.float64,
                                      shape=(fake_cnt,self.n_items))  #shape=(self.n_fakes, self.n_items))
     
        return fake_data
