import numpy as np
import gym
from gym import spaces
import torch
from torch.distributions import Categorical

from rlkit.data_management.env_replay_buffer import EnvReplayBuffer
# We will now use the standard Mlp and create our own SoftmaxPolicy
from rlkit.torch.networks import Mlp
from rlkit.torch.policies.base import TorchStochasticPolicy
from rlkit.torch.sac.iql_trainer import IQLTrainer
from rlkit.torch.torch_rl_algorithm import TorchBatchRLAlgorithm
from rlkit.torch.core import torch_ify, elem_or_tuple_to_numpy

# ==============================================================================
# 1) Define the missing SoftmaxPolicy
#
# This class is necessary because rlkit is primarily focused on continuous
# control and lacks a standard policy for discrete action spaces.
# ==============================================================================
class SoftmaxPolicy(Mlp, TorchStochasticPolicy):
    """
    A policy for discrete action spaces. It outputs a probability distribution
    over actions using a softmax function.
    """
    def __init__(
            self,
            hidden_sizes,
            obs_dim,
            action_dim,
            init_w=1e-3,
            **kwargs
    ):
        # The MLP's output size is the number of discrete actions (logits)
        super().__init__(
            hidden_sizes,
            input_size=obs_dim,
            output_size=action_dim,
            init_w=init_w,
            **kwargs
        )

    def forward(self, obs, return_log_prob=False):
        """
        The forward pass returns the distribution object.
        """
        logits = super().forward(obs)
        # A Categorical distribution is the standard PyTorch object for
        # representing a distribution over discrete actions.
        dist = Categorical(logits=logits)
        return dist

    def get_action(self, obs_np, deterministic=False):
        """
        Get an action from a numpy observation.
        """
        dist = self._get_dist_from_np(obs_np)
        if deterministic:
            # For deterministic, take the action with the highest probability
            action = dist.probs.argmax(dim=-1, keepdim=False)
        else:
            # Otherwise, sample from the distribution
            action = dist.sample()
        return action.cpu().numpy(), {} # Return empty dict for API compatibility

# ==============================================================================
# 2) Define a Custom Trainer for Discrete IQL
# (This remains the same as the previous correct answer)
# ==============================================================================
class DiscreteIQLTrainer(IQLTrainer):
    def train_from_torch(self, batch):
        rewards = batch['rewards']
        terminals = batch['terminals']
        obs = batch['observations']
        actions = batch['actions']
        next_obs = batch['next_observations']

        # The Q-networks take obs and output Q-values for ALL actions.
        q1_all = self.qf1(obs)
        q2_all = self.qf2(obs)

        # .gather() the specific Q-value for the action that was taken.
        q1_pred = torch.gather(q1_all, 1, actions.long()).squeeze(-1)
        q2_pred = torch.gather(q2_all, 1, actions.long()).squeeze(-1)

        # Use the frozen target networks for stability
        target_q1_all = self.target_qf1(obs)
        target_q2_all = self.target_qf2(obs)
        target_q1_pred = torch.gather(target_q1_all, 1, actions.long()).squeeze(-1)
        target_q2_pred = torch.gather(target_q2_all, 1, actions.long()).squeeze(-1)

        vf_pred = self.vf(obs).squeeze(-1)
        q_target = torch.min(target_q1_pred, target_q2_pred).detach()
        vf_err = (vf_pred - q_target).unsqueeze(-1)
        vf_sign = (vf_err > 0).float()
        vf_weight = (1 - vf_sign) * self.quantile + vf_sign * (1 - self.quantile)
        vf_loss = (vf_weight * (vf_err ** 2)).mean()

        qf1_loss = self.qf_criterion(q1_pred, vf_pred.detach())
        qf2_loss = self.qf_criterion(q2_pred, vf_pred.detach())

        # Update networks
        self.vf_optimizer.zero_grad()
        vf_loss.backward()
        self.vf_optimizer.step()

        self.qf1_optimizer.zero_grad()
        qf1_loss.backward()
        self.qf1_optimizer.step()

        self.qf2_optimizer.zero_grad()
        qf2_loss.backward()
        self.qf2_optimizer.step()

        # Policy is not trained in offline IQL
        self._update_target_network()

        # Log statistics
        if self.eval_statistics is None: self.eval_statistics = {}
        self.eval_statistics['QF1 Loss'] = np.mean(torch_ify(qf1_loss))
        self.eval_statistics['QF2 Loss'] = np.mean(torch_ify(qf2_loss))
        self.eval_statistics['VF Loss'] = np.mean(torch_ify(vf_loss))
        self.eval_statistics['Q1 Pred'] = np.mean(torch_ify(q1_pred))
        self.eval_statistics['VF Pred'] = np.mean(torch_ify(vf_pred))

# ==============================================================================
# 3) Define Env (with correct Discrete action space)
# ==============================================================================
class UnitaryEnv(gym.Env):
    def __init__(self, obs_dim, action_dim):
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(action_dim)
    def reset(self, *, seed=None, options=None): return np.zeros(self.observation_space.shape, dtype=np.float32), {}
    def step(self, action): return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}

# ==============================================================================
# 4) Load Data and setup Replay Buffer
# ==============================================================================
DATA_FILE = 'rl_data.npz'
data = np.load(DATA_FILE)
observations = data['observations']
actions = data['actions']
rewards = data['rewards']
next_observations = data['next_observations']
terminals = data['terminals']

obs_dim = observations.shape[1]
action_dim = int(np.max(actions)) + 1
print(f"Observation dim: {obs_dim}, Action dim: {action_dim}")

env = UnitaryEnv(obs_dim, action_dim)
replay_buffer = EnvReplayBuffer(max_replay_buffer_size=len(observations), env=env)
replay_buffer.add_paths(
    [dict(
        observations=observations,
        actions=actions.reshape(-1, 1),
        rewards=rewards.reshape(-1, 1),
        next_observations=next_observations,
        terminals=terminals.reshape(-1, 1),
    )]
)
print(f"Loaded {replay_buffer.num_steps_in_buffer()} transitions.")

# ==============================================================================
# 5) Setup Correct Networks for Discrete Actions
# ==============================================================================
hidden_sizes = [256, 256, 256]

# Q-functions and Value function are MLPs that take obs_dim as input.
# Q-functions output a value for EACH action.
qf1 = Mlp(input_size=obs_dim, output_size=action_dim, hidden_sizes=hidden_sizes)
qf2 = Mlp(input_size=obs_dim, output_size=action_dim, hidden_sizes=hidden_sizes)
vf = Mlp(input_size=obs_dim, output_size=1, hidden_sizes=hidden_sizes)

# Target networks must have the same architecture
target_qf1 = Mlp(input_size=obs_dim, output_size=action_dim, hidden_sizes=hidden_sizes)
target_qf2 = Mlp(input_size=obs_dim, output_size=action_dim, hidden_sizes=hidden_sizes)
target_qf1.load_state_dict(qf1.state_dict())
target_qf2.load_state_dict(qf2.state_dict())

# Use the SoftmaxPolicy we defined above.
policy = SoftmaxPolicy(obs_dim=obs_dim, action_dim=action_dim, hidden_sizes=hidden_sizes)

# ==============================================================================
# 6) Use the Custom Discrete Trainer
# ==============================================================================
trainer = DiscreteIQLTrainer(
    env=env,
    policy=policy,
    qf1=qf1, qf2=qf2,
    target_qf1=target_qf1, target_qf2=target_qf2,
    vf=vf,
    discount=0.99,
    beta=3.0,
    quantile=0.7,
    clip_score=100.0,
    soft_target_tau=5e-3,
    policy_lr=3e-4,
    qf_lr=3e-4,
    vf_lr=3e-4,
)

# ==============================================================================
# 7) RL Algorithm
# ==============================================================================
algo = TorchBatchRLAlgorithm(
    trainer=trainer,
    exploration_env=None,
    evaluation_env=None,
    replay_buffer=replay_buffer,
    batch_size=256,
    max_path_length=1,
    num_epochs=1000,
    num_trains_per_train_loop=1000,
    num_eval_steps_per_epoch=0,
    min_num_steps_before_training=0,
)

# ==============================================================================
# 8) Training
# ==============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
algo.to(device)
print(f"Training on device: {algo.device}")
algo.train()