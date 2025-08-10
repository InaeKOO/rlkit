import numpy as np
import gym
from gym import spaces
import torch
from torch.distributions import Categorical
import torch.nn.functional as F

from rlkit.data_management.env_replay_buffer import EnvReplayBuffer
from rlkit.torch.networks import Mlp
# --- 수정된 부분: 정확한 임포트 경로 ---
from rlkit.torch.sac.policies.base import TorchStochasticPolicy
# --- 수정된 부분 끝 ---
from rlkit.torch.sac.iql_trainer import IQLTrainer
# TorchBatchRLAlgorithm은 더 이상 사용하지 않습니다.
from rlkit.torch.core import torch_ify, elem_or_tuple_to_numpy

# ==============================================================================
# 1) Define the missing SoftmaxPolicy
# ==============================================================================
class SoftmaxPolicy(Mlp, TorchStochasticPolicy):
    def __init__(
            self,
            hidden_sizes,
            obs_dim,
            action_dim,
            init_w=1e-3,
            **kwargs
    ):
        super().__init__(
            hidden_sizes,
            input_size=obs_dim,
            output_size=action_dim,
            init_w=init_w,
            **kwargs
        )

    def forward(self, obs, return_log_prob=False):
        logits = super().forward(obs)
        dist = Categorical(logits=logits)
        return dist

    def get_action(self, obs_np, deterministic=False):
        dist = self._get_dist_from_np(obs_np)
        if deterministic:
            action = dist.probs.argmax(dim=-1, keepdim=False)
        else:
            action = dist.sample()
        return action.cpu().numpy(), {}

# ==============================================================================
# 2) Define a Custom Trainer for Discrete IQL
# ==============================================================================
class DiscreteIQLTrainer(IQLTrainer):
    def train_from_torch(self, batch):
        rewards = batch['rewards'].squeeze(-1)
        terminals = batch['terminals'].squeeze(-1)
        obs = batch['observations']
        actions = batch['actions']
        next_obs = batch['next_observations']

        with torch.no_grad():
            target_q1_next_all = self.target_qf1(next_obs)
            target_q2_next_all = self.target_qf2(next_obs)
            min_target_q_next_all, _ = torch.min(target_q1_next_all, target_q2_next_all).max(dim=1)
            q_target = rewards + (1. - terminals) * self.discount * min_target_q_next_all

            q1_target_all = self.qf1(obs)
            q2_target_all = self.qf2(obs)
            vf_target, _ = torch.min(q1_target_all, q2_target_all).max(dim=1)

        q1_pred = torch.gather(self.qf1(obs), 1, actions.long()).squeeze(-1)
        q2_pred = torch.gather(self.qf2(obs), 1, actions.long()).squeeze(-1)
        qf1_loss = F.mse_loss(q1_pred, q_target)
        qf2_loss = F.mse_loss(q2_pred, q_target)

        vf_pred = self.vf(obs).squeeze(-1)
        vf_err = vf_target - vf_pred
        vf_sign = (vf_err > 0).float()
        vf_weight = vf_sign * self.quantile + (1 - vf_sign) * (1 - self.quantile)
        vf_loss = (vf_weight * (vf_err ** 2)).mean()

        self.qf1_optimizer.zero_grad()
        qf1_loss.backward()
        self.qf1_optimizer.step()

        self.qf2_optimizer.zero_grad()
        qf2_loss.backward()
        self.qf2_optimizer.step()

        self.vf_optimizer.zero_grad()
        vf_loss.backward()
        self.vf_optimizer.step()

        self._update_target_network()

        if self.eval_statistics is None: self.eval_statistics = {}
        self.eval_statistics['QF1 Loss'] = np.mean(torch_ify(qf1_loss))
        self.eval_statistics['QF2 Loss'] = np.mean(torch_ify(qf2_loss))
        self.eval_statistics['VF Loss'] = np.mean(torch_ify(vf_loss))
        self.eval_statistics['Q1 Pred'] = np.mean(torch_ify(q1_pred))
        self.eval_statistics['VF Pred'] = np.mean(torch_ify(vf_pred))
        self.eval_statistics['Q Target'] = np.mean(torch_ify(q_target))

# ==============================================================================
# 3) Define Env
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

num_transitions = len(observations)
agent_infos = [{} for _ in range(num_transitions)]
env_infos = [{} for _ in range(num_transitions)]

replay_buffer.add_paths(
    [dict(
        observations=observations,
        actions=actions.reshape(-1, 1),
        rewards=rewards.reshape(-1, 1),
        next_observations=next_observations,
        terminals=terminals.reshape(-1, 1),
        agent_infos=agent_infos,
        env_infos=env_infos,
    )]
)

print(f"Loaded {replay_buffer.num_steps_can_sample()} transitions.")

# ==============================================================================
# 5) Setup Correct Networks for Discrete Actions
# ==============================================================================
hidden_sizes = [256, 256, 256]

qf1 = Mlp(input_size=obs_dim, output_size=action_dim, hidden_sizes=hidden_sizes)
qf2 = Mlp(input_size=obs_dim, output_size=action_dim, hidden_sizes=hidden_sizes)
vf = Mlp(input_size=obs_dim, output_size=1, hidden_sizes=hidden_sizes)

target_qf1 = Mlp(input_size=obs_dim, output_size=action_dim, hidden_sizes=hidden_sizes)
target_qf2 = Mlp(input_size=obs_dim, output_size=action_dim, hidden_sizes=hidden_sizes)
target_qf1.load_state_dict(qf1.state_dict())
target_qf2.load_state_dict(qf2.state_dict())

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
)

# ==============================================================================
# 7) Define Training Loop Parameters
# (TorchBatchRLAlgorithm 대체)
# ==============================================================================
batch_size = 256
num_epochs = 100
num_trains_per_epoch = 1000

# ==============================================================================
# 8) Training Loop
# (TorchBatchRLAlgorithm 대체)
# ==============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 트레이너와 그 내부의 모든 네트워크를 해당 장치로 이동

print(f"Training on device: {device}")

for epoch in range(num_epochs):
    for _ in range(num_trains_per_epoch):
        # 리플레이 버퍼에서 배치 샘플링
        batch = replay_buffer.random_batch(batch_size)
        # 샘플링된 배치를 trainer의 device로 이동
        batch_torch = torch_ify(batch)
        # 트레이너로 학습 진행
        trainer.train(batch_torch)

    # 매 에포크마다 통계 출력
    stats = trainer.get_diagnostics()
    print(f"========== Epoch {epoch+1}/{num_epochs} ==========")
    for key, value in stats.items():
        # 통계 값은 보통 스칼라 값이므로, 그대로 출력
        print(f"  {key}: {value:.4f}")
    
    # 다음 에포크를 위해 통계 초기화
    trainer.end_epoch(epoch)

print("Training finished.")