import numpy as np
import os
import gym
from gym import spaces
import torch
from torch.distributions import Categorical
import torch.nn.functional as F
import rlkit.torch.pytorch_util as ptu
from qiskit import QuantumCircuit
from rlkit.data_management.env_replay_buffer import EnvReplayBuffer
from rlkit.torch.networks import Mlp
# --- 수정된 부분: 정확한 임포트 경로 ---
from rlkit.torch.sac.policies.base import TorchStochasticPolicy
# --- 수정된 부분 끝 ---
from rlkit.torch.sac.iql_trainer import IQLTrainer
# TorchBatchRLAlgorithm은 더 이상 사용하지 않습니다.
from rlkit.torch.core import torch_ify, elem_or_tuple_to_numpy

ALPHABET = {
    'h': lambda qc, q: qc.h(q),  # Hadamard on qubit q
    'x': lambda qc, q: qc.x(q),  # Pauli-X on qubit q
    'z': lambda qc, q: qc.z(q),  # Pauli-Z on qubit q
    'cx': lambda qc, q, t: qc.cx(q, t),  # CNOT: control q -> target t
    'ccx': lambda qc, q, t, u: qc.ccx(q, t, u),  # Toffoli: control q,t -> target u
}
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
            # Target Q for next observations: compute per-action Q and then max over actions
            target_q1_next_all = self.target_qf1(next_obs)  # [B, A]
            target_q2_next_all = self.target_qf2(next_obs)  # [B, A]
            min_target_q_next_all = torch.min(target_q1_next_all, target_q2_next_all)  # [B, A]
            min_target_q_next, _ = min_target_q_next_all.max(dim=1)  # [B]
            q_target = rewards + (1. - terminals) * self.discount * min_target_q_next  # [B]

            # Value target uses current critics on current obs
            q1_target_all = self.qf1(obs)  # [B, A]
            q2_target_all = self.qf2(obs)  # [B, A]
            vf_target, _ = torch.min(q1_target_all, q2_target_all).max(dim=1)  # [B]

        # Predict Q for the taken action using advanced indexing for robustness
        batch_size = obs.shape[0]
        q1_all = self.qf1(obs)  # [B, A]
        q2_all = self.qf2(obs)  # [B, A]
        # Convert actions to integer indices if they are one-hot encoded
        if actions.dim() == 2 and actions.size(1) > 1:
            actions_long = actions.argmax(dim=1).long().to(obs.device)  # [B]
        else:
            actions_long = actions.view(-1).long().to(obs.device)  # [B]
        batch_indices = torch.arange(batch_size, device=obs.device)
        q1_pred = q1_all[batch_indices, actions_long]
        q2_pred = q2_all[batch_indices, actions_long]
        qf1_loss = F.mse_loss(q1_pred, q_target)
        qf2_loss = F.mse_loss(q2_pred, q_target)

        vf_pred = self.vf(obs).squeeze(-1)
        vf_err = vf_target - vf_pred
        vf_sign = (vf_err > 0).float()
        vf_weight = vf_sign * self.quantile + (1 - vf_sign) * (1 - self.quantile)
        vf_loss = (vf_weight * (vf_err ** 2)).mean()

        # Policy update: Advantage-Weighted Behavior Cloning for discrete actions
        dist = self.policy(obs)
        policy_logpp = dist.log_prob(actions_long)  # [B]
        with torch.no_grad():
            tgt_q1_all = self.target_qf1(obs)  # [B, A]
            tgt_q2_all = self.target_qf2(obs)  # [B, A]
            q_min_all = torch.min(tgt_q1_all, tgt_q2_all)
            q_min_taken = q_min_all[batch_indices, actions_long]  # [B]
            adv = q_min_taken - vf_pred  # [B]
            exp_adv = torch.exp(adv / self.beta)
            if self.clip_score is not None:
                exp_adv = torch.clamp(exp_adv, max=self.clip_score)
        policy_loss = (-policy_logpp * exp_adv).mean()

        self.qf1_optimizer.zero_grad()
        qf1_loss.backward()
        self.qf1_optimizer.step()

        self.qf2_optimizer.zero_grad()
        qf2_loss.backward()
        self.qf2_optimizer.step()

        self.vf_optimizer.zero_grad()
        vf_loss.backward()
        self.vf_optimizer.step()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        # Soft update target networks
        ptu.soft_update_from_to(self.qf1, self.target_qf1, self.soft_target_tau)
        ptu.soft_update_from_to(self.qf2, self.target_qf2, self.soft_target_tau)

        if self.eval_statistics is None:
            self.eval_statistics = {}
        self.eval_statistics['QF1 Loss'] = qf1_loss.mean().item()
        self.eval_statistics['QF2 Loss'] = qf2_loss.mean().item()
        self.eval_statistics['VF Loss'] = vf_loss.mean().item()
        self.eval_statistics['Policy Loss'] = policy_loss.mean().item()
        self.eval_statistics['Q1 Pred'] = q1_pred.mean().item()
        self.eval_statistics['VF Pred'] = vf_pred.mean().item()
        self.eval_statistics['Q Target'] = q_target.mean().item()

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

def construct_action_list(n_qubits: int):
    """
    Build a list of available actions as (gate_label, qubit_index) pairs.

    Supported gates:
      - 'h', 'x', 'z': single-qubit gates on each qubit
      - 'cx': controlled-NOT (CX) from qubit to qubit
      - 'ccx': Toffoli (CCX) using control qubits to target qubit

    Returns:
        List of tuples [(gate_label, qubit_index), ...]
    """
    actions = []
    for q in range(n_qubits):
        actions.extend([
            ('h', q),
            ('x', q),
            ('z', q),
        ])
    for q in range(n_qubits):
        for t in range(n_qubits):
            if q != t:
                actions.extend([
                    ('cx', q, t),
                ])
    for q in range(n_qubits):
        actions.extend([
            ('ccx', q, (q + 1) % n_qubits, (q + 2) % n_qubits),
        ])
    return actions

def sequence_to_unitary(seq_indices, action_list, n_qubits: int):
    """
    Given a sequence of action indices, construct the corresponding
    QuantumCircuit and return its unitary as a numpy.complex64 array.

    Args:
        seq_indices: 1D list or array of integer indices into action_list
        action_list: list of (gate_label, qubit_index) tuples
        n_qubits: number of qubits in the circuit

    Returns:
        Unitary matrix U of shape (2**n_qubits, 2**n_qubits) as complex64
    """
    qc = QuantumCircuit(n_qubits)
    for idx in seq_indices:
        if idx == len(action_list):
            break
        #print("current idx: ", idx)
        gate = action_list[idx][0]
        q = action_list[idx][1]
        if gate == 'ccx':
            ALPHABET[gate](qc, q, (q + 1) % n_qubits, (q + 2) % n_qubits)
        elif gate == 'cx':
            ALPHABET[gate](qc, q, action_list[idx][2])
        else:
            ALPHABET[gate](qc, q)
    U = Operator(qc).data
    return U.astype(np.complex64)

def random_unitary(
        num_qubits: int,
        dtype: np.dtype = np.complex128,
) -> np.ndarray:
    """Generate a Haar-random unitary matrix using NumPy (QR method)."""
    d = 2 ** num_qubits
    actions = construct_action_list(n_qubits)
    return total_matrix(sequence_to_unitary("WFNABPIG", actions, n_qubits))
    '''
    Z = (np.random.randn(d, d) + 1j * np.random.randn(d, d)).astype(dtype)
    Q, R = np.linalg.qr(Z)
    diag = np.diag(R)
    phase = diag / np.abs(diag)
    Q = Q * phase[np.newaxis, :]
    return Q.astype(dtype)
    '''

# 4) Load Data and setup Replay Buffer
# ==============================================================================
DATA_FILE = "/home/inaekoo/rlkit/examples/iql/offline_rl_data.npz"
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

# Critics output per-action Q-values given observations only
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

# Save trained models
save_dir = os.path.join(os.path.dirname(__file__), "artifacts")
os.makedirs(save_dir, exist_ok=True)
model_path = os.path.join(save_dir, "discrete_iql_policy_q_v.pt")
torch.save({
    'policy_state_dict': policy.state_dict(),
    'qf1_state_dict': qf1.state_dict(),
    'qf2_state_dict': qf2.state_dict(),
    'vf_state_dict': vf.state_dict(),
    'obs_dim': obs_dim,
    'action_dim': action_dim,
    'hidden_sizes': hidden_sizes,
}, model_path)
print(f"Saved model to: {model_path}")

# ==============================================================================
# 9) Evaluate Policy: show selected actions for random_unitary-like inputs and dataset samples
# ==============================================================================
try:
    policy_device = next(policy.parameters()).device
except StopIteration:
    policy_device = torch.device('cpu')

num_eval_samples = min(10000, observations.shape[0])
eval_indices = np.random.choice(observations.shape[0], size=num_eval_samples, replace=False)
obs_eval_np = observations[eval_indices].astype(np.float32)

# Additionally evaluate on synthetic inputs derived from random_unitary if shapes match
synthetic_obs_list = []
try:
    # Map a random unitary to a real observation vector by taking real/imag parts and flattening
    # Requires obs_dim to be a perfect square times 2 (real+imag). If not, we will just skip.
    d = int(np.sqrt(obs_dim // 2)) if obs_dim % 2 == 0 else -1
    if d > 0 and d * d * 2 == obs_dim:
        for _ in range(256):
            U = random_unitary(int(np.log2(d)))  # numpy complex matrix [d, d]
            feat = np.concatenate([U.real.flatten(), U.imag.flatten()]).astype(np.float32)
            synthetic_obs_list.append(feat)
    else:
        pass
except Exception:
    synthetic_obs_list = []

if synthetic_obs_list:
    obs_eval_np = np.concatenate([obs_eval_np, np.stack(synthetic_obs_list, axis=0)], axis=0)

with torch.no_grad():
    obs_eval_t = torch.from_numpy(obs_eval_np).to(policy_device)
    dist = policy(obs_eval_t)
    actions_selected = dist.probs.argmax(dim=1).cpu().numpy()

# Histogram of selected actions
action_counts = np.bincount(actions_selected, minlength=action_dim)
print("Policy action selection histogram (on {} samples):".format(num_eval_samples))
for a in range(action_dim):
    count = int(action_counts[a])
    if count > 0:
        print(f"  action {a}: {count}")

# Show a few example selections
print("Sample selected actions (first 20):", actions_selected[:20])