import torch
import numpy as np
import os
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# Qiskit 라이브러리 임포트 (행렬 변환에 필요)
# 설치: pip install qiskit
try:
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info import Operator
except ImportError:
    print("오류: Qiskit 라이브러리가 설치되지 않았습니다.")
    print("터미널에 'pip install qiskit'을 입력하여 설치해주세요.")
    exit()

ALPHABET = {
    'h': lambda qc, q: qc.h(q),  # Hadamard on qubit q
    'x': lambda qc, q: qc.x(q),  # Pauli-X on qubit q
    'z': lambda qc, q: qc.z(q),  # Pauli-Z on qubit q
    'cx': lambda qc, q, t: qc.cx(q, t),  # CNOT: control q -> target t
    'ccx': lambda qc, q, t, u: qc.ccx(q, t, u),  # Toffoli: control q,t -> target u
}

# ==============================================================================
# 1. 학습에 사용된 클래스와 함수 정의 (필수)
# ==============================================================================

class Mlp(nn.Module):
    """간단한 다층 퍼셉트론(Mlp) 구현"""
    def __init__(self, hidden_sizes, input_size, output_size, init_w=3e-3, hidden_activation=F.relu, output_activation=lambda x: x):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_sizes = hidden_sizes
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        
        self.fcs = []
        in_size = input_size
        for i, next_size in enumerate(hidden_sizes):
            fc = nn.Linear(in_size, next_size)
            in_size = next_size
            self.__setattr__("fc{}".format(i), fc)
            self.fcs.append(fc)

        self.last_fc = nn.Linear(in_size, output_size)
        self.last_fc.weight.data.uniform_(-init_w, init_w)
        self.last_fc.bias.data.uniform_(-init_w, init_w)

    def forward(self, input, return_preactivation=False):
        h = input
        for fc in self.fcs:
            h = self.hidden_activation(fc(h))
        preactivation = self.last_fc(h)
        output = self.output_activation(preactivation)
        if return_preactivation:
            return output, preactivation
        return output

class TorchStochasticPolicy:
    def get_action(self, obs_np, deterministic=False):
        raise NotImplementedError

class SoftmaxPolicy(Mlp, TorchStochasticPolicy):
    """학습에 사용된 Softmax 정책 클래스"""
    def __init__(self, hidden_sizes, obs_dim, action_dim, **kwargs):
        super().__init__(
            hidden_sizes,
            input_size=obs_dim,
            output_size=action_dim,
            **kwargs
        )

    def forward(self, obs, return_log_prob=False):
        logits = super().forward(obs)
        dist = Categorical(logits=logits)
        return dist

def construct_action_list(n_qubits: int):
    """가능한 행동 리스트를 생성하는 함수"""
    actions = []
    # 1-큐비트 게이트
    for q in range(n_qubits):
        actions.extend([('h', q), ('x', q), ('z', q)])
    # 2-큐비트 게이트
    if n_qubits > 1:
        for q in range(n_qubits):
            for t in range(n_qubits):
                if q != t:
                    actions.extend([('cx', q, t)])
    # 3-큐비트 게이트
    if n_qubits > 2:
        for q in range(n_qubits):
             actions.extend([('ccx', q, (q + 1) % n_qubits, (q + 2) % n_qubits)])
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
    actions = construct_action_list(num_qubits)
    return sequence_to_unitary([1], actions, num_qubits)


def rollout_with_policy(policy: SoftmaxPolicy, initial_U: np.ndarray, steps: int):
    """학습된 정책을 사용해 'steps'만큼 시뮬레이션을 진행(Rollout)합니다."""
    device = next(policy.parameters()).device
    n_qubits = int(np.log2(initial_U.shape[0]))
    action_list = construct_action_list(n_qubits)
    
    current_U = initial_U
    print("\n" + "="*50)
    print(f"정책 시뮬레이션(Rollout) 시작 (총 {steps} 스텝)")
    print("="*50)
    
    for step in range(steps):
        # 1. 현재 상태(유니터리 행렬)를 정책 입력(observation)으로 변환
        obs_np = np.concatenate([current_U.real.flatten(), current_U.imag.flatten()]).astype(np.float32)
        obs_tensor = torch.from_numpy(obs_np).to(device).unsqueeze(0)
        
        # 2. 정책으로 다음 행동 예측
        with torch.no_grad():
            dist = policy(obs_tensor)
            action_index = dist.probs.argmax(dim=1).item()
        
        selected_action = action_list[action_index]
        print(f"🔄 Step {step+1:02d}: 정책이 선택한 행동 -> {selected_action}")
        
        # 3. 선택된 행동의 게이트 행렬 계산
        gate_matrix = sequence_to_unitary(selected_action, action_list, n_qubits)
        
        # 4. 다음 상태 계산: U_next = G_action * U_current
        next_U = gate_matrix.conj().T @ current_U
        
        # 5. 현재 상태를 다음 상태로 업데이트
        current_U = next_U

        if np.isclose(current_U, np.eye(2**n_qubits)).all():
            print(f"✅ Step {step+1:02d}: 목표 상태에 도달했습니다!")
            break
        
    print("="*50)
    print("✅ 시뮬레이션 종료")
    print("="*50)
    return current_U


# ==============================================================================
# 2. 메인 실행 로직
# ==============================================================================

if __name__ == '__main__':
    MODEL_PATH = "/home/inaekoo/rlkit/examples/iql/artifacts/discrete_iql_policy_q_v.pt"
    
    # --- 1. 모델 로드 ---
    print(f"모델 파일 로딩 중: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print(f"오류: 모델 파일을 찾을 수 없습니다! -> {MODEL_PATH}")
        exit()
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    
    policy = SoftmaxPolicy(
        obs_dim=checkpoint['obs_dim'],
        action_dim=checkpoint['action_dim'],
        hidden_sizes=checkpoint['hidden_sizes'],
    )
    policy.load_state_dict(checkpoint['policy_state_dict'])
    policy.to(device)
    policy.eval()
    print("모델 로딩 완료.")

    # --- 2. 시뮬레이션 실행 ---
    num_qubits = 3
        
    # 임의의 초기 상태 생성
    initial_unitary = random_unitary(num_qubits)
    
    # 학습된 정책으로 10단계 시뮬레이션 실행
    final_unitary = rollout_with_policy(policy, initial_unitary, steps=12)