import argparse
import os
import random
import numpy as np
from collections import Counter
from torch.utils.data import Dataset, DataLoader
import torch
from rlkit.examples.iql.utils import construct_action_list, sequence_to_unitary, transpile_action_sequence


def generate_transition_dataset(
    file_path: str,
    num_samples: int,
    max_len: int,
    n_qubits: int
):
    """
    Generate transition-level dataset for offline RL to learn the inverse sequence.
    Each transition is a tuple (obs, action, reward, next_obs, terminal).
    - obs: Unitary matrix after applying a gate.
    - action: The inverse of the gate that was applied.
    - reward: -(number of gates from identity to obs).
    - next_obs: Unitary matrix before applying the gate.
    - terminal: 1 if next_obs is the identity matrix.

    The goal is to learn an action policy that takes an observation (a complex unitary)
    and returns it to the identity matrix in the shortest path.

    Saves data to a compressed NPZ file with keys:
      - 'observations': float32 array [T, 2*d*d] (flattened complex unitary as real/imag pairs)
      - 'actions':      int32   array [T]
      - 'rewards':      float32 array [T]
      - 'next_observations': float32 array [T, 2*d*d]
      - 'terminals':    uint8   array [T] (0 or 1)
    where T = total number of transitions across all sequences.
    """
    actions = construct_action_list(n_qubits)
    action2idx = {act: i for i, act in enumerate(actions)}
    d = 2 ** n_qubits

    obs_list = []
    act_list = []
    rew_list = []
    next_obs_list = []
    term_list = []

    samples_generated = 0
    attempts = 0
    max_attempts = num_samples * 10

    while samples_generated < num_samples and attempts < max_attempts:
        attempts += 1
        # sample random sequence length and sequence
        L = random.randint(1, max_len)
        seq = [random.choice(actions) for _ in range(L)]
        try:
            transpiled = transpile_action_sequence(
                [action2idx[a] for a in seq], actions, n_qubits
            )
            Lp = len(transpiled)
            if Lp == 0 or Lp > max_len:
                continue
        except Exception:
            continue

        # Build state sequence by applying gates starting from identity
        current_state = np.eye(d, dtype=np.complex64)
        gate_count = 0  # Initialize gate count for the sequence

        for forward_action_idx in transpiled:
            gate_count += 1  # Increment for each gate used

            # State before applying the gate is the target for the agent (next_obs)
            state_before_gate = current_state.copy()

            # Apply the forward gate to get the new state (obs)
            try:
                gate_unitary = sequence_to_unitary([forward_action_idx], actions, n_qubits)
            except Exception:
                current_state = None
                break

            state_after_gate = np.matmul(gate_unitary, state_before_gate)
            current_state = state_after_gate

            # The agent observes the state *after* the gate
            obs = state_after_gate

            # The agent's goal is to return to the state *before* the gate
            next_obs = state_before_gate

            # The reward is the negative of the total gates used to reach this state
            reward = -float(gate_count)

            # A transition is "terminal" if its target state (next_obs) is the identity matrix
            is_terminal = np.allclose(next_obs, np.eye(d))

            # Record the transition
            obs_list.append(obs.astype(np.complex64))
            act_list.append(forward_action_idx)
            rew_list.append(reward)
            next_obs_list.append(next_obs.astype(np.complex64))
            term_list.append(1 if is_terminal else 0)

        if current_state is not None:
            samples_generated += 1
            if samples_generated % 10000 == 0:
                print(
                    f"Generated {samples_generated}/{num_samples} sequences, "
                    f"transitions so far: {len(obs_list)}"
                )

    # Convert lists to arrays, handling complex numbers
    # Stack real and imaginary parts to create a float array, preserving all information
    obs_complex = np.stack(obs_list)
    observations = np.stack([obs_complex.real, obs_complex.imag], axis=-1).reshape(len(obs_complex), -1).astype(np.float32)

    next_obs_complex = np.stack(next_obs_list)
    next_observations = np.stack([next_obs_complex.real, next_obs_complex.imag], axis=-1).reshape(len(next_obs_complex), -1).astype(np.float32)

    actions_arr = np.array(act_list, dtype=np.int32)
    rewards = np.array(rew_list, dtype=np.float32)
    terminals = np.array(term_list, dtype=np.uint8)

    # save
    np.savez_compressed(
        file_path,
        observations=observations,
        actions=actions_arr,
        rewards=rewards,
        next_observations=next_observations,
        terminals=terminals
    )
    print(f"Transition dataset saved to {file_path}")
    print(f"Data shape for observations: {observations.shape}")


class TransitionDataset(Dataset):
    """
    PyTorch Dataset for loading transition-level data.
    Each item is a dict with:
      - 'observations': FloatTensor [2*d*d]
      - 'actions':      LongTensor
      - 'rewards':      FloatTensor
      - 'next_observations': FloatTensor [2*d*d]
      - 'terminals':    ByteTensor
    """
    def __init__(self, data_path: str):
        data = np.load(data_path)
        self.obs = data['observations']
        self.actions = data['actions']
        self.rewards = data['rewards']
        self.next_obs = data['next_observations']
        self.terminals = data['terminals']

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx: int):
        return {
            'observations': torch.from_numpy(self.obs[idx]),
            'actions': torch.tensor(
               self.actions[idx], dtype=torch.long
            ),
            'rewards': torch.tensor(
               self.rewards[idx], dtype=torch.float32
            ),
            'next_observations': torch.from_numpy(
               self.next_obs[idx]
            ),
            'terminals': torch.tensor(
               self.terminals[idx], dtype=torch.uint8
            ),
        }


def get_dataloader(
    data_path: str,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4
):
    """
    Create DataLoader for transition data.
    """
    dataset = TransitionDataset(data_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Generate or load transition dataset."
    )
    parser.add_argument(
        '--data_path', type=str, required=True,
        help='Path to the .npz transition dataset file'
    )
    parser.add_argument(
        '--num_samples', type=int, default=100000,
        help='Number of sequences to generate'
    )
    parser.add_argument(
        '--max_len', type=int, default=12,
        help='Maximum gate sequence length'
    )
    parser.add_argument(
        '--n_qubits', type=int, default=3,
        help='Number of qubits'
    )
    args = parser.parse_args()

    # Create directory for data if it doesn't exist
    data_dir = os.path.dirname(args.data_path)
    if data_dir and not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"Created directory: {data_dir}")

    if not os.path.exists(args.data_path):
        print(f"Generating transition dataset at {args.data_path}")
        generate_transition_dataset(
            args.data_path,
            args.num_samples,
            args.max_len,
            args.n_qubits
        )
    else:
        print(f"Loading existing transition dataset at {args.data_path}")
        data = np.load(args.data_path)
        counts = Counter(data['terminals'])
        print(f"Total transitions: {len(data['actions'])}")
        print(f"Episode boundary counts (terminals): {dict(counts)}")
        print(f"Observation shape: {data['observations'].shape}")
        if 'rewards' in data:
            print(f"Sample rewards: {data['rewards'][:5]}...")