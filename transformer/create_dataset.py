import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

class TrajectoryDataset(Dataset):
    def __init__(self, data, L):
        self.L = L
        self.sequences = []
        self.labels = []
        
        for ep_data in data:
            num_timesteps = ep_data.shape[0]
            
            for i in range(num_timesteps - 9):  # Sliding window
                sequence = ep_data[i:i+10, [0,1,2,3,4,5,6,10,11]]  # Features (quadrotor + control)
                label_seq = []

                for j in range(10):  # For each timestep in the sequence
                    state = ep_data[i+j]
                    #x_pend = state[0] + self.L * state[8]  # x + L * cosphi
                    #y_pend = state[1] + self.L * state[7]  # y + L * sinphi
                    label_seq.append([state[7],state[8],state[9]])
                
                self.sequences.append(sequence)
                self.labels.append(label_seq)
        
        self.sequences = torch.tensor(np.array(self.sequences), dtype=torch.float32)  # [N, 10, D]
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.float32)        # [N, 10, 3]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def split_dataset(csv_file, L, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    # Load data
    data = pd.read_csv(csv_file)

    # Extract unique episodes and shuffle once
    episodes = data.iloc[:, 0].unique()
    np.random.seed(seed)  # Set seed for reproducibility
    np.random.shuffle(episodes)

    # Compute split sizes
    num_train = int(len(episodes) * train_ratio)
    num_val = int(len(episodes) * val_ratio)
    
    train_eps = episodes[:num_train]
    val_eps = episodes[num_train:num_train + num_val]
    test_eps = episodes[num_train + num_val:]

    # Group data by episodes
    train_data = [data[data.iloc[:, 0] == ep].iloc[:, 1:].values for ep in train_eps]
    val_data = [data[data.iloc[:, 0] == ep].iloc[:, 1:].values for ep in val_eps]
    test_data = [data[data.iloc[:, 0] == ep].iloc[:, 1:].values for ep in test_eps]

    # Create dataset objects
    train_dataset = TrajectoryDataset(train_data, L)
    val_dataset = TrajectoryDataset(val_data, L)
    #test_dataset = TrajectoryDataset(test_data, L)

    return train_dataset, val_dataset, test_data, train_data

# Usage
#csv_file = "data.csv"
#L = 1.0

#train_dataset, val_dataset, test_dataset = split_dataset(csv_file, L)