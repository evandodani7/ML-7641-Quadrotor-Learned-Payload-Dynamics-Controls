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
            
            for i in range(num_timesteps - 9):  # Create sequences of length 10
                sequence = ep_data[i:i+10, [0,1,2,3,4,5,6,10,11]]  # Extract features
                end_state = ep_data[i+9]  # Get last state for label
                x_pend = end_state[0] + self.L * end_state[8]  # x + L * cosphi
                y_pend = end_state[1] + self.L * end_state[7]  # y + L * sinphi
                label = np.array([x_pend, y_pend])
                
                self.sequences.append(sequence)
                self.labels.append(label)
        
        self.sequences = torch.tensor(np.array(self.sequences), dtype=torch.float32)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.float32)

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
