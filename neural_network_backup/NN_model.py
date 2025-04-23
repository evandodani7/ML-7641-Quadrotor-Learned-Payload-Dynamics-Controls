# model.py

import torch
import torch.nn as nn

class PendulumPredictor(nn.Module):
    def __init__(self,
                 input_dim=90,
                 hidden_dim1=64,
                 hidden_dim2=32,
                 output_dim=2):
        """
        Two-layer feedforward network with BatchNorm after each hidden layer.
        """
        super(PendulumPredictor, self).__init__()
        
        # First hidden block
        self.fc1   = nn.Linear(input_dim, hidden_dim1)
        # self.bn1   = nn.BatchNorm1d(hidden_dim1)
        self.relu1 = nn.ReLU()
        
        # Second hidden block
        self.fc2   = nn.Linear(hidden_dim1, hidden_dim2)
        # self.bn2   = nn.BatchNorm1d(hidden_dim2)
        self.relu2 = nn.ReLU()
        
        # Output layer
        self.fc3   = nn.Linear(hidden_dim2, output_dim)

    def forward(self, x):
        # x: (batch, 10, 9) → flatten to (batch, 90)
        x = x.view(x.size(0), -1)
        
        # Hidden layer 1
        x = self.fc1(x)
        # x = self.bn1(x)  # batch norm made the model perform worse. Actually adding basically anything other than a plain 2 hidden layer NN made performance worse.
        x = self.relu1(x)
        
        # Hidden layer 2
        x = self.fc2(x)
        # x = self.bn2(x)
        x = self.relu2(x)
        
        # Output
        x = self.fc3(x)
        return x

if __name__ == "__main__":
    # Sanity check
    example_input = torch.randn(5, 10, 9)
    model = PendulumPredictor()
    out = model(example_input)
    print("Output shape:", out.shape)  # Expected: torch.Size([5, 2])
