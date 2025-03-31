# model.py

import torch
import torch.nn as nn

class PendulumPredictor(nn.Module):
    def __init__(self, input_dim=90, hidden_dim1=64, hidden_dim2=32, output_dim=2):
        """
        Initializes the neural network.
        
        Parameters:
        - input_dim (int): The size of the flattened input (10 time steps * 9 features = 90).
        - hidden_dim1 (int): Number of neurons in the first hidden layer.
        - hidden_dim2 (int): Number of neurons in the second hidden layer.
        - output_dim (int): The number of output features (2 for x and y coordinates).
        """
        super(PendulumPredictor, self).__init__()
        
        # Define the layers
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dim2, output_dim)
        
    def forward(self, x):
        """
        Defines the forward pass of the network.
        
        Parameters:
        - x (torch.Tensor): Input tensor with shape (batch_size, 10, 9).
        
        Returns:
        - torch.Tensor: Output tensor with shape (batch_size, 2).
        """
        # Flatten the 10x9 input into a vector of size 90 for each sample
        x = x.view(x.size(0), -1)
        
        # Pass through the first hidden layer
        x = self.fc1(x)
        x = self.relu1(x)
        
        # Pass through the second hidden layer
        x = self.fc2(x)
        x = self.relu2(x)
        
        # Final output layer (linear activation for regression)
        output = self.fc3(x)
        return output

# If you want to test the model architecture, you can use the code below.
if __name__ == "__main__":
    # Example input: batch of 5 samples, each with 10 time steps and 9 features
    example_input = torch.randn(5, 10, 9)
    model = PendulumPredictor()
    output = model(example_input)
    print("Output shape:", output.shape)  # Should print: Output shape: torch.Size([5, 2])
