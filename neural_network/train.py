# train.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from NN_model import PendulumPredictor
import numpy as np

# ----- Hyperparameters -----
# learning_rate = 1e-3  #  for 2 hidden layer model
learning_rate = 1e-4
num_epochs = 50
batch_size = 64
# weight_decay  = 1e-4  # if we wanted to use weight decay AKA L2 regularization (its basically ridge regression, it stops the weights from being too large to help stop overfitting. In other words, it stops the MSE loss from being too low and overfitting. (remember the 3D overlapping loss plots).

# Initialize loss history lists
loss_history = []      # Training loss per epoch
test_loss_history = []  # Test loss per epoch

# ----- Load Data -----
X_train = np.load("X_train.npy")
y_train = np.load("y_train.npy")
X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

# Convert NumPy arrays to PyTorch Tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_test_tensor  = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor  = torch.tensor(y_test, dtype=torch.float32)

# Create Dataset and DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset  = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ----- Instantiate Model, Loss Function, Optimizer -----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = PendulumPredictor().to(device)
# criterion = nn.MSELoss()  # MSE loss works well
criterion = torch.nn.SmoothL1Loss()  # smooth L1

# optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)  # for L2 regularization
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ----- Training Loop -----
for epoch in range(num_epochs):
    model.train()  # Ensure model is in training mode.
    train_loss = 0.0

    for batch_inputs, batch_labels in train_loader:
        batch_inputs, batch_labels = batch_inputs.to(device), batch_labels.to(device)

        optimizer.zero_grad()  # Zero gradients
        outputs = model(batch_inputs)  # Forward pass
        loss = criterion(outputs, batch_labels)  # Compute loss
        loss.backward()  # Backward pass
        optimizer.step()  # Update weights

        train_loss += loss.item() * batch_inputs.size(0)

    # Compute average training loss for this epoch.
    avg_train_loss = train_loss / len(train_loader.dataset)
    loss_history.append(avg_train_loss)

    # ----- Evaluation on Test Set -----
    model.eval()
    test_loss = 0.0

    with torch.no_grad():
        for batch_inputs, batch_labels in test_loader:
            batch_inputs, batch_labels = batch_inputs.to(device), batch_labels.to(device)
            
            outputs = model(batch_inputs)
            loss = criterion(outputs, batch_labels)
            test_loss += loss.item() * batch_inputs.size(0)

    avg_test_loss = test_loss / len(test_loader.dataset)
    test_loss_history.append(avg_test_loss)

    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}")

print("Training complete!")

# ----- Save Model and Loss History -----
torch.save(model.state_dict(), "pendulum_model.pth")
np.save("loss_history.npy", np.array(loss_history))
np.save("test_loss_history.npy", np.array(test_loss_history))

print("Model and loss history saved successfully!")
