import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import matplotlib.pyplot as plt
from create_dataset import split_dataset
from transformer_regressor import TransformerRegressor  
import numpy as np
import pickle

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Hyperparameters
csv_file = "trajectory.csv" 
L = 0.75
batch_size = 32
learning_rate = 0.0002
num_epochs = 50
embedding_dim = 128
num_heads = 8
print(num_heads)
num_layers = 16
ff_dim = 128
state_action_dim = 9  # Features in the dataset (x,y,vx,vy,Sintheta,Costheta,thetadot,u1,u2)
payload_dim = 3       # Output (x_payload, y_payload)

# Load datasets
train_dataset, val_dataset, test_data, train_data = split_dataset(csv_file, L)

# Save test/train data for inference/debugging later
with open("test_data.pkl", "wb") as f:
    pickle.dump(test_data, f)
with open("train_data.pkl", "wb") as f:
    pickle.dump(train_data, f)

print("Test dataset saved successfully.")

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

print("Datasets created")

# Model, loss, optimizer
model = TransformerRegressor(state_action_dim, payload_dim, embedding_dim, num_heads, num_layers, ff_dim).to(device)
criterion = nn.SmoothL1Loss(beta=0.01)
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-3)

print("Model created")
print("Starting Training")

# Training loop
train_losses, val_losses = [], []
best_val_loss = float("inf")
best_model_path = "best_model.pth"

for epoch in range(num_epochs):
    learning_rate*=(0.99**epoch)
    model.train()
    train_loss = 0
    for sequences, labels in train_loader:
        sequences = sequences.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        predictions = model(sequences)
        loss = criterion(predictions, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    train_losses.append(train_loss)

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for sequences, labels in val_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)
            predictions = model(sequences)
            loss = criterion(predictions, labels)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    val_losses.append(val_loss)

    print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)

# Save logs to CSV
log_df = pd.DataFrame({"Epoch": range(1, num_epochs + 1), "Train Loss": train_losses, "Val Loss": val_losses})
log_df.to_csv("training_logs.csv", index=False)

# Plot losses
plt.plot(range(1, num_epochs + 1), train_losses, label="Train Loss")
plt.plot(range(1, num_epochs + 1), val_losses, label="Val Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.title("Training & Validation Loss")
plt.savefig("loss_plot.png")
plt.show()