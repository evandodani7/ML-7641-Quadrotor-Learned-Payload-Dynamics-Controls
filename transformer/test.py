import torch
import pickle
import matplotlib.pyplot as plt
import numpy as np
from transformer_regressor import TransformerRegressor

# Load test dataset
with open("test_data.pkl", "rb") as f:
    test_data = pickle.load(f)
print("Test dataset loaded.")

L = 0.75

# Load best model
model = TransformerRegressor(
    state_action_dim=9, payload_dim=2, embedding_dim=64, 
    num_heads=2, num_layers=2, ff_dim=128
)
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

# Move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Choose a test episode
test_episode = test_data[0]  # Pick the first episode
num_timesteps = test_episode.shape[0]

# Prepare sequences and labels
sequences = []
true_labels = []

for i in range(num_timesteps - 9):
    sequence = test_episode[i:i+10, [0,1,2,3,4,5,6,10,11]]
    end_state = test_episode[i+9]
    x_pend = end_state[0] + L * end_state[8]
    y_pend = end_state[1] + L * end_state[7]
    true_labels.append([x_pend, y_pend])
    sequences.append(sequence)

sequences = torch.tensor(np.array(sequences), dtype=torch.float32).to(device)
true_labels = np.array(true_labels)

# Predict using the model
with torch.no_grad():
    predicted_labels = model(sequences).cpu().numpy()

# Plot ground truth vs predicted trajectory
plt.figure(figsize=(8, 6))
plt.plot(true_labels[:, 0], true_labels[:, 1], 'bo-', label="True Trajectory")
plt.plot(predicted_labels[:, 0], predicted_labels[:, 1], 'ro-', label="Predicted Trajectory")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.legend()
plt.title("True vs Predicted Payload Trajectory")
plt.grid()
plt.show()
