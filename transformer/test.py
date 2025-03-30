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
    state_action_dim=9, payload_dim=2, embedding_dim=128, 
    num_heads=4, num_layers=8, ff_dim=128
)
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

# Move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Define subplot grid
fig, axes = plt.subplots(2, 5, figsize=(16, 8))
#rnd_idx = np.random.choice(len(test_data),8,replace=False)
#vis_test_data = [test_data[i] for i in rnd_idx]

for idx in range(10):  # Loop over all 8 test episodes
    test_episode = (test_data[10:])[idx]
    num_timesteps = test_episode.shape[0]
    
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
    
    # Get subplot axis
    ax = axes[idx // 5, idx % 5]  # 4 rows, 5 columns
    
    # Plot true vs predicted trajectory
    ax.plot(true_labels[:, 0], true_labels[:, 1], 'bo-', label="True")
    ax.plot(predicted_labels[:, 0], predicted_labels[:, 1], 'ro-', label="Predicted")
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_title(f"Test Episode {idx+11}")
    ax.grid()

# Adjust layout and show
plt.tight_layout()
plt.legend(["True", "Predicted"], loc='upper right')
plt.show()
