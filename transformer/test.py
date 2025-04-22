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
    state_action_dim=9, payload_dim=3, embedding_dim=128, 
    num_heads=8, num_layers=16, ff_dim=128
)
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

# Move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Define subplot grid
fig, axes = plt.subplots(2, 5, figsize=(16, 8))

for idx in range(10):  # Loop over first 10 test episodes
    test_episode = (test_data[10:])[idx]
    num_timesteps = test_episode.shape[0]
    
    sequences = []
    true_labels = []
    quad_states = []
    
    for i in range(num_timesteps - 9):  # 10 input, 10 output
        sequence = test_episode[i:i+10, [0,1,2,3,4,5,6,10,11]]
        end_state = test_episode[i+9]  

        x_base = end_state[0]
        y_base = end_state[1]
        sin_theta = end_state[7]
        cos_theta = end_state[8]

        x_pend = x_base + L * cos_theta
        y_pend = y_base + L * sin_theta
        true_labels.append([end_state[9]])
        sequences.append(sequence)
        quad_states.append([x_base,y_base])
    
    sequences = torch.tensor(np.array(sequences), dtype=torch.float32).to(device)
    true_labels = np.array(true_labels)
    quad_states = np.array(quad_states)

    # Predict using model
    with torch.no_grad():
        full_predicted_sequence = model(sequences)  # [batch_size, seq_len, 2]
        predicted_labels = full_predicted_sequence[:, -1, :]  # only take final prediction
        predicted_labels = predicted_labels.cpu().numpy()

    predicted_states = np.zeros(quad_states.shape)
    for t in range(quad_states.shape[0]):
        predicted_states[t][0] = quad_states[t][0]+(L*predicted_labels[t][1])
        predicted_states[t][1] = quad_states[t][1]+(L*predicted_labels[t][0])

    
    # Plot
    ax = axes[idx // 5, idx % 5]
    ax.plot(true_labels[:, 0], 'bo-', label="True")
    ax.plot(predicted_labels[:, 2], 'ro-', label="Predicted")
    ax.set_xlabel("Time Steps")
    ax.set_ylabel("Phi_dot")
    ax.set_xlim(-2, 500)
    ax.set_ylim(-25, 25)
    ax.set_title(f"Test Episode {idx+11}")
    ax.grid()

# Adjust layout and show
plt.tight_layout()
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper right')
plt.savefig("pred_vs_true_phi_dot_final_2.png", dpi=300, bbox_inches="tight")
plt.show()