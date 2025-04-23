import torch
import pickle
import matplotlib.pyplot as plt
import numpy as np
from transformer_regressor import TransformerRegressor
import random

# Load test dataset
with open("test_data.pkl", "rb") as f:
    test_data = pickle.load(f)
print("Test dataset loaded.")

L = 0.75

# Load model
model = TransformerRegressor(
    state_action_dim=9, payload_dim=3, embedding_dim=128, 
    num_heads=8, num_layers=16, ff_dim=128
)
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Choose random 5 episodes
random.seed(42)
episode_indices = random.sample(range(len(test_data)), 5)

all_episode_mse = []
# Create subplots
fig, axes = plt.subplots(1, 5, figsize=(20, 4))  # 1 row, 5 columns

selected_idx = 0
for idx in range(len(test_data)):
    test_episode = (test_data)[idx]
    num_timesteps = test_episode.shape[0]

    sequences = []
    true_labels = []
    quad_states = []

    for i in range(num_timesteps - 9):
        sequence = test_episode[i:i+10, [0,1,2,3,4,5,6,10,11]]
        end_state = test_episode[i+9]

        x_base = end_state[0]
        y_base = end_state[1]
        sin_theta = end_state[7]
        cos_theta = end_state[8]

        x_pend = x_base + L * cos_theta
        y_pend = y_base + L * sin_theta
        true_labels.append([x_pend, y_pend])
        sequences.append(sequence)
        quad_states.append([x_base,y_base])

    sequences = torch.tensor(np.array(sequences), dtype=torch.float32).to(device)
    true_labels = np.array(true_labels)
    quad_states = np.array(quad_states)

    with torch.no_grad():
        full_predicted_sequence = model(sequences)
        predicted_labels = full_predicted_sequence[:, -1, :]
        predicted_labels = predicted_labels.cpu().numpy()

    predicted_states = np.zeros(quad_states.shape)
    for t in range(quad_states.shape[0]):
        predicted_states[t][0] = quad_states[t][0]+(L*predicted_labels[t][1])
        predicted_states[t][1] = quad_states[t][1]+(L*predicted_labels[t][0])

    mse_per_timestep = np.mean((predicted_states - true_labels)**2, axis=1)
    all_episode_mse.append(mse_per_timestep)

    if idx in episode_indices:
        ax = axes[selected_idx]
        ax.plot(mse_per_timestep)
        ax.set_title(f'Episode {idx+1}')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('MSE')
        ax.grid()
        selected_idx += 1

plt.tight_layout()
plt.savefig("mse_vs_time_five_episodes_subplot_xy.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# -----------------------
# Now plot Median ± Std Dev
# -----------------------

# Pad shorter episodes with NaNs if necessary
max_len = max(len(mse) for mse in all_episode_mse)
for i in range(len(all_episode_mse)):
    if len(all_episode_mse[i]) < max_len:
        all_episode_mse[i] = np.pad(all_episode_mse[i], (0, max_len - len(all_episode_mse[i])), constant_values=np.nan)

all_episode_mse = np.array(all_episode_mse)  # shape: (num_episodes, max_len)

median_mse = np.nanmedian(all_episode_mse, axis=0)
std_mse = np.nanstd(all_episode_mse, axis=0)

timesteps = np.arange(max_len)

plt.plot(timesteps, median_mse, label='Median MSE', color='blue')
plt.fill_between(timesteps, median_mse-std_mse, median_mse+std_mse, color='blue', alpha=0.2, label='±1 Std Dev')
plt.xlabel('Timestep')
plt.ylabel('MSE')
plt.title('Median ± Std Dev of MSE Across Test Episodes')
plt.legend()
plt.grid()
plt.savefig("median_std_mse_vs_time_xy.png", dpi=300, bbox_inches="tight")
plt.show()
