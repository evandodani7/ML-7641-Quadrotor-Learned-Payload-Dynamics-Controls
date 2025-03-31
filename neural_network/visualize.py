import torch
import numpy as np
import matplotlib.pyplot as plt
import pickle  # Assuming you saved the scaler using pickle
from NN_model import PendulumPredictor

# ----- Load the Scaler -----
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# ----- Load the Model -----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PendulumPredictor().to(device)
model.load_state_dict(torch.load("pendulum_model.pth"))
model.eval()

# ----- Parameters -----
L = 0.75  # Pendulum length
# Load raw test episodes. Each episode is a 2D array.
test_data = np.load("test_data.npy", allow_pickle=True)

# Total number of episodes you want to plot
total_episodes = 20  
episodes_per_figure = 10

def plot_episodes(episode_indices, figure_title, save_name):
    # Create subplots: 2 rows x 5 columns (10 subplots)
    fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(15, 6))
    axes = axes.flatten()  # for easier iteration

    for ax, idx in zip(axes, episode_indices):
        test_episode = test_data[idx]
        num_timesteps = test_episode.shape[0]

        sequences = []
        true_labels = []

        # Create sliding windows (window size = 10)
        for i in range(num_timesteps - 9):
            # Extract the features using the indices used during training:
            # [1,2,3,4,5,6,7,11,12]
            sequence = test_episode[i:i+10, [1,2,3,4,5,6,7,11,12]]
            end_state = test_episode[i+9]
            # Compute true label using the same formula as in preprocessing:
            x_pend = end_state[1] + L * end_state[9]  # x from col1, cos(phi) from col9
            y_pend = end_state[2] + L * end_state[8]  # y from col2, sin(phi) from col8
            true_labels.append([x_pend, y_pend])
            sequences.append(sequence)

        if len(sequences) == 0:
            ax.set_title(f"Episode {idx+1} (No windows)")
            continue

        # Normalize sequences: reshape to 2D, transform, and reshape back.
        raw_sequences = np.array([np.asarray(seq, dtype=np.float32) for seq in sequences])
        num_windows, window_size, num_features = raw_sequences.shape
        raw_reshaped = raw_sequences.reshape(-1, num_features)
        norm_reshaped = scaler.transform(raw_reshaped)
        norm_sequences = norm_reshaped.reshape(num_windows, window_size, num_features)
        sequences_tensor = torch.tensor(norm_sequences, dtype=torch.float32).to(device)
        true_labels = np.array(true_labels)

        with torch.no_grad():
            predicted_labels = model(sequences_tensor).cpu().numpy()

        ax.plot(true_labels[:, 0], true_labels[:, 1], 'bo-', label="True")
        ax.plot(predicted_labels[:, 0], predicted_labels[:, 1], 'ro-', label="Predicted")
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_title(f"Episode {idx+1}")
        ax.grid()

    fig.suptitle(figure_title)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.legend(["True", "Predicted"], loc='upper right')
    
    # Save the figure with the given file name
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.show()

# Plot first 10 episodes in Figure 1 and save
plot_episodes(range(0, episodes_per_figure), "Test Episodes 1-10", "neural_network_figs/test_episodes_1_10.png")

# Plot next 10 episodes in Figure 2 and save
plot_episodes(range(episodes_per_figure, total_episodes), "Test Episodes 11-20", "neural_network_figs/test_episodes_11_20.png")
