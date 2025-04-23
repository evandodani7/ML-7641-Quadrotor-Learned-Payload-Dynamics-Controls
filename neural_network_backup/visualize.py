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
        # ax.set_xlim(-2, 2)
        # ax.set_ylim(-2, 2)
        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_title(f"Episode {idx+1}")
        ax.grid()

    fig.suptitle(figure_title)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # Add a single legend for the entire figure
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right')
    
    # Save the figure with the given file name
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.show()

def plot_x_vs_time_for_episodes(episode_indices, save_name):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for ax, idx in zip(axes, episode_indices):
        test_episode = test_data[idx]
        num_timesteps = test_episode.shape[0]
        sequences = []
        true_labels = []
        
        for i in range(num_timesteps - 9):
            sequence = test_episode[i:i+10, [1,2,3,4,5,6,7,11,12]]
            end_state = test_episode[i+9]
            x_pend = end_state[1] + L * end_state[9]
            true_labels.append(x_pend)
            sequences.append(sequence)
            
        if len(sequences) == 0:
            ax.set_title(f"Episode {idx+1} (No windows)")
            continue
            
        raw_sequences = np.array([np.asarray(seq, dtype=np.float32) for seq in sequences])
        num_windows, window_size, num_features = raw_sequences.shape
        raw_reshaped = raw_sequences.reshape(-1, num_features)
        norm_reshaped = scaler.transform(raw_reshaped)
        norm_sequences = norm_reshaped.reshape(num_windows, window_size, num_features)
        sequences_tensor = torch.tensor(norm_sequences, dtype=torch.float32).to(device)
        
        with torch.no_grad():
            predicted_labels = model(sequences_tensor).cpu().numpy()
            
        timesteps = np.arange(len(true_labels))
        true_labels = np.array(true_labels)
        x_preds = predicted_labels[:, 0]
        
        ax.plot(timesteps, true_labels, 'b.-', label="True X")
        ax.plot(timesteps, x_preds, 'r.-', label="Predicted X")
        
        ax.set_ylim(-1.1, 1.3)
        ax.set_title(f"Episode {idx+1}")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("X Position")
        ax.grid()
        ax.legend()
    
    fig.suptitle("X Position Predictions vs Time")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.show()

def plot_y_vs_time_for_episodes(episode_indices, save_name):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for ax, idx in zip(axes, episode_indices):
        test_episode = test_data[idx]
        num_timesteps = test_episode.shape[0]
        sequences = []
        true_labels = []
        
        for i in range(num_timesteps - 9):
            sequence = test_episode[i:i+10, [1,2,3,4,5,6,7,11,12]]
            end_state = test_episode[i+9]
            y_pend = end_state[2] + L * end_state[8]
            true_labels.append(y_pend)
            sequences.append(sequence)
            
        if len(sequences) == 0:
            ax.set_title(f"Episode {idx+1} (No windows)")
            continue
            
        raw_sequences = np.array([np.asarray(seq, dtype=np.float32) for seq in sequences])
        num_windows, window_size, num_features = raw_sequences.shape
        raw_reshaped = raw_sequences.reshape(-1, num_features)
        norm_reshaped = scaler.transform(raw_reshaped)
        norm_sequences = norm_reshaped.reshape(num_windows, window_size, num_features)
        sequences_tensor = torch.tensor(norm_sequences, dtype=torch.float32).to(device)
        
        with torch.no_grad():
            predicted_labels = model(sequences_tensor).cpu().numpy()
            
        timesteps = np.arange(len(true_labels))
        true_labels = np.array(true_labels)
        y_preds = predicted_labels[:, 1]
        
        ax.plot(timesteps, true_labels, 'b.-', label="True Y")
        ax.plot(timesteps, y_preds, 'r.-', label="Predicted Y")
        ax.set_ylim(-1.1, 1.1)
        ax.set_title(f"Episode {idx+1}")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Y Position")
        ax.grid()
        ax.legend()
    
    fig.suptitle("Y Position Predictions vs Time")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.show()

# Execute all plotting functions

# Plot first 10 episodes in Figure 1 and save
plot_episodes(range(0, episodes_per_figure), "Test Episodes 1-10", "neural_network_figs/test_episodes_1_10.png")

# Plot next 10 episodes in Figure 2 and save
plot_episodes(range(episodes_per_figure, total_episodes), "Test Episodes 11-20", "neural_network_figs/test_episodes_11_20.png")

# Plot X position vs time for episodes 0-3
example_indices = [0, 1, 2, 3]
plot_x_vs_time_for_episodes(example_indices, "neural_network_figs/x_vs_time.png")

# Plot Y position vs time for episodes 0-3
plot_y_vs_time_for_episodes(example_indices, "neural_network_figs/y_vs_time.png")