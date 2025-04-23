import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import pickle
from sklearn.preprocessing import StandardScaler

# Define the pendulum length L
L = 0.75  

# 1. Load the CSV file
df = pd.read_csv("data.csv")

# 2. Compute the output labels using positional slicing:
#    x is at column index 1, y at index 2, sin(phi) at index 8, cos(phi) at index 9.
df["label_x"] = df.iloc[:, 1] + L * df.iloc[:, 9]  # x + L*cos(phi)
df["label_y"] = df.iloc[:, 2] + L * df.iloc[:, 8]  # y + L*sin(phi)

# 3. Build input data by selecting only the columns we need using iloc slicing.
# We want:
# - episode_id: column 0
# - x: column 1
# - y: column 2
# - vx: column 3
# - vy: column 4
# - sintheta: column 5
# - costheta: column 6
# - thetadot: column 7
# - u1: column 11
# - u2: column 12
input_indices = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12]
df_inputs = df.iloc[:, input_indices].copy()

# The labels (for output) are stored separately, along with episode_id for grouping.
df_labels = df[["episode_id", "label_x", "label_y"]].copy()

# 4. Split data by episode_id so that entire trajectories are in training or testing.
unique_episodes = df.iloc[:, 0].unique()  # episode_id is in the first column (index 0)
train_eps, test_eps = train_test_split(unique_episodes, test_size=0.2, random_state=42)

# Create a list of raw test episodes.
test_episodes = []
for ep in test_eps:
    # Extract all data for that episode. You might want to exclude columns not needed.
    episode_data = df[df["episode_id"] == ep].values  # or use .to_numpy()
    test_episodes.append(episode_data)

# Save raw test episodes.
np.save("test_data.npy", np.array(test_episodes, dtype=object))

# Filter the dataframes for training and testing based on episode_id.
train_inputs = df_inputs[df_inputs.iloc[:, 0].isin(train_eps)].reset_index(drop=True)
train_labels = df_labels[df_labels["episode_id"].isin(train_eps)].reset_index(drop=True)
test_inputs  = df_inputs[df_inputs.iloc[:, 0].isin(test_eps)].reset_index(drop=True)
test_labels  = df_labels[df_labels["episode_id"].isin(test_eps)].reset_index(drop=True)

# 5. Normalize the input features.
# We want to normalize only the features, not the episode_id.
# The feature columns (after episode_id) are at positions 1 to 7, and 8 to 9 in our df_inputs.
feature_columns = list(range(1, len(input_indices)))  # all indices except 0 (episode_id)

scaler = StandardScaler()
scaler.fit(train_inputs.iloc[:, feature_columns])

# Save the scaler to disk:
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("Scaler saved as scaler.pkl")

# Apply the scaler to the training and testing inputs (only the feature columns).
train_inputs.iloc[:, feature_columns] = scaler.transform(train_inputs.iloc[:, feature_columns])
test_inputs.iloc[:, feature_columns] = scaler.transform(test_inputs.iloc[:, feature_columns])

# 6. Create sliding windows within each episode.
def create_sliding_windows(inputs_df, labels_df, window_size=10):
    """
    Create sliding windows for each episode. Each window consists of a sequence
    of 'window_size' consecutive time steps (rows), and the corresponding label is
    taken from the last time step in that window.
    """
    X_windows = []
    y_windows = []
    
    # Process each episode separately
    for ep in inputs_df.iloc[:, 0].unique():
        # Use boolean indexing to get data for the current episode.
        ep_inputs = inputs_df[inputs_df.iloc[:, 0] == ep].reset_index(drop=True)
        ep_labels = labels_df[labels_df["episode_id"] == ep].reset_index(drop=True)
        
        num_steps = len(ep_inputs)
        # Ensure that we have enough steps to create at least one window.
        if num_steps >= window_size:
            for i in range(num_steps - window_size + 1):
                # Slicing rows using standard Python slicing (iloc).
                window = ep_inputs.iloc[i:i+window_size, feature_columns].values
                # The label is taken from the last time step of the window.
                label = ep_labels.iloc[i+window_size-1, 1:3].values  # label_x and label_y are at columns 1 and 2, takes only the last rows values
                X_windows.append(window)
                y_windows.append(label)
    
    return np.array(X_windows), np.array(y_windows)

# Create windows for training and testing datasets.
window_size = 10
X_train, y_train = create_sliding_windows(train_inputs, train_labels, window_size=window_size)
X_test, y_test   = create_sliding_windows(test_inputs, test_labels, window_size=window_size)

print("Training windows shape:", X_train.shape)
print("Training labels shape:", y_train.shape)
print("Testing windows shape:", X_test.shape)
print("Testing labels shape:", y_test.shape)

# Save data
np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)
np.save("X_test.npy", X_test)
np.save("y_test.npy", y_test)
# np.save("episode_ids_test.npy", ep)
