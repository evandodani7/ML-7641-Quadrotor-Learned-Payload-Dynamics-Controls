import torch
import numpy as np
import matplotlib.pyplot as plt
from NN_model import PendulumPredictor

# ----- Load the Model -----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PendulumPredictor().to(device)
model.load_state_dict(torch.load("pendulum_model.pth"))  # Load the trained model
model.eval()  # Set to evaluation mode

# ----- Load Test Data -----
X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)

# ----- Make Predictions -----
with torch.no_grad():
    y_pred_tensor = model(X_test_tensor)

# Convert back to NumPy for analysis
y_pred = y_pred_tensor.cpu().numpy()

# ----- Compute Errors -----
errors = y_pred - y_test
abs_errors = np.abs(errors)
mse = np.mean(errors**2)
mae = np.mean(abs_errors)

print(f"Mean Squared Error (MSE): {mse:.6f}")
print(f"Mean Absolute Error (MAE): {mae:.6f}")

# ----- Visualizations -----

# 1. Scatter Plot: True vs. Predicted Positions
plt.figure(figsize=(6,6))
plt.scatter(y_test[:, 0], y_test[:, 1], label="True", alpha=0.5, color="blue")
plt.scatter(y_pred[:, 0], y_pred[:, 1], label="Predicted", alpha=0.5, color="red")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.title("True vs. Predicted Pendulum Positions")
plt.legend()
plt.grid()
plt.savefig("neural_network_figs/true_vs_pre.png", dpi=300, bbox_inches='tight') 
plt.show()

# 2. Training vs Test loss over epochs
# Load loss histories
loss_history = np.load("loss_history.npy")
test_loss_history = np.load("test_loss_history.npy")

# Create an array for epochs
epochs = np.arange(1, len(loss_history) + 1)

# Plot Training vs. Test Loss
plt.figure(figsize=(8, 5))
plt.plot(epochs, loss_history, label="Training Loss", linestyle="-")
plt.plot(epochs, test_loss_history, label="Test Loss", linestyle="-")

plt.xlabel("Epochs")
plt.ylabel("Loss (MSE)")
plt.title("Training vs Test Loss Over Epochs")
plt.legend()
plt.grid()
plt.savefig("neural_network_figs/loss_plot.png", dpi=300, bbox_inches='tight') 
plt.show()
