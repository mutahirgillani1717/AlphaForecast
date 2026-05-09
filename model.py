import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from data_pipeline import fetch_market_data, preprocess_data

# --- 1. Model Architecture ---
class HybridForecastModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(HybridForecastModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out, _ = self.gru(out)
        out = self.fc(out[:, -1, :])
        return out

if __name__ == "__main__":
    # --- 2. Data Preparation ---
    print("Loading Data...")
    df = fetch_market_data("MSFT", "2024-01-01", "2026-05-01")
    X, y, scaler = preprocess_data(df, sequence_length=60)
    
    # Convert numpy arrays to PyTorch Tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1) # Reshape to match model output

    # --- 3. Model Setup ---
    # We are using CPU since you have a Ryzen 7430U without a dedicated Nvidia GPU setup yet.
    device = torch.device('cpu') 
    
    # 4 features (Price, Vol, SMA20, SMA50), 64 hidden nodes, 2 layers deep
    model = HybridForecastModel(input_size=4, hidden_size=64, num_layers=2).to(device)
    
    # Loss Function: Mean Squared Error (Standard for regression)
    criterion = nn.MSELoss() 
    
    # Optimizer: Adam (Automatically adjusts learning rate)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # --- 4. The Training Loop ---
    num_epochs = 100 # Number of times to read the whole dataset
    print(f"\nStarting Training on CPU for {num_epochs} Epochs...\n")

    model.train() # Set model to training mode
    for epoch in range(num_epochs):
        # 1. Forward Pass (Make predictions)
        outputs = model(X_tensor)
        
        # 2. Calculate the Error (How far off were the predictions?)
        loss = criterion(outputs, y_tensor)
        
        # 3. Backward Pass (Calculate the gradients/adjustments needed)
        optimizer.zero_grad() # Clear old gradients
        loss.backward()       # Compute new gradients
        
        # 4. Optimizer Step (Update the weights based on gradients)
        optimizer.step()
        
        # Print progress every 10 epochs
        if (epoch+1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}')

    print("\n--- Training Complete! Model is ready. ---")

    # --- 5. Evaluation & Visualization ---
    import matplotlib.pyplot as plt
    
    print("\nGenerating predictions...")
    model.eval() # Tell the model we are done training and just want to test
    
    with torch.no_grad(): # Turn off gradient calculation to save memory
        predicted_scaled = model(X_tensor).numpy()
        actual_scaled = y_tensor.numpy()

    # The AI predicts values between 0 and 1. We need to convert them back to Dollars ($).
    # Because we originally scaled 4 features, we must create a "dummy" matrix to reverse the math.
    dummy_pred = np.zeros((len(predicted_scaled), 4))
    dummy_pred[:, 0] = predicted_scaled[:, 0] # Put our predictions in the 'Close' column
    predicted_prices = scaler.inverse_transform(dummy_pred)[:, 0]

    dummy_actual = np.zeros((len(actual_scaled), 4))
    dummy_actual[:, 0] = actual_scaled[:, 0]
    actual_prices = scaler.inverse_transform(dummy_actual)[:, 0]

    # Plotting the Results
    print("Launching visualization...")
    plt.figure(figsize=(12, 6))
    plt.plot(actual_prices, color='blue', label='Actual Apple Stock Price')
    plt.plot(predicted_prices, color='red', linestyle='dashed', label='AI Predicted Price')
    plt.title('AlphaForecast: AAPL Price Prediction (Hybrid LSTM-GRU)')
    plt.xlabel('Time (Days in Test Period)')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True)
    plt.show() # This will pop open a new window with your graph!