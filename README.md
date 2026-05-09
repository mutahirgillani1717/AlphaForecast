# AlphaForecast: Hybrid LSTM-GRU Time-Series Engine


AlphaForecast is an end-to-end deep learning pipeline designed to predict financial market trends. Unlike standard models, this project utilizes a **Hybrid LSTM-GRU architecture** to balance long-term dependency tracking with computational efficiency.

## 🚀 The Engineering Approach
Financial data is notoriously "noisy." To address this, the pipeline implements:
*   **Multi-Feature Ingestion:** Integrates Price and Volume with engineered technical indicators (SMA_20, SMA_50).
*   **Dynamic Sequencing:** Utilizes a 60-day sliding window to transform 2D data into 3D tensors for deep learning.
*   **Hybrid Architecture:** 
    *   **LSTM Layers:** To capture long-term historical price trends.
    *   **GRU Layers:** To capture short-term momentum and reduce vanishing gradient issues.

## 🛠️ Tech Stack
*   **Framework:** PyTorch (Neural Network Architecture)
*   **Data Processing:** Pandas, NumPy, Scikit-Learn
*   **Data Source:** yfinance API
*   **Visualization:** Matplotlib

## 📊 Results
The model successfully generalizes market trends rather than overfitting to noise, as evidenced by the convergence of the Mean Squared Error (MSE) loss during training.

## ⚙️ Setup
1. Clone the repo: `git clone https://github.com/YOUR_USERNAME/AlphaForecast.git`
2. Create environment: `conda create --name alpha_forecast python=3.10`
3. Install dependencies: `pip install torch pandas numpy yfinance scikit-learn matplotlib`
4. Run the model: `python model.py`