"""
====================================================
Module : visualization.py
Project: Stock Price Forecasting
Purpose: Generate and save training and prediction plots
====================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add the root directory to path if run from subfolders
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class Visualizer:
    """
    Generate and save charts related to stock price trends, training history, and model predictions.
    """

    def __init__(self, output_dir: str = "outputs"):
        """
        Initialize the visualizer.

        Parameters
        ----------
        output_dir : str, default "outputs"
            Directory path where generated image files will be stored.
        """
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Apply a clean and modern whitegrid style for matplotlib
        try:
            plt.style.use('seaborn-v0_8-whitegrid')
        except Exception:
            # Fallback if specific style is not found in local configuration
            plt.style.use('ggplot')

    def plot_loss_curve(self, history) -> str:
        """
        Generate and save the training and validation loss curve.

        Parameters
        ----------
        history : keras.callbacks.History or dict
            The training history object or dictionary of metric lists.

        Returns
        -------
        save_path : str
            File path of the saved PNG image.
        """
        print("Generating model training loss curves...")
        
        # If it's a Keras History object, extract history dictionary
        hist_dict = history.history if hasattr(history, 'history') else history

        plt.figure(figsize=(10, 5))
        
        # Plot training loss
        plt.plot(hist_dict['loss'], label='Training Loss', color='#1f77b4', linewidth=2)
        
        # Plot validation loss if present
        if 'val_loss' in hist_dict:
            plt.plot(hist_dict['val_loss'], label='Validation Loss', color='#ff7f0e', linewidth=2)
            
        plt.title('LSTM Model Training vs. Validation Loss', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Mean Squared Error (MSE)', fontsize=12)
        plt.legend(fontsize=10, loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()

        save_path = os.path.join(self.output_dir, 'loss_curve.png')
        plt.savefig(save_path, dpi=300)
        plt.close()
        
        print(f"Loss curve plot saved successfully at: {save_path}")
        return save_path

    def plot_actual_vs_predicted(self, actual: np.ndarray, predicted: np.ndarray) -> str:
        """
        Generate and save the actual vs predicted close price chart for the test subset.

        Parameters
        ----------
        actual : np.ndarray
            Actual unscaled close prices.
        predicted : np.ndarray
            Predicted unscaled close prices.

        Returns
        -------
        save_path : str
            File path of the saved PNG image.
        """
        print("Generating actual vs. predicted price visualization...")
        
        plt.figure(figsize=(12, 6))
        
        # Plot actual close values
        plt.plot(actual, label='Actual Close Price', color='#2ca02c', linewidth=2)
        
        # Plot predicted close values
        plt.plot(predicted, label='Predicted Close Price', color='#d62728', linestyle='--', linewidth=2)
        
        plt.title('Actual vs. Predicted Close Price (Test Set)', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Trading Days (Test Period Index)', fontsize=12)
        plt.ylabel('Stock Closing Price', fontsize=12)
        plt.legend(fontsize=10, loc='upper left')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()

        save_path = os.path.join(self.output_dir, 'actual_vs_predicted.png')
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"Actual vs. Predicted plot saved successfully at: {save_path}")
        return save_path

    def plot_historical_close(self, df: pd.DataFrame) -> str:
        """
        Generate and save a long-term historical close price chart of the dataset.

        Parameters
        ----------
        df : pd.DataFrame
            The stock price DataFrame (with datetime index and 'Close' column).

        Returns
        -------
        save_path : str
            File path of the saved PNG image.
        """
        print("Generating historical close price trend chart...")
        
        plt.figure(figsize=(12, 6))
        
        # Handle potential MultiIndex columns gracefully
        if isinstance(df.columns, pd.MultiIndex):
            close_col = df[('Close',)]
        else:
            close_col = df['Close']

        # Plot datetime indexed close values
        plt.plot(df.index, close_col, label='Historical Close Price', color='#7f7f7f', linewidth=1.5)
        
        plt.title('Historical Closing Stock Price Trend', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Closing Price', fontsize=12)
        plt.legend(fontsize=10, loc='upper left')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()

        save_path = os.path.join(self.output_dir, 'historical_close.png')
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"Historical Close Price plot saved successfully at: {save_path}")
        return save_path

if __name__ == "__main__":
    # Test script for visualizer
    print("Testing Visualizer module setup...")
    dates = pd.date_range("2023-01-01", periods=100)
    df_dummy = pd.DataFrame({"Close": np.random.rand(100) * 100}, index=dates)
    
    vis = Visualizer()
    vis.plot_historical_close(df_dummy)
    vis.plot_actual_vs_predicted(np.random.rand(50), np.random.rand(50))
    vis.plot_loss_curve({"loss": np.random.rand(10), "val_loss": np.random.rand(10)})
    print("Visualization test successful!")
