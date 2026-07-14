"""
====================================================
Module : evaluate.py
Project: Stock Price Forecasting
Purpose: Calculate and store evaluation metrics (RMSE, MAE, MAPE, R2)
====================================================
"""

import os
import sys
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Add the root directory to path if run from subfolders
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class Evaluator:
    """
    Evaluate regression predictions against actual values using RMSE, MAE, MAPE, and R2.
    """

    def __init__(self, output_dir: str = "outputs"):
        """
        Initialize the evaluator.

        Parameters
        ----------
        output_dir : str, default "outputs"
            Directory path where evaluation results will be saved.
        """
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Percentage Error (MAPE).

        Parameters
        ----------
        y_true : np.ndarray
            True values.
        y_pred : np.ndarray
            Predicted values.

        Returns
        -------
        mape : float
            Percentage error.
        """
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        # Prevent division by zero
        non_zero_mask = y_true != 0
        if not np.any(non_zero_mask):
            return 0.0
            
        return np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100

    def evaluate(self, actual: np.ndarray, predicted: np.ndarray) -> dict:
        """
        Compute evaluation metrics, print them to standard output,
        and save them to outputs/metrics.txt.

        Parameters
        ----------
        actual : np.ndarray
            Actual Close prices in original scale.
        predicted : np.ndarray
            Predicted Close prices in original scale.

        Returns
        -------
        metrics : dict
            A dictionary containing the calculated metrics.
        """
        # Ensure flat arrays
        act_flat = actual.flatten()
        pred_flat = predicted.flatten()

        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(act_flat, pred_flat))
        mae = mean_absolute_error(act_flat, pred_flat)
        mape = self.calculate_mape(act_flat, pred_flat)
        r2 = r2_score(act_flat, pred_flat)

        metrics = {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "MAPE": float(mape),
            "R2_Score": float(r2)
        }

        print("\n====================================================")
        print("                 Evaluation Metrics                 ")
        print("====================================================")
        print(f"RMSE:     {rmse:.4f}")
        print(f"MAE:      {mae:.4f}")
        print(f"MAPE:     {mape:.4f}%")
        print(f"R² Score: {r2:.4f}")
        print("====================================================")

        # Write to txt file
        metrics_file_path = os.path.join(self.output_dir, "metrics.txt")
        try:
            with open(metrics_file_path, "w", encoding="utf-8") as f:
                f.write("====================================================\n")
                f.write("       LSTM Stock Price Prediction Metrics          \n")
                f.write("====================================================\n")
                f.write(f"Root Mean Squared Error (RMSE)   : {rmse:.4f}\n")
                f.write(f"Mean Absolute Error (MAE)        : {mae:.4f}\n")
                f.write(f"Mean Absolute Percentage (MAPE)  : {mape:.4f}%\n")
                f.write(f"Coefficient of Determination (R2): {r2:.4f}\n")
                f.write("====================================================\n")
            print(f"Metrics saved successfully to: {metrics_file_path}\n")
        except Exception as e:
            print(f"Error saving metrics to file: {e}")

        return metrics

if __name__ == "__main__":
    # Test script for Evaluator
    print("Testing Evaluator module setup...")
    act_dummy = np.array([100.0, 102.5, 98.0, 105.0])
    pred_dummy = np.array([99.5, 103.0, 97.2, 104.1])
    
    evaluator = Evaluator()
    metrics = evaluator.evaluate(act_dummy, pred_dummy)
    assert abs(metrics["RMSE"] - 0.6982) < 1e-3
