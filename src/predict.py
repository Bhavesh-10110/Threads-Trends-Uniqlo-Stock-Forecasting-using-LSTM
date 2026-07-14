"""
====================================================
Module : predict.py
Project: Stock Price Forecasting
Purpose: Perform model predictions and inverse scaling
====================================================
"""

import os
import sys
import joblib
import numpy as np
from tensorflow.keras.models import load_model

# Add the root directory to path if run from subfolders
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class Predictor:
    """
    Perform predictions using a saved model and MinMaxScaler, restoring original prices.
    """

    def __init__(
        self,
        model_path: str = "models/lstm_model.keras",
        scaler_path: str = "models/scaler.pkl"
    ):
        """
        Initialize the predictor by loading the model and scaler.

        Parameters
        ----------
        model_path : str
            Path to the saved Keras model file.
        scaler_path : str
            Path to the saved MinMaxScaler joblib file.
        """
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.model = None
        self.scaler = None

        self._load_resources()

    def _load_resources(self):
        """
        Load Keras model and MinMaxScaler from files.
        """
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model file not found at: {self.model_path}. Please run training first."
            )
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(
                f"Scaler file not found at: {self.scaler_path}."
            )

        print(f"Loading Keras model from {self.model_path}...")
        self.model = load_model(self.model_path)

        print(f"Loading pre-fit MinMaxScaler from {self.scaler_path}...")
        self.scaler = joblib.load(self.scaler_path)

    def inverse_scale_close(self, scaled_prices: np.ndarray) -> np.ndarray:
        """
        Invert the MinMax scaling for Close prices only.
        Since the scaler was fit on a 5-column space (Open, High, Low, Close, Volume),
        we build a dummy array of shape (samples, 5) with scaled Close prices at index 3,
        run inverse_transform, and extract the restored Close values.

        Parameters
        ----------
        scaled_prices : np.ndarray
            1D or 2D array of scaled Close prices.

        Returns
        -------
        unscaled_prices : np.ndarray
            1D array of unscaled (original) Close prices.
        """
        # Reshape to a 1D flat array for processing
        flat_prices = scaled_prices.flatten()
        
        # Construct dummy matrix matching the 5 preprocessor features shape
        dummy_matrix = np.zeros((len(flat_prices), 5))
        
        # Place Close prices at index 3 (Open:0, High:1, Low:2, Close:3, Volume:4)
        dummy_matrix[:, 3] = flat_prices
        
        # Perform inverse scale mapping
        unscaled_matrix = self.scaler.inverse_transform(dummy_matrix)
        
        # Extract the Close price column
        return unscaled_matrix[:, 3]

    def predict(self, X_test: np.ndarray, y_test: np.ndarray) -> tuple:
        """
        Perform predictions and return unscaled actual and predicted Close prices.

        Parameters
        ----------
        X_test : np.ndarray
            Features of shape (samples, sequence_length, features)
        y_test : np.ndarray
            Scaled target Close prices of shape (samples,)

        Returns
        -------
        actual_close : np.ndarray
            Actual Close prices in original stock scale.
        predicted_close : np.ndarray
            Predicted Close prices in original stock scale.
        """
        print("Generating test set predictions...")
        # Predict using Keras model
        predictions_scaled = self.model.predict(X_test)

        # Inverse scale both predicted and actual Close values
        actual_close = self.inverse_scale_close(y_test)
        predicted_close = self.inverse_scale_close(predictions_scaled)

        print(f"Predictions generated successfully. Slices output shapes: {predicted_close.shape}")
        return actual_close, predicted_close

if __name__ == "__main__":
    # Test block
    print("Testing Predictor module setup...")
    try:
        # This will error if the trained model/scaler are not on disk yet, which is expected.
        predictor = Predictor()
        print("Predictor successfully initialized!")
    except FileNotFoundError as e:
        print(f"Initialization check: File not found (expected if model is not yet trained): {e}")
