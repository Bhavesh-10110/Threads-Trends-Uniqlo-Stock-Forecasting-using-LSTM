"""
====================================================
Module : sequence_generator.py
Project: Stock Price Forecasting
Purpose: Generate sliding window sequences for LSTM training
====================================================
"""

import numpy as np
import pandas as pd
from typing import Tuple

class SequenceGenerator:
    """
    Generate sliding window sequences for multi-feature time series forecasting.
    """

    def __init__(self, sequence_length: int = 60):
        """
        Initialize the sequence generator.

        Parameters
        ----------
        sequence_length : int, default 60
            The window size (number of historical trading days) to use as input features.
        """
        self.sequence_length = sequence_length

    def generate_sequences(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate input sequences (X) and target values (y).

        Parameters
        ----------
        data : pd.DataFrame
            A pandas DataFrame containing preprocessed and scaled features.
            Expected columns (in order): Open, High, Low, Close, Volume.

        Returns
        -------
        X : np.ndarray
            Input features of shape (samples, sequence_length, features)
        y : np.ndarray
            Target value (next day's Close price) of shape (samples,)
        """
        print(f"Generating sequences with window length = {self.sequence_length}...")

        # Convert DataFrame to a numpy array to work with numeric matrices directly
        # and bypass any pandas indexing or MultiIndex column complexities.
        data_values = data.values
        num_samples = len(data_values)

        # Ensure we have enough data points to generate at least one sequence
        if num_samples <= self.sequence_length:
            raise ValueError(
                f"Data length ({num_samples}) must be greater than sequence_length ({self.sequence_length})."
            )

        X = []
        y = []

        # Find the column index of 'Close' dynamically.
        # If column index is not found, default to index 3 (standard layout).
        close_idx = 3
        for idx, col in enumerate(data.columns):
            col_name = col[0] if isinstance(col, tuple) else col
            if col_name == "Close":
                close_idx = idx
                break

        print(f"Detected target ('Close') column at index: {close_idx}")

        # Slide the window across the dataset
        for i in range(num_samples - self.sequence_length):
            # Input window: from index i to i + sequence_length (exclusive)
            X.append(data_values[i : i + self.sequence_length])
            # Target: next day's Close price at index i + sequence_length
            y.append(data_values[i + self.sequence_length, close_idx])

        X_arr = np.array(X, dtype=np.float32)
        y_arr = np.array(y, dtype=np.float32)

        print(f"Sequence generation complete.")
        print(f"X shape: {X_arr.shape} (samples, sequence_length, features)")
        print(f"y shape: {y_arr.shape} (samples,)\n")

        return X_arr, y_arr

if __name__ == "__main__":
    # Small validation block
    print("Testing SequenceGenerator module...")
    
    # Create sample dataframe with 5 features
    dates = pd.date_range(start="2023-01-01", periods=100)
    dummy_data = np.random.rand(100, 5)
    cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    df = pd.DataFrame(dummy_data, columns=cols, index=dates)
    
    generator = SequenceGenerator(sequence_length=60)
    X, y = generator.generate_sequences(df)
    
    assert X.shape == (40, 60, 5), f"Unexpected X shape: {X.shape}"
    assert y.shape == (40,), f"Unexpected y shape: {y.shape}"
    print("Test passed successfully!")