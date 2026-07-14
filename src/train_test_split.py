"""
====================================================
Module : train_test_split.py
Project: Stock Price Forecasting
Purpose: Perform chronological train-test split for time series
====================================================
"""

import numpy as np
from typing import Tuple

class ChronologicalSplitter:
    """
    Split time series datasets chronologically into train and test subsets.
    """

    def __init__(self, train_ratio: float = 0.8):
        """
        Initialize the splitter.

        Parameters
        ----------
        train_ratio : float, default 0.8
            The proportion of the dataset to include in the training split.
            Must be between 0.0 and 1.0.
        """
        if not (0.0 < train_ratio < 1.0):
            raise ValueError("train_ratio must be strictly between 0.0 and 1.0")
        self.train_ratio = train_ratio

    def split(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform a chronological split on features and targets.
        No shuffling is performed to preserve temporal dependency.

        Parameters
        ----------
        X : np.ndarray
            Features array of shape (samples, sequence_length, features)
        y : np.ndarray
            Targets array of shape (samples,)

        Returns
        -------
        X_train : np.ndarray
            Training features.
        X_test : np.ndarray
            Testing features.
        y_train : np.ndarray
            Training targets.
        y_test : np.ndarray
            Testing targets.
        """
        print(f"Splitting data chronologically with train_ratio = {self.train_ratio}...")

        # Input validation
        if len(X) != len(y):
            raise ValueError(
                f"Features X (length {len(X)}) and targets y (length {len(y)}) must have the same length."
            )

        num_samples = len(X)
        split_idx = int(num_samples * self.train_ratio)

        # Slice chronologically without shuffling
        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]

        print(f"Split completed successfully:")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Testing samples:  {len(X_test)}")
        print(f"  X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
        print(f"  X_test shape:  {X_test.shape},  y_test shape:  {y_test.shape}\n")

        return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Small validation block
    print("Testing ChronologicalSplitter module...")
    
    # Create sample arrays
    X_dummy = np.arange(100).reshape(10, 5, 2)
    y_dummy = np.arange(10)
    
    splitter = ChronologicalSplitter(train_ratio=0.8)
    X_tr, X_te, y_tr, y_te = splitter.split(X_dummy, y_dummy)
    
    assert len(X_tr) == 8, f"Expected 8 training samples, got {len(X_tr)}"
    assert len(X_te) == 2, f"Expected 2 testing samples, got {len(X_te)}"
    assert np.array_equal(y_tr, np.arange(8)), "Training split contains incorrect values"
    assert np.array_equal(y_te, np.array([8, 9])), "Testing split contains incorrect values"
    print("Test passed successfully!")