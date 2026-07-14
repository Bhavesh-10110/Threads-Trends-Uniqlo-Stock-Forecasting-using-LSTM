"""
====================================================
Module : train.py
Project: Stock Price Forecasting
Purpose: Train the LSTM model on preprocessed stock price sequences
====================================================
"""

import os
import sys
import numpy as np
import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Add the root directory to path if run from subfolders
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import DataLoader
from src.preprocessing import Preprocessor
from src.sequence_generator import SequenceGenerator
from src.train_test_split import ChronologicalSplitter
from src.model import ModelBuilder

class ModelTrainer:
    """
    Orchestrate stock price dataset loading, preprocessing, sequence generation, splitting, and training.
    """

    def __init__(
        self,
        data_path: str = "data/Uniqlo_Data.csv",
        sequence_length: int = 60,
        train_ratio: float = 0.8,
        model_save_path: str = "models/lstm_model.keras"
    ):
        """
        Initialize the model trainer.

        Parameters
        ----------
        data_path : str
            Path to the raw CSV stock dataset.
        sequence_length : int
            Number of historical days to use in sliding window sequences.
        train_ratio : float
            Split ratio of training samples versus total samples.
        model_save_path : str
            Path where the trained Keras model will be saved.
        """
        self.data_path = data_path
        self.sequence_length = sequence_length
        self.train_ratio = train_ratio
        self.model_save_path = model_save_path

    def train(self, epochs: int = 50, batch_size: int = 32) -> tuple:
        """
        Execute the training pipeline.

        Parameters
        ----------
        epochs : int, default 50
            Number of training epochs.
        batch_size : int, default 32
            Batch size for gradient descent updates.

        Returns
        -------
        model : keras.Model
            The trained LSTM Keras model.
        history : keras.callbacks.History
            Training history details.
        """
        print("====================================================")
        print("          Starting Model Training Pipeline          ")
        print("====================================================")

        # ----------------------------------------------------
        # Step 1: Load Raw Dataset
        # ----------------------------------------------------
        print("\n[Step 1/6] Loading processed dataset...")
        loader = DataLoader(file_path=self.data_path)
        raw_df = loader.load_data()

        # ----------------------------------------------------
        # Step 2: Preprocess and Scale Dataset
        # ----------------------------------------------------
        print("\n[Step 2/6] Scaling features using Preprocessor...")
        preprocessor = Preprocessor()
        scaled_df = preprocessor.scale_data(raw_df)

        # ----------------------------------------------------
        # Step 3: Generate Sliding Window Sequences
        # ----------------------------------------------------
        print("\n[Step 3/6] Generating sequences...")
        generator = SequenceGenerator(sequence_length=self.sequence_length)
        X, y = generator.generate_sequences(scaled_df)

        # ----------------------------------------------------
        # Step 4: Chronological Train-Test Split
        # ----------------------------------------------------
        print("\n[Step 4/6] Splitting sequences into train and test subsets...")
        splitter = ChronologicalSplitter(train_ratio=self.train_ratio)
        X_train, X_test, y_train, y_test = splitter.split(X, y)

        # ----------------------------------------------------
        # Step 5: Load and Build Model
        # ----------------------------------------------------
        print("\n[Step 5/6] Building the LSTM model...")
        input_shape = (self.sequence_length, X_train.shape[2])
        
        # Instantiate ModelBuilder.
        # Notice: model.py forces the model_type string to lower case in its __init__,
        # but checks if self.model_type == "LSTM" inside build_model.
        # To bypass this casing mismatch, we instantiate and then override model_type.
        builder = ModelBuilder(model_type="LSTM", input_shape=input_shape)
        builder.model_type = "LSTM"  # Override lowercased attribute to build LSTM
        
        model = builder.build_model()

        # ----------------------------------------------------
        # Step 6: Setup Callbacks & Fit Model
        # ----------------------------------------------------
        print("\n[Step 6/6] Fitting the LSTM model...")
        
        # Ensure target models directory exists
        os.makedirs(os.path.dirname(self.model_save_path), exist_ok=True)

        # Checkpoint callback to save the best model weights based on validation loss
        checkpoint = ModelCheckpoint(
            filepath=self.model_save_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )

        # Early stopping callback to prevent overfitting and stop if validation loss stalls
        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        )

        # Fit model
        history = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=[checkpoint, early_stopping],
            verbose=1
        )

        # Explicitly save the final trained/restored model to the designated path
        model.save(self.model_save_path)
        print(f"\nModel saved successfully at: {self.model_save_path}")

        # ----------------------------------------------------
        # Step 7: Save Loss Curve Visualization
        # ----------------------------------------------------
        try:
            from src.visualization import Visualizer
            vis = Visualizer()
            vis.plot_loss_curve(history)
        except Exception as e:
            print(f"Warning: Could not save loss curve plot: {e}")

        # ----------------------------------------------------
        # Print Final Summaries
        # ----------------------------------------------------
        print("\n====================================================")
        print("                  Training Summary                  ")
        print("====================================================")
        
        # Retrieve loss values
        train_loss = history.history['loss'][-1]
        val_loss = history.history['val_loss'][-1]
        best_val_loss = min(history.history['val_loss'])
        total_epochs = len(history.history['loss'])

        print(f"Final Epoch Training Loss:   {train_loss:.6f}")
        print(f"Final Epoch Validation Loss: {val_loss:.6f}")
        print(f"Best Validation Loss:        {best_val_loss:.6f}")
        print(f"Total Epochs Run:            {total_epochs}")
        print("====================================================\n")

        return model, history

if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train(epochs=30, batch_size=32)
