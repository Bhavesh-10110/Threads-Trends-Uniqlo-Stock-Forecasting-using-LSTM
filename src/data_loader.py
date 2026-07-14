"""
====================================================
Module : data_loader.py
Project: stock price Forecasting
Purpose: Load and validate the dataset
====================================================
"""
 
# Import required libraries
import pandas as pd
import os
 
class DataLoader:
    """
    A class responsible for loading the time series dataset.
    """
 
    def __init__(self, file_path):
        """
        Constructor
 
        Parameters
        ----------
        file_path : data/airline-passengers.csv
            Path of the CSV dataset.
        """
 
        self.file_path = file_path
 
    def load_data(self):
        """
        Load the dataset and return a DataFrame.
 
        Returns
        -------
        pandas.DataFrame
        """
 
        # -----------------------------
        # Step 1 : Check file existence
        # -----------------------------
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(
                f"Dataset not found at:\n{self.file_path}"
            )
 
        print("Dataset Found Successfully.\n")
 
        # -----------------------------
        # Step 2 : Read CSV
        # -----------------------------
        df = pd.read_csv(self.file_path)
 
        print("Dataset Loaded Successfully.\n")
 
        # -----------------------------
        # Step 3 : Display first rows
        # -----------------------------
        print("First 5 Rows")
        print(df.head())
 
        # -----------------------------
        # Step 4 : Dataset Shape
        # -----------------------------
        print("\nDataset Shape")
        print(df.shape)
 
        # -----------------------------
        # Step 5 : Dataset Information
        # -----------------------------
        print("\nDataset Information")
        print(df.info())
 
        # -----------------------------
        # Step 6 : Missing Values
        # -----------------------------
        print("\nMissing Values")
        print(df.isnull().sum())
 
        # -----------------------------
        # Step 7 : Convert Month column
        # -----------------------------
        df["Date"] = pd.to_datetime(df["Date"])
 
        print("\nData Types After Conversion")
        print(df.dtypes)
        df.sort_values("Date", inplace=True)
        df.drop(columns=["Stock Trading"], inplace=True)
 
        # -----------------------------
        # Step 8 : Set Month as Index
        # -----------------------------
        df.set_index("Date", inplace=True)

 
        print("\Date column converted into Datetime.")
 
        print("Date column set as Index.\n")
 
        # -----------------------------
        # Step 9 : Return DataFrame
        # -----------------------------
        return df
   
 
# ===========================================
# Test the module
# ===========================================

if __name__ == "__main__":
 
    DATA_PATH = "data/Uniqlo_Data.csv"
 
    loader = DataLoader(DATA_PATH)
 
    df = loader.load_data()
 
    print("\nProcessed Dataset")
    print(df.head())