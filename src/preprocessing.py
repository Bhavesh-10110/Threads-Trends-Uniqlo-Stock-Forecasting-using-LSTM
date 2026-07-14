from sklearn.preprocessing import MinMaxScaler
import joblib
import pandas as pd

class Preprocessor:
    """ To Scale the data Respectively
    """
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def scale_data(self,df):
        print("Original Data")
        print(df.head)

        scaled_values=self.scaler.fit_transform(df[['Open','High','Low','Close','Volume']])

        scaled_df = pd.DataFrame(
            scaled_values,
            columns=[['Open','High','Low','Close','Volume']],
            index=df.index
        )
 
        print("\nScaled Data")
        print(scaled_df.head())
 
        # Save the scaler
        joblib.dump(self.scaler, "models/scaler.pkl")
 
        print("\nScaler saved successfully.")
 
        return scaled_df

        return scaled

    

if __name__ == "__main__":
    from src.data_loader import DataLoader


    DATA_PATH="data/Uniqlo_Data.csv"


    loader = DataLoader(DATA_PATH)


    df = loader.load_data()

    preprocessor = Preprocessor()
    scaled_df=preprocessor.scale_data(df)

    print("\n Scaled Data\n")
    print(scaled_df)