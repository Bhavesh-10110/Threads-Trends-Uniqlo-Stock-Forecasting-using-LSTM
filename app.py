"""
====================================================
Module : app.py
Project: Stock Price Forecasting using LSTM
Purpose: Streamlit Web Application Dashboard
====================================================
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint

# Ensure project directories are in the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.preprocessing import Preprocessor
from src.sequence_generator import SequenceGenerator
from src.train_test_split import ChronologicalSplitter
from src.model import ModelBuilder
from src.predict import Predictor
from src.evaluate import Evaluator
from src.visualization import Visualizer

# ====================================================
# Page Configuration & Styling
# ====================================================
st.set_page_config(
    page_title="Threads & Trends - Stock Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS injection
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.5rem;
        background: linear-gradient(135deg, #2563EB, #1D4ED8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .sub-title {
        font-size: 1.1rem;
        color: #64748B;
        margin-bottom: 2rem;
    }
    
    .card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    
    .metric-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to check if model and scaler exist
def check_artifacts():
    model_exists = os.path.exists("models/lstm_model.keras")
    scaler_exists = os.path.exists("models/scaler.pkl")
    return model_exists and scaler_exists

# Custom training callback to stream training metrics directly to the Streamlit UI
class StreamlitTrainingCallback(Callback):
    def __init__(self, epochs, progress_bar, status_text, loss_placeholder):
        super().__init__()
        self.epochs = epochs
        self.progress_bar = progress_bar
        self.status_text = status_text
        self.loss_placeholder = loss_placeholder
        self.losses = []
        self.val_losses = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = logs.get('loss', 0.0)
        val_loss = logs.get('val_loss', 0.0)
        
        self.losses.append(loss)
        self.val_losses.append(val_loss)
        
        # Update progress bar
        progress = (epoch + 1) / self.epochs
        self.progress_bar.progress(progress)
        self.status_text.text(f"Epoch {epoch + 1}/{self.epochs} - Loss: {loss:.6f} - Val Loss: {val_loss:.6f}")
        
        # Plot updated loss history dynamically
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=self.losses, mode='lines+markers', name='Train Loss', line=dict(color='#2563EB', width=2)))
        fig.add_trace(go.Scatter(y=self.val_losses, mode='lines+markers', name='Val Loss', line=dict(color='#EF4444', width=2)))
        fig.update_layout(
            title="Real-Time Loss History",
            xaxis_title="Epochs",
            yaxis_title="Mean Squared Error (MSE)",
            template="plotly_white",
            margin=dict(l=20, r=20, t=40, b=20),
            height=300
        )
        self.loss_placeholder.plotly_chart(fig, use_container_width=True)

# ====================================================
# Main App Logic
# ====================================================
def main():
    st.sidebar.markdown(
        "<h2 style='text-align: center; color: #1D4ED8;'>📈 Threads & Trends</h2>", 
        unsafe_allow_html=True
    )
    st.sidebar.markdown(
        "<p style='text-align: center; color: #64748B;'>LSTM Stock Price Prediction</p>", 
        unsafe_allow_html=True
    )
    st.sidebar.divider()

    # Navigation menu
    page = st.sidebar.radio(
        "Navigation",
        [
            "Dataset Preview",
            "Historical Price Chart",
            "Model Training",
            "Prediction & Evaluation"
        ]
    )

    DATA_PATH = "data/Uniqlo_Data.csv"

    # Cache dataset loading
    @st.cache_data
    def load_cached_data():
        loader = DataLoader(DATA_PATH)
        return loader.load_data()

    try:
        df = load_cached_data()
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return

    # ----------------------------------------------------
    # Page 1: Dataset Preview
    # ----------------------------------------------------
    if page == "Dataset Preview":
        st.markdown("<h1 class='main-title'>Dataset Preview</h1>", unsafe_allow_html=True)
        st.markdown("<p class='sub-title'>Explore the Uniqlo historical stock price dataset</p>", unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", f"{df.shape[0]}")
        with col2:
            st.metric("Feature Count", f"{df.shape[1]}")
        with col3:
            st.metric("Missing Values", f"{df.isnull().sum().sum()}")

        st.markdown("### First 10 Rows of the Processed Dataset")
        # MultiIndex column fixes for display
        df_display = df.copy()
        if isinstance(df_display.columns, pd.MultiIndex):
            df_display.columns = [col[0] for col in df_display.columns]
        st.dataframe(df_display.head(10), use_container_width=True)

        st.markdown("### Dataset Descriptive Statistics")
        st.dataframe(df_display.describe(), use_container_width=True)

        st.markdown("### Features Summary")
        info_df = pd.DataFrame({
            "Data Type": df_display.dtypes.astype(str),
            "Non-Null Count": df_display.notnull().sum(),
            "Null Count": df_display.isnull().sum()
        })
        st.dataframe(info_df, use_container_width=True)

    # ----------------------------------------------------
    # Page 2: Historical Price Chart
    # ----------------------------------------------------
    elif page == "Historical Price Chart":
        st.markdown("<h1 class='main-title'>Historical Price Chart</h1>", unsafe_allow_html=True)
        st.markdown("<p class='sub-title'>Interactive technical stock visualization</p>", unsafe_allow_html=True)

        df_display = df.copy()
        if isinstance(df_display.columns, pd.MultiIndex):
            df_display.columns = [col[0] for col in df_display.columns]

        # Date Range Filter
        min_date = df_display.index.min().to_pydatetime()
        max_date = df_display.index.max().to_pydatetime()
        
        date_range = st.slider(
            "Select Date Range",
            min_value=min_date,
            max_value=max_date,
            value=(min_date, max_date),
            format="YYYY-MM-DD"
        )
        
        # Filter dataframe by range
        filtered_df = df_display.loc[date_range[0]:date_range[1]]

        # Candlestick + Volume Chart
        fig = make_subplots(
            rows=2, cols=1, 
            shared_xaxes=True, 
            vertical_spacing=0.08, 
            subplot_titles=('Stock Closing & Range Price', 'Volume Traded'),
            row_width=[0.3, 0.7]
        )

        # Candlestick
        fig.add_trace(
            go.Candlestick(
                x=filtered_df.index,
                open=filtered_df['Open'],
                high=filtered_df['High'],
                low=filtered_df['Low'],
                close=filtered_df['Close'],
                name='Candlestick'
            ),
            row=1, col=1
        )

        # Simple moving average for aesthetics
        sma20 = filtered_df['Close'].rolling(window=20).mean()
        fig.add_trace(
            go.Scatter(
                x=filtered_df.index, 
                y=sma20, 
                line=dict(color='#2563EB', width=1.5), 
                name='20 SMA'
            ),
            row=1, col=1
        )

        # Volume
        fig.add_trace(
            go.Bar(
                x=filtered_df.index, 
                y=filtered_df['Volume'], 
                marker_color='#64748B', 
                name='Volume'
            ),
            row=2, col=1
        )

        fig.update_layout(
            xaxis_rangeslider_visible=False,
            height=700,
            template="plotly_white",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            margin=dict(l=20, r=20, t=50, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------
    # Page 3: Model Training
    # ----------------------------------------------------
    elif page == "Model Training":
        st.markdown("<h1 class='main-title'>Model Training</h1>", unsafe_allow_html=True)
        st.markdown("<p class='sub-title'>Train and tune your LSTM Deep Learning model</p>", unsafe_allow_html=True)

        col_setup, col_status = st.columns([1, 2])

        with col_setup:
            st.markdown("### Training Hyperparameters")
            seq_len = st.slider("Sequence Length (Trading Days)", min_value=10, max_value=120, value=60, step=5)
            epochs = st.slider("Training Epochs", min_value=5, max_value=150, value=30, step=5)
            batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1)
            train_ratio = st.slider("Train / Test Split Ratio", min_value=0.5, max_value=0.9, value=0.8, step=0.05)

            st.write("")
            start_train = st.button("🚀 Start Model Training", use_container_width=True)

        with col_status:
            st.markdown("### Pipeline Execution Status")
            
            # Show standard artifact status
            if check_artifacts():
                st.success("Trained model and scaler files exist. You can predict now or retrain to overwrite.")
            else:
                st.warning("No pre-trained model found. Please run training to configure.")

            if start_train:
                progress_bar = st.progress(0.0)
                status_text = st.empty()
                loss_chart_placeholder = st.empty()

                status_text.text("Step 1: Loading Dataset...")
                # 1. Load Data
                loader = DataLoader(DATA_PATH)
                raw_df = loader.load_data()

                # 2. Preprocess Data
                status_text.text("Step 2: Preprocessing and scaling columns...")
                preprocessor = Preprocessor()
                scaled_df = preprocessor.scale_data(raw_df)

                # 3. Sequence Generator
                status_text.text("Step 3: Generating sequences...")
                generator = SequenceGenerator(sequence_length=seq_len)
                X, y = generator.generate_sequences(scaled_df)

                # 4. Train-Test Split
                status_text.text("Step 4: Performing chronological split...")
                splitter = ChronologicalSplitter(train_ratio=train_ratio)
                X_train, X_test, y_train, y_test = splitter.split(X, y)

                # 5. Build Model
                status_text.text("Step 5: Compiling LSTM layers...")
                builder = ModelBuilder(model_type="LSTM", input_shape=(seq_len, X_train.shape[2]))
                builder.model_type = "LSTM"  # Override the model.py lowercase/uppercase bug
                model = builder.build_model()

                # 6. Train model with custom stream callback
                status_text.text("Step 6: Executing training fitting...")
                
                os.makedirs("models", exist_ok=True)
                checkpoint_path = "models/lstm_model.keras"
                
                checkpoint = ModelCheckpoint(
                    filepath=checkpoint_path,
                    monitor="val_loss",
                    save_best_only=True,
                    verbose=0
                )
                early_stopping = EarlyStopping(
                    monitor="val_loss",
                    patience=10,
                    restore_best_weights=True,
                    verbose=0
                )
                
                stream_cb = StreamlitTrainingCallback(
                    epochs=epochs,
                    progress_bar=progress_bar,
                    status_text=status_text,
                    loss_placeholder=loss_chart_placeholder
                )

                model.fit(
                    X_train, y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_data=(X_test, y_test),
                    callbacks=[checkpoint, early_stopping, stream_cb],
                    verbose=0
                )

                model.save(checkpoint_path)
                
                # Update visualizer plots
                vis = Visualizer()
                vis.plot_loss_curve(model.history)

                # Cache cleared so next predictions reload updated model
                st.cache_data.clear()
                
                st.balloons()
                st.success("🎉 Model Training Complete! Saved models/lstm_model.keras")

    # ----------------------------------------------------
    # Page 4: Prediction & Evaluation
    # ----------------------------------------------------
    elif page == "Prediction & Evaluation":
        st.markdown("<h1 class='main-title'>Prediction & Evaluation</h1>", unsafe_allow_html=True)
        st.markdown("<p class='sub-title'>Validate model accuracy against actual test data</p>", unsafe_allow_html=True)

        if not check_artifacts():
            st.error("❌ No trained model or scaler found. Please navigate to the 'Model Training' page and train a model first.")
            return

        # Load resources and generate test predictions
        @st.cache_data
        def run_test_inference(seq_len_val=60):
            # Load and process data
            loader = DataLoader(DATA_PATH)
            raw_df = loader.load_data()

            preprocessor = Preprocessor()
            scaled_df = preprocessor.scale_data(raw_df)

            # Generate sequences
            generator = SequenceGenerator(sequence_length=seq_len_val)
            X, y = generator.generate_sequences(scaled_df)

            # Split (we want test portion)
            splitter = ChronologicalSplitter(train_ratio=0.8)
            _, X_test, _, y_test = splitter.split(X, y)

            # Predict
            predictor = Predictor()
            actual, predicted = predictor.predict(X_test, y_test)
            
            # Collect date index matching test portion
            # The test indices correspond to the last 20% of the sequences
            split_idx = int(len(X) * 0.8)
            test_dates = scaled_df.index[seq_len_val + split_idx:]
            
            return actual, predicted, test_dates

        try:
            # Let's read model layers to find input sequence length dynamically
            # If we fail, default sequence length to 60.
            try:
                predictor = Predictor()
                seq_len_val = predictor.model.input_shape[1]
                if seq_len_val is None:
                    seq_len_val = 60
            except Exception:
                seq_len_val = 60

            actual, predicted, test_dates = run_test_inference(seq_len_val)
        except Exception as e:
            st.error(f"Failed to run predictions: {e}")
            return

        # Calculate metrics
        evaluator = Evaluator()
        metrics = evaluator.evaluate(actual, predicted)

        # Update Visualizer plots to update static outputs
        vis = Visualizer()
        vis.plot_actual_vs_predicted(actual, predicted)

        # Display metric cards side-by-side
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("""
            <div class="card">
                <div class="metric-title">RMSE</div>
                <div class="metric-value">{:.2f}</div>
            </div>
            """.format(metrics["RMSE"]), unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="card">
                <div class="metric-title">MAE</div>
                <div class="metric-value">{:.2f}</div>
            </div>
            """.format(metrics["MAE"]), unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div class="card">
                <div class="metric-title">MAPE</div>
                <div class="metric-value">{:.2f}%</div>
            </div>
            """.format(metrics["MAPE"]), unsafe_allow_html=True)
        with col4:
            st.markdown("""
            <div class="card">
                <div class="metric-title">R² Score</div>
                <div class="metric-value">{:.4f}</div>
            </div>
            """.format(metrics["R2_Score"]), unsafe_allow_html=True)

        # Plots: Actual vs Predicted interactive Plotly line chart
        st.markdown("### Actual vs. Predicted Close Price Chart")
        
        # Ensure length match
        min_len = min(len(test_dates), len(actual), len(predicted))
        plot_dates = test_dates[:min_len]
        plot_actual = actual[:min_len]
        plot_predicted = predicted[:min_len]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=plot_dates, y=plot_actual, mode='lines', name='Actual Close Price', line=dict(color='#10B981', width=2)))
        fig.add_trace(go.Scatter(x=plot_dates, y=plot_predicted, mode='lines', name='Predicted Close Price', line=dict(color='#EF4444', width=2, dash='dash')))
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Stock Closing Price (Yen)",
            template="plotly_white",
            height=500,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        st.plotly_chart(fig, use_container_width=True)

        # Show Table of Sliced Predictions
        st.markdown("### Sliced Forecast vs Actual Predictions Table")
        compare_df = pd.DataFrame({
            "Actual Close": plot_actual,
            "Predicted Close": plot_predicted,
            "Absolute Error": np.abs(plot_actual - plot_predicted),
            "Percentage Error (%)": (np.abs(plot_actual - plot_predicted) / plot_actual) * 100
        }, index=plot_dates)
        
        st.dataframe(compare_df.head(20).style.format("{:.2f}"), use_container_width=True)

if __name__ == "__main__":
    main()
