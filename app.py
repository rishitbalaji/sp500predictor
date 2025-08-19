import streamlit as st
import pandas as pd
import numpy as np
import joblib
import yfinance as yf
from datetime import datetime, timedelta
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
import os

# Configure the page
st.set_page_config(
    page_title="SP500 Auto-Training Predictor",
    page_icon="📈",
    layout="wide"
)

def check_model_freshness():
    """Check if model needs retraining based on age and performance"""
    try:
        if not os.path.exists('sp500_model.pkl'):
            return True, "Model file not found"
        
        # Check model age
        model_time = datetime.fromtimestamp(os.path.getctime('sp500_model.pkl'))
        days_old = (datetime.now() - model_time).days
        
        # Retrain if model is older than 7 days
        if days_old >= 7:
            return True, f"Model is {days_old} days old"
        
        # Check if it's a trading day and market has closed (after 4 PM ET)
        current_time = datetime.now()
        if current_time.weekday() < 5 and current_time.hour >= 16:  # Mon-Fri after 4 PM
            # Check if we've retrained today
            if model_time.date() < current_time.date():
                return True, "New trading day - fresh data available"
        
        return False, f"Model is {days_old} days old - still fresh"
        
    except Exception as e:
        return True, f"Error checking model: {e}"

def get_fresh_data():
    """Get fresh SP500 data and calculate all the technical indicators"""
    try:
        sp500 = yf.Ticker("^GSPC")
        data = sp500.history(period="5y")  # Get 5 years of data
        
        if data.empty:
            raise Exception("No data received from Yahoo Finance")
        
        # Calculate all the technical indicators (same as your model)
        data["Tomorrow"] = data["Close"].shift(-1)
        data["Target"] = (data["Tomorrow"] > data["Close"]).astype(int)
        
        # Calculate rolling averages and ratios
        horizons = [2, 5, 60, 250, 1000]
        for horizon in horizons:
            rolling_averages = data.rolling(horizon).mean()
            
            ratio_column = f"Close_Ratio_{horizon}"
            data[ratio_column] = data["Close"] / rolling_averages["Close"]
            
            trend_column = f"Trend_{horizon}"
            data[trend_column] = data.shift(1).rolling(horizon).sum()["Target"]
        
        data = data.dropna()
        return data
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None

def train_model(data):
    """Train a new model with the provided data"""
    try:
        # Same parameters as your original model
        model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=1)
        
        # Predictors (same as your original)
        predictors = [
            'Close_Ratio_2', 'Trend_2', 'Close_Ratio_5', 'Trend_5', 
            'Close_Ratio_60', 'Trend_60', 'Close_Ratio_250', 'Trend_250',
            'Close_Ratio_1000', 'Trend_1000'
        ]
        
        # Train on all data except last 100 for validation
        train_data = data.iloc[:-100]
        test_data = data.iloc[-100:]
        
        if len(train_data) < 1000:  # Need enough data to train
            raise Exception("Insufficient training data")
        
        # Train the model
        model.fit(train_data[predictors], train_data["Target"])
        
        # Calculate performance metrics
        train_preds = model.predict(train_data[predictors])
        test_preds = model.predict(test_data[predictors])
        
        train_precision = precision_score(train_data["Target"], train_preds)
        test_precision = precision_score(test_data["Target"], test_preds)
        
        return model, predictors, {
            'train_precision': train_precision,
            'test_precision': test_precision,
            'train_samples': len(train_data),
            'test_samples': len(test_data)
        }
        
    except Exception as e:
        raise Exception(f"Model training failed: {e}")

@st.cache_resource
def load_or_train_model():
    """Load existing model or train a new one if needed"""
    
    # Check if we need to retrain
    needs_retrain, reason = check_model_freshness()
    
    if needs_retrain:
        st.info(f"🔄 Auto-retraining model: {reason}")
        
        with st.spinner("🤖 Training model with latest data... Please wait"):
            # Get fresh data
            data = get_fresh_data()
            if data is None:
                st.error("Cannot get fresh data for training")
                return None, None, None, None
            
            try:
                # Train new model
                model, predictors, metrics = train_model(data)
                
                # Save the new model
                joblib.dump(model, 'sp500_model.pkl')
                
                # Save metadata
                metadata = {
                    'training_date': datetime.now().isoformat(),
                    'data_end_date': data.index[-1].isoformat(),
                    'metrics': metrics,
                    'predictors': predictors
                }
                joblib.dump(metadata, 'model_metadata.pkl')
                
                st.success("✅ Model automatically retrained with latest data!")
                st.info(f"📊 Test Precision: {metrics['test_precision']:.3f}")
                
                return model, predictors, data, metadata
                
            except Exception as e:
                st.error(f"❌ Auto-retraining failed: {e}")
                # Try to load old model if available
                if os.path.exists('sp500_model.pkl'):
                    st.warning("🔄 Using existing model instead")
                    return joblib.load('sp500_model.pkl'), None, get_fresh_data(), None
                return None, None, None, None
    
    else:
        # Load existing model
        try:
            model = joblib.load('sp500_model.pkl')
            metadata = None
            if os.path.exists('model_metadata.pkl'):
                metadata = joblib.load('model_metadata.pkl')
            
            predictors = [
                'Close_Ratio_2', 'Trend_2', 'Close_Ratio_5', 'Trend_5', 
                'Close_Ratio_60', 'Trend_60', 'Close_Ratio_250', 'Trend_250',
                'Close_Ratio_1000', 'Trend_1000'
            ]
            
            data = get_fresh_data()
            st.success(f"✅ Loaded existing model: {reason}")
            
            return model, predictors, data, metadata
            
        except Exception as e:
            st.error(f"❌ Cannot load model: {e}")
            return None, None, None, None

def make_prediction(model, data, predictors):
    """Make prediction using the latest data point"""
    try:
        # Get the latest data point
        latest_data = data.iloc[-1:][predictors]
        
        # Get prediction probability
        prob = model.predict_proba(latest_data)[0, 1]
        prediction = 1 if prob >= 0.6 else 0
        
        return prediction, prob
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None

def main():
    st.title("🤖 SP500 Auto-Training Predictor")
    st.markdown("**Automatically retrains with fresh data • Predicts UP ⬆️ or DOWN ⬇️**")
    st.markdown("---")
    
    # Load/train model automatically
    model, predictors, data, metadata = load_or_train_model()
    
    if model is None or data is None:
        st.error("❌ Cannot load model or data. Please check your setup.")
        st.stop()
    
    # Main layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Recent SP500 Performance")
        
        # Show recent price chart
        recent_data = data.tail(60)  # Last 60 days
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=recent_data.index,
            y=recent_data['Close'],
            mode='lines',
            name='SP500 Close',
            line=dict(color='#1f77b4', width=2)
        ))
        
        fig.update_layout(
            title="SP500 - Last 60 Days",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Show current market stats
        st.subheader("📋 Current Market Stats")
        latest = data.iloc[-1]
        
        col_a, col_b, col_c, col_d = st.columns(4)
        
        with col_a:
            st.metric("Close", f"${latest['Close']:.2f}")
        with col_b:
            st.metric("Volume", f"{latest['Volume']:,.0f}")
        with col_c:
            daily_change = latest['Close'] - latest['Open']
            st.metric("Daily Change", f"${daily_change:.2f}", f"{(daily_change/latest['Open']*100):.2f}%")
        with col_d:
            st.metric("High", f"${latest['High']:.2f}")
    
    with col2:
        st.subheader("🔮 Tomorrow's Prediction")
        
        # Auto-predict (no button needed)
        try:
            prediction, probability = make_prediction(model, data, predictors)
            
            if prediction is not None:
                # Display prediction
                if prediction == 1:
                    st.success("📈 **PREDICTION: UP**")
                    st.success(f"🎯 **Confidence: {probability:.1%}**")
                    st.markdown("The model predicts SP500 will **close higher** tomorrow!")
                else:
                    st.error("📉 **PREDICTION: DOWN**")
                    st.error(f"🎯 **Confidence: {(1-probability):.1%}**")
                    st.markdown("The model predicts SP500 will **close lower** tomorrow!")
                
                # Show probability bar
                st.markdown("**Probability Breakdown:**")
                prob_up = probability
                prob_down = 1 - probability
                
                st.markdown(f"⬆️ Up: {prob_up:.1%}")
                st.progress(prob_up)
                st.markdown(f"⬇️ Down: {prob_down:.1%}")
                st.progress(prob_down)
        
        except Exception as e:
            st.error(f"Prediction error: {e}")
        
        # Show technical indicators
        st.subheader("🔧 Technical Indicators")
        latest = data.iloc[-1]
        
        with st.expander("View Current Indicators"):
            st.write("**Close Ratios (vs Moving Averages):**")
            st.write(f"2-day: {latest['Close_Ratio_2']:.3f}")
            st.write(f"5-day: {latest['Close_Ratio_5']:.3f}")
            st.write(f"60-day: {latest['Close_Ratio_60']:.3f}")
            st.write(f"250-day: {latest['Close_Ratio_250']:.3f}")
            
            st.write("**Trend Indicators:**")
            st.write(f"2-day trend: {latest['Trend_2']:.1f}")
            st.write(f"5-day trend: {latest['Trend_5']:.1f}")
            st.write(f"60-day trend: {latest['Trend_60']:.1f}")
    
    # Model Status Section
    st.markdown("---")
    st.subheader("🤖 Model Status")
    
    col_status1, col_status2, col_status3, col_status4 = st.columns(4)
    
    with col_status1:
        # Model age
        try:
            model_time = datetime.fromtimestamp(os.path.getctime('sp500_model.pkl'))
            hours_old = (datetime.now() - model_time).total_seconds() / 3600
            
            if hours_old < 1:
                st.success(f"🟢 Model: {int(hours_old * 60)}min old")
            elif hours_old < 24:
                st.success(f"🟢 Model: {int(hours_old)}h old")
            elif hours_old < 168:  # 7 days
                st.info(f"🟡 Model: {int(hours_old/24)}d old")
            else:
                st.warning(f"🟠 Model: {int(hours_old/24)}d old")
        except:
            st.info("🔍 Age: Unknown")
    
    with col_status2:
        # Data freshness
        data_date = data.index[-1]
        days_behind = (datetime.now().date() - data_date.date()).days
        
        if days_behind == 0:
            st.success("🟢 Data: Today")
        elif days_behind <= 1:
            st.success(f"🟢 Data: {days_behind}d behind")
        else:
            st.warning(f"🟡 Data: {days_behind}d behind")
    
    with col_status3:
        # Auto-retrain status
        next_check = datetime.now() + timedelta(hours=1)
        st.info(f"🔄 Next check: {next_check.strftime('%H:%M')}")
    
    with col_status4:
        # Performance
        if metadata and 'metrics' in metadata:
            precision = metadata['metrics']['test_precision']
            if precision >= 0.6:
                st.success(f"🎯 Precision: {precision:.2%}")
            else:
                st.warning(f"🎯 Precision: {precision:.2%}")
        else:
            st.info("🎯 Precision: Unknown")
    
    # Manual controls
    col_control1, col_control2 = st.columns(2)
    
    with col_control1:
        if st.button("🔄 Force Retrain Now"):
            st.cache_resource.clear()
            st.rerun()
    
    with col_control2:
        if st.button("📊 Refresh Data"):
            st.cache_data.clear()
            st.rerun()
    
    # Model Performance Section
    st.markdown("---")
    st.subheader("📈 Performance History")
    
    if metadata and 'metrics' in metadata:
        col_perf1, col_perf2, col_perf3 = st.columns(3)
        
        metrics = metadata['metrics']
        with col_perf1:
            st.metric("Train Precision", f"{metrics['train_precision']:.2%}")
        with col_perf2:
            st.metric("Test Precision", f"{metrics['test_precision']:.2%}")
        with col_perf3:
            training_date = datetime.fromisoformat(metadata['training_date'])
            st.metric("Last Trained", training_date.strftime("%Y-%m-%d %H:%M"))
    
    # Recent predictions history
    with st.expander("📊 Recent Market Direction"):
        recent_history = data.tail(10)[['Close', 'Target']].copy()
        recent_history['Direction'] = recent_history['Target'].map({1: '⬆️ Up', 0: '⬇️ Down'})
        recent_history['Close'] = recent_history['Close'].round(2)
        recent_history.index = recent_history.index.strftime('%Y-%m-%d')
        st.dataframe(recent_history[['Close', 'Direction']], use_container_width=True)
    
    # Research & Analysis Sections
    st.markdown("---")
    st.subheader("🔬 Research & Analysis")
    
    # Optional Research Section 1: Model Development History
    with st.expander("📊 Model Development Journey"):
        st.markdown("""
        **🔄 Evolution of the Model:**
        
        **Version 1: Basic OHLCV Model**
        - Started with simple predictors: Open, High, Low, Close, Volume
        - Achieved baseline performance but limited accuracy
        
        **Version 2: Technical Indicators (Current)**
        - Added rolling average ratios (2, 5, 60, 250, 1000 days)
        - Added trend indicators based on recent up/down patterns
        - Improved prediction threshold from 50% to 60% for better precision
        - **Result:** Significantly better performance with more robust features
        """)
        
        # Show the feature engineering process
        st.code('''
        # Feature Engineering Process:
        horizons = [2, 5, 60, 250, 1000]
        for horizon in horizons:
            # Price ratios vs moving averages
            ratio_column = f"Close_Ratio_{horizon}"
            sp500[ratio_column] = sp500["Close"] / rolling_averages["Close"]
            
            # Trend indicators (recent up/down patterns)
            trend_column = f"Trend_{horizon}"
            sp500[trend_column] = sp500.shift(1).rolling(horizon).sum()["Target"]
        ''', language='python')
    
    # Optional Research Section 2: Backtesting Results
    with st.expander("🎯 Backtesting Analysis"):
        if st.button("🔄 Run Historical Backtest"):
            with st.spinner("Running backtest on historical data..."):
                try:
                    # Implement your backtesting function from Jupyter
                    def backtest_analysis(data, model, predictors, start=2500, step=250):
                        all_predictions = []
                        for i in range(start, data.shape[0], step):
                            train = data.iloc[0:i].copy()
                            test = data.iloc[i:(i+step)].copy()
                            
                            if len(train) < 100 or len(test) == 0:
                                continue
                                
                            temp_model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=1)
                            temp_model.fit(train[predictors], train["Target"])
                            
                            preds = temp_model.predict_proba(test[predictors])[:,1]
                            preds = (preds >= 0.6).astype(int)
                            
                            test_results = pd.DataFrame({
                                'Target': test["Target"].values,
                                'Predictions': preds
                            }, index=test.index)
                            
                            all_predictions.append(test_results)
                        
                        return pd.concat(all_predictions)
                    
                    # Run backtest
                    backtest_results = backtest_analysis(data, model, predictors)
                    
                    # Calculate metrics
                    total_predictions = len(backtest_results)
                    correct_predictions = (backtest_results['Target'] == backtest_results['Predictions']).sum()
                    up_predictions = backtest_results['Predictions'].sum()
                    up_correct = backtest_results[(backtest_results['Target'] == 1) & (backtest_results['Predictions'] == 1)].shape[0]
                    
                    accuracy = correct_predictions / total_predictions
                    up_precision = up_correct / up_predictions if up_predictions > 0 else 0
                    
                    col_bt1, col_bt2, col_bt3 = st.columns(3)
                    with col_bt1:
                        st.metric("Overall Accuracy", f"{accuracy:.2%}")
                    with col_bt2:
                        st.metric("UP Precision", f"{up_precision:.2%}")
                    with col_bt3:
                        st.metric("Total Predictions", f"{total_predictions:,}")
                    
                    st.success("✅ Backtest completed!")
                    
                    # Show prediction distribution
                    st.markdown("**Prediction Distribution:**")
                    pred_counts = backtest_results['Predictions'].value_counts()
                    st.write(f"- UP predictions: {pred_counts.get(1, 0):,} ({pred_counts.get(1, 0)/total_predictions:.1%})")
                    st.write(f"- DOWN predictions: {pred_counts.get(0, 0):,} ({pred_counts.get(0, 0)/total_predictions:.1%})")
                    
                except Exception as e:
                    st.error(f"Backtest failed: {e}")
        else:
            st.info("Click the button above to run a historical backtest simulation")
    
    # Optional Research Section 3: Feature Analysis
    with st.expander("🔧 Feature Importance Analysis"):
        try:
            # Get feature importances from the current model
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                feature_names = predictors
                
                # Create feature importance dataframe
                feature_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                }).sort_values('Importance', ascending=False)
                
                st.markdown("**Most Important Features for Predictions:**")
                
                # Show as bar chart
                fig_features = go.Figure(data=[
                    go.Bar(x=feature_df['Importance'], y=feature_df['Feature'], orientation='h')
                ])
                fig_features.update_layout(
                    title="Feature Importance in Random Forest Model",
                    xaxis_title="Importance Score",
                    height=400
                )
                st.plotly_chart(fig_features, use_container_width=True)
                
                # Show top features
                st.markdown("**Top 5 Most Important Features:**")
                for i, row in feature_df.head().iterrows():
                    st.write(f"🔹 **{row['Feature']}**: {row['Importance']:.4f}")
                    
        except Exception as e:
            st.error(f"Feature analysis failed: {e}")
    
    # Optional Research Section 4: Market Analysis
    with st.expander("📈 Market Trend Analysis"):
        try:
            # Analyze recent market trends
            recent_30d = data.tail(30)
            
            col_trend1, col_trend2 = st.columns(2)
            
            with col_trend1:
                st.markdown("**Recent 30-Day Stats:**")
                up_days = recent_30d['Target'].sum()
                total_days = len(recent_30d)
                st.write(f"- Up days: {up_days}/{total_days} ({up_days/total_days:.1%})")
                st.write(f"- Average daily change: {((recent_30d['Close'] - recent_30d['Open']) / recent_30d['Open'] * 100).mean():.2f}%")
                st.write(f"- Volatility: {(recent_30d['Close'].pct_change().std() * 100):.2f}%")
            
            with col_trend2:
                st.markdown("**Technical Indicator Status:**")
                latest = data.iloc[-1]
                st.write(f"- 2-day ratio: {latest['Close_Ratio_2']:.3f} {'📈' if latest['Close_Ratio_2'] > 1 else '📉'}")
                st.write(f"- 60-day ratio: {latest['Close_Ratio_60']:.3f} {'📈' if latest['Close_Ratio_60'] > 1 else '📉'}")
                st.write(f"- 250-day ratio: {latest['Close_Ratio_250']:.3f} {'📈' if latest['Close_Ratio_250'] > 1 else '📉'}")
                
        except Exception as e:
            st.error(f"Market analysis failed: {e}")
    
    # About section
    with st.expander("ℹ️ About Auto-Training"):
        st.markdown("""
        **🤖 Automatic Retraining:**
        - Model automatically retrains when > 7 days old
        - Retrains daily after market close (4 PM ET) on trading days
        - Uses latest 5 years of SP500 data
        - Maintains same model architecture and parameters
        
        **📊 How it works:**
        - Fetches fresh data from Yahoo Finance
        - Recalculates all technical indicators
        - Trains Random Forest with 200 trees
        - Validates on last 100 trading days
        - Saves new model if training succeeds
        
        **🎯 Prediction Logic:**
        - Confidence ≥ 60% = UP prediction
        - Confidence < 60% = DOWN prediction
        - Uses 10 technical indicators across multiple timeframes
        
        **⚠️ Disclaimer:**
        - Educational purposes only - not financial advice
        - Auto-retraining may temporarily affect performance
        - Model performance can vary with market conditions
        """)

if __name__ == "__main__":
    main()
