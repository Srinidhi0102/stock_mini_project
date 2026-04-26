# api_server.py — Flask API server for stock prediction frontend
# Serves index.html and provides API endpoints for model predictions

import os
import json
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, jsonify, request
from flask_cors import CORS
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.predict import MCPredictor
from config import ALL_TICKERS

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# Initialize predictors for each ticker
predictors = {}
try:
    for ticker in ALL_TICKERS:
        clean_ticker = ticker.replace('.NS', '_NS')
        try:
            predictors[ticker] = MCPredictor(ticker=clean_ticker)
            print(f"[OK] Loaded predictor for {ticker}")
        except Exception as e:
            print(f"[ERR] Failed to load predictor for {ticker}: {e}")
except Exception as e:
    print(f"Warning: Could not initialize predictors: {e}")

# Stock metadata cache
STOCK_META = {
    'AAPL': {'name': 'Apple Inc.', 'sector': 'Technology', 'exchange': 'NASDAQ'},
    'MSFT': {'name': 'Microsoft Corp.', 'sector': 'Technology', 'exchange': 'NASDAQ'},
    'GOOGL': {'name': 'Alphabet Inc.', 'sector': 'Technology', 'exchange': 'NASDAQ'},
    'RELIANCE.NS': {'name': 'Reliance Industries', 'sector': 'Energy', 'exchange': 'NSE'},
    'TCS.NS': {'name': 'Tata Consultancy Services', 'sector': 'IT Services', 'exchange': 'NSE'},
    'INFY.NS': {'name': 'Infosys Ltd.', 'sector': 'IT Services', 'exchange': 'NSE'},
}

# ──────────────────────────────────────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────────────────────────────────────

@app.route('/')
def serve_index():
    """Serve the main index.html file"""
    with open('index.html', 'r', encoding='utf-8') as f:
        return f.read()

@app.route('/api/tickers')
def get_tickers():
    """Return list of available tickers"""
    return jsonify({
        'tickers': ALL_TICKERS,
        'metadata': STOCK_META
    })

@app.route('/api/predict/<ticker>', methods=['POST'])
def predict_ticker(ticker):
    """
    Predict next day stock price for given ticker.
    Expects: {'lookback': 60}  (optional, default 60)
    """
    try:
        if ticker not in predictors:
            return jsonify({'error': f'Predictor not available for {ticker}'}), 400
        
        data = request.get_json() or {}
        lookback = data.get('lookback', 60)
        
        # Load historical data
        processed_dir = 'data/processed'
        dataset_file = f"{processed_dir}/{ticker.replace('.NS', '_NS')}_dataset.csv"
        
        if not os.path.exists(dataset_file):
            return jsonify({'error': f'Dataset not found for {ticker}'}), 404
        
        df = pd.read_csv(dataset_file)
        X = df.drop(['close', 'target'], axis=1, errors='ignore').values[-lookback:]
        
        if X.shape[0] < lookback:
            return jsonify({'error': f'Insufficient data for {ticker}'}), 400
        
        # Get prediction with uncertainty quantification
        predictor = predictors[ticker]
        result = predictor.predict(X)
        
        return jsonify({
            'ticker': ticker,
            'prediction': {
                'mean': float(result['mean']),
                'std': float(result['std']),
                'lower_95': float(result['lower_95']),
                'upper_95': float(result['upper_95']),
            },
            'confidence': 'High' if result['std'] < 5 else 'Medium' if result['std'] < 10 else 'Low'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/historical/<ticker>')
def get_historical(ticker):
    """Return historical price data for ticker"""
    try:
        processed_dir = 'data/processed'
        dataset_file = f"{processed_dir}/{ticker.replace('.NS', '_NS')}_dataset.csv"
        
        if not os.path.exists(dataset_file):
            return jsonify({'error': f'Dataset not found for {ticker}'}), 404
        
        df = pd.read_csv(dataset_file)
        
        # Return last 100 rows for charting
        df_tail = df.tail(100)
        
        return jsonify({
            'ticker': ticker,
            'data': df_tail.to_dict('records') if 'close' in df.columns else []
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model-info')
def get_model_info():
    """Return information about the trained model"""
    return jsonify({
        'model': 'LSTM + Attention',
        'tickers': list(predictors.keys()),
        'mc_samples': 100,
        'num_features': 'See model/dataset.py',
        'data_range': '2015-2024',
        'status': f'{len(predictors)} predictors loaded'
    })

# ──────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "="*60)
    print("       Stock Predictor API Server")
    print("="*60)
    print(f"[OK] Serving on http://localhost:5000")
    print(f"[OK] Open http://localhost:5000 in your browser")
    print(f"[OK] {len(predictors)} predictors loaded")
    print("="*60 + "\n")
    
    app.run(debug=True, host='localhost', port=5000, use_reloader=False)
