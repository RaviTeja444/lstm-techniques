#!/usr/bin/env python3
"""
LSTM Model Compression Benchmark for Retail Demand Forecasting
Version 4: Fixed pruning with per-layer thresholds and bias protection

Changes from v3:
- Per-layer pruning thresholds (not global)
- Skip pruning biases (only prune kernel weights)
- Lower learning rate for fine-tuning
- More gradual sparsity levels to test

Author: Ravi Teja Pagidoju
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

if 'TF_USE_LEGACY_KERAS' in os.environ:
    del os.environ['TF_USE_LEGACY_KERAS']

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    'n_stores': 5,
    'n_items': 10,
    'seq_length': 14,
    'epochs': 100,
    'patience': 10,
    'batch_size': 64,
    'n_runs': 3,
    'random_seed': 42,
}

# ============================================================
# UTILITY FUNCTIONS (same as v3)
# ============================================================
def check_dependencies():
    missing = []
    try:
        import tensorflow as tf
        print(f"[OK] TensorFlow {tf.__version__}")
    except ImportError:
        missing.append("tensorflow")
        return False
    try:
        import sklearn
        print(f"[OK] scikit-learn {sklearn.__version__}")
    except ImportError:
        missing.append("scikit-learn")
    if missing:
        print(f"\n[ERROR] Missing: {', '.join(missing)}")
        sys.exit(1)
    return True


def load_retail_data(filepath='train.csv'):
    print(f"\n{'='*60}")
    print("LOADING RETAIL DATA")
    print(f"{'='*60}")
    
    if not os.path.exists(filepath):
        print(f"\n[ERROR] File not found: {filepath}")
        print("Download from: https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data")
        sys.exit(1)
    
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    
    print(f"Full dataset: {len(df):,} rows")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    
    n_stores, n_items = CONFIG['n_stores'], CONFIG['n_items']
    stores = sorted(df['store'].unique())[:n_stores]
    items = sorted(df['item'].unique())[:n_items]
    df_sample = df[(df['store'].isin(stores)) & (df['item'].isin(items))].copy()
    
    print(f"Sampling: {n_stores} stores x {n_items} items")
    print(f"Sample size: {len(df_sample):,} rows")
    
    return df_sample


def prepare_sequences(df):
    from sklearn.preprocessing import MinMaxScaler
    
    seq_length = CONFIG['seq_length']
    all_X, all_y = [], []
    
    combinations = df.groupby(['store', 'item']).size().reset_index()[['store', 'item']]
    
    scaler = MinMaxScaler()
    scaler.fit(df['sales'].values.reshape(-1, 1))
    
    for _, row in combinations.iterrows():
        store, item = row['store'], row['item']
        ts = df[(df['store'] == store) & (df['item'] == item)].sort_values('date')['sales'].values.reshape(-1, 1)
        ts_scaled = scaler.transform(ts)
        
        for i in range(len(ts_scaled) - seq_length):
            all_X.append(ts_scaled[i:i+seq_length])
            all_y.append(ts_scaled[i+seq_length])
    
    X, y = np.array(all_X), np.array(all_y)
    
    np.random.seed(CONFIG['random_seed'])
    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]
    
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    print(f"\nTraining samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")
    
    return X_train, X_test, y_train, y_test, scaler


def build_lstm(units, seq_length):
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    
    model = Sequential([
        LSTM(units, activation='tanh', input_shape=(seq_length, 1)),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def get_model_size_kb(model):
    total_params = model.count_params()
    return (total_params * 4) / 1024, total_params


def calculate_mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true).flatten(), np.array(y_pred).flatten()
    mask = y_true > 1
    if mask.sum() == 0:
        return 0.0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def measure_inference_time(model, X_test, n_samples=100):
    _ = model.predict(X_test[:10], verbose=0)
    times = []
    samples = min(n_samples, len(X_test))
    for _ in range(5):
        start = time.time()
        _ = model.predict(X_test[:samples], verbose=0)
        elapsed = (time.time() - start) * 1000 / samples
        times.append(elapsed)
    return np.mean(times), np.std(times)


def train_model(model, X_train, y_train, verbose=0):
    from tensorflow.keras.callbacks import EarlyStopping
    
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=CONFIG['patience'],
        restore_best_weights=True, 
        verbose=0
    )
    
    start_time = time.time()
    history = model.fit(
        X_train, y_train,
        epochs=CONFIG['epochs'],
        batch_size=CONFIG['batch_size'],
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=verbose
    )
    train_time = time.time() - start_time
    epochs_run = len(history.history['loss'])
    
    return train_time, epochs_run, history

# ============================================================
# BENCHMARK 1: ARCHITECTURE SIZING (same as v3)
# ============================================================
def benchmark_architecture_sizing(X_train, X_test, y_train, y_test, scaler):
    import tensorflow as tf
    
    print(f"\n{'='*60}")
    print("BENCHMARK 1: ARCHITECTURE SIZING")
    print(f"{'='*60}")
    
    hidden_units = [64, 32, 16]
    results = []
    seq_length = CONFIG['seq_length']
    n_runs = CONFIG['n_runs']
    
    for units in hidden_units:
        name = f"LSTM-{units}"
        print(f"\n--- {name} ({n_runs} runs) ---")
        
        run_mapes, run_times, run_inf_times, run_epochs = [], [], [], []
        
        for run in range(n_runs):
            tf.keras.backend.clear_session()
            np.random.seed(CONFIG['random_seed'] + run)
            tf.random.set_seed(CONFIG['random_seed'] + run)
            
            model = build_lstm(units, seq_length)
            train_time, epochs, _ = train_model(model, X_train, y_train)
            
            y_pred = model.predict(X_test, verbose=0)
            y_test_inv = scaler.inverse_transform(y_test)
            y_pred_inv = scaler.inverse_transform(y_pred)
            mape = calculate_mape(y_test_inv, y_pred_inv)
            
            inf_mean, _ = measure_inference_time(model, X_test)
            
            run_mapes.append(mape)
            run_times.append(train_time)
            run_inf_times.append(inf_mean)
            run_epochs.append(epochs)
            
            print(f"  Run {run+1}: MAPE={mape:.2f}%, epochs={epochs}")
            
            if run == 0:
                size_kb, params = get_model_size_kb(model)
        
        avg_mape, std_mape = np.mean(run_mapes), np.std(run_mapes)
        print(f"Summary: MAPE={avg_mape:.2f}% (±{std_mape:.2f}%)")
        
        results.append({
            'method': 'Architecture',
            'model': name,
            'params': params,
            'size_kb': round(size_kb, 2),
            'train_time_s': round(np.mean(run_times), 1),
            'epochs': round(np.mean(run_epochs), 0),
            'inference_ms': round(np.mean(run_inf_times), 3),
            'mape': round(avg_mape, 2),
            'mape_std': round(std_mape, 2)
        })
    
    return results

# ============================================================
# BENCHMARK 2: IMPROVED MAGNITUDE PRUNING
# ============================================================
def benchmark_pruning(X_train, X_test, y_train, y_test, scaler):
    """
    IMPROVED Magnitude-based pruning:
    1. Per-layer thresholds (not global)
    2. Only prune kernel weights (skip biases)
    3. Lower learning rate for fine-tuning
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, Callback
    from tensorflow.keras.optimizers import Adam
    
    print(f"\n{'='*60}")
    print("BENCHMARK 2: MAGNITUDE PRUNING (Improved)")
    print("Per-layer thresholds, skip biases, low LR fine-tuning")
    print(f"{'='*60}")
    
    # Test more gradual sparsity levels
    sparsity_levels = [0.3, 0.5, 0.7]
    results = []
    seq_length = CONFIG['seq_length']
    n_runs = CONFIG['n_runs']
    
    class MaintainSparsity(Callback):
        """Keep pruned weights at zero during fine-tuning."""
        def __init__(self, masks):
            super().__init__()
            self.masks = masks
        
        def on_batch_end(self, batch, logs=None):
            for layer, layer_masks in zip(self.model.layers, self.masks):
                if layer_masks is not None:
                    weights = layer.get_weights()
                    masked_weights = []
                    for i, w in enumerate(weights):
                        if i < len(layer_masks) and layer_masks[i] is not None:
                            masked_weights.append(w * layer_masks[i])
                        else:
                            masked_weights.append(w)
                    layer.set_weights(masked_weights)
    
    for target_sparsity in sparsity_levels:
        name = f"Pruned-{int(target_sparsity*100)}%"
        print(f"\n--- {name} ({n_runs} runs) ---")
        
        run_mapes, run_times, run_inf_times, run_sparsities = [], [], [], []
        
        for run in range(n_runs):
            tf.keras.backend.clear_session()
            np.random.seed(CONFIG['random_seed'] + run)
            tf.random.set_seed(CONFIG['random_seed'] + run)
            
            # Step 1: Train base model
            model = build_lstm(32, seq_length)
            train_time1, _, _ = train_model(model, X_train, y_train)
            
            # Step 2: Apply PER-LAYER magnitude pruning (skip biases)
            masks = []
            total_weights = 0
            pruned_weights_count = 0
            
            for layer in model.layers:
                weights = layer.get_weights()
                layer_masks = []
                new_weights = []
                
                for i, w in enumerate(weights):
                    # Check if this is a bias (1D) or kernel (2D+)
                    is_bias = (w.ndim == 1)
                    
                    if is_bias:
                        # DON'T prune biases - keep them intact
                        layer_masks.append(None)  # No mask for biases
                        new_weights.append(w)
                    else:
                        # Prune kernel weights using PER-TENSOR threshold
                        w_abs = np.abs(w)
                        threshold = np.percentile(w_abs, target_sparsity * 100)
                        mask = (w_abs >= threshold).astype(np.float32)
                        
                        layer_masks.append(mask)
                        new_weights.append(w * mask)
                        
                        total_weights += w.size
                        pruned_weights_count += np.sum(mask == 0)
                
                masks.append(layer_masks if any(m is not None for m in layer_masks) else None)
                if new_weights:
                    layer.set_weights(new_weights)
            
            actual_sparsity_before_ft = pruned_weights_count / total_weights if total_weights > 0 else 0
            
            # Step 3: Fine-tune with LOWER learning rate
            model.compile(
                optimizer=Adam(learning_rate=0.0001),  # 10x lower than default
                loss='mse', 
                metrics=['mae']
            )
            
            early_stop = EarlyStopping(
                monitor='val_loss', patience=10,
                restore_best_weights=True, verbose=0
            )
            sparsity_callback = MaintainSparsity(masks)
            
            start_ft = time.time()
            model.fit(
                X_train, y_train,
                epochs=50,  # More epochs with lower LR
                batch_size=CONFIG['batch_size'],
                validation_split=0.2,
                callbacks=[early_stop, sparsity_callback],
                verbose=0
            )
            train_time2 = time.time() - start_ft
            
            # Apply masks one final time
            for layer, layer_masks in zip(model.layers, masks):
                if layer_masks is not None:
                    weights = layer.get_weights()
                    final_weights = []
                    for i, w in enumerate(weights):
                        if i < len(layer_masks) and layer_masks[i] is not None:
                            final_weights.append(w * layer_masks[i])
                        else:
                            final_weights.append(w)
                    layer.set_weights(final_weights)
            
            # Calculate final sparsity (kernel weights only)
            final_total = 0
            final_zeros = 0
            for layer in model.layers:
                weights = layer.get_weights()
                for i, w in enumerate(weights):
                    if w.ndim > 1:  # Only count kernels
                        final_total += w.size
                        final_zeros += np.sum(w == 0)
            
            actual_sparsity = final_zeros / final_total if final_total > 0 else 0
            
            # Evaluate
            y_pred = model.predict(X_test, verbose=0)
            y_test_inv = scaler.inverse_transform(y_test)
            y_pred_inv = scaler.inverse_transform(y_pred)
            mape = calculate_mape(y_test_inv, y_pred_inv)
            
            inf_mean, _ = measure_inference_time(model, X_test)
            
            run_mapes.append(mape)
            run_times.append(train_time1 + train_time2)
            run_inf_times.append(inf_mean)
            run_sparsities.append(actual_sparsity)
            
            print(f"  Run {run+1}: MAPE={mape:.2f}%, sparsity={actual_sparsity*100:.1f}%")
            
            if run == 0:
                size_kb, params = get_model_size_kb(model)
        
        avg_mape, std_mape = np.mean(run_mapes), np.std(run_mapes)
        avg_sparsity = np.mean(run_sparsities)
        effective_size = size_kb * (1 - avg_sparsity)
        
        print(f"Summary: MAPE={avg_mape:.2f}% (±{std_mape:.2f}%), Sparsity={avg_sparsity*100:.1f}%")
        
        results.append({
            'method': 'Pruning',
            'model': name,
            'params': params,
            'size_kb': round(effective_size, 2),
            'train_time_s': round(np.mean(run_times), 1),
            'inference_ms': round(np.mean(run_inf_times), 3),
            'mape': round(avg_mape, 2),
            'mape_std': round(std_mape, 2),
            'sparsity': round(avg_sparsity * 100, 1)
        })
    
    return results

# ============================================================
# BENCHMARK 3: QUANTIZATION (same as v3)
# ============================================================
def benchmark_quantization(X_train, X_test, y_train, y_test, scaler):
    import tensorflow as tf
    
    print(f"\n{'='*60}")
    print("BENCHMARK 3: QUANTIZATION (Simulated INT8)")
    print(f"{'='*60}")
    
    results = []
    seq_length = CONFIG['seq_length']
    n_runs = CONFIG['n_runs']
    
    print(f"\n--- INT8-Quantized ({n_runs} runs) ---")
    
    run_mapes_fp32, run_mapes_int8, run_times, run_inf_times = [], [], [], []
    
    for run in range(n_runs):
        tf.keras.backend.clear_session()
        np.random.seed(CONFIG['random_seed'] + run)
        tf.random.set_seed(CONFIG['random_seed'] + run)
        
        model = build_lstm(32, seq_length)
        train_time, _, _ = train_model(model, X_train, y_train)
        
        # FP32 baseline
        y_pred_fp32 = model.predict(X_test, verbose=0)
        y_test_inv = scaler.inverse_transform(y_test)
        y_pred_fp32_inv = scaler.inverse_transform(y_pred_fp32)
        mape_fp32 = calculate_mape(y_test_inv, y_pred_fp32_inv)
        
        # Simulate INT8
        for layer in model.layers:
            weights = layer.get_weights()
            quantized = []
            for w in weights:
                w_min, w_max = w.min(), w.max()
                if w_max - w_min > 1e-10:
                    scale = (w_max - w_min) / 255.0
                    zero_point = np.round(-w_min / scale)
                    w_int8 = np.round(w / scale + zero_point).clip(0, 255)
                    w_quant = (w_int8 - zero_point) * scale
                else:
                    w_quant = w
                quantized.append(w_quant.astype(np.float32))
            if quantized:
                layer.set_weights(quantized)
        
        y_pred_int8 = model.predict(X_test, verbose=0)
        y_pred_int8_inv = scaler.inverse_transform(y_pred_int8)
        mape_int8 = calculate_mape(y_test_inv, y_pred_int8_inv)
        
        inf_mean, _ = measure_inference_time(model, X_test)
        
        run_mapes_fp32.append(mape_fp32)
        run_mapes_int8.append(mape_int8)
        run_times.append(train_time)
        run_inf_times.append(inf_mean)
        
        print(f"  Run {run+1}: FP32={mape_fp32:.2f}%, INT8={mape_int8:.2f}%")
        
        if run == 0:
            size_kb, params = get_model_size_kb(model)
    
    avg_fp32, avg_int8 = np.mean(run_mapes_fp32), np.mean(run_mapes_int8)
    std_int8 = np.std(run_mapes_int8)
    
    print(f"Summary: INT8 MAPE={avg_int8:.2f}% (±{std_int8:.2f}%)")
    
    results.append({
        'method': 'Quantization',
        'model': 'INT8',
        'params': params,
        'size_kb': round(size_kb / 4, 2),
        'train_time_s': round(np.mean(run_times), 1),
        'inference_ms': round(np.mean(run_inf_times), 3),
        'mape': round(avg_int8, 2),
        'mape_std': round(std_int8, 2),
        'note': f'FP32 baseline: {avg_fp32:.2f}%'
    })
    
    return results

# ============================================================
# SUMMARY
# ============================================================
def generate_summary(all_results):
    print(f"\n{'='*60}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*60}")
    
    df = pd.DataFrame(all_results)
    
    cols = ['method', 'model', 'size_kb', 'mape', 'mape_std', 'sparsity']
    available = [c for c in cols if c in df.columns]
    print("\n" + df[available].to_string(index=False))
    
    output_file = 'compression_benchmark_results.csv'
    df.to_csv(output_file, index=False)
    print(f"\n[SAVED] {output_file}")
    
    print(f"\n{'='*60}")
    print("KEY FINDINGS")
    print(f"{'='*60}")
    
    best_acc = df.loc[df['mape'].idxmin()]
    print(f"\nBest Accuracy: {best_acc['model']} - MAPE: {best_acc['mape']}%, Size: {best_acc['size_kb']}KB")
    
    smallest = df.loc[df['size_kb'].idxmin()]
    print(f"Smallest: {smallest['model']} - Size: {smallest['size_kb']}KB, MAPE: {smallest['mape']}%")
    
    baseline = df[df['model'] == 'LSTM-64'].iloc[0]
    print(f"\nCompression vs LSTM-64 ({baseline['size_kb']}KB, {baseline['mape']}% MAPE):")
    for _, row in df.iterrows():
        if row['model'] != 'LSTM-64':
            ratio = baseline['size_kb'] / row['size_kb']
            mape_diff = row['mape'] - baseline['mape']
            print(f"  {row['model']:12s}: {ratio:5.1f}x smaller, {mape_diff:+.2f}% MAPE")
    
    return df

# ============================================================
# MAIN
# ============================================================
def main():
    print("="*60)
    print("LSTM COMPRESSION BENCHMARK v4 (Improved Pruning)")
    print("="*60)
    print(f"""
Improvements in v4:
  - Per-layer pruning thresholds (not global)
  - Skip pruning bias weights
  - Lower learning rate (0.0001) for fine-tuning
  - Added 30% sparsity level

Estimated runtime: 20-40 minutes
{"="*60}
""")
    
    response = input("Press Enter to start (or 'q' to quit): ")
    if response.lower() == 'q':
        sys.exit(0)
    
    start_total = time.time()
    
    print("\n--- Checking Dependencies ---")
    check_dependencies()
    
    df = load_retail_data()
    X_train, X_test, y_train, y_test, scaler = prepare_sequences(df)
    
    all_results = []
    
    results = benchmark_architecture_sizing(X_train, X_test, y_train, y_test, scaler)
    all_results.extend(results)
    
    results = benchmark_pruning(X_train, X_test, y_train, y_test, scaler)
    all_results.extend(results)
    
    results = benchmark_quantization(X_train, X_test, y_train, y_test, scaler)
    all_results.extend(results)
    
    generate_summary(all_results)
    
    print(f"\n{'='*60}")
    print(f"COMPLETE - Total time: {(time.time() - start_total)/60:.1f} minutes")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()