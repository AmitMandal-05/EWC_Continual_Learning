import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

class GlucoBenchDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self): 
        return len(self.X)
    
    def __getitem__(self, idx): 
        return self.X[idx], self.y[idx]

def get_task_features(task_id):
    t1 = ['heart_rate', 'skin_temp', 'gsr', 'sleep_stage', 'stress_level']
    t2 = t1 + ['carbs', 'meal_type', 'exercise_steps', 'exercise_intensity']
    t3 = t2 + ['insulin_bolus', 'insulin_basal', 'medication_other']
    t4 = t3 + ['glucose_lag1', 'glucose_lag3', 'glucose_lag6', 'rolling_mean']
    mapping = {1: t1, 2: t2, 3: t3, 4: t4}
    return mapping[task_id]

def process_and_get_loaders(csv_path, task_id, batch_size=32, max_features=16):
    print(f"Loading data for Task {task_id}...")
    df = pd.read_csv(csv_path)

    if 'user_id' in df.columns:
        df = df.groupby('user_id', group_keys=False).apply(lambda x: x.ffill().bfill(), include_groups=False)
    else:
        df = df.ffill().bfill()

    if 'sleep_stage' in df.columns: df['sleep_stage'] = df['sleep_stage'].map({'awake':0, 'Light':1, 'REM':2, 'deep':3}).fillna(0)
    if 'meal_type' in df.columns: df['meal_type'] = df['meal_type'].map({'none':0, 'breakfast':1, 'lunch':2, 'dinner':3}).fillna(0)
    if 'exercise_intensity' in df.columns: df['exercise_intensity'] = df['exercise_intensity'].map({'none':0, 'Low':1, 'medium':2, 'high':3}).fillna(0)
    if 'medication_other' in df.columns: df['medication_other'] = df['medication_other'].map({'none':0, 'steroid':1, 'antihistamine':2, 'beta_blocker':3}).fillna(0)

    if 'glucose' in df.columns:
        df['glucose_lag1'] = df['glucose'].shift(1).fillna(0)
        df['glucose_lag3'] = df['glucose'].shift(3).fillna(0)
        df['glucose_lag6'] = df['glucose'].shift(6).fillna(0)
        df['rolling_mean'] = df['glucose'].rolling(window=4).mean().fillna(0)

    features = get_task_features(task_id)
    for f in features:
        if f not in df.columns: df[f] = 0.0
    if 'glucose' not in df.columns: df['glucose'] = np.random.normal(120, 20, len(df))
        
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[features])
    
    # 🌟 REVERT: Using original unscaled Glucose values
    targets = df['glucose'].values 

    sequence_length = 6
    n_patches = 3
    patch_size = 2
    
    X, y = [], []
    for i in range(len(scaled_features) - sequence_length):
        seq = scaled_features[i : i + sequence_length]
        target = targets[i + sequence_length] 
        
        padded_seq = np.zeros((sequence_length, max_features))
        padded_seq[:, :len(features)] = seq
        patched_seq = padded_seq.reshape(n_patches, patch_size, max_features)
        
        X.append(patched_seq)
        y.append(target)

    X, y = np.array(X), np.array(y)

    total = len(X)
    tr_idx = int(total * 0.7)
    v_idx = int(total * 0.85)

    train_loader = DataLoader(GlucoBenchDataset(X[:tr_idx], y[:tr_idx]), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(GlucoBenchDataset(X[tr_idx:v_idx], y[tr_idx:v_idx]), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(GlucoBenchDataset(X[v_idx:], y[v_idx:]), batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, scaler