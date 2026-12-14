import numpy as np
import pandas as pd

def add_features(X):
    X = X.copy()
    X['RAM_GB'] = X['RAM'].str.replace('GB','').astype(int)
    size = X['Storage'].str.extract(r'(\d+)(GB|TB)')
    X['Storage_GB'] = size[0].astype(int) * np.where(size[1]=='TB', 1024, 1)
    X['Storage_Type'] = X['Storage'].str.split().str[-1]
    X['CPU_Vendor'] = X['CPU'].str.split().str[0]
    X['GPU_Type'] = np.where(X['GPU'].str.startswith('RTX'), 'Diskrit', 'Terintegrasi')
    X['Log_Price'] = np.log1p(X['Price_USD'])
    return X.drop(columns=['RAM','Storage'])
