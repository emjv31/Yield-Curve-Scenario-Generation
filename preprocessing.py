# Packages 
import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings('ignore') 

# stats & ML
from hmmlearn.hmm import GaussianHMM
from pykalman import KalmanFilter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# Function to fit an hidden markov model on a given series and returning, at each point in time, the corresponding market regime

# The function takes in input a dataframe and the column for which we want to obtain the regimesm, the size for the rolling procedure and the number
# of market regimes, that will be set to 2 for simplicity.
# It is designed such that: 
#  - It will work on the rolling volatility of the log-returns of yield data with maturity 3M. This is chosen as a proxy for short-term fluctuations; 

def fit_HMM(df, col, window_size, n_regimes, min_samples):
    # compute rolling vol
    X_hmm = np.log(df.iloc[:, col].rolling(window_size).std()).pct_change().dropna() 
    # check that we have enough data for the HMM otherwise reduce window_size
    if len(X_hmm) < min_samples:
        raise ValueError(f"Not enough data after rolling + pct_change (got {len(X_hmm)} samples, need at least {min_samples})")
    # fit the model
    model_hmm = GaussianHMM(n_components=n_regimes, covariance_type="full", n_iter=100, random_state=42)
    model_hmm.fit(X_hmm.values.reshape(-1,1))
    hidden_states = model_hmm.predict(X_hmm.values.reshape(-1,1))
    
    print(pd.Series(hidden_states).value_counts(normalize = True))

    return hidden_states

# Function to add the regime indicator column to the dataframe
def add_regime(df, pred_state, window_size):
    df_new = df.iloc[window_size:, :].copy()
    df_new['regime_id'] = pd.Series(pred_state, index=df_new.index) 

    return df_new


# Function to perform dimensionality reduction via PCA and then filtering of the Princ. Components using the Kalman filter conditional on the market
# regime 
# The number of principal components is set equal to 3 (common in the literature). they refer to the level, slope and curvature

# Input: df (with yield data for different maturities), num pric. comps and column for the conditioning (e.g. market regime column)
# Output: df with in addition the filtered values obtained with the KF
#         dict pcas with PC objects by regime
#         dicts scalers with StandardScaler objects by regime - useful to otain the yield curve (on the original scale) by inversion 
def pca_kalman_regime(data: pd.DataFrame, n_components=3, regime_col='regime_id'):
    # allocation space
    data_filtered = pd.DataFrame(index=data.index)
    pcas = {}
    scalers = {}

    for regime in data[regime_col].unique():
        regime_mask = data[regime_col] == regime
        regime_data = data.loc[regime_mask].drop(columns=[regime_col])
        
        if len(regime_data) < n_components:
            print(f"skip regime {regime}: not enough data.")
            continue
        # PCA on the standardised data categorised by regime 
        scaler = StandardScaler()
        regime_scaled = scaler.fit_transform(regime_data)
        scalers[regime] = scaler

        pca = PCA(n_components=n_components)
        pca_components = pca.fit_transform(regime_scaled)
        pcas[regime] = pca

        # filtering the regime-based PCs using the kalman filter 
        kf = KalmanFilter(
            transition_matrices=np.eye(n_components),
            observation_matrices=np.eye(n_components)
        )
        filtered, _ = kf.filter(pca_components)
        # store the result
        filtered_df = pd.DataFrame(
            filtered,
            columns=[f'filt_{i+1}' for i in range(n_components)],
            index=regime_data.index
        )
        # fill the df data_filtered with the filtered estimates from the KF
        data_filtered = data_filtered.combine_first(filtered_df)

    # sanity check 
    if data_filtered.empty:
        raise RuntimeError("the data_filtered df is empty - The regimes were not processed and/or the kalman filter estimates cannot be computed")

    result = pd.concat([data, data_filtered], axis=1)
    return result, pcas, scalers


# Function to generate sequences of size equal to 10 based on latent state (from the KF) and market regime
def create_sequences(data: pd.DataFrame, filt_cols, regime_col = 'regime_id', window = 10):
    sequences = []
    for i in range(len(data) - window):
        seq = data[filt_cols].iloc[i:i+window].values               
        kalman_state = data[filt_cols].iloc[i+window-1].values      # last day predicted KF state 
        regime = data[regime_col].iloc[i+window-1]                  # last day predicted regime 
        sequences.append((seq, kalman_state, regime))
    return sequences
