import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt

from sysidentpy.model_structure_selection import FROLS
from sysidentpy.basis_function import Polynomial
from sysidentpy.metrics import root_mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking, TimeDistributed
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error



import statsmodels.api as sm
import statsmodels.formula.api as smf

import scipy.stats as stats
from sklearn.preprocessing import RobustScaler
import warnings
warnings.filterwarnings("ignore")

def build_narx_from_df(df, variables, y_col="SOG", group_cols=["rider_name","run","maneuver_index"], ylag=2, xlag=2):
    # create unique experiment id
    df = df.copy()
    df['experiment_id'] = df[group_cols].astype(str).agg("_".join, axis=1)
    Phi_list = []
    Y_list = []
    
    experiments = df['experiment_id'].unique()
    feature_cols = variables
    

    for exp in experiments:
        df_exp = df[df['experiment_id'] == exp].reset_index(drop=True)
        y = df_exp[y_col].values
        u = df_exp[feature_cols].values
        T = len(y)
        max_lag = max(ylag, xlag)
        
        for t in range(max_lag, T):
            phi_y = y[t-ylag:t][::-1] if ylag > 0 else np.array([])
            phi_u = u[t-xlag:t][::-1].flatten() if xlag > 0 else np.array([])
            phi = np.hstack([phi_y, phi_u])
            Phi_list.append(phi)
            Y_list.append(y[t])
    
    Phi_all = np.array(Phi_list)
    Y_all = np.array(Y_list)
    
    return Phi_all, Y_all

def narx(df_train, df_test, variables, target = "SOG", ylag = 2, xlag=2, poly_degree = 2,):
    x_train, y_train = build_narx_from_df(df_train, variables, y_col = "SOG", group_cols=["rider_name","run","maneuver_index"], ylag=ylag, xlag=xlag)
    x_test, y_test = build_narx_from_df(df_test, variables, y_col = "SOG", group_cols=["rider_name","run","maneuver_index"], ylag=ylag, xlag=xlag)

    # ---------------------------
    # Fit NARX model
    # ---------------------------

    if x_train.ndim == 1:
        x_train = x_train.reshape(-1, 1)
    if x_test.ndim == 1:
        x_test = x_test.reshape(-1, 1)

    xlag_final = [[xlag] for _ in range(10)]

    basis_function = Polynomial(degree=poly_degree)
    narx_model = FROLS(ylag=ylag, xlag=xlag_final, basis_function=basis_function)
    narx_model.fit(X=x_train, y=y_train)

    # ---------------------------
    # Predict
    # ---------------------------
    y_pred = narx_model.predict(X=x_test, y=y_test)

    # ---------------------------
    # Evaluate
    # ---------------------------
    rmse = root_mean_squared_error(y_test, y_pred)
    print(f"Test RMSE: {rmse:.4f}")



def lstm(df_train, df_val, df_test, variables, SOG_train_std_dev, SOG_train_mean, type):
    """
    Train a sequence-to-sequence LSTM on experiments and evaluate on test set.

    Parameters:
    df_train : pd.DataFrame
        Training dataframe containing input variables and 'SOG'.
    df_test : pd.DataFrame
        Testing dataframe containing input variables and 'SOG'.
    variables : list
        List of column names to use as input features.

    Returns:
    model : keras.Model
        Trained LSTM model.
    metrics : dict
        Dictionary with R2, MAE, RMSE on the test set.
    """

    def prepare_sequences(df, variables):
        sequences_X, sequences_y, group_info = [], [], []
        if type == "maneuver":
            grouped = df.groupby(['rider_name', 'run', 'maneuver_index'])
        elif type == "straight_lines":
            grouped = df.groupby(['run', 'interval_duration'])
        elif type == "combined":
            grouped_list = []
            if all(col in df.columns for col in ['rider_name', 'run', 'maneuver_index']):
                df_maneuvers = df[df['source'] == 'maneuvers']
                grouped_list.append(df_maneuvers.groupby(['rider_name', 'run', 'maneuver_index']))
            if all(col in df.columns for col in ['run', 'interval_duration']):
                df_straight_lines = df[df['source'] == 'straight_lines']
                grouped_list.append(df_straight_lines.groupby(['run', 'interval_duration']))

            if not grouped_list:
                print("⚠️ Cannot group: required columns are missing")
                return sequences_X, sequences_y, group_info

        if type == "combined":
            for grouped in grouped_list:
                for _, group in grouped:
                    # Only include columns that actually exist
                    available_vars = [v for v in variables if v in group.columns]
                    if not available_vars:
                        continue

                    X_seq = group[available_vars].values
                    y_seq = group[['SOG']].values
                    sequences_X.append(X_seq)
                    sequences_y.append(y_seq)
                    group_info.append(group)
            return sequences_X, sequences_y, group_info
        else:
            for _, group in grouped:
                X_seq = group[variables].values
                y_seq = group[['SOG']].values
                sequences_X.append(X_seq)
                sequences_y.append(y_seq)
                group_info.append(group)
            return sequences_X, sequences_y, group_info

    
    # Prepare sequences
    X_train_seq, y_train_seq, group_info = prepare_sequences(df_train, variables)
    X_val_seq, y_val_seq, group_info = prepare_sequences(df_val, variables)
    X_test_seq, y_test_seq, group_info = prepare_sequences(df_test, variables)

    # Pad sequences to same length
    X_train_pad = pad_sequences(X_train_seq, padding='post', dtype='float32')
    y_train_pad = pad_sequences(y_train_seq, padding='post', dtype='float32')
    X_val_pad = pad_sequences(X_val_seq, padding='post', dtype='float32')
    y_val_pad = pad_sequences(y_val_seq, padding='post', dtype='float32')
    X_test_pad = pad_sequences(X_test_seq, padding='post', dtype='float32')
    y_test_pad = pad_sequences(y_test_seq, padding='post', dtype='float32')

    print("I am here⚠️ ")
    # Build LSTM model
    n_features = len(variables)
    model = Sequential()
    model.add(Masking(mask_value=0., input_shape=(None, n_features)))
    model.add(LSTM(128, return_sequences=True)) #128
    model.add(TimeDistributed(Dense(1)))
    model.compile(optimizer='adam', loss='mse')


    early_stop = EarlyStopping(
        monitor='val_loss',     # Watch validation loss
        patience=10,            # Stop after 10 epochs without improvement
        restore_best_weights=True  # Roll back to best model
    )

    history = model.fit(
        X_train_pad, y_train_pad,
        epochs=250, #250
        batch_size=4, #4
        validation_data=(X_val_pad, y_val_pad),
        callbacks=[early_stop],
        verbose=1
    )

    # --- Plot training vs validation error ---
    plt.figure(figsize=(10,5))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training vs Testing Loss (Early Stopping)')
    plt.legend()
    plt.grid(True)
    plt.show()



    # --- Step 1: record original sequence lengths
    X_train_lengths = [len(seq) for seq in X_train_seq]
    X_test_lengths  = [len(seq) for seq in X_test_seq]

    # --- Step 2: make predictions
    y_pred_train = model.predict(X_train_pad)
    y_pred_test  = model.predict(X_test_pad)


    # --- Step 3: helper function to remove padding
    def unpad_sequences(y_pred_pad, y_true_seq_list, lengths, look_back = 3):
        """
        Trims predictions and true sequences to original lengths
        Returns flattened arrays
        """
        y_true_flat = []
        y_pred_flat = []
        for yp, yt, L in zip(y_pred_pad, y_true_seq_list, lengths):
            # yp shape: (timesteps, 1) or (timesteps,) after squeeze
            if L > look_back:
                y_true_flat.extend(yt[look_back:L].flatten())
                y_pred_flat.extend(yp[look_back:L].flatten())
        return np.array(y_true_flat), np.array(y_pred_flat)
    

    look_back = 3
    # --- Step 4: unpad train and test
    y_train_true_flat, y_train_pred_flat = unpad_sequences(y_pred_train, y_train_seq, X_train_lengths, look_back)
    y_test_true_flat,  y_test_pred_flat  = unpad_sequences(y_pred_test,  y_test_seq,  X_test_lengths, look_back)




    """
    # Predict on test set
    y_pred_pad = model.predict(X_test_pad)

    y_pred_pad_train = model.predict(X_train_pad)



    y_true_exp = y_test_seq[0].flatten()
    y_pred_exp = y_pred_pad[0][:len(y_true_exp)].flatten()  # ignore padding



    y_train_true_flat = np.concatenate([y[:len(y_pred)].flatten() for y, y_pred in zip(y_train_seq, y_pred_pad_train)])
    y_train_pred_flat = np.concatenate([y_pred[:len(y_true)].flatten() for y_true, y_pred in zip(y_train_seq, y_pred_pad_train)])
    """

    if type == "maneuver":
        first_tack_idx = None
        for idx, group in enumerate(group_info):
            if 'maneuver_type' in group.columns and (group['maneuver_type'] == 'Tack').any():
                first_tack_idx = idx
                break
        if first_tack_idx is None:
            print(f"Debugging01")
            first_tack_idx = 0

        first_jibe_idx = None
        for idx, group in enumerate(group_info):
            if 'maneuver_type' in group.columns and (group['maneuver_type'] == 'Jibe').any():
                first_jibe_idx = idx
                break
        if first_jibe_idx is None:
            print(f"Debugging02")
            first_jibe_idx = 1

        first_buoy_idx = None
        for idx, group in enumerate(group_info):
            if 'maneuver_type' in group.columns and (group['maneuver_type'] == 'Buoy').any():
                first_buoy_idx = idx
                break
        if first_buoy_idx is None:
            print(f"Debugging03")
            first_buoy_idx = 2

        index1 = first_tack_idx
        index2 = first_jibe_idx
        if index2 == index1:
            index2 +=1
            print(f"Debugging1")
        index3 = first_buoy_idx
        if index3 == index1:
            print(f"Debugging2")
            index3 +=1
        if index3 == index2:
            print(f"Debugging3")
            index3 +=1
            
        print(f"index1: {index1}")
        print(f"index2: {index2}")
        print(f"index3: {index3}")

    elif type == "straight_lines":
        first_upwind_idx = None
        for idx, group in enumerate(group_info):
            print(group['TWA'].dtype)
            if 'direction' in group.columns and (group['direction'] == 'upwind').any():
                first_upwind_idx = idx
                break
        if first_upwind_idx is None:
            print(f"Debugging01")
            first_upwind_idx = 0

        first_downwind_idx = None
        for idx, group in enumerate(group_info):
            if 'direction' in group.columns and (group['direction'] == 'downwind').any():
                first_downwind_idx = idx
                break

        if first_downwind_idx is None:
            print(f"Debugging02")
            first_downwind_idx = 1

        index1 = first_upwind_idx
        index2 = first_downwind_idx
        if index2 == index1:
            index2 +=1
        index3 = 0
        while index3 == index1 or index3 == index2:
            print(f"Debugging03")
            index3 += 1
        print(f"index1: {index1}")
        print(f"index2: {index2}")
        print(f"index3: {index3}")
    
    elif type == "combined":
        first_maneuvers_idx = None
        for idx, group in enumerate(group_info):
            if 'source' in group.columns and (group['source'] == 'maneuvers').any():
                first_maneuvers_idx = idx
                break
        if first_maneuvers_idx is None:
            first_downwind_idx = 0


        first_straight_lines_idx = None
        for idx, group in enumerate(group_info):
            if 'source' in group.columns and (group['maneuver_type'] == 'straight_lines').any():
                first_straight_lines_idx = idx
                break
        if first_straight_lines_idx is None:
            first_straight_lines_idx = 1
        
        index1 = first_upwind_idx
        index2 = first_downwind_idx
        if index2 == index1:
            index2 +=1
        index3 = 0
        while index3 == index1 or index3 == index2:
            index3 += 1
        print(f"index1: {index1}")
        print(f"index2: {index2}")
        print(f"index3: {index3}")

        




    y_true_exp = y_test_seq[index1][look_back:].flatten()
    y_pred_exp = y_pred_test[index1][look_back:look_back + len(y_true_exp)].flatten() 
    x_full = np.arange(len(y_true_exp))

    

    # Skip first 3 points
    #y_true_skip = y_true_exp[3:]
    #y_pred_skip = y_pred_exp[3:]
    #x_full = np.arange(len(y_true_exp))
    #x_skip = np.arange(3, len(y_true_exp))

    # ----- Combined plot -----
    plt.figure(figsize=(12, 5))

    plt.plot(x_full, (y_true_exp*SOG_train_std_dev)+SOG_train_mean, label='True SOG', marker='o')
    plt.plot(x_full, (y_pred_exp*SOG_train_std_dev)+SOG_train_mean, label='Predicted SOG (full)', marker='x')
    #plt.plot(x_skip, y_pred_skip, label='Predicted SOG (skip first 3)', marker='d')

    plt.title('SOG: True vs Predicted')
    plt.xlabel('Timestep')
    plt.ylabel('SOG')
    plt.legend()
    plt.grid(True)
    plt.show()


    y_true_exp_1 = y_test_seq[index2][look_back:].flatten()
    y_pred_exp_1 = y_pred_test[index2][look_back:look_back + len(y_true_exp_1)].flatten()  # ignore padding
    x_full_1 = np.arange(len(y_true_exp_1))

    #plot 2
    plt.figure(figsize=(12, 5))

    plt.plot(x_full_1, (y_true_exp_1*SOG_train_std_dev)+SOG_train_mean, label='True SOG', marker='o')
    plt.plot(x_full_1, (y_pred_exp_1*SOG_train_std_dev)+SOG_train_mean, label='Predicted SOG (full)', marker='x')

    plt.title('SOG: True vs Predicted')
    plt.xlabel('Timestep')
    plt.ylabel('SOG')
    plt.legend()
    plt.grid(True)
    plt.show()


    y_true_exp_2 = y_test_seq[index3][look_back:].flatten()
    y_pred_exp_2 = y_pred_test[index3][look_back:look_back + len(y_true_exp_2)].flatten()  # ignore padding
    x_full_2 = np.arange(len(y_true_exp_2))
    #plot 3
    plt.figure(figsize=(12, 5))

    plt.plot(x_full_2, (y_true_exp_2*SOG_train_std_dev)+SOG_train_mean, label='True SOG', marker='o')
    plt.plot(x_full_2, (y_pred_exp_2*SOG_train_std_dev)+SOG_train_mean, label='Predicted SOG (full)', marker='x')

    plt.title('SOG: True vs Predicted')
    plt.xlabel('Timestep')
    plt.ylabel('SOG')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    """
    # Flatten sequences for metric calculation
    y_true_flat, y_pred_flat = [], []
    y_true_flat_skip3, y_pred_flat_skip3 = [], []
    
    for y_t, y_p in zip(y_test_seq, y_pred_pad):
        L = len(y_t)

        # FULL
        y_true_flat.extend(y_t[:L].flatten())
        y_pred_flat.extend(y_p[:L].flatten())

        # SKIP FIRST 3
        if L > 3:
            y_true_flat_skip3.extend(y_t[3:L].flatten())
            y_pred_flat_skip3.extend(y_p[3:L].flatten())
    """

    # Compute metrics
    r2_test = r2_score(y_test_true_flat, y_test_pred_flat)
    mae_test = mean_absolute_error(y_test_true_flat, y_test_pred_flat)
    rmse_test = np.sqrt(mean_squared_error(y_test_true_flat, y_test_pred_flat))
    rmse_test_unscaled = np.sqrt(mean_squared_error(y_test_true_flat, y_test_pred_flat))*SOG_train_std_dev
    rmse_train_unscaled = np.sqrt(mean_squared_error(y_train_true_flat, y_train_pred_flat))*SOG_train_std_dev

    #r2_skip3 = r2_score(y_true_flat_skip3, y_pred_flat_skip3)
    #mae_skip3 = mean_absolute_error(y_true_flat_skip3, y_pred_flat_skip3)
    #rmse_skip3 = np.sqrt(mean_squared_error(y_true_flat_skip3, y_pred_flat_skip3))

    #rmse_unscaled_skip3 = rmse_skip3 * SOG_train_std_dev

    metrics = {'R2': r2_test, 'MAE': mae_test, 'RMSE': rmse_test, 'RMSE_unscaled': rmse_test_unscaled, 'RMSE_unscaled_train': rmse_train_unscaled}
    print("Test metrics:", metrics)

    
    
    def compute_integral(time, speed):
        return np.trapz(speed, time)

    

    if type == "maneuvers":
        distance_results = []
        test_groups = list(df_test.groupby(['rider_name', 'run', 'maneuver_index']))

        for i, (key, df_exp) in enumerate(test_groups):

            # Sort timestamps
            df_exp = df_exp.sort_values("SecondsSince1970")
            
            times = df_exp["SecondsSince1970"].values
            sog_true_raw = df_exp["SOG"].values
            
            # Matching predicted sequence
            y_true_exp = y_test_seq[i][look_back:].flatten()
            y_pred_exp = y_pred_test[i][look_back:look_back + len(y_true_exp)].flatten()

            y_true_exp = (y_true_exp*SOG_train_std_dev + SOG_train_mean)*0.514444 #1knot = 0.51444 m(s)
            y_pred_exp = (y_pred_exp*SOG_train_std_dev + SOG_train_mean)*0.514444
            
            # Trim everything to same length
            L = min(len(times), len(y_true_exp))
            times = times[:L]
            sog_true_raw = sog_true_raw[:L]
            y_pred_exp = y_pred_exp[:L]
            
            # Compute dt
            dt = times[-1] - times[0]
            if dt <= 0:
                continue
            
            # Entry speeds
            v_entry_true = np.mean(sog_true_raw[:10])
            v_entry_pred = np.mean(y_pred_exp[:10])
            
            # Expected distance
            dx_true = v_entry_true * dt
            dx_pred = v_entry_pred * dt
            
            # Integrals
            integral_true = compute_integral(times, sog_true_raw)
            integral_pred = compute_integral(times, y_pred_exp)
            
            # Distance lost - full
            dist_lost_true = dx_true - integral_true
            dist_lost_pred = dx_pred - integral_pred
            
            """
            # Distance lost - predicted skip first 3 points
            if L > 3:
                times_skip = times[3:]
                y_pred_skip3 = y_pred_exp[3:]
                dt_skip = times_skip[-1] - times_skip[0]
                v_entry_pred_skip = np.mean(y_pred_skip3[:10]) if len(y_pred_skip3) >= 10 else np.mean(y_pred_skip3)
                dx_pred_skip = v_entry_pred_skip * dt_skip
                integral_pred_skip = compute_integral(times_skip, y_pred_skip3)
                dist_lost_pred_skip3 = dx_pred_skip - integral_pred_skip
            else:
                dist_lost_pred_skip3 = np.nan  # not enough points
            """

            distance_results.append({
                "experiment_index": i,
                "rider_name": key[0],
                "run": key[1],
                "maneuver": key[2],
                "dt_s": dt,
                "TrueDistanceLost_m": dist_lost_true,
                "PredDistanceLost_m": dist_lost_pred,
            })

    
        # Convert to DataFrame
        distance_table = pd.DataFrame(distance_results)

        # Compute averages
        avg_true_distance_lost = distance_table["TrueDistanceLost_m"].mean()
        avg_pred_distance_lost = distance_table["PredDistanceLost_m"].mean()

        print("\n=== DISTANCE LOST FOR ALL TEST EXPERIMENTS ===")
        print(distance_table)
        print("\n=== AVERAGE DISTANCE LOST ===")
        print(f"Average TRUE distance lost:            {avg_true_distance_lost:.3f} m")
        print(f"Average PREDICTED distance lost:       {avg_pred_distance_lost:.3f} m")
    return model, metrics



def clean(df, target, max_null_ratio):
    df_copy = df.copy()

    # Initial columns and NaN analysis
    initial_cols = df_copy.columns.drop(target)
    print(f"\nInitial features ({len(initial_cols)}): {list(initial_cols)}")

    # Identify columns with too many NaN
    null_ratios = df_copy[initial_cols].isna().mean()
    high_null_cols = null_ratios[null_ratios > max_null_ratio].index.tolist()

    if high_null_cols:
        print(f"\nRemoved features (> {max_null_ratio:.0%} NaN): {high_null_cols}")
        cols = [c for c in initial_cols if c not in high_null_cols]
    else:
        cols = initial_cols.tolist()

    print(f"\nSelected features ({len(cols)}): {cols}")

    # Keep only selected features and target
    df_reduced = df_copy[cols + [target]]

    # Drop rows with NaNs
    initial_samples = len(df_reduced)
    df_clean = df_reduced.dropna()
    remaining_samples = len(df_clean)

    print(f"\nData cleaning:")
    print(f"- Initial samples: {initial_samples}")
    print(f"- Removed samples with NaNs: {initial_samples - remaining_samples}")
    print(f"- Final samples: {len(df_clean)}")

    if len(df_clean) == 0:
        raise ValueError("No valid samples remaining after NaN removal")
    return df_clean


def full_analysis(df_numeric_train, df_numeric_val, df_numeric_test, variables, SOG_train_std_dev, SOG_train_mean, target_variable, type, max_null_ratio):
    df_clean_train = clean(df_numeric_train, target_variable, max_null_ratio)
    df_clean_val = clean(df_numeric_test, target_variable, max_null_ratio)
    df_clean_test = clean(df_numeric_test, target_variable, max_null_ratio)

    #narx(df_clean_train, df_clean_test, variables, target = "SOG", ylag = 2, xlag=2, poly_degree = 2,)

    lstm(df_clean_train, df_clean_val, df_clean_test, variables, SOG_train_std_dev, SOG_train_mean, type)


