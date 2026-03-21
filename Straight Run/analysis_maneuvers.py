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
from tensorflow.keras.initializers import GlorotUniform
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import tensorflow as tf

from Report_with_eval_maneuvers import *

import statsmodels.api as sm
import statsmodels.formula.api as smf

import scipy.stats as stats
from sklearn.preprocessing import RobustScaler
import warnings
import random
import os
warnings.filterwarnings("ignore")


def lstm(df_train, df_test, variables, SOG_train_std_dev, SOG_train_mean, type, df_everything = None):

    def prepare_sequences(df, variables):
        sequences_X, sequences_y, group_info = [], [], []

        #group the maneuvers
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
                print("Cannot group: required columns are missing")
                return sequences_X, sequences_y, group_info


        # Add SOG(t-1) as an extra feature (SOG(-1) = SOG(0))
        if type == "combined":
            for grouped in grouped_list:
                for _, group in grouped:
                    available_vars = [v for v in variables if v in group.columns]
                    if not available_vars:
                        continue

                    X_features = group[available_vars].values
                    y_seq = group[['SOG']].values

                    X_only_inputs = X_features[:,1:]

                    y_shifted = np.zeros_like(y_seq)
                    y_shifted[1:, :] = y_seq[:-1, :]
                    y_shifted[0, :] = y_seq[0, :]

                    X_seq = np.concatenate([y_shifted, X_only_inputs], axis=-1)

                    sequences_X.append(X_seq)
                    sequences_y.append(y_seq)
                    group_info.append(group)
            return sequences_X, sequences_y, group_info
        else:
            for _, group in grouped:
                X_features = group[variables].values
                y_seq = group[['SOG']].values

                X_only_inputs = X_features[:,1:]

                y_shifted = np.zeros_like(y_seq)
                y_shifted[1:, :] = y_seq[:-1, :]
                y_shifted[0, :] = y_seq[0, :]

                X_seq = np.concatenate([y_shifted, X_only_inputs], axis=-1)

                sequences_X.append(X_seq)
                sequences_y.append(y_seq)
                group_info.append(group)
            return sequences_X, sequences_y, group_info

    
    # prepare sequences
    X_train_seq, y_train_seq, group_info = prepare_sequences(df_train, variables)
    X_test_seq, y_test_seq, group_info = prepare_sequences(df_test, variables)

    print(f"Length of X_train_seq", len(X_train_seq))
    print(f"Length of y_train_seq", len(y_train_seq))
    print(f"Length of X_test_seq", len(X_test_seq))
    print(f"Length of y_test_seq", len(y_test_seq))

    # Pad sequences to same length
    X_train_pad = pad_sequences(X_train_seq, padding='post', dtype='float32')
    y_train_pad = pad_sequences(y_train_seq, padding='post', dtype='float32')
    X_test_pad = pad_sequences(X_test_seq, padding='post', dtype='float32')
    y_test_pad = pad_sequences(y_test_seq, padding='post', dtype='float32')

    #for reproducibility
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'


    # build LSTM model
    n_features = len(variables)
    model = Sequential()
    model.add(Masking(mask_value=0., input_shape=(None, n_features)))
    model.add(LSTM(256, return_sequences=True, kernel_initializer=GlorotUniform(seed=42), recurrent_initializer=GlorotUniform(seed=42))) #128
    model.add(TimeDistributed(Dense(1, kernel_initializer=GlorotUniform(seed=42))))
    model.compile(optimizer='adam', loss='mse')

    #stops early if no improvement after 10 epochs, rolls back to the best one
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=10,            
        restore_best_weights=True
    )

    #fits the model
    history = model.fit(
        X_train_pad, y_train_pad,
        epochs=250,
        batch_size=32, 
        validation_data=(X_test_pad, y_test_pad),
        callbacks=[early_stop],
        verbose=1
    )

    #plots the trainig vs. the testing loss
    plt.figure(figsize=(10,5))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training vs Testing Loss (Early Stopping)')
    plt.legend()
    plt.grid(True)
    plt.show()


    y_pred_test = []

    #predict the SOG
    for i in range(len(X_test_seq)):
        x_seq = X_test_seq[i]     
        y_true_seq = y_test_seq[i]
        seq_len = len(x_seq)

        y_pred_seq = []

        x_t = np.zeros((0, x_seq.shape[1]))

        for t in range(seq_len):
            x_t = np.concatenate([x_t, x_seq[t:t+1]], axis=0)

            #at t=0, no prediction is possible, so just the true value is taken
            if t == 0:
                x_t[t, 0] = y_true_seq[0]
                y_pred_seq.append(float(y_true_seq[0]))

            #while a prediction is made with the lstm model for y, this value is not used in the next step for the y(t-1) feature, instead the true value is used
            #this helps to avoid large starting errors
            elif 0 < t < 3:
                x_t[t, 0] = y_true_seq[t-1]

                X_input = x_t.reshape(1, x_t.shape[0], x_t.shape[1])
                y_all = model.predict(X_input, verbose=0)[0] 
                
                y_pred_seq.append(float(y_all[-1, 0]))

            #for the other timesteps, the previous predictions are used as an input and not the true value anymore
            else:
                x_t[t, 0] = y_pred_seq[t-1]

                X_input = x_t.reshape(1, x_t.shape[0], x_t.shape[1])
                y_all = model.predict(X_input, verbose=0)[0] 
                
                y_pred_seq.append(float(y_all[-1, 0]))

        y_pred_test.append(np.array(y_pred_seq))



    X_train_lengths = [len(seq) for seq in X_train_seq]
    X_test_lengths  = [len(seq) for seq in X_test_seq]

    y_pred_train = model.predict(X_train_pad)


    #unpad the sequences
    def unpad_sequences(y_pred_pad, y_true_seq_list, lengths, look_back=0):
        y_true_flat = []
        y_pred_flat = []
        for yp, yt, L in zip(y_pred_pad, y_true_seq_list, lengths):
            if L > look_back:
                y_true_flat.extend(np.array(yt[look_back:L]).flatten())
                y_pred_flat.extend(np.array(yp[look_back:L]).flatten())
        return np.array(y_true_flat), np.array(y_pred_flat)
    
    
    #the first three values are ignored because there the true values were used instead of the predicted
    #because of this, the data used three datapoints before the maneuver actually starts, therefore no maneuver data is lost
    look_back = 3

    y_pred_test = [np.array(seq) for seq in y_pred_test]

    y_train_true_flat, y_train_pred_flat = unpad_sequences(y_pred_train, y_train_seq, X_train_lengths, look_back)
    y_test_true_flat,  y_test_pred_flat  = unpad_sequences(y_pred_test,  y_test_seq,  X_test_lengths, look_back)


    #searches the position of the first Tack, Jibe and Buoy
    if type == "maneuver":
        first_tack_idx = None
        for idx, group in enumerate(group_info):
            if 'maneuver_type' in group.columns and (group['maneuver_type'] == 'Tack').any():
                first_tack_idx = idx
                break
        if first_tack_idx is None:
            print(f"No Tack was found, default: index = 0")
            first_tack_idx = 0

        first_jibe_idx = None
        for idx, group in enumerate(group_info):
            if 'maneuver_type' in group.columns and (group['maneuver_type'] == 'Jibe').any():
                first_jibe_idx = idx
                break
        if first_jibe_idx is None:
            print(f"No Jibe was found, default: index = 1")
            first_jibe_idx = 1

        first_buoy_idx = None
        for idx, group in enumerate(group_info):
            if 'maneuver_type' in group.columns and (group['maneuver_type'] == 'Buoy').any():
                first_buoy_idx = idx
                break
        if first_buoy_idx is None:
            print(f"No Buoy was found, default: index = 3")
            first_buoy_idx = 2

        index1 = first_tack_idx
        index2 = first_jibe_idx
        if index2 == index1:
            index2 +=1
            print(f"Index 2 was increased")
        index3 = first_buoy_idx
        if index3 == index1:
            print(f"Index 3 was increased")
            index3 +=1
        if index3 == index2:
            print(f"Index 3 was increased")
            index3 +=1
            
        print(f"Index 1 (Tack) position: {index1}")
        print(f"Index 1 (Jibe) position: {index2}")
        print(f"Index 3 (Buoy) position: {index3}")

    #searches the position of the first Upwind and Downwind
    elif type == "straight_lines":
        first_upwind_idx = None
        for idx, group in enumerate(group_info):
            print(group['TWA'].dtype)
            if 'direction' in group.columns and (group['direction'] == 'upwind').any():
                first_upwind_idx = idx
                break
        if first_upwind_idx is None:
            print(f"No upwind was found")
            first_upwind_idx = 0

        first_downwind_idx = None
        for idx, group in enumerate(group_info):
            if 'direction' in group.columns and (group['direction'] == 'downwind').any():
                first_downwind_idx = idx
                break

        if first_downwind_idx is None:
            print(f"No downwind was found")
            first_downwind_idx = 1

        index1 = first_upwind_idx
        index2 = first_downwind_idx
        if index2 == index1:
            index2 +=1
            print(f"Index 2 was increased")
        index3 = 0
        while index3 == index1 or index3 == index2:
            index3 += 1
            print(f"Index 3 was increased")
        print(f"Index 1 (Upwind) Position: {index1}")
        print(f"Index 2 (Downwind) Position: {index2}")
        print(f"Index 3 (Could be both) Position: {index3}")
    
    #searches the position of the first maneuver and the first straight line
    elif type == "combined":
        first_maneuver_idx = None
        for idx, group in enumerate(group_info):
            if 'source' in group.columns and (group['source'] == 'maneuvers').any():
                first_maneuver_idx = idx
                break
        if first_maneuver_idx is None:
            print(f"No maneuver was found")
            first_maneuver_idx = 0

        first_straight_line_idx = None
        for idx, group in enumerate(group_info):
            if 'source' in group.columns and (group['source'] == 'straight_lines').any():
                first_straight_line_idx = idx
                break
        if first_straight_line_idx is None:
            print(f"No straight line was found")
            first_straight_line_idx = 1
        
        index1 = first_maneuver_idx
        index2 = first_straight_line_idx
        if index2 == index1:
            index2 +=1
            print(f"Index 2 was increased")
        index3 = 0
        while index3 == index1 or index3 == index2:
            index3 += 1
            print(f"Index 3 was increased")
        print(f"Index 1 (Maneuver) Position: {index1}")
        print(f"Index 1 (Straight Lines) Position: {index2}")
        print(f"Index 1 (Could be both) Position: {index3}")

        



    #Plot True and Predicted SOG of Index 1:
    print(f"Plot for index 1:")

    y_true_exp = y_test_seq[index1][look_back:].flatten()
    y_pred_exp = y_pred_test[index1][look_back:look_back + len(y_true_exp)].flatten() 
    x_full = np.arange(len(y_true_exp))

    plt.figure(figsize=(12, 5))

    plt.plot(x_full, (y_true_exp*SOG_train_std_dev)+SOG_train_mean, label='True SOG', marker='o')
    plt.plot(x_full, (y_pred_exp*SOG_train_std_dev)+SOG_train_mean, label='Predicted SOG (full)', marker='x')

    plt.title('SOG: True vs Predicted')
    plt.xlabel('Timestep')
    plt.ylabel('SOG')
    plt.legend()
    plt.grid(True)
    plt.show()


    #Plot True and Predicted SOG of Index 2:
    print(f"Plot for index 2:")

    y_true_exp_1 = y_test_seq[index2][look_back:].flatten()
    y_pred_exp_1 = y_pred_test[index2][look_back:look_back + len(y_true_exp_1)].flatten()
    x_full_1 = np.arange(len(y_true_exp_1))

    plt.figure(figsize=(12, 5))

    plt.plot(x_full_1, (y_true_exp_1*SOG_train_std_dev)+SOG_train_mean, label='True SOG', marker='o')
    plt.plot(x_full_1, (y_pred_exp_1*SOG_train_std_dev)+SOG_train_mean, label='Predicted SOG (full)', marker='x')

    plt.title('SOG: True vs Predicted')
    plt.xlabel('Timestep')
    plt.ylabel('SOG')
    plt.legend()
    plt.grid(True)
    plt.show()


    #Plot True and Predicted SOG of Index 3:
    print(f"Plot for index 3:")

    y_true_exp_2 = y_test_seq[index3][look_back:].flatten()
    y_pred_exp_2 = y_pred_test[index3][look_back:look_back + len(y_true_exp_2)].flatten()
    x_full_2 = np.arange(len(y_true_exp_2))

    plt.figure(figsize=(12, 5))

    plt.plot(x_full_2, (y_true_exp_2*SOG_train_std_dev)+SOG_train_mean, label='True SOG', marker='o')
    plt.plot(x_full_2, (y_pred_exp_2*SOG_train_std_dev)+SOG_train_mean, label='Predicted SOG (full)', marker='x')

    plt.title('SOG: True vs Predicted')
    plt.xlabel('Timestep')
    plt.ylabel('SOG')
    plt.legend()
    plt.grid(True)
    plt.show()
    


    # Compute metrics
    r2_test = r2_score(y_test_true_flat, y_test_pred_flat)
    mae_test = mean_absolute_error(y_test_true_flat, y_test_pred_flat)
    rmse_test = np.sqrt(mean_squared_error(y_test_true_flat, y_test_pred_flat))
    rmse_test_unscaled = np.sqrt(mean_squared_error(y_test_true_flat, y_test_pred_flat))*SOG_train_std_dev
    rmse_train_unscaled = np.sqrt(mean_squared_error(y_train_true_flat, y_train_pred_flat))*SOG_train_std_dev


    metrics = {'R2': r2_test, 'MAE': mae_test, 'RMSE': rmse_test, 'RMSE_unscaled': rmse_test_unscaled, 'RMSE_unscaled_train': rmse_train_unscaled}
    print("Test metrics:", metrics)

    if type == "maneuver":
        def compute_integral(time, speed):
            return np.trapz(speed,time)

        evaluation_results = []
        test_groups = list(df_test.groupby(['rider_name','run', 'maneuver_index']))

        for i, (key,df_exp) in enumerate(test_groups):

            df_exp = df_exp.sort_values("SecondsSince1970")
            times = df_exp["SecondsSince1970"].values

            y_true_exp = y_test_seq[i][look_back:].flatten()
            y_pred_exp = y_pred_test[i][look_back:look_back + len(y_true_exp)].flatten()

            y_true_exp = (y_true_exp*SOG_train_std_dev + SOG_train_mean)*0.51444 # 1 knot = 0.51444 m/s
            y_pred_exp = (y_pred_exp*SOG_train_std_dev + SOG_train_mean)*0.51444 # 1 knot = 0.51444 m/s

            #trim everything to same length
            L = min(len(times), len(y_true_exp))
            times = times[:L]
            y_true_exp = y_true_exp[:L]
            y_pred_exp = y_pred_exp[:L]

            delta_t = times[-1] - times[0]
            if delta_t <= 0:
                continue

            # Entry speeds (mean of first 10 values)
            v_entry_true = np.mean(y_true_exp[:10])
            v_entry_pred = np.mean(y_pred_exp[:10])

            #expected distance
            dx_true = v_entry_true * delta_t
            dx_pred = v_entry_pred * delta_t

            #distance done during the maneuver
            SOG_distance_true = compute_integral(times, y_true_exp)
            SOG_distance_pred = compute_integral(times, y_pred_exp)

            # Current maneuver info
            rider = key[0]
            run = key[1]
            t_entry = times[0]

            prev_mask = (df_test["rider_name"] == rider) & (df_test["run"] == run)
            prev_maneuvers = df_test[prev_mask].sort_values("SecondsSince1970")

            prev_maneuvers = prev_maneuvers[prev_maneuvers["SecondsSince1970"] < t_entry]

            #if there is a previous maneuver, use its last time
            if len(prev_maneuvers) > 0:
                prev_exit_time = prev_maneuvers["SecondsSince1970"].max()

            #if there is no previous maneuver, use the first general time
            else:
                mask_everything = (df_everything["rider_name"] == rider) & (df_everything["run"] == run)
                prev_exit_time = df_everything[mask_everything]["SecondsSince1970"].min()

            T = min(delta_t, times[0] - prev_exit_time)            

            mask_pre = ((df_everything["rider_name"] == rider) & (df_everything["run"] == run) & (df_everything["SecondsSince1970"] >= times[0] - T) & (df_everything["SecondsSince1970"] <= times[0]))
            df_previous = df_everything[mask_pre]

            #this is the same for true and for pred
            SOG_previous = df_previous["SOG"].values
            TWA_previous = np.deg2rad(df_previous["TWA"].values)
            VMG_previous = SOG_previous*np.cos(TWA_previous)
            VMG_previous_meter = np.mean(VMG_previous) * T


            TWA_maneuver = np.deg2rad(df_exp["TWA"].values[:L])
            VMG_true_maneuver = y_true_exp * np.cos(TWA_maneuver)
            VMG_pred_maneuver = y_pred_exp * np.cos(TWA_maneuver)

            VMG_distance_true = compute_integral(times, VMG_true_maneuver)
            VMG_distance_pred = compute_integral(times, VMG_pred_maneuver)


            # SOG loss
            term1_true = dx_true - SOG_distance_true
            term1_pred = dx_pred - SOG_distance_pred

            # VMG loss
            term2_true = VMG_previous_meter - VMG_distance_true
            term2_pred = VMG_previous_meter - VMG_distance_pred

            # Final evaluation
            eval_true = 0.5 * term1_true + 0.5 * term2_true
            eval_pred = 0.5 * term1_pred + 0.5 * term2_pred

            evaluation_results.append({
            "experiment_index": i,
            "rider_name": key[0],
            "run": key[1],
            "maneuver": key[2],
            "EvalTrue_m": eval_true,
            "EvalPred_m": eval_pred,
            })

        # Convert to DataFrame
        evaluation_table = pd.DataFrame(evaluation_results)

        # Compute averages
        avg_eval_true = evaluation_table["EvalTrue_m"].mean()
        avg_eval_pred = evaluation_table["EvalPred_m"].mean()

        print("\n=== Evaluation for all test maneuvers ===")
        print(evaluation_table)
        print("\n----average evaluation----")
        print(f"Average true evaluation:      {avg_eval_true:.3f} m")
        print(f"Average predicted evaluation: {avg_eval_pred:.3f} m")

    return model, metrics



def clean(df, target, variables, max_null_ratio):
    df_copy = df.copy()

    # Initial columns and NaN analysis
    initial_cols = df_copy.columns.drop(target)
    print(f"\nInitial features ({len(initial_cols)}): {list(initial_cols)}")

    # Identify columns with too many NaN
    null_ratios = df_copy[initial_cols].isna().mean()
    high_null_cols = null_ratios[null_ratios > max_null_ratio].index.tolist()

    if high_null_cols:
        print(f"\nRemoved features (> {max_null_ratio:.0%} NaN): {high_null_cols}")
        cols = [c for c in initial_cols if (c not in high_null_cols) or (c in variables)]
    else:
        cols = initial_cols.tolist()

    print(f"\nSelected features ({len(cols)}): {cols}")

    # Keep only selected features and target
    df_reduced = df_copy[cols + [target]]

    # Drop rows with NaNs
    initial_samples = len(df_reduced)
    df_clean = df_reduced.dropna(subset=variables)
    remaining_samples = len(df_clean)

    print(f"\nData cleaning:")
    print(f"- Initial samples: {initial_samples}")
    print(f"- Removed samples with NaNs: {initial_samples - remaining_samples}")
    print(f"- Final samples: {len(df_clean)}")

    if len(df_clean) == 0:
        raise ValueError("No valid samples remaining after NaN removal")
    return df_clean


def full_analysis(df_numeric_train, df_numeric_test, variables, SOG_train_std_dev, SOG_train_mean, target_variable, all_data, type, max_null_ratio):

    if all_data == "maneuvers_enriched_all_data.csv":
        df_everything = pd.read_csv(all_data)
        df_clean_everything = clean(df_everything, target_variable, variables, max_null_ratio)

    #cleaning the data
    df_clean_train = clean(df_numeric_train, target_variable, variables, max_null_ratio)
    df_clean_test = clean(df_numeric_test, target_variable, variables, max_null_ratio)

    #create the lstm model
    model, metrics = lstm(df_clean_train, df_clean_test, variables, SOG_train_std_dev, SOG_train_mean, type, df_clean_everything)

    return model, metrics