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



import statsmodels.api as sm
import statsmodels.formula.api as smf

import scipy.stats as stats
from sklearn.preprocessing import RobustScaler
import warnings
warnings.filterwarnings("ignore")

def show_correlation_matrix(df, target_variable="SOG", method="pearson", taille_figure=(10, 8)):
    """
    Displays a lower-triangle correlation matrix sorted by absolute correlation with a target variable.
    Keeps diagonal (1.00) values visible and adjusts precision dynamically for small correlations.
    """
    # Keep only numeric columns
    df_num = df.select_dtypes(include="number").copy()

    if target_variable not in df_num.columns:
        raise ValueError(f"'{target_variable}' not found among numeric columns.")
    
    # Compute correlation matrix
    corr = df_num.corr(method=method)

    # Sort by absolute correlation with target
    sorted_vars = corr[target_variable].abs().sort_values(ascending=False).index.tolist()
    corr_sorted = corr.loc[sorted_vars, sorted_vars]

    # Mask the upper triangle (keep lower triangle visible)
    mask = np.triu(np.ones_like(corr_sorted, dtype=bool), k=1)  # k=1 keeps diagonal visible

    # --- Custom formatting for small numbers ---
    def smart_format(val):
        """Format correlation values with more precision if near zero."""
        if abs(val) < 0.001 and val != 0:
            return f"{val:.4g}"  # scientific-style for very small numbers
        elif abs(val) < 0.01:
            return f"{val:.4f}"
        else:
            return f"{val:.2f}"

    # Apply formatting to annotations
    annot = corr_sorted.copy()
    for i in range(len(annot)):
        for j in range(len(annot)):
            annot.iloc[i, j] = smart_format(annot.iloc[i, j])

    # Plot heatmap
    plt.figure(figsize=taille_figure)
    ax = sns.heatmap(
        corr_sorted,
        mask=mask,
        annot=annot,
        cmap="coolwarm",
        center=0,
        square=True,
        fmt="",
        cbar_kws={"shrink": 0.8},
        linewidths=0.5,
    )

    # Keep x-axis labels at the bottom
    ax.xaxis.tick_bottom()
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.title(f"{method.capitalize()} Correlation Matrix", pad=20, fontsize=24)
    plt.tight_layout()
    plt.show()

    

def show_target_correlation(df, variable="SOG", method = "pearson", taille_figure=(6, 4)):
    corr_with_vmg = df.corr(method=method)[variable].sort_values(ascending=False)
    #print(f"Correlation with {variable} :")
    # print(corr_with_vmg)S
    
    plt.figure(figsize=taille_figure)
    sns.heatmap(corr_with_vmg.to_frame(), annot=True, cmap="coolwarm")
    plt.title(f"{method.capitalize()} correlation with {variable}")
    plt.show()

def compute_anova(df, target="SOG", max_null_ratio=0.2):
    df_copy = df.copy()
    selected_features = df.columns.drop(target).tolist()

    formula = f"{target} ~ " + " + ".join(selected_features)
    
    try:
        # Fit model and compute ANOVA
        model = smf.ols(formula=formula, data=df).fit()
        anova_results = sm.stats.anova_lm(model, typ=2)
        
        # Add effect size (partial eta squared)
        anova_results['partial_eta_sq'] = anova_results['sum_sq'] / (anova_results['sum_sq'] + model.ssr)
    
        return anova_results.sort_values("F", ascending=False)
    
    except Exception as e:
        print(f"\nError in ANOVA computation: {str(e)}")
        return pd.DataFrame()

from sklearn.linear_model import LinearRegression
import pandas as pd


def linear_regression(df_train, df_test, df_upwind_test, df_downwind_test, df_all_data, SOG_train_std_dev, target="SOG", degree = 1):
    """
    Fits a linear regression to describe relationships in the dataset.
    No train-test split (assumes descriptive use only).
    """
    # Drop rows with missing target values
    df_clean_train = df_train.dropna(subset=[target]).copy()
    X_train = df_clean_train.drop(columns=[target])
    y_train = df_clean_train[target]

    df_clean_test = df_test.dropna(subset=[target]).copy()
    X_test = df_clean_test.drop(columns=[target])
    y_test = df_clean_test[target]

    df_clean_upwind_test = df_upwind_test.dropna(subset=[target]).copy()
    X_upwind_test = df_clean_upwind_test.drop(columns=[target])
    y_upwind_test = df_clean_upwind_test[target]

    df_clean_downwind_test = df_downwind_test.dropna(subset=[target]).copy()
    X_downwind_test = df_clean_downwind_test.drop(columns=[target])
    y_downwind_test = df_clean_downwind_test[target]

    df_clean_all_data = df_all_data.dropna(subset=[target]).copy()
    X_all_data = df_clean_all_data.drop(columns=[target])
    y_all_data = df_clean_all_data[target]


    
    poly = PolynomialFeatures(degree=degree, include_bias=False)

    X_poly_train = poly.fit_transform(X_train)
    X_poly_test = poly.transform(X_test)
    X_poly_upwind_test = poly.transform(X_upwind_test)
    X_poly_downwind_test = poly.transform(X_downwind_test)
    X_poly_all_data = poly.transform(X_all_data)
    
    # Get the feature names
    feature_names = poly.get_feature_names_out(X_train.columns)

    # Fit model
    model = LinearRegression()
    model.fit(X_poly_train, y_train)


    
    # Get coefficients
    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': model.coef_
    }).sort_values('coefficient', key=abs, ascending=False)
    
    # Print summary
    print(f"Degree: {degree}")

    #Print R^2
    print(f"R²_train: {model.score(X_poly_train, y_train):.3f}")
    print(f"R²_test: {model.score(X_poly_test, y_test):.3f}")
    print(f"R²_upwind_test: {model.score(X_poly_upwind_test, y_upwind_test):.3f}")
    print(f"R²_downwind_test: {model.score(X_poly_downwind_test, y_downwind_test):.3f}")
    print(f"R²_all_data: {model.score(X_poly_all_data, y_all_data):.3f}")
    

    #print MAE
    print(f"MAE_train_scaled: {mean_absolute_error(y_train, model.predict(X_poly_train)):.3f}")
    print(f"MAE_test_scaled: {mean_absolute_error(y_test, model.predict(X_poly_test)):.3f}")
    print(f"MAE_upwind_test_scaled: {mean_absolute_error(y_upwind_test, model.predict(X_poly_upwind_test)):.3f}")
    print(f"MAE_downwind_test_scaled: {mean_absolute_error(y_downwind_test, model.predict(X_poly_downwind_test)):.3f}")
    print(f"MAE_all_data_scaled: {mean_absolute_error(y_all_data, model.predict(X_poly_all_data)):.3f}")


    print(f"MAE_train: {mean_absolute_error(y_train, model.predict(X_poly_train))*SOG_train_std_dev:.3f}")
    print(f"MAE_test: {mean_absolute_error(y_test, model.predict(X_poly_test))*SOG_train_std_dev:.3f}")
    print(f"MAE_upwind_test: {mean_absolute_error(y_upwind_test, model.predict(X_poly_upwind_test))*SOG_train_std_dev:.3f}")
    print(f"MAE_downwind_test: {mean_absolute_error(y_downwind_test, model.predict(X_poly_downwind_test))*SOG_train_std_dev:.3f}")
    print(f"MAE_all_data: {mean_absolute_error(y_all_data, model.predict(X_poly_all_data))*SOG_train_std_dev:.3f}")


    #print MSE
    print(f"RMSE_train_scaled: {np.sqrt(mean_squared_error(y_train, model.predict(X_poly_train))):.3f}")
    print(f"RMSE_test_scaled: {np.sqrt(mean_squared_error(y_test, model.predict(X_poly_test))):.3f}")
    print(f"RMSE_upwind_test_scaled: {np.sqrt(mean_squared_error(y_upwind_test, model.predict(X_poly_upwind_test))):.3f}")
    print(f"RMSE_downwind_test_scaled: {np.sqrt(mean_squared_error(y_downwind_test, model.predict(X_poly_downwind_test))):.3f}")
    print(f"RMSE_all_data_scaled: {np.sqrt(mean_squared_error(y_all_data, model.predict(X_poly_all_data))):.3f}")

    print(f"RMSE_train: {np.sqrt(mean_squared_error(y_train, model.predict(X_poly_train)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_test: {np.sqrt(mean_squared_error(y_test, model.predict(X_poly_test)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_upwind_test: {np.sqrt(mean_squared_error(y_upwind_test, model.predict(X_poly_upwind_test)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_downwind_test: {np.sqrt(mean_squared_error(y_downwind_test, model.predict(X_poly_downwind_test)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_all_data: {np.sqrt(mean_squared_error(y_all_data, model.predict(X_poly_all_data)))*SOG_train_std_dev:.3f}")


    print("\nTop coefficients:")
    print(coef_df.head(20).to_string(index=False))



    #Create Histogram:

    # Sort by absolute coefficient (strongest effects first)
    coef_plot = coef_df.reindex(coef_df['coefficient'].abs().sort_values(ascending=False).index)

    plt.figure(figsize=(10, 6))

    # Take top 20 (keep strongest on the left)
    features = coef_plot['feature'][:20]
    coefficients = coef_plot['coefficient'][:20]

    # Create vertical bars
    bars = plt.bar(features, coefficients)

    plt.title('Top 20 Regression Coefficients', fontsize=14, weight='bold')
    plt.ylabel('Coefficient Value')
    plt.xlabel('Feature')
    plt.grid(True, axis='y', alpha=0.3)

    # Rotate x labels for readability
    plt.xticks(rotation=45, ha='right', fontsize=9)

    # Set y-axis limits with padding
    y_min = coefficients.min()
    y_max = coefficients.max()
    padding = 0.1 * (y_max - y_min)
    plt.ylim(y_min - padding, y_max + padding)

    # Add coefficient labels above/below each bar
    for bar in bars:
        height = bar.get_height()
        x_pos = bar.get_x() + bar.get_width() / 2
        
        if height >= 0:
            # Positive bar: label above
            plt.text(x_pos, height + padding * 0.02, f"{height:.3f}",
                    ha='center', va='bottom', fontsize=9)
        else:
            # Negative bar: label below
            plt.text(x_pos, height - padding * 0.02, f"{height:.3f}",
                    ha='center', va='top', fontsize=9)

    plt.tight_layout()
    plt.show()
    
    return coef_df

def random_forest_regression(df_train, df_test, df_upwind_test, df_downwind_test, df_all_data, SOG_train_std_dev, target="SOG"):
    """
    Train and evaluate a Random Forest Regressor using train/test DataFrames.
    Prints R² on train and test sets, and shows top feature importances.
    """

    # --- Clean data ---
    df_clean_train = df_train.dropna(subset=[target]).copy()
    X_train = df_clean_train.drop(columns=[target])
    y_train = df_clean_train[target]

    df_clean_test = df_test.dropna(subset=[target]).copy()
    X_test = df_clean_test.drop(columns=[target])
    y_test = df_clean_test[target]

    df_clean_upwind_test = df_upwind_test.dropna(subset=[target]).copy()
    X_upwind_test = df_clean_upwind_test.drop(columns=[target])
    y_upwind_test = df_clean_upwind_test[target]

    df_clean_downwind_test = df_downwind_test.dropna(subset=[target]).copy()
    X_downwind_test = df_clean_downwind_test.drop(columns=[target])
    y_downwind_test = df_clean_downwind_test[target]

    df_clean_all_data = df_all_data.dropna(subset=[target]).copy()
    X_all_data = df_clean_all_data.drop(columns=[target])
    y_all_data = df_clean_all_data[target]

    # --- Fit model ---
    #parameters were found with the optimize_random_forest function
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # --- Feature importances ---
    importance_df = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    # --- Print summary ---
    print(f"Random Forest Regression")

    #Print R^2
    print(f"R²_train: {model.score(X_train, y_train):.3f}")
    print(f"R²_test: {model.score(X_test, y_test):.3f}")
    print(f"R²_upwind_test: {model.score(X_upwind_test, y_upwind_test):.3f}")
    print(f"R²_downwind_test: {model.score(X_downwind_test, y_downwind_test):.3f}")
    print(f"R²_all_data: {model.score(X_all_data, y_all_data):.3f}")

    #print MAE
    print(f"MAE_train_scaled: {mean_absolute_error(y_train, model.predict(X_train)):.3f}")
    print(f"MAE_test_scaled: {mean_absolute_error(y_test, model.predict(X_test)):.3f}")
    print(f"MAE_upwind_test_scaled: {mean_absolute_error(y_upwind_test, model.predict(X_upwind_test)):.3f}")
    print(f"MAE_downwind_test_scaled: {mean_absolute_error(y_downwind_test, model.predict(X_downwind_test)):.3f}")
    print(f"MAE_all_data_scaled: {mean_absolute_error(y_all_data, model.predict(X_all_data)):.3f}")


    print(f"MAE_train: {mean_absolute_error(y_train, model.predict(X_train))*SOG_train_std_dev:.3f}")
    print(f"MAE_test: {mean_absolute_error(y_test, model.predict(X_test))*SOG_train_std_dev:.3f}")
    print(f"MAE_upwind_test: {mean_absolute_error(y_upwind_test, model.predict(X_upwind_test))*SOG_train_std_dev:.3f}")
    print(f"MAE_downwind_test: {mean_absolute_error(y_downwind_test, model.predict(X_downwind_test))*SOG_train_std_dev:.3f}")
    print(f"MAE_all_data: {mean_absolute_error(y_all_data, model.predict(X_all_data))*SOG_train_std_dev:.3f}")


    #print MSE
    print(f"RMSE_train_scaled: {np.sqrt(mean_squared_error(y_train, model.predict(X_train))):.3f}")
    print(f"RMSE_test_scaled: {np.sqrt(mean_squared_error(y_test, model.predict(X_test))):.3f}")
    print(f"RMSE_upwind_test_scaled: {np.sqrt(mean_squared_error(y_upwind_test, model.predict(X_upwind_test))):.3f}")
    print(f"RMSE_downwind_test_scaled: {np.sqrt(mean_squared_error(y_downwind_test, model.predict(X_downwind_test))):.3f}")
    print(f"RMSE_all_data_scaled: {np.sqrt(mean_squared_error(y_all_data, model.predict(X_all_data))):.3f}")

    print(f"RMSE_train: {np.sqrt(mean_squared_error(y_train, model.predict(X_train)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_test: {np.sqrt(mean_squared_error(y_test, model.predict(X_test)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_upwind_test: {np.sqrt(mean_squared_error(y_upwind_test, model.predict(X_upwind_test)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_downwind_test: {np.sqrt(mean_squared_error(y_downwind_test, model.predict(X_downwind_test)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_all_data: {np.sqrt(mean_squared_error(y_all_data, model.predict(X_all_data)))*SOG_train_std_dev:.3f}")
    

    print("\nTop important features:")
    print(importance_df.head(20).to_string(index=False))

    return model, importance_df

def optimize_random_forest(df_train, SOG_train_std_dev, target="SOG", random_state=42):
    # --- Clean data ---
    df_clean_train = df_train.dropna(subset=[target]).copy()
    X_train = df_clean_train.drop(columns=[target])
    y_train = df_clean_train[target]

    # --- Define parameter grid ---
    param_grid = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None]
    }

    # --- Initialize model ---
    rf = RandomForestRegressor(random_state=random_state, n_jobs=-1)

    # --- Grid Search to minimize RMSE ---
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",  # RMSE
        cv=3,
        verbose=2,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    # --- Best model ---
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_

    # --- Evaluate on training set ---
    y_train_pred = best_model.predict(X_train)
    RMSE_train_scaled = np.sqrt(mean_squared_error(y_train, y_train_pred))
    RMSE_train = RMSE_train_scaled * SOG_train_std_dev

    # --- Feature importances ---
    importance_df = pd.DataFrame({
        "feature": X_train.columns,
        "importance": best_model.feature_importances_
    }).sort_values("importance", ascending=False)

    # --- Print results ---
    print("✅ Optimal Random Forest Parameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    print(f"\nRMSE_train_scaled: {RMSE_train_scaled:.3f}")
    print(f"RMSE_train: {RMSE_train:.3f}")

    return best_model, importance_df, best_params


def mlp_regression(df_train, df_test, df_upwind_test, df_downwind_test, df_all_data, SOG_train_std_dev, target="SOG",
                   hidden_layer_sizes=(50,50),
                   activation='relu',
                   solver='adam',
                   alpha=0.001,
                   max_iter=1000,
                   scale_target=False,
                   random_state=42):
    """
    Train and evaluate an MLPRegressor with automatic feature scaling.
    
    Parameters
    ----------
    df_train, df_test : pd.DataFrame
        Training and test datasets including the target column.
    target : str
        Name of the target column.
    hidden_layer_sizes : tuple
        Number of neurons in each hidden layer.
    activation : str
        Activation function ('relu', 'tanh', 'logistic').
    solver : str
        Optimizer ('adam', 'lbfgs', 'sgd').
    alpha : float
        L2 regularization term.
    max_iter : int
        Maximum iterations for training.
    scale_target : bool
        Whether to scale the target variable.
    random_state : int
        Random seed.
    
    Returns
    -------
    model : MLPRegressor
        Trained MLP model.
    scaler_X : StandardScaler
        Fitted scaler for features.
    scaler_y : StandardScaler or None
        Fitted scaler for target if scale_target=True, else None.
    """
    
    # --- Clean data ---
    df_train_clean = df_train.dropna(subset=[target]).copy()
    X_train = df_train_clean.drop(columns=[target])
    y_train = df_train_clean[target]

    df_test_clean = df_test.dropna(subset=[target]).copy()
    X_test = df_test_clean.drop(columns=[target])
    y_test = df_test_clean[target]

    df_clean_upwind_test = df_upwind_test.dropna(subset=[target]).copy()
    X_upwind_test = df_clean_upwind_test.drop(columns=[target])
    y_upwind_test = df_clean_upwind_test[target]

    df_clean_downwind_test = df_downwind_test.dropna(subset=[target]).copy()
    X_downwind_test = df_clean_downwind_test.drop(columns=[target])
    y_downwind_test = df_clean_downwind_test[target]

    df_clean_all_data = df_all_data.dropna(subset=[target]).copy()
    X_all_data = df_clean_all_data.drop(columns=[target])
    y_all_data = df_clean_all_data[target]



    # --- Train MLPRegressor ---
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        solver=solver,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state
    )
    
    model.fit(X_train, y_train)

    # --- Plot RMSE evolution ---
    if hasattr(model, "loss_curve_") and len(model.loss_curve_) > 0:
        rmse_curve = np.sqrt(model.loss_curve_)
        plt.figure(figsize=(8, 5))
        plt.plot(rmse_curve, label="Training RMSE", color="tab:blue", linewidth=2)
        plt.xlabel("Iteration", fontsize=11)
        plt.ylabel("RMSE", fontsize=11)
        plt.title("Training RMSE Evolution", fontsize=13, pad=12)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()


    print("MLP Regressor Results")
    print(f"Hidden layers: {hidden_layer_sizes}, Activation: {activation}, Solver: {solver}")

    #print R^2
    print(f"R²_train: {model.score(X_train, y_train):.3f}")
    print(f"R²_test: {model.score(X_test, y_test):.3f}")
    print(f"R²_upwind_test: {model.score(X_upwind_test, y_upwind_test):.3f}")
    print(f"R²_downwind_test: {model.score(X_downwind_test, y_downwind_test):.3f}")
    print(f"R²_all_data: {model.score(X_all_data, y_all_data):.3f}")

    #print MAE
    print(f"MAE_train_scaled: {mean_absolute_error(y_train, model.predict(X_train)):.3f}")
    print(f"MAE_test_scaled: {mean_absolute_error(y_test, model.predict(X_test)):.3f}")
    print(f"MAE_upwind_test_scaled: {mean_absolute_error(y_upwind_test, model.predict(X_upwind_test)):.3f}")
    print(f"MAE_downwind_test_scaled: {mean_absolute_error(y_downwind_test, model.predict(X_downwind_test)):.3f}")
    print(f"MAE_all_data_scaled: {mean_absolute_error(y_all_data, model.predict(X_all_data)):.3f}")


    print(f"MAE_train: {mean_absolute_error(y_train, model.predict(X_train))*SOG_train_std_dev:.3f}")
    print(f"MAE_test: {mean_absolute_error(y_test, model.predict(X_test))*SOG_train_std_dev:.3f}")
    print(f"MAE_upwind_test: {mean_absolute_error(y_upwind_test, model.predict(X_upwind_test))*SOG_train_std_dev:.3f}")
    print(f"MAE_downwind_test: {mean_absolute_error(y_downwind_test, model.predict(X_downwind_test))*SOG_train_std_dev:.3f}")
    print(f"MAE_all_data: {mean_absolute_error(y_all_data, model.predict(X_all_data))*SOG_train_std_dev:.3f}")


    #print MSE
    print(f"RMSE_train_scaled: {np.sqrt(mean_squared_error(y_train, model.predict(X_train))):.3f}")
    print(f"RMSE_test_scaled: {np.sqrt(mean_squared_error(y_test, model.predict(X_test))):.3f}")
    print(f"RMSE_upwind_test_scaled: {np.sqrt(mean_squared_error(y_upwind_test, model.predict(X_upwind_test))):.3f}")
    print(f"RMSE_downwind_test_scaled: {np.sqrt(mean_squared_error(y_downwind_test, model.predict(X_downwind_test))):.3f}")
    print(f"RMSE_all_data_scaled: {np.sqrt(mean_squared_error(y_all_data, model.predict(X_all_data))):.3f}")

    print(f"RMSE_train: {np.sqrt(mean_squared_error(y_train, model.predict(X_train)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_test: {np.sqrt(mean_squared_error(y_test, model.predict(X_test)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_upwind_test: {np.sqrt(mean_squared_error(y_upwind_test, model.predict(X_upwind_test)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_downwind_test: {np.sqrt(mean_squared_error(y_downwind_test, model.predict(X_downwind_test)))*SOG_train_std_dev:.3f}")
    print(f"RMSE_all_data: {np.sqrt(mean_squared_error(y_all_data, model.predict(X_all_data)))*SOG_train_std_dev:.3f}")

    return model

def t_test(df1, df2, target="SOG"):
    t_stat, p_value = stats.ttest_ind(df1[target].dropna(), df2[target].dropna())
    print(f"T-statistic: {t_stat:.3f}, p-value: {p_value:.15f}")
    
    # If p-value is less than 0.05, the difference is statistically significant
    if p_value < 0.05:
        print("The difference is statistically significant, keeping data split.")
    else:
        print("The difference is not statistically significant, keeping data combined.")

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


def full_analysis(df_numeric_train, df_numeric_test, df_numeric_upwind_test, df_numeric_downwind_test, df_numeric_all_data, SOG_train_std_dev, target_variable,max_null_ratio):
    df_clean_train = clean(df_numeric_train, target_variable, max_null_ratio)
    df_clean_test = clean(df_numeric_test, target_variable, max_null_ratio)
    df_clean_upwind_test = clean(df_numeric_upwind_test, target_variable, max_null_ratio)
    df_clean_downwind_test = clean(df_numeric_downwind_test, target_variable, max_null_ratio)
    df_clean_all_data = clean(df_numeric_all_data, target_variable, max_null_ratio)

    #Pearson correlation
    print(f"\nPearson correlation with {target_variable}:")
    show_correlation_matrix(df_clean_train, method = 'pearson', target_variable = target_variable)

    #Kendall correlation
    print(f"\nKendall correlation with {target_variable}:")
    show_correlation_matrix(df_clean_train, method = 'kendall', target_variable = target_variable)
    #show_target_correlation(df_clean_train, method = 'kendall', variable=target_variable)

    #Spearman correlation
    print(f"\nSpearman correlation with {target_variable}:")
    show_correlation_matrix(df_clean_train, method = 'spearman', target_variable = target_variable)
    #show_target_correlation(df_clean_train, method = 'spearman', variable=target_variable)

    # Compute and display ANOVA results
    print("\nANOVA:")
    anova_results = compute_anova(df_clean_train, target=target_variable)
    display(anova_results)

    # Apply and display polynomial regression results
    print("\nPolynomial fit degree 1:")
    regression_results = linear_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target=target_variable)
    display(regression_results)

    print("\nPolynomial fit degree 2:")
    regression_results = linear_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target=target_variable, degree = 2)
    display(regression_results)

    print("\nPolynomial fit degree 3:")
    regression_results = linear_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target=target_variable, degree = 3)
    display(regression_results)

    print("\nPolynomial fit degree 4:")
    regression_results = linear_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target=target_variable, degree = 4)
    display(regression_results)

    print("\nRandom forest regression:")
    random_forest_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target="SOG")

    #print("\nOptimized Random forest regression:")
    #optimize_random_forest(df_clean_train, SOG_train_std_dev, target = "SOG")

    print("\mpl regression:")
    mlp_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target="SOG")

