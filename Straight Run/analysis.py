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

#calculate correlation
def show_correlation_matrix(df, target_variable="SOG", method="pearson", taille_figure=(10, 8)):
    df_num = df.select_dtypes(include="number").copy()

    if target_variable not in df_num.columns:
        raise ValueError(f"'{target_variable}' not found among numeric columns.")
    
    #calculate correlation with the specific method
    corr = df_num.corr(method=method)


    #sort and plot the values in a correlation matrix:

    sorted_vars = corr[target_variable].abs().sort_values(ascending=False).index.tolist()
    corr_sorted = corr.loc[sorted_vars, sorted_vars]

    mask = np.triu(np.ones_like(corr_sorted, dtype=bool), k=1)

    def smart_format(val):
        """Format correlation values with more precision if near zero."""
        if abs(val) < 0.001 and val != 0:
            return f"{val:.4g}"
        elif abs(val) < 0.01:
            return f"{val:.4f}"
        else:
            return f"{val:.2f}"
        
    annot = corr_sorted.copy()
    for i in range(len(annot)):
        for j in range(len(annot)):
            annot.iloc[i, j] = smart_format(annot.iloc[i, j])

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

    ax.xaxis.tick_bottom()
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.title(f"{method.capitalize()} Correlation Matrix", pad=20, fontsize=24)
    plt.tight_layout()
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

    #clean and prepare data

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


    
    #make the data in polynomial form with specific degree
    poly = PolynomialFeatures(degree=degree, include_bias=False)

    X_poly_train = poly.fit_transform(X_train)
    X_poly_test = poly.transform(X_test)
    X_poly_upwind_test = poly.transform(X_upwind_test)
    X_poly_downwind_test = poly.transform(X_downwind_test)
    X_poly_all_data = poly.transform(X_all_data)

    feature_names = poly.get_feature_names_out(X_train.columns)

    # fit model
    model = LinearRegression()
    model.fit(X_poly_train, y_train)


    
    # get coefficients from the polynom
    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': model.coef_
    }).sort_values('coefficient', key=abs, ascending=False)
    
    # Print results:

    print(f"Degree: {degree}")

    print(f"R²_train: {model.score(X_poly_train, y_train):.3f}")
    print(f"R²_test: {model.score(X_poly_test, y_test):.3f}")
    print(f"R²_upwind_test: {model.score(X_poly_upwind_test, y_upwind_test):.3f}")
    print(f"R²_downwind_test: {model.score(X_poly_downwind_test, y_downwind_test):.3f}")
    print(f"R²_all_data: {model.score(X_poly_all_data, y_all_data):.3f}")
    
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

    coef_plot = coef_df.reindex(coef_df['coefficient'].abs().sort_values(ascending=False).index)

    plt.figure(figsize=(10, 6))

    # Take just take the 20 strongest coefficients
    features = coef_plot['feature'][:20]
    coefficients = coef_plot['coefficient'][:20]

    bars = plt.bar(features, coefficients)

    plt.title('Top 20 Regression Coefficients', fontsize=14, weight='bold')
    plt.ylabel('Coefficient Value')
    plt.xlabel('Feature')
    plt.grid(True, axis='y', alpha=0.3)
    plt.xticks(rotation=45, ha='right', fontsize=9)

    y_min = coefficients.min()
    y_max = coefficients.max()
    padding = 0.1 * (y_max - y_min)
    plt.ylim(y_min - padding, y_max + padding)

    for bar in bars:
        height = bar.get_height()
        x_pos = bar.get_x() + bar.get_width() / 2
        
        if height >= 0:
            plt.text(x_pos, height + padding * 0.02, f"{height:.3f}",
                    ha='center', va='bottom', fontsize=9)
        else:
            plt.text(x_pos, height - padding * 0.02, f"{height:.3f}",
                    ha='center', va='top', fontsize=9)

    plt.tight_layout()
    plt.show()
    
    return model, coef_df

def random_forest_regression(df_train, df_test, df_upwind_test, df_downwind_test, df_all_data, SOG_train_std_dev, SOG_train_mean, target="SOG"):

    #clean and prepare data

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

    #fit the model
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


    importance_df = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    #print results
    print(f"Random Forest Regression")

    print(f"R²_train: {model.score(X_train, y_train):.3f}")
    print(f"R²_test: {model.score(X_test, y_test):.3f}")
    print(f"R²_upwind_test: {model.score(X_upwind_test, y_upwind_test):.3f}")
    print(f"R²_downwind_test: {model.score(X_downwind_test, y_downwind_test):.3f}")
    print(f"R²_all_data: {model.score(X_all_data, y_all_data):.3f}")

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


    #plot some true vs. predicted values for upwind
    #note that the values were randomly taken, it is not a sequence

    y_true_exp_upwind = model.predict(X_upwind_test)[3:250]
    y_pred_exp_upwind = y_upwind_test[3: 250] 
    x_full_upwind = np.arange(len(y_true_exp_upwind))

    plt.figure(figsize=(12, 5))

    plt.plot(x_full_upwind, (y_true_exp_upwind*SOG_train_std_dev)+SOG_train_mean, label='True SOG', marker='o')
    plt.plot(x_full_upwind, (y_pred_exp_upwind*SOG_train_std_dev)+SOG_train_mean, label='Predicted SOG (full)', marker='x')

    plt.title('SOG: True vs Predicted')
    plt.xlabel('Timestep')
    plt.ylabel('SOG')
    plt.legend()
    plt.grid(True)
    plt.show()


    #plot some true vs. predicted values for downwind
    #note that the values were randomly taken, it is not a sequence

    y_true_exp_downwind = model.predict(X_downwind_test)[3:250]
    y_pred_exp_downwind = y_downwind_test[3: 250] 
    x_full_downwind = np.arange(len(y_true_exp_downwind))

    plt.figure(figsize=(12, 5))

    plt.plot(x_full_downwind, (y_true_exp_downwind*SOG_train_std_dev)+SOG_train_mean, label='True SOG', marker='o')
    plt.plot(x_full_downwind, (y_pred_exp_downwind*SOG_train_std_dev)+SOG_train_mean, label='Predicted SOG (full)', marker='x')

    plt.title('SOG: True vs Predicted')
    plt.xlabel('Timestep')
    plt.ylabel('SOG')
    plt.legend()
    plt.grid(True)
    plt.show()

    return model

def optimize_random_forest(df_train, SOG_train_std_dev, target="SOG", random_state=42):

    #clean and prepare data

    df_clean_train = df_train.dropna(subset=[target]).copy()
    X_train = df_clean_train.drop(columns=[target])
    y_train = df_clean_train[target]

    #different parameters and values to be tested
    param_grid = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None]
    }

    #initialize model-
    rf = RandomForestRegressor(random_state=random_state, n_jobs=-1)

    #grid Search to minimize RMSE
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=3,
        verbose=2,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_

    y_train_pred = best_model.predict(X_train)
    RMSE_train_scaled = np.sqrt(mean_squared_error(y_train, y_train_pred))
    RMSE_train = RMSE_train_scaled * SOG_train_std_dev

    importance_df = pd.DataFrame({
        "feature": X_train.columns,
        "importance": best_model.feature_importances_
    }).sort_values("importance", ascending=False)

    #print resluts
    print("✅ Optimal Random Forest Parameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    print(f"\nRMSE_train_scaled: {RMSE_train_scaled:.3f}")
    print(f"RMSE_train: {RMSE_train:.3f}")


def mlp_regression(df_train, df_test, df_upwind_test, df_downwind_test, df_all_data, SOG_train_std_dev, target="SOG",
                   hidden_layer_sizes=(50,50),
                   activation='relu',
                   solver='adam',
                   alpha=0.001,
                   max_iter=1000,
                   scale_target=False,
                   random_state=42):
    
    #prepare and clean data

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


    #create model
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        solver=solver,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state
    )
    
    model.fit(X_train, y_train)

    #plot rmse evolution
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

    #print results

    print("MLP Regressor Results")
    print(f"Hidden layers: {hidden_layer_sizes}, Activation: {activation}, Solver: {solver}")

    print(f"R²_train: {model.score(X_train, y_train):.3f}")
    print(f"R²_test: {model.score(X_test, y_test):.3f}")
    print(f"R²_upwind_test: {model.score(X_upwind_test, y_upwind_test):.3f}")
    print(f"R²_downwind_test: {model.score(X_downwind_test, y_downwind_test):.3f}")
    print(f"R²_all_data: {model.score(X_all_data, y_all_data):.3f}")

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


def full_analysis(df_numeric_train, df_numeric_test, df_numeric_upwind_test, df_numeric_downwind_test, df_numeric_all_data, SOG_train_std_dev, SOG_train_mean, target_variable,max_null_ratio):

    #clean data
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

    #Spearman correlation
    print(f"\nSpearman correlation with {target_variable}:")
    show_correlation_matrix(df_clean_train, method = 'spearman', target_variable = target_variable)

    # Compute and display ANOVA results
    print("\nANOVA:")
    anova_results = compute_anova(df_clean_train, target=target_variable)
    display(anova_results)

    # Apply and display polynomial regression results
    print("\nPolynomial fit degree 1:")
    polynomial1_model, regression_results1 = linear_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target=target_variable)
    display(regression_results1)

    print("\nPolynomial fit degree 2:")
    polynomial2_model, regression_results2 = linear_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target=target_variable, degree = 2)
    display(regression_results2)

    print("\nPolynomial fit degree 3:")
    polynomial3_model, regression_results3 = linear_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target=target_variable, degree = 3)
    display(regression_results3)

    print("\nPolynomial fit degree 4:")
    polynomial4_model, regression_results4 = linear_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target=target_variable, degree = 4)
    display(regression_results4)


    #this would calculate and print the optimized random forest regression parameters
    """
    #print("\nOptimized Random forest regression:")
    #optimize_random_forest(df_clean_train, SOG_train_std_dev, target = "SOG")
    """

    #Apply and display random forest regression results
    print("\nRandom forest regression:")
    forest_model = random_forest_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, SOG_train_mean, target="SOG")
    
    #Apply and display mlp regression results
    print("\mpl regression:")
    mlp_model = mlp_regression(df_clean_train, df_clean_test, df_clean_upwind_test, df_clean_downwind_test, df_clean_all_data, SOG_train_std_dev, target="SOG")

    return polynomial1_model, polynomial2_model, polynomial3_model, polynomial4_model, forest_model, mlp_model

