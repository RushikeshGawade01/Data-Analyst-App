import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid threading issues
import matplotlib.pyplot as plt
import os

def run_regression(df, target: str = None, features: list = None):
    """
    Run linear regression on numeric columns.
    If target is provided, use it. If features are provided, restrict to them.
    """
    # Get numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) < 2:
        return {"error": "Need at least 2 numeric columns for regression"}, None
    
    # Choose target and features
    if target and target in numeric_cols:
        target_col = target
        feature_cols = [c for c in numeric_cols if c != target_col]
    else:
        # default: last numeric as target
        target_col = numeric_cols[-1]
        feature_cols = numeric_cols[:-1]
    if features:
        feature_cols = [c for c in features if c in numeric_cols and c != target_col]
    
    # Remove rows with missing values
    df_clean = df[numeric_cols].dropna()
    
    if len(df_clean) < 10:
        return {"error": "Not enough data points for regression"}, None
    
    X = df_clean[feature_cols]
    y = df_clean[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Metrics
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # Generate plot with all data points (training + test)
    os.makedirs('static', exist_ok=True)
    plt.figure(figsize=(12, 8))
    
    # Get predictions for all data points
    y_train_pred = model.predict(X_train)
    y_all_actual = np.concatenate([y_train.values if hasattr(y_train, 'values') else y_train, 
                                   y_test.values if hasattr(y_test, 'values') else y_test])
    y_all_pred = np.concatenate([y_train_pred, y_pred])
    
    # Plot all training points
    plt.scatter(y_train.values if hasattr(y_train, 'values') else y_train, y_train_pred, 
               alpha=0.6, edgecolors='k', color='#2E86AB', s=60, label=f'Training Points ({len(y_train)})')
    
    # Plot all test points
    plt.scatter(y_test.values if hasattr(y_test, 'values') else y_test, y_pred, 
               alpha=0.8, edgecolors='k', color='#A23B72', s=80, label=f'Test Points ({len(y_test)})')
    
    # Identity line (perfect prediction)
    lims = [min(y_all_actual.min(), y_all_pred.min()), max(y_all_actual.max(), y_all_pred.max())]
    plt.plot(lims, lims, 'r--', lw=3, label='Perfect Prediction', alpha=0.8)
    
    # Highlight exact matches in test set
    mask_equal = np.isclose(y_test.values if hasattr(y_test, 'values') else y_test, y_pred, rtol=0.0, atol=1e-8)
    exact_count = int(mask_equal.sum())
    total_test_points = int(len(y_pred))
    if mask_equal.any():
        plt.scatter((y_test.values if hasattr(y_test, 'values') else y_test)[mask_equal],
                    y_pred[mask_equal], s=120, color='#F18F01', edgecolors='black', 
                    label=f'Exact Matches ({exact_count})', marker='*')
    
    # Enhanced annotations
    plt.text(0.02, 0.98, f"Model Performance:\nR² = {r2:.4f}\nRMSE = {rmse:.4f}\nExact matches: {exact_count}/{total_test_points} ({(exact_count/total_test_points*100 if total_test_points else 0):.1f}%)\nTotal Points: {len(y_all_actual)}",
             transform=plt.gca().transAxes, va='top', ha='left', fontsize=11,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#2E86AB'))
    
    plt.xlabel(f'Actual {target_col}', fontsize=12, fontweight='bold')
    plt.ylabel(f'Predicted {target_col}', fontsize=12, fontweight='bold')
    plt.title(f'Linear Regression: {target_col} Prediction (All Data Points)', fontsize=14, fontweight='bold', pad=20)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_path = 'static/regression_actual_vs_pred.png'
    plt.savefig(plot_path, dpi=120, bbox_inches='tight')
    plt.close()
    
    # Interpretation
    interpretation = generate_regression_interpretation(r2, rmse, model.coef_, feature_cols)
    conclusion = generate_regression_conclusion(r2, rmse, target_col)
    
    results = {
        'target': target_col,
        'features': ', '.join(feature_cols),
        'r2_score': f"{r2:.4f}",
        'rmse': f"{rmse:.4f}",
        'coefficients': dict(zip(feature_cols, [f"{c:.4f}" for c in model.coef_])),
        'intercept': f"{model.intercept_:.4f}",
        'exact_matches': exact_count,
        'exact_match_pct': f"{(exact_count/total_test_points*100 if total_test_points else 0):.1f}%",
        'total_points': len(y_all_actual),
        'training_points': len(y_train),
        'test_points': len(y_test),
        'interpretation': interpretation + ("<br><br><strong>Conclusion:</strong> " + conclusion)
    }
    
    images = [plot_path]
    results['images'] = images
    return results, images

def generate_regression_interpretation(r2, rmse, coefs, features):
    """Generate automatic interpretation of regression results"""
    interpretation = []
    
    # R² interpretation
    if r2 > 0.8:
        interpretation.append(f"✓ Strong fit: The model explains {r2*100:.1f}% of variance in the target variable.")
    elif r2 > 0.5:
        interpretation.append(f"○ Moderate fit: The model explains {r2*100:.1f}% of variance. Consider feature engineering.")
    else:
        interpretation.append(f"✗ Weak fit: The model only explains {r2*100:.1f}% of variance. Linear relationship may be weak.")
    
    # Feature importance
    abs_coefs = np.abs(coefs)
    max_idx = np.argmax(abs_coefs)
    interpretation.append(f"• Most influential feature: '{features[max_idx]}' (coefficient: {coefs[max_idx]:.4f})")
    
    # Direction
    positive = sum(1 for c in coefs if c > 0)
    negative = len(coefs) - positive
    interpretation.append(f"• Feature directions: {positive} positive, {negative} negative relationships")
    
    return "<br>".join(interpretation)

def generate_regression_conclusion(r2, rmse, target_name):
    if r2 > 0.8:
        return f"The model strongly explains '{target_name}' and is suitable for prediction."
    if r2 > 0.5:
        return f"The model moderately explains '{target_name}'. Consider adding features to improve accuracy."
    return f"The linear relationship with '{target_name}' appears weak. Consider non-linear models or more features."