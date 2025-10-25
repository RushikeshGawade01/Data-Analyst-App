import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid threading issues
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_nb(df, target: str = None):
    """
    Run Naive Bayes classification.
    If target is provided and exists, use it as the target column; otherwise fall back.
    """
    # Identify target column (explicit, or last categorical)
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if target is None and len(categorical_cols) == 0:
        return {"error": "Need at least one categorical column as target"}
    
    if target is not None and target in df.columns:
        target_col = target
        if df[target_col].dtype not in ['object']:
            # coerce to string labels if numeric target was passed
            ytmp = df[target_col].astype(str)
            df = df.copy()
            df[target_col] = ytmp
            if target_col not in categorical_cols:
                categorical_cols.append(target_col)
    else:
        target_col = categorical_cols[-1]
    
    # Remove target from features
    feature_cols = [col for col in df.columns if col != target_col]
    
    # Clean data (impute, do not drop rows)
    df_clean = df[feature_cols + [target_col]].copy()
    for col in feature_cols:
        if df_clean[col].dtype == 'object':
            mode_val = df_clean[col].astype(str).mode()
            if len(mode_val) > 0:
                df_clean[col].fillna(mode_val[0], inplace=True)
        else:
            df_clean[col].fillna(df_clean[col].median(), inplace=True)
    # Target imputation (categorical)
    if df_clean[target_col].isnull().any():
        tmode = df_clean[target_col].astype(str).mode()
        if len(tmode) > 0:
            df_clean[target_col].fillna(tmode[0], inplace=True)
    
    if len(df_clean) < 10:
        return {"error": "Not enough data points for classification"}
    
    # Encode categorical features
    X = df_clean[feature_cols].copy()
    label_encoders = {}
    
    for col in X.columns:
        if X[col].dtype == 'object':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
    
    # Encode target
    y = df_clean[target_col]
    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y.astype(str))
    
    # Split data - check if stratified splitting is possible
    try:
        # Check if all classes have at least 2 samples for stratified splitting
        unique_classes, class_counts = np.unique(y_encoded, return_counts=True)
        min_class_count = np.min(class_counts)
        
        if min_class_count >= 2:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
            )
        else:
            # Use regular splitting without stratification
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=0.2, random_state=42
            )
    except Exception as e:
        # Fallback to regular splitting if any error occurs
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42
        )
    
    # Train model
    model = GaussianNB()
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    # Get class names
    class_names = target_encoder.classes_
    
    # Classification report
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    
    # Interpretation
    interpretation = generate_nb_interpretation(accuracy, conf_matrix, class_names, report)
    conclusion = generate_nb_conclusion(accuracy)
    
    # Visuals
    os.makedirs('static', exist_ok=True)

    # 1) Confusion matrix heatmap image for neat visual
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                cbar=False, xticklabels=class_names, yticklabels=class_names,
                linewidths=1, linecolor='white')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.title('Confusion Matrix')
    cm_path = 'static/nb_confusion_matrix.png'
    plt.tight_layout()
    plt.savefig(cm_path, dpi=120, bbox_inches='tight')
    plt.close()

    # 2) Per-class F1 bar chart
    f1_scores = {k: v['f1-score'] for k, v in report.items() if k in class_names}
    if f1_scores:
        plt.figure(figsize=(8, 5))
        keys = list(f1_scores.keys())
        vals = [f1_scores[k] for k in keys]
        bars = plt.bar(keys, vals, color='#667eea', edgecolor='black')
        plt.ylim(0, 1)
        plt.ylabel('F1-score')
        plt.title('Per-class F1 Scores')
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, height + 0.02, f"{height:.2f}", ha='center')
        plt.xticks(rotation=20)
        f1_path = 'static/nb_f1_scores.png'
        plt.tight_layout()
        plt.savefig(f1_path, dpi=120, bbox_inches='tight')
        plt.close()
    else:
        f1_path = None

    images = [p for p in [cm_path, f1_path] if p]

    results = {
        'target': target_col,
        'accuracy': f"{accuracy:.4f}",
        'accuracy_pct': f"{accuracy*100:.2f}%",
        'confusion_matrix': conf_matrix.tolist(),
        'class_names': class_names.tolist(),
        'classification_report': report,
        'interpretation': interpretation + ("<br><br><strong>Conclusion:</strong> " + conclusion),
        'images': images
    }
    
    return results

def generate_nb_interpretation(accuracy, conf_matrix, class_names, report):
    """Generate automatic, concise interpretation similar to the requested style."""
    bullets = []

    # 1) Accuracy headline
    acc_pct = accuracy * 100
    if accuracy >= 0.85:
        bullets.append(f"Accuracy: {acc_pct:.0f}% → excellent overall.")
    elif accuracy >= 0.70:
        bullets.append(f"Accuracy: {acc_pct:.0f}% → good overall.")
    else:
        bullets.append(f"Accuracy: {acc_pct:.0f}% → limited; consider improvements.")

    # Safeguards for missing detailed report keys
    per_class = {c: report.get(c, {}) for c in class_names}

    # 2) Per-class recall to mimic "very accurate" vs "misses cases"
    high_recall = [c for c in class_names if per_class.get(c, {}).get('recall', 0) >= 0.90]
    low_recall = [c for c in class_names if per_class.get(c, {}).get('recall', 1) <= 0.60]
    if high_recall:
        bullets.append(f"High recall: {', '.join(high_recall)} (easy to detect).")
    if low_recall:
        bullets.append(f"Low recall: {', '.join(low_recall)} (some cases missed).")

    # 3) Common confusions (top off-diagonal counts)
    try:
        cm = np.array(conf_matrix)
        off_diag = []
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if i != j and cm[i, j] > 0:
                    off_diag.append((cm[i, j], i, j))
        off_diag.sort(reverse=True)
        if off_diag:
            top = off_diag[:2]
            pairs = [f"{class_names[i]} ↔ {class_names[j]}" for _, i, j in top]
            bullets.append(f"Often confused: {', '.join(pairs)}.")
    except Exception:
        pass

    # 4) Reason
    bullets.append("Reason: Naive Bayes assumes independent features; overlapping symptoms/features cause confusion.")

    # 5) Takeaway using extremes
    if high_recall and low_recall:
        bullets.append(f"Takeaway: Works well for {', '.join(high_recall)}, but needs more distinct features to separate {', '.join(low_recall)}.")
    elif high_recall:
        bullets.append(f"Takeaway: Performs strongly for {', '.join(high_recall)}; consider feature engineering for other classes.")
    elif low_recall:
        bullets.append(f"Takeaway: Improve separation for {', '.join(low_recall)} via new features or different models.")

    # Class imbalance hint
    if 'macro avg' in report and 'weighted avg' in report:
        try:
            macro_f1 = report['macro avg']['f1-score']
            weighted_f1 = report['weighted avg']['f1-score']
            if abs(macro_f1 - weighted_f1) > 0.1:
                bullets.append("Note: Class imbalance likely; consider rebalancing techniques.")
        except Exception:
            pass

    return "<br>".join(bullets)

def generate_nb_conclusion(accuracy):
    if accuracy > 0.85:
        return "Naive Bayes provides highly reliable predictions on this dataset."
    if accuracy > 0.7:
        return "Predictions are good overall; consider more features or tuning to improve."
    return "Model performance is limited; try different algorithms or balance classes."