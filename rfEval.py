import sys
import math
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from c45 import load_csv
from RandomForest import RandomForest


def accuracy(y_true, y_pred):
    correct = sum(str(a) == str(b) for a, b in zip(y_true, y_pred))
    return correct / len(y_true) if y_true else 0.0


def grid_search_custom(X_train, y_train, X_test, y_test, col_types, n_features, n_rows):
    sqrt_f = max(1, int(math.sqrt(n_features)))
    half_f = max(1, n_features // 2)
    m_values = sorted(set([sqrt_f, half_f, n_features]))

    if n_rows < 100:
        tree_values = [5, 10, 20]
        k_values = [0.5, 0.75, 1.0]
    elif n_rows < 1000:
        tree_values = [10, 25, 50]
        k_values = [0.5, 0.75, 1.0]
    else:
        tree_values = [25, 50, 100]
        k_values = [0.5, 0.75, 1.0]

    best_acc, best_params, best_preds = -1.0, None, None

    for N in tree_values:
        for m in m_values:
            for k in k_values:
                rf = RandomForest(m=m, k=k, N=N)
                rf.fit(X_train, y_train, col_types=col_types)
                preds = rf.predict(X_test)
                acc = accuracy(y_test.tolist(), preds)
                if acc > best_acc:
                    best_acc = acc
                    best_params = {'N': N, 'm': m, 'k': k}
                    best_preds = preds

    return best_acc, best_params, best_preds


def grid_search_sklearn(X_train, y_train, X_test, y_test, n_features, n_rows):
    sqrt_f = max(1, int(math.sqrt(n_features)))
    half_f = max(1, n_features // 2)
    m_values = sorted(set([sqrt_f, half_f, n_features]))

    if n_rows < 100:
        tree_values = [5, 10, 20]
    elif n_rows < 1000:
        tree_values = [10, 25, 50]
    else:
        tree_values = [25, 50, 100]

    best_acc, best_params, best_preds = -1.0, None, None

    for n_estimators in tree_values:
        for max_features in m_values:
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_features=max_features,
                random_state=42
            )
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            acc = accuracy(y_test.tolist(), preds.tolist())
            if acc > best_acc:
                best_acc = acc
                best_params = {'n_estimators': n_estimators, 'max_features': max_features}
                best_preds = preds.tolist()

    return best_acc, best_params, best_preds


def main():
    if len(sys.argv) < 2:
        print("Usage: python rfEval.py <CSVFile> [<outputfilename>]")
        sys.exit(1)

    csv_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "Report.pdf"

    df, col_types, class_col, feature_cols = load_csv(csv_file)
    X = df[feature_cols]
    y = df[class_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train = X_train.reset_index(drop=True)
    X_test  = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test  = y_test.reset_index(drop=True)

    
    X_train_enc = X_train.copy()
    X_test_enc = X_test.copy()
    for col in X_train_enc.columns:
        if X_train_enc[col].dtype == object or str(X_train_enc[col].dtype) == 'category':
            le = LabelEncoder()
            X_train_enc[col] = le.fit_transform(X_train_enc[col].astype(str))
            X_test_enc[col] = le.transform(X_test_enc[col].astype(str))

    X_train_enc = X_train_enc.apply(pd.to_numeric, errors='coerce').fillna(0)
    X_test_enc = X_test_enc.apply(pd.to_numeric, errors='coerce').fillna(0)    

    n_features = len(feature_cols)
    n_rows = len(X_train)

    print(f"Dataset: {csv_file}")
    print(f"Train: {n_rows} rows, Test: {len(X_test)} rows, Features: {n_features}")

    print("\nRunning custom Random Forest grid search...")
    custom_acc, custom_params, custom_preds = grid_search_custom(
        X_train, y_train, X_test, y_test, col_types, n_features, n_rows
    )
    print(f"Best custom RF: accuracy={custom_acc:.4f}, params={custom_params}")

    print("\nRunning sklearn RandomForestClassifier grid search...")
    sklearn_acc, sklearn_params, sklearn_preds = grid_search_sklearn(
        X_train_enc, y_train, X_test_enc, y_test, n_features, n_rows
    )
    print(f"Best sklearn RF: accuracy={sklearn_acc:.4f}, params={sklearn_params}")

    import mlreport

    custom_rf_model = RandomForest(m=custom_params['m'], k=custom_params['k'], N=custom_params['N'])
    custom_rf_model.fit(X_train, y_train, col_types=col_types)

    sklearn_rf_model = RandomForestClassifier(
        n_estimators=sklearn_params['n_estimators'],
        max_features=sklearn_params['max_features'],
        random_state=42
    )
    sklearn_rf_model.fit(X_train_enc, y_train)

    custom_report = mlreport.Report(custom_rf_model, title="Custom Random Forest", model_type="classification", model_params=custom_params)
    custom_report.add_split("test", X_test, y_test, y_pred=custom_preds)
    custom_report.build()

    sklearn_report = mlreport.Report(sklearn_rf_model, title="Sklearn Random Forest", model_type="classification", model_params=sklearn_params)
    sklearn_report.add_split("test", X_test_enc, y_test, y_pred=sklearn_preds)
    sklearn_report.build()

    comparison = mlreport.ComparisonReport(
        reports=[custom_report, sklearn_report],
        title="Random Forest Comparison"
    )
    comparison.build()
    comparison.to_pdf(output_file)

    print(f"\nReport saved to {output_file}")


if __name__ == '__main__':
    main()
