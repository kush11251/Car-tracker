"""Model training and helpers.

Trains a RandomForestClassifier on simple aggregated features extracted from
the path and track: steering histogram + track width (other features may be
added later).
"""
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


def featurize_row(path_str: str, track_width: float):
    # path_str like "0,1,-1,0,..."
    arr = np.array(list(map(int, path_str.split(','))))
    # histogram of steering
    left = np.sum(arr == -1)
    straight = np.sum(arr == 0)
    right = np.sum(arr == 1)
    return [left, straight, right, track_width]


def build_features(df: pd.DataFrame):
    X = []
    for _, row in df.iterrows():
        f = featurize_row(row['path'], row.get('track_width', 40.0))
        X.append(f)
    X = np.array(X)
    y = df['crashed'].astype(int).values
    return X, y


def train(data_csv: str, out_model: str = 'models/model.joblib'):
    try:
        df = pd.read_csv(data_csv)
    except FileNotFoundError:
        raise SystemExit(f"Data file not found: {data_csv}\nRun the simulator first to generate data (e.g. `python -m main --num-cars 20000 --headless True --save-data data/sim_data.csv`)" )
    # ensure dataset contains both success/crash classes
    if 'success' not in df.columns:
        # create success label from crashed if missing
        df['success'] = (df.get('crashed', 0) == 0).astype(int)
    X, y = build_features(df)
    if len(set(y.tolist())) < 2:
        raise SystemExit(f"Training requires at least two classes in data (both success and crash). Found classes: {set(y.tolist())}. Try generating more diverse simulation data.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
    clf = RandomForestClassifier(n_estimators=50, random_state=1, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print(classification_report(y_test, preds))
    joblib.dump(clf, out_model)
    print(f"Model saved to {out_model}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--data', type=str, help='CSV of simulation data')
    parser.add_argument('--out', type=str, default='models/model.joblib')
    args = parser.parse_args()
    if args.train:
        if not args.data:
            raise SystemExit('Provide --data path')
        train(args.data, args.out)


if __name__ == '__main__':
    main()
