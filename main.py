import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


def load_data(path):
    try:
        df = pd.read_csv(path)
        print("Dataset Loaded Successfully\n")
        print(df.head())
        print("\nColumns:", df.columns.tolist())
        return df
    except Exception as e:
        print("Error loading dataset:", e)
        return None


# ==============================
# 🔍 EDA VISUALIZATION
# ==============================
def visualize_data(df):

    # 1. Histogram of all numeric columns
    df.hist(figsize=(10, 8))
    plt.suptitle("Feature Distributions")
    plt.show()

    # 2. Boxplot (outlier detection)
    plt.figure()
    df.boxplot()
    plt.title("Boxplot of Features")
    plt.xticks(rotation=45)
    plt.show()

    # 3. Correlation Heatmap (without seaborn)
    corr = df.corr()

    plt.figure()
    plt.imshow(corr)
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Correlation Heatmap")
    plt.show()

    # 4. Pairwise Scatter (basic)
    pd.plotting.scatter_matrix(df, figsize=(10, 10))
    plt.suptitle("Scatter Matrix")
    plt.show()


# ==============================
# PREPROCESS
# ==============================
def preprocess_data(df):
    df = df.dropna()

    # Recreate target
    if 'performance_Low' in df.columns and 'performance_Medium' in df.columns:
        df['performance_score'] = 2
        df.loc[df['performance_Medium'] == 1, 'performance_score'] = 1
        df.loc[df['performance_Low'] == 1, 'performance_score'] = 0

        print("\nTarget column created: performance_score")

    return df


def split_data(df):
    X = df.drop(['performance_score'], axis=1)
    y = df['performance_score']

    return train_test_split(X, y, test_size=0.2, random_state=42), X


def train_model(X_train, y_train):
    model = RandomForestRegressor()
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\nModel Performance:")
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("R2 Score:", r2_score(y_test, y_pred))

    return y_pred


# ==============================
# MODEL VISUALIZATION
# ==============================
def plot_results(y_test, y_pred, model, X):
    # Actual vs Predicted
    plt.figure()
    plt.scatter(y_test, y_pred)
    plt.title("Actual vs Predicted")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.show()

    # Feature Importance
    plt.figure()
    plt.barh(X.columns, model.feature_importances_)
    plt.title("Feature Importance")
    plt.show()

    # Error Distribution
    plt.figure()
    plt.hist(y_test - y_pred, bins=20)
    plt.title("Error Distribution")
    plt.show()


# ==============================
# MAIN
# ==============================
def main():
    df = load_data("data/employee_data.csv")
    if df is None:
        return

    # 🔥 Full dataset visualization
    visualize_data(df)

    df = preprocess_data(df)

    result, X_full = split_data(df)
    X_train, X_test, y_train, y_test = result

    model = train_model(X_train, y_train)

    y_pred = evaluate_model(model, X_test, y_test)

    plot_results(y_test, y_pred, model, X_full)


if __name__ == "__main__":
    main()