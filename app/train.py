

import pandas as pd


df = pd.read_csv("C:/Users/harri/OneDrive/Desktop/student_prediction_project/app/data/student_data.csv")
df["prt_time_job"] = df["prt_time_job"].map({"Yes": 1, "No": 0}) #here is where yes/nos are converted to 1 and 0 respectively so the model can learn from it. yes/no doesn't work by default.

print(df.head()) #df means dataframe
print(df.columns)

X = df[["study_hrs", "social_media_hrs", "sleep_hrs", "attendance_percent", "prt_time_job"]] #X is the inputs we provide the model
y = df["final_score"] #y is the target: the final exam score
print(X.head())
print(y.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 30) # 0.2 means 20% of the data is for testing, 80% is for training
#train_test_split randomly splits the dataset into two groups

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
#

from sklearn.ensemble import RandomForestRegressor

#the random forest regressor algorithm uses decision trees voting together
model = RandomForestRegressor(
    n_estimators = 1000, #this is the number of trees. more trees generally mean a better prediction
    random_state = 30, #allows reproducing the random result (seed #)
    n_jobs = -1 #num of cpu cores which is all
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
for score in y_pred[:5]:
    print(f"{score:,.1f}")

import joblib
joblib.dump(model, "models/student_score_model.joblib")

from sklearn.metrics import r2_score, mean_absolute_error
y_pred = model.predict(X_test)
metrics = { #creates a dictionary storing r^2 score, mean absolute error, list of actual scores, and list of predicted scores.
    "r2": r2_score(y_test, y_pred),
    "mae": mean_absolute_error(y_test, y_pred),
    "y_test": y_test.tolist(),
    "y_full": df["final_score"].tolist(),
    "y_pred": y_pred.tolist(),
    "X_test": X_test.values.tolist(),
    "X_full": X.values.tolist(),
    "student_count": len(df),
    "avg_final_score": df["final_score"].mean(),
    "std_studyhrs": df["study_hrs"].std(),
    "part_time_percentage": df["prt_time_job"].mean() * 100,

}
print("Mean Absolute Error:", f"{metrics["mae"]:.1f}")
print("R2 Score:", f"{metrics["r2"]:.1f}")
joblib.dump(metrics, "models/model_metrics.joblib")




