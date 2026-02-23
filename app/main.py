from flask import Flask, request, render_template
import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import numpy as np
from flask_wtf.csrf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import logging
app = Flask(__name__)
logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

#csrf protection (prevents malicious form submissions)
app.config['SECRET_KEY'] = "76556344"
app.config['WTF_CSRF_TIME_LIMIT'] = None

csrf = CSRFProtect(app)

#rate limiting preventing page spam
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

#load the machine learning model
model = joblib.load("models/student_score_model.joblib")
@app.route("/", methods=["GET", "POST"])
@limiter.limit("10 per minute")
def home():
    prediction = None
    study_hrs = social_media_hrs = sleep_hrs = attendance_percent = prt_time_job = None

    if request.method == "POST":
        try:
            study_hrs = float(request.form["study_hrs"])
            social_media_hrs = float(request.form["social_media_hrs"])
            sleep_hrs = float(request.form["sleep_hrs"])
            attendance_percent = float(request.form["attendance_percent"])
            prt_time_job = int(request.form["prt_time_job"])
        except (ValueError, KeyError):
            return render_template("index.html", error="Please enter valid numbers")

        #validate all values and collect errors
        errors = {}

        #pretty self-explanatory
        if not (0 <= study_hrs <= 12):
            errors['error_study'] = "Error: value must be between 0-12"
        if not (0 <= social_media_hrs <= 12):
            errors['error_social'] = "Error: value must be between 0-12"
        if not (0 <= sleep_hrs <= 12):
            errors['error_sleep'] = "Error: value must be between 0-12"
        if not (0 <= attendance_percent <= 100):
            errors['error_attendance'] = "Error: value must be between 0-100%"
        if prt_time_job not in [0, 1]:
            errors['error_job'] = "Error: value must be 0 or 1"

        if errors:
            logger.warning(f"Invalid input received: {errors}")#logs the applications errors

            return render_template("index.html",
                                   **errors,
                                   #these say that if the value is valid, keep it. otherwise, delete the value that was invalid
                                   study_hrs=study_hrs if 'error_study' not in errors else None,
                                   social_media_hrs=social_media_hrs if 'error_social' not in errors else None,
                                   sleep_hrs=sleep_hrs if 'error_sleep' not in errors else None,
                                   attendance_percent=attendance_percent if 'error_attendance' not in errors else None,
                                   prt_time_job=prt_time_job if 'error_job' not in errors else None)

        #only make the prediction if there are no errors
        X = pd.DataFrame([{
            "study_hrs": study_hrs,
            "social_media_hrs": social_media_hrs,
            "sleep_hrs": sleep_hrs,
            "attendance_percent": attendance_percent,
            "prt_time_job": prt_time_job
        }])
        pred = model.predict(X)[0]
        prediction = f"{pred:,.0f}"

        logger.info(
            f"Prediction made | study={study_hrs}, social={social_media_hrs}, "
            f"sleep={sleep_hrs}, attendance={attendance_percent}, "
            f"job={prt_time_job} | predicted_score={prediction}"
        )

    return render_template("index.html",
                         study_hrs=study_hrs,
                         social_media_hrs=social_media_hrs,
                         sleep_hrs=sleep_hrs,
                         attendance_percent=attendance_percent,
                         prt_time_job=prt_time_job,
                         prediction=prediction)

@app.route("/importance", methods=["GET", "POST"])
def importance():

    features = model.feature_names_in_ #feature names saved from the ML model trained, e.g., sleep_hrs, study_hrs
    importances = model.feature_importances_ #importance values, e.g., [0.3, 0.4] up to 1
    importance_percent = importances * 100


    plt.figure() #new empty plot
    plt.bar(features, importance_percent) #main bar chart, features = x, y = importance values
    for i, (feature, importances) in enumerate(zip(features, importance_percent)):
        plt.text(i, importances, f'{importances:.0f}%', ha='center', va='bottom') #shows the values of importances above the bar chart instead as a y values on ticks

    plt.tight_layout(pad=5)
    plt.xticks(rotation=30)
    plt.ylabel("Importance (%)")
    plt.title("Feature Importance for Score Predictions")

    os.makedirs("static/", exist_ok=True)
    plt.savefig("static/feature_importance.png")
    plt.close()

    return render_template(
        "importance.html",
        features=features,
    )


metrics = joblib.load("models/model_metrics.joblib")
@app.route("/model_metrics", methods=["GET", "POST"])
def model_metrics():
    y_test = metrics["y_test"]
    y_pred = metrics["y_pred"]

    plt.figure()
    plt.title("Prediction Accuracy vs. Actual")
    plt.scatter(y_test, y_pred)
    plt.xlabel("Actual (real score)")
    plt.ylabel("Prediction (predicted score)")
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--', label='Perfect prediction') #line for perfect predictions
    plt.legend()

    os.makedirs("static/", exist_ok=True)
    plt.savefig("static/model_metrics.png")
    plt.close()


    return render_template(
        "model_metrics.html"
    )

@app.route("/data_overview", methods=["GET", "POST"])
def data_overview():
    X_full = np.array(metrics["X_full"])
    y_full = metrics["y_full"]
    job_column_index = list(model.feature_names_in_).index('prt_time_job')

    job_filter = request.form.get("job_filter", "all")  #defaults to all

    if job_filter == "yes":
        mask = X_full[:, job_column_index] == 1
        y_filtered = np.array(y_full)[mask]  #apply mask to get filtered scores
    elif job_filter == "no":
        mask = X_full[:, job_column_index] == 0
        y_filtered = np.array(y_full)[mask]
    else:
        y_filtered = y_full  #no filters, use all data

    study_hrs_column = X_full[:, 0]
    avg_study_hrs = study_hrs_column.mean()
    avg_final_score = metrics["avg_final_score"]
    student_count = metrics["student_count"]
    std_studyhrs = metrics["std_studyhrs"]
    part_time_percentage = metrics["part_time_percentage"]

    plt.figure()
    plt.hist(y_filtered, bins=20, edgecolor="black")
    plt.xlabel("Final Score")
    plt.ylabel("Number of Students")
    plt.title("Distribution of Final Scores")

    os.makedirs("static/", exist_ok=True)
    plt.yticks(range(0, int(max(plt.gca().get_ylim())) + 1, 10))
    plt.savefig(f"static/final_score_distribution_{job_filter}.png")
    plt.close()


    return render_template(
        "data_overview.html",
        avg_study_hrs = f"{avg_study_hrs:.0f}",
        student_count = f"{student_count:.0f}",
        avg_final_score = f"{avg_final_score:.0f}",
        std_studyhrs = f"{std_studyhrs:.0f}",
        part_time_percentage = f"{part_time_percentage:.0f}",
        job_filter = job_filter,
    )
logger.info("Application started.")
if __name__ == "__main__":
    app.run(debug=True)