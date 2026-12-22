import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import date, timedelta
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="AI Salary Prediction",
    page_icon="💼",
    layout="wide"
)

# ----------------------------
# Load trained model/artifacts
# ----------------------------
@st.cache_resource
def load_artifacts():
    model = load_model("final_ann_model.keras", compile=False)
    scaler = joblib.load("scaler.pkl")
    encoder = joblib.load("encoder.pkl")
    mlb = joblib.load("mlb.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, scaler, encoder, mlb, feature_columns

try:
    model, scaler, encoder, mlb, feature_columns = load_artifacts()
except Exception as exc:
    st.error("The model or preprocessing files could not be loaded.")
    st.exception(exc)
    st.stop()

EXPERIENCE_MAP = {"EN": 0, "MI": 1, "SE": 2, "EX": 3}
COMPANY_SIZE_MAP = {"S": 0, "M": 1, "L": 2}
EDUCATION_MAP = {"Associate": 0, "Bachelor": 1, "Master": 2, "PhD": 3}

encoder_categories = {
    name: [str(value) for value in values]
    for name, values in zip(encoder.feature_names_in_, encoder.categories_)
}
skill_options = [str(skill) for skill in mlb.classes_]

st.title("💼 AI Salary Prediction")
st.write(
    "Estimate a job's salary in USD using the trained Artificial Neural Network (ANN). "
    "Complete the job details below and select **Predict Salary**."
)
st.info(
    "This model was trained on a specific dataset and predicts salary in USD. "
    "The estimate is not a guaranteed market salary or an employment offer."
)

with st.form("salary_prediction_form"):
    st.subheader("Job and company details")

    col1, col2, col3 = st.columns(3)

    with col1:
        job_title = st.selectbox("Job title", encoder_categories["job_title"])
        experience_level = st.selectbox(
            "Experience level",
            options=["EN", "MI", "SE", "EX"],
            format_func=lambda x: {
                "EN": "Entry-level (EN)",
                "MI": "Mid-level (MI)",
                "SE": "Senior-level (SE)",
                "EX": "Executive (EX)"
            }[x]
        )
        years_experience = st.number_input(
            "Years of experience", min_value=0.0, max_value=60.0,
            value=3.0, step=0.5
        )
        employment_type = st.selectbox(
            "Employment type",
            encoder_categories["employment_type"],
            format_func=lambda x: {
                "FT": "Full-time (FT)", "PT": "Part-time (PT)",
                "CT": "Contract (CT)", "FL": "Freelance (FL)"
            }.get(x, x)
        )

    with col2:
        company_location = st.selectbox(
            "Company location", encoder_categories["company_location"],
            index=encoder_categories["company_location"].index("United States")
            if "United States" in encoder_categories["company_location"] else 0
        )
        employee_residence = st.selectbox(
            "Employee residence", encoder_categories["employee_residence"],
            index=encoder_categories["employee_residence"].index("United States")
            if "United States" in encoder_categories["employee_residence"] else 0
        )
        company_size = st.selectbox(
            "Company size",
            options=["S", "M", "L"],
            format_func=lambda x: {
                "S": "Small (S)", "M": "Medium (M)", "L": "Large (L)"
            }[x],
            index=1
        )
        industry = st.selectbox("Industry", encoder_categories["industry"])

    with col3:
        company_name = st.selectbox("Company name", encoder_categories["company_name"])
        education_required = st.selectbox(
            "Education required",
            options=["Associate", "Bachelor", "Master", "PhD"],
            index=1
        )
        remote_ratio = st.select_slider(
            "Remote work ratio (%)",
            options=[0, 25, 50, 75, 100],
            value=50
        )
        benefits_score = st.slider(
            "Benefits score", min_value=0.0, max_value=10.0,
            value=5.0, step=0.1
        )

    st.subheader("Skills and job posting details")
    skills = st.multiselect(
        "Required skills",
        options=skill_options,
        default=["Python", "SQL"] if "Python" in skill_options and "SQL" in skill_options else []
    )

    col4, col5, col6 = st.columns(3)
    with col4:
        job_description_length = st.number_input(
            "Job description length (characters)",
            min_value=0, max_value=100000, value=2000, step=100
        )
    with col5:
        posting_date = st.date_input("Posting date", value=date.today())
    with col6:
        application_deadline = st.date_input(
            "Application deadline", value=date.today() + timedelta(days=30)
        )

    submitted = st.form_submit_button(
        "Predict Salary", type="primary", use_container_width=True
    )

if submitted:
    application_days = (application_deadline - posting_date).days

    if application_days < 0:
        st.error("Application deadline cannot be earlier than the posting date.")
        st.stop()

    # Ordinal and numeric features follow the notebook's preprocessing.
    base_row = {
        "experience_level": EXPERIENCE_MAP[experience_level],
        "company_size": COMPANY_SIZE_MAP[company_size],
        "remote_ratio": float(remote_ratio),
        "education_required": EDUCATION_MAP[education_required],
        "years_experience": float(years_experience),
        "job_description_length": int(job_description_length),
        "benefits_score": float(benefits_score),
        "posting_month": posting_date.month,
        "posting_day": posting_date.day,
        "posting_dayofweek": posting_date.weekday(),
        "application_days": application_days,
    }

    # MultiLabelBinarizer skill features: skill_<skill>.
    skills_array = mlb.transform([skills])
    skills_frame = pd.DataFrame(
        skills_array,
        columns=[f"skill_{skill}" for skill in mlb.classes_]
    )

    # One-hot encode the same six nominal columns using the fitted encoder.
    nominal_frame = pd.DataFrame([{
        "job_title": job_title,
        "employment_type": employment_type,
        "company_location": company_location,
        "employee_residence": employee_residence,
        "industry": industry,
        "company_name": company_name
    }])

    encoded_array = encoder.transform(nominal_frame)
    encoded_frame = pd.DataFrame(
        encoded_array,
        columns=encoder.get_feature_names_out()
    )

    # Rebuild and order all 130 features exactly as during training.
    input_frame = pd.concat(
        [pd.DataFrame([base_row]), skills_frame, encoded_frame],
        axis=1
    )
    input_frame = input_frame.reindex(columns=feature_columns, fill_value=0)

    # Apply the fitted scaler to the same 11 columns used during training.
    scale_columns = list(scaler.feature_names_in_)
    input_frame = input_frame.astype({column: "float64" for column in scale_columns})
    input_frame.loc[:, scale_columns] = scaler.transform(
        input_frame.loc[:, scale_columns]
    )

    prediction = float(model.predict(input_frame, verbose=0).reshape(-1)[0])

    st.success("Salary prediction completed.")
    st.metric("Estimated annual salary", f"${prediction:,.2f} USD")
    st.caption(
        "Prediction generated by your trained ANN model. "
        "Actual compensation may differ based on market conditions and other factors."
    )

    with st.expander("View prepared model input"):
        st.write(f"Model input shape: {input_frame.shape}")
        st.dataframe(input_frame, use_container_width=True)
