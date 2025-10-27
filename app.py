import streamlit as st
import pandas as pd
import joblib

# ------------------ Page Config ------------------
st.set_page_config(
    page_title="Placement Prediction App",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Placement Prediction App")
st.write("Predict whether a student will be placed based on academic and aptitude details.")

# ------------------ Load Dataset ------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Placement_Data_Full_Class.csv")
    return df

df = load_data()

# ------------------ Load Pre-trained Model ------------------
@st.cache_resource
def load_model():
    model = joblib.load("best_model.joblib")
    return model

model = load_model()

# ------------------ Sidebar ------------------
st.sidebar.title("Navigation")
menu = st.sidebar.radio("Go to", ["Dashboard", "Predict Placement"])

# ------------------ Dashboard ------------------
if menu == "Dashboard":
    st.header("📊 Dataset Overview")
    st.write("Shape:", df.shape)
    st.dataframe(df.head())

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    st.subheader("Summary Statistics")
    st.write(df.describe())

    if 'status' in df.columns:
        st.subheader("🎯 Placement Distribution")
        st.bar_chart(df['status'].value_counts())

# ------------------ Prediction ------------------
elif menu == "Predict Placement":
    st.header("🧠 Placement Prediction")
    st.info("Enter student details below:")

    # 🔹 Student Name
    student_name = st.text_input("👤 Student Name", placeholder="Enter student's name")

    # 🔹 Input Fields
    gender = st.selectbox("Gender", ["M", "F"])
    ssc_p = st.slider("SSC Percentage", 30, 100, 70)
    ssc_b = st.selectbox("SSC Board", ["Central", "Others"])
    hsc_p = st.slider("HSC Percentage", 30, 100, 70)
    hsc_b = st.selectbox("HSC Board", ["Central", "Others"])
    hsc_s = st.selectbox("HSC Stream", ["Commerce", "Science", "Arts"])
    degree_p = st.slider("Degree Percentage", 30, 100, 65)
    degree_t = st.selectbox("Degree Type", ["Sci&Tech", "Comm&Mgmt", "Others"])
    workex = st.selectbox("Work Experience", ["Yes", "No"])
    etest_p = st.slider("Employability Test (%)", 0, 100, 60)
    specialisation = st.selectbox("MBA Specialisation", ["Mkt&HR", "Mkt&Fin"])
    mba_p = st.slider("MBA Percentage", 30, 100, 65)

    # ✅ Prepare Input Data
    input_data = pd.DataFrame({
        'gender': [gender],
        'ssc_p': [ssc_p],
        'ssc_b': [ssc_b],
        'hsc_p': [hsc_p],
        'hsc_b': [hsc_b],
        'hsc_s': [hsc_s],
        'degree_p': [degree_p],
        'degree_t': [degree_t],
        'workex': [workex],
        'etest_p': [etest_p],
        'specialisation': [specialisation],
        'mba_p': [mba_p]
    })

    # ------------------ Profile Summary Card ------------------
    if student_name:
        st.subheader("📋 Student Profile Summary")
        st.markdown(
            f"""
            <div style="background-color:#f8f9fa; padding:15px; border-radius:10px; border:1px solid #ddd;">
                <h4 style="color:#2c3e50;">👤 {student_name}</h4>
                <ul>
                    <li><b>Gender:</b> {gender}</li>
                    <li><b>SSC %:</b> {ssc_p} ({ssc_b} Board)</li>
                    <li><b>HSC %:</b> {hsc_p} ({hsc_b} Board, Stream: {hsc_s})</li>
                    <li><b>Degree %:</b> {degree_p} ({degree_t})</li>
                    <li><b>MBA %:</b> {mba_p} (Specialisation: {specialisation})</li>
                    <li><b>Employability Test %:</b> {etest_p}</li>
                    <li><b>Work Experience:</b> {workex}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 🔮 Prediction
    if st.button("🔍 Predict"):
        if not student_name.strip():
            st.warning("⚠️ Please enter the student's name before predicting.")
        else:
            try:
                prediction = model.predict(input_data)[0]
                if prediction == 1:
                    st.success(f"🎉 {student_name} is likely to be **PLACED**!")
                else:
                    st.error(f"❌ {student_name} is **NOT PLACED**.")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
