
import streamlit as st
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
from google import genai
from google.genai.errors import ServerError
from streamlit_float import float_init
from utils.database import save_prediction, get_all_predictions

# Load trained model
model = joblib.load("models/loanwise_logistic_model.pkl")
client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)
# Initialize chatbot conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Store the current applicant's prediction details
if "loan_context" not in st.session_state:
    st.session_state.loan_context = None
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

background = pd.read_csv("data/Loan Status Prediction.csv")

X = background.drop(columns=["Loan_ID", "Loan_Status"])

background_transformed = preprocessor.transform(
    X.sample(n=100, random_state=42)
)

explainer = shap.LinearExplainer(
    classifier,
    background_transformed
)

st.set_page_config(
    page_title="LoanWise AI",
    page_icon="🏦",
    layout="wide"
)
float_init()

st.title("🏦 LoanWise AI")
st.subheader("Intelligent Loan Approval Prediction")

st.write("Enter the applicant details below.")

with st.form("loan_application_form"):

    st.header("Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox(
            "Number of Dependents", ["0", "1", "2", "3+"]
        )

    with col2:
        education = st.selectbox(
            "Education", ["Graduate", "Not Graduate"]
        )
        self_employed = st.selectbox(
            "Self Employed", ["Yes", "No"]
        )
        property_area = st.selectbox(
            "Property Area", ["Urban", "Semiurban", "Rural"]
        )

    st.header("Financial Information")

    col3, col4 = st.columns(2)

    with col3:
        applicant_income = st.number_input(
            "Applicant Income (monthly)",
            min_value=0, value=5000
        )
        coapplicant_income = st.number_input(
            "Coapplicant Income (monthly)",
            min_value=0, value=0
        )
        loan_amount = st.number_input(
            "Loan Amount (in thousands)",
            min_value=1, value=150
        )

    with col4:
        loan_term = st.selectbox(
            "Loan Term (months)",
            [12, 36, 60, 120, 180, 240, 300, 360, 480],
            index=7
        )
        credit_history = st.selectbox(
            "Credit History",
            [1.0, 0.0],
            format_func=lambda x: "Good (1)" if x == 1.0 else "Poor (0)"
        )

    submitted = st.form_submit_button(
        "Predict Loan Approval",
        use_container_width=True
    )

    
    if submitted:

        # Create input DataFrame
        input_data = pd.DataFrame([{
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history,
            "Property_Area": property_area
        }])

        # Make prediction
        prediction = model.predict(input_data)[0]

        # Get approval probability
        probabilities = model.predict_proba(input_data)[0]
        approval_probability = probabilities[
            list(model.classes_).index("Y")
        ]
        # Save prediction to PostgreSQL
        try:
            prediction_id = save_prediction(
                input_data.iloc[0].to_dict(),
                prediction,
                round(float(approval_probability) * 100, 2)
            )

            st.success(f"Prediction saved successfully! ID: {prediction_id}")

        except Exception as e:
            st.error(f"Prediction was generated, but could not be saved: {e}")
        input_transformed = preprocessor.transform(input_data)

        shap_values = explainer(input_transformed)

        feature_names = preprocessor.get_feature_names_out()

        grouped_contributions = {}

        for feature, value in zip(feature_names, shap_values.values[0]):

            if feature.startswith("num__"):
                original_name = feature.replace("num__", "", 1)

            elif feature.startswith("cat__"):
                encoded_name = feature.replace("cat__", "", 1)

                original_name = next(
                    (
                        col for col in input_data.columns
                        if encoded_name.startswith(col + "_")
                    ),
                    encoded_name
                )

            grouped_contributions[original_name] = (
                grouped_contributions.get(original_name, 0) + value
            )

        feature_contributions = list(grouped_contributions.items())
        positive_factors = sorted(
            [item for item in feature_contributions if item[1] > 0],
            key=lambda x: x[1],
            reverse=True
        )

        negative_factors = sorted(
            [item for item in feature_contributions if item[1] < 0],
            key=lambda x: x[1]
        )
        # Store applicant details for the chatbot
        st.session_state.loan_context = {
            "prediction": str(prediction),
            "approval_probability": round(
                float(approval_probability) * 100, 2
            ),
            "supporting_factors": [
                (feature, round(float(value), 4))
                for feature, value in positive_factors[:3]
            ],
            "reducing_factors": [
                (feature, round(float(value), 4))
                for feature, value in negative_factors[:3]
            ],
            "applicant_details": {
                column: str(input_data.iloc[0][column])
                for column in input_data.columns
            }
        }

        # Display result
        st.subheader("Loan Prediction Result")

        if prediction == "Y":
            st.success("Loan Status: Likely Approved")
        else:
            st.error("Loan Status: Likely Rejected")

        st.metric(
            "Predicted Approval Probability",
            f"{approval_probability:.2%}"
        )
        st.subheader("Why did the model make this prediction?")
        st.markdown("### Factors supporting approval")

        if positive_factors:
            for feature, value in positive_factors[:3]:
                display_name = feature.replace("_", " ")

                feature_value = input_data.iloc[0][feature]

                if feature == "Credit_History":
                    feature_value = "Good" if feature_value == 1.0 else "Poor"

                st.write(
                    f"✅ **{display_name}: {feature_value}** supports approval"
                )
        else:
            st.write("No features strongly supported approval.")

        st.markdown("### Factors reducing approval likelihood")

        if negative_factors:
            for feature, value in negative_factors[:3]:
                display_name = feature.replace("_", " ")

                feature_value = input_data.iloc[0][feature]

                if feature == "Credit_History":
                    feature_value = "Good" if feature_value == 1.0 else "Poor"

                st.write(
                    f"⚠️ **{display_name}: {feature_value}** reduces approval likelihood"
                )
        else:
            st.write("No features reduced approval likelihood.")

        feature_names = preprocessor.get_feature_names_out()

        shap_explanation = shap.Explanation(
            values=shap_values.values[0],
            base_values=shap_values.base_values[0],
            data=(
                input_transformed.toarray()[0]
                if hasattr(input_transformed, "toarray")
                else input_transformed[0]
            ),
            feature_names=feature_names
        )

        with st.expander("Technical Explanation (SHAP)"):
            fig, ax = plt.subplots()

            shap.plots.waterfall(
                shap_explanation,
                show=False
            )

            st.pyplot(fig)
            plt.close(fig)

        st.info(
            "Disclaimer: LoanWise AI is an educational machine learning "
            "demonstration. Its predictions are based on a limited sample "
            "dataset and should not be treated as actual bank decisions "
            "or financial advice."
        )


# ---------------------------------
# EMI Calculator
# ---------------------------------

st.divider()

st.header("🧮 Loan EMI Calculator")

st.write("Calculate your estimated monthly loan repayment.")

with st.form("emi_calculator_form"):

    loan_amount_emi = st.number_input(
        "Loan Amount (₹)",
        min_value=10000,
        value=1000000,
        step=50000
    )

    annual_interest_rate = st.number_input(
        "Annual Interest Rate (%)",
        min_value=0.0,
        value=8.5,
        step=0.1
    )

    loan_tenure_years = st.number_input(
        "Loan Tenure (Years)",
        min_value=1,
        value=20,
        step=1
    )

    calculate_emi = st.form_submit_button(
        "Calculate EMI",
        use_container_width=True
    )

    if calculate_emi:

        principal = loan_amount_emi
        monthly_rate = annual_interest_rate / (12 * 100)
        total_months = loan_tenure_years * 12

        if monthly_rate == 0:
            emi = principal / total_months
        else:
            emi = (
                principal
                * monthly_rate
                * (1 + monthly_rate) ** total_months
            ) / (
                (1 + monthly_rate) ** total_months - 1
            )

        total_payment = emi * total_months
        total_interest = total_payment - principal

        st.subheader("EMI Calculation Result")

        col1, col2, col3 = st.columns(3)

        col1.metric("Monthly EMI", f"₹{emi:,.2f}")
        col2.metric("Total Interest", f"₹{total_interest:,.2f}")
        col3.metric("Total Payment", f"₹{total_payment:,.2f}")



# ==================================
# LoanWise AI Floating Chatbot
# ==================================

if "chat_open" not in st.session_state:
    st.session_state.chat_open = False

# Floating chat button
button_container = st.container()

with button_container:
    if st.button("💬 Chat with LoanWise AI", key="open_chat"):
        st.session_state.chat_open = not st.session_state.chat_open
        st.rerun()

button_container.float(
    "position: fixed; bottom: 20px; right: 25px; "
    "width: 220px; z-index: 999999;"
)

# Floating chat window
if st.session_state.chat_open:

    chat_container = st.container()

    with chat_container:

        col1, col2 = st.columns([5, 1])

        with col1:
            st.subheader("LoanWise AI Assistant")

        with col2:
            if st.button("✖", key="close_chat"):
                st.session_state.chat_open = False
                st.rerun()

        st.caption("Ask about your loan prediction or loan concepts.")
        st.divider()

        # Display conversation
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        with st.form("loan_chat_form", clear_on_submit=True):
            user_question = st.text_input(
                "Your message",
                placeholder="Ask something..."
            )
            submitted = st.form_submit_button("Send")

        if submitted and user_question.strip():

            st.session_state.messages.append({
                "role": "user",
                "content": user_question
            })

            loan_context = st.session_state.loan_context

            if loan_context:
                context_text = f"""
                Prediction: {loan_context['prediction']}
                Approval probability: {loan_context['approval_probability']}%
                Supporting factors: {loan_context['supporting_factors']}
                Reducing factors: {loan_context['reducing_factors']}
                Applicant details: {loan_context['applicant_details']}
                """
            else:
                context_text = "No loan application submitted yet."

            conversation = "\n".join(
                f"{m['role']}: {m['content']}"
                for m in st.session_state.messages
            )

            prompt = f"""
            You are LoanWise AI Assistant.
            Explain loan concepts in simple language.
            Use the applicant context to explain predictions.
            Do not invent information or guarantee loan decisions.
            These predictions are educational demonstrations only.
            For hypothetical changes to applicant details:
        - Never invent a new approval probability.
        - Never claim to have recalculated a prediction unless the model was actually run again.
        - Explain the likely direction of the effect using available model explanations.
        - SHAP values are contributions, not percentages.
        - Clearly distinguish model explanations from actual predictions.

            Applicant context:
            {context_text}

            Conversation:
            {conversation}

            Answer the latest question clearly.
            """

            try:
                with st.spinner("Thinking..."):
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt
                    )

                answer = response.text or "I couldn't generate a response."

            except ServerError:
                answer = (
                    "Gemini is temporarily unavailable. "
                    "Please try again in a few minutes."
                )

            except Exception as e:
                answer = (
                    f"Sorry, I couldn't reach Gemini. "
                    f"Error: {type(e).__name__}"
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

            st.rerun()

    chat_container.float(
        "position: fixed; bottom: 85px; right: 25px; "
        "width: 380px; max-width: calc(100vw - 35px); "
        "height: 520px; overflow-y: auto; "
        "z-index: 999998; background-color: white; "
        "padding: 15px; border-radius: 15px; "
        "box-shadow: 0 4px 20px rgba(0,0,0,0.20);"
    )

    # ==================================
# LoanWise AI Admin Dashboard
# ==================================

st.divider()

st.header("📊 LoanWise AI Dashboard")

try:
    df = get_all_predictions()

    total = len(df)
    approved = (df["prediction"] == "Approved").sum()
    rejected = (df["prediction"] == "Rejected").sum()

    approval_rate = (
        (approved / total) * 100 if total > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Applications", total)
    col2.metric("Approved", int(approved))
    col3.metric("Rejected", int(rejected))
    col4.metric("Approval Rate", f"{approval_rate:.2f}%")

    st.subheader("Application History")

    status_filter = st.selectbox(
        "Filter by Prediction Status",
        ["All Applications", "Approved", "Rejected"]
    )

    if status_filter == "Approved":
        filtered_df = df[df["prediction"] == "Approved"]

    elif status_filter == "Rejected":
        filtered_df = df[df["prediction"] == "Rejected"]

    else:
        filtered_df = df

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )
    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction History (CSV)",
        data=csv,
        file_name="loanwise_prediction_history.csv",
        mime="text/csv"
    )

except Exception as e:
    st.error(f"Unable to load dashboard: {e}")


