import psycopg2
import streamlit as st
import pandas as pd


def get_connection():
    return psycopg2.connect(
        host=st.secrets["postgresql"]["host"],
        database=st.secrets["postgresql"]["database"],
        user=st.secrets["postgresql"]["user"],
        password=st.secrets["postgresql"]["password"],
        port=st.secrets["postgresql"]["port"]
    )
def save_prediction(applicant_data, prediction, approval_probability):

    conn = get_connection()

    try:
        cursor = conn.cursor()

        query = """
            INSERT INTO loan_predictions (
                gender,
                married,
                dependents,
                education,
                self_employed,
                applicant_income,
                coapplicant_income,
                loan_amount,
                loan_amount_term,
                credit_history,
                property_area,
                prediction,
                approval_probability
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s)
            RETURNING id;
        """

        values = (
            applicant_data["Gender"],
            applicant_data["Married"],
            applicant_data["Dependents"],
            applicant_data["Education"],
            applicant_data["Self_Employed"],
            applicant_data["ApplicantIncome"],
            applicant_data["CoapplicantIncome"],
            applicant_data["LoanAmount"],
            applicant_data["Loan_Amount_Term"],
            applicant_data["Credit_History"],
            applicant_data["Property_Area"],
            "Approved" if prediction == "Y" else "Rejected",
            approval_probability
        )

        cursor.execute(query, values)

        prediction_id = cursor.fetchone()[0]

        conn.commit()

        return prediction_id

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()

def get_all_predictions():

    conn = get_connection()

    try:
        cursor = conn.cursor()

        query = """
            SELECT *
            FROM loan_predictions
            ORDER BY created_at DESC;
        """

        cursor.execute(query)

        records = cursor.fetchall()

        columns = [desc[0] for desc in cursor.description]

        df = pd.DataFrame(records, columns=columns)

        cursor.close()

        return df

    finally:
        conn.close()