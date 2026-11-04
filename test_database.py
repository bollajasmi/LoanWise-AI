from utils.database import get_connection

try:
    conn = get_connection()
    print("LoanWise AI database connection successful!")

    conn.close()

except Exception as e:
    print("Database connection failed:", e)