import psycopg2

try:
    conn = psycopg2.connect(
        host="localhost",
        database="loanwise_db",
        user="postgres",
        password="admin123",
        port="5432"
    )

    print("PostgreSQL connected successfully!")

    conn.close()

except Exception as e:
    print("Connection failed:", e)