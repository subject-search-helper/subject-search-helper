import psycopg2


def get_connection():
    try:
        return psycopg2.connect(
            database="courses",
            user="postgres",
            password="password",
            host="127.0.0.1",
            port=5432,
        )
    except:
        return False

conn = get_connection()
curr = conn.cursor()
curr.execute("SELECT * FROM hosts;")
data = curr.fetchall()
for row in data:
    print(row)
conn.close()