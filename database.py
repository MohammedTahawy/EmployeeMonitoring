import sqlite3
conn = sqlite3.connect('EmployeeMonitoring.db')
cursor = conn.cursor()

# Create events table if it doesn't exist
cursor.execute('''
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER,
    employee_name TEXT,
    event TEXT,
    time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
''')
conn.commit()
conn.close()


# # Connect to SQLite database
# conn = sqlite3.connect('EmployeeMonitoring.db')
# cursor = conn.cursor()
# # Insert event into the database
# cursor.execute('''
# INSERT INTO events (camera_id, person_id, time)
# VALUES (?, ?, ?)
# ''', (2, 'call', 'test'))
# conn.commit()
# # Close the connection
# conn.close()
