from fastapi import FastAPI, HTTPException,Query
from pydantic import BaseModel
from typing import List
import sqlite3
from datetime import datetime, timedelta

app = FastAPI()

# Updated Pydantic model
class Event(BaseModel):
    event_id: int
    employee_id: int
    employee_name: str
    event: str
    time: str

# Search for smoking events by employee_id
@app.get("/smoking/{employee_id}", response_model=List[Event])
def get_smoking_events(employee_id: int):
    conn = sqlite3.connect("EmployeeMonitoring.db")
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT event_id, employee_id, employee_name, event, time FROM events WHERE event = ? AND employee_id = ?",
            ("smoking cigarette", employee_id)
        )
        rows = cursor.fetchall()
        return [Event(event_id=row[0], employee_id=row[1], employee_name=row[2], event=row[3], time=row[4]) for row in rows]
    finally:
        conn.close()

# Search for using phone events by employee_id
@app.get("/using_phone/{employee_id}", response_model=List[Event])
def get_using_phone_events(employee_id: int):
    conn = sqlite3.connect("EmployeeMonitoring.db")
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT event_id, employee_id, employee_name, event, time FROM events WHERE event = ? AND employee_id = ?",
            ("using phone", employee_id)
        )
        rows = cursor.fetchall()
        return [Event(event_id=row[0], employee_id=row[1], employee_name=row[2], event=row[3], time=row[4]) for row in rows]
    finally:
        conn.close()

# Search for fire events by employee_id
@app.get("/fire/{employee_id}", response_model=List[Event])
def get_fire_events(employee_id: int):
    conn = sqlite3.connect("EmployeeMonitoring.db")
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT event_id, employee_id, employee_name, event, time FROM events WHERE event = ? AND employee_id = ?",
            ("fire", employee_id)
        )
        rows = cursor.fetchall()
        return [Event(event_id=row[0], employee_id=row[1], employee_name=row[2], event=row[3], time=row[4]) for row in rows]
    finally:
        conn.close()

# API endpoint to get attendance report for an employee
@app.get("/attendance_report/{employee_id}")
def get_attendance_report(
    employee_id: int,
    month: int = Query(None, ge=1, le=12),
    year: int = Query(None, ge=2000, le=2100)
):
    now = datetime.now()
    if month is None:
        month = now.month
    if year is None:
        year = now.year

    conn = sqlite3.connect("EmployeeMonitoring.db")
    cursor = conn.cursor()
    try:
        # Get employee name (first found)
        cursor.execute(
            "SELECT employee_name FROM events WHERE employee_id = ? LIMIT 1",
            (employee_id,)
        )
        emp_row = cursor.fetchone()
        if not emp_row:
            return {"employee not found": ""}
        employee_name = emp_row[0]

        cursor.execute("""
            SELECT event_id, employee_id, employee_name, event, time
            FROM events
            WHERE employee_id = ? AND event = 'attend'
              AND strftime('%m', time) = ? AND strftime('%Y', time) = ?
        """, (employee_id, f"{month:02d}", str(year)))
        rows = cursor.fetchall()
        # Map: day -> time
        attendances = {}
        for row in rows:
            day = int(row[4][8:10])
            attend_time = datetime.strptime(row[4], "%Y-%m-%d %H:%M:%S").strftime("%Y-%m-%d %H:%M:%S")
            if day not in attendances or row[4] < attendances[day][1]:
                attendances[day] = (attend_time, row[4])  # Keep earliest time

        # Only up to today if current month/year
        if year == now.year and month == now.month:
            last_day = now.day
        else:
            last_day = (datetime(year, month % 12 + 1, 1) - timedelta(days=1)).day if month != 12 else 31

        report = {}
        for day in range(1, last_day + 1):
            key = f"{day}-{month}-{year}"
            if day in attendances:
                report[key] = attendances[day][0]
            else:
                report[key] = "absent"
        return {
            "employee_id": employee_id,
            "employee_name": employee_name,
            "attendance": report
        }
    finally:
        conn.close()