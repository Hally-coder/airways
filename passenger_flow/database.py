"""
Database Schema — Passenger Flow Simulation
=============================================
SQLite schema for flights, passengers, staff allocation,
and simulation results.
"""

import os
import sys
import sqlite3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def get_connection():
    """Get SQLite connection."""
    return sqlite3.connect(config.PASSENGER_DB_PATH)


def create_schema():
    """Create all tables for the passenger flow simulation."""
    conn = get_connection()
    c = conn.cursor()

    c.executescript("""
        DROP TABLE IF EXISTS simulation_results;
        DROP TABLE IF EXISTS staff_allocation;
        DROP TABLE IF EXISTS passengers;
        DROP TABLE IF EXISTS flights;

        CREATE TABLE flights (
            flight_id       TEXT PRIMARY KEY,
            terminal        TEXT NOT NULL,
            gate            TEXT NOT NULL,
            departure_time  TEXT NOT NULL,
            aircraft_type   TEXT NOT NULL,
            capacity        INTEGER NOT NULL,
            airline         TEXT NOT NULL
        );

        CREATE TABLE passengers (
            pax_id          INTEGER PRIMARY KEY AUTOINCREMENT,
            flight_id       TEXT NOT NULL,
            arrival_time    TEXT NOT NULL,
            ticket_class    TEXT NOT NULL,  -- economy, business, first
            checkin_type    TEXT NOT NULL,  -- counter, kiosk, online
            bags            INTEGER NOT NULL,
            is_frequent     INTEGER DEFAULT 0,
            FOREIGN KEY (flight_id) REFERENCES flights(flight_id)
        );

        CREATE TABLE staff_allocation (
            allocation_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            terminal        TEXT NOT NULL,
            time_slot       TEXT NOT NULL,  -- HH:MM-HH:MM
            checkin_counters INTEGER NOT NULL,
            security_lanes  INTEGER NOT NULL,
            gate_agents     INTEGER NOT NULL,
            scenario        TEXT NOT NULL DEFAULT 'baseline'
        );

        CREATE TABLE simulation_results (
            result_id       INTEGER PRIMARY KEY AUTOINCREMENT,
            pax_id          INTEGER NOT NULL,
            scenario        TEXT NOT NULL DEFAULT 'baseline',
            checkin_start   REAL,
            checkin_wait    REAL,
            checkin_end     REAL,
            security_start  REAL,
            security_wait   REAL,
            security_end    REAL,
            boarding_time   REAL,
            total_time      REAL,
            status          TEXT NOT NULL DEFAULT 'completed',
            missed_flight   INTEGER DEFAULT 0,
            FOREIGN KEY (pax_id) REFERENCES passengers(pax_id)
        );

        CREATE INDEX idx_pax_flight ON passengers(flight_id);
        CREATE INDEX idx_results_scenario ON simulation_results(scenario);
        CREATE INDEX idx_results_pax ON simulation_results(pax_id);
        CREATE INDEX idx_staff_terminal ON staff_allocation(terminal, scenario);
    """)

    conn.commit()
    conn.close()
    print(f"[DB] Schema created at {config.PASSENGER_DB_PATH}")


if __name__ == "__main__":
    config.ensure_dirs()
    create_schema()
