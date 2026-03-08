"""
Passenger Data Generation — 10,000 Realistic Passengers
=========================================================
Generates synthetic but statistically realistic airport data
across 3 terminals with proper arrival distributions.
"""

import os
import sys
import random
import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from passenger_flow.database import create_schema, get_connection


# ── Airport Configuration ─────────────────────────────────────
AIRLINES = {
    "T1-Domestic": ["AA", "DL", "UA", "SW", "B6"],
    "T2-International": ["BA", "LH", "EK", "AF", "SQ"],
    "T3-Mixed": ["QF", "CX", "JL", "NZ", "VS"],
}

AIRCRAFT = {
    "narrow": {"types": ["A320", "B737", "A321", "E190"], "capacity": (150, 220)},
    "wide": {"types": ["B777", "A350", "B787", "A380"], "capacity": (250, 400)},
}

GATES = {
    "T1-Domestic": [f"T1-G{i}" for i in range(1, 16)],
    "T2-International": [f"T2-G{i}" for i in range(1, 12)],
    "T3-Mixed": [f"T3-G{i}" for i in range(1, 14)],
}


def _generate_flights(n_flights=50, seed=42):
    """Generate flight schedule with peak-hour clustering."""
    np.random.seed(seed)
    random.seed(seed)

    flights = []
    base_date = datetime(2025, 3, 15)

    # Distribute flights across day with peaks
    # 30% in morning peak (07-09), 25% in evening peak (17-19), 45% rest
    n_morning = int(n_flights * 0.30)
    n_evening = int(n_flights * 0.25)
    n_rest = n_flights - n_morning - n_evening

    departure_hours = []

    # Morning peak
    departure_hours.extend(np.random.uniform(7, 9, n_morning))
    # Evening peak
    departure_hours.extend(np.random.uniform(17, 19, n_evening))
    # Rest of day
    departure_hours.extend(np.random.uniform(6, 22, n_rest))

    departure_hours.sort()

    # Distribute across terminals: T1 40%, T2 30%, T3 30%
    terminal_probs = [0.40, 0.30, 0.30]
    terminals = np.random.choice(config.TERMINAL_NAMES, n_flights, p=terminal_probs)

    for i, (hour, terminal) in enumerate(zip(departure_hours, terminals)):
        h = int(hour)
        m = int((hour - h) * 60)
        dep_time = base_date.replace(hour=h, minute=m, second=0)

        # International flights tend to be widebody
        if terminal == "T2-International":
            aircraft_cat = np.random.choice(["narrow", "wide"], p=[0.3, 0.7])
        else:
            aircraft_cat = np.random.choice(["narrow", "wide"], p=[0.75, 0.25])

        aircraft_info = AIRCRAFT[aircraft_cat]
        aircraft_type = random.choice(aircraft_info["types"])
        capacity = np.random.randint(*aircraft_info["capacity"])

        airline = random.choice(AIRLINES[terminal])
        flight_id = f"{airline}{np.random.randint(100, 999)}"

        # Ensure unique flight IDs
        while any(f["flight_id"] == flight_id for f in flights):
            flight_id = f"{airline}{np.random.randint(100, 999)}"

        gate = random.choice(GATES[terminal])

        flights.append({
            "flight_id": flight_id,
            "terminal": terminal,
            "gate": gate,
            "departure_time": dep_time.strftime("%H:%M"),
            "aircraft_type": aircraft_type,
            "capacity": capacity,
            "airline": airline,
        })

    return flights


def _generate_passengers(flights, n_passengers=10000, seed=42):
    """Generate passenger records with realistic arrival patterns."""
    np.random.seed(seed)
    random.seed(seed)

    passengers = []
    base_date = datetime(2025, 3, 15)

    # First, compute total capacity and assign passengers proportionally
    total_capacity = sum(f["capacity"] for f in flights)
    load_factors = np.random.uniform(0.72, 0.95, len(flights))

    # Assign passengers to flights based on capacity × load factor
    pax_per_flight = np.array([int(f["capacity"] * lf) for f, lf in zip(flights, load_factors)])

    # Adjust to match total target
    current_total = pax_per_flight.sum()
    if current_total < n_passengers:
        diff = n_passengers - current_total
        idx = np.random.choice(len(flights), diff)
        for i in idx:
            pax_per_flight[i] += 1
    elif current_total > n_passengers:
        diff = current_total - n_passengers
        idx = np.random.choice(len(flights), diff)
        for i in idx:
            if pax_per_flight[i] > 10:
                pax_per_flight[i] -= 1

    for flight, n_pax in zip(flights, pax_per_flight):
        dep_h, dep_m = map(int, flight["departure_time"].split(":"))
        dep_minutes = dep_h * 60 + dep_m

        is_international = "International" in flight["terminal"]

        for _ in range(n_pax):
            # Arrival time: normally distributed before departure
            if is_international:
                arrive_before = np.random.normal(150, 30)  # ~2.5 hrs before
            else:
                arrive_before = np.random.normal(90, 20)  # ~1.5 hrs before

            arrive_before = np.clip(arrive_before, 30, 240)
            arrival_minutes = dep_minutes - arrive_before
            arrival_minutes = max(0, min(arrival_minutes, 1439))

            arr_h = int(arrival_minutes // 60)
            arr_m = int(arrival_minutes % 60)
            arrival_time = f"{arr_h:02d}:{arr_m:02d}"

            # Ticket class distribution
            if is_international:
                ticket_class = np.random.choice(
                    ["economy", "business", "first"], p=[0.78, 0.17, 0.05]
                )
            else:
                ticket_class = np.random.choice(
                    ["economy", "business", "first"], p=[0.85, 0.12, 0.03]
                )

            # Check-in type (online becoming more common)
            checkin_type = np.random.choice(
                ["online", "kiosk", "counter"],
                p=[0.55, 0.25, 0.20]
            )

            # Bag count
            if checkin_type == "online" and ticket_class == "economy":
                bags = np.random.choice([0, 1, 2], p=[0.3, 0.5, 0.2])
            else:
                bags = np.random.choice([0, 1, 2, 3], p=[0.1, 0.35, 0.4, 0.15])

            is_frequent = 1 if np.random.random() < 0.15 else 0

            passengers.append({
                "flight_id": flight["flight_id"],
                "arrival_time": arrival_time,
                "ticket_class": ticket_class,
                "checkin_type": checkin_type,
                "bags": bags,
                "is_frequent": is_frequent,
            })

    return passengers


def _generate_staff_allocation(terminals, scenario="baseline"):
    """Generate hourly staff allocation for each terminal."""
    allocations = []

    # Time slots: 15-minute intervals from 04:00 to 23:00
    for terminal in terminals:
        for hour in range(4, 23):
            for quarter in [0, 15, 30, 45]:
                slot_start = f"{hour:02d}:{quarter:02d}"
                slot_end_m = (quarter + 15) % 60
                slot_end_h = hour if quarter < 45 else hour + 1
                slot_end = f"{slot_end_h:02d}:{slot_end_m:02d}"
                time_slot = f"{slot_start}-{slot_end}"

                # Base staff levels
                if terminal == "T1-Domestic":
                    base_counters, base_security, base_gate = 8, 4, 3
                elif terminal == "T2-International":
                    base_counters, base_security, base_gate = 6, 5, 4
                else:
                    base_counters, base_security, base_gate = 7, 4, 3

                # Scale up during peak hours
                is_morning_peak = 7 <= hour < 9
                is_evening_peak = 17 <= hour < 19

                if is_morning_peak or is_evening_peak:
                    counters = base_counters + 2
                    security = base_security + 1
                    gate_agents = base_gate + 1
                elif 5 <= hour < 7 or 15 <= hour < 17:
                    counters = base_counters + 1
                    security = base_security
                    gate_agents = base_gate
                elif hour >= 21:
                    counters = max(2, base_counters - 3)
                    security = max(2, base_security - 1)
                    gate_agents = max(1, base_gate - 1)
                else:
                    counters = base_counters
                    security = base_security
                    gate_agents = base_gate

                allocation = {
                    "terminal": terminal,
                    "time_slot": time_slot,
                    "checkin_counters": counters,
                    "security_lanes": security,
                    "gate_agents": gate_agents,
                    "scenario": scenario,
                }

                # Optimized scenario: reallocate 2 counters → security during morning peak
                if scenario == "optimized" and is_morning_peak:
                    allocation["checkin_counters"] = counters - config.COUNTERS_TO_REALLOCATE
                    allocation["security_lanes"] = security + config.COUNTERS_TO_REALLOCATE

                allocations.append(allocation)

    return allocations


def generate_all_data():
    """Generate all data and insert into SQLite database."""
    config.ensure_dirs()

    print("=" * 60)
    print("  Passenger Flow — Data Generation")
    print("=" * 60)

    # Create fresh schema
    create_schema()
    conn = get_connection()

    # 1. Flights
    flights = _generate_flights(config.NUM_FLIGHTS)
    flights_df = pd.DataFrame(flights)
    flights_df.to_sql("flights", conn, if_exists="append", index=False)
    print(f"  ✓ {len(flights)} flights generated across {config.NUM_TERMINALS} terminals")

    for t in config.TERMINAL_NAMES:
        n = len(flights_df[flights_df["terminal"] == t])
        print(f"    {t}: {n} flights")

    # 2. Passengers
    passengers = _generate_passengers(flights, config.NUM_PASSENGERS)
    pax_df = pd.DataFrame(passengers)
    pax_df.to_sql("passengers", conn, if_exists="append", index=False)
    print(f"  ✓ {len(passengers)} passengers generated")
    print(f"    Class: {pax_df['ticket_class'].value_counts().to_dict()}")
    print(f"    Check-in: {pax_df['checkin_type'].value_counts().to_dict()}")

    # 3. Staff allocation (baseline + optimized)
    for scenario in ["baseline", "optimized"]:
        allocations = _generate_staff_allocation(config.TERMINAL_NAMES, scenario)
        alloc_df = pd.DataFrame(allocations)
        alloc_df.to_sql("staff_allocation", conn, if_exists="append", index=False)
        print(f"  ✓ {len(allocations)} staff allocation slots ({scenario})")

    conn.close()
    print(f"\n[SAVED] Database → {config.PASSENGER_DB_PATH}")

    return flights_df, pax_df


if __name__ == "__main__":
    generate_all_data()
