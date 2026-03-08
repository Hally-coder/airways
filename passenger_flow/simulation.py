"""
Discrete-Event Queuing Simulation
====================================
Simulates 10,000 passengers flowing through:
  Check-in → Security → Boarding
with configurable service times and staff allocation.
"""

import os
import sys
import heapq
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from passenger_flow.database import get_connection


class ServiceStation:
    """A multi-server queue with exponential service times."""

    def __init__(self, name: str, n_servers: int, mean_service_time: float):
        self.name = name
        self.n_servers = n_servers
        self.mean_service_time = mean_service_time
        # Track when each server becomes free (min-heap)
        self.server_free_at = [0.0] * n_servers
        heapq.heapify(self.server_free_at)

    def process(self, arrival_time: float, rng: np.random.RandomState) -> dict:
        """
        Process a passenger arriving at arrival_time.
        Returns: service_start, wait_time, service_end
        """
        # Earliest free server
        earliest_free = self.server_free_at[0]

        # Start of service
        service_start = max(arrival_time, earliest_free)
        wait_time = service_start - arrival_time

        # Service duration (exponential)
        service_duration = rng.exponential(self.mean_service_time)
        service_end = service_start + service_duration

        # Update server availability
        heapq.heapreplace(self.server_free_at, service_end)

        return {
            "start": service_start,
            "wait": wait_time,
            "end": service_end,
            "duration": service_duration,
        }

    def reset(self, n_servers: int = None):
        """Reset all servers."""
        if n_servers is not None:
            self.n_servers = n_servers
        self.server_free_at = [0.0] * self.n_servers
        heapq.heapify(self.server_free_at)


def _time_to_minutes(time_str: str) -> float:
    """Convert HH:MM to minutes since midnight."""
    parts = time_str.split(":")
    return int(parts[0]) * 60 + int(parts[1])


def _get_staff_for_time(staff_df: pd.DataFrame, terminal: str,
                         time_minutes: float) -> dict:
    """Look up staff allocation for a given terminal and time."""
    hour = int(time_minutes // 60)
    quarter = int((time_minutes % 60) // 15) * 15

    slot_start = f"{hour:02d}:{quarter:02d}"
    match = staff_df[(staff_df["terminal"] == terminal) &
                     (staff_df["time_slot"].str.startswith(slot_start))]

    if len(match) > 0:
        row = match.iloc[0]
        return {
            "checkin_counters": int(row["checkin_counters"]),
            "security_lanes": int(row["security_lanes"]),
            "gate_agents": int(row["gate_agents"]),
        }

    # Default fallback
    return {"checkin_counters": 6, "security_lanes": 4, "gate_agents": 3}


def _adjust_servers(station, new_count: int):
    """
    Adjust server count without wiping queue state.
    Adds or removes servers while preserving existing busy-server times.
    """
    current = station.n_servers
    if new_count == current:
        return

    if new_count > current:
        # Add idle servers (available now = time 0)
        for _ in range(new_count - current):
            heapq.heappush(station.server_free_at, 0.0)
    else:
        # Remove the least-busy servers (smallest free_at times)
        for _ in range(current - new_count):
            if len(station.server_free_at) > 1:
                heapq.heappop(station.server_free_at)

    station.n_servers = new_count


def simulate_terminal(passengers: pd.DataFrame, flights: pd.DataFrame,
                       staff_df: pd.DataFrame, terminal: str,
                       scenario: str, rng: np.random.RandomState) -> list:
    """
    Simulate all passengers in a terminal flowing through:
    Check-in → Security → Boarding

    Service stations maintain queue state across all passengers.
    Server counts adjust at time-slot boundaries without clearing queues.
    """
    # Get terminal passengers sorted by arrival time
    terminal_flights = flights[flights["terminal"] == terminal]["flight_id"].tolist()
    pax = passengers[passengers["flight_id"].isin(terminal_flights)].copy()
    pax["arrival_minutes"] = pax["arrival_time"].apply(_time_to_minutes)
    pax = pax.sort_values("arrival_minutes")

    if len(pax) == 0:
        return []

    # Get initial staff levels from earliest time slot
    term_staff = staff_df[staff_df["terminal"] == terminal]
    initial_staff = _get_staff_for_time(term_staff, terminal,
                                         pax["arrival_minutes"].min())

    # Create service stations ONCE — they persist across all passengers
    checkin_counter = ServiceStation("Check-in Counter",
                                     initial_staff["checkin_counters"],
                                     config.CHECKIN_COUNTER_TIME)
    checkin_kiosk = ServiceStation("Check-in Kiosk",
                                   max(2, initial_staff["checkin_counters"] // 2),
                                   config.CHECKIN_KIOSK_TIME)
    security = ServiceStation("Security",
                               initial_staff["security_lanes"],
                               config.SECURITY_TIME)

    # Cache flight departure times
    flight_dep_cache = {}
    for _, f in flights.iterrows():
        flight_dep_cache[f["flight_id"]] = _time_to_minutes(f["departure_time"])

    results = []
    last_slot = -1  # Track current 15-min slot for staff adjustments

    for _, p in pax.iterrows():
        arrival = p["arrival_minutes"]
        dep_time = flight_dep_cache.get(p["flight_id"], 720)

        # ── Adjust staffing at time-slot boundaries ──────────
        current_slot = int(arrival // 15)
        if current_slot != last_slot:
            staff = _get_staff_for_time(term_staff, terminal, arrival)
            _adjust_servers(checkin_counter, staff["checkin_counters"])
            _adjust_servers(checkin_kiosk, max(2, staff["checkin_counters"] // 2))
            _adjust_servers(security, staff["security_lanes"])
            last_slot = current_slot

        # ── Stage 1: Check-in ────────────────────────────────
        if p["checkin_type"] == "online":
            # Online check-in: skip the queue, minimal processing
            checkin_result = {"start": arrival, "wait": 0, "end": arrival + 0.5, "duration": 0.5}
        elif p["checkin_type"] == "kiosk":
            checkin_result = checkin_kiosk.process(arrival, rng)
        else:
            checkin_result = checkin_counter.process(arrival, rng)

        # ── Stage 2: Security Screening ──────────────────────
        security_arrival = checkin_result["end"] + rng.uniform(1, 3)  # walk time
        security_result = security.process(security_arrival, rng)

        # Re-screening check
        if rng.random() < config.SECURITY_RESCREEN_RATE:
            rescreen_arrival = security_result["end"]
            rescreen_result = security.process(rescreen_arrival, rng)
            security_result["end"] = rescreen_result["end"]
            security_result["wait"] += rescreen_result["wait"]
            security_result["duration"] += rescreen_result["duration"]

        # ── Stage 3: Boarding ────────────────────────────────
        boarding_opens = dep_time - config.BOARDING_WINDOW
        post_security = security_result["end"]
        boarding_time = max(post_security, boarding_opens)

        # Check if passenger missed the flight
        missed = 1 if post_security > dep_time - 10 else 0  # 10 min buffer
        total_time = boarding_time - arrival

        results.append({
            "pax_id": int(p["pax_id"]) if "pax_id" in p else None,
            "scenario": scenario,
            "checkin_start": checkin_result["start"],
            "checkin_wait": checkin_result["wait"],
            "checkin_end": checkin_result["end"],
            "security_start": security_arrival,
            "security_wait": security_result["wait"],
            "security_end": security_result["end"],
            "boarding_time": boarding_time,
            "total_time": total_time,
            "status": "missed" if missed else "completed",
            "missed_flight": missed,
        })

    return results


def run_simulation(scenario: str = "baseline"):
    """Run full simulation across all terminals."""
    conn = get_connection()

    passengers = pd.read_sql("SELECT * FROM passengers", conn)
    flights = pd.read_sql("SELECT * FROM flights", conn)
    staff = pd.read_sql(
        f"SELECT * FROM staff_allocation WHERE scenario = '{scenario}'", conn
    )

    rng = np.random.RandomState(config.SEED)

    print(f"\n{'=' * 60}")
    print(f"  Simulation — {scenario.upper()} Scenario")
    print(f"{'=' * 60}")
    print(f"  Passengers: {len(passengers)}")
    print(f"  Flights: {len(flights)}")
    print(f"  Terminals: {flights['terminal'].nunique()}")

    all_results = []
    for terminal in config.TERMINAL_NAMES:
        results = simulate_terminal(passengers, flights, staff, terminal, scenario, rng)
        all_results.extend(results)
        n_missed = sum(1 for r in results if r["missed_flight"])
        if results:
            avg_wait = np.mean([r["security_wait"] for r in results])
            print(f"\n  {terminal}:")
            print(f"    Passengers: {len(results)}")
            print(f"    Avg security wait: {avg_wait:.1f} min")
            print(f"    Missed flights: {n_missed}")

    # Save results to database
    results_df = pd.DataFrame(all_results)
    results_df.to_sql("simulation_results", conn, if_exists="append", index=False)
    conn.close()

    # Summary statistics
    print(f"\n  Overall ({scenario}):")
    print(f"    Total passengers simulated: {len(results_df)}")
    print(f"    Avg check-in wait:  {results_df['checkin_wait'].mean():.1f} min")
    print(f"    Avg security wait:  {results_df['security_wait'].mean():.1f} min")
    print(f"    Avg total time:     {results_df['total_time'].mean():.1f} min")
    print(f"    Missed flights:     {results_df['missed_flight'].sum()}")
    print(f"    Max security wait:  {results_df['security_wait'].max():.1f} min")

    return results_df


def run_both_scenarios():
    """Run baseline and optimized scenarios."""
    config.ensure_dirs()

    # Clear previous results
    conn = get_connection()
    conn.execute("DELETE FROM simulation_results")
    conn.commit()
    conn.close()

    baseline = run_simulation("baseline")
    optimized = run_simulation("optimized")

    return baseline, optimized


if __name__ == "__main__":
    run_both_scenarios()
