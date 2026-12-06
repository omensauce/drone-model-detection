#!/usr/bin/env python3
"""Run one supervised Tello EDU takeoff, hover recording, and landing."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys
from threading import Thread
import time

from djitellopy import Tello

from autonomous_control import ApiServer, Station, interrupted, stamp


DURATION = 15
MIN_BATTERY = 20
LIFTOFF_TIMEOUT = 4
MIN_RISE_CM = 15


class CaptureTello(Tello):
    def end(self):
        # DJITelloPy also calls end from its destructor after removing session state.
        if not getattr(self, "_capture_closed", False):
            self._capture_closed = True
            super().end()


def wait_for_sensors(station):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        status = station.status()
        error = status["log_error"] or status["video_error"]
        if error:
            raise RuntimeError(error)
        telemetry_age = status["telemetry_age_ms"]
        frame_age = status["frame_age_ms"]
        if telemetry_age is not None and telemetry_age < 1000 and frame_age is not None:
            sample = station.state_response()["sample"]["state"]
            battery = sample.get("bat")
            if battery is not None:
                if battery < MIN_BATTERY:
                    raise RuntimeError(f"Battery {battery}% is below the {MIN_BATTERY}% flight minimum")
                if frame_age < 2000:
                    return sample
        time.sleep(0.05)
    raise RuntimeError("No fresh telemetry and camera frame before takeoff")


def verify_liftoff(station, baseline):
    deadline = time.monotonic() + LIFTOFF_TIMEOUT
    previous = None
    rising_samples = 0
    while time.monotonic() < deadline:
        response = station.state_response()
        sample = response["sample"]
        if sample is not previous and response["sample_age_ms"] < 1000:
            previous = sample
            state = sample["state"]
            rising = any(
                key in baseline and key in state and state[key] - baseline[key] >= MIN_RISE_CM
                for key in ("h", "tof")
            )
            rising_samples = rising_samples + 1 if rising else 0
            if rising_samples >= 2:
                return
        time.sleep(0.05)
    raise RuntimeError("Takeoff was acknowledged but telemetry did not confirm liftoff")


def run_capture(station):
    baseline = wait_for_sensors(station)
    battery = baseline["bat"]
    print(f"Preflight ready, battery {battery}%. Requesting automatic takeoff.", flush=True)
    start = end = failure = landing_error = None
    landed = False
    try:
        station.command({"action": "takeoff"})
        verify_liftoff(station, baseline)
        start = stamp()
        deadline = time.monotonic() + DURATION
        while (remaining := deadline - time.monotonic()) > 0:
            status = station.status()
            if status["log_error"] or status["video_error"]:
                raise RuntimeError(status["log_error"] or status["video_error"])
            if status["telemetry_age_ms"] > 2000 or status["frame_age_ms"] > 3000:
                raise RuntimeError("Telemetry or video stopped updating during hover")
            # Neutral inputs hold position and prevent the SDK inactivity landing.
            with station.command_lock:
                station.drone.send_rc_control(0, 0, 0, 0)
            time.sleep(min(0.5, remaining))
    except (Exception, KeyboardInterrupt) as exc:
        failure = exc
    finally:
        if start:
            end = stamp()
        if station.flight_state != "grounded":
            try:
                station.command({"action": "land"})
                landed = True
            except Exception as exc:
                landing_error = exc
        summary = {
            "liftoff_verified": start is not None,
            "hover_start": start,
            "hover_end": end,
            "hover_seconds": (end["monotonic_ns"] - start["monotonic_ns"]) / 1e9 if start else 0,
            "battery_at_takeoff_percent": battery,
            "landing_acknowledged": landed,
            "flight_error": str(failure) if failure else None,
            "landing_error": str(landing_error) if landing_error else None,
        }
        path = station.directory / "hover.json"
        path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary), flush=True)
    if failure:
        raise failure
    if landing_error:
        raise landing_error
    return summary


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--port", type=int, default=8765)
    options = args.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    Tello.LOGGER.setLevel("WARNING")
    run_id = datetime.now(timezone.utc).strftime("hover-%Y%m%dT%H%M%S.%fZ")
    station = Station(CaptureTello(retry_count=1), options.output / run_id, telemetry_hz=10, frame_hz=1)
    print(f"Recording directory: {station.directory}", flush=True)
    try:
        with ApiServer(("127.0.0.1", options.port), station, None, read_only=True) as server:
            station.start(mission_pads=False)
            thread = Thread(target=server.serve_forever, name="capture_api")
            thread.start()
            print(f"Capture status on http://127.0.0.1:{server.server_port}/v1/status", flush=True)
            try:
                run_capture(station)
            finally:
                server.shutdown()
                thread.join()
    finally:
        station.close()


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Capture ended: {exc or type(exc).__name__}", file=sys.stderr, flush=True)
        sys.exit(1)
