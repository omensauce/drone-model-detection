#!/usr/bin/env python3
"""Tello EDU telemetry recorder, HTTP controller, and command-line client."""

import argparse
from datetime import datetime, timezone
from getpass import getpass
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
from math import isfinite
import os
from pathlib import Path
import signal
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


MOVE_DIRECTIONS = {"left", "right", "forward", "back", "up", "down"}
RC_CHANNELS = ("left_right", "forward_backward", "up_down", "yaw")
ACTION_FIELDS = {
    "takeoff": (),
    "land": (),
    "stop": (),
    "move": ("direction", "cm"),
    "rotate": ("degrees",),
    "rc": (*RC_CHANNELS, "lease_ms"),
}
RC_PERIOD = 0.05
IDLE_CHANNELS = (0, 0, 0, 0)


class RequestError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def stamp():
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "monotonic_ns": time.monotonic_ns(),
    }


def age_ms(sample):
    if sample is None:
        return None
    return round((time.monotonic_ns() - sample["monotonic_ns"]) / 1_000_000, 1)


def bounded_int(payload, name, low, high):
    value = payload.get(name)
    if type(value) is not int or not low <= value <= high:
        raise RequestError(400, f"{name} must be an integer in [{low}, {high}]")
    return value


class Station:
    def __init__(self, drone, directory, telemetry_hz, frame_hz):
        self.drone = drone
        self.directory = directory
        self.telemetry_hz = telemetry_hz
        self.frame_hz = frame_hz
        self.stop_event = threading.Event()
        self.command_lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.workers = []
        self.logs = {}
        self.telemetry = None
        self.snapshot = None
        self.video_error = None
        self.log_error = None
        self.flight_state = "grounded"
        self.rc_channels = IDLE_CHANNELS
        self.rc_until = 0
        self.rc_active = False
        self.command_in_progress = threading.Event()

    def start(self, mission_pads):
        self.directory.mkdir(parents=True)
        (self.directory / "frames").mkdir()
        for name in ("telemetry", "frames", "commands"):
            self.logs[name] = (self.directory / f"{name}.jsonl").open("x", encoding="utf-8")
        self.drone.connect()
        if mission_pads:
            self.drone.enable_mission_pads()
            self.drone.set_mission_pad_detection_direction(0)
        self.launch(self.sample_telemetry)
        self.launch(self.sample_video)
        self.launch(self.send_rc)

    def launch(self, function):
        thread = threading.Thread(target=function, name=function.__name__)
        thread.start()
        self.workers.append(thread)

    def append(self, name, record):
        with self.log_lock:
            try:
                self.logs[name].write(json.dumps(record, allow_nan=False) + "\n")
                self.logs[name].flush()
            except OSError as exc:
                self.report_log_error(exc)

    def report_log_error(self, exc):
        if self.log_error is None:
            self.log_error = str(exc)
            print(f"Logging error: {exc}", file=sys.stderr, flush=True)

    def sample_telemetry(self):
        previous_state = None
        while not self.stop_event.is_set():
            state = self.drone.get_current_state()
            if state and state is not previous_state:
                previous_state = state
                self.telemetry = {
                    **stamp(),
                    "state": {
                        name: value
                        for name, value in state.items()
                        if not isinstance(value, float) or isfinite(value)
                    },
                }
            if self.telemetry:
                self.append("telemetry", {**stamp(), "sample": self.telemetry})
            self.stop_event.wait(1 / self.telemetry_hz)

    def sample_video(self):
        from PIL import Image
        from io import BytesIO

        try:
            with self.command_lock:
                if self.stop_event.is_set():
                    return
                self.drone.streamon()
            reader = self.drone.get_frame_read(with_queue=True, max_queue_len=1)
            index = 0
            while not self.stop_event.is_set():
                frame = reader.frame
                if frame is not None:
                    index += 1
                    record = {**stamp(), "sequence": index, "path": f"frames/{index:06d}.jpg"}
                    buffer = BytesIO()
                    Image.fromarray(frame).save(buffer, format="JPEG", quality=85)
                    jpeg = buffer.getvalue()
                    path = self.directory / record["path"]
                    temporary = path.with_suffix(".tmp")
                    try:
                        temporary.write_bytes(jpeg)
                        temporary.replace(path)
                    except OSError as exc:
                        self.report_log_error(exc)
                        return
                    self.append("frames", record)
                    self.snapshot = (record, jpeg)
                if reader.stopped or not reader.worker.is_alive():
                    raise RuntimeError("Video decoder stopped")
                self.stop_event.wait(1 / self.frame_hz)
        except Exception as exc:
            self.video_error = str(exc)
            print(f"Video unavailable: {exc}", file=sys.stderr, flush=True)

    def send_rc(self):
        while not self.stop_event.wait(RC_PERIOD):
            if not self.command_lock.acquire(blocking=False):
                continue
            try:
                if self.flight_state != "airborne":
                    continue
                telemetry_age = age_ms(self.telemetry)
                fresh = telemetry_age is not None and telemetry_age <= 2000
                active = time.monotonic() < self.rc_until and fresh and not self.log_error
                channels = self.rc_channels if active else IDLE_CHANNELS
                if self.rc_active or channels != IDLE_CHANNELS:
                    self.drone.send_rc_control(*channels)
                    self.rc_active = channels != IDLE_CHANNELS
            except OSError as exc:
                print(f"RC send failed: {exc}", file=sys.stderr, flush=True)
            finally:
                self.command_lock.release()

    def state_response(self):
        sample = self.telemetry
        return {"sample": sample, "sample_age_ms": age_ms(sample)}

    def status(self):
        snapshot = self.snapshot
        return {
            "flight_state": self.flight_state,
            "command_in_progress": self.command_in_progress.is_set(),
            "telemetry_age_ms": age_ms(self.telemetry),
            "frame_age_ms": age_ms(snapshot[0] if snapshot else None),
            "video_error": self.video_error,
            "log_error": self.log_error,
            "run_id": self.directory.name,
            "telemetry_hz": self.telemetry_hz,
            "frame_hz": self.frame_hz,
        }

    def command(self, payload):
        from djitellopy import TelloException

        action = payload.get("action")
        if not isinstance(action, str) or action not in ACTION_FIELDS:
            raise RequestError(400, "Unknown action")
        if payload.keys() - {"action", *ACTION_FIELDS[action]}:
            raise RequestError(400, "Unexpected command fields")
        if action == "move":
            direction = payload.get("direction")
            if not isinstance(direction, str) or direction not in MOVE_DIRECTIONS:
                raise RequestError(400, "Invalid move direction")
            bounded_int(payload, "cm", 20, 500)
        elif action == "rotate":
            value = bounded_int(payload, "degrees", -360, 360)
            if value == 0:
                raise RequestError(400, "degrees must be nonzero")
        elif action == "rc":
            channels = tuple(bounded_int(payload, channel, -100, 100) for channel in RC_CHANNELS)
            lease = bounded_int(payload, "lease_ms", 100, 1000) if "lease_ms" in payload else 300
        if not self.command_lock.acquire(blocking=False):
            raise RequestError(409, "Command channel busy")
        started = stamp()
        self.command_in_progress.set()
        try:
            if self.stop_event.is_set():
                raise RequestError(503, "Station shutting down")
            if self.log_error and action not in ("land", "stop"):
                raise RequestError(503, "Recording failed; land and stop are available")
            if action in ("takeoff", "move", "rotate", "rc"):
                age = age_ms(self.telemetry)
                if age is None or age > 2000:
                    raise RequestError(503, "No recent telemetry")
            if action == "rc":
                if self.flight_state != "airborne":
                    raise RequestError(409, "RC requires acknowledged takeoff")
                self.rc_channels = channels
                self.rc_until = time.monotonic() + lease / 1000
                result = {"outcome": "setpoint_accepted", "lease_ms": lease}
            else:
                self.execute_discrete(action, payload)
                result = {"outcome": "acknowledged", "flight_state": self.flight_state}
            self.append("commands", {**stamp(), "started": started, "request": payload, **result})
            return result
        except (OSError, TelloException) as exc:
            self.flight_state = "unknown"
            self.rc_until = 0
            self.append("commands", {
                **stamp(), "started": started, "request": payload, "outcome": "failed", "error": str(exc),
            })
            raise RequestError(502, str(exc)) from exc
        finally:
            self.command_in_progress.clear()
            self.command_lock.release()

    def execute_discrete(self, action, payload):
        if action == "takeoff" and self.flight_state != "grounded":
            raise RequestError(409, "Takeoff requires grounded state")
        if action in ("move", "rotate") and self.flight_state != "airborne":
            raise RequestError(409, "Movement requires acknowledged takeoff")
        self.rc_until = 0
        if self.rc_active:
            self.drone.send_rc_control(*IDLE_CHANNELS)
            self.rc_active = False
        if action == "takeoff":
            self.flight_state = "unknown"
            self.drone.takeoff()
            self.flight_state = "airborne"
        elif action == "land":
            self.flight_state = "unknown"
            self.drone.land()
            self.flight_state = "grounded"
        elif action == "stop":
            self.drone.send_control_command("stop")
        elif action == "move":
            self.drone.move(payload["direction"], payload["cm"])
        elif action == "rotate":
            degrees = payload["degrees"]
            if degrees > 0:
                self.drone.rotate_clockwise(degrees)
            else:
                self.drone.rotate_counter_clockwise(-degrees)

    def close(self):
        self.stop_event.set()
        for thread in self.workers:
            thread.join()
        try:
            with self.command_lock:
                if self.flight_state == "unknown":
                    self.drone.land()
        except Exception as exc:
            print(f"Could not confirm landing during shutdown: {exc}", file=sys.stderr)
        finally:
            try:
                self.drone.end()
            finally:
                for log in self.logs.values():
                    log.close()


class ApiServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, address, station, token, *, read_only=False):
        self.station = station
        self.token = token
        self.read_only = read_only
        super().__init__(address, ApiHandler)


class ApiHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def log_message(self, *args):
        pass

    def respond(self, status, content, content_type="application/json", headers=None):
        if content_type == "application/json":
            content = json.dumps(content, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(content)

    def authorize(self):
        if not self.server.token:
            host = self.headers.get("Host", "").split(":", 1)[0].lower()
            if not host or (host != "localhost" and host != self.server.server_address[0]):
                raise RequestError(403, "Use the station's loopback address")
            return
        authorization = self.headers.get("Authorization", "").encode()
        expected = f"Bearer {self.server.token}".encode()
        if not compare_digest(authorization, expected):
            raise RequestError(401, "Bearer token required")

    def do_GET(self):
        try:
            self.authorize()
            station = self.server.station
            if self.path == "/v1/status":
                self.respond(200, station.status())
            elif self.path == "/v1/telemetry":
                self.respond(200, station.state_response())
            elif self.path == "/v1/frame.jpg":
                snapshot = station.snapshot
                if snapshot is None:
                    raise RequestError(503, "No saved frame available")
                record, jpeg = snapshot
                self.respond(200, jpeg, "image/jpeg", {
                    "X-Frame-Sequence": record["sequence"],
                    "X-Sampled-At": record["utc"],
                    "X-Sampled-Monotonic-Ns": record["monotonic_ns"],
                    "X-Frame-Age-Ms": age_ms(record),
                })
            else:
                raise RequestError(404, "Unknown endpoint")
        except RequestError as exc:
            self.respond(exc.code, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        try:
            self.authorize()
            if self.path != "/v1/command":
                raise RequestError(404, "Unknown endpoint")
            if self.server.read_only:
                raise RequestError(403, "The local hover test owns flight commands")
            if self.headers.get_content_type() != "application/json":
                raise RequestError(415, "Use application/json")
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError
            except (ValueError, TimeoutError) as exc:
                raise RequestError(400, "Expected a JSON object up to 4096 bytes") from exc
            self.respond(200, self.server.station.command(payload))
        except RequestError as exc:
            self.respond(exc.code, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass


def serve(args):
    from djitellopy import Tello

    if not (0 < args.frame_hz < args.telemetry_hz <= 20):
        raise ValueError("Use 0 < frame-hz < telemetry-hz <= 20")
    if not IPv4Address(args.bind).is_loopback and not args.token:
        raise ValueError("Set TELLO_API_TOKEN for a non-loopback bind")
    Tello.LOGGER.setLevel("WARNING")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    station = Station(Tello(host=args.drone, retry_count=1), args.output / name,
                      args.telemetry_hz, args.frame_hz)
    try:
        with ApiServer((args.bind, args.port), station, args.token) as server:
            station.start(args.mission_pads)
            print(f"Listening on http://{args.bind}:{server.server_port} | Recording to {station.directory}",
                  flush=True)
            server.serve_forever()
    finally:
        station.close()


def client(args):
    if args.mode == "command":
        endpoint = "command"
        payload = json.loads(args.payload)
        if not isinstance(payload, dict):
            raise ValueError("Command payload must be a JSON object")
        data = json.dumps({**payload, "action": args.action}, allow_nan=False).encode()
    else:
        endpoint = "frame.jpg" if args.mode == "frame" else args.mode
        data = None
    headers = {"Content-Type": "application/json"} if data else {}
    if args.token:
        headers["Authorization"] = f"Bearer {args.token}"
    request = Request(f"{args.url.rstrip('/')}/v1/{endpoint}", data=data, headers=headers)
    try:
        with urlopen(request, timeout=25) as response:
            if args.mode == "frame":
                with args.file.open("xb") as destination:
                    destination.write(response.read())
                print(args.file)
            else:
                print(json.dumps(json.load(response), indent=2))
    except HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc


def interrupted(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="CLI target URL")
    parser.add_argument("--prompt-token", action="store_true", help="Prompt for the API token")
    modes = parser.add_subparsers(dest="mode", required=True)
    server = modes.add_parser("serve", help="Connect to a Tello and serve the API")
    server.add_argument("--bind", default="127.0.0.1", help="IPv4 address to listen on")
    server.add_argument("--port", type=int, default=8765)
    server.add_argument("--drone", default="192.168.10.1")
    server.add_argument("--output", type=Path, default=Path("runs"))
    server.add_argument("--telemetry-hz", type=float, default=10)
    server.add_argument("--frame-hz", type=float, default=1)
    server.add_argument("--mission-pads", action="store_true", help="Enable downward Mission Pad detection")
    modes.add_parser("status", help="Show service and sensor status")
    modes.add_parser("telemetry", help="Read the latest telemetry")
    image = modes.add_parser("frame", help="Download the latest logged JPEG")
    image.add_argument("file", type=Path)
    cmd = modes.add_parser("command", help="Send a command to the station")
    cmd.add_argument("action", choices=("takeoff", "land", "stop", "move", "rotate", "rc"))
    cmd.add_argument("payload", nargs="?", default="{}", help="JSON object with command arguments")
    args = parser.parse_args()
    args.token = getpass("API token: ") if args.prompt_token else os.environ.get("TELLO_API_TOKEN")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        (serve if args.mode == "serve" else client)(args)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
