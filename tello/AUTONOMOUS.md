# Tello EDU control and recording

## Supervised 15-second capture

From the repository root, run `bash tello/run_tello_hover.sh WIFI_INTERFACE TELLO_SSID`
with your Wi-Fi interface and the drone’s network name. The script connects to
that network, starts a local observation API, and runs one normal
takeoff, hover, and landing. Launch it only when the drone is on a clear, flat
surface and you are ready to supervise the flight. The runner requires fresh
video and telemetry and at least 20% battery. The hover timer starts when
telemetry confirms liftoff. The launcher saves the mission journal under
`tello/runs/supervised-*/` and restores the exact prior network profile by UUID.

## General-purpose station

Connect the PC to the Tello's own Wi-Fi. Charge the drone and start the service
with the drone on the ground. Close the keyboard controller first. The two
programs use the same Tello UDP ports.

```bash
.venv/bin/python tello/autonomous_control.py serve --mission-pads
```

The default rates are 10 Hz for telemetry rows and up to 1 Hz for JPEGs. Use
`--telemetry-hz` and `--frame-hz` to change them. Each launch writes a timestamped
directory under `runs/`. Set `--output` to choose a different parent directory.
Omit `--mission-pads` if you do not use physical Mission Pads. The flag
enables downward pad detection.

## CLI

Run these from a second terminal. Start with status, telemetry, and a frame
while the drone is on the ground.

```bash
.venv/bin/python tello/autonomous_control.py status
.venv/bin/python tello/autonomous_control.py telemetry
.venv/bin/python tello/autonomous_control.py frame sample.jpg
```

Flight commands are explicit. Run the following individually during a supervised
test with room for flight.

```bash
.venv/bin/python tello/autonomous_control.py command takeoff
.venv/bin/python tello/autonomous_control.py command move '{"direction":"forward","cm":20}'
.venv/bin/python tello/autonomous_control.py command stop
.venv/bin/python tello/autonomous_control.py command land
```

For a remote station, keep the Tello PC on the drone's Wi-Fi and connect it to
the remote station via Ethernet or a second adapter. With SSH already set up
on the Tello PC, run this on the remote station and use the same localhost
URLs there.

```bash
ssh -N -L 8765:127.0.0.1:8765 <user>@<tello-pc-lan-address>
curl -fsS http://127.0.0.1:8765/v1/telemetry
```

Alternatively set `TELLO_API_TOKEN` on the server and bind to its LAN address
with `serve --bind <tello-pc-lan-address>` (pass the actual address without
angle brackets). Then send `Authorization: Bearer <token>` on every request.
The CLI reads `TELLO_API_TOKEN` from its environment and accepts
`--url http://<tello-pc-lan-address>:8765` before the subcommand. The CLI uses
only Python's standard library. Direct LAN mode is plain HTTP. Use the SSH
tunnel when the network is shared or untrusted.

## HTTP API

| Method and path | Result |
|---|---|
| `GET /v1/status` | Run ID, rates, command-based flight state, sample ages and recording errors |
| `GET /v1/telemetry` | Latest sample with SDK state fields and its current age |
| `GET /v1/frame.jpg` | Latest saved JPEG with sequence, sample time and age in response headers |
| `POST /v1/command` | JSON request with an `action` and the arguments below |

| Action | Arguments |
|---|---|
| `takeoff`, `land`, `stop` | No arguments. `stop` requests a hover. |
| `move` | `direction` is `left`, `right`, `forward`, `back`, `up` or `down`. `cm` is an integer from 20 to 500. |
| `rotate` | Signed integer `degrees` from −360 to 360, excluding zero. Positive is clockwise. |
| `rc` | Integers `left_right`, `forward_backward`, `up_down` and `yaw` from −100 to 100. Optional `lease_ms` is 100–1000 and defaults to 300. |

For a feedback loop, send successive `rc` setpoints before the lease expires.
For example, while airborne:

```bash
curl -fsS http://127.0.0.1:8765/v1/command \
  -H 'Content-Type: application/json' \
  -d '{"action":"rc","left_right":0,"forward_backward":15,"up_down":0,"yaw":0,"lease_ms":300}'
```

The server sends active RC inputs at up to 20 Hz and sends neutral once when
they expire. An RC response confirms that the server accepted the setpoint.
Discrete commands return after the drone responds. A `409` can indicate a busy
command channel or a command that conflicts with the current flight state.
After an SDK failure (`502`), the station marks the flight state unknown.
Check the drone and use `land` to recover before requesting further movement.
The display of flight state follows acknowledged commands
and may differ from the physical state, for example after an automatic landing.
Press Ctrl+C to shut down the local service and request landing if needed.

## Recorded data

- `telemetry.jsonl` has the host log time and the latest observed sample. Each
  sample has its own UTC and monotonic timestamps. If a state packet has not
  changed, its sample timestamp repeats so stale data can be identified.
- SDK state fields include `pitch`, `roll` and `yaw` in degrees, reported
  acceleration `agx/agy/agz`, velocity `vgx/vgy/vgz` in cm/s, height `h` and
  range `tof` in cm, barometer `baro`, temperature, flight time, and battery.
  The acceleration values retain their native SDK scale.
- `mid` and `x/y/z` describe a Mission Pad ID and pad-relative position in cm.
  Use them only with a detected pad, indicated by a positive `mid`. The SDK
  exposes no global position. Log data retains the reported values.
- `frames.jsonl` indexes the JPEGs relative to the run directory.
  `commands.jsonl` records accepted setpoints, SDK acknowledgments and SDK
  failures. Compare `monotonic_ns` across files within one run. Frame and
  telemetry timestamps reflect sampling on the PC.
