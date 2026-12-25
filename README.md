# CARLA · Event-based driving behavior under sober and alcohol conditions

**[Watch Sub4 · 8 seconds](media/sub4-town05-motorcycle.gif)** · [All four scenarios](#scenarios) · [Study design](#study-design) · [Scenario code](Pilot_Sub4.py) · [Run locally](#run-a-client)

I built four CARLA scenarios for a pilot comparing the same drivers under sober and alcohol conditions. Watch the driver approach a motorcycle that stops near a crosswalk.

<p align="center">
  <a href="media/sub4-town05-motorcycle.gif"><img src="media/sub4-town05-motorcycle.gif" alt="Sub4. Driver approaching a stopped motorcycle in the CARLA pilot." width="100%"></a>
</p>

*This eight-second excerpt from a November 9, 2025 Sub4 run shows the driver slowing and stopping behind a scripted motorcycle near a Town05 crosswalk.*

## Reading the stop event

In [Sub4](Pilot_Sub4.py), the client marks `front_vehicle_stop` as the lead vehicle comes to a stop. The event marker is useful for aligning the logs, but the driver may already have started to brake. [Inspect the lead vehicle ID, speed trace and brake input](#measurements-and-logs) before calculating a response time.

## Study design

KAIST Interactive Computing Laboratory (ICLab) undergraduate research internship, 2025–2026. My contributions included implementing CARLA driving scenarios and defining event-level measures of driver behavior.

This repository contains four CARLA clients and a Logitech G29 configuration example.

| Component | Implementation |
| --- | --- |
| Comparison | Within-driver comparison across sober and alcohol conditions in the pilot |
| Apparatus | CARLA driving simulator with a Logitech G29 wheel and pedals |
| Tasks | Follow a lead vehicle, change lanes, and respond to rain |
| Outcomes | Brake onset, headway, lane deviation, signaling, and wiper use |

The four clients document the broader scenario set. The driver’s condition cannot be inferred from this clip.

## Scenarios

| Client | Map | Driving events and tasks |
| --- | --- | --- |
| [Sub1](Pilot_Sub1.py) | Town04 | Route following with passing traffic and location-triggered rain for observing steering, speed, and wiper use. |
| [Sub2](Pilot_Sub2.py) | Town04 | A route with a left lane-change waypoint and staged traffic congestion. |
| [Sub3](Pilot_Sub3.py) | Town01 | The original public pilot with changing rain, lead-vehicle events, and a scripted cyclist. |
| [Sub4](Pilot_Sub4.py) | Town05 | A route with explicit ramp entry, highway exit, lane changes, and a scripted motorcycle braking event. |

Start with **Sub4** for a route that adds highway entry and exit to the examples here. Sub1, Sub2, and Sub4 are based on the November standalone revisions.

## Measurements and logs

The study used vehicle telemetry to define measures for specific driving tasks.

| Task | Example measures derived from telemetry |
| --- | --- |
| Respond to a lead vehicle stopping | Time from the event to brake onset, peak brake input, and following distance |
| Keep or change lanes | Lateral deviation, steering variability, and the time between signaling and starting the maneuver |
| Respond to rain | Wiper activation and its timing relative to the onset of rain |

Each client writes a timestamped CSV to `Logs/` under the working directory. The clients target a nominal 15 Hz simulation-time grid. Use `simulation_timestamp` to align the logged inputs and vehicle state with event markers. Available fields vary by scenario.

### Interpreting a stop event in Sub4

In [Pilot_Sub4.py](Pilot_Sub4.py), the client sets `front_vehicle_stop` when the tracked vehicle's previous speed exceeds 2.0 m/s and its current speed falls below 0.3 m/s. This marks a **stop**, which can occur after the lead vehicle begins to brake.

| Analysis step | CSV fields | Interpretation |
| --- | --- | --- |
| Identify the event | `front_vehicle_stop`, `lead_vehicle_id` | Verify the same vehicle is tracked on both sides of the event. |
| Align samples | `simulation_timestamp` | Use simulation time to compare driver inputs around the event. |
| Inspect the response | `brake`, `throttle`, `speed` | Check whether the driver was already braking when the marker appeared. |

For latency from **brake onset**, define an onset criterion on the `lead_speed_ms` trace and report it with the driver's brake threshold. The stop marker alone does not identify when the driver first had reason to react.

## Run a client

<kbd>Python</kbd> <kbd>CARLA</kbd> <kbd>Pygame</kbd>

1. Start a CARLA server and install its matching Python client. The original clients targeted CARLA 0.9.14. Follow the [CARLA 0.9.14 setup guide](https://carla.readthedocs.io/en/0.9.14/start_quickstart/) and install `pygame`, `numpy`, `networkx`, and `shapely` for the clients and navigation agents.
2. Add the server release's `PythonAPI/carla` directory to `PYTHONPATH` so Python can import `agents.navigation`.
3. Connect one Logitech G29. Copy [`wheel_config.ini.example`](wheel_config.ini.example) to `wheel_config.ini` in your working directory, then verify the axis and button indices for your wheel and pedals. The example shows one G29 mapping.
4. From that directory, run the client for the scenario you want.

```bash
python Pilot_Sub4.py --host 127.0.0.1 --port 2000
```

Use the controls shown in the HUD for the practice sequence in Sub1, Sub2, and Sub4. Once the start prompt appears, press Enter to begin. Sub3 loads directly into its route.

## Attribution

The scripts retain the Intel Labs copyright notice from the [CARLA steering-wheel example](https://github.com/carla-simulator/carla/blob/0.9.14/PythonAPI/examples/manual_control_steeringwheel.py). The [upstream CARLA MIT license](licenses/CARLA-MIT.txt) is included.
