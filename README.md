# Studying Alcohol-Related Changes in Driving Behavior with CARLA

KAIST Interactive Computing Laboratory (ICLab) undergraduate research internship, 2025–2026. My contributions included implementing CARLA driving scenarios and defining event-level measures of driver behavior.

## Research question and study design

**How does alcohol consumption affect how the same driver responds to comparable road events?** A simulator makes it possible to repeat events such as a lead vehicle stopping or rain starting while recording exactly when the driver brakes, steers, signals, or operates the wipers.

In the exploratory 2025 pilot, drivers completed the same simulator route in sober and alcohol conditions. The four routes in this repository document the broader scenario set developed for the project. They use a Logitech G29 wheel and pedals and log driver inputs, vehicle state, and event markers for analysis by driving task.

## Sub4 demo

![First-person Town05 driving footage with navigation guidance and a motorcycle ahead](media/sub4-town05-motorcycle.gif)

This eight-second excerpt from a November 9, 2025 Sub4 run shows the driver slowing and stopping behind a scripted motorcycle near a Town05 crosswalk. It illustrates the kind of road event used to study braking responses.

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

## Run a client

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
