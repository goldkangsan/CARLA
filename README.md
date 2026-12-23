# CARLA driving-simulator pilot

This Logitech G29 client runs a scripted driving scenario in [CARLA](https://carla.org/). It is a public artifact from my KAIST Interactive Computing Laboratory (ICLab) internship work on simulator scenarios and event-level driving behavior (2025–2026).

## What the pilot records

[`Pilot_Sub3.py`](Pilot_Sub3.py) loads Town01 and presents a route with changing rain, surrounding traffic, and scripted events involving a lead vehicle and a cyclist. The client captures vehicle and event data on a nominal 15 Hz simulation-time grid.

| Log fields | Examples |
| --- | --- |
| Driver input | Steering, throttle, brake, wiper level |
| Vehicle motion | Position, velocity, acceleration, lane ID |
| Road and traffic context | Rain, traffic-light state, lead-vehicle state |
| Event markers | Lane invasions, collisions, lead-vehicle stop |

The CSV records simulation time and wall-clock time separately. For event-level analysis, use the simulation timestamp to align control inputs with event markers.

## Run the client

1. Start a CARLA server and install its matching Python client, plus `pygame` and `numpy`. The original setup paths refer to CARLA 0.9.14. Follow the [CARLA 0.9.14 setup guide](https://carla.readthedocs.io/en/0.9.14/start_quickstart/).
2. Make the server release's `PythonAPI/carla` directory available on `PYTHONPATH` so Python can import `agents.navigation`.
3. Connect one Logitech G29. In the working directory, create `wheel_config.ini` with a `[G29 Racing Wheel]` section. Set the integer values for `steering_wheel`, `throttle`, and `brake` to the device's axis indices, and `reverse` and `handbrake` to its button indices.
4. In `Pilot_Sub3.py`, set `log_dir` to a writable location. The original default points to the lab machine's log directory.
5. Launch the client from the directory containing `wheel_config.ini`.

```bash
python Pilot_Sub3.py --host 127.0.0.1 --port 2000
```

The client opens a fullscreen window and writes a timestamped CSV to `log_dir`. The route and spawn coordinates are specific to Town01.

## Attribution

The script retains the Intel Labs copyright and MIT notice from its [CARLA steering-wheel example](https://github.com/carla-simulator/carla/blob/0.9.14/PythonAPI/examples/manual_control_steeringwheel.py).
