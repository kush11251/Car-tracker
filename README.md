# Car Tracker 2 — Simple Car Simulator, Visualizer, Dataset & Model

█████╗  █████╗ ██████╗     ████████╗██████╗ ███████╗ █████╗ ████████╗
██╔══██╗██╔══██╗██╔══██╗    ╚══██╔══╝██╔══██╗██╔════╝██╔══██╗╚══██╔══╝
███████║███████║██████╔╝       ██║   ██████╔╝█████╗  ███████║   ██║   
██╔══██║██╔══██║██╔══██╗       ██║   ██╔══██╗██╔══╝  ██╔══██║   ██║   
██║  ██║██║  ██║██║  ██║       ██║   ██║  ██║███████╗██║  ██║   ██║   
╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝       ╚═╝   ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝   ╚═╝   

## Overview

This project simulates many simple cars following steering sequences on a procedurally-defined track. It includes a Pygame GUI for visualization, a headless mode to run large simulations and save data, and a small ML pipeline (RandomForest) to learn from saved runs.

## Quick ASCII graphic

    Start ->    .----.         ____        ____         .----.    <- Finish
                 \  /         /    \______/    \       /  / 
                  \/         /                \     /  / 
                  /\        /                  \   /  / 
                 /  \______/                    \_/  /  
                    [CAR]-->                       [CAR]

## Features

- Pygame GUI to watch cars move on the track and a small stats overlay.
- Headless runner for large-scale simulation and CSV export.
- Configurable respawn policies (avoid duplicates, exploit best path, random unique) with optional mutation.
- ML pipeline: trains classifier when both success/crash present; falls back to a regressor on progress/steps otherwise.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## CLI parameters (all)

Run `python -m main --help` to see them live. Summary below:

- `--num-cars` (int, default 500): number of concurrent cars.
- `--steps` (int, default 500): number of simulation steps.
- `--headless` (flag): run without GUI (recommended for large runs).
- `--save-data` (str): path to append simulation event CSV (e.g., `data/sim_data.csv`).
- `--steer-gain` (float, default 0.25): steering responsiveness multiplier.
- `--path-length` (int, default 30): length of generated steering sequences.
- `--speed` (float, default 2.0): car speed; reduce to make turns easier.
- `--respawn-policy` (str, default `avoid_active`): `avoid_active|random_unique|exploit_best`.
- `--respawn-mutation` (float, default 0.0): probability to mutate an exploited path when using `exploit_best`.

## Examples

Small GUI run:

```bash
python -m main --num-cars 200 --steps 2000
```

Headless simulation (save data):

```bash
python -m main --num-cars 20000 --steps 5000 --headless --save-data data/sim_data.csv
```

Exploit-best respawn with slight mutation (recommended to balance exploration/exploitation):

```bash
python -m main --num-cars 120 --steps 800 --headless \
  --steer-gain 0.35 --path-length 40 --speed 1.2 \
  --respawn-policy exploit_best --respawn-mutation 0.05 \
  --save-data data/sim_data_test.csv
```

Train model (auto chooses classifier vs regressor):

```bash
python -m model --train --data data/sim_data.csv --out models/model.joblib
```

## Model behavior

- If both `success` and `crashed` labels are present the trainer builds a RandomForest classifier.
- If only one class exists (e.g., only crashes), the trainer falls back to a RandomForest regressor trained on `progress` (or `steps`). This ensures a model file is produced for analysis even when no successes exist yet.

## GUI controls

- Space: pause/unpause
- Esc: exit

GUI notes: cars are drawn as small circles colored by progress (blue→green). Dead cars are red. For many cars prefer headless.

## Tips to get meaningful success labels

1. Use a closed-loop controller: steering toward a lookahead point on the track centerline dramatically increases completion rates. I can add this if you want.
2. Tune parameters: reduce `--speed` and increase `--steer-gain` for better handling on curves.
3. Use `--respawn-policy exploit_best` with small `--respawn-mutation` (e.g., 0.05) to exploit good paths while maintaining diversity.

## Files in this repo

- `simulator.py` — Track, Car, Simulator.
- `gui.py` — Pygame visualization.
- `model.py` — Featurization and training utilities.
- `main.py` — CLI wiring.
- `requirements.txt` — dependencies.

## Performance

- Rendering many cars is expensive. For very large experiments run headless.
- Simulation loop is pure Python; for extremely large N consider vectorization or numba.

## Repository

The repo has a `develop` branch created at initialization. Use feature branches and PRs.

## Next steps I can implement

- Closed-loop steering controller (recommended) to increase successes.
- Persist best paths between runs, add exploit-rate parameter, or improve GUI overlays (highlighting best paths).

## License

MIT
Car Tracker 2 — Simple Car Simulator, Visualizer, Dataset & Model

This project simulates many simple cars driving on procedurally-generated tracks, visualizes them with a GUI, saves simulation data, and trains a model to predict path success on new tracks.

Features
- Pygame-based GUI that draws the track and all cars (as pixels) and shows basic stats.
- Simulator that runs many cars concurrently and ensures each crashed car receives a unique path not used by any other car.
- Stores simulation data (CSV) and trains a RandomForest model to predict success on new tracks.

Quick start

1. Create a virtual environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip3 install -r requirements.txt
```

2. Run the GUI simulator (small example):

```bash
python3 -m main --num-cars 200 --headless False
```

3. Run a larger headless simulation to generate data and train a model:

```bash
python3 -m main --num-cars 20000 --headless True --save-data data/sim_data.csv
python3 -m model --train --data data/sim_data.csv --out models/model.joblib
```

Notes & tips
- Rendering 20,000 moving sprites can be heavy; headless mode runs the full simulation but skips rendering. GUI draws cars as single pixels for performance.
- The model predicts a binary success/failure label for a path on a given track. It uses simple aggregated features (path steering histogram + basic track stats).

Files of interest
- `simulator.py` — track, car, and simulator logic.
- `gui.py` — pygame visualization and controls.
- `model.py` — dataset utilities and training/prediction functions.
- `main.py` — entrypoint to run simulation (headless or GUI).

License
MIT
