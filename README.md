# Car Tracker 2 — Simple Car Simulator, Visualizer, Dataset & Model

█████╗  █████╗ ██████╗     ████████╗██████╗ ███████╗ █████╗ ████████╗
██╔══██╗██╔══██╗██╔══██╗    ╚══██╔══╝██╔══██╗██╔════╝██╔══██╗╚══██╔══╝
███████║███████║██████╔╝       ██║   ██████╔╝█████╗  ███████║   ██║   
██╔══██║██╔══██║██╔══██╗       ██║   ██╔══██╗██╔══╝  ██╔══██║   ██║   
██║  ██║██║  ██║██║  ██║       ██║   ██║  ██║███████╗██║  ██║   ██║   
╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝       ╚═╝   ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝   ╚═╝   

## Overview

This project simulates many simple cars following steering sequences on a procedurally-defined track. It includes a Pygame GUI for visualization, a headless mode to run large simulations and save data, a small ML pipeline (RandomForest) to learn from saved runs, and a prediction engine to find optimal paths on new tracks.

## Quick ASCII graphic

    Start ->    .----.         ____        ____         .----.    <- Finish
                 \  /         /    \______/    \       /  / 
                  \/         /                \     /  / 
                  /\        /                  \   /  / 
                 /  \______/                    \_/  /  
                    [CAR]-->                       [CAR]

## Features

- **Simulator**: Pygame GUI for visualization, headless mode for large-scale runs.
- **Data pipeline**: Save crash/success events to CSV, explore simulation data.
- **Training**: RandomForest classifier (when both success/crash present) or regressor (for progress prediction).
- **Prediction**: Generate new tracks, sample steering paths, score with trained model, find optimal paths.
- **Respawn policies**: Avoid duplicates, random unique, or exploit best path with optional mutation.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Workflow: Simulate → Train → Predict

### 1. Run Simulation (Generate Training Data)

Small GUI run (interactive):
```bash
python3 -m main --num-cars 200 --steps 2000
```

Headless simulation to generate large dataset:
```bash
python3 -m main --num-cars 20000 --steps 5000 --headless --save-data data/sim_data.csv
```

Exploit-best respawn with mutation (recommended for learning):
```bash
python3 -m main --num-cars 120 --steps 800 --headless \
  --steer-gain 0.35 --path-length 40 --speed 1.2 \
  --respawn-policy exploit_best --respawn-mutation 0.05 \
  --save-data data/sim_data_train.csv
```

### 2. Train Model on Collected Data

```bash
python3 -m model --train --data data/sim_data_train.csv --out models/model.joblib
```

The trainer automatically selects:
- **Classifier** if data contains both success and crash labels.
- **Regressor** if data contains only one class (e.g., only crashes). Falls back to predicting progress/steps.

### 3. Predict Best Path on New Track

Find the best steering sequence on a randomly generated new track by sampling 500 candidate paths:

```bash
python3 -m predict --model models/model.joblib --num-candidates 500 --path-length 40
```

With verification (run simulation to test the predicted best path):

```bash
python3 -m predict --model models/model.joblib \
  --num-candidates 500 \
  --path-length 40 \
  --verify \
  --verify-runs 5
```

For more thorough search (slower but better results):

```bash
python3 -m predict --model models/model.joblib --num-candidates 2000 --path-length 40 --verify --verify-runs 10
```

## CLI Parameters — main.py

- `--num-cars` (int, default 500): number of concurrent cars.
- `--steps` (int, default 500): number of simulation steps.
- `--headless` (flag): run without GUI (recommended for large runs).
- `--save-data` (str): path to append simulation event CSV (e.g., `data/sim_data.csv`).
- `--steer-gain` (float, default 0.25): steering responsiveness multiplier. Increase to make cars steer more sharply.
- `--path-length` (int, default 30): length of generated steering sequences.
- `--speed` (float, default 2.0): car movement speed; reduce to make turns easier.
- `--respawn-policy` (str, default `avoid_active`): How to assign new paths when cars respawn:
  - `avoid_active`: pick a random path avoiding currently active paths (reduces immediate duplicates).
  - `random_unique`: pick a new random path (no avoidance).
  - `exploit_best`: copy the historically best path observed, with optional mutation.
- `--respawn-mutation` (float, default 0.0): probability to mutate an exploited path (0.0–1.0). Only used with `exploit_best`.

## CLI Parameters — predict.py

- `--model` (str, default `models/model.joblib`): path to trained model.
- `--num-candidates` (int, default 1000): number of steering paths to sample and score.
- `--path-length` (int, default 40): length of steering sequences to generate.
- `--verify` (flag): run a simulation with the best path found to verify performance.
- `--verify-runs` (int, default 5): number of cars to run in verification simulation.

## GUI Controls

- **Space**: pause/unpause
- **Esc**: exit

Cars are drawn as small circles colored by progress (blue → green approaching finish). Dead cars are red. For very large N, use headless mode.

## Model Training Details

**Classifier** (when both success and crash present):
- Trains RandomForest to predict binary success/failure.
- Features: steering histogram (left, straight, right counts) + track width.

**Regressor** (when only one class):
- Trains RandomForest to predict progress (0–1) or steps.
- Allows meaningful predictions even without success labels.
- Metrics printed: MSE, R².

## Prediction Workflow

1. Loads a trained model (classifier or regressor).
2. Generates a new random track with random waypoints.
3. Samples N candidate steering paths (default 500–2000).
4. Featurizes each path (steering histogram + track width).
5. Scores each with the model.
6. Returns the path with highest score.
7. **Optional**: Runs a verification simulation to test the best path on the new track.

## Tips for Better Results

1. **More training data**: Collect simulation runs on the original track with different parameters. More diverse data → better generalization.
2. **Tune parameters**: Lower `--speed`, increase `--steer-gain`, longer `--path-length` for tighter control.
3. **Exploit-best respawn**: Use `--respawn-policy exploit_best` with small mutation (e.g., 0.05) to discover good paths.
4. **Closed-loop controller**: Consider implementing steering toward track centerline (look-ahead point) for dramatic improvement in completion rates. I can add this if desired.
5. **Multi-track training**: Train on data from multiple track shapes to improve generalization to new tracks.

## Files in This Repository

- `simulator.py` — Track, Car, Simulator classes; simulation loop.
- `gui.py` — Pygame visualization with car sprites and stats overlay.
- `model.py` — Featurization, training, classifier/regressor selection.
- `main.py` — CLI entry point wiring parameters to simulator and GUI.
- `predict.py` — New track generation, path sampling, scoring, and best-path finding.
- `requirements.txt` — Python package dependencies.
- `data/` — recommended folder to store CSV simulation runs.
- `models/` — recommended folder to store trained joblib models.

## Performance Notes

- **Rendering**: Drawing many cars is CPU/GPU intensive. For very large experiments use `--headless`.
- **Simulation**: Python loops over many cars; for extremely large N (20k+) consider vectorization or Cython/Numba.
- **Prediction**: Sampling 2000 paths is fast (~1 second) but prediction scales linearly with candidate count.

## Repository

The repo is initialized with a `develop` branch. Create feature branches and open PRs against `develop`.

## Example Workflow

```bash
# 1. Generate training data (exploit good paths)
python3 -m main --num-cars 100 --steps 1000 --headless \
  --steer-gain 0.35 --path-length 40 --speed 1.2 \
  --respawn-policy exploit_best --respawn-mutation 0.05 \
  --save-data data/training.csv

# 2. Train model
python3 -m model --train --data data/training.csv --out models/my_model.joblib

# 3. Predict best path on new track + verify
python3 -m predict --model models/my_model.joblib \
  --num-candidates 1000 \
  --path-length 40 \
  --verify \
  --verify-runs 10
```

## Future Enhancements

- Closed-loop steering controller (steer toward look-ahead point on track).
- Genetic algorithm to evolve paths (better than random sampling).
- Training on multiple track shapes for better generalization.
- Interactive GUI to visualize candidate paths and scores during prediction.
- Exploit-rate knob: only respawn exploit_best a fraction of the time.

## License

MIT
