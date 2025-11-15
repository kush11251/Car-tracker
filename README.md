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
pip install -r requirements.txt
```

2. Run the GUI simulator (small example):

```bash
python -m main --num-cars 200 --headless False
```

3. Run a larger headless simulation to generate data and train a model:

```bash
python -m main --num-cars 20000 --headless True --save-data data/sim_data.csv
python -m model --train --data data/sim_data.csv --out models/model.joblib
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
