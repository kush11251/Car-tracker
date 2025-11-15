"""Predict the best path on a new track using a trained model.

This script:
1. Generates a new track.
2. Samples many random steering paths.
3. Scores each path using the trained model.
4. Identifies and displays the best path.
5. Optionally, runs a simulation with the best path to verify it.
"""
import argparse
import random
import joblib
import numpy as np
from simulator import Simulator, Track
from model import featurize_row


def generate_new_track():
    """Generate a new procedural track different from the default."""
    random.seed(None)  # use current time as seed for variety
    w, h = 800, 600
    
    # Generate multiple track shapes randomly
    num_waypoints = random.randint(4, 8)
    points = []
    
    # start and end fixed
    points.append((50, h // 2))
    
    # intermediate waypoints
    for i in range(1, num_waypoints - 1):
        x = 50 + (w - 100) * i / (num_waypoints - 1)
        y = random.randint(h // 4, 3 * h // 4)
        points.append((x, y))
    
    # end
    points.append((w - 50, h // 2))
    
    track = Track(center=points, width=40.0)
    return track


def featurize_path(path_tuple, track_width=40.0):
    """Featurize a path tuple using the same logic as model.py."""
    path_str = ",".join(map(str, path_tuple))
    return featurize_row(path_str, track_width)


def predict_best_path(model_path: str, num_candidates: int = 1000, path_length: int = 40):
    """
    Generate a new track, sample candidate paths, and score them with the trained model.
    
    Args:
        model_path: path to trained joblib model
        num_candidates: how many paths to sample and score
        path_length: length of each steering sequence
    
    Returns:
        (best_path, best_score, track, all_scores)
    """
    # Load model
    model_data = joblib.load(model_path)
    if isinstance(model_data, dict):
        model = model_data.get('model')
    else:
        model = model_data
    
    if model is None:
        raise ValueError(f"Could not load model from {model_path}")
    
    # Generate new track
    track = generate_new_track()
    print(f"Generated new track with {len(track.center)} waypoints")
    print(f"Track length: {track.total_length():.2f} units")
    
    # Sample candidate paths and score them
    path_choices = (-2, -1, 0, 1, 2)
    scores = []
    paths = []
    
    print(f"\nSampling {num_candidates} candidate paths...")
    for i in range(num_candidates):
        # generate random path
        path = tuple(random.choices(path_choices, k=path_length))
        paths.append(path)
        
        # featurize and predict
        features = featurize_path(path, track.width)
        X = np.array(features).reshape(1, -1)
        
        # predict
        if hasattr(model, 'predict_proba'):
            # classifier: predict probability of success
            proba = model.predict_proba(X)[0]
            # assume class 1 is success
            score = proba[1] if len(proba) > 1 else proba[0]
        else:
            # regressor: predict progress directly
            score = model.predict(X)[0]
        
        scores.append(score)
        
        if (i + 1) % 200 == 0:
            print(f"  Scored {i + 1} / {num_candidates}...")
    
    # Find best path
    best_idx = np.argmax(scores)
    best_path = paths[best_idx]
    best_score = scores[best_idx]
    
    print(f"\n✓ Best path found!")
    print(f"  Path: {best_path}")
    print(f"  Predicted score: {best_score:.4f}")
    print(f"  (Score is progress [0-1] if regressor, or success probability if classifier)")
    
    return best_path, best_score, track, scores


def run_best_path_simulation(best_path, track, num_runs: int = 1):
    """Run a quick simulation with the best path on the new track."""
    print(f"\nRunning simulation with best path on new track ({num_runs} cars, 1000 steps)...")
    
    # create simulator with the new track
    sim = Simulator(
        num_cars=num_runs,
        track=track,
        steer_gain=0.35,
        path_length=len(best_path),
        respawn_policy='avoid_active'
    )
    
    # override all cars to use the best path
    for car in sim.cars:
        car.path = best_path
    
    # run simulation
    sim.run(steps=1000, headless=True)
    
    # report results
    data = sim.data
    if data:
        successes = sum(1 for d in data if d.get('success', 0) == 1)
        max_progress = max(d.get('progress', 0) for d in data)
        avg_steps = np.mean([d.get('steps', 0) for d in data])
        print(f"  Successes: {successes} / {num_runs}")
        print(f"  Max progress: {max_progress:.4f}")
        print(f"  Avg steps before crash: {avg_steps:.1f}")
    else:
        print("  No data recorded (possible immediate crash)")


def main():
    parser = argparse.ArgumentParser(description="Predict best path on new track using trained model.")
    parser.add_argument('--model', type=str, default='models/model.joblib', help='path to trained model')
    parser.add_argument('--num-candidates', type=int, default=1000, help='number of paths to sample')
    parser.add_argument('--path-length', type=int, default=40, help='length of steering sequences')
    parser.add_argument('--verify', action='store_true', help='run simulation with best path to verify')
    parser.add_argument('--verify-runs', type=int, default=5, help='number of cars for verification run')
    args = parser.parse_args()
    
    # predict best path
    best_path, best_score, track, scores = predict_best_path(
        args.model, 
        num_candidates=args.num_candidates,
        path_length=args.path_length
    )
    
    # optional verification
    if args.verify:
        run_best_path_simulation(best_path, track, num_runs=args.verify_runs)
    
    print("\nDone!")


if __name__ == '__main__':
    main()
