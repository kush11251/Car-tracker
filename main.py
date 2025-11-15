"""Entry point to run simulation and GUI.

Usage examples:
  python -m main --num-cars 200 --headless False
  python -m main --num-cars 20000 --headless True --save-data data/sim_data.csv
"""
import argparse
import os
from simulator import Simulator
from gui import GUI


def ensure_dirs():
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-cars', type=int, default=500, help='number of concurrent cars')
    parser.add_argument('--steps', type=int, default=500, help='simulation steps')
    parser.add_argument('--headless', action='store_true', help='run without GUI')
    parser.add_argument('--save-data', type=str, default=None, help='path to CSV to append results')
    parser.add_argument('--steer-gain', type=float, default=0.25, help='steering responsiveness for cars')
    parser.add_argument('--path-length', type=int, default=30, help='length of steering command sequences')
    parser.add_argument('--speed', type=float, default=2.0, help='movement speed of cars')
    parser.add_argument('--respawn-policy', type=str, default='avoid_active', help="respawn path policy: avoid_active|random_unique|exploit_best")
    parser.add_argument('--respawn-mutation', type=float, default=0.0, help='probability to mutate exploited path on respawn')
    args = parser.parse_args()

    ensure_dirs()
    sim = Simulator(num_cars=args.num_cars, steer_gain=args.steer_gain, path_length=args.path_length,
                    respawn_policy=args.respawn_policy, respawn_mutation=args.respawn_mutation)
    # set car speed if customized
    for c in sim.cars:
        c.speed = args.speed

    if args.headless:
        sim.run(steps=args.steps, headless=True, out_csv=args.save_data)
    else:
        gui = GUI(sim)
        gui.run()


if __name__ == '__main__':
    main()
