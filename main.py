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
    args = parser.parse_args()

    ensure_dirs()
    sim = Simulator(num_cars=args.num_cars)

    if args.headless:
        sim.run(steps=args.steps, headless=True, out_csv=args.save_data)
    else:
        gui = GUI(sim)
        gui.run()


if __name__ == '__main__':
    main()
