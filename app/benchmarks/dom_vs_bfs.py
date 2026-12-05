import os
import sys

# from app.benchmarks.helpers import RESULTS_DIR, plot_goal

from app.paths import DOM_VS_BFS_DIR


if __name__ == '__main__':
    args = sys.argv[1:]
    # if not args:
        # args = ["ects.pg.edu.pl"]
    # host = args[0]s
    # load_comparison(host, BFS_DIR, TESTS_DIR, DOM_VS_BFS_DIR)
    plot_goal("ects.pg.edu.pl", "2026-11-21_144401")