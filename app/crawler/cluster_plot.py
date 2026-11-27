import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


class ClusterPlot:
    def __init__(self, live=False, interval=0.5):
        self.points = []
        self.live = live
        self.interval = interval
        self.last_draw = 0.0
        if live:
            plt.ion()
            self.fig, self.ax = plt.subplots()
        else:
            self.fig = Figure()
            self.ax = self.fig.subplots()

    def add(self, vector, cluster, clusters, url):
        self.points.append((vector, cluster, url))
        if self.live:
            self.refresh(clusters)

    def refresh(self, clusters, force=False):
        if not force and time.monotonic() - self.last_draw < self.interval:
            return
        self.last_draw = time.monotonic()

        vectors = [vector for vector, _ , _ in self.points] + [cluster.centroid for cluster in clusters]
        vocab = {bigram: i for i, bigram in enumerate({bigram for vector in vectors for bigram in vector})}
        matrix = np.zeros((len(vectors), len(vocab)))
        for row, vector in enumerate(vectors):
            for bigram, weight in vector.items():
                matrix[row, vocab[bigram]] = weight
        matrix -= matrix.mean(axis=0)
        _, _, axes = np.linalg.svd(matrix, full_matrices=False)
        if len(axes) < 2:
            return
        xy = matrix @ axes[:2].T

        n = len(self.points)
        self.ax.clear()
        self.ax.scatter(xy[:n, 0], xy[:n, 1], s=36, c=[self.dot_color(cluster, url) for _, cluster, url in self.points])
        self.ax.scatter(xy[n:, 0], xy[n:, 1], s=8, color="red")
        self.ax.set_title(f"{len(clusters)} clusters, {n} paths")
        if self.live:
            plt.pause(0.001)

    def show(self, clusters):
        '''Last redraw, then keeps the window open until it is closed.'''
        self.refresh(clusters, force=True)
        if self.live:
            plt.ioff()
            plt.show()

    def save(self, path, clusters):
        '''Redraws with the current cluster state and saves to path.'''
        self.refresh(clusters, force=True)
        self.fig.savefig(path, format="pdf")

    def dot_color(self, cluster, url):
        if url in cluster.goal_links:
            return "green"
        if url in cluster.ancestor_links:
            return "orange"
        return "grey"
