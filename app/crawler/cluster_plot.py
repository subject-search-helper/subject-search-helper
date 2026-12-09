import numpy as np
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.feature_extraction import DictVectorizer

from app.crawler.clusters import Dom_cluster

COLOURS = {"Inne": "grey", "Przodek": "orange", "Karta przedmiotu": "green"}


class Cluster_plot:

    def __init__(self):
        self.points = []
        self.fig = Figure()
        self.ax = self.fig.subplots()

    def add(self, vector: dict[str, float], cluster: Dom_cluster, url: str) -> None:
        '''
        Add vector to be plotted, in colour of its cluster.

        Args:
            vector (dict[str, float]): single DOM path vector
            cluster (Dom_cluster): vectors cluster
            url (str): string of site link
        '''        
        self.points.append((vector, cluster, url))

    def save(self, path: str, clusters: list[Dom_cluster]) -> None:
        '''
        Save cluster pdf visualization to disc, after completed run.

        Args:
            path (str): destination path of plot.
            clusters (list[Dom_cluster]): List of clusters with final gradings
        '''        
        vectors = [vector for vector, _, _ in self.points] + [cluster.centroid for cluster in clusters]
        matrix = DictVectorizer(sparse=False).fit_transform(vectors)
        if min(matrix.shape) < 2:
            return
        pca = PCA(n_components=2)
        xy = pca.fit_transform(matrix)
        ratio = pca.explained_variance_ratio_
        n = len(self.points)
        labels = [self.label(cluster, url) for _, cluster, url in self.points]
        self.ax.clear()
        for label, color in COLOURS.items():
            idx = [i for i, point_label in enumerate(labels) if point_label == label]
            self.ax.scatter(xy[idx, 0], xy[idx, 1], s=55, color=color, label=label)
        self.ax.scatter(xy[n:, 0], xy[n:, 1], s=8, color="red", label="Centroid")
        self.ax.set_xlabel(f"PC1 ({ratio[0]:.0%} wariancji)")
        self.ax.set_ylabel(f"PC2 ({ratio[1]:.0%} wariancji)")
        # self.ax.set_title(f"{len(clusters)} clusters, {n} paths")
        self.ax.legend()
        self.fig.savefig(path, format="pdf")

    def label(self, cluster: Dom_cluster, url: str) -> str:
        '''
        Helper function used for links coloring based on their grade

        Args:
            cluster (Dom_cluster): Cluster of link
            url (str): string of site link

        Returns:
            str: Label of vector
        '''        
        if url in cluster.goal_links:
            return "Karta przedmiotu"
        if url in cluster.ancestor_links:
            return "Przodek"
        return "Inne"    

if __name__ == '__main__':
    rng = np.random.default_rng(0)
    features = ["div>a", "ul>li>a", "table>tr>td>a", "nav>a", "p>a", "span>a"]
    plot = Cluster_plot()
    clusters = []
    for i in range(10):
        base = rng.integers(0, 10, size=len(features))
        cluster = Dom_cluster(
            centroid={f: float(v) for f, v in zip(features, base)},
            weights_sums=1,
        )
        for j in range(20):
            url = f"link{i}_{j}"
            vector = {f: float(v + rng.normal(0, 1)) for f, v in zip(features, base)}
            cluster.all_links.add(url)
            roll = rng.random()
            if roll < 0.2:
                cluster.goal_links.add(url)
            elif roll < 0.4:
                cluster.ancestor_links.add(url)
            plot.add(vector, cluster, url)
        clusters.append(cluster)
    plot.save("cluster_plot_test.pdf", clusters)
