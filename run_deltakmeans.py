import argparse
import numpy as np
import matplotlib.pyplot as plt

from delta_kmeans import DeltaKMeans
from util import kmeanspp, load_points, sse

def get_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument('delta', type=float, default=0.05)

    return parser.parse_args()

if __name__ == '__main__':
    args = get_arguments()
    K = 3
    DELTA = args.delta
    dkm = DeltaKMeans(K, 0.05, DELTA)

    points = load_points()
    print(points)
    x = [p[0] for p in points]
    y = [p[1] for p in points]
    
    centroids = kmeanspp(3, points)
    print('initial centroids')
    print(centroids)
    labels, centroids, iter = dkm.compute(points, centroids)

    cent_x = []
    cent_y = []

    for centroid in centroids:
        cent_x.append(centroid[0])
        cent_y.append(centroid[1])

    colours = ['red', 'blue', 'green']
    colours = [colours[l] for l in labels]

    plt.scatter(x, y, color=colours)
    plt.scatter(cent_x, cent_y, marker='+', c='black')
    plt.title(f'δ-k-means (k = {K}; δ = {DELTA})')
    plt.show()

    print('iterations:', iter)
    print('SSE:', sse(points, labels, centroids))