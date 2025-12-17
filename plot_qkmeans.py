import numpy as np
import matplotlib.pyplot as plt
from util import load_points, sse

if __name__ == '__main__':
    points = load_points()
    labels = [-1 for _ in range(len(points))]
    centroids = []
    with open('QKmeans/result/assignment/example_qkmeans_0.csv', 'r') as infile:
        for i, line in enumerate(infile.readlines()):
            if i == 0: continue
            labels[i-1] = int(line.split(',')[1])
    real_K = max(labels)+1
    x = [p[0] for p in points]
    y = [p[1] for p in points]

    for j in range(real_K):
        pts = []
        for l in labels:
            if l == j:
                pts.append(points[l])
        centroids.append(np.mean(pts, axis=0))
    print(labels)
    
    cent_x = [x[0] for x in centroids]
    cent_y = [x[1] for x in centroids]

    colours = ['red', 'blue', 'green']
    colours = [colours[l] for l in labels]

    plt.scatter(x, y, color=colours)
    plt.scatter(cent_x, cent_y, marker='+', c='black')
    plt.title(f'q-k-means (k = 3, noiseless)')
    plt.show()

    print('SSE:', sse(points, labels, centroids))