import random
import numpy as np

def load_points(path: str = 'dataset.csv') -> list[np.ndarray]:
    with open(path, 'r') as infile:
        p = infile.readlines()
        deserialised = [x.split(',') for x in p]
        n = [np.asarray([float(x[0]), float(x[1])]) for x in deserialised]
    return n

def kmeanspp(k: int, points: list[np.ndarray]) -> list[np.ndarray]:
    '''
    k-means++ centroid initialisation algorithm, from Arthur & Vassilvitskii (2007)

    Based on pseudocode from Wikipedia: https://en.wikipedia.org/wiki/K-means%2B%2B
    
    :param k: number of clusters to form
    :param points: the numpy array of points to generate centroids for
    '''
    centroids = []
    first_index = random.randrange(len(points))
    centroids.append(points[first_index])

    while len(centroids) < k:
        dist_squared = []

        for point in points:
            min_dist = np.linalg.norm(point - centroids[0])
            for centroid in centroids:
                dist = np.linalg.norm(point - centroid)
                if dist < min_dist:
                    min_dist = dist
            dist_squared.append(min_dist ** 2)
        
        total = sum(dist_squared)
        threshold = random.random() * total
        cumulative = 0

        for i in range(len(points)):
            cumulative += dist_squared[i]
            if cumulative >= threshold:
                centroids.append(points[i])
                break
    
    return centroids

def sse(points, labels, centroids):
    error = 0
    for i, p in enumerate(points):
        error += (np.linalg.norm(p - centroids[labels[i]]))**2
    return error
