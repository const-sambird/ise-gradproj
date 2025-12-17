import numpy as np
import random

class DeltaKMeans:
    def __init__(self, k, tau, delta):
        '''
        δ-k-means algorithm. A version of the classical k-means
        (Lloyd's) algorithm that is robust to δ noise. This is the
        classical version of the q-means algorithm (that is, it gives
        identical results to q-means if a quantum computer that could
        run it existed).

        for further information, consult Kerenidis et al (2018)
            I. Kerenidis, J. Landman, A. Luongo, and A. Prakash, “q-means: A quantum algorithm
            for unsupervised machine learning,” Advances in neural information processing systems,
            vol. 32, 2019.

        :param k:     the number of clusters to form
        :param tau:   the convergence criterion.
            after each step, the cluster centroids are updated according to the
            points that have newly been assigned to the cluster. if the distance
            between the old and new centroid is less than some convergence criterion
            tau, the algorithm terminates.
        :param delta: the amount of noise this algorithm is robust to.
            specifically, this algorithm, given a well-clusterable dataset, is tolerant
            to noise in O(δ).
        '''
        self.k = k
        self.tau = tau
        self.delta = delta
    
    def compute(self, points: list[np.ndarray], initial_centroids: list[np.ndarray]) -> list[int]:
        '''
        Execute the δ-k-means algorithm.

        in general, this algorithm alternates between two steps until
        convergence is satisfied:

        1. assign all points to the centroid closest to them
        2. update the centroids to be at the centre of all points assigned to them

        however, δ-k-means adds additional O(δ) noise so the algorithm
        becomes

        1. for each point x, randomly assign it to a centroid c that satisfies
            | d^2(c*, x) - d^2(c, x) | <= δ
            where c* is the closest centroid to x
        2. update the centroids to be at the centre of all points assigned to them,
            then add O(δ) gaussian noise
        
        :param points:            the observations to cluster
        :param initial_centroids: the centroids to start with, eg, obtained via k-means++
        :returns labels:    a vector of cluster assignments
        :returns centroids: the updated centroids after the final iteration
        '''
        assert len(initial_centroids) == self.k, f'do you want {len(initial_centroids)}-means or {self.k}-means clustering?'
        n_points = len(points)
        n_features = points[0].size
        centroids = initial_centroids
        labels = [0 for _ in range(n_points)]
        centroid_change = float('inf')
        n_iter = 0

        while centroid_change / self.k > self.tau:
            n_iter += 1
            centroid_change = 0

            for i, point in enumerate(points):
                eligible_labels = []
                centroid_distances = [
                    np.linalg.norm(point - centroid)
                    for centroid in centroids
                ]
                best_distance = np.min(centroid_distances)
                for j, dist in enumerate(centroid_distances):
                    if abs(dist**2 - best_distance**2) < self.delta:
                        eligible_labels.append(j)
                labels[i] = random.choice(eligible_labels)
            
            for i, centroid in enumerate(centroids):
                gathered_points = []
                for j, label in enumerate(labels):
                    if label == i:
                        gathered_points.append(points[j])
                new_centroid = np.mean(gathered_points, axis=0)
                noise = np.random.normal(0, self.delta / 2, n_features)
                new_centroid = new_centroid + noise

                change = np.linalg.norm(new_centroid - centroid)
                centroid_change += change

                centroids[i] = new_centroid
            
            print('new centroids:')
            print(centroids)
            print('labels after this iteration:')
            print(labels)
            print('convergence criterion:', centroid_change / self.k)
        
        return labels, centroids, n_iter
