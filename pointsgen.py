import numpy as np

if __name__ == '__main__':
    x = np.random.normal(0.5, 0.2, 100)
    y = np.random.normal(0.5, 0.2, 100)
    points = []

    for i in range(100):
        points.append(np.asarray([x[i], y[i]]))

    with open('dataset.csv', 'w') as outfile:
        str_points = [f'{x[0]},{x[1]}\n' for x in points]
        outfile.writelines(str_points)
