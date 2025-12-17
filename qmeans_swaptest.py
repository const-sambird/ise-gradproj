import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator
from matplotlib import pyplot as plt

class QMeans:
    def __init__(self, k, tau, delta):
        '''
        The q-means clustering algorithm, which uses quantum
        computing to cluster points into *k* similar groups.
        
        :param k: the number of clusters to form
        :param tau: the convergence criterion
            after each step, the cluster centroids are updated according to the
            points that have newly been assigned to the cluster. if the distance
            between the old and new centroid is less than some convergence criterion
            tau, the algorithm terminates.
        :param delta: noise tolerance
        '''
        self.k = k
        self.tau = tau
        self.delta = delta
    
    def compute(self, points: list[np.ndarray]) -> list[np.ndarray]:
        '''
        
        '''
    
    def get_vector_register(self, amplitudes: np.ndarray) -> QuantumCircuit:
        '''
        The vectors themselves are stored in 'QRAM', which suffers
        the unfortunate problem of not actually existing. This method
        accepts a vector in disappointingly classical RAM and returns
        a Qiskit QuantumCircuit with an amplitude-encoded vector.

        This QuantumCircuit can then be composed into the actual problem.

        :param amplitudes: the input vector
        :returns: the quantum state vector as a circuit
        '''
        qc = QuantumCircuit(int(np.sqrt(len(amplitudes))))
        norm = np.linalg.norm(amplitudes)
        state = []

        for i in range(len(amplitudes)):
            state.append(amplitudes[i] / norm)
        
        qc.initialize(state, qc.qubits)

        return qc

if __name__ == '__main__':
    '''
    testing
    '''
    qm = QMeans(0, 0, 0)
    a = qm.get_vector_register([1, 2, 3, 4])
    b = qm.get_vector_register([10, 11, 12, 13])
    in_a = QuantumRegister(2)
    in_b = QuantumRegister(2)
    ctrl_reg = QuantumRegister(1)
    work_reg = QuantumRegister(2)
    res = ClassicalRegister(1)

    qc = QuantumCircuit(in_a, in_b, ctrl_reg, work_reg, res)
    qc = qc.compose(a, qubits=[0, 1])
    qc = qc.compose(b, qubits=[2, 3])
    qc.h(4)
    qc.cswap(4, 0, 5)
    qc.cswap(4, 1, 6)
    qc.x(4)
    qc.cswap(4, 2, 5)
    qc.cswap(4, 3, 6)
    qc.h(4)
    qc.measure(4, 0)

    qc.draw('mpl')
    plt.show()

    backend = AerSimulator()
    qc = transpile(qc, backend)
    SHOTS = 5000
    job = backend.run(qc, shots=SHOTS)
    result = job.result()
    data = result.get_counts()
    print(data)
    print('0:', data['0'] / SHOTS * 100)
    print('1:', data['1'] / SHOTS * 100)
