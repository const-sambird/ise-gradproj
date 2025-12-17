# ISE 5553 graduate project

it's quick and dirty code, folks

## Installation

Set up a venv and activate it, then install the prerequisites:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### First things first

Generate a dataset (it'll be written to `dataset.csv`):

```bash
python pointsgen.py
```

### k-means and delta-k-means

```bash
python run_deltakmeans.py [DELTA]
```

Pick your own value of $\delta$ -- to run classical k means, you can't actually set this to 0, but set it to some arbitrarily small value (think 0.000001) and the performance will be identical to standard k means

### q-k-means

Bit more of a headache

```bash
cd QKmeans/
python test.py 2
```

This will write result data to `result/` which is where you can find iterations until convergence

To plot the data

```bash
cd ..
python plot_qkmeans.py
```

And it'll be written like the delta-k-means above

## Copyright and stuff

I wrote everything in the parent folder, while the `QKmeans/` folder is code from [the authors](https://github.com/AlessandroPoggiali/QKmeans)

I have bodged it a bit to get it to work with the example dataset and use the most recent AerSimulator but all of the difficult bits are theirs
