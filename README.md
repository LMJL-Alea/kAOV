# kAOV: Kernel Analysis of Variance
A Python library for general kernel hypothesis testing, accompanying [[1]](#1).

kAOV tests the effect of one or several factors on multivariate data (e.g. single-cell gene expression) with a kernel version of the linear model. It provides:

- global, pairwise, one-vs-all and custom-contrast tests, with optional multiple testing correction;
- visualizations of the discriminant axes and of the influence of observations (Cook's distances);
- model diagnostics;
- a Nyström approximation for large datasets.

## Platform Support

kAOV requires Python >= 3.10.

- **Linux/macOS ARM**: no further restriction.
- **macOS x86** (before Apple switched to ARM processors): requires Python < 3.13 (due to PyTorch limitations).

See the [`pyproject.toml`](./pyproject.toml) file for more details.

## Installation
Install from GitHub:
```console
$ pip install kaov@git+https://github.com/LMJL-Alea/kAOV@main
```

## Documentation

The documentation is available at: https://lmjl-alea.github.io/kAOV (with tutorials in [Examples](https://lmjl-alea.github.io/kAOV/examples/index.html)).

## How to use
Load the example dataset shipped with the package (expression of 83 genes in 685 cells, along with the `Batch` and `Medium` factors):
```python
>>> from kaov import AOV
>>> from kaov.datasets import load_reversion
>>> data = load_reversion()
```
Write a formula, with the variables to analyze on the left-hand side and the factors, using OneHot encoding, on the right-hand side:
```python
>>> genes = data.columns.drop(['Batch', 'Medium'])
>>> formula = ' + '.join(genes) + ' ~ C(Medium, OneHot) + C(Batch, OneHot)'
```
Create a model and run the tests:
```python
>>> kfit = AOV.from_formula(formula, data=data)
>>> res = kfit.test()
>>> print(res)
Kernel Analysis of Variance (trunc. 1):
====================================
                                    
------------------------------------
 Factor test | factor   stat   pval 
------------------------------------
             | Medium 67.0362 0.0000
             |  Batch 12.0566 0.0000
====================================
```
Printing the results shows truncation 1. Use `summary` to get a data frame for any other truncation:
```python
>>> res.summary(trunc=3)
   factor       stat pval
1  Medium   57.71899  0.0
2   Batch  14.757174  0.0
```

### Choosing the hypotheses

With OneHot encoding, the levels of each factor are compared in a pairwise way by default. Set `by_level=True` to get one test per pair of levels:
```python
>>> res_levels = kfit.test(by_level=True, correction='bonferroni')
>>> res_levels.summary(trunc=3, factor='Medium')
  factor_1_1 factor_1_2        stat pval
1         0H        24H   53.913375  0.0
2         0H    48HDIFF  131.485377  0.0
3         0H     48HREV   21.436915  0.0
4        24H    48HDIFF   44.276861  0.0
5        24H     48HREV    27.11446  0.0
6    48HDIFF     48HREV    69.10058  0.0
```
The `correction` argument accepts `'bonferroni'` or `'BH'` (Benjamini-Hochberg). Use `hypotheses='one-vs-all'` to compare each level to the factor mean, or pass a list of `(name, contrast_matrix)` tuples to define your own contrasts (see the [documentation](https://lmjl-alea.github.io/kAOV/api.html)).

### Visualizations

```python
>>> res.plot_density()                    # densities along a discriminant axis
>>> res.plot_mean_embedding_projections() # group means on two discriminant axes
>>> res.plot_influence(trunc=3)           # Cook's distances against projections
>>> kfit.plot_diagnostics(trunc=3)        # residuals against predictions
```
The underlying values are returned as data frames by `get_projections` and `get_cook`:
```python
>>> projections = res.get_projections(factor='Medium', n_comp=2)
>>> cook = res.get_cook(factor='Medium', n_trunc=2)
```

### Kernel

The Gaussian kernel with the median heuristic for the bandwidth is used by default. Other options of `AOV.from_formula` are:

- `kernel_bandwidth='quantile'` with `kernel_dist_quantile`, or a float to set the bandwidth;
- `kernel_function='linear'`;
- `kernel_function=my_kernel`, where `my_kernel(x, y=None)` returns the Gram matrix as a `torch.Tensor`.

### Large datasets

The Nyström approximation reduces the computational cost by relying on a subset of the observations (landmarks):
```python
>>> kfit_ny = AOV.from_formula(formula, data=data, nystrom=True,
...                            n_landmarks=100, random_gen=42)
>>> res_ny = kfit_ny.test()
```

### Saving and loading

```python
>>> from kaov.io import save, load
>>> save(kfit, 'kfit.pkl')        # written to 'kfit.pkl.gz'
>>> kfit = load('kfit.pkl.gz')
```
Only load files that you trust, since loading them can execute arbitrary code.

For more details see the [tutorials](https://lmjl-alea.github.io/kAOV/examples/index.html).

## Development

Clone the repository, then install the package and run the unit tests:
```console
$ pip install -e . pytest
$ pytest tests/unit
```

## Authors

See [AUTHORS.md](./AUTHORS.md).

## License

kAOV is distributed under the [MIT license](./LICENSE.md).

## References

<a id="1">[1]</a> 
Anthony Ozier-Lafontaine, Polina Arsenteva, Franck Picard, Bertrand Michel. Extending Kernel Testing To General Designs. 2024. Preprint, [arXiv:2405.13799](https://arxiv.org/abs/2405.13799)
