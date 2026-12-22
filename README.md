# Forcing a model to make sense

**Question:** What does a monotonic constraint cost, and what does it buy?

## Result

![result](figure.png)

| model | test_mse | downward_steps |
|---|---|---|
| free | 2.9455 | 0.1919 |
| monotonic in x0 | 2.7682 | 0.0 |

The constraint removed every downward step and also lowered test error here (2.95 to 2.77).

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

The right direction is known here because the data is synthetic.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
