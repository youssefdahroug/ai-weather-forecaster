# AI Weather Forecaster

A 24-hour temperature forecast from the previous 72 hours of hourly weather readings, built from scratch with a small dilated CNN in PyTorch and measured against three honest baselines.

**Mean absolute error over the next 24 hours: 1.72 °C**, which is 29.8% lower than assuming yesterday's weather repeats, 47.0% lower than holding the last 3 hours, and 67.4% lower than the seasonal average.

![demo](demo.png)

## Results

Tested on 2016, which the model never saw during training or tuning. Ranking is by mean absolute error over all 24 forecast hours and all 4,344 test windows.

| Forecast | Mean absolute error | vs ours |
| --- | --- | --- |
| Dilated CNN (this repo) | **1.72 °C** | — |
| Yesterday's weather (persistence) | 2.46 °C | -29.8% |
| Last 3 hours held constant | 3.25 °C | -47.0% |
| Seasonal average (climatology) | 5.28 °C | -67.4% |

Error grows with the horizon, as it should:

| Hours ahead | 1 | 6 | 12 | 24 |
| --- | --- | --- | --- | --- |
| Dilated CNN | 0.92 °C | 1.46 °C | 1.82 °C | 2.19 °C |
| Yesterday's weather | 2.45 °C | 2.46 °C | 2.46 °C | 2.46 °C |

## Data

[Jena Climate dataset](https://www.bgc-jena.mpg.de/wetter/): 420,451 ten-minute readings from a weather station in Jena, Germany, covering 2009-2016. The 10-minute readings are averaged into 70,025 hourly rows.

- Look-back window: 72 hours
- Forecast horizon: 24 hours
- Features (11): temperature, dew point, relative humidity, pressure, wind velocity, vapour pressure deficit, specific humidity, plus sine/cosine of hour-of-day and day-of-year
- Split by time, never randomly: train 2009-2013, validation 2014-2015, test 2016
- Normalisation statistics come from the training period only

## Model

A dilated 1D CNN over the look-back window: four convolution blocks (96 channels, kernel 5, dilations 1, 2, 4, 8) with ReLU and dropout, then the last step and the mean over time are concatenated and fed to a small head that outputs all 24 hours at once. 171,704 parameters, trained with MSE, Adam, cosine learning rate decay, gradient clipping and 9 epochs on one CPU core.

## Files

| File | What it does |
| --- | --- |
| `data.py` | loads the CSV, resamples to hourly, builds 72h -> 24h windows and the time-based splits |
| `train.py` | trains the CNN and scores every baseline on the test set |
| `predict.py` | forecasts the next 24 hours from any hour in the dataset |
| `demo.py` | renders `demo.png` from the saved test predictions |
| `results.json` | every number in this README, written by `train.py` |
| `model.pt` | the trained weights |

## Usage

```bash
pip install -r requirements.txt

# 1. get the data (about 43 MB) and put it here as jena_climate_2009_2016.csv
curl -L -o jena.zip https://s3.amazonaws.com/keras-datasets/jena_climate_2009_2016.csv.zip
unzip jena.zip

# 2. train and evaluate (about 90 seconds on one CPU core)
python train.py --epochs 9

# 3. forecast the 24 hours after a given time
python predict.py --at "2016-07-15 06:00"
```

`predict.py` prints the hour-by-hour forecast next to the actual reading when the timestamp is inside the dataset:

```
Forecast issued 2016-07-15 06:00 for the next 24 hours
time               predicted    actual
2016-07-15 07:00     12.0C     12.5C
2016-07-15 08:00     12.6C     12.7C
...
MAE over this window: 1.22C
```

## What it gets wrong

The forecast is smooth. It captures the shape of the day-night cycle but flattens sharp afternoon peaks and cold snaps, because the loss is MSE and the model hedges toward the average when the future is uncertain. The first hours are close to the last observation, and the error roughly doubles by hour 24.

## License

MIT
