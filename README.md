# AgroPredict with PyTorch and MLflow

AgroPredict recommends one of 22 crops from up to seven soil and weather readings. Readings can be missing, and the app suggests which one to measure next. The model is a PyTorch network tuned with Optuna, and every experiment is tracked in MLflow.

![The app](docs/find-a-crop.png)

The scene follows the readings: temperature sets the sky, humidity the haze, rainfall the rain. The 100 plants are shared among the crops by the network's probabilities, and they change while you drag. Each slider's track is coloured by the crop that would lead at that value.

![The crop book](docs/crops.png)

## Results

Soil tests are often incomplete. The usual fix is to fill a gap with the median and treat it as a real reading, and accuracy falls. CropNet is trained with readings randomly hidden, so it can work from the ones it gets.

Macro F1 on 440 held-out fields (committed run; gaps placed at random, 10 repeats):

| Readings missing | CropNet | Naive Bayes, gaps filled with the median | Naive Bayes, gaps skipped |
|---|---|---|---|
| 0 | 0.991 | **0.995** | **0.995** |
| 1 | **0.987** | 0.867 | 0.983 |
| 2 | **0.967** | 0.696 | 0.965 |
| 3 | 0.913 | 0.506 | **0.914** |
| 4 | 0.783 | 0.345 | **0.793** |
| 5 | 0.532 | 0.195 | **0.547** |

CropNet beats median filling as soon as one reading is missing. With all seven it is no better: 4 wrong of 440, against 2.

It ties with a Naive Bayes that leaves missing readings out of its formula. That method assumes the readings are independent within each crop, which holds in this dataset.

## Run it

Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.train               # about 10 minutes on a laptop CPU; add --trials 5 for a quick check
mlflow ui --backend-store-uri sqlite:///mlflow.db      # http://127.0.0.1:5000
streamlit run app/streamlit_app.py                     # http://localhost:8501
python -m pytest
```

The trained model and its results are committed, so the app runs without training. The MLflow store is not committed because it holds absolute paths: run `src.train` once and your own runs appear. Retraining also replaces the files in `models/` and `results/`, so your numbers may differ slightly from the table above.

## What MLflow records

![MLflow runs](docs/mlflow-runs.png)

| Run | Contents |
|---|---|
| `baseline-...` (2 runs) | Cross-validation scores of the two Naive Bayes models |
| `optuna-search` | The search settings and best result, with one nested run per trial: 8 hyperparameters, score per fold, training and validation loss curves, and whether it was stopped early |
| `final-model` | Parameters, test metrics, dataset, figures, result files, and the PyTorch model with its input signature |

The final model is registered as `agropredict-crop-net` with the alias `champion`. Training ends by loading it back from MLflow and checking that its output matches.

## Method

1. **Split:** 1,760 training and 440 test fields, stratified.
2. **Network** (`src/model.py`): each reading is encoded as bins along its number line (piecewise linear encoding, [Gorishniy et al. 2022](https://arxiv.org/abs/2203.05556)) plus a "known" flag, then hidden layers of Linear, BatchNorm, ReLU and Dropout, then 22 scores.
3. **Tuning** (`src/train.py`): 40 Optuna trials (TPE sampler), 5-fold cross-validation on training rows. The score is macro F1 averaged over 0, 1, 2 and 3 hidden readings. A Wilcoxon pruner stops trials that keep losing; it stopped 18 of 40.
4. **Calibration:** one temperature value, fitted on out-of-fold predictions.
5. **Test:** the winner is retrained on all training rows and scored on the test rows. Settings are chosen only by cross-validation.

Best settings: 1 hidden layer of 256, 32 bins, dropout 0.06, half of the values hidden in training, learning rate 0.0086, batch size 64.

## Limits

- The dataset looks generated from per-crop ranges, not measured on farms. Real accuracy would be lower.
- Prices, yield, irrigation and season are not considered.
- 22 crops, without wheat, sugarcane or potatoes.
- Readings outside the recorded ranges are treated as the nearest edge. The app warns about them.
- Confidence between 50 and 80% is somewhat too high.

## Files

```
src/      config, data, model (CropNet), engine (training loop), baselines, train, predict
app/      streamlit_app.py, ui.py, views/ (one file per page), requirements.txt for deployment
          field/  the live field and crop book (JavaScript and CSS); plants.js draws the 22 crops
models/   crop_net.pt, used by the app
results/  CSV and JSON files used by the app
tests/    8 tests, including one that trains the network and one that runs the app
data/     the dataset and its source
```

**Deploying on Streamlit Community Cloud:** set the main file to `app/streamlit_app.py`. It reads `app/requirements.txt`, which asks for the small CPU build of PyTorch. The `.streamlit` folder must be in the repository, or the app loses its fonts and colours.

Fonts: Bricolage Grotesque and Atkinson Hyperlegible Next, both under the SIL Open Font License.

## Additional Documentation

- [Windows Setup Guide](docs/Windows_setup.md) - Step-by-step instructions for installing and running AgroPredict Pro on Windows.
- [Frequently Asked Questions](docs/faq.md) - Answers to common questions about inputs, predictions, missing readings, and project limitations.

