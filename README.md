# Activity recognition for the MSP432

I trained a classifier to recognize six activities from phone motion data. I tested the C code on a PC. I haven't run it on the LaunchPad yet.

## How it works

Each recording lasts 2.56 seconds. It contains 128 readings from each of six channels, three from the accelerometer and three from the gyroscope. For each channel I calculate the average, standard deviation and range.

A logistic regression model uses those 18 values to score each activity. The highest score wins. I tested the same model with 32-bit floating-point weights and 8-bit integer weights.

## Results

I trained on 21 people and tested on 9 others. Both versions got 2,363 of 2,947 recordings right.

| C classifier | Accuracy | Macro F1 | Storage for 108 weights |
| --- | ---: | ---: | ---: |
| Float32 | 80.18% | 0.7967 | 432 bytes |
| Int8 | 80.18% | 0.7969 | 108 bytes |

Rounding the weights changed 15 predictions. It fixed 6 errors, introduced 6 and changed 3 incorrect answers to other incorrect answers. The most common mistake was treating walking upstairs as walking on level ground.

![Recorded and predicted activities for the 8-bit model. Each cell counts test recordings.](results/confusion.png)

[Predictions](results/predictions.csv) follow the UCI test set order. Activity IDs 1–6 mean walking, walking upstairs, walking downstairs, sitting, standing and lying down.

## Run it

Use Python with GCC or Clang. On Windows the script can also use `cc` in the default WSL distribution.

```bash
python -m pip install -r requirements.txt
python pc/train.py
```

The script downloads the dataset on the first run, builds the C code and checks the features and scores against Python. It regenerates [model.h](firmware/model.h), the predictions and the figure. The dataset and PC builds stay out of Git.

## C interface

[har.h](firmware/har.h) defines the input and output. Each row holds total acceleration XYZ (8,192 counts/g) followed by angular velocity XYZ (4,096 counts per rad/s). A window uses 1,536 bytes of signed 16-bit samples.

Call `extract_features` and then `classify`. Both builds use the same integer features. The default build uses 8-bit weights and 32-bit sums. Define `HAR_FLOAT` for floating-point weights. The storage figures above cover weights alone. Flash, RAM and timing on the MSP432 are unmeasured.

## Data

[UCI Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). D. Anguita, A. Ghio, L. Oneto, X. Parra and J. L. Reyes-Ortiz, *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013.
