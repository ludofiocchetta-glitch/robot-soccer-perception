# Robot Soccer Perception: Classification, Regression and full frames Object Detection

**[Full Technical Report in PDF](./report_robot_soccer_perception.pdf)**

This project implements a pipeline for **RoboCup Humanoid League** perception, covering patch classification, class-conditioned bounding-box regression and full-frame object detection. The system compares classical machine learning baselines (**LeastSquare**, **KNN**, **Boosting**) against Convolutional Neural Networks (**MyCNN**, **MyCNNRegressor**) and shrinks the cross-robot shift gap from synthetic simulator renders (**HSLVision**) to real-world camera frames (**T2**) through fine-tuning and **Hard Negative Mining**.

## Core Features

- **Classification:** comparative evaluation of classical classifiers (*LeastSquare*, *KNN*, *Boosting*) on standardized `pixels` and `color` descriptors against a 3-stage Convolutional Neural Network (*MyCNN*) trained with class-weighted Cross-Entropy on $32 \times 32$ RGB tensors.
- **Regression:** comparison between *LeastSquareReg*, *KNNReg* and *BoostingReg* against *MyCNNRegressor* trained with a composite Smooth $L_1$ + differentiable $\text{IoU}$ loss.
- **Full-Frame Detection:** unified pipeline combining a multi-scale sliding-window, $8$-class filtering (including an explicit *Background* class $c_0$), class-conditioned box and Intersection over Minimum area ($\text{IoMin}$) duplicate removal.
- **Real World Adaptation:** adaptation pipeline from synthetic **HSLVision** frames to real **T2** camera images integrating isotropic data augmentation, two-stage **Hard Negative Mining (HNM)**, green-turf context filtering, and class-calibrated confidence thresholds.
- **Hyperparameter Optimization:** deterministic dataset splitting, automated validation across all classical and neural models and structured logging of checkpoint.

## Architecture

The codebase is organized into modules to separate data representation, model definitions, training and real-world inference:

1. **Data & Feature Pipeline:** handles dataset parsing, deterministic splits, stochastic bounding-box jittering, background patch sampling, and descriptor standardization (`pixels`, `color`, and $32 \times 32$ RGB tensors).
2. **Model:** one for each baseline, contains the implementation with the design and architecture choice for closed-form Ridge models, distance-weighted $k$-NN, Histogram-Based Gradient Boosting and PyTorch convolutional networks (*MyCNN* and *MyCNNRegressor*).
3. **Training & Hyperparameter Tuning Engine:** manages hyperparameters searches for find their best value and optimize the $\text{IoU}$-aware loss plotting the results.
4. **Full-Frame & T2 Adaptation Pipeline:** orchestrates two-stage detection and Hard Negative Mining strategy on real camera frames.

## Installation and Setup

Ensure you have **Python 3.10+** installed on your system (a CUDA-enabled GPU is recommended for neural network training).

1. Clone the repository and navigate to the project folder:
    ```bash
    git clone [https://github.com/ludofiocchetta-glitch/robot-soccer-perception.git](https://github.com/ludofiocchetta-glitch/robot-soccer-perception.git)
    cd robot-soccer-perception
    ```

## Usage

You can run each stage of the experimental pipeline independently through command line:

- **Classification:**
    ```bash
    python part1_classification.py
    ```
  - Runs feature extraction (`pixels` and `color`), hyperparameter tuning, and model evaluation across classical baselines and *MyCNN*.
- **Regression:**
    ```bash
    python part1_regression.py
    ```
  - Generates jittered bounding-box proposals, tunes regression hyperparameters and evaluates localization refinement across classical regressors and *MyCNNRegressor*.
- **Full-Frame Pre-Training (`HSLVision`):**
    ```bash
    python train_part2.py
    ```
  - Trains the $8$-class *MyCNN* detector and *MyCNNRegressor* from scratch on synthetic *HSLVision* frames.
- **Real world Adaptation & Evaluation (`T2`):**
    ```bash
    python part2_tune.py
    ```
  - Executes two-stage fine-tuning with Hard Negative Mining on the *T2* training split, changes confidence thresholds and compares Zero-Shot vs. Fine-Tuned detection on unseen test frames.

## Datasets and Supported Classes

The pipeline is trained and evaluated across two RoboCup domains:
- **HSLVision:** synthetic simulator dataset used for supervised training and hyperparameter selection.
- **T2:** real-world humanoid camera dataset used for real world evaluation.

The models recognize **7 RoboCup field elements** (plus a negative `Background` class $c_0$ for full-frame detection):
- `Ball`
- `Goalpost`
- `Robot`
- `L-Intersection`
- `T-Intersection`
- `X-Intersection`
- `Penalty Mark`
