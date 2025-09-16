# Energy Efficiency Prediction using Gaussian Process Regression

This project implements a Gaussian Process Regression (GPR) model to predict the heating and cooling loads of buildings based on their physical characteristics. The model is implemented in Python using the NumPy library for numerical operations.

## Overview

The core of the project is a Jupyter Notebook (`aml-a1.ipynb`) that performs the following steps:

1.  Loads the building energy efficiency dataset.
2.  Defines a squared exponential kernel for the GPR model.
3.  Implements a `GaussianProcessRegression` class from scratch.
4.  Trains the GPR model on the dataset.
5.  Makes predictions for heating and cooling loads.
6.  Visualizes the training data, the kernel, and the prediction results.

## Dataset

The analysis uses the Energy Efficiency dataset, which is contained in `ENB2012_data.xlsx`. This dataset comprises 768 samples and 8 features for 12 different building shapes.

### Features

- **X1**: Relative Compactness
- **X2**: Surface Area
- **X3**: Wall Area
- **X4**: Roof Area
- **X5**: Overall Height
- **X6**: Orientation
- **X7**: Glazing Area
- **X8**: Glazing Area Distribution

### Target Variables

- **y1**: Heating Load
- **y2**: Cooling Load

A detailed description of the data is available in `ENB2012_data_desc.md`.

## Requirements

The necessary Python packages for this project are listed in `requirements.txt`.

To install the dependencies, run the following command:

```bash
pip install -r requirements.txt
```

## Usage

To run the analysis and see the results, you need to execute the cells in the Jupyter Notebook `aml-a1.ipynb`.

1.  Start a Jupyter Notebook server in the project directory.
2.  Open `aml-a1.ipynb`.
3.  Run the cells sequentially to train the model and generate the plots.

The notebook will produce several plots, including a comparison of predicted versus actual values for the heating and cooling loads.
