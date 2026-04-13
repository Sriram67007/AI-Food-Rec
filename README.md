# AI-based Food Recognition using CNN

## Description
This project classifies food images using a Convolutional Neural Network (CNN).

## Features
- Image classification
- Data augmentation
- CNN-based deep learning model

## How to Run

### Step 1: Install dependencies
pip install -r requirements.txt

### Step 2: Train model
cd src
python train.py

### Step 3: Predict
python predict.py

## Dataset Structure
dataset/
 ├── train/
 └── test/

Each folder should contain subfolders for each food class.

## Output
Model saved in:
models/food_model.h5