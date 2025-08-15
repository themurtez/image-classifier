# Cat vs Dog Image Classifier

A deep learning model that classifies images of cats and dogs using TensorFlow and Keras.

## Project Structure
```
cat_dog_classifier/
├── data/
│   ├── train/
│   │   ├── cats/
│   │   └── dogs/
│   └── test/
│       ├── cats/
│       └── dogs/
├── models/
│   └── cat_dog_classifier.h5
├── notebooks/
├── src/
│   ├── train.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## Setup

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd cat_dog_classifier
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset:
   - Download the [Dogs vs Cats dataset](https://www.kaggle.com/c/dogs-vs-cats/data) from Kaggle
   - Extract the training and test images into the `data/train` and `data/test` directories
   - The structure should be:
     ```
     data/
     ├── train/
     │   ├── cats/
     │   └── dogs/
     └── test/
         ├── cats/
         └── dogs/
     ```

## Training the Model

Run the training script:
```bash
python src/train.py
```

The model will be saved to `models/cat_dog_classifier.h5` after training completes.

## Making Predictions

To classify an image:
```bash
python src/predict.py path/to/your/image.jpg
```

## Model Architecture

The model uses a CNN with the following architecture:
- 3 Convolutional blocks (Conv2D + MaxPooling2D)
- Flatten layer
- Dense layers with Dropout for regularization
- Binary classification output (Cat/Dog)

## Training Curves

After training, the script will generate a `training_history.png` file showing the training and validation accuracy/loss curves.

## Requirements

- Python 3.7+
- TensorFlow 2.12.0+
- NumPy
- Matplotlib
- OpenCV
- Pillow
- scikit-learn

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
