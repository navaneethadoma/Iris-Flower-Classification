# Iris Flower Classification Using Machine Learning

## Project Description
This project uses Machine Learning to classify Iris flowers into three categories based on their measurements. It uses the K-Nearest Neighbors (KNN) algorithm.

## Dataset
The Iris dataset contains 150 records with four features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

### Flower Categories
1. Setosa
2. Versicolor
3. Virginica

## Technologies Used
- Python
- Scikit-learn
- Pillow

## Machine Learning Algorithm
K-Nearest Neighbors (KNN) Classification with 3 neighbors.

## Project Implementation
1. Loaded the Iris dataset.
2. Explored the dataset and its features.
3. Separated input and output data.
4. Split the dataset into training and testing sets.
5. Trained the KNN classification model.
6. Predicted flower categories.
7. Evaluated model accuracy.
8. Tested new flower measurements.
9. Displayed the corresponding flower image using Pillow.

## Dataset Split
- Training data: 120 records (80%)
- Testing data: 30 records (20%)

## Results
- Model accuracy: 100% on the test split.
- Successfully predicted all 30 test records.
- Successfully displayed flower images for Setosa, Versicolor and Virginica.

## How to Run

### 1. Install required libraries

```bash
python -m pip install pandas scikit-learn pillow
```

### 2. Run the program

```bash
python iris_classifier.py
```

## Conclusion
This project demonstrates a basic supervised machine learning classification model that identifies Iris flower categories based on their measurements and displays the corresponding flower images.
