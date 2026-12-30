
# Import required libraries
from PIL import Image
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load the Iris dataset
iris = load_iris()

print("Dataset loaded successfully!")

print("Features:")
print(iris.feature_names)

print("Flower categories:")
print(iris.target_names)

print("Dataset shape:")
print(iris.data.shape)

# Step 2: Separate input and output data
X = iris.data
y = iris.target

print("Input data (X):")
print(X.shape)

print("Output data (y):")
print(y.shape)

# Step 3: Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

# Step 4: Create and train KNN model
model = KNeighborsClassifier(n_neighbors=3)

model.fit(X_train, y_train)

print("Model training completed!")

# Step 5: Predict flower categories
y_pred = model.predict(X_test)

print("Predicted categories:")
print(y_pred)

print("Actual categories:")
print(y_test)

# Step 6: Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

# Step 7: Test with a new flower
new_flower = [[6.5, 3.0, 5.2, 2.0]]

prediction = model.predict(new_flower)

flower_name = iris.target_names[prediction[0]]

print("New flower measurements:", new_flower)
print("Predicted flower category:", flower_name)

# Step 8: Display the predicted flower image
image_path = "images/" + flower_name + ".jpg"

image = Image.open(image_path)

image.show()
