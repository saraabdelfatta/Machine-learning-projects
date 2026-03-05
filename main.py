#importing dataset that realted to the dataset
from matplotlib import pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

#step 1 loading the dataset in the model 
# Load the Breast Cancer dataset
data = load_breast_cancer()
X = data.data
y = data.target
print(X.shape)
print(y.shape)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

#step 2 prepare the model to train
# Create a Perceptron model
#Here max_iter defines the number of times the madel are used to train on the same dataset.
# and eta0 is the learning parameter.
clf = Perceptron(max_iter=1000, eta0=0.1)

# Training the Perceptron Model
# Train the model
clf.fit(X_train, y_train)

#trained Perceptron model to make predictions on the testing data after training.
# Make predictions
y_pred = clf.predict(X_test)
print(y_pred)

#We assess the model's accuracy in identifying malignant or benign tumors.
# Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Calculate confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = conf_matrix, display_labels = [False, True])

cm_display.plot()
plt.show()
