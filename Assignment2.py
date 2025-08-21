import numpy as np
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.datasets import mnist  # type: ignore


class Class_Train_Node_SVM:
    def __init__(self, input_dim, C=1.0):
        # Initialize weights and bias
        self.weights = np.zeros(input_dim)
        self.bias = 0.0
        self.C = C  # regularization strength

    def predict(self, X):
        # Return prediction: +1 or -1
        scores = np.dot(X, self.weights) + self.bias
        return np.where(scores >= 0, 1, -1)

    def hinge_loss(self, X, y):
        # Hinge loss with L2 regularization
        distances = 1 - y * (np.dot(X, self.weights) + self.bias)
        distances = np.maximum(0, distances)
        hinge = self.C * np.mean(distances)
        reg = 0.5 * np.dot(self.weights, self.weights)
        return reg + hinge

    def train(self, X, y, iterations, learning_rate):
        # y must be +1 or -1 for SVM
        n_samples, n_features = X.shape

        for it in range(iterations):
            for i in range(n_samples):
                x_i = X[i]
                y_i = y[i]
                condition = y_i * (np.dot(self.weights, x_i) + self.bias) >= 1
                if condition:
                    # Gradient when no hinge loss (correct classification with margin)
                    grad_w = self.weights
                    grad_b = 0
                else:
                    # Misclassified or within margin
                    grad_w = self.weights - self.C * y_i * x_i
                    grad_b = -self.C * y_i

                # Update weights and bias
                self.weights -= learning_rate * grad_w
                self.bias -= learning_rate * grad_b

        # Return predictions after training
        return self.predict(X)


class Class_Growing_Tree_SVM:
    def __init__(self, max_depth=5, C=1.0):
        self.max_depth = max_depth
        self.C = C
        self.tree = []
        self.accuracies = {'train_list': [], 'validation_list': [], 'test_list': []}
        self.losses = {'train_list': [], 'validation_list': [], 'test_list': []}

    def Growing_Tree_Recursively(self, X_train, y_train, X_validation, y_validation, X_test, y_test,
                                iterations, learning_rate, depth=0):
        if depth == self.max_depth or X_train.shape[0] == 0:
            return

        node = Class_Train_Node_SVM(X_train.shape[1], C=self.C)
        predictions = node.train(X_train, y_train, iterations, learning_rate)
        self.tree.append(node)

        self.updating_accuracy_loss(X_train, y_train, X_validation, y_validation, X_test, y_test, depth)

        # Find misclassified samples for further node creation
        misclassified_indexes = np.where(predictions != y_train)[0]

        if misclassified_indexes.size > 0:
            X_misclassified = X_train[misclassified_indexes]
            y_misclassified = y_train[misclassified_indexes]
            self.Growing_Tree_Recursively(X_misclassified, y_misclassified, X_validation, y_validation, X_test, y_test,
                                         iterations, learning_rate, depth + 1)

    def updating_accuracy_loss(self, X_train, y_train, X_validation, y_validation, X_test, y_test, depth):
        train_accuracy, train_loss = self.compute_accuracy_loss(X_train, y_train)
        validation_accuracy, validation_loss = self.compute_accuracy_loss(X_validation, y_validation)
        test_accuracy, test_loss = self.compute_accuracy_loss(X_test, y_test)

        self.accuracies['train_list'].append(train_accuracy)
        self.accuracies['validation_list'].append(validation_accuracy)
        self.accuracies['test_list'].append(test_accuracy)

        self.losses['train_list'].append(train_loss)
        self.losses['validation_list'].append(validation_loss)
        self.losses['test_list'].append(test_loss)

        print(f"Depth -> {depth}: Train Acc={train_accuracy*100:.2f}%, Validation Acc={validation_accuracy*100:.2f}%, Test Acc={test_accuracy*100:.2f}%")

    def compute_accuracy_loss(self, X, y):
        correct = 0
        loss = 0
        n = X.shape[0]

        for i in range(n):
            prediction = None
            # Predict sample using the first node in the tree that classifies it correctly
            for node in self.tree:
                pred = node.predict(X[i])
                if pred == y[i]:
                    prediction = pred
                    break
            if prediction is None:
                # No node classified correctly, use last node prediction
                prediction = self.tree[-1].predict(X[i])

            correct += (prediction == y[i])
            # Hinge loss for that sample:
            margin = y[i] * (np.dot(X[i], self.tree[-1].weights) + self.tree[-1].bias)
            loss += max(0, 1 - margin)

        accuracy = correct / n
        avg_loss = loss / n
        return accuracy, avg_loss

    def Growning_Tree_plot_graph_(self):
        plt.figure(figsize=(14, 6))

        plt.subplot(1, 2, 1)
        plt.plot(self.accuracies['train_list'], label='Train Accuracy')
        plt.plot(self.accuracies['validation_list'], label='Validation Accuracy')
        plt.plot(self.accuracies['test_list'], label='Test Accuracy')
        plt.xlabel('Tree Depth')
        plt.ylabel('Accuracy')
        plt.title('Accuracy vs. Tree Depth')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(self.losses['train_list'], label='Train Loss')
        plt.plot(self.losses['validation_list'], label='Validation Loss')
        plt.plot(self.losses['test_list'], label='Test Loss')
        plt.xlabel('Tree Depth')
        plt.ylabel('Loss')
        plt.title('Hinge Loss vs. Tree Depth')
        plt.legend()

        plt.show()


# Load MNIST data
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Preprocess - flatten and normalize
X_train = X_train.reshape(X_train.shape[0], -1) / 255.0
X_test = X_test.reshape(X_test.shape[0], -1) / 255.0

# Validation set
x_validation = X_train[-10000:]
y_validation = y_train[-10000:]
X_train = X_train[:-10000]
y_train = y_train[:-10000]

# User inputs
learning_rate = float(input("\nEnter Learning Rate (e.g., 0.001): "))
iterations = int(input("Enter Number of Iterations per Node (e.g., 10): "))
C = float(input("Enter regularization parameter C (e.g., 1.0): "))
print()

# Train one-vs-all for each digit (convert labels to +1/-1)
for digit in range(10):
    print(f"\nTraining tree-structured SVM for digit {digit} vs all")

    y_train_binary = np.where(y_train == digit, 1, -1)
    y_validation_binary = np.where(y_validation == digit, 1, -1)
    y_test_binary = np.where(y_test == digit, 1, -1)

    growing_tree_svm = Class_Growing_Tree_SVM(max_depth=5, C=C)
    growing_tree_svm.Growing_Tree_Recursively(X_train, y_train_binary,
                                             x_validation, y_validation_binary,
                                             X_test, y_test_binary,
                                             iterations, learning_rate)

    growing_tree_svm.Growning_Tree_plot_graph_()
