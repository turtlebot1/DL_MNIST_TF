import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import numpy as np
import os, shutil


#DNN
class DNN_Model(tf.keras.Model):
  def __init__(self, num_classes=10):
    super(DNN_Model, self).__init__()
    self.fc1 = layers.Dense(512, activation='relu', input_shape=(28*28,))
    self.fc2 = layers.Dense(256, activation='relu')
    self.fc3 = layers.Dense(128, activation='relu')
    self.fc4 = layers.Dense(num_classes, activation='softmax')
    self.flatten = layers.Flatten()

  def call(self, x):
    x = self.flatten(x)
    x = self.fc1(x)
    x = self.fc2(x)
    x = self.fc3(x)
    x = self.fc4(x)
    return x

class ConvNet_2D(tf.keras.Model):
  def __init__(self, num_classes=10):
    super(ConvNet_2D, self).__init__()
    self.conv1 = layers.Conv2D(16,kernel_size=3, padding='same')
    self.bn1= layers.BatchNormalization()
    self.conv2 = layers.Conv2D(32,kernel_size=3, padding='same')
    self.bn2= layers.BatchNormalization()
    self.conv3 = layers.Conv2D(64, kernel_size=3, padding='same')
    self.bn3= layers.BatchNormalization()
    self.pool = layers.MaxPooling2D(pool_size = (2,2))
    self.flatten = layers.Flatten()
    self.fc1 = layers.Dense(128, activation='relu') 
    self.fc2 = layers.Dense(64, activation='relu')
    self.fc3 = layers.Dense(num_classes, activation='softmax')

  def call(self,x):
    x = self.bn1(self.conv1(x))
    x = self.bn2(self.conv2(x))
    x = self.bn3(self.conv3(x))
    x = self.pool(x)
    x = self.flatten(x)
    x = self.fc1(x)
    x = self.fc2(x)
    x = self.fc3(x)
    return x

#VGG
class VGG(tf.keras.Model):
  def __init__(self, input_shape=(28, 28, 1), num_classes=10, learning_rate=0.001):
    super(VGG, self).__init__()
    self.conv1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=input_shape)
    self.conv2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')
    self.pool1 = layers.MaxPooling2D((2, 2))

    self.conv3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')
    self.conv4 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')
    self.pool2 = layers.MaxPooling2D((2, 2))
    self.flatten = layers.Flatten()
    self.fc1 = layers.Dense(256, activation='relu')
    self.dropout = layers.Dropout(0.5)
    self.fc2 = layers.Dense(num_classes, activation='softmax')

  def call(self, x):
    # Forward pass
    x = self.conv1(x)
    x = self.conv2(x)
    x = self.pool1(x)
    x = self.conv3(x)
    x = self.conv4(x)
    x = self.pool2(x)
    x = self.flatten(x)
    x = self.fc1(x)
    x = self.dropout(x)
    x = self.fc2(x)
    return x

class ResNetBlock(tf.keras.layers.Layer):
  def __init__(self, filters, kernel_size=3, stride=1):
    super(ResNetBlock, self).__init__()
    self.filters = filters
    self.kernel_size = kernel_size
    self.stride = stride

    self.conv1 = layers.Conv2D(self.filters, self.kernel_size, strides=self.stride, padding='same')
    self.bn1 = layers.BatchNormalization()
    self.relu = layers.ReLU()
    self.conv2 = layers.Conv2D(self.filters, self.kernel_size, strides=1, padding='same')
    self.bn2 = layers.BatchNormalization()
    if self.stride != 1:
      self.shortcut = layers.Conv2D(self.filters, 1, strides=self.stride, padding='same')
    else:
      self.shortcut = None
  def call(self, inputs):
    x = self.conv1(inputs)
    x = self.bn1(x)
    x = self.relu(x)
    x = self.conv2(x)
    x = self.bn2(x)
    if self.shortcut is not None:
      inputs = self.shortcut(inputs)
    x = layers.Add()([x, inputs])
    x = self.relu(x)
    return x

# Simple ResNet
class Resnet_MNIST(tf.keras.Model):
  def __init__(self, num_classes = 10):
    super(Resnet_MNIST, self).__init__()
    # self.inputs = layers.Input(shape=(28, 28, 1))
    self.num_classes = num_classes
    self.conv1 = layers.Conv2D(32, 3, padding='same', input_shape=(28, 28, 1))
    self.bn1 = layers.BatchNormalization()
    self.relu = layers.ReLU()
    self.res1 = ResNetBlock(32)
    # self.res2 = ResNetBlock(64, stride=2) 
    # self.res3 = ResNetBlock(128, stride=2)
    self.pool = layers.GlobalAveragePooling2D()
    self.fc1 = layers.Dense(32, activation='relu')
    self.fc2 = layers.Dense(self.num_classes, activation='softmax')
  def call(self, inputs):
    x = self.conv1(inputs)
    x = self.bn1(x)
    x = self.relu(x)
    x = self.res1(x)
    # x = self.res2(x)
    # x = self.res3(x)
    x = self.pool(x)
    x = self.fc1(x)
    x = self.fc2(x)
    return x

class DenseBlock2D(tf.keras.layers.Layer):
  def __init__(self, in_channels, growth_rate):
    super(DenseBlock2D, self).__init__()
    self.bn = layers.BatchNormalization()
    self.relu = layers.ReLU()
    self.conv = layers.Conv2D(growth_rate, kernel_size=3, padding='same')

  def call(self, x):
    out = self.conv(self.relu(self.bn(x)))
    out = layers.Concatenate(axis=-1)([x, out])
    return out

# Simple DenseNet
class DenseNet2D(tf.keras.Model):
  def __init__(self, num_classes=10, growth_rate=64, num_blocks=3):
    super(DenseNet2D, self).__init__()
    self.num_classes = num_classes
    self.growth_rate = growth_rate
    self.num_blocks = num_blocks

    self.conv1 = layers.Conv2D(self.growth_rate * 2, kernel_size=6, padding='same', input_shape=(28, 28, 1))

    self.blocks = []
    input_channels = self.growth_rate * 2
    for _ in range(self.num_blocks):
      self.blocks.append(DenseBlock2D(input_channels, self.growth_rate))
      input_channels += self.growth_rate
    self.bn = layers.BatchNormalization()
    self.relu = layers.ReLU()
    self.pool = layers.GlobalAveragePooling2D()

    self.fc = layers.Dense(self.num_classes, activation='softmax')

  def call(self, x):
    x = self.conv1(x)
    for block in self.blocks:
        x = block(x)
    x = self.relu(self.bn(x))
    x = self.pool(x)
    x = self.fc(x)
    return x

def test_model(model_class, model_weights="best_performance_model_weights.h5"):
    # Load data and model
  x_test = np.load("x_test.npy")
  y_test = np.load("y_test.npy")
#   Initialize network
  network = model_class(num_classes=10)
  _ = network(tf.zeros((1, 28, 28, 1))) 
  network.load_weights(model_weights)
#   Evaluate
  network.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
  test_loss, test_acc = network.evaluate(x_test, y_test)
  print(f"Test accuracy: {test_acc:.4f}")
  y_pred = network.predict(x_test)
  y_pred_labels = np.argmax(y_pred, axis=1)
  y_true_labels = np.argmax(y_test, axis=1)
#   F1 and AUC score
  f1 = f1_score(y_true_labels, y_pred_labels, average='weighted')
  print(f"F1 Score: {f1:.4f}")

  y_test_bin = label_binarize(y_test.argmax(axis=1), classes=np.arange(10))
  auc_score = roc_auc_score(y_test_bin, y_pred, average='macro', multi_class='ovr')
  print(f"AUC Score (macro-averaged): {auc_score:.4f}")
  os.makedirs("figures", exist_ok=True)
  plt.figure(figsize=(10, 8))
#   Plot ROC Curve
  for i in range(10):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred[:, i])
    auc_val = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {i} AUC = {auc_val:.4f}')
  plt.title("ROC Curves")
  plt.xlabel("False Positive Rate")
  plt.ylabel("True Positive Rate")
  plt.legend()
  plt.savefig("figures/Best_ROC_plot.png", dpi=200)
  plt.close()

  os.makedirs("figures/activations", exist_ok=True)
#   Ontain the first 2 layers for feature maps
  x = tf.convert_to_tensor(x_test[0:1], dtype=tf.float32)
  y1 = network.bn1(network.conv1(x)) if hasattr(network, "bn1") else network.conv1(x)
  y2 = network.bn2(network.conv2(y1)) if hasattr(network, "bn2") else network.conv2(y1)

  y1_np, y2_np = y1.numpy(), y2.numpy()
  print(y1_np.shape, y1_np.shape[-1], y2_np.shape[-1])
  num_filters = min(y1_np.shape[-1], y2_np.shape[-1], 8)
  plt.figure(figsize=(15, 6))
#   plot feature maps
  for i in range(num_filters):
    plt.subplot(2, num_filters, i + 1)
    plt.imshow(y1_np[0, :, :, i], cmap="viridis")
    plt.axis("off")
    plt.title(f"Conv1 Filter{i}", fontsize=8)

    plt.subplot(2, num_filters, num_filters + i + 1)
    plt.imshow(y2_np[0, :, :, i], cmap="viridis")
    plt.axis("off")
    plt.title(f"Conv2 Filter{i}", fontsize=8)

  plt.suptitle("Feature Maps- First 2 layers", fontsize=12)
  plt.tight_layout()
  plt.subplots_adjust(top=0.88)
  plt.savefig("figures/activations/first 2 layers.png", dpi=200)
  plt.close()


# Load and test on the saved model and data
# models = [DNN_Model, ConvNet_2D, VGG, Resnet_MNIST, DenseNet2D]
best_dl_model = VGG   # Choose the model which was best while training

test_model(best_dl_model)