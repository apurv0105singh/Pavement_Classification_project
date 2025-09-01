import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from scipy.stats import skew, kurtosis, entropy
from scipy.fft import fft
from imblearn.over_sampling import SMOTE

# 1. Read file
def file_read(file_path):
    with open(file_path, 'r') as file:
        data = file.readlines()
    data_list = []
    for line in data:
        row = line.strip().split(',')
        data_list.append(row)
    return data_list

train_data = file_read("C:/Users/DELL/Desktop/PROJECTS/Pavement_Classification_project/train.txt")
test_data = file_read("C:/Users/DELL/Desktop/PROJECTS/Pavement_Classification_project/test.txt")

# 2. Convert data to DataFrame
train_df = pd.DataFrame(train_data)
test_df = pd.DataFrame(test_data)

# 3. Rename columns
column_names_train = ["index", "label"]
for i in range(2, len(train_df.columns)):
    column_names_train.append(f"acc_{i}")
train_df.columns = column_names_train

column_names_test = ["index"]
for i in range(1, len(test_df.columns)):
    column_names_test.append(f"acc_{i}")
test_df.columns = column_names_test

# 4. Convert data types
for col in train_df.columns[2:]:
    train_df[col] = pd.to_numeric(train_df[col], errors='coerce')
for col in test_df.columns[1:]:
    test_df[col] = pd.to_numeric(test_df[col], errors='coerce')

# Fill Missing Values
train_df.fillna(0, inplace=True)
test_df.fillna(0, inplace=True)

# ---- Show sample raw data ----
print("\nSample of training data:")
print(train_df.head())

# Feature Extraction Function
def extract_features(series):
    series = np.asarray(series, dtype=np.float64)
    mean_val = np.mean(series)
    std_val = np.std(series)
    min_val = np.min(series)
    max_val = np.max(series)
    median_val = np.median(series)
    skewness = skew(series, nan_policy='omit')
    kurt = kurtosis(series, nan_policy='omit')
    value_range = max_val - min_val
    signal_energy = np.sum(np.square(series))
    rms = np.sqrt(np.mean(np.square(series)))
    mean_crossing_rate = np.sum(np.diff(np.sign(series - mean_val))) / len(series)
    ent = entropy(np.histogram(series, bins=10, density=True)[0])
    
    if len(series) > 1:
        fft_magnitude = np.mean(np.abs(fft(series)))
        psd = np.mean(np.abs(fft(series) ** 2))
    else:
        fft_magnitude = 0
        psd = 0
    
    first_diff = np.diff(series)
    second_diff = np.diff(first_diff)
    
    var_series = np.var(series)
    var_first_diff = np.var(first_diff)
    var_second_diff = np.var(second_diff)
    
    mobility = 0
    if var_series != 0:
        mobility = np.sqrt(var_first_diff / var_series)
    
    complexity = 0
    if var_first_diff != 0:
        complexity = np.sqrt(var_second_diff / var_first_diff)
    
    return [mean_val, std_val, min_val, max_val, median_val, skewness, kurt, value_range,
            signal_energy, rms, mean_crossing_rate, ent, fft_magnitude, psd, mobility, complexity]

train_features = train_df.iloc[:, 2:].apply(extract_features, axis=1, result_type='expand')
test_features = test_df.iloc[:, 1:].apply(extract_features, axis=1, result_type='expand')

# ---- Show sample extracted features ----
print("\nSample of extracted features:")
print(train_features.head())

# Plot feature distribution
plt.figure(figsize=(10,5))
plt.hist(train_features[0], bins=30, alpha=0.7, label="Mean Feature")
plt.title("Distribution of Mean Feature")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.legend()
plt.show()

# Encode Labels
encoder = LabelEncoder()
y_train = encoder.fit_transform(train_df['label'])

# Scale Features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(train_features)
X_test_scaled = scaler.transform(test_features)

# Balance Data
smote = SMOTE()
X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

# Split Data
X_train, X_val, y_train, y_val = train_test_split(X_train_bal, y_train_bal, test_size=0.2, random_state=42)

# Logistic Regression Model
lr_model = LogisticRegression(C=1.5, max_iter=4000, class_weight='balanced')
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_val)
f1_lr = f1_score(y_val, y_pred_lr, average='macro')
print("*" * 60)
print("F1 Score (Logistic Regression):", f1_lr)
print("*" * 60)

# Confusion matrix for LR
ConfusionMatrixDisplay(confusion_matrix(y_val, y_pred_lr), display_labels=encoder.classes_).plot(cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

# ANN Model
ann_model = Sequential()
ann_model.add(Dense(256, activation='relu', kernel_regularizer=l2(0.001), input_shape=(X_train.shape[1],)))
ann_model.add(BatchNormalization())
ann_model.add(Dropout(0.4))
ann_model.add(Dense(128, activation='relu', kernel_regularizer=l2(0.001)))
ann_model.add(BatchNormalization())
ann_model.add(Dropout(0.3))
ann_model.add(Dense(64, activation='relu'))
ann_model.add(Dense(3, activation='softmax'))

ann_model.compile(optimizer=Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Training
early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001)

history = ann_model.fit(
    X_train, y_train, 
    epochs=200, 
    batch_size=64, 
    validation_data=(X_val, y_val), 
    callbacks=[early_stopping, reduce_lr], 
    verbose=1
)

# ANN evaluation
y_pred_ann = np.argmax(ann_model.predict(X_val), axis=1)
f1_ann = f1_score(y_val, y_pred_ann, average='macro')
print("*" * 60)
print("F1 Score (ANN):", f1_ann)
print("*" * 60)

# Confusion matrix for ANN
ConfusionMatrixDisplay(confusion_matrix(y_val, y_pred_ann), display_labels=encoder.classes_).plot(cmap="Greens")
plt.title("Confusion Matrix - ANN")
plt.show()

# ---- Bar chart comparing F1-scores ----
plt.figure(figsize=(6,5))
plt.bar(["Logistic Regression", "ANN"], [f1_lr, f1_ann], color=["blue", "green"])
plt.title("Comparison of F1-Scores")
plt.ylabel("F1 Score (Macro)")
plt.ylim(0, 1)  # F1 ranges between 0 and 1
for i, v in enumerate([f1_lr, f1_ann]):
    plt.text(i, v + 0.02, f"{v:.3f}", ha='center', fontweight='bold')
plt.show()

# Best Model Selection
if f1_ann > f1_lr:
    test_preds = np.argmax(ann_model.predict(X_test_scaled), axis=1)
    print("\nBest Model: ANN")
else:
    test_preds = lr_model.predict(X_test_scaled)
    print("\nBest Model: Logistic Regression")

test_labels = encoder.inverse_transform(test_preds)
submission = pd.DataFrame({'index': test_df['index'], 'label': test_labels})
submission.to_csv('best_submission.csv', index=False)

print("\nBest model output saved as best_submission.csv")
