import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from collections import Counter

# Memuat data dari file pickle
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Menampilkan informasi dataset
print("--- Informasi Dataset ---")
print(f"Tipe data: {type(data_dict['data'])}")
print(f"Jumlah sampel: {len(data_dict['data'])}")
print("Panjang tiap elemen:", [len(x) if isinstance(x, list) else 'Not a list' for x in data_dict['data']])
print()

# Mengonversi data menjadi array numpy dengan penanganan panjang yang tidak seragam
# Hanya ambil data dengan panjang 42
data = np.array([x for x in data_dict['data'] if len(x) == 42])
labels = np.asarray(data_dict['labels'])[:len(data)]  # Sesuaikan label dengan data yang valid

# Periksa distribusi label
label_counts = Counter(labels)
print("--- Distribusi Label ---")
for label, count in label_counts.items():
    print(f"Label {label}: {count} sampel")
print()

# Menghapus label dengan kurang dari 2 sampel
valid_labels = [label for label, count in label_counts.items() if count >= 2]
valid_indices = [i for i, label in enumerate(labels) if label in valid_labels]
data = data[valid_indices]
labels = labels[valid_indices]

# Membagi data menjadi data latih dan data uji
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels
)

# Membuat dan melatih model
model = RandomForestClassifier(n_estimators=100, random_state=42)  # Menambahkan parameter
model.fit(x_train, y_train)

# Melakukan prediksi pada data uji
y_predict = model.predict(x_test)

# Menghitung akurasi
score = accuracy_score(y_predict, y_test)
print("--- Hasil Evaluasi Model ---")
print(f"Akurasi: {score * 100:.2f}%")

# Menampilkan Confusion Matrix
cm = confusion_matrix(y_test, y_predict)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=np.unique(labels), yticklabels=np.unique(labels))
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# Menampilkan Classification Report
print("--- Laporan Klasifikasi ---")
report = classification_report(y_test, y_predict, target_names=[str(label) for label in np.unique(labels)])
print(report)

# Menampilkan Histogram Akurasi
plt.figure(figsize=(6, 4))
sns.barplot(x=['Accuracy'], y=[score], palette='viridis')
plt.title('Model Accuracy')
plt.ylim(0, 1)
plt.ylabel('Accuracy Score')
plt.show()

# Menyimpan model ke file
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)