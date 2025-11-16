import pickle
import cv2
import mediapipe as mp
import numpy as np

# Load model
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# Buka kamera laptop (indeks 0 untuk kamera bawaan)
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Inisialisasi MediaPipe Hands
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.3)

# Label klasifikasi (misalnya, untuk huruf A, B, dan C)
labels_dict = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J', 
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S', 
    19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z'}

while True:
    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame. Exiting...")
        break

    # Flip frame horizontal untuk mirror view
    H, W, _ = frame.shape

    # Konversi frame ke RGB untuk MediaPipe
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Deteksi tangan
    results = hands.process(frame_rgb)

    # Jika mendeteksi tangan
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Gambar landmark tangan pada frame
            mp_drawing.draw_landmarks(
                frame,  # gambar input
                hand_landmarks,  # output model
                mp_hands.HAND_CONNECTIONS,  # koneksi antar-titik
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

            # Ambil koordinat x, y dari landmark
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y

                x_.append(x)
                y_.append(y)

            # Hitung normalisasi koordinat
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                data_aux.append(x - min(x_))
                data_aux.append(y - min(y_))

            # Koordinat bounding box untuk tangan
            x1 = int(min(x_) * W) - 10
            y1 = int(min(y_) * H) - 10

            x2 = int(max(x_) * W) + 10
            y2 = int(max(y_) * H) + 10

            # Prediksi huruf menggunakan model jika data_aux memiliki panjang yang benar (42 fitur)
            if len(data_aux) == 42:
                prediction = model.predict([np.asarray(data_aux)])
                predicted_character = labels_dict[int(prediction[0])]
                
                # Menghitung probabilitas prediksi
                probabilities = model.predict_proba([np.asarray(data_aux)])
                confidence = np.max(probabilities) * 100  # Menghitung akurasi dalam persen
            else:
                predicted_character = "Invalid Input"
                confidence = 0.0

            # Gambar kotak dan teks prediksi pada frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                f'Predicted: {predicted_character} ({confidence:.2f}%)',
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 0, 255),
                3,
                cv2.LINE_AA,
            )
    else:
        # Jika tidak ada tangan terdet eksi, tampilkan pesan default
        cv2.putText(
            frame,
            'No hand detected',
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (255, 0, 0),
            3,
            cv2.LINE_AA,
        )

    # Tampilkan frame
    cv2.imshow('Hand Gesture Recognition', frame)

    # Keluar dari loop jika tombol 'q' ditekan
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Lepaskan kamera dan tutup jendela
cap.release()
cv2.destroyAllWindows()