import os
import cv2
import mediapipe as mp

# Direktori untuk menyimpan data
DATA_DIR = './data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 26  # A-Z (26 kelas)
dataset_size = 120  # Jumlah gambar per kelas

# Inisialisasi kamera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.3)
mp_drawing = mp.solutions.drawing_utils

for j in range(number_of_classes):
    # Buat direktori untuk kelas saat ini
    class_dir = os.path.join(DATA_DIR, f'class_{j}')
    os.makedirs(class_dir, exist_ok=True)

    print(f"Siap untuk mengumpulkan data untuk kelas '{chr(65 + j)}'")
    print(f"Tekan 'Q' untuk memulai.")
    collecting_data = False
    counter = 0  # Reset counter untuk setiap kelas

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal mengambil frame. Keluar...")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        # Tampilkan pesan status
        if collecting_data:
            message = f'Kelas {chr(65 + j)}: Mengumpulkan ({counter}/{dataset_size})'
            color = (0, 255, 0)
        else:
            message = f"Tekan 'Q' untuk mulai mengambil data :)"
            color = (0, 0, 255)
  

        cv2.putText(frame, message, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # Deteksi tangan dan simpan data saat collecting_data = True
        if results.multi_hand_landmarks and collecting_data:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Simpan gambar ke direktori kelas
                image_path = os.path.join(class_dir, f'image_{counter}.jpg')
                cv2.imwrite(image_path, frame)
                counter += 1

                # Jika pengumpulan selesai untuk kelas ini, keluar dari loop
                if counter >= dataset_size:
                    print(f"Pengumpulan data untuk kelas '{chr(65 + j)}' selesai.")
                    collecting_data = False
                    break

        # Tampilkan frame
        cv2.imshow('Pengumpulan Data Gesture', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') and not collecting_data:
            print(f"Memulai pengumpulan data untuk kelas '{chr(65 + j)}'...")
            collecting_data = True
        elif key == 27:  # ESC untuk keluar dari program
            print("Keluar dari program.")
            cap.release()
            cv2.destroyAllWindows()
            exit()

        # Jika selesai mengumpulkan data untuk kelas saat ini, keluar dari loop
        if counter >= dataset_size:
            break

cap.release()
cv2.destroyAllWindows()
