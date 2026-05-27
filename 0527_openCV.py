import os
import cv2
from deepface import DeepFace

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

input_dir = "face_data"
output_dir = "face_data_ok"
sub_folders = ["Sad", "Angry", "Happy"]

os.makedirs(output_dir, exist_ok=True)
image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

for folder in sub_folders:
    current_sub_dir = os.path.join(input_dir, folder)

    if not os.path.exists(current_sub_dir):
        continue

    for filename in os.listdir(current_sub_dir):
        if not filename.lower().endswith(image_extensions):
            continue

        image_path = os.path.join(current_sub_dir, filename)
        print(f"Processing: {folder}/{filename}")

        img = cv2.imread(image_path)
        if img is None:
            print(f"Cannot read image: {filename}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            face_img = img[y:y + h, x:x + w]
            try:
                result = DeepFace.analyze(
                    img_path=face_img,
                    actions=["emotion"],
                    enforce_detection=False,
                    detector_backend="skip"
                )
                emotion = result[0]["dominant_emotion"]

                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(img, emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            except Exception as e:
                print(f"Error analyzing face in {filename}: {e}")

        output_path = os.path.join(output_dir, f"{folder}_{filename}")
        cv2.imwrite(output_path, img)
        print(f"Saved: {output_path}")

print("All images processed.")