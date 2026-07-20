import cv2
from deepface import DeepFace

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

video = cv2.VideoCapture("sad.mp4")

if not video.isOpened():
    raise IOError("Cannot Open Webcam")

while video.isOpened():
    ret, frame = video.read()
    if not ret:
        break

    h, w = frame.shape[0:2]
    ratio = 400/w
    height = int(h*ratio)

    frame = cv2.resize(frame, (400, height))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=12)

    for x, y, w, h in face:
        image = cv2.rectangle(frame, (x, y), (x+w, y+h), (89, 2, 236), 1)
    
        face_roi = frame[y:y+h, x:x+w]

        try:
            analyze = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
            cv2.putText(frame, analyze[0]['dominant_emotion'], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (224, 77, 176), 2)
            print(analyze[0]['dominant_emotion'])
        except Exception as e:
            print(e)


    cv2.imshow('Video', frame)

    if cv2.waitKey(1)!=-1:
        break

video.release()
cv2.destroyAllWindows()