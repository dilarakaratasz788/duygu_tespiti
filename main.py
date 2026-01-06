import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) 

cap = cv2.VideoCapture(0)
LEFT_EYE=[159,145]
MOUTH=[13,14]
MOUTH_LEFT_RIGHT=[69,291]
LEFT_BROW=[65,158]

def get_point(index, landmarks, image_width, image_height):
    lm = landmarks.landmark[index]
    return np.array([int(lm.x * image_width), int(lm.y * image_height)])

def detect_emotion(landmarks, image_width, image_height):
    brow_point = get_point(65, landmarks, image_width, image_height)
    eye_point = get_point(159, landmarks, image_width, image_height)
    brow_lift = np.linalg.norm(brow_point - eye_point)

    mouth_left = get_point(61, landmarks, image_width, image_height)
    mouth_right = get_point(291, landmarks, image_width, image_height)
    mouth_width = np.linalg.norm(mouth_left - mouth_right)

    if brow_lift > 15:
        return "Saskin"
    elif mouth_width > 50:
        return "Mutlu"
    else:
        return "Notr"

while True:
    success, frame = cap.read()
    if not success:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    h, w, _ = frame.shape
    
    emotion = "Tespit Edilemiyor" # Varsayılan değer

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            emotion = detect_emotion(face_landmarks, w, h)
        
            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=(0,255,0), thickness=1)
            )

    cv2.putText(frame, f"Duygu:{emotion}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("Canli mimik ve duygu takibi", frame)

    if cv2.waitKey(10) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()