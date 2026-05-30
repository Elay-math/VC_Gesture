import os
import cv2
import mediapipe as mp

VIDEO_PATH = "assets/scuba cat #memes #fyp.mp4"

# Config visual
SHOW_LANDMARKS = True
SHOW_TEXT = False

if not os.path.exists(VIDEO_PATH):
    print("No encontré el video")
    exit()
else:
    print("Video encontrado")


# Inicializar MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils


def es_puno_cerrado(hand_landmarks):
    """
    Detecta si una mano parece estar en puño cerrado.

    La idea:
    índice, medio, anular y meñique están cerrados si sus puntas
    están más abajo que sus articulaciones medias.
    """
    tips = [8, 12, 16, 20]

    dedos_cerrados = 0

    for tip in tips:
        punta = hand_landmarks.landmark[tip]
        articulacion_media = hand_landmarks.landmark[tip - 2]

        # En coordenadas de imagen, mayor y significa más abajo.
        if punta.y > articulacion_media.y:
            dedos_cerrados += 1

    return dedos_cerrados >= 4


# Abrir cámara
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No se pudo abrir la cámara.")
    exit()


# Abrir video
video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    print("No se pudo abrir el video.")
    cap.release()
    exit()


popup_abierto = False


while True:
    ret, frame = cap.read()

    if not ret:
        print("No se pudo leer el frame.")
        break

    # Voltear imagen tipo espejo
    frame = cv2.flip(frame, 1)

    # OpenCV usa BGR, MediaPipe usa RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Procesar frame con MediaPipe
    results = hands.process(rgb_frame)

    mano_izquierda_en_puno = False

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            # Dibujar landmarks
            if SHOW_LANDMARKS:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            # Detectar si MediaPipe la clasifica como Left o Right
            label = handedness.classification[0].label

            # Si la mano izquierda está en puño, activamos gesto
            if label == "Left":
                mano_izquierda_en_puno = es_puno_cerrado(hand_landmarks)

            if SHOW_TEXT:
                cv2.putText(
                    frame,
                    f"{label}",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

    gesto_activo = mano_izquierda_en_puno

    if SHOW_TEXT:
        estado = "GESTO ACTIVO" if gesto_activo else "GESTO INACTIVO"
        color = (0, 255, 0) if gesto_activo else (0, 0, 255)

        cv2.putText(
            frame,
            estado,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    if gesto_activo:
        ret_video, video_frame = video.read()

        # Si el video termina, reiniciarlo
        if not ret_video:
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_video, video_frame = video.read()

        if ret_video:
            popup_abierto = True
            video_frame = cv2.resize(video_frame, (480, 270))
            cv2.imshow("Popup Video", video_frame)

    else:
        if popup_abierto:
            cv2.destroyWindow("Popup Video")
            popup_abierto = False

            # Reiniciar video para la próxima activación
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)

    cv2.imshow("Hand Tracking", frame)

    # Presiona q para salir
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
video.release()
cv2.destroyAllWindows()