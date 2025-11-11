
from collections import deque
# Historial para suavizar y medir tendencia (solo para perfil)
angle_history = deque(maxlen=15)  # ~0.5 segundos si procesas a 30 FPS
# Historial para suavizar parpadeo (EAR)
ear_low_history = deque(maxlen=5)  # más sensible

# Ángulo entre tres puntos
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

# Detección de somnolencia en perfil usando landmarks de FaceMesh
def detect_profile_drowsiness(face_landmarks, side="left"):
    if side == "left":
        ear_idx = 234
    else:
        ear_idx = 454

    nose = face_landmarks[1]
    chin = face_landmarks[152]
    ear = face_landmarks[ear_idx]

    angle = calculate_angle(ear, nose, chin)
    angle_history.append(angle)
    smoothed_angle = np.mean(angle_history)
    if len(angle_history) > 5:
        delta = angle_history[-1] - angle_history[0]
    else:
        delta = 0
    # ALERTA si el ángulo suavizado es mayor a -130 (más cercano a 0)
    if smoothed_angle < -150:
        state = "NORMAL"
        color = (0, 255, 0)
    elif -150 <= smoothed_angle < -130:
        state = "ALERTA BAJA"
        color = (0, 255, 255)
    elif smoothed_angle >= -130:
        state = "ALERTA ALTA"
        color = (0, 0, 255)
    # Si el ángulo disminuye rápido, aumentar alerta
    if delta < -10 and smoothed_angle < 130:
        state = "ALERTA ALTA"
        color = (0, 0, 255)
    return state, color, smoothed_angle
# Calcula el EAR (Eye Aspect Ratio) para un ojo
def eye_aspect_ratio(eye_landmarks):
    A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

# Nivel de alerta por EAR
def get_ear_alert_level(ear):
    if ear > 0.25:
        return "NORMAL", (0, 255, 0)
    elif 0.20 < ear <= 0.25:
        return "ALERTA BAJA", (0, 255, 255)
    elif 0.15 < ear <= 0.20:
        return "ALERTA MEDIA", (0, 165, 255)
    else:
        return "ALERTA ALTA", (0, 0, 255)

# Calcula el ángulo entre tres puntos (para perfil)
def calculate_profile_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return np.degrees(angle)
import argparse
from collections import deque
import winsound
import cv2
import mediapipe as mp
import numpy as np
import time

# MediaPipe utilities
mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# Función para calcular inclinación frontal de la cabeza (arriba-abajo)
def calculate_head_tilt_vertical(landmarks):
    """
    Calcula la inclinación vertical de la cabeza usando puntos del rostro.
    Retorna un valor donde valores negativos indican cabeza hacia abajo (somnolencia).
    """
    # Usar puntos de la nariz y de la barbilla para determinar inclinación
    nose = landmarks[1]  # Punta de la nariz (índice 1 en FaceMesh)
    chin = landmarks[152]  # Barbilla (índice 152 en FaceMesh)
    
    # Diferencia vertical: si chin es más bajo que nose, es negativo (cabeza abajo)
    tilt = nose[1] - chin[1]
    return tilt


def calculate_head_tilt_profile(pose_landmarks):
    """
    Calcula la inclinación de la cabeza en vista de perfil.
    Usa hombro, oído y cadera para determinar si la cabeza está hacia adelante.
    """
    # Usar oído (ear) y hombro para determinar inclinación
    left_ear = pose_landmarks[3]  # Left ear
    right_ear = pose_landmarks[4]  # Right ear
    left_shoulder = pose_landmarks[11]  # Left shoulder
    right_shoulder = pose_landmarks[12]  # Right shoulder
    
    # Calcular promedio
    ear_y = (left_ear.y + right_ear.y) / 2
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
    
    # Si la oreja está más abajo que el hombro, la cabeza está hacia adelante
    tilt = shoulder_y - ear_y
    return tilt


# Función para determinar nivel de alerta por inclinación de cabeza (vista frontal)
def get_head_tilt_alert_level_frontal(tilt_value):
    """
    Detecta somnolencia por inclinación de cabeza en vista frontal.
    tilt_value positivo significa cabeza hacia abajo (somnolencia).
    """
    if tilt_value < 15:
        return "NORMAL", (0, 255, 0)  # Verde - Cabeza erguida
    elif 15 <= tilt_value < 30:
        return "ALERTA BAJA", (0, 255, 255)  # Amarillo - Leve inclinación
    elif 30 <= tilt_value < 50:
        return "ALERTA MEDIA", (0, 165, 255)  # Naranja - Inclinación media
    else:
        return "ALERTA ALTA", (0, 0, 255)  # Rojo - Cabeza muy inclinada


# Función para determinar nivel de alerta por inclinación de cabeza (vista de perfil)
def get_head_tilt_alert_level_profile(tilt_value):
    """
    Detecta somnolencia por inclinación de cabeza en vista de perfil.
    tilt_value positivo significa cabeza hacia adelante (somnolencia).
    """
    if tilt_value < 0.05:
        return "NORMAL", (0, 255, 0)  # Verde - Postura correcta
    elif 0.05 <= tilt_value < 0.10:
        return "ALERTA BAJA", (0, 255, 255)  # Amarillo - Leve inclinación
    elif 0.10 <= tilt_value < 0.15:
        return "ALERTA MEDIA", (0, 165, 255)  # Naranja - Inclinación media
    else:
        return "ALERTA ALTA", (0, 0, 255)  # Rojo - Cabeza muy inclinada hacia adelante


# Índices de puntos del ojo (MediaPipe FaceMesh) - usado para referencia
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def open_cameras(indices):
    """Intenta abrir múltiples cámaras. Devuelve lista de (index, VideoCapture) abiertas."""
    caps = []
    for i in indices:
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"✅ Cámara {i} iniciada.")
            caps.append((i, cap))
        else:
            print(f"No se pudo abrir la cámara {i}.")
    return caps


def process_frame(frame, face_mesh, pose, camera_id):
    """
    Procesa frame para detección de somnolencia por inclinación de cabeza.
    camera_id: 0 = vista frontal, 1 = vista de perfil
    Devuelve frame anotado y nivel de alerta.
    """
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    alert = "SIN DETECCION"
    alert_color = (255, 255, 255)

    if camera_id == 0:
        cv2.putText(frame, "VISTA FRONTAL", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    else:
        cv2.putText(frame, "VISTA PERFIL", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    pose_results = pose.process(frame_rgb)
    face_results = face_mesh.process(frame_rgb)
    h, w, _ = frame.shape
    alert_pose = "SIN DETECCION"
    color_pose = (255, 255, 255)
    alert_ear = "SIN DETECCION"
    color_ear = (255, 255, 255)
    tilt = None
    ear = None

    # --- OJOS (EAR) ---
    if face_results.multi_face_landmarks:
        face_landmarks = face_results.multi_face_landmarks[0]
        face_points = np.array([[p.x * w, p.y * h] for p in face_landmarks.landmark])
        left_eye = face_points[LEFT_EYE]
        right_eye = face_points[RIGHT_EYE]
        left_EAR = eye_aspect_ratio(left_eye)
        right_EAR = eye_aspect_ratio(right_eye)
        ear = (left_EAR + right_EAR) / 2.0
        # Más sensible: umbral 0.22 y solo 3 frames bajos
        ear_low_history.append(ear < 0.22)
        if sum(ear_low_history) >= 3:
            alert_ear, color_ear = get_ear_alert_level(ear)
        else:
            alert_ear, color_ear = "NORMAL", (0, 255, 0)
        for idx in LEFT_EYE + RIGHT_EYE:
            cv2.circle(frame, tuple(face_points[idx].astype(int)), 2, (0, 255, 255), -1)
        cv2.putText(frame, f"EAR: {ear:.2f}", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_ear, 2)

    # --- POSE/INCLINACION ---
    if camera_id == 1 and face_results.multi_face_landmarks:
        # PERFIL: usar FaceMesh y ángulo suavizado (sin hombros)
        face_landmarks = face_results.multi_face_landmarks[0]
        face_points = np.array([[p.x * w, p.y * h] for p in face_landmarks.landmark])
        state, color, smoothed_angle = detect_profile_drowsiness(face_points, side="left")
        alert_pose, color_pose = state, color
        cv2.putText(frame, f"Angulo suavizado: {smoothed_angle:.1f}", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        # Dibujar puntos clave
        for idx in [1, 152, 234]:
            cv2.circle(frame, tuple(face_points[idx].astype(int)), 5, (0, 255, 0), -1)
    elif pose_results.pose_landmarks:
        # FRONTAL: usar pose y diferencia vertical nariz-hombros
        landmarks = pose_results.pose_landmarks.landmark
        nose = [landmarks[mp_pose.PoseLandmark.NOSE.value].x * w, landmarks[mp_pose.PoseLandmark.NOSE.value].y * h]
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * w, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * h]
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * w, landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * h]
        shoulder_mid = [(left_shoulder[0] + right_shoulder[0]) / 2, (left_shoulder[1] + right_shoulder[1]) / 2]
        tilt = nose[1] - shoulder_mid[1]
        if tilt < -140 :
            alert_pose, color_pose = "NORMAL", (0, 255, 0)
        elif -140 <= tilt < -130:
            alert_pose, color_pose = "ALERTA BAJA", (0, 255, 255)
        elif -130 <= tilt < -120:
            alert_pose, color_pose = "ALERTA MEDIA", (0, 165, 255)
        else:
            alert_pose, color_pose = "ALERTA ALTA", (0, 0, 255)
        # Dibujar puntos
        cv2.circle(frame, tuple(np.array(nose, dtype=int)), 5, (0, 255, 0), -1)
        cv2.circle(frame, tuple(np.array(left_shoulder, dtype=int)), 5, (255, 0, 0), -1)
        cv2.circle(frame, tuple(np.array(right_shoulder, dtype=int)), 5, (255, 0, 0), -1)
        mp_drawing.draw_landmarks(frame, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        cv2.putText(frame, f"Inclinacion: {tilt:.1f}", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # --- ALERTA FINAL ---
    levels = {"NORMAL": 0, "ALERTA BAJA": 1, "ALERTA MEDIA": 2, "ALERTA ALTA": 3, "SIN DETECCION": 0}
    final_level = max(levels.get(alert_pose, 0), levels.get(alert_ear, 0))
    if final_level == 0:
        final_alert, final_color = "NORMAL", (0, 255, 0)
    elif final_level == 1:
        final_alert, final_color = "ALERTA BAJA", (0, 255, 255)
    elif final_level == 2:
        final_alert, final_color = "ALERTA MEDIA", (0, 165, 255)
    else:
        final_alert, final_color = "ALERTA ALTA", (0, 0, 255)

    cv2.putText(frame, f"Estado: {final_alert}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, final_color, 2)
    return frame, final_alert


def combine_alerts(alerts):
    """Combina alertas de ambas cámaras en un nivel general de somnolencia."""
    levels = {"NORMAL": 0, "ALERTA BAJA": 1, "ALERTA MEDIA": 2, "ALERTA ALTA": 3, "SIN DETECCION": 0}
    max_level = max(levels.get(alert, 0) for alert in alerts)
    if max_level == 0:
        return "NORMAL", (0, 255, 0)
    elif max_level == 1:
        return "ALERTA BAJA", (0, 255, 255)
    elif max_level == 2:
        return "ALERTA MEDIA", (0, 165, 255)
    else:
        return "ALERTA ALTA", (0, 0, 255)


def parse_cam_list(s):
    """Parsea una lista separada por comas de índices de cámara, e.g. '0,1' -> [0,1]."""
    parts = [p.strip() for p in s.split(",") if p.strip() != ""]
    return [int(p) for p in parts]


def main():

    parser = argparse.ArgumentParser(description="Detección de ojos y postura para somnolencia en dos cámaras")
    parser.add_argument("--cams", type=str, default="0,1",
                        help="Índices de cámaras separados por coma. Ejemplo: --cams 0,1")
    args = parser.parse_args()

    cam_indices = parse_cam_list(args.cams)
    if len(cam_indices) != 2:
        print("Se requieren exactamente dos cámaras (e.g., --cams 0,1).")
        return

    caps = open_cameras(cam_indices)
    if len(caps) != 2:
        print("No se pudieron abrir ambas cámaras. Saliendo.")
        return

    # Configuración de suavizado de alertas
    ALERT_LEVELS = ["NORMAL", "ALERTA BAJA", "ALERTA MEDIA", "ALERTA ALTA"]
    alert_counters = [0, 0]  # Por cámara
    alert_states = ["NORMAL", "NORMAL"]
    alert_general_counter = 0
    alert_general_state = "NORMAL"
    FRAMES_TO_CONFIRM = 30  # Cuántos frames debe persistir el nuevo nivel para cambiar (más tiempo)

    # Sonidos por nivel de alerta
    ALERT_SOUNDS = {
        "ALERTA BAJA": (800, 200),
        "ALERTA MEDIA": (1000, 200),
        "ALERTA ALTA": (1200, 400)
    }
    last_sound_played = "NORMAL"
    last_beep_time = 0
    BEEP_INTERVAL = 0.7  # segundos entre beeps

    # Crear modelos MediaPipe
    with mp_face_mesh.FaceMesh(refine_landmarks=True) as face_mesh, \
         mp_pose.Pose() as pose:
        print("Presiona 'q' para salir.")
        try:
            while True:
                frames = []
                alerts = []

                for idx, (cam_idx, cap) in enumerate(caps):
                    ret, frame = cap.read()
                    if not ret:
                        print(f"Frame no disponible en cámara {cam_idx}")
                        frame = np.zeros((480, 640, 3), dtype=np.uint8)

                    annotated, alert = process_frame(frame, face_mesh, pose, camera_id=idx)
                    frames.append(annotated)

                    # Suavizado de alerta por cámara
                    if alert == alert_states[idx]:
                        alert_counters[idx] = 0
                    else:
                        alert_counters[idx] += 1
                        if alert_counters[idx] >= FRAMES_TO_CONFIRM:
                            alert_states[idx] = alert
                            alert_counters[idx] = 0
                    alerts.append(alert_states[idx])

                # Concatenar frames horizontalmente
                combined_frame = np.hstack(frames)

                # Agregar alerta combinada (suavizada)
                overall_alert, color = combine_alerts(alerts)
                levels = {"NORMAL": 0, "ALERTA BAJA": 1, "ALERTA MEDIA": 2, "ALERTA ALTA": 3}
                # Si el nuevo estado es menor o igual al actual, baja inmediatamente
                if levels[overall_alert] <= levels[alert_general_state]:
                    alert_general_state = overall_alert
                    alert_general_counter = 0
                else:
                    alert_general_counter += 1
                    if alert_general_counter >= FRAMES_TO_CONFIRM:
                        alert_general_state = overall_alert
                        alert_general_counter = 0


                # Sonido constante mientras la alerta esté activa (no NORMAL)
                import time as _time
                now = _time.time()
                if alert_general_state in ALERT_SOUNDS:
                    if (now - last_beep_time > BEEP_INTERVAL):
                        freq, dur = ALERT_SOUNDS[alert_general_state]
                        winsound.Beep(freq, dur)
                        last_beep_time = now
                        last_sound_played = alert_general_state
                else:
                    last_sound_played = "NORMAL"
                    last_beep_time = now  # reset beep timer so it doesn't beep immediately on next alert

                cv2.putText(combined_frame, f"Alerta General: {alert_general_state}", (30, combined_frame.shape[0] - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                cv2.imshow("Deteccion de Somnolencia", combined_frame)

                # Salir con 'q'
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            # Liberar todas las cámaras y ventanas
            for _, cap in caps:
                cap.release()
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
