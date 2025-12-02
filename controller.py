"""
Backend Flask con WebSocket para sistema de detección de somnolencia
Versión con visualización de cámaras opcional
Envía alertas cada 20 segundos al frontend Flutter
"""

from flask import Flask, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import argparse
from collections import deque
import cv2
import mediapipe as mp
import numpy as np
import time
import threading
from datetime import datetime

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# MediaPipe utilities
mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Historial para suavizar
angle_history = deque(maxlen=15)
ear_low_history = deque(maxlen=5)

# Índices de puntos del ojo
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Estado global del sistema
system_state = {
    'last_alert': None,
    'alert_history': [],
    'is_running': False,
    'last_update': None,
    'show_video': False  # Nueva opción para mostrar video
}

# Timer para envío de alertas (cada 20 segundos)
alert_timer = {'last_sent': 0, 'interval': 20}


def calculate_angle(a, b, c):
    """Calcula ángulo entre tres puntos"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))


def detect_profile_drowsiness(face_landmarks, side="left"):
    """Detección de somnolencia en perfil"""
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

    if smoothed_angle < -150:
        state = "NORMAL"
        color = (0, 255, 0)
        level = "low"
    elif -150 <= smoothed_angle < -130:
        state = "ALERTA BAJA"
        color = (0, 255, 255)
        level = "low"
    elif smoothed_angle >= -130:
        state = "ALERTA ALTA"
        color = (0, 0, 255)
        level = "high"

    if delta < -10 and smoothed_angle < 130:
        state = "ALERTA ALTA"
        color = (0, 0, 255)
        level = "high"
        
    return state, color, smoothed_angle, level


def eye_aspect_ratio(eye_landmarks):
    """Calcula el EAR (Eye Aspect Ratio)"""
    A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)


def get_ear_alert_level(ear):
    """Nivel de alerta por EAR"""
    if ear > 0.25:
        return "NORMAL", (0, 255, 0), "low"
    elif 0.20 < ear <= 0.25:
        return "ALERTA BAJA", (0, 255, 255), "low"
    elif 0.15 < ear <= 0.20:
        return "ALERTA MEDIA", (0, 165, 255), "medium"
    else:
        return "ALERTA ALTA", (0, 0, 255), "high"


def create_alert_object(alert_state, alert_level, camera_source, ear_value=None, tilt_value=None):
    """Crea objeto de alerta para enviar al frontend"""
    alert_types = {
        "NORMAL": "Estado Normal",
        "ALERTA BAJA": "Señales Leves de Somnolencia",
        "ALERTA MEDIA": "Somnolencia Moderada",
        "ALERTA ALTA": "Somnolencia Crítica"
    }
    
    messages = {
        "NORMAL": "El conductor está alerta y atento",
        "ALERTA BAJA": "Detectadas primeras señales de cansancio",
        "ALERTA MEDIA": "Se recomienda tomar un descanso pronto",
        "ALERTA ALTA": "¡ATENCIÓN! Riesgo crítico de microsueño"
    }
    
    return {
        'id': f"alert_{int(time.time() * 1000)}",
        'timestamp': datetime.now().isoformat(),
        'level': alert_level,
        'state': alert_state,
        'type': alert_types.get(alert_state, "Alerta"),
        'message': messages.get(alert_state, "Estado del conductor"),
        'camera': camera_source,
        'metrics': {
            'ear': round(ear_value, 3) if ear_value else None,
            'tilt': round(tilt_value, 2) if tilt_value else None
        }
    }


def process_frame_for_alerts(frame, face_mesh, pose, camera_id):
    """Procesa frame y retorna datos de alerta + frame anotado"""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape
    
    alert_pose = "SIN DETECCION"
    alert_ear = "SIN DETECCION"
    level_pose = "low"
    level_ear = "low"
    ear_value = None
    tilt_value = None
    
    # Frame anotado para visualización
    annotated_frame = frame.copy()

    # Detectar EAR (ojos)
    face_results = face_mesh.process(frame_rgb)
    if face_results.multi_face_landmarks:
        face_landmarks = face_results.multi_face_landmarks[0]
        face_points = np.array([[p.x * w, p.y * h] for p in face_landmarks.landmark])
        
        left_eye = face_points[LEFT_EYE]
        right_eye = face_points[RIGHT_EYE]
        left_EAR = eye_aspect_ratio(left_eye)
        right_EAR = eye_aspect_ratio(right_eye)
        ear_value = (left_EAR + right_EAR) / 2.0
        
        ear_low_history.append(ear_value < 0.22)
        if sum(ear_low_history) >= 3:
            alert_ear, color_ear, level_ear = get_ear_alert_level(ear_value)
        else:
            alert_ear, color_ear, level_ear = "NORMAL", (0, 255, 0), "low"
        
        # Dibujar puntos de ojos
        if system_state['show_video']:
            for idx in LEFT_EYE + RIGHT_EYE:
                cv2.circle(annotated_frame, tuple(face_points[idx].astype(int)), 2, (0, 255, 255), -1)
            cv2.putText(annotated_frame, f"EAR: {ear_value:.2f}", (30, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_ear, 2)

    # Detectar postura
    pose_results = pose.process(frame_rgb)
    
    if camera_id == 1 and face_results.multi_face_landmarks:
        # Perfil
        face_landmarks = face_results.multi_face_landmarks[0]
        face_points = np.array([[p.x * w, p.y * h] for p in face_landmarks.landmark])
        state, color_pose, smoothed_angle, level = detect_profile_drowsiness(face_points, side="left")
        alert_pose = state
        level_pose = level
        tilt_value = smoothed_angle
        
        # Dibujar puntos clave en perfil
        if system_state['show_video']:
            for idx in [1, 152, 234]:
                cv2.circle(annotated_frame, tuple(face_points[idx].astype(int)), 5, (0, 255, 0), -1)
            cv2.putText(annotated_frame, f"Angulo: {smoothed_angle:.1f}", (30, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_pose, 2)
        
    elif pose_results.pose_landmarks:
        # Frontal
        landmarks = pose_results.pose_landmarks.landmark
        nose = [landmarks[mp_pose.PoseLandmark.NOSE.value].x * w, 
                landmarks[mp_pose.PoseLandmark.NOSE.value].y * h]
        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * w,
                        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * h]
        right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * w,
                         landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * h]
        shoulder_mid = [(left_shoulder[0] + right_shoulder[0]) / 2,
                       (left_shoulder[1] + right_shoulder[1]) / 2]
        tilt_value = nose[1] - shoulder_mid[1]
        
        if tilt_value < -140:
            alert_pose, level_pose, color_pose = "NORMAL", "low", (0, 255, 0)
        elif -140 <= tilt_value < -130:
            alert_pose, level_pose, color_pose = "ALERTA BAJA", "low", (0, 255, 255)
        elif -130 <= tilt_value < -120:
            alert_pose, level_pose, color_pose = "ALERTA MEDIA", "medium", (0, 165, 255)
        else:
            alert_pose, level_pose, color_pose = "ALERTA ALTA", "high", (0, 0, 255)
        
        # Dibujar pose
        if system_state['show_video']:
            cv2.circle(annotated_frame, tuple(np.array(nose, dtype=int)), 5, (0, 255, 0), -1)
            cv2.circle(annotated_frame, tuple(np.array(left_shoulder, dtype=int)), 5, (255, 0, 0), -1)
            cv2.circle(annotated_frame, tuple(np.array(right_shoulder, dtype=int)), 5, (255, 0, 0), -1)
            mp_drawing.draw_landmarks(annotated_frame, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            cv2.putText(annotated_frame, f"Inclinacion: {tilt_value:.1f}", (30, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_pose, 2)

    # Combinar alertas
    levels_map = {"NORMAL": 0, "ALERTA BAJA": 1, "ALERTA MEDIA": 2, "ALERTA ALTA": 3, "SIN DETECCION": 0}
    final_level_num = max(levels_map.get(alert_pose, 0), levels_map.get(alert_ear, 0))
    
    level_to_str = {0: "low", 1: "low", 2: "medium", 3: "high"}
    state_to_str = {0: "NORMAL", 1: "ALERTA BAJA", 2: "ALERTA MEDIA", 3: "ALERTA ALTA"}
    
    final_alert_state = state_to_str[final_level_num]
    final_alert_level = level_to_str[final_level_num]
    
    # Agregar etiquetas al frame
    if system_state['show_video']:
        camera_label = "FRONTAL" if camera_id == 0 else "PERFIL"
        cv2.putText(annotated_frame, camera_label, (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Estado final
        color_map = {"NORMAL": (0, 255, 0), "ALERTA BAJA": (0, 255, 255), 
                     "ALERTA MEDIA": (0, 165, 255), "ALERTA ALTA": (0, 0, 255)}
        final_color = color_map.get(final_alert_state, (255, 255, 255))
        cv2.putText(annotated_frame, f"Estado: {final_alert_state}", (30, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, final_color, 2)
    
    camera_name = "Cámara Frontal" if camera_id == 0 else "Cámara Perfil"
    alert_obj = create_alert_object(final_alert_state, final_alert_level, camera_name, ear_value, tilt_value)
    
    return alert_obj, annotated_frame


def camera_processing_thread(cam_indices):
    """Hilo principal para procesar cámaras y enviar alertas"""
    caps = []
    
    # Intentar abrir cámaras con configuración mejorada
    for i in cam_indices:
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # Usar DirectShow en Windows
        if not cap.isOpened():
            cap = cv2.VideoCapture(i)  # Intentar método por defecto
        
        if cap.isOpened():
            # Configurar cámara para mejor rendimiento
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reducir buffer para menos lag
            caps.append((i, cap))
            print(f"✅ Cámara {i} conectada")
        else:
            print(f"❌ No se pudo abrir cámara {i}")
    
    if len(caps) == 0:
        print("⚠️ No se pudieron abrir ninguna cámara")
        system_state['is_running'] = False
        return
    
    if len(caps) < 2:
        print(f"⚠️ Solo se abrió {len(caps)} cámara de 2 esperadas")

    with mp_face_mesh.FaceMesh(refine_landmarks=True, min_detection_confidence=0.5) as face_mesh, \
         mp_pose.Pose(min_detection_confidence=0.5) as pose:
        
        system_state['is_running'] = True
        print("✅ Sistema de detección iniciado")
        
        if system_state['show_video']:
            print("🎥 Mostrando ventanas de video (presiona 'q' para cerrar)")
        
        frame_count = 0
        
        while system_state['is_running']:
            alerts = []
            annotated_frames = []
            current_time = time.time()
            
            for idx, (cam_idx, cap) in enumerate(caps):
                ret, frame = cap.read()
                
                if not ret:
                    print(f"⚠️ No se pudo leer frame de cámara {cam_idx}")
                    # Crear frame negro de placeholder
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(frame, f"Camara {cam_idx} no disponible", (50, 240),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                alert, annotated = process_frame_for_alerts(frame, face_mesh, pose, camera_id=idx)
                alerts.append(alert)
                annotated_frames.append(annotated)
            
            # Mostrar video si está habilitado
            if system_state['show_video'] and len(annotated_frames) > 0:
                # Combinar frames horizontalmente
                combined = np.hstack(annotated_frames) if len(annotated_frames) == 2 else annotated_frames[0]
                cv2.imshow("Deteccion de Somnolencia", combined)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("👋 Deteniendo detección por usuario")
                    system_state['is_running'] = False
                    break
            
            # Enviar alerta cada 20 segundos
            if current_time - alert_timer['last_sent'] >= alert_timer['interval']:
                if alerts:
                    # Tomar la alerta de mayor prioridad
                    priority = {'high': 3, 'medium': 2, 'low': 1}
                    main_alert = max(alerts, key=lambda x: priority.get(x['level'], 0))
                    
                    system_state['last_alert'] = main_alert
                    system_state['last_update'] = datetime.now().isoformat()
                    system_state['alert_history'].insert(0, main_alert)
                    
                    # Mantener solo las últimas 50 alertas
                    system_state['alert_history'] = system_state['alert_history'][:50]
                    
                    # Emitir a través de WebSocket
                    socketio.emit('new_alert', main_alert)
                    print(f"📤 Alerta enviada: {main_alert['state']} - {main_alert['type']}")
                    
                    alert_timer['last_sent'] = current_time
            
            frame_count += 1
            time.sleep(0.033)  # ~30 FPS
        
        # Cleanup
        for _, cap in caps:
            cap.release()
        
        if system_state['show_video']:
            cv2.destroyAllWindows()
        
        print("🛑 Sistema de detección detenido")


# ===== ENDPOINTS API REST =====

@app.route('/api/health', methods=['GET'])
def health_check():
    """Verificar estado del servidor"""
    return jsonify({
        'status': 'online',
        'is_running': system_state['is_running'],
        'last_update': system_state['last_update'],
        'show_video': system_state['show_video']
    })


@app.route('/api/alerts/latest', methods=['GET'])
def get_latest_alert():
    """Obtener última alerta"""
    if system_state['last_alert']:
        return jsonify(system_state['last_alert'])
    return jsonify({'message': 'No alerts yet'}), 404


@app.route('/api/alerts/history', methods=['GET'])
def get_alert_history():
    """Obtener historial de alertas"""
    return jsonify({
        'alerts': system_state['alert_history'][:20],
        'total': len(system_state['alert_history'])
    })


@app.route('/api/start', methods=['POST'])
def start_detection():
    """Iniciar detección de somnolencia"""
    if not system_state['is_running']:
        cam_indices = [0, 1]  # Configurar según necesidad
        thread = threading.Thread(target=camera_processing_thread, args=(cam_indices,))
        thread.daemon = True
        thread.start()
        return jsonify({'status': 'started', 'message': 'Detection system started'})
    return jsonify({'status': 'already_running', 'message': 'System is already running'})


@app.route('/api/stop', methods=['POST'])
def stop_detection():
    """Detener detección"""
    system_state['is_running'] = False
    return jsonify({'status': 'stopped', 'message': 'Detection system stopped'})


# ===== EVENTOS WEBSOCKET =====

@socketio.on('connect')
def handle_connect():
    """Cliente conectado"""
    print('📱 Cliente Flutter conectado')
    emit('connection_response', {'status': 'connected', 'message': 'Connected to drowsiness detection system'})


@socketio.on('disconnect')
def handle_disconnect():
    """Cliente desconectado"""
    print('📱 Cliente desconectado')


@socketio.on('request_latest_alert')
def handle_request_latest():
    """Cliente solicita última alerta"""
    if system_state['last_alert']:
        emit('new_alert', system_state['last_alert'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sistema de Detección de Somnolencia')
    parser.add_argument('--show-video', action='store_true', 
                       help='Mostrar ventanas de video de las cámaras')
    parser.add_argument('--auto-start', action='store_true',
                       help='Iniciar detección automáticamente al arrancar')
    parser.add_argument('--cams', type=str, default='0,1',
                       help='Índices de cámaras separados por coma (ej: 0,1)')
    args = parser.parse_args()
    
    system_state['show_video'] = args.show_video
    
    print("🚀 Iniciando servidor de detección de somnolencia...")
    print("📡 WebSocket activo en http://localhost:5000")
    print("🔗 API REST disponible en http://localhost:5000/api/")
    
    if args.show_video:
        print("🎥 Modo con visualización de video ACTIVADO")
    else:
        print("🔇 Modo servidor (sin video) - para producción")
    
    # Auto-iniciar detección si se especifica
    if args.auto_start:
        cam_indices = [int(x.strip()) for x in args.cams.split(',')]
        print(f"▶️ Auto-iniciando detección con cámaras: {cam_indices}")
        thread = threading.Thread(target=camera_processing_thread, args=(cam_indices,))
        thread.daemon = True
        thread.start()
    
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)