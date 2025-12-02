# Detección de Somnolencia con Dos Cámaras

Este proyecto utiliza dos cámaras y MediaPipe para detectar signos de somnolencia en una persona, analizando la inclinación de la cabeza desde dos ángulos: frontal y perfil.

## ¿Cómo funciona?

- **Cámara 0 (izquierda, vista de perfil):**
  - Se utiliza MediaPipe Pose para detectar los puntos clave del cuerpo.
  - Se calcula la inclinación de la cabeza hacia adelante comparando la posición vertical de las orejas respecto a los hombros.
  - Si la oreja desciende respecto al hombro, la cabeza está inclinada hacia adelante (posible somnolencia).

- **Cámara 1 (derecha, vista frontal):**
  - Se utiliza MediaPipe FaceMesh para detectar los puntos clave del rostro.
  - Se calcula la inclinación vertical de la cabeza comparando la posición de la nariz y la barbilla.
  - Si la barbilla baja respecto a la nariz, la cabeza está inclinada hacia abajo (posible somnolencia).

## Niveles de alerta

- **NORMAL (Verde):** Postura correcta, cabeza erguida.
- **ALERTA BAJA (Amarillo):** Leve inclinación de cabeza.
- **ALERTA MEDIA (Naranja):** Inclinación moderada.
- **ALERTA ALTA (Rojo):** Inclinación severa (somnolencia detectada).

La alerta general mostrada en la ventana corresponde al mayor nivel de riesgo detectado en cualquiera de las dos cámaras.

## Resumen rápido del funcionamiento

- El script abre dos cámaras (por defecto 0 y 1) y muestra ambas vistas en una sola ventana.
- Utiliza MediaPipe FaceMesh y Pose para detectar puntos clave del rostro y cuerpo.
- Calcula la inclinación de la cabeza en ambas vistas:
  - **Frontal:** Si la cabeza se inclina hacia abajo (nariz respecto a hombros), sube el nivel de alerta.
  - **Perfil:** Si la cabeza se inclina hacia adelante (ángulo entre oreja, nariz y barbilla), sube el nivel de alerta.
- También analiza el parpadeo (EAR) para detectar ojos cerrados anormalmente.
- El nivel de alerta solo sube si la condición se mantiene varios frames seguidos (suavizado), y baja inmediatamente si el usuario recupera postura/abre los ojos.
- Se muestra el nivel de alerta general (el mayor de ambas cámaras) en la ventana.
- Si la alerta es BAJA, MEDIA o ALTA, se emite un sonido constante mientras dure la alerta.


## Ejecución

1. Instala las dependencias:
   ```powershell
   pip install -r requirements.txt
   ```
2. Conecta dos cámaras web.
3. Ejecuta el script:
   ```powershell
   python controller.py --show-video --auto-start
   ```

## Personalización de umbrales

Puedes ajustar los umbrales de inclinación en las funciones:
- `get_head_tilt_alert_level_frontal()` (para la vista frontal)
- `get_head_tilt_alert_level_profile()` (para la vista de perfil)

para adaptarlos a tus necesidades o condiciones específicas.


