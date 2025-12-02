"""
Generador de Sonidos de Alerta para Sistema de Detección de Somnolencia
Genera archivos MP3 sintéticos si no tienes sonidos propios
"""

import numpy as np
from scipy.io import wavfile
import os

# Frecuencias en Hz
SAMPLE_RATE = 44100  # Calidad CD

def generate_sine_wave(frequency, duration, sample_rate=SAMPLE_RATE):
    """Genera una onda sinusoidal simple"""
    t = np.linspace(0, duration, int(sample_rate * duration))
    wave = np.sin(2 * np.pi * frequency * t)
    return wave

def generate_beep(frequency, duration, fade_in=0.01, fade_out=0.01):
    """Genera un beep con fade in/out para evitar clicks"""
    wave = generate_sine_wave(frequency, duration)
    
    # Aplicar fade in
    fade_in_samples = int(fade_in * SAMPLE_RATE)
    fade_in_curve = np.linspace(0, 1, fade_in_samples)
    wave[:fade_in_samples] *= fade_in_curve
    
    # Aplicar fade out
    fade_out_samples = int(fade_out * SAMPLE_RATE)
    fade_out_curve = np.linspace(1, 0, fade_out_samples)
    wave[-fade_out_samples:] *= fade_out_curve
    
    return wave

def generate_alarm(frequencies, durations, gaps):
    """Genera una alarma con múltiples tonos"""
    alarm = np.array([])
    
    for freq, dur, gap in zip(frequencies, durations, gaps):
        # Generar tono
        tone = generate_beep(freq, dur)
        alarm = np.concatenate([alarm, tone])
        
        # Agregar silencio
        if gap > 0:
            silence = np.zeros(int(gap * SAMPLE_RATE))
            alarm = np.concatenate([alarm, silence])
    
    return alarm

def generate_siren(base_freq, duration, modulation_freq=2):
    """Genera una sirena con modulación de frecuencia"""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration))
    
    # Modulación de frecuencia (efecto sirena)
    freq_modulation = base_freq + 300 * np.sin(2 * np.pi * modulation_freq * t)
    
    # Generar onda con frecuencia modulada
    phase = 2 * np.pi * np.cumsum(freq_modulation) / SAMPLE_RATE
    wave = np.sin(phase)
    
    # Envelope para suavizar inicio y fin
    envelope = np.ones_like(wave)
    fade_samples = int(0.1 * SAMPLE_RATE)
    envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
    envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
    
    return wave * envelope

def normalize_audio(audio, target_amplitude=0.8):
    """Normaliza el audio al nivel deseado"""
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio * (target_amplitude / max_val)
    return audio

def save_wav(filename, audio, sample_rate=SAMPLE_RATE):
    """Guarda audio como archivo WAV"""
    # Normalizar y convertir a int16
    audio = normalize_audio(audio)
    audio_int16 = np.int16(audio * 32767)
    
    # Crear directorio si no existe
    os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
    
    # Guardar archivo
    wavfile.write(filename, sample_rate, audio_int16)
    print(f"✅ Generado: {filename}")

def generate_all_alerts():
    """Genera todos los sonidos de alerta"""
    
    print("🎵 Generando sonidos de alerta...")
    print("=" * 60)
    
    output_dir = "assets/sounds"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. ALERTA BAJA - Notificación suave
    print("\n1️⃣ Generando alert_low.wav...")
    alert_low = generate_beep(800, 0.2)  # Tono corto de 800 Hz
    silence = np.zeros(int(0.1 * SAMPLE_RATE))
    alert_low = np.concatenate([alert_low, silence, alert_low])  # Dos beeps
    save_wav(f"{output_dir}/alert_low.wav", alert_low)
    
    # 2. ALERTA MEDIA - Advertencia moderada
    print("\n2️⃣ Generando alert_medium.wav...")
    alert_medium = generate_alarm(
        frequencies=[900, 1200],
        durations=[0.3, 0.3],
        gaps=[0.1, 0]
    )
    save_wav(f"{output_dir}/alert_medium.wav", alert_medium)
    
    # 3. ALERTA ALTA - Alarma fuerte
    print("\n3️⃣ Generando alert_high.wav...")
    alert_high = generate_alarm(
        frequencies=[1000, 1500, 1000],
        durations=[0.4, 0.4, 0.4],
        gaps=[0.1, 0.1, 0]
    )
    save_wav(f"{output_dir}/alert_high.wav", alert_high)
    
    # 4. ALERTA CRÍTICA - Alarma muy urgente (para loop)
    print("\n4️⃣ Generando alert_critical.wav...")
    alert_critical = generate_alarm(
        frequencies=[1200, 1800, 1200, 1800],
        durations=[0.25, 0.25, 0.25, 0.25],
        gaps=[0.05, 0.05, 0.05, 0]
    )
    save_wav(f"{output_dir}/alert_critical.wav", alert_critical)
    
    # 5. SIRENA DE EMERGENCIA - Tipo alerta sísmica
    print("\n5️⃣ Generando emergency_siren.wav...")
    emergency = generate_siren(
        base_freq=800,
        duration=5.0,
        modulation_freq=1.5
    )
    save_wav(f"{output_dir}/emergency_siren.wav", emergency)
    
    print("\n" + "=" * 60)
    print("✅ Todos los sonidos generados exitosamente!")
    print(f"📁 Ubicación: {output_dir}/")
    print("\n📝 Archivos generados:")
    print("   - alert_low.wav          (Alerta baja)")
    print("   - alert_medium.wav       (Alerta media)")
    print("   - alert_high.wav         (Alerta alta)")
    print("   - alert_critical.wav     (Alerta crítica)")
    print("   - emergency_siren.wav    (Sirena de emergencia)")
    print("\n💡 Nota: Archivos en formato WAV. Puedes convertirlos a MP3")
    print("   usando herramientas online o FFmpeg:")
    print("   ffmpeg -i alert_low.wav -b:a 192k alert_low.mp3")

def convert_wav_to_mp3():
    """Instrucciones para convertir WAV a MP3"""
    print("\n" + "=" * 60)
    print("🔄 Para convertir WAV a MP3:")
    print("=" * 60)
    print("\n1. Instalar FFmpeg:")
    print("   - Windows: choco install ffmpeg")
    print("   - Mac: brew install ffmpeg")
    print("   - Linux: sudo apt install ffmpeg")
    print("\n2. Ejecutar conversión:")
    print("   cd assets/sounds")
    print("   for file in *.wav; do")
    print('     ffmpeg -i "$file" -b:a 192k "${file%.wav}.mp3"')
    print("   done")
    print("\nO usar herramientas online:")
    print("   - https://cloudconvert.com/wav-to-mp3")
    print("   - https://convertio.co/wav-mp3/")

if __name__ == '__main__':
    try:
        print("\n" + "🎵" * 30)
        print(" GENERADOR DE SONIDOS DE ALERTA ")
        print("🎵" * 30 + "\n")
        
        # Verificar dependencias
        try:
            import scipy
            print("✅ Dependencias encontradas\n")
        except ImportError:
            print("❌ Error: scipy no está instalado")
            print("\n📦 Instalar con:")
            print("   pip install scipy numpy")
            exit(1)
        
        # Generar sonidos
        generate_all_alerts()
        
        # Mostrar instrucciones de conversión
        convert_wav_to_mp3()
        
        print("\n✅ ¡Proceso completado!\n")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
import utils.transport
import utils.session
        traceback.print_exc()


# ============================================
# BONUS: Generador de Sonidos Avanzados
# ============================================

def generate_earthquake_alert():
    """Genera una alerta estilo terremoto (J-Alert de Japón)"""
    print("\n🌋 Generando alerta estilo terremoto...")
    
    # Patrón característico: subida y bajada rápida
    pattern = []
    frequencies = [
        400, 500, 600, 700, 800, 900, 1000, 1100, 1200,  # Subida
        1200, 1100, 1000, 900, 800, 700, 600, 500, 400   # Bajada
    ]
    
    for freq in frequencies:
        tone = generate_beep(freq, 0.15, fade_in=0.005, fade_out=0.005)
        pattern.append(tone)
    
    earthquake_alert = np.concatenate(pattern)
    
    # Repetir el patrón 2 veces
    earthquake_alert = np.concatenate([
        earthquake_alert,
        np.zeros(int(0.2 * SAMPLE_RATE)),
        earthquake_alert
    ])
    
    save_wav("assets/sounds/earthquake_alert.wav", earthquake_alert)

def generate_attention_chime():
    """Genera un chime de atención (como campana)"""
    print("\n🔔 Generando chime de atención...")
    
    # Acorde de atención (múltiples frecuencias simultáneas)
    frequencies = [523, 659, 784]  # Do-Mi-Sol (acorde mayor)
    duration = 1.5
    
    chime = np.zeros(int(duration * SAMPLE_RATE))
    for freq in frequencies:
        wave = generate_sine_wave(freq, duration)
        # Envelope exponencial (decay natural)
        envelope = np.exp(-3 * np.linspace(0, 1, len(wave)))
        chime += wave * envelope
    
    chime = chime / len(frequencies)  # Normalizar por número de frecuencias
    
    save_wav("assets/sounds/attention_chime.wav", chime)

if __name__ == '__main__' and False:  # Cambiar a True para generar extras
    print("\n🎁 Generando sonidos extra...")
    generate_earthquake_alert()
    generate_attention_chime()