import cv2
import time
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from sklearn.cluster import KMeans

VIDEO = "video_trafico.mp4"  

LINEA_Y = 350     
LINEA_X1 = 250    
LINEA_X2 = 550  
MARGEN = 10       

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    print("No se pudo abrir el video:", VIDEO)
    raise SystemExit(1)

contador_vehiculos = 0
contados = set()
tiempo_inicio = time.time()
datos_por_minuto = []
vehiculos_en_este_minuto = 0

print("Conteo iniciado. ESC para salir.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 600))
    cv2.line(frame, (0, LINEA_Y), (800, LINEA_Y), (255, 0, 0), 2)

    resultados = model.track(frame, persist=True, classes=[2, 3, 5, 7], verbose=False)

    if resultados[0].boxes is not None and resultados[0].boxes.id is not None:
        cajas = resultados[0].boxes.xyxy.int().cpu().tolist()
        ids = resultados[0].boxes.id.int().cpu().tolist()

        for caja, track_id in zip(cajas, ids):
            x1, y1, x2, y2= caja
            centro_x = (x1 + x2) // 2
            centro_y = (y1 + y2) // 2 

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (centro_x, centro_y), 4, (0, 0, 255), -1)
            cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            if (LINEA_Y - MARGEN) < centro_y < (LINEA_Y + MARGEN):
                if track_id not in contados:
                    contador_vehiculos += 1
                    vehiculos_en_este_minuto += 1
                    contados.add(track_id)
                    cv2.line(frame, (0, LINEA_Y), (800, LINEA_Y), (0, 0, 255), 4)

    if time.time() - tiempo_inicio >= 60:
        datos_por_minuto.append(vehiculos_en_este_minuto)
        print(f"Minuto: {vehiculos_en_este_minuto} vehiculos")
        vehiculos_en_este_minuto = 0
        tiempo_inicio = time.time()

    cv2.rectangle(frame, (10, 10), (320, 85), (0, 0, 0), -1)
    cv2.putText(frame, f"Total: {contador_vehiculos}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.putText(frame, f"Este minuto: {vehiculos_en_este_minuto}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Trafico", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

if vehiculos_en_este_minuto > 0 or (time.time() - tiempo_inicio) >= 1:
    datos_por_minuto.append(vehiculos_en_este_minuto)

cap.release()
cv2.destroyAllWindows()

print("\n--- Resultados del conteo ---")
print("Total:", contador_vehiculos)
print("Por minuto:", datos_por_minuto)

if len(datos_por_minuto) == 0:
    print("Sin datos por minuto. Deja el video al menos 1 minuto.")
else:
    datos = np.array(datos_por_minuto).reshape(-1, 1)
    grupos = min(3, len(datos_por_minuto))
    colores = {"Fluido": "#b8e6b8", "Moderado": "#ffe680", "Saturado": "#ff9999"}

    if grupos >= 2:
        km = KMeans(n_clusters=grupos, random_state=42, n_init=10)
        etiquetas = km.fit_predict(datos)
        orden = np.argsort(km.cluster_centers_.flatten())
        nombres = ["Fluido", "Moderado", "Saturado"]
        mapa = {orden[i]: nombres[i] for i in range(grupos)}
        niveles = [mapa[e] for e in etiquetas]
    else:
        niveles = ["Fluido"]

    print("\n--- Clasificacion ---")
    for i, cantidad in enumerate(datos_por_minuto):
        print(f"  Minuto {i + 1}: {cantidad} -> {niveles[i]}")

    plt.figure(figsize=(9, 4))
    for i, nivel in enumerate(niveles):
        plt.axvspan(i + 0.6, i + 1.4, color=colores[nivel], alpha=0.4)
    plt.plot(range(1, len(datos_por_minuto) + 1), datos_por_minuto, "o-", color="black", linewidth=2)
    plt.xlabel("Minuto")
    plt.ylabel("Vehiculos")
    plt.title("Densidad vehicular")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig("dashboard_trafico.png", dpi=120)
    print("\nGrafico guardado: dashboard_trafico.png")
    plt.show()
