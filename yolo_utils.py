import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Tuple, Any
import math


class SistemaVARInteligente:
    def __init__(self):
        try:
            self.yolo_model = YOLO('yolov8x.pt')
            self.yolo_pose = YOLO('yolov8n-pose.pt')
            self.pose_disponible = True
        except Exception as e:
            self.pose_disponible = False
            print(f"⚠️ YOLO-pose no disponible: {e}. Algunas funcionalidades de postura estarán limitadas.")

        self.clases_futbol = {0: 'persona', 32: 'balon'}
        self.puntos_cuerpo = {
            0:'nariz',1:'ojo_izq',2:'ojo_der',3:'oreja_izq',4:'oreja_der',
            5:'hombro_izq',6:'hombro_der',7:'codo_izq',8:'codo_der',
            9:'muñeca_izq',10:'muñeca_der',11:'cadera_izq',12:'cadera_der',
            13:'rodilla_izq',14:'rodilla_der',15:'tobillo_izq',16:'tobillo_der'
        }
        self.objetos_detectados_ultima_inferencia = []
        self.still_image_mode = True  # modo “foto fija” (sin tiempo/velocidad)

    def analizar_imagen_completa(self, imagen_path: str) -> Dict[str, Any]:
        imagen = cv2.imread(imagen_path)
        if imagen is None:
            return {"error": "No se pudo cargar la imagen"}

        altura_img, ancho_img = imagen.shape[:2]
        resultados = {'detecciones_objetos': [], 'poses_detectadas': [], 'analisis_var_inteligente': {}, 'descripcion_natural': []}

        objetos = self.detectar_objetos_yolo(imagen)
        resultados['detecciones_objetos'] = objetos
        self.objetos_detectados_ultima_inferencia = objetos

        if self.pose_disponible:
            resultados['poses_detectadas'] = self.detectar_poses_yolo(imagen)

        resultados['analisis_var_inteligente'] = self.analizar_situaciones_inteligente(
            objetos, resultados['poses_detectadas'], ancho_img, altura_img)

        resultados['descripcion_natural'] = self.generar_descripcion_inteligente(resultados, ancho_img, altura_img)
        return resultados

    def detectar_objetos_yolo(self, imagen) -> List[Dict]:
        balon_conf_threshold = 0.20
        persona_conf_threshold = 0.40
        results = self.yolo_model(imagen, verbose=False)
        detecciones = []
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    class_name = self.clases_futbol.get(cls, None)
                    if class_name == 'balon' and conf < balon_conf_threshold: continue
                    if class_name == 'persona' and conf < persona_conf_threshold: continue
                    if class_name is None: continue
                    detecciones.append({
                        'id': len(detecciones),
                        'clase_id': cls,
                        'clase_nombre': class_name,
                        'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)],
                        'bbox_xyxy': [int(x1), int(y1), int(x2), int(y2)],
                        'confianza': round(conf, 3),
                        'centro': [int((x1+x2)/2), int((y1+y2)/2)],
                        'area': int((x2-x1)*(y2-y1))
                    })
        return detecciones

    def detectar_poses_yolo(self, imagen) -> List[Dict]:
        try:
            resultados = self.yolo_pose(imagen, verbose=False)
            poses_detectadas = []
            for r in resultados:
                if hasattr(r, 'keypoints') and r.keypoints is not None:
                    keypoints = r.keypoints.data
                    for persona_idx, puntos in enumerate(keypoints):
                        pose_info = {
                            'persona_id': persona_idx, 'puntos_clave': {},
                            'manos_detectadas': [], 'brazos_extendidos': False,
                            'posicion_corporal': {}, 'bbox_xyxy': []
                        }
                        if hasattr(r, 'boxes') and len(r.boxes) > persona_idx:
                            x1, y1, x2, y2 = r.boxes.xyxy[persona_idx].tolist()
                            pose_info['bbox_xyxy'] = [int(x1), int(y1), int(x2), int(y2)]
                        for punto_idx, (x, y, conf) in enumerate(puntos):
                            if conf > 0.3:
                                nombre = self.puntos_cuerpo.get(punto_idx, f'punto_{punto_idx}')
                                pose_info['puntos_clave'][nombre] = {'x': int(x), 'y': int(y), 'confianza': float(conf)}
                        for lado in ['izq','der']:
                            mu = f'muñeca_{lado}'; co = f'codo_{lado}'; ho = f'hombro_{lado}'
                            if mu in pose_info['puntos_clave']:
                                mano_pos = pose_info['puntos_clave'][mu]
                                pegada = self.esta_mano_pegada_al_cuerpo(pose_info['puntos_clave'], lado)
                                ang_brazo = 0
                                if all(k in pose_info['puntos_clave'] for k in [ho, co, mu]):
                                    ang_brazo = self.calcular_angulo(
                                        (pose_info['puntos_clave'][ho]['x'], pose_info['puntos_clave'][ho]['y']),
                                        (pose_info['puntos_clave'][co]['x'], pose_info['puntos_clave'][co]['y']),
                                        (pose_info['puntos_clave'][mu]['x'], pose_info['puntos_clave'][mu]['y'])
                                    )
                                pose_info['manos_detectadas'].append({
                                    'lado': lado, 'posicion': mano_pos,
                                    'altura_relativa': self.calcular_altura_mano(pose_info['puntos_clave'], lado),
                                    'pegada_cuerpo': pegada, 'angulo_brazo': ang_brazo
                                })
                        pose_info['posicion_corporal'] = self.analizar_postura_corporal(pose_info['puntos_clave'])
                        pose_info['brazos_extendidos'] = self.brazos_extendidos(pose_info['puntos_clave'])
                        poses_detectadas.append(pose_info)
            return poses_detectadas
        except Exception as e:
            print(f"Error al detectar poses: {e}")
            return []

    def calcular_altura_mano(self, puntos_clave: Dict, lado: str) -> str:
        try:
            mu, ho, ca = f'muñeca_{lado}', f'hombro_{lado}', f'cadera_{lado}'
            if all(k in puntos_clave for k in [mu,ho,ca]):
                y_mu, y_ho, y_ca = puntos_clave[mu]['y'], puntos_clave[ho]['y'], puntos_clave[ca]['y']
                if y_mu < y_ho: return "muy_alta"
                elif y_mu < y_ca: return "media"
                else: return "baja"
        except: pass
        return "desconocida"

    def esta_mano_pegada_al_cuerpo(self, puntos_clave: Dict, lado: str) -> bool:
        try:
            co, mu, ho = f'codo_{lado}', f'muñeca_{lado}', f'hombro_{lado}'
            if all(k in puntos_clave for k in [co,mu,ho]):
                xc, yc = puntos_clave[co]['x'], puntos_clave[co]['y']
                xm, ym = puntos_clave[mu]['x'], puntos_clave[mu]['y']
                xh, yh = puntos_clave[ho]['x'], puntos_clave[ho]['y']
                if 'hombro_izq' in puntos_clave and 'hombro_der' in puntos_clave:
                    w = abs(puntos_clave['hombro_izq']['x'] - puntos_clave['hombro_der']['x'])
                else: w = 60
                if w == 0: return False
                dist_h = (xm - xh) if lado=='izq' else (xh - xm)
                if dist_h < 0.2 * w:
                    ang = self.calcular_angulo((xh,yh),(xc,yc),(xm,ym))
                    if ang < 140: return True
        except: pass
        return False

    def analizar_postura_corporal(self, puntos_clave: Dict) -> Dict:
        postura = {'corriendo': False, 'saltando': False, 'cayendo': False, 'defendiendo': False,
                   'atacando': False, 'en_el_suelo': False, 'brazos_levantados': False}
        try:
            if all(k in puntos_clave for k in ['rodilla_izq','rodilla_der','tobillo_izq','tobillo_der','cadera_izq','cadera_der']):
                if abs(puntos_clave['rodilla_izq']['y'] - puntos_clave['rodilla_der']['y']) > 20 or \
                   abs(puntos_clave['tobillo_izq']['y'] - puntos_clave['tobillo_der']['y']) > 30:
                    postura['corriendo'] = True
                avg_tob = (puntos_clave['tobillo_izq']['y'] + puntos_clave['tobillo_der']['y'])/2
                avg_cad = (puntos_clave['cadera_izq']['y'] + puntos_clave['cadera_der']['y'])/2
                if avg_tob - avg_cad < -20: postura['saltando'] = True
                elif avg_tob - avg_cad < 50: postura['saltando'] = True
                if avg_cad - avg_tob > 50: postura['en_el_suelo'] = True
            if 'muñeca_izq' in puntos_clave and 'hombro_izq' in puntos_clave and puntos_clave['muñeca_izq']['y'] < puntos_clave['hombro_izq']['y']-10:
                postura['brazos_levantados'] = True
            if 'muñeca_der' in puntos_clave and 'hombro_der' in puntos_clave and puntos_clave['muñeca_der']['y'] < puntos_clave['hombro_der']['y']-10:
                postura['brazos_levantados'] = True
            if self.brazos_extendidos(puntos_clave) and 'cadera_izq' in puntos_clave and 'cadera_der' in puntos_clave:
                if abs(puntos_clave['cadera_izq']['x'] - puntos_clave['cadera_der']['x']) > 80:
                    postura['defendiendo'] = True
        except: pass
        return postura

    def analizar_situaciones_inteligente(self, objetos, poses, ancho, alto) -> Dict:
        analisis = {
            'mano_detectada': {'detectada': False, 'deliberada': False, 'probabilidad': 0, 'descripcion': ''},
            'fuera_de_juego': {'hay_offside': False, 'jugadores_adelantados': [], 'detalles': ''},
            'gol_valido': {'es_valido': True, 'razones_invalidas': [], 'detectado': False},
            'balon_fuera': {'detectado': False, 'lado': '', 'distancia_linea': 0},
            'penalti_potencial': {'detectado': False, 'razon': '', 'gravedad': 0},
            'tarjeta_potencial': {'detectada': False, 'tipo': 'ninguna', 'razon': '', 'gravedad': 0},
            'recomendacion_var': '', 'nivel_controversia': 0, 'requiere_revision': False
        }

        jugadores = [o for o in objetos if o['clase_nombre']=='persona']
        balones = [o for o in objetos if o['clase_nombre']=='balon']

        # líneas aproximadas
        linea_fondo_der_x = ancho*0.97; linea_fondo_izq_x = ancho*0.03
        linea_banda_superior_y = alto*0.05; linea_banda_inferior_y = alto*0.95
        area_penal_x_min = ancho*0.70; area_penal_y_min = alto*0.20; area_penal_y_max = alto*0.80
        porteria_ancho_min_x_der = ancho*0.98; porteria_y_min_der = alto*0.40; porteria_y_max_der = alto*0.60
        porteria_ancho_max_x_izq = ancho*0.02; porteria_y_min_izq = alto*0.40; porteria_y_max_izq = alto*0.60

        # 1) Balón fuera / gol
        if balones:
            balon = balones[0]
            balon_cx, balon_cy = balon['centro']; bx1, by1, bx2, by2 = balon['bbox_xyxy']

            if bx1 > linea_fondo_der_x:
                if bx1 > porteria_ancho_min_x_der and porteria_y_min_der < balon_cy < porteria_y_max_der:
                    analisis['gol_valido']['detectado'] = True
                else:
                    analisis['balon_fuera'] = {'detectado': True, 'lado': 'derecha (fondo)', 'distancia_linea': bx1 - linea_fondo_der_x}
            elif bx2 < linea_fondo_izq_x:
                if bx2 < porteria_ancho_max_x_izq and porteria_y_min_izq < balon_cy < porteria_y_max_izq:
                    analisis['gol_valido']['detectado'] = True
                else:
                    analisis['balon_fuera'] = {'detectado': True, 'lado': 'izquierda (fondo)', 'distancia_linea': linea_fondo_izq_x - bx2}

            # BUGFIX aquí: sin operador de asignación
            if by2 < linea_banda_superior_y:
                analisis['balon_fuera'] = {'detectado': True, 'lado': 'superior (banda)', 'distancia_linea': linea_banda_superior_y - by2}
            elif by1 > linea_banda_inferior_y:
                analisis['balon_fuera'] = {'detectado': True, 'lado': 'inferior (banda)', 'distancia_linea': by1 - linea_banda_inferior_y}

            if analisis['gol_valido']['detectado'] and not analisis['balon_fuera']['detectado']:
                mano_gol_eval = self._analizar_mano_inteligente(balones, poses, solo_evaluar_contacto=True)
                if mano_gol_eval['detectada'] and mano_gol_eval['probabilidad'] > 50:
                    analisis['gol_valido']['es_valido'] = False
                    razon_mano = "Mano sancionable (posición antinatural) previa al gol" if mano_gol_eval['deliberada'] else "Mano accidental que resulta en gol inmediato"
                    analisis['gol_valido']['razones_invalidas'].append(razon_mano)
                    analisis['mano_detectada'] = mano_gol_eval

        # 2) Mano
        if not analisis['mano_detectada']['detectada']:
            analisis['mano_detectada'] = self._analizar_mano_inteligente(balones, poses)

        if analisis['mano_detectada']['detectada'] and analisis['mano_detectada']['deliberada']:
            if not analisis['tarjeta_potencial']['detectada']:
                analisis['tarjeta_potencial'] = {
                    'detectada': True, 'tipo': 'amarilla',
                    'razon': 'Mano en posición antinatural para bloquear un pase/tiro (conducta antideportiva)', 'gravedad': 5
                }

        # 3) Faltas (agresión cabeza/cara en foto fija)
        faltas_eval = self._analizar_faltas_inteligente(jugadores, poses, ancho, alto, area_penal_x_min, area_penal_y_min, area_penal_y_max, balones)
        if faltas_eval['tarjeta_potencial']['gravedad'] > analisis['tarjeta_potencial']['gravedad']:
            analisis['tarjeta_potencial'] = faltas_eval['tarjeta_potencial']
        if faltas_eval['penalti_potencial']['detectado']:
            analisis['penalti_potencial'] = faltas_eval['penalti_potencial']

        # 4) Offside si no hay nada grave compitiendo
        if analisis['tarjeta_potencial']['tipo'] != 'roja' and \
           not analisis['penalti_potencial']['detectado'] and \
           not analisis['mano_detectada']['deliberada'] and \
           not analisis['gol_valido']['detectado'] and \
           not analisis['balon_fuera']['detectado']:
            analisis['fuera_de_juego'] = self._analizar_offside_detallado(jugadores, ancho)

        analisis.update(self._generar_recomendacion_final(analisis))
        return analisis

    def _analizar_mano_inteligente(self, balones, poses, solo_evaluar_contacto=False) -> Dict:
        resultado = {'detectada': False, 'deliberada': False, 'probabilidad': 0, 'descripcion': ''}
        if not balones or not poses: return resultado

        for balon in balones:
            bx1, by1, bx2, by2 = balon['bbox_xyxy']
            ancho_balon = bx2 - bx1
            umbral_contacto_pixel = max(15, ancho_balon * 0.75)

            for pose in poses:
                postura = pose.get('posicion_corporal', {})
                for mano_info in pose['manos_detectadas']:
                    mx, my = mano_info['posicion']['x'], mano_info['posicion']['y']
                    closest_x = max(bx1, min(mx, bx2)); closest_y = max(by1, min(my, by2))
                    distancia_bbox = math.hypot(mx - closest_x, my - closest_y)

                    if distancia_bbox < umbral_contacto_pixel:
                        resultado['detectada'] = True
                        if solo_evaluar_contacto:
                            resultado['probabilidad'] = 100.0
                            resultado['descripcion'] = f"Contacto de balón con mano {mano_info['lado']} (dist: {distancia_bbox:.0f}px)"
                            return resultado

                        f_del, f_nat = 0, 0
                        if mano_info['altura_relativa']=='muy_alta': f_del += 4
                        elif mano_info['altura_relativa']=='alta': f_del += 2
                        if pose['brazos_extendidos']: f_del += 3
                        if mano_info['pegada_cuerpo']: f_nat += 4; f_del -= 3
                        if postura.get('saltando') and mano_info['altura_relativa'] in ['alta','muy_alta']:
                            if not mano_info['pegada_cuerpo']: f_del += 3
                        if postura.get('brazos_levantados') and not mano_info['pegada_cuerpo']: f_del += 2
                        if postura.get('saltando') and mano_info['altura_relativa']=='muy_alta' and distancia_bbox < 20:
                            f_del += 10; f_nat -= 5
                        total = max(1, f_del + f_nat)
                        prob = min(100, (f_del/total)*100)
                        if prob >= 55:
                            resultado.update({'deliberada': True, 'probabilidad': prob,
                                              'descripcion': f"Mano {mano_info['lado']} en POSICIÓN ANTINATURAL/SANCIONABLE detectada (dist: {distancia_bbox:.0f}px, prob: {prob:.1f}%)"})
                        else:
                            resultado.update({'probabilidad': prob,
                                              'descripcion': f"Mano {mano_info['lado']} en posición NATURAL (dist: {distancia_bbox:.0f}px, prob: {prob:.1f}%)"})
                        return resultado
        return resultado

    # ================== FALTAS (agresión a cabeza en modo foto fija) ==================
    def _analizar_faltas_inteligente(self, jugadores, poses, ancho, alto,
                                     area_penal_x_min, area_penal_y_min, area_penal_y_max,
                                     balones) -> Dict:
        resultado = {'tarjeta_potencial': {'detectada': False, 'tipo': 'ninguna', 'razon': '', 'gravedad': 0},
                     'penalti_potencial': {'detectado': False, 'razon': '', 'gravedad': 0}}

        if len(poses) < 2: return resultado

        balon = balones[0] if isinstance(balones, list) and len(balones) else None

        # Comparamos todos contra todos
        for i, poseA in enumerate(poses):
            for j, poseB in enumerate(poses[i+1:], i+1):
                objA = next((o for o in jugadores if self._calcular_iou(poseA.get('bbox_xyxy',[]), o.get('bbox_xyxy',[])) > 0.6), None)
                objB = next((o for o in jugadores if self._calcular_iou(poseB.get('bbox_xyxy',[]), o.get('bbox_xyxy',[])) > 0.6), None)
                if not objA or not objB: continue

                if self._calcular_iou(objA['bbox_xyxy'], objB['bbox_xyxy']) < 0.015:
                    continue

                # Score agresión cabeza (A sobre B) y (B sobre A)
                sAB, evAB = self._score_agresion_cabeza(poseA, poseB, balon)
                sBA, evBA = self._score_agresion_cabeza(poseB, poseA, balon)

                # Umbral ROJA
                if max(sAB, sBA) >= 8.0:
                    agresor, victima = (objA, objB) if sAB >= sBA else (objB, objA)
                    evid = evAB if sAB >= sBA else evBA
                    razon = f"Golpe en la cabeza/cara con extremidad (brazo/pierna). Evidencias: {', '.join(evid)}"
                    resultado['tarjeta_potencial'] = {'detectada': True, 'tipo': 'roja',
                                                      'razon': f"Falta entre J{agresor['id']+1} y J{victima['id']+1}: {razon}",
                                                      'gravedad': 10}
                    # Penalti si la víctima está en el área
                    cx, cy = victima['centro']
                    if cx > area_penal_x_min and area_penal_y_min < cy < area_penal_y_max:
                        resultado['penalti_potencial'] = {'detectado': True,
                                                          'razon': f"Posible PENALTI por {resultado['tarjeta_potencial']['razon']}",
                                                          'gravedad': 10}
                    continue

                # En modo foto fija no sugerimos amarilla por plancha normal
                if self.still_image_mode:
                    continue

        return resultado

    # [MEJORA] scorer agresión a cabeza/cara (más sensible a patada alta y “head recoil”)
    def _score_agresion_cabeza(self, pose_agresor: Dict, pose_victima: Dict, balon: Dict|None) -> Tuple[float, List[str]]:
        evidencias = []
        score = 0.0
        kpA, kpB = pose_agresor.get('puntos_clave', {}), pose_victima.get('puntos_clave', {})

        # Posición cabeza víctima
        cabezaB = None
        if 'nariz' in kpB:
            cabezaB = (kpB['nariz']['x'], kpB['nariz']['y'])
        elif all(k in kpB for k in ['hombro_izq','hombro_der']):
            x = (kpB['hombro_izq']['x'] + kpB['hombro_der']['x'])/2
            y = min(kpB['hombro_izq']['y'], kpB['hombro_der']['y']) - 25
            cabezaB = (int(x), int(y))
        if cabezaB is None: return 0.0, evidencias

        # Escala corporal (agresor)
        try:
            ho_y = (kpA['hombro_izq']['y'] + kpA['hombro_der']['y'])/2
            ca_y = (kpA['cadera_izq']['y'] + kpA['cadera_der']['y'])/2
            escala = max(40, abs(ho_y - ca_y))
        except KeyError:
            escala = 80

        # Candidatos (codo, muñeca, tobillos)
        candidatos = []
        for k in ['codo_izq','codo_der','muñeca_izq','muñeca_der','tobillo_izq','tobillo_der']:
            if k in kpA: candidatos.append((k, (kpA[k]['x'], kpA[k]['y'])))
        if not candidatos: return 0.0, evidencias

        # Elegir el más cercano a la cabeza
        tipo, p = min(candidatos, key=lambda kv: math.hypot(kv[1][0]-cabezaB[0], kv[1][1]-cabezaB[1]))
        dist = math.hypot(p[0]-cabezaB[0], p[1]-cabezaB[1])

        # 1) Proximidad fuerte
        if dist < 0.20*escala:
            score += 4.0; evidencias.append(f"extremidad muy cerca de la cabeza ({dist:.0f}px)")
        elif dist < 0.28*escala:
            score += 2.0; evidencias.append("cercanía a la cabeza")

        # 2) Altura compatible con cabeza
        if 'hombro_izq' in kpB and 'hombro_der' in kpB:
            y_cabeza_est = min(kpB['hombro_izq']['y'], kpB['hombro_der']['y']) - 20
            if abs(p[1] - y_cabeza_est) < 0.25*escala:
                score += 2.5; evidencias.append("altura compatible con cabeza")
        else:
            score += 1.0

        # 3) Orientación del segmento hacia la cabeza
        dir_vec = None
        if tipo in ['muñeca_izq','codo_izq'] and 'muñeca_izq' in kpA and 'codo_izq' in kpA:
            a = (kpA['codo_izq']['x'], kpA['codo_izq']['y']); b = (kpA['muñeca_izq']['x'], kpA['muñeca_izq']['y'])
            dir_vec = (b[0]-a[0], b[1]-a[1])
        if tipo in ['muñeca_der','codo_der'] and 'muñeca_der' in kpA and 'codo_der' in kpA:
            a = (kpA['codo_der']['x'], kpA['codo_der']['y']); b = (kpA['muñeca_der']['x'], kpA['muñeca_der']['y'])
            dir_vec = (b[0]-a[0], b[1]-a[1])
        if tipo == 'tobillo_izq' and 'rodilla_izq' in kpA:
            a = (kpA['rodilla_izq']['x'], kpA['rodilla_izq']['y']); b = (kpA['tobillo_izq']['x'], kpA['tobillo_izq']['y'])
            dir_vec = (b[0]-a[0], b[1]-a[1])
        if tipo == 'tobillo_der' and 'rodilla_der' in kpA:
            a = (kpA['rodilla_der']['x'], kpA['rodilla_der']['y']); b = (kpA['tobillo_der']['x'], kpA['tobillo_der']['y'])
            dir_vec = (b[0]-a[0], b[1]-a[1])

        if dir_vec is not None:
            to_head = (cabezaB[0]-p[0], cabezaB[1]-p[1])
            cos_sim = self._cosine(dir_vec, to_head)
            if cos_sim > 0.85:
                score += 3.0; evidencias.append("orientación del segmento apunta a la cabeza")
            elif cos_sim > 0.65:
                score += 1.5

        # 4) Patada alta: bonificación si la extremidad es tobillo (bota) a altura de cabeza
        if tipo in ['tobillo_izq','tobillo_der']:
            score += 1.5
            evidencias.append("posible patada alta (tobillo cercano a cabeza)")

        # 5) “Head recoil” (cabeza desplazada respecto al eje de hombros)
        if all(k in kpB for k in ['hombro_izq','hombro_der']) and 'nariz' in kpB:
            mid_x = (kpB['hombro_izq']['x'] + kpB['hombro_der']['x'])/2
            rango = abs(kpB['hombro_izq']['x'] - kpB['hombro_der']['x'])
            if abs(kpB['nariz']['x'] - mid_x) > 0.28 * max(40, rango):
                score += 1.5
                evidencias.append("desplazamiento de cabeza (recoil)")

        # 6) Relación con el balón
        if balon and 'bbox_xyxy' in balon:
            bx1, by1, bx2, by2 = balon['bbox_xyxy']
            ball_c = ((bx1+bx2)/2, (by1+by2)/2)
            d_ball = math.hypot(p[0]-ball_c[0], p[1]-ball_c[1])
            if d_ball + 0.10*escala < dist:
                score -= 1.5  # parece ir al balón
            else:
                score += 0.5  # no parece buscar balón

        score = max(0.0, min(10.0, score))
        if score < 6.0 or len(evidencias) < 2:
            return 0.0, []
        return score, evidencias

    def _get_zonas_cuerpo(self, pose: Dict) -> Dict[str, List[Tuple[int, int]]]:
        zonas = {'cabeza': [], 'cuello': [], 'torso': [], 'articulaciones_pierna': []}
        kp = pose.get('puntos_clave', {})
        if 'nariz' in kp: zonas['cabeza'].append((kp['nariz']['x'], kp['nariz']['y']))
        if 'hombro_izq' in kp and 'hombro_der' in kp:
            cuello_x = (kp['hombro_izq']['x'] + kp['hombro_der']['x']) / 2
            cuello_y = (kp['hombro_izq']['y'] + kp['hombro_der']['y']) / 2 - 20
            zonas['cuello'].append((int(cuello_x), int(cuello_y)))
        for key in ['hombro_izq','hombro_der','cadera_izq','cadera_der']:
            if key in kp: zonas['torso'].append((kp[key]['x'], kp[key]['y']))
        for key in ['rodilla_izq','rodilla_der','tobillo_izq','tobillo_der']:
            if key in kp: zonas['articulaciones_pierna'].append((kp[key]['x'], kp[key]['y']))
        return zonas

    def _get_extremidades(self, pose: Dict) -> Dict[str, Tuple[int, int]]:
        puntos = {}
        kp = pose.get('puntos_clave', {})
        for key in ['codo_izq','codo_der']:
            if key in kp: puntos['codo'] = (kp[key]['x'], kp[key]['y'])
        for key in ['tobillo_izq','tobillo_der']:
            if key in kp: puntos['pie'] = (kp[key]['x'], kp[key]['y'])
        return puntos

    def _calcular_iou(self, boxA, boxB):
        if not boxA or not boxB: return 0
        xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
        interArea = max(0, xB-xA+1) * max(0, yB-yA+1)
        boxAArea = (boxA[2]-boxA[0]+1) * (boxA[3]-boxA[1]+1)
        boxBArea = (boxB[2]-boxB[0]+1) * (boxB[3]-boxB[1]+1)
        denom = float(boxAArea + boxBArea - interArea)
        return interArea/denom if denom>0 else 0

    def _analizar_offside_detallado(self, jugadores, ancho) -> Dict:
        resultado = {'hay_offside': False, 'jugadores_adelantados': [], 'diferencia_posiciones': [], 'detalles': ''}
        if len(jugadores) < 2: return resultado
        balones = [o for o in self.objetos_detectados_ultima_inferencia if o['clase_nombre']=='balon']
        if not balones: return resultado
        balon = balones[0]
        jugadores_ordenados = sorted(jugadores, key=lambda x: x['centro'][0])
        if len(jugadores) > 2:
            penultimo_def_x = jugadores_ordenados[1]['centro'][0]
            for j in jugadores_ordenados[2:]:
                if j['centro'][0] > penultimo_def_x + 10 and j['centro'][0] > balon['centro'][0]:
                    resultado['hay_offside'] = True
                    resultado['jugadores_adelantados'].append({'id': j['id'], 'posicion': j['centro']})
            if resultado['hay_offside']:
                resultado['detalles'] = f"Se detectó {len(resultado['jugadores_adelantados'])} jugador(es) en posible posición adelantada."
        return resultado

    def _generar_recomendacion_final(self, analisis) -> Dict:
        nivel_controversia = 0; requiere_revision = False; recs = []
        if analisis['tarjeta_potencial']['tipo'] == 'roja':
            recs.append((10, f"🟥 TARJETA ROJA DIRECTA: {analisis['tarjeta_potencial']['razon']}", True))
        if analisis['penalti_potencial']['detectado']:
            recs.append((9, f"🚨 PENALTI POTENCIAL: {analisis['penalti_potencial']['razon']}", True))
        if analisis['gol_valido']['detectado'] and not analisis['gol_valido']['es_valido']:
            razones = ', '.join(analisis['gol_valido']['razones_invalidas'])
            recs.append((8.5, f"⚽ GOL ANULADO: {razones}", True))
        if analisis['gol_valido']['detectado'] and analisis['gol_valido']['es_valido']:
            recs.append((7.5, f"✅ GOL VÁLIDO (confirmar)", False))
        if analisis['fuera_de_juego']['hay_offside']:
            recs.append((6, f"🚩 FUERA DE JUEGO POTENCIAL: {analisis['fuera_de_juego']['detalles']}", True))
        if analisis['tarjeta_potencial']['tipo'] == 'amarilla':
            recs.append((5, f"⚠️ TARJETA AMARILLA SUGERIDA: {analisis['tarjeta_potencial']['razon']}", True))

        if not recs:
            recomendacion_final = "✅ JUGADA CLARA: No se detectan infracciones significativas."
        else:
            recs.sort(key=lambda x: x[0], reverse=True)
            recomendacion_final = recs[0][1]; nivel_controversia = min(10, int(recs[0][0])); requiere_revision = recs[0][2]

        return {'recomendacion_var': recomendacion_final,'nivel_controversia': nivel_controversia,'requiere_revision': requiere_revision}

    def brazos_extendidos(self, puntos_clave: Dict) -> bool:
        try:
            for lado in ['izq','der']:
                hs, cs, ms = f'hombro_{lado}', f'codo_{lado}', f'muñeca_{lado}'
                if all(k in puntos_clave for k in [hs,cs,ms]):
                    ang = self.calcular_angulo((puntos_clave[hs]['x'],puntos_clave[hs]['y']),
                                               (puntos_clave[cs]['x'],puntos_clave[cs]['y']),
                                               (puntos_clave[ms]['x'],puntos_clave[ms]['y']))
                    if ang > 155: return True
        except: pass
        return False

    def calcular_angulo(self, p1, p2, p3) -> float:
        v1 = (p1[0]-p2[0], p1[1]-p2[1]); v2 = (p3[0]-p2[0], p3[1]-p2[1])
        dot = v1[0]*v2[0] + v1[1]*v2[1]
        m1, m2 = math.hypot(*v1), math.hypot(*v2)
        if m1 == 0 or m2 == 0: return 0
        cos_a = max(-1, min(1, dot/(m1*m2)))
        return math.degrees(math.acos(cos_a))

    def _cosine(self, v1: Tuple[float,float], v2: Tuple[float,float]) -> float:
        m1, m2 = math.hypot(*v1), math.hypot(*v2)
        if m1 == 0 or m2 == 0: return 0.0
        return max(-1.0, min(1.0, (v1[0]*v2[0] + v1[1]*v2[1])/(m1*m2)))

    def generar_descripcion_inteligente(self, resultados, ancho, alto) -> List[str]:
        descripciones = []
        objetos = resultados['detecciones_objetos']; poses = resultados['poses_detectadas']
        analisis = resultados['analisis_var_inteligente']
        jugadores = [o for o in objetos if o['clase_nombre']=='persona']
        balones = [o for o in objetos if o['clase_nombre']=='balon']

        descripciones.append(f"📷 ESCENA ANALIZADA: Imagen de {ancho}x{alto}px. {len(jugadores)} jugadores y {len(balones)} balón(es) visibles.")
        for j in jugadores:
            zona_x = self.obtener_zona_horizontal(j['centro'][0], ancho); zona_y = self.obtener_zona_vertical(j['centro'][1], alto)
            descripciones.append(f"👤 JUGADOR-{j['id']+1}: En {zona_y}-{zona_x} (confianza: {j['confianza']:.1%})")
        for b in balones:
            zona_x = self.obtener_zona_horizontal(b['centro'][0], ancho); zona_y = self.obtener_zona_vertical(b['centro'][1], alto)
            descripciones.append(f"⚽ BALÓN-{b['id']+1}: En {zona_y}-{zona_x} (confianza: {b['confianza']:.1%})")

        if poses:
            total_manos = sum(len(p['manos_detectadas']) for p in poses)
            brazos_ext = sum(1 for p in poses if p['brazos_extendidos'])
            descripciones.append(f"🧍‍♂️ POSES: {len(poses)} detectadas, {total_manos} manos visibles.")
            if brazos_ext: descripciones.append(f"💪 POSTURA: {brazos_ext} jugador(es) con brazos extendidos.")

        if analisis['gol_valido']['detectado']:
            if not analisis['gol_valido']['es_valido']:
                descripciones.append(f"🚨 ANÁLISIS DE GOL: ¡GOL ANULADO! Razones: {', '.join(analisis['gol_valido']['razones_invalidas'])}")
            else:
                descripciones.append(f"✅ ANÁLISIS DE GOL: ¡GOL VÁLIDO!")
        if analisis['balon_fuera']['detectado']:
            descripciones.append(f"⚠️ ANÁLISIS DE BALÓN FUERA: Balón por fuera de la línea de {analisis['balon_fuera']['lado']} (dist: {analisis['balon_fuera']['distancia_linea']:.0f}px).")
        if analisis['penalti_potencial']['detectado']:
            descripciones.append(f"🚨 ANÁLISIS DE PENALTI: POSIBLE PENALTI - {analisis['penalti_potencial']['razon']} (Gravedad: {analisis['penalti_potencial']['gravedad']}/10).")
        if analisis['tarjeta_potencial']['detectada']:
            descripciones.append(f"🔥 ANÁLISIS DE TARJETA: SUGERENCIA de TARJETA {analisis['tarjeta_potencial']['tipo'].upper()} por {analisis['tarjeta_potencial']['razon']} (Gravedad: {analisis['tarjeta_potencial']['gravedad']}/10).")
        if analisis['mano_detectada']['detectada']:
            descripciones.append(f"✋ ANÁLISIS DE MANO: {analisis['mano_detectada']['descripcion']}.")
        if analisis['fuera_de_juego']['hay_offside']:
            descripciones.append(f"🚩 ANÁLISIS DE FUERA DE JUEGO: {analisis['fuera_de_juego']['detalles']}")

        descripciones.append("---")
        descripciones.append(f"🗣️ DECISIÓN SUGERIDA DEL VAR: {analisis['recomendacion_var']}")
        descripciones.append(f"📊 NIVEL DE CONTROVERSIA: {analisis['nivel_controversia']}/10")
        descripciones.append("🚨 ACCIÓN REQUERIDA: Esta jugada requiere REVISIÓN ACTIVA del VAR." if analisis['requiere_revision']
                             else "✅ JUGADA CLARA: No requiere revisión adicional del VAR.")
        return descripciones

    def obtener_zona_horizontal(self, x, ancho):
        if x < ancho*0.2: return "extremo-izquierdo"
        elif x < ancho*0.4: return "lateral-izquierdo"
        elif x < ancho*0.6: return "centro"
        elif x < ancho*0.8: return "lateral-derecho"
        else: return "extremo-derecho"

    def obtener_zona_vertical(self, y, alto):
        if y < alto*0.3: return "superior"
        elif y < alto*0.7: return "medio"
        else: return "inferior"


# ========================= WRAPPERS =========================
def analizar_imagen_var_python313(ruta_imagen: str) -> List[str]:
    try:
        sistema_var = SistemaVARInteligente()
        resultados = sistema_var.analizar_imagen_completa(ruta_imagen)
        if 'error' in resultados: return [f"❌ Error: {resultados['error']}"]
        return resultados['descripcion_natural']
    except Exception as e:
        return [f"❌ Error en análisis: {str(e)}. Asegúrate de tener los modelos YOLO descargados ('yolov8x.pt' y 'yolov8n-pose.pt')."]

def analizar_imagen(ruta_imagen: str) -> List[str]:
    return analizar_imagen_var_python313(ruta_imagen)

def obtener_analisis_detallado(ruta_imagen: str) -> Dict[str, Any]:
    try:
        sistema_var = SistemaVARInteligente()
        return sistema_var.analizar_imagen_completa(ruta_imagen)
    except Exception as e:
        return {"error": str(e)}

def es_jugada_polemica(ruta_imagen: str) -> bool:
    try:
        resultados = obtener_analisis_detallado(ruta_imagen)
        if 'error' in resultados: return False
        return resultados['analisis_var_inteligente']['requiere_revision']
    except:
        return False

def obtener_nivel_controversia(ruta_imagen: str) -> int:
    try:
        resultados = obtener_analisis_detallado(ruta_imagen)
        if 'error' in resultados: return 0
        return resultados['analisis_var_inteligente']['nivel_controversia']
    except:
        return 0

def analizar_mano_especifico(ruta_imagen: str) -> Dict:
    try:
        resultados = obtener_analisis_detallado(ruta_imagen)
        if 'error' in resultados: return {"error": resultados['error']}
        analisis = resultados['analisis_var_inteligente']['mano_detectada']
        tarjeta = resultados['analisis_var_inteligente']['tarjeta_potencial']
        recomendacion = 'NO HAY MANO'
        if analisis['detectada']:
            recomendacion = f"FALTA Y POSIBLE {tarjeta['tipo'].upper()}" if analisis['deliberada'] else 'JUGADA LEGAL (Mano en posición natural)'
        return {'mano_detectada': analisis['detectada'], 'es_sancionable': analisis['deliberada'],
                'probabilidad_sancionable': analisis['probabilidad'], 'descripcion': analisis['descripcion'],
                'recomendacion': recomendacion}
    except Exception as e:
        return {"error": str(e)}

def analizar_offside_especifico(ruta_imagen: str) -> Dict:
    try:
        resultados = obtener_analisis_detallado(ruta_imagen)
        if 'error' in resultados: return {"error": resultados['error']}
        return resultados['analisis_var_inteligente']['fuera_de_juego']
    except Exception as e:
        return {"error": str(e)}

def evaluar_tarjeta(ruta_imagen: str) -> Dict:
    try:
        resultados = obtener_analisis_detallado(ruta_imagen)
        if 'error' in resultados: return {"error": resultados['error']}
        return resultados['analisis_var_inteligente']['tarjeta_potencial']
    except Exception as e:
        return {"error": str(e)}

def evaluar_balon_campo_o_porteria(ruta_imagen: str) -> Dict:
    try:
        resultados = obtener_analisis_detallado(ruta_imagen)
        if 'error' in resultados: return {"error": resultados['error']}
        analisis = resultados['analisis_var_inteligente']; response = {}
        if analisis['gol_valido']['detectado']:
            response['gol_detectado'] = True
            response['gol_es_valido'] = analisis['gol_valido']['es_valido']
            response['razones_invalidas_gol'] = analisis['gol_valido']['razones_invalidas']
        else:
            response['gol_detectado'] = False
        if analisis['balon_fuera']['detectado']:
            response['balon_fuera_detectado'] = True
            response['balon_fuera_lado'] = analisis['balon_fuera']['lado']
            response['balon_fuera_distancia'] = analisis['balon_fuera']['distancia_linea']
        else:
            response['balon_fuera_detectado'] = False
        if not response.get('gol_detectado') and not response.get('balon_fuera_detectado'):
            response['estado_balon'] = 'En juego'
        elif response.get('gol_detectado') and response.get('gol_es_valido'):
            response['estado_balon'] = 'Gol'
        elif response.get('gol_detectado') and not response.get('gol_es_valido'):
            response['estado_balon'] = 'Gol invalidado'
        elif response.get('balon_fuera_detectado') and 'fondo' in response.get('balon_fuera_lado',''):
            response['estado_balon'] = 'Saque de meta/Esquina'
        elif response.get('balon_fuera_detectado') and 'banda' in response.get('balon_fuera_lado',''):
            response['estado_balon'] = 'Saque de banda'
        return response
    except Exception as e:
        return {"error": str(e)}
