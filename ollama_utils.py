import re
import json
import ollama

ollama.base_url = "http://127.0.0.1:11434"


FUTBOL_KEYWORDS = [
    "fútbol","futbol","ifab","var","árbitro","arbitro","balón","balon","mano","penal","penalti",
    "fuera de juego","offside","tarjeta","roja","amarilla","dogso","saque","banda","esquina","meta",
    "portería","porteria","gol","tiro libre","conducta violenta","juego brusco","linea","portero",
    "liga","mundial","champions","fifa","soccer","referee","handball","penalty","red card","yellow card"
]

SCOPE_REFUSAL = (
    "Solo atiendo fútbol, VAR y reglas IFAB. Reformula tu pregunta dentro de ese ámbito "
    "(manos, penaltis, fuera de juego, tarjetas, etc.)."
)

def _contains_any(text: str, words: list[str]) -> bool:
    t = text.lower()
    return any(w in t for w in words)

def _is_futbol_related(pregunta: str, descripcion_visual: list | None) -> bool:
    if descripcion_visual and len(str(descripcion_visual)) > 30:
        return True
    if _contains_any(pregunta, FUTBOL_KEYWORDS):
        return True
    try:
        r = ollama.chat(
            model="llama3",
            messages=[{"role":"user","content":f"Responde solo 'SI' o 'NO'. ¿Esto trata de fútbol/IFAB/VAR?\n\n{pregunta}\n\n"}],
            options={"temperature":0.0,"num_predict":2}
        )
        return r["message"]["content"].strip().lower().startswith("si")
    except Exception:
        return False


# Estilo y plantillas


REFEREE_TONE = (
    "Habla como árbitro experto: directo, pedagógico y natural, en 1–3 párrafos cortos. "
    "Cuando aplique, cita la Regla IFAB por número y criterio. "
    "Concluye con decisión + reanudación. No menciones JSON ni claves internas."
)

STRICT_HAND_RULES = (
    "Mano (Regla 12): Solo infracción si hay contacto mano/brazo y está en posición antinatural "
    "o si el atacante marca justo tras tocar con mano/antebrazo. No menciones mano salvo evidencia."
)

IFAB_RULES = {
    "offside": {"num": 11, "titulo": "Fuera de juego"},
    "ball_out": {"num": 9,  "titulo": "El balón en juego o fuera del juego"},
    "goal":    {"num": 10, "titulo": "Determinación del tanto"},
    "hand":    {"num": 12, "titulo": "Faltas y conducta incorrecta (mano)"},
    "fouls":   {"num": 12, "titulo": "Faltas y conducta incorrecta"},
}

# Tarjeta canon DOGSO: el modelo debe estar como amarrado a esto
DOGSO_CANON = """
DOGSO (Denial of an Obvious Goal-Scoring Opportunity) — Regla 12 IFAB
Definición: Se expulsa a un jugador que, mediante una infracción sancionable con tiro libre o penalti, impide una oportunidad manifiesta de gol a un adversario que se dirige a la portería.

Criterios (4C):
1) Distancia a la portería (muy cerca o con recorrido claro).
2) Dirección del juego (hacia la portería).
3) Control o probabilidad de jugar el balón (posesión o control probable).
4) Número y posición de defensores (sin otros capaces de intervenir).

Sanción:
- Fuera del área: ROJA directa (si reúne los 4C).
- Dentro del área:
   a) Si intenta jugar el balón o disputar el balón: AMARILLA (triple castigo mitigado).
   b) Si sujeta, empuja, tira, comete mano deliberada o no intenta jugar el balón: ROJA.
Reanudación: tiro libre directo o penalti, según el lugar de la infracción.
"""

def _intencion(pregunta: str) -> str:
    p = pregunta.lower()
    if any(w in p for w in ["offside","fuera de juego","adelantad"]): return "offside"
    if any(w in p for w in ["salió","salio","fuera","banda","esquina","saque de banda","balón salió","linea de fondo","saque de meta"]): return "ball_out"
    if any(w in p for w in ["gol","entró","entro","cruzó la línea","cruzo la linea"]): return "goal"
    if any(w in p for w in ["mano","handball"]): return "hand"
    if any(w in p for w in ["penal","penalti"]): return "penal"
    if any(w in p for w in ["tarjeta","amarilla","roja","dogso"]): return "discipline"
    return "general"

def _es_intencion_de_ley(enfoque: str) -> bool:
    return enfoque in {"offside", "ball_out", "goal", "hand", "penal", "discipline"}

def _bullet_evidencia(descripcion_visual: list[str], hechos: dict) -> str:
    """Extrae 2–4 bullets ligeros de evidencia realmente presente en la descripción YOLO."""
    bullets = []
    if hechos.get("balon_fuera"):
        bullets.append("balón completamente por fuera de la línea.")
    if hechos.get("offside"):
        bullets.append("indicios de posición adelantada del atacante frente al penúltimo defensor.")
    if hechos.get("mano_sancionable"):
        bullets.append("mano en posición antinatural descrita por el informe.")
    if hechos.get("penal_potencial"):
        bullets.append("contacto sancionable indicado cerca/dentro del área.")
    # Si no hay nada, toma la recomendación textual si existe
    rec = hechos.get("recomendacion_var_texto","")
    if rec and len(bullets) < 2:
        bullets.append(rec.replace("🗣 DECISIÓN SUGERIDA DEL VAR:","").strip())
    if not bullets:
        bullets.append("no se observaron infracciones claras en el informe técnico.")
    return "\n".join(f"- {b}" for b in bullets[:4])

def _plantilla_explicacion(hechos: dict, decision: dict, enfoque: str, descripcion_visual: list[str] | None = None) -> str:
    clave = {"offside":"offside","ball_out":"ball_out","goal":"goal","hand":"hand"}.get(enfoque,"fouls")
    regla = IFAB_RULES.get(clave, {"num":"", "titulo":""})
    regla_txt = f"Regla {regla['num']} — {regla['titulo']}" if regla["num"] else "Regla IFAB aplicable"

    # Resumen natural
    if decision["decision"] == "fuera_de_juego":
        resumen = "Hay fuera de juego según los indicios del informe."
    elif enfoque == "offside":
        resumen = "No se aprecian elementos suficientes para fuera de juego."
    elif decision["decision"] == "balon_fuera":
        resumen = "El balón está fuera de juego."
    elif enfoque == "ball_out":
        resumen = "El balón permanece en juego."
    elif decision["decision"] == "penal":
        resumen = "Se aprecia penalti."
    elif decision["decision"] == "tarjeta_roja":
        resumen = "Corresponde tarjeta roja por acción grave."
    elif decision["decision"] == "falta_mano":
        resumen = "Hay mano sancionable."
    else:
        resumen = "Se reanuda el juego sin sanción."

    evid = _bullet_evidencia(descripcion_visual or [], hechos) if descripcion_visual else "- (sin imagen de respaldo)"

    rean = decision.get("reanudacion") or "seguir el juego"

    return (
        f"{resumen}\n\n"
        f"Evidencia clave de la imagen:\n{evid}\n\n"
        f"{regla_txt}: explica el criterio aplicable y cómo se interpreta en esta jugada.\n\n"
        f"Decisión y reanudación: {decision['decision'].replace('_',' ')} — {rean}."
    )

# ============================================================
# Parsing de la descripción YOLO (menos falsos positivos de mano)
# ============================================================

MANO_SAN_REGEX = re.compile(r"POSICI(Ó|O)N\s+ANTINATURAL/SANCIONABLE", re.I)
CONTACTO_MANO_REGEX = re.compile(r"^✋\s+AN(Á|A)LISIS DE MANO:.*", re.I | re.M)

AMARILLA_REGEX = re.compile(r"TARJETA\s+AMARILLA|ataque\s+prometedor", re.I)
ROJA_REGEX     = re.compile(r"TARJETA\s+ROJA|DOGSO|evita\s+gol", re.I)
OFFSIDE_REGEX  = re.compile(r"FUERA\s+DE\s+JUEGO|offside", re.I)
BALON_FUERA_REGEX = re.compile(r"AN(Á|A)LISIS DE BAL(Ó|O)N FUERA|Bal(ó|o)n por fuera", re.I)
PENAL_REGEX    = re.compile(r"PENALTI\s+POTENCIAL|PENALTI", re.I)

def extraer_hechos(descripcion_visual: list[str]) -> dict:
    texto = "\n".join(descripcion_visual)
    mano_sancionable = bool(MANO_SAN_REGEX.search(texto))
    mano_cualquier   = bool(CONTACTO_MANO_REGEX.search(texto))
    sugiere_amarilla = bool(AMARILLA_REGEX.search(texto))
    sugiere_roja     = bool(ROJA_REGEX.search(texto))
    offside          = bool(OFFSIDE_REGEX.search(texto))
    balon_fuera      = bool(BALON_FUERA_REGEX.search(texto))
    penal_potencial  = bool(PENAL_REGEX.search(texto))

    rec_line = ""
    for line in descripcion_visual:
        if line.startswith("🗣 DECISIÓN SUGERIDA DEL VAR:"):
            rec_line = line
            break

    return {
        "mano_sancionable": mano_sancionable,
        "mano_mencionada": mano_cualquier,
        "sugiere_amarilla": sugiere_amarilla,
        "sugiere_roja": sugiere_roja,
        "offside": offside,
        "balon_fuera": balon_fuera,
        "penal_potencial": penal_potencial,
        "recomendacion_var_texto": rec_line,
        "fuente_bruta": texto,
    }

# ============================================================
# Motor de decisión (igual, sin texto técnico hacia afuera)
# ============================================================

def decidir_sancion(hechos: dict) -> dict:
    decision = {"decision": "jugar", "detalle": "", "reanudacion": "", "disciplina": "sin_tarjeta"}

    if hechos["sugiere_roja"]:
        return {"decision": "tarjeta_roja","detalle": "infracción grave (roja/DOGSO/evita gol)",
                "reanudacion": "según ubicación: tiro libre directo o penal","disciplina": "roja"}

    if hechos["penal_potencial"]:
        decision.update({"decision": "penal","detalle": "texto indica penalti potencial",
                         "reanudacion": "penal","disciplina": "sin_tarjeta"})

    if hechos["balon_fuera"]:
        return {"decision": "balon_fuera","detalle": "el balón se reporta fuera",
                "reanudacion": "saque de banda / meta / esquina según lado","disciplina": "sin_tarjeta"}

    if hechos["offside"]:
        return {"decision": "fuera_de_juego","detalle": "texto detecta fuera de juego",
                "reanudacion": "tiro libre indirecto","disciplina": "sin_tarjeta"}

    if hechos["mano_sancionable"]:
        return {"decision": "falta_mano","detalle": "mano en posición antinatural/sancionable",
                "reanudacion": "tiro libre directo o penal, según ubicación","disciplina": "sin_tarjeta"}

    if hechos["mano_mencionada"]:
        return {"decision": "jugar","detalle": "mención de mano sin antinaturalidad",
                "reanudacion": "seguir","disciplina": "sin_tarjeta"}

    return decision

# ============================================================
# Router principal
# ============================================================

def determinar_intencion_y_responder(pregunta: str, descripcion_visual: list = None):
    if not _is_futbol_related(pregunta, descripcion_visual):
        return SCOPE_REFUSAL
    if not descripcion_visual or len(str(descripcion_visual)) < 30:
        return responder_pregunta_general(pregunta)
    return analizar_contexto_futbol(descripcion_visual, pregunta)

# ============================================================
# Generales
# ============================================================

def responder_pregunta_general(pregunta: str) -> str:
    if not _is_futbol_related(pregunta, None):
        return SCOPE_REFUSAL

    enfoque = _intencion(pregunta)

    # Preguntas de LEY/DECISIÓN -> estilo arbitral
    if _es_intencion_de_ley(enfoque):
        # Caso especial: DOGSO explicado correctamente con tarjeta canon
        if "dogso" in pregunta.lower():
            prompt = f"""
{REFEREE_TONE}

Usa ÚNICAMENTE este contenido como base (no inventes nada fuera):
{DOGSO_CANON}

Explica DOGSO de forma clara y humana, con ejemplos breves y cuándo es roja/amarilla
según dentro/fuera del área y si intenta jugar el balón. Añade reanudación típica.
No uses bullets rígidos; 2–3 párrafos naturales máximo.
"""
            try:
                r = ollama.chat(
                    model="llama3",
                    messages=[{"role":"user","content":prompt}],
                    options={"temperature":0.28,"top_p":0.9,"repeat_penalty":1.06,"num_ctx":2048,"num_predict":400}
                )
                return r["message"]["content"].strip()
            except Exception as e:
                return f"❌ Error al responder: {e}"

        regla = IFAB_RULES.get({"offside":"offside","ball_out":"ball_out","goal":"goal","hand":"hand"}.get(enfoque,"fouls"))
        prompt = f"""
{REFEREE_TONE}

Responde en 1–3 párrafos naturales (sin títulos). Explica:
- criterio principal de la Regla {regla['num']} — {regla['titulo'] if regla else ''},
- cómo se aplica en situaciones comunes,
- reanudación típica.

Pregunta del usuario: {pregunta}
"""
        try:
            r = ollama.chat(
                model="llama3",
                messages=[{"role":"user","content":prompt}],
                options={"temperature":0.3,"top_p":0.9,"repeat_penalty":1.06,"num_ctx":4096,"num_predict":600}
            )
            return r["message"]["content"].strip()
        except Exception as e:
            return f"❌ Error al responder: {e}"

    # Preguntas GENERALES -> respuesta breve y natural, sin reglas
    prompt = f"""
Eres experto en fútbol. Responde de forma breve, natural y directa (1–2 párrafos).
No cites reglas IFAB salvo que el usuario lo pida explícitamente.
No uses listas ni secciones. Nada de tecnicismos de IA.

Pregunta: {pregunta}

Respuesta:
"""
    try:
        r = ollama.chat(
            model="llama3",
            messages=[{"role":"user","content":prompt}],
            options={"temperature":0.35,"top_p":0.9,"repeat_penalty":1.05,"num_ctx":2048,"num_predict":300}
        )
        return r["message"]["content"].strip()
    except Exception as e:
        return f"❌ Error al responder: {e}"


# Jugada completa (con evidencia de imagen)


def analizar_jugada_con_descripcion(descripcion_visual):
    if not descripcion_visual or not isinstance(descripcion_visual, list):
        return "❌ No hay descripción visual para analizar."

    hechos = extraer_hechos(descripcion_visual)
    decision = decidir_sancion(hechos)

    if decision["decision"] in ["fuera_de_juego","balon_fuera","falta_mano","penal","tarjeta_roja"]:
        enfoque = {
            "fuera_de_juego":"offside",
            "balon_fuera":"ball_out",
            "falta_mano":"hand",
            "penal":"penal",
            "tarjeta_roja":"discipline"
        }[decision["decision"]]
    else:
        enfoque = "general"

    cuerpo = _plantilla_explicacion(hechos, decision, enfoque, descripcion_visual)

    prompt = f"""
{REFEREE_TONE}
{STRICT_HAND_RULES}

Explica la jugada de forma natural y breve, anclándote a la evidencia listada.
No muestres datos internos ni nombres de claves. Cierra con la reanudación.

Guion (usa como apoyo, NO lo repitas literal):
{cuerpo}
"""
    try:
        r = ollama.chat(
            model="llama3",
            messages=[{"role":"user","content":prompt}],
            options={"temperature":0.2,"top_p":0.88,"repeat_penalty":1.12,"num_ctx":4096,"num_predict":700}
        )
        return r["message"]["content"].strip()
    except Exception as e:
        return f"❌ ERROR DEL SISTEMA: {e}"

obtener_explicacion_yolo = analizar_jugada_con_descripcion
obtener_explicacion_yolo_profesional = analizar_jugada_con_descripcion

# ============================================================
# Pregunta específica con contexto
# ============================================================

def analizar_situacion_especifica(descripcion_visual, pregunta_especifica):
    if not descripcion_visual:
        return "❌ No hay información visual disponible."
    if not _is_futbol_related(pregunta_especifica, descripcion_visual):
        return SCOPE_REFUSAL

    hechos = extraer_hechos(descripcion_visual)
    decision = decidir_sancion(hechos)
    enfoque = _intencion(pregunta_especifica)
    cuerpo = _plantilla_explicacion(hechos, decision, enfoque, descripcion_visual)

    # Si la pregunta es DOGSO, forzamos canon
    dogso_block = f"\nContenido obligatorio para DOGSO (si aplica):\n{DOGSO_CANON}\n" if "dogso" in pregunta_especifica.lower() else ""

    prompt = f"""
{REFEREE_TONE}
{STRICT_HAND_RULES}
{dogso_block}

Responde SOLO a la pregunta, en 1–3 párrafos naturales.
Usa la evidencia listada y no introduzcas temas que no aparezcan.
Cierra con la reanudación si corresponde.

Guion de apoyo:
{cuerpo}
"""
    try:
        r = ollama.chat(
            model="llama3",
            messages=[{"role":"user","content":prompt}],
            options={"temperature":0.2,"top_p":0.86,"repeat_penalty":1.1,"num_ctx":4096,"num_predict":600}
        )
        return r["message"]["content"].strip()
    except Exception as e:
        return f"❌ Error: {e}"

# ============================================================
# Descripción simple
# ============================================================

def generar_descripcion_simple(descripcion_visual):
    if not descripcion_visual:
        return "No hay información visual disponible."
    hechos = extraer_hechos(descripcion_visual)
    evidencia = _bullet_evidencia(descripcion_visual, hechos)
    prompt = f"""
Resume en 2–4 frases lo que indica el informe técnico, con naturalidad.
Incluye 1–2 datos de evidencia y evita temas no presentes (no mano/tarjetas si no hay).
Evidencia disponible:
{evidencia}
"""
    try:
        r = ollama.chat(
            model="llama3",
            messages=[{"role":"user","content":prompt}],
            options={"temperature":0.35,"top_p":0.9,"num_ctx":2048,"num_predict":240}
        )
        return r["message"]["content"].strip()
    except Exception as e:
        return f"Error al generar descripción: {e}"

# ============================================================
# Comparador
# ============================================================

def comparar_con_jugadas_famosas(descripcion_visual, jugada_famosa=""):
    if not descripcion_visual:
        return "No hay información para comparar."
    hechos = extraer_hechos(descripcion_visual)
    evidencia = _bullet_evidencia(descripcion_visual, hechos)
    prompt = f"""
Compara brevemente con una jugada famosa solo si ayuda a entender (1 párrafo).
No inventes evidencia. No menciones mano si no aparece.
Evidencia base:
{evidencia}
Jugada famosa: {jugada_famosa or "similar en general"}
"""
    try:
        r = ollama.chat(
            model="llama3",
            messages=[{"role":"user","content":prompt}],
            options={"temperature":0.45,"top_p":0.9,"num_ctx":4096,"num_predict":400}
        )
        return r["message"]["content"].strip()
    except Exception as e:
        return f"Error en comparación: {e}"

# ============================================================
# Contexto visual + pregunta (router completo)
# ============================================================

def analizar_contexto_futbol(descripcion_visual: list, pregunta: str) -> str:
    if not descripcion_visual or not pregunta:
        return "❌ No se puede analizar sin contexto ni pregunta."
    if not _is_futbol_related(pregunta, descripcion_visual):
        return SCOPE_REFUSAL

    hechos = extraer_hechos(descripcion_visual)
    decision = decidir_sancion(hechos)
    enfoque = _intencion(pregunta)
    cuerpo = _plantilla_explicacion(hechos, decision, enfoque, descripcion_visual)

    dogso_block = f"\nContenido obligatorio para DOGSO (si aplica):\n{DOGSO_CANON}\n" if "dogso" in pregunta.lower() else ""

    prompt = f"""
{REFEREE_TONE}
{STRICT_HAND_RULES}
Prioriza: gol/balón fuera (R.10/R.9) → faltas/mano (R.12) → fuera de juego (R.11).
Responde SOLO a la pregunta con naturalidad y anclado a la evidencia.
No muestres claves internas ni nombres de variables.
{dogso_block}

Guion de apoyo:
{cuerpo}
"""
    try:
        r = ollama.chat(
            model="llama3",
            messages=[{"role":"user","content":prompt}],
            options={"temperature":0.17,"top_p":0.88,"repeat_penalty":1.14,"num_ctx":4096,"num_predict":700}
        )
        return r["message"]["content"].strip()
    except Exception as e:
        return f"❌ Error analizando contexto: {e}"