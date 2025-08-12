import streamlit as st

# ------------------ Protege el acceso ------------------
if "logueado" not in st.session_state or not st.session_state.logueado:
    st.error("🚫 Acceso denegado. Iniciá sesión primero desde Iniciar Sesión")
    st.stop()

# ------------------ Configuración ------------------
st.set_page_config(page_title="VARify - Principal", layout="centered")

COLOR_FONDO = "#FFFFFF"
COLOR_TEXTO = "#041E42"
COLOR_ACENTO = "#D4AF37"

# ------------------ Estilos ------------------
st.markdown(f"""
    <style>
        body {{
            background-color: {COLOR_FONDO};
            color: {COLOR_TEXTO};
        }}
        .stButton > button {{
            background-color: {COLOR_ACENTO};
            color: white;
            font-weight: bold;
            border-radius: 8px;
        }}
        .navbar {{
            background-color: {COLOR_FONDO};
            border-bottom: 2px solid {COLOR_ACENTO};
            padding: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .navbar h4 {{
            margin: 0;
            color: {COLOR_TEXTO};
        }}
        .navbar a {{
            color: {COLOR_ACENTO};
            text-decoration: none;
            font-weight: bold;
            margin-left: 20px;
        }}
    </style>

    <div class="navbar">
        <h4>👋 Hola, {st.session_state.nombre_usuario}</h4>
        <div>
            <a href="#">🤖 Bot de IA</a>
            <a href="#" onclick="window.location.reload()">🚪 Cerrar sesión</a>
        </div>
    </div>
""", unsafe_allow_html=True)

# ------------------ Contenido principal ------------------
st.title("Bienvenido a VARify ⚽️")

st.markdown("""
### ℹ️ Información general sobre el VAR
- El VAR (Video Assistant Referee) es una herramienta de asistencia arbitral por video.
- Permite revisar jugadas dudosas en tiempo real.

---

### 🎯 ¿Qué hace la IA?
- Analiza imágenes cargadas del partido.
- Detecta acciones específicas como faltas, offsides y goles.
- Devuelve una explicación razonada con base en datos.

---

### 🤖 ¿Qué debés hacer?
1. Ir al bot de IA
2. Subir una imagen de la jugada
3. Recibir la decisión automática y explicación visual
""")