import streamlit as st
import os
from datetime import datetime
from db import (
    insertar_usuario, validar_login, obtener_datos_usuario,
    obtener_id_usuario_por_correo, crear_nuevo_chat,
    guardar_mensaje, guardar_imagen, obtener_chats_usuario,
    obtener_mensajes_chat, desactivar_chat, eliminar_chat_completamente
)
from ollama_utils import determinar_intencion_y_responder

st.set_page_config(page_title="VARify", layout="centered")

# Paleta de colores
COLOR_FONDO = "#0D1117"
COLOR_TEXTO = "#E6EDF3"
COLOR_ACENTO = "#FFD700"
COLOR_SECUNDARIO = "#1F2937"
COLOR_NAVBAR = "#161B22"
COLOR_CARD = "#21262D"
COLOR_BORDER = "#30363D"

# Estilos generales
st.markdown(f"""
    <style>
        body {{ background-color: {COLOR_FONDO}; color: {COLOR_TEXTO}; }}
        .stApp {{ padding-top: 30px; }}
        .top-bar {{ background-color: {COLOR_NAVBAR}; border: 1px solid {COLOR_BORDER}; border-radius: 12px; padding: 20px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 30px; box-shadow: 0 4px 15px rgba(0,0,0,0.2); }}
        .logo {{ font-size: 1.6rem; font-weight: bold; color: {COLOR_ACENTO}; display: flex; align-items: center; gap: 10px; }}
        .saludo {{ font-size: 1.1rem; font-weight: bold; color: {COLOR_TEXTO}; text-align: center; }}
        .cerrar-btn > button {{ background-color: #1E1E1E; color: white; border: 1px solid {COLOR_BORDER}; border-radius: 10px; padding: 8px 16px; font-size: 0.9rem; cursor: pointer; transition: all 0.2s ease-in-out; }}
        .cerrar-btn > button:hover {{ background-color: #2C2C2C; border-color: {COLOR_ACENTO}; transform: translateY(-2px); }}
        .main-title {{ text-align: center; color: {COLOR_TEXTO}; font-size: 2.5rem; font-weight: bold; margin-bottom: 20px; }}
        .info-card {{ background: linear-gradient(135deg, {COLOR_CARD} 0%, {COLOR_SECUNDARIO} 100%); border: 1px solid {COLOR_BORDER}; border-radius: 12px; padding: 25px; margin: 20px 0; box-shadow: 0 8px 25px rgba(0,0,0,0.2); transition: all 0.3s ease-in-out; }}
        .info-card:hover {{ transform: translateY(-5px); box-shadow: 0 12px 35px rgba(0,0,0,0.3); border-color: {COLOR_ACENTO}; }}
        .sidebar-chat {{ background-color: {COLOR_CARD}; border: 1px solid {COLOR_BORDER}; border-radius: 10px; padding: 10px; margin-bottom: 10px; }}
        .chat-message {{
            background-color: {COLOR_CARD};
            border: 1px solid {COLOR_BORDER};
            border-radius: 12px;
            padding: 15px;
            margin: 10px 0;
            animation: fadeIn 0.3s ease-in;
        }}
        .chat-message.user {{
            background-color: {COLOR_ACENTO};
            color: black;
            margin-left: 20%;
        }}
        .chat-message.ia {{
            background-color: {COLOR_CARD};
            color: {COLOR_TEXTO};
            margin-right: 20%;
        }}
        .chat-container {{
            max-height: 400px;
            overflow-y: auto;
            padding: 10px;
            background-color: {COLOR_FONDO};
            border-radius: 10px;
            border: 1px solid {COLOR_BORDER};
        }}
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        .stButton>button {{
            background-color: {COLOR_SECUNDARIO};
            color: {COLOR_TEXTO};
            border: 1px solid {COLOR_BORDER};
            border-radius: 8px;
            padding: 10px 20px;
            font-size: 1rem;
            transition: all 0.2s ease-in-out;
        }}
        .stButton>button:hover {{
            background-color: {COLOR_BORDER};
            border-color: {COLOR_ACENTO};
            color: {COLOR_ACENTO};
            transform: translateY(-2px);
        }}
        .stTextInput>div>div>input, .stTextArea>div>div>textarea {{
            background-color: {COLOR_CARD};
            color: {COLOR_TEXTO};
            border: 1px solid {COLOR_BORDER};
            border-radius: 8px;
            padding: 10px;
        }}
        .stTextInput>div>div>input:focus, .stTextArea>div>div>textarea:focus {{
            border-color: {COLOR_ACENTO};
            box-shadow: 0 0 0 0.1rem {COLOR_ACENTO};
        }}
        .stFileUploader>div>button {{
            background-color: {COLOR_SECUNDARIO};
            color: {COLOR_TEXTO};
            border: 1px solid {COLOR_BORDER};
            border-radius: 8px;
            padding: 8px 15px;
            font-size: 0.9rem;
            transition: all 0.2s ease-in-out;
        }}
        .stFileUploader>div>button:hover {{
            background-color: {COLOR_BORDER};
            border-color: {COLOR_ACENTO};
            transform: translateY(-2px);
        }}
        .sidebar .stButton>button {{
            background-color: {COLOR_CARD};
            color: {COLOR_TEXTO};
            border: 1px solid {COLOR_BORDER};
            width: 100%;
            text-align: left;
            margin-bottom: 5px;
        }}
        .sidebar .stButton>button:hover {{
            background-color: {COLOR_SECUNDARIO};
            border-color: {COLOR_ACENTO};
        }}
        .delete-button > button {{ /* Estilo para el botón de eliminar */
            background-color: #D32F2F; /* Un rojo más oscuro para indicar peligro */
            color: white;
            border: 1px solid #B71C1C;
        }}
        .delete-button > button:hover {{
            background-color: #C62828;
            border-color: #EF5350;
            color: white; /* Asegurarse que el texto no cambie a color acento */
        }}
    </style>
""", unsafe_allow_html=True)

# Crear directorio para imágenes si no existe
os.makedirs("imagenes_subidas", exist_ok=True)

# Estado de la sesión
if "modo" not in st.session_state:
    st.session_state.modo = "login"

# Inicializar variables del chat
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []
if "id_chat_actual" not in st.session_state:
    st.session_state.id_chat_actual = None
if "contexto_conversacion" not in st.session_state:
    st.session_state.contexto_conversacion = []
if "pagina_principal_seleccionada" not in st.session_state:
    st.session_state.pagina_principal_seleccionada = "El VAR y su Importancia"

# Funciones de navegación
def ir_a_login():
    st.session_state.modo = "login"

def ir_a_registro():
    st.session_state.modo = "registro"

def ir_a_principal():
    st.session_state.modo = "principal"

def ir_al_bot():
    st.session_state.modo = "chatbot"

def cerrar_sesion():
    keys_to_remove = [
        "modo", "logueado", "nombre_usuario", "apellido_usuario",
        "correo_usuario", "mensajes", "id_chat_actual", "contexto_conversacion",
        "pagina_principal_seleccionada"
    ]
    for key in keys_to_remove:
        st.session_state.pop(key, None)
    st.session_state.modo = "login"
    st.rerun()

def nuevo_chat():
    """Reinicia el chat actual"""
    st.session_state.mensajes = []
    st.session_state.id_chat_actual = None
    st.session_state.contexto_conversacion = []
    st.rerun()

def eliminar_chat_seleccionado():
    """Elimina el chat actual de la base de datos y reinicia la sesión del chat."""
    if st.session_state.id_chat_actual:
        if eliminar_chat_completamente(st.session_state.id_chat_actual):
            st.success("Chat eliminado exitosamente.")
            # Después de eliminar, reiniciar el chat y recargar la página
            st.session_state.mensajes = []
            st.session_state.id_chat_actual = None
            st.session_state.contexto_conversacion = []
            st.rerun()
        else:
            st.error("Error al intentar eliminar el chat.")
    else:
        st.warning("No hay un chat activo para eliminar.")

# --- Componente de Navegación (Navbar) ---
def render_navbar():
    if st.session_state.get("logueado"):
        nombre_completo = f"{st.session_state.nombre_usuario} {st.session_state.apellido_usuario}".strip()
        
        # Usamos st.columns para un mejor control del layout
        col1, col2, col3 = st.columns([1, 2, 1])
        with col1:
            st.markdown(f'<div class="logo">VARify</div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="saludo">Hola, <strong>{nombre_completo}</strong></div>', unsafe_allow_html=True)
        with col3:
            if st.button("Cerrar Sesión", key="logout_btn"):
                cerrar_sesion()

# ------------------ LOGIN ------------------
if st.session_state.modo == "login":
    st.markdown('<h1 class="main-title" style="font-size: 3rem; color: #FFD700;">Iniciar Sesión</h1>', unsafe_allow_html=True)
    with st.form("login_form"):
        correo = st.text_input("Correo electrónico", placeholder="tu.correo@ejemplo.com")
        contrasena = st.text_input("Contraseña", type="password", placeholder="Ingresa tu contraseña")

        submit = st.form_submit_button("Ingresar", use_container_width=True)
        if st.form_submit_button("¿No tienes cuenta? Regístrate aquí", use_container_width=True):
            ir_a_registro()
            st.rerun()

        if submit:
            if not correo or not contrasena:
                st.warning("Por favor, completa todos los campos.")
            else:
                if validar_login(correo, contrasena):
                    nombre, apellido = obtener_datos_usuario(correo)
                    st.session_state.update({
                        "logueado": True,
                        "correo_usuario": correo,
                        "nombre_usuario": nombre or correo.split("@")[0].capitalize(),
                        "apellido_usuario": apellido or "",
                        "modo": "principal"
                    })
                    st.success("¡Bienvenido a VARify!")
                    st.rerun()
                else:
                    st.error("Correo o contraseña incorrectos.")

# ------------------ REGISTRO ------------------
elif st.session_state.modo == "registro":
    st.markdown('<h1 class="main-title" style="font-size: 3rem; color: #FFD700;">Registro de Usuario</h1>', unsafe_allow_html=True)
    with st.form("registro_form"):
        nombre = st.text_input("Nombre", placeholder="Tu nombre")
        ap1 = st.text_input("Primer Apellido", placeholder="Tu primer apellido")
        ap2 = st.text_input("Segundo Apellido", placeholder="Tu segundo apellido")
        correo = st.text_input("Correo electrónico", placeholder="tu.correo@ejemplo.com")
        contrasena = st.text_input("Contraseña", type="password", placeholder="Crea una contraseña segura")

        submit = st.form_submit_button("Registrarse", use_container_width=True)
        if st.form_submit_button("¿Ya tienes cuenta? Inicia sesión", use_container_width=True):
            ir_a_login()
            st.rerun()

        if submit:
            if not all([nombre, ap1, ap2, correo, contrasena]):
                st.warning("Por favor, completa todos los campos.")
            else:
                if insertar_usuario(nombre, ap1, ap2, correo, contrasena):
                    st.success("Usuario registrado exitosamente.")
                    ir_a_login()
                    st.rerun()
                else:
                    st.error("El correo ya está registrado.")

# ------------------ PÁGINA PRINCIPAL Y NAVEGACIÓN INTERNA ------------------
elif st.session_state.modo == "principal":
    render_navbar()

    st.markdown('<h1 class="main-title" style="font-size: 3rem; color: #FFD700; margin-top: 30px;">Bienvenido a VARify</h1>', unsafe_allow_html=True)

    # Navegación entre las sub-páginas
    col_nav1, col_nav2, col_nav3 = st.columns(3)
    with col_nav1:
        if st.button("El VAR y su Importancia", use_container_width=True, key="nav_var"):
            st.session_state.pagina_principal_seleccionada = "El VAR y su Importancia"
    with col_nav2:
        if st.button("Cómo funciona la IA", use_container_width=True, key="nav_ia"):
            st.session_state.pagina_principal_seleccionada = "Cómo funciona la IA"
    with col_nav3:
        if st.button("Ir al Chatbot", use_container_width=True, key="nav_chatbot"):
            ir_al_bot()
            st.rerun()

    st.markdown("---")

    # Contenido de las sub-páginas
    if st.session_state.pagina_principal_seleccionada == "El VAR y su Importancia":
        st.markdown("""
        <div class="info-card">
            <h3>El VAR y su Impacto en el Fútbol Moderno</h3>
            <p>El <b>Video Assistant Referee (VAR)</b> es una tecnología crucial en el fútbol contemporáneo, diseñada para asistir a los árbitros en la toma de decisiones clave. Su implementación busca aumentar la justicia y precisión en el juego.</p>
            <ul>
                <li>Permite la revisión de jugadas controvertidas con <b>precisión milimétrica</b>.</li>
                <li>Reduce significativamente los <b>errores arbitrales</b> en situaciones de alto impacto.</li>
                <li>Se utiliza en las ligas más prestigiosas y competiciones internacionales.</li>
            </ul>
            <p>El objetivo principal del VAR es minimizar errores claros y obvios que puedan alterar el resultado de un partido, interviniendo en situaciones como goles, penaltis, tarjetas rojas directas e identificación de jugadores.</p>
        </div>
        <div class="info-card">
            <h3>Momentos Clave de Intervención del VAR</h3>
            <p>El VAR solo puede intervenir en cuatro tipos de jugadas:</p>
            <ol>
                <li><b>Goles:</b> Para verificar posibles faltas, fueras de juego o manos previas al gol.</li>
                <li><b>Penaltis:</b> Para revisar si una infracción ocurrió dentro o fuera del área, o si realmente existió contacto.</li>
                <li><b>Tarjetas Rojas Directas:</b> Para asegurar que una expulsión es justificada, excluyendo segundas tarjetas amarillas.</li>
                <li><b>Confusión de Identidad:</b> Para corregir si se amonestó o expulsó al jugador equivocado.</li>
            </ol>
            <p>La revisión siempre es iniciada por el árbitro principal o sugerida por el VAR. La decisión final recae siempre en el árbitro de campo.</p>
        </div>
        """, unsafe_allow_html=True)

    elif st.session_state.pagina_principal_seleccionada == "Cómo funciona la IA":
        st.markdown("""
        <div class="info-card">
            <h3>El Motor de Inteligencia de VARify</h3>
            <p>Nuestro sistema de IA está diseñado para analizar detalladamente las jugadas de fútbol, combinando tecnologías de visión por computadora y procesamiento de lenguaje natural para ofrecerte respuestas precisas y fundamentadas.</p>
            <p>Utilizamos modelos avanzados de <b>aprendizaje profundo</b> para la detección y análisis:</p>
            <ul>
                <li><b>Análisis Visual (YOLO):</b> Detecta elementos clave en las imágenes, como jugadores, balones, líneas de campo, y posibles infracciones como manos o faltas.</li>
                <li><b>Procesamiento de Lenguaje Natural (Ollama):</b> Interpreta tus preguntas y el contexto visual proporcionado, generando explicaciones basadas en las reglas oficiales de la IFAB (International Football Association Board).</li>
            </ul>
        </div>
        <div class="info-card">
            <h3>Proceso de Análisis de una Jugada</h3>
            <p>Cuando subes una imagen o realizas una consulta, nuestra IA sigue estos pasos:</p>
            <ol>
                <li><b>Carga de Imagen:</b> Si se proporciona una imagen, es procesada por nuestro modelo de detección de objetos (YOLO).</li>
                <li><b>Detección de Elementos:</b> El modelo YOLO identifica y clasifica los objetos relevantes dentro de la imagen.</li>
                <li><b>Contextualización:</b> Las detecciones visuales se convierten en un "análisis visual" textual que se integra con tu pregunta y el historial de conversación.</li>
                <li><b>Generación de Respuesta:</b> El modelo de lenguaje (Ollama) recibe este contexto combinado y genera una explicación detallada, justificando la decisión o la interpretación de la jugada de acuerdo con las reglas del fútbol.</li>
            </ol>
            <p>Este enfoque híbrido nos permite ofrecer una asistencia robusta tanto para análisis visual como para consultas conceptuales sobre las reglas del juego.</p>
        </div>
        """, unsafe_allow_html=True)

# ------------------ PÁGINA DEL BOT ------------------
elif st.session_state.modo == "chatbot":
    
    # --- CABECERA DEL CHAT CORREGIDA ---
    col_back, col_title, col_new, col_delete = st.columns([1.5, 3, 1.2, 1.2])

    with col_back:
        if st.button("Volver al Inicio", key="back_to_main", use_container_width=True):
            ir_a_principal()
            st.rerun()
            
    with col_title:
        st.markdown('<div style="text-align: center;"><h1 class="main-title" style="margin: 0; padding-top: 10px; color: white;">VARify Chatbot</h1></div>', unsafe_allow_html=True)

    with col_new:
        if st.button("Nuevo Chat", use_container_width=True, key="new_chat_button"):
            nuevo_chat()
            
    with col_delete:
        if st.session_state.id_chat_actual:
            st.markdown('<div class="delete-button">', unsafe_allow_html=True)
            if st.button("Eliminar", use_container_width=True, key="delete_current_chat", help="Eliminar Chat Actual"):
                eliminar_chat_seleccionado()
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Conversación")
    
    # Contenedor para los mensajes
    chat_container = st.container()
    
    with chat_container:
        if st.session_state.mensajes:
            for mensaje in st.session_state.mensajes:
                if mensaje["role"] == "usuario":
                    st.markdown(f"""
                    <div class="chat-message user">
                        <strong>Tú:</strong><br>
                        {mensaje["content"]}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="chat-message ia">
                        <strong>VARify IA:</strong><br>
                        {mensaje["content"]}
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="chat-message ia">
                <strong>VARify IA:</strong><br>
                Hola. Soy tu asistente especializado en análisis de jugadas de fútbol según las reglas IFAB.
                Puedes subirme una imagen de una jugada o hacerme preguntas sobre situaciones específicas.
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    
    # Sección de entrada
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("**Subir imagen (opcional):**")
        imagen = st.file_uploader("Selecciona una imagen", type=["jpg", "jpeg", "png"], key="imagen_upload")
        
        if imagen:
            ruta = os.path.join("imagenes_subidas", imagen.name)
            with open(ruta, "wb") as f:
                f.write(imagen.getvalue())
            
            st.image(ruta, caption="Imagen cargada", use_column_width=True)
            
            with st.spinner("Analizando imagen detalladamente..."):
                from yolo_utils import analizar_imagen # Importación local para evitar recargas
                detecciones = analizar_imagen(ruta)
                if detecciones:
                    st.success("Análisis completado")
                    
                    with st.expander("Ver análisis detallado de la imagen"):
                        for i, deteccion in enumerate(detecciones, 1):
                            st.write(f"{i}. {deteccion}")
                    
                    contexto_imagen = "ANÁLISIS VISUAL: " + " | ".join(detecciones)
                    st.session_state.contexto_conversacion.append(contexto_imagen)
                    
                    if st.session_state.id_chat_actual:
                        guardar_imagen(st.session_state.id_chat_actual, ruta, detecciones)
                else:
                    st.info("No se detectaron objetos relevantes para análisis de fútbol")
                    if st.session_state.id_chat_actual:
                        guardar_imagen(st.session_state.id_chat_actual, ruta, ["Sin detecciones relevantes"])
    
    with col2:
        st.markdown("**Tu pregunta:**")
        pregunta = st.text_area("Escribe tu pregunta sobre la jugada...", height=100, key="pregunta_input")
        
        if st.button("Enviar", use_container_width=True):
            if not pregunta.strip():
                st.warning("Por favor escribe una pregunta.")
            else:
                id_usuario = obtener_id_usuario_por_correo(st.session_state.correo_usuario)
                
                if st.session_state.id_chat_actual is None:
                    st.session_state.id_chat_actual = crear_nuevo_chat(id_usuario)
                
                st.session_state.mensajes.append({"role": "usuario", "content": pregunta})
                
                with st.spinner("Analizando según las reglas IFAB..."):
                    
                    # Se llama a la nueva función "router" para que decida qué hacer.
                    # Se le pasa la pregunta y el contexto visual si existe.
                    detecciones_contexto = [ctx for ctx in st.session_state.contexto_conversacion if ctx.startswith("ANÁLISIS VISUAL:")]
                    respuesta = determinar_intencion_y_responder(pregunta, detecciones_contexto)
                    
                    st.session_state.mensajes.append({"role": "ia", "content": respuesta})
                    
                    guardar_mensaje(st.session_state.id_chat_actual, pregunta, respuesta)
                    
                    st.session_state.contexto_conversacion.append(f"Usuario: {pregunta}")
                    st.session_state.contexto_conversacion.append(f"IA: {respuesta}")
                    
                    if len(st.session_state.contexto_conversacion) > 10:
                        st.session_state.contexto_conversacion = st.session_state.contexto_conversacion[-10:]
                
                st.rerun()

    # Sidebar con historial de chats y información de sesión
    with st.sidebar:
        st.markdown("### Historial de Chats")
        
        id_usuario = obtener_id_usuario_por_correo(st.session_state.correo_usuario)
        if id_usuario:
            chats = obtener_chats_usuario(id_usuario, limite=10)
            
            if chats:
                for chat in chats:
                    id_chat, titulo_chat, fecha_chat, activo = chat
                    try:
                        fecha_obj = datetime.fromisoformat(fecha_chat)
                        fecha_display = fecha_obj.strftime("%d/%m %H:%M")
                    except:
                        fecha_display = fecha_chat[:10]
                    
                    if id_chat == st.session_state.id_chat_actual:
                        st.markdown(f"""
                        <div style='background-color: {COLOR_ACENTO}; color: black; padding: 8px; border-radius: 8px; margin: 5px 0;'>
                            <strong>Chat Actual</strong><br>
                            <small>{fecha_display}</small>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        display_title = titulo_chat if titulo_chat and titulo_chat != 'Nueva conversación' else f"Chat del {fecha_display}"
                        if st.button(f"{display_title}", key=f"chat_{id_chat}"):
                            mensajes_chat = obtener_mensajes_chat(id_chat)
                            
                            st.session_state.mensajes = []
                            st.session_state.contexto_conversacion = []
                            
                            for msg_usuario, resp_ia, fecha_msg in mensajes_chat:
                                st.session_state.mensajes.append({"role": "usuario", "content": msg_usuario})
                                st.session_state.mensajes.append({"role": "ia", "content": resp_ia})
                                st.session_state.contexto_conversacion.append(f"Usuario: {msg_usuario}")
                                st.session_state.contexto_conversacion.append(f"IA: {resp_ia}")
                            
                            st.session_state.id_chat_actual = id_chat
                            st.rerun()
            else:
                st.markdown("*No hay chats anteriores*")
        
        st.markdown("---")
        nombre_completo = f"{st.session_state.nombre_usuario} {st.session_state.apellido_usuario}".strip()
        st.markdown("### Información de la Sesión")
        st.markdown(f"**Usuario:** {nombre_completo}")
        st.markdown(f"**Mensajes:** {len(st.session_state.mensajes)}")
        
        if st.session_state.contexto_conversacion:
            st.markdown("### Contexto Actual")
            for i, ctx in enumerate(st.session_state.contexto_conversacion[-3:]): # Mostrar últimos 3
                st.markdown(f"• {ctx[:50]}...")
        
        st.markdown("---")
        st.markdown("### Consejos")
        st.markdown("• Sube imágenes claras de la jugada.")
        st.markdown("• Realiza preguntas específicas.")
        st.markdown("• Puedes seguir preguntando para más detalles.")
        st.markdown("• Menciona posiciones y acciones específicas en tu consulta.")