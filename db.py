import sqlite3
from datetime import datetime

# Nombre del archivo de base de datos
DB_NAME = "varify.db"

def conectar():
    return sqlite3.connect(DB_NAME)

def crear_tablas():
    conn = conectar()
    cursor = conn.cursor()

    # Tabla Usuarios
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Usuarios (
            id_usuario INTEGER PRIMARY KEY AUTOINCREMENT,
            nombre_usuario TEXT NOT NULL,
            apellidouno_usuario TEXT NOT NULL,
            apellidodos_usuario TEXT NOT NULL,
            correo_usuario TEXT NOT NULL UNIQUE,
            contraseña_usuario TEXT NOT NULL
        )
    ''')

    # Tabla Chats - AGREGADO: titulo_chat TEXT, activo INTEGER
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Chats (
            id_chat INTEGER PRIMARY KEY AUTOINCREMENT,
            id_usuario INTEGER,
            fecha_chat TEXT,
            titulo_chat TEXT DEFAULT 'Nueva conversación', -- Agregado
            activo INTEGER DEFAULT 1, -- Agregado (1 para activo, 0 para inactivo)
            FOREIGN KEY (id_usuario) REFERENCES Usuarios(id_usuario)
        )
    ''')

    # Tabla Imagen - AGREGADO: fecha_subida TEXT
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Imagen (
            id_imagen INTEGER PRIMARY KEY AUTOINCREMENT,
            id_chat INTEGER,
            ruta_imagen TEXT,
            fecha_subida TEXT, -- Agregado
            FOREIGN KEY (id_chat) REFERENCES Chats(id_chat)
        )
    ''')

    # Tabla Mensaje - AGREGADO: fecha_mensaje TEXT
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Mensaje (
            id_mensaje INTEGER PRIMARY KEY AUTOINCREMENT,
            id_chat INTEGER,
            mensaje_usuario TEXT,
            respuesta_ia TEXT,
            fecha_mensaje TEXT, -- Agregado
            FOREIGN KEY (id_chat) REFERENCES Chats(id_chat)
        )
    ''')

    # Tabla Detecciones_Yolo
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Detecciones_Yolo (
            id_deteccion INTEGER PRIMARY KEY AUTOINCREMENT,
            id_imagen INTEGER,
            descripcion_imagen TEXT,
            FOREIGN KEY (id_imagen) REFERENCES Imagen(id_imagen)
        )
    ''')

    conn.commit()
    conn.close()
    print("La base de datos y las tablas se crearon o ya existen.")

# Si ejecutás este archivo directamente, se crean las tablas
if __name__ == "__main__":
    crear_tablas()


# =============== CRUD USUARIOS ===============

def insertar_usuario(nombre, ap1, ap2, correo, contraseña):
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO Usuarios (nombre_usuario, apellidouno_usuario, apellidodos_usuario, correo_usuario, contraseña_usuario)
            VALUES (?, ?, ?, ?, ?)
        ''', (nombre, ap1, ap2, correo, contraseña))

        conn.commit()
        conn.close()
        return True 

    except sqlite3.IntegrityError:
        # Esto sucede si el correo ya existe (porque es UNIQUE)
        return False
    except Exception as e:
        print(f"Error insertando usuario: {e}")
        return False

def validar_login(correo, contraseña):
    conn = conectar()
    cursor = conn.cursor()

    cursor.execute('''
        SELECT * FROM Usuarios
        WHERE correo_usuario = ? AND contraseña_usuario = ?
    ''', (correo, contraseña))

    usuario = cursor.fetchone()
    conn.close()

    return usuario is not None

def obtener_datos_usuario(correo):
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT nombre_usuario, apellidouno_usuario 
            FROM Usuarios 
            WHERE correo_usuario = ?
        ''', (correo,))
        
        resultado = cursor.fetchone()
        conn.close()
        
        if resultado:
            return resultado[0], resultado[1]
        return None, None
        
    except Exception as e:
        print(f"Error obteniendo datos del usuario: {e}")
        return None, None
    
def obtener_id_usuario_por_correo(correo):
    try:
        conn = conectar()
        cursor = conn.cursor()
        cursor.execute("SELECT id_usuario FROM Usuarios WHERE correo_usuario = ?", (correo,))
        result = cursor.fetchone()
        conn.close()
        return result[0] if result else None
    except Exception as e:
        print(f"Error obteniendo ID del usuario: {e}")
        return None

# =============== FUNCIONES DE CHAT ===============

def crear_nuevo_chat(id_usuario, titulo="Nueva conversación"):
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        fecha = datetime.now().isoformat()
        cursor.execute('''
            INSERT INTO Chats (id_usuario, fecha_chat, titulo_chat, activo) 
            VALUES (?, ?, ?, 1)
        ''', (id_usuario, fecha, titulo))
        
        id_chat = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return id_chat
    except Exception as e:
        print(f"Error creando nuevo chat: {e}")
        return None

def guardar_mensaje(id_chat, mensaje_usuario, respuesta_ia):
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        fecha = datetime.now().isoformat()
        cursor.execute('''
            INSERT INTO Mensaje (id_chat, mensaje_usuario, respuesta_ia, fecha_mensaje) 
            VALUES (?, ?, ?, ?)
        ''', (id_chat, mensaje_usuario, respuesta_ia, fecha))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error guardando mensaje: {e}")
        return False

def guardar_imagen(id_chat, ruta_imagen, detecciones=None):
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        fecha = datetime.now().isoformat()
        cursor.execute('''
            INSERT INTO Imagen (id_chat, ruta_imagen, fecha_subida) 
            VALUES (?, ?, ?)
        ''', (id_chat, ruta_imagen, fecha))
        
        id_imagen = cursor.lastrowid
        
        if detecciones:
            for deteccion in detecciones:
                cursor.execute('''
                    INSERT INTO Detecciones_Yolo (id_imagen, descripcion_imagen) 
                    VALUES (?, ?)
                ''', (id_imagen, deteccion))
        
        conn.commit()
        conn.close()
        return id_imagen
    except Exception as e:
        print(f"Error guardando imagen: {e}")
        return None

def obtener_chats_usuario(id_usuario, limite=10):
    """
    Obtiene los chats recientes de un usuario que estén activos
    """
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id_chat, titulo_chat, fecha_chat, activo
            FROM Chats 
            WHERE id_usuario = ? AND activo = 1 -- Solo chats activos
            ORDER BY fecha_chat DESC 
            LIMIT ?
        ''', (id_usuario, limite))
        
        chats = cursor.fetchall()
        conn.close()
        
        return chats
    except Exception as e:
        print(f"Error obteniendo chats del usuario: {e}")
        return []

def obtener_mensajes_chat(id_chat):
    """
    Obtiene todos los mensajes de un chat específico
    """
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT mensaje_usuario, respuesta_ia, fecha_mensaje
            FROM Mensaje 
            WHERE id_chat = ? 
            ORDER BY fecha_mensaje ASC
        ''', (id_chat,))
        
        mensajes = cursor.fetchall()
        conn.close()
        
        return mensajes
    except Exception as e:
        print(f"Error obteniendo mensajes del chat: {e}")
        return []

def obtener_imagenes_chat(id_chat):
    """
    Obtiene todas las imágenes de un chat específico
    """
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT i.ruta_imagen, i.fecha_subida, d.descripcion_imagen
            FROM Imagen i
            LEFT JOIN Detecciones_Yolo d ON i.id_imagen = d.id_imagen
            WHERE i.id_chat = ?
            ORDER BY i.fecha_subida ASC
        ''', (id_chat,))
        
        imagenes = cursor.fetchall()
        conn.close()
        
        return imagenes
    except Exception as e:
        print(f"Error obteniendo imágenes del chat: {e}")
        return []

def actualizar_titulo_chat(id_chat, nuevo_titulo):
    """
    Actualiza el título de un chat
    """
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE Chats 
            SET titulo_chat = ? 
            WHERE id_chat = ?
        ''', (nuevo_titulo, id_chat))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error actualizando título del chat: {e}")
        return False

def desactivar_chat(id_chat):
    """
    Desactiva un chat (lo marca como inactivo para que no aparezca en el historial principal)
    """
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE Chats 
            SET activo = 0 
            WHERE id_chat = ?
        ''', (id_chat,))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error desactivando chat: {e}")
        return False

def eliminar_chat_completamente(id_chat):
    """
    ELIMINA COMPLETAMENTE un chat y todos sus mensajes, imágenes y detecciones asociadas.
    ¡Usar con precaución!
    """
    try:
        conn = conectar()
        cursor = conn.cursor()
        
        # Obtener IDs de imágenes asociadas a este chat
        cursor.execute("SELECT id_imagen FROM Imagen WHERE id_chat = ?", (id_chat,))
        image_ids = [row[0] for row in cursor.fetchall()]

        # Eliminar detecciones asociadas a las imágenes del chat
        for img_id in image_ids:
            cursor.execute("DELETE FROM Detecciones_Yolo WHERE id_imagen = ?", (img_id,))
        
        # Eliminar imágenes del chat
        cursor.execute("DELETE FROM Imagen WHERE id_chat = ?", (id_chat,))
        
        # Eliminar mensajes del chat
        cursor.execute("DELETE FROM Mensaje WHERE id_chat = ?", (id_chat,))
        
        # Eliminar el chat en sí
        cursor.execute("DELETE FROM Chats WHERE id_chat = ?", (id_chat,))
        
        conn.commit()
        conn.close()
        print(f"Chat con ID {id_chat} eliminado completamente.")
        return True
    except Exception as e:
        print(f"Error eliminando chat completamente: {e}")
        return False