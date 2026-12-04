import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline

# 1. Corpus de entrenamiento (Frases de ejemplo e intenciones)

#El corpus de entrenamiento contiene frases de ejemplo y sus intenciones correspondientes. 
datos_entrenamiento = [
    ("hola", "saludo"),
    ("buenos dias", "saludo"),
    ("que tal como estas", "saludo"),
    ("hola necesito ayuda", "saludo"),
    ("cual es el horario de atencion", "horario"),
    ("a que hora abren y cierran", "horario"),
    ("estan abiertos los fines de semana", "horario"),
    ("horarios de la tienda", "horario"),
    ("cuanto cuesta el envio", "envios"),
    ("hacen envios a todo el pais", "envios"),
    ("en cuanto tiempo llega mi pedido", "envios"),
    ("costo de entrega a domicilio", "envios"),
    ("quiero devolver un producto", "devoluciones"),
    ("como pido un reem"
    ""
    "bolso", "devoluciones"),
    ("mi articulo llego roto quiero cambiarlo", "devoluciones"),
    ("politica de garantia y devoluciones", "devoluciones"),
    ("adios", "despedida"),
    ("muchas gracias hasta luego", "despedida"),
    ("nos vemos bye", "despedida"),
    ("eso es todo gracias", "despedida")
]

# Separar textos (X) y etiquetas (y)
X_train = [texto for texto, intencion in datos_entrenamiento]
y_train = [intencion for texto, intencion in datos_entrenamiento]

# 2. Diccionario de respuestas del chatbot
respuestas = {
    "saludo": [
        "¡Hola! ¿En qué puedo ayudarte hoy?",
        "¡Bienvenido! Cuéntame, ¿qué necesitas saber?"
    ],
    "horario": [
        "Nuestro horario de atención es de lunes a viernes de 9:00 AM a 6:00 PM.",
        "Atendemos de lunes a sábado de 9:00 a 18:00 hrs."
    ],
    "envios": [
        "El envío estándar tarda de 2 a 4 días hábiles y es gratis en compras mayores a $500.",
        "Realizamos envíos a todo el país. El tiempo estimado es de 48 a 72 horas."
    ],
    "devoluciones": [
        "Tienes hasta 30 días para solicitar una devolución gratuita desde tu panel de usuario.",
        "Para cambios o reembolsos, asegúrate de conservar el empaque original y contáctanos con tu número de orden."
    ],
    "despedida": [
        "¡Fue un placer ayudarte! Que tengas un excelente día.",
        "¡Hasta pronto! Aquí estaré si necesitas algo más."
    ]
}

# 3. Creación del Pipeline: Vectorizador de texto + Árbol de Decisión
chatbot_pipeline = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    DecisionTreeClassifier(criterion="gini", random_state=42)
)

# Entrenar el modelo
chatbot_pipeline.fit(X_train, y_train)

# 4. Bucle de conversación
def ejecutar_chatbot_nlp():
    print("==========================================================")
    print("Bot: Asistente Virtual Iniciado (Escribe 'salir' para terminar)")
    print("==========================================================\n")
   
    while True:
        mensaje_usuario = input("Tú: ").lower().strip()
       
        if mensaje_usuario == "salir":
            print("Bot: Cerrando sesión. ¡Adiós!")
            break
           
        if not mensaje_usuario:
            continue
           
        # Predecir intención y calcular probabilidad
        intencion_predicha = chatbot_pipeline.predict([mensaje_usuario])[0]
        probabilidades = chatbot_pipeline.predict_proba([mensaje_usuario])[0]
        confianza = max(probabilidades)
       
        # Umbral de confianza para evitar respuestas erróneas ante palabras desconocidas
        if confianza < 0.35:
            print("Bot: Lo siento, no entendí bien tu consulta. ¿Podrías reformularla? (Puedo ayudarte con horarios, envíos o devoluciones).\n")
        else:
            respuesta = random.choice(respuestas[intencion_predicha])
            print(f"Bot [{intencion_predicha} - {confianza:.0%}]: {respuesta}\n")
           
            if intencion_predicha == "despedida":
                break

if __name__ == "__main__":
    ejecutar_chatbot_nlp()
