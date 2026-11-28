import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("metal_kusur_modeli (1).keras")

class_names = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
tr_names = {
    'crazing': 'Crazing (Kılcal Çatlaklar)',
    'inclusion': 'Inclusion (Kalıntı / Yabancı Madde)',
    'patches': 'Patches (Yüzey Lekeleri / Yamalar)',
    'pitted_surface': 'Pitted Surface (Çukurlaşmış Yüzey)',
    'rolled-in_scale': 'Rolled-in Scale (Hadde Tufalı / Ezilme)',
    'scratches': 'Scratches (Çizikler)'
}

def tahmin_et(goruntu):
    if goruntu is None:
        return None
    img = Image.fromarray(goruntu).convert("RGB").resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array, verbose=0)[0]
    return {tr_names[class_names[i]]: float(predictions[i]) for i in range(len(class_names))}

arayuz = gr.Interface(
    fn=tahmin_et,
    inputs=gr.Image(sources=["webcam", "upload"], label="Metal Yüzey Görüntüsü (Kamera veya Dosya)"),
    outputs=gr.Label(num_top_classes=3, label="Tespit Edilen Kusur ve Güven Oranları"),
    title="Metal Yüzey Kusur Tespiti Sistemi",
    description="Kameranızı kullanarak metal yüzeyin fotoğrafını çekin veya test görseli yükleyin. Yapay zeka modeli kusur türünü anında sınıflandıracaktır."
)

arayuz.launch(server_name="0.0.0.0", server_port=10000)
