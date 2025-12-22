# import os
# import matplotlib.image as mpimg
# from flask import Flask, render_template, request, redirect
# from PIL import Image
# import io
# from inference import get_prediction
# from commons import format_class_name, transform_image

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# from torchvision import datasets, transforms, models
# import pickle
# import time
# import json

# app = Flask(__name__)
# @app.route('/', methods=['GET', 'POST'])
# def upload_file():
#     if request.method == 'POST':
#         if 'file' not in request.files:
#             return redirect(request.url)
#         file = request.files.get('file')
#         if not file:
#            return
#         img_bytes = file.read()
#         file_tensor = transform_image(image_bytes=img_bytes) #######
#         class_name = get_prediction(file_tensor)
#         return render_template('result.html', class_name=class_name)
#     return render_template('index.html')

# if __name__ == '__main__':
#     app.run(debug=True, port=int(os.environ.get('PORT', 5000)))




# app.py
import os
from flask import Flask, render_template, request
from commons import transform_image, format_class_name
from inference import get_prediction, get_gradcam_overlay_base64, d_r_class

app = Flask(__name__)


@app.route("/", methods=["GET","POST"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file uploaded", 400

    file = request.files["file"]
    img_bytes = file.read()

    input_tensor = transform_image(img_bytes)

    pred_idx = get_prediction(input_tensor)
    class_name = d_r_class[pred_idx]

    # generate heatmap overlay
    heatmap = get_gradcam_overlay_base64(input_tensor, pred_idx)

    return render_template(
        "result.html",
        class_name=class_name,
        heatmap_b64=heatmap,
        pred_scores=[0.1,0.2,0.3,0.4,0.5]   # dummy — replace later
    )


if __name__ == "__main__":
    app.run(debug=True)
