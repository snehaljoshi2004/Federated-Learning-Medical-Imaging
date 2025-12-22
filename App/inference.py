# from commons import get_model_from_global_agent

# d_r_class = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]


# def get_prediction(input_tensor):
#     model = get_model_from_global_agent()
#     outputs = model.forward(input_tensor)
#     _, y_hat = outputs.max(1)
#     predicted_idx = int(y_hat.item())
#     return d_r_class[predicted_idx]



# inference.py
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import base64
from commons import get_model_from_global_agent

d_r_class = ["No DR","Mild DR","Moderate DR","Severe DR","Proliferative DR"]


def get_prediction(input_tensor):
    model = get_model_from_global_agent()
    output = model(input_tensor)
    _, pred = output.max(1)
    return int(pred.item())


def get_gradcam_overlay_base64(input_tensor, class_idx):
    model = get_model_from_global_agent()

    # GRAD-CAM target layer (CORRECT)
    target_layer = model.classifier[0]  # SqueezeNet last Conv layer

    gradients = []
    activations = []

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def forward_hook(module, inp, out):
        activations.append(out)

    # register hooks
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    output = model(input_tensor)
    loss = output[0, class_idx]
    loss.backward()

    grad = gradients[0][0]           # shape: [512,13,13]
    act = activations[0][0]          # shape: [512,13,13]

    weights = torch.mean(grad, dim=(1, 2))  # [512]

    cam = np.zeros((act.shape[1], act.shape[2]), dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w.item() * act[i].detach().numpy()

    cam = np.maximum(cam, 0)
    cam = cam / cam.max()

    cam = cv2.resize(cam, (224,224))

    heatmap = (cam * 255).astype("uint8")
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # original image
    img = input_tensor.squeeze().permute(1,2,0).detach().numpy()
    img = (img - img.min()) / (img.max() - img.min())
    img = (img * 255).astype("uint8")

    overlay = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)

    _, buffer = cv2.imencode(".jpg", overlay)
    return base64.b64encode(buffer).decode("utf-8")

