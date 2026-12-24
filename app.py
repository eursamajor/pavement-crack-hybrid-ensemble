import os, json, time
import cv2
import numpy as np
import torch
import timm
import gradio as gr

PROJECT_DIR = os.environ.get('PROJECT_DIR', os.path.dirname(os.path.abspath(__file__)))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

with open(os.path.join(PROJECT_DIR, 'results', 'deploy_config.json')) as f:
    CFG = json.load(f)

def sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -50, 50))))

def apply_dip_preprocess(img_rgb):
    denoised = cv2.bilateralFilter(img_rgb, d=5, sigmaColor=40, sigmaSpace=40)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_enh = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

def to_tensor(img_rgb):
    arr = (img_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

def load_ckpt(arch, filename):
    m = timm.create_model(arch, pretrained=False, num_classes=1, drop_rate=0.3).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(PROJECT_DIR, 'models', filename), map_location=DEVICE))
    m.eval()
    return m

M_B_R50 = load_ckpt('resnet50',        'Baseline_ResNet50_best.pth')
M_B_MNV = load_ckpt('mobilenetv2_100', 'Baseline_MobileNetV2_best.pth')
M_P_R50 = load_ckpt('resnet50',        'Proposed_ResNet50_best.pth')
M_P_MNV = load_ckpt('mobilenetv2_100', 'Proposed_MobileNetV2_best.pth')

def inspect_image(img_rgb, op_mode, custom_thr):
    if img_rgb is None:
        return None, None, "Please upload a pavement image."
    t0 = time.time()
    raw = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    dip = apply_dip_preprocess(raw)

    x_raw, x_dip = to_tensor(raw), to_tensor(dip)
    with torch.no_grad():
        z_br = float(M_B_R50(x_raw).squeeze().cpu().item())
        z_bm = float(M_B_MNV(x_raw).squeeze().cpu().item())
        z_pr = float(M_P_R50(x_dip).squeeze().cpu().item())
        z_pm = float(M_P_MNV(x_dip).squeeze().cpu().item())

    p_base_def = CFG['base_alpha'] * sigmoid(z_br) + (1.0 - CFG['base_alpha']) * sigmoid(z_bm)
    p_base_cal = sigmoid((CFG['base_alpha'] * z_br + (1.0 - CFG['base_alpha']) * z_bm) / CFG['T_base'])
    p_prop_cal = sigmoid((CFG['prop_alpha'] * z_pr + (1.0 - CFG['prop_alpha']) * z_pm) / CFG['T_prop'])
    p_hybrid   = CFG['hybrid_w'] * p_base_cal + (1.0 - CFG['hybrid_w']) * p_prop_cal

    if op_mode.startswith("Balanced"):
        thr = CFG['thr_f1']
    elif op_mode.startswith("Safety-First"):
        thr = CFG['thr_f2']
    elif op_mode.startswith("Default"):
        thr = 0.50
    else:
        thr = float(custom_thr)

    pred_hyb  = "CRACKED" if p_hybrid >= thr else "UNCRACKED"
    pred_base = "CRACKED" if p_base_def >= 0.50 else "UNCRACKED"
    ms = (time.time() - t0) * 1000.0

    pre_strip = np.hstack([raw, dip])
    decision_banner = f"{pred_hyb} (Crack Probability: {p_hybrid*100:.1f}% | Threshold: {thr*100:.0f}%)"
    report = f"""### Inspection Result: **{pred_hyb}**
- **Operating Mode:** {op_mode} (Threshold = `{thr:.2f}`)
- **End-to-End Latency:** `{ms:.1f} ms` (Bilateral + CLAHE-LAB + Hybrid Ensemble)

| Pipeline | Crack Probability | Decision |
| :--- | :---: | :---: |
| **After: Hybrid Ensemble** (w={CFG['hybrid_w']:.2f}, calibrated) | `{p_hybrid:.4f}` | **{pred_hyb}** (thr={thr:.2f}) |
| **DIP + Shadow + Focal Branch** (calibrated) | `{p_prop_cal:.4f}` | — |
| **Before: Baseline Ensemble** (Moyano replication) | `{p_base_def:.4f}` | {pred_base} (thr=0.50) |
"""
    return decision_banner, pre_strip, report

demo_dir = os.path.join(PROJECT_DIR, 'demo_samples')
default_mode = f"Balanced (opt-F1, thr={CFG['thr_f1']:.2f})"
examples = [[os.path.join(demo_dir, fn), default_mode, 0.50]
            for fn in sorted(os.listdir(demo_dir)) if fn.endswith('.jpg')] if os.path.isdir(demo_dir) else []

with gr.Blocks(title="Automated Pavement Crack Inspection") as demo:
    gr.Markdown("## Automated Pavement Crack Inspection System\nComparing Replicated Moyano-Ayala Baseline vs. Calibrated Hybrid Ensemble (Raw RGB + Bilateral/CLAHE-LAB + Random Shadow + Focal Loss)")
    with gr.Row():
        with gr.Column(scale=1):
            inp_img = gr.Image(type="numpy", label="Upload Pavement Patch (RGB)")
            op_mode = gr.Dropdown(
                choices=[
                    default_mode,
                    f"Safety-First (opt-F2, thr={CFG['thr_f2']:.2f})",
                    "Default (thr=0.50)",
                    "Custom Threshold"
                ],
                value=default_mode,
                label="Post-Processing Operating Mode"
            )
            custom_thr = gr.Slider(0.05, 0.95, value=0.50, step=0.01, label="Custom Threshold")
            btn = gr.Button("Analyze Image", variant="primary")
            if examples:
                gr.Examples(examples=examples, inputs=[inp_img, op_mode, custom_thr], label="Held-Out SDNET2018 Test Samples")
        with gr.Column(scale=2):
            out_label = gr.Label(label="Final Inspection Decision")
            out_md    = gr.Markdown()
            out_strip = gr.Image(label="Pre-processing View: Left = Original RGB | Right = Bilateral + CLAHE (LAB L-Channel)")

    btn.click(inspect_image, inputs=[inp_img, op_mode, custom_thr], outputs=[out_label, out_strip, out_md])

if __name__ == "__main__":
    demo.launch(share=True)
