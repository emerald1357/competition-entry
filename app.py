import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import cv2
import numpy as np
from albumentations import Compose, Normalize
from albumentations.pytorch import ToTensorV2
from PIL import Image
import os
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体（Windows 下推荐使用 Microsoft YaHei）
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False   # 解决负号显示异常


# -------------------- 模型定义（与训练代码完全一致）--------------------
def replace_batchnorm_with_groupnorm(module, num_groups=32):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_channels = child.num_features
            if num_channels % num_groups == 0:
                setattr(module, name, nn.GroupNorm(num_groups=num_groups, num_channels=num_channels))
        else:
            replace_batchnorm_with_groupnorm(child, num_groups)


class SimAM(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(SimAM, self).__init__()
        self.e_lambda = e_lambda
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return x * self.sigmoid(y)


class ResNet50ModelWithAttention(nn.Module):
    def __init__(self, model_name='resnet50', pretrained_model_path=None):
        super().__init__()
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        replace_batchnorm_with_groupnorm(self.model)

        self.conv1 = self.model.conv1
        self.bn1 = self.model.bn1
        self.relu = self.model.relu
        self.maxpool = self.model.maxpool
        self.layer1 = self.model.layer1
        self.layer2 = self.model.layer2
        self.layer3 = self.model.layer3
        self.layer4 = self.model.layer4

        self.simam = SimAM(e_lambda=1e-4)

        self.attention_head = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 1, kernel_size=1),
            nn.Sigmoid()
        )

        self.avgpool = self.model.avgpool
        self.fc = nn.Linear(2048, 5)

        if pretrained_model_path and os.path.exists(pretrained_model_path):
            self.model.load_state_dict(torch.load(pretrained_model_path), strict=False)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        attention_map = self.attention_head(x)
        attention_map = torch.nn.functional.interpolate(
            attention_map, size=(x.size(2) * 32, x.size(3) * 32),
            mode='bilinear', align_corners=False
        )

        x = self.simam(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.fc(x)

        return logits, attention_map


# -------------------- 预处理函数（与训练时一致）--------------------
def circle_crop(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    return image[y:y + h, x:x + w]


def apply_ben_graham_preprocessing(image, sigmaX=30):
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX)
    return cv2.addWeighted(image, 4, blurred, -4, 128)


def preprocess_single_image(image_array, image_size=512):
    """对上传的图片进行完全一致的预处理"""
    img = circle_crop(image_array)
    img = cv2.resize(img, (image_size, image_size))
    img = apply_ben_graham_preprocessing(img)
    return img


# -------------------- 推理与可视化 --------------------
@st.cache_resource
def load_model(model_path, device):
    model = ResNet50ModelWithAttention(model_name='resnet50')
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict(image, model, device, image_size=512):
    # 预处理
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    processed = preprocess_single_image(img_bgr, image_size)

    # Albumentations 变换（与验证时一致）
    transform = Compose([
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    augmented = transform(image=processed)
    img_tensor = augmented['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        logits, att_map = model(img_tensor)

    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    pred_class = int(np.argmax(probs))

    # 注意力图叠加
    att_map_np = att_map.squeeze().cpu().numpy()
    att_resized = cv2.resize(att_map_np, (image_size, image_size))

    # 生成叠加图
    overlay_img = processed.copy()
    overlay_img = cv2.cvtColor(overlay_img, cv2.COLOR_BGR2RGB)
    heatmap = cv2.applyColorMap(np.uint8(255 * att_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(overlay_img, 0.6, heatmap, 0.4, 0)

    return pred_class, probs, overlay, processed


# -------------------- Streamlit 界面 --------------------
st.set_page_config(page_title="DR 五分类诊断演示", layout="wide")
st.title("👁️ 糖尿病视网膜病变 (DR) 五分类辅助诊断系统")
st.markdown("RetinaGuard 深度学习模型")

# 侧边栏说明
with st.sidebar:
    st.header("📋 使用说明")
    st.markdown("""
    1. 上传一张眼底图像（支持 PNG / JPG / JPEG）
    2. 系统自动进行预处理并推理
    3. 显示预测等级、概率分布和模型关注的区域

    **DR 分级标准：**
    - 0️⃣ 无 DR
    - 1️⃣ 轻度 NPDR
    - 2️⃣ 中度 NPDR
    - 3️⃣ 重度 NPDR
    - 4️⃣ 增殖性 DR
    """)

    st.header("⚙️ 模型信息")
    st.markdown("""
    - 模型：RetinaGuard 
    - 注意力模块：SimAM + 可学习注意力头
    - 输入尺寸：512×512
    - 损失函数：Focal Loss + 注意力引导损失
    """)

    st.header("📁 示例图像")
    st.info("如无可测试图像，可联系管理员获取。")

# 主区域
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 上传眼底图像")
    uploaded_file = st.file_uploader("选择图片", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="原始上传图像", use_container_width=True)

        # 预处理后图像预览
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        processed_preview = preprocess_single_image(img_bgr)
        processed_preview_rgb = cv2.cvtColor(processed_preview, cv2.COLOR_BGR2RGB)
        st.image(processed_preview_rgb, caption="预处理后图像 (Circle Crop + Ben Graham + Resize)",
                use_container_width=True)

with col2:
    st.subheader("🔍 诊断结果")

    if uploaded_file is not None:
        # 加载模型
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_path = "2026043163-02素材与源码/best_model_attention_512.pth"  # 请确保文件存在

        if not os.path.exists(model_path):
            st.error(f"❌ 模型文件未找到：{model_path}，请先放置训练好的权重文件。")
        else:
            with st.spinner("模型推理中，请稍候..."):
                model = load_model(model_path, device)
                pred_class, probs, overlay, processed = predict(image, model, device)

            # 显示预测等级
            class_names = ["0️⃣ 无 DR", "1️⃣ 轻度 NPDR", "2️⃣ 中度 NPDR", "3️⃣ 重度 NPDR", "4️⃣ 增殖性 DR"]
            st.success(f"**预测等级：{class_names[pred_class]}**")

            # 概率分布条形图
            fig, ax = plt.subplots(figsize=(6, 3))
            colors = ['#4CAF50' if i == pred_class else '#BDBDBD' for i in range(5)]
            bars = ax.bar(range(5), probs, color=colors)
            ax.set_xticks(range(5))
            ax.set_xticklabels([f"等级 {i}" for i in range(5)])
            ax.set_ylim(0, 1)
            ax.set_ylabel("概率")
            ax.set_title("各类别预测概率")
            # 在柱顶添加数值
            for bar, p in zip(bars, probs):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{p:.2%}", ha='center', va='bottom', fontsize=9)
            st.pyplot(fig)

            # 显示注意力热力图
            st.subheader("🔥 模型关注区域 (Attention Map)")
            st.image(overlay, caption="红色区域为模型重点关注的病灶区域", use_container_width=True)

            # 详细概率表格
            with st.expander("📊 查看详细概率"):
                prob_df = {f"等级 {i}": [f"{probs[i]:.4f}"] for i in range(5)}
                st.dataframe(prob_df)
    else:
        st.info("👆 请先上传一张眼底图像")

# 页脚
st.markdown("---")
st.markdown("计算机设计大赛 · 深度学习与医学影像")


######  http://localhost:8501  ######网址
######  streamlit run ".\2026043163-02素材与源码\app.py"  ######启动
######  Ctrl+C    ######停止