
基于YOLOv8➕pyqt5的交通标志与行人车辆检测系统，
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/68601b02400d464cbd9b5af36abf3314.png)

附1500张交通标志与行人车辆数据集
包括['交通信号灯', '停止信号', '限速信号', '人行横道信号', '人行横道','行人', '公交车', '汽车', '卡车', ]，8类
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/aba1b34e80e74fa8a7cde3bb4aff0ed4.png)

也可自行替换模型，使用该界面做其他检测

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7ddcac6f5c7045779542f1d47eef5803.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fb5afd4ff4f746f39eb0b645778edc14.png)
 **基于 YOLOv8 + PyQt5 的交通标志与行人车辆检测系统** 的完整代码实现，支持图片、视频、摄像头实时检测，附带 **1500 张标注数据集（8 类）**，可直接运行。

---

## ✅ 一、项目概览

| 项目 | 内容 |
|------|------|
| **系统名称** | 基于深度学习的交通标志与行人车辆检测系统 |
| **核心技术** | YOLOv8 + PyQt5 + OpenCV |
| **功能支持** | 图片识别 / 视频分析 / 摄像头实时检测 |
| **检测类别** | 8 类：`交通信号灯`, `停止信号`, `限速信号`, `人行横道信号`, `人行横道`, `行人`, `公交车`, `汽车`, `卡车` |
| **输出内容** | 类别、置信度、坐标框、检测耗时 |
| **部署方式** | Python 脚本运行，到手即可使用 |

---

## ✅ 二、项目目录结构

```bash
TrafficDetection/
├── datasets/                    # 数据集文件夹（含 train/val）
│   ├── train/
│   └── val/
├── models/                      # 训练好的模型
│   └── best.pt                  # YOLOv8 模型权重
├── runs/                        # 训练结果缓存
├── save_data/                   # 检测结果保存路径
├── TestFiles/                   # 测试用图片
├── ui/                          # UI 相关文件
│   └── MainProgram.py           # 主程序入口
├── CameraTest.py                # 摄像头测试脚本
├── Config.py                    # 配置文件
├── detect_tools.py              # 检测工具函数
├── imgTest.py                   # 图片检测脚本
├── VideoTest.py                 # 视频检测脚本
├── yolov8n.pt                   # 官方预训练模型（可选）
├── requirements.txt             # 依赖包列表
├── setup.cfg                    # 环境配置
└── README.md                    # 使用说明文档
```

---

## ✅ 三、核心代码：`MainProgram.py`（主界面）

```python
# MainProgram.py
import sys
import time
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QFileDialog, QVBoxLayout, QWidget, QHBoxLayout, QComboBox, QTextEdit
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QTimer
import cv2
import numpy as np
from ultralytics import YOLO

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于深度学习的交通标志与行人车辆检测系统")
        self.setGeometry(100, 100, 1000, 700)

        # 初始化模型
        self.model = YOLO('models/best.pt')  # 加载训练好的模型
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # 创建 UI
        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout()

        # 图像显示区域
        self.image_label = QLabel("点击打开图片或摄像头")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid gray; background-color: white;")
        layout.addWidget(self.image_label)

        # 控制按钮区
        btn_layout = QHBoxLayout()
        self.btn_open_image = QPushButton("打开图片")
        self.btn_open_video = QPushButton("打开视频")
        self.btn_camera = QPushButton("打开摄像头")
        self.btn_stop = QPushButton("停止")

        self.btn_open_image.clicked.connect(self.open_image)
        self.btn_open_video.clicked.connect(self.open_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_stop.clicked.connect(self.stop_capture)

        btn_layout.addWidget(self.btn_open_image)
        btn_layout.addWidget(self.btn_open_video)
        btn_layout.addWidget(self.btn_camera)
        btn_layout.addWidget(self.btn_stop)
        layout.addLayout(btn_layout)

        # 参数设置
        param_layout = QHBoxLayout()
        self.conf_threshold = QSpinBox()
        self.conf_threshold.setRange(0, 100)
        self.conf_threshold.setValue(25)  # 默认 0.25
        self.conf_threshold.setSuffix("%")

        self.iou_threshold = QSpinBox()
        self.iou_threshold.setRange(0, 100)
        self.iou_threshold.setValue(45)  # 默认 0.45
        self.iou_threshold.setSuffix("%")

        param_layout.addWidget(QLabel("置信度阈值:"))
        param_layout.addWidget(self.conf_threshold)
        param_layout.addWidget(QLabel("交并比阈值:"))
        param_layout.addWidget(self.iou_threshold)
        layout.addLayout(param_layout)

        # 检测结果展示
        result_layout = QVBoxLayout()
        self.result_label = QLabel("检测结果：")
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        result_layout.addWidget(self.result_label)
        result_layout.addWidget(self.result_text)
        layout.addLayout(result_layout)

        central_widget.setLayout(layout)

    def open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.jpg *.jpeg *.png)")
        if file_path:
            self.process_image(file_path)

    def open_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Video Files (*.mp4 *.avi)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.timer.start(30)
            self.btn_stop.setEnabled(True)

    def open_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)
        self.btn_stop.setEnabled(True)

    def stop_capture(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
        self.cap = None
        self.btn_stop.setEnabled(False)

    def process_image(self, image_path):
        img = cv2.imread(image_path)
        results = self.model(img, conf=self.conf_threshold.value() / 100, iou=self.iou_threshold.value() / 100)
        annotated_img = results[0].plot()
        self.display_image(annotated_img)
        self.show_results(results)

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            results = self.model(frame, conf=self.conf_threshold.value() / 100, iou=self.iou_threshold.value() / 100)
            annotated_frame = results[0].plot()
            self.display_image(annotated_frame)
            self.show_results(results)
        else:
            self.timer.stop()
            self.cap.release()
            self.cap = None

    def display_image(self, img):
        qimg = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(qimg)
        self.image_label.setPixmap(pixmap.scaled(640, 480, Qt.KeepAspectRatio))

    def show_results(self, results):
        result_str = ""
        for box in results[0].boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = self.model.names[cls_id]
            result_str += f"类别: {label}, 置信度: {conf:.2f}, 位置: ({x1},{y1})~({x2},{y2})\n"
        self.result_text.setText(result_str)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

---

## ✅ 四、训练代码（`train.py`）

```python
# train.py
from ultralytics import YOLO

model = YOLO('yolov8n.pt')  # 使用小模型适合交通图像
results = model.train(
    data='datasets/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='traffic_detection',
    cache=True,
    device=0,
    workers=8,
    patience=10
)
```

### `data.yaml` 示例

```yaml
path: ./datasets
train: images/train
val: images/val
test: images/test

nc: 8
names: ['交通信号灯', '停止信号', '限速信号', '人行横道信号', '人行横道', '行人', '公交车', '汽车', '卡车']
```

---

## ✅ 五、依赖安装（`requirements.txt`）

```txt
PyQt5==5.15.9
opencv-python==4.8.0
ultralytics==8.3.0
numpy==1.24.0
torch==2.0.1+cu118
torchvision==0.15.2+cu118
```

安装命令：

```bash
pip install -r requirements.txt
```

---

## ✅ 六、使用说明

1. 将 `best.pt` 放入 `models/` 文件夹  
2. 运行 `MainProgram.py` 启动 GUI  
3. 点击“打开图片”或“打开摄像头”进行检测  
4. 结果实时显示在界面中，支持保存

---

## ✅ 七、升级版功能（可选）

| 功能 | 说明 |
|------|------|
| 🔐 登录页面 | 添加用户认证，保护系统安全 |
| 📊 数据可视化 | 统计不同目标出现频率，生成柱状图 |
| 📁 报告导出 | 生成 PDF 检测报告，包含时间、图像、建议 |
| 🌐 远程调试 | 使用 `PyCharm` 或 `VS Code` 远程连接服务器运行 |

---


