# AGENTS.md — Hand Gesture Recognition (lookscan)

## 安装

```
pip install -r requirements.txt waitress
```

`waitress` 在 `app.py` 中被导入但未写入 `requirements.txt`，需单独安装。

## 运行 & 重启

**严格使用 `restart.sh` 脚本，禁止手动 kill/restart！**

```
bash restart.sh
```

- 脚本自动关闭已有实例、释放端口 9000、启动新实例，并打印启动结果。
- 端口固定为 **9000**，禁止修改。
- 每次代码修改后必须运行此脚本进行重启。

## 架构

- **`app.py`** — Flask 入口。启动后台摄像头采集线程，提供 `/`（HTML）和 `/video_feed`（MJPEG 视频流）两个路由。使用 `waitress` 作为生产级 WSGI 服务器。
- **`gesture_detector.py`** — Google MediaPipe Hands（Tasks API）。行业标准方案：palm detection + hand landmark 模型，通过 21 个手部关键点计算手指伸出数量，不受光照、肤色、背景影响。
- **`templates/index.html`** — 前端页面，通过 `<img>` 标签拉取 `/video_feed`，断连时自动重连。
- **`restart.sh`** — 重启脚本。kill 已有实例 → 释放端口 → 启动新实例 → 输出日志。

## 环境要求

- 需要物理摄像头（macOS：系统设置 → 隐私与安全性 → 摄像头，授予权限）。
- Python 3.9+。依赖：`flask`、`opencv-python`、`numpy`、`waitress`、`mediapipe`。
- 首次启动时自动下载 MediaPipe hand landmark 模型至 `~/.cache/lookscan/`。

## 测试

无测试套件。手动验证：运行 `bash restart.sh`，打开 http://127.0.0.1:9000，将手置于摄像头前。
