import cv2
import numpy as np
import tkinter as tk
from tkinter import font as tkfont
from PIL import Image, ImageTk
import threading
import time
import math
import os
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import PoseLandmarksConnections

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker.task")
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker.task"

SHOULDER = 12
ELBOW    = 14
WRIST    = 16
HIP      = 24


def download_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 10000:
        return True
    print("Downloading pose model...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        if os.path.getsize(MODEL_PATH) > 10000:
            print("Download complete!")
            return True
    except Exception as e:
        print(f"Download failed: {e}")
    return False


def angle_between(a, b, c):
    ab = np.array([a.x - b.x, a.y - b.y])
    cb = np.array([c.x - b.x, c.y - b.y])
    cos_a = np.dot(ab, cb) / (np.linalg.norm(ab) * np.linalg.norm(cb) + 1e-6)
    return math.degrees(math.acos(np.clip(cos_a, -1, 1)))


def draw_skeleton(frame, landmarks):
    h, w, _ = frame.shape
    connections = PoseLandmarksConnections.POSE_LANDMARKS
    for conn in connections:
        s = landmarks[conn.start]
        e = landmarks[conn.end]
        if s.visibility > 0.4 and e.visibility > 0.4:
            cv2.line(frame,
                     (int(s.x * w), int(s.y * h)),
                     (int(e.x * w), int(e.y * h)),
                     (0, 220, 100), 2)
    for lm in landmarks:
        if lm.visibility > 0.4:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, (57, 255, 20), -1)


class PushupApp:
    def __init__(self, root):
        self.root      = root
        self.root.title("Pushup Tracker")
        self.root.configure(bg="#0d0d0f")
        self.root.geometry("1100x680")
        self.root.resizable(False, False)

        self.count     = 0
        self.direction = 0
        self.running   = True
        self.cap       = None

        self._build_ui()

        # Download model then start camera in background
        threading.Thread(target=self._init_model, daemon=True).start()

    def _init_model(self):
        self.root.after(0, self.status_var.set, "● Downloading model...")
        if not download_model():
            self.root.after(0, self.status_var.set, "✗ Model download failed")
            self.root.after(0, self._set_feedback, "Could not download model. Check internet.", "#ff4444")
            return
        self._start_camera()

    def _build_ui(self):
        try:
            title_font = tkfont.Font(family="Courier New", size=13, weight="bold")
            count_font = tkfont.Font(family="Courier New", size=90, weight="bold")
            label_font = tkfont.Font(family="Courier New", size=9)
            feed_font  = tkfont.Font(family="Courier New", size=14)
            angle_font = tkfont.Font(family="Courier New", size=28, weight="bold")
            small_font = tkfont.Font(family="Courier New", size=8)
        except:
            title_font = count_font = label_font = feed_font = angle_font = small_font = None

        cam_frame = tk.Frame(self.root, bg="#0d0d0f", padx=12, pady=12)
        cam_frame.pack(side=tk.LEFT, fill=tk.BOTH)

        tk.Label(cam_frame, text="[ CAMERA FEED ]", bg="#0d0d0f", fg="#39ff14",
                 font=title_font).pack(anchor="w", pady=(0, 6))

        self.cam_label = tk.Label(cam_frame, bg="#111115", relief="flat", bd=0,
                                  highlightthickness=2, highlightbackground="#39ff14")
        self.cam_label.pack()

        self.status_var = tk.StringVar(value="● INITIALIZING...")
        tk.Label(cam_frame, textvariable=self.status_var,
                 bg="#0d0d0f", fg="#888", font=small_font).pack(anchor="w", pady=(6, 0))

        sidebar = tk.Frame(self.root, bg="#0d0d0f", width=360, padx=18, pady=12)
        sidebar.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="PUSHUP COUNT", bg="#0d0d0f", fg="#444",
                 font=label_font).pack(anchor="w")

        count_frame = tk.Frame(sidebar, bg="#111115", highlightthickness=2,
                               highlightbackground="#1a1a2e", height=160)
        count_frame.pack(fill=tk.X, pady=(4, 12))
        count_frame.pack_propagate(False)

        self.count_var = tk.StringVar(value="0")
        self.count_lbl = tk.Label(count_frame, textvariable=self.count_var,
                                  bg="#111115", fg="#39ff14", font=count_font)
        self.count_lbl.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(sidebar, text="REP PROGRESS", bg="#0d0d0f", fg="#444",
                 font=label_font).pack(anchor="w")

        prog_bg = tk.Frame(sidebar, bg="#1a1a1a", height=14)
        prog_bg.pack(fill=tk.X, pady=(2, 14))
        prog_bg.pack_propagate(False)

        self.prog_bar = tk.Frame(prog_bg, bg="#39ff14", height=14, width=0)
        self.prog_bar.place(x=0, y=0, relheight=1)

        tk.Label(sidebar, text="FEEDBACK", bg="#0d0d0f", fg="#444",
                 font=label_font).pack(anchor="w")

        feed_frame = tk.Frame(sidebar, bg="#111115", highlightthickness=2,
                              highlightbackground="#1a1a2e", height=80)
        feed_frame.pack(fill=tk.X, pady=(4, 12))
        feed_frame.pack_propagate(False)

        self.feed_var = tk.StringVar(value="Downloading model...")
        self.feed_lbl = tk.Label(feed_frame, textvariable=self.feed_var,
                                 bg="#111115", fg="#e8e8e8", font=feed_font,
                                 wraplength=300)
        self.feed_lbl.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(sidebar, text="ELBOW ANGLE", bg="#0d0d0f", fg="#444",
                 font=label_font).pack(anchor="w")

        angle_frame = tk.Frame(sidebar, bg="#111115", highlightthickness=2,
                               highlightbackground="#1a1a2e", height=60)
        angle_frame.pack(fill=tk.X, pady=(4, 12))
        angle_frame.pack_propagate(False)

        self.angle_var = tk.StringVar(value="—")
        tk.Label(angle_frame, textvariable=self.angle_var,
                 bg="#111115", fg="#39ff14", font=angle_font).place(
                     relx=0.5, rely=0.5, anchor="center")

        btn_style = dict(bg="#1a1a2e", fg="#39ff14", font=label_font,
                         relief="flat", bd=0, padx=14, pady=8,
                         cursor="hand2", activebackground="#39ff14",
                         activeforeground="#000")
        tk.Button(sidebar, text="RESET COUNT",
                  command=self._reset, **btn_style).pack(fill=tk.X, pady=(0, 8))

        tk.Label(sidebar, text="TIPS", bg="#0d0d0f", fg="#444",
                 font=label_font).pack(anchor="w", pady=(8, 4))
        for tip in ["• Face sideways to the camera",
                    "• Keep your full body in frame",
                    "• Go all the way down (<90°)",
                    "• Fully extend up (>160°)"]:
            tk.Label(sidebar, text=tip, bg="#0d0d0f", fg="#555",
                     font=small_font, anchor="w").pack(fill=tk.X)

    def _start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.root.after(0, self.status_var.set, "✗ NO CAMERA FOUND")
            return
        self.root.after(0, self.status_var.set, "● LIVE")
        self.root.after(0, self._set_feedback, "Get into position", "#e8e8e8")
        threading.Thread(target=self._camera_loop, daemon=True).start()

    def _camera_loop(self):
        base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        opts = vision.PoseLandmarkerOptions(
            base_options=base_opts,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.6,
            min_pose_presence_confidence=0.6,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False
        )
        with vision.PoseLandmarker.create_from_options(opts) as detector:
            while self.running and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    break

                frame  = cv2.flip(frame, 1)
                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms  = int(time.time() * 1000)
                result = detector.detect_for_video(mp_img, ts_ms)

                if result.pose_landmarks:
                    lm = result.pose_landmarks[0]
                    draw_skeleton(frame, lm)
                    self._process_rep(frame, lm)
                else:
                    self.root.after(0, self._set_feedback, "No person detected", "#ff4444")
                    self.root.after(0, self.angle_var.set, "—")

                cv2.putText(frame, str(self.count), (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.5, (57, 255, 20), 4)

                img   = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                img   = img.resize((640, 480))
                imgtk = ImageTk.PhotoImage(image=img)
                self.cam_label.after(0, self._update_cam, imgtk)
                time.sleep(0.03)

    def _update_cam(self, imgtk):
        self.cam_label.configure(image=imgtk)
        self.cam_label.imgtk = imgtk

    def _process_rep(self, frame, lm):
        h, w, _ = frame.shape
        shoulder = lm[SHOULDER]
        elbow    = lm[ELBOW]
        wrist    = lm[WRIST]
        hip      = lm[HIP]

        if min(shoulder.visibility, elbow.visibility, wrist.visibility) < 0.5:
            self.root.after(0, self._set_feedback, "Move into frame", "#ffaa00")
            return

        elbow_angle    = angle_between(shoulder, elbow, wrist)
        shoulder_angle = angle_between(elbow, shoulder, hip)

        self.root.after(0, self.angle_var.set, f"{int(elbow_angle)}°")

        progress = np.interp(elbow_angle, [90, 160], [1.0, 0.0])
        self.root.after(0, self._draw_progress, progress)

        ex, ey = int(elbow.x * w), int(elbow.y * h)
        cv2.circle(frame, (ex, ey), 14, (255, 200, 0), 3)
        cv2.putText(frame, f"{int(elbow_angle)}deg", (ex + 15, ey - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if shoulder_angle < 35 and elbow_angle < 130:
            self.root.after(0, self._set_feedback, "Fix form — keep body straight!", "#ff4444")
            return

        if elbow_angle > 160:
            if self.direction == 1:
                self.count += 1
                self.root.after(0, self.count_var.set, str(self.count))
                self.root.after(0, self._flash_count)
            self.direction = 0
            self.root.after(0, self._set_feedback, "Go down ↓", "#39ff14")
        elif elbow_angle < 90:
            self.direction = 1
            self.root.after(0, self._set_feedback, "Push up ↑", "#39ff14")
        else:
            msg = "Go down ↓" if self.direction == 0 else "Push up ↑"
            self.root.after(0, self._set_feedback, msg, "#aaaaaa")

    def _set_feedback(self, text, color="#e8e8e8"):
        self.feed_var.set(text)
        self.feed_lbl.configure(fg=color)

    def _draw_progress(self, ratio):
        try:
            w = int(324 * ratio)
            self.prog_bar.place(x=0, y=0, relheight=1, width=max(w, 0))
            color = "#39ff14" if ratio < 0.5 else "#ffaa00" if ratio < 0.8 else "#ff4444"
            self.prog_bar.configure(bg=color)
        except tk.TclError:
            pass

    def _flash_count(self):
        self.count_lbl.configure(fg="#ffffff")
        self.root.after(200, lambda: self.count_lbl.configure(fg="#39ff14"))

    def _reset(self):
        self.count     = 0
        self.direction = 0
        self.count_var.set("0")
        self.feed_var.set("Get into position")

    def on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app  = PushupApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()