import os
import time
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk
import numpy as np
from ultralytics import YOLO

APP_TITLE = "Railway Track Intrusion Detection"
MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.35
ALERT_COOLDOWN_SECONDS = 5

# COCO classes: people, common vehicles, trains, and animals.
TARGET_CLASSES = {
    0,                  # person
    1, 2, 3, 5, 7,      # bicycle, car, motorcycle, bus, truck
    14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24  # animals
}


class RailwayGUI:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1350x850")
        self.root.configure(bg="#101820")

        self.model = None
        self.sources = {"Optical": None, "Thermal": None}
        self.captures = {}
        self.running = False
        self.worker = None
        self.last_alert = {"Optical": 0, "Thermal": 0}
        self.frames = {"Optical": None, "Thermal": None}
        self.photo_refs = {}

        # Each camera has its own polygon and in-progress drawing points.
        self.zones = {"Optical": None, "Thermal": None}
        self.drawing_points = {"Optical": [], "Thermal": []}
        self.display_info = {"Optical": None, "Thermal": None}
        self.zone_lock = threading.Lock()

        self.alert_count = 0
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#142b3b", height=65)
        header.pack(fill="x")
        tk.Label(
            header, text="RAILWAY TRACK INTRUSION DETECTION",
            bg="#142b3b", fg="white", font=("Segoe UI", 19, "bold")
        ).pack(side="left", padx=22, pady=15)
        self.status = tk.Label(
            header, text="● SYSTEM STOPPED", bg="#142b3b", fg="#ffcc66",
            font=("Segoe UI", 11, "bold")
        )
        self.status.pack(side="right", padx=22)

        controls = tk.Frame(self.root, bg="#1c2c38")
        controls.pack(fill="x", padx=12, pady=10)

        ttk.Button(controls, text="Load Optical Video",
                   command=lambda: self.load_video("Optical")).pack(side="left", padx=5, pady=8)
        ttk.Button(controls, text="Load Thermal Video",
                   command=lambda: self.load_video("Thermal")).pack(side="left", padx=5)
        ttk.Button(controls, text="Use Camera 0 (Optical)",
                   command=lambda: self.load_camera("Optical", 0)).pack(side="left", padx=5)
        ttk.Button(controls, text="Use Camera 1 (Thermal)",
                   command=lambda: self.load_camera("Thermal", 1)).pack(side="left", padx=5)
        ttk.Button(controls, text="Start Detection",
                   command=self.start).pack(side="left", padx=12)
        ttk.Button(controls, text="Stop", command=self.stop).pack(side="left", padx=5)

        note = tk.Label(
            self.root,
            text=("CUSTOM DANGER ZONES: Click at least 3 points on a stream, then press "
                  "'Finish Zone'. No default zone is applied."),
            bg="#101820", fg="#c8d6df", font=("Segoe UI", 10, "bold")
        )
        note.pack(anchor="w", padx=18)

        panels = tk.Frame(self.root, bg="#101820")
        panels.pack(fill="both", expand=True, padx=12, pady=10)

        self.video_labels = {}
        for name in ("Optical", "Thermal"):
            panel = tk.Frame(panels, bg="#203442", bd=1, relief="solid")
            panel.pack(side="left", fill="both", expand=True, padx=6)
            tk.Label(
                panel, text=f"{name.upper()} STREAM",
                bg="#203442", fg="white", font=("Segoe UI", 12, "bold")
            ).pack(pady=7)

            view = tk.Label(
                panel, text="No video loaded", bg="#080d12", fg="#9fb3c1",
                width=70, height=22, anchor="center"
            )
            view.pack(fill="both", expand=True, padx=8, pady=8)
            view.bind("<Button-1>", lambda e, n=name: self.zone_click(e, n))
            self.video_labels[name] = view

            zone_controls = tk.Frame(panel, bg="#203442")
            zone_controls.pack(fill="x", padx=8, pady=(0, 8))
            ttk.Button(
                zone_controls, text="Finish Zone",
                command=lambda n=name: self.finish_zone(n)
            ).pack(side="left", padx=3)
            ttk.Button(
                zone_controls, text="Undo Point",
                command=lambda n=name: self.undo_zone_point(n)
            ).pack(side="left", padx=3)
            ttk.Button(
                zone_controls, text="Reset Zone",
                command=lambda n=name: self.reset_zone(n)
            ).pack(side="left", padx=3)
            self._update_zone_status(name)

        bottom = tk.Frame(self.root, bg="#1c2c38")
        bottom.pack(fill="x", padx=12, pady=(0, 12))
        self.alert_label = tk.Label(
            bottom, text="Alerts: 0", bg="#1c2c38", fg="white",
            font=("Segoe UI", 11, "bold")
        )
        self.alert_label.pack(side="left", padx=12, pady=9)
        self.log = tk.Text(
            bottom, height=5, bg="#080d12", fg="#b8e0c8",
            insertbackground="white", font=("Consolas", 9)
        )
        self.log.pack(side="left", fill="x", expand=True, padx=8, pady=8)
        self.log.insert("end", "System ready. Load one or two video files.\n")

    def write_log(self, text):
        try:
            self.root.after(0, lambda: self._append_log(text))
        except tk.TclError:
            pass

    def _append_log(self, text):
        self.log.insert("end", time.strftime("[%H:%M:%S] ") + text + "\n")
        self.log.see("end")

    def _update_zone_status(self, name):
        with self.zone_lock:
            zone = self.zones[name]
            points = len(self.drawing_points[name])
        if zone is not None:
            status = f"{name}: custom zone active ({len(zone)} vertices)"
        elif points:
            status = f"{name}: drawing ({points} points; need at least 3)"
        else:
            status = f"{name}: no danger zone selected"
        # Status is logged rather than adding another widget to keep the panels compact.
        self.write_log(status)

    def load_video(self, name):
        path = filedialog.askopenfilename(
            title=f"Select {name} video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if path:
            self.sources[name] = path
            self.frames[name] = None
            self.write_log(f"{name} video selected: {os.path.basename(path)}")

    def load_camera(self, name, index):
        self.sources[name] = index
        self.frames[name] = None
        self.write_log(f"{name} camera source set to camera index {index}")

    def start(self):
        if self.running:
            return
        if all(v is None for v in self.sources.values()):
            messagebox.showwarning("No source", "Load a video or camera first.")
            return
        try:
            if self.model is None:
                self.status.config(text="● LOADING YOLO MODEL", fg="#ffcc66")
                self.root.update_idletasks()
                self.model = YOLO(MODEL_NAME)
        except Exception as e:
            messagebox.showerror("Model error", str(e))
            self.status.config(text="● MODEL ERROR", fg="#ff6666")
            return

        self.captures = {}
        for name, src in self.sources.items():
            if src is not None:
                cap = cv2.VideoCapture(src)
                if not cap.isOpened():
                    messagebox.showerror("Video error", f"Could not open {name} source.")
                    cap.release()
                    continue
                self.captures[name] = cap

        if not self.captures:
            return

        self.running = True
        self.status.config(text="● DETECTION RUNNING", fg="#7CFC98")
        self.worker = threading.Thread(target=self.process_loop, daemon=True)
        self.worker.start()

    def stop(self):
        self.running = False
        self.status.config(text="● SYSTEM STOPPED", fg="#ffcc66")
        for cap in self.captures.values():
            cap.release()
        self.captures = {}

    def zone_click(self, event, name):
        frame = self.frames.get(name)
        info = self.display_info.get(name)
        if frame is None or info is None:
            self.write_log(f"{name}: load/start the stream before drawing its zone.")
            return

        frame_h, frame_w = frame.shape[:2]
        shown_w, shown_h, offset_x, offset_y = info

        # Tk labels center the thumbnail. Remove the letterbox/centering offset
        # before mapping the click back to the original video-frame coordinates.
        image_x = event.x - offset_x
        image_y = event.y - offset_y
        if not (0 <= image_x < shown_w and 0 <= image_y < shown_h):
            return

        x = int(image_x * frame_w / shown_w)
        y = int(image_y * frame_h / shown_h)
        point = (max(0, min(frame_w - 1, x)), max(0, min(frame_h - 1, y)))

        with self.zone_lock:
            self.drawing_points[name].append(point)
            # Changing points invalidates the previous completed polygon until
            # the user explicitly finishes the new selection.
            self.zones[name] = None
            count = len(self.drawing_points[name])

        self.write_log(f"{name}: point {count} added at {point}.")
        self._update_zone_status(name)

    def finish_zone(self, name):
        with self.zone_lock:
            points = list(self.drawing_points[name])
            if len(points) < 3:
                messagebox.showwarning(
                    "Incomplete danger zone",
                    f"Select at least 3 points on the {name} video before finishing."
                )
                return
            self.zones[name] = np.array(points, dtype=np.int32)
            self.drawing_points[name] = []

        self.write_log(
            f"{name}: custom danger zone saved with {len(points)} vertices."
        )
        self._update_zone_status(name)

    def undo_zone_point(self, name):
        with self.zone_lock:
            if self.drawing_points[name]:
                self.drawing_points[name].pop()
                self.zones[name] = None
            else:
                self.write_log(f"{name}: no unfinished point to undo.")
                return
        self.write_log(f"{name}: last drawing point removed.")
        self._update_zone_status(name)

    def reset_zone(self, name):
        with self.zone_lock:
            self.zones[name] = None
            self.drawing_points[name] = []
        self.write_log(f"{name}: danger zone cleared. Detection alerts are disabled for this stream.")
        self._update_zone_status(name)

    def _get_zone_data(self, name):
        with self.zone_lock:
            zone = None if self.zones[name] is None else self.zones[name].copy()
            draft = list(self.drawing_points[name])
        return zone, draft

    def process_frame(self, frame, name):
        h, w = frame.shape[:2]
        zone, draft = self._get_zone_data(name)
        output = frame.copy()

        if zone is not None:
            overlay = output.copy()
            cv2.fillPoly(overlay, [zone], (0, 0, 255))
            output = cv2.addWeighted(overlay, 0.13, output, 0.87, 0)
            cv2.polylines(output, [zone], True, (0, 0, 255), 2)
            cv2.putText(output, "USER-DEFINED DANGER ZONE", (12, h - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        elif draft:
            for point in draft:
                cv2.circle(output, point, 5, (0, 200, 255), -1)
            if len(draft) > 1:
                cv2.polylines(
                    output, [np.array(draft, dtype=np.int32)],
                    False, (0, 200, 255), 2
                )
            cv2.putText(output, f"DRAWING ZONE: {len(draft)} POINTS",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 200, 255), 2)
        else:
            cv2.putText(output, "NO DANGER ZONE - DRAW AND FINISH A ZONE",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 200, 255), 2)

        # Run inference on the unmodified source frame, not the tinted display overlay.
        results = self.model(frame, verbose=False)
        intrusion = False
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                if class_id not in TARGET_CLASSES:
                    continue
                confidence = float(box.conf[0])
                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                # Bottom-center is used as the ground-contact approximation.
                foot = ((x1 + x2) // 2, y2)
                inside = (
                    zone is not None and
                    cv2.pointPolygonTest(
                        zone, (float(foot[0]), float(foot[1])), False
                    ) >= 0
                )
                intrusion = intrusion or inside
                color = (0, 0, 255) if inside else (0, 220, 0)
                class_name = self.model.names.get(class_id, str(class_id))
                label = f"INTRUSION: {class_name}" if inside else class_name.upper()
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                cv2.circle(output, foot, 4, color, -1)
                cv2.putText(
                    output, f"{label} {confidence:.2f}",
                    (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2
                )

        if intrusion:
            cv2.putText(output, "WARNING: DANGER-ZONE INTRUSION",
                        (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255), 2)
            if time.time() - self.last_alert[name] > ALERT_COOLDOWN_SECONDS:
                os.makedirs("alerts", exist_ok=True)
                filename = f"alerts/{name.lower()}_{int(time.time())}.jpg"
                cv2.imwrite(filename, output)
                self.last_alert[name] = time.time()
                self.alert_count += 1
                count = self.alert_count
                self.root.after(
                    0, lambda c=count: self.alert_label.config(text=f"Alerts: {c}")
                )
                self.write_log(f"WARNING: detected object inside {name} danger zone.")
        return output

    def process_loop(self):
        while self.running:
            any_frame = False
            for name, cap in list(self.captures.items()):
                if not self.running:
                    break
                ok, frame = cap.read()
                if not ok:
                    continue
                any_frame = True
                self.frames[name] = frame.copy()
                try:
                    output = self.process_frame(frame, name)
                    self.root.after(0, self.show_frame, name, output)
                except Exception as e:
                    self.write_log(f"{name} processing error: {e}")
            if not any_frame:
                self.root.after(0, self.stop)
                break
        try:
            self.root.after(
                0, lambda: self.status.config(text="● SYSTEM STOPPED", fg="#ffcc66")
            )
        except tk.TclError:
            pass

    def show_frame(self, name, frame):
        if not self.root.winfo_exists():
            return
        view = self.video_labels[name]
        max_w = max(view.winfo_width() - 8, 500)
        max_h = max(view.winfo_height() - 8, 350)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((max_w, max_h))
        shown_w, shown_h = image.size
        photo = ImageTk.PhotoImage(image=image)
        view.config(image=photo, text="")
        view.image = photo
        self.photo_refs[name] = photo

        # Save the actual thumbnail dimensions and its centered offset in the label.
        offset_x = max(0, (view.winfo_width() - shown_w) // 2)
        offset_y = max(0, (view.winfo_height() - shown_h) // 2)
        self.display_info[name] = (shown_w, shown_h, offset_x, offset_y)

    def close(self):
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = RailwayGUI(root)
    root.mainloop()
