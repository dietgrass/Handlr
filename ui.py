import time
import cv2
import os
import json
import mediapipe as mp
import customtkinter as ctk
from PIL import Image
from tkinter import filedialog

from tracker import (vision, options, Smoother, pinch_calculate,
                     Isfist, IsPeace, IsThUp, draw_hand)

ctk.set_appearance_mode("dark")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Handlr")
        self.geometry("900x560")

        self.cap = None
        self.landmarker = None
        self.last_ts = 0
        self.running = False
        self.current_img = None   

        self.bindings = {"Thumbs Up": None, "Peace Sign": None, "Fist": None, "Pinch": None}
        self.path_labels = {}
        self.last_label = None
        self.hold_start = 0
        self.fired = False
        self.cooldown_until = 0

        self.video_label = ctk.CTkLabel(self, text="Camera off", width=640, height=480)
        self.video_label.grid(row=0, column=0, padx=10, pady=10)

        side = ctk.CTkFrame(self)
        side.grid(row=0, column=1, padx=10, pady=10, sticky="n")

        self.button = ctk.CTkButton(side, text="Start", command=self.toggle)
        self.button.pack(padx=20, pady=10)

        self.status = ctk.CTkLabel(side, text="Gesture: none")
        self.status.pack(padx=20, pady=10)

        for gesture in self.bindings:
            row = ctk.CTkFrame(side)
            row.pack(padx=10, pady=4)
            ctk.CTkLabel(row, text=gesture, width=90).pack(side="left")
            ctk.CTkButton(row, text="Choose app", width=90,
                        command=lambda g=gesture: self.choose_app(g)).pack(side="left", padx=4)
            lbl = ctk.CTkLabel(row, text="none", width=110)
            lbl.pack(side="left")
            self.path_labels[gesture] = lbl

        self.load_bindings()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.tick()





    def save_bindings(self):
        with open("bindings.json", "w") as f:
            json.dump(self.bindings, f)

    def load_bindings(self):
        try:
            with open("bindings.json") as f:
                saved = json.load(f)
        except FileNotFoundError:
            return
        for gesture, path in saved.items():
            if gesture in self.bindings:
                self.bindings[gesture] = path
                if path:
                    self.path_labels[gesture].configure(text=os.path.basename(path))

    def handle_gesture(self, label):
        now = time.time()

        if label != self.last_label:          
            self.last_label = label
            self.hold_start = now
            self.fired = False
            return

        if label is None or self.fired or now < self.cooldown_until:
            return

        if now - self.hold_start >= 0.5:     
            path = self.bindings.get(label)
            if path and os.path.exists(path):
                print("FIRED", label)
                os.startfile(path)
                self.fired = True
                self.cooldown_until = now + 3

    def toggle(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            for _ in range(15):         
                self.cap.read()
            self.landmarker = vision.HandLandmarker.create_from_options(options)
            self.last_ts = 0
            self.running = True
            self.button.configure(text="Stop")
        else:
            self.running = False
            self.cap.release()
            self.landmarker.close()
            self.button.configure(text="Start")
            self.status.configure(text="Gesture: none")

    def choose_app(self, gesture):
        start_menu = r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs"
        path = filedialog.askopenfilename(
            title=f"Choose app for {gesture}",
            initialdir=start_menu,
            filetypes=[("Apps and shortcuts", "*.exe *.lnk")])
        if path:
            self.bindings[gesture] = path
            self.path_labels[gesture].configure(text=os.path.basename(path))
            self.save_bindings()

    
    def tick(self):
        if self.running:
            ok, frame = self.cap.read()
            print("read:", ok, frame.mean() if ok else None)
            if ok:
                frame, label = self.process_frame(frame)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.current_img = ctk.CTkImage(Image.fromarray(rgb), size=(640, 480))
                self.video_label.configure(image=self.current_img, text="")
                self.status.configure(text=f"Gesture: {label or 'none'}")
                self.handle_gesture(label)
        self.after(15, self.tick)


    def process_frame(self, frame):
        frame = cv2.resize(frame, (640, 480))
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = max(self.last_ts + 1, int(time.monotonic() * 1000))
        self.last_ts = ts
        result = self.landmarker.detect_for_video(mp_image, ts)

        label = None
        for hand in result.hand_landmarks:
            draw_hand(frame, hand)
            ratio = pinch_calculate(hand)

            if IsThUp(hand):
                label = "Thumbs Up"
            elif IsPeace(hand):
                label = "Peace Sign"
            elif Isfist(hand):
                label = "Fist"
            elif ratio < 0.20:
                label = "Pinch"

        return frame, label

    def on_close(self):
        if self.running:
            self.toggle()
        self.destroy()
        os._exit(0)


if __name__ == "__main__":
    App().mainloop()