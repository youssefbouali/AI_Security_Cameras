#https://myaccount.google.com/u/1/signinoptions/twosv
#https://myaccount.google.com/u/1/apppasswords
#https://www.gmass.co/smtp-test
#pip install supervision
import torch
import numpy as np
import cv2
from time import time
from ultralytics import YOLO
import supervision as sv
from supervision import Detections, BoxAnnotator

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email_settings import passwords, from_email, to_email

# --- SIMPLE CHECK ---
print(from_email)

# --- ADVANCED EMAIL CONFIG ---
def check_smtp_connection():
    global server
    try:
        server = smtplib.SMTP_SSL('smtp.gmail.com', 465)
        server.login(from_email, passwords)
        return True
    except Exception as e:
        print(f"SMTP Connection Error: {e}")
        return False

def send_email(people_detected=1):
    message = MIMEMultipart()
    message['from'] = from_email
    message['to'] = to_email
    message['subject'] = "Security Alert"
    message.attach(MIMEText(f"Alert - {people_detected} persons detected"))
    server.sendmail(from_email, to_email, message.as_string())

if check_smtp_connection():
    print("SMTP connection successful.")
else:
    print("SMTP connection failed. Check credentials or network.")

# --- OBJECT DETECTION CLASS ---
class ObjectDetection:

    def __init__(self, capture_index):
        self.capture_index = capture_index
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print("Using Device: ", self.device)
        
        self.model = self.load_model()
        self.CLASS_NAMES_DICT = self.model.model.names
        
        # BoxAnnotator
        self.box_annotator = BoxAnnotator(thickness=3)

        self.email_sent = False

    def load_model(self):
        model = YOLO("yolov8m.pt")
        model.fuse()
        return model

    def predict(self, frame):
        results = self.model(frame)
        return results

    def plot_boxes(self, results, frame):
        detections = Detections.from_ultralytics(results[0])
        frame = self.box_annotator.annotate(scene=frame, detections=detections)

        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
        persons = [cls for cls in class_ids if cls == 0]

        return frame, persons

    def __call__(self):
        cap = cv2.VideoCapture(self.capture_index)
        assert cap.isOpened()
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 600)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 400)

        while True:
            start_time = time()
            ret, frame = cap.read()
            assert ret

            results = self.predict(frame)
            frame, persons = self.plot_boxes(results, frame)

            if len(persons) > 0 and not self.email_sent:
                send_email(len(persons))
                self.email_sent = True
            elif len(persons) == 0:
                self.email_sent = False

            end_time = time()
            fps = 1 / np.round(end_time - start_time, 2)
            cv2.putText(frame, f'FPS: {int(fps)}', (20,70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 2)

            cv2.imshow('YOLOv8 Detection', frame)
            if cv2.waitKey(5) & 0xFF == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
        server.quit()

# --- RUN DETECTOR ---
detector = ObjectDetection(capture_index=1)
detector()
