
from .camera_stream import CameraClient
from .yolo_inference import YOLOInference
from .client_comm import ClientComm

import time
import threading


def camera_thread(stop_event, camera_client, shared_data, lock):
    print("[Camera] thread start")

    while not stop_event.is_set():
        try:
            frame = camera_client.get_frame()

            if frame is not None:
                with lock:
                    shared_data['frame'] = frame

        except Exception as e:
            print(f"[Camera] Error: {e}")
            time.sleep(0.1)

    print("[Camera] thread stop")


def yolo_detection_thread(
        stop_event,
        shared_data,
        lock,
        comm,
        model_path="best.pt",
        conf_threshold=0.3):

    print("[YOLO] thread start")

    model = YOLOInference(model_path=model_path)

    while not stop_event.is_set():

        with lock:
            frame = shared_data.get('frame')

        if frame is None:
            time.sleep(0.01)
            continue

        results = model.run_inference(frame)

        boxes = []

        for r in results:
            if r["conf"] > conf_threshold:
                boxes.append({
                    "x1": int(r["x1"]),
                    "y1": int(r["y1"]),
                    "x2": int(r["x2"]),
                    "y2": int(r["y2"]),
                    "conf": float(r["conf"])
                })

        print("[YOLO] Detection:", boxes)

        # Windows PCへ検出結果を送信
        try:
            comm.send_message({
                "boxes": boxes
            })
            print("[YOLO] Sent boxes:", len(boxes))

        except Exception as e:
            print(f"[YOLO] Send error: {e}")
            break

        time.sleep(0.03)

    print("[YOLO] thread stop")


def run():

    stop_event = threading.Event()
    lock = threading.Lock()

    shared_data = {
        'frame': None
    }

    camera_client = CameraClient(
        server_ip='192.168.0.100'
    )

    comm = None

    try:
        # カメラ接続（ポート9999）
        camera_client.connect()
        print("[Camera] Connected")

        # YOLO通信接続（ポート5000）
        comm = ClientComm(
            host='192.168.0.100',
            port=5000
        )
        print("[Main] YOLO communication connected")

        cam_thread = threading.Thread(
            target=camera_thread,
            args=(
                stop_event,
                camera_client,
                shared_data,
                lock
            ),
            daemon=True
        )

        yolo_thread = threading.Thread(
            target=yolo_detection_thread,
            args=(
                stop_event,
                shared_data,
                lock,
                comm
            ),
            daemon=True
        )

        cam_thread.start()
        yolo_thread.start()

        print("[Main] Camera and YOLO started")

        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n[Main] Stopping...")

    except Exception as e:
        print(f"[Main] Error: {e}")

    finally:
        stop_event.set()

        if 'cam_thread' in locals():
            cam_thread.join(timeout=3)

        if 'yolo_thread' in locals():
            yolo_thread.join(timeout=3)

        if comm is not None:
            comm.sock.close()

        if camera_client is not None:
            if hasattr(camera_client, 'close'):
                camera_client.close()

        print("[Main] Finished")


if __name__ == "__main__":
    run()
