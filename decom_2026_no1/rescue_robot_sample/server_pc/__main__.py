
from .server_comm import (
    init_server,
    send_message,
    close_connection,
    receive_message
)

from .controller_input import (
    init_controller,
    read_controller_state,
    normalize_axis
)

from .video_receiver import CameraServer

import pygame
import time
import threading

import os

# ==================================================
# 音声警告設定
# ==================================================

# MP3_FILE = "warning.mp3"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MP3_FILE = os.path.join(
    BASE_DIR,
    "warning.mp3"
)

sound_lock = threading.Lock()

def play_warning():

    with sound_lock:

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()

            # 再生中でなければ再生
            if not pygame.mixer.music.get_busy():

                pygame.mixer.music.load(MP3_FILE)
                pygame.mixer.music.play()

                print("[WARNING] Communication error! Playing MP3")

        except Exception as e:

            print(f"[WARNING] Audio error: {e}")


# ==================================================
# コントローラー通信（ポート5000）
# ==================================================

def controller_communication_thread(stop_event):

    print("[Controller Server] Waiting on port 5000...")

    server_conn = None

    try:
        # Jetsonからの接続を待つ
        server_conn = init_server(port=5000)

        print("[Controller Server] Jetson connected")

        # コントローラー初期化
        joystick = init_controller()

        print("[Controller Server] Controller initialized")

        while not stop_event.is_set():

            try:
                state = read_controller_state(joystick)

                state["axes"] = normalize_axis(
                    state.get("axes", [])
                )

                # Jetsonへコントローラー情報を送信
                send_message(server_conn, state)

                time.sleep(0.02)

            except (ConnectionResetError, BrokenPipeError, OSError) as e:
                print(
                    f"[Controller Server] Connection error: {e}"
                )
                play_warning()
                break

    except Exception as e:

        print(
            f"[Controller Server] Error: {e}"
        )

    finally:

        if server_conn is not None:
            close_connection(server_conn)

        print("[Controller Server] Finished")


# ==================================================
# YOLO通信（ポート5001）
# ==================================================

def yolo_communication_thread(
        camera_server,
        stop_event):

    print("[YOLO Server] Waiting on port 5001...")

    server_conn = None

    try:
        # JetsonのYOLO専用接続を待つ
        server_conn = init_server(port=5001)

        print("[YOLO Server] Jetson connected")

        while not stop_event.is_set():

            data = receive_message(server_conn)

            if data is None:

                print(
                    "[YOLO Server] Jetson disconnected"
                )
                play_warning()
                break

            if not isinstance(data, dict):
                continue

            if "boxes" in data:

                boxes = data["boxes"]

                camera_server.set_boxes(boxes)

                print(
                    f"[YOLO Server] Received {len(boxes)} boxes"
                )

    except Exception as e:

        print(
            f"[YOLO Server] Error: {e}"
        )

    finally:

        if server_conn is not None:
            close_connection(server_conn)

        print("[YOLO Server] Finished")


# ==================================================
# メイン処理
# ==================================================

def main():

    stop_event = threading.Event()

    camera_server = CameraServer()

    # ==================================================
    # コントローラー通信スレッド（5000）
    # ==================================================

    controller_thread = threading.Thread(
        target=controller_communication_thread,
        args=(stop_event,),
        daemon=True
    )

    controller_thread.start()

    print(
        "[Server] Controller server started (port 5000)"
    )

    # ==================================================
    # YOLO通信スレッド（5001）
    # ==================================================

    yolo_thread = threading.Thread(
        target=yolo_communication_thread,
        args=(
            camera_server,
            stop_event
        ),
        daemon=True
    )

    yolo_thread.start()

    print(
        "[Server] YOLO server started (port 5001)"
    )

    # ==================================================
    # カメラサーバー（9999）
    # ==================================================

    try:

        print(
            "[Server] Starting Camera Server (port 9999)"
        )

        camera_server.run()

    except KeyboardInterrupt:

        print("\n[Server] Keyboard interrupt")

    except Exception as e:

        print(f"[Server] Error: {e}")

    finally:

        print("[Server] Stopping...")

        stop_event.set()

        # 通信スレッド終了待ち
        controller_thread.join(timeout=2.0)
        yolo_thread.join(timeout=2.0)

        try:
            pygame.quit()
        except Exception:
            pass

        print("[Server] Finished")


if __name__ == "__main__":
    main()
